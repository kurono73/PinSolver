"""Small calibrated, static multi-view reconstruction; no Blender state access."""
from itertools import combinations

import cv2
import numpy as np

from ..reprojection import project_center_pose, robust_cost, robust_weights

SOLVE_LONG_EDGE = 960.
MAX_CALIBRATION_PASSES = 4
_INITIALIZATION_ERRORS = ('Need 8+ shared', 'Could not register Views', 'Too few consistent Pins')


def radial_terms(pin_count):
    return [0, 1, 4] if pin_count >= 20 else [0, 1] if pin_count >= 12 else [0]


def minimum_pins(flags):
    return 8 if flags[1] or (len(flags) > 2 and flags[2]) else 6


def calibration_flags(view):
    return tuple(bool(view.get(name, False)) for name in ('estimate_focal', 'estimate_distortion', 'estimate_center'))


def lens_group_members(views):
    groups = {}
    for i, view in enumerate(views):
        name = view.get('lens_group')
        if name:
            for field in ('focal', 'center', 'distortion'):
                if view.get('share_'+field, False):
                    groups.setdefault((name, field), []).append(i)
    return groups


def grouped_radial_terms(observations, calibration, sharing):
    counts = [len(obs) for obs in observations]
    for (_, field), ids in lens_group_members(sharing).items():
        if field == 'distortion':
            count = min(counts[i] for i in ids)
            for i in ids:
                counts[i] = count
    return [radial_terms(counts[i]) if flags[1] else [] for i, flags in enumerate(calibration)]


def center_coordinates(view, matrix):
    origin = np.asarray(view.get('center_origin', np.asarray(view['size'])/2), dtype=float)
    factors = np.asarray(view.get('center_factors', (view['size'][0],)*2), dtype=float)*(-1., 1.)
    return origin, factors, (matrix[:2, 2]-origin)/factors


def focal_conversion(view):
    if 'focal_factor' in view:
        return float(view['focal_factor'])
    if 'focal_length' in view:
        return float(view['intrinsics'][0, 0]/view['focal_length'])
    return float(view['size'][0])


def validate_lens_groups(views):
    for (name, field), ids in lens_group_members(views).items():
        flags = [bool(views[i].get('estimate_'+field, False)) for i in ids]
        if len(set(flags)) > 1:
            raise ValueError('%s: use matching estimation switches for shared %s' % (name, field))
        values = []
        for i in ids:
            view, matrix = views[i], views[i]['intrinsics']
            if field == 'focal':
                factor = focal_conversion(view)
                if not np.isfinite(factor) or factor <= 0:
                    raise ValueError('Lens groups need valid focal conversion factors')
                values.append(np.array((matrix[0, 0]/factor,)))
            elif field == 'center':
                values.append(center_coordinates(view, matrix)[2])
            else:
                values.append(np.asarray(view.get('distortion', np.zeros(5))))
        if not any(flags) and any(not np.allclose(v, values[0], rtol=1e-6, atol=1e-6) for v in values[1:]):
            if field == 'distortion':
                raise ValueError('%s: fixed shared distortion values differ; use Movie Clip backgrounds with matching calibration, or place these Views in separate lens groups' % name)
            raise ValueError('%s: fixed shared %s values differ; match inputs or enable estimation' % (name, field))


def _triangulate(observations, poses, matrices, consensus=False):
    observations = [{key: np.asarray(pixel, dtype=np.float64).reshape(2)
                     for key, pixel in obs.items()} for obs in observations]
    result = {}
    cameras = {}
    for i, pose in enumerate(poses):
        if pose is not None:
            rotation = cv2.Rodrigues(pose[0])[0]
            cameras[i] = rotation, matrices[i] @ np.column_stack((rotation, -rotation @ pose[1]))
    for key in sorted(set().union(*(set(obs) for obs in observations))):
        candidates = []
        visible = [i for i in cameras if key in observations[i]]
        for a, b in combinations(visible, 2):
            ca, cb = poses[a][1], poses[b][1]
            rotation_a, pa = cameras[a]
            rotation_b, pb = cameras[b]
            # Explicit 2x1 inputs prevent single coordinates being read as multiple points.
            pixel_a = np.ascontiguousarray(observations[a][key].reshape(2, 1))
            pixel_b = np.ascontiguousarray(observations[b][key].reshape(2, 1))
            homogeneous = cv2.triangulatePoints(pa, pb, pixel_a, pixel_b).reshape(4)
            if abs(homogeneous[3]) < 1e-10:
                continue
            point = homogeneous[:3] / homogeneous[3]
            if not np.isfinite(point).all():
                continue
            if (rotation_a @ (point - ca))[2] <= 0 or (rotation_b @ (point - cb))[2] <= 0:
                continue
            da, db = point - ca, point - cb
            cosine = np.dot(da, db) / max(np.linalg.norm(da) * np.linalg.norm(db), 1e-12)
            angle = np.arccos(np.clip(cosine, -1, 1))
            if angle < np.deg2rad(.5):
                continue
            score = angle
            if consensus:
                residuals = []
                for i in visible:
                    r, projection = cameras[i]
                    pixel = projection @ np.r_[point, 1.]
                    depth = (r @ (point-poses[i][1]))[2]
                    residuals.append(np.linalg.norm(pixel[:2]/pixel[2]-observations[i][key])
                                     if depth > 0 else np.inf)
                residuals = np.asarray(residuals)
                score = (int(np.sum(residuals < 5.)), -float(np.sum(np.minimum(residuals**2, 25.))), angle)
            candidates.append((score, point))
        if candidates:
            result[key] = max(candidates, key=lambda value: value[0])[1]
    return result


def _recover_missing_points(observations, matrices, poses, points, distortions):
    corrected = []
    for obs, matrix, distortion in zip(observations, matrices, distortions):
        keys = sorted(key for key in obs if key not in points)
        pixels = np.array([obs[key] for key in keys], dtype=np.float64).reshape(-1, 1, 2)
        uv = cv2.undistortPoints(pixels, matrix, distortion, P=matrix).reshape(-1, 2) if keys else []
        corrected.append(dict(zip(keys, uv)))
    candidates = _triangulate(corrected, poses, matrices, consensus=True)
    recovered, accepted = {}, [{} for _ in observations]
    for key, point in candidates.items():
        support = []
        for i, obs in enumerate(observations):
            if key not in obs:
                continue
            pixels, _, _, depths = project_center_pose(point.reshape(1, 3), *poses[i], matrices[i], distortions[i])
            if depths[0] > 0 and np.isfinite(pixels).all() and np.linalg.norm(pixels[0]-obs[key]) < 5.:
                support.append(i)
        if len(support) >= 2:
            recovered[key] = point
            for i in support:
                accepted[i][key] = observations[i][key]
    return recovered, accepted


def _bundle(observations, matrices, poses, points, scale_view, iterations=30, distortions=None, calibration=None, sharing=None):
    distortions = [np.zeros(5) for _ in poses] if distortions is None else distortions
    calibration = [(False, False) for _ in poses] if calibration is None else calibration
    sharing = [{} for _ in poses] if sharing is None else sharing
    members = lens_group_members(sharing)
    radial_orders = grouped_radial_terms(observations, calibration, sharing)
    matrices, distortions = list(matrices), list(distortions)
    for (_, field), ids in members.items():
        flag = {'focal': 0, 'distortion': 1, 'center': 2}[field]
        if not calibration[ids[0]][flag]:
            continue
        for i in ids:
            matrices[i], distortions[i] = matrices[i].copy(), distortions[i].copy()
        if field == 'focal':
            factors = [focal_conversion(sharing[i]) for i in ids]
            common = float(np.median([matrices[i][0, 0]/factor for i, factor in zip(ids, factors)]))
            for i, factor in zip(ids, factors):
                ratio = matrices[i][1, 1]/matrices[i][0, 0]
                matrices[i][0, 0], matrices[i][1, 1] = common*factor, common*factor*ratio
        elif field == 'center':
            common = np.median([center_coordinates(sharing[i], matrices[i])[2] for i in ids], axis=0)
            for i in ids:
                origin, factors, _ = center_coordinates(sharing[i], matrices[i])
                matrices[i][:2, 2] = origin+factors*common
        else:
            fixed = [j for j in range(5) if j not in radial_orders[ids[0]]]
            if any(not np.allclose(distortions[i][fixed], distortions[ids[0]][fixed], rtol=1e-6, atol=1e-6) for i in ids[1:]):
                raise ValueError('Shared distortion needs matching fixed coefficients')
            common = np.median([distortions[i] for i in ids], axis=0)
            for i in ids:
                distortions[i] = common.copy()
    keys = sorted(points)
    xyz = np.array([points[key] for key in keys])
    key_indices = {key: i for i, key in enumerate(keys)}
    rotations = [pose[0].copy() for pose in poses]
    centers = [pose[1].copy() for pose in poses]
    fixed_axis = int(np.argmax(np.abs(centers[scale_view])))
    mappings, parameters = [], []
    shared_indices = {}
    def lens_parameters(i, field, values):
        group = sharing[i].get('lens_group') if sharing[i].get('share_'+field) else None
        key = (group, field)
        if group and key in shared_indices:
            return shared_indices[key]
        indices = list(range(len(parameters), len(parameters)+len(values)))
        parameters.extend(values)
        if group:
            shared_indices[key] = indices
        return indices
    for i in range(len(poses)):
        columns = [] if i == 0 else [j for j in range(6) if i != scale_view or j != 3 + fixed_axis]
        indices = list(range(len(parameters), len(parameters) + len(columns)))
        parameters.extend(np.r_[rotations[i], centers[i]][columns])
        focal, distortion = calibration[i][:2]
        center = len(calibration[i]) > 2 and calibration[i][2]
        radial = radial_orders[i]
        if focal:
            indices.extend(lens_parameters(i, 'focal', (0.,)))
        if center:
            indices.extend(lens_parameters(i, 'center', (0., 0.) if sharing[i].get('lens_group') and sharing[i].get('share_center') else matrices[i][:2, 2]))
        if radial:
            indices.extend(lens_parameters(i, 'distortion', distortions[i][radial]))
        mappings.append((columns, indices, focal, radial, center))
    parameters = np.array(parameters)
    groups = []
    for i, obs in enumerate(observations):
        observed = sorted(set(obs) & set(keys))
        importance = np.ones(len(observed))
        groups.append((np.array([key_indices[key] for key in observed]), np.array([obs[key] for key in observed]), importance))

    def evaluate(values, positions, derivatives=False):
        states, cost = [], 0.
        nc = len(values)
        hcc = gc = hpp = gp = cross = None
        if derivatives:
            hcc, gc = np.zeros((nc, nc)), np.zeros(nc)
            hpp, gp, cross = np.zeros((len(keys), 3, 3)), np.zeros((len(keys), 3)), np.zeros((len(keys), nc, 3))
        for i, ((columns, indices, fit_focal, fit_distortion, fit_center), (ids, pixels, importance)) in enumerate(zip(mappings, groups)):
            pose = np.r_[rotations[i], centers[i]]
            pose[columns] = values[indices[:len(columns)]]
            matrix, distortion = matrices[i].copy(), distortions[i].copy()
            offset = len(columns)
            if fit_focal:
                log_scale = values[indices[offset]]
                if not np.isfinite(log_scale) or abs(log_scale) > np.log(4):
                    return None
                matrix[0, 0] *= np.exp(log_scale)
                matrix[1, 1] *= np.exp(log_scale)
                offset += 1
            if fit_center:
                if sharing[i].get('lens_group') and sharing[i].get('share_center'):
                    matrix[:2, 2] += values[indices[offset:offset+2]]*center_coordinates(sharing[i], matrix)[1]
                else:
                    matrix[:2, 2] = values[indices[offset:offset+2]]
                limit = .25*max(2*abs(matrices[i][0, 2]), 2*abs(matrices[i][1, 2]), 1.)
                if not np.isfinite(matrix).all() or np.max(np.abs(matrix[:2, 2]-matrices[i][:2, 2])) > limit:
                    return None
                offset += 2
            if fit_distortion:
                distortion[fit_distortion] = values[indices[offset:]]
                if not np.isfinite(distortion).all() or np.max(np.abs(distortion[fit_distortion])) > 3:
                    return None
                radii = np.sum(((pixels-matrix[:2, 2])/matrix.diagonal()[:2])**2, axis=1)
                r2 = np.linspace(0, max(float(np.max(radii)), .01), 16)
                derivative = 1+3*distortion[0]*r2+5*distortion[1]*r2**2+7*distortion[4]*r2**3
                if np.min(derivative) <= .05:
                    return None
            states.append((pose[:3], pose[3:], matrix, distortion))
            projected, jacobian, intr_jac, depths = project_center_pose(
                positions[ids], pose[:3], pose[3:], matrix, distortion)
            if np.any(depths <= 1e-8) or not np.isfinite(projected).all():
                return None
            errors = projected - pixels
            cost += robust_cost(errors, importance, 2.)
            if not derivatives:
                continue
            weights = np.sqrt(importance*robust_weights(errors, 2.))
            jp = (intr_jac[:, 3:6] @ cv2.Rodrigues(pose[:3])[0]).reshape(-1, 2, 3)
            derivatives_local = [jacobian[:, columns]]
            if fit_focal:
                derivatives_local.append((intr_jac[:, 6]*matrix[0, 0]+intr_jac[:, 7]*matrix[1, 1])[:, None])
            if fit_center:
                factors = center_coordinates(sharing[i], matrix)[1] if sharing[i].get('lens_group') and sharing[i].get('share_center') else np.ones(2)
                derivatives_local.append(intr_jac[:, 8:10]*factors)
            if fit_distortion:
                derivatives_local.append(intr_jac[:, [10+index for index in fit_distortion]])
            jc = np.concatenate(derivatives_local, axis=1).reshape(len(ids), 2, len(indices))
            block = np.ix_(indices, indices)
            for j, point_id in enumerate(ids):
                a, b, error = jc[j] * weights[j], jp[j] * weights[j], errors[j] * weights[j]
                hcc[block] += a.T @ a
                gc[indices] += a.T @ error
                hpp[point_id] += b.T @ b
                gp[point_id] += b.T @ error
                cross[point_id, indices] += a.T @ b
        return cost, states, hcc, gc, hpp, gp, cross

    damping = .001
    current = evaluate(parameters, xyz, True)
    if current is None:
        raise ValueError('Initial reconstruction contains points behind a camera')
    for _ in range(iterations):
        cost, _, hcc, gc, hpp, gp, cross = current
        hc = hcc + damping * np.diag(np.maximum(np.diag(hcc), 1e-8))
        hp = hpp.copy()
        hp[:, np.arange(3), np.arange(3)] += damping * np.maximum(np.diagonal(hpp, axis1=1, axis2=2), 1e-8)
        try:
            inverse = np.linalg.inv(hp)
            schur, rhs = hc.copy(), -gc.copy()
            for b, inv, g in zip(cross, inverse, gp):
                schur -= b @ inv @ b.T
                rhs += b @ inv @ g
            dc = np.linalg.solve(schur, rhs)
            dp = -np.einsum('nij,nj->ni', inverse, gp + np.einsum('nci,c->ni', cross, dc))
        except np.linalg.LinAlgError:
            damping *= 10
            if damping > 1e10:
                break
            continue
        trial = evaluate(parameters + dc, xyz + dp) if np.isfinite(dc).all() and np.isfinite(dp).all() else None
        if trial is not None and trial[0] < cost:
            parameters, xyz = parameters + dc, xyz + dp
            damping = max(1e-9, damping * .3)
            current = evaluate(parameters, xyz, True)
            if cost - trial[0] < 1e-10:
                break
        else:
            damping *= 10
        if damping > 1e10:
            break
    states = current[1]
    return ([(state[0], state[1]) for state in states], dict(zip(keys, xyz)),
            [state[2] for state in states], [state[3] for state in states])


def _calibrate_seed(xyz, pixels, matrix, distortion, flags, size):
    candidates = []
    ratios = np.geomspace(.5, 2., 17) if len(xyz) < 12 else (.5, .75, 1., 1.25, 1.5, 2.)
    for ratio in (ratios if flags[0] else (1.,)):
        guess = matrix.copy()
        guess[0, 0] *= ratio
        guess[1, 1] *= ratio
        ok, rotation, translation, inliers = cv2.solvePnPRansac(
            xyz, pixels, guess, distortion, iterationsCount=500, reprojectionError=5., confidence=.999,
            flags=cv2.SOLVEPNP_EPNP)
        if ok and inliers is not None and len(inliers) >= 6:
            candidates.append((len(inliers), guess, distortion.copy(), rotation, translation, inliers.ravel()))
    if not candidates:
        return None
    _, guess, coefficients, rotation, translation, accepted = max(candidates, key=lambda c: c[0])
    options = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_TANGENT_DIST
    if len(flags) < 3 or not flags[2]:
        options |= cv2.CALIB_FIX_PRINCIPAL_POINT
    if not flags[0]:
        options |= cv2.CALIB_FIX_FOCAL_LENGTH
    if not flags[1]:
        options |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    else:
        # Bootstrap k1; joint BA selects radial terms from consistent Pin support.
        options |= cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    try:
        _, fitted, fitted_distortion, rotations, translations = cv2.calibrateCamera(
            [xyz[accepted].astype(np.float32)], [pixels[accepted].astype(np.float32)], tuple(size), guess.copy(), coefficients.copy(),
            flags=options, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-9))
        fitted_distortion = fitted_distortion.ravel()[:5]
        if not flags[0]:
            fitted[0, 0], fitted[1, 1] = matrix[0, 0], matrix[1, 1]
        if not flags[1]:
            fitted_distortion = distortion.copy()
        if .25 < fitted[0, 0]/matrix[0, 0] < 4 and np.isfinite(fitted_distortion).all() and np.max(np.abs(fitted_distortion)) <= 3:
            guess, coefficients, rotation, translation = fitted, fitted_distortion, rotations[0], translations[0]
    except cv2.error:
        pass
    return guess, coefficients, rotation, translation


def _reconstruct(views):
    """Views contain K, distortion and {stable point id: top-left pixel} mappings."""
    if len(views) < 2:
        raise ValueError('Reconstruction requires at least 2 Views')
    matrices, observations, raw, distortions, calibration = [], [], [], [], []
    for view in views:
        matrix = np.asarray(view['intrinsics'], dtype=np.float64)
        distortion = np.asarray(view.get('distortion', np.zeros(5)), dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
            raise ValueError('Each View needs valid, known camera intrinsics')
        keys = sorted(view['observations'])
        flags = calibration_flags(view)
        minimum = minimum_pins(flags)
        if len(keys) < minimum:
            raise ValueError('Calibration needs %d+ placed Pins in each enabled View' % minimum)
        if len(keys) < 6:
            raise ValueError('Each View needs at least 6 placed Pins')
        pixels = np.array([view['observations'][key] for key in keys], dtype=np.float64).reshape(-1, 1, 2)
        if not np.isfinite(pixels).all() or not np.isfinite(distortion).all():
            raise ValueError('Pin coordinates and lens parameters must be finite')
        corrected = cv2.undistortPoints(pixels, matrix, distortion, P=matrix).reshape(-1, 2)
        matrices.append(matrix)
        observations.append(dict(zip(keys, corrected)))
        raw.append({key: pixels[i, 0].copy() for i, key in enumerate(keys)})
        distortions.append(distortion.copy())
        calibration.append(flags)
    candidates = []
    for other in range(1, len(views)):
        common = sorted(set(observations[0]) & set(observations[other]))
        if len(common) < 8:
            continue
        pixels_a = np.array([observations[0][key] for key in common])
        pixels_b = np.array([observations[other][key] for key in common])
        _, homography_inliers = cv2.findHomography(pixels_a, pixels_b, cv2.RANSAC, 2.)
        if homography_inliers is not None and np.mean(homography_inliers) >= .9:
            continue
        normalized_a = cv2.undistortPoints(pixels_a.reshape(-1, 1, 2), matrices[0], None)
        normalized_b = cv2.undistortPoints(pixels_b.reshape(-1, 1, 2), matrices[other], None)
        rays_a = np.column_stack((normalized_a.reshape(-1, 2), np.ones(len(common))))
        rays_b = np.column_stack((normalized_b.reshape(-1, 2), np.ones(len(common))))
        rays_a /= np.linalg.norm(rays_a, axis=1)[:, None]
        rays_b /= np.linalg.norm(rays_b, axis=1)[:, None]
        u, _, vt = np.linalg.svd(rays_a.T @ rays_b)
        rotation_only = vt.T @ np.diag((1, 1, np.linalg.det(vt.T @ u.T))) @ u.T
        angular_error = np.linalg.norm(rays_a @ rotation_only.T - rays_b, axis=1)
        if np.quantile(angular_error, .8) * min(matrices[0][0, 0], matrices[other][0, 0]) < 1.5:
            continue
        threshold = 1.5 / min(matrices[0][0, 0], matrices[0][1, 1], matrices[other][0, 0], matrices[other][1, 1])
        previous_count = len(candidates)
        # A loose epipolar fit can have invalid depth even on precise Pins; retry more tightly, not more loosely.
        for tolerance in (1., .5, .25):
            essential, mask = cv2.findEssentialMat(normalized_a, normalized_b, np.eye(3), cv2.RANSAC, .999, threshold*tolerance)
            if essential is None or mask is None:
                continue
            for offset in range(0, essential.shape[0], 3):
                _, rotation, translation, inliers = cv2.recoverPose(
                    essential[offset:offset+3], normalized_a, normalized_b, np.eye(3), mask=mask.copy())
                accepted = [key for key, flag in zip(common, inliers.ravel()) if flag]
                if len(accepted) < 8:
                    continue
                poses = [None] * len(views)
                poses[0] = (np.zeros(3), np.zeros(3))
                poses[other] = (cv2.Rodrigues(rotation)[0].ravel(), (-rotation.T @ translation).ravel())
                filtered = [{key: pixel for key, pixel in obs.items() if key in accepted} for obs in observations]
                points = _triangulate(filtered, poses, matrices)
                if len(points) < 8:
                    continue
                cloud = np.array(list(points.values()))
                singular = np.linalg.svd(cloud - cloud.mean(axis=0), compute_uv=False)
                if singular[-1] < singular[0] * .001:
                    continue
                angles = [np.arccos(np.clip(np.dot(p, p - poses[other][1]) /
                          (np.linalg.norm(p) * np.linalg.norm(p - poses[other][1])), -1, 1)) for p in points.values()]
                if np.median(angles) < np.deg2rad(1.):
                    continue
                candidates.append((len(points), float(np.median(angles)), other, poses, points))
            if len(candidates) > previous_count:
                break
    if not candidates:
        raise ValueError('Need 8+ shared, well-spread Pins with depth variation and sufficient parallax from View 1')
    # Prefer a calibrated baseline over a wider but still-unknown lens pair.
    _, _, scale_view, poses, points = max(candidates, key=lambda item: (
        not any(calibration[0]) and not any(calibration[item[2]]), *item[:2]))
    remaining = {i for i, pose in enumerate(poses) if pose is None}
    while remaining:
        ordered = sorted(remaining, key=lambda i: (-len(set(points) & set(observations[i])), i))
        for i in ordered:
            common = sorted(set(points) & set(observations[i]))
            if len(common) < 6:
                continue
            xyz = np.array([points[key] for key in common])
            pixels = np.array([observations[i][key] for key in common])
            if any(calibration[i]):
                source_pixels = np.array([raw[i][key] for key in common])
                size = views[i].get('size', (max(1, round(matrices[i][0, 2]*2)), max(1, round(matrices[i][1, 2]*2))))
                seed = _calibrate_seed(xyz, source_pixels, matrices[i], distortions[i], calibration[i], size)
                if seed is None:
                    continue
                matrices[i], distortions[i], rvec, tvec = seed
                corrected = cv2.undistortPoints(source_pixels.reshape(-1, 1, 2), matrices[i], distortions[i], P=matrices[i]).reshape(-1, 2)
                pixels = corrected
                # Refresh every observation in this View with the calibrated seed.
                keys_i = sorted(raw[i])
                corrected_i = cv2.undistortPoints(np.array([raw[i][key] for key in keys_i]).reshape(-1, 1, 2), matrices[i], distortions[i], P=matrices[i]).reshape(-1, 2)
                observations[i] = dict(zip(keys_i, corrected_i))
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                xyz, pixels, matrices[i], None, iterationsCount=1000, reprojectionError=3., confidence=.999,
                flags=cv2.SOLVEPNP_EPNP)
            if not success or inliers is None or len(inliers) < 6:
                continue
            accepted = inliers.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(xyz[accepted], pixels[accepted], matrices[i], None, rvec, tvec)
            center = (-cv2.Rodrigues(rvec)[0].T @ tvec).ravel()
            projected, _, _, depths = project_center_pose(xyz[accepted], rvec.ravel(), center, matrices[i], np.zeros(5))
            if not np.isfinite(projected).all() or np.sum((depths > 0) & (np.linalg.norm(projected-pixels[accepted], axis=1) < 3.)) < 6:
                continue
            poses[i] = rvec.ravel(), center
            remaining.remove(i)
            # A newly registered View can expose points needed by later cameras.
            missing = [{key: pixel for key, pixel in obs.items() if key not in points} for obs in observations]
            points.update(_triangulate(missing, poses, matrices))
            break
        else:
            labels = ', '.join(str(i+1) for i in sorted(remaining))
            raise ValueError('Could not register Views %s: need 6+ consistent Pins connected to reconstructed cameras' % labels)

    # Only geometrically consistent observations enter BA; unplaced Pins remain unmodified.
    missing = [{key: pixel for key, pixel in obs.items() if key not in points} for obs in observations]
    points.update(_triangulate(missing, poses, matrices))
    filtered = []
    for obs, (rvec, center), matrix in zip(observations, poses, matrices):
        keys = sorted(set(obs) & set(points))
        projected, _, _, depths = project_center_pose(np.array([points[key] for key in keys]), rvec, center, matrix, np.zeros(5))
        filtered.append({key: obs[key] for key, pixel, depth in zip(keys, projected, depths)
                         if depth > 0 and np.linalg.norm(pixel - obs[key]) < 5.})
    supported = {key for key in points if sum(key in obs for obs in filtered) >= 2}
    points = {key: points[key] for key in supported}
    filtered = [{key: pixel for key, pixel in obs.items() if key in supported} for obs in filtered]
    fitting = any(any(flags) for flags in calibration)
    if fitting and any(len(obs) < minimum_pins(flags) for obs, flags in zip(filtered, calibration)):
        # A changed focal seed with reset distortion can reject valid Pins before
        # lens BA gets a chance to fit them. Bootstrap locally, then apply the
        # original strict reprojection/support tests to the refined geometry.
        loose = []
        for i, (rvec, center) in enumerate(poses):
            keys = sorted(set(raw[i]) & set(points))
            projected, _, _, depths = project_center_pose(np.array([points[key] for key in keys]),
                rvec, center, matrices[i], distortions[i])
            loose.append({key: raw[i][key] for key, pixel, depth in zip(keys, projected, depths)
                          if depth > 0 and np.linalg.norm(pixel-raw[i][key]) < 12.})
        shared = {key for key in points if sum(key in obs for obs in loose) >= 2}
        loose = [{key: pixel for key, pixel in obs.items() if key in shared} for obs in loose]
        if all(len(obs) >= max(6, minimum_pins(flags)) for obs, flags in zip(loose, calibration)):
            poses, points, matrices, distortions = _bundle(loose, matrices, poses,
                {key: points[key] for key in shared}, scale_view, iterations=80,
                distortions=distortions, calibration=calibration, sharing=views)
            filtered = []
            for i, (rvec, center) in enumerate(poses):
                keys = sorted(set(raw[i]) & set(points))
                projected, _, _, depths = project_center_pose(np.array([points[key] for key in keys]),
                    rvec, center, matrices[i], distortions[i])
                filtered.append({key: raw[i][key] for key, pixel, depth in zip(keys, projected, depths)
                                 if depth > 0 and np.linalg.norm(pixel-raw[i][key]) < 5.})
            supported = {key for key in points if sum(key in obs for obs in filtered) >= 2}
            points = {key: points[key] for key in supported}
            filtered = [{key: pixel for key, pixel in obs.items() if key in supported} for obs in filtered]
            orders = grouped_radial_terms(filtered, calibration, views)
            for i, flags in enumerate(calibration):
                if flags[1]:
                    for term in (0, 1, 4):
                        if term not in orders[i]:
                            distortions[i][term] = views[i].get('distortion', np.zeros(5))[term]
    if any(len(obs) < 6 for obs in filtered) or len(points) < 8:
        raise ValueError('Too few consistent Pins after rejecting outliers')
    if fitting:
        filtered = [{key: raw[i][key] for key in obs} for i, obs in enumerate(filtered)]
        if any(len(obs) < minimum_pins(flags) for obs, flags in zip(filtered, calibration)):
            raise ValueError('Too few consistent Pins for enabled lens estimation')
    poses, points, fitted_matrices, fitted_distortions = _bundle(
        filtered, matrices, poses, points, scale_view, iterations=320 if fitting else 30,
        distortions=distortions if fitting else None, calibration=calibration, sharing=views)
    # Initial optics can reject a valid feature permanently. Reconsider missing
    # points only after lens/pose fitting, with the same depth/support/error gates.
    recovered, recovered_observations = _recover_missing_points(
        raw if fitting else observations, fitted_matrices, poses, points, fitted_distortions)
    if recovered:
        expanded = [{**obs, **extra} for obs, extra in zip(filtered, recovered_observations)]
        refined = _bundle(expanded, fitted_matrices, poses, {**points, **recovered}, scale_view,
                          iterations=100, distortions=fitted_distortions, calibration=calibration, sharing=views)
        trial_poses, trial_points, trial_matrices, trial_distortions = refined
        valid = True
        for key in recovered:
            support = 0
            for i, obs in enumerate(expanded):
                if key not in obs:
                    continue
                pixels, _, _, depths = project_center_pose(trial_points[key].reshape(1, 3),
                    *trial_poses[i], trial_matrices[i], trial_distortions[i])
                if depths[0] > 0 and np.isfinite(pixels).all() and np.linalg.norm(pixels[0]-obs[key]) < 5.:
                    support += 1
                else:
                    valid = False
            if support < 2:
                valid = False
        if valid:
            poses, points, fitted_matrices, fitted_distortions = refined
            filtered = expanded
    baseline = np.linalg.norm(poses[scale_view][1])
    if not np.isfinite(baseline) or baseline <= 1e-8:
        raise ValueError('Reconstruction has no usable camera baseline')
    poses = [(rotation, center / baseline) for rotation, center in poses]
    points = {key: point / baseline for key, point in points.items()}
    errors, view_errors, all_errors = {}, [], []
    for i, (obs, (rvec, center)) in enumerate(zip(filtered, poses)):
        matrix = fitted_matrices[i]
        keys = sorted(obs)
        projected, _, _, _ = project_center_pose(np.array([points[key] for key in keys]), rvec, center, matrix, fitted_distortions[i])
        residuals = np.array([np.linalg.norm(pixel - obs[key]) for key, pixel in zip(keys, projected)])
        all_errors.extend(residuals)
        view_errors.append(float(np.sqrt(np.mean(residuals**2))))
        for key, error in zip(keys, residuals):
            errors[key] = max(errors.get(key, 0.), float(error))
    return {'poses': poses, 'points': points, 'observations': filtered, 'errors': errors,
            'intrinsics': fitted_matrices, 'distortion': fitted_distortions if fitting else distortions,
            'distortion_terms': grouped_radial_terms(filtered, calibration, views),
            'view_errors': view_errors, 'rms': float(np.sqrt(np.mean(np.square(all_errors))))}


def _restore_pixel_space(views, result, scales):
    fitting = any(any(calibration_flags(view)) for view in views)
    matrices, observations, view_errors, residuals, errors = [], [], [], [], {}
    for i, (view, scale) in enumerate(zip(views, scales)):
        matrix = np.array(view['intrinsics'], dtype=np.float64, copy=True)
        if view.get('estimate_focal'):
            matrix[0, 0] = result['intrinsics'][i][0, 0]/scale
            matrix[1, 1] = result['intrinsics'][i][1, 1]/scale
        if view.get('estimate_center'):
            matrix[:2, 2] = result['intrinsics'][i][:2, 2]/scale
        matrices.append(matrix)
        keys = sorted(result['observations'][i])
        pixels = np.array([view['observations'][key] for key in keys], dtype=np.float64)
        if not fitting:
            pixels = cv2.undistortPoints(pixels.reshape(-1, 1, 2), matrix,
                np.asarray(view.get('distortion', np.zeros(5)), dtype=np.float64), P=matrix).reshape(-1, 2)
        observations.append(dict(zip(keys, pixels)))
        distortion = result['distortion'][i] if fitting else np.zeros(5)
        projected, _, _, _ = project_center_pose(np.array([result['points'][key] for key in keys]),
            *result['poses'][i], matrix, distortion)
        distances = np.linalg.norm(projected-pixels, axis=1)
        view_errors.append(float(np.sqrt(np.mean(distances**2))))
        residuals.extend(distances)
        for key, distance in zip(keys, distances):
            errors[key] = max(errors.get(key, 0.), float(distance))
    result.update(intrinsics=matrices, observations=observations, errors=errors, view_errors=view_errors,
                  rms=float(np.sqrt(np.mean(np.square(residuals)))))
    return result


def _reconstruct_once(views):
    """Known optics stay fixed; optional per-View focal/radial parameters join BA."""
    fitting = any(any(calibration_flags(view)) for view in views)
    if fitting and len(views) < 3:
        raise ValueError('Lens estimation requires at least 3 Views')
    validate_lens_groups(views)
    inputs, scales = [], []
    for view in views:
        size = view.get('size')
        scale = 1.
        if size is not None:
            dimensions = np.asarray(size, dtype=np.float64)
            if dimensions.shape != (2,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                raise ValueError('Each View needs valid image dimensions')
            scale = SOLVE_LONG_EDGE/float(np.max(dimensions))
        scales.append(scale)
        if scale == 1.:
            inputs.append(view)
            continue
        # Scale observations and K together; rays and distortion coefficients stay unchanged.
        matrix = np.array(view['intrinsics'], dtype=np.float64, copy=True)
        matrix[:2] *= scale
        extra = {name: np.asarray(view[name])*scale for name in ('focal_factor', 'center_factors', 'center_origin') if name in view}
        inputs.append(dict(view, **extra, intrinsics=matrix,
            observations={key: np.asarray(pixel, dtype=np.float64)*scale for key, pixel in view['observations'].items()},
            size=tuple(max(1, round(value*scale)) for value in size)))
    order = sorted(range(len(views)), key=lambda i: (any(calibration_flags(views[i])), i)) if fitting else list(range(len(views)))
    try:
        result = _reconstruct([inputs[i] for i in order])
    except ValueError as error:
        if not str(error).startswith(_INITIALIZATION_ERRORS):
            raise
        # A weak first baseline or unknown focal seed can block otherwise connected
        # Views. Retry initialization only; retain all geometric acceptance tests.
        result = None
        ratios = (1., .5, 2., .75, 1.5) if any(v.get('estimate_focal') for v in inputs) else (1.,)
        initial_order = order
        for ratio in ratios:
            for first in initial_order:
                trial_order = [first] + [i for i in initial_order if i != first]
                if ratio == 1. and trial_order == initial_order:
                    continue
                trial = []
                for i in trial_order:
                    view = inputs[i]
                    if ratio != 1. and view.get('estimate_focal'):
                        matrix = view['intrinsics'].copy()
                        matrix[0, 0] *= ratio
                        matrix[1, 1] *= ratio
                        view = dict(view, intrinsics=matrix)
                    trial.append(view)
                try:
                    result = _reconstruct(trial)
                except ValueError as retry_error:
                    if not str(retry_error).startswith(_INITIALIZATION_ERRORS):
                        raise
                    continue
                order = trial_order
                break
            if result is not None:
                break
        if result is None:
            raise error
    if order != list(range(len(views))):
        base = order.index(0)
        rotation = cv2.Rodrigues(result['poses'][base][0])[0]
        center = result['poses'][base][1]
        result['points'] = {key: rotation @ (point-center) for key, point in result['points'].items()}
        result['poses'] = [(cv2.Rodrigues(cv2.Rodrigues(rvec)[0] @ rotation.T)[0].ravel(), rotation @ (position-center))
                           for rvec, position in result['poses']]
        inverse = np.argsort(order)
        for name in ('poses', 'observations', 'view_errors', 'intrinsics', 'distortion', 'distortion_terms'):
            result[name] = [result[name][i] for i in inverse]
    return _restore_pixel_space(views, result, scales) if any(scale != 1. for scale in scales) else result


def _calibration_quality(views, result):
    """Compare the same observations even when a candidate rejects more of them."""
    cost, consistent = 0., 0
    for i, view in enumerate(views):
        observations = view['observations']
        keys = sorted(set(observations) & set(result['points']))
        cost += 25.*(len(observations)-len(keys))
        if not keys:
            continue
        pixels, _, _, depths = project_center_pose(
            np.array([result['points'][key] for key in keys]), *result['poses'][i],
            result['intrinsics'][i], result['distortion'][i])
        scale = SOLVE_LONG_EDGE/max(view['size']) if view.get('size') is not None else 1.
        errors = np.linalg.norm(pixels-np.array([observations[key] for key in keys]), axis=1)*scale
        errors = np.where((depths > 0) & np.isfinite(errors), errors, np.inf)
        cost += float(np.sum(np.minimum(errors**2, 25.)))
        consistent += int(np.sum(errors < 5.))
    return cost, consistent


def _calibration_seed_views(views, result):
    seeds = []
    for i, view in enumerate(views):
        matrix = np.array(view['intrinsics'], dtype=np.float64, copy=True)
        if view.get('estimate_focal'):
            matrix[0, 0], matrix[1, 1] = result['intrinsics'][i][0, 0], result['intrinsics'][i][1, 1]
        if view.get('estimate_center'):
            matrix[:2, 2] = result['intrinsics'][i][:2, 2]
        distortion = np.array(view.get('distortion', np.zeros(5)), dtype=np.float64, copy=True)
        if view.get('estimate_distortion'):
            distortion = result['distortion'][i].copy()
        seed = dict(view, intrinsics=matrix, distortion=distortion)
        if 'focal_factor' not in view and 'focal_length' in view:
            seed['focal_factor'] = focal_conversion(view)
        seeds.append(seed)
    return seeds


def reconstruct(views):
    """Alternate calibration and observation selection without changing fitting flags."""
    best = _reconstruct_once(views)
    if not any(any(calibration_flags(view)) for view in views):
        return best
    best_cost, best_consistent = _calibration_quality(views, best)
    passes, best_pass = 1, 1
    for pass_index in range(2, MAX_CALIBRATION_PASSES+1):
        if best_cost < 1e-8*sum(len(view['observations']) for view in views):
            break
        seeds = _calibration_seed_views(views, best)
        passes = pass_index
        try:
            candidate = _reconstruct_once(seeds)
        except ValueError as error:
            if not str(error).startswith(_INITIALIZATION_ERRORS + ('Reconstruction has no usable camera baseline',)):
                raise
            break
        cost, consistent = _calibration_quality(views, candidate)
        # Do not improve the reported RMS merely by discarding observations or
        # keep a later, worse local minimum. Input settings/seeds remain untouched.
        if (not np.isfinite(cost) or cost >= best_cost-1e-8*max(1., best_cost) or
                consistent < best_consistent or len(candidate['points']) < len(best['points']) or
                sum(map(len, candidate['observations'])) < sum(map(len, best['observations']))):
            break
        same_support = all(set(a) == set(b) for a, b in zip(best['observations'], candidate['observations']))
        stable_lens = all(
            np.max(np.abs(a-b)) <= 1e-5*max(1., float(np.max(np.abs(a))))
            for a, b in zip(best['intrinsics'], candidate['intrinsics'])) and all(
            np.max(np.abs(a-b)) <= 1e-5 for a, b in zip(best['distortion'], candidate['distortion']))
        improvement = (best_cost-cost)/max(1., best_cost)
        best, best_cost, best_consistent, best_pass = candidate, cost, consistent, pass_index
        if same_support and stable_lens and improvement < 1e-5:
            break
    best.update(calibration_passes=passes, calibration_best_pass=best_pass)
    return best
