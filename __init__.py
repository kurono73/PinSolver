# PinSolver

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
import blf
from bpy.props import (StringProperty, FloatVectorProperty, CollectionProperty, 
                       IntProperty, BoolProperty, EnumProperty, PointerProperty, FloatProperty)
from bpy.types import PropertyGroup, Operator, Panel, UIList
from mathutils import Vector, Matrix, Euler
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d, location_3d_to_region_2d
import numpy as np
import colorsys
import traceback
import math
import time
import threading
from dataclasses import replace
from typing import Tuple, Optional, Any, List, Dict, Set
from . import pointcloud
from . import depth_pick
from . import mesh_snap
from . import track_selection
from . import reconstruction
from . import magnifier
from .precision_drag import PrecisionDrag
from .camera_projection import projection_factors, principal_from_camera, shift_from_principal
from .zoom_refine import refine_zoom_intrinsics
from . import reprojection
from .window_refine import refine_camera_path

from .icp.geometry import extract_world_triangles, object_fingerprint, sample_surface_points_with_normals
from .icp.cancel import IcpCancelled
from .icp.models import IcpSettings
from .icp.registration import run_icp
from .icp.transforms import compose_source_world_matrix, rigid_transform_from_points, similarity_transform_from_points, transform_delta_metrics

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

# ==========================================
# Configuration / Constants
# ==========================================
class PinSolverConfig:
    PIN_SELECTION_THRESHOLD_PX: float = 30.0
    REPROJ_ERROR_GOOD_THRESHOLD_PX: float = 5.0 
    MIN_PINS_FOR_SOLVE: int = 3
    MIN_PINS_FOR_CALIBRATION: int = 6 
    RAYCAST_MAX_RETRIES: int = 10
    RAYCAST_START_OFFSET: float = 0.1
    PICK_DELAY_FRAMES: int = 3
    DEFAULT_ADD_PIN_OFFSET: float = 5.0

class UIStrings:
    OVERLAY_EDIT_TITLE = "PinSolver - Pin Editor Mode"
    OVERLAY_EDIT_SUB_LAYOUT = "Drag 2D(●)/3D(■) [Shift+Click: 2D, Ctrl: 3D, Alt: Snap] | A: Add | X: Del | ESC: Exit"
    OVERLAY_EDIT_SUB_MM = "Drag 3D(■) [Ctrl: Force 3D, Alt: Snap] | A: Add | X: Del | ESC: Exit"
    OVERLAY_TWEAK_ADD = "PinSolver - Add Pins (A)"
    OVERLAY_TWEAK_PAN = "PinSolver - Tweak (1 Pin: Pan)"
    OVERLAY_TWEAK_ORBIT = "PinSolver - Tweak (2 Pins: Orbit)"
    OVERLAY_TWEAK_FULL = "PinSolver - Tweak ({count} Pins: Full Solve)"
    OVERLAY_TWEAK_SUB = "Drag 3D Pin(■) to Move [{target}] | A: Add | X: Del | ESC: Exit"
    OVERLAY_FINE_DRAG = "Shift+Drag: Precision Move"

# ==========================================
# 0. Utilities & Pure OpenCV Native Math
# ==========================================
_sequence_refine_owner = None


def use_matchmove_refinement(cam_data):
    return (_sequence_refine_owner is not None and cam_data.as_pointer() == _sequence_refine_owner and
            cam_data.ui_mode == 'MATCHMOVE' and
            cam_data.solve_mode in {'CAMERA','PARENT'} and
            getattr(cam_data, 'sequence_motion_source', 'PNP') != 'EXISTING' and
            getattr(cam_data, 'sequence_stabilize_mode', 'OFF') != 'OFF' and
            getattr(cam_data, 'sequence_location_filter_strength', 1.) > 1e-6)


def redraw_all_3d_views(context: bpy.types.Context) -> None:
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()

def get_3d_region_context(context: bpy.types.Context, event=None, cross_window: bool = False) -> Tuple[Any, Any, float, float]:
    if cross_window and event:
        mouse_x, mouse_y = event.mouse_x, event.mouse_y
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D' and (area.x <= mouse_x <= area.x + area.width) and (area.y <= mouse_y <= area.y + area.height):
                    for region in area.regions:
                        if region.type == 'WINDOW' and (region.x <= mouse_x <= region.x + region.width) and (region.y <= mouse_y <= region.y + region.height):
                            for space in area.spaces:
                                if space.type == 'VIEW_3D':
                                    return region, space.region_3d, mouse_x - region.x, mouse_y - region.y
        return None, None, 0.0, 0.0

    region = None
    rv3d = None
    if context.area and context.area.type == 'VIEW_3D':
        for r in context.area.regions:
            if r.type == 'WINDOW':
                region = r
                break
        if hasattr(context.area.spaces.active, "region_3d"):
            rv3d = context.area.spaces.active.region_3d

    if region and rv3d and event:
        return region, rv3d, event.mouse_x - region.x, event.mouse_y - region.y
        
    return region, rv3d, 0.0, 0.0

def get_pin_drag_context(context, event, operator, cross_window=False):
    region, rv3d, x, y = get_3d_region_context(context, event, cross_window=cross_window)
    drag = getattr(operator, '_precision_drag', None)
    if operator.dragging_idx >= 0 and drag is not None:
        if drag.precision or event.shift:
            # Precision motion stays in its source view, including after Shift is
            # released; unmodified drags retain the existing cross-view behavior.
            origin = getattr(operator, '_drag_region', None)
            try:
                area = next((a for a in context.window.screen.areas if a.type == 'VIEW_3D' and
                             any(r == origin for r in a.regions)), None)
            except ReferenceError:
                area = None
            if area is None:
                operator.dragging_idx = -1
                magnifier.clear()
                return None, None, 0., 0.
            region, rv3d = origin, area.spaces.active.region_3d
            operator._drag_area = area
            return region, rv3d, event.mouse_x-region.x, event.mouse_y-region.y
        if region is not None:
            operator._drag_region = region
            operator._drag_area = next((a for a in context.window.screen.areas if a.type == 'VIEW_3D' and
                                       any(r == region for r in a.regions)), None)
    return region, rv3d, x, y


def pin_drag_anchor(context, cam_data, pin, pin_type, region, rv3d, bounds=None):
    if pin_type == '3D':
        return location_3d_to_region_2d(region, rv3d, Vector(pin.pos_3d))
    p2d = get_current_pin_pos_2d(context, cam_data, pin)
    if p2d is None:
        return None
    if bounds is None:
        bounds = get_camera_frame_bounds(context, region, rv3d)
    if cam_data.use_distortion_overlay and bounds:
        intrinsics, distortion, width, height = get_cv_camera_params(context, cam_data)
        return _get_undistorted_2d_coords_cached(p2d, bounds, intrinsics, distortion, width, height)
    return get_pin_pixel_coords(context, p2d, bounds=bounds, region=region, rv3d=rv3d)


def _get_active_camera_view(context: bpy.types.Context) -> Tuple[Any, Any]:
    region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
    if region and rv3d and rv3d.view_perspective == 'CAMERA':
        return region, rv3d
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D' and space.region_3d.view_perspective == 'CAMERA':
                        for r in area.regions:
                            if r.type == 'WINDOW':
                                return r, space.region_3d
    return None, None

def is_live_layout_tweak(cam_data: Any) -> bool:
    return bool(cam_data and getattr(cam_data, "ui_mode", None) == 'LAYOUT' and getattr(cam_data, "is_tweak_mode", False))

def get_camera_frame_bounds(context: bpy.types.Context, region=None, rv3d=None) -> Optional[Tuple[float, float, float, float]]:
    scene = context.scene
    camera = scene.camera
    reconstruction.sync_camera_format(scene)
    if not region or not rv3d: 
        region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
    if not region or not rv3d or not camera or rv3d.view_perspective != 'CAMERA': 
        return None
        
    frame_local = camera.data.view_frame(scene=scene)
    if is_live_layout_tweak(getattr(camera, "pinsolver_data", None)):
        cam_mat = camera.matrix_world.copy()
    else:
        depsgraph = context.evaluated_depsgraph_get()
        eval_cam = camera.evaluated_get(depsgraph)
        cam_mat = eval_cam.matrix_world
    
    min_x, min_y = float('inf'), float('inf')
    max_x, max_y = float('-inf'), float('-inf')
    
    for pt in frame_local:
        pt_world = cam_mat @ pt
        pt_2d = location_3d_to_region_2d(region, rv3d, pt_world)
        if not pt_2d: return None
        min_x = min(min_x, pt_2d.x)
        max_x = max(max_x, pt_2d.x)
        min_y = min(min_y, pt_2d.y)
        max_y = max(max_y, pt_2d.y)
        
    if (max_x - min_x) < 1e-4 or (max_y - min_y) < 1e-4: return None
    return min_x, min_y, max_x, max_y

def to_cv_pixel(u: float, v: float, res_x: float, res_y: float) -> Tuple[float, float]:
    return u * res_x, (1.0 - v) * res_y

def get_cv_camera_params(context: bpy.types.Context, cam_data: Any) -> Tuple[np.ndarray, np.ndarray, float, float]:
    reconstruction.sync_camera_format(context.scene)
    clip = cam_data.target_clip
    render = context.scene.render
    pct = render.resolution_percentage / 100.0
    res_x = max(1.0, render.resolution_x * pct)
    res_y = max(1.0, render.resolution_y * pct)
    
    if clip:
        clipcam = clip.tracking.camera
        focal = clipcam.focal_length_pixels
        camera_obj = context.scene.camera
        if cam_data.ui_mode == 'MATCHMOVE' and camera_obj and keyed_fcurves_for_path(camera_obj.data, "lens"):
            focal *= camera_obj.data.lens / max(1e-8, clipcam.focal_length)
        optcent = clipcam.principal if bpy.app.version < (3, 5, 0) else clipcam.principal_point_pixels
        optcent = list(optcent)
        if cam_data.ui_mode == 'MATCHMOVE' and camera_obj:
            cx, cy = principal_from_camera(camera_obj.data, *clip.size, clipcam.pixel_aspect)
            if keyed_fcurves_for_path(camera_obj.data, "shift_x"):
                optcent[0] = cx
            if keyed_fcurves_for_path(camera_obj.data, "shift_y"):
                optcent[1] = clip.size[1] - cy
            
        camintr = np.array([
            [focal, 0, optcent[0]],
            [0, focal * clipcam.pixel_aspect, clip.size[1] - optcent[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        
        k1 = clipcam.k1 if clipcam.distortion_model == 'POLYNOMIAL' else 0.0
        k2 = clipcam.k2 if clipcam.distortion_model == 'POLYNOMIAL' else 0.0
        k3 = clipcam.k3 if clipcam.distortion_model == 'POLYNOMIAL' else 0.0
        distcoef = np.array([k1, k2, 0, 0, k3], dtype=np.float64)
        return camintr, distcoef, float(clip.size[0]), float(clip.size[1])
    else:
        cam_ref = context.scene.camera.data
        aspect = render.pixel_aspect_x / render.pixel_aspect_y
        fx_scale, fy_scale, _, _ = projection_factors(cam_ref, res_x, res_y, aspect)
        fx, fy = cam_ref.lens * fx_scale, cam_ref.lens * fy_scale
        cx, cy = principal_from_camera(cam_ref, res_x, res_y, aspect)
        
        camintr = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        return camintr, np.zeros(5, dtype=np.float64), res_x, res_y

def sync_scene_camera_from_clip(context: bpy.types.Context, cam_data: Any) -> bool:
    clip = cam_data.target_clip
    camera_obj = context.scene.camera
    if not clip or not camera_obj or not camera_obj.data:
        return False
        
    trk_cam = clip.tracking.camera
    cam_ref = camera_obj.data
    res_x = max(1.0, float(clip.size[0]))
    res_y = max(1.0, float(clip.size[1]))
    optcent = trk_cam.principal if bpy.app.version < (3, 5, 0) else trk_cam.principal_point_pixels
    
    try:
        _, _, view_factor, _ = projection_factors(cam_ref, res_x, res_y, trk_cam.pixel_aspect)
        sensor = trk_cam.sensor_width * view_factor / res_x
        if cam_ref.sensor_fit == 'VERTICAL':
            cam_ref.sensor_height = sensor
        else:
            cam_ref.sensor_width = sensor
        cam_ref.lens = trk_cam.focal_length
        cam_ref.shift_x, cam_ref.shift_y = shift_from_principal(
            cam_ref, float(optcent[0]), res_y - float(optcent[1]), res_x, res_y, trk_cam.pixel_aspect)
        return True
    except Exception:
        return False

def sync_clip_camera_from_scene(context: bpy.types.Context, cam_data: Any) -> bool:
    clip = cam_data.target_clip
    camera_obj = context.scene.camera
    if not clip or not camera_obj or not camera_obj.data:
        return False
        
    trk_cam = clip.tracking.camera
    cam_ref = camera_obj.data
    try:
        res_x = max(1.0, float(clip.size[0]))
        res_y = max(1.0, float(clip.size[1]))
        aspect = context.scene.render.pixel_aspect_x / context.scene.render.pixel_aspect_y
        focal_factor, _, _, _ = projection_factors(cam_ref, res_x, res_y, aspect)
        # Movie Clip focal millimeters assume a horizontal sensor fit.
        trk_cam.sensor_width = res_x / focal_factor
        trk_cam.pixel_aspect = aspect
        trk_cam.focal_length = cam_ref.lens
        px, cy = principal_from_camera(cam_ref, res_x, res_y, aspect)
        py = res_y - cy
        if bpy.app.version < (3, 5, 0): 
            trk_cam.principal = [px, py]
        else: 
            trk_cam.principal_point_pixels = [px, py]
        return True
    except Exception:
        return False

def apply_lens_to_scene_and_clip(camera_obj: bpy.types.Object, clip: Any, lens_mm: float):
    if camera_obj and camera_obj.data:
        camera_obj.data.lens = float(lens_mm)
    if clip:
        try:
            clip.tracking.camera.focal_length = float(lens_mm)
        except Exception:
            pass

def _get_undistorted_2d_coords_cached(p2d: Vector, bounds: Tuple, camintr: np.ndarray, distcoef: np.ndarray, res_x: float, res_y: float) -> Optional[Vector]:
    if not bounds or p2d is None: return None
    bounds_width = max(1e-4, bounds[2] - bounds[0])
    bounds_height = max(1e-4, bounds[3] - bounds[1])
    
    px, py = to_cv_pixel(p2d.x, p2d.y, res_x, res_y)
    
    has_distortion = np.linalg.norm(distcoef) > 1e-8
    if HAS_OPENCV and has_distortion:
        pt_2d = np.array([[[px, py]]], dtype=np.float64)
        undist = cv2.undistortPoints(pt_2d, camintr, distcoef, P=camintr)
        px, py = undist[0][0][0], undist[0][0][1]
        
    u_undist = px / res_x
    v_undist = 1.0 - (py / res_y)
    return Vector((bounds[0] + u_undist * bounds_width, bounds[1] + v_undist * bounds_height))

def mouse_to_distorted_uv(context: bpy.types.Context, region_x: float, region_y: float, region=None, rv3d=None) -> Tuple[float, float]:
    if not region or not rv3d: 
        region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
    bounds = get_camera_frame_bounds(context, region, rv3d)
    if not bounds: return 0.5, 0.5
    
    bounds_width = max(1e-4, bounds[2] - bounds[0])
    bounds_height = max(1e-4, bounds[3] - bounds[1])
    u_undist = (region_x - bounds[0]) / bounds_width
    v_undist = (region_y - bounds[1]) / bounds_height
    
    cam_data = context.scene.camera.pinsolver_data
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    
    px_u = u_undist * res_x
    py_u = (1.0 - v_undist) * res_y
    
    has_distortion = np.linalg.norm(distcoef) > 1e-8
    if HAS_OPENCV and has_distortion:
        X_c = (px_u - camintr[0,2]) / camintr[0,0]
        Y_c = (py_u - camintr[1,2]) / camintr[1,1]
        pts_3d = np.array([[[X_c, Y_c, 1.0]]], dtype=np.float64)
        rvec = np.zeros((3,1), dtype=np.float64)
        tvec = np.zeros((3,1), dtype=np.float64)
        pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, camintr, distcoef)
        px_d, py_d = pts_2d[0][0][0], pts_2d[0][0][1]
    else:
        px_d, py_d = px_u, py_u
        
    return px_d / res_x, 1.0 - (py_d / res_y)

def get_pin_pixel_coords(context: bpy.types.Context, p2d: Vector, bounds=None, region=None, rv3d=None) -> Tuple[float, float]:
    if p2d is None: return None
    if bounds is None:
        if not region or not rv3d: region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
        bounds = get_camera_frame_bounds(context, region, rv3d)
        
    if bounds:
        bounds_width = bounds[2] - bounds[0]
        bounds_height = bounds[3] - bounds[1]
        return (bounds[0] + p2d.x * bounds_width, bounds[1] + p2d.y * bounds_height)
    return (p2d.x * (region.width if region else 100), p2d.y * (region.height if region else 100))

def get_track_marker_co(track: Any, marker: Any, cancel_offset: bool = True) -> Vector:
    co = Vector((marker.co[0], marker.co[1]))
    if cancel_offset:
        try:
            # Parent-offset trackers should solve from the parent point, not the shifted display point.
            offset = getattr(track, "offset", None)
            if offset is not None:
                co += Vector((offset[0], offset[1]))
        except Exception:
            pass
    return co

def get_pins(cam_data: Any, target_data: Any) -> Tuple[Any, int]:
    if not cam_data or not target_data: return [], 0
    if cam_data.ui_mode == 'LAYOUT':
        return target_data.layout_pins, target_data.layout_pin_idx
    elif cam_data.ui_mode == 'MATCHMOVE':
        return target_data.mm_pins, target_data.mm_pin_idx
    return [], 0

def set_pin_idx(cam_data: Any, target_data: Any, val: int):
    if not cam_data or not target_data: return
    if cam_data.ui_mode == 'LAYOUT':
        target_data.layout_pin_idx = val
    elif cam_data.ui_mode == 'MATCHMOVE':
        target_data.mm_pin_idx = val

def get_current_pin_pos_2d(context: bpy.types.Context, cam_data: Any, pin: Any) -> Optional[Vector]:
    if cam_data.ui_mode == 'MATCHMOVE' and pin.is_track_linked:
        clip = cam_data.target_clip
        if clip:
            try:
                idx = int(cam_data.tracking_object_idx)

                if idx < len(clip.tracking.objects):
                    tracks = clip.tracking.objects[idx].tracks
                    track = tracks.get(pin.track_name)

                    if track:
                        scn_f = context.scene.frame_current
                        c_f = scn_f - clip.frame_start + 1

                        marker = track.markers.find_frame(c_f)

                        if marker and not getattr(marker, 'mute', False):
                            return get_track_marker_co(track, marker)

            except Exception:
                pass

        return None

    return Vector(pin.pos_2d)

def get_closest_pin_item(context: bpy.types.Context, cam_data: Any, target_data: Any, mouse_pos_vec: Vector, region=None, rv3d=None, prefer_type: str = 'NONE') -> Tuple[int, str]:
    if not region or not rv3d: 
        region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
    closest_idx = -1
    closest_type = 'NONE'
    min_dist = PinSolverConfig.PIN_SELECTION_THRESHOLD_PX
    
    bounds = get_camera_frame_bounds(context, region, rv3d)
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    
    pins, active_idx = get_pins(cam_data, target_data)
    num_pins = len(pins)
    eval_order = [active_idx] + [i for i in range(num_pins) if i != active_idx] if 0 <= active_idx < num_pins else list(range(num_pins))

    for i in eval_order:
        pin = pins[i]
        
        is_active = pin.use_initial if cam_data.ui_mode == 'MATCHMOVE' else True
        if not is_active or not pin.has_valid_3d: continue
        
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        if prefer_type in {'NONE', '2D'} and p2d is not None:
            if cam_data.use_distortion_overlay:
                coord_2d_pin = _get_undistorted_2d_coords_cached(p2d, bounds, camintr, distcoef, res_x, res_y)
            else:
                px = get_pin_pixel_coords(context, p2d, bounds=bounds)
                coord_2d_pin = Vector(px) if px else None
                
            if coord_2d_pin:
                dist_2d = (mouse_pos_vec - coord_2d_pin).length
                if dist_2d < min_dist:
                    min_dist = dist_2d
                    closest_idx = i
                    closest_type = '2D'
                    
        if prefer_type in {'NONE', '3D'}:
            coord_3d_pin = location_3d_to_region_2d(region, rv3d, Vector(pin.pos_3d))
            if coord_3d_pin:
                dist_3d = (mouse_pos_vec - coord_3d_pin).length
                if dist_3d < min_dist:
                    min_dist = dist_3d
                    closest_idx = i
                    closest_type = '3D'
                
    return closest_idx, closest_type

def get_closest_pin_index(context: bpy.types.Context, cam_data: Any, target_data: Any, mouse_pos_vec: Vector, 
                          mode_filter: Optional[str] = None, is_tweak: bool = False,
                          region=None, rv3d=None, prefer_type: str = 'NONE') -> int:
    idx, _ = get_closest_pin_item(context, cam_data, target_data, mouse_pos_vec, region, rv3d, prefer_type)
    pins, _ = get_pins(cam_data, target_data)
    if idx != -1:
        if mode_filter == 'TWEAK' and not pins[idx].use_tweak: 
            return -1
    return idx

def get_active_target_data(context: bpy.types.Context) -> Tuple[Optional[Any], Optional[Any], Optional[bpy.types.Object]]:
    camera = context.scene.camera
    if not camera or not hasattr(camera, "pinsolver_data"): return None, None, None
    cam_data = camera.pinsolver_data
    if cam_data.solve_mode in {'CAMERA', 'PARENT'}: 
        return cam_data, cam_data, camera
    else: 
        if not cam_data.target_objects: return cam_data, None, None
        idx = cam_data.active_target_index
        if idx < 0 or idx >= len(cam_data.target_objects): return cam_data, None, None
        target_obj = cam_data.target_objects[idx].obj
        if not target_obj: return cam_data, None, None
        return cam_data, target_obj.pinsolver_data, target_obj

def update_distortion_model(self, context: bpy.types.Context) -> None:
    if self.target_clip and (self.calib_k1 or self.calib_k2 or self.calib_k3):
        self.target_clip.tracking.camera.distortion_model = 'POLYNOMIAL'

def update_reproj_errors(context: bpy.types.Context, cam_data: Any, target_data: Any, force_update: bool = False) -> None:
    pins, _ = get_pins(cam_data, target_data)
    
    if cam_data.ui_mode == 'MATCHMOVE' and not force_update:
        return

    if cam_data.is_tweak_mode:
        if cam_data.ui_mode == 'LAYOUT': target_data.layout_avg_error = -1.0
        else: target_data.mm_avg_error = -1.0
        for pin in pins: pin.reproj_error = -1.0
        return

    if cam_data.ui_mode == 'LAYOUT':
        cam_region, cam_rv3d = _get_active_camera_view(context)
        if not cam_region or not cam_rv3d: return
        bounds = get_camera_frame_bounds(context, cam_region, cam_rv3d)
        if not bounds: return
        
        camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
        total_error = 0.0
        valid_count = 0
        
        bw = max(1e-4, bounds[2] - bounds[0])
        bh = max(1e-4, bounds[3] - bounds[1])
        
        for pin in pins:
            is_active = True
            if not cam_data.is_edit_mode and not pin.use_initial: is_active = False
            p2d = get_current_pin_pos_2d(context, cam_data, pin)
            
            if not is_active or p2d is None or not pin.has_valid_3d:
                pin.reproj_error = -1.0
                continue
                
            c2d_3dpin = location_3d_to_region_2d(cam_region, cam_rv3d, Vector(pin.pos_3d))
            if cam_data.use_distortion_overlay:
                c2d_2dpin_display = _get_undistorted_2d_coords_cached(p2d, bounds, camintr, distcoef, res_x, res_y)
            else:
                px = get_pin_pixel_coords(context, p2d, bounds=bounds)
                c2d_2dpin_display = Vector(px) if px else None
            
            if c2d_3dpin and c2d_2dpin_display:
                err_vp_x = abs(c2d_3dpin.x - c2d_2dpin_display.x)
                err_vp_y = abs(c2d_3dpin.y - c2d_2dpin_display.y)
                err_img_x = (err_vp_x / bw) * res_x
                err_img_y = (err_vp_y / bh) * res_y
                err = np.sqrt(err_img_x**2 + err_img_y**2)
                
                pin.reproj_error = float(err)
                total_error += float(err)
                valid_count += 1
            else:
                pin.reproj_error = -1.0
                
        target_data.layout_avg_error = (total_error / valid_count) if valid_count > 0 else -1.0

    else:
        if not force_update: return
        context.view_layer.update()
        
        depsgraph = context.evaluated_depsgraph_get()
        camera = context.scene.camera
        if not camera: return
        eval_cam = camera.evaluated_get(depsgraph)
        cam_mat = eval_cam.matrix_world
        
        camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
        
        total_error = 0.0
        valid_count = 0
        
        if HAS_OPENCV:
            cam_loc, cam_rot, _ = cam_mat.decompose()
            cam_mat_unscaled = Matrix.LocRotScale(cam_loc, cam_rot, Vector((1.0, 1.0, 1.0)))
            
            R_bcam2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
            R_world2bcam = np.array(cam_mat_unscaled.to_3x3().transposed(), dtype=np.float64)
            R_world2cv = R_bcam2cv @ R_world2bcam
            
            rvec, _ = cv2.Rodrigues(R_world2cv)
            tvec = -R_world2cv @ np.array(cam_mat_unscaled.translation, dtype=np.float64)
            
            rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)

            obj_pts = []
            img_pts = []
            valid_pins_eval = []
            
            for pin in pins:
                if not pin.use_initial: 
                    pin.reproj_error = -1.0
                    continue 
                    
                p2d = get_current_pin_pos_2d(context, cam_data, pin)
                if p2d is None or not pin.has_valid_3d:
                    pin.reproj_error = -1.0
                    continue
                
                obj_pts.append(list(pin.pos_3d))
                px, py = to_cv_pixel(p2d.x, p2d.y, res_x, res_y)
                img_pts.append([px, py])
                valid_pins_eval.append(pin)
                
            if obj_pts:
                proj_pts, _ = cv2.projectPoints(np.array(obj_pts, dtype=np.float32), rvec, tvec, camintr, distcoef)
                for i, pin in enumerate(valid_pins_eval):
                    err_x = proj_pts[i][0][0] - img_pts[i][0]
                    err_y = proj_pts[i][0][1] - img_pts[i][1]
                    err = float(np.sqrt(err_x**2 + err_y**2))
                    pin.reproj_error = err
                    total_error += err
                    valid_count += 1
                    
        target_data.mm_avg_error = (total_error / valid_count) if valid_count > 0 else -1.0

def schedule_error_update():
    def delayed_update():
        ctx = bpy.context
        cam_data, target_data, _ = get_active_target_data(ctx)
        if cam_data and target_data:
            update_reproj_errors(ctx, cam_data, target_data, force_update=True)
            redraw_all_3d_views(ctx)
        return None
    bpy.app.timers.register(delayed_update, first_interval=0.05)

def safe_ray_cast(context: bpy.types.Context, origin: Vector, direction: Vector, snap_to_vertex: bool = False, include_points=True, depth_view=None, depth_point=None) -> Tuple[bool, Optional[Vector]]:
    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    if direction.length_squared < 1e-20:
        return False, None
    direction = direction.normalized()
    if include_points and depth_view is not None and pointcloud.has_points(context):
        depth_point = depth_pick.pick_view(context, *depth_view,
            context.scene.pinsolver_settings.pointcloud_circle_radius, snap_to_vertex, True)
    cur_origin = origin + direction * PinSolverConfig.RAYCAST_START_OFFSET 
    ray_origin = cur_origin.copy()
    
    for _ in range(PinSolverConfig.RAYCAST_MAX_RETRIES):
        hit, loc, normal, index, obj, matrix = scene.ray_cast(depsgraph, cur_origin, direction)
        if not hit:
            return (True, depth_point) if depth_point is not None else (False, None)
        if obj and obj.type in {'CAMERA', 'LIGHT', 'SPEAKER'}:
            cur_origin = loc + direction * 0.01
            continue
            
        if depth_point is not None:
            distance = (depth_point-ray_origin).dot(direction)
            if distance < (loc-ray_origin).dot(direction)-max(1e-5, abs(distance)*.0001):
                return True, depth_point
        if snap_to_vertex and obj and obj.type == 'MESH':
            loc = mesh_snap.snap_vertex(obj, depsgraph, matrix, index, loc, cur_origin, direction)
                
        return True, loc
    return False, None

def raycast_pin_from_current_camera(context: bpy.types.Context, cam_data: Any, pin: Any) -> Tuple[bool, Optional[Vector]]:
    camera_obj = context.scene.camera
    if not camera_obj or not camera_obj.data:
        return False, None
        
    p2d = get_current_pin_pos_2d(context, cam_data, pin)
    if p2d is None:
        return False, None
        
    depsgraph = context.evaluated_depsgraph_get()
    cam_pose = get_camera_unscaled_matrix(camera_obj, depsgraph)
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    return raycast_calibrated_camera(context,camera_obj,cam_pose,camintr,distcoef,res_x,res_y,p2d,
                                     require_surface=cam_data.ui_mode == 'MATCHMOVE')

def raycast_calibrated_camera(context, camera_obj, cam_pose, camintr, distcoef, res_x, res_y, p2d, require_surface=False):
    px, py = to_cv_pixel(p2d.x, p2d.y, res_x, res_y)
    
    if HAS_OPENCV and np.linalg.norm(distcoef) > 1e-8:
        pt = np.array([[[px, py]]], dtype=np.float64)
        undist = cv2.undistortPoints(pt, camintr, distcoef)
        x = float(undist[0][0][0])
        y = float(undist[0][0][1])
    else:
        x = (px - camintr[0, 2]) / max(1e-8, camintr[0, 0])
        y = (py - camintr[1, 2]) / max(1e-8, camintr[1, 1])
        
    ray_cv = Vector((x, y, 1.0)).normalized()
    R_bcam2cv = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    R_world2bcam = cam_pose.to_3x3().transposed()
    R_world2cv = R_bcam2cv @ R_world2bcam
    direction = (R_world2cv.transposed() @ ray_cv).normalized()
    point = None
    if pointcloud.has_points(context):
        scale = min(1.0, 2048/max(res_x, res_y))
        size = (max(1, round(res_x*scale)), max(1, round(res_y*scale)))
        near = max(.001, camera_obj.data.clip_start)
        far = max(camera_obj.data.clip_end, near+1)
        projection = Matrix(((2*camintr[0,0]/res_x,0,1-2*camintr[0,2]/res_x,0),
            (0,2*camintr[1,1]/res_y,2*camintr[1,2]/res_y-1,0),
            (0,0,-(far+near)/(far-near),-2*far*near/(far-near)),(0,0,-1,0)))
        mouse = ((x*camintr[0,0]+camintr[0,2])*size[0]/res_x,
            (res_y-y*camintr[1,1]-camintr[1,2])*size[1]/res_y)
        radius = min(size)*context.scene.pinsolver_settings.track_pick_radius/100.0
        pixel_filter = None
        if HAS_OPENCV and np.linalg.norm(distcoef) > 1e-8:
            image_radius = min(res_x,res_y)*context.scene.pinsolver_settings.track_pick_radius/100.0
            angles = np.linspace(0, 2*np.pi, 65)[:-1]
            boundary = np.column_stack((px+image_radius*np.cos(angles), py+image_radius*np.sin(angles)))
            boundary = cv2.undistortPoints(boundary.reshape(-1,1,2), camintr, distcoef, P=camintr).reshape(-1,2)
            boundary[:,0] *= size[0]/res_x
            boundary[:,1] = (res_y-boundary[:,1])*size[1]/res_y
            radius = float(np.max(np.linalg.norm(boundary-np.asarray(mouse), axis=1)))+2
            def pixel_filter(pixels):
                camera_points = np.column_stack(((pixels[:,0]*res_x/size[0]-camintr[0,2])/camintr[0,0],
                    ((res_y-pixels[:,1]*res_y/size[1])-camintr[1,2])/camintr[1,1], np.ones(len(pixels))))
                projected, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), camintr, distcoef)
                return np.linalg.norm(projected.reshape(-1,2)-np.array([px,py]), axis=1) <= image_radius
        point = depth_pick.pick_image(context, cam_pose.inverted(), projection, size, mouse, radius,
            surface=True, pixel_filter=pixel_filter, require_surface=require_surface)
    return safe_ray_cast(context, cam_pose.translation, direction, include_points=False, depth_point=point)

def get_track_objects(self, context):
    items = []
    if self.target_clip:
        for i, ob in enumerate(self.target_clip.tracking.objects):
            items.append((str(i), ob.name, ""))
    if not items:
        items.append(("0", "Camera", ""))
    return items

def set_pin_3d_provenance(pin: Any, auto_raycasted: bool, frame: int = -1, direction: int = 0) -> None:
    pin.is_auto_raycast_3d = bool(auto_raycasted)
    pin.auto_raycast_frame = int(frame) if auto_raycasted else -1
    pin.auto_raycast_direction = (1 if direction >= 0 else -1) if auto_raycasted else 0

# ==========================================
# 1. Data Structures & Settings
# ==========================================
WORKFLOW_MODES = [
    ('LAYOUT', "Layout", "Single frame static alignment"),
    ('MATCHMOVE', "Matchmove", "Animate target based on tracker data"),
    ('RECONSTRUCTION', "Reconstruct", "Recover cameras and 3D Pins from calibrated image Views"),
]
_active_tweak = None


@bpy.app.handlers.persistent
def sync_workflow_modes(scene=None, depsgraph=None):
    scenes = (scene,) if isinstance(scene, bpy.types.Scene) else getattr(bpy.data, 'scenes', ())
    for item in scenes:
        camera = item.camera
        if camera and camera.type == 'CAMERA':
            mode = camera.pinsolver_data.ui_mode
            if item.pinsolver_settings.empty_camera_mode != mode:
                item.pinsolver_settings.empty_camera_mode = mode


@bpy.app.handlers.persistent
def stop_tweak(*args):
    global _active_tweak
    if _active_tweak is not None:
        try:
            _active_tweak._clean(bpy.context)
        except ReferenceError:
            _active_tweak = None
            magnifier.clear('TWEAK')


@bpy.app.handlers.persistent
def reconcile_tweak_state(*args):
    camera = None
    if _active_tweak is not None:
        try:
            mode = _active_tweak
            if (not mode._source_view_valid() or mode._window.scene != mode._scene or
                    mode._scene.camera != mode._camera):
                stop_tweak()
            else:
                camera = mode._camera
                mode.dragging_idx = -1
        except ReferenceError:
            stop_tweak()
    for obj in getattr(bpy.data, 'objects', ()):
        expected = obj == camera
        if not expected and not obj.is_property_set('pinsolver_data'):
            continue
        if obj.pinsolver_data.is_tweak_mode != expected:
            obj.pinsolver_data.is_tweak_mode = expected


def update_workflow_mode(self, context):
    if context is not None and context.scene and context.scene.camera == self.id_data:
        context.scene.pinsolver_settings.empty_camera_mode = self.ui_mode


class PinSolverSettings(PropertyGroup):
    empty_camera_mode: EnumProperty(name="Workflow Mode", items=WORKFLOW_MODES, default='LAYOUT',
        description="Workflow shown when no scene camera is assigned")
    use_pin_magnifier: BoolProperty(name="Pin Magnifier", default=True, update=magnifier.settings_changed,
        description="Magnify while pressing or dragging a Pin; eyedroppers show magnification throughout picking")
    pin_magnifier_zoom: FloatProperty(name="Magnifier Zoom", default=3.0, min=1.5, max=8.0,
        update=magnifier.settings_changed, description="Magnification of the viewport image")
    pin_magnifier_size: IntProperty(name="Magnifier Size", default=180, min=96, max=384,
        update=magnifier.settings_changed, description="Diameter of the Pin magnifier in viewport pixels")
    sync_track_selection: BoolProperty(name="Sync Track Selection", default=True,
        description="Synchronize active Matchmove pins and Clip tracks while Show Pins is enabled; list clicks select one Clip track, Clip multi-selection is preserved when reading from Clip")
    force_vertex_snap: BoolProperty(name="Always Snap to Vertex", default=False,
        description="Snap to mesh vertices or the approximate center of displayed cloud points. Hold Alt for temporary snapping")
    cursor_new_pins: BoolProperty(name="Add Pins at 3D Cursor", default=False,
        description="Place new Layout pins added with the plus button at the 3D Cursor")
    pointcloud_circle_radius: IntProperty(name="Pick Circle", default=24, min=4, max=256,
        description="Screen radius in pixels; change with wheel or plus/minus while picking")
    track_pick_radius: FloatProperty(name="Track Radius (%)", default=1.0, min=0.05, max=10.0,
        description="Point cloud search radius as a percentage of the image's shorter side")
    show_track_pick_radius: BoolProperty(name="Show Track Circles", default=False,
        update=lambda self, context: redraw_all_3d_views(context))
    pin_radius: IntProperty(name="Pin Radius", default=6, min=1, max=20, description="Radius of the drawn pins (2D and 3D) in pixels")
    text_size: IntProperty(name="Text Size", default=14, min=8, max=32, description="Font size for the pin name labels")
    line_width: FloatProperty(name="Line Width", default=1.5, min=0.1, max=10.0, description="Thickness of the line connecting 2D and 3D pins")
    line_opacity: FloatProperty(name="Line Opacity", default=0.7, min=0.0, max=1.0, description="Opacity of the line connecting 2D and 3D pins")
    overlay_opacity: FloatProperty(name="Overlay Opacity", default=1.0, min=0.0, max=1.0, description="Overall opacity of the on-screen overlays (pins, lines, texts)")
    add_pin_offset: FloatProperty(name="Add Pin Offset", default=PinSolverConfig.DEFAULT_ADD_PIN_OFFSET, min=0.1, max=100.0, description="Distance in meters from the camera when a new pin is manually added")
    show_name_solve: BoolProperty(name="Show Pin Names (Solve)", default=True, description="Display pin names in normal solve mode")
    show_name_tweak: BoolProperty(name="Show Pin Names (Tweak)", default=False, description="Display pin names during interactive tweak mode")
    show_error_3d: BoolProperty(name="Show Error on 3D Pin", default=False, description="Display the reprojection error value next to the 3D pin")
    show_weight_3d: BoolProperty(name="Show Weight on 3D Pin", default=False, description="Display the weight value next to the 3D pin")
    
    text_use_custom_color: BoolProperty(name="Custom Text Color", default=False, description="Use a uniform color for all text labels instead of matching the pin color")
    text_color: FloatVectorProperty(name="Text Color", subtype='COLOR', size=4, default=(1.0, 1.0, 1.0, 1.0), min=0.0, max=1.0, description="Custom color for the pin labels")
    text_use_outline: BoolProperty(name="Text Outline", default=False, description="Draw an outline around text labels for better visibility")
    text_outline_color: FloatVectorProperty(name="Outline Color", subtype='COLOR', size=4, default=(0.0, 0.0, 0.0, 1.0), min=0.0, max=1.0, description="Color of the text outline")
    
    lock_camera_z: BoolProperty(name="Lock Camera Z (1-Pin)", default=True, description="1-Pin Solve: Keep the camera's absolute Z height unchanged")

class PinSolverPin(PropertyGroup):
    name: StringProperty(name="Name", default="Pin", description="Custom name for this pin")
    pos_3d: FloatVectorProperty(name="3D", size=3, default=(0.0, 0.0, 0.0), description="3D World Coordinate of the pin")
    has_valid_3d: BoolProperty(default=True, description="Indicates if this pin has been properly raycasted or placed in 3D space")
    pos_2d: FloatVectorProperty(name="2D", size=2, default=(0.5, 0.5), description="2D Viewport/Camera Coordinate (U,V) of the pin")
    color: FloatVectorProperty(name="Color", subtype='COLOR', size=4, default=(1.0, 0.2, 0.2, 1.0), min=0.0, max=1.0, description="Color code of the pin")
    use_initial: BoolProperty(name="Solve", default=True, description="Toggle pin participation and visibility")
    use_tweak: BoolProperty(name="Tweak", default=True, description="Include this pin in the Interactive Tweak calculation")
    weight: FloatProperty(name="Weight", default=0.0, min=0.0, max=1.0, subtype='FACTOR', description="Binding strength. 0.0 = Normal, 1.0 = Max Constraint")
    reproj_error: FloatProperty(name="Error", default=0.0, description="Current reprojection error distance in pixels")
    track_name: StringProperty(name="Track Name", default="")
    is_track_linked: BoolProperty(default=False)
    is_auto_raycast_3d: BoolProperty(default=False, options={'HIDDEN'})
    auto_raycast_frame: IntProperty(default=-1, options={'HIDDEN'})
    auto_raycast_direction: IntProperty(default=0, min=-1, max=1, options={'HIDDEN'})

class PinSolverTargetItem(PropertyGroup):
    obj: PointerProperty(type=bpy.types.Object, name="Object", description="Select the object to be aligned")

# ==========================================
# Draw Handler Management
# ==========================================
_draw_handle = None
_icp_draw_handle = None
_icp_runtime_state = {
    "original_source_matrix": None,
    "preview_source_matrix": None,
    "result_transform": None,
    "source_fingerprint": None,
    "target_fingerprint": None,
    "cancel_event": None,
    "owner_scene": None,
    "owner_source": None,
    "owner_target": None,
    "input_invalidated": False,
}
_icp_object_change_guard = False

def update_show_overlays(self, context):
    global _draw_handle
    if self.show_overlays:
        icp_data = getattr(context.scene, "pinsolver_icp", None)
        if icp_data and getattr(icp_data, "show_preview_overlay", False):
            icp_data.show_preview_overlay = False
        if _draw_handle is None:
            _draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_callback_overlay, (), 'WINDOW', 'POST_PIXEL')
    else:
        if _draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, 'WINDOW')
            _draw_handle = None

def update_icp_preview_overlay(self, context):
    global _icp_draw_handle
    if self.show_preview_overlay:
        camera = context.scene.camera
        if camera and hasattr(camera, "pinsolver_data") and camera.pinsolver_data.show_overlays:
            camera.pinsolver_data.show_overlays = False
        if _icp_draw_handle is None:
            _icp_draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_callback_icp_overlay, (), 'WINDOW', 'POST_VIEW')
    else:
        if _icp_draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(_icp_draw_handle, 'WINDOW')
            _icp_draw_handle = None

def update_icp_selected_object(self, context):
    if _icp_object_change_guard:
        return
    reset_icp_for_object_change(self, context)

def update_icp_quality_preset(self, context):
    if self.icp_quality_preset == 'CUSTOM':
        return
    presets = {
        'FAST': (1500, 3000, 20, 0.0005, 0.15, 2.0, 0.65, 2, 'AUTO', 0.30, 0.35),
        'BALANCED': (3500, 7000, 40, 0.0001, 0.1, 2.5, 0.75, 3, 'AUTO', 0.45, 0.50),
        'ACCURATE': (8000, 16000, 70, 0.00005, 0.05, 3.0, 0.80, 3, 'AUTO', 0.55, 0.55),
        'FINE': (6000, 11000, 55, 0.00002, 0.04, 3.5, 0.90, 3, 'AUTO', 0.70, 0.20),
    }
    values = presets.get(self.icp_quality_preset)
    if not values:
        return
    self.source_sample_count, self.target_sample_count, self.iterations, self.tolerance, self.max_correspondence_distance, self.rejection_scale, self.trim_fraction, self.pyramid_levels, self.icp_refinement_method, self.icp_tangent_weight, self.icp_coverage_balance = values

def get_sequence_frame_range(context, cam_data):
    if cam_data.use_custom_range:
        return min(cam_data.bake_start, cam_data.bake_end), max(cam_data.bake_start, cam_data.bake_end)
    if cam_data.bake_target == 'MARKERS':
        frames = [m.frame for m in context.scene.timeline_markers]
        if frames:
            return min(frames), max(frames)
    return context.scene.frame_start, context.scene.frame_end


def snapshot_range_boundaries(id_block, paths, start, end):
    snapshots = []
    for curve in action_fcurves_for_datablock(id_block):
        if curve.data_path not in paths or not curve.keyframe_points:
            continue
        keys = [(tuple(k.co), tuple(k.handle_left), tuple(k.handle_right),
                 k.interpolation, k.handle_left_type, k.handle_right_type)
                for k in curve.keyframe_points]
        guards = []
        for frame, left_side in ((start - 1, True), (end + 1, False)):
            outer_keys = [k for k in keys if k[0][0] <= frame] if left_side else [k for k in keys if k[0][0] >= frame]
            if not outer_keys:
                continue
            left = next((k for k in reversed(keys) if k[0][0] < frame), None)
            right = next((k for k in keys if k[0][0] > frame), None)
            existing = next((k for k in keys if k[0][0] == frame), None)
            if existing:
                guards.append((frame, existing[0][1], left_side, existing[1], existing[2], None, None, existing[3]))
            elif left and right and left[3] == 'BEZIER':
                p0, p1, p2, p3 = [np.array(p, dtype=float) for p in (left[0], left[2], right[1], right[0])]
                # Match Blender's horizontal handle clipping before subdividing.
                span = p3[0] - p0[0]
                handle_span = abs(p1[0]-p0[0]) + abs(p3[0]-p2[0])
                if handle_span > span:
                    p1 = p0 + (p1-p0) * span / handle_span
                    p2 = p3 + (p2-p3) * span / handle_span
                lo, hi = 0.0, 1.0
                for _ in range(50):
                    t = (lo+hi)/2
                    point = (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t*t*p2 + t**3*p3
                    if point[0] < frame:
                        lo = t
                    else:
                        hi = t
                a, b, c = (1-t)*p0+t*p1, (1-t)*p1+t*p2, (1-t)*p2+t*p3
                d, e = (1-t)*a+t*b, (1-t)*b+t*c
                point = (1-t)*d+t*e
                neighbor = (left[0][0], tuple(a)) if left_side else (right[0][0], tuple(c))
                guards.append((frame, float(point[1]), left_side, tuple(d), tuple(e), neighbor, left[3], 'BEZIER'))
            elif left and right and left[3] in {'LINEAR', 'CONSTANT'}:
                value = left[0][1] if left[3] == 'CONSTANT' else left[0][1] + (right[0][1]-left[0][1])*(frame-left[0][0])/(right[0][0]-left[0][0])
                guards.append((frame,value,left_side,None,None,None,left[3],left[3]))
            elif not left or not right:
                endpoint = keys[0] if not left else keys[-1]
                value = endpoint[0][1]
                if curve.extrapolation == 'LINEAR':
                    handle = endpoint[1] if not left else endpoint[2]
                    dx = handle[0]-endpoint[0][0]
                    if abs(dx) > 1e-8:
                        value += (frame-endpoint[0][0])*(handle[1]-endpoint[0][1])/dx
                guards.append((frame,value,left_side,None,None,None,None,'LINEAR'))
        snapshots.append((curve, keys, guards))
    return snapshots


def restore_range_boundaries(snapshots, start, end):
    for curve, originals, guards in snapshots:
        keys = {float(k.co.x): k for k in curve.keyframe_points}
        adjacent_frames = {guard[5][0] for guard in guards if guard[5]}
        for co, hl, hr, interpolation, lt, rt in originals:
            if start <= co[0] <= end or co[0] not in keys:
                continue
            key = keys[co[0]]
            key.co = co
            key.interpolation = interpolation
            # Freeze only handles changed by the newly inserted neighboring keys.
            if co[0] in adjacent_frames or (Vector(key.handle_left)-Vector(hl)).length > 1e-6:
                key.handle_left_type = 'FREE'
                key.handle_left = hl
            if co[0] in adjacent_frames or (Vector(key.handle_right)-Vector(hr)).length > 1e-6:
                key.handle_right_type = 'FREE'
                key.handle_right = hr
        for frame, value, left_side, hl, hr, neighbor, previous_interp, interpolation in guards:
            key = curve.keyframe_points.insert(frame,value,options={'FAST'})
            key.interpolation = interpolation
            key.handle_left_type = 'FREE' if left_side and hl else 'VECTOR'
            key.handle_right_type = 'FREE' if not left_side and hr else 'VECTOR'
            if left_side and hl:
                key.handle_left = hl
            if not left_side and hr:
                key.handle_right = hr
            if neighbor:
                adjacent = next(k for k in curve.keyframe_points if k.co.x == neighbor[0])
                if left_side:
                    adjacent.handle_right_type = 'FREE'
                    adjacent.handle_right = neighbor[1]
                else:
                    adjacent.handle_left_type = 'FREE'
                    adjacent.handle_left = neighbor[1]
            if left_side and previous_interp:
                previous = [k for k in curve.keyframe_points if k.co.x < frame]
                if previous:
                    max(previous,key=lambda k:k.co.x).interpolation = previous_interp
        curve.update()


def get_sequence_reference_frame(context, cam_data):
    if cam_data.use_reference_frame_lock:
        return cam_data.reference_frame
    start, end = get_sequence_frame_range(context, cam_data)
    return max(start, min(end, context.scene.frame_current))


def update_sequence_reference_lock(self, context):
    if self.use_reference_frame_lock:
        start, end = get_sequence_frame_range(context, self)
        self.reference_frame = max(start, min(end, context.scene.frame_current))


def update_sequence_range_preview(self, context):
    if self.use_custom_range and self.custom_range_use_preview:
        start, end = get_sequence_frame_range(context, self)
        context.scene.use_preview_range = True
        context.scene.frame_preview_start = start
        context.scene.frame_preview_end = end
        self.custom_range_preview_active = True
    elif self.custom_range_preview_active:
        context.scene.use_preview_range = False
        self.custom_range_preview_active = False


def update_sequence_custom_range(self, context):
    if self.use_custom_range and not self.is_property_set("bake_start") and not self.is_property_set("bake_end"):
        self.bake_start = context.scene.frame_start
        self.bake_end = context.scene.frame_end
    update_sequence_range_preview(self, context)


class PinSolverData(PropertyGroup):
    picking_state: EnumProperty(items=[('NONE', "", ""), ('PICK_2D', "", ""), ('PICK_3D', "", "")], default='NONE')
    picking_index: IntProperty(default=-1)
    last_error: StringProperty(default="")
    
    layout_avg_error: FloatProperty(name="Layout Error", default=-1.0)
    mm_avg_error: FloatProperty(name="Sequence Error", default=-1.0)
    
    show_overlays: BoolProperty(
        name="Show Pins", 
        default=False, 
        options={'SKIP_SAVE'}, 
        update=update_show_overlays, 
        description="Toggle the visibility of all pins and lines in the 3D Viewport"
    )
    use_distortion_overlay: BoolProperty(name="Undistort 2D Pins", default=True, description="Un-distorts 2D pins in the viewport to match the linear 3D pins perfectly")
    is_tweak_mode: BoolProperty(default=False)
    is_edit_mode: BoolProperty(default=False)
    
    use_planar_solve: BoolProperty(name="Planar Mode", default=False, description="Use IPPE algorithm for perfectly flat surfaces (requires 4+ pins)")
    
    ui_mode: EnumProperty(
        name="Workflow Mode",
        items=WORKFLOW_MODES,
        default='LAYOUT', update=update_workflow_mode
    )
    
    layout_pins: CollectionProperty(type=PinSolverPin)
    layout_pin_idx: IntProperty(name="Layout Pin", default=0, description="Select the active Layout Pin to view or edit its coordinates")
    mm_pins: CollectionProperty(type=PinSolverPin)
    mm_pin_idx: IntProperty(name="Matchmove Track", default=0, update=track_selection.update_pin_index,
        description="Select the active Matchmove track and synchronize its selection with the Movie Clip Editor")
    
    reference_frame: IntProperty(name="Reference Frame", default=1, description="The frame where 3D Pins are perfectly aligned to the scene")
    use_reference_frame_lock: BoolProperty(name="Lock Reference Frame", default=True,
        description="Keep the stored reference instead of using the current timeline frame", update=update_sequence_reference_lock)
    use_custom_range: BoolProperty(name="Custom Range", default=False, update=update_sequence_custom_range)
    custom_range_use_preview: BoolProperty(name="Preview Range", default=True,
        description="Display the Custom Range on the timeline", update=update_sequence_range_preview)
    custom_range_preview_active: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
    bake_start: IntProperty(name="In", default=1, update=update_sequence_range_preview)
    bake_end: IntProperty(name="Out", default=250, update=update_sequence_range_preview)
    bake_target: EnumProperty(
        name="Bake Range",
        items=[('SCENE', "Scene Range", "Bake using the scene's start and end frames"), 
               ('MARKERS', "Timeline Markers", "Bake only on frames that contain timeline markers")],
        default='SCENE'
    )
    sequence_motion_source: EnumProperty(
        name="Location Source",
        items=[
            ('PNP', "Solve Location", "Use PnP-derived camera location; optional filtering can repair and smooth the location path"),
            ('EXISTING', "Existing Location", "Keep the existing animated location and run a rotation-only solve from pins"),
            ('GUIDED', "Guided Location", "Use the existing animated camera location as a guide while still solving location from pins"),
            ('MARKER_REFS', "Timeline Markers", "Use timeline marker camera poses as fixed references while solving the scene range")
        ],
        default='PNP'
    )
    sequence_stabilize_mode: EnumProperty(
        name="Location Filter",
        items=[
            ('OFF', "Off", "Use direct PnP location and rotation without curve repair"),
            ('AUTO', "Smooth", "Robust PnP, location smoothing, and 7-frame camera/zoom refinement"),
            ('STRONG', "Hyper Smooth", "Stronger location smoothing and 15-frame camera/zoom refinement for difficult tracks")
        ],
        default='OFF'
    )
    sequence_location_filter_strength: FloatProperty(
        name="Location Strength",
        default=1.0,
        min=0.0,
        max=2.0,
        soft_min=0.0,
        soft_max=2.0,
        subtype='FACTOR',
        description="Increase curve repair and final location smoothing after refinement"
    )
    sequence_guided_location_strength: FloatProperty(
        name="Guide Strength",
        default=1.0,
        min=0.0,
        max=2.0,
        soft_min=0.0,
        soft_max=2.0,
        subtype='FACTOR',
        description="Adjust how strongly Guided Location follows the existing camera location curve"
    )
    sequence_auto_raycast_new_tracks: BoolProperty(
        name="Auto Raycast New Tracks",
        default=False,
        description="During sequence bake, raycast newly active trackers after their first solved frame so they can join later frames"
    )
    sequence_roll_smoothing: EnumProperty(
        name="Roll Smoothing",
        items=[
            ('OFF', "Off", "Keep solved roll as-is"),
            ('SMOOTH', "Smooth", "Smooth camera roll while keeping the solved viewing direction"),
            ('HYPER', "Hyper Smooth", "Apply stronger camera roll smoothing for one-sided tracker layouts")
        ],
        default='OFF'
    )
    sequence_roll_smoothing_strength: FloatProperty(
        name="Roll Strength",
        default=1.0,
        min=0.0,
        max=2.0,
        soft_min=0.0,
        soft_max=2.0,
        subtype='FACTOR',
        description="Adjust the strength of the selected roll smoothing mode"
    )
    
    solve_mode: EnumProperty(
        name="Solve Target",
        items=[
            ('CAMERA', "Camera", "Align the Camera itself"), 
            ('PARENT', "Parent", "Align the Parent object of the Camera"), 
            ('OBJECT', "Object", "Align a selected target Object to the Camera")
        ],
        description="Select which object will be transformed by the solver"
    )
    target_objects: CollectionProperty(type=PinSolverTargetItem)
    active_target_index: IntProperty(name="Target Object", default=0,
        description="Select the active target object whose Layout Pins and alignment settings are shown")
    
    show_pin_details: BoolProperty(name="Manual Coordinates", default=False, description="Expand to manually edit 2D and 3D coordinates") 
    show_sequence_options: BoolProperty(name="Options", default=True, description="Expand sequence solver options")
    show_calibration: BoolProperty(name="Lens Calibration", default=False, description="Expand Lens Calibration settings") 
    show_settings: BoolProperty(name="PinSolver Settings", default=False, description="Expand to change appearance and behaviors") 
    
    pin_disp_focal: BoolProperty(name="Pin Focal Length", default=False, description="Keep this setting visible even when the panel is collapsed")
    pin_disp_center: BoolProperty(name="Pin Optical Center", default=False, description="Keep this setting visible even when the panel is collapsed")
    pin_disp_dist: BoolProperty(name="Pin Distortion", default=False, description="Keep this setting visible even when the panel is collapsed")
    
    target_clip: PointerProperty(type=bpy.types.MovieClip, name="Target Clip", description="Select a Movie Clip to sync with trackers and lens parameters")
    tracking_object_idx: EnumProperty(name="Track Layer", items=get_track_objects, description="Select the tracking object layer from the Movie Clip")
    
    calib_focal_length: BoolProperty(name="Focal Length", default=False, description="Allow the solver to estimate and modify the Focal Length")
    calib_optical_center: BoolProperty(name="Optical Center", default=False, description="Allow the solver to estimate and modify the Optical Center (Camera Shift)")
    calib_k1: BoolProperty(name="K1", default=False, update=update_distortion_model, description="Allow the solver to estimate K1 (Radial Distortion)")
    calib_k2: BoolProperty(name="K2", default=False, update=update_distortion_model, description="Allow the solver to estimate K2 (Radial Distortion)")
    calib_k3: BoolProperty(name="K3", default=False, update=update_distortion_model, description="Allow the solver to estimate K3 (Radial Distortion)")
    dummy_k: FloatProperty(default=0.0)
    
    calib_animation_mode: EnumProperty(
        name="Lens Animation",
        items=[('STATIC', "Static Lens", "Calculate single optimal lens for all frames without keyframing"), 
               ('ZOOM', "Zooming Lens", "Lock Base Params and calculate dynamic Focal Length per frame")],
        default='STATIC'
    )
    calib_static_method: EnumProperty(
        name="Base Params",
        items=[('AVERAGE', "Average All Frames", "Calculate average intrinsics across bake range"), 
               ('MEDIAN', "Median All Frames", "Calculate median intrinsics across bake range")],
        default='MEDIAN'
    )
    use_dynamic_zoom: BoolProperty(name="Zooming", default=True, description="Keyframe this to toggle between Static lens and Dynamic Zoom per frame")

class PinSolverICPPin(PropertyGroup):
    name: StringProperty(name="Name", default="Align Pin")
    source_pos_3d: FloatVectorProperty(name="Source", size=3, default=(0.0, 0.0, 0.0), description="Source object correspondence point in world space")
    target_pos_3d: FloatVectorProperty(name="Target", size=3, default=(0.0, 0.0, 0.0), description="Target object correspondence point in world space")
    source_pos_local: FloatVectorProperty(name="Source Local", size=3, default=(0.0, 0.0, 0.0), options={'HIDDEN'})
    target_pos_local: FloatVectorProperty(name="Target Local", size=3, default=(0.0, 0.0, 0.0), options={'HIDDEN'})
    color: FloatVectorProperty(name="Color", subtype='COLOR', size=4, default=(1.0, 0.2, 0.2, 1.0), min=0.0, max=1.0, description="Color for this ICP alignment pin pair")
    has_source: BoolProperty(name="Source Set", default=False)
    has_target: BoolProperty(name="Target Set", default=False)
    has_source_local: BoolProperty(default=False, options={'HIDDEN'})
    has_target_local: BoolProperty(default=False, options={'HIDDEN'})

class PinSolverICPSettings(PropertyGroup):
    source_object: PointerProperty(type=bpy.types.Object, name="Source", description="Mesh object to align", update=update_icp_selected_object)
    target_object: PointerProperty(type=bpy.types.Object, name="Target", description="Mesh object to align the source to", update=update_icp_selected_object)
    alignment_pins: CollectionProperty(type=PinSolverICPPin)
    alignment_pin_idx: IntProperty(name="Alignment Pin", default=0,
        description="Select the active Source/Target Pin pair for Pin Align")
    alignment_pick_role: EnumProperty(
        items=[('NONE', "None", ""), ('SOURCE', "Source", ""), ('TARGET', "Target", "")],
        default='NONE',
        options={'SKIP_SAVE'}
    )
    alignment_pick_index: IntProperty(default=-1, options={'SKIP_SAVE'})
    alignment_continuous: BoolProperty(default=False, options={'SKIP_SAVE'})
    use_icp_scale_correction: BoolProperty(
        name="Pin Scale",
        default=False,
        description="Estimate uniform scale from Alignment Pins before ICP refinement"
    )
    use_icp_scale_refinement: BoolProperty(
        name="ICP Scale",
        default=False,
        description="Allow ICP refinement to estimate uniform scale in addition to rotation and translation"
    )
    show_icp_pin_coordinates: BoolProperty(name="Pin Coordinates", default=False, description="Show numeric ICP alignment pin coordinates")
    show_icp_advanced: BoolProperty(name="Advanced", default=False, description="Show detailed ICP geometry and solver settings")
    icp_quality_preset: EnumProperty(
        name="Quality",
        items=[
            ('AUTO', "Auto", "Choose samples and correspondence distance from the selected meshes"),
            ('FAST', "Fast", "Lower sample counts for quick previews"),
            ('BALANCED', "Balanced", "Default quality and speed"),
            ('ACCURATE', "Accurate", "Higher sample counts and iterations"),
            ('FINE', "Fine", "Tighter final alignment for identical or very similar meshes"),
            ('CUSTOM', "Custom", "Use the Advanced settings directly")
        ],
        default='AUTO',
        update=update_icp_quality_preset
    )
    
    use_evaluated_source: BoolProperty(name="Evaluated Source", default=True, description="Use source mesh after modifiers")
    use_evaluated_target: BoolProperty(name="Evaluated Target", default=True, description="Use target mesh after modifiers")
    source_mask_mode: EnumProperty(
        name="Source Mask",
        items=[
            ('OFF', "Off", "Use the whole Source mesh"),
            ('SELECTED_FACES', "Selected Faces", "Use only selected Source faces"),
            ('SELECTED_VERTICES', "Selected Vertices", "Use only Source faces whose vertices are all selected"),
            ('VERTEX_GROUP', "Vertex Group", "Use only Source faces whose vertices are all in the selected Vertex Group")
        ],
        default='OFF'
    )
    source_vertex_group_name: StringProperty(name="Source Vertex Group", default="", description="Vertex Group used as the Source ICP mask")
    target_selected_faces_only: BoolProperty(name="Target Selected Faces", default=False, description="Use only selected target faces")
    
    source_sample_count: IntProperty(name="Source Samples", default=5000, min=100, max=200000)
    target_sample_count: IntProperty(name="Target Samples", default=10000, min=100, max=300000)
    random_seed: IntProperty(name="Seed", default=0, min=0)
    
    iterations: IntProperty(name="Iterations", default=40, min=1, max=500)
    tolerance: FloatProperty(name="Tolerance", default=0.0001, min=1e-8, precision=6)
    use_max_correspondence_distance: BoolProperty(name="Use Max Distance", default=True)
    max_correspondence_distance: FloatProperty(name="Max Distance", default=0.1, min=1e-8, subtype='DISTANCE')
    rejection_scale: FloatProperty(name="Outlier Rejection", default=2.5, min=0.0, max=20.0)
    icp_refinement_method: EnumProperty(
        name="Refinement",
        items=[
            ('AUTO', "Auto", "Use point-to-point ICP first, then hybrid surface refinement when target normals are available"),
            ('POINT_TO_POINT', "Point-to-Point", "Use point-to-point ICP only"),
            ('POINT_TO_PLANE', "Point-to-Plane", "Use hybrid point-to-plane refinement on the final ICP stage")
        ],
        default='AUTO'
    )
    icp_tangent_weight: FloatProperty(
        name="Surface Lock",
        default=0.45,
        min=0.0,
        max=2.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype='FACTOR',
        description="Strength of tangential surface matching during point-to-plane refinement"
    )
    icp_coverage_balance: FloatProperty(
        name="Coverage Balance",
        default=0.50,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype='FACTOR',
        description="Prefer correspondences spread across the common target area instead of letting one local patch dominate"
    )
    trim_fraction: FloatProperty(
        name="Overlap",
        default=0.75,
        min=0.05,
        max=1.0,
        soft_min=0.2,
        soft_max=1.0,
        subtype='FACTOR',
        description="Keep only the closest correspondence fraction each ICP iteration to reduce pull from non-overlapping areas"
    )
    pyramid_levels: IntProperty(
        name="Coarse Levels",
        default=3,
        min=1,
        max=3,
        description="Run ICP from coarse samples to finer samples for faster convergence on large meshes"
    )
    icp_pin_radius: IntProperty(name="Pin Radius", default=6, min=1, max=30, description="Radius of ICP alignment pins")
    icp_active_pin_radius: IntProperty(name="Active Pin Radius", default=9, min=1, max=40, description="Radius of the active ICP alignment pin")
    icp_line_width: FloatProperty(name="Line Width", default=1.5, min=0.1, max=10.0, description="Width of ICP alignment pin connection lines")
    icp_line_opacity: FloatProperty(name="Line Opacity", default=0.7, min=0.0, max=1.0, description="Opacity of ICP alignment pin connection lines")
    
    show_preview_overlay: BoolProperty(
        name="Show ICP Preview",
        default=False,
        options={'SKIP_SAVE'},
        update=update_icp_preview_overlay,
        description="Show Alignment Pins; enabling this disables the main PinSolver overlay"
    )
    has_preview: BoolProperty(default=False, options={'SKIP_SAVE'})
    result_status: EnumProperty(
        name="Status",
        items=[
            ('NONE', "None", ""),
            ('RUNNING', "Running", ""),
            ('PREVIEW', "Preview", ""),
            ('WARNING', "Warning", ""),
            ('APPLIED', "Applied", ""),
            ('REVERTED', "Reverted", ""),
            ('CANCELLED', "Cancelled", ""),
            ('ERROR', "Error", "")
        ],
        default='NONE',
        options={'SKIP_SAVE'}
    )
    result_message: StringProperty(name="Message", default="", options={'SKIP_SAVE'})
    result_residual: FloatProperty(name="Residual", default=-1.0, precision=6, options={'SKIP_SAVE'})
    result_translation: FloatProperty(name="Translation", default=0.0, subtype='DISTANCE', precision=5, options={'SKIP_SAVE'})
    result_rotation_degrees: FloatProperty(name="Rotation", default=0.0, precision=4, options={'SKIP_SAVE'})
    result_source_points: IntProperty(name="Source Points", default=0, options={'SKIP_SAVE'})
    result_target_points: IntProperty(name="Target Points", default=0, options={'SKIP_SAVE'})
    result_elapsed_seconds: FloatProperty(name="Time", default=-1.0, precision=3, options={'SKIP_SAVE'})
    result_confidence: FloatProperty(name="Confidence", default=-1.0, min=-1.0, max=1.0, precision=3, options={'SKIP_SAVE'})
    result_overlap_ratio: FloatProperty(name="Overlap", default=0.0, min=0.0, max=1.0, precision=3, options={'SKIP_SAVE'})
    result_p95_residual: FloatProperty(name="P95 Residual", default=-1.0, precision=6, options={'SKIP_SAVE'})
    result_coverage_ratio: FloatProperty(name="Coverage", default=0.0, min=0.0, max=1.0, precision=3, options={'SKIP_SAVE'})
    is_icp_running: BoolProperty(default=False, options={'SKIP_SAVE'})

# ==========================================
# 2. Core Solver Logic
# ==========================================
def _solve_single_pin(context: bpy.types.Context, cam_mat_unscaled: Matrix, pin: Any, p2d: Vector, region: Any, rv3d: Any) -> Tuple[bool, Optional[Matrix], str]:
    C_old = cam_mat_unscaled.translation
    P = Vector(pin.pos_3d)

    cam_data = context.scene.camera.pinsolver_data
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    settings = context.scene.pinsolver_settings

    if cam_data.ui_mode == 'LAYOUT':
        F_vec = cam_mat_unscaled.to_3x3() @ Vector((0, 0, -1))
        bounds = get_camera_frame_bounds(context, region, rv3d)
        coord_2d_pin = _get_undistorted_2d_coords_cached(p2d, bounds, camintr, distcoef, res_x, res_y)
        if not coord_2d_pin: return False, None, "Undistort failed"

        origin = region_2d_to_origin_3d(region, rv3d, (coord_2d_pin.x, coord_2d_pin.y))
        direction = region_2d_to_vector_3d(region, rv3d, (coord_2d_pin.x, coord_2d_pin.y))
        if not origin or not direction: return False, None, "Ray generation failed"
        
    else:
        px, py = to_cv_pixel(p2d.x, p2d.y, res_x, res_y)
        has_distortion = np.linalg.norm(distcoef) > 1e-8
        if HAS_OPENCV and has_distortion:
            pt_2d = np.array([[[px, py]]], dtype=np.float64)
            undist = cv2.undistortPoints(pt_2d, camintr, distcoef, P=camintr)
            px_u, py_u = undist[0][0][0], undist[0][0][1]
        else:
            px_u, py_u = px, py

        fx, fy = camintr[0,0], camintr[1,1]
        cx, cy = camintr[0,2], camintr[1,2]
        
        X_c = (px_u - cx) / fx
        Y_c = (py_u - cy) / fy
        Z_c = 1.0
        D_c = Vector((X_c, Y_c, Z_c)).normalized()
        
        R_bcam2cv = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
        R_world2bcam = cam_mat_unscaled.to_3x3().transposed()
        R_world2cv = R_bcam2cv @ R_world2bcam
        R_cv2world = R_world2cv.transposed()
        
        direction = R_cv2world @ D_c
        F_vec = R_cv2world @ Vector((0, 0, 1))
        origin = C_old

    if settings.lock_camera_z and not cam_data.is_tweak_mode and abs(direction.z) > 1e-6:
        t = (P.z - C_old.z) / direction.z
        if t <= 0.0: t = abs(t)
        if t < 1e-4: t = 1.0
        C_new = P - t * direction
        delta_C = C_new - C_old
    else:
        denom = direction.dot(F_vec)
        if abs(denom) < 1e-6: return False, None, "Invalid angle"
        t = (P - origin).dot(F_vec) / denom
        
        if t <= 0.0: t = abs(t)
        if t < 1e-4: t = 1.0
        
        I = origin + t * direction
        delta_C = P - I
    
    relative_limit = max(100.0, (P - C_old).length * 100.0)
    if delta_C.length > relative_limit: return False, None, "Distance too large"
    
    new_mat = cam_mat_unscaled.copy()
    new_mat.translation += delta_C
    return True, new_mat, ""

def _prep_multi_pin_data(valid_pins: List[Any], valid_p2ds: List[Vector], res_x: float, res_y: float, cam_mat_unscaled: Matrix, camintr: np.ndarray, distcoef: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    R_bcam2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    R_world2bcam = np.array(cam_mat_unscaled.to_3x3().transposed(), dtype=np.float64)
    R_world2cv = R_bcam2cv @ R_world2bcam
    rvec_guess, _ = cv2.Rodrigues(R_world2cv)
    tvec_guess = -R_world2cv @ np.array(cam_mat_unscaled.translation, dtype=np.float64)
    
    rvec_guess = np.array(rvec_guess, dtype=np.float64).reshape(3, 1)
    tvec_guess = np.array(tvec_guess, dtype=np.float64).reshape(3, 1)

    solve_obj_pts = []
    solve_img_pts = []
    
    for p, p2d in zip(valid_pins, valid_p2ds):
        pixel_x, pixel_y = to_cv_pixel(p2d.x, p2d.y, res_x, res_y)
        w_int = reprojection.pin_importance(p.weight)
            
        for _ in range(w_int):
            solve_obj_pts.append(list(p.pos_3d))
            solve_img_pts.append([pixel_x, pixel_y])

    if len(valid_pins) == 2:
        cam_right = cam_mat_unscaled.to_3x3() @ Vector((1, 0, 0))
        cam_up = cam_mat_unscaled.to_3x3() @ Vector((0, 1, 0))
        P1 = Vector(valid_pins[0].pos_3d)
        dist = max(0.1, (P1 - cam_mat_unscaled.translation).length * 0.2)
        P3_3d = P1 + cam_right * dist
        P4_3d = P1 + cam_up * dist
        
        virt_3d = np.array([list(P3_3d), list(P4_3d)], dtype=np.float64)
        virt_2d, _ = cv2.projectPoints(virt_3d, rvec_guess, tvec_guess, camintr, distcoef)
        solve_obj_pts.extend([list(P3_3d), list(P4_3d)])
        solve_img_pts.extend([list(virt_2d[0][0]), list(virt_2d[1][0])])

    obj_pts = np.ascontiguousarray(solve_obj_pts, dtype=np.float32)
    img_pts = np.ascontiguousarray(solve_img_pts, dtype=np.float32)
    
    return obj_pts, img_pts, rvec_guess, tvec_guess

def _calibrate_lens(cam_data: Any, valid_p2ds: List[Vector], valid_pins: List[Any], res_x: float, res_y: float, camintr: np.ndarray, distcoef: np.ndarray, target_mode: str, camera_obj: bpy.types.Object, apply_to_blender: bool = True, zoom_base_intrinsics: np.ndarray = None, zoom_base_distcoef: np.ndarray = None, initial_pose_matrix: Optional[Matrix] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, str]:
    if len(valid_pins) < PinSolverConfig.MIN_PINS_FOR_CALIBRATION:
        return camintr, distcoef, None, None, False, f"Calib Skipped: Need {PinSolverConfig.MIN_PINS_FOR_CALIBRATION}+ points"

    if initial_pose_matrix is not None and zoom_base_intrinsics is not None and not apply_to_blender:
        rotation = np.diag((1.0, -1.0, -1.0)) @ np.asarray(initial_pose_matrix.to_3x3().transposed())
        rvec = cv2.Rodrigues(rotation)[0]
        tvec = -rotation @ np.asarray(initial_pose_matrix.translation)
        try:
            matrix, rvec, tvec = refine_zoom_intrinsics(
                [tuple(p.pos_3d) for p in valid_pins],
                [(p.x*res_x, (1-p.y)*res_y) for p in valid_p2ds],
                zoom_base_intrinsics, zoom_base_distcoef, rvec, tvec,
                cam_data.calib_focal_length, cam_data.calib_optical_center,
                point_weights=[reprojection.pin_importance(p.weight) for p in valid_pins],
                robust_scale=reprojection.pixel_scale(res_x,res_y) if use_matchmove_refinement(cam_data) else None)
            return matrix, zoom_base_distcoef.copy(), rvec, tvec, True, ""
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            return camintr, distcoef, None, None, False, "Zoom calibration could not refine the previous pose"

    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO
    
    if zoom_base_intrinsics is not None and zoom_base_distcoef is not None:
        camintr = zoom_base_intrinsics.copy()
        distcoef_guess = zoom_base_distcoef.copy()
        if not cam_data.calib_focal_length: flags |= cv2.CALIB_FIX_FOCAL_LENGTH
        if not cam_data.calib_optical_center: flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6
    else:
        if not cam_data.calib_focal_length: flags |= cv2.CALIB_FIX_FOCAL_LENGTH
        if not cam_data.calib_optical_center: flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        if not cam_data.calib_k1: flags |= cv2.CALIB_FIX_K1
        if not cam_data.calib_k2: flags |= cv2.CALIB_FIX_K2
        if not cam_data.calib_k3: flags |= cv2.CALIB_FIX_K3
        distcoef_guess = distcoef.copy() if target_mode == 'tweak' else np.zeros(5, dtype=np.float64)

    calib_obj = np.array([list(p.pos_3d) for p in valid_pins], dtype=np.float32)
    calib_img = np.array([[p2d.x * res_x, (1.0 - p2d.y) * res_y] for p2d in valid_p2ds], dtype=np.float32)
    
    try:
        ret, mtx, dist_calib, rvecs, tvecs = cv2.calibrateCamera(
            [calib_obj], [calib_img], (int(res_x), int(res_y)), camintr.copy(), distcoef_guess, flags=flags)
        
        camintr_new = mtx
        distcoef_new = dist_calib.flatten()
        rvec_calib = np.array(rvecs[0], dtype=np.float64).reshape(3, 1)
        tvec_calib = np.array(tvecs[0], dtype=np.float64).reshape(3, 1)
        
        if apply_to_blender:
            cam_data_ref = camera_obj.data
            if cam_data.target_clip:
                trk_cam = cam_data.target_clip.tracking.camera
                if cam_data.calib_focal_length:
                    trk_cam.focal_length_pixels = float(camintr_new[0, 0])
                    camera_obj.data.lens = trk_cam.focal_length
                if cam_data.calib_optical_center:
                    cx_cv = float(camintr_new[0, 2])
                    cy_cv = float(camintr_new[1, 2])
                    px = cx_cv
                    py = res_y - cy_cv
                    if bpy.app.version < (3, 5, 0): trk_cam.principal = [px, py]
                    else: trk_cam.principal_point_pixels = [px, py]
                    cam_data_ref.shift_x, cam_data_ref.shift_y = shift_from_principal(
                        cam_data_ref, cx_cv, cy_cv, res_x, res_y, trk_cam.pixel_aspect)
                if cam_data.calib_k1 and zoom_base_intrinsics is None: trk_cam.k1 = float(distcoef_new[0])
                if cam_data.calib_k2 and zoom_base_intrinsics is None: trk_cam.k2 = float(distcoef_new[1])
                if cam_data.calib_k3 and zoom_base_intrinsics is None: trk_cam.k3 = float(distcoef_new[4])
            else:
                aspect = float(camintr[1, 1] / camintr[0, 0])
                focal_factor, _, _, _ = projection_factors(cam_data_ref, res_x, res_y, aspect)
                if cam_data.calib_focal_length:
                    cam_data_ref.lens = float(camintr_new[0, 0]) / focal_factor
                if cam_data.calib_optical_center:
                    cx = float(camintr_new[0, 2])
                    cy = float(camintr_new[1, 2])
                    cam_data_ref.shift_x, cam_data_ref.shift_y = shift_from_principal(
                        cam_data_ref, cx, cy, res_x, res_y, aspect)
                
        return camintr_new, distcoef_new, rvec_calib, tvec_calib, True, ""
        
    except cv2.error as e:
        return camintr, distcoef, None, None, False, f"Calib Error: {str(e).splitlines()[0][:40]}"
    except Exception as e:
        traceback.print_exc()
        return camintr, distcoef, None, None, False, f"Unexpected Calib Error: {type(e).__name__}"

def _estimate_pose(obj_pts: np.ndarray, img_pts: np.ndarray, camintr: np.ndarray, distcoef: np.ndarray, rvec_guess: np.ndarray, tvec_guess: np.ndarray, use_guess: bool, fallback_rvec: np.ndarray = None, fallback_tvec: np.ndarray = None, use_planar: bool = False, allow_global_fallback: bool = True) -> Tuple[bool, Optional[Matrix], str]:
    pnp_success = False
    rvec_out = np.copy(rvec_guess)
    tvec_out = np.copy(tvec_guess)
    error_msg = ""
    
    if use_guess:
        try:
            pnp_success, rvec_out, tvec_out = cv2.solvePnP(
                obj_pts, img_pts, camintr, distcoef, 
                rvec=rvec_out, tvec=tvec_out, 
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if pnp_success and hasattr(cv2, 'solvePnPRefineLM'):
                rvec_out, tvec_out = cv2.solvePnPRefineLM(obj_pts, img_pts, camintr, distcoef, rvec_out, tvec_out)
        except cv2.error as e:
            error_msg = f"Guided PnP Error: {str(e).splitlines()[0][:40]}"
            pnp_success = False
        except Exception as e:
            error_msg = f"Unexpected Guided Error: {type(e).__name__}"
            pnp_success = False

    if not pnp_success and allow_global_fallback:
        if use_planar and hasattr(cv2, 'SOLVEPNP_IPPE') and len(obj_pts) >= 4:
            try:
                pnp_success, rvec_out, tvec_out = cv2.solvePnP(
                    obj_pts, img_pts, camintr, distcoef, flags=cv2.SOLVEPNP_IPPE)
            except cv2.error as e:
                error_msg = f"Planar PnP Error: {str(e).splitlines()[0][:40]}"
            except Exception as e:
                error_msg = f"Unexpected Planar Error: {type(e).__name__}"
                
        if not use_guess or not pnp_success:
            try:
                pnp_success, rvec_out, tvec_out = cv2.solvePnP(
                    obj_pts, img_pts, camintr, distcoef, flags=cv2.SOLVEPNP_SQPNP)
            except cv2.error as e:
                error_msg = f"PnP Error: {str(e).splitlines()[0][:40]}"
            except Exception as e:
                error_msg = f"Unexpected PnP Error: {type(e).__name__}"

    if not pnp_success:
        if use_planar and len(obj_pts) < 4:
            error_msg = "Planar Mode requires 4+ pins"
            
        if fallback_rvec is not None and fallback_tvec is not None:
            rvec_out = fallback_rvec
            tvec_out = fallback_tvec
        else:
            return False, None, error_msg or "PnP Failed"

    rvec_out = np.asarray(rvec_out, dtype=np.float64).reshape(3, 1)
    tvec_out = np.asarray(tvec_out, dtype=np.float64).reshape(3, 1)

    R_inv = cv2.Rodrigues(rvec_out)[0].T
    cam_pos = (-np.dot(R_inv, tvec_out)).flatten()

    if not np.isfinite(cam_pos).all() or np.linalg.norm(cam_pos) > 1e6:
        return False, None, "Invalid Matrix Result"

    R_blender = np.dot(R_inv, np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64))
    mat_loc = Matrix.Translation(Vector((cam_pos[0], cam_pos[1], cam_pos[2])))
    return True, mat_loc @ Matrix(R_blender).to_4x4(), ""

def opencv_pose_to_blender_matrix(rvec: np.ndarray, tvec: np.ndarray) -> Optional[Matrix]:
    try:
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        R_inv = cv2.Rodrigues(rvec)[0].T
        cam_pos = (-np.dot(R_inv, tvec)).flatten()
        if not np.isfinite(cam_pos).all() or np.linalg.norm(cam_pos) > 1e6:
            return None
        R_blender = np.dot(R_inv, np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64))
        return Matrix.Translation(Vector(tuple(cam_pos))) @ Matrix(R_blender).to_4x4()
    except Exception:
        return None

def get_camera_unscaled_matrix(camera_obj: bpy.types.Object, depsgraph: Any = None) -> Matrix:
    eval_cam = camera_obj.evaluated_get(depsgraph) if depsgraph else camera_obj
    cam_loc, cam_rot, _ = eval_cam.matrix_world.decompose()
    return Matrix.LocRotScale(cam_loc, cam_rot, Vector((1.0, 1.0, 1.0)))

def get_object_matrix_for_interactive_solve(obj: bpy.types.Object, depsgraph: Any, use_live_matrix: bool) -> Matrix:
    if use_live_matrix:
        return obj.matrix_world.copy()
    return obj.evaluated_get(depsgraph).matrix_world.copy()

def is_auto_keying_enabled(context: bpy.types.Context) -> bool:
    tool_settings = getattr(context.scene, "tool_settings", None)
    if not tool_settings:
        return False
    return bool(
        getattr(tool_settings, "use_keyframe_insert_auto", False) or
        getattr(tool_settings, "use_keyframe_insert", False)
    )

def get_rotation_key_path(obj: bpy.types.Object) -> str:
    if obj.rotation_mode == 'QUATERNION':
        return "rotation_quaternion"
    if obj.rotation_mode == 'AXIS_ANGLE':
        return "rotation_axis_angle"
    return "rotation_euler"

def action_fcurves_for_datablock(id_block: Any) -> List[Any]:
    anim_data = getattr(id_block, "animation_data", None)
    action = getattr(anim_data, "action", None) if anim_data else None
    if not action:
        return []
        
    legacy_fcurves = getattr(action, "fcurves", None)
    if legacy_fcurves is not None:
        try:
            return list(legacy_fcurves)
        except Exception:
            return []
            
    action_slot = getattr(anim_data, "action_slot", None)
    if action_slot is None:
        suitable_slots = getattr(anim_data, "action_suitable_slots", None)
        if suitable_slots:
            try:
                action_slot = suitable_slots[0]
            except Exception:
                action_slot = None
    if action_slot is None:
        slots = getattr(action, "slots", None)
        if slots:
            try:
                action_slot = slots[0]
            except Exception:
                action_slot = None
    if action_slot is None:
        return []
        
    try:
        from bpy_extras import anim_utils
        channelbag = anim_utils.action_get_channelbag_for_slot(action, action_slot)
        if channelbag and getattr(channelbag, "fcurves", None) is not None:
            return list(channelbag.fcurves)
    except Exception:
        pass
        
    try:
        layers = getattr(action, "layers", [])
        for layer in layers:
            for strip in getattr(layer, "strips", []):
                channelbag_fn = getattr(strip, "channelbag", None)
                if not channelbag_fn:
                    continue
                try:
                    channelbag = channelbag_fn(action_slot)
                except TypeError:
                    channelbag = channelbag_fn(action_slot, ensure=False)
                if channelbag and getattr(channelbag, "fcurves", None) is not None:
                    return list(channelbag.fcurves)
    except Exception:
        pass
        
    return []

def keyed_fcurves_for_path(id_block: Any, data_path: str) -> List[Any]:
    return [fc for fc in action_fcurves_for_datablock(id_block) if fc.data_path == data_path and len(fc.keyframe_points) > 0]

def key_existing_array_channels(id_block: Any, data_path: str, frame: int) -> int:
    keyed_count = 0
    keyed_indices = sorted({fc.array_index for fc in keyed_fcurves_for_path(id_block, data_path)})
    for index in keyed_indices:
        try:
            if id_block.keyframe_insert(data_path=data_path, index=index, frame=frame):
                keyed_count += 1
        except Exception:
            pass
    return keyed_count

def key_existing_scalar_channel(id_block: Any, data_path: str, frame: int) -> int:
    if not keyed_fcurves_for_path(id_block, data_path):
        return 0
    try:
        return 1 if id_block.keyframe_insert(data_path=data_path, frame=frame) else 0
    except Exception:
        return 0

def get_solve_transform_target(cam_data: Any, camera_obj: bpy.types.Object, target_obj: Optional[bpy.types.Object]) -> Optional[bpy.types.Object]:
    if cam_data.solve_mode == 'OBJECT':
        return target_obj
    if cam_data.solve_mode == 'PARENT':
        return camera_obj.parent if camera_obj else None
    return camera_obj

def auto_key_solve_result(context: bpy.types.Context, cam_data: Any, camera_obj: bpy.types.Object, target_obj: Optional[bpy.types.Object], include_camera_data: bool = False, create_transform_keys: bool = False) -> int:
    if not is_auto_keying_enabled(context):
        return 0
    frame = int(context.scene.frame_current)
    keyed_count = 0
    obj_to_key = get_solve_transform_target(cam_data, camera_obj, target_obj)
    if obj_to_key:
        if create_transform_keys:
            for path in ("location", get_rotation_key_path(obj_to_key)):
                if context.scene.tool_settings.auto_keying_mode == 'REPLACE_KEYS':
                    for curve in keyed_fcurves_for_path(obj_to_key, path):
                        if any(abs(key.co.x-frame) < 1e-5 for key in curve.keyframe_points):
                            keyed_count += int(obj_to_key.keyframe_insert(data_path=path, index=curve.array_index,
                                frame=frame, options={'INSERTKEY_REPLACE'}))
                else:
                    keyed_count += int(obj_to_key.keyframe_insert(data_path=path, frame=frame))
        else:
            keyed_count += key_existing_array_channels(obj_to_key, "location", frame)
            keyed_count += key_existing_array_channels(obj_to_key, get_rotation_key_path(obj_to_key), frame)
    if include_camera_data and camera_obj and camera_obj.data:
        keyed_count += key_existing_scalar_channel(camera_obj.data, "lens", frame)
        keyed_count += key_existing_scalar_channel(camera_obj.data, "shift_x", frame)
        keyed_count += key_existing_scalar_channel(camera_obj.data, "shift_y", frame)
    return keyed_count

def disable_camera_solver_constraints(camera_obj: bpy.types.Object) -> int:
    if not camera_obj:
        return 0
    disabled = 0
    for con in getattr(camera_obj, "constraints", []):
        name = getattr(con, "name", "")
        con_type = getattr(con, "type", "")
        if name != "Camera Solver" and con_type != 'CAMERA_SOLVER':
            continue
        changed = False
        if hasattr(con, "enabled"):
            try:
                if con.enabled:
                    con.enabled = False
                    changed = True
            except Exception:
                pass
        if not changed and hasattr(con, "mute"):
            try:
                if not con.mute:
                    con.mute = True
                    changed = True
            except Exception:
                pass
        if not changed and hasattr(con, "influence"):
            try:
                if con.influence != 0.0:
                    con.influence = 0.0
                    changed = True
            except Exception:
                pass
        if changed:
            disabled += 1
    return disabled

def capture_parent_camera_local_matrix(context: bpy.types.Context, camera_obj: bpy.types.Object) -> Optional[Matrix]:
    if not camera_obj or not camera_obj.parent:
        return None
    try:
        depsgraph = context.evaluated_depsgraph_get()
        eval_parent = camera_obj.parent.evaluated_get(depsgraph)
        eval_cam = camera_obj.evaluated_get(depsgraph)
        return eval_parent.matrix_world.inverted() @ eval_cam.matrix_world
    except Exception:
        return None

def interpolate_pose_matrices(a: Matrix, b: Matrix, factor: float) -> Matrix:
    factor = max(0.0, min(1.0, float(factor)))
    loc_a, rot_a, scale_a = a.decompose()
    loc_b, rot_b, _ = b.decompose()
    return Matrix.LocRotScale(loc_a.lerp(loc_b, factor), rot_a.slerp(rot_b, factor), scale_a)

def extrapolate_location_pose(previous_pose: Matrix, previous_frame: int, current_pose: Matrix, current_frame: int, target_frame: int, older_pose: Matrix = None, older_frame: int = None, use_acceleration: bool = False) -> Matrix:
    if previous_pose is None or current_pose is None or previous_frame == current_frame:
        return current_pose.copy() if current_pose else None
        
    prev_loc, _, _ = previous_pose.decompose()
    curr_loc, curr_rot, curr_scale = current_pose.decompose()
    factor = (target_frame - current_frame) / max(1.0, abs(current_frame - previous_frame))
    current_step = curr_loc - prev_loc
    predicted_loc = curr_loc + current_step * factor
    
    if use_acceleration and older_pose is not None and older_frame is not None and previous_frame != older_frame:
        older_loc, _, _ = older_pose.decompose()
        previous_step = prev_loc - older_loc
        accel_adjust = (current_step - previous_step) * factor * 0.5
        max_adjust = max(0.0, current_step.length * 0.75)
        if accel_adjust.length > max_adjust > 1e-8:
            accel_adjust = accel_adjust.normalized() * max_adjust
        predicted_loc += accel_adjust
        
    return Matrix.LocRotScale(predicted_loc, curr_rot, curr_scale)

def get_pose_delta(a: Matrix, b: Matrix) -> Tuple[float, float]:
    loc_a, rot_a, _ = a.decompose()
    loc_b, rot_b, _ = b.decompose()
    return (loc_b - loc_a).length, rot_a.rotation_difference(rot_b).angle

def get_roll_basis(forward: Vector) -> Tuple[Vector, Vector]:
    fwd = forward.normalized()
    world_up = Vector((0.0, 0.0, 1.0))
    if abs(fwd.dot(world_up)) > 0.98:
        world_up = Vector((0.0, 1.0, 0.0))
    right = fwd.cross(world_up).normalized()
    up = right.cross(fwd).normalized()
    return right, up

def pose_roll_angle(pose: Matrix) -> Tuple[float, Vector, Vector, Vector]:
    rot_mat = pose.to_3x3()
    forward = (rot_mat @ Vector((0.0, 0.0, -1.0))).normalized()
    up = (rot_mat @ Vector((0.0, 1.0, 0.0))).normalized()
    base_right, base_up = get_roll_basis(forward)
    angle = float(np.arctan2(up.dot(base_right), up.dot(base_up)))
    return angle, forward, base_right, base_up

def matrix_with_roll(pose: Matrix, roll_angle: float) -> Matrix:
    loc, _, scale = pose.decompose()
    _, forward, base_right, base_up = pose_roll_angle(pose)
    up = (math.cos(roll_angle) * base_up + math.sin(roll_angle) * base_right).normalized()
    right = forward.cross(up).normalized()
    up = right.cross(forward).normalized()
    back = -forward
    rot = Matrix((
        (right.x, up.x, back.x),
        (right.y, up.y, back.y),
        (right.z, up.z, back.z),
    ))
    return Matrix.LocRotScale(loc, rot.to_quaternion(), scale)

def repair_roll_curve(unwrapped: np.ndarray, mode: str, reference_index: int, strength_factor: float) -> np.ndarray:
    if len(unwrapped) < 5:
        return np.array(unwrapped, dtype=np.float64, copy=True)
        
    strength_factor = max(0.0, min(2.0, float(strength_factor)))
    repaired = np.array(unwrapped, dtype=np.float64, copy=True)
    radius = 4 if mode == 'HYPER' else 3
    min_threshold = math.radians(6.0 if mode == 'HYPER' else 10.0)
    strength = min(0.95, (0.75 if mode == 'HYPER' else 0.55) * strength_factor)
    
    for _ in range(2):
        previous = repaired.copy()
        for i in range(len(previous)):
            if i == reference_index:
                continue
                
            lo = max(0, i - radius)
            hi = min(len(previous), i + radius + 1)
            samples = [previous[j] for j in range(lo, hi) if j != i]
            if len(samples) < 2:
                continue
                
            sample_arr = np.array(samples, dtype=np.float64)
            median = float(np.median(sample_arr))
            mad = float(np.median(np.abs(sample_arr - median)))
            threshold = max(min_threshold, mad * 1.4826 * 3.0)
            residual = previous[i] - median
            if abs(residual) > threshold:
                repaired[i] = previous[i] * (1.0 - strength) + median * strength
                
    return repaired

def stabilize_roll_pose_path(solved_pose_by_frame: Dict[int, Matrix], mode: str, reference_frame: int, strength_factor: float = 1.0, fixed_frames: Optional[Set[int]] = None) -> Dict[int, Matrix]:
    if mode == 'OFF' or len(solved_pose_by_frame) < 3:
        return {}
        
    fixed_frames = fixed_frames or {reference_frame}
    strength_factor = max(0.0, min(2.0, float(strength_factor)))
    frames = sorted(solved_pose_by_frame.keys())
    rolls = []
    for f in frames:
        angle, _, _, _ = pose_roll_angle(solved_pose_by_frame[f])
        rolls.append(angle)
        
    unwrapped = np.unwrap(np.array(rolls, dtype=np.float64))
    reference_index = frames.index(reference_frame) if reference_frame in frames else -1
    repaired = repair_roll_curve(unwrapped, mode, reference_index, strength_factor)
    if mode == 'HYPER':
        radius = 6
        blend = min(0.98, 0.85 * strength_factor)
    else:
        radius = 3
        blend = min(0.98, 0.55 * strength_factor)
        
    smoothed = []
    for i in range(len(frames)):
        weighted = 0.0
        weight_sum = 0.0
        for j in range(max(0, i - radius), min(len(frames), i + radius + 1)):
            dist = abs(j - i)
            weight = (radius + 1 - dist) / (radius + 1)
            weighted += repaired[j] * weight
            weight_sum += weight
        smoothed.append(weighted / max(weight_sum, 1e-8))
        
    if reference_index >= 0:
        ref_delta = smoothed[reference_index] - unwrapped[reference_index]
        smoothed = [roll - ref_delta for roll in smoothed]
        
    result = {}
    for f, raw_roll, repaired_roll, smooth_roll in zip(frames, unwrapped, repaired, smoothed):
        if f in fixed_frames:
            continue
        final_roll = repaired_roll * (1.0 - blend) + smooth_roll * blend
        result[f] = matrix_with_roll(solved_pose_by_frame[f], final_roll)
    return result

def stabilize_location_pose_path(solved_pose_by_frame: Dict[int, Matrix], condition_by_frame: Dict[int, float], pin_count_by_frame: Dict[int, int], mode: str, strength_factor: float = 1.0, hard_frames: Optional[Set[int]] = None, soft_anchor_pose_by_frame: Optional[Dict[int, Matrix]] = None) -> Dict[int, Matrix]:
    if mode == 'OFF' or len(solved_pose_by_frame) < 3:
        return {}

    strength_factor = max(0.0, min(2.0, float(strength_factor)))
    if strength_factor <= 1e-6:
        return {}

    hard_frames = hard_frames or set()
    soft_anchor_pose_by_frame = soft_anchor_pose_by_frame or {}
    frames = sorted(solved_pose_by_frame.keys())
    loc_by_frame = {}
    rot_by_frame = {}
    scale_by_frame = {}
    for f in frames:
        loc, rot, scale = solved_pose_by_frame[f].decompose()
        loc_by_frame[f] = loc
        rot_by_frame[f] = rot
        scale_by_frame[f] = scale
    soft_anchor_loc_by_frame = {
        f: pose.decompose()[0]
        for f, pose in soft_anchor_pose_by_frame.items()
        if f in loc_by_frame and f not in hard_frames and pose is not None
    }

    step_lengths = []
    for a, b in zip(frames[:-1], frames[1:]):
        dt = max(1.0, float(b - a))
        step_lengths.append((loc_by_frame[b] - loc_by_frame[a]).length / dt)
    step_med = float(np.median(step_lengths)) if step_lengths else 0.0
    step_med = max(step_med, 1e-6)

    residuals = {}
    for i in range(1, len(frames) - 1):
        f = frames[i]
        prev_f = frames[i - 1]
        next_f = frames[i + 1]
        factor = (f - prev_f) / max(1.0, next_f - prev_f)
        expected = loc_by_frame[prev_f].lerp(loc_by_frame[next_f], factor)
        residuals[f] = (loc_by_frame[f] - expected).length

    if residuals:
        vals = np.array(list(residuals.values()), dtype=np.float64)
        resid_med = float(np.median(vals))
        resid_mad = float(np.median(np.abs(vals - resid_med)))
    else:
        resid_med = 0.0
        resid_mad = 0.0

    if mode == 'STRONG':
        resid_limit = max(step_med * 3.0, resid_med + resid_mad * 4.0)
        low_cond_limit = max(step_med * 1.8, resid_med + resid_mad * 2.5)
        jump_limit = step_med * 5.0
        radius = 5
        base_strength = 0.75
    else:
        resid_limit = max(step_med * 5.0, resid_med + resid_mad * 6.0)
        low_cond_limit = max(step_med * 3.0, resid_med + resid_mad * 4.0)
        jump_limit = step_med * 8.0
        radius = 3
        base_strength = 0.45

    outliers = set()
    for i in range(1, len(frames) - 1):
        f = frames[i]
        if f in hard_frames:
            continue
        prev_f = frames[i - 1]
        next_f = frames[i + 1]
        condition = condition_by_frame.get(f, 1.0)
        pin_count = pin_count_by_frame.get(f, 0)
        low_condition = condition >= 0.45 or pin_count < 5
        residual = residuals.get(f, 0.0)
        if residual > resid_limit or (low_condition and residual > low_cond_limit):
            outliers.add(f)
            continue

        prev_step = (loc_by_frame[f] - loc_by_frame[prev_f]).length / max(1.0, f - prev_f)
        next_step = (loc_by_frame[next_f] - loc_by_frame[f]).length / max(1.0, next_f - f)
        across_step = (loc_by_frame[next_f] - loc_by_frame[prev_f]).length / max(1.0, next_f - prev_f)
        if low_condition and prev_step > jump_limit and next_step > jump_limit and across_step < max(prev_step, next_step) * 0.35:
            outliers.add(f)

    good_frames = [f for f in frames if f not in outliers]
    repaired_loc = dict(loc_by_frame)
    for f in sorted(outliers):
        prev_good = [gf for gf in good_frames if gf < f]
        next_good = [gf for gf in good_frames if gf > f]
        if prev_good and next_good:
            a = max(prev_good)
            b = min(next_good)
            factor = (f - a) / max(1.0, b - a)
            repaired_loc[f] = repaired_loc[a].lerp(repaired_loc[b], factor)
        elif prev_good:
            repaired_loc[f] = repaired_loc[max(prev_good)].copy()
        elif next_good:
            repaired_loc[f] = repaired_loc[min(next_good)].copy()

    stabilized = {}
    for i, f in enumerate(frames):
        weighted = Vector((0.0, 0.0, 0.0))
        weight_sum = 0.0
        for j in range(max(0, i - radius), min(len(frames), i + radius + 1)):
            nf = frames[j]
            dist = abs(j - i)
            weight = (radius + 1 - dist) / (radius + 1)
            weighted += repaired_loc[nf] * weight
            weight_sum += weight
        if weight_sum <= 1e-8:
            continue
        avg_loc = weighted / weight_sum
        if f in hard_frames:
            final_loc = loc_by_frame[f]
        else:
            condition = condition_by_frame.get(f, 0.0)
            strength = min(0.98, (base_strength + condition * (0.2 if mode == 'STRONG' else 0.15)) * strength_factor)
            final_loc = repaired_loc[f].lerp(avg_loc, min(1.0, strength_factor)) if f in outliers else repaired_loc[f].lerp(avg_loc, strength)
            if f in soft_anchor_loc_by_frame:
                anchor_strength = min(0.90, (0.70 if mode == 'STRONG' else 0.55) * strength_factor)
                final_loc = final_loc.lerp(soft_anchor_loc_by_frame[f], anchor_strength)
        stabilized[f] = Matrix.LocRotScale(final_loc, rot_by_frame[f], scale_by_frame[f])

    return stabilized

def align_marker_reference_segments(solved_pose_by_frame: Dict[int, Matrix], marker_reference_pose_by_frame: Dict[int, Matrix], anchor_frames: Set[int]) -> Dict[int, Matrix]:
    anchors = sorted(f for f in anchor_frames if f in solved_pose_by_frame and f in marker_reference_pose_by_frame)
    if not anchors:
        return {}
        
    aligned = {}
    solved_frames = sorted(solved_pose_by_frame.keys())
    anchor_offsets = {}
    for f in anchors:
        solved_loc, _, _ = solved_pose_by_frame[f].decompose()
        marker_loc, _, _ = marker_reference_pose_by_frame[f].decompose()
        anchor_offsets[f] = marker_loc - solved_loc
        aligned[f] = marker_reference_pose_by_frame[f].copy()
        
    if len(anchors) < 2:
        return aligned
        
    for left_f, right_f in zip(anchors[:-1], anchors[1:]):
        span = max(1.0, float(right_f - left_f))
        for f in sorted(frame for frame in solved_pose_by_frame.keys() if left_f < frame < right_f):
            factor = (f - left_f) / span
            smooth_factor = factor * factor * (3.0 - 2.0 * factor)
            base_pose = solved_pose_by_frame[f]
            base_loc, base_rot, base_scale = base_pose.decompose()
            offset = anchor_offsets[left_f].lerp(anchor_offsets[right_f], smooth_factor)
            final_loc = base_loc + offset
            aligned[f] = Matrix.LocRotScale(final_loc, base_rot, base_scale)
            
    first_anchor = anchors[0]
    last_anchor = anchors[-1]
    for f in solved_frames:
        if f in aligned:
            continue
        base_pose = solved_pose_by_frame[f]
        base_loc, base_rot, base_scale = base_pose.decompose()
        if f < first_anchor:
            aligned[f] = Matrix.LocRotScale(base_loc + anchor_offsets[first_anchor], base_rot, base_scale)
        elif f > last_anchor:
            aligned[f] = Matrix.LocRotScale(base_loc + anchor_offsets[last_anchor], base_rot, base_scale)
    return aligned

def reinforce_fixed_reference_transitions(solved_pose_by_frame: Dict[int, Matrix], fixed_frames: Set[int], mode: str, strength_factor: float = 1.0) -> Dict[int, Matrix]:
    fixed_frames = {f for f in fixed_frames if f in solved_pose_by_frame}
    if len(solved_pose_by_frame) < 3 or not fixed_frames:
        return {}

    frames = sorted(solved_pose_by_frame.keys())
    frame_set = set(frames)
    fixed_sorted = sorted(fixed_frames)
    strength_factor = max(0.0, min(2.0, float(strength_factor)))
    radius = 12 if mode == 'STRONG' else 7
    blend = min(1.0, (0.96 if mode == 'STRONG' else 0.86) * strength_factor)
    if blend <= 1e-6:
        return {}

    reinforced = {}

    def hermite(p0: Vector, p1: Vector, m0: Vector, m1: Vector, t: float) -> Vector:
        t = max(0.0, min(1.0, float(t)))
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        return p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11

    def collect_side(anchor_f: int, anchor_index: int, direction: int) -> List[int]:
        side_indices = []
        idx = anchor_index + direction
        while 0 <= idx < len(frames):
            f = frames[idx]
            if f in fixed_frames:
                break
            if abs(f - anchor_f) > radius:
                break
            side_indices.append(idx)
            idx += direction
        return side_indices

    def apply_side(anchor_f: int, side_indices: List[int], boundary_f: int, anchor_tangent_per_frame: Vector, boundary_tangent_scale: float):
        if not side_indices:
            return
        anchor_loc, _, _ = solved_pose_by_frame[anchor_f].decompose()
        boundary_loc, _, _ = solved_pose_by_frame[boundary_f].decompose()
        span = max(1.0, abs(boundary_f - anchor_f))
        direction = 1 if boundary_f > anchor_f else -1
        if direction > 0:
            p0 = anchor_loc
            p1 = boundary_loc
            m0 = anchor_tangent_per_frame * span
            m1 = (boundary_loc - anchor_loc) * boundary_tangent_scale
        else:
            p0 = boundary_loc
            p1 = anchor_loc
            m0 = (anchor_loc - boundary_loc) * boundary_tangent_scale
            m1 = anchor_tangent_per_frame * span
        for i in side_indices:
            f = frames[i]
            if f not in frame_set or f in fixed_frames:
                continue
            if direction > 0:
                factor = (f - anchor_f) / span
            else:
                factor = (f - boundary_f) / span
            target_loc = hermite(p0, p1, m0, m1, factor)
            base_loc, base_rot, base_scale = solved_pose_by_frame[f].decompose()
            distance_from_anchor = abs(f - anchor_f) / span
            distance_weight = 1.0 - min(1.0, distance_from_anchor)
            local_blend = min(1.0, blend * (0.82 + 0.18 * distance_weight))
            final_loc = target_loc if local_blend >= 0.999 else base_loc.lerp(target_loc, local_blend)
            reinforced[f] = Matrix.LocRotScale(final_loc, base_rot, base_scale)

    for anchor_f in fixed_sorted:
        anchor_index = frames.index(anchor_f)
        left_indices = collect_side(anchor_f, anchor_index, -1)
        right_indices = collect_side(anchor_f, anchor_index, 1)
        if not left_indices and not right_indices:
            continue

        left_boundary_f = frames[left_indices[-1]] if left_indices else None
        right_boundary_f = frames[right_indices[-1]] if right_indices else None
        anchor_loc, _, _ = solved_pose_by_frame[anchor_f].decompose()

        if left_boundary_f is not None and right_boundary_f is not None:
            left_loc, _, _ = solved_pose_by_frame[left_boundary_f].decompose()
            right_loc, _, _ = solved_pose_by_frame[right_boundary_f].decompose()
            anchor_tangent = (right_loc - left_loc) / max(1.0, float(right_boundary_f - left_boundary_f))
        elif left_boundary_f is not None:
            left_loc, _, _ = solved_pose_by_frame[left_boundary_f].decompose()
            anchor_tangent = (anchor_loc - left_loc) / max(1.0, float(anchor_f - left_boundary_f))
        else:
            right_loc, _, _ = solved_pose_by_frame[right_boundary_f].decompose()
            anchor_tangent = (right_loc - anchor_loc) / max(1.0, float(right_boundary_f - anchor_f))
        anchor_tangent *= 0.18 if mode == 'STRONG' else 0.28
        boundary_tangent_scale = 0.35 if mode == 'STRONG' else 0.50

        if left_boundary_f is not None:
            apply_side(anchor_f, left_indices, left_boundary_f, anchor_tangent, boundary_tangent_scale)
        if right_boundary_f is not None:
            apply_side(anchor_f, right_indices, right_boundary_f, anchor_tangent, boundary_tangent_scale)

    return reinforced

def smooth_guided_location_pose(pose: Matrix, guide_location: Vector, strength_factor: float) -> Matrix:
    if pose is None or guide_location is None:
        return pose
    strength_factor = max(0.0, min(2.0, float(strength_factor)))
    if strength_factor <= 1e-6:
        return pose
    loc, rot, scale = pose.decompose()
    blend = min(0.85, 0.42 * strength_factor)
    return Matrix.LocRotScale(loc.lerp(guide_location, blend), rot, scale)

def refine_rotation_for_fixed_location(
    context: bpy.types.Context,
    cam_data: Any,
    target_data: Any,
    base_pose: Matrix,
    pin_name_filter: Optional[Set[str]] = None
) -> Matrix:
    if base_pose is None:
        return base_pose
    if use_matchmove_refinement(cam_data) and HAS_OPENCV:
        return refine_matchmove_pose(context,cam_data,target_data,base_pose,True,pin_name_filter)
        
    pins, _ = get_pins(cam_data, target_data)
    world_dirs = []
    camera_rays = []
    weights = []
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    loc, rot, scale = base_pose.decompose()
    
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d:
            continue
        if pin_name_filter is not None and pin.name not in pin_name_filter:
            continue
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        if p2d is None:
            continue
            
        world_vec = Vector(pin.pos_3d) - loc
        if world_vec.length < 1e-6:
            continue
        world_dirs.append(np.array(world_vec.normalized(), dtype=np.float64))
        
        px, py = to_cv_pixel(p2d.x, p2d.y, res_x, res_y)
        has_distortion = HAS_OPENCV and np.linalg.norm(distcoef) > 1e-8
        if has_distortion:
            pt = np.array([[[px, py]]], dtype=np.float64)
            undist = cv2.undistortPoints(pt, camintr, distcoef)
            x = float(undist[0][0][0])
            y = float(undist[0][0][1])
        else:
            x = (px - camintr[0, 2]) / max(1e-8, camintr[0, 0])
            y = (py - camintr[1, 2]) / max(1e-8, camintr[1, 1])
        ray = Vector((x, y, 1.0)).normalized()
        camera_rays.append(np.array(ray, dtype=np.float64))
        weights.append(1.0 + float(getattr(pin, "weight", 0.0)) * 4.0)
        
    if len(world_dirs) < 2:
        return base_pose
        
    cam_mat_unscaled = Matrix.LocRotScale(loc, rot, Vector((1.0, 1.0, 1.0)))
    R_bcam2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    R_base_world2bcam = np.array(cam_mat_unscaled.to_3x3().transposed(), dtype=np.float64)
    R_base_world2cv = R_bcam2cv @ R_base_world2bcam
    
    H = np.zeros((3, 3), dtype=np.float64)
    for src_world, dst_ray, weight in zip(world_dirs, camera_rays, weights):
        H += weight * np.outer(dst_ray, src_world)
        
    try:
        U, _, Vt = np.linalg.svd(H)
        R_world2cv = U @ Vt
        if np.linalg.det(R_world2cv) < 0.0:
            U[:, -1] *= -1.0
            R_world2cv = U @ Vt
    except Exception:
        return base_pose
        
    def angular_error(R):
        total = 0.0
        wsum = 0.0
        for src_world, dst_ray, weight in zip(world_dirs, camera_rays, weights):
            pred = R @ src_world
            dot = float(np.clip(np.dot(pred, dst_ray), -1.0, 1.0))
            total += np.arccos(dot) * weight
            wsum += weight
        return total / max(wsum, 1e-8)
    
    base_err = angular_error(R_base_world2cv)
    cand_err = angular_error(R_world2cv)
    R_delta = R_world2cv @ R_base_world2cv.T
    delta_angle = float(np.arccos(np.clip((np.trace(R_delta) - 1.0) * 0.5, -1.0, 1.0)))
    
    if cand_err > base_err + np.deg2rad(0.25):
        return base_pose
    if delta_angle > np.deg2rad(45.0) and cand_err > base_err * 0.7:
        return base_pose
    
    R_cv2world = R_world2cv.T
    R_blender = np.dot(R_cv2world, R_bcam2cv)
    return Matrix.Translation(loc) @ Matrix(R_blender).to_4x4()

def get_solve_condition_score(context: bpy.types.Context, cam_data: Any, target_data: Any) -> Tuple[float, int]:
    pins, _ = get_pins(cam_data, target_data)
    pts = []
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d:
            continue
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        if p2d is not None:
            pts.append((float(p2d.x), float(p2d.y)))
            
    count = len(pts)
    if count < 3:
        return 1.0, count
        
    arr = np.array(pts, dtype=np.float64)
    span = np.maximum(np.max(arr, axis=0) - np.min(arr, axis=0), 0.0)
    bbox_area = float(span[0] * span[1])
    coverage_bad = 1.0 - min(1.0, bbox_area / 0.12)
    
    centroid = np.mean(arr, axis=0)
    center_dist = float(np.linalg.norm(centroid - np.array([0.5, 0.5], dtype=np.float64)))
    one_sided_bad = min(1.0, max(0.0, (center_dist - 0.18) / 0.35))
    
    centered = arr - centroid
    line_bad = 0.0
    try:
        cov = np.cov(centered.T)
        eig_vals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        if eig_vals[1] > 1e-8:
            ratio = eig_vals[0] / eig_vals[1]
            line_bad = min(1.0, max(0.0, (0.12 - ratio) / 0.12))
        else:
            line_bad = 1.0
    except Exception:
        line_bad = 1.0
    
    count_bad = max(0.0, (5.0 - count) / 2.0)
    return max(coverage_bad, one_sided_bad, line_bad, min(1.0, count_bad)), count

def restore_sequence_pin_positions(context: bpy.types.Context, cam_data: Any, target_obj: bpy.types.Object, pins: Any, ref_3d_pos: Dict[str, Vector], ref_local_pos: Dict[str, Vector]) -> None:
    if cam_data.solve_mode == 'OBJECT':
        depsgraph = context.evaluated_depsgraph_get()
        tgt_mat = target_obj.evaluated_get(depsgraph).matrix_world if target_obj else Matrix.Identity(4)
        for p in pins:
            p.pos_3d = tgt_mat @ ref_local_pos[p.name]
    else:
        for p in pins:
            p.pos_3d = ref_3d_pos[p.name]

def replace_pose_location(pose: Matrix, location: Vector) -> Matrix:
    _, rot, scale = pose.decompose()
    return Matrix.LocRotScale(location, rot, scale)

def count_active_pose_pins(
    context: bpy.types.Context,
    cam_data: Any,
    target_data: Any,
    pin_names: Optional[Set[str]] = None
) -> int:
    pins, _ = get_pins(cam_data, target_data)
    return sum(
        1 for pin in pins
        if pin.use_initial and pin.has_valid_3d and
        (pin_names is None or pin.name in pin_names) and
        get_current_pin_pos_2d(context, cam_data, pin) is not None
    )

def get_sequence_refine_pin_names(pins: Any, frame: int) -> Set[str]:
    eligible = set()
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d:
            continue
        if not getattr(pin, "is_auto_raycast_3d", False):
            eligible.add(pin.name)
            continue
        activation_frame = int(getattr(pin, "auto_raycast_frame", -1))
        if activation_frame < 0:
            eligible.add(pin.name)
            continue
        direction = int(getattr(pin, "auto_raycast_direction", 0))
        if (direction < 0 and frame < activation_frame) or (direction >= 0 and frame > activation_frame):
            eligible.add(pin.name)
    return eligible

def refine_matchmove_pose(context, cam_data, target_data, pose, fixed_center=False, pin_names=None):
    pins,_ = get_pins(cam_data,target_data)
    eligible = get_sequence_refine_pin_names(pins,context.scene.frame_current)
    intrinsics,distortion,width,height = get_cv_camera_params(context,cam_data)
    points,pixels,weights = [],[],[]
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d or pin.name not in eligible:
            continue
        if pin_names is not None and pin.name not in pin_names:
            continue
        uv = get_current_pin_pos_2d(context,cam_data,pin)
        if uv is None:
            continue
        points.append(tuple(pin.pos_3d))
        pixels.append(to_cv_pixel(uv.x,uv.y,width,height))
        weights.append(reprojection.pin_importance(pin.weight))
    if len(points)<(2 if fixed_center else 4):
        return pose
    rotation = np.diag((1.,-1.,-1.)) @ np.asarray(pose.to_3x3().transposed())
    rvec = cv2.Rodrigues(rotation)[0]
    tvec = -rotation @ np.asarray(pose.translation)
    try:
        rvec,tvec = reprojection.refine_pose(points,pixels,intrinsics,distortion,rvec,tvec,
            weights,reprojection.pixel_scale(width,height),fixed_center)
        candidate = opencv_pose_to_blender_matrix(rvec,tvec)
        if candidate is None:
            return pose
        if fixed_center:
            candidate.translation = pose.translation
        return candidate
    except (cv2.error,ValueError,np.linalg.LinAlgError):
        return pose


def pose_reprojection_error(
    context: bpy.types.Context,
    cam_data: Any,
    target_data: Any,
    pose: Matrix,
    pin_names: Optional[Set[str]] = None
) -> float:
    if pose is None or not HAS_OPENCV:
        return float("inf")
        
    pins, _ = get_pins(cam_data, target_data)
    obj_pts = []
    img_pts = []
    weights = []
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d:
            continue
        if pin_names is not None and pin.name not in pin_names:
            continue
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        if p2d is None:
            continue
        obj_pts.append(list(Vector(pin.pos_3d)))
        img_pts.append(to_cv_pixel(p2d.x, p2d.y, res_x, res_y))
        weights.append(reprojection.pin_importance(pin.weight))
        
    if not obj_pts:
        return float("inf")
        
    try:
        R_bcam2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        R_world2bcam = np.array(pose.to_3x3().transposed(), dtype=np.float64)
        R_world2cv = R_bcam2cv @ R_world2bcam
        rvec, _ = cv2.Rodrigues(R_world2cv)
        tvec = -R_world2cv @ np.array(pose.translation, dtype=np.float64)
        proj_pts, _ = cv2.projectPoints(np.array(obj_pts, dtype=np.float64), rvec, tvec.reshape(3, 1), camintr, distcoef)
        if use_matchmove_refinement(cam_data):
            return reprojection.robust_score(proj_pts.reshape(-1,2)-np.asarray(img_pts),
                np.asarray(weights),reprojection.pixel_scale(res_x,res_y))
        errors = []
        for proj, img in zip(proj_pts.reshape(-1, 2), img_pts):
            errors.append(float(np.linalg.norm(proj - np.array(img, dtype=np.float64))))
        return float(np.mean(errors)) if errors else float("inf")
    except Exception:
        return float("inf")

def get_active_pin_world_points(context: bpy.types.Context, cam_data: Any, target_data: Any) -> List[Vector]:
    pins, _ = get_pins(cam_data, target_data)
    points = []
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d:
            continue
        if get_current_pin_pos_2d(context, cam_data, pin) is None:
            continue
        points.append(Vector(pin.pos_3d))
    return points

def get_pin_plane_hint(points: List[Vector]) -> Tuple[Optional[Vector], Optional[Vector], bool]:
    if len(points) < 3:
        return None, None, False
        
    centroid = sum(points, Vector((0.0, 0.0, 0.0))) / len(points)
    arr = np.array([list(p - centroid) for p in points], dtype=np.float64)
    try:
        _, s, vh = np.linalg.svd(arr, full_matrices=False)
        if len(s) < 3:
            return centroid, None, False
        normal = Vector(vh[-1]).normalized()
        planar = float(s[-1]) <= max(1e-5, float(s[0]) * 0.025)
        return centroid, normal, planar
    except Exception:
        return centroid, None, False

def deduplicate_pose_candidates(candidates: List[Matrix], max_candidates: int = 10) -> List[Matrix]:
    unique = []
    for pose in candidates:
        if pose is None:
            continue
        if any(
            get_pose_delta(existing, pose)[0] <= 1e-5 and
            get_pose_delta(existing, pose)[1] <= np.deg2rad(0.01)
            for existing in unique
        ):
            continue
        unique.append(pose.copy())
        if len(unique) >= max_candidates:
            break
    return unique

def generate_matchmove_pose_candidates(
    context: bpy.types.Context,
    cam_data: Any,
    target_data: Any,
    camera_obj: bpy.types.Object,
    reference_pose: Matrix,
    include_subsets: bool = False,
    max_candidates: int = 8,
    pin_names: Optional[Set[str]] = None
) -> Tuple[List[Matrix], bool]:
    if not HAS_OPENCV or not camera_obj or not camera_obj.data:
        return [], False

    pins, _ = get_pins(cam_data, target_data)
    valid_pins = []
    valid_p2ds = []
    for pin in pins:
        if not pin.use_initial or not pin.has_valid_3d:
            continue
        if pin_names is not None and pin.name not in pin_names:
            continue
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        if p2d is not None:
            valid_pins.append(pin)
            valid_p2ds.append(p2d)
    if len(valid_pins) < 3:
        return [], False

    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
    obj_pts = np.ascontiguousarray([list(pin.pos_3d) for pin in valid_pins], dtype=np.float64)
    img_pts = np.ascontiguousarray(
        [to_cv_pixel(p2d.x, p2d.y, res_x, res_y) for p2d in valid_p2ds],
        dtype=np.float64
    )
    points = [Vector(pin.pos_3d) for pin in valid_pins]
    centroid, plane_normal, is_planar = get_pin_plane_hint(points)
    candidates = []

    if is_planar and len(valid_pins) >= 4 and hasattr(cv2, 'SOLVEPNP_IPPE'):
        try:
            generic_result = cv2.solvePnPGeneric(
                obj_pts, img_pts, camintr, distcoef, flags=cv2.SOLVEPNP_IPPE)
            if generic_result and generic_result[0]:
                for rvec, tvec in zip(generic_result[1], generic_result[2]):
                    pose = opencv_pose_to_blender_matrix(rvec, tvec)
                    if pose is not None:
                        candidates.append(pose)
        except Exception:
            pass

    try:
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, camintr, distcoef, flags=cv2.SOLVEPNP_SQPNP)
        if success:
            pose = opencv_pose_to_blender_matrix(rvec, tvec)
            if pose is not None:
                candidates.append(pose)
    except Exception:
        pass

    if include_subsets and len(valid_pins) >= 5:
        drop_indices = np.linspace(0, len(valid_pins) - 1, min(4, len(valid_pins)), dtype=int)
        for drop_idx in sorted(set(int(i) for i in drop_indices)):
            keep = np.arange(len(valid_pins)) != drop_idx
            try:
                success, rvec, tvec = cv2.solvePnP(
                    obj_pts[keep], img_pts[keep], camintr, distcoef, flags=cv2.SOLVEPNP_SQPNP)
                if success:
                    pose = opencv_pose_to_blender_matrix(rvec, tvec)
                    if pose is not None:
                        candidates.append(pose)
            except Exception:
                continue

    filtered = []
    for pose in deduplicate_pose_candidates(candidates, max_candidates=max_candidates * 2):
        if (
            centroid is not None and reference_pose is not None and
            pose_flip_penalty(
                pose, reference_pose, points, centroid, plane_normal,
                is_planar, True
            ) >= 1000.0
        ):
            continue
        filtered.append(pose)
    return deduplicate_pose_candidates(filtered, max_candidates=max_candidates), is_planar

def pose_forward_vector(pose: Matrix) -> Vector:
    return (pose.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()

def view_direction_to_points(pose: Matrix, centroid: Vector) -> Optional[Vector]:
    loc = pose.translation
    vec = centroid - loc
    if vec.length < 1e-8:
        return None
    return vec.normalized()

def pose_flip_penalty(pose: Matrix, reference_pose: Matrix, points: List[Vector], centroid: Vector, plane_normal: Optional[Vector], is_planar: bool, low_condition: bool) -> float:
    if pose is None or reference_pose is None or not points:
        return 0.0
        
    penalty = 0.0
    forward = pose_forward_vector(pose)
    ref_forward = pose_forward_vector(reference_pose)
    loc = pose.translation
    
    behind_count = 0
    for p in points:
        if (p - loc).dot(forward) <= 1e-5:
            behind_count += 1
    if behind_count:
        penalty += 1000.0 + behind_count * 250.0
        
    forward_angle = ref_forward.angle(forward, 0.0)
    forward_limit = np.deg2rad(18.0 if (low_condition or is_planar) else 35.0)
    if forward_angle > forward_limit:
        penalty += (forward_angle - forward_limit) * (70.0 if (low_condition or is_planar) else 20.0)
        
    ref_view = view_direction_to_points(reference_pose, centroid)
    cand_view = view_direction_to_points(pose, centroid)
    if ref_view is not None and cand_view is not None:
        view_angle = ref_view.angle(cand_view, 0.0)
        view_limit = np.deg2rad(24.0 if (low_condition or is_planar) else 45.0)
        if view_angle > view_limit:
            penalty += (view_angle - view_limit) * (65.0 if (low_condition or is_planar) else 18.0)
            
    if is_planar and plane_normal is not None:
        ref_side = (reference_pose.translation - centroid).dot(plane_normal)
        cand_side = (pose.translation - centroid).dot(plane_normal)
        if abs(ref_side) > 1e-6 and abs(cand_side) > 1e-6 and ref_side * cand_side < 0.0:
            penalty += 1500.0
        if abs(ref_side) > 1e-6 and abs(cand_side) > 1e-6:
            dist_ratio = abs(cand_side) / max(abs(ref_side), 1e-6)
            if dist_ratio > 1.8:
                penalty += (dist_ratio - 1.8) * 180.0
            elif dist_ratio < 0.55:
                penalty += (0.55 - dist_ratio) * 240.0
            
    return penalty if (low_condition or is_planar) else penalty * 0.25

def choose_temporal_pose_candidate(context: bpy.types.Context, cam_data: Any, target_data: Any, reference_pose: Matrix, candidates: List[Matrix], prediction_pose: Matrix = None, mode: str = 'AUTO', strength_factor: float = 1.0, condition_score: float = 0.0, pin_count: int = 0, location_guide_pose: Matrix = None, guide_strength: float = 0.0) -> Optional[Matrix]:
    points = get_active_pin_world_points(context, cam_data, target_data)
    centroid, plane_normal, is_planar = get_pin_plane_hint(points)
    low_condition = condition_score >= 0.45 or pin_count < 5
    scored = []
    guide_strength = max(0.0, min(5.0, float(guide_strength)))
    for pose in candidates:
        if pose is None:
            continue
        reproj = pose_reprojection_error(context, cam_data, target_data, pose)
        if not np.isfinite(reproj):
            continue
        loc_err, rot_err = get_pose_delta(reference_pose, pose) if reference_pose else (0.0, 0.0)
        pred_loc_err, pred_rot_err = get_pose_delta(prediction_pose, pose) if prediction_pose else (loc_err, rot_err)
        guide_loc_err, _ = get_pose_delta(location_guide_pose, pose) if location_guide_pose else (0.0, 0.0)
        flip_penalty = pose_flip_penalty(pose, reference_pose, points, centroid, plane_normal, is_planar, low_condition) if centroid is not None else 0.0
        scored.append((reproj, loc_err, rot_err, pred_loc_err, pred_rot_err, flip_penalty, guide_loc_err, pose))
        
    if not scored:
        return None
        
    best_reproj = min(item[0] for item in scored)
    strength_factor = max(0.0, min(2.0, float(strength_factor)))
    temporal_margin = (0.30 if mode == 'STRONG' else 0.20) * max(0.5, strength_factor)
    if low_condition or is_planar:
        temporal_margin *= 1.75 if mode == 'STRONG' else 1.35
    tolerance = max(1.5 if (low_condition or is_planar) else 1.0, best_reproj * temporal_margin)
    near_best = [item for item in scored if item[0] <= best_reproj + tolerance]
    near_best.sort(key=lambda item: (item[5], item[6] * guide_strength + item[3] + item[4] * 10.0 + item[1] * 0.25, item[0]))
    return near_best[0][7].copy()

def find_low_quality_sequence_frames(
    solved_pose_by_frame: Dict[int, Matrix],
    condition_by_frame: Dict[int, float],
    pin_count_by_frame: Dict[int, int],
    fixed_frames: Set[int],
    ambiguous_frames: Set[int]
) -> Set[int]:
    frames = sorted(solved_pose_by_frame)
    low_quality = {
        f for f in frames
        if f not in fixed_frames and (
            condition_by_frame.get(f, 1.0) >= 0.45 or
            pin_count_by_frame.get(f, 0) < 5 or
            f in ambiguous_frames
        )
    }
    if len(frames) < 3:
        return low_quality

    step_lengths = []
    for prev_f, next_f in zip(frames[:-1], frames[1:]):
        dt = max(1.0, float(next_f - prev_f))
        step = (solved_pose_by_frame[next_f].translation - solved_pose_by_frame[prev_f].translation).length / dt
        if np.isfinite(step):
            step_lengths.append(step)
    median_step = float(np.median(step_lengths)) if step_lengths else 0.0

    for index in range(1, len(frames) - 1):
        f = frames[index]
        if f in fixed_frames:
            continue
        prev_f = frames[index - 1]
        next_f = frames[index + 1]
        factor = (f - prev_f) / max(1.0, float(next_f - prev_f))
        expected = interpolate_pose_matrices(
            solved_pose_by_frame[prev_f], solved_pose_by_frame[next_f], factor)
        loc_delta, rot_delta = get_pose_delta(expected, solved_pose_by_frame[f])
        neighbor_span, _ = get_pose_delta(
            solved_pose_by_frame[prev_f], solved_pose_by_frame[next_f])
        loc_limit = max(1e-4, median_step * 4.0, neighbor_span * 1.5)
        if loc_delta > loc_limit or rot_delta > np.deg2rad(18.0):
            low_quality.add(f)
    return low_quality

def split_sequence_frame_windows(frames: List[int], selected_frames: Set[int]) -> List[List[int]]:
    windows = []
    current = []
    for f in frames:
        if f in selected_frames:
            current.append(f)
        elif current:
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    return windows

def select_sequence_pose_candidate_path(
    candidate_records_by_frame: Dict[int, List[Tuple[Matrix, float]]],
    fallback_pose_by_frame: Dict[int, Matrix],
    condition_by_frame: Dict[int, float],
    pin_count_by_frame: Dict[int, int],
    fixed_pose_by_frame: Dict[int, Matrix],
    eligible_frames: Set[int],
    mode: str,
    strength_factor: float = 1.0
) -> Dict[int, Matrix]:
    all_frames = sorted(fallback_pose_by_frame)
    eligible_frames = set(eligible_frames) - set(fixed_pose_by_frame)
    if not eligible_frames or len(all_frames) < 2:
        return {}

    step_lengths = []
    for prev_f, next_f in zip(all_frames[:-1], all_frames[1:]):
        dt = max(1.0, float(next_f - prev_f))
        step = (fallback_pose_by_frame[next_f].translation - fallback_pose_by_frame[prev_f].translation).length / dt
        if np.isfinite(step) and step > 1e-8:
            step_lengths.append(step)
    median_step = float(np.median(step_lengths)) if step_lengths else 0.0
    median_depth = float(np.median([pose.translation.length for pose in fallback_pose_by_frame.values()]))
    location_scale = max(1e-4, median_step * 2.5, median_depth * 0.001)
    strength = max(0.25, min(2.0, float(strength_factor)))
    velocity_weight = (0.05 if mode == 'STRONG' else 0.025) * strength
    acceleration_weight = (0.70 if mode == 'STRONG' else 0.38) * strength

    def incremental_path_cost(index, pose, path_poses, path_frames, records):
        f = path_frames[index]
        frame_records = records[f]
        min_error = min(error for _, error in frame_records)
        pose_error = min(
            frame_records,
            key=lambda item: sum(get_pose_delta(item[0], pose))
        )[1]
        error_scale = max(0.75, min_error + 0.25)
        total = min(20.0, max(0.0, pose_error - min_error) / error_scale)
        quality = 1.0 + max(0.0, min(1.0, condition_by_frame.get(f, 0.0)))
        if pin_count_by_frame.get(f, 0) < 5:
            quality += 0.5
        if index >= 1:
            prev_f = path_frames[index - 1]
            dt = max(1.0, float(f - prev_f))
            loc_delta, rot_delta = get_pose_delta(path_poses[-1], pose)
            velocity = loc_delta / (location_scale * dt)
            angular_velocity = rot_delta / (np.deg2rad(8.0) * dt)
            total += velocity_weight * quality * (
                math.sqrt(1.0 + velocity * velocity) - 1.0 +
                (math.sqrt(1.0 + angular_velocity * angular_velocity) - 1.0) * 0.5
            )
        if index >= 2:
            older_f = path_frames[index - 2]
            prev_f = path_frames[index - 1]
            dt_prev = max(1.0, float(prev_f - older_f))
            dt_curr = max(1.0, float(f - prev_f))
            prev_velocity = (path_poses[-1].translation - path_poses[-2].translation) / dt_prev
            curr_velocity = (pose.translation - path_poses[-1].translation) / dt_curr
            loc_accel = (curr_velocity - prev_velocity).length / location_scale
            _, prev_rot = get_pose_delta(path_poses[-2], path_poses[-1])
            _, curr_rot = get_pose_delta(path_poses[-1], pose)
            rot_accel = abs(curr_rot / dt_curr - prev_rot / dt_prev) / np.deg2rad(6.0)
            total += acceleration_weight * quality * (
                math.sqrt(1.0 + loc_accel * loc_accel) - 1.0 +
                (math.sqrt(1.0 + rot_accel * rot_accel) - 1.0) * 0.65
            )
        return total

    def complete_path_cost(path_frames, path_poses, records):
        total = 0.0
        prefix = []
        for index, pose in enumerate(path_poses):
            total += incremental_path_cost(index, pose, prefix, path_frames, records)
            prefix.append(pose)
        return total

    selected = {}
    for window in split_sequence_frame_windows(all_frames, eligible_frames):
        first_index = all_frames.index(window[0])
        last_index = all_frames.index(window[-1])
        path_frames = list(window)
        if first_index > 0:
            path_frames.insert(0, all_frames[first_index - 1])
        if last_index + 1 < len(all_frames):
            path_frames.append(all_frames[last_index + 1])

        records = {}
        for f in path_frames:
            fallback = fixed_pose_by_frame.get(f, fallback_pose_by_frame[f]).copy()
            if f not in eligible_frames:
                records[f] = [(fallback, 0.0)]
                continue
            candidates = []
            for pose, error in candidate_records_by_frame.get(f, []):
                if pose is not None and np.isfinite(error):
                    candidates.append((pose.copy(), float(error)))
            if not candidates:
                continue
            fallback_record = min(
                candidates,
                key=lambda item: sum(get_pose_delta(item[0], fallback))
            )
            fallback_error = fallback_record[1]
            min_error = min(error for _, error in candidates)
            allowed_increase = max(0.35, fallback_error * 0.10)
            alternatives = [
                (pose, error) for pose, error in candidates
                if (
                    error <= fallback_error + allowed_increase and
                    error <= min_error + max(0.5, min_error * 0.15) and
                    (
                        get_pose_delta(pose, fallback)[0] > 1e-5 or
                        get_pose_delta(pose, fallback)[1] > np.deg2rad(0.01)
                    )
                )
            ]
            alternatives.sort(key=lambda item: item[1])
            records[f] = [(fallback.copy(), fallback_error)] + alternatives[:7]

        if any(f not in records for f in path_frames):
            continue

        beam = [(0.0, [])]
        for index, f in enumerate(path_frames):
            next_beam = []
            for cost, path in beam:
                for pose, _ in records[f]:
                    next_path = path + [pose.copy()]
                    next_cost = cost + incremental_path_cost(index, pose, path, path_frames, records)
                    next_beam.append((next_cost, next_path))
            next_beam.sort(key=lambda item: item[0])
            beam = next_beam[:24]
            if not beam:
                break
        if not beam:
            continue

        best_cost, best_path = beam[0]
        fallback_path = [fixed_pose_by_frame.get(f, fallback_pose_by_frame[f]).copy() for f in path_frames]
        fallback_cost = complete_path_cost(path_frames, fallback_path, records)
        if best_cost + 0.10 >= fallback_cost:
            continue
        for f, pose in zip(path_frames, best_path):
            if f not in eligible_frames:
                continue
            loc_delta, rot_delta = get_pose_delta(fallback_pose_by_frame[f], pose)
            if loc_delta > 1e-5 or rot_delta > np.deg2rad(0.01):
                selected[f] = pose.copy()
    return selected

def solve_camera_pose(context: bpy.types.Context, cam_data: Any, target_data: Any, camera_obj: bpy.types.Object, target_mode: str = 'initial', skip_calib: bool = False, initial_pose_matrix: Optional[Matrix] = None, allow_global_fallback: bool = True, pin_name_filter: Optional[Set[str]] = None) -> Tuple[bool, Optional[Matrix]]:
    try:
        if not camera_obj or not camera_obj.data or cam_data.ui_mode == 'RECONSTRUCTION': return False, None
            
        pins, active_idx = get_pins(cam_data, target_data)
        valid_pins = []
        valid_p2ds = []
        
        for p in pins:
            is_active = p.use_initial if cam_data.ui_mode == 'MATCHMOVE' else getattr(p, f"use_{target_mode}")
            if is_active and p.has_valid_3d and (pin_name_filter is None or p.name in pin_name_filter):
                p2d = get_current_pin_pos_2d(context, cam_data, p)
                if p2d is not None:
                    valid_pins.append(p)
                    valid_p2ds.append(p2d)

        num_pins = len(valid_pins)
        if num_pins == 0: return False, None
            
        if initial_pose_matrix is not None:
            cam_loc, cam_rot, _ = initial_pose_matrix.decompose()
            cam_mat_unscaled = Matrix.LocRotScale(cam_loc, cam_rot, Vector((1.0, 1.0, 1.0)))
        else:
            depsgraph = context.evaluated_depsgraph_get()
            cam_mat = get_object_matrix_for_interactive_solve(camera_obj, depsgraph, is_live_layout_tweak(cam_data))
            cam_loc, cam_rot, _ = cam_mat.decompose()
            cam_mat_unscaled = Matrix.LocRotScale(cam_loc, cam_rot, Vector((1.0, 1.0, 1.0)))
            
        target_data.last_error = ""
        camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
        region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)

        if num_pins == 1:
            pin = valid_pins[0]
            p2d = valid_p2ds[0]
            success, mat, err = _solve_single_pin(context, cam_mat_unscaled, pin, p2d, region, rv3d)
            if not success: target_data.last_error = err
            return success, mat

        if not HAS_OPENCV:
            target_data.last_error = "OpenCV required for 2+ pins"
            return False, None

        obj_pts, img_pts, rvec_guess, tvec_guess = _prep_multi_pin_data(valid_pins, valid_p2ds, res_x, res_y, cam_mat_unscaled, camintr, distcoef)
        if len(obj_pts) < PinSolverConfig.MIN_PINS_FOR_SOLVE and not cam_data.use_planar_solve:
            target_data.last_error = f"Need {PinSolverConfig.MIN_PINS_FOR_SOLVE}+ valid points"
            return False, None

        needs_calib = False if skip_calib else any([cam_data.calib_focal_length, cam_data.calib_optical_center, cam_data.calib_k1, cam_data.calib_k2, cam_data.calib_k3])
        use_sequence_guess = initial_pose_matrix is not None
        use_guess = (target_mode == 'tweak') or use_sequence_guess
        fallback_rvec, fallback_tvec = None, None
        
        if needs_calib:
            camintr_new, distcoef_new, rvec_calib, tvec_calib, calib_success, err_msg = _calibrate_lens(
                cam_data, valid_p2ds, valid_pins, res_x, res_y, camintr, distcoef, target_mode, camera_obj, apply_to_blender=True
            )
            if calib_success:
                camintr = camintr_new
                distcoef = distcoef_new
                if target_mode == 'initial':
                    use_guess = True
                    rvec_guess = rvec_calib
                    tvec_guess = tvec_calib
                    fallback_rvec = rvec_calib
                    fallback_tvec = tvec_calib
            elif err_msg:
                target_data.last_error = err_msg

        success, mat, err = _estimate_pose(obj_pts, img_pts, camintr, distcoef, rvec_guess, tvec_guess, use_guess, fallback_rvec, fallback_tvec, use_planar=cam_data.use_planar_solve, allow_global_fallback=allow_global_fallback)
        if success and mat is not None and use_matchmove_refinement(cam_data):
            mat = refine_matchmove_pose(context,cam_data,target_data,mat,pin_names=pin_name_filter)
        if not success and not target_data.last_error:
            target_data.last_error = err
        return success, mat
        
    except Exception as e:
        traceback.print_exc()
        target_data.last_error = f"Err: {type(e).__name__} {str(e)[:20]}"
        return False, None

def set_world_matrix_continuous(obj, matrix):
    previous = obj.rotation_euler.copy()
    obj.matrix_world = matrix
    if obj.rotation_mode not in {'QUATERNION', 'AXIS_ANGLE'}:
        obj.rotation_euler = obj.rotation_euler.to_quaternion().to_euler(obj.rotation_mode, previous)


def make_baked_euler_continuous(obj, frames, reference_frame, reference_euler):
    if obj is None or obj.rotation_mode in {'QUATERNION', 'AXIS_ANGLE'}:
        return
    curves = {fc.array_index: fc for fc in keyed_fcurves_for_path(obj, 'rotation_euler')}
    if not all(i in curves for i in range(3)):
        return
    keys = {i: {round(k.co.x, 5): k for k in curves[i].keyframe_points} for i in range(3)}
    frames = sorted(f for f in set(frames) if all(round(f, 5) in keys[i] for i in range(3)))
    for sequence in ([f for f in frames if f >= reference_frame],
                     [f for f in reversed(frames) if f < reference_frame]):
        previous = reference_euler.copy()
        for frame in sequence:
            points = [keys[i][round(frame, 5)] for i in range(3)]
            rotation = Euler(tuple(k.co.y for k in points), obj.rotation_mode)
            compatible = rotation.to_quaternion().to_euler(obj.rotation_mode, previous)
            for i, key in enumerate(points):
                delta = compatible[i] - key.co.y
                key.co.y += delta
                key.handle_left.y += delta
                key.handle_right.y += delta
            previous = compatible
    for curve in curves.values():
        curve.update()


def apply_solve_result(context: bpy.types.Context, cam_data: Any, target_data: Any, camera_obj: bpy.types.Object, target_obj: bpy.types.Object, result_matrix: Matrix, parent_camera_local_matrix: Optional[Matrix] = None) -> bool:
    try:
        depsgraph = context.evaluated_depsgraph_get()
        use_live_matrix = is_live_layout_tweak(cam_data)
        cam_world = get_object_matrix_for_interactive_solve(camera_obj, depsgraph, use_live_matrix)
        
        cam_loc, cam_rot, cam_scale = cam_world.decompose()
        M_cam_old_unscaled = Matrix.LocRotScale(cam_loc, cam_rot, Vector((1.0, 1.0, 1.0)))
        
        if cam_data.solve_mode == 'OBJECT':
            target_world = get_object_matrix_for_interactive_solve(target_obj, depsgraph, use_live_matrix)
            try: delta_M = M_cam_old_unscaled @ result_matrix.inverted()
            except ValueError: return False
            
            orig_scale = target_obj.matrix_world.to_scale()
            new_mat = delta_M @ target_world
            loc, rot, _ = new_mat.decompose()
            set_world_matrix_continuous(target_obj, Matrix.LocRotScale(loc, rot, orig_scale))
            pins, _ = get_pins(cam_data, target_data)
            for pin in pins: pin.pos_3d = delta_M @ Vector(pin.pos_3d)
            return True
            
        elif cam_data.solve_mode == 'PARENT':
            parent_obj = camera_obj.parent
            if not parent_obj: return False
            
            M_parent_world = get_object_matrix_for_interactive_solve(parent_obj, depsgraph, use_live_matrix)
            M_cam_world = cam_world.copy()
            
            if parent_camera_local_matrix is not None:
                M_cam_local = parent_camera_local_matrix.copy()
            else:
                try: M_cam_local = M_parent_world.inverted() @ M_cam_world
                except ValueError: return False
            
            target_loc, target_rot, _ = result_matrix.decompose()
            M_cam_world_target = Matrix.LocRotScale(target_loc, target_rot, cam_scale)
            
            try: M_parent_world_target = M_cam_world_target @ M_cam_local.inverted()
            except ValueError: return False
            
            set_world_matrix_continuous(parent_obj, M_parent_world_target)
            return True
            
        else: # CAMERA
            loc, rot, _ = result_matrix.decompose()
            set_world_matrix_continuous(camera_obj, Matrix.LocRotScale(loc, rot, cam_scale))
            return True
            
    except Exception as e:
        target_data.last_error = f"Application Error"
        return False

# ==========================================
# 3. Operators
# ==========================================
class PinSolverBaseOperator(Operator):
    @classmethod
    def poll(cls, context):
        return (context.scene.camera and context.scene.camera.type == 'CAMERA' and
                context.scene.camera.pinsolver_data.ui_mode != 'RECONSTRUCTION')

_pick_radius_handle = None
_pick_radius_state = None


@bpy.app.handlers.persistent
def clear_pick_radius_overlay(*args):
    global _pick_radius_handle, _pick_radius_state
    depth_pick.cancel_all()
    magnifier.clear()
    if _pick_radius_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_pick_radius_handle, 'WINDOW')
    _pick_radius_handle = None
    _pick_radius_state = None
    if bpy.context.workspace:
        bpy.context.workspace.status_text_set(None)


def draw_pick_radius_overlay():
    state = _pick_radius_state
    context = bpy.context
    if state is None or context.region is None or context.region.as_pointer() != state[0]:
        return
    _, xy, size = state
    draw_circle_outline(xy.x, xy.y, size, (0.85, 0.85, 0.85, 0.8))


def update_pick_radius_overlay(context, event, targets=None):
    global _pick_radius_handle, _pick_radius_state
    if event.type not in {'MOUSEMOVE', 'LEFT_ALT', 'RIGHT_ALT', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE',
            'NUMPAD_PLUS', 'NUMPAD_MINUS', 'EQUAL', 'MINUS'}:
        return False
    region, rv3d, x, y = get_3d_region_context(context, event, cross_window=True)
    _pick_radius_state = None
    if region is None or not (0 <= x < region.width and 0 <= y < region.height):
        redraw_all_3d_views(context)
        return False
    is_cloud = pointcloud.has_points(context, targets)
    context.workspace.status_text_set("Click: Pick | Esc / RMB: Cancel | Alt: Snap" +
        (" | Wheel Up / -: Smaller | Wheel Down / +: Larger" if is_cloud else ""))
    resized = False
    if is_cloud:
        settings = context.scene.pinsolver_settings
        if event.value == 'PRESS' and event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'NUMPAD_PLUS', 'NUMPAD_MINUS', 'EQUAL', 'MINUS'}:
            grow = event.type in {'WHEELDOWNMOUSE', 'NUMPAD_PLUS', 'EQUAL'}
            settings.pointcloud_circle_radius = max(4, min(256, settings.pointcloud_circle_radius + (2 if grow else -2)))
            resized = True
        _pick_radius_state = (region.as_pointer(), Vector((x, y)), settings.pointcloud_circle_radius)
    if _pick_radius_handle is None:
        _pick_radius_handle = bpy.types.SpaceView3D.draw_handler_add(draw_pick_radius_overlay, (), 'WINDOW', 'POST_PIXEL')
    redraw_all_3d_views(context)
    return resized


def draw_point_pick_options(layout, settings):
    layout.separator()
    layout.prop(settings, "force_vertex_snap")


class PinSolverPickMixin:
    def invoke_common(self, context, target_state):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        cam_data.show_overlays = True
        pins, active_idx = get_pins(cam_data, target_data)
        idx = self.target_index if self.target_index != -1 else active_idx
        if idx < 0 or idx >= len(pins): return {'CANCELLED'}
        self.target_index = idx
        target_data.picking_state = target_state
        target_data.picking_index = idx
        
        self.pick_countdown = 0
        self.pick_x = 0
        self.pick_y = 0
        self._timer = context.window_manager.event_timer_add(0.02, window=context.window)
        
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("Click: Pick | Esc / RMB: Cancel" + (" | Alt: Vertex Snap" if target_state == 'PICK_3D' else ""))
        return {'RUNNING_MODAL'}
        
    def _clean(self, context):
        if hasattr(self, '_timer') and self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        clear_pick_radius_overlay()

class PINSOLVER_OT_toggle_show_pins(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_toggle_show_pins"
    bl_label = "Toggle Show Pins"
    bl_description = "Toggle visibility of all pins and overlays in the 3D viewport"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context):
        return bool(context.scene.camera and context.scene.camera.type == 'CAMERA')

    def execute(self, context):
        cam_data = context.scene.camera.pinsolver_data
        cam_data.show_overlays = not cam_data.show_overlays
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_set_solve_target(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_set_solve_target"
    bl_label = "Set Solve Target"
    bl_description = "Change the target object to be aligned by the solver"
    bl_options = {'REGISTER', 'UNDO'}
    target: StringProperty()
    def execute(self, context):
        cam_data = context.scene.camera.pinsolver_data
        cam_data.solve_mode = self.target
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_toggle_pin_mode(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_toggle_pin_mode"
    bl_label = "Toggle Pin Property"
    bl_description = "Toggle the participation of this pin in calculations"
    bl_options = {'REGISTER', 'UNDO'}
    mode: StringProperty()
    index: IntProperty(default=-1)
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        pins, active_idx = get_pins(cam_data, target_data)
        idx = self.index if self.index != -1 else active_idx
        if 0 <= idx < len(pins):
            pin = pins[idx]
            if self.mode == 'SOLVE': pin.use_initial = not pin.use_initial
            elif self.mode == 'TWEAK': pin.use_tweak = not pin.use_tweak
            update_reproj_errors(context, cam_data, target_data, force_update=True)
            redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_add_target(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_add_target"
    bl_label = "Add Target"
    bl_description = "Add a new Object target slot to align"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        cam_data = context.scene.camera.pinsolver_data
        cam_data.target_objects.add()
        cam_data.active_target_index = len(cam_data.target_objects) - 1
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_remove_target(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_remove_target"
    bl_label = "Remove Target"
    bl_description = "Remove the selected Object target slot"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        cam_data = context.scene.camera.pinsolver_data
        idx = cam_data.active_target_index
        if 0 <= idx < len(cam_data.target_objects):
            cam_data.target_objects.remove(idx)
            cam_data.active_target_index = max(0, idx - 1)
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_add_pin(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_add_pin"
    bl_label = "Add Pin"
    bl_description = "Add a new pin to the list"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        cam_data.show_overlays = True
        pins, active_idx = get_pins(cam_data, target_data)
        idx = len(pins)
        new_pin = pins.add()
        new_pin.name = f"Pin {idx + 1}"
        new_pin.color = (*colorsys.hsv_to_rgb((idx * 0.618) % 1.0, 0.85, 1.0), 1.0)
        new_pin.pos_2d = (0.5, 0.5)
        new_pin.has_valid_3d = True
        set_pin_3d_provenance(new_pin, False)
        new_pin.reproj_error = -1.0 
        
        cam = context.scene.camera
        if cam:
            offset_dist = context.scene.pinsolver_settings.add_pin_offset
            offset = cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -offset_dist))
            new_pin.pos_3d = cam.matrix_world.translation + offset
        if cam_data.ui_mode == 'LAYOUT' and context.scene.pinsolver_settings.cursor_new_pins:
            new_pin.pos_3d = context.scene.cursor.location
            
        set_pin_idx(cam_data, target_data, idx)
        new_pin.id_data.update_tag()
        redraw_all_3d_views(context)
        return {'FINISHED'}

def remove_pin_with_animation(pins, index):
    owner = pins[index].id_data
    prefix = pins[index].path_from_id()
    removed = [(fc.data_path, fc.array_index, [k.co.x for k in fc.keyframe_points])
               for fc in action_fcurves_for_datablock(owner)
               if fc.data_path.startswith(prefix + '.')]
    for path, channel, frames in removed:
        property_name = path[len(prefix) + 1:]
        delete_index = channel if pins[index].bl_rna.properties[property_name].is_array else -1
        for frame in frames:
            owner.keyframe_delete(data_path=path, index=delete_index, frame=frame)
    shifted = [(pins[i].path_from_id(), pins[i-1].path_from_id()) for i in range(index+1, len(pins))]
    for curve in action_fcurves_for_datablock(owner):
        for old, new in shifted:
            if curve.data_path.startswith(old + '.'):
                curve.data_path = new + curve.data_path[len(old):]
                break
    pins.remove(index)
    owner.update_tag()


def clear_pins_with_animation(pins):
    for index in reversed(range(len(pins))):
        remove_pin_with_animation(pins, index)


class PINSOLVER_OT_remove_pin(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_remove_pin"
    bl_label = "Remove Pin"
    bl_description = "Remove the selected pin from the list"
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty(default=-1)
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        pins, active_idx = get_pins(cam_data, target_data)
        idx = self.index if self.index != -1 else active_idx
        if 0 <= idx < len(pins): remove_pin_with_animation(pins, idx)
        set_pin_idx(cam_data, target_data, max(0, min(active_idx, len(pins) - 1)))
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_clear_pins(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_clear_pins"
    bl_label = "Clear All Pins"
    bl_description = "Remove all pins from the list (WARNING: Cannot be undone easily)"
    bl_options = {'REGISTER', 'UNDO'}
    
    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)
        
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        pins, _ = get_pins(cam_data, target_data)
        clear_pins_with_animation(pins)
        set_pin_idx(cam_data, target_data, 0)
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_solve(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_solve"
    bl_label = "Solve Alignment"
    bl_description = "Calculate and apply the camera/object pose based on active pins"
    bl_options = {'REGISTER', 'UNDO'}
    
    target_mode: StringProperty(default='initial')
    
    def execute(self, context):
        cam_data, target_data, target_obj = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}

        _, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
        if rv3d and rv3d.view_perspective != 'CAMERA':
            rv3d.view_perspective = 'CAMERA'
        cam_data.show_overlays = True
        if cam_data.target_clip:
            sync_clip_camera_from_scene(context, cam_data)
            context.view_layer.update()

        success, result = solve_camera_pose(context, cam_data, target_data, context.scene.camera, target_mode=self.target_mode)
        if success and result:
            if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, result):
                context.view_layer.update()
                auto_key_solve_result(context, cam_data, context.scene.camera, target_obj, include_camera_data=(cam_data.ui_mode in {'LAYOUT', 'MATCHMOVE'}))
                schedule_error_update() 
        return {'FINISHED'}

class PINSOLVER_OT_sync_clip(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_sync_clip"
    bl_label = "Sync Lens"
    bl_description = "Manually push Blender camera lens parameters into the target Movie Clip tracking camera"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        cam_data = context.scene.camera.pinsolver_data
        if not cam_data.target_clip: return {'CANCELLED'}
        clip = cam_data.target_clip
        trk_cam = clip.tracking.camera
        
        if trk_cam.k1 != 0.0 or trk_cam.k2 != 0.0 or trk_cam.k3 != 0.0:
            trk_cam.distortion_model = 'POLYNOMIAL'
            
        if not sync_clip_camera_from_scene(context, cam_data):
            self.report({'WARNING'}, "Could not sync camera parameters to Clip")
            
        return {'FINISHED'}

class PINSOLVER_OT_pick_2d(PinSolverBaseOperator, PinSolverPickMixin):
    bl_idname = "view3d.pinsolver_pick_2d"
    bl_label = "Pick 2D"
    bl_description = "Pick a new 2D (U,V) position for the selected pin by clicking in the Camera View"
    bl_options = {'REGISTER', 'UNDO'}
    target_index: IntProperty(default=-1)
    
    def modal(self, context, event):
        magnifier.update(context, event, 'PICK_2D')
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data or target_data.picking_state != 'PICK_2D' or target_data.picking_index != self.target_index:
            self._clean(context)
            return {'CANCELLED'}
            
        if event.type == 'TIMER':
            if hasattr(self, 'pick_countdown') and self.pick_countdown > 0:
                self.pick_countdown -= 1
                if self.pick_countdown == 0:
                    self._do_pick(context, cam_data, target_data)
                    target_data.picking_state = 'NONE'
                    update_reproj_errors(context, cam_data, target_data, force_update=True)
                    redraw_all_3d_views(context)
                    self._clean(context)
                    return {'FINISHED'}
            return {'PASS_THROUGH'}

        if event.type in {'LEFTMOUSE', 'MOUSE_LMB_2X'} and event.value == 'PRESS':
            self.pick_x = event.mouse_x
            self.pick_y = event.mouse_y
            self.pick_countdown = PinSolverConfig.PICK_DELAY_FRAMES
            return {'RUNNING_MODAL'}
            
        elif event.type in {'RIGHTMOUSE', 'ESC'}:
            target_data.picking_state = 'NONE'
            redraw_all_3d_views(context)
            self._clean(context)
            return {'CANCELLED'}
            
        return {'PASS_THROUGH'}

    def _do_pick(self, context, cam_data, target_data):
        class DummyEvent:
            mouse_x = self.pick_x
            mouse_y = self.pick_y
        region, rv3d, rx, ry = get_3d_region_context(context, DummyEvent(), cross_window=True)
        
        if not region or not rv3d: return
        pins, _ = get_pins(cam_data, target_data)
        pin = pins[self.target_index]
        
        if cam_data.use_distortion_overlay:
            u_dist, v_dist = mouse_to_distorted_uv(context, rx, ry, region, rv3d)
            pin.pos_2d = (u_dist, v_dist)
        else:
            bounds = get_camera_frame_bounds(context, region, rv3d)
            if bounds:
                bw = max(1e-4, bounds[2] - bounds[0])
                bh = max(1e-4, bounds[3] - bounds[1])
                pin.pos_2d = ((rx - bounds[0]) / bw, (ry - bounds[1]) / bh)
        
    def invoke(self, context, event):
        return self.invoke_common(context, 'PICK_2D')

class PINSOLVER_OT_pick_3d(PinSolverBaseOperator, PinSolverPickMixin):
    bl_idname = "view3d.pinsolver_pick_3d"
    bl_label = "Pick 3D"
    bl_description = "Pick visible geometry; Alt snaps to mesh vertices or visible point-cloud depth samples"
    bl_options = {'REGISTER', 'UNDO'}
    target_index: IntProperty(default=-1)
    
    def modal(self, context, event):
        magnifier.update(context, event, 'PICK_3D')
        cam_data, target_data, _ = get_active_target_data(context)
        if update_pick_radius_overlay(context, event):
            return {'RUNNING_MODAL'}
        if not target_data or target_data.picking_state != 'PICK_3D' or target_data.picking_index != self.target_index:
            self._clean(context)
            return {'CANCELLED'}
        if getattr(self, '_depth_request', None) is not None and event.type not in {'TIMER', 'RIGHTMOUSE', 'ESC'}:
            return {'RUNNING_MODAL'}
            
        if event.type == 'TIMER':
            if hasattr(self, 'pick_countdown') and self.pick_countdown > 0:
                self.pick_countdown -= 1
                if self.pick_countdown == 0:
                    if self._do_pick(context, cam_data, target_data) is False:
                        self.pick_countdown = 1
                        return {'RUNNING_MODAL'}
                    target_data.picking_state = 'NONE'
                    update_reproj_errors(context, cam_data, target_data, force_update=True)
                    redraw_all_3d_views(context)
                    self._clean(context)
                    return {'FINISHED'}
            return {'PASS_THROUGH'}

        if event.type in {'LEFTMOUSE', 'MOUSE_LMB_2X'} and event.value == 'PRESS':
            self.pick_x = event.mouse_x
            self.pick_y = event.mouse_y
            self.is_alt_pressed = event.alt
            self.pick_countdown = PinSolverConfig.PICK_DELAY_FRAMES
            return {'RUNNING_MODAL'}
            
        elif event.type in {'RIGHTMOUSE', 'ESC'}:
            target_data.picking_state = 'NONE'
            redraw_all_3d_views(context)
            self._clean(context)
            return {'CANCELLED'}
            
        return {'PASS_THROUGH'}

    def _do_pick(self, context, cam_data, target_data):
        class DummyEvent:
            mouse_x = self.pick_x
            mouse_y = self.pick_y
        region, rv3d, rx, ry = get_3d_region_context(context, DummyEvent(), cross_window=True)
        
        if not region or not rv3d: return
        origin = region_2d_to_origin_3d(region, rv3d, (rx, ry))
        direction = region_2d_to_vector_3d(region, rv3d, (rx, ry))
        settings = context.scene.pinsolver_settings
        snap = getattr(self, 'is_alt_pressed', False) or settings.force_vertex_snap
        request = getattr(self, '_depth_request', None)
        if request is None and pointcloud.has_points(context):
            self._depth_request = depth_pick.Request(region, context.scene, rx, ry,
                settings.pointcloud_circle_radius, snap, True)
            redraw_all_3d_views(context)
            return False
        if request is not None and not request.done and not request.timed_out:
            return False
        hit, loc = safe_ray_cast(context, origin, direction, include_points=False)
        mesh_location = loc.copy() if hit else None
        if request is not None:
            request.cancel()
            self._depth_request = None
            if request.point is not None:
                depth_location = Vector(request.point)
                depth_distance = (depth_location-origin).dot(direction)
                mesh_distance = (mesh_location-origin).dot(direction) if hit else float('inf')
                tolerance = max(1e-5, abs(depth_distance)*0.0001)
                if depth_distance < mesh_distance-tolerance:
                    hit, loc, mesh_location = True, depth_location, None
            elif request.error or request.timed_out:
                self.report({'WARNING'}, request.error or "Viewport depth read timed out")
        if hit and mesh_location is not None and snap:
            hit, loc = safe_ray_cast(context, origin, direction, snap_to_vertex=True, include_points=False)
        
        if hit:
            pins, _ = get_pins(cam_data, target_data)
            pins[self.target_index].pos_3d = loc
            pins[self.target_index].has_valid_3d = True 
            set_pin_3d_provenance(pins[self.target_index], False)
        else:
            self.report({'WARNING'}, "No visible depth or mesh surface at the pick position")
        return True
        
    def invoke(self, context, event):
        return self.invoke_common(context, 'PICK_3D')

class PINSOLVER_OT_pin_from_cursor(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_pin_from_cursor"
    bl_label = "Set Pin from 3D Cursor"
    bl_description = "Set the active pin's 3D position to the 3D Cursor"
    bl_options = {'REGISTER', 'UNDO'}
    to_2d: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return "Project the 3D Cursor onto the active 2D pin in Camera View" if properties.to_2d else "Set the active 3D pin to the 3D Cursor"

    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data:
            return {'CANCELLED'}
        pins, index = get_pins(cam_data, target_data)
        if index < 0 or index >= len(pins):
            return {'CANCELLED'}
        if self.to_2d:
            region, rv3d, _, _ = get_3d_region_context(context)
            if pins[index].is_track_linked or rv3d is None or rv3d.view_perspective != 'CAMERA':
                self.report({'WARNING'}, "2D cursor projection requires a manual pin in Camera View")
                return {'CANCELLED'}
            cursor = context.scene.cursor.location
            camera = get_camera_unscaled_matrix(context.scene.camera, context.evaluated_depsgraph_get())
            if (camera.inverted() @ cursor).z >= 0:
                self.report({'WARNING'}, "3D Cursor is behind the camera")
                return {'CANCELLED'}
            pixel = location_3d_to_region_2d(region, rv3d, cursor)
            bounds = get_camera_frame_bounds(context, region, rv3d)
            if pixel is None or bounds is None:
                return {'CANCELLED'}
            if cam_data.use_distortion_overlay:
                uv = mouse_to_distorted_uv(context, pixel.x, pixel.y, region, rv3d)
            else:
                uv = ((pixel.x-bounds[0])/(bounds[2]-bounds[0]), (pixel.y-bounds[1])/(bounds[3]-bounds[1]))
            pins[index].pos_2d = uv
        else:
            pins[index].pos_3d = context.scene.cursor.location
            pins[index].has_valid_3d = True
            set_pin_3d_provenance(pins[index], False)
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        redraw_all_3d_views(context)
        return {'FINISHED'}


class PINSOLVER_OT_auto_raycast_single(Operator):
    bl_idname = "view3d.pinsolver_auto_raycast_single"
    bl_label = "Raycast 3D"
    bl_description = "Automatically shoot a laser from the camera through this 2D Pin to find its 3D position"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        
        cam_region, cam_rv3d = _get_active_camera_view(context)

        if not cam_region or not cam_rv3d:
            self.report({'WARNING'}, "Requires an active Camera View viewport")
            return {'CANCELLED'}
            
        bounds = get_camera_frame_bounds(context, cam_region, cam_rv3d)
        if not bounds: return {'CANCELLED'}
        
        pins, active_idx = get_pins(cam_data, target_data)
        if active_idx < 0 or active_idx >= len(pins): return {'CANCELLED'}
        pin = pins[active_idx]
        
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        if p2d is None: return {'CANCELLED'}
        
        px = get_pin_pixel_coords(context, p2d, bounds=bounds)
        if px is None: return {'CANCELLED'}
        
        origin = region_2d_to_origin_3d(cam_region, cam_rv3d, px)
        direction = region_2d_to_vector_3d(cam_region, cam_rv3d, px)
        if not origin or not direction: return {'CANCELLED'}
        
        hit, loc = raycast_pin_from_current_camera(context, cam_data, pin)
        if hit:
            pin.pos_3d = loc
            pin.has_valid_3d = True 
            set_pin_3d_provenance(pin, False)
            update_reproj_errors(context, cam_data, target_data, force_update=True)
            redraw_all_3d_views(context)
            return {'FINISHED'}
        else:
            self.report({'WARNING'}, "Raycast missed geometry")
            return {'CANCELLED'}

class PINSOLVER_OT_edit_pins(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_edit_pins"
    bl_label = "Interactive Pin Editor"
    bl_description = "Interactively adjust pin positions (drag to move, A to add, X to delete) without solving"
    bl_options = {'REGISTER', 'UNDO'}
    dragging_idx: IntProperty(default=-1)
    dragging_type: StringProperty(default='NONE')

    def modal(self, context, event):
        cam_data, target_data, _ = get_active_target_data(context)
        if not cam_data or not target_data or not cam_data.is_edit_mode:
            magnifier.clear('EDIT')
            return {'FINISHED'}
        magnifier.update(context, event, 'EDIT', dragging=self.dragging_idx >= 0)

        if event.type == 'Z' and event.ctrl and event.value == 'PRESS':
            self.dragging_idx = -1
            self.dragging_type = 'NONE'
            return {'PASS_THROUGH'}

        region, rv3d, rx, ry = get_pin_drag_context(context, event, self, cross_window=True)
        if not region: return {'PASS_THROUGH'}
        mouse_vec = Vector((rx, ry))
        pins, active_idx = get_pins(cam_data, target_data)

        if event.value == 'PRESS' and self.dragging_idx == -1:
            if event.type == 'A' and cam_data.ui_mode == 'LAYOUT':
                origin = region_2d_to_origin_3d(region, rv3d, (rx, ry))
                direction = region_2d_to_vector_3d(region, rv3d, (rx, ry))
                hit, loc = safe_ray_cast(context, origin, direction, snap_to_vertex=(event.alt or context.scene.pinsolver_settings.force_vertex_snap),
                    depth_view=(region, rv3d, rx, ry))
                if hit:
                    idx = len(pins)
                    new_pin = pins.add()
                    new_pin.name = f"Pin {idx + 1}"
                    new_pin.pos_3d = loc
                    new_pin.has_valid_3d = True 
                    set_pin_3d_provenance(new_pin, False)
                    new_pin.reproj_error = -1.0 
                    
                    if cam_data.use_distortion_overlay:
                        u_dist, v_dist = mouse_to_distorted_uv(context, rx, ry, region, rv3d)
                        new_pin.pos_2d = (u_dist, v_dist)
                    else:
                        bounds = get_camera_frame_bounds(context, region, rv3d)
                        if bounds:
                            bw = max(1e-4, bounds[2] - bounds[0])
                            bh = max(1e-4, bounds[3] - bounds[1])
                            new_pin.pos_2d = ((rx - bounds[0]) / bw, (ry - bounds[1]) / bh)
                            
                    new_pin.color = (*colorsys.hsv_to_rgb((idx * 0.618) % 1.0, 0.85, 1.0), 1.0)
                    set_pin_idx(cam_data, target_data, idx)
                    update_reproj_errors(context, cam_data, target_data, force_update=True)
                    redraw_all_3d_views(context)
                    bpy.ops.ed.undo_push(message="PinSolver: Add Pin")
                return {'RUNNING_MODAL'}
            elif event.type == 'X' and cam_data.ui_mode == 'LAYOUT':
                hover_idx, _ = get_closest_pin_item(context, cam_data, target_data, mouse_vec, region, rv3d)
                if hover_idx != -1:
                    remove_pin_with_animation(pins, hover_idx)
                    set_pin_idx(cam_data, target_data, max(0, min(active_idx, len(pins) - 1)))
                    update_reproj_errors(context, cam_data, target_data, force_update=True)
                    redraw_all_3d_views(context)
                    bpy.ops.ed.undo_push(message="PinSolver: Delete Pin")
                return {'RUNNING_MODAL'}

        if event.type in {'LEFTMOUSE', 'MOUSE_LMB_2X'}:
            if event.value == 'PRESS':
                prefer = 'NONE'
                if event.shift and cam_data.ui_mode == 'LAYOUT': prefer = '2D'
                elif event.ctrl: prefer = '3D'

                closest_idx, closest_type = get_closest_pin_item(context, cam_data, target_data, mouse_vec, region, rv3d, prefer)
                if closest_idx != -1:
                    if cam_data.ui_mode == 'MATCHMOVE' and closest_type == '2D':
                        return {'PASS_THROUGH'}
                        
                    self.dragging_idx = closest_idx
                    self.dragging_type = closest_type
                    self._precision_drag = PrecisionDrag((event.mouse_x, event.mouse_y))
                    self._drag_region = region
                    magnifier.update(context, event, 'EDIT', dragging=True)
                    set_pin_idx(cam_data, target_data, closest_idx)
                    redraw_all_3d_views(context)
                    return {'RUNNING_MODAL'}
                return {'PASS_THROUGH'}
            elif event.value == 'RELEASE':
                if self.dragging_idx != -1:
                    self.dragging_idx = -1
                    self.dragging_type = 'NONE'
                    bpy.ops.ed.undo_push(message="PinSolver: Move Pin")
                    return {'RUNNING_MODAL'}
                return {'PASS_THROUGH'}
                
        elif event.type == 'MOUSEMOVE' and self.dragging_idx != -1:
            if self.dragging_idx < len(pins):
                pin = pins[self.dragging_idx]
                if event.shift and not self._precision_drag.precision:
                    anchor = pin_drag_anchor(context, cam_data, pin, self.dragging_type, region, rv3d)
                    if anchor is not None:
                        self._precision_drag.begin_precision((region.x+anchor[0], region.y+anchor[1]))
                px, py = self._precision_drag.update((event.mouse_x, event.mouse_y), event.shift)
                rx, ry = px-region.x, py-region.y
                if self.dragging_type == '2D' and cam_data.ui_mode == 'LAYOUT':
                    if cam_data.use_distortion_overlay:
                        u_dist, v_dist = mouse_to_distorted_uv(context, rx, ry, region, rv3d)
                        pin.pos_2d = (u_dist, v_dist)
                    else:
                        bounds = get_camera_frame_bounds(context, region, rv3d)
                        if bounds:
                            bw = max(1e-4, bounds[2] - bounds[0])
                            bh = max(1e-4, bounds[3] - bounds[1])
                            pin.pos_2d = ((rx - bounds[0]) / bw, (ry - bounds[1]) / bh)
                elif self.dragging_type == '3D':
                    origin = region_2d_to_origin_3d(region, rv3d, (rx, ry))
                    direction = region_2d_to_vector_3d(region, rv3d, (rx, ry))
                    hit, loc = safe_ray_cast(context, origin, direction, snap_to_vertex=(event.alt or context.scene.pinsolver_settings.force_vertex_snap),
                        depth_view=(region, rv3d, rx, ry))
                    if hit: 
                        pin.pos_3d = loc
                        pin.has_valid_3d = True 
                        set_pin_3d_provenance(pin, False)
                
                update_reproj_errors(context, cam_data, target_data, force_update=True)
                redraw_all_3d_views(context)
                magnifier.update(context, event, 'EDIT', getattr(self, '_drag_area', None), dragging=True,
                                 mouse=(region.x+rx, region.y+ry))
            return {'PASS_THROUGH'}
            
        elif event.type in {'RIGHTMOUSE', 'ESC'}:
            magnifier.clear('EDIT')
            cam_data.is_edit_mode = False; redraw_all_3d_views(context); return {'FINISHED'}
            
        return {'PASS_THROUGH'}

    def invoke(self, context, event):
        cam_data, target_data, target_obj = get_active_target_data(context)
        if not cam_data or not target_data: return {'CANCELLED'}
        
        if cam_data.is_edit_mode:
            cam_data.is_edit_mode = False
            magnifier.clear('EDIT')
            redraw_all_3d_views(context)
            return {'FINISHED'}
            
        cam_data.is_edit_mode = True
        cam_data.is_tweak_mode = False 
        cam_data.show_overlays = True 
        self.dragging_idx = -1
        self.dragging_type = 'NONE'
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        context.window_manager.modal_handler_add(self)
        redraw_all_3d_views(context)
        return {'RUNNING_MODAL'}

class PINSOLVER_OT_tweak(PinSolverBaseOperator):
    bl_idname = "view3d.pinsolver_tweak"
    bl_label = "Start Tweak"
    bl_description = "Interactively tweak alignment by dragging 3D pins, recalculating pose in real-time"
    bl_options = {'REGISTER', 'UNDO'}
    dragging_idx: IntProperty(default=-1)

    def _source_view_valid(self):
        try:
            return self._area.type == 'VIEW_3D' and self._area in self._window.screen.areas[:]
        except ReferenceError:
            return False

    def _auto_key_tweak_result(self, context, cam_data, target_obj, create_transform_keys=False):
        auto_key_solve_result(context, cam_data, context.scene.camera, target_obj,
            include_camera_data=(cam_data.ui_mode in {'LAYOUT', 'MATCHMOVE'}),
            create_transform_keys=(create_transform_keys and cam_data.ui_mode == 'LAYOUT'))

    def _sync_other_pins_2d(self, context, cam_data, target_data, region, rv3d, ignore_idx=-1):
        if cam_data.ui_mode != 'LAYOUT': return
        bounds = get_camera_frame_bounds(context, region, rv3d)
        if not bounds: return
        bw = max(1e-4, bounds[2] - bounds[0])
        bh = max(1e-4, bounds[3] - bounds[1])
        camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)
        
        pins, _ = get_pins(cam_data, target_data)
        for i, pin in enumerate(pins):
            if i == ignore_idx: continue
            if not pin.use_tweak or not pin.has_valid_3d: continue
            
            c2d_lin = location_3d_to_region_2d(region, rv3d, Vector(pin.pos_3d))
            if c2d_lin:
                u_lin = (c2d_lin.x - bounds[0]) / bw
                v_lin = (c2d_lin.y - bounds[1]) / bh
                px_u = u_lin * res_x
                py_u = (1.0 - v_lin) * res_y
                
                has_distortion = np.linalg.norm(distcoef) > 1e-8
                if HAS_OPENCV and has_distortion:
                    X_c = (px_u - camintr[0,2]) / camintr[0,0]
                    Y_c = (py_u - camintr[1,2]) / camintr[1,1]
                    pts_3d = np.array([[[X_c, Y_c, 1.0]]], dtype=np.float64)
                    pts_2d, _ = cv2.projectPoints(pts_3d, np.zeros((3,1), dtype=np.float64), np.zeros((3,1), dtype=np.float64), camintr, distcoef)
                    px_d, py_d = pts_2d[0][0][0], pts_2d[0][0][1]
                else:
                    px_d, py_d = px_u, py_u
                    
                pin.pos_2d = (px_d / res_x, 1.0 - (py_d / res_y))

    def _mouse_layout_uv(self, context, cam_data, rx, ry, region, rv3d):
        if cam_data.ui_mode != 'LAYOUT':
            return None
        if cam_data.use_distortion_overlay:
            u_dist, v_dist = mouse_to_distorted_uv(context, rx, ry, region, rv3d)
            return Vector((u_dist, v_dist))
        bounds = get_camera_frame_bounds(context, region, rv3d)
        if not bounds:
            return None
        bw = max(1e-4, bounds[2] - bounds[0])
        bh = max(1e-4, bounds[3] - bounds[1])
        return Vector(((rx - bounds[0]) / bw, (ry - bounds[1]) / bh))

    def _trigger_solve(self, context, cam_data, target_data, target_obj, is_dragging=False):
        mode = 'tweak' if is_dragging else 'initial'
        success, result = solve_camera_pose(context, cam_data, target_data, context.scene.camera, target_mode=mode)
        applied = False
        if success and result:
            if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, result):
                applied = True
                context.view_layer.update()
                if is_dragging:
                    self._auto_key_tweak_result(context, cam_data, target_obj, create_transform_keys=True)
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        context.area.tag_redraw()
        return applied

    def modal(self, context, event):
        if _active_tweak is not self:
            # A late event must not append an undo step over restored history.
            return {'CANCELLED'}
        if (not self._source_view_valid() or context.scene != self._scene or
                context.scene.camera != self._camera):
            self._clean(context)
            return {'CANCELLED'}
        cam_data, target_data, target_obj = get_active_target_data(context)
        if not cam_data or not target_data or not cam_data.is_tweak_mode: 
            self._clean(context)
            return {'CANCELLED'}
        magnifier.update(context, event, 'TWEAK', context.area, dragging=self.dragging_idx >= 0)

        if event.type == 'Z' and event.ctrl and event.value == 'PRESS':
            self.dragging_idx = -1
            return {'PASS_THROUGH'}

        if event.type == 'TIMER':
            frame_changed = getattr(self, '_sync_frame', context.scene.frame_current) != context.scene.frame_current
            if frame_changed or getattr(self, '_needs_initial_sync', False):
                self._sync_frame = context.scene.frame_current
                if frame_changed:
                    self.dragging_idx = -1
                self._needs_initial_sync = False
                region, rv3d, _, _ = get_3d_region_context(context, event, cross_window=False)
                if region and rv3d:
                    self._sync_other_pins_2d(context, cam_data, target_data, region, rv3d)
                    update_reproj_errors(context, cam_data, target_data, force_update=True)
                    redraw_all_3d_views(context)
            return {'PASS_THROUGH'}

        if event.type in {'RIGHTMOUSE', 'ESC'}:
            self._auto_key_tweak_result(context, cam_data, target_obj)
            cam_data.is_tweak_mode = False
            schedule_error_update()
            self._clean(context)
            return {'FINISHED'}

        region, rv3d, rx, ry = get_pin_drag_context(context, event, self, cross_window=False)
        if not region: return {'PASS_THROUGH'}
        mouse_vec = Vector((rx, ry))
        pins, active_idx = get_pins(cam_data, target_data)

        if event.value == 'PRESS' and self.dragging_idx == -1:
            if event.type == 'A' and cam_data.ui_mode == 'LAYOUT':
                origin = region_2d_to_origin_3d(region, rv3d, (rx, ry))
                direction = region_2d_to_vector_3d(region, rv3d, (rx, ry))
                hit, loc = safe_ray_cast(context, origin, direction,
                    snap_to_vertex=(event.alt or context.scene.pinsolver_settings.force_vertex_snap),
                    depth_view=(region, rv3d, rx, ry))
                if hit:
                    idx = len(pins)
                    new_pin = pins.add()
                    new_pin.name = f"Pin {idx + 1}"
                    new_pin.use_initial = False
                    new_pin.use_tweak = True
                    new_pin.pos_3d = loc
                    new_pin.has_valid_3d = True
                    set_pin_3d_provenance(new_pin, False)
                    new_pin.reproj_error = -1.0
                    
                    if cam_data.use_distortion_overlay:
                        u_dist, v_dist = mouse_to_distorted_uv(context, rx, ry, region, rv3d)
                        new_pin.pos_2d = (u_dist, v_dist)
                    else:
                        bounds = get_camera_frame_bounds(context, region, rv3d)
                        if bounds:
                            bw = max(1e-4, bounds[2] - bounds[0])
                            bh = max(1e-4, bounds[3] - bounds[1])
                            new_pin.pos_2d = ((rx - bounds[0]) / bw, (ry - bounds[1]) / bh)
                            
                    new_pin.color = (*colorsys.hsv_to_rgb((idx * 0.618) % 1.0, 0.85, 1.0), 1.0)
                    set_pin_idx(cam_data, target_data, idx)
                    update_reproj_errors(context, cam_data, target_data, force_update=True)
                    redraw_all_3d_views(context)
                    bpy.ops.ed.undo_push(message="PinSolver: Add Pin")
                return {'RUNNING_MODAL'}
            elif event.type in {'X', 'I', 'T'}:
                hover_idx = get_closest_pin_index(context, cam_data, target_data, mouse_vec, is_tweak=True, region=region, rv3d=rv3d)
                if hover_idx != -1:
                    if event.type == 'X':
                        if cam_data.ui_mode == 'LAYOUT':
                            remove_pin_with_animation(pins, hover_idx)
                            set_pin_idx(cam_data, target_data, max(0, min(active_idx, len(pins) - 1)))
                            update_reproj_errors(context, cam_data, target_data, force_update=True)
                            redraw_all_3d_views(context)
                            bpy.ops.ed.undo_push(message="PinSolver: Delete Pin")
                        return {'RUNNING_MODAL'}
                    elif event.type == 'I': pins[hover_idx].use_initial = not pins[hover_idx].use_initial
                    elif event.type == 'T' and cam_data.ui_mode == 'LAYOUT': pins[hover_idx].use_tweak = not pins[hover_idx].use_tweak
                    self._trigger_solve(context, cam_data, target_data, target_obj, is_dragging=True)
                    bpy.ops.ed.undo_push(message="PinSolver: Tweak Pin")
                return {'RUNNING_MODAL'}

        if event.type in {'LEFTMOUSE', 'MOUSE_LMB_2X'}:
            if event.value == 'PRESS':
                closest_idx = get_closest_pin_index(context, cam_data, target_data, mouse_vec, mode_filter='TWEAK', is_tweak=True, region=region, rv3d=rv3d)
                if closest_idx != -1:
                    self.dragging_idx = closest_idx
                    self._precision_drag = PrecisionDrag((event.mouse_x, event.mouse_y))
                    self._drag_region = region
                    magnifier.update(context, event, 'TWEAK', context.area, dragging=True)
                    mouse_uv = self._mouse_layout_uv(context, cam_data, rx, ry, region, rv3d)
                    if mouse_uv is not None:
                        self.drag_uv_offset = Vector(pins[closest_idx].pos_2d) - mouse_uv
                    else:
                        self.drag_uv_offset = Vector((0.0, 0.0))
                    set_pin_idx(cam_data, target_data, closest_idx)
                    self._sync_other_pins_2d(context, cam_data, target_data, region, rv3d, ignore_idx=closest_idx)
                    context.area.tag_redraw()
                    return {'RUNNING_MODAL'}
                return {'PASS_THROUGH'}
            elif event.value == 'RELEASE':
                if self.dragging_idx != -1:
                    self.dragging_idx = -1
                    self.drag_uv_offset = Vector((0.0, 0.0))
                    bpy.ops.ed.undo_push(message="PinSolver: Move Pin")
                    return {'RUNNING_MODAL'}
                return {'PASS_THROUGH'}
                
        elif event.type == 'MOUSEMOVE' and self.dragging_idx != -1:
            if self.dragging_idx < len(pins):
                pin = pins[self.dragging_idx]
                px, py = self._precision_drag.update((event.mouse_x, event.mouse_y), event.shift)
                rx, ry = px-region.x, py-region.y
                if cam_data.ui_mode == 'LAYOUT':
                    mouse_uv = self._mouse_layout_uv(context, cam_data, rx, ry, region, rv3d)
                    if mouse_uv is not None:
                        uv = mouse_uv + getattr(self, "drag_uv_offset", Vector((0.0, 0.0)))
                        pin.pos_2d = (uv.x, uv.y)
                # The image frame is stable, but rv3d catches up with the solved
                # camera on redraw. Use its current bounds with the new optics.
                focus_bounds = get_camera_frame_bounds(context, region, rv3d)
                self._trigger_solve(context, cam_data, target_data, target_obj, is_dragging=True)
                focus = pin_drag_anchor(context, cam_data, pin, '2D', region, rv3d, bounds=focus_bounds)
                if focus is None:
                    focus = (rx, ry)
                magnifier.update(context, event, 'TWEAK', getattr(self, '_drag_area', context.area), dragging=True,
                                 mouse=(region.x+focus[0], region.y+focus[1]))
            return {'PASS_THROUGH'}
            
        return {'PASS_THROUGH'}

    def invoke(self, context, event):
        global _active_tweak
        cam_data, target_data, target_obj = get_active_target_data(context)
        if not cam_data or not target_data: return {'CANCELLED'}
        
        if cam_data.is_tweak_mode:
            self._auto_key_tweak_result(context, cam_data, target_obj)
            cam_data.is_tweak_mode = False
            schedule_error_update()
            stop_tweak()
            return {'FINISHED'}
            
        if cam_data.solve_mode == 'PARENT' and not context.scene.camera.parent: return {'CANCELLED'}
        if context.window is None or context.area is None or context.area.type != 'VIEW_3D':
            return {'CANCELLED'}

        stop_tweak()
        self._scene, self._camera = context.scene, context.scene.camera
        self._wm = context.window_manager
        self._window, self._area = context.window, context.area
        
        region, rv3d, _, _ = get_3d_region_context(context, cross_window=False)
        
        self._needs_initial_sync = False
        self._sync_frame = context.scene.frame_current
        if rv3d and rv3d.view_perspective != 'CAMERA':
            rv3d.view_perspective = 'CAMERA'
            self._needs_initial_sync = True
        else:
            if region and rv3d: self._sync_other_pins_2d(context, cam_data, target_data, region, rv3d)
        
        cam_data.is_tweak_mode = True
        cam_data.is_edit_mode = False 
        cam_data.show_overlays = True 
        self.dragging_idx = -1
        self.drag_uv_offset = Vector((0.0, 0.0))
        
        self._timer = context.window_manager.event_timer_add(0.02, window=context.window)
        _active_tweak = self
        
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        context.window_manager.modal_handler_add(self)
        redraw_all_3d_views(context)
        return {'RUNNING_MODAL'}

    def _clean(self, context):
        global _active_tweak
        if hasattr(self, '_timer') and self._timer:
            try:
                self._wm.event_timer_remove(self._timer)
            except (ReferenceError, RuntimeError):
                pass
            self._timer = None
        if _active_tweak is self:
            try:
                self._camera.pinsolver_data.is_tweak_mode = False
            except ReferenceError:
                pass
            _active_tweak = None
            magnifier.clear('TWEAK')
            redraw_all_3d_views(context)

    def cancel(self, context):
        self._clean(context)
        
# ==========================================
# 3.5. Matchmove Engine Operators
# ==========================================
class PINSOLVER_OT_send_to_layout(Operator):
    bl_idname = "view3d.pinsolver_send_to_layout"
    bl_label = "Send to Layout"
    bl_description = "Clear current Layout pins and send visible trackers to Layout mode for manual tweaking"
    bl_options = {'REGISTER', 'UNDO'}
    
    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)
    
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        
        clear_pins_with_animation(target_data.layout_pins)
        
        added = 0
        for p in target_data.mm_pins:
            if not p.use_initial or not p.has_valid_3d: continue 
            p2d = get_current_pin_pos_2d(context, cam_data, p)
            if p2d is None: continue 
            
            new_p = target_data.layout_pins.add()
            new_p.name = p.name.replace("Trk: ", "Pin_")
            new_p.pos_2d = p2d
            new_p.pos_3d = p.pos_3d
            new_p.color = p.color
            new_p.weight = p.weight
            new_p.use_initial = True
            new_p.use_tweak = True
            new_p.reproj_error = -1.0
            added += 1
            
        cam_data.ui_mode = 'LAYOUT'
        target_data.layout_pin_idx = 0
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        
        self.report({'INFO'}, f"Sent {added} pins to Layout Mode for tweaking.")
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_sync_trackers(Operator):
    bl_idname = "view3d.pinsolver_sync_trackers"
    bl_label = "Sync 2D Trackers"
    bl_description = "Import or update 2D Pins from the selected Tracking Layer in the Movie Clip Editor"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data or not cam_data.target_clip:
            self.report({'WARNING'}, "Target Clip is not set")
            return {'CANCELLED'}
            
        clip = cam_data.target_clip
        try:
            idx = int(cam_data.tracking_object_idx)
            tracks = clip.tracking.objects[idx].tracks
        except:
            self.report({'WARNING'}, "Invalid Track Layer")
            return {'CANCELLED'}
            
        if not tracks:
            self.report({'WARNING'}, "No tracks found in the active layer")
            return {'CANCELLED'}
            
        cam_data.show_overlays = True
        
        pins, _ = get_pins(cam_data, target_data)
        alive_track_names = {t.name for t in tracks}
        
        removed_count = 0
        for i in range(len(pins) - 1, -1, -1):
            if pins[i].is_track_linked and pins[i].track_name not in alive_track_names:
                remove_pin_with_animation(pins, i)
                removed_count += 1
                
        existing_pins = {p.track_name: p for p in pins if p.is_track_linked}
        added_count, updated_count = 0, 0
        
        for t in tracks:
            if t.name in existing_pins:
                updated_count += 1
            else:
                new_pin = pins.add()
                new_pin.name = f"Trk: {t.name}"
                new_pin.track_name = t.name
                new_pin.is_track_linked = True
                new_pin.use_initial = True
                new_pin.has_valid_3d = False
                set_pin_3d_provenance(new_pin, False)
                new_pin.reproj_error = -1.0
                
                if len(t.markers) > 0:
                    marker_co = get_track_marker_co(t, t.markers[0])
                    new_pin.pos_2d = (marker_co.x, marker_co.y)
                
                p_idx = len(pins) - 1
                new_pin.color = (*colorsys.hsv_to_rgb((p_idx * 0.618) % 1.0, 0.85, 1.0), 1.0)
                added_count += 1
                
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        redraw_all_3d_views(context)
        self.report({'INFO'}, f"Sync: {added_count} new, {updated_count} existing, {removed_count} removed")
        return {'FINISHED'}

class PINSOLVER_OT_auto_raycast(Operator):
    bl_idname = "view3d.pinsolver_auto_raycast"
    bl_label = "Raycast Current Tracks"
    bl_description = "Raycast currently visible linked trackers from the current camera pose to place their 3D pins"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        cam_data, target_data, _ = get_active_target_data(context)
        if not target_data: return {'CANCELLED'}
        
        cam_region, cam_rv3d = _get_active_camera_view(context)
        if not cam_region or not cam_rv3d:
            self.report({'WARNING'}, "Requires an active Camera View viewport")
            return {'CANCELLED'}
            
        bounds = get_camera_frame_bounds(context, cam_region, cam_rv3d)
        if not bounds: return {'CANCELLED'}
        
        pins, _ = get_pins(cam_data, target_data)
        hit_count = 0
        for pin in pins:
            if not pin.is_track_linked: continue
            
            p2d = get_current_pin_pos_2d(context, cam_data, pin)
            if p2d is None: continue
            
            px = get_pin_pixel_coords(context, p2d, bounds=bounds)
            if px is None: continue
            
            origin = region_2d_to_origin_3d(cam_region, cam_rv3d, px)
            direction = region_2d_to_vector_3d(cam_region, cam_rv3d, px)
            if not origin or not direction: continue
            
            hit, loc = raycast_pin_from_current_camera(context, cam_data, pin)
            if hit:
                pin.pos_3d = loc
                pin.has_valid_3d = True 
                set_pin_3d_provenance(pin, False)
                hit_count += 1
                
        update_reproj_errors(context, cam_data, target_data, force_update=True)
        redraw_all_3d_views(context)
        self.report({'INFO'}, f"Raycasted {hit_count} current tracks")
        return {'FINISHED'}

class PINSOLVER_OT_set_reference_frame(Operator):
    bl_idname = "view3d.pinsolver_set_reference_frame"
    bl_label = "Set Reference Frame"
    bl_description = "Lock the current frame as the 'Ground Truth' for 3D Pin coordinates during matchmove"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        cam_data = context.scene.camera.pinsolver_data
        cam_data.use_reference_frame_lock = True
        cam_data.reference_frame = context.scene.frame_current
        self.report({'INFO'}, f"Reference Frame set to {cam_data.reference_frame}")
        return {'FINISHED'}

class PINSOLVER_OT_set_sequence_bound(Operator):
    bl_idname = "view3d.pinsolver_set_sequence_bound"
    bl_label = "Set Range Boundary"
    bl_description = "Set the selected Custom Range boundary to the current frame"
    bl_options = {'REGISTER', 'UNDO'}
    bound: EnumProperty(items=[('START', "In", "Set In"), ('END', "Out", "Set Out")])

    def execute(self, context):
        data = context.scene.camera.pinsolver_data
        if self.bound == 'START':
            data.bake_start = context.scene.frame_current
        else:
            data.bake_end = context.scene.frame_current
        return {'FINISHED'}


class PINSOLVER_OT_bake_animation(Operator):
    bl_idname = "view3d.pinsolver_bake_animation"
    bl_label = "Sequence Solver"
    bl_description = "Solve PnP for each targeted frame and bake keyframes"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        global _sequence_refine_owner
        previous = _sequence_refine_owner
        camera = context.scene.camera
        _sequence_refine_owner = camera.pinsolver_data.as_pointer() if camera else None
        try:
            return self._execute(context)
        finally:
            _sequence_refine_owner = previous

    def _execute(self, context):
        cam_data, target_data, target_obj = get_active_target_data(context)
        if not target_data or not cam_data.target_clip:
            self.report({'WARNING'}, "Select a Movie Clip for sequence solving")
            return {'CANCELLED'}
        
        clip = cam_data.target_clip
        pins, _ = get_pins(cam_data, target_data)
        try:
            idx = int(cam_data.tracking_object_idx)
            tracks = clip.tracking.objects[idx].tracks
        except:
            self.report({'WARNING'}, "Invalid Track Layer")
            return {'CANCELLED'}
                
        if not tracks:
            self.report({'WARNING'}, "No tracks found in the active tracking layer")
            return {'CANCELLED'}
        
        range_start, range_end = get_sequence_frame_range(context, cam_data)
        reference_frame = get_sequence_reference_frame(context, cam_data)
        bake_frames = []
        if cam_data.bake_target == 'MARKERS':
            mrks = context.scene.timeline_markers
            if not mrks:
                self.report({'WARNING'}, "No Timeline Markers found")
                return {'CANCELLED'}
            bake_frames = sorted({m.frame for m in mrks
                if not cam_data.use_custom_range or range_start <= m.frame <= range_end})
        else:
            bake_frames = list(range(range_start, range_end + 1))
            
        if not bake_frames:
            self.report({'WARNING'}, "No frames in the selected bake range")
            return {'CANCELLED'}
        if not min(bake_frames) <= reference_frame <= max(bake_frames):
            self.report({'WARNING'}, "Reference Frame must be inside the bake range")
            return {'CANCELLED'}
        orig_frame = context.scene.frame_current
        motion_source = getattr(cam_data, "sequence_motion_source", 'PNP')
        if motion_source == 'MARKER_REFS' and cam_data.bake_target != 'SCENE':
            self.report({'WARNING'}, "Timeline Markers source requires Scene Range")
            return {'CANCELLED'}
        use_existing_location = motion_source == 'EXISTING'
        use_guided_location = motion_source == 'GUIDED'
        use_marker_references = motion_source == 'MARKER_REFS'
        marker_reference_frames = set()
        marker_reference_pose_by_frame = {}
        if use_marker_references:
            marker_reference_frames = {
                m.frame for m in context.scene.timeline_markers
                if range_start <= m.frame <= range_end
            }
            if not marker_reference_frames:
                self.report({'WARNING'}, "Timeline Markers source requires markers inside the scene range")
                return {'CANCELLED'}
            marker_reference_frames.add(reference_frame)
            for f in sorted(marker_reference_frames):
                context.scene.frame_set(f)
                context.view_layer.update()
                depsgraph = context.evaluated_depsgraph_get()
                marker_reference_pose_by_frame[f] = get_camera_unscaled_matrix(context.scene.camera, depsgraph)
        existing_location_by_frame = {}
        if use_existing_location or use_guided_location:
            for f in bake_frames:
                context.scene.frame_set(f)
                context.view_layer.update()
                depsgraph = context.evaluated_depsgraph_get()
                existing_location_by_frame[f] = context.scene.camera.evaluated_get(depsgraph).matrix_world.translation.copy()
        
        pins, _ = get_pins(cam_data, target_data)
        trusted_pin_names = {
            p.name for p in pins
            if p.use_initial and p.has_valid_3d and not getattr(p, "is_auto_raycast_3d", False)
        }
        valid_pin_count = sum(1 for p in pins if p.use_initial and p.has_valid_3d)
        min_sequence_pins = 2 if use_existing_location else 4
        if valid_pin_count < min_sequence_pins:
            context.scene.frame_set(orig_frame)
            context.view_layer.update()
            if use_existing_location:
                self.report({'WARNING'}, "Existing Location requires 2+ valid pins for rotation solve")
            else:
                self.report({'WARNING'}, "Sequence PnP requires 4+ valid pins")
            return {'CANCELLED'}
            
        ref_3d_pos = {p.name: Vector(p.pos_3d) for p in pins}
        
        needs_calib = any([cam_data.calib_focal_length, cam_data.calib_optical_center, cam_data.calib_k1, cam_data.calib_k2, cam_data.calib_k3])
        
        cam_ref = context.scene.camera.data
        trk_cam = clip.tracking.camera
        boundary_snapshots = []
        if cam_data.use_custom_range:
            key_target = get_solve_transform_target(cam_data, context.scene.camera, target_obj)
            if key_target:
                boundary_snapshots.extend(snapshot_range_boundaries(key_target,
                    {"location", get_rotation_key_path(key_target)}, range_start, range_end))
            data_paths = ({"lens"} if cam_data.calib_focal_length else set())
            if cam_data.calib_optical_center:
                data_paths.update({"shift_x", "shift_y"})
            boundary_snapshots.extend(snapshot_range_boundaries(cam_ref, data_paths, range_start, range_end))
        animated_lens = bool(keyed_fcurves_for_path(cam_ref, "lens"))
        input_lens_by_frame = {}
        if animated_lens:
            for f in sorted(set(bake_frames) | {reference_frame}):
                context.scene.frame_set(f)
                context.view_layer.update()
                input_lens_by_frame[f] = float(cam_ref.lens)
        if cam_data.calib_animation_mode == 'ZOOM' or animated_lens:
            context.scene.frame_set(reference_frame)
            context.view_layer.update()
            sync_clip_camera_from_scene(context, cam_data)
        else:
            sync_scene_camera_from_clip(context, cam_data)
        context.view_layer.update()
        
        # ----------------------------------------------------
        # Pass 1 - Ground Truth Calibration
        # ----------------------------------------------------
        if needs_calib and not animated_lens and cam_data.calib_animation_mode == 'STATIC' and cam_data.calib_static_method != 'CURRENT':
            static_data = []
            for f in bake_frames:
                context.scene.frame_set(f)
                success, _ = solve_camera_pose(context, cam_data, target_data, context.scene.camera, target_mode='initial', skip_calib=False)
                if success:
                    static_data.append((cam_ref.lens, cam_ref.shift_x, cam_ref.shift_y, trk_cam.k1, trk_cam.k2, trk_cam.k3))
            
            if static_data:
                np_data = np.array(static_data, dtype=np.float64)
                if cam_data.calib_static_method == 'MEDIAN':
                    s_vals = np.median(np_data, axis=0)
                else:
                    s_vals = np.mean(np_data, axis=0)
                base_lens, base_sx, base_sy, base_k1, base_k2, base_k3 = s_vals
            else:
                base_lens, base_sx, base_sy = cam_ref.lens, cam_ref.shift_x, cam_ref.shift_y
                base_k1, base_k2, base_k3 = trk_cam.k1, trk_cam.k2, trk_cam.k3
                
        elif cam_data.calib_animation_mode == 'ZOOM' or animated_lens:
            context.scene.frame_set(reference_frame)
            context.view_layer.update()
            base_lens = cam_ref.lens
            base_sx = cam_ref.shift_x
            base_sy = cam_ref.shift_y
            base_k1, base_k2, base_k3 = trk_cam.k1, trk_cam.k2, trk_cam.k3
        else: # CURRENT
            context.scene.frame_set(reference_frame)
            success, _ = solve_camera_pose(context, cam_data, target_data, context.scene.camera, target_mode='initial', skip_calib=not needs_calib)
            base_lens = cam_ref.lens
            base_sx = cam_ref.shift_x
            base_sy = cam_ref.shift_y
            base_k1, base_k2, base_k3 = trk_cam.k1, trk_cam.k2, trk_cam.k3
        
        if animated_lens and cam_data.calib_focal_length:
            # New neighboring lens keys must not change the reference's interpolated value.
            cam_ref.lens = input_lens_by_frame[reference_frame]
            cam_ref.keyframe_insert("lens", frame=reference_frame)

        if cam_data.calib_animation_mode == 'STATIC' and not animated_lens:
            if cam_data.calib_focal_length:
                apply_lens_to_scene_and_clip(context.scene.camera, clip, base_lens)
            else:
                cam_ref.lens = base_lens
            cam_ref.shift_x = base_sx
            cam_ref.shift_y = base_sy
            trk_cam.k1, trk_cam.k2, trk_cam.k3 = base_k1, base_k2, base_k3

        res_x = max(1.0, context.scene.render.resolution_x * (context.scene.render.resolution_percentage / 100.0))
        res_y = max(1.0, context.scene.render.resolution_y * (context.scene.render.resolution_percentage / 100.0))
        
        context.scene.frame_set(reference_frame)
        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        target_obj_eval = target_obj.evaluated_get(depsgraph) if target_obj else None
        target_matrix_inv = target_obj_eval.matrix_world.inverted() if target_obj_eval else Matrix.Identity(4)
        ref_local_pos = {p.name: (target_matrix_inv @ Vector(p.pos_3d)) for p in pins}
        ref_result = get_camera_unscaled_matrix(context.scene.camera, depsgraph)
        ref_key_obj = target_obj if cam_data.solve_mode == 'OBJECT' else context.scene.camera
        ref_parent_camera_local = None
        if cam_data.solve_mode == 'PARENT' and context.scene.camera.parent:
            ref_key_obj = context.scene.camera.parent
            ref_parent_camera_local = capture_parent_camera_local_matrix(context, context.scene.camera)
        ref_key_matrix = ref_key_obj.matrix_world.copy() if ref_key_obj else None
        ref_key_euler = ref_key_obj.rotation_euler.copy() if ref_key_obj else None
        
        # ----------------------------------------------------
        # Pass 2 - Chain Solving
        # ----------------------------------------------------
        success_count = 0
        insufficient_pin_frames = set()
        zoom_calibration_failures = set()
        frames_forward = [f for f in bake_frames if f >= reference_frame]
        frames_backward = sorted([f for f in bake_frames if f < reference_frame], reverse=True)
        chain_pose = ref_result.copy()
        chain_frame = reference_frame
        chain_prev_pose = None
        chain_prev_frame = None
        chain_prev2_pose = None
        chain_prev2_frame = None
        solved_pose_by_frame = {}
        candidate_records_by_frame = {}
        ambiguous_pose_frames = set()
        condition_by_frame = {}
        pin_count_by_frame = {}
        location_filter_strength = max(0.0, min(2.0, float(getattr(cam_data, "sequence_location_filter_strength", 1.0))))
        guided_location_strength = max(0.0, min(2.0, float(getattr(cam_data, "sequence_guided_location_strength", 1.0))))
        auto_raycast_new_tracks = bool(getattr(cam_data, "sequence_auto_raycast_new_tracks", False))
        auto_raycasted_count = 0
        effective_stabilize_mode = getattr(cam_data, "sequence_stabilize_mode", 'OFF')
        if location_filter_strength <= 1e-6:
            effective_stabilize_mode = 'OFF'
        use_candidate_path = motion_source == 'PNP' and effective_stabilize_mode != 'OFF'

        def record_pose_candidates(f, candidates):
            records = candidate_records_by_frame.setdefault(f, [])
            trusted_count = count_active_pose_pins(
                context, cam_data, target_data, trusted_pin_names)
            error_pin_names = trusted_pin_names if trusted_count >= 2 else None
            for pose in candidates:
                if pose is None:
                    continue
                error = pose_reprojection_error(
                    context, cam_data, target_data, pose, error_pin_names)
                if not np.isfinite(error):
                    continue
                if any(
                    get_pose_delta(existing_pose, pose)[0] <= 1e-5 and
                    get_pose_delta(existing_pose, pose)[1] <= np.deg2rad(0.01)
                    for existing_pose, _ in records
                ):
                    continue
                records.append((pose.copy(), error))
            if len(records) > 10:
                records[:] = [records[0]] + sorted(records[1:], key=lambda item: item[1])[:9]

        def keyframe_current_target(f):
            obj_to_key = target_obj if cam_data.solve_mode == 'OBJECT' else context.scene.camera
            if cam_data.solve_mode == 'PARENT' and context.scene.camera.parent:
                obj_to_key = context.scene.camera.parent
            if not obj_to_key:
                return False
            if f == reference_frame and ref_key_matrix is not None:
                set_world_matrix_continuous(obj_to_key, ref_key_matrix.copy())
                if obj_to_key.rotation_mode not in {'QUATERNION', 'AXIS_ANGLE'}:
                    obj_to_key.rotation_euler = ref_key_euler
                context.view_layer.update()
            obj_to_key.keyframe_insert(data_path="location", frame=f)
            obj_to_key.keyframe_insert(data_path=get_rotation_key_path(obj_to_key), frame=f)
            return True
            
        def raycast_new_active_tracks_after_solve():
            nonlocal auto_raycasted_count
            if not auto_raycast_new_tracks:
                return
                
            depsgraph = context.evaluated_depsgraph_get()
            tgt_inv = Matrix.Identity(4)
            if target_obj:
                try:
                    tgt_inv = target_obj.evaluated_get(depsgraph).matrix_world.inverted()
                except Exception:
                    tgt_inv = Matrix.Identity(4)
            
            for pin in pins:
                if not pin.is_track_linked or not pin.use_initial or pin.has_valid_3d:
                    continue
                if get_current_pin_pos_2d(context, cam_data, pin) is None:
                    continue
                    
                hit, loc = raycast_pin_from_current_camera(context, cam_data, pin)
                if not hit or loc is None:
                    continue

                pin.pos_3d = loc
                pin.has_valid_3d = True
                raycast_frame = context.scene.frame_current
                raycast_direction = 1 if raycast_frame >= reference_frame else -1
                set_pin_3d_provenance(pin, True, raycast_frame, raycast_direction)
                ref_3d_pos[pin.name] = Vector(loc)
                ref_local_pos[pin.name] = tgt_inv @ Vector(loc)
                auto_raycasted_count += 1

        def process_frame(f):
            nonlocal success_count, chain_pose, chain_frame, chain_prev_pose, chain_prev_frame, chain_prev2_pose, chain_prev2_frame
            nonlocal chain_lens
            context.scene.frame_set(f)
            context.view_layer.update()
            if auto_raycast_new_tracks and cam_data.calib_animation_mode == 'ZOOM' and cam_data.calib_focal_length and f != reference_frame:
                direction = 1 if f > reference_frame else -1
                for pin in pins:
                    # Rebuild generated anchors from this solve, not a previous bad zoom pose.
                    if pin.is_auto_raycast_3d and pin.auto_raycast_frame == f and pin.auto_raycast_direction == direction:
                        pin.has_valid_3d = False
            if f != reference_frame and count_active_pose_pins(context, cam_data, target_data) < min_sequence_pins:
                insufficient_pin_frames.add(f)
            
            depsgraph = context.evaluated_depsgraph_get()
            tgt_mat = target_obj.evaluated_get(depsgraph).matrix_world if target_obj else Matrix.Identity(4)
            
            for p in pins:
                if cam_data.solve_mode == 'OBJECT':
                    p.pos_3d = tgt_mat @ ref_local_pos[p.name]
                else:
                    p.pos_3d = ref_3d_pos[p.name]
                
            calibration_pose = None
            if needs_calib and (cam_data.calib_animation_mode == 'ZOOM' or animated_lens):
                static_zoom_frame = cam_data.calib_animation_mode == 'ZOOM' and not cam_data.use_dynamic_zoom
                continue_zoom_lens = cam_data.calib_animation_mode == 'ZOOM' and cam_data.calib_focal_length
                frame_lens = chain_lens if continue_zoom_lens else input_lens_by_frame.get(f, base_lens)
                if cam_data.calib_focal_length:
                    apply_lens_to_scene_and_clip(context.scene.camera, clip, frame_lens)
                else:
                    cam_ref.lens = frame_lens
                cam_ref.shift_x = base_sx
                cam_ref.shift_y = base_sy
                trk_cam.k1, trk_cam.k2, trk_cam.k3 = base_k1, base_k2, base_k3
                
                calibration_succeeded = False
                if not static_zoom_frame and (cam_data.use_dynamic_zoom or animated_lens) and f != reference_frame:
                    valid_pins = []
                    valid_p2ds = []
                    for p in pins:
                        if p.use_initial and p.has_valid_3d:
                            p2d = get_current_pin_pos_2d(context, cam_data, p)
                            if p2d is not None:
                                valid_pins.append(p)
                                valid_p2ds.append(p2d)
                                
                    if len(valid_pins) >= PinSolverConfig.MIN_PINS_FOR_CALIBRATION:
                        z_intr, z_dist, zoom_width, zoom_height = get_cv_camera_params(context, cam_data)
                        zoom_seed = extrapolate_location_pose(
                            chain_prev_pose, chain_prev_frame, chain_pose, chain_frame, f
                        ) if cam_data.calib_animation_mode == 'ZOOM' else None
                        
                        camintr_new, _, calib_rvec, calib_tvec, succ, _ = _calibrate_lens(
                            cam_data, valid_p2ds, valid_pins, zoom_width, zoom_height, z_intr, z_dist, 'initial', context.scene.camera, apply_to_blender=False, zoom_base_intrinsics=z_intr, zoom_base_distcoef=z_dist, initial_pose_matrix=zoom_seed
                        )
                        
                        if succ:
                            calibration_succeeded = True
                            if zoom_seed is not None and calib_rvec is not None and calib_tvec is not None:
                                calibration_pose = opencv_pose_to_blender_matrix(calib_rvec,calib_tvec)
                            new_lens = frame_lens * float(camintr_new[0, 0]) / max(1e-8, z_intr[0, 0])
                            new_cx = float(camintr_new[0, 2])
                            new_cy = float(camintr_new[1, 2])
                            new_sx, new_sy = shift_from_principal(
                                cam_ref, new_cx, new_cy, zoom_width, zoom_height, trk_cam.pixel_aspect)
                            
                            if cam_data.calib_focal_length:
                                apply_lens_to_scene_and_clip(context.scene.camera, clip, new_lens)
                            if cam_data.calib_optical_center:
                                cam_ref.shift_x = new_sx
                                cam_ref.shift_y = new_sy
                    if continue_zoom_lens and not calibration_succeeded:
                        zoom_calibration_failures.add(f)
                
                if cam_data.calib_focal_length and f != reference_frame and (calibration_succeeded or continue_zoom_lens or not animated_lens):
                    cam_ref.keyframe_insert("lens", frame=f)
                if cam_data.calib_optical_center:
                    cam_ref.keyframe_insert("shift_x", frame=f)
                    cam_ref.keyframe_insert("shift_y", frame=f)

            chain_lens = float(cam_ref.lens)

            if f == reference_frame:
                chain_pose = ref_result.copy()
                chain_frame = f
                chain_prev_pose = None
                chain_prev_frame = None
                chain_prev2_pose = None
                chain_prev2_frame = None
                solved_pose_by_frame[f] = ref_result.copy()
                condition_score, pin_count = get_solve_condition_score(context, cam_data, target_data)
                condition_by_frame[f] = condition_score
                pin_count_by_frame[f] = pin_count
                if use_candidate_path:
                    record_pose_candidates(f, [ref_result])
                if keyframe_current_target(f):
                    success_count += 1
                raycast_new_active_tracks_after_solve()
                return
                
            stabilize_mode = effective_stabilize_mode
            marker_pose = marker_reference_pose_by_frame.get(f).copy() if use_marker_references and f in marker_reference_pose_by_frame else None
            guide_loc = existing_location_by_frame.get(f) if use_guided_location else None
            guided_pose = replace_pose_location(chain_pose, guide_loc) if guide_loc is not None else None
            initial_pose = marker_pose if marker_pose is not None else (guided_pose if guided_pose is not None else chain_pose)
            prediction_pose = extrapolate_location_pose(
                chain_prev_pose, chain_prev_frame, chain_pose, chain_frame, f,
                older_pose=chain_prev2_pose,
                older_frame=chain_prev2_frame,
                use_acceleration=(stabilize_mode == 'STRONG')
            )
            candidates = []
            if calibration_pose is not None:
                success, result = True, calibration_pose
            else:
                success, result = solve_camera_pose(
                    context, cam_data, target_data, context.scene.camera, target_mode='initial', skip_calib=needs_calib,
                    initial_pose_matrix=initial_pose,
                    allow_global_fallback=False
                )
            if success and result:
                candidates.append(result.copy())
                
            if ((use_guided_location and guided_pose is not None) or marker_pose is not None) and chain_pose is not None:
                chain_success, chain_result = solve_camera_pose(
                    context, cam_data, target_data, context.scene.camera, target_mode='initial', skip_calib=needs_calib,
                    initial_pose_matrix=chain_pose,
                    allow_global_fallback=False
                )
                if chain_success and chain_result:
                    candidates.append(chain_result.copy())
                 
            if not success and initial_pose is not None and stabilize_mode != 'STRONG':
                success, fallback_result = solve_camera_pose(
                    context, cam_data, target_data, context.scene.camera, target_mode='initial', skip_calib=needs_calib,
                    initial_pose_matrix=initial_pose,
                    allow_global_fallback=True
                )
                if success and fallback_result:
                    loc_err, rot_err = get_pose_delta(initial_pose, fallback_result)
                    prev_loc, _, _ = initial_pose.decompose()
                    depth_scale = max(1.0, prev_loc.length * 0.02)
                    if loc_err <= depth_scale * 6.0 and rot_err <= np.deg2rad(35.0):
                        result = fallback_result
                    else:
                        success = False
                        result = None
                if success and result:
                    candidates.append(result.copy())
                    
            if not use_existing_location and stabilize_mode != 'OFF':
                global_success, global_result = solve_camera_pose(
                    context, cam_data, target_data, context.scene.camera, target_mode='initial', skip_calib=needs_calib,
                    initial_pose_matrix=None,
                    allow_global_fallback=True
                )
                if global_success and global_result:
                    candidates.append(global_result.copy())

            sequence_candidates = list(candidates)
            candidate_condition_score, candidate_pin_count = get_solve_condition_score(context, cam_data, target_data)
            if use_candidate_path and candidates:
                _, _, frame_is_planar = get_pin_plane_hint(
                    get_active_pin_world_points(context, cam_data, target_data))
                low_condition = candidate_condition_score >= 0.45 or candidate_pin_count < 5
                if low_condition or frame_is_planar:
                    trusted_sequence_candidates = []
                    extra_candidates, frame_is_planar = generate_matchmove_pose_candidates(
                        context,
                        cam_data,
                        target_data,
                        context.scene.camera,
                        prediction_pose if prediction_pose is not None else initial_pose,
                        include_subsets=low_condition,
                        max_candidates=8 if stabilize_mode == 'STRONG' else 6
                    )
                    sequence_candidates.extend(extra_candidates)
                    trusted_active_count = count_active_pose_pins(
                        context, cam_data, target_data, trusted_pin_names)
                    if trusted_active_count >= 4:
                        trusted_success, trusted_pose = solve_camera_pose(
                            context,
                            cam_data,
                            target_data,
                            context.scene.camera,
                            target_mode='initial',
                            skip_calib=True,
                            initial_pose_matrix=prediction_pose if prediction_pose is not None else initial_pose,
                            allow_global_fallback=False,
                            pin_name_filter=trusted_pin_names
                        )
                        if trusted_success and trusted_pose:
                            trusted_sequence_candidates.append(trusted_pose)
                        if frame_is_planar:
                            trusted_candidates, _ = generate_matchmove_pose_candidates(
                                context,
                                cam_data,
                                target_data,
                                context.scene.camera,
                                prediction_pose if prediction_pose is not None else initial_pose,
                                include_subsets=low_condition,
                                max_candidates=5,
                                pin_names=trusted_pin_names
                            )
                            trusted_sequence_candidates.extend(trusted_candidates)
                    sequence_candidates = deduplicate_pose_candidates(
                        trusted_sequence_candidates + sequence_candidates,
                        max_candidates=10
                    )
                    if frame_is_planar:
                        ambiguous_pose_frames.add(f)

            if candidates:
                chosen = choose_temporal_pose_candidate(
                    context, cam_data, target_data, initial_pose, candidates,
                    prediction_pose=prediction_pose,
                    mode=stabilize_mode,
                    strength_factor=location_filter_strength,
                    condition_score=candidate_condition_score,
                    pin_count=candidate_pin_count,
                    location_guide_pose=marker_pose if marker_pose is not None else guided_pose,
                    guide_strength=4.5 if marker_pose is not None else (3.0 * guided_location_strength if use_guided_location else 0.0)
                )
                if chosen:
                    result = chosen
                    success = True
            
            if use_guided_location and guide_loc is not None and success and result:
                result = smooth_guided_location_pose(result, guide_loc, guided_location_strength)
                 
            if use_existing_location:
                anchor_loc = existing_location_by_frame.get(f)
                if anchor_loc is None:
                    return
                base_pose = result if success and result else chain_pose
                result = refine_rotation_for_fixed_location(context, cam_data, target_data, replace_pose_location(base_pose, anchor_loc))
                success = True
            
            if success and result:
                condition_score, pin_count = get_solve_condition_score(context, cam_data, target_data)
                if use_candidate_path:
                    record_pose_candidates(f, [result] + sequence_candidates)
                if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, result, ref_parent_camera_local):
                    context.view_layer.update() 
                    chain_prev2_pose = chain_prev_pose.copy() if chain_prev_pose else None
                    chain_prev2_frame = chain_prev_frame
                    chain_prev_pose = chain_pose.copy()
                    chain_prev_frame = chain_frame
                    chain_pose = result.copy()
                    chain_frame = f
                    solved_pose_by_frame[f] = result.copy()
                    condition_by_frame[f] = condition_score
                    pin_count_by_frame[f] = pin_count
                    if keyframe_current_target(f):
                        success_count += 1
                    raycast_new_active_tracks_after_solve()

        context.scene.frame_set(reference_frame)
        apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, ref_result, ref_parent_camera_local)
        context.view_layer.update()
        chain_pose = ref_result.copy()
        chain_frame = reference_frame
        chain_prev_pose = None
        chain_prev_frame = None
        chain_prev2_pose = None
        chain_prev2_frame = None
        chain_lens = float(base_lens)
        for f in frames_forward:
            process_frame(f)
            
        context.scene.frame_set(reference_frame)
        apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, ref_result, ref_parent_camera_local)
        context.view_layer.update()
        chain_pose = ref_result.copy()
        chain_frame = reference_frame
        chain_prev_pose = None
        chain_prev_frame = None
        chain_prev2_pose = None
        chain_prev2_frame = None
        chain_lens = float(base_lens)
        for f in frames_backward:
            process_frame(f)
            
        marker_anchor_frames = set(marker_reference_frames) if use_marker_references else set()
        marker_anchor_frames.add(reference_frame)
        fixed_reference_frames = set(marker_anchor_frames) if use_marker_references else {reference_frame}

        if use_candidate_path and len(solved_pose_by_frame) >= 2:
            low_quality_frames = find_low_quality_sequence_frames(
                solved_pose_by_frame,
                condition_by_frame,
                pin_count_by_frame,
                fixed_reference_frames,
                ambiguous_pose_frames
            )

            if effective_stabilize_mode == 'STRONG' and low_quality_frames:
                solved_frames = sorted(solved_pose_by_frame)
                frame_index = {f: index for index, f in enumerate(solved_frames)}
                for window in split_sequence_frame_windows(solved_frames, low_quality_frames):
                    first_index = frame_index[window[0]]
                    last_index = frame_index[window[-1]]
                    if first_index == 0 or last_index + 1 >= len(solved_frames):
                        continue
                    prev_f = solved_frames[first_index - 1]
                    next_f = solved_frames[last_index + 1]
                    prev_pose = solved_pose_by_frame[prev_f]
                    next_pose = solved_pose_by_frame[next_f]
                    for f in window:
                        factor = (f - prev_f) / max(1.0, float(next_f - prev_f))
                        expected = interpolate_pose_matrices(prev_pose, next_pose, factor)
                        context.scene.frame_set(f)
                        context.view_layer.update()
                        restore_sequence_pin_positions(
                            context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                        refine_success, refined_pose = solve_camera_pose(
                            context,
                            cam_data,
                            target_data,
                            context.scene.camera,
                            target_mode='initial',
                            skip_calib=True,
                            initial_pose_matrix=expected,
                            allow_global_fallback=False
                        )
                        if refine_success and refined_pose:
                            record_pose_candidates(f, [refined_pose])
                        if count_active_pose_pins(
                            context, cam_data, target_data, trusted_pin_names
                        ) >= 4:
                            trusted_refine_success, trusted_refined_pose = solve_camera_pose(
                                context,
                                cam_data,
                                target_data,
                                context.scene.camera,
                                target_mode='initial',
                                skip_calib=True,
                                initial_pose_matrix=expected,
                                allow_global_fallback=False,
                                pin_name_filter=trusted_pin_names
                            )
                            if trusted_refine_success and trusted_refined_pose:
                                record_pose_candidates(f, [trusted_refined_pose])

            fixed_pose_by_frame = {
                f: solved_pose_by_frame[f].copy()
                for f in fixed_reference_frames
                if f in solved_pose_by_frame
            }
            selected_pose_by_frame = select_sequence_pose_candidate_path(
                candidate_records_by_frame,
                solved_pose_by_frame,
                condition_by_frame,
                pin_count_by_frame,
                fixed_pose_by_frame,
                low_quality_frames,
                effective_stabilize_mode,
                location_filter_strength
            )
            for f in sorted(selected_pose_by_frame):
                context.scene.frame_set(f)
                restore_sequence_pin_positions(
                    context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                selected_pose = selected_pose_by_frame[f]
                if apply_solve_result(
                    context, cam_data, target_data, context.scene.camera,
                    target_obj, selected_pose, ref_parent_camera_local
                ):
                    context.view_layer.update()
                    solved_pose_by_frame[f] = selected_pose.copy()
                    keyframe_current_target(f)
        
        if use_marker_references:
            aligned_pose_by_frame = align_marker_reference_segments(solved_pose_by_frame, marker_reference_pose_by_frame, marker_anchor_frames)
            for f in sorted(aligned_pose_by_frame.keys()):
                context.scene.frame_set(f)
                restore_sequence_pin_positions(context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                corrected_pose = aligned_pose_by_frame[f].copy() if f in fixed_reference_frames else refine_rotation_for_fixed_location(context, cam_data, target_data, aligned_pose_by_frame[f])
                if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, corrected_pose, ref_parent_camera_local):
                    context.view_layer.update()
                    solved_pose_by_frame[f] = corrected_pose.copy()
                    keyframe_current_target(f)
            
        if not use_existing_location and effective_stabilize_mode != 'OFF' and len(solved_pose_by_frame) >= 2:
            mode = effective_stabilize_mode
            sorted_frames = sorted(bake_frames)
            anchor_frames = [
                f for f in sorted_frames
                if f in solved_pose_by_frame and (f in marker_anchor_frames or (condition_by_frame.get(f, 1.0) < 0.45 and pin_count_by_frame.get(f, 0) >= 5))
            ]
            for ref_f in sorted(marker_anchor_frames):
                if ref_f in solved_pose_by_frame and ref_f not in anchor_frames:
                    anchor_frames.append(ref_f)
                anchor_frames.sort()

            bad_frames = set()
            for f in sorted_frames:
                if f in fixed_reference_frames:
                    continue
                prev_anchors = [af for af in anchor_frames if af < f]
                next_anchors = [af for af in anchor_frames if af > f]
                if not prev_anchors or not next_anchors:
                    continue
                prev_f = max(prev_anchors)
                next_f = min(next_anchors)
                prev_pose = solved_pose_by_frame[prev_f]
                next_pose = solved_pose_by_frame[next_f]
                factor = (f - prev_f) / max(1.0, next_f - prev_f)
                expected = interpolate_pose_matrices(prev_pose, next_pose, factor)
                condition_score = condition_by_frame.get(f, 1.0)
                pin_count = pin_count_by_frame.get(f, 0)
                if f not in solved_pose_by_frame:
                    bad_frames.add(f)
                    continue
                loc_err, rot_err = get_pose_delta(expected, solved_pose_by_frame[f])
                span_loc, span_rot = get_pose_delta(prev_pose, next_pose)
                expected_loc, _, _ = expected.decompose()
                depth_scale = max(1.0, expected_loc.length * 0.02)
                if mode == 'STRONG':
                    loc_limit = max(depth_scale * 2.5, span_loc * 2.0)
                    rot_limit = max(np.deg2rad(14.0), span_rot * 2.0 + np.deg2rad(5.0))
                else:
                    loc_limit = max(depth_scale * 4.0, span_loc * 2.5)
                    rot_limit = max(np.deg2rad(24.0), span_rot * 2.5 + np.deg2rad(8.0))
                low_condition = condition_score >= 0.45 or pin_count < 5
                if low_condition and (loc_err > loc_limit or rot_err > rot_limit):
                    bad_frames.add(f)

            if bad_frames:
                for f in sorted(bad_frames):
                    prev_anchors = [af for af in anchor_frames if af < f]
                    next_anchors = [af for af in anchor_frames if af > f]
                    if not prev_anchors or not next_anchors:
                        continue
                    prev_f = max(prev_anchors)
                    next_f = min(next_anchors)
                    factor = (f - prev_f) / max(1.0, next_f - prev_f)
                    anchor_repaired_pose = interpolate_pose_matrices(solved_pose_by_frame[prev_f], solved_pose_by_frame[next_f], factor)
                    if f in solved_pose_by_frame:
                        repaired_pose = interpolate_pose_matrices(solved_pose_by_frame[f], anchor_repaired_pose, min(1.0, location_filter_strength))
                    else:
                        repaired_pose = anchor_repaired_pose
                    context.scene.frame_set(f)
                    restore_sequence_pin_positions(context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                    if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, repaired_pose, ref_parent_camera_local):
                        context.view_layer.update()
                        solved_pose_by_frame[f] = repaired_pose.copy()
                        keyframe_current_target(f)

            stabilized_pose_by_frame = stabilize_location_pose_path(
                solved_pose_by_frame,
                condition_by_frame,
                pin_count_by_frame,
                mode,
                location_filter_strength,
                fixed_reference_frames,
                marker_reference_pose_by_frame if use_marker_references else None
            )
            for f in sorted(stabilized_pose_by_frame.keys()):
                if f in fixed_reference_frames:
                    continue
                context.scene.frame_set(f)
                restore_sequence_pin_positions(context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                corrected_pose = refine_rotation_for_fixed_location(context, cam_data, target_data, stabilized_pose_by_frame[f])
                if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, corrected_pose, ref_parent_camera_local):
                    context.view_layer.update()
                    solved_pose_by_frame[f] = corrected_pose.copy()
                    keyframe_current_target(f)

            if use_marker_references:
                reinforced_pose_by_frame = reinforce_fixed_reference_transitions(
                    solved_pose_by_frame,
                    fixed_reference_frames,
                    mode,
                    location_filter_strength
                )
                for f in sorted(reinforced_pose_by_frame.keys()):
                    if f in fixed_reference_frames:
                        continue
                    context.scene.frame_set(f)
                    restore_sequence_pin_positions(context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                    corrected_pose = refine_rotation_for_fixed_location(context, cam_data, target_data, reinforced_pose_by_frame[f])
                    if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, corrected_pose, ref_parent_camera_local):
                        context.view_layer.update()
                        solved_pose_by_frame[f] = corrected_pose.copy()
                        keyframe_current_target(f)

        reraycast_refined_count = 0
        second_pass_refined_count = 0
        second_pass_refined_frames = set()
        if use_candidate_path and auto_raycast_new_tracks and solved_pose_by_frame:
            auto_pins_by_frame = {}
            for pin in pins:
                activation_frame = int(getattr(pin, "auto_raycast_frame", -1))
                if (
                    pin.use_initial and pin.has_valid_3d and
                    getattr(pin, "is_auto_raycast_3d", False) and
                    activation_frame in solved_pose_by_frame
                ):
                    auto_pins_by_frame.setdefault(activation_frame, []).append(pin)

            def refine_and_reraycast_frame(f):
                nonlocal reraycast_refined_count, second_pass_refined_count
                context.scene.frame_set(f)
                context.view_layer.update()
                restore_sequence_pin_positions(
                    context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)

                if f not in fixed_reference_frames:
                    eligible_pin_names = get_sequence_refine_pin_names(pins, f)
                    has_refit_auto_pin = any(
                        getattr(pin, "is_auto_raycast_3d", False) and
                        pin.name in eligible_pin_names
                        for pin in pins
                    )
                    min_refine_pins = 3 if cam_data.use_planar_solve else 4
                    if has_refit_auto_pin and count_active_pose_pins(
                        context, cam_data, target_data, eligible_pin_names
                    ) >= min_refine_pins:
                        stable_pose = solved_pose_by_frame[f].copy()
                        refine_success, refined_pose = solve_camera_pose(
                            context,
                            cam_data,
                            target_data,
                            context.scene.camera,
                            target_mode='initial',
                            skip_calib=True,
                            initial_pose_matrix=stable_pose,
                            allow_global_fallback=False,
                            pin_name_filter=eligible_pin_names
                        )
                        accept_refined_pose = refine_success and refined_pose is not None
                        if accept_refined_pose:
                            stable_error = pose_reprojection_error(
                                context, cam_data, target_data, stable_pose, eligible_pin_names)
                            refined_error = pose_reprojection_error(
                                context, cam_data, target_data, refined_pose, eligible_pin_names)
                            accept_refined_pose = np.isfinite(refined_error)
                            if (
                                accept_refined_pose and np.isfinite(stable_error) and
                                refined_error > stable_error + max(0.25, stable_error * 0.05)
                            ):
                                accept_refined_pose = False

                        trusted_active_count = count_active_pose_pins(
                            context, cam_data, target_data, trusted_pin_names)
                        if accept_refined_pose and trusted_active_count >= 2:
                            stable_trusted_error = pose_reprojection_error(
                                context, cam_data, target_data, stable_pose, trusted_pin_names)
                            refined_trusted_error = pose_reprojection_error(
                                context, cam_data, target_data, refined_pose, trusted_pin_names)
                            if (
                                np.isfinite(stable_trusted_error) and
                                np.isfinite(refined_trusted_error) and
                                refined_trusted_error > stable_trusted_error + max(0.35, stable_trusted_error * 0.10)
                            ):
                                accept_refined_pose = False

                        if accept_refined_pose:
                            active_points = [
                                Vector(pin.pos_3d) for pin in pins
                                if (
                                    pin.name in eligible_pin_names and
                                    get_current_pin_pos_2d(context, cam_data, pin) is not None
                                )
                            ]
                            centroid, plane_normal, is_planar = get_pin_plane_hint(active_points)
                            if (
                                centroid is not None and
                                pose_flip_penalty(
                                    refined_pose, stable_pose, active_points, centroid,
                                    plane_normal, is_planar, True
                                ) >= 1000.0
                            ):
                                accept_refined_pose = False

                        if accept_refined_pose and apply_solve_result(
                            context, cam_data, target_data, context.scene.camera,
                            target_obj, refined_pose, ref_parent_camera_local
                        ):
                            context.view_layer.update()
                            solved_pose_by_frame[f] = refined_pose.copy()
                            keyframe_current_target(f)
                            second_pass_refined_count += 1
                            second_pass_refined_frames.add(f)

                for pin in auto_pins_by_frame.get(f, []):
                    hit, loc = raycast_pin_from_current_camera(context, cam_data, pin)
                    if not hit or loc is None:
                        continue
                    depsgraph = context.evaluated_depsgraph_get()
                    tgt_inv = Matrix.Identity(4)
                    if target_obj:
                        try:
                            tgt_inv = target_obj.evaluated_get(depsgraph).matrix_world.inverted()
                        except Exception:
                            tgt_inv = Matrix.Identity(4)
                    pin.pos_3d = loc
                    ref_3d_pos[pin.name] = Vector(loc)
                    ref_local_pos[pin.name] = tgt_inv @ Vector(loc)
                    reraycast_refined_count += 1

            for f in frames_forward:
                if f in solved_pose_by_frame:
                    refine_and_reraycast_frame(f)
            for f in frames_backward:
                if f in solved_pose_by_frame:
                    refine_and_reraycast_frame(f)

        if second_pass_refined_frames:
            post_refine_pose_by_frame = stabilize_location_pose_path(
                solved_pose_by_frame,
                condition_by_frame,
                pin_count_by_frame,
                effective_stabilize_mode,
                location_filter_strength,
                fixed_reference_frames,
                marker_reference_pose_by_frame if use_marker_references else None
            )
            for f in sorted(second_pass_refined_frames):
                if f in fixed_reference_frames or f not in post_refine_pose_by_frame:
                    continue
                context.scene.frame_set(f)
                restore_sequence_pin_positions(
                    context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                corrected_pose = refine_rotation_for_fixed_location(
                    context,
                    cam_data,
                    target_data,
                    post_refine_pose_by_frame[f],
                    get_sequence_refine_pin_names(pins, f)
                )
                if apply_solve_result(
                    context, cam_data, target_data, context.scene.camera,
                    target_obj, corrected_pose, ref_parent_camera_local
                ):
                    context.view_layer.update()
                    solved_pose_by_frame[f] = corrected_pose.copy()
                    keyframe_current_target(f)

            if use_marker_references:
                post_refine_reinforced_by_frame = reinforce_fixed_reference_transitions(
                    solved_pose_by_frame,
                    fixed_reference_frames,
                    effective_stabilize_mode,
                    location_filter_strength
                )
                for f in sorted(second_pass_refined_frames):
                    if f in fixed_reference_frames or f not in post_refine_reinforced_by_frame:
                        continue
                    context.scene.frame_set(f)
                    restore_sequence_pin_positions(
                        context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
                    corrected_pose = refine_rotation_for_fixed_location(
                        context,
                        cam_data,
                        target_data,
                        post_refine_reinforced_by_frame[f],
                        get_sequence_refine_pin_names(pins, f)
                    )
                    if apply_solve_result(
                        context, cam_data, target_data, context.scene.camera,
                        target_obj, corrected_pose, ref_parent_camera_local
                    ):
                        context.view_layer.update()
                        solved_pose_by_frame[f] = corrected_pose.copy()
                        keyframe_current_target(f)

        joint_refined_count = 0
        if use_matchmove_refinement(cam_data) and HAS_OPENCV and cam_data.solve_mode in {'CAMERA','PARENT'}:
            window_records = []
            for f in sorted(solved_pose_by_frame):
                context.scene.frame_set(f)
                context.view_layer.update()
                restore_sequence_pin_positions(context,cam_data,target_obj,pins,ref_3d_pos,ref_local_pos)
                pose = solved_pose_by_frame[f]
                intrinsics,distortion,width,height = get_cv_camera_params(context,cam_data)
                rotation = np.diag((1.,-1.,-1.)) @ np.asarray(pose.to_3x3().transposed())
                center = np.asarray(pose.translation,dtype=np.float64)
                eligible = get_sequence_refine_pin_names(pins,f)
                selected = []
                pixels = []
                for pin in pins:
                    if not pin.use_initial or not pin.has_valid_3d or pin.name not in eligible:
                        continue
                    uv = get_current_pin_pos_2d(context,cam_data,pin)
                    if uv is None or np.dot(np.asarray(pin.pos_3d)-center,rotation[2])<=1e-8:
                        continue
                    selected.append(pin)
                    pixels.append(to_cv_pixel(uv.x,uv.y,width,height))
                minimum = 2 if use_existing_location else 4
                if len(selected)<minimum:
                    continue
                window_records.append(dict(
                    frame=f,points=np.asarray([tuple(pin.pos_3d) for pin in selected],dtype=np.float64),
                    pixels=np.asarray(pixels,dtype=np.float64),intrinsics=intrinsics,distortion=distortion,
                    rvec=cv2.Rodrigues(rotation)[0].reshape(3),center=center,
                    weights=np.asarray([reprojection.pin_importance(pin.weight) for pin in selected],dtype=np.float64),
                    pin_ids=[pin.name for pin in selected],automatic=np.asarray([pin.is_auto_raycast_3d for pin in selected]),
                    birth_frames=[pin.auto_raycast_frame for pin in selected],scale=reprojection.pixel_scale(width,height),
                    condition=condition_by_frame.get(f,0.),fixed_center=use_existing_location,
                    refine_focal=(cam_data.calib_animation_mode=='ZOOM' and cam_data.calib_focal_length and
                                  cam_data.use_dynamic_zoom and len(selected)>=PinSolverConfig.MIN_PINS_FOR_CALIBRATION),
                    guide=np.asarray(existing_location_by_frame[f]) if use_guided_location else None,
                    guide_strength=guided_location_strength if use_guided_location else 0.,lens_mm=float(context.scene.camera.data.lens)))
            try:
                joint_results,_ = refine_camera_path(window_records,fixed_reference_frames,effective_stabilize_mode,location_filter_strength)
            except cv2.error:
                joint_results = {}
            for f,record in sorted(joint_results.items()):
                if f in fixed_reference_frames:
                    continue
                context.scene.frame_set(f)
                restore_sequence_pin_positions(context,cam_data,target_obj,pins,ref_3d_pos,ref_local_pos)
                rotation = cv2.Rodrigues(record['rvec'])[0]
                result = opencv_pose_to_blender_matrix(record['rvec'],-rotation @ record['center'])
                if result is None or not apply_solve_result(context,cam_data,target_data,context.scene.camera,target_obj,result,ref_parent_camera_local):
                    continue
                if record['refine_focal']:
                    original_intrinsics = next(r['intrinsics'] for r in window_records if r['frame']==f)
                    cam_ref.lens = record['lens_mm']*record['intrinsics'][0,0]/original_intrinsics[0,0]
                    cam_ref.keyframe_insert('lens',frame=f)
                keyframe_current_target(f)
                context.view_layer.update()
                solved_pose_by_frame[f] = result.copy()
                joint_refined_count += 1

        roll_smoothed_pose_by_frame = stabilize_roll_pose_path(
            solved_pose_by_frame,
            getattr(cam_data, "sequence_roll_smoothing", 'OFF'),
            reference_frame,
            getattr(cam_data, "sequence_roll_smoothing_strength", 1.0),
            fixed_reference_frames
        )
        for f in sorted(roll_smoothed_pose_by_frame.keys()):
            context.scene.frame_set(f)
            restore_sequence_pin_positions(context, cam_data, target_obj, pins, ref_3d_pos, ref_local_pos)
            if apply_solve_result(context, cam_data, target_data, context.scene.camera, target_obj, roll_smoothed_pose_by_frame[f], ref_parent_camera_local):
                context.view_layer.update()
                solved_pose_by_frame[f] = roll_smoothed_pose_by_frame[f].copy()
                keyframe_current_target(f)
        # ----------------------------------------------------
        # Pass 3 - Evaluation of raw OpenCV data after the process has fully completed
        # ----------------------------------------------------
        total_reproj_error = 0.0
        pin_errors = {p.name: [] for p in pins}
        
        for f in bake_frames:
            context.scene.frame_set(f)
            context.view_layer.update()
            
            depsgraph = context.evaluated_depsgraph_get()
            tgt_mat = target_obj.evaluated_get(depsgraph).matrix_world if target_obj else Matrix.Identity(4)
            
            for p in pins:
                if cam_data.solve_mode == 'OBJECT':
                    p.pos_3d = tgt_mat @ ref_local_pos[p.name]
                else:
                    p.pos_3d = ref_3d_pos[p.name]
                    
            update_reproj_errors(context, cam_data, target_data, force_update=True)
            
            frame_err = 0.0
            valid_idx = 0
            for p in pins:
                if p.reproj_error >= 0:
                    pin_errors[p.name].append(p.reproj_error)
                    frame_err += p.reproj_error
                    valid_idx += 1
                    
            if valid_idx > 0:
                total_reproj_error += (frame_err / valid_idx)

        target_data.mm_avg_error = (total_reproj_error / success_count) if success_count > 0 else -1.0
        for p in pins:
            errs = pin_errors.get(p.name, [])
            if errs:
                p.reproj_error = float(np.max(errs)) 
            else:
                p.reproj_error = -1.0

        make_baked_euler_continuous(ref_key_obj, solved_pose_by_frame.keys(), reference_frame, ref_key_euler)
        restore_range_boundaries(boundary_snapshots, range_start, range_end)
        if cam_data.calib_animation_mode == 'ZOOM':
            # Per-frame calibration is temporary; the Clip retains the reference lens.
            trk_cam.focal_length = float(base_lens)
        context.scene.frame_set(orig_frame)
        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        tgt_mat = target_obj.evaluated_get(depsgraph).matrix_world if target_obj else Matrix.Identity(4)
        for p in pins:
            if cam_data.solve_mode == 'OBJECT':
                p.pos_3d = tgt_mat @ ref_local_pos[p.name]
            else:
                p.pos_3d = ref_3d_pos[p.name]

        redraw_all_3d_views(context)
        
        disabled_solver_count = disable_camera_solver_constraints(context.scene.camera)
        final_err_msg = f" | Seq Avg Error: {(total_reproj_error/success_count):.2f} px" if success_count > 0 else ""
        raycast_msg = f" | Auto Raycast: {auto_raycasted_count}" if auto_raycasted_count > 0 else ""
        reraycast_msg = f" | Reprojected: {reraycast_refined_count}" if reraycast_refined_count > 0 else ""
        refine_msg = f" | PnP Refined: {second_pass_refined_count}" if second_pass_refined_count > 0 else ""
        joint_msg = f" | Window Refined: {joint_refined_count}" if joint_refined_count else ""
        solver_msg = " | Camera Solver disabled" if disabled_solver_count > 0 else ""
        missing_frames = sorted(set(bake_frames) - set(solved_pose_by_frame))
        warning_parts = []
        if zoom_calibration_failures:
            frames = sorted(zoom_calibration_failures)
            warning_parts.append(f"Zoom calibration unavailable: {len(frames)} frames (first {frames[0]}, last {frames[-1]}); previous focal length retained")
        if insufficient_pin_frames:
            frames = sorted(insufficient_pin_frames)
            warning_parts.append(f"Insufficient active pins: {len(frames)} frames (first {frames[0]}, last {frames[-1]}); alignment may be unreliable")
        if missing_frames:
            warning_parts.append(f"Unsolved: {len(missing_frames)} frames (first {missing_frames[0]}, last {missing_frames[-1]}); existing keys/interpolation remain")
        warning_msg = " | " + " | ".join(warning_parts) if warning_parts else ""
        if success_count > 0 and not cam_data.use_reference_frame_lock:
            cam_data.use_reference_frame_lock = True
            cam_data.reference_frame = reference_frame
        self.report({'WARNING'} if warning_parts else {'INFO'}, f"Baked {success_count} frames" + final_err_msg + raycast_msg + reraycast_msg + refine_msg + joint_msg + solver_msg + warning_msg)
        return {'FINISHED'}

# ==========================================
# 3.6. ICP Model Alignment Operators
# ==========================================
def clear_icp_runtime_state() -> None:
    _icp_runtime_state["original_source_matrix"] = None
    _icp_runtime_state["preview_source_matrix"] = None
    _icp_runtime_state["result_transform"] = None
    _icp_runtime_state["source_fingerprint"] = None
    _icp_runtime_state["target_fingerprint"] = None
    _icp_runtime_state["cancel_event"] = None
    _icp_runtime_state["owner_scene"] = None
    _icp_runtime_state["owner_source"] = None
    _icp_runtime_state["owner_target"] = None
    _icp_runtime_state["input_invalidated"] = False

def set_icp_status(icp_data, status: str, message: str = "", residual: float = -1.0, translation: float = 0.0, rotation: float = 0.0, source_points: int = 0, target_points: int = 0, elapsed_seconds: float = -1.0, confidence: float = -1.0, overlap_ratio: float = 0.0, p95_residual: float = -1.0, coverage_ratio: float = 0.0) -> None:
    icp_data.result_status = status
    icp_data.result_message = message
    icp_data.result_residual = float(residual)
    icp_data.result_translation = float(translation)
    icp_data.result_rotation_degrees = float(rotation)
    icp_data.result_source_points = int(source_points)
    icp_data.result_target_points = int(target_points)
    icp_data.result_elapsed_seconds = float(elapsed_seconds)
    icp_data.result_confidence = float(confidence)
    icp_data.result_overlap_ratio = float(overlap_ratio)
    icp_data.result_p95_residual = float(p95_residual)
    icp_data.result_coverage_ratio = float(coverage_ratio)

def clear_icp_pick_state(icp_data) -> None:
    icp_data.alignment_pick_role = 'NONE'
    icp_data.alignment_pick_index = -1
    icp_data.alignment_continuous = False

def is_valid_icp_rna(value: Any) -> bool:
    if value is None:
        return False
    try:
        value.as_pointer()
        return True
    except AttributeError:
        return True
    except ReferenceError:
        return False
    except Exception:
        return False

def icp_runtime_owner_matches(icp_data) -> bool:
    owner_scene = _icp_runtime_state.get("owner_scene")
    if not is_valid_icp_rna(owner_scene) or not is_valid_icp_rna(icp_data):
        clear_icp_runtime_state()
        return False
    try:
        if owner_scene != icp_data.id_data:
            return False
        owner_data = owner_scene.pinsolver_icp
        if not owner_data.has_preview and not owner_data.is_icp_running:
            clear_icp_runtime_state()
            return False
        return True
    except ReferenceError:
        clear_icp_runtime_state()
        return False

def restore_icp_runtime_preview(context, clear_state: bool = True) -> bool:
    source = _icp_runtime_state.get("owner_source")
    original = _icp_runtime_state.get("original_source_matrix")
    owner_scene = _icp_runtime_state.get("owner_scene")
    if not is_valid_icp_rna(owner_scene) or not is_valid_icp_rna(source) or original is None:
        clear_icp_runtime_state()
        return False
    try:
        source.matrix_world = original.copy()
        if context:
            context.view_layer.update()
        owner_data = owner_scene.pinsolver_icp
        owner_data.has_preview = False
    except ReferenceError:
        clear_icp_runtime_state()
        return False
    if clear_state:
        clear_icp_runtime_state()
    return True

def release_other_icp_preview(context, icp_data) -> bool:
    owner_scene = _icp_runtime_state.get("owner_scene")
    if owner_scene is None:
        return True
    if not is_valid_icp_rna(owner_scene) or not is_valid_icp_rna(icp_data):
        clear_icp_runtime_state()
        return True
    try:
        if owner_scene == icp_data.id_data:
            owner_data = owner_scene.pinsolver_icp
            if not owner_data.has_preview and not owner_data.is_icp_running:
                clear_icp_runtime_state()
            return True
        owner_data = owner_scene.pinsolver_icp
        if owner_data.is_icp_running:
            return False
    except ReferenceError:
        clear_icp_runtime_state()
        return True
    restore_icp_runtime_preview(context)
    return True

def set_icp_runtime_owner(context, icp_data, source, target) -> None:
    clear_icp_runtime_state()
    _icp_runtime_state["owner_scene"] = getattr(icp_data, "id_data", None) or getattr(context, "scene", None)
    _icp_runtime_state["owner_source"] = source
    _icp_runtime_state["owner_target"] = target
    _icp_runtime_state["input_invalidated"] = False

def reset_icp_for_object_change(icp_data, context) -> None:
    if getattr(icp_data, "is_icp_running", False):
        if icp_runtime_owner_matches(icp_data):
            _icp_runtime_state["input_invalidated"] = True
            cancel_event = _icp_runtime_state.get("cancel_event")
            if cancel_event is not None:
                cancel_event.set()
        icp_data.alignment_pins.clear()
        icp_data.alignment_pin_idx = 0
        clear_icp_pick_state(icp_data)
        icp_data.show_preview_overlay = False
        return

    if icp_runtime_owner_matches(icp_data):
        restore_icp_runtime_preview(context)
    icp_data.alignment_pins.clear()
    icp_data.alignment_pin_idx = 0
    clear_icp_pick_state(icp_data)
    icp_data.has_preview = False
    icp_data.show_preview_overlay = False
    set_icp_status(icp_data, 'NONE', "")
    if context:
        redraw_all_3d_views(context)

def object_world_bbox_diagonal(obj) -> float:
    if not obj:
        return 1.0
    try:
        points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        if not points:
            return 1.0
        min_v = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
        max_v = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
        return max(1e-6, (max_v - min_v).length)
    except Exception:
        return 1.0

def get_icp_effective_sample_counts(icp_data, source=None, target=None) -> Tuple[int, int]:
    src_polys = len(getattr(getattr(source, "data", None), "polygons", ())) or 500
    tgt_polys = len(getattr(getattr(target, "data", None), "polygons", ())) or 1000
    auto_source_count = min(8000, max(1500, int(src_polys * 4)))
    auto_target_count = min(16000, max(3000, int(tgt_polys * 5)))
    if icp_data.icp_quality_preset == 'FINE':
        source_count = min(int(icp_data.source_sample_count), int(auto_source_count * 1.45))
        target_count = min(int(icp_data.target_sample_count), int(auto_target_count * 1.45))
        return source_count, target_count
    if icp_data.icp_quality_preset != 'AUTO':
        return int(icp_data.source_sample_count), int(icp_data.target_sample_count)
    return auto_source_count, auto_target_count

def get_icp_settings(icp_data, source=None, target=None) -> IcpSettings:
    max_distance = float(icp_data.max_correspondence_distance) if icp_data.use_max_correspondence_distance else None
    iterations = int(icp_data.iterations)
    tolerance = float(icp_data.tolerance)
    rejection_scale = float(icp_data.rejection_scale)
    trim_fraction = float(icp_data.trim_fraction)
    pyramid_levels = int(icp_data.pyramid_levels)
    refinement_method = str(icp_data.icp_refinement_method)
    tangent_weight = float(icp_data.icp_tangent_weight)
    coverage_balance = float(icp_data.icp_coverage_balance)
    allow_scale = bool(getattr(icp_data, "use_icp_scale_refinement", False))
    fine_polish_passes = 0
    fine_polish_strength = 0.0
    if icp_data.icp_quality_preset == 'AUTO':
        diag = min(object_world_bbox_diagonal(source), object_world_bbox_diagonal(target))
        max_distance = max(1e-6, diag * 0.03)
        iterations = 40
        tolerance = 0.0001
        rejection_scale = 2.5
        trim_fraction = 0.70
        pyramid_levels = 3
        refinement_method = 'AUTO'
        tangent_weight = 0.45
        coverage_balance = 0.50
    elif icp_data.icp_quality_preset == 'FINE':
        fine_polish_passes = 1
        fine_polish_strength = 0.75
    return IcpSettings(
        iterations,
        tolerance,
        max_distance,
        rejection_scale,
        trim_fraction,
        pyramid_levels,
        refinement_method,
        tangent_weight,
        coverage_balance,
        allow_scale,
        fine_polish_passes,
        fine_polish_strength,
        use_fast_nearest=True,
        reciprocal_correspondence=True,
        exact_final_nearest=icp_data.icp_quality_preset == 'FINE',
    )

def constrain_no_pin_icp_settings(settings: IcpSettings, source, target) -> IcpSettings:
    if settings.max_correspondence_distance is not None and settings.max_correspondence_distance > 0.0:
        return settings
    diagonal = min(object_world_bbox_diagonal(source), object_world_bbox_diagonal(target))
    return replace(settings, max_correspondence_distance=max(1e-6, diagonal * 0.03))

def matrix_world_nearly_equal(a: Matrix, b: Matrix, tolerance: float = 1e-5) -> bool:
    if a is None or b is None:
        return False
    return all(abs(float(a[r][c]) - float(b[r][c])) <= tolerance for r in range(4) for c in range(4))

def validate_icp_objects(icp_data) -> Tuple[bool, str]:
    source = icp_data.source_object
    target = icp_data.target_object
    if not source or not target:
        return False, "Set Source and Target mesh objects"
    if source == target:
        return False, "Source and Target must be different objects"
    if source.type not in {'MESH', 'POINTCLOUD'} or target.type not in {'MESH', 'POINTCLOUD'}:
        return False, "Source and Target must be meshes or point clouds"
    return True, ""

def get_icp_source_mask_options(icp_data) -> Tuple[bool, bool, str]:
    mask_mode = getattr(icp_data, "source_mask_mode", 'OFF')
    selected_faces = False
    selected_vertices = False
    vertex_group_name = ""
    if mask_mode == 'SELECTED_FACES':
        selected_faces = True
    elif mask_mode == 'SELECTED_VERTICES':
        selected_vertices = True
    elif mask_mode == 'VERTEX_GROUP':
        vertex_group_name = getattr(icp_data, "source_vertex_group_name", "")
    return selected_faces, selected_vertices, vertex_group_name

def sample_icp_object_points_with_normals(obj, depsgraph, use_evaluated: bool, selected_only: bool, sample_count: int, seed: int, selected_vertices_only: bool = False, vertex_group_name: str = "", cancel_event=None, focus_points: Optional[np.ndarray] = None, focus_fraction: float = 0.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    eval_obj = obj.evaluated_get(depsgraph) if use_evaluated else obj
    mesh, cloud, geometry = pointcloud.components(eval_obj)
    has_surface = mesh is not None and len(mesh.polygons) > 0
    if not has_surface:
        points = pointcloud.point_coordinates(eval_obj)
        if selected_only:
            return None, None, "Selected Faces requires mesh faces; use Selected Vertices or Off"
        if selected_vertices_only or vertex_group_name:
            if obj.type != 'MESH' or cloud is not None:
                return None, None, "Selection and Vertex Group masks require a vertex-only mesh"
            from .icp.geometry import _selected_vertex_indices, _vertex_group_indices
            ids = _selected_vertex_indices(obj) if selected_vertices_only else set(range(len(points)))
            if vertex_group_name:
                group_ids, message = _vertex_group_indices(obj.data, obj, vertex_group_name)
                if message:
                    return None, None, message
                ids &= group_ids
            points = points[sorted(ids)]
        if len(points) < 3:
            return None, None, "Not enough accessible points (Geometry Nodes point output requires a supported Blender API)"
        if cancel_event is not None and cancel_event.is_set():
            raise IcpCancelled()
        if len(points) > sample_count:
            points = points[np.random.default_rng(seed).choice(len(points), sample_count, replace=False)]
        matrix = np.asarray(eval_obj.matrix_world, dtype=np.float64)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        return points, None, ""
    triangles, message = extract_world_triangles(obj, depsgraph, use_evaluated, selected_only, selected_vertices_only, vertex_group_name, cancel_event)
    if triangles is None:
        return None, None, message
    points, normals = sample_surface_points_with_normals(triangles, sample_count, seed, cancel_event, focus_points, focus_fraction)
    if len(points) < 3 or len(normals) < 3:
        return None, None, "Not enough usable surface samples"
    return points, normals, ""

def is_raycast_object_match(hit_obj, target_obj) -> bool:
    if not hit_obj or not target_obj:
        return False
    return hit_obj == target_obj or getattr(hit_obj, "original", None) == target_obj or hit_obj.name == target_obj.name

def snap_icp_raycast_location(obj, depsgraph, matrix: Matrix, face_index: int, loc: Vector, snap_to_vertex: bool, origin=None, direction=None) -> Vector:
    if not snap_to_vertex or not obj or obj.type != 'MESH':
        return loc
    return mesh_snap.snap_vertex(obj, depsgraph, matrix, face_index, loc, origin, direction)

def raycast_icp_visible_pin_point(context: bpy.types.Context, source_obj: bpy.types.Object, target_obj: bpy.types.Object, origin: Vector, direction: Vector, snap_to_vertex: bool = False, depth_view=None) -> Tuple[bool, Optional[str], Optional[bpy.types.Object], Optional[Vector]]:
    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    direction = direction.normalized()
    snap_to_vertex = snap_to_vertex or context.scene.pinsolver_settings.force_vertex_snap
    cur_origin = origin + direction * PinSolverConfig.RAYCAST_START_OFFSET
    point_hit = None
    if depth_view is not None:
        for target in (source_obj, target_obj):
            if target is None or not pointcloud.has_points(context, [target]):
                continue
            point = depth_pick.pick_view(context, *depth_view,
                context.scene.pinsolver_settings.pointcloud_circle_radius, snap_to_vertex, True, targets=[target])
            if point is not None:
                distance = (point-cur_origin).dot(direction)
                if point_hit is None or distance < point_hit[2]:
                    point_hit = (point, target, distance)
    def point_result():
        if point_hit:
            loc, obj, _ = point_hit
            return True, 'SOURCE' if obj == source_obj else 'TARGET', obj, loc
        return False, None, None, None
    for _ in range(PinSolverConfig.RAYCAST_MAX_RETRIES * 4):
        hit, loc, normal, index, obj, matrix = scene.ray_cast(depsgraph, cur_origin, direction)
        if not hit:
            return point_result()
        if point_hit and point_hit[2] < (loc-origin).dot(direction)-PinSolverConfig.RAYCAST_START_OFFSET-max(1e-5, abs(point_hit[2])*.0001):
            return point_result()
        if is_raycast_object_match(obj, source_obj):
            return True, 'SOURCE', source_obj, snap_icp_raycast_location(obj, depsgraph, matrix, index, loc, snap_to_vertex, cur_origin, direction)
        if is_raycast_object_match(obj, target_obj):
            return True, 'TARGET', target_obj, snap_icp_raycast_location(obj, depsgraph, matrix, index, loc, snap_to_vertex, cur_origin, direction)
        cur_origin = loc + direction * 0.01
    return point_result()

def icp_world_to_local(obj: bpy.types.Object, world_point: Vector) -> Tuple[Vector, bool]:
    if not obj:
        return Vector(world_point), False
    try:
        return obj.matrix_world.inverted() @ Vector(world_point), True
    except Exception:
        return Vector(world_point), False

def get_icp_pin_source_world(icp_data, pin) -> Optional[Vector]:
    if not pin.has_source:
        return None
    if icp_data.show_preview_overlay and icp_data.source_object and pin.has_source_local:
        try:
            return icp_data.source_object.matrix_world @ Vector(pin.source_pos_local)
        except Exception:
            pass
    return Vector(pin.source_pos_3d)

def get_icp_pin_target_world(icp_data, pin) -> Optional[Vector]:
    if not pin.has_target:
        return None
    if icp_data.show_preview_overlay and icp_data.target_object and pin.has_target_local:
        try:
            return icp_data.target_object.matrix_world @ Vector(pin.target_pos_local)
        except Exception:
            pass
    return Vector(pin.target_pos_3d)

def get_icp_alignment_pin_points(icp_data) -> Tuple[np.ndarray, np.ndarray]:
    source_points = []
    target_points = []
    for pin in icp_data.alignment_pins:
        if not pin.has_source or not pin.has_target:
            continue
        source_world = get_icp_pin_source_world(icp_data, pin)
        target_world = get_icp_pin_target_world(icp_data, pin)
        if source_world is None or target_world is None:
            continue
        source_points.append([source_world.x, source_world.y, source_world.z])
        target_points.append([target_world.x, target_world.y, target_world.z])
    return np.asarray(source_points, dtype=np.float64), np.asarray(target_points, dtype=np.float64)

def get_icp_initial_transform(icp_data) -> Tuple[bool, np.ndarray, str, int]:
    identity = np.identity(4, dtype=np.float64)
    source_points, target_points = get_icp_alignment_pin_points(icp_data)
    if len(source_points) == 0:
        return True, identity, "", 0
    if len(source_points) < 3:
        return False, identity, "Pin Initial Alignment requires 3+ valid pairs", len(source_points)
    if icp_data.use_icp_scale_correction:
        ok, matrix, message = similarity_transform_from_points(source_points, target_points)
    else:
        ok, matrix, message = rigid_transform_from_points(source_points, target_points)
    return ok, matrix, message, len(source_points)

def icp_pin_alignment_residual(source_points: np.ndarray, target_points: np.ndarray, transform: np.ndarray) -> float:
    if len(source_points) == 0:
        return -1.0
    transformed = (transform[:3, :3] @ source_points.T).T + transform[:3, 3]
    return float(np.mean(np.linalg.norm(transformed - target_points, axis=1)))

def revert_icp_preview(context, icp_data) -> bool:
    if not icp_runtime_owner_matches(icp_data):
        return False
    return restore_icp_runtime_preview(context)

class PINSOLVER_OT_icp_add_pin(Operator):
    bl_idname = "view3d.pinsolver_icp_add_pin"
    bl_label = "Add Alignment Pin"
    bl_description = "Add a Source/Target correspondence pin for initial model alignment"
    bl_options = {'REGISTER', 'UNDO'}
    continuous: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def _add_pin(self, context) -> int:
        icp_data = context.scene.pinsolver_icp
        idx = len(icp_data.alignment_pins)
        pin = icp_data.alignment_pins.add()
        pin.name = f"Align Pin {idx + 1}"
        pin.color = (*colorsys.hsv_to_rgb((idx * 0.618) % 1.0, 0.85, 1.0), 1.0)
        if icp_data.source_object:
            pin.source_pos_3d = icp_data.source_object.matrix_world.translation
        if icp_data.target_object:
            pin.target_pos_3d = icp_data.target_object.matrix_world.translation
        icp_data.alignment_pin_idx = idx
        icp_data.show_preview_overlay = True
        set_icp_status(icp_data, 'NONE', "")
        redraw_all_3d_views(context)
        return idx

    def execute(self, context):
        self._add_pin(context)
        return {'FINISHED'}

    def invoke(self, context, event):
        idx = self._add_pin(context)
        try:
            bpy.ops.view3d.pinsolver_icp_pick_pin_point('INVOKE_DEFAULT', point_role='SOURCE', target_index=idx, auto_next=True, continuous=self.continuous)
        except Exception:
            pass
        return {'FINISHED'}

class PINSOLVER_OT_icp_continuous_pins(Operator):
    bl_idname = "view3d.pinsolver_icp_continuous_pins"
    bl_label = "Continuous Pin Pairs"
    bl_description = "Continuously pick Source/Target pairs; right-click or Esc to stop"

    def execute(self, context):
        data = context.scene.pinsolver_icp
        if data.alignment_continuous:
            clear_icp_pick_state(data)
            redraw_all_3d_views(context)
            return {'FINISHED'}
        if data.is_icp_running or not data.source_object or not data.target_object:
            self.report({'WARNING'}, "Set Source and Target before adding pin pairs")
            return {'CANCELLED'}
        if data.alignment_pick_role != 'NONE':
            self.report({'WARNING'}, "Finish or cancel the current pick first")
            return {'CANCELLED'}
        return bpy.ops.view3d.pinsolver_icp_add_pin('INVOKE_DEFAULT', continuous=True)

class PINSOLVER_OT_icp_remove_pin(Operator):
    bl_idname = "view3d.pinsolver_icp_remove_pin"
    bl_label = "Remove Alignment Pin"
    bl_description = "Remove the active ICP alignment pin"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        idx = icp_data.alignment_pin_idx
        if 0 <= idx < len(icp_data.alignment_pins):
            icp_data.alignment_pins.remove(idx)
            icp_data.alignment_pin_idx = max(0, min(idx, len(icp_data.alignment_pins) - 1))
            clear_icp_pick_state(icp_data)
            set_icp_status(icp_data, 'NONE', "")
            redraw_all_3d_views(context)
            return {'FINISHED'}
        return {'CANCELLED'}

class PINSOLVER_OT_icp_clear_pins(Operator):
    bl_idname = "view3d.pinsolver_icp_clear_pins"
    bl_label = "Clear Alignment Pins"
    bl_description = "Remove all ICP alignment pins"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        icp_data.alignment_pins.clear()
        icp_data.alignment_pin_idx = 0
        clear_icp_pick_state(icp_data)
        set_icp_status(icp_data, 'NONE', "")
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_icp_pick_pin_point(Operator):
    bl_idname = "view3d.pinsolver_icp_pick_pin_point"
    bl_label = "Pick Alignment Pin Point"
    bl_description = "Pick a Source or Target position (hold Alt to snap to a vertex or point center)"
    bl_options = {'REGISTER', 'UNDO'}

    point_role: StringProperty(default='SOURCE')
    target_index: IntProperty(default=-1)
    auto_next: BoolProperty(default=False)
    continuous: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def _clear_pick_state(self, context):
        clear_pick_radius_overlay()
        icp_data = context.scene.pinsolver_icp
        idx = self.target_index if self.target_index >= 0 else icp_data.alignment_pick_index
        if self.continuous and 0 <= idx < len(icp_data.alignment_pins):
            pin = icp_data.alignment_pins[idx]
            if not pin.has_source and not pin.has_target:
                icp_data.alignment_pins.remove(idx)
                icp_data.alignment_pin_idx = max(0, min(idx, len(icp_data.alignment_pins)-1))
        if icp_data.alignment_pick_index == idx and icp_data.alignment_pick_role == self.point_role:
            clear_icp_pick_state(icp_data)

    def modal(self, context, event):
        magnifier.update(context, event, 'ICP')
        if event.type in {'RIGHTMOUSE', 'ESC'}:
            self._clear_pick_state(context)
            redraw_all_3d_views(context)
            return {'CANCELLED'}
        data = context.scene.pinsolver_icp
        if data.alignment_pick_role != self.point_role or data.alignment_pick_index != self.target_index:
            self._clear_pick_state(context)
            return {'CANCELLED'}
        if update_pick_radius_overlay(context, event, [data.source_object, data.target_object]):
            return {'RUNNING_MODAL'}
        if event.type not in {'LEFTMOUSE', 'MOUSE_LMB_2X'} or event.value != 'PRESS':
            return {'PASS_THROUGH'}

        icp_data = context.scene.pinsolver_icp
        idx = self.target_index if self.target_index >= 0 else icp_data.alignment_pin_idx
        if idx < 0 or idx >= len(icp_data.alignment_pins):
            self._clear_pick_state(context)
            return {'CANCELLED'}
        target_obj = icp_data.source_object if self.point_role == 'SOURCE' else icp_data.target_object
        opposite_obj = icp_data.target_object if self.point_role == 'SOURCE' else icp_data.source_object
        if not target_obj and not opposite_obj:
            self.report({'WARNING'}, f"Set {'Source' if self.point_role == 'SOURCE' else 'Target'} Object first")
            self._clear_pick_state(context)
            return {'CANCELLED'}

        region, rv3d, rx, ry = get_3d_region_context(context, event, cross_window=True)
        if not region or not rv3d:
            if self.continuous:
                return {'PASS_THROUGH'}
            self._clear_pick_state(context)
            return {'CANCELLED'}
        origin = region_2d_to_origin_3d(region, rv3d, (rx, ry))
        direction = region_2d_to_vector_3d(region, rv3d, (rx, ry))
        hit, picked_role, picked_obj, loc = raycast_icp_visible_pin_point(
            context,
            icp_data.source_object,
            icp_data.target_object,
            origin,
            direction,
            snap_to_vertex=event.alt,
            depth_view=(region, rv3d, rx, ry)
        )
        if not hit:
            self.report({'WARNING'}, "Raycast missed Source and Target objects")
            if self.continuous:
                return {'RUNNING_MODAL'}
            self._clear_pick_state(context)
            return {'CANCELLED'}

        pin = icp_data.alignment_pins[idx]
        if picked_role == 'SOURCE':
            pin.source_pos_3d = loc
            local, ok = icp_world_to_local(picked_obj, loc)
            pin.source_pos_local = local
            pin.has_source_local = ok
            pin.has_source = True
        else:
            pin.target_pos_3d = loc
            local, ok = icp_world_to_local(picked_obj, loc)
            pin.target_pos_local = local
            pin.has_target_local = ok
            pin.has_target = True
        icp_data.alignment_pin_idx = idx
        icp_data.show_preview_overlay = True
        set_icp_status(icp_data, 'NONE', "")
        redraw_all_3d_views(context)
        bpy.ops.ed.undo_push(message="PinSolver: Pick ICP Alignment Pin")
        if self.continuous:
            if pin.has_source and pin.has_target:
                idx = PINSOLVER_OT_icp_add_pin._add_pin(self, context)
                self.target_index = idx
                self.point_role = 'SOURCE'
            else:
                self.point_role = 'TARGET' if pin.has_source else 'SOURCE'
            icp_data.alignment_pick_role = self.point_role
            icp_data.alignment_pick_index = idx
            return {'RUNNING_MODAL'}
        self._clear_pick_state(context)
        if self.auto_next and picked_role == 'SOURCE' and not pin.has_target:
            try:
                bpy.ops.view3d.pinsolver_icp_pick_pin_point('INVOKE_DEFAULT', point_role='TARGET', target_index=idx, auto_next=False)
            except Exception:
                pass
        elif self.auto_next and picked_role == 'TARGET' and not pin.has_source:
            try:
                bpy.ops.view3d.pinsolver_icp_pick_pin_point('INVOKE_DEFAULT', point_role='SOURCE', target_index=idx, auto_next=False)
            except Exception:
                pass
        return {'FINISHED'}

    def invoke(self, context, event):
        icp_data = context.scene.pinsolver_icp
        if icp_data.alignment_pick_role != 'NONE':
            clear_icp_pick_state(icp_data)
            clear_pick_radius_overlay()
            redraw_all_3d_views(context)
            return {'CANCELLED'}
        idx = self.target_index if self.target_index >= 0 else icp_data.alignment_pin_idx
        if idx < 0 or idx >= len(icp_data.alignment_pins):
            self.report({'WARNING'}, "Add an Alignment Pin first")
            return {'CANCELLED'}
        icp_data.alignment_pick_role = self.point_role
        icp_data.alignment_pick_index = idx
        icp_data.alignment_continuous = self.continuous
        self.target_index = idx
        context.workspace.status_text_set("Click: Pick Source / Target | Esc / RMB: Cancel | Alt: Vertex Snap")
        redraw_all_3d_views(context)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

class PINSOLVER_OT_icp_preview_pin_alignment(Operator):
    bl_idname = "view3d.pinsolver_icp_preview_pin_alignment"
    bl_label = "Preview Pins"
    bl_description = "Preview alignment from Alignment Pins only, without ICP refinement"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        if icp_data.is_icp_running:
            self.report({'WARNING'}, "Cancel or wait for ICP to finish first")
            return {'CANCELLED'}
        start_time = time.perf_counter()
        ok, message = validate_icp_objects(icp_data)
        if not ok:
            set_icp_status(icp_data, 'ERROR', message, elapsed_seconds=time.perf_counter() - start_time)
            self.report({'WARNING'}, message)
            return {'CANCELLED'}

        if not release_other_icp_preview(context, icp_data):
            self.report({'WARNING'}, "ICP is running in another scene")
            return {'CANCELLED'}
        if icp_data.has_preview:
            revert_icp_preview(context, icp_data)

        source = icp_data.source_object
        target = icp_data.target_object
        depsgraph = context.evaluated_depsgraph_get()
        original_matrix = source.matrix_world.copy()
        source_points, target_points = get_icp_alignment_pin_points(icp_data)
        if len(source_points) < 3:
            message = "Pin Align requires 3+ valid pairs"
            set_icp_status(icp_data, 'ERROR', message, source_points=len(source_points), target_points=len(target_points), elapsed_seconds=time.perf_counter() - start_time)
            self.report({'WARNING'}, message)
            return {'CANCELLED'}
        ok, transform, message, pin_pair_count = get_icp_initial_transform(icp_data)
        if not ok:
            set_icp_status(icp_data, 'ERROR', message, source_points=len(source_points), target_points=len(target_points), elapsed_seconds=time.perf_counter() - start_time)
            return {'CANCELLED'}

        try:
            new_matrix = compose_source_world_matrix(original_matrix, transform)
            source.matrix_world = new_matrix
            context.view_layer.update()
            translation, rotation = transform_delta_metrics(transform)
            residual = icp_pin_alignment_residual(source_points, target_points, transform)

            set_icp_runtime_owner(context, icp_data, source, target)
            _icp_runtime_state["original_source_matrix"] = original_matrix.copy()
            _icp_runtime_state["preview_source_matrix"] = new_matrix.copy()
            _icp_runtime_state["result_transform"] = transform.copy()
            _icp_runtime_state["source_fingerprint"] = object_fingerprint(source, depsgraph, icp_data.use_evaluated_source)
            _icp_runtime_state["target_fingerprint"] = object_fingerprint(target, depsgraph, icp_data.use_evaluated_target)

            icp_data.has_preview = True
            icp_data.show_preview_overlay = True
            init_label = "Pin Align + Scale" if icp_data.use_icp_scale_correction else "Pin Align"
            set_icp_status(icp_data, 'PREVIEW', f"{init_label} {pin_pair_count} pairs", residual, translation, rotation, len(source_points), len(target_points), time.perf_counter() - start_time)
            redraw_all_3d_views(context)
            return {'FINISHED'}
        except Exception:
            traceback.print_exc()
            source.matrix_world = original_matrix
            context.view_layer.update()
            icp_data.has_preview = False
            clear_icp_runtime_state()
            set_icp_status(icp_data, 'ERROR', "Pin Align preview failed", elapsed_seconds=time.perf_counter() - start_time)
            return {'CANCELLED'}

class PINSOLVER_OT_icp_preview(Operator):
    bl_idname = "view3d.pinsolver_icp_preview"
    bl_label = "Preview ICP"
    bl_description = "Preview rigid mesh alignment from Source to Target"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        if icp_data.is_icp_running:
            self.report({'WARNING'}, "ICP is already running")
            return {'CANCELLED'}
        ok, message = validate_icp_objects(icp_data)
        if not ok:
            set_icp_status(icp_data, 'ERROR', message)
            self.report({'WARNING'}, message)
            return {'CANCELLED'}

        if not release_other_icp_preview(context, icp_data):
            self.report({'WARNING'}, "ICP is running in another scene")
            return {'CANCELLED'}
        if icp_data.has_preview:
            revert_icp_preview(context, icp_data)

        source = icp_data.source_object
        target = icp_data.target_object
        depsgraph = context.evaluated_depsgraph_get()
        original_matrix = source.matrix_world.copy()
        start_time = time.perf_counter()
        context.window_manager.progress_begin(0, 4)
        try:
            set_icp_runtime_owner(context, icp_data, source, target)
            context.window_manager.progress_update(1)
            ok, initial_transform, message, pin_pair_count = get_icp_initial_transform(icp_data)
            if not ok:
                set_icp_status(icp_data, 'ERROR', message, elapsed_seconds=time.perf_counter() - start_time)
                context.window_manager.progress_end()
                return {'CANCELLED'}
            if pin_pair_count > 0:
                pin_align_matrix = compose_source_world_matrix(original_matrix, initial_transform)
                source.matrix_world = pin_align_matrix
                context.view_layer.update()
                init_label = "Pin Init + Scale" if icp_data.use_icp_scale_correction else "Pin Init"
                set_icp_status(icp_data, 'RUNNING', f"{init_label} {pin_pair_count} pairs + Preparing ICP...", elapsed_seconds=0.0)
                redraw_all_3d_views(context)
            else:
                set_icp_status(icp_data, 'RUNNING', "Preparing ICP...", elapsed_seconds=0.0)
                redraw_all_3d_views(context)

            self._source = source
            self._target = target
            self._scene = context.scene
            self._icp_data = icp_data
            self._original_matrix = original_matrix.copy()
            self._initial_transform = initial_transform.copy()
            self._pin_pair_count = pin_pair_count
            self._source_points_count = 0
            self._target_points_count = 0
            self._start_time = start_time
            self._result = None
            self._worker_error = None
            self._worker_started = False
            self._prepared = False
            self._defer_ticks = 0
            self._cancel_event = threading.Event()
            self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
            _icp_runtime_state["cancel_event"] = self._cancel_event
            icp_data.is_icp_running = True
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception:
            traceback.print_exc()
            source.matrix_world = original_matrix
            context.view_layer.update()
            icp_data.has_preview = False
            icp_data.is_icp_running = False
            clear_icp_runtime_state()
            set_icp_status(icp_data, 'ERROR', "ICP preview failed", elapsed_seconds=time.perf_counter() - start_time)
            context.window_manager.progress_end()
            return {'CANCELLED'}

    def _worker_run(self):
        try:
            source_points, target_points, target_normals, source_normals = self._worker_args
            self._result = run_icp(source_points, target_points, self._settings, target_normals, source_normals, self._cancel_event)
        except Exception as exc:
            self._worker_error = exc

    def _prepare_and_start_worker(self, context):
        icp_data = self._icp_data
        if self._cancel_event.is_set() or _icp_runtime_state.get("input_invalidated", False):
            self._finish_modal(context)
            self._restore_original(context)
            set_icp_status(icp_data, 'CANCELLED', "ICP cancelled", elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}

        try:
            depsgraph = context.evaluated_depsgraph_get()
            source_sample_count, target_sample_count = get_icp_effective_sample_counts(icp_data, self._source, self._target)
            source_selected_faces, source_selected_vertices, source_vertex_group_name = get_icp_source_mask_options(icp_data)
            source_use_evaluated = bool(icp_data.use_evaluated_source) and not (source_selected_faces or source_selected_vertices)
            target_use_evaluated = bool(icp_data.use_evaluated_target) and not bool(icp_data.target_selected_faces_only)
            pin_source_focus, pin_target_focus = get_icp_alignment_pin_points(icp_data)
            focus_fraction = 0.20 if len(pin_source_focus) >= 3 else 0.0
            context.window_manager.progress_update(2)
            set_icp_status(icp_data, 'RUNNING', "Sampling Source...", elapsed_seconds=time.perf_counter() - self._start_time)
            source_points, source_normals, message = sample_icp_object_points_with_normals(
                self._source,
                depsgraph,
                source_use_evaluated,
                source_selected_faces,
                source_sample_count,
                icp_data.random_seed,
                source_selected_vertices,
                source_vertex_group_name,
                self._cancel_event,
                pin_source_focus,
                focus_fraction
            )
            if source_points is None:
                self._finish_modal(context)
                self._restore_original(context)
                set_icp_status(icp_data, 'ERROR', f"Source: {message}", elapsed_seconds=time.perf_counter() - self._start_time)
                return {'CANCELLED'}
            if self._cancel_event.is_set():
                self._finish_modal(context)
                self._restore_original(context)
                set_icp_status(icp_data, 'CANCELLED', "ICP cancelled", elapsed_seconds=time.perf_counter() - self._start_time)
                return {'CANCELLED'}

            context.window_manager.progress_update(3)
            set_icp_status(icp_data, 'RUNNING', "Sampling Target...", source_points=len(source_points), elapsed_seconds=time.perf_counter() - self._start_time)
            target_points, target_normals, message = sample_icp_object_points_with_normals(
                self._target,
                depsgraph,
                target_use_evaluated,
                icp_data.target_selected_faces_only,
                target_sample_count,
                icp_data.random_seed + 1,
                cancel_event=self._cancel_event,
                focus_points=pin_target_focus,
                focus_fraction=focus_fraction
            )
            if target_points is None:
                self._finish_modal(context)
                self._restore_original(context)
                set_icp_status(icp_data, 'ERROR', f"Target: {message}", source_points=len(source_points), elapsed_seconds=time.perf_counter() - self._start_time)
                return {'CANCELLED'}
            if self._cancel_event.is_set():
                self._finish_modal(context)
                self._restore_original(context)
                set_icp_status(icp_data, 'CANCELLED', "ICP cancelled", source_points=len(source_points), target_points=len(target_points), elapsed_seconds=time.perf_counter() - self._start_time)
                return {'CANCELLED'}

            self._source_points_count = len(source_points)
            self._target_points_count = len(target_points)
            self._settings = get_icp_settings(icp_data, self._source, self._target)
            if self._pin_pair_count == 0:
                self._settings = constrain_no_pin_icp_settings(
                    self._settings, self._source, self._target)
            self._worker_args = (
                source_points.copy(),
                target_points.copy(),
                target_normals.copy() if target_normals is not None else None,
                source_normals.copy() if source_normals is not None else None,
            )
            self._prepared = True
            set_icp_status(icp_data, 'RUNNING', "Running ICP...", source_points=self._source_points_count, target_points=self._target_points_count, elapsed_seconds=time.perf_counter() - self._start_time)
            self._start_worker(context)
            return {'RUNNING_MODAL'}
        except IcpCancelled:
            self._finish_modal(context)
            self._restore_original(context)
            set_icp_status(icp_data, 'CANCELLED', "ICP cancelled", elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}
        except Exception:
            traceback.print_exc()
            self._finish_modal(context)
            self._restore_original(context)
            set_icp_status(icp_data, 'ERROR', "ICP preview failed", elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}

    def _start_worker(self, context):
        self._worker_started = True
        self._thread = threading.Thread(target=self._worker_run, name="PinSolverICPPreview", daemon=True)
        self._thread.start()
        context.window_manager.progress_update(3)

    def _finish_modal(self, context):
        if getattr(self, "_timer", None) is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        context.window_manager.progress_end()
        icp_data = self._icp_data
        icp_data.is_icp_running = False
        _icp_runtime_state["cancel_event"] = None

    def _restore_original(self, context):
        if getattr(self, "_source", None) and getattr(self, "_original_matrix", None):
            self._source.matrix_world = self._original_matrix
            context.view_layer.update()
        self._icp_data.has_preview = False
        clear_icp_runtime_state()
        redraw_all_3d_views(context)

    def modal(self, context, event):
        icp_data = self._icp_data
        if event.type == 'ESC':
            if getattr(self, "_cancel_event", None):
                self._cancel_event.set()
                set_icp_status(icp_data, 'RUNNING', "Cancelling ICP...", source_points=getattr(self, "_source_points_count", 0), target_points=getattr(self, "_target_points_count", 0), elapsed_seconds=time.perf_counter() - self._start_time)
            return {'RUNNING_MODAL'}

        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        if not self._prepared:
            if self._cancel_event.is_set():
                self._finish_modal(context)
                self._restore_original(context)
                set_icp_status(icp_data, 'CANCELLED', "ICP cancelled", elapsed_seconds=time.perf_counter() - self._start_time)
                return {'CANCELLED'}
            self._defer_ticks += 1
            set_icp_status(icp_data, 'RUNNING', "Preparing ICP...", elapsed_seconds=time.perf_counter() - self._start_time)
            redraw_all_3d_views(context)
            if self._defer_ticks < 3:
                return {'RUNNING_MODAL'}
            return self._prepare_and_start_worker(context)

        if not self._worker_started:
            self._start_worker(context)
            return {'RUNNING_MODAL'}

        if self._thread.is_alive():
            set_icp_status(icp_data, 'RUNNING', "Running ICP...", source_points=self._source_points_count, target_points=self._target_points_count, elapsed_seconds=time.perf_counter() - self._start_time)
            redraw_all_3d_views(context)
            return {'RUNNING_MODAL'}

        if self._cancel_event.is_set() or _icp_runtime_state.get("input_invalidated", False):
            self._finish_modal(context)
            self._restore_original(context)
            set_icp_status(icp_data, 'CANCELLED', "ICP cancelled", elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}

        self._finish_modal(context)

        if self._worker_error is not None:
            traceback.print_exception(type(self._worker_error), self._worker_error, self._worker_error.__traceback__)
            self._restore_original(context)
            set_icp_status(icp_data, 'ERROR', "ICP preview failed", elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}

        result = self._result
        if result is None:
            self._restore_original(context)
            set_icp_status(icp_data, 'ERROR', "ICP preview failed", elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}

        if not result.success:
            self._restore_original(context)
            status = 'CANCELLED' if result.message == "ICP cancelled" else 'ERROR'
            set_icp_status(icp_data, status, result.message, result.residual, source_points=self._source_points_count, target_points=self._target_points_count, elapsed_seconds=time.perf_counter() - self._start_time)
            return {'CANCELLED'}

        depsgraph = context.evaluated_depsgraph_get()
        total_transform = result.transform @ self._initial_transform
        new_matrix = compose_source_world_matrix(self._original_matrix, total_transform)
        self._source.matrix_world = new_matrix
        context.view_layer.update()
        translation, rotation = transform_delta_metrics(total_transform)

        use_evaluated_source = bool(icp_data.use_evaluated_source)
        use_evaluated_target = bool(icp_data.use_evaluated_target)
        _icp_runtime_state["original_source_matrix"] = self._original_matrix.copy()
        _icp_runtime_state["preview_source_matrix"] = new_matrix.copy()
        _icp_runtime_state["result_transform"] = total_transform.copy()
        _icp_runtime_state["source_fingerprint"] = object_fingerprint(self._source, depsgraph, use_evaluated_source)
        _icp_runtime_state["target_fingerprint"] = object_fingerprint(self._target, depsgraph, use_evaluated_target)

        icp_data.has_preview = True
        if self._pin_pair_count > 0:
            init_label = "Pin Init + Scale" if icp_data.use_icp_scale_correction else "Pin Init"
            result_message = f"{init_label} {self._pin_pair_count} pairs + {result.message}"
        else:
            result_message = result.message
        result_status = 'WARNING' if result.confidence < 0.35 else 'PREVIEW'
        if result_status == 'WARNING':
            result_message = f"Low confidence | {result_message}"
        set_icp_status(
            icp_data,
            result_status,
            result_message,
            result.residual,
            translation,
            rotation,
            self._source_points_count,
            self._target_points_count,
            time.perf_counter() - self._start_time,
            result.confidence,
            result.overlap_ratio,
            result.p95_residual,
            result.coverage_ratio,
        )
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_icp_cancel(Operator):
    bl_idname = "view3d.pinsolver_icp_cancel"
    bl_label = "Cancel ICP"
    bl_description = "Cancel the running ICP preview"
    bl_options = {'REGISTER'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        cancel_event = _icp_runtime_state.get("cancel_event")
        if cancel_event is None or not icp_data.is_icp_running:
            self.report({'INFO'}, "No ICP preview is running")
            return {'CANCELLED'}
        cancel_event.set()
        set_icp_status(icp_data, 'RUNNING', "Cancelling ICP...", source_points=icp_data.result_source_points, target_points=icp_data.result_target_points, elapsed_seconds=icp_data.result_elapsed_seconds)
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_icp_apply(Operator):
    bl_idname = "view3d.pinsolver_icp_apply"
    bl_label = "Apply ICP"
    bl_description = "Apply the current ICP preview"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        if icp_data.is_icp_running:
            self.report({'WARNING'}, "Cancel or wait for ICP to finish first")
            return {'CANCELLED'}
        source = icp_data.source_object
        target = icp_data.target_object
        if not icp_data.has_preview or not source or not target:
            set_icp_status(icp_data, 'ERROR', "No ICP preview to apply")
            return {'CANCELLED'}
        preview_matrix = _icp_runtime_state.get("preview_source_matrix")
        if not icp_runtime_owner_matches(icp_data) or preview_matrix is None:
            set_icp_status(icp_data, 'ERROR', "Preview state is missing")
            return {'CANCELLED'}
        if not matrix_world_nearly_equal(source.matrix_world, preview_matrix):
            set_icp_status(icp_data, 'ERROR', "Source changed after Preview. Run Preview again")
            return {'CANCELLED'}
        if 0.0 <= icp_data.result_confidence < 0.12:
            set_icp_status(icp_data, 'ERROR', "ICP confidence is too low. Adjust Pins or Source Mask and Preview again")
            return {'CANCELLED'}
        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        source_fp = object_fingerprint(source, depsgraph, icp_data.use_evaluated_source)
        if source_fp != _icp_runtime_state.get("source_fingerprint"):
            set_icp_status(icp_data, 'ERROR', "Source changed after Preview. Run Preview again")
            return {'CANCELLED'}
        target_fp = object_fingerprint(target, depsgraph, icp_data.use_evaluated_target)
        if target_fp != _icp_runtime_state.get("target_fingerprint"):
            set_icp_status(icp_data, 'ERROR', "Target changed after Preview. Run Preview again")
            return {'CANCELLED'}
        icp_data.has_preview = False
        icp_data.show_preview_overlay = False
        icp_data.alignment_pins.clear()
        icp_data.alignment_pin_idx = 0
        clear_icp_pick_state(icp_data)
        clear_icp_runtime_state()
        set_icp_status(icp_data, 'NONE', "")
        bpy.ops.ed.undo_push(message="PinSolver: Apply ICP Alignment")
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_icp_revert(Operator):
    bl_idname = "view3d.pinsolver_icp_revert"
    bl_label = "Revert ICP"
    bl_description = "Revert the current ICP preview"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        if icp_data.is_icp_running:
            self.report({'WARNING'}, "Cancel or wait for ICP to finish first")
            return {'CANCELLED'}
        if not revert_icp_preview(context, icp_data):
            set_icp_status(icp_data, 'ERROR', "No ICP preview to revert")
            return {'CANCELLED'}
        set_icp_status(icp_data, 'REVERTED', "Reverted")
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_icp_swap_objects(Operator):
    bl_idname = "view3d.pinsolver_icp_swap_objects"
    bl_label = "Swap ICP Objects"
    bl_description = "Swap Source and Target objects"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _icp_object_change_guard
        icp_data = context.scene.pinsolver_icp
        if icp_data.is_icp_running:
            self.report({'WARNING'}, "Cancel or wait for ICP to finish first")
            return {'CANCELLED'}
        if icp_data.has_preview:
            revert_icp_preview(context, icp_data)
        source_object = icp_data.source_object
        target_object = icp_data.target_object
        _icp_object_change_guard = True
        try:
            icp_data.source_object = target_object
            icp_data.target_object = source_object
        finally:
            _icp_object_change_guard = False

        for pin in icp_data.alignment_pins:
            pin.source_pos_3d, pin.target_pos_3d = pin.target_pos_3d[:], pin.source_pos_3d[:]
            pin.source_pos_local, pin.target_pos_local = pin.target_pos_local[:], pin.source_pos_local[:]
            pin.has_source, pin.has_target = pin.has_target, pin.has_source
            pin.has_source_local, pin.has_target_local = pin.has_target_local, pin.has_source_local
        clear_icp_pick_state(icp_data)
        set_icp_status(icp_data, 'NONE', "")
        redraw_all_3d_views(context)
        return {'FINISHED'}

class PINSOLVER_OT_icp_set_objects_from_selection(Operator):
    bl_idname = "view3d.pinsolver_icp_set_objects_from_selection"
    bl_label = "Set ICP Objects from Selection"
    bl_description = "Set Source from the selected mesh and Target from the active mesh"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        icp_data = context.scene.pinsolver_icp
        if icp_data.is_icp_running:
            self.report({'WARNING'}, "Cancel or wait for ICP to finish first")
            return {'CANCELLED'}

        selected_meshes = [obj for obj in context.selected_objects if obj.type in {'MESH', 'POINTCLOUD'}]
        if len(selected_meshes) != 2:
            self.report({'WARNING'}, "Select exactly two meshes or point clouds")
            return {'CANCELLED'}

        active_object = context.active_object
        if active_object in selected_meshes:
            target = active_object
            source = next(obj for obj in selected_meshes if obj != target)
        else:
            source, target = selected_meshes

        if icp_data.has_preview:
            revert_icp_preview(context, icp_data)
        icp_data.source_object = source
        icp_data.target_object = target
        set_icp_status(icp_data, 'NONE', "")
        redraw_all_3d_views(context)
        return {'FINISHED'}

# ==========================================
# 4. Drawing Overlays
# ==========================================
def draw_circle_outline(x, y, radius, color):
    coords = [(x+radius*math.cos(t), y+radius*math.sin(t)) for t in np.linspace(0, 2*math.pi, 65)]
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'LINE_STRIP', {"pos": coords})
    gpu.state.blend_set('ALPHA')
    try:
        shader.bind()
        shader.uniform_float('color', color)
        batch.draw(shader)
    finally:
        gpu.state.blend_set('NONE')


def draw_shape(x, y, radius, color, shape='CIRCLE'):
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    verts, indices = [], []
    if shape == 'CIRCLE':
        for i in range(16):
            th = 2 * np.pi * i / 16
            verts.append((x + radius * np.cos(th), y + radius * np.sin(th)))
        for i in range(1, 16): indices.append((0, i, i+1))
        indices.append((0, 16, 1))
        verts.insert(0, (x, y))
    else:
        verts = [(x-radius, y-radius), (x+radius, y-radius), (x+radius, y+radius), (x-radius, y+radius)]
        indices = [(0, 1, 2), (0, 2, 3)]
    batch = batch_for_shader(shader, 'TRIS', {"pos": verts}, indices=indices)
    gpu.state.blend_set('ALPHA'); shader.bind(); shader.uniform_float("color", color); batch.draw(shader); gpu.state.blend_set('NONE')

def draw_line(x1, y1, x2, y2, color, line_width=1.0):
    try: gpu.state.line_width_set(line_width)
    except: pass
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'LINES', {"pos": [(x1, y1), (x2, y2)]})
    gpu.state.blend_set('ALPHA'); shader.bind(); shader.uniform_float("color", color); batch.draw(shader); gpu.state.blend_set('NONE')
    try: gpu.state.line_width_set(1.0)
    except: pass

@reconstruction.defer_camera_format_in_draw
def draw_callback_icp_overlay(lens_points=None, restore=False):
    if depth_pick._rendering:
        return
    context = bpy.context
    if not getattr(context, "space_data", None) or context.space_data.type != 'VIEW_3D': return
    icp_data = getattr(context.scene, "pinsolver_icp", None)
    if not icp_data or not icp_data.show_preview_overlay: return
    has_alignment_pins = any(p.has_source or p.has_target for p in icp_data.alignment_pins)
    if not has_alignment_pins: return
    if not restore and magnifier.defer_pin_overlays(context): return
    
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    def color_with_opacity(color, opacity=1.0):
        result = list(color)
        result[3] *= opacity
        return tuple(result)

    def draw_point_batch(points, color, size):
        if not points:
            return
        try: gpu.state.point_size_set(size)
        except Exception: pass
        batch = batch_for_shader(shader, 'POINTS', {"pos": points})
        shader.bind(); shader.uniform_float("color", color); batch.draw(shader)
        if lens_points is not None:
            for point in points:
                pixel = location_3d_to_region_2d(context.region, context.region_data, Vector(point))
                if pixel is not None:
                    lens_points.append((pixel.x, pixel.y, size/2., color, 'SQUARE'))

    def draw_line_batch(points, color, width):
        if not points:
            return
        try: gpu.state.line_width_set(width)
        except Exception: pass
        batch = batch_for_shader(shader, 'LINES', {"pos": points})
        shader.bind(); shader.uniform_float("color", color); batch.draw(shader)
    
    pin_source = []
    pin_target = []
    pin_lines = []
    active_pin_source = []
    active_pin_target = []
    active_pin_lines = []
    active_idx = icp_data.alignment_pin_idx
    for idx, pin in enumerate(icp_data.alignment_pins):
        src_vec = get_icp_pin_source_world(icp_data, pin)
        tgt_vec = get_icp_pin_target_world(icp_data, pin)
        src = tuple(float(v) for v in src_vec) if src_vec is not None else None
        tgt = tuple(float(v) for v in tgt_vec) if tgt_vec is not None else None
        is_active = idx == active_idx
        pin_color = color_with_opacity(pin.color, 1.0)
        if src:
            if is_active:
                active_pin_source.append(src)
            else:
                pin_source.append((src, pin_color))
        if tgt:
            if is_active:
                active_pin_target.append(tgt)
            else:
                pin_target.append((tgt, pin_color))
        if src and tgt:
            if is_active:
                active_pin_lines.extend([src, tgt])
            else:
                pin_lines.append((src, tgt, color_with_opacity(pin.color, icp_data.icp_line_opacity)))

    for src, tgt, line_color in pin_lines:
        draw_line_batch([src, tgt], line_color, float(icp_data.icp_line_width))
    for point, point_color in pin_target:
        draw_point_batch([point], point_color, float(icp_data.icp_pin_radius))
    for point, point_color in pin_source:
        draw_point_batch([point], point_color, float(icp_data.icp_pin_radius))
    active_pin = icp_data.alignment_pins[active_idx] if 0 <= active_idx < len(icp_data.alignment_pins) else None
    active_color = color_with_opacity(active_pin.color, 1.0) if active_pin else (1.0, 1.0, 1.0, 1.0)
    active_line_color = color_with_opacity(active_pin.color, icp_data.icp_line_opacity) if active_pin else active_color
    draw_line_batch(active_pin_lines, active_line_color, float(icp_data.icp_line_width) + 1.0)
    draw_point_batch(active_pin_target, active_color, float(icp_data.icp_active_pin_radius))
    draw_point_batch(active_pin_source, active_color, float(icp_data.icp_active_pin_radius))
        
    gpu.state.blend_set('NONE')
    try: gpu.state.point_size_set(1.0)
    except Exception: pass
    try: gpu.state.line_width_set(1.0)
    except Exception: pass

@reconstruction.defer_camera_format_in_draw
def draw_callback_overlay(lens_points=None, restore=False):
    if depth_pick._rendering:
        return
    context = bpy.context
    if not getattr(context, "space_data", None) or context.space_data.type != 'VIEW_3D': return
    cam_data, target_data, target_obj = get_active_target_data(context)
    if not cam_data or not target_data or not cam_data.show_overlays: return
    if cam_data.ui_mode == 'RECONSTRUCTION': return
        
    region = context.region
    rv3d = context.region_data
    if region.type != 'WINDOW': return
    is_cam_view = (rv3d.view_perspective == 'CAMERA')
    
    cam_region = region if is_cam_view else None
    cam_rv3d = rv3d if is_cam_view else None
    
    settings = context.scene.pinsolver_settings
    pins, active_idx = get_pins(cam_data, target_data)

    out_c = list(settings.text_outline_color)
    out_c[3] *= settings.overlay_opacity
    use_out = settings.text_use_outline

    def _draw_txt(txt, x, y, sz, c):
        blf.size(0, sz)
        if use_out:
            blf.color(0, *out_c)
            for dx, dy in [(1,1), (1,-1), (-1,1), (-1,-1), (1,0), (-1,0), (0,1), (0,-1)]:
                blf.position(0, x + dx, y + dy, 0)
                blf.draw(0, txt)
        blf.color(0, *c)
        blf.position(0, x, y, 0)
        blf.draw(0, txt)

    def _draw_txt_centered(txt, y, sz, c):
        blf.size(0, sz)
        x = (region.width - blf.dimensions(0, txt)[0]) / 2
        _draw_txt(txt, x, y, sz, c)

    if cam_data.is_edit_mode and not restore:
        tc = (0.2, 0.8, 1.0, settings.overlay_opacity)
        _draw_txt_centered(UIStrings.OVERLAY_EDIT_TITLE, 80, 20, tc)
        
        sub_str = UIStrings.OVERLAY_EDIT_SUB_LAYOUT if cam_data.ui_mode == 'LAYOUT' else UIStrings.OVERLAY_EDIT_SUB_MM
        sc = (1.0, 1.0, 1.0, 0.9 * settings.overlay_opacity)
        _draw_txt_centered(sub_str, 55, 14, sc)
        _draw_txt_centered(UIStrings.OVERLAY_FINE_DRAG, 35, 14, sc)
        
    elif cam_data.is_tweak_mode and not restore:
        active_pins = sum(1 for p in pins if p.use_tweak)
        if active_pins == 0: title, tc = UIStrings.OVERLAY_TWEAK_ADD, (1.0, 0.6, 0.0, settings.overlay_opacity)
        elif active_pins == 1: title, tc = UIStrings.OVERLAY_TWEAK_PAN, (0.4, 0.8, 1.0, settings.overlay_opacity)
        elif active_pins == 2: title, tc = UIStrings.OVERLAY_TWEAK_ORBIT, (0.6, 1.0, 0.6, settings.overlay_opacity)
        else: title, tc = UIStrings.OVERLAY_TWEAK_FULL.format(count=active_pins), (1.0, 0.2, 0.2, settings.overlay_opacity)
            
        m_txt = target_obj.name if target_obj else "Camera"
        sub = UIStrings.OVERLAY_TWEAK_SUB.format(target=m_txt)
        _draw_txt_centered(title, 80, 20, tc)
        
        sc = (1.0, 1.0, 1.0, 0.9 * settings.overlay_opacity)
        _draw_txt_centered(sub, 55, 14, sc)
        _draw_txt_centered(UIStrings.OVERLAY_FINE_DRAG, 35, 14, sc)
        
    if target_data.last_error and not cam_data.is_tweak_mode and not restore:
        ec = (1.0, 0.2, 0.2, settings.overlay_opacity)
        _draw_txt_centered(target_data.last_error, 15, 14, ec)

    if not restore and magnifier.defer_pin_overlays(context):
        return
    blf.size(0, settings.text_size)

    draw_name = settings.show_name_tweak if cam_data.is_tweak_mode else settings.show_name_solve
    bounds = get_camera_frame_bounds(context, cam_region, cam_rv3d)
    camintr, distcoef, res_x, res_y = get_cv_camera_params(context, cam_data)

    num_pins = len(pins)
    draw_order = [i for i in range(num_pins) if i != active_idx]
    if 0 <= active_idx < num_pins:
        draw_order.append(active_idx)

    for i in draw_order:
        pin = pins[i]
        
        is_active = False
        if cam_data.ui_mode == 'LAYOUT':
            if cam_data.is_edit_mode:
                is_active = True
            elif cam_data.is_tweak_mode and pin.use_tweak:
                is_active = True
            elif not cam_data.is_tweak_mode and pin.use_initial:
                is_active = True
        else: # MATCHMOVE
            is_active = pin.use_initial
            
        if not is_active: continue
        
        p2d = get_current_pin_pos_2d(context, cam_data, pin)
        has_2d = (p2d is not None)
        has_3d = pin.has_valid_3d
        
        if cam_data.ui_mode == 'MATCHMOVE' and not has_2d and not has_3d:
            continue
            
        is_selected = (i == active_idx)
        
        color = list(pin.color)
        text_color = list(settings.text_color) if settings.text_use_custom_color else list(pin.color)
        
        opacity_mult = 1.0 if is_selected else 0.5
        
        if not has_3d and not is_selected:
            color = [1, 1, 1, 0.4 * settings.overlay_opacity]
            if not settings.text_use_custom_color:
                text_color = [1, 1, 1, 0.5 * settings.overlay_opacity]
            else:
                text_color[3] = 0.5 * settings.overlay_opacity
        else:
            color[3] = opacity_mult * settings.overlay_opacity
            text_color[3] = opacity_mult * settings.overlay_opacity
            
        current_radius = int(settings.pin_radius * 1.2) if is_selected else settings.pin_radius
        
        c2d_3dpin = location_3d_to_region_2d(region, rv3d, Vector(pin.pos_3d)) if has_3d else None
        c2d_2dpin_display = None

        if is_cam_view and cam_region and cam_rv3d and has_2d:
            if cam_data.use_distortion_overlay:
                c2d_2dpin_display = _get_undistorted_2d_coords_cached(p2d, bounds, camintr, distcoef, res_x, res_y)
            else:
                px = get_pin_pixel_coords(context, p2d, bounds=bounds)
                c2d_2dpin_display = Vector(px) if px else None
            
            if c2d_2dpin_display:
                if cam_data.ui_mode == 'MATCHMOVE' and settings.show_track_pick_radius and pin.is_track_linked:
                    radius = min(bounds[2]-bounds[0], bounds[3]-bounds[1])*settings.track_pick_radius/100.0
                    draw_circle_outline(c2d_2dpin_display.x, c2d_2dpin_display.y, radius, (*color[:3], 0.35))
                if not cam_data.is_tweak_mode or cam_data.is_edit_mode:
                    draw_shape(c2d_2dpin_display.x, c2d_2dpin_display.y, current_radius, color, 'CIRCLE')
                    if lens_points is not None:
                        lens_points.append((c2d_2dpin_display.x, c2d_2dpin_display.y, current_radius, tuple(color), 'CIRCLE'))
                    if draw_name:
                        _draw_txt(f"2D: {pin.name}", c2d_2dpin_display.x + 10, c2d_2dpin_display.y + 10, settings.text_size, text_color)

        if c2d_3dpin:
            draw_shape(c2d_3dpin.x, c2d_3dpin.y, current_radius, color, 'SQUARE')
            if lens_points is not None:
                lens_points.append((c2d_3dpin.x, c2d_3dpin.y, current_radius, tuple(color), 'SQUARE'))
            if draw_name:
                text_3d = f"3D: {pin.name}"
                if settings.show_weight_3d and not pin.is_track_linked:
                    text_3d += f" [W:{pin.weight:.2f}]"
                if settings.show_error_3d and not cam_data.is_tweak_mode and pin.reproj_error >= 0:
                    if cam_data.ui_mode == 'LAYOUT':
                        text_3d += f" [Err:{pin.reproj_error:.2f}]"
                    else:
                        text_3d += f" [Err:{pin.reproj_error:.2f}]"
                
                _draw_txt(text_3d, c2d_3dpin.x + 10, c2d_3dpin.y - 15, settings.text_size, text_color)

        if is_cam_view and c2d_3dpin and c2d_2dpin_display and not cam_data.is_tweak_mode:
            err = pin.reproj_error
            if err >= 0 and sum(1 for p in pins if getattr(p, 'use_initial') and p.has_valid_3d) >= 3:
                r, g = min(1.0, err / 15.0), max(0.0, 1.0 - (err / 15.0))
                line_color = (r, g, 0.0, settings.line_opacity * settings.overlay_opacity)
                draw_line(c2d_3dpin.x, c2d_3dpin.y, c2d_2dpin_display.x, c2d_2dpin_display.y, line_color, settings.line_width)

    blf.shadow(0, 0, 0.0, 0.0, 0.0, 0.0)

# ==========================================
# 5. UI Panels
# ==========================================
class PINSOLVER_UL_targets(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.prop(item, "obj", text="")

class PINSOLVER_UL_icp_pins(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        split_main = layout.split(factor=0.82, align=True)
        r_left = split_main.split(factor=0.13, align=True)
        r_left.operator_context = 'INVOKE_DEFAULT'
        icp_data = context.scene.pinsolver_icp
        status_icon = 'CHECKMARK' if item.has_source and item.has_target else 'ERROR'
        r_left.prop(item, "color", text="")
        r_name = r_left.row(align=True)
        r_name.label(text="", icon=status_icon)
        r_name.prop(item, "name", text="", emboss=False)
        pick_row = split_main.row(align=True)
        pick_row.operator_context = 'INVOKE_DEFAULT'
        picking = icp_data.alignment_pick_role != 'NONE' and icp_data.alignment_pick_index == index
        op = pick_row.operator("view3d.pinsolver_icp_pick_pin_point", text="", icon='EYEDROPPER', depress=picking)
        op.point_role = 'SOURCE'
        op.target_index = index
        op.auto_next = not (item.has_source and item.has_target)

class PINSOLVER_UL_pins(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        split_main = layout.split(factor=0.6, align=True)
        
        r_left = split_main.split(factor=0.15, align=True)
        r_left.prop(item, "color", text="")
        
        r_name = r_left.row(align=True)
        if not item.has_valid_3d:
            r_name.label(text="", icon='ERROR')
        r_name.prop(item, "name", text="", emboss=False)
        
        r_right = split_main.row(align=True)
        r_right.prop(item, "weight", text="")
        
        op_solve = r_right.operator("view3d.pinsolver_toggle_pin_mode", text="", icon='CON_TRACKTO', depress=item.use_initial)
        op_solve.mode = 'SOLVE'
        op_solve.index = index
        
        op_tweak = r_right.operator("view3d.pinsolver_toggle_pin_mode", text="", icon='VIEW_PAN', depress=item.use_tweak)
        op_tweak.mode = 'TWEAK'
        op_tweak.index = index

class PINSOLVER_UL_mm_pins(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        camera = context.scene.camera
        is_active_tracker = True
        if camera and hasattr(camera, "pinsolver_data"):
            cam_data = camera.pinsolver_data
            p2d = get_current_pin_pos_2d(context, cam_data, item)
            is_active_tracker = (p2d is not None)

        split_main = layout.split(factor=0.55, align=True)
        
        r_left = split_main.split(factor=0.2, align=True)
        r_left.enabled = is_active_tracker 
        r_left.prop(item, "color", text="")
        
        r_name = r_left.row(align=True)
        if not item.has_valid_3d:
            r_name.label(text="", icon='ERROR')
        r_name.prop(item, "name", text="", emboss=False)
        
        r_right = split_main.row(align=True)
        
        r_center = r_right.row(align=True)
        r_center.enabled = is_active_tracker
        r_center.prop(item, "weight", text="")
        if item.reproj_error >= 0:
            r_center.label(text=f"{item.reproj_error:.1f}")
        else:
            r_center.label(text="")
            
        icon_str = 'HIDE_OFF' if item.use_initial else 'HIDE_ON'
        r_right.prop(item, "use_initial", text="", icon=icon_str, emboss=False)

def draw_pinsolver_settings(context, layout, cam_data):
    layout.row(align=True).prop(cam_data, "show_settings", text="PinSolver Settings", icon='TRIA_DOWN' if cam_data.show_settings else 'TRIA_RIGHT', emboss=False)
    if cam_data.show_settings:
        settings = context.scene.pinsolver_settings
        col = layout.column(align=True)
        if cam_data.ui_mode == 'MATCHMOVE':
            col.prop(settings, "sync_track_selection")
        col.prop(settings, "lock_camera_z")
        col.separator()
        col.prop(settings, "show_name_solve")
        col.prop(settings, "show_name_tweak")
        col.prop(settings, "show_error_3d")
        col.prop(settings, "show_weight_3d")
        col.separator()
        col.prop(settings, "text_use_custom_color")
        if settings.text_use_custom_color:
            col.prop(settings, "text_color")
        col.prop(settings, "text_use_outline")
        if settings.text_use_outline:
            col.prop(settings, "text_outline_color")
        col.separator()
        col.prop(settings, "pin_radius")
        col.prop(settings, "text_size")
        col.prop(settings, "line_width")
        col.prop(settings, "line_opacity")
        col.prop(settings, "overlay_opacity")
        col.separator()
        col.prop(settings, "add_pin_offset")
        col.separator()
        magnifier.draw_options(col, settings)
        draw_point_pick_options(col, settings)
        if cam_data.ui_mode == 'MATCHMOVE':
            col.prop(settings, "track_pick_radius")
            col.prop(settings, "show_track_pick_radius")

class PINSOLVER_PT_panel(Panel):
    bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'; bl_category = 'PinSolver'; bl_label = "PinSolver"

    @staticmethod
    def draw_calib_row(parent, p_data, p_name, t_data, t_prop, label, can_calib):
        r = parent.row(align=True); split = r.split(factor=0.15, align=True)
        c = split.column(align=True); c.enabled = can_calib; c.prop(p_data, p_name, text="")
        split.prop(t_data, t_prop, text=label)

    def draw(self, context):
        layout = self.layout
        if not HAS_OPENCV:
            layout.alert = True; layout.label(text="OpenCV Required!", icon='ERROR'); layout.alert = False
            layout.label(text="Ensure 'opencv-python' wheel is installed", icon='INFO')
            return

        camera = context.scene.camera
        camera_row = layout.row()
        camera_row.enabled = reconstruction._placement_editor is None
        camera_row.prop(context.scene, "camera", text="", icon='OUTLINER_OB_CAMERA')
        if not camera or camera.type != 'CAMERA':
            settings = context.scene.pinsolver_settings
            layout.row().prop(settings, 'empty_camera_mode', expand=True)
            layout.separator()
            if settings.empty_camera_mode == 'RECONSTRUCTION':
                reconstruction.draw_panel(context, layout)
            else:
                layout.label(text="Select a scene camera", icon='INFO')
            return

        cam_data, target_data, target_obj = get_active_target_data(context)
        
        modes = layout.row()
        modes.enabled = not (cam_data.is_tweak_mode or cam_data.is_edit_mode)
        if cam_data.ui_mode == 'RECONSTRUCTION':
            modes.enabled = reconstruction._editor is None and reconstruction._placement_editor is None
        modes.prop(cam_data, "ui_mode", expand=True)
        layout.separator()
        if cam_data.ui_mode == 'RECONSTRUCTION':
            split = layout.split(factor=0.45)
            row = split.row(align=True)
            row.operator("view3d.pinsolver_toggle_show_pins", text="Show Pins", icon='RESTRICT_VIEW_OFF' if cam_data.show_overlays else 'RESTRICT_VIEW_ON', depress=cam_data.show_overlays)
            row.prop(cam_data, "use_distortion_overlay", text="", icon='OUTLINER_OB_CAMERA')
            data = context.scene.pinsolver_reconstruction
            split.label(text=f"RMS Err: {data.rms:.1f} px" if reconstruction.result_ready(data) else "RMS Err: ---")
            reconstruction.draw_panel(context, layout)
            layout.separator()
            draw_pinsolver_settings(context, layout, cam_data)
            return
        
        split = layout.split(factor=0.45)
        r1 = split.row(align=True)
        r1.operator("view3d.pinsolver_toggle_show_pins", text="Show Pins", icon='RESTRICT_VIEW_OFF' if cam_data.show_overlays else 'RESTRICT_VIEW_ON', depress=cam_data.show_overlays)
        r1.prop(cam_data, "use_distortion_overlay", text="", icon='OUTLINER_OB_CAMERA')
        
        if target_data:
            if cam_data.ui_mode == 'LAYOUT':
                err_val = target_data.layout_avg_error
                if err_val >= 0 and not cam_data.is_tweak_mode:
                    split.label(text=f"Avg Err: {err_val:.1f} px")
                else:
                    split.label(text="Frame Err: ---")
            else:
                err_val = target_data.mm_avg_error
                if err_val >= 0 and not cam_data.is_tweak_mode:
                    split.label(text=f"Seq Avg Err: {err_val:.1f} px")
                else:
                    split.label(text="Seq Avg Err: ---")
        else:
            if cam_data.ui_mode == 'LAYOUT':
                split.label(text="Frame Err: ---")
            else:
                split.label(text="Seq Avg Err: ---")
            
        layout.separator()
        col = layout.column(align=True); col.label(text="Solve Target:", icon='CON_TRACKTO')
        
        row_target = col.row(align=True)
        for t_id, t_name in [('CAMERA', "Camera"), ('PARENT', "Parent"), ('OBJECT', "Object")]:
            op = row_target.operator("view3d.pinsolver_set_solve_target", text=t_name, depress=(cam_data.solve_mode == t_id))
            op.target = t_id
        
        if cam_data.solve_mode == 'OBJECT':
            box = layout.box(); row = box.row()
            row.template_list("PINSOLVER_UL_targets", "", cam_data, "target_objects", cam_data, "active_target_index", rows=3)
            cb = row.column(align=True); cb.operator("view3d.pinsolver_add_target", icon='ADD', text="")
            if cam_data.target_objects: cb.operator("view3d.pinsolver_remove_target", icon='REMOVE', text="")
            if not target_obj: layout.label(text="Add/Select an Object to align", icon='INFO')

        layout.separator()
        
        if cam_data.ui_mode == 'MATCHMOVE':
            box_mm = layout.box()
            box_mm.prop(cam_data, "target_clip", text="Tracker Clip")
            if cam_data.target_clip:
                box_mm.prop(cam_data, "tracking_object_idx", text="Track Layer")
            box_mm.operator("view3d.pinsolver_sync_trackers", icon='TRACKING')
            box_mm.operator("view3d.pinsolver_auto_raycast", icon='CON_TRACKTO')
            box_mm.prop(cam_data, "sequence_auto_raycast_new_tracks")
            if cam_data.sequence_auto_raycast_new_tracks:
                box_mm.label(text="Raycasts new active trackers during bake")
            layout.separator()

        if target_data:
            pins, active_idx = get_pins(cam_data, target_data)
            
            if cam_data.ui_mode == 'LAYOUT':
                row = layout.row()
                row.template_list("PINSOLVER_UL_pins", "", target_data, "layout_pins", target_data, "layout_pin_idx", rows=5)
                cp = row.column(align=True)
                cp.operator("view3d.pinsolver_add_pin", icon='ADD', text="")
                if pins: 
                    cp.operator("view3d.pinsolver_remove_pin", icon='REMOVE', text="")
                cp.prop(context.scene.pinsolver_settings, "cursor_new_pins", text="", icon='CURSOR', toggle=True)
                if pins:
                    cp.separator()
                    cp.operator("view3d.pinsolver_clear_pins", icon='TRASH', text="")
                    
            elif cam_data.ui_mode == 'MATCHMOVE':
                row = layout.row()
                row.template_list("PINSOLVER_UL_mm_pins", "", target_data, "mm_pins", target_data, "mm_pin_idx", rows=5)
                cp = row.column(align=True)
                if pins:
                    cp.operator("view3d.pinsolver_clear_pins", icon='TRASH', text="")

            if pins and active_idx < len(pins):
                pin = pins[active_idx]
                box = layout.box()
                
                if not pin.has_valid_3d:
                    box.label(text="Missing 3D Position (Raycast Needed)", icon='ERROR')
                else:
                    err_icon = 'CHECKMARK' if pin.reproj_error <= PinSolverConfig.REPROJ_ERROR_GOOD_THRESHOLD_PX else 'ERROR'
                    
                    if cam_data.ui_mode == 'LAYOUT':
                        err_str = f" | Err: {pin.reproj_error:.2f}px" if pin.reproj_error >= 0 and not cam_data.is_tweak_mode else ""
                        box.label(text=f"{pin.name}{err_str}", icon=err_icon if pin.reproj_error >= 0 else 'LAYER_ACTIVE')
                    else:
                        err_str = f" | Max Err: {pin.reproj_error:.2f}px" if pin.reproj_error >= 0 and not cam_data.is_tweak_mode else ""
                        box.label(text=f"{pin.track_name if pin.is_track_linked else pin.name}{err_str}", icon='TRACKING' if pin.is_track_linked else 'KEY_HLT')

                box.prop(pin, "weight")

                if cam_data.ui_mode == 'LAYOUT':
                    cd = box.column(align=True)
                    r2 = cd.split(factor=0.28, align=True)
                    r2.label(text="2D(●):")
                    r2 = r2.row(align=True)
                    op2d = r2.operator("view3d.pinsolver_pick_2d", text="Pick 2D", icon='EYEDROPPER', depress=(target_data.picking_state=='PICK_2D'))
                    op2d.target_index = active_idx
                    cursor_row = r2.row(align=True)
                    _, cursor_view, _, _ = get_3d_region_context(context)
                    cursor_row.enabled = cursor_view is not None and cursor_view.view_perspective == 'CAMERA'
                    cursor_row.operator("view3d.pinsolver_pin_from_cursor", text="", icon='CURSOR').to_2d = True
                    r3 = cd.split(factor=0.28, align=True)
                    r3.label(text="3D(■):")
                    r3 = r3.row(align=True)
                    op3d = r3.operator("view3d.pinsolver_pick_3d", text="Pick 3D", icon='EYEDROPPER', depress=(target_data.picking_state=='PICK_3D'))
                    op3d.target_index = active_idx
                    r3.operator("view3d.pinsolver_pin_from_cursor", text="", icon='CURSOR').to_2d = False
                else:
                    cd = box.column(align=True)
                    r3 = cd.row(align=True)
                    r3.label(text="3D(■):")
                    op3d = r3.operator("view3d.pinsolver_pick_3d", text="", icon='EYEDROPPER', depress=(target_data.picking_state=='PICK_3D'))
                    op3d.target_index = active_idx
                    r3.operator("view3d.pinsolver_pin_from_cursor", text="", icon='CURSOR').to_2d = False
                    r3.operator("view3d.pinsolver_auto_raycast_single", text="Raycast", icon='CON_TRACKTO')

                r_coords = box.row(align=True)
                r_coords.prop(target_data, "show_pin_details", text="Manual Coordinates", icon='TRIA_DOWN' if target_data.show_pin_details else 'TRIA_RIGHT', emboss=False)
                if target_data.show_pin_details:
                    inn = box.column(align=True)
                    if cam_data.ui_mode == 'LAYOUT':
                        inn.prop(pin, "pos_2d", text="2D")
                    inn.prop(pin, "pos_3d", text="3D")

            layout.separator()
            if target_data.last_error and not cam_data.is_tweak_mode:
                layout.label(text=target_data.last_error, icon='ERROR')
                
            ca = layout.column(align=True); ca.scale_y = 1.3
            
            if cam_data.ui_mode == 'LAYOUT':
                if cam_data.is_edit_mode:
                    ca.operator("view3d.pinsolver_edit_pins", icon='CHECKMARK', text="Finish Editing (ESC/Shortcut)", depress=True)
                else:
                    ca.operator("view3d.pinsolver_edit_pins", icon='EDITMODE_HLT', text="Interactive Pin Editor")
                    
                ca.separator()
                
                valid_pin_count = sum(1 for p in pins if p.use_initial and p.has_valid_3d)
                r_solve = ca.row()
                r_solve.enabled = (valid_pin_count > 0)
                r_solve.operator("view3d.pinsolver_solve", icon='PLAY', text="Solve Alignment")
                
                if cam_data.is_tweak_mode: 
                    ca.operator("view3d.pinsolver_tweak", icon='PAUSE', text="Stop Tweak Mode (ESC/Shortcut)", depress=True)
                else: 
                    ca_twk = ca.row()
                    ca_twk.operator("view3d.pinsolver_tweak", icon='VIEW_PAN', text="Interactive Tweak (Solve)")
                    
                row_planar = layout.row()
                row_planar.prop(cam_data, "use_planar_solve", text="Planar Mode (Flat Surface)")
                if cam_data.use_planar_solve:
                    box_warn = layout.box()
                    box_warn.label(text="⚠️ All 3D pins must be on a perfectly flat plane.", icon='INFO')
                    if valid_pin_count < 4:
                        box_warn.label(text="Planar Mode requires 4+ active pins!", icon='ERROR')
                    
            elif cam_data.ui_mode == 'MATCHMOVE':
                r_actions = ca.row(align=True)
                if cam_data.is_edit_mode:
                    r_actions.operator("view3d.pinsolver_edit_pins", icon='CHECKMARK', text="Finish Edit", depress=True)
                else:
                    r_actions.operator("view3d.pinsolver_edit_pins", icon='EDITMODE_HLT', text="3D Pin Editor")
                r_actions.operator("view3d.pinsolver_send_to_layout", icon='FORWARD', text="Send to Layout")
                
                layout.separator()
                layout.label(text="Sequence Solver", icon='CAMERA_DATA')
                
                col_bake = layout.column(align=True)
                
                col_bake.row(align=True).prop(cam_data, "bake_target", expand=True)
                custom_row = col_bake.row(align=True)
                custom_row.prop(cam_data, "use_custom_range")
                if cam_data.use_custom_range:
                    custom_row.prop(cam_data, "custom_range_use_preview", text="", icon='PREVIEW_RANGE', toggle=True)
                    range_row = col_bake.row(align=True)
                    range_row.operator("view3d.pinsolver_set_sequence_bound", text="", icon='TRIA_LEFT_BAR').bound = 'START'
                    range_row.prop(cam_data, "bake_start", text="In")
                    range_row.prop(cam_data, "bake_end", text="Out")
                    range_row.operator("view3d.pinsolver_set_sequence_bound", text="", icon='TRIA_RIGHT_BAR').bound = 'END'
                if cam_data.bake_target == 'SCENE':
                    start, end = get_sequence_frame_range(context, cam_data)
                    col_bake.label(text=f"Range: Frame {start} to {end}")
                else:
                    col_bake.label(text="Range: Timeline Markers")
                    
                ref_row = col_bake.row(align=True)
                if cam_data.use_reference_frame_lock:
                    ref_row.prop(cam_data, "reference_frame")
                else:
                    ref_row.label(text=f"Reference Frame: {get_sequence_reference_frame(context, cam_data)}")
                ref_row.prop(cam_data, "use_reference_frame_lock", text="",
                    icon='LOCKED' if cam_data.use_reference_frame_lock else 'UNLOCKED', emboss=False)
                ref_row.operator("view3d.pinsolver_set_reference_frame", text="", icon='TIME')
                
                opt_row = col_bake.row(align=True)
                opt_row.prop(cam_data, "show_sequence_options", text="Options", icon='TRIA_DOWN' if cam_data.show_sequence_options else 'TRIA_RIGHT', emboss=False)
                if cam_data.show_sequence_options:
                    opt_box = col_bake.column(align=True)
                    opt_box.prop(cam_data, "sequence_motion_source", text="Location")
                    if cam_data.sequence_motion_source == 'MARKER_REFS' and cam_data.bake_target != 'SCENE':
                        opt_box.label(text="Timeline Markers source requires Scene Range", icon='ERROR')
                    if cam_data.sequence_motion_source in {'PNP', 'GUIDED', 'MARKER_REFS'}:
                        if cam_data.sequence_motion_source == 'GUIDED':
                            opt_box.label(text="Existing curve guides solve and final location")
                            opt_box.prop(cam_data, "sequence_guided_location_strength", slider=True)
                        elif cam_data.sequence_motion_source == 'MARKER_REFS':
                            opt_box.label(text="Marker frames stay fixed; neighbors are blended")
                        else:
                            opt_box.label(text="Solves location from active pins")
                        opt_box.separator()
                        opt_box.label(text="Location Filter")
                        filter_row = opt_box.row(align=True)
                        filter_row.prop(cam_data, "sequence_stabilize_mode", expand=True)
                        if cam_data.sequence_stabilize_mode != 'OFF':
                            opt_box.prop(cam_data, "sequence_location_filter_strength", slider=True)
                        if cam_data.sequence_motion_source == 'MARKER_REFS':
                            opt_box.label(text="Filter also eases into fixed marker frames")
                    else:
                        opt_box.label(text="Keeps existing location; solves rotation from pins")
                    opt_box.label(text="Roll Smoothing")
                    opt_box.row(align=True).prop(cam_data, "sequence_roll_smoothing", expand=True)
                    if cam_data.sequence_roll_smoothing != 'OFF':
                        opt_box.prop(cam_data, "sequence_roll_smoothing_strength", slider=True)
                 
                col_bake.separator()
                 
                valid_pin_count = sum(1 for p in pins if p.use_initial and p.has_valid_3d)
                min_sequence_pins = 2 if cam_data.sequence_motion_source == 'EXISTING' else 4
                marker_refs_invalid = cam_data.sequence_motion_source == 'MARKER_REFS' and cam_data.bake_target != 'SCENE'

                r_single = col_bake.row()
                r_single.enabled = (valid_pin_count > 0)
                r_single.operator("view3d.pinsolver_solve", icon='PLAY', text="Single Solve (Current Frame)")
                 
                r_bake = col_bake.row()
                r_bake.scale_y = 2.0
                r_bake.enabled = (valid_pin_count >= min_sequence_pins and not marker_refs_invalid)
                if marker_refs_invalid:
                    r_bake.operator("view3d.pinsolver_bake_animation", icon='ERROR', text="Timeline Markers Requires Scene Range")
                elif valid_pin_count < min_sequence_pins:
                    if cam_data.sequence_motion_source == 'EXISTING':
                        r_bake.operator("view3d.pinsolver_bake_animation", icon='ERROR', text="Need 2+ Valid Pins for Existing Location")
                    else:
                        r_bake.operator("view3d.pinsolver_bake_animation", icon='ERROR', text="Need 4+ Valid Pins for Sequence")
                else:
                    r_bake.operator("view3d.pinsolver_bake_animation", icon='REC')

                row_planar = layout.row()
                row_planar.prop(cam_data, "use_planar_solve", text="Planar Mode (Flat Surface)")
                if cam_data.use_planar_solve:
                    box_warn = layout.box()
                    box_warn.label(text="⚠️ All 3D pins must be on a perfectly flat plane.", icon='INFO')
                    if valid_pin_count < 4:
                        box_warn.label(text="Planar Mode requires 4+ active pins!", icon='ERROR')

        layout.separator()
        
        layout.row(align=True).prop(cam_data, "show_calibration", text="Lens Calibration", icon='TRIA_DOWN' if cam_data.show_calibration else 'TRIA_RIGHT', emboss=False)
        
        if target_data:
            pins, _ = get_pins(cam_data, target_data)
            if cam_data.is_tweak_mode:
                ap = sum(1 for p in pins if getattr(p, 'use_tweak') and p.has_valid_3d)
            else:
                ap = sum(1 for p in pins if getattr(p, 'use_initial') and p.has_valid_3d)
        else:
            ap = 0
            
        cc = ap >= PinSolverConfig.MIN_PINS_FOR_CALIBRATION

        has_pinned = False
        if cam_data.calib_focal_length or cam_data.pin_disp_focal: has_pinned = True
        if cam_data.calib_optical_center or cam_data.pin_disp_center: has_pinned = True
        if cam_data.calib_k1 or cam_data.calib_k2 or cam_data.calib_k3 or cam_data.pin_disp_dist: has_pinned = True

        if cam_data.show_calibration:
            inn = layout.column()
            
            if cam_data.ui_mode == 'MATCHMOVE':
                inn.label(text="Animation Settings:")
                r_anim = inn.row()
                r_anim.prop(cam_data, "calib_animation_mode", expand=True)
                
                if cam_data.calib_animation_mode == 'STATIC':
                    inn.prop(cam_data, "calib_static_method", text="")
                else:
                    r_z = inn.row(align=True)
                    btn_text = "Zooming (Dynamic)" if cam_data.use_dynamic_zoom else "Static Lens"
                    btn_icon = 'VIEWZOOM' if cam_data.use_dynamic_zoom else 'PAUSE'
                    r_z.prop(cam_data, "use_dynamic_zoom", text=btn_text, toggle=True, icon=btn_icon)
                    r_z.prop_decorator(cam_data, "use_dynamic_zoom")
                inn.separator()
            elif cam_data.ui_mode == 'LAYOUT':
                inn.prop(cam_data, "target_clip", text="Clip")
                inn.separator()
            
            if camera.data:
                inn.prop(camera.data, "sensor_width", text="Sensor Size (mm)")
                inn.separator()
                
                is_zoom_mode = (cam_data.ui_mode == 'MATCHMOVE' and cam_data.calib_animation_mode == 'ZOOM')
                
                r_fleft = inn.row(align=True)
                sp_f = r_fleft.split(factor=0.9, align=True)
                sp_f.label(text="Focal Length:" if cc else f"Focal Length: (Locked {PinSolverConfig.MIN_PINS_FOR_CALIBRATION}+ Pins)", icon='NONE' if cc else 'LOCKED')
                sp_f.prop(cam_data, "pin_disp_focal", text="", icon='PINNED' if cam_data.pin_disp_focal else 'UNPINNED', emboss=False)
                
                r = inn.row(align=True); sp = r.split(factor=0.15, align=True)
                c = sp.column(align=True); c.enabled = cc; c.prop(cam_data, "calib_focal_length", text="")
                sp.prop(camera.data, "lens", text="mm")
                inn.separator()
                
                r_fleft = inn.row(align=True)
                sp_f = r_fleft.split(factor=0.9, align=True)
                sp_f.label(text="Optical Center (Shift):" if cc else "Optical Center: (Locked)", icon='NONE' if cc else 'LOCKED')
                sp_f.prop(cam_data, "pin_disp_center", text="", icon='PINNED' if cam_data.pin_disp_center else 'UNPINNED', emboss=False)
                
                r = inn.row(align=True); sp = r.split(factor=0.15, align=True)
                cbc = sp.column(align=True); cbc.enabled = cc; cbc.prop(cam_data, "calib_optical_center", text="")
                sr = sp.row(align=True); sr.prop(camera.data, "shift_x", text="X"); sr.prop(camera.data, "shift_y", text="Y")
                inn.separator()

                r_fleft = inn.row(align=True)
                sp_f = r_fleft.split(factor=0.9, align=True)
                sp_f.label(text="Distortion Model: Polynomial" if cc else "Distortion: (Locked)", icon='NONE' if cc else 'LOCKED')
                sp_f.prop(cam_data, "pin_disp_dist", text="", icon='PINNED' if cam_data.pin_disp_dist else 'UNPINNED', emboss=False)
                
                dc = inn.column(align=True)
                has_clip = bool(cam_data.target_clip)
                
                dc.enabled = has_clip and cc and not is_zoom_mode
                
                if not has_clip:
                    r = dc.row(align=True); sp = r.split(factor=0.15, align=True); c = sp.column(align=True); c.prop(cam_data, "calib_k1", text=""); sp.prop(cam_data, "dummy_k", text="K1")
                    r = dc.row(align=True); sp = r.split(factor=0.15, align=True); c = sp.column(align=True); c.prop(cam_data, "calib_k2", text=""); sp.prop(cam_data, "dummy_k", text="K2")
                    r = dc.row(align=True); sp = r.split(factor=0.15, align=True); c = sp.column(align=True); c.prop(cam_data, "calib_k3", text=""); sp.prop(cam_data, "dummy_k", text="K3")
                else:
                    tc = cam_data.target_clip.tracking.camera
                    r = dc.row(align=True); sp = r.split(factor=0.15, align=True); c = sp.column(align=True); c.prop(cam_data, "calib_k1", text=""); sp.prop(tc, "k1", text="K1")
                    r = dc.row(align=True); sp = r.split(factor=0.15, align=True); c = sp.column(align=True); c.prop(cam_data, "calib_k2", text=""); sp.prop(tc, "k2", text="K2")
                    r = dc.row(align=True); sp = r.split(factor=0.15, align=True); c = sp.column(align=True); c.prop(cam_data, "calib_k3", text=""); sp.prop(tc, "k3", text="K3")
                
                if is_zoom_mode:
                    inn.label(text="* Blender does not support animated distortion.", icon='INFO')
                    
                inn.separator()
                inn.operator("view3d.pinsolver_sync_clip", text="Sync Lens to Clip", icon='FILE_REFRESH')

        elif has_pinned and camera.data:
            inn = layout.column()
            
            is_zoom_mode = (cam_data.ui_mode == 'MATCHMOVE' and cam_data.calib_animation_mode == 'ZOOM')
            
            if cam_data.calib_focal_length or cam_data.pin_disp_focal:
                r = inn.row(align=True)
                sp = r.split(factor=0.15, align=True)
                c = sp.column(align=True); c.enabled = cc; c.prop(cam_data, "calib_focal_length", text="")
                sp.prop(camera.data, "lens", text="Focal Length (mm)")
                
            if cam_data.calib_optical_center or cam_data.pin_disp_center:
                r = inn.row(align=True)
                sp = r.split(factor=0.15, align=True)
                cbc = sp.column(align=True); cbc.enabled = cc; cbc.prop(cam_data, "calib_optical_center", text="")
                sr = sp.row(align=True); sr.prop(camera.data, "shift_x", text="Shift X"); sr.prop(camera.data, "shift_y", text="Shift Y")
                
            if cam_data.calib_k1 or cam_data.calib_k2 or cam_data.calib_k3 or cam_data.pin_disp_dist:
                dc = inn.column(align=True)
                has_clip = bool(cam_data.target_clip)
                tc = cam_data.target_clip.tracking.camera if has_clip else None
                
                dc.enabled = has_clip and cc and not is_zoom_mode
                
                if cam_data.calib_k1 or cam_data.pin_disp_dist:
                    r = dc.row(align=True)
                    sp = r.split(factor=0.15, align=True)
                    c = sp.column(align=True); c.enabled = has_clip and cc and not is_zoom_mode; c.prop(cam_data, "calib_k1", text="")
                    if has_clip: sp.prop(tc, "k1", text="Distortion K1")
                    else: sp.prop(cam_data, "dummy_k", text="Distortion K1")
                if cam_data.calib_k2 or cam_data.pin_disp_dist:
                    r = dc.row(align=True)
                    sp = r.split(factor=0.15, align=True)
                    c = sp.column(align=True); c.enabled = has_clip and cc and not is_zoom_mode; c.prop(cam_data, "calib_k2", text="")
                    if has_clip: sp.prop(tc, "k2", text="Distortion K2")
                    else: sp.prop(cam_data, "dummy_k", text="Distortion K2")
                if cam_data.calib_k3 or cam_data.pin_disp_dist:
                    r = dc.row(align=True)
                    sp = r.split(factor=0.15, align=True)
                    c = sp.column(align=True); c.enabled = has_clip and cc and not is_zoom_mode; c.prop(cam_data, "calib_k3", text="")
                    if has_clip: sp.prop(tc, "k3", text="Distortion K3")
                    else: sp.prop(cam_data, "dummy_k", text="Distortion K3")

        draw_pinsolver_settings(context, layout, cam_data)

class PINSOLVER_PT_icp_panel(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'PinSolver'
    bl_label = "Pin Align"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        icp_data = context.scene.pinsolver_icp
        controls_enabled = not icp_data.is_icp_running
        
        object_row = layout.row(align=True)
        object_row.enabled = controls_enabled
        object_column = object_row.column(align=True)
        object_column.prop(icp_data, "source_object", text="Source")
        object_column.prop(icp_data, "target_object", text="Target")
        object_actions = object_row.column(align=True)
        object_actions.operator("view3d.pinsolver_icp_set_objects_from_selection", text="", icon='RESTRICT_SELECT_OFF')
        object_actions.operator("view3d.pinsolver_icp_swap_objects", text="", icon='ARROW_LEFTRIGHT')
        
        layout.separator()
        pins_box = layout.column(align=True)
        pins_box.enabled = controls_enabled
        row = pins_box.row(align=True)
        row.label(text="Alignment Pins")
        row.prop(icp_data, "show_preview_overlay", text="", toggle=True, icon='RESTRICT_VIEW_OFF' if icp_data.show_preview_overlay else 'RESTRICT_VIEW_ON')
        row = pins_box.row()
        row.template_list("PINSOLVER_UL_icp_pins", "", icp_data, "alignment_pins", icp_data, "alignment_pin_idx", rows=3)
        buttons = row.column(align=True)
        buttons.operator_context = 'INVOKE_DEFAULT'
        buttons.operator("view3d.pinsolver_icp_continuous_pins", icon='REC', text="", depress=icp_data.alignment_continuous)
        edits = buttons.column(align=True)
        edits.enabled = not icp_data.alignment_continuous
        edits.operator("view3d.pinsolver_icp_add_pin", icon='ADD', text="")
        edits.operator("view3d.pinsolver_icp_remove_pin", icon='REMOVE', text="")
        edits.operator("view3d.pinsolver_icp_clear_pins", icon='TRASH', text="")
        if icp_data.alignment_pick_role != 'NONE':
            pins_box.label(text="Picking Source / Target", icon='EYEDROPPER')
        if icp_data.alignment_pins and 0 <= icp_data.alignment_pin_idx < len(icp_data.alignment_pins):
            pin = icp_data.alignment_pins[icp_data.alignment_pin_idx]
            pin_col = pins_box.column(align=True)
            coord_row = pin_col.row(align=True)
            coord_row.prop(icp_data, "show_icp_pin_coordinates", text="Pin Coordinates", icon='TRIA_DOWN' if icp_data.show_icp_pin_coordinates else 'TRIA_RIGHT', emboss=False)
            if icp_data.show_icp_pin_coordinates:
                pin_col.prop(pin, "source_pos_3d")
                pin_col.prop(pin, "target_pos_3d")
        valid_pairs = len(get_icp_alignment_pin_points(icp_data)[0])
        if valid_pairs > 0:
            pins_box.label(text=f"Initial Alignment Pins: {valid_pairs} / 3+", icon='INFO' if valid_pairs >= 3 else 'ERROR')
        
        layout.separator()
        quality = layout.column(align=True)
        quality.enabled = controls_enabled
        quality.prop(icp_data, "icp_quality_preset")
        scale_row = quality.row(align=True)
        scale_row.prop(icp_data, "use_icp_scale_correction")
        scale_row.prop(icp_data, "use_icp_scale_refinement")
        mask_row = quality.row(align=True)
        split = mask_row.split(factor=0.42, align=True)
        split.label(text="Source Mask")
        split.prop(icp_data, "source_mask_mode", text="")
        if icp_data.source_mask_mode == 'VERTEX_GROUP':
            if icp_data.source_object:
                quality.prop_search(icp_data, "source_vertex_group_name", icp_data.source_object, "vertex_groups", text="Source Group")
            else:
                quality.prop(icp_data, "source_vertex_group_name", text="Source Group")
        elif icp_data.source_mask_mode in {'SELECTED_FACES', 'SELECTED_VERTICES'} and icp_data.use_evaluated_source:
            quality.label(text="Selection mask uses base Source mesh", icon='INFO')
        
        layout.separator()
        actions = layout.column(align=True)
        actions.scale_y = 1.2
        if icp_data.is_icp_running:
            actions.operator("view3d.pinsolver_icp_cancel", text="Cancel ICP", icon='CANCEL')
        else:
            actions.operator("view3d.pinsolver_icp_preview_pin_alignment", text="Preview Pins", icon='EMPTY_AXIS')
            actions.operator("view3d.pinsolver_icp_preview", text="Preview ICP", icon='PLAY')
        row = actions.row(align=True)
        row.enabled = icp_data.has_preview and not icp_data.is_icp_running
        row.operator("view3d.pinsolver_icp_apply", text="Apply", icon='CHECKMARK')
        row.operator("view3d.pinsolver_icp_revert", text="Revert", icon='LOOP_BACK')
        
        layout.separator()
        adv_row = layout.row(align=True)
        adv_row.enabled = controls_enabled
        adv_row.prop(icp_data, "show_icp_advanced", text="Advanced", icon='TRIA_DOWN' if icp_data.show_icp_advanced else 'TRIA_RIGHT', emboss=False)
        if icp_data.show_icp_advanced:
            adv = layout.column(align=True)
            adv.enabled = controls_enabled
            adv.label(text="Geometry")
            draw_point_pick_options(adv, context.scene.pinsolver_settings)
            row = adv.row(align=True)
            row.prop(icp_data, "use_evaluated_source", text="Source Eval")
            row.prop(icp_data, "use_evaluated_target", text="Target Eval")
            row = adv.row(align=True)
            row.prop(icp_data, "target_selected_faces_only", text="Target Selected")
            if icp_data.target_selected_faces_only and icp_data.use_evaluated_target:
                adv.label(text="Target selection uses base mesh", icon='INFO')
            sample_col = adv.column(align=True)
            sample_col.enabled = icp_data.icp_quality_preset == 'CUSTOM'
            sample_col.prop(icp_data, "source_sample_count")
            sample_col.prop(icp_data, "target_sample_count")
            adv.prop(icp_data, "random_seed")
            adv.separator()
            adv.label(text="ICP Settings")
            solver_col = adv.column(align=True)
            solver_col.enabled = icp_data.icp_quality_preset == 'CUSTOM'
            solver_col.prop(icp_data, "icp_refinement_method")
            surface_row = solver_col.row(align=True)
            surface_row.enabled = icp_data.icp_refinement_method != 'POINT_TO_POINT'
            surface_row.prop(icp_data, "icp_tangent_weight")
            solver_col.prop(icp_data, "iterations")
            solver_col.prop(icp_data, "tolerance")
            solver_col.prop(icp_data, "rejection_scale")
            solver_col.prop(icp_data, "trim_fraction")
            solver_col.prop(icp_data, "icp_coverage_balance")
            solver_col.prop(icp_data, "pyramid_levels")
            row = solver_col.row(align=True)
            row.prop(icp_data, "use_max_correspondence_distance", text="")
            sub = row.row(align=True)
            sub.enabled = icp_data.use_max_correspondence_distance and icp_data.icp_quality_preset != 'AUTO'
            sub.prop(icp_data, "max_correspondence_distance", text="Max Distance")
            adv.separator()
            adv.label(text="Display")
            adv.prop(icp_data, "icp_pin_radius")
            adv.prop(icp_data, "icp_active_pin_radius")
            adv.prop(icp_data, "icp_line_width")
            adv.prop(icp_data, "icp_line_opacity")
            magnifier.draw_options(adv, context.scene.pinsolver_settings)
        
        if icp_data.result_status != 'NONE':
            layout.separator()
            box = layout.box()
            icon = 'ERROR' if icp_data.result_status in {'ERROR', 'WARNING'} else 'TIME' if icp_data.result_status == 'RUNNING' else 'INFO'
            box.label(text=f"Status: {icp_data.result_status}", icon=icon)
            if icp_data.result_message:
                box.label(text=icp_data.result_message)
            if icp_data.result_residual >= 0.0:
                box.label(text=f"Residual: {icp_data.result_residual:.6f}")
                box.label(text=f"Delta: {icp_data.result_translation:.5f} m / {icp_data.result_rotation_degrees:.3f} deg")
                box.label(text=f"Points: {icp_data.result_source_points} / {icp_data.result_target_points}")
            if icp_data.result_confidence >= 0.0:
                box.label(text=f"Confidence: {icp_data.result_confidence:.0%} | Overlap: {icp_data.result_overlap_ratio:.0%}")
                box.label(text=f"P95: {icp_data.result_p95_residual:.6f} | Coverage: {icp_data.result_coverage_ratio:.0%}")
            if icp_data.result_elapsed_seconds >= 0.0:
                box.label(text=f"Time: {icp_data.result_elapsed_seconds:.2f} s")

# ==========================================
# 6. Registration & State Management
# ==========================================
class PinSolverAddon:
    @classmethod
    def register(cls):
        for c in classes: bpy.utils.register_class(c)
        bpy.app.handlers.depsgraph_update_post.append(depth_pick.invalidate)
        bpy.app.handlers.load_pre.append(depth_pick.invalidate)
        bpy.app.handlers.undo_post.append(depth_pick.invalidate)
        bpy.app.handlers.redo_post.append(depth_pick.invalidate)
        for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_pre,
                bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
            handlers.append(mesh_snap.invalidate)
        for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
            if clear_pick_radius_overlay not in handlers:
                handlers.append(clear_pick_radius_overlay)
        bpy.types.Object.pinsolver_data = bpy.props.PointerProperty(type=PinSolverData)
        bpy.types.Scene.pinsolver_settings = bpy.props.PointerProperty(type=PinSolverSettings)
        bpy.types.Scene.pinsolver_icp = bpy.props.PointerProperty(type=PinSolverICPSettings)
        for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_post,
                bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
            handlers.append(sync_workflow_modes)
        bpy.app.handlers.load_pre.append(stop_tweak)
        for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
            handlers.append(reconcile_tweak_state)
        sync_workflow_modes()
        reconcile_tweak_state()
        reconstruction.register()
        track_selection.register()
        magnifier.register()

    @classmethod
    def unregister(cls):
        stop_tweak()
        for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_post,
                bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
            if sync_workflow_modes in handlers:
                handlers.remove(sync_workflow_modes)
        if stop_tweak in bpy.app.handlers.load_pre:
            bpy.app.handlers.load_pre.remove(stop_tweak)
        for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
            if reconcile_tweak_state in handlers:
                handlers.remove(reconcile_tweak_state)
        magnifier.unregister()
        track_selection.unregister()
        reconstruction.unregister()
        for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_pre,
                bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
            if depth_pick.invalidate in handlers:
                handlers.remove(depth_pick.invalidate)
            if mesh_snap.invalidate in handlers:
                handlers.remove(mesh_snap.invalidate)
        mesh_snap.invalidate()
        depth_pick.release()
        for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
            if clear_pick_radius_overlay in handlers:
                handlers.remove(clear_pick_radius_overlay)
        clear_pick_radius_overlay()
        global _draw_handle, _icp_draw_handle
        if _draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, 'WINDOW')
            _draw_handle = None
        if _icp_draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(_icp_draw_handle, 'WINDOW')
            _icp_draw_handle = None
            
        for c in reversed(classes): bpy.utils.unregister_class(c)
        del bpy.types.Object.pinsolver_data
        del bpy.types.Scene.pinsolver_settings
        del bpy.types.Scene.pinsolver_icp

classes = (
    PinSolverSettings, PinSolverPin, PinSolverTargetItem, PinSolverData, PinSolverICPPin, PinSolverICPSettings,
    PINSOLVER_OT_toggle_show_pins, PINSOLVER_OT_set_solve_target, PINSOLVER_OT_toggle_pin_mode,
    PINSOLVER_UL_targets, PINSOLVER_UL_icp_pins, PINSOLVER_UL_pins, PINSOLVER_UL_mm_pins, PINSOLVER_OT_add_target, PINSOLVER_OT_remove_target,
    PINSOLVER_OT_pick_2d, PINSOLVER_OT_pick_3d, PINSOLVER_OT_pin_from_cursor, PINSOLVER_OT_auto_raycast_single, PINSOLVER_OT_sync_clip, PINSOLVER_OT_clear_pins,
    PINSOLVER_OT_add_pin, PINSOLVER_OT_remove_pin, PINSOLVER_OT_solve, 
    PINSOLVER_OT_edit_pins, PINSOLVER_OT_tweak, PINSOLVER_PT_panel,
    PINSOLVER_OT_send_to_layout, PINSOLVER_OT_sync_trackers, PINSOLVER_OT_auto_raycast, PINSOLVER_OT_set_reference_frame, PINSOLVER_OT_set_sequence_bound,
    PINSOLVER_OT_bake_animation,
    PINSOLVER_OT_icp_add_pin, PINSOLVER_OT_icp_continuous_pins, PINSOLVER_OT_icp_remove_pin, PINSOLVER_OT_icp_clear_pins, PINSOLVER_OT_icp_pick_pin_point,
    PINSOLVER_OT_icp_preview_pin_alignment,
    PINSOLVER_OT_icp_preview, PINSOLVER_OT_icp_cancel, PINSOLVER_OT_icp_apply, PINSOLVER_OT_icp_revert, PINSOLVER_OT_icp_swap_objects, PINSOLVER_OT_icp_set_objects_from_selection,
    PINSOLVER_PT_icp_panel
)

def register(): PinSolverAddon.register()
def unregister(): PinSolverAddon.unregister()
