"""Perspective camera conversion in original image pixels (top-left origin)."""


def projection_factors(camera, width, height, pixel_aspect=1.0):
    aspect = max(1e-8, float(pixel_aspect))
    horizontal = camera.sensor_fit == 'HORIZONTAL' or (
        camera.sensor_fit == 'AUTO' and width * aspect >= height)
    view_factor = width if horizontal else height / aspect
    # AUTO uses sensor_width even when the fitted image axis is vertical.
    sensor = camera.sensor_height if camera.sensor_fit == 'VERTICAL' else camera.sensor_width
    focal_factor = view_factor / max(1e-8, sensor)
    return focal_factor, focal_factor * aspect, view_factor, view_factor * aspect


def principal_from_camera(camera, width, height, pixel_aspect=1.0):
    _, _, scale_x, scale_y = projection_factors(camera, width, height, pixel_aspect)
    return width / 2.0 - camera.shift_x * scale_x, height / 2.0 + camera.shift_y * scale_y


def shift_from_principal(camera, cx, cy, width, height, pixel_aspect=1.0):
    _, _, scale_x, scale_y = projection_factors(camera, width, height, pixel_aspect)
    return (width / 2.0 - cx) / scale_x, (cy - height / 2.0) / scale_y
