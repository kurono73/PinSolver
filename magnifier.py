"""Transient, screen-space Pin magnifier; never changes a view or solve input."""
import math

import bpy
import gpu
from gpu_extras.batch import batch_for_shader

_handle = None
_manager = None
_state = None
_held = None
_shader = None
_pin_shader = None
_last_frame = None
_last_error = None
_hold_modes = {'EDIT', 'TWEAK', 'RECON_EDIT'}


def clear(mode=None):
    global _handle, _manager, _state, _held, _last_frame
    current = _state or _held
    if mode is not None and current is not None and current['mode'] != mode:
        return
    area = current['area'] if current else None
    _state = _held = _last_frame = None
    if _handle is not None:
        for handle in _handle:
            try:
                _manager.draw_cursor_remove(handle)
            except (ReferenceError, RuntimeError):
                pass
        _handle = _manager = None
    if area is not None:
        try:
            area.tag_redraw()
        except ReferenceError:
            pass


@bpy.app.handlers.persistent
def reset(*args):
    clear()


def settings_changed(self, context):
    global _last_error
    _last_error = None
    if not self.use_pin_magnifier:
        clear()
    if context and context.window_manager:
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


def draw_options(layout, settings):
    layout.prop(settings, 'use_pin_magnifier')
    if settings.use_pin_magnifier:
        row = layout.row(align=True)
        row.prop(settings, 'pin_magnifier_zoom', text='Zoom')
        row.prop(settings, 'pin_magnifier_size', text='Size')


def content_bounds(area, region):
    left, bottom, right, top = 0., 0., float(region.width), float(region.height)
    space = area.spaces.active
    for other in area.regions:
        visible = ((other.type == 'UI' and space.show_region_ui) or
                   (other.type == 'TOOLS' and space.show_region_toolbar))
        if not visible or other.width <= 1:
            continue
        if other.x-region.x < region.width/2:
            left = max(left, other.x+other.width-region.x)
        else:
            right = min(right, other.x-region.x)
    return left, bottom, right, top


def lens_bounds(mouse, bounds, size):
    left, bottom, right, top = bounds
    size = min(float(size), right-left-16., top-bottom-16.)
    if size < 64:
        return None
    x, y = mouse[0]+28., mouse[1]+28.
    if x+size > right-8:
        x = mouse[0]-28.-size
    if y+size > top-8:
        y = mouse[1]-28.-size
    x = max(left+8., min(right-size-8., x))
    y = max(bottom+8., min(top-size-8., y))
    if math.hypot(x+size/2-mouse[0], y+size/2-mouse[1]) < size/2+8:
        return None
    return x, y, size


def update(context, event, mode, allowed_area=None, *, dragging=None, mouse=None):
    global _handle, _manager, _state, _held, _last_frame
    settings = getattr(context.scene, 'pinsolver_settings', None)
    if not settings or not settings.use_pin_magnifier:
        return
    if (event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE'} or
            (event.type == 'Z' and getattr(event, 'ctrl', False)) or
            (mode in _hold_modes and event.type in {'LEFTMOUSE', 'MOUSE_LMB_2X'} and event.value == 'RELEASE')):
        clear(mode)
        return
    if dragging is False:
        clear(mode)
        return
    if (event.type == 'INBETWEEN_MOUSEMOVE' and _state is not None and
            _state['mode'] == mode and _state.get('pin_focus')):
        return
    if event.type not in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'LEFTMOUSE', 'MOUSE_LMB_2X'}:
        return
    pressed = event.type in {'LEFTMOUSE', 'MOUSE_LMB_2X'} and event.value == 'PRESS'
    if mode in _hold_modes and not pressed and (_held is None or _held['mode'] != mode or
                        _held['window'] != context.window or _held['scene'] != context.scene):
        clear(mode)
        return
    previous = _state
    _state = None
    mouse_override = mouse is not None
    event_x, event_y = mouse if mouse is not None else (event.mouse_x, event.mouse_y)
    if context.window:
        for area in context.window.screen.areas:
            if area.type != 'VIEW_3D' or (allowed_area is not None and area != allowed_area):
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            mouse = (float(event_x-region.x), float(event_y-region.y))
            bounds = content_bounds(area, region)
            if not (bounds[0] <= mouse[0] < bounds[2] and bounds[1] <= mouse[1] < bounds[3]):
                continue
            if any(r.type in {'HEADER', 'TOOL_HEADER', 'UI', 'TOOLS'} and r.width > 1 and
                   r.x <= event_x < r.x+r.width and r.y <= event_y < r.y+r.height
                   for r in area.regions):
                continue
            if pressed and mode in _hold_modes:
                _held = dict(scene=context.scene, window=context.window, area=area, mode=mode)
            _state = dict(scene=context.scene, camera=context.scene.camera, window=context.window,
                          area=area, region=region, mouse=mouse, mode=mode, pin_focus=mouse_override)
            if _handle is None:
                # This stage includes Movie Clip backgrounds, unlike POST_PIXEL.
                _manager = context.window_manager
                _handle = tuple(_manager.draw_cursor_add(draw, (), 'VIEW_3D', region_type)
                                for region_type in {r.type for r in area.regions})
            area.tag_redraw()
            break
    if previous is not None:
        try:
            previous['area'].tag_redraw()
        except ReferenceError:
            pass
    if _state is None:
        _last_frame = None


def active(state):
    scene, mode = state['scene'], state['mode']
    if mode in _hold_modes and (_held is None or _held['mode'] != mode or
                               _held['window'] != state['window'] or _held['scene'] != scene):
        return False
    if mode == 'ICP':
        return scene.pinsolver_icp.alignment_pick_role != 'NONE'
    if mode in {'RECON_EDIT', 'RECON_PICK', 'RECON_GROUND','RECON_SCALE'}:
        from . import reconstruction
        editor = (reconstruction._editor if mode in {'RECON_EDIT','RECON_PICK'} else
                  reconstruction._scale_picker if mode == 'RECON_SCALE' else reconstruction._ground_picker)
        return editor is not None and editor.scene == scene and (mode != 'RECON_EDIT' or editor.dragging)
    camera = scene.camera
    if camera is None or camera != state['camera']:
        return False
    settings = camera.pinsolver_data
    if settings.ui_mode == 'RECONSTRUCTION':
        return False
    if mode == 'EDIT':
        return settings.is_edit_mode
    if mode == 'TWEAK':
        return settings.is_tweak_mode
    if mode in {'PICK_2D', 'PICK_3D'}:
        from . import get_active_target_data
        _, target, _ = get_active_target_data(bpy.context)
        return target is not None and target.picking_state == mode
    return False


def shader():
    global _shader
    if _shader is None:
        interface = gpu.types.GPUStageInterfaceInfo('pinsolver_magnifier_interface')
        interface.smooth('VEC2', 'uv')
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC2', 'position')
        info.vertex_in(1, 'VEC2', 'texCoord')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.sampler(0, 'FLOAT_2D', 'screenImage')
        info.push_constant('VEC2', 'viewSize')
        info.push_constant('VEC2', 'mouse')
        info.push_constant('VEC4', 'sampleRect')
        info.push_constant('FLOAT', 'span')
        info.vertex_source('''
            void main() {
                uv = texCoord;
                gl_Position = vec4(position / viewSize * 2.0 - 1.0, 0.0, 1.0);
            }
        ''')
        info.fragment_source('''
            void main() {
                vec2 p = uv * 2.0 - 1.0;
                float radius = length(p);
                if (radius > 1.0) discard;
                vec2 source = (mouse + (uv - 0.5) * span - sampleRect.xy) / sampleRect.zw;
                bool inside = all(greaterThanEqual(source, vec2(0.0))) && all(lessThanEqual(source, vec2(1.0)));
                ivec2 dimensions = textureSize(screenImage, 0);
                ivec2 pixel = ivec2(clamp(source * vec2(dimensions), vec2(0.0), vec2(dimensions - 1)));
                vec3 screenColor = texelFetch(screenImage, pixel, 0).rgb;
                vec3 color = inside ? screenColor : vec3(0.04);
                if (radius > 0.975) color = vec3(0.04);
                else if (radius > 0.95) color = vec3(0.92);
                vec2 a = abs(p);
                float farAxis = max(a.x, a.y);
                float nearAxis = min(a.x, a.y);
                if (farAxis > 0.035 && farAxis < 0.18 && nearAxis < 0.018) color = vec3(0.02);
                if (farAxis > 0.045 && farAxis < 0.17 && nearAxis < 0.006) color = vec3(1.0);
                fragColor = vec4(color, 1.0);
            }
        ''')
        _shader = gpu.shader.create_from_info(info)
    return _shader


def draw(cursor):
    state = _state
    if state is None or bpy.context.window != state['window']:
        return
    # A blocking Pin editor may keep the sidebar as Blender's active region.
    # Only the drawing context changes; input and the active area are untouched.
    try:
        with bpy.context.temp_override(area=state['area'], region=state['region']):
            draw_viewport()
    except (ReferenceError, RuntimeError, ValueError):
        clear()


def defer_pin_overlays(context):
    state = _state
    if state is None:
        return False
    if context.region != state['region'] or context.window != state['window'] or context.scene != state['scene']:
        return False
    return (context.scene.pinsolver_settings.use_pin_magnifier and active(state) and
            lens_bounds(state['mouse'], content_bounds(state['area'], context.region),
                        context.scene.pinsolver_settings.pin_magnifier_size) is not None)


def draw_lens_pins(points, mouse, lens, zoom, origin, window_size):
    """Draw unzoomed markers over the clean magnified image, without enlarged labels."""
    global _pin_shader
    if not points:
        return
    if _pin_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo('pinsolver_lens_pin_interface')
        for kind, name in (('VEC2', 'local'), ('VEC2', 'screen'), ('VEC4', 'color')):
            interface.smooth(kind, name)
        interface.flat('FLOAT', 'kind')
        interface.flat('FLOAT', 'inner')
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC2', 'position')
        info.vertex_in(1, 'VEC2', 'corner')
        info.vertex_in(2, 'VEC4', 'pinColor')
        info.vertex_in(3, 'FLOAT', 'pinKind')
        info.vertex_in(4, 'FLOAT', 'innerRadius')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.push_constant('VEC2', 'viewSize')
        info.push_constant('VEC2', 'lensCenter')
        info.push_constant('FLOAT', 'lensRadius')
        info.vertex_source('''
            void main() {
                local = corner; screen = position; color = pinColor;
                kind = pinKind; inner = innerRadius;
                gl_Position = vec4(position / viewSize * 2.0 - 1.0, 0.0, 1.0);
            }
        ''')
        info.fragment_source('''
            void main() {
                float r = dot(local, local);
                if (distance(screen, lensCenter) > lensRadius) discard;
                if (kind < 0.5 && r > 1.0) discard;
                if (kind > 1.5 && (r > 1.0 || r < inner * inner)) discard;
                fragColor = color;
            }
        ''')
        _pin_shader = gpu.shader.create_from_info(info)
    x, y, size = lens
    center = (origin[0]+x+size/2, origin[1]+y+size/2)
    positions, corners, colors, kinds, inners = [], [], [], [], []
    def quad(vertices, color, kind=1., inner=0.):
        for i in (0,1,2,0,2,3):
            positions.append(vertices[i])
            corners.append(((-1,-1),(1,-1),(1,1),(-1,1))[i])
            colors.append(color)
            kinds.append(kind)
            inners.append(inner)
    for px, py, radius, color, shape in points:
        cx, cy = center[0]+(px-mouse[0])*zoom, center[1]+(py-mouse[1])*zoom
        radius = max(.5, radius)
        if math.hypot(cx-center[0], cy-center[1]) > size/2+radius:
            continue
        if not isinstance(shape, str):
            for a,b in shape:
                dx,dy=b[0]-a[0],b[1]-a[1]
                length=math.hypot(dx,dy)
                if length < 1e-6:
                    continue
                nx,ny=-dy/length*.5,dx/length*.5
                quad(((cx+a[0]+nx,cy+a[1]+ny),(cx+b[0]+nx,cy+b[1]+ny),
                      (cx+b[0]-nx,cy+b[1]-ny),(cx+a[0]-nx,cy+a[1]-ny)),color)
        else:
            quad(((cx-radius,cy-radius),(cx+radius,cy-radius),
                  (cx+radius,cy+radius),(cx-radius,cy+radius)),color,
                 0. if shape=='CIRCLE' else 2. if shape=='RING' else 1., max(0.,1.-1./radius))
    if positions:
        _pin_shader.bind()
        _pin_shader.uniform_float('viewSize', window_size)
        _pin_shader.uniform_float('lensCenter', center)
        _pin_shader.uniform_float('lensRadius', size*.475)
        gpu.state.blend_set('ALPHA')
        batch_for_shader(_pin_shader, 'TRIS', {'position': positions, 'corner': corners,
            'pinColor': colors, 'pinKind': kinds, 'innerRadius': inners}).draw(_pin_shader)


def draw_viewport():
    global _state, _held, _last_frame, _last_error
    context, state = bpy.context, _state
    if state is None:
        return
    from . import depth_pick
    if depth_pick._rendering:
        return
    try:
        if context.scene != state['scene'] or context.window != state['window'] or context.region != state['region']:
            return
        if not context.scene.pinsolver_settings.use_pin_magnifier or not active(state):
            _state = _held = _last_frame = None
            return
        bounds = content_bounds(state['area'], context.region)
        lens = lens_bounds(state['mouse'], bounds, context.scene.pinsolver_settings.pin_magnifier_size)
        if lens is None:
            _last_frame = None
            return
        x, y, size = lens
        zoom = context.scene.pinsolver_settings.pin_magnifier_zoom
        span = size/zoom
        mx, my = state['mouse']
        vx, vy, width, height = gpu.state.viewport_get()
        sx, sy = width/context.window.width, height/context.window.height
        ox, oy = context.region.x, context.region.y
        left = max(0, math.floor((ox+max(bounds[0], mx-span/2))*sx))
        bottom = max(0, math.floor((oy+max(bounds[1], my-span/2))*sy))
        right = min(width, math.ceil((ox+min(bounds[2], mx+span/2))*sx))
        top = min(height, math.ceil((oy+min(bounds[3], my+span/2))*sy))
        if right <= left or top <= bottom:
            return
        pixels = gpu.state.active_framebuffer_get().read_color(vx+left, vy+bottom, right-left, top-bottom, 4, 0, 'FLOAT')
        texture = gpu.types.GPUTexture((right-left, top-bottom), format='RGBA32F', data=pixels)
        lens_points = []
        if defer_pin_overlays(context):
            from . import reconstruction
            from . import draw_callback_overlay, draw_callback_icp_overlay
            # These overlays normally run in POST_VIEW. Restore their projection
            # explicitly when drawing after the composited background capture.
            try:
                gpu.state.viewport_set(vx+round(ox*sx), vy+round(oy*sy),
                                       round(context.region.width*sx), round(context.region.height*sy))
                with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                    gpu.matrix.load_matrix(context.region_data.view_matrix)
                    gpu.matrix.load_projection_matrix(context.region_data.window_matrix)
                    draw_callback_icp_overlay(lens_points=lens_points, restore=True)
                    reconstruction.draw_preview(lens_points=lens_points, restore=True)
            finally:
                gpu.state.viewport_set(vx, vy, width, height)
            with gpu.matrix.push_pop():
                gpu.matrix.translate((ox, oy, 0))
                draw_callback_overlay(lens_points=lens_points, restore=True)
                reconstruction.draw_camera_pins(lens_points=lens_points, restore=True)
        program = shader()
        batch = batch_for_shader(program, 'TRI_FAN', {
            'position': ((ox+x, oy+y), (ox+x+size, oy+y),
                         (ox+x+size, oy+y+size), (ox+x, oy+y+size)),
            'texCoord': ((0, 0), (1, 0), (1, 1), (0, 1))})
        blend, depth, mask = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        scissor = gpu.state.scissor_get()
        try:
            gpu.state.scissor_set(vx+round(ox*sx), vy+round(oy*sy),
                                 round(context.region.width*sx), round(context.region.height*sy))
            gpu.state.blend_set('NONE')
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            program.bind()
            program.uniform_sampler('screenImage', texture)
            program.uniform_float('viewSize', (context.window.width, context.window.height))
            program.uniform_float('mouse', (mx, my))
            program.uniform_float('sampleRect', (left/sx-ox, bottom/sy-oy, (right-left)/sx, (top-bottom)/sy))
            program.uniform_float('span', span)
            batch.draw(program)
            draw_lens_pins(lens_points, (mx, my), lens, zoom, (ox, oy),
                           (context.window.width, context.window.height))
        finally:
            gpu.state.scissor_set(*scissor)
            gpu.state.blend_set(blend)
            gpu.state.depth_test_set(depth)
            gpu.state.depth_mask_set(mask)
        _last_frame = dict(lens=lens, mouse=(mx, my), span=span, region=context.region.as_pointer(),
                           sample=(left, bottom, right-left, top-bottom))
        _last_error = None
    except (ReferenceError, RuntimeError, ValueError, TypeError, AttributeError) as error:
        if _last_error != str(error):
            print('PinSolver magnifier:', error)
        _last_error = str(error)
        _state = _held = _last_frame = None


def register():
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
        if reset not in handlers:
            handlers.append(reset)


def unregister():
    global _shader, _pin_shader
    clear()
    _shader = None
    _pin_shader = None
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
        if reset in handlers:
            handlers.remove(reset)
