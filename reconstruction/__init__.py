"""Scene-owned reconstruction workflow, isolated from Layout and Matchmove inputs."""
import colorsys
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
import uuid

import blf
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from gpu_extras.batch import batch_for_shader
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Quaternion, Vector

from ..camera_projection import principal_from_camera, projection_factors
from .. import magnifier
from ..precision_drag import PrecisionDrag

_preview_handle = None
_pins_handle = None
_editor = None
_placement_editor = None
_ground_picker = None
_scale_picker = None
_placement_pending = set()
_format_cameras = {}
_format_pending = {}
_format_draw_depth = 0
_preview_spaces = {}
_preview_pending = {}
_sampling_frames = 0
_syncing_display_optics = False
_syncing_lens_groups = False
_assigning_lens_group = False
_selecting_views = False
_flip = Matrix.Diagonal((1., -1., -1., 1.))


def _redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _dirty(self, context):
    data = getattr(self.id_data, 'pinsolver_reconstruction', None)
    if data:
        data.signature = ''
    restore_preview_display()
    if context:
        _redraw(context)


def _scale_point_changed(self, context):
    self.scale_point_valid = True
    if context:
        _redraw(context)


def view_lens_group(view):
    if view.lens_group:
        return 'group:%d' % view.lens_group
    data = view.id_data.pinsolver_reconstruction
    if view.enabled and data.share_clip_calibration:
        try:
            clip = view_clip(view)
            source = calibration_source_clip(clip)
            if source is None:
                return None
            peers = []
            for other in data.views:
                if other.enabled and not other.lens_group:
                    try:
                        peers.append(calibration_source_clip(view_clip(other)))
                    except (ValueError, ReferenceError):
                        continue
            return 'clip:'+source.name_full if source and peers.count(source) > 1 else None
        except (ValueError, ReferenceError):
            return None
    return None


def calibration_source_clip(clip):
    if clip:
        source = clip.get('pinsolver_calibration_source')
        return source if isinstance(source, bpy.types.MovieClip) else clip
    return None


def sync_lens_group(data, group, context, source=None, field=None):
    global _syncing_lens_groups
    if _syncing_lens_groups or group is None:
        return
    _syncing_lens_groups = True
    try:
        members = [v for v in data.views if v.enabled and view_lens_group(v) == group]
        for kind in ('focal', 'center', 'distortion'):
            attribute = 'estimate_'+kind
            if field is None or field == attribute:
                value = getattr(source, attribute) if source is not None else any(getattr(v, attribute) for v in members)
                if kind == 'distortion' and value:
                    unavailable = [v.name for v in members if not can_estimate_distortion(v)]
                    if unavailable:
                        value = False
                        data.message = 'D disabled: Polynomial Movie Clip backgrounds required for '+', '.join(unavailable)
                for view in members:
                    setattr(view, attribute, value)
    finally:
        _syncing_lens_groups = False
    _dirty(data, context)


def _estimate_changed(self, context, field):
    global _syncing_lens_groups
    _dirty(self, context)
    if not _syncing_lens_groups:
        data = self.id_data.pinsolver_reconstruction
        selected = [v for v in data.views if v.selected] if self.selected else [self]
        _syncing_lens_groups = True
        try:
            for view in selected:
                setattr(view, field, getattr(self, field))
        finally:
            _syncing_lens_groups = False
        for group in {view_lens_group(v) for v in selected+[self]} - {None}:
            sync_lens_group(data, group, context, self, field)


def _group_changed(self, context):
    global _assigning_lens_group
    _dirty(self, context)
    if _assigning_lens_group:
        return
    _assigning_lens_group = True
    try:
        if self.selected:
            for view in self.id_data.pinsolver_reconstruction.views:
                if view.selected and view != self:
                    view.lens_group = self.lens_group
    finally:
        _assigning_lens_group = False
    sync_lens_group(self.id_data.pinsolver_reconstruction, view_lens_group(self), context)


def _view_enabled_changed(self, context):
    _dirty(self, context)
    if self.enabled:
        data = self.id_data.pinsolver_reconstruction
        source = next((v for v in data.views if v != self and v.enabled and view_lens_group(v) == view_lens_group(self)), self)
        sync_lens_group(data, view_lens_group(self), context, source)


def _clip_grouping_changed(self, context):
    _dirty(self, context)
    for key in {view_lens_group(v) for v in self.views if v.enabled} - {None}:
        sync_lens_group(self, key, context)


def _reference_lock_changed(self, context):
    if self.lock_world_reference and context and self.id_data == context.scene and result_ready(self):
        refresh_reference(self, context, align=True)
        return
    if self.lock_world_reference and self.world_reference and context and self.id_data == context.scene:
        view = next((v for v in self.views if v.camera == self.world_reference), None)
        if view and view.camera.name in context.scene.objects:
            with at_reference_frame(context, view.reference_frame):
                matrix = _unscaled_matrix(view.camera, context)
                self.anchor = tuple(value for row in matrix for value in row)
                self.anchor_camera, self.anchor_frame = view.camera, view.reference_frame
            self.offset_location = self.offset_rotation = (0, 0, 0)
    if context:
        _redraw(context)


def _reference_changed(self, context):
    if self.world_reference and not any(v.enabled and v.camera == self.world_reference for v in self.views):
        self.signature = ''
        return
    if context and self.id_data == context.scene and result_ready(self):
        refresh_reference(self, context, align=reference_locked(self))
    if context:
        _redraw(context)


def _placement_scale_changed(self, context):
    mode = _placement_editor
    if mode and not mode.closed and mode.scene == self.id_data and not mode.updating:
        mode.control.scale = (self.scale/mode.initial_scale,)*3
        mode.update()
    if context:
        _redraw(context)
    _placement_changed(self, context)


def flush_placement_changes():
    pending = tuple(_placement_pending)
    _placement_pending.clear()
    for scene in pending:
        try:
            data = scene.pinsolver_reconstruction
            if scene != bpy.context.scene or _placement_editor is not None or not result_ready(data):
                continue
            if not camera_preview_needed(data):
                continue
            commit_alignment(bpy.context, data)
        except (ReferenceError, ValueError, RuntimeError) as error:
            if scene == bpy.context.scene:
                scene.pinsolver_reconstruction.message = str(error)
        _redraw(bpy.context)
    return None


def _placement_changed(self, context):
    if context:
        _redraw(context)
    if context and self.id_data == context.scene and _placement_editor is None and result_ready(self):
        _placement_pending.add(context.scene)
        if not bpy.app.timers.is_registered(flush_placement_changes):
            bpy.app.timers.register(flush_placement_changes)


def _placement_pivot_changed(self, context):
    mode = _placement_editor
    if mode and not mode.closed and mode.scene == self.id_data and not mode.updating:
        try:
            mode.change_pivot()
        except ValueError as error:
            mode.report({'WARNING'}, str(error))
            mode.updating = True
            self.placement_pivot = mode.pivot_mode
            mode.updating = False
    if context:
        _redraw(context)


def _pin_selection_changed(self, context):
    mode = _placement_editor
    if mode and not mode.closed and mode.scene == self.id_data and not mode.updating and self.placement_pivot == 'PIN':
        try:
            mode.change_pivot()
        except ValueError as error:
            mode.report({'WARNING'}, str(error))
            previous = next((i for i,pin in enumerate(self.pins) if pin.uid == mode.pivot_pin_uid), None)
            if previous is not None:
                mode.updating = True
                self.pin_index = previous
                mode.updating = False
    if context:
        _redraw(context)


def _selection_changed(self, context):
    if _sampling_frames or not context or self.id_data != context.scene:
        return
    view = active_view(self)
    uid = view.uid if view else ''
    if uid == self.last_view_selection:
        return
    self.last_view_selection = uid
    if not _selecting_views:
        for item in self.views:
            item.selected = item == view
        self.view_selection_anchor = self.view_index
    if _editor is not None and _editor.scene == context.scene:
        if getattr(_editor, 'single_pick', False):
            _editor.close(commit=False)
        else:
            _editor.activate_view(context)
            return
    if _placement_editor is not None and _placement_editor.scene == context.scene:
        mode = _placement_editor
        if self.auto_switch_camera and view and view.enabled and view.camera and not mode.switching_camera:
            try:
                mode.switch_camera(view)
            except (ValueError, RuntimeError, ReferenceError) as error:
                mode.report({'WARNING'}, str(error))
        _redraw(context)
        return
    if not self.auto_switch_camera or not view or not view.camera or view.camera.name not in context.scene.objects:
        return
    scene = context.scene
    if scene.camera and scene.camera.pinsolver_data.ui_mode != 'RECONSTRUCTION':
        return
    # Camera cuts may run while changing frames; the explicit selection wins once.
    scene.frame_set(view.reference_frame)
    scene.camera = view.camera
    view.camera.pinsolver_data.ui_mode = 'RECONSTRUCTION'
    _redraw(context)


class ReconstructionObservation(bpy.types.PropertyGroup):
    view_id: StringProperty()
    enabled: BoolProperty(name='Use Placement', default=True, update=_dirty,
        description='Use this Pin placement in this View for Solve; OFF preserves its 2D position')
    uv: FloatVectorProperty(name='2D', size=2, default=(.5, .5), min=0, max=1, update=_dirty)
    accepted: BoolProperty(default=False)


class ReconstructionPin(bpy.types.PropertyGroup):
    uid: StringProperty()
    name: StringProperty(name='Pin Name', default='Pin', description='Name of this shared feature across camera Views')
    enabled: BoolProperty(name='Use Pin', default=True, update=_dirty)
    color: FloatVectorProperty(size=3, subtype='COLOR_GAMMA', default=(.4, .8, .2))
    observations: CollectionProperty(type=ReconstructionObservation)
    reconstructed: BoolProperty(default=False)
    position: FloatVectorProperty(size=3)
    error: FloatProperty(default=-1)


class ReconstructionView(bpy.types.PropertyGroup):
    uid: StringProperty()
    name: StringProperty(name='View Name', default='View', description='Name of this reconstruction camera View')
    enabled: BoolProperty(name='Use View', default=True, update=_view_enabled_changed)
    selected: BoolProperty(name='Selected', default=False, options={'SKIP_SAVE'})
    shared_pin_count: IntProperty(name='Shared Pins', options={'SKIP_SAVE'},
        description='Number of enabled Pins placed in this View and at least one other enabled View',
        get=lambda self: paired_pin_counts(self.id_data.pinsolver_reconstruction).get(self.uid, 0))
    lens_group: IntProperty(name='Lens Group', default=0, min=0, soft_max=10, update=_group_changed,
        description='0: no explicit group. Positive numbers share lens parameters. Apply Camera Settings can link Views using the same Clip at 0. Changes apply to selected Views')
    camera: PointerProperty(name='Camera', type=bpy.types.Object,
                            poll=lambda self, obj: obj.type == 'CAMERA', update=_dirty)
    # Read only when migrating the initial prototype's saved Views.
    image: PointerProperty(type=bpy.types.Image, options={'HIDDEN'})
    calibration: PointerProperty(type=bpy.types.Camera, options={'HIDDEN'})
    pixel_aspect: FloatProperty(name='Pixel Aspect', default=1, min=.1, max=10, update=_dirty)
    reference_frame: IntProperty(name='Reference Frame', default=1, soft_min=1, update=_dirty)
    width: IntProperty(name='Width', default=1920, min=1, update=_dirty)
    height: IntProperty(name='Height', default=1080, min=1, update=_dirty)
    # Keep old saved values / animation paths resolvable, without format-follow behavior.
    match_render_resolution: BoolProperty(default=True, options={'HIDDEN'})
    image_focal_length: FloatProperty(name='Image Focal Length', min=1., max=5000.,
        get=lambda self: source_lens(self), set=lambda self, value: set_source_optic(self, 0, value),
        description='Focal length of the original image or Clip, before Fit/Crop and render-format compensation')
    image_shift_x: FloatProperty(name='Image Shift X', min=-10., max=10.,
        get=lambda self: source_shift(self)[0], set=lambda self, value: set_source_optic(self, 1, value))
    image_shift_y: FloatProperty(name='Image Shift Y', min=-10., max=10.,
        get=lambda self: source_shift(self)[1], set=lambda self, value: set_source_optic(self, 2, value))
    source_camera_optics: FloatVectorProperty(size=3, default=(50.,0.,0.), options={'HIDDEN'})
    displayed_camera_optics: FloatVectorProperty(size=3, default=(50.,0.,0.), options={'HIDDEN'})
    optics_camera_data: PointerProperty(type=bpy.types.Camera, options={'HIDDEN'})
    display_compensated: BoolProperty(default=False, options={'HIDDEN'})
    display_warning: StringProperty(options={'SKIP_SAVE','HIDDEN'})
    solve_target: EnumProperty(name='Align', items=(
        ('CAMERA', 'Camera', 'Align the camera itself; keys and constraints on the target are not modified'),
        ('PARENT', 'Parent', 'Align a static parent using the evaluated camera at this View reference frame')),
        default='CAMERA', update=_dirty)
    sampled_intrinsics: FloatVectorProperty(size=9, options={'HIDDEN'})
    sampled_distortion: FloatVectorProperty(size=5, options={'HIDDEN'})
    initial_calibration: StringProperty(options={'HIDDEN'})
    initial_calibration_state: StringProperty(options={'HIDDEN'})
    initial_calibration_version: IntProperty(default=0, options={'HIDDEN'})
    initial_calibration_camera: PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    initial_calibration_camera_data: PointerProperty(type=bpy.types.Camera, options={'HIDDEN'})
    initial_calibration_clip: PointerProperty(type=bpy.types.MovieClip, options={'HIDDEN'})
    estimated_intrinsics: FloatVectorProperty(size=9, options={'HIDDEN'})
    estimated_distortion: FloatVectorProperty(size=5, options={'HIDDEN'})
    estimated_radial_order: IntProperty(default=0, min=0, max=3, options={'HIDDEN'})
    estimated_lens: FloatProperty(options={'HIDDEN'})
    estimate_focal: BoolProperty(name='Estimate Focal Length', default=False, update=lambda self, ctx: _estimate_changed(self, ctx, 'estimate_focal'),
        description='Estimate this camera focal length; OFF keeps it fixed. Requires 3+ Views and 6+ consistent Pins')
    estimate_center: BoolProperty(name='Estimate Optical Center', default=False, update=lambda self, ctx: _estimate_changed(self, ctx, 'estimate_center'),
        description='Estimate camera shift X/Y; OFF keeps the optical center fixed. Requires 3+ Views and 8+ well-spread consistent Pins')
    estimate_distortion: BoolProperty(name='Estimate Distortion', default=False, update=lambda self, ctx: _estimate_changed(self, ctx, 'estimate_distortion'),
        description='Estimate background Movie Clip distortion from 8+ consistent Pins: k1 at 8-11, k1/k2 at 12-19, k1/k2/k3 at 20+. Requires 3+ Views and a Polynomial Movie Clip background')
    rvec: FloatVectorProperty(size=3)
    center: FloatVectorProperty(size=3)
    error: FloatProperty(default=-1)


class ReconstructionSettings(bpy.types.PropertyGroup):
    uid: StringProperty(options={'HIDDEN'})
    views: CollectionProperty(type=ReconstructionView)
    share_clip_calibration: BoolProperty(name='Apply Camera Settings', default=True, update=_clip_grouping_changed,
        description='Share a common lens for ungrouped Views using the same Clip and apply optical settings to source Clips after Solve. OFF preserves source Clips and uses independent calibration copies')
    view_selection_anchor: IntProperty(default=0, min=0, options={'SKIP_SAVE'})
    view_index: IntProperty(name='Camera View', default=0, min=0, update=_selection_changed,
        description='Select the active reconstruction View; Auto Switch Camera switches its camera and jumps to its Reference Frame')
    auto_switch_camera: BoolProperty(name='Auto Switch Camera', default=True,
        description='Selecting a different View switches the scene camera and jumps once to its Reference Frame')
    last_view_selection: StringProperty(options={'SKIP_SAVE', 'HIDDEN'})
    pins: CollectionProperty(type=ReconstructionPin)
    pin_index: IntProperty(name='Reconstruction Pin', default=0, min=0,
        update=_pin_selection_changed,
        description='Select the shared Pin whose 2D observations and reconstructed 3D position are shown')
    anchor: FloatVectorProperty(size=16, default=tuple(v for row in Matrix.Identity(4) for v in row))
    anchor_camera: PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    anchor_frame: IntProperty(default=1, options={'HIDDEN'})
    world_reference: PointerProperty(name='World Reference', type=bpy.types.Object,
        poll=lambda self, obj: obj.type == 'CAMERA' and any(v.camera == obj and v.enabled for v in self.views), update=_reference_changed,
        description='Optional registered camera whose evaluated reference-frame world pose remains fixed; scale is separate')
    lock_world_reference: BoolProperty(name='Lock World Reference', default=True, update=_reference_lock_changed,
        description='Keep the reference camera fixed; unlock to place the complete reconstruction, including this camera')
    scale: FloatProperty(name='Scale', default=1, min=.0001, soft_max=100, precision=4,
                         update=_placement_scale_changed,
                         description='Relative reconstruction scale; the initial camera baseline is one unit')
    show_scale_reference: BoolProperty(name='Scale Reference', default=False,
        description='Set scale around the World Reference camera from a reconstructed Pin and its matching scene point at the camera Reference Frame')
    scale_reconstructed_pin: StringProperty(name='Reconstructed Pin',
        description='Pin observed by the World Reference camera, matching the scene point; scale is determined from their distances to that camera at its Reference Frame')
    scale_point: FloatVectorProperty(name='Scene Point',size=3,subtype='TRANSLATION',unit='LENGTH',
        update=_scale_point_changed,
        description='World-space position matching the selected Pin as seen by the World Reference camera at its Reference Frame; stored as a fixed coordinate')
    scale_point_valid: BoolProperty(default=False,options={'HIDDEN'})
    # Legacy saved references are retained but no longer used for scale calculation.
    scale_pin_source: EnumProperty(name='Existing Pins', items=(
        ('MATCHMOVE', 'Matchmove', 'Use a Matchmove Pin on the World Reference camera'),
        ('LAYOUT', 'Layout', 'Use a Layout Pin on the World Reference camera')), default='MATCHMOVE',options={'HIDDEN'})
    scale_existing_pin: StringProperty(name='Existing 3D Pin',
        options={'HIDDEN'})
    signature: StringProperty()
    camera_application: StringProperty(options={'HIDDEN'})
    applied_scale: FloatProperty(default=1., min=1e-12, options={'HIDDEN'})
    message: StringProperty()
    rms: FloatProperty(default=-1)
    show_preview: BoolProperty(name='Show Preview', default=True, update=lambda self, ctx: _redraw(ctx))
    show_calibration: BoolProperty(default=False)
    show_coordinates: BoolProperty(default=False)
    show_placement: BoolProperty(default=False)
    show_transform_values: BoolProperty(name='Transform Values', default=False,
        description='Edit the placement Location and Rotation numerically')
    placement_pivot: EnumProperty(name='Pivot', items=(('CURSOR', '3D Cursor', 'Rotate about the 3D Cursor'),
        ('PIN', 'Active Pin', 'Rotate about the active reconstructed Pin'), ('ORIGIN', 'World Origin', 'Rotate about world zero')),
        update=_placement_pivot_changed)
    show_ground: BoolProperty(default=False)
    ground_origin: StringProperty(name='Point 1', description='First reconstructed Pin on the ground plane')
    ground_x: StringProperty(name='Point 2', description='Second reconstructed Pin on the ground plane; does not set the X axis')
    ground_plane: StringProperty(name='Point 3', description='Third reconstructed Pin on the ground plane')
    ground_to_cursor: BoolProperty(name='Height from Cursor', default=False,
        description='Use the 3D Cursor Z as ground height instead of zero; keep the current camera XY position')
    offset_location: FloatVectorProperty(name='Location', size=3, subtype='TRANSLATION', update=_placement_changed)
    offset_rotation: FloatVectorProperty(name='Rotation', size=3, subtype='EULER', update=_placement_changed)
    format_session_active: BoolProperty(default=False, options={'HIDDEN'})
    previous_render_format: FloatVectorProperty(size=4, options={'HIDDEN'})
    last_render_format: FloatVectorProperty(size=4, options={'HIDDEN'})


class ReconstructionCameraFormat(bpy.types.PropertyGroup):
    enabled: BoolProperty(default=False)
    follow_clip_format: BoolProperty(default=False)
    width: IntProperty(default=1920, min=1)
    height: IntProperty(default=1080, min=1)
    pixel_aspect: FloatProperty(default=1, min=.1, max=10)


def camera_background_clip(view):
    clips = {view.id_data.active_clip if c.use_active_clip else c.clip
             for c in view.camera.constraints if c.type == 'CAMERA_SOLVER'}
    clips.discard(None)
    return next(iter(clips)) if len(clips) == 1 else None


def first_background(view):
    if not view.camera or view.camera.type != 'CAMERA':
        raise ValueError('%s needs a scene camera' % view.name)
    backgrounds = [bg for bg in view.camera.data.background_images if bg.show_background_image and
                   (bg.image if bg.source == 'IMAGE' else camera_background_clip(view) if bg.use_camera_clip else bg.clip)]
    return backgrounds[0] if backgrounds else None


def background(view):
    bg = first_background(view)
    if bg is None:
        return None
    if (abs(bg.scale-1) > 1e-6 or abs(bg.rotation) > 1e-6 or bg.offset.length > 1e-6 or bg.use_flip_x or bg.use_flip_y):
        raise ValueError('%s: reset background offset, rotation, scale and flips' % view.name)
    return bg


def background_source(view):
    bg = background(view)
    if bg is None:
        return None
    if bg.source == 'IMAGE':
        return bg.image
    if not bg.use_camera_clip:
        return bg.clip
    return camera_background_clip(view)


def view_image(view):
    try:
        bg = background(view)
        return bg.image if bg and bg.source == 'IMAGE' else None
    except (ValueError, ReferenceError):
        return None


def view_size(view):
    source = view_clip(view) or background_source(view)
    return tuple(source.size) if source and all(source.size) else (view.width, view.height)


def view_pixel_aspect(view):
    clip = view_clip(view)
    return clip.tracking.camera.pixel_aspect if clip else view.pixel_aspect


def view_render_format(view):
    render = view.id_data.render
    return render.resolution_x, render.resolution_y, render.pixel_aspect_x/render.pixel_aspect_y


def image_frame(view, render_format=None):
    """Full image bounds in camera-frame UVs, including Fit margins or Crop overflow."""
    bg = background(view)
    if bg is None or bg.frame_method == 'STRETCH':
        return 0., 0., 1., 1.
    width, height, aspect = render_format or view_render_format(view)
    iw, ih = view_size(view)
    ratio = (iw*view_pixel_aspect(view)/ih)/(width*aspect/height)
    if bg.frame_method == 'FIT':
        w, h = (1., 1./ratio) if ratio >= 1 else (ratio, 1.)
    else:
        w, h = (ratio, 1.) if ratio >= 1 else (1., 1./ratio)
    return (1.-w)/2., (1.-h)/2., w, h


def view_projection_factors(view, calibration):
    width, height = view_size(view)
    clip = view_clip(view)
    if clip and not camera_source_override(view):
        lens = clip.tracking.camera
        factor = lens.focal_length_pixels/max(1e-8,lens.focal_length)
        return factor, factor*lens.pixel_aspect, width, width*lens.pixel_aspect
    return projection_factors(calibration, width, height, view.pixel_aspect)


def view_shift_from_principal(view, calibration, cx, cy):
    width, height = view_size(view)
    _, _, sx, sy = view_projection_factors(view, calibration)
    return (width/2.-cx)/sx, (cy-height/2.)/sy


def source_camera_optics(view, calibration=None):
    calibration = calibration or view_calibration(view)
    values = (calibration.lens, calibration.shift_x, calibration.shift_y)
    if view.optics_camera_data == view.camera.data and not _animated(view.camera.data):
        return source_optics_from_display(view, values)
    return values


def source_optics_from_display(view, values):
    original = tuple(view.source_camera_optics)
    displayed = tuple(view.displayed_camera_optics)
    # Centered Fit/Crop uniformly scales focal length and both camera shifts.
    # Use the last applied scale, even if the render format has since changed.
    scale = displayed[0]/max(1e-8,original[0])
    return tuple(source if np.isclose(current,previous,rtol=1e-7,atol=1e-7) else current/scale
                 for source,current,previous in zip(original,values,displayed))


def camera_source_override(view):
    clip = view_clip(view)
    return bool(clip and calibration_source_clip(clip) == clip and
                not view.id_data.pinsolver_reconstruction.share_clip_calibration)


def source_lens(view, calibration=None):
    clip = view_clip(view)
    return clip.tracking.camera.focal_length if clip and not camera_source_override(view) else source_camera_optics(view, calibration)[0]


def source_shift(view):
    clip = view_clip(view)
    if clip and not camera_source_override(view):
        matrix, _ = distortion_parameters(view)
        return view_shift_from_principal(view, view_calibration(view), matrix[0,2], matrix[1,2])
    return source_camera_optics(view)[1:]


def set_source_optic(view, index, value):
    clip = view_clip(view)
    if clip and not camera_source_override(view):
        lens = clip.tracking.camera
        if index == 0:
            lens.focal_length = value
        else:
            shift = list(source_shift(view))
            shift[index-1] = value
            width, height = view_size(view)
            _, _, sx, sy = view_projection_factors(view, view_calibration(view))
            lens.principal_point_pixels = (width/2.-shift[0]*sx, height/2.-shift[1]*sy)
    else:
        values = list(source_camera_optics(view))
        values[index] = value
        view.camera.data.lens, view.camera.data.shift_x, view.camera.data.shift_y = values
        view.optics_camera_data = None
    _dirty(view, bpy.context)


def display_camera_optics(view, matrix, render_format=None, calibration=None):
    """Convert original-image rays to a camera covering the render frame."""
    calibration = calibration or view_calibration(view)
    width, height, aspect = render_format or view_render_format(view)
    iw, ih = view_size(view)
    x, y, w, h = image_frame(view, (width,height,aspect))
    fx, _, sx, sy = projection_factors(calibration,width,height,aspect)
    if not np.isclose((matrix[1,1]*h*height/ih)/(matrix[0,0]*w*width/iw),aspect,rtol=1e-5,atol=1e-7):
        raise ValueError('Use Fit or Crop to preserve the source image aspect')
    cx = (x+w*matrix[0,2]/iw)*width
    cy = (1-y-h+h*matrix[1,2]/ih)*height
    values = matrix[0,0]*w*width/iw/fx, (width/2.-cx)/sx, (cy-height/2.)/sy
    for field,value in zip(('lens','shift_x','shift_y'),values):
        prop = calibration.bl_rna.properties[field]
        if not np.isfinite(value) or not prop.hard_min <= value <= prop.hard_max:
            raise ValueError('Fit/Crop exceeds the camera %s limit' % field)
    return values


def display_optics_warning(view):
    calibration = view.camera.data
    if _animated(calibration) or not calibration.is_editable or any(
            obj.type == 'CAMERA' and obj != view.camera and obj.data == calibration for obj in bpy.data.objects):
        return 'Fit/Crop needs editable, unanimated, single-user camera optics'
    return ''


def source_frame_camera_optics(view, matrix, calibration=None):
    calibration = calibration or view.camera.data
    width, height = view_size(view)
    fx, _, sx, sy = projection_factors(calibration,width,height,view_pixel_aspect(view))
    return matrix[0,0]/fx,(width/2.-matrix[0,2])/sx,(matrix[1,2]-height/2.)/sy


def remember_display_optics(view, matrix, values):
    original = source_frame_camera_optics(view,matrix)
    view.source_camera_optics = original
    view.displayed_camera_optics = values
    view.optics_camera_data = view.camera.data
    view.display_compensated = not np.allclose(values, original, rtol=1e-7, atol=1e-7)


def restore_view_optics(view):
    calibration = view.optics_camera_data
    if calibration and calibration.is_editable and not _animated(calibration) and view.display_compensated:
        current = (calibration.lens,calibration.shift_x,calibration.shift_y)
        if view.camera and calibration == view.camera.data and view_clip(view) and not camera_source_override(view):
            original = source_frame_camera_optics(view,view_intrinsics(view),calibration)
        else:
            original = source_optics_from_display(view,current)
        calibration.lens,calibration.shift_x,calibration.shift_y = original
    view.optics_camera_data = None
    view.display_compensated = False


def sync_display_optics(scene, restore=False):
    global _syncing_display_optics
    if _syncing_display_optics or _sampling_frames or not hasattr(scene,'pinsolver_reconstruction'):
        return
    camera = scene.camera
    view = next((v for v in scene.pinsolver_reconstruction.views if v.camera == camera), None)
    if restore or not camera or camera.pinsolver_data.ui_mode != 'RECONSTRUCTION':
        view = None
    _syncing_display_optics = True
    try:
        for other in scene.pinsolver_reconstruction.views:
            if other == view or not other.display_compensated:
                continue
            restore_view_optics(other)
        if view:
            if view.optics_camera_data and view.optics_camera_data != camera.data:
                restore_view_optics(view)
            matrix = view_intrinsics(view)
            render = scene.render
            values = display_camera_optics(view,matrix,(render.resolution_x,render.resolution_y,
                                                      render.pixel_aspect_x/render.pixel_aspect_y))
            calibration = camera.data
            current = (calibration.lens,calibration.shift_x,calibration.shift_y)
            if not np.allclose(current,values,rtol=1e-7,atol=1e-7):
                warning = display_optics_warning(view)
                if warning:
                    if view.display_warning != warning:
                        view.display_warning = warning
                    return
                remember_display_optics(view,matrix,values)
                calibration.lens,calibration.shift_x,calibration.shift_y = values
            if view.display_warning:
                view.display_warning = ''
    except ValueError as error:
        if view and view.display_warning != str(error):
            view.display_warning = str(error)
    except ReferenceError:
        pass
    finally:
        _syncing_display_optics = False


def background_signature(view):
    source = background_source(view)
    if not source:
        return None
    path = os.path.normcase(os.path.normpath(bpy.path.abspath(source.filepath, library=source.library))) if source.filepath else ''
    return source.name_full, source.source, path


def view_calibration(view):
    return view.camera.data if view.camera and view.camera.type == 'CAMERA' else None


def view_clip(view):
    if not view.camera:
        return None
    source = background_source(view)
    return source if isinstance(source, bpy.types.MovieClip) else None


def distortion_parameters(view):
    clip = view_clip(view)
    if not clip:
        return None, np.zeros(5)
    lens = clip.tracking.camera
    width, height = clip.size
    if not width or not height:
        raise ValueError('Clip needs valid dimensions')
    focal = lens.focal_length_pixels
    principal = lens.principal_point_pixels
    matrix = np.array(((focal, 0, principal[0]), (0, focal*lens.pixel_aspect, height-principal[1]), (0, 0, 1)))
    distortion = np.array((lens.k1, lens.k2, 0., 0., lens.k3)) if lens.distortion_model == 'POLYNOMIAL' else np.zeros(5)
    if not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.isfinite(distortion).all():
        raise ValueError('Clip has invalid lens parameters')
    return matrix, distortion


def layout_clip(view):
    return view_clip(view)


def undistort_uv(view, uv):
    from .. import _get_undistorted_2d_coords_cached
    matrix, distortion = distortion_parameters(view)
    if matrix is None or not np.any(distortion):
        return Vector(uv)
    width, height = view_size(view)
    return _get_undistorted_2d_coords_cached(Vector(uv), (0., 0., 1., 1.), matrix, distortion, width, height)


def display_uv(view, uv):
    return undistort_uv(view, uv) if view.camera.pinsolver_data.use_distortion_overlay else Vector(uv)


def stored_uv(view, uv):
    import cv2
    if not view.camera.pinsolver_data.use_distortion_overlay:
        return Vector(uv)
    matrix, distortion = distortion_parameters(view)
    if matrix is None or not np.any(distortion):
        return Vector(uv)
    width, height = view_size(view)
    ray = np.linalg.solve(matrix, (uv[0]*width, (1-uv[1])*height, 1.))
    pixel = cv2.projectPoints(ray.reshape(1, 3), np.zeros(3), np.zeros(3), matrix, distortion)[0].reshape(2)
    return Vector((pixel[0]/width, 1-pixel[1]/height))


def _unscaled_matrix(camera, context):
    matrix = camera.evaluated_get(context.evaluated_depsgraph_get()).matrix_world
    location, rotation, _ = matrix.decompose()
    return Matrix.LocRotScale(location, rotation, Vector((1, 1, 1)))


@contextmanager
def at_reference_frame(context, frame):
    global _sampling_frames
    scene = context.scene
    previous = scene.frame_current, scene.frame_subframe, scene.camera
    _sampling_frames += 1
    try:
        if scene.frame_current != frame or scene.frame_subframe:
            scene.frame_set(frame)
        context.view_layer.update()
        yield
    finally:
        if scene.frame_current != previous[0] or scene.frame_subframe != previous[1]:
            scene.frame_set(previous[0], subframe=previous[1])
        scene.camera = previous[2]
        context.view_layer.update()
        _sampling_frames -= 1
        _format_cameras[scene.as_pointer()] = _format_key(scene)


@persistent
def migrate_views(*args):
    for scene in bpy.data.scenes:
        data = scene.pinsolver_reconstruction
        migrated = False
        for view in data.views:
            if view.camera or not view.calibration:
                continue
            calibration = view.calibration.copy()
            calibration.animation_data_clear()
            if view.image:
                calibration.background_images.clear()
                calibration.background_images.new().image = view.image
            camera = bpy.data.objects.new(view.name, calibration)
            scene.collection.objects.link(camera)
            view.camera = camera
            migrated = True
            legacy = view.calibration
            view.calibration = None
            view.image = None
            if legacy.users == 0:
                bpy.data.cameras.remove(legacy)
            data.signature = ''
        if migrated and data.views:
            data.anchor_camera = data.views[0].camera
        for view in data.views:
            if view.initial_calibration_version != 0 or not view.initial_calibration or not view.camera:
                continue
            try:
                calibration = view.camera.data
                if _animated(calibration):
                    continue
                intrinsics = view_intrinsics(view, calibration)
                _, distortion = distortion_parameters(view)
                if view.initial_calibration_state in legacy_initial_calibration_states(view, calibration, intrinsics, distortion):
                    store_initial_calibration(view, view.initial_calibration,
                        initial_calibration_state(view, calibration, intrinsics, distortion))
            except (ValueError, ReferenceError, AttributeError):
                continue


def _format_key(scene):
    camera = scene.camera
    if not camera:
        return 0, False
    profile = getattr(camera, 'pinsolver_reconstruction_format', None)
    if camera.pinsolver_data.ui_mode == 'RECONSTRUCTION':
        return camera.as_pointer(), False
    clip = camera.pinsolver_data.target_clip
    if profile and profile.enabled and profile.follow_clip_format and clip and camera.pinsolver_data.ui_mode == 'LAYOUT' and all(clip.size):
        return camera.as_pointer(), True, *clip.size, clip.tracking.camera.pixel_aspect
    eligible = bool(profile and profile.enabled and camera.pinsolver_data.ui_mode == 'LAYOUT' and
                    camera.pinsolver_data.target_clip is None)
    return camera.as_pointer(), eligible


def defer_camera_format_in_draw(draw):
    @wraps(draw)
    def wrapped(*args, **kwargs):
        global _format_draw_depth
        _format_draw_depth += 1
        try:
            return draw(*args, **kwargs)
        finally:
            _format_draw_depth -= 1
    return wrapped


def flush_camera_formats():
    pending = list(_format_pending.items())
    _format_pending.clear()
    for scene, force in pending:
        try:
            render = scene.render
            before = (render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y)
            sync_camera_format(scene, force=force)
            after = (render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y)
            # RNA setters can tag an update even if the final format is equal.
            for layer in scene.view_layers:
                layer.update()
            if before != after:
                for window in bpy.context.window_manager.windows:
                    if window.scene == scene:
                        for area in window.screen.areas:
                            if area.type == 'VIEW_3D':
                                area.tag_redraw()
        except ReferenceError:
            continue
    return None


def sync_camera_format(scene, depsgraph=None, force=False):
    if _sampling_frames or not hasattr(scene,'pinsolver_reconstruction'):
        return
    if _format_draw_depth:
        needed = force or _format_cameras.get(scene.as_pointer()) != _format_key(scene)
        camera = scene.camera
        view = next((v for v in scene.pinsolver_reconstruction.views if v.camera == camera),None)
        if camera and camera.pinsolver_data.ui_mode == 'RECONSTRUCTION' and view:
            try:
                render = scene.render
                values = display_camera_optics(view,view_intrinsics(view),(render.resolution_x,render.resolution_y,
                                                                          render.pixel_aspect_x/render.pixel_aspect_y))
                if not np.allclose(values,(camera.data.lens,camera.data.shift_x,camera.data.shift_y),rtol=1e-7,atol=1e-7):
                    warning = display_optics_warning(view)
                    needed |= not warning or view.display_warning != warning
                else:
                    needed |= bool(view.display_warning)
            except ValueError as error:
                needed |= view.display_warning != str(error)
            except ReferenceError:
                pass
        needed |= any(v.display_compensated and (not camera or v.camera != camera or
                      camera.pinsolver_data.ui_mode != 'RECONSTRUCTION') for v in scene.pinsolver_reconstruction.views)
        if needed:
            _format_pending[scene] = force or _format_pending.get(scene,False)
            if not bpy.app.timers.is_registered(flush_camera_formats):
                bpy.app.timers.register(flush_camera_formats,first_interval=0.)
        return
    _sync_render_format(scene,depsgraph,force)
    sync_display_optics(scene)


def _sync_render_format(scene, depsgraph=None, force=False):
    if _sampling_frames:
        return
    if not hasattr(scene, 'pinsolver_reconstruction'):
        return
    if _format_draw_depth:
        if force or _format_cameras.get(scene.as_pointer()) != _format_key(scene):
            _format_pending[scene] = force or _format_pending.get(scene, False)
            if not bpy.app.timers.is_registered(flush_camera_formats):
                bpy.app.timers.register(flush_camera_formats, first_interval=0.)
        return
    camera = scene.camera
    scene_key = scene.as_pointer()
    camera_key = _format_key(scene)
    previous = _format_cameras.get(scene_key)
    _format_cameras[scene_key] = camera_key
    data, render = scene.pinsolver_reconstruction, scene.render
    if camera and camera.pinsolver_data.ui_mode == 'RECONSTRUCTION':
        if data.format_session_active:
            data.format_session_active = False
        return
    if not force and previous == camera_key:
        return
    current = (render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y)
    if not camera_key[1]:
        if data.format_session_active:
            # Never undo a render-format change made explicitly by the user.
            if all(abs(a-b) < 1e-6 for a, b in zip(current, data.last_render_format)):
                width, height, ax, ay = data.previous_render_format
                render.resolution_x, render.resolution_y = int(width), int(height)
                render.pixel_aspect_x, render.pixel_aspect_y = ax, ay
            data.format_session_active = False
        return
    profile = camera.pinsolver_reconstruction_format
    width, height, aspect = camera_key[2:] if len(camera_key) > 2 else (profile.width, profile.height, profile.pixel_aspect)
    if not data.format_session_active:
        data.previous_render_format = current
        data.format_session_active = True
    data.last_render_format = (width, height, max(1, aspect), max(1, 1 / aspect))
    render.resolution_x, render.resolution_y = width, height
    render.pixel_aspect_x = max(1, aspect)
    render.pixel_aspect_y = max(1, 1 / aspect)


@persistent
def format_handler(scene, depsgraph=None):
    sync_camera_format(scene)


@persistent
def remember_camera_formats(*args):
    if _placement_editor is None:
        for obj in list(bpy.data.objects):
            if obj.type in {'EMPTY', 'CAMERA'} and obj.get('pinsolver_temporary_placement'):
                if obj.type == 'CAMERA':
                    for window in bpy.context.window_manager.windows:
                        for area in window.screen.areas:
                            for space in area.spaces:
                                if space.type == 'VIEW_3D' and space.camera == obj:
                                    space.camera = obj.get('pinsolver_previous_camera')
                                    space.use_local_camera = bool(obj.get('pinsolver_previous_local_camera', False))
                calibration = obj.data if obj.type == 'CAMERA' else None
                bpy.data.objects.remove(obj, do_unlink=True)
                if calibration and calibration.users == 0:
                    bpy.data.cameras.remove(calibration)
                continue
            state = obj.get('pinsolver_placement_selection')
            if state is not None:
                obj.hide_select = bool(state[0])
                if bpy.context.view_layer and obj.name in bpy.context.view_layer.objects:
                    obj.select_set(bool(state[1]))
                del obj['pinsolver_placement_selection']
    _format_cameras.clear()
    for scene in bpy.data.scenes:
        if scene.camera and scene.camera.pinsolver_data.ui_mode == 'RECONSTRUCTION':
            scene.pinsolver_reconstruction.format_session_active = False
        _format_cameras[scene.as_pointer()] = _format_key(scene)


def active_view(data):
    return data.views[data.view_index] if data.views and data.view_index < len(data.views) else None


def enabled_views(data):
    return [view for view in data.views if view.enabled]


def paired_pin_counts(data):
    ids = {v.uid for v in enabled_views(data)}
    counts = dict.fromkeys(ids, 0)
    for pin in data.pins:
        visible = {obs.view_id for obs in pin.observations if obs.enabled and obs.view_id in ids}
        if pin.enabled and len(visible) >= 2:
            for uid in visible:
                counts[uid] += 1
    return counts


def observation(pin, view_id):
    return next((obs for obs in pin.observations if obs.view_id == view_id), None)


def set_observation(pin, view_id, uv):
    obs = observation(pin, view_id)
    if obs is None:
        obs = pin.observations.add()
        obs.view_id = view_id
    obs.uv = uv


def add_pin(data):
    pin = data.pins.add()
    pin.uid = uuid.uuid4().hex
    pin.name = 'Pin %d' % len(data.pins)
    pin.color = colorsys.hsv_to_rgb((len(data.pins) * .61803398875) % 1, .65, 1.)
    data.pin_index = len(data.pins) - 1
    data.signature = ''
    return pin


def view_intrinsics(view, calibration=None):
    calibration = calibration or view_calibration(view)
    if not calibration or calibration.type != 'PERSP':
        raise ValueError('%s needs a perspective camera calibration' % view.name)
    matrix, _ = distortion_parameters(view)
    if matrix is not None and not camera_source_override(view):
        return matrix
    width, height = view_size(view)
    fx, fy, sx, sy = view_projection_factors(view, calibration)
    lens, shift_x, shift_y = source_camera_optics(view,calibration)
    cx, cy = width/2.-shift_x*sx, height/2.+shift_y*sy
    return np.array(((fx * lens, 0, cx),
                     (0, fy * lens, cy), (0, 0, 1)))


def _rna_parameters(item):
    values = []
    for prop in item.bl_rna.properties:
        if prop.type not in {'BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'}:
            continue
        value = getattr(item, prop.identifier)
        values.append((prop.identifier, tuple(value) if getattr(prop, 'is_array', False) else value))
    return tuple(values)


def calibration_signature(view):
    from .. import action_fcurves_for_datablock
    camera = view_calibration(view)
    if not camera:
        raise ValueError('Camera missing')
    animation = camera.animation_data
    curves = list(action_fcurves_for_datablock(camera))
    drivers = list(animation.drivers) if animation else []
    dynamic = {fc.data_path for fc in curves + drivers}
    nla = []
    if animation:
        for track in animation.nla_tracks:
            nla.append((_rna_parameters(track), tuple((_rna_parameters(strip),
                        strip.action.name_full if strip.action else None) for strip in track.strips)))
    fields = ('type', 'lens', 'sensor_width', 'sensor_height', 'sensor_fit', 'shift_x', 'shift_y')
    original = dict(zip(('lens','shift_x','shift_y'),(source_lens(view),*source_shift(view))))
    values = tuple((name, 'ANIMATED' if name in dynamic or nla else original.get(name,getattr(camera,name))) for name in fields)
    keys = tuple((fc.data_path, fc.array_index, fc.mute, fc.extrapolation,
                  tuple((tuple(k.co), tuple(k.handle_left), tuple(k.handle_right), k.interpolation) for k in fc.keyframe_points),
                  tuple(_rna_parameters(modifier) for modifier in fc.modifiers)) for fc in curves)
    driven = tuple((fc.data_path, fc.array_index, fc.driver.type, fc.driver.expression,
                    tuple((var.name, var.type, tuple((target.id.name_full if target.id else None,
                          target.data_path, target.bone_target, target.transform_type, target.transform_space)
                          for target in var.targets)) for var in fc.driver.variables)) for fc in drivers)
    clip = view_clip(view)
    matrix, distortion = distortion_parameters(view)
    clip_parameters = (clip.name_full, clip.tracking.camera.distortion_model,
                       tuple(matrix.ravel()), tuple(distortion)) if clip else None
    return view.pixel_aspect, values, keys, driven, tuple(nla), clip_parameters


def initial_calibration_state(view, calibration, intrinsics, distortion):
    """Recognize our applied optics without treating them as new user input."""
    group = ('group', view.lens_group) if view.lens_group else ('clip',) if view_lens_group(view) else None
    state = (view.reference_frame, view_size(view), view.pixel_aspect, group,
             view.estimate_focal, view.estimate_center, view.estimate_distortion,
             calibration.type, calibration.sensor_fit, calibration.sensor_width, calibration.sensor_height,
             intrinsics.ravel().tolist(), source_lens(view,calibration),
             distortion.tolist() if not view.estimate_distortion else None)
    encoded = json.dumps(state, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def legacy_initial_calibration_states(view, calibration, intrinsics, distortion):
    """Recognize saved pre-versioned hashes from either NumPy 1 or NumPy 2."""
    clip = calibration_source_clip(view_clip(view))
    state = (view.camera.name_full, calibration.name_full, clip.name_full if clip else None,
             view.reference_frame, view_size(view), view.pixel_aspect, view_lens_group(view),
             view.estimate_focal, view.estimate_center, view.estimate_distortion,
             calibration.type, calibration.sensor_fit, calibration.sensor_width, calibration.sensor_height,
             tuple(intrinsics.ravel().tolist()), calibration.lens,
             tuple(distortion.tolist()) if not view.estimate_distortion else None)
    # Old files hashed repr(), whose NumPy scalar formatting changed in NumPy 2.
    parts = [repr(value) for value in state]
    for index in (-3, -1):
        if state[index] is not None:
            parts[index] = '('+', '.join('np.float64(%r)' % value for value in state[index])+')'
    return {hashlib.sha256(value.encode('utf-8')).hexdigest()
            for value in (repr(state), '('+', '.join(parts)+')')}


def solve_calibration_seed(view, calibration, intrinsics, distortion):
    state = initial_calibration_state(view, calibration, intrinsics, distortion)
    if view.initial_calibration_version == 1:
        same_source = (view.initial_calibration_camera == view.camera and
                       view.initial_calibration_camera_data == view.camera.data and
                       view.initial_calibration_clip == calibration_source_clip(view_clip(view)))
        reuse = same_source and view.initial_calibration_state == state
    else:
        reuse = (view.initial_calibration_version == 0 and view.initial_calibration_state in
                 legacy_initial_calibration_states(view, calibration, intrinsics, distortion))
    if reuse and view.initial_calibration:
        try:
            seed = json.loads(view.initial_calibration)
            matrix = np.asarray(seed['intrinsics'], dtype=np.float64).reshape(3, 3)
            lens = float(seed['lens'])
            if np.isfinite(matrix).all() and min(matrix[0, 0], matrix[1, 1], lens) > 0 and np.isfinite(lens):
                return matrix, lens, view.initial_calibration
        except (ValueError, TypeError, KeyError):
            pass
    lens = source_lens(view,calibration)
    seed = json.dumps({'intrinsics': intrinsics.ravel().tolist(), 'lens': float(lens)})
    return intrinsics.copy(), lens, seed


def store_initial_calibration(view, seed, state):
    view.initial_calibration, view.initial_calibration_state = seed, state
    view.initial_calibration_camera = view.camera
    view.initial_calibration_camera_data = view.camera.data
    view.initial_calibration_clip = calibration_source_clip(view_clip(view))
    view.initial_calibration_version = 1


def input_signature(data):
    try:
        views = enabled_views(data)
        ids = {v.uid for v in views}
        values = [(v.uid, v.camera.name_full, background_signature(v), view_size(v), v.reference_frame, v.solve_target,
                   v.estimate_focal, v.estimate_distortion, v.estimate_center,
                   calibration_signature(v)) for v in views]
        values.append(tuple((v.uid, v.enabled) for v in data.views))
        grouped = [(v.uid, view_lens_group(v)) for v in views if view_lens_group(v)]
        if grouped:
            values.append(('lens-groups-1', grouped))
        values.append(tuple((p.uid, p.enabled) for p in data.pins))
        if any(v.estimate_distortion for v in views):
            values.append('adaptive-radial-1')
        values += [(p.uid, tuple((o.view_id, tuple(o.uv)) for o in p.observations if o.enabled and o.view_id in ids)) for p in data.pins if p.enabled]
        return hashlib.sha256(repr(values).encode('utf-8')).hexdigest()
    except (ValueError, ReferenceError, AttributeError):
        return ''


def result_ready(data):
    return bool(data.signature and data.signature == input_signature(data))


def placement_signature(data):
    values = (tuple(data.anchor), data.scale, tuple(data.offset_location), tuple(data.offset_rotation),
              tuple((v.uid, tuple(v.rvec), tuple(v.center), tuple(v.estimated_intrinsics), tuple(v.estimated_distortion),
                     v.reference_frame, v.solve_target) for v in enabled_views(data)))
    return hashlib.sha256(repr(values).encode('ascii')).hexdigest()


def camera_preview_needed(data):
    return result_ready(data) and data.camera_application != placement_signature(data)


@persistent
def restore_preview_display(*args):
    _preview_pending.clear()
    for space, original in list(_preview_spaces.values()):
        try:
            if not space.show_object_viewport_camera:
                space.show_object_viewport_camera = original
        except ReferenceError:
            pass
    _preview_spaces.clear()


def flush_preview_display():
    pending = list(_preview_pending.items())
    _preview_pending.clear()
    for key, (space, hide) in pending:
        try:
            if hide:
                if key not in _preview_spaces:
                    _preview_spaces[key] = (space, space.show_object_viewport_camera)
                space.show_object_viewport_camera = False
            elif key in _preview_spaces:
                _, original = _preview_spaces.pop(key)
                space.show_object_viewport_camera = original
        except ReferenceError:
            _preview_spaces.pop(key, None)
    return None


def sync_preview_display(context):
    space = context.space_data
    if not space or space.type != 'VIEW_3D':
        return
    scene = context.scene
    camera = scene.camera if scene else None
    data = scene.pinsolver_reconstruction if scene else None
    hide = bool(data and camera and camera.pinsolver_data.ui_mode == 'RECONSTRUCTION' and
                camera.pinsolver_data.show_overlays and data.show_preview and _editor is None and
                space.region_3d.view_perspective != 'CAMERA' and camera_preview_needed(data))
    key = space.as_pointer()
    if (hide and space.show_object_viewport_camera) or (not hide and key in _preview_spaces) or key in _preview_pending:
        # Changing draw-manager filters inside a draw callback is unsafe on Blender 4.2.
        _preview_pending[key] = (space, hide)
        if not bpy.app.timers.is_registered(flush_preview_display):
            bpy.app.timers.register(flush_preview_display)


@persistent
def preview_after_save(*args):
    if bpy.context.window_manager:
        _redraw(bpy.context)


def reference_locked(data):
    return data.world_reference is not None and data.lock_world_reference


def _anchor(data):
    anchor = Matrix([data.anchor[i:i+4] for i in range(0, 16, 4)])
    return (Matrix.Translation(anchor.translation + Vector(data.offset_location)) @
            Euler(data.offset_rotation).to_matrix().to_4x4() @ anchor.to_quaternion().to_matrix().to_4x4() @ _flip)


def refresh_reference(data, context, align=False):
    """Change the coordinate basis without rerunning triangulation or bundle adjustment."""
    import cv2
    reference = next((v for v in enabled_views(data) if v.camera == data.world_reference), None)
    if data.world_reference and reference is None:
        raise ValueError('World Reference must be an enabled View')
    if reference is None:
        _redraw(context)
        return
    applied = data.camera_application == placement_signature(data)
    before = [camera_matrix(data, v) for v in enabled_views(data)]
    rotation = cv2.Rodrigues(np.array(reference.rvec))[0]
    center = np.array(reference.center)
    basis = Matrix(rotation.T.tolist()).to_4x4()
    basis.translation = Vector(center)*data.scale
    frame = _anchor(data) @ basis
    if align:
        with at_reference_frame(context, reference.reference_frame):
            frame = _unscaled_matrix(reference.camera, context) @ _flip
    poses = [(v, cv2.Rodrigues(cv2.Rodrigues(np.array(v.rvec))[0] @ rotation.T)[0].ravel(),
              rotation @ (np.array(v.center)-center)) for v in enabled_views(data)]
    points = [(p, rotation @ (np.array(p.position)-center)) for p in data.pins if p.reconstructed]
    for view, rvec, location in poses:
        view.rvec, view.center = rvec, location
    for pin, position in points:
        pin.position = position
    anchor = frame @ _flip
    data.anchor = tuple(value for row in anchor for value in row)
    data.anchor_camera, data.anchor_frame = reference.camera, reference.reference_frame
    data.offset_location = data.offset_rotation = (0, 0, 0)
    unchanged = all(_matrix_close(camera_matrix(data, v), old) for v, old in zip(enabled_views(data), before))
    data.camera_application = placement_signature(data) if applied and unchanged else ''
    _redraw(context)


def camera_matrix(data, view):
    import cv2
    rotation = cv2.Rodrigues(np.array(view.rvec))[0]
    pose = Matrix.Identity(4)
    pose.translation = Vector(view.center) * data.scale
    pose = Matrix.Translation(pose.translation) @ Matrix(rotation.T.tolist()).to_4x4() @ _flip
    return _anchor(data) @ pose


def viewport_camera(context):
    space = context.space_data
    return space.camera if space and space.type == 'VIEW_3D' and space.use_local_camera and space.camera else context.scene.camera


def camera_bounds(context, region, rv3d):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    camera = viewport_camera(context)
    if not camera or rv3d.view_perspective != 'CAMERA':
        return None
    matrix = camera.evaluated_get(context.evaluated_depsgraph_get()).matrix_world
    corners = [location_3d_to_region_2d(region, rv3d, matrix @ p) for p in camera.data.view_frame(scene=context.scene)]
    if any(p is None for p in corners):
        return None
    left, bottom = min(p.x for p in corners), min(p.y for p in corners)
    right, top = max(p.x for p in corners), max(p.y for p in corners)
    view = next((v for v in context.scene.pinsolver_reconstruction.views
                 if v.camera == camera or v.uid == camera.get('pinsolver_preview_view')), None)
    if view:
        render = context.scene.render
        try:
            x, y, w, h = image_frame(view, (render.resolution_x, render.resolution_y,
                                           render.pixel_aspect_x/render.pixel_aspect_y))
        except (ValueError, ReferenceError):
            return None
        width, height = right-left, top-bottom
        left, bottom, right, top = left+x*width, bottom+y*height, left+(x+w)*width, bottom+(y+h)*height
    return (left, bottom, right, top) if right-left > 1e-4 and top-bottom > 1e-4 else None


def world_point(data, pin):
    return _anchor(data) @ (Vector(pin.position) * data.scale)


def set_placement_frame(data, frame):
    if reference_locked(data):
        raise ValueError('Unlock World Reference before adjusting Placement')
    base = Matrix([data.anchor[i:i+4] for i in range(0, 16, 4)])
    base_rotation = base.to_quaternion().to_matrix() @ _flip.to_3x3()
    data.offset_location = frame.translation-base.translation
    data.offset_rotation = (frame.to_quaternion().to_matrix() @ base_rotation.transposed()).to_euler('XYZ')


def ground_frame(data, height, reference_matrix, flip=False):
    points = []
    for name in (data.ground_origin, data.ground_x, data.ground_plane):
        matches = [p for p in data.pins if p.name == name and p.reconstructed]
        if len(matches) != 1:
            raise ValueError('Choose three uniquely named reconstructed Pins')
        points.append(world_point(data, matches[0]))
    origin, x_point, plane_point = points
    x, hint = x_point-origin, plane_point-origin
    normal = x.cross(hint)
    if x.length < 1e-8 or hint.length < 1e-8 or normal.length < 1e-5*x.length*hint.length:
        raise ValueError('Ground Pins must be distinct and not collinear')
    normal.normalize()
    # The plane is unoriented: choose its closest upward normal, not the Pin
    # order's arbitrary heading. A flip is an explicit operation, not saved state.
    if normal.z < 0 or (normal.z == 0 and normal[max(range(3), key=lambda i: abs(normal[i]))] < 0):
        normal.negate()
    target = Vector((0., 0., -1. if flip else 1.))
    if normal.dot(target) < -1.+1e-8:
        axis = reference_matrix.to_3x3() @ Vector((1., 0., 0.))
        axis -= normal*axis.dot(normal)
        if axis.length < 1e-8:
            axis = Vector((1., 0., 0.))
            axis -= normal*axis.dot(normal)
        half_turn = Quaternion(axis.normalized(), float(np.pi))
        rotation = ((-normal).rotation_difference(target) @ half_turn).to_matrix()
    else:
        rotation = normal.rotation_difference(target).to_matrix()
    camera = reference_matrix.translation
    rotated_camera, rotated_origin = rotation @ camera, rotation @ origin
    delta = rotation.to_4x4()
    delta.translation = Vector((camera.x-rotated_camera.x, camera.y-rotated_camera.y, height-rotated_origin.z))
    return delta @ _anchor(data)


def new_camera(context, source=None, name='Recon Cam', image=None):
    calibration = source.data.copy() if source else bpy.data.cameras.new('Recon Lens')
    source_view = next((v for v in context.scene.pinsolver_reconstruction.views if v.camera == source),None)
    if source_view:
        calibration.lens,calibration.shift_x,calibration.shift_y = source_camera_optics(source_view)
    camera = None
    try:
        calibration.animation_data_clear()
        calibration.background_images.clear()
        calibration.background_images.new().image = image
        calibration.show_background_images = True
        camera = bpy.data.objects.new(name, calibration)
        camera_collection(context, source).objects.link(camera)
        if source:
            camera.matrix_world = _unscaled_matrix(source, context)
        return camera
    except Exception:
        if camera:
            bpy.data.objects.remove(camera, do_unlink=True)
        if calibration.users == 0:
            bpy.data.cameras.remove(calibration)
        raise


def camera_collection(context, source=None):
    data = context.scene.pinsolver_reconstruction
    selected = active_view(data)
    candidates = [v.camera for v in data.views if v.camera]
    candidates = ([selected.camera] if selected and selected.camera else []) + candidates
    if source:
        candidates.append(source)
    for camera in candidates:
        for collection in camera.users_collection:
            if collection == context.scene.collection or collection in context.scene.collection.children_recursive:
                return collection
    return context.collection or context.scene.collection


def register_view(context, data, source):
    view = data.views.add()
    view.uid = uuid.uuid4().hex
    view.name, view.camera = source.name, source
    view.reference_frame = context.scene.frame_current
    view.width, view.height = context.scene.render.resolution_x, context.scene.render.resolution_y
    profile = source.pinsolver_reconstruction_format
    if profile.enabled:
        view.width, view.height = profile.width, profile.height
    aspect = context.scene.render.pixel_aspect_x/context.scene.render.pixel_aspect_y
    view.pixel_aspect = profile.pixel_aspect if profile.enabled else aspect
    if not profile.enabled:
        try:
            bg = background(view)
            if bg and bg.source == 'MOVIE_CLIP':
                view.pixel_aspect = background_source(view).tracking.camera.pixel_aspect
        except (ValueError, AttributeError):
            pass
    if len(data.views) == 1:
        matrix = _unscaled_matrix(source, context)
        data.anchor = tuple(v for row in matrix for v in row)
        data.anchor_camera, data.anchor_frame = source, view.reference_frame
        data.offset_location = data.offset_rotation = (0, 0, 0)
    return view


class ReconstructionOperator(bpy.types.Operator):
    @classmethod
    def poll(cls, context):
        return context.scene is not None and _editor is None and _placement_editor is None and _ground_picker is None and _scale_picker is None


class ReconstructionPanelOperator(bpy.types.Operator):
    @classmethod
    def poll(cls, context):
        return context.scene is not None and _placement_editor is None and _scale_picker is None and (_editor is None or _editor.scene == context.scene)


class PINSOLVER_OT_reconstruction_view(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_view'
    bl_label = 'Add View'
    bl_options = {'REGISTER', 'UNDO'}
    remove: BoolProperty(default=False, options={'SKIP_SAVE'})
    create_new: BoolProperty(default=False, options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        if properties.remove:
            return 'Unregister this View without deleting its scene camera'
        if properties.create_new:
            return 'Create a new scene camera with matching optics and pose, but an empty background'
        return ('Register selected cameras together, active camera first; skip registered cameras. '
                'Use the scene camera when no camera is selected')

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if self.remove:
            view = active_view(data)
            if view is None:
                return {'CANCELLED'}
            restore_view_optics(view)
            for pin in data.pins:
                for i in reversed(range(len(pin.observations))):
                    if pin.observations[i].view_id == view.uid:
                        pin.observations.remove(i)
            data.views.remove(data.view_index)
            data.view_index = max(0, min(data.view_index, len(data.views) - 1))
        else:
            source = context.view_layer.objects.active
            if not source or source.type != 'CAMERA':
                source = context.scene.camera
            if not self.create_new and source is None:
                self.report({'WARNING'}, 'Select a camera or use + to create one')
                return {'CANCELLED'}
            if self.create_new:
                source = new_camera(context, source)
                sources = [source]
            else:
                selected = [obj for obj in context.selected_objects if obj.type == 'CAMERA']
                selected.sort(key=lambda obj: (obj != context.view_layer.objects.active, obj.name_full))
                sources = [obj for obj in (selected or [source]) if not any(v.camera == obj for v in data.views)]
                if not sources:
                    self.report({'WARNING'}, 'Selected cameras are already registered')
                    return {'CANCELLED'}
            for source in sources:
                register_view(context, data, source)
            data.view_index = len(data.views) - 1
        data.signature = ''
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_images(ReconstructionPanelOperator, ImportHelper):
    bl_idname = 'view3d.pinsolver_reconstruction_images'
    bl_label = 'Add Cameras from Images / Clips'
    bl_description = 'Create one camera/View per image or movie; movies start at the scene Start frame'
    bl_options = {'REGISTER', 'UNDO'}
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE'})
    filter_glob: StringProperty(default=';'.join('*'+ext for ext in sorted(
        bpy.path.extensions_image | bpy.path.extensions_movie)), options={'HIDDEN'})
    load_as_movie_clip: BoolProperty(name='Load as Movie Clip', default=True,
        description='Load images and movies as Movie Clips; OFF uses Image backgrounds. Movies start at the scene Start frame')
    match_render_resolution: BoolProperty(name='Match Image Resolution', default=True,
        description='Set render resolution and pixel aspect once from the last added image or Clip. OFF keeps the current settings; camera switching never changes them')

    def draw(self, context):
        self.layout.prop(self, 'load_as_movie_clip')
        self.layout.prop(self, 'match_render_resolution')

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files] or ([self.filepath] if self.filepath else [])
        if not paths:
            self.report({'WARNING'}, 'Select at least one image or movie')
            return {'CANCELLED'}
        images_before = set(bpy.data.images)
        clips_before = set(bpy.data.movieclips)
        media, cameras = [], []
        data = context.scene.pinsolver_reconstruction
        count_before, index_before = len(data.views), data.view_index
        anchor_before = tuple(data.anchor), data.anchor_camera, data.anchor_frame, tuple(data.offset_location), tuple(data.offset_rotation)
        signature_before = data.signature
        render = context.scene.render
        render_before = render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y
        format_before = data.format_session_active, tuple(data.previous_render_format), tuple(data.last_render_format)
        source = context.view_layer.objects.active
        if source is None or source.type != 'CAMERA':
            source = context.scene.camera
        try:
            for path in paths:
                movie = os.path.splitext(path)[1].lower() in bpy.path.extensions_movie
                item = (bpy.data.movieclips.load(path, check_existing=False) if self.load_as_movie_clip else
                        bpy.data.images.load(path, check_existing=True))
                if not all(item.size):
                    raise ValueError('Media has no valid dimensions: %s' % os.path.basename(path))
                media.append((item, movie))
            for path, (item, movie) in zip(paths, media):
                as_clip = isinstance(item, bpy.types.MovieClip)
                camera = new_camera(context, source, os.path.splitext(os.path.basename(path))[0],
                                    None if as_clip else item)
                cameras.append(camera)
                bg = camera.data.background_images[0]
                bg.alpha, bg.frame_method = 1., 'FIT'
                if as_clip:
                    bg.source, bg.clip, bg.use_camera_clip = 'MOVIE_CLIP', item, False
                    item.frame_start = context.scene.frame_current
                elif movie:
                    user = camera.data.background_images[0].image_user
                    user.frame_start = context.scene.frame_start
                    user.frame_duration = item.frame_duration
                    user.use_auto_refresh = True
                view = register_view(context, data, camera)
                if movie:
                    view.reference_frame = context.scene.frame_start
                view.width, view.height = item.size
                view.pixel_aspect = 1.
                if as_clip:
                    initialize_still_clip(item, camera.data, view.pixel_aspect, view.reference_frame, view=view)
            data.view_index = len(data.views)-1
            if self.match_render_resolution:
                added = data.views[-1]
                render.resolution_x,render.resolution_y = view_size(added)
                aspect = view_pixel_aspect(added)
                render.pixel_aspect_x,render.pixel_aspect_y = max(1.,aspect),max(1.,1./aspect)
            else:
                render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y = render_before
            data.format_session_active = False
            _format_cameras[context.scene.as_pointer()] = _format_key(context.scene)
            sync_display_optics(context.scene)
        except (ValueError, RuntimeError, MemoryError) as error:
            while len(data.views) > count_before:
                data.views.remove(len(data.views)-1)
            data.view_index = index_before
            data.anchor, data.anchor_camera, data.anchor_frame, data.offset_location, data.offset_rotation = anchor_before
            data.signature = signature_before
            render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y = render_before
            data.format_session_active, data.previous_render_format, data.last_render_format = format_before
            _format_cameras[context.scene.as_pointer()] = _format_key(context.scene)
            for camera in cameras:
                calibration = camera.data
                bpy.data.objects.remove(camera, do_unlink=True)
                if calibration.users == 0:
                    bpy.data.cameras.remove(calibration)
            for image in set(bpy.data.images)-images_before:
                if image.users == 0:
                    bpy.data.images.remove(image)
            for clip in set(bpy.data.movieclips)-clips_before:
                if clip.users == 0:
                    bpy.data.movieclips.remove(clip)
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        data.signature = ''
        self.report({'INFO'}, 'Added %d cameras' % len(cameras))
        return {'FINISHED'}


def initialize_still_clip(clip, calibration, pixel_aspect, reference_frame, view=None):
    width, height = clip.size
    original = source_camera_optics(view,calibration) if view else (calibration.lens,calibration.shift_x,calibration.shift_y)
    fx, fy, sx, sy = projection_factors(calibration, width, height, pixel_aspect)
    cx, cy = width/2.-original[1]*sx,height/2.+original[2]*sy
    lens = clip.tracking.camera
    lens.sensor_width = width/fx
    lens.focal_length_pixels = fx*original[0]
    lens.pixel_aspect = fy/fx
    lens.principal_point_pixels = (cx, height-cy)
    lens.distortion_model = 'POLYNOMIAL'
    lens.k1 = lens.k2 = lens.k3 = 0.
    clip.frame_start = reference_frame


class PINSOLVER_OT_reconstruction_background_to_clip(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_background_to_clip'
    bl_label = 'Use as Movie Clip'
    bl_description = ('Use the selected View background image file as a Movie Clip at its Reference Frame; '
                      'requires a saved, unpacked still image and preserves camera, Pins and background placement')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        camera = context.scene.camera
        if not camera or camera.pinsolver_data.ui_mode != 'RECONSTRUCTION':
            return False
        view = active_view(context.scene.pinsolver_reconstruction)
        try:
            bg = first_background(view) if view else None
            return bg is not None and bg.source == 'IMAGE'
        except (ValueError, ReferenceError):
            return False

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        view = active_view(data)
        bg = first_background(view)
        image = bg.image
        if image.source != 'FILE' or image.packed_file or image.is_dirty or not image.filepath:
            self.report({'WARNING'}, 'Save and unpack a still image before using it as a Movie Clip')
            return {'CANCELLED'}
        path = bpy.path.abspath(image.filepath, library=image.library)
        if not os.path.isfile(path):
            self.report({'WARNING'}, 'Background image file was not found')
            return {'CANCELLED'}
        camera = view.camera
        if not camera.is_editable:
            self.report({'WARNING'}, 'Make the camera editable before switching its background')
            return {'CANCELLED'}
        original = camera.data
        copied, clip, previous = None, None, None
        try:
            clip = bpy.data.movieclips.load(path, check_existing=False)
            if not all(clip.size) or tuple(clip.size) != tuple(image.size):
                raise ValueError('Movie Clip dimensions do not match the background image')
            clip.colorspace_settings.name = image.colorspace_settings.name
            with at_reference_frame(context, view.reference_frame):
                calibration = camera.evaluated_get(context.evaluated_depsgraph_get()).data
                initialize_still_clip(clip, calibration, view.pixel_aspect, view.reference_frame,view=view)
            if not original.is_editable or any(obj.type == 'CAMERA' and obj != camera and obj.data == original
                                               for obj in bpy.data.objects):
                index = next(i for i, item in enumerate(original.background_images) if item == bg)
                copied = original.copy()
                camera.data = copied
                bg = copied.background_images[index]
            previous = bg.source, bg.clip, bg.use_camera_clip, bg.clip_user.frame_current
            bg.clip, bg.use_camera_clip, bg.source = clip, False, 'MOVIE_CLIP'
            bg.clip_user.frame_current = view.reference_frame
        except (ValueError, RuntimeError, MemoryError, AttributeError, TypeError) as error:
            if copied is not None:
                camera.data = original
                if copied.users == 0:
                    bpy.data.cameras.remove(copied)
            elif previous is not None:
                bg.source, bg.clip, bg.use_camera_clip, bg.clip_user.frame_current = previous
            if clip is not None and clip.users == 0:
                bpy.data.movieclips.remove(clip)
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        _dirty(view, context)
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'PROPERTIES':
                    area.tag_redraw()
        self.report({'INFO'}, 'Background switched to Movie Clip')
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_camera_settings(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_camera_settings'
    bl_label = 'Camera Background Settings'
    bl_description = 'Select this camera and show its native camera data and background image settings'

    def execute(self, context):
        view = active_view(context.scene.pinsolver_reconstruction)
        if view is None or not view.camera or view.camera.name not in context.view_layer.objects:
            return {'CANCELLED'}
        context.view_layer.objects.active = view.camera
        view.camera.select_set(True)
        for area in context.screen.areas:
            if area.type == 'PROPERTIES':
                area.spaces.active.context = 'DATA'
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_pin(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_pin'
    bl_label = 'Edit Reconstruction Pins'
    bl_options = {'REGISTER', 'UNDO'}
    action: StringProperty(default='ADD', options={'SKIP_SAVE'})

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if self.action == 'ADD':
            add_pin(data)
        elif self.action == 'CLEAR':
            data.pins.clear()
            data.pin_index = 0
        elif data.pins and data.pin_index < len(data.pins):
            data.pins.remove(data.pin_index)
            data.pin_index = max(0, min(data.pin_index, len(data.pins) - 1))
        data.signature = ''
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_frame(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_frame'
    bl_label = 'Reference Frame'
    bl_options = {'REGISTER', 'UNDO'}
    action: StringProperty(default='JUMP', options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return ('Set this View reference to the current frame' if properties.action == 'SET'
                else 'Jump once to this View reference frame without locking the timeline')

    def execute(self, context):
        view = active_view(context.scene.pinsolver_reconstruction)
        if view is None:
            return {'CANCELLED'}
        if self.action == 'SET':
            view.reference_frame = context.scene.frame_current
        elif self.action == 'JUMP':
            context.scene.frame_set(view.reference_frame)
        else:
            return {'CANCELLED'}
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_select_view(bpy.types.Operator):
    bl_idname = 'view3d.pinsolver_reconstruction_select_view'
    bl_label = 'Select View'
    bl_description = 'Select View; Ctrl-click toggles selection, Shift-click selects a range'
    bl_options = {'INTERNAL'}
    index: IntProperty(name='Camera View', description='Reconstruction View to select', default=0, options={'SKIP_SAVE'})
    extend: BoolProperty(default=False, options={'SKIP_SAVE'})
    toggle: BoolProperty(default=False, options={'SKIP_SAVE'})
    select_all: BoolProperty(default=False, options={'SKIP_SAVE'})
    pin_count: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        if properties.pin_count:
            return 'Number of enabled Pins placed in this View and at least one other enabled View'
        return 'Select all Views for batch editing' if properties.select_all else cls.bl_description

    def execute(self, context):
        global _selecting_views
        data = context.scene.pinsolver_reconstruction
        if not data.views:
            return {'CANCELLED'}
        if self.select_all:
            for view in data.views:
                view.selected = True
        elif 0 <= self.index < len(data.views):
            if not self.toggle:
                for view in data.views:
                    view.selected = False
            if self.extend:
                lo, hi = sorted((min(data.view_selection_anchor, len(data.views)-1), self.index))
                for i in range(lo, hi+1):
                    data.views[i].selected = True
            else:
                view = data.views[self.index]
                view.selected = not view.selected if self.toggle else True
                data.view_selection_anchor = self.index
            _selecting_views = True
            try:
                data.last_view_selection = ''
                data.view_index = self.index if data.views[self.index].selected else next(
                    (i for i, view in enumerate(data.views) if view.selected), self.index)
            finally:
                _selecting_views = False
        _redraw(context)
        return {'FINISHED'}

    def invoke(self, context, event):
        self.extend, self.toggle = event.shift, event.ctrl or event.oskey
        return self.execute(context)


class PINSOLVER_OT_reconstruction_lens_group(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_lens_group'
    bl_label = 'Lens Group'
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=(('ADD', 'New Lens Group', 'Create a group for the selected View'),
                                ('CLEAR', 'Clear Lens Group', 'Remove the explicit numbered group')), default='ADD')

    @classmethod
    def description(cls, context, properties):
        return ('Assign a new numbered lens group to selected Views' if properties.action == 'ADD' else
                'Clear explicit lens groups; shared Clip calibration may still link Views')

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        view = active_view(data)
        if view is None:
            return {'CANCELLED'}
        if self.action == 'CLEAR':
            view.lens_group = 0
        else:
            view.lens_group = max((v.lens_group for v in data.views), default=0)+1
        _redraw(context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_solve(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_solve'
    bl_label = 'Solve Reconstruction'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        import cv2
        from .solver import reconstruct
        data = context.scene.pinsolver_reconstruction
        data.signature = ''
        data.rms = -1
        data.camera_application = ''
        try:
            for key in {view_lens_group(v) for v in enabled_views(data)} - {None}:
                sync_lens_group(data, key, context)
            solving_views = enabled_views(data)
            if len(solving_views) < 2:
                raise ValueError('Enable at least two Views')
            cameras = [view.camera for view in solving_views]
            if any(camera is None or camera.name not in context.scene.objects for camera in cameras):
                raise ValueError('Each View needs a camera in this scene')
            if len(set(cameras)) != len(cameras):
                raise ValueError('Register each camera only once')
            if data.world_reference and data.world_reference not in cameras:
                raise ValueError('World Reference must be an enabled View')
            basis = cameras.index(data.world_reference) if data.world_reference else 0
            validate_calibration(data, solving_views)
            calibrating = any(v.estimate_focal or v.estimate_distortion or v.estimate_center for v in solving_views)
            views = []
            source_matrices = []
            sampled_matrices, sampled_distortions, seed_lenses, seeds = [], [], [], []
            for view in solving_views:
                group = view_lens_group(view)
                width, height = view_size(view)
                with at_reference_frame(context, view.reference_frame):
                    evaluated = view.camera.evaluated_get(context.evaluated_depsgraph_get())
                    sampled_intrinsics = view_intrinsics(view, evaluated.data)
                    clip_matrix, distortion = distortion_parameters(view)
                    intrinsics, seed_lens, seed = solve_calibration_seed(view, evaluated.data, sampled_intrinsics, distortion)
                    camera_calibration = clip_matrix is not None and not np.allclose(clip_matrix, sampled_intrinsics, rtol=1e-5, atol=.01)
                    source_matrices.append(_unscaled_matrix(view.camera, context))
                    sampled_matrices.append(sampled_intrinsics.copy())
                    seed_lenses.append(seed_lens)
                    seeds.append(seed)
                    sampled_distortions.append(distortion.copy())
                    _, _, center_x, center_y = view_projection_factors(view, evaluated.data)
                views.append({'intrinsics': intrinsics, 'observations': {
                    pin.uid: (uv[0] * width, (1 - uv[1]) * height)
                    for pin in data.pins if pin.enabled and (obs := observation(pin, view.uid)) is not None and obs.enabled
                    for uv in [Vector(obs.uv) if calibrating or camera_calibration else undistort_uv(view, obs.uv)]},
                    'distortion': distortion if (calibrating or camera_calibration) and not view.estimate_distortion else np.zeros(5), 'size': (width, height),
                    'estimate_focal': view.estimate_focal, 'estimate_distortion': view.estimate_distortion,
                    'estimate_center': view.estimate_center, 'lens_group': group or '',
                    'share_focal': bool(group), 'share_center': bool(group), 'share_distortion': bool(group),
                    'focal_factor': intrinsics[0, 0]/seed_lens,
                    'center_origin': (width/2, height/2), 'center_factors': (center_x, center_y)})
            result = reconstruct(views)
            if basis:
                base_rotation = cv2.Rodrigues(result['poses'][basis][0])[0]
                base_center = result['poses'][basis][1]
                result['points'] = {key: base_rotation @ (point-base_center) for key, point in result['points'].items()}
                result['poses'] = [(cv2.Rodrigues(cv2.Rodrigues(rotation)[0] @ base_rotation.T)[0].ravel(),
                                    base_rotation @ (center-base_center)) for rotation, center in result['poses']]
            for view in data.views:
                if not view.enabled:
                    view.error = -1
            for i, view in enumerate(solving_views):
                rotation, center = result['poses'][i]
                view.rvec, view.center = rotation, center*data.applied_scale
                view.error = result['view_errors'][i]
                view.sampled_intrinsics = sampled_matrices[i].ravel()
                view.sampled_distortion = sampled_distortions[i]
                view.estimated_intrinsics = result['intrinsics'][i].ravel()
                view.estimated_distortion = result['distortion'][i] if calibrating else sampled_distortions[i]
                view.estimated_radial_order = len(result['distortion_terms'][i])
                view.estimated_lens = seed_lenses[i] * result['intrinsics'][i][0, 0] / views[i]['intrinsics'][0, 0]
            for pin in data.pins:
                pin.reconstructed = pin.uid in result['points']
                pin.error = result['errors'].get(pin.uid, -1)
                if pin.reconstructed:
                    pin.position = result['points'][pin.uid]*data.applied_scale
                for view in data.views:
                    obs = observation(pin, view.uid)
                    if obs is not None:
                        obs.accepted = False
                for i, view in enumerate(solving_views):
                    obs = observation(pin, view.uid)
                    if obs is not None:
                        obs.accepted = obs.enabled and pin.uid in result['observations'][i]
            data.rms = result['rms']
            data.message = '%d/%d Pins | RMS %.2f px' % (len(result['points']), sum(p.enabled for p in data.pins), data.rms)
            basis_view = solving_views[basis]
            if reference_locked(data) or data.anchor_camera != basis_view.camera or data.anchor_frame != basis_view.reference_frame:
                matrix = source_matrices[basis]
                data.anchor = tuple(value for row in matrix for value in row)
                data.anchor_camera = basis_view.camera
                data.anchor_frame = basis_view.reference_frame
                if not data.world_reference:
                    data.offset_location = data.offset_rotation = (0, 0, 0)
            commit_alignment(context, data)
            for view, seed in zip(solving_views, seeds):
                with at_reference_frame(context, view.reference_frame):
                    calibration = view.camera.evaluated_get(context.evaluated_depsgraph_get()).data
                    _, distortion = distortion_parameters(view)
                    state = initial_calibration_state(view, calibration, view_intrinsics(view, calibration), distortion)
                store_initial_calibration(view, seed, state)
            data.show_preview = True
            if context.scene.camera:
                context.scene.camera.pinsolver_data.show_overlays = True
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as error:
            data.message = str(error)
            self.report({'WARNING'}, data.message)
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


def _animated(id_block):
    from .. import action_fcurves_for_datablock
    animation = id_block.animation_data
    return bool(animation and (animation.drivers or animation.nla_tracks or
                               any(len(fc.keyframe_points) for fc in action_fcurves_for_datablock(id_block))))


def validate_calibration(data, views=None):
    views = tuple(enabled_views(data) if views is None else views)
    for view in views:
        clip = view_clip(view)
        if clip and clip.tracking.camera.distortion_model != 'POLYNOMIAL':
            raise ValueError('%s: unsupported distortion model %s; use a Polynomial Movie Clip background' %
                             (view.name, clip.tracking.camera.distortion_model))
    enabled = [v for v in views if v.estimate_focal or v.estimate_distortion or v.estimate_center]
    if not enabled:
        return
    if len(enabled_views(data)) < 3:
        raise ValueError('Lens estimation requires at least 3 Views')
    camera_objects = [obj for obj in bpy.data.objects if obj.type == 'CAMERA']
    for view in enabled:
        camera = view.camera
        if view.estimate_focal or view.estimate_center:
            if not camera.data.is_editable or _animated(camera.data):
                raise ValueError('%s: focal/optical center estimation needs editable, unanimated camera data' % view.name)
            owners = [obj for obj in camera_objects if obj.data == camera.data]
            if len(owners) != 1:
                raise ValueError('%s: make camera data single-user for independent calibration' % view.name)
        clip = view_clip(view)
        if view.estimate_distortion and (not clip or clip.tracking.camera.distortion_model != 'POLYNOMIAL'):
            raise ValueError('%s: distortion estimation needs a Polynomial Movie Clip background' % view.name)
        if clip and (view.estimate_distortion or ((view.estimate_focal or view.estimate_center) and layout_clip(view))):
            if not clip.is_editable or _animated(clip):
                raise ValueError('%s: estimation needs an editable, unanimated Clip' % view.name)


def camera_uses_clip(camera, clip):
    return (camera.pinsolver_data.target_clip == clip or
            any(bg.source == 'MOVIE_CLIP' and bg.clip == clip for bg in camera.data.background_images) or
            any(c.type == 'CAMERA_SOLVER' and (c.clip == clip if not c.use_active_clip else
                any(scene.active_clip == clip for scene in camera.users_scene)) for c in camera.constraints))


def direct_calibration_clips(views):
    common = {}
    candidates = {}
    for view in views:
        clip = layout_clip(view)
        if clip is None:
            continue
        is_output = calibration_source_clip(clip) != clip
        if view.id_data.pinsolver_reconstruction.share_clip_calibration or is_output:
            candidates.setdefault(clip, []).append(view)
        source = calibration_source_clip(clip)
        if view.id_data.pinsolver_reconstruction.share_clip_calibration and source != clip:
            candidates.setdefault(source, []).append(view)
    for clip, members in candidates.items():
        key = view_lens_group(members[0])
        if not clip.is_editable or _animated(clip):
            continue
        if len(members) > 1 and (not key or any(view_lens_group(v) != key for v in members)):
            continue
        cameras = {v.camera for v in members}
        if any(obj.type == 'CAMERA' and obj not in cameras and camera_uses_clip(obj, clip) for obj in bpy.data.objects):
            continue
        reference = members[0]
        if all(np.allclose(v.estimated_intrinsics, reference.estimated_intrinsics, rtol=1e-6, atol=.001) and
               np.allclose(v.estimated_distortion, reference.estimated_distortion, rtol=1e-6, atol=1e-6) for v in members):
            common[clip] = reference
    return common


def needs_calibration_clip_copy(view):
    clip = layout_clip(view)
    if clip is None:
        return False
    matrix, _ = distortion_parameters(view)
    sampled = np.array(view.sampled_intrinsics).reshape(3, 3)
    mismatch = not np.allclose(matrix, sampled, rtol=1e-5, atol=.01)
    writing = view.estimate_focal or view.estimate_center or view.estimate_distortion
    if not view.id_data.pinsolver_reconstruction.share_clip_calibration and calibration_source_clip(clip) == clip:
        return writing or mismatch
    shared = writing and any(obj.type == 'CAMERA' and obj != view.camera and camera_uses_clip(obj, clip)
                             for obj in bpy.data.objects)
    return mismatch or shared


def isolate_calibration_clip(view, isolated):
    clip = layout_clip(view)
    sampled = np.array(view.sampled_intrinsics).reshape(3, 3)
    settings = view.camera.pinsolver_data
    source = background_source(view)
    backgrounds = [(bg, bg.clip, bg.use_camera_clip) for bg in view.camera.data.background_images
                   if bg.source == 'MOVIE_CLIP' and ((not bg.use_camera_clip and bg.clip == clip) or
                       (bg.use_camera_clip and source == clip))]
    if backgrounds and any(obj.type == 'CAMERA' and obj != view.camera and obj.data == view.camera.data for obj in bpy.data.objects):
        raise ValueError('%s: make camera data single-user for independent Clip calibration' % view.name)
    duplicate = clip.copy()
    duplicate.name = '%s - %s Calibration' % (clip.name, view.camera.name)
    duplicate['pinsolver_calibration_source'] = calibration_source_clip(clip)
    isolated.append((settings, settings.target_clip, backgrounds, duplicate))
    lens = duplicate.tracking.camera
    lens.focal_length_pixels = float(sampled[0, 0])
    lens.pixel_aspect = float(sampled[1, 1]/sampled[0, 0])
    lens.principal_point_pixels = (sampled[0, 2], view_size(view)[1]-sampled[1, 2])
    settings.target_clip = duplicate
    for bg, _, _ in backgrounds:
        bg.use_camera_clip = False
        bg.clip = duplicate


def optical_updates(views, common=None):
    common = {} if common is None else common
    updates = []
    for view in views:
        clip = layout_clip(view)
        calibration = view.camera.data
        if not _animated(calibration):
            values = display_camera_optics(view,np.array(view.estimated_intrinsics).reshape(3,3))
            fields = ('lens','shift_x','shift_y')
            changed = [(calibration,field,value) for field,value in zip(fields,values)
                       if not np.isclose(getattr(calibration,field),value,rtol=1e-7,atol=1e-7)]
            if changed and (not calibration.is_editable or any(obj.type == 'CAMERA' and obj != view.camera and
                                                              obj.data == calibration for obj in bpy.data.objects)):
                raise ValueError('%s: display calibration needs editable, single-user camera data' % view.name)
            updates.extend(changed)
        if view.estimate_focal:
            if clip and clip not in common:
                ratio = view.estimated_intrinsics[0]/view.sampled_intrinsics[0]
                updates.append((clip.tracking.camera, 'focal_length', clip.tracking.camera.focal_length*ratio))
        if view.estimate_distortion and clip not in common:
            for field, index in (('k1', 0), ('k2', 1), ('k3', 4)):
                updates.append((clip.tracking.camera, field, view.estimated_distortion[index]))
        if view.estimate_center:
            width, height = view_size(view)
            cx, cy = view.estimated_intrinsics[2], view.estimated_intrinsics[5]
            if clip and clip not in common:
                updates.append((clip.tracking.camera, 'principal_point_pixels', (cx, height-cy)))
    for clip, view in common.items():
        lens = clip.tracking.camera
        matrix = view.estimated_intrinsics
        updates.extend(((lens, 'focal_length_pixels', matrix[0]),
                        (lens, 'pixel_aspect', matrix[4]/matrix[0]),
                        (lens, 'principal_point_pixels', (matrix[2], view_size(view)[1]-matrix[5]))))
        if lens.distortion_model == 'POLYNOMIAL':
            for field, index in (('k1', 0), ('k2', 1), ('k3', 4)):
                updates.append((lens, field, view.estimated_distortion[index]))
    for owner, field, value in updates:
        prop = owner.bl_rna.properties[field]
        if not np.isfinite(value).all() or not np.all((np.asarray(value) >= prop.hard_min) & (np.asarray(value) <= prop.hard_max)):
            raise ValueError('Estimated %s is outside Blender supported limits' % field)
    return updates


def scale_reference_feature(data):
    if not result_ready(data):
        raise ValueError('Solve Reconstruction again after changing inputs')
    reference_view = next((v for v in data.views if v.camera == data.world_reference), None)
    if reference_view is None or data.world_reference is None:
        raise ValueError('Choose a registered World Reference camera first')
    matches = [p for p in data.pins if p.name == data.scale_reconstructed_pin]
    if len(matches) != 1 or not matches[0].reconstructed:
        raise ValueError('Choose one uniquely named, reconstructed Pin')
    pin = matches[0]
    obs = observation(pin, reference_view.uid)
    if obs is None or not obs.enabled or not obs.accepted:
        raise ValueError('The reconstructed Pin needs an accepted placement in the World Reference View')
    return reference_view,pin,obs


def scale_from_scene_point(context, data):
    reference_view,pin,_ = scale_reference_feature(data)
    if not data.scale_point_valid:
        raise ValueError('Pick or enter the matching scene point first')
    data.world_reference.update_tag()
    with at_reference_frame(context, reference_view.reference_frame):
        if not _matrix_close(_unscaled_matrix(data.world_reference, context), camera_matrix(data, reference_view)):
            raise ValueError('World Reference moved; use Update World Reference')
        known = np.array(data.scale_point, dtype=float)
        camera_center = np.array(_unscaled_matrix(data.world_reference, context).translation)
    reconstructed_distance = np.linalg.norm(np.array(pin.position) - np.array(reference_view.center))
    known_distance = np.linalg.norm(known - camera_center)
    if (not np.isfinite(known_distance) or not np.isfinite(reconstructed_distance) or
            known_distance <= 1e-8 or reconstructed_distance <= 1e-8):
        raise ValueError('Scale reference distances must be finite and nonzero')
    scale = float(known_distance / reconstructed_distance)
    prop = data.bl_rna.properties['scale']
    if not prop.hard_min <= scale <= prop.hard_max:
        raise ValueError('Scale reference is outside the supported Scale range')
    return scale


class PINSOLVER_OT_reconstruction_scale(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_scale'
    bl_label = 'Set Scale from Point'
    bl_description = ('Set reconstruction scale from a Pin and its matching scene point, using the World Reference '
                      'camera at its Reference Frame as the fixed origin')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        try:
            scale = scale_from_scene_point(context, data)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        data.scale = scale
        _redraw(context)
        self.report({'INFO'}, 'Scale set to %.6g from scene point' % scale)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_scale_point(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_scale_point'
    bl_label = 'Set Scale Reference Point'
    bl_options = {'REGISTER','UNDO'}
    action: EnumProperty(items=(('CURSOR','Use 3D Cursor','Copy the 3D Cursor world position'),
                               ('RAYCAST','Raycast','Raycast the selected reconstructed Pin from the World Reference camera')),
                         default='CURSOR',options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return ('Copy the 3D Cursor position without changing Scale' if properties.action == 'CURSOR' else
                'Raycast this reconstructed Pin at the World Reference frame; store a scene point without changing Scale')

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        try:
            if self.action == 'CURSOR':
                point = context.scene.cursor.location.copy()
            else:
                from .. import raycast_calibrated_camera
                view,_,obs = scale_reference_feature(data)
                with at_reference_frame(context,view.reference_frame):
                    pose = _unscaled_matrix(view.camera,context)
                    if not _matrix_close(pose,camera_matrix(data,view)):
                        raise ValueError('World Reference moved; use Update World Reference')
                    matrix = np.array(view.estimated_intrinsics).reshape(3,3)
                    distortion = np.array(view.estimated_distortion)
                    width,height = view_size(view)
                    hit,point = raycast_calibrated_camera(context,view.camera,pose,matrix,distortion,width,height,Vector(obs.uv))
                    if not hit:
                        raise ValueError('No visible depth or mesh surface along the reference Pin ray')
            if not np.isfinite(point).all():
                raise ValueError('Scale point must be finite')
        except (ValueError,RuntimeError) as error:
            self.report({'WARNING'},str(error))
            return {'CANCELLED'}
        data.scale_point = point
        _redraw(context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_scale_pick(bpy.types.Operator):
    bl_idname = 'view3d.pinsolver_reconstruction_scale_pick'
    bl_label = 'Pick Scale Reference Point'
    bl_description = 'Pick a scene surface in any 3D View; Alt snaps to vertices or visible point-cloud samples'
    bl_options = {'REGISTER','UNDO','BLOCKING'}

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and context.window is not None and context.area is not None and
                context.area.type == 'VIEW_3D' and _editor is None and _placement_editor is None and _ground_picker is None)

    def close(self):
        global _scale_picker
        from .. import clear_pick_radius_overlay
        if getattr(self,'request',None) is not None:
            self.request.cancel()
            self.request = None
        if getattr(self,'timer',None) is not None:
            try:
                self.manager.event_timer_remove(self.timer)
            except (ReferenceError,RuntimeError):
                pass
            self.timer = None
        magnifier.clear('RECON_SCALE')
        clear_pick_radius_overlay()
        if _scale_picker is self:
            _scale_picker = None
        try:
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass

    def invoke(self, context, event):
        global _scale_picker
        if _scale_picker is not None:
            same_scene = _scale_picker.scene == context.scene
            _scale_picker.close()
            if same_scene:
                return {'CANCELLED'}
        if not context.area or context.area.type != 'VIEW_3D':
            return {'CANCELLED'}
        self.scene,self.window,self.workspace = context.scene,context.window,context.workspace
        self.area,self.space = context.area,context.space_data
        self.manager,self.request = context.window_manager,None
        self.timer = self.manager.event_timer_add(.03,window=context.window)
        _scale_picker = self
        self.workspace.status_text_set('LMB: Pick Scene Point | Alt: Snap | Esc/RMB: Cancel')
        self.manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self.close()

    def finish_point(self, context, point):
        if point is None or not np.isfinite(point).all():
            self.report({'WARNING'},'No visible depth or mesh surface at the pick position')
            return {'RUNNING_MODAL'}
        self.scene.pinsolver_reconstruction.scale_point = point
        self.close()
        _redraw(context)
        return {'FINISHED'}

    def modal(self, context, event):
        from bpy_extras.view3d_utils import region_2d_to_origin_3d,region_2d_to_vector_3d
        from .. import safe_ray_cast,pointcloud,depth_pick,update_pick_radius_overlay
        if _scale_picker is not self:
            return {'FINISHED'}
        if (context.scene != self.scene or context.window != self.window or
                (self.scene.camera and self.scene.camera.pinsolver_data.ui_mode != 'RECONSTRUCTION')):
            self.close()
            return {'CANCELLED'}
        if event.type in {'ESC','RIGHTMOUSE'} and event.value == 'PRESS':
            self.close()
            return {'CANCELLED'}
        if self.request is not None:
            if event.type != 'TIMER':
                return {'RUNNING_MODAL'}
            if not self.request.done and not self.request.timed_out:
                return {'RUNNING_MODAL'}
            request,self.request = self.request,None
            point = Vector(request.point) if request.point is not None else None
            request.cancel()
            if (self.pick_frame != (self.scene.frame_current,self.scene.frame_subframe) or
                    self.area.type != 'VIEW_3D' or self.space.region_3d.perspective_matrix != self.pick_matrix):
                self.report({'WARNING'},'View or frame changed during picking; pick again')
                return {'RUNNING_MODAL'}
            mesh = self.mesh_point
            if point is None or (mesh is not None and (mesh-self.origin).dot(self.direction) <=
                                 (point-self.origin).dot(self.direction)+1e-5):
                point = mesh
                if mesh is not None and self.snap:
                    with context.temp_override(area=self.area,region=self.pick_region):
                        hit,snapped = safe_ray_cast(context,self.origin,self.direction,snap_to_vertex=True,include_points=False)
                        point = snapped if hit else None
            return self.finish_point(context,point)
        for area in self.window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            if any(r.type in {'UI','TOOLS','HEADER','TOOL_HEADER'} and r.width > 1 and
                   r.x <= event.mouse_x < r.x+r.width and r.y <= event.mouse_y < r.y+r.height for r in area.regions):
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW' and
                           r.x <= event.mouse_x < r.x+r.width and r.y <= event.mouse_y < r.y+r.height),None)
            if region is None:
                continue
            self.area,self.space = area,area.spaces.active
            with context.temp_override(area=area,region=region):
                magnifier.update(context,event,'RECON_SCALE',area)
                if update_pick_radius_overlay(context,event):
                    return {'RUNNING_MODAL'}
                if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
                    return {'PASS_THROUGH'}
                x,y = event.mouse_x-region.x,event.mouse_y-region.y
                rv3d = self.space.region_3d
                self.origin = region_2d_to_origin_3d(region,rv3d,(x,y))
                self.direction = region_2d_to_vector_3d(region,rv3d,(x,y)).normalized()
                self.snap = event.alt or self.scene.pinsolver_settings.force_vertex_snap
                hit,point = safe_ray_cast(context,self.origin,self.direction,include_points=False)
                if pointcloud.has_points(context):
                    self.mesh_point = point if hit else None
                    self.pick_frame = self.scene.frame_current,self.scene.frame_subframe
                    self.pick_matrix,self.pick_region = rv3d.perspective_matrix.copy(),region
                    self.request = depth_pick.Request(region,self.scene,x,y,
                        self.scene.pinsolver_settings.pointcloud_circle_radius,self.snap,True)
                    area.tag_redraw()
                    return {'RUNNING_MODAL'}
                if hit and self.snap:
                    hit,point = safe_ray_cast(context,self.origin,self.direction,snap_to_vertex=True,include_points=False)
                return self.finish_point(context,point if hit else None)
        magnifier.clear('RECON_SCALE')
        return {'PASS_THROUGH'}


def validate_apply(context, data, views):
    cameras = [view.camera for view in views]
    if any(camera is None or camera.name not in context.scene.objects for camera in cameras):
        raise ValueError('A registered camera was removed from this scene')
    if len(set(cameras)) != len(cameras):
        raise ValueError('Register each camera only once')
    for view in views:
        camera = view.camera
        if not camera.is_editable or not camera.data.is_editable:
            raise ValueError('%s is read-only' % camera.name)
        if camera == data.world_reference and reference_locked(data):
            continue
        current = camera.parent if view.solve_target == 'PARENT' else camera
        if current is None:
            raise ValueError('%s needs a parent for Parent alignment' % camera.name)
        if not current.is_editable:
            raise ValueError('%s is read-only' % current.name)
        for other in bpy.data.objects:
            if other.type != 'CAMERA' or (other in {v.camera for v in views} and not (other == data.world_reference and reference_locked(data))) or other == camera:
                continue
            ancestor = other
            while ancestor:
                if ancestor == current:
                    raise ValueError('Alignment would move another camera (%s); use a separate alignment parent' % other.name)
                ancestor = ancestor.parent
        while current:
            if current.constraints or _animated(current):
                raise ValueError('%s has animation or constraints; no cameras were changed' % current.name)
            if current.parent:
                scale = current.parent.matrix_world.to_scale()
                if (current.parent_type != 'OBJECT' or min(scale) <= 0 or
                        max(scale) - min(scale) > 1e-5 or current.parent.matrix_world.determinant() < 0):
                    raise ValueError('%s has an unsupported parent transform' % current.name)
            current = current.parent
        if view.solve_target == 'CAMERA' and _animated(camera.data):
            raise ValueError('%s has animated camera data; no cameras were changed' % camera.name)


def _matrix_close(actual, expected):
    linear = max(abs(actual[i][j]-expected[i][j]) for i in range(3) for j in range(3))
    tolerance = 1e-5 + 2e-7 * max(abs(value) for value in expected.translation)
    return linear < 2e-5 and (actual.translation-expected.translation).length < tolerance


def alignment_plan(context, data, views):
    validate_apply(context, data, views)
    validate_calibration(data, views)
    if reference_locked(data):
        reference = next(v for v in data.views if v.camera == data.world_reference)
        with at_reference_frame(context, reference.reference_frame):
            if not _matrix_close(_unscaled_matrix(reference.camera, context), camera_matrix(data, reference)):
                raise ValueError('World Reference moved; use Update World Reference')
    plan = {}
    for view in views:
        with at_reference_frame(context, view.reference_frame):
            camera = view.camera.evaluated_get(context.evaluated_depsgraph_get())
            if not np.allclose(view_intrinsics(view, camera.data).ravel(), view.sampled_intrinsics, rtol=1e-6, atol=1e-5):
                raise ValueError('%s calibration changed at its reference frame; solve again' % view.name)
            desired = camera_matrix(data, view)
            if view.camera == data.world_reference and reference_locked(data):
                if not _matrix_close(_unscaled_matrix(view.camera, context), desired):
                    raise ValueError('World Reference moved; use Update World Reference')
                continue
            old_world = camera.matrix_world.copy()
            desired = Matrix.LocRotScale(desired.translation, desired.to_quaternion(), old_world.to_scale())
            target = view.camera
            if view.solve_target == 'PARENT':
                target = view.camera.parent
                parent_world = target.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.copy()
                local = parent_world.inverted() @ old_world
                desired = desired @ local.inverted()
            if target in plan and not _matrix_close(plan[target], desired):
                raise ValueError('Views need different transforms for the same parent; use separate alignment parents')
            plan[target] = desired
    return plan


def store_view_format(view):
    profile = view.camera.pinsolver_reconstruction_format
    profile.enabled = True
    # Layout retains its full-image format independently of Reconstruct navigation.
    profile.follow_clip_format = bool(layout_clip(view))
    profile.width, profile.height = view_size(view)
    profile.pixel_aspect = view_pixel_aspect(view)


def verify_view_optics(context, view):
    with at_reference_frame(context, view.reference_frame):
        evaluated = view.camera.evaluated_get(context.evaluated_depsgraph_get())
        clip_matrix, distortion = distortion_parameters(view)
        expected_intrinsics = np.array(view.estimated_intrinsics).reshape(3, 3)
        if (not np.allclose(view_intrinsics(view, evaluated.data).ravel(), view.estimated_intrinsics,
                                rtol=1e-6, atol=1e-5) or
                not np.allclose(distortion, view.estimated_distortion, rtol=1e-6, atol=1e-6) or
                (layout_clip(view) and not np.allclose(clip_matrix, expected_intrinsics, rtol=1e-5, atol=.01))):
            raise ValueError('%s does not match the solved calibration' % view.name)


def verify_view_pose(context, data, view):
    verify_view_optics(context, view)
    with at_reference_frame(context, view.reference_frame):
        if not _matrix_close(_unscaled_matrix(view.camera, context), camera_matrix(data, view)):
            raise ValueError('%s does not match the solved pose/calibration' % view.name)


def verify_render_projection(context, view):
    with at_reference_frame(context,view.reference_frame):
        calibration = view.camera.evaluated_get(context.evaluated_depsgraph_get()).data
        render = context.scene.render
        width,height = render.resolution_x,render.resolution_y
        aspect = render.pixel_aspect_x/render.pixel_aspect_y
        fx,fy,sx,sy = projection_factors(calibration,width,height,aspect)
        actual = np.array(((fx*calibration.lens,0.,width/2.-calibration.shift_x*sx),
                           (0.,fy*calibration.lens,height/2.+calibration.shift_y*sy),(0.,0.,1.)))
        iw,ih = view_size(view)
        x,y,w,h = image_frame(view,(width,height,aspect))
        mapping = np.array(((w*width/iw,0.,x*width),(0.,h*height/ih,(1-y-h)*height),(0.,0.,1.)))
        expected = mapping @ np.array(view.estimated_intrinsics).reshape(3,3)
        if not np.allclose(actual,expected,rtol=1e-6,atol=.01):
            raise ValueError('%s render camera does not match the solved image projection' % view.name)


def prepare_layout_transfer(context, data, view):
    camera = view.camera
    target = camera.pinsolver_data
    profile = camera.pinsolver_reconstruction_format
    owners = ((target,('ui_mode','solve_mode','target_clip','calib_focal_length','calib_optical_center',
                      'calib_k1','calib_k2','calib_k3')),
              (profile,('enabled','follow_clip_format','width','height','pixel_aspect')),
              (context.scene,('camera',)),
              (context.scene.render,('resolution_x','resolution_y','pixel_aspect_x','pixel_aspect_y')),
              (data,('format_session_active','previous_render_format','last_render_format')),
              (camera.data,('lens','shift_x','shift_y')),
              (view,('source_camera_optics','displayed_camera_optics','optics_camera_data','display_compensated')))
    snapshots = [(owner,field,tuple(getattr(owner,field)) if getattr(owner.bl_rna.properties[field],'is_array',False)
                  else getattr(owner,field)) for owner,fields in owners for field in fields]
    try:
        restore_view_optics(view)
        target.ui_mode,target.solve_mode = 'LAYOUT',view.solve_target
        target.target_clip = layout_clip(view)
        target.calib_focal_length = target.calib_optical_center = False
        target.calib_k1 = target.calib_k2 = target.calib_k3 = False
        store_view_format(view)
        context.scene.camera = camera
        sync_camera_format(context.scene,force=True)
        context.view_layer.update()
        verify_render_projection(context,view)
    except (ValueError,RuntimeError):
        for owner,field,value in reversed(snapshots):
            current = tuple(getattr(owner,field)) if getattr(owner.bl_rna.properties[field],'is_array',False) else getattr(owner,field)
            if current != value:
                setattr(owner,field,value)
        _format_cameras[context.scene.as_pointer()] = _format_key(context.scene)
        context.view_layer.update()
        raise


def enable_clip_undistort(context, views, snapshots=None):
    snapshots = [] if snapshots is None else snapshots
    clips = {view_clip(v) for v in views} - {None}
    for view in views:
        bg = background(view)
        if bg and bg.source == 'MOVIE_CLIP' and background_source(view):
            snapshots.append((bg.clip_user, bg.clip_user.use_render_undistorted))
            bg.clip_user.use_render_undistorted = True
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            for space in area.spaces:
                if space.type == 'CLIP_EDITOR' and space.clip in clips:
                    snapshots.append((space.clip_user, space.clip_user.use_render_undistorted))
                    space.clip_user.use_render_undistorted = True
    return snapshots


def apply_alignment(context, data, views):
    from .. import set_world_matrix_continuous
    views = tuple(views)
    plan = alignment_plan(context, data, views)
    common = direct_calibration_clips(views)
    to_isolate = [view for view in views if layout_clip(view) not in common and needs_calibration_clip_copy(view)]
    fields = ('location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle', 'scale',
              'delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale')
    snapshots = {target: {name: tuple(getattr(target, name)) for name in fields} for target in plan}
    optical_snapshots, isolated, display_snapshots = [], [], []
    cache_snapshots = [(v,tuple(v.source_camera_optics),tuple(v.displayed_camera_optics),
                        v.optics_camera_data,v.display_compensated) for v in views]
    other_samples = []
    for other in context.scene.objects:
        if other.type != 'CAMERA' or other in {v.camera for v in views}:
            continue
        frames = {context.scene.frame_current}
        frames.update(v.reference_frame for v in data.views if v.camera == other)
        for frame in sorted(frames):
            with at_reference_frame(context, frame):
                matrix = other.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.copy()
                other_samples.append((other, frame, matrix))
    def parent_depth(target):
        return 0 if target.parent is None else 1 + parent_depth(target.parent)
    try:
        for view in to_isolate:
            isolate_calibration_clip(view, isolated)
        updates = optical_updates(views, common)
        for view in views:
            if not _animated(view.camera.data):
                matrix = np.array(view.estimated_intrinsics).reshape(3,3)
                remember_display_optics(view,matrix,display_camera_optics(view,matrix))
        optical_snapshots = [(owner, field, tuple(getattr(owner, field)) if owner.bl_rna.properties[field].is_array
                              else getattr(owner, field)) for owner, field, value in updates]
        for owner, field, value in updates:
            setattr(owner, field, value)
            owner.id_data.update_tag()
        for target in sorted(plan, key=parent_depth):
            set_world_matrix_continuous(target, plan[target])
        context.view_layer.update()
        for view in views:
            verify_view_pose(context, data, view)
        for other, frame, matrix in other_samples:
            with at_reference_frame(context, frame):
                actual = other.evaluated_get(context.evaluated_depsgraph_get()).matrix_world
                if not _matrix_close(actual, matrix):
                    raise ValueError('Alignment would move another camera (%s); alignment was restored' % other.name)
        enable_clip_undistort(context, views, display_snapshots)
    except Exception:
        for owner, enabled in reversed(display_snapshots):
            owner.use_render_undistorted = enabled
        for owner, field, value in optical_snapshots:
            setattr(owner, field, value)
            owner.id_data.update_tag()
        for target in sorted(snapshots, key=parent_depth):
            for name, value in snapshots[target].items():
                setattr(target, name, value)
        for settings, old_clip, backgrounds, duplicate in reversed(isolated):
            settings.target_clip = old_clip
            for bg, old_source, use_camera_clip in backgrounds:
                bg.clip, bg.use_camera_clip = old_source, use_camera_clip
            bpy.data.movieclips.remove(duplicate)
        for view,original,displayed,calibration,compensated in cache_snapshots:
            view.source_camera_optics,view.displayed_camera_optics = original,displayed
            view.optics_camera_data,view.display_compensated = calibration,compensated
        context.view_layer.update()
        raise
    return ({owner.id_data for owner, _, _ in updates if isinstance(owner.id_data, bpy.types.MovieClip)} |
            {duplicate for _, _, _, duplicate in isolated})


def commit_alignment(context, data):
    updated_clips = apply_alignment(context, data, enabled_views(data))
    for view in enabled_views(data):
        view.sampled_intrinsics = view.estimated_intrinsics
        view.sampled_distortion = view.estimated_distortion
        store_view_format(view)
    data.signature = input_signature(data)
    data.camera_application = placement_signature(data)
    restore_preview_display()
    return updated_clips


class PINSOLVER_OT_reconstruction_apply_transform(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_apply_transform'
    bl_label = 'Apply Transform'
    bl_description = 'Keep the current placement and reset reconstruction Scale to 1 and Location/Rotation to 0; does not apply object transforms'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if not result_ready(data):
            return {'CANCELLED'}
        try:
            if camera_preview_needed(data):
                commit_alignment(context, data)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        anchor = _anchor(data) @ _flip
        scale = data.scale
        data.applied_scale *= scale
        for view in data.views:
            view.center = Vector(view.center)*scale
        for pin in data.pins:
            if pin.reconstructed:
                pin.position = Vector(pin.position)*scale
        data.anchor = tuple(value for row in anchor for value in row)
        data.scale = 1.
        data.offset_location = data.offset_rotation = (0., 0., 0.)
        data.camera_application = placement_signature(data)
        _redraw(context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_apply_cameras(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_apply_cameras'
    bl_label = 'Apply Cameras'
    bl_description = 'Apply solved poses and enabled optics to all registered cameras/parents; keep modes and Pins unchanged'
    bl_options = {'INTERNAL', 'UNDO'}

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if not result_ready(data):
            self.report({'WARNING'}, 'Solve Reconstruction again after changing inputs')
            return {'CANCELLED'}
        try:
            updated_clips = commit_alignment(context, data)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        data.message = 'Applied %d cameras' % len(enabled_views(data))
        if updated_clips:
            source_count = sum(calibration_source_clip(clip) == clip for clip in updated_clips)
            data.message += ' | Clip settings: %d source, %d calibration' % (source_count, len(updated_clips)-source_count)
        self.report({'INFO'}, data.message)
        _redraw(context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_layout(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_layout'
    bl_label = 'Send to Layout'
    bl_description = 'Send matching 2D/3D Pins for the selected camera to Layout without moving it'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        view = active_view(data)
        if view is None or not view.enabled or not result_ready(data):
            self.report({'WARNING'}, 'Solve Reconstruction again after changing inputs')
            return {'CANCELLED'}
        try:
            camera = view.camera
            if not camera.is_editable:
                raise ValueError('%s is read-only' % camera.name)
            if view.solve_target == 'PARENT' and camera.parent is None:
                raise ValueError('%s: alignment Parent is missing; restore a Parent or choose Camera alignment and solve again before sending to Layout' % camera.name)
            if camera != data.world_reference and any(
                    pin.get('reconstruction_view_id') != view.uid for pin in camera.pinsolver_data.layout_pins):
                raise ValueError('%s already has unrelated Layout Pins' % camera.name)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        try:
            verify_view_pose(context, data, view)
            if not np.allclose(image_frame(view), (0., 0., 1., 1.), rtol=0., atol=1e-6):
                self.report({'WARNING'}, 'Layout requires a full-image camera frame. Match the render aspect and pixel aspect to the source image before sending to Layout')
                return {'CANCELLED'}
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, '%s. Solve or finish Placement before sending to Layout' % error)
            return {'CANCELLED'}
        from .. import clear_pins_with_animation, remove_pin_with_animation
        camera = view.camera
        target = camera.pinsolver_data
        try:
            prepare_layout_transfer(context,data,view)
        except (ValueError,RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        if camera == data.world_reference:
            for i in reversed(range(len(target.layout_pins))):
                if target.layout_pins[i].get('reconstruction_view_id') == view.uid:
                    remove_pin_with_animation(target.layout_pins, i)
        else:
            clear_pins_with_animation(target.layout_pins)
        existing_names = {item.name for item in target.layout_pins}
        for pin in data.pins:
            obs = observation(pin, view.uid)
            if not pin.reconstructed or obs is None or not obs.enabled or not obs.accepted:
                continue
            item = target.layout_pins.add()
            item.name, item.pos_2d, item.pos_3d = pin.name, obs.uv, world_point(data, pin)
            suffix = 1
            while item.name in existing_names:
                item.name = '%s.%03d' % (pin.name, suffix)
                suffix += 1
            existing_names.add(item.name)
            item.has_valid_3d = item.use_initial = item.use_tweak = True
            item.color = (*pin.color, 1)
            item.weight = 0
            item['reconstruction_view_id'] = view.uid
        view.camera.pinsolver_data.show_overlays = True
        view.sampled_intrinsics = view.estimated_intrinsics
        view.sampled_distortion = view.estimated_distortion
        data.signature = input_signature(data)
        restore_preview_display()
        data.message = 'Sent %s to Layout' % view.camera.name
        self.report({'INFO'}, data.message)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_points(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_points'
    bl_label = 'Create / Update 3D Points'
    bl_description = 'Create named Empty objects for reconstructed Pins, independent of camera application and Layout transfer'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if not result_ready(data):
            return {'CANCELLED'}
        if not data.uid:
            data.uid = uuid.uuid4().hex
        owned = [obj for obj in context.scene.objects if obj.get('pinsolver_reconstruction_owner') == data.uid]
        roots = [obj for obj in context.scene.objects if obj.get('pinsolver_reconstruction_root') == data.uid]
        if len(roots) > 1 or any(not obj.is_editable or len(obj.users_scene) > 1 for obj in owned+roots):
            self.report({'WARNING'}, 'Generated points must be editable and local to this scene')
            return {'CANCELLED'}
        points = {p.uid: p for p in data.pins if p.enabled and p.reconstructed}
        existing = {obj.get('pinsolver_reconstruction_point'): obj for obj in owned}
        collection = camera_collection(context)
        root = roots[0] if roots else bpy.data.objects.new('Reconstruction Points', None)
        if not roots:
            collection.objects.link(root)
            root['pinsolver_reconstruction_root'] = data.uid
            root.empty_display_type = 'PLAIN_AXES'
            root.empty_display_size = .1*data.scale
        context.view_layer.update()
        for uid, pin in points.items():
            obj = existing.get(uid)
            if obj is None:
                obj = bpy.data.objects.new(pin.name, None)
                collection.objects.link(obj)
                obj['pinsolver_reconstruction_owner'] = data.uid
                obj['pinsolver_reconstruction_point'] = uid
            obj.name = pin.name
            matrix = obj.matrix_world.copy()
            matrix.translation = world_point(data, pin)
            obj.parent = root
            obj.matrix_world = matrix
            obj.empty_display_type = 'PLAIN_AXES'
            obj.empty_display_size = .015*data.scale
            obj.color = (*pin.color, 1.)
        for obj in owned:
            if obj.get('pinsolver_reconstruction_point') not in points:
                bpy.data.objects.remove(obj, do_unlink=True)
        self.report({'INFO'}, 'Created/updated %d 3D points' % len(points))
        context.view_layer.update()
        _redraw(context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_ground(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_ground'
    bl_label = 'Align Ground'
    bl_description = 'Level the plane through three Pins with minimal rotation, keeping the current camera XY; move ground to Z=0 or Cursor height'
    bl_options = {'REGISTER', 'UNDO'}
    flip: BoolProperty(default=False, options={'SKIP_SAVE'})

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if not result_ready(data):
            return {'CANCELLED'}
        previous_offsets = tuple(data.offset_location), tuple(data.offset_rotation)
        try:
            displayed = viewport_camera(context)
            views = enabled_views(data)
            reference = next((v for v in views if v.camera == displayed or
                (displayed and v.uid == displayed.get('pinsolver_preview_view'))), None)
            if reference is None:
                selected = active_view(data)
                reference = selected if selected in views else views[0]
            height = context.scene.cursor.location.z if data.ground_to_cursor else 0.
            set_placement_frame(data, ground_frame(data, height, camera_matrix(data, reference), self.flip))
            commit_alignment(context, data)
        except (ValueError, RuntimeError) as error:
            data.offset_location, data.offset_rotation = previous_offsets
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_reference(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_reference'
    bl_label = 'Update World Reference'
    bl_description = 'Refresh the world placement from this camera at its reference frame without re-solving geometry'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        if not data.world_reference or not result_ready(data):
            self.report({'WARNING'}, 'Choose an enabled World Reference with a current reconstruction')
            return {'CANCELLED'}
        refresh_reference(data, context, align=True)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_placement(bpy.types.Operator):
    bl_idname = 'view3d.pinsolver_reconstruction_placement'
    bl_label = 'Adjust Placement'
    bl_description = 'Move, rotate or uniformly scale about the chosen pivot; finish to apply cameras, Esc to revert'
    bl_options = {'REGISTER', 'UNDO'}
    revert: BoolProperty(default=False, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.scene is not None and _editor is None and _ground_picker is None and _scale_picker is None and context.mode == 'OBJECT'

    def update(self):
        data = self.scene.pinsolver_reconstruction
        self.updating = True
        try:
            self.view_layer.update()
            sizes = self.control.scale
            if min(sizes) <= 0:
                raise ValueError('Placement scale must stay positive')
            factor = float(np.prod(sizes))**(1/3)
            prop = data.bl_rna.properties['scale']
            scale = min(prop.hard_max, max(prop.hard_min, self.initial_scale*factor))
            self.control.scale = (scale/self.initial_scale,)*3
            self.view_layer.update()
            delta = self.control.matrix_world @ Matrix.Translation(-self.pivot)
            set_placement_frame(data, delta @ self.initial_frame)
            data.scale = scale
            self.update_preview_camera()
        finally:
            self.updating = False

    def change_pivot(self):
        self.update()
        data = self.scene.pinsolver_reconstruction
        if data.placement_pivot == 'PIN':
            if data.pin_index >= len(data.pins) or not data.pins[data.pin_index].reconstructed:
                raise ValueError('Choose a reconstructed Pin for the pivot')
            pivot = world_point(data, data.pins[data.pin_index])
        else:
            pivot = self.scene.cursor.location.copy() if data.placement_pivot == 'CURSOR' else Vector((0, 0, 0))
        self.pivot, self.initial_frame = pivot.copy(), _anchor(data)
        self.initial_scale = data.scale
        self.control.matrix_world = Matrix.Translation(pivot)
        self.pivot_mode = data.placement_pivot
        self.pivot_pin_uid = data.pins[data.pin_index].uid if data.placement_pivot == 'PIN' else ''
        self.view_layer.update()

    def switch_camera(self, view):
        if not view.enabled or view.camera is None or view.camera.name not in self.scene.objects:
            raise ValueError('Choose an enabled reconstruction camera')
        self.switching_camera = True
        try:
            self.update()
            self.scene.frame_set(view.reference_frame)
            self.scene.camera = view.camera
            self.current_scene_camera = view.camera
            view.camera.pinsolver_data.ui_mode = 'RECONSTRUCTION'
            self.return_local_camera = view.camera
            width, height, aspect = view_render_format(view)
            self.return_format = (width, height, max(1., aspect), max(1., 1/aspect))
            self.update_preview_camera(view)
            data = self.scene.pinsolver_reconstruction
            data.view_index = next(i for i,v in enumerate(data.views) if v.uid == view.uid)
        except (ValueError, RuntimeError, ReferenceError):
            self.close(True)
            raise
        finally:
            self.switching_camera = False
        _redraw(bpy.context)

    def update_preview_camera(self, selected=None):
        if self.space.region_3d.view_perspective != 'CAMERA':
            if selected is not None:
                self.preview_view_id = selected.uid
            return
        data = self.scene.pinsolver_reconstruction
        camera = bpy.data.objects.get(self.preview_camera_name) if self.preview_camera_name else None
        view = selected or next((v for v in enabled_views(data) if v.uid == self.preview_view_id), None)
        if view is None:
            source = self.return_local_camera if self.original_use_local_camera and self.return_local_camera else self.scene.camera
            view = next((v for v in enabled_views(data) if v.camera == source), None)
            if view is None:
                raise ValueError('Use an enabled reconstruction camera for camera-view Placement')
        if camera is None or camera.get('pinsolver_preview_view') != view.uid:
            source = view.camera
            # Copy evaluated optics at the same frame used by reconstruction, not the current timeline frame.
            with at_reference_frame(bpy.context, view.reference_frame):
                calibration = source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.copy()
            calibration.animation_data_clear()
            calibration.lens,calibration.shift_x,calibration.shift_y = display_camera_optics(
                view,np.array(view.estimated_intrinsics).reshape(3,3),calibration=calibration)
            for bg in calibration.background_images:
                if bg.source == 'MOVIE_CLIP' and bg.use_camera_clip:
                    bg.clip = background_source(view)
                    bg.use_camera_clip = False
            if camera is None:
                camera = bpy.data.objects.new('Placement Camera Preview', calibration)
                self.scene.collection.objects.link(camera)
            else:
                previous = camera.data
                camera.data = calibration
                if previous.users == 0:
                    bpy.data.cameras.remove(previous)
            camera.hide_render = camera.hide_select = True
            camera['pinsolver_temporary_placement'] = True
            camera['pinsolver_preview_view'] = view.uid
            camera['pinsolver_previous_local_camera'] = self.original_use_local_camera
            if self.return_local_camera:
                camera['pinsolver_previous_camera'] = self.return_local_camera
            self.preview_camera_name, self.preview_view_id = camera.name, view.uid
            self.space.use_local_camera = True
            self.space.camera = camera
            width, height, aspect = view_render_format(view)
            self.proxy_format = (width, height, max(1., aspect), max(1., 1/aspect))
            render = self.scene.render
            render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y = self.proxy_format
        camera.matrix_world = camera_matrix(data, view)
        self.view_layer.update()

    def close(self, revert=False):
        global _placement_editor
        if self.closed:
            return
        self.closed = True
        try:
            self.space.camera = self.return_local_camera
            self.space.use_local_camera = self.original_use_local_camera
        except (ReferenceError, RuntimeError):
            pass
        try:
            if revert:
                data = self.scene.pinsolver_reconstruction
                data.offset_location, data.offset_rotation = self.original_offsets
                data.scale = self.original_scale
            self.wm.event_timer_remove(self.timer)
            control = bpy.data.objects.get(self.control_name)
            if control and control.get('pinsolver_temporary_placement'):
                bpy.data.objects.remove(control, do_unlink=True)
            for obj, hidden, selected in self.selection:
                try:
                    if obj.name in self.view_layer.objects:
                        obj.hide_select = hidden
                        obj.select_set(selected)
                        if 'pinsolver_placement_selection' in obj:
                            del obj['pinsolver_placement_selection']
                except ReferenceError:
                    continue
            if self.active and self.active.name in self.view_layer.objects:
                self.view_layer.objects.active = self.active
        except (ReferenceError, RuntimeError):
            pass
        try:
            for name, value in self.gizmos.items():
                setattr(self.space, name, value)
        except (ReferenceError, RuntimeError):
            pass
        try:
            render = self.scene.render
            current_format = render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y
            if self.proxy_format and all(abs(a-b) < 1e-6 for a, b in zip(current_format, self.proxy_format)):
                render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y = self.return_format
            self.scene.tool_settings.transform_pivot_point = self.previous_pivot
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except (ReferenceError, RuntimeError):
            pass
        if _placement_editor is self:
            _placement_editor = None
        if _placement_editor is None:
            remember_camera_formats()

    def finish(self, context, revert=False):
        try:
            if not revert:
                self.update()
        except (ReferenceError, ValueError) as error:
            self.close(True)
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        self.close(revert)
        if not revert:
            if bpy.ops.view3d.pinsolver_reconstruction_apply_cameras() != {'FINISHED'}:
                data = self.scene.pinsolver_reconstruction
                data.offset_location, data.offset_rotation = self.original_offsets
                data.scale = self.original_scale
                return {'CANCELLED'}
        return {'CANCELLED'} if revert else {'FINISHED'}

    def invoke(self, context, event):
        global _placement_editor
        if _placement_editor is not None:
            return _placement_editor.finish(context, self.revert or context.scene != _placement_editor.scene)
        data = context.scene.pinsolver_reconstruction
        if not result_ready(data) or reference_locked(data) or not context.area or context.area.type != 'VIEW_3D':
            self.report({'WARNING'}, 'Solve first and unlock World Reference for Placement adjustment')
            return {'CANCELLED'}
        data.show_placement = True
        if data.placement_pivot == 'PIN':
            if data.pin_index >= len(data.pins) or not data.pins[data.pin_index].reconstructed:
                self.report({'WARNING'}, 'Choose a reconstructed Pin for the pivot')
                return {'CANCELLED'}
            pivot = world_point(data, data.pins[data.pin_index])
        else:
            pivot = context.scene.cursor.location.copy() if data.placement_pivot == 'CURSOR' else Vector((0, 0, 0))
        self.scene, self.area, self.space = context.scene, context.area, context.space_data
        self.current_scene_camera = context.scene.camera
        self.return_local_camera, self.original_use_local_camera = self.space.camera, self.space.use_local_camera
        self.preview_camera_name = self.preview_view_id = ''
        self.proxy_format = None
        render = context.scene.render
        self.return_format = render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y
        self.workspace, self.wm, self.view_layer = context.workspace, context.window_manager, context.view_layer
        self.pivot, self.initial_frame = pivot.copy(), _anchor(data)
        self.initial_scale = self.original_scale = data.scale
        self.pivot_mode = data.placement_pivot
        self.pivot_pin_uid = data.pins[data.pin_index].uid if data.placement_pivot == 'PIN' else ''
        self.switching_camera = False
        self.updating = False
        self.original_offsets = tuple(data.offset_location), tuple(data.offset_rotation)
        self.active = context.view_layer.objects.active
        self.selection = [(obj, obj.hide_select, obj.select_get()) for obj in context.view_layer.objects if obj.is_editable]
        # Native transform Undo snapshots can outlive the mode; undo/load cleanup restores these flags too.
        for obj, _, _ in self.selection:
            obj['pinsolver_placement_selection'] = (int(obj.hide_select), int(obj.select_get()))
            obj.select_set(False)
            obj.hide_select = True
        self.control = bpy.data.objects.new('Reconstruction Placement', None)
        self.control_name = self.control.name
        self.control['pinsolver_temporary_placement'] = True
        context.scene.collection.objects.link(self.control)
        self.control.empty_display_type = 'PLAIN_AXES'
        self.control.empty_display_size = max(.1, data.scale*.2)
        self.control.matrix_world = Matrix.Translation(pivot)
        self.control.select_set(True)
        context.view_layer.objects.active = self.control
        self.gizmos = {name: getattr(self.space, name) for name in ('show_gizmo', 'show_gizmo_object_translate',
            'show_gizmo_object_rotate', 'show_gizmo_object_scale', 'show_gizmo_context')}
        self.space.show_gizmo = self.space.show_gizmo_object_translate = self.space.show_gizmo_object_rotate = True
        self.space.show_gizmo_context = True
        self.space.show_gizmo_object_scale = True
        self.previous_pivot = self.scene.tool_settings.transform_pivot_point
        self.scene.tool_settings.transform_pivot_point = 'MEDIAN_POINT'
        self.closed = False
        self.timer = self.wm.event_timer_add(.05, window=context.window)
        _placement_editor = self
        try:
            self.update_preview_camera()
        except (ValueError, RuntimeError) as error:
            self.close(True)
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        self.workspace.status_text_set('Placement: G Move | R Rotate | S Scale | Enter/RMB: Finish | Esc: Revert')
        self.wm.modal_handler_add(self)
        _redraw(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if self.closed:
            return {'FINISHED'}
        try:
            if (context.scene != self.scene or self.area.type != 'VIEW_3D' or
                    bpy.data.objects.get(self.control_name) is None or not result_ready(self.scene.pinsolver_reconstruction)):
                return self.finish(context, True)
            if self.scene.camera != self.current_scene_camera:
                data = self.scene.pinsolver_reconstruction
                view = next((v for v in enabled_views(data) if v.camera == self.scene.camera), None)
                if view is None:
                    return self.finish(context, True)
                self.switch_camera(view)
            if event.type == 'ESC' and event.value == 'PRESS':
                return self.finish(context, True)
            if event.type in {'RET', 'NUMPAD_ENTER', 'RIGHTMOUSE'} and event.value == 'PRESS':
                return self.finish(context)
            if event.type == 'TIMER':
                self.update()
                _redraw(context)
        except (ReferenceError, ValueError, RuntimeError):
            self.close(True)
            return {'CANCELLED'}
        return {'PASS_THROUGH'}

    def cancel(self, context):
        if hasattr(self, 'closed'):
            self.close(True)


def can_estimate_distortion(view):
    try:
        clip = view_clip(view)
        return bool(clip and clip.tracking.camera.distortion_model == 'POLYNOMIAL')
    except (ValueError, ReferenceError):
        return False


def distortion_change_targets(data, source):
    selected = [v for v in data.views if v.selected] if source.selected else [source]
    ids = {v.uid for v in selected+[source]}
    groups = {view_lens_group(v) for v in selected+[source]} - {None}
    return [v for v in data.views if v.uid in ids or (v.enabled and view_lens_group(v) in groups)]


def distortion_enable_error(data, source):
    unavailable = [v.name for v in distortion_change_targets(data, source) if not can_estimate_distortion(v)]
    return ('Cannot enable D: Polynomial Movie Clip backgrounds required for '+', '.join(unavailable)
            if unavailable else None)


class PINSOLVER_OT_reconstruction_toggle_distortion(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_toggle_distortion'
    bl_label = 'Toggle Distortion Estimation'
    bl_options = {'INTERNAL', 'UNDO'}
    view_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        view = next((v for v in context.scene.pinsolver_reconstruction.views if v.uid == properties.view_id), None)
        if view and not view.estimate_distortion:
            error = distortion_enable_error(context.scene.pinsolver_reconstruction, view)
            if error:
                return error
        if view and not can_estimate_distortion(view):
            return ('Disable distortion estimation; enabling it requires a Polynomial Movie Clip background'
                    if view.estimate_distortion else 'Distortion estimation requires a Polynomial Movie Clip background')
        return 'Toggle distortion estimation for this View and its lens group; requires 3+ Views and 8+ consistent Pins'

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        view = next((v for v in data.views if v.uid == self.view_id), None)
        if view is None or not view.enabled:
            return {'CANCELLED'}
        if not view.estimate_distortion:
            error = distortion_enable_error(data, view)
            if error:
                self.report({'WARNING'}, error)
                return {'CANCELLED'}
        view.estimate_distortion = not view.estimate_distortion
        return {'FINISHED'}


class PINSOLVER_UL_reconstruction_views(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        root = layout.row(align=True)
        adjusting = _placement_editor is not None
        enabled = root.row(align=True)
        enabled.enabled = not adjusting
        enabled.prop(item, 'enabled', text='')
        body = root.row(align=True)
        body.enabled = item.enabled
        group = body.row(align=True)
        group.enabled = not adjusting
        group.ui_units_x = 1.3
        group.alignment = 'CENTER'
        group.prop(item, 'lens_group', text='', emboss=False, slider=True)
        split = body.split(factor=.34, align=True)
        select = split.row(align=True)
        select.operator_context = 'INVOKE_DEFAULT'
        button = select.operator('view3d.pinsolver_reconstruction_select_view', text=item.name,
                                 depress=item.selected)
        button.index = index
        # UI operators otherwise inherit the last Select All button's invocation properties.
        button.select_all = button.extend = button.toggle = False
        button.pin_count = False
        row = split.row(align=True)
        count = row.row(align=True)
        count.ui_units_x = 1.3
        count.operator_context = 'INVOKE_DEFAULT'
        button = count.operator('view3d.pinsolver_reconstruction_select_view',
                                text=str(item.shared_pin_count), emboss=False)
        button.index = index
        button.select_all = button.extend = button.toggle = False
        button.pin_count = True
        focal = row.row(align=True)
        focal.enabled = not adjusting
        focal.ui_units_x = 1.1
        focal.prop(item, 'estimate_focal', text='F', toggle=True)
        center = row.row(align=True)
        center.enabled = not adjusting
        center.ui_units_x = 1.1
        center.prop(item, 'estimate_center', text='C', toggle=True)
        column = row.row(align=True)
        column.ui_units_x = 1.1
        # A command finishes before redraw disables it; an active RNA toggle can
        # capture sidebar input when its own update makes it unavailable.
        column.enabled = not adjusting and (item.estimate_distortion or can_estimate_distortion(item))
        column.operator_context = 'EXEC_DEFAULT'
        column.operator('view3d.pinsolver_reconstruction_toggle_distortion', text='D',
                        depress=item.estimate_distortion).view_id = item.uid
        if item.error >= 0 and result_ready(data):
            error = row.row(align=True)
            error.ui_units_x = 1.8
            error.label(text='%.2f' % item.error)


def ground_pick_positions(context):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    data = context.scene.pinsolver_reconstruction
    camera = viewport_camera(context)
    view = next((v for v in data.views if v.camera == camera), None)
    bounds = camera_bounds(context, context.region, context.region_data)
    positions = []
    for index, pin in enumerate(data.pins):
        if not pin.enabled or not pin.reconstructed:
            continue
        point = location_3d_to_region_2d(context.region, context.region_data, world_point(data, pin))
        if point is not None:
            positions.append((index, point))
        obs = observation(pin, view.uid) if view else None
        if bounds and obs is not None:
            try:
                uv = display_uv(view, obs.uv)
            except ValueError:
                continue
            x, y, right, top = bounds
            positions.append((index, Vector((x+uv[0]*(right-x), y+uv[1]*(top-y)))))
    return positions


class PINSOLVER_OT_reconstruction_ground_pick(bpy.types.Operator):
    bl_idname = 'view3d.pinsolver_reconstruction_ground_pick'
    bl_label = 'Pick Ground Pin'
    bl_description = 'Choose a reconstructed Pin from the camera or 3D view'
    bl_options = {'REGISTER', 'UNDO'}

    field: EnumProperty(items=[('ground_origin', 'Point 1', ''), ('ground_x', 'Point 2', ''),
                               ('ground_plane', 'Point 3', '')])

    @classmethod
    def poll(cls, context):
        return (context.scene is not None and context.area is not None and context.area.type == 'VIEW_3D'
                and _editor is None and _placement_editor is None and _scale_picker is None
                and result_ready(context.scene.pinsolver_reconstruction))

    def close(self):
        global _ground_picker
        magnifier.clear('RECON_GROUND')
        if _ground_picker is self:
            _ground_picker = None
        try:
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass

    def invoke(self, context, event):
        global _ground_picker
        if _ground_picker is not None:
            same = _ground_picker.field == self.field
            _ground_picker.close()
            if same:
                return {'CANCELLED'}
        self.scene, self.area, self.workspace = context.scene, context.area, context.workspace
        self.space, self.hover_index = context.space_data, -1
        self.workspace.status_text_set('Pick Ground Pin | LMB: Select | Esc/RMB: Cancel')
        _ground_picker = self
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if _ground_picker is not self:
            return {'FINISHED'}
        magnifier.update(context, event, 'RECON_GROUND')
        if context.scene != self.scene or not result_ready(self.scene.pinsolver_reconstruction):
            self.close()
            return {'CANCELLED'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.close()
            return {'CANCELLED'}
        if event.type not in {'MOUSEMOVE', 'LEFTMOUSE'}:
            return {'PASS_THROUGH'}
        self.hover_index = -1
        for area in context.window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            if any(r.type in {'UI', 'TOOLS', 'HEADER', 'TOOL_HEADER'} and r.width > 1
                   and r.x <= event.mouse_x < r.x+r.width and r.y <= event.mouse_y < r.y+r.height
                   for r in area.regions):
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW' and
                           r.x <= event.mouse_x < r.x+r.width and r.y <= event.mouse_y < r.y+r.height), None)
            if region is None:
                continue
            self.area, self.space = area, area.spaces.active
            with context.temp_override(area=area, region=region):
                distance = max(14., self.scene.pinsolver_settings.pin_radius+6)
                mouse = Vector((event.mouse_x-region.x, event.mouse_y-region.y))
                for index, point in ground_pick_positions(context):
                    delta = (point-mouse).length
                    if delta < distance:
                        self.hover_index, distance = index, delta
            area.tag_redraw()
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and self.hover_index >= 0:
                data = self.scene.pinsolver_reconstruction
                pin = data.pins[self.hover_index]
                if sum(p.name == pin.name for p in data.pins) != 1:
                    self.report({'WARNING'}, 'Ground Pins need unique names')
                    return {'RUNNING_MODAL'}
                setattr(data, self.field, pin.name)
                data.pin_index = self.hover_index
                self.close()
                return {'FINISHED'}
            return {'RUNNING_MODAL'} if event.type == 'LEFTMOUSE' else {'PASS_THROUGH'}
        return {'PASS_THROUGH'}


def pin_view_error(data, pin, view):
    """Pixel error for a placed reconstructed point, including rejected observations."""
    obs = observation(pin, view.uid) if view else None
    if not pin.reconstructed or obs is None or not obs.enabled or not view.enabled:
        return None
    import cv2
    matrix = np.array(view.estimated_intrinsics).reshape(3, 3)
    rotation = cv2.Rodrigues(np.array(view.rvec))[0]
    point = np.array(pin.position)
    center = np.array(view.center)
    if (rotation @ (point-center))[2] <= 0:
        return None
    pixel = cv2.projectPoints(point.reshape(1, 3), np.array(view.rvec), -rotation @ center,
                              matrix, np.array(view.estimated_distortion))[0].reshape(2)
    width, height = view_size(view)
    target = np.array((obs.uv[0]*width, (1-obs.uv[1])*height))
    error = float(np.linalg.norm(pixel-target))
    return error if np.isfinite(error) else None


def pin_solve_status(data, pin, ready):
    if not pin.enabled:
        return 'HIDE_ON', 'Disabled'
    if pin.observations and not any(obs.enabled for obs in pin.observations):
        return 'HIDE_ON', 'All placements disabled'
    if not ready:
        return 'TIME', 'Solve required'
    if not pin.reconstructed:
        return 'ERROR', 'Not reconstructed'
    return 'MESH_DATA', 'Reconstructed'


class PINSOLVER_OT_reconstruction_observation(ReconstructionPanelOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_observation'
    bl_label = 'Edit Pin Placement'
    bl_options = {'INTERNAL', 'UNDO'}
    pin_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    view_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    action: EnumProperty(items=(('TOGGLE', 'Use Placement', ''), ('REMOVE', 'Delete Placement', '')),
        default='TOGGLE', options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return (super().poll(context) and _ground_picker is None and
                not (_editor is not None and getattr(_editor, 'single_pick', False)))

    @classmethod
    def description(cls, context, properties):
        if properties.action == 'REMOVE':
            return 'Delete only this Pin placement in this View; keep the Pin and its placements in other Views'
        return 'Enable or disable this Pin placement for Solve without deleting its 2D position'

    def execute(self, context):
        data = context.scene.pinsolver_reconstruction
        pin = next((p for p in data.pins if p.uid == self.pin_id), None)
        if pin is None or not any(v.uid == self.view_id for v in data.views):
            return {'CANCELLED'}
        obs = observation(pin, self.view_id)
        if obs is None:
            return {'CANCELLED'}
        if self.action == 'TOGGLE':
            obs.enabled = not obs.enabled
            obs.accepted = False
        else:
            index = next(i for i,o in enumerate(pin.observations) if o.view_id == self.view_id)
            pin.observations.remove(index)
            _dirty(pin, context)
        return {'FINISHED'}


class PINSOLVER_OT_reconstruction_pin_status(bpy.types.Operator):
    bl_idname = 'view3d.pinsolver_reconstruction_pin_status'
    bl_label = 'Pin Observations'
    bl_description = 'Show this Pin placements, Solve status and per-View pixel errors; select a camera to inspect its placement'
    bl_options = {'INTERNAL'}
    pin_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        data = context.scene.pinsolver_reconstruction
        pin = next((p for p in data.pins if p.uid == properties.pin_id), None)
        if pin is None:
            return cls.bl_description
        ready = result_ready(data)
        _, status = pin_solve_status(data, pin, ready)
        view = active_view(data)
        error = pin_view_error(data, pin, view) if ready and pin.enabled else None
        current = '%s: %.2f px. ' % (view.name, error) if error is not None else ''
        obs = observation(pin, view.uid) if view else None
        if obs is not None and not obs.enabled:
            current = '%s: placement disabled. ' % view.name
        return '%s. %sClick to inspect placements and errors in all Views' % (status, current)

    def invoke(self, context, event):
        data = context.scene.pinsolver_reconstruction
        if not any(pin.uid == self.pin_id for pin in data.pins):
            return {'CANCELLED'}
        return context.window_manager.invoke_popup(self, width=380)

    def draw(self, context):
        data = context.scene.pinsolver_reconstruction
        pin = next((p for p in data.pins if p.uid == self.pin_id), None)
        if pin is None:
            return
        ready = result_ready(data)
        icon, status = pin_solve_status(data, pin, ready)
        self.layout.label(text=pin.name)
        self.layout.label(text=status, icon=icon)
        for index, view in enumerate(data.views):
            obs = observation(pin, view.uid)
            row = self.layout.row(align=True)
            toggle = row.row(align=True)
            toggle.enabled = obs is not None
            button = toggle.operator('view3d.pinsolver_reconstruction_observation', text='', emboss=False,
                icon='CHECKBOX_HLT' if obs is not None and obs.enabled else 'CHECKBOX_DEHLT')
            button.pin_id, button.view_id, button.action = pin.uid, view.uid, 'TOGGLE'
            button = row.operator('view3d.pinsolver_reconstruction_select_view', text=view.name,
                                  emboss=False)
            button.index = index
            button.select_all = button.extend = button.toggle = button.pin_count = False
            if obs is None:
                text = 'Not placed'
            elif not obs.enabled:
                text = 'Placement disabled'
            elif not view.enabled:
                text = 'View disabled'
            elif not pin.enabled:
                text = 'Pin disabled'
            elif not ready:
                text = 'Not solved'
            elif not pin.reconstructed:
                text = 'No 3D point'
            else:
                error = pin_view_error(data, pin, view)
                text = ('%.2f px' % error if error is not None else 'Behind camera')
                if not obs.accepted:
                    text += ' (excluded)'
            row.label(text=text)
            remove = row.row(align=True)
            remove.enabled = obs is not None
            button = remove.operator('view3d.pinsolver_reconstruction_observation', text='', icon='X', emboss=False)
            button.pin_id, button.view_id, button.action = pin.uid, view.uid, 'REMOVE'

    def execute(self, context):
        return {'FINISHED'}


class PINSOLVER_UL_reconstruction_pins(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        adjusting = _placement_editor is not None
        enabled = row.row(align=True)
        enabled.enabled = not adjusting
        enabled.prop(item, 'enabled', text='')
        body = row.row(align=True)
        split = body.split(factor=.4, align=True)
        identity = split.row(align=True)
        identity.enabled = item.enabled
        color = identity.row(align=True)
        color.enabled = not adjusting
        color.ui_units_x = 1
        color.prop(item, 'color', text='')
        view = active_view(data)
        obs = observation(item, view.uid) if view else None
        placed = obs is not None and obs.enabled
        name = identity.row(align=True)
        name.active = placed
        if adjusting:
            name.label(text=item.name)
        else:
            name.prop(item, 'name', text='', emboss=False)
        ids = {v.uid for v in enabled_views(data)}
        details = split.row(align=True)
        count = details.row(align=True)
        count.ui_units_x = 2.7
        count.alignment = 'RIGHT'
        ready = result_ready(data)
        status_icon, _ = pin_solve_status(data, item, ready)
        count.operator_context = 'INVOKE_DEFAULT'
        button = count.operator('view3d.pinsolver_reconstruction_pin_status', emboss=False, icon=status_icon,
            text='%d/%d' % (len({o.view_id for o in item.observations if o.enabled and o.view_id in ids}), len(ids)))
        button.pin_id = item.uid
        error = pin_view_error(data, item, view) if ready and item.enabled else None
        error_row = details.row(align=True)
        error_row.ui_units_x = 1.5
        obs = observation(item, view.uid) if view else None
        error_row.alert = ready and item.reconstructed and obs is not None and obs.enabled and not obs.accepted
        error_row.operator_context = 'INVOKE_DEFAULT'
        error_row.operator('view3d.pinsolver_reconstruction_pin_status', emboss=False,
            text='%.1f' % error if error is not None else '--').pin_id = item.uid
        pick = details.row(align=True)
        pick.ui_units_x = 1
        pick.enabled = item.enabled and view is not None and view.camera is not None and _placement_editor is None and _ground_picker is None
        pick.operator_context = 'INVOKE_DEFAULT'
        button = pick.operator('view3d.pinsolver_reconstruction_edit', text='', icon='EYEDROPPER',
            depress=_editor is not None and getattr(_editor, 'single_pick', False) and _editor.pin_id == item.uid)
        button.single_pick, button.pin_id = True, item.uid


@persistent
def stop_editor(*args):
    global _editor
    _format_pending.clear()
    if bpy.app.timers.is_registered(flush_camera_formats):
        bpy.app.timers.unregister(flush_camera_formats)
    _placement_pending.clear()
    if bpy.app.timers.is_registered(flush_placement_changes):
        bpy.app.timers.unregister(flush_placement_changes)
    if _editor is not None:
        _editor.close()
    _editor = None
    if _placement_editor is not None:
        _placement_editor.close(True)
    if _ground_picker is not None:
        _ground_picker.close()
    if _scale_picker is not None:
        _scale_picker.close()
    restore_preview_display()


class PINSOLVER_OT_reconstruction_edit(ReconstructionOperator):
    bl_idname = 'view3d.pinsolver_reconstruction_edit'
    bl_label = 'Edit 2D Pins'
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}
    single_pick: BoolProperty(default=False, options={'SKIP_SAVE'})
    pin_id: StringProperty(name='Pin', options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        if properties.single_pick:
            return 'Place this Pin in the selected camera view once; Esc or right-click finishes'
        return 'Edit 2D Pins in the selected camera view'

    @classmethod
    def poll(cls, context):
        return (_ground_picker is None and _scale_picker is None and _placement_editor is None and context.scene is not None and context.area is not None and context.area.type == 'VIEW_3D' and
                (_editor is None or (_editor.scene == context.scene and _editor.area == context.area)))

    def close(self, commit=False):
        global _editor
        if getattr(self, 'single_pick', False) and getattr(self, '_pick_changed', False) and not commit:
            data = self.scene.pinsolver_reconstruction
            pin = next((pin for pin in data.pins if pin.uid == self.pin_id), None)
            if pin is not None:
                if self._pick_original_uv is not None:
                    set_observation(pin, self._pick_view_uid, self._pick_original_uv)
                else:
                    for i, obs in enumerate(pin.observations):
                        if obs.view_id == self._pick_view_uid:
                            pin.observations.remove(i)
                            data.signature = ''
                            break
            self._pick_changed = False
            if self._pick_signature and self._pick_signature == input_signature(data):
                data.signature = self._pick_signature
        magnifier.clear('RECON_EDIT')
        magnifier.clear('RECON_PICK')
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            self.handle = None
        try:
            self.space.lock_camera = self.previous_lock_camera
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass
        if _editor is self:
            _editor = None

    def activate_view(self, context):
        self.dragging = False
        self.hover_index = -1
        view = active_view(self.scene.pinsolver_reconstruction)
        if not view or not view.camera or view.camera.name not in self.scene.objects:
            self.view_key = None
            return
        self.scene.frame_set(view.reference_frame)
        self.scene.camera = view.camera
        view.camera.pinsolver_data.ui_mode = 'RECONSTRUCTION'
        view.camera.pinsolver_data.show_overlays = True
        self.rv3d.view_perspective = 'CAMERA'
        sync_camera_format(self.scene, force=True)
        context.view_layer.update()
        self.view_key = view.uid, view.camera.as_pointer()
        self.area.tag_redraw()

    def viewport_contains(self, event):
        if not (self.region.x <= event.mouse_x < self.region.x+self.region.width and
                self.region.y <= event.mouse_y < self.region.y+self.region.height):
            return False
        return not any(r.type in {'UI', 'TOOLS', 'HEADER', 'TOOL_HEADER'} and r.width > 1 and
                       r.x <= event.mouse_x < r.x+r.width and r.y <= event.mouse_y < r.y+r.height
                       for r in self.area.regions)

    def closest_pin(self, view, mx, my, rectangle):
        if not view.camera.pinsolver_data.show_overlays:
            return -1
        x, y, w, h = rectangle
        nearest, distance = -1, max(15., self.scene.pinsolver_settings.pin_radius*1.5)
        for i, pin in enumerate(self.scene.pinsolver_reconstruction.pins):
            obs = observation(pin, view.uid)
            if obs is None:
                continue
            try:
                uv = display_uv(view, obs.uv)
            except ValueError:
                continue
            delta = np.hypot(mx-x-uv[0]*w, my-y-uv[1]*h)
            if delta < distance:
                nearest, distance = i, delta
        return nearest

    def rectangle(self):
        bounds = camera_bounds(bpy.context, self.region, self.rv3d)
        if bounds is None:
            return None
        left, bottom, right, top = bounds
        return left, bottom, right-left, top-bottom

    def invoke(self, context, event):
        global _editor
        data = context.scene.pinsolver_reconstruction
        if self.single_pick:
            index = next((i for i, pin in enumerate(data.pins) if pin.uid == self.pin_id), None)
            if index is None:
                self.report({'WARNING'}, 'This Pin no longer exists')
                return {'CANCELLED'}
        if _editor is not None:
            finish = not self.single_pick or (getattr(_editor, 'single_pick', False) and _editor.pin_id == self.pin_id)
            _editor.close(commit=True)
            if finish:
                return {'FINISHED'}
        view = active_view(data)
        if (context.area.type != 'VIEW_3D' or not view or not view.camera or
                view.camera.name not in context.scene.objects):
            self.report({'WARNING'}, 'Choose a View with a scene camera')
            return {'CANCELLED'}
        if not data.pins:
            add_pin(data)
        if self.single_pick:
            data.pin_index = index
            obs = observation(data.pins[index], view.uid)
            self._pick_original_uv = tuple(obs.uv) if obs else None
            self._pick_view_uid = view.uid
            self._pick_camera_key = view.camera.as_pointer()
            self._pick_signature = data.signature
            self._pick_changed = False
        self.scene, self.area, self.workspace = context.scene, context.area, context.workspace
        self.region = next(r for r in context.area.regions if r.type == 'WINDOW')
        self.space = context.space_data
        self.previous_lock_camera = self.space.lock_camera
        self.space.lock_camera = False
        self.rv3d = context.space_data.region_3d
        self.dragging = False
        self.hover_index = -1
        self.activate_view(context)
        _editor = self
        self.handle = None
        self.workspace.status_text_set('LMB: Place Pin | Shift+Drag: Precision Move | Wheel: Zoom | Shift+MMB: Pan | Esc/RMB: Finish' if self.single_pick else
            'LMB: Place / Drag | Shift+Drag: Precision Move | A: Add Pin | X: Remove Hovered Placement | Arrows / Page Up/Down: View | Wheel: Zoom | Shift+MMB: Pan | Esc/RMB: Finish')
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if _editor is not self:
            return {'FINISHED'}
        single = getattr(self, 'single_pick', False)
        magnifier.update(context, event, 'RECON_PICK' if single else 'RECON_EDIT', self.area,
                         dragging=None if single else self.dragging)
        if context.scene != self.scene or self.area.type != 'VIEW_3D':
            self.close()
            return {'FINISHED'}
        data = self.scene.pinsolver_reconstruction
        view = active_view(data)
        if single:
            index = next((i for i, pin in enumerate(data.pins) if pin.uid == self.pin_id), None)
            # Check the immutable pick origin before accepting input or release.
            if (index is None or not view or view.uid != self._pick_view_uid or not view.camera or
                    view.camera.as_pointer() != self._pick_camera_key or self.scene.camera != view.camera or
                    self.scene.frame_current != view.reference_frame or self.scene.frame_subframe or
                    view.camera.pinsolver_data.ui_mode != 'RECONSTRUCTION'):
                self.close(commit=False)
                return {'CANCELLED'}
            data.pin_index = index
        if single and event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.close(commit=True)
            return {'FINISHED'}
        if single and event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self.dragging:
            self.close(commit=True)
            return {'FINISHED'}
        if not self.viewport_contains(event):
            if not single:
                self.dragging = False
            self.hover_index = -1
            self.area.tag_redraw()
            return {'PASS_THROUGH'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.close()
            return {'FINISHED'}
        if not view or not view.camera:
            self.dragging = False
            return {'PASS_THROUGH'}
        if self.view_key != (view.uid, view.camera.as_pointer()):
            self.activate_view(context)
        elif view.camera != self.scene.camera:
            index = next((i for i, v in enumerate(data.views) if v.camera == self.scene.camera), None)
            if index is None:
                self.close()
                return {'FINISHED'}
            data.view_index = index
            view = active_view(data)
        if view.camera.pinsolver_data.ui_mode != 'RECONSTRUCTION':
            self.close()
            return {'FINISHED'}
        if self.dragging and (data.pin_index >= len(data.pins) or
                              data.pins[data.pin_index].uid != self.drag_pin_uid or
                              observation(data.pins[data.pin_index], view.uid) is None):
            self.dragging = False
        if not view.camera.pinsolver_data.show_overlays:
            self.dragging = False
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM'}:
            self.dragging = False
            return {'PASS_THROUGH'}
        rectangle = self.rectangle()
        if rectangle is None:
            return {'PASS_THROUGH'}
        mx, my = event.mouse_x - self.region.x, event.mouse_y - self.region.y
        x, y, w, h = rectangle
        if not single and event.type in {'PAGE_UP', 'PAGE_DOWN', 'UP_ARROW', 'DOWN_ARROW', 'LEFT_ARROW', 'RIGHT_ARROW'} and event.value == 'PRESS':
            direction = 1 if event.type in {'PAGE_DOWN', 'DOWN_ARROW', 'RIGHT_ARROW'} else -1
            data.view_index = (data.view_index + direction) % len(data.views)
            self.dragging = False
            self.activate_view(context)
        elif not single and event.type == 'A' and event.value == 'PRESS':
            self.dragging = False
            pin = add_pin(data)
            if (self.rv3d.view_perspective == 'CAMERA' and view.camera == self.scene.camera and
                    self.scene.frame_current == view.reference_frame and not self.scene.frame_subframe and
                    x <= mx <= x+w and y <= my <= y+h):
                set_observation(pin, view.uid, stored_uv(view, ((mx-x)/w, (my-y)/h)))
        elif not single and event.type == 'X' and event.value == 'PRESS' and data.pins:
            self.dragging = False
            hover = self.closest_pin(view, mx, my, rectangle)
            if hover >= 0 and self.scene.frame_current == view.reference_frame and not self.scene.frame_subframe:
                pin = data.pins[hover]
                for i, obs in enumerate(pin.observations):
                    if obs.view_id == view.uid:
                        pin.observations.remove(i)
                        data.pin_index = hover
                        data.signature = ''
                        self.hover_index = -1
                        break
        elif event.type == 'LEFTMOUSE':
            if not view.camera.pinsolver_data.show_overlays:
                return {'RUNNING_MODAL'}
            if self.scene.frame_current != view.reference_frame or self.scene.frame_subframe:
                self.report({'WARNING'}, 'Return to this View Reference Frame to edit its Pins')
                return {'RUNNING_MODAL'}
            self.dragging = event.value == 'PRESS' and x <= mx <= x + w and y <= my <= y + h
            if self.dragging:
                nearest = -1 if single else self.closest_pin(view, mx, my, rectangle)
                if nearest >= 0:
                    data.pin_index = nearest
                if not data.pins:
                    add_pin(data)
                pin = data.pins[data.pin_index]
                if nearest < 0:
                    set_observation(pin, view.uid, stored_uv(view, ((mx-x)/w, (my-y)/h)))
                    if single:
                        self._pick_changed = True
                self.drag_origin = (mx, my)
                self._precision_drag = PrecisionDrag((mx, my))
                self.drag_uv = tuple(display_uv(view, observation(pin, view.uid).uv))
                self.drag_pin_uid = pin.uid
                self.drag_moved = False
                magnifier.update(context, event, 'RECON_PICK' if single else 'RECON_EDIT', self.area, dragging=True)
        elif event.type == 'MOUSEMOVE':
            self.hover_index = self.closest_pin(view, mx, my, rectangle)
            if self.dragging and data.pins:
                px, py = self._precision_drag.update((mx, my), getattr(event, 'shift', False))
                dx, dy = px - self.drag_origin[0], py - self.drag_origin[1]
                if self.drag_moved or np.hypot(mx-self.drag_origin[0], my-self.drag_origin[1]) >= 3:
                    self.drag_moved = True
                    uv = (min(1, max(0, self.drag_uv[0]+dx/w)), min(1, max(0, self.drag_uv[1]+dy/h)))
                    set_observation(data.pins[data.pin_index], view.uid, stored_uv(view, uv))
                    magnifier.update(context, event, 'RECON_PICK' if single else 'RECON_EDIT', self.area,
                                     dragging=True, mouse=(self.region.x+x+uv[0]*w, self.region.y+y+uv[1]*h))
        self.area.tag_redraw()
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            # Let Blender retire the sidebar's hovered button and tooltip timer.
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


def draw_panel(context, layout):
    data = context.scene.pinsolver_reconstruction
    adjusting = _placement_editor is not None
    outer = layout.column()
    controls = outer.column()
    header = controls.row(align=True)
    header.label(text='Views')
    selection = header.row(align=True)
    selection.enabled = not adjusting
    selection.operator('view3d.pinsolver_reconstruction_select_view', text='', icon='SELECT_SET').select_all = True
    header.prop(data, 'auto_switch_camera', text='', icon='OUTLINER_OB_CAMERA', toggle=True)
    row = controls.row()
    row.template_list('PINSOLVER_UL_reconstruction_views', '', data, 'views', data, 'view_index', rows=3)
    buttons = row.column(align=True)
    buttons.enabled = not adjusting
    selected = buttons.operator('view3d.pinsolver_reconstruction_view', text='', icon='EYEDROPPER')
    selected.remove, selected.create_new = False, False
    new = buttons.operator('view3d.pinsolver_reconstruction_view', text='', icon='ADD')
    new.remove, new.create_new = False, True
    buttons.operator_context = 'INVOKE_DEFAULT'
    buttons.operator('view3d.pinsolver_reconstruction_images', text='', icon='FILE_IMAGE')
    buttons.operator_context = 'EXEC_DEFAULT'
    remove = buttons.operator('view3d.pinsolver_reconstruction_view', text='', icon='REMOVE')
    remove.remove, remove.create_new = True, False
    view = active_view(data)
    controls = outer.column()
    controls.enabled = not adjusting
    if view:
        row = controls.row(align=True)
        row.prop(view, 'camera', text='')
        row.operator('view3d.pinsolver_reconstruction_camera_settings', text='', icon='CAMERA_DATA')
        frame_row = controls.row(align=True)
        frame_row.prop(view, 'reference_frame')
        frame_row.operator('view3d.pinsolver_reconstruction_frame', text='', icon='TIME').action = 'SET'
        frame_row.operator('view3d.pinsolver_reconstruction_frame', text='', icon='FRAME_NEXT').action = 'JUMP'
        target_row = controls.row()
        target_row.enabled = view.camera != data.world_reference or not reference_locked(data)
        target_row.prop(view, 'solve_target', expand=True)
        calibration = view_calibration(view)
        if calibration:
            row = controls.row(align=True)
            split = row.split(factor=.42)
            split.label(text='Lens Group')
            group = split.row(align=True)
            group.prop(view, 'lens_group', text='')
            group.operator('view3d.pinsolver_reconstruction_lens_group', text='', icon='ADD').action = 'ADD'
            clear = group.row(align=True)
            clear.enabled = bool(view.lens_group)
            clear.operator('view3d.pinsolver_reconstruction_lens_group', text='', icon='X').action = 'CLEAR'
            focal_row = controls.row()
            source_clip = view_clip(view)
            source_editable = (source_clip if source_clip and not camera_source_override(view) else calibration).is_editable
            focal_row.enabled = source_editable
            focal_row.prop(view, 'image_focal_length', text='Image Focal (mm)')
            if view.display_warning:
                controls.label(text=view.display_warning,icon='ERROR')
            if view.estimate_focal and result_ready(data):
                controls.label(text='Estimated: %.4f mm' % view.estimated_lens)
            controls.prop(data, 'show_calibration', text='Camera Settings', icon='TRIA_DOWN' if data.show_calibration else 'TRIA_RIGHT', emboss=False)
            if data.show_calibration:
                controls.prop(calibration, 'sensor_fit')
                controls.prop(calibration, 'sensor_width', text='Sensor Width')
                controls.prop(calibration, 'sensor_height', text='Sensor Height')
                row = controls.row(align=True)
                row.enabled = source_editable
                row.prop(view, 'image_shift_x', text='Image Shift X')
                row.prop(view, 'image_shift_y', text='Y')
                if view.estimate_center and result_ready(data):
                    sx, sy = view_shift_from_principal(view, calibration, view.estimated_intrinsics[2], view.estimated_intrinsics[5])
                    controls.label(text='Estimated Shift: %.5f / %.5f' % (sx, sy))
                clip = view_clip(view)
                controls.prop(clip.tracking.camera if clip else view, 'pixel_aspect', text='Image Pixel Aspect')
                try:
                    clip = view_clip(view)
                    controls.label(text='Clip: %s' % (clip.name if clip else 'None'), icon='TRACKER')
                except ValueError as error:
                    controls.label(text=str(error), icon='ERROR')
                bg = first_background(view)
                if bg is not None and bg.source == 'IMAGE':
                    controls.operator('view3d.pinsolver_reconstruction_background_to_clip', icon='TRACKER')
                controls.prop(data, 'share_clip_calibration')
                if view.estimate_distortion and result_ready(data):
                    for order, (name, index) in enumerate((('k1', 0), ('k2', 1), ('k3', 4))):
                        label = 'Estimated' if order < view.estimated_radial_order else 'Fixed'
                        controls.label(text='%s %s: %.6f' % (label, name, view.estimated_distortion[index]))
                row = controls.row(align=True)
                try:
                    source = background_source(view)
                except ValueError:
                    source = None
                row.enabled = not source or not all(source.size)
                row.prop(view, 'width', text='Width')
                row.prop(view, 'height', text='Height')
    controls.separator()
    controls = outer.column()
    row = controls.row()
    row.template_list('PINSOLVER_UL_reconstruction_pins', '', data, 'pins', data, 'pin_index', rows=5)
    buttons = row.column(align=True)
    buttons.enabled = not adjusting
    buttons.operator('view3d.pinsolver_reconstruction_pin', text='', icon='ADD').action = 'ADD'
    buttons.operator('view3d.pinsolver_reconstruction_pin', text='', icon='REMOVE').action = 'REMOVE'
    buttons.operator('view3d.pinsolver_reconstruction_pin', text='', icon='TRASH').action = 'CLEAR'
    controls = outer.column()
    controls.enabled = not adjusting
    if data.pins and view and data.pin_index < len(data.pins):
        pin = data.pins[data.pin_index]
        controls.prop(data, 'show_coordinates', text='Pin Coordinates', icon='TRIA_DOWN' if data.show_coordinates else 'TRIA_RIGHT', emboss=False)
        obs = observation(pin, view.uid)
        if data.show_coordinates and obs:
            controls.prop(obs, 'uv')
    controls.operator_context = 'INVOKE_DEFAULT'
    edit = controls.operator('view3d.pinsolver_reconstruction_edit', text='Finish Editing' if _editor else 'Edit 2D Pins',
                            icon='CHECKMARK' if _editor else 'EDITMODE_HLT', depress=_editor is not None)
    edit.single_pick, edit.pin_id = False, ''
    controls.operator_context = 'EXEC_DEFAULT'
    row = controls.row()
    row.enabled = len(enabled_views(data)) >= 2 and _editor is None
    row.scale_y = 1.25
    row.operator('view3d.pinsolver_reconstruction_solve', icon='PLAY')
    controls = outer.column()
    ready = result_ready(data)
    if not ready and data.rms >= 0:
        controls.label(text='Inputs changed. Solve again.', icon='INFO')
    elif data.message:
        controls.label(text=data.message, icon='CHECKMARK' if ready else 'INFO')
    if ready:
        row = controls.row()
        row.enabled = not adjusting
        row.prop(data, 'show_preview', text='Reconstruction Preview', icon='HIDE_OFF' if data.show_preview else 'HIDE_ON', toggle=True)
    controls.separator()
    placement = controls.column()
    header = placement.row(align=True)
    header.enabled = not adjusting
    header.prop(data, 'show_placement', text='Placement', icon='TRIA_DOWN' if data.show_placement else 'TRIA_RIGHT', emboss=False)
    header.prop(data, 'world_reference', text='')
    if data.world_reference:
        header.prop(data, 'lock_world_reference', text='', icon='LOCKED' if data.lock_world_reference else 'UNLOCKED')
        refresh = header.row(align=True)
        refresh.enabled = ready and not adjusting
        refresh.operator('view3d.pinsolver_reconstruction_reference', text='', icon='FILE_REFRESH')
    if data.show_placement:
        inset = placement.split(factor=.06)
        inset.column()
        placement = inset.column()
        if reference_locked(data):
            placement.label(text='World Reference Locked', icon='LOCKED')
        scale = placement.row()
        scale.enabled = ready
        scale.prop(data, 'scale')
        options = placement.column()
        options.enabled = ready and not reference_locked(data)
        options.prop(data, 'placement_pivot')
        row = options.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('view3d.pinsolver_reconstruction_placement', text='Finish Placement' if adjusting else 'Adjust Placement',
                     icon='CHECKMARK' if adjusting else 'ORIENTATION_GIMBAL', depress=adjusting)
        cancel = row.row(align=True)
        cancel.enabled = adjusting
        cancel.operator('view3d.pinsolver_reconstruction_placement', text='', icon='LOOP_BACK').revert = True
        apply_row = placement.row()
        apply_row.enabled = ready and not adjusting
        apply_row.operator('view3d.pinsolver_reconstruction_apply_transform', icon='CHECKMARK')
        placement.prop(data, 'show_transform_values', icon='TRIA_DOWN' if data.show_transform_values else 'TRIA_RIGHT', emboss=False)
        if data.show_transform_values:
            inset = placement.split(factor=.06)
            inset.column()
            fields = inset.column()
            fields.enabled = ready and not reference_locked(data) and not adjusting
            fields.prop(data, 'offset_location')
            fields.prop(data, 'offset_rotation')
        placement.prop(data, 'show_scale_reference', text='Scale Reference',
                      icon='TRIA_DOWN' if data.show_scale_reference else 'TRIA_RIGHT', emboss=False)
        if data.show_scale_reference:
            inset = placement.split(factor=.06)
            inset.column()
            column = inset.column()
            column.enabled = ready and not adjusting and data.world_reference is not None
            column.prop_search(data, 'scale_reconstructed_pin', data, 'pins', text='Pin')
            row = column.row(align=True)
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator('view3d.pinsolver_reconstruction_scale_pick',text='',icon='EYEDROPPER',depress=_scale_picker is not None)
            tools = row.row(align=True)
            tools.enabled = _scale_picker is None
            tools.operator_context = 'EXEC_DEFAULT'
            tools.operator('view3d.pinsolver_reconstruction_scale_point',text='',icon='PIVOT_CURSOR').action = 'CURSOR'
            tools.operator('view3d.pinsolver_reconstruction_scale_point',text='Raycast',icon='CON_TRACKTO').action = 'RAYCAST'
            column.operator('view3d.pinsolver_reconstruction_scale', icon='DRIVER_DISTANCE')
            coordinates = column.column()
            coordinates.enabled = _scale_picker is None
            coordinates.prop(data,'scale_point',text='Scene Point')
        placement.prop(data, 'show_ground', text='Ground Alignment', icon='TRIA_DOWN' if data.show_ground else 'TRIA_RIGHT', emboss=False)
        if data.show_ground:
            inset = placement.split(factor=.06)
            inset.column()
            ground = inset.column()
            ground.enabled = ready and not reference_locked(data) and not adjusting
            for field in ('ground_origin', 'ground_x', 'ground_plane'):
                row = ground.row(align=True)
                row.prop_search(data, field, data, 'pins')
                row.operator_context = 'INVOKE_DEFAULT'
                row.operator('view3d.pinsolver_reconstruction_ground_pick', text='', icon='EYEDROPPER',
                             depress=_ground_picker is not None and _ground_picker.field == field).field = field
            ground.prop(data, 'ground_to_cursor')
            row = ground.row(align=True)
            row.operator('view3d.pinsolver_reconstruction_ground', icon='AXIS_TOP').flip = False
            row.operator('view3d.pinsolver_reconstruction_ground', text='Flip Normal', icon='ARROW_LEFTRIGHT').flip = True
    controls.separator(factor=1.6)
    controls.label(text='Output', icon='OUTPUT')
    row = controls.row()
    row.enabled = ready and _editor is None and not adjusting
    row.operator('view3d.pinsolver_reconstruction_points', icon='EMPTY_AXIS')
    row = controls.row()
    row.enabled = ready and _editor is None and not adjusting
    row.operator('view3d.pinsolver_reconstruction_layout', icon='FORWARD')


def draw_editor_guide(context):
    mode = _scale_picker or _ground_picker or _placement_editor or _editor
    if mode is None or context.area != mode.area or context.region.type != 'WINDOW':
        return
    left, right = 16., context.region.width-16.
    for region in mode.area.regions:
        if region.type == 'UI' and mode.space.show_region_ui and region.width > 1:
            right = min(right, region.x-context.region.x-12)
        elif region.type == 'TOOLS' and mode.space.show_region_toolbar and region.width > 1:
            left = max(left, region.x+region.width-context.region.x+12)
    settings = context.scene.pinsolver_settings
    lines = (
            ('PinSolver - 2D Pin Editor', 100, 18, (.2, .8, 1., settings.overlay_opacity)),
            ('Drag 2D Pins | A: Add | X: Remove Hovered', 75, 13, (1., 1., 1., .9*settings.overlay_opacity)),
            ('Arrows / PgUp/PgDn: View | Esc/RMB: Finish', 55, 13, (1., 1., 1., .9*settings.overlay_opacity)),
            ('Shift+Drag: Precision Move', 35, 13, (1., 1., 1., .9*settings.overlay_opacity)))
    if _editor is not None and getattr(_editor, 'single_pick', False):
        lines = (('PinSolver - Pick 2D Pin', 80, 18, (.2, .8, 1., settings.overlay_opacity)),
                 ('LMB: Place Pin | Esc/RMB: Finish', 55, 13, (1., 1., 1., .9*settings.overlay_opacity)),
                 ('Shift+Drag: Precision Move', 35, 13, (1., 1., 1., .9*settings.overlay_opacity)))
    if _placement_editor:
        lines = (('PinSolver - Placement', 80, 18, (.2, .8, 1., settings.overlay_opacity)),
                 ('G: Move | R: Rotate | S: Scale | Gizmo: Adjust', 55, 13, (1., 1., 1., .9*settings.overlay_opacity)),
                 ('Enter/RMB: Finish | Esc: Revert', 35, 13, (1., 1., 1., .9*settings.overlay_opacity)))
    if _ground_picker:
        lines = (('PinSolver - Pick Ground Pin', 80, 18, (.2, .8, 1., settings.overlay_opacity)),
                 ('LMB: Select Pin | Esc/RMB: Cancel', 55, 13, (1., 1., 1., .9*settings.overlay_opacity)))
    if _scale_picker:
        lines = (('PinSolver - Pick Scale Point',80,18,(.2,.8,1.,settings.overlay_opacity)),
                 ('LMB: Pick Scene Surface | Alt: Snap',55,13,(1.,1.,1.,.9*settings.overlay_opacity)),
                 ('Esc/RMB: Cancel',35,13,(1.,1.,1.,.9*settings.overlay_opacity)))
    for text, y, size, color in lines:
        blf.size(0, size)
        width, _ = blf.dimensions(0, text)
        blf.position(0, max(left, (left+right-width)/2), y, 0)
        blf.color(0, *color)
        blf.draw(0, text)


@defer_camera_format_in_draw
def draw_camera_pins(lens_points=None, restore=False):
    from .. import depth_pick
    if depth_pick._rendering:
        return
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from .. import draw_shape, draw_circle_outline
    context = bpy.context
    camera = context.scene.camera if context.scene else None
    if not camera or camera.pinsolver_data.ui_mode != 'RECONSTRUCTION' or not context.region_data:
        return
    if not restore:
        draw_editor_guide(context)
    if not restore and magnifier.defer_pin_overlays(context):
        return
    if _ground_picker is not None and result_ready(context.scene.pinsolver_reconstruction):
        for index, point in ground_pick_positions(context):
            pin = context.scene.pinsolver_reconstruction.pins[index]
            radius = context.scene.pinsolver_settings.pin_radius+3
            draw_circle_outline(point.x, point.y, radius+(3 if index == _ground_picker.hover_index else 0), (*pin.color, 1.))
            if lens_points is not None:
                lens_points.append((point.x, point.y, radius+(3 if index == _ground_picker.hover_index else 0), (*pin.color, 1.), 'RING'))
    if not camera.pinsolver_data.show_overlays:
        return
    data = context.scene.pinsolver_reconstruction
    display_camera = viewport_camera(context)
    view = next((v for v in data.views if v.camera == display_camera or (display_camera and v.uid == display_camera.get('pinsolver_preview_view'))), None)
    if view is None:
        return
    settings = context.scene.pinsolver_settings
    if _editor is None and data.show_preview and result_ready(data) and settings.show_name_solve:
        blf.size(0, settings.text_size)
        for i, pin in enumerate(data.pins):
            if not pin.reconstructed:
                continue
            position = location_3d_to_region_2d(context.region, context.region_data, world_point(data, pin))
            if position is None:
                continue
            color = settings.text_color[:3] if settings.text_use_custom_color else pin.color
            alpha = settings.overlay_opacity * (1. if i == data.pin_index else .5)
            blf.position(0, position.x+10, position.y+10, 0)
            blf.color(0, *color, alpha)
            blf.draw(0, '3D: %s' % pin.name)
    bounds = camera_bounds(context, context.region, context.region_data)
    if bounds is None:
        return
    x, y, right, top = bounds
    order = [i for i in range(len(data.pins)) if i != data.pin_index]
    if data.pin_index < len(data.pins):
        order.append(data.pin_index)
    for i in order:
        pin = data.pins[i]
        obs = observation(pin, view.uid)
        if obs is None:
            continue
        try:
            uv = display_uv(view, obs.uv)
        except ValueError:
            continue
        px, py = x+uv[0]*(right-x), y+uv[1]*(top-y)
        alpha = settings.overlay_opacity * (1. if i == data.pin_index else .5)
        if not pin.enabled or not view.enabled or not obs.enabled:
            alpha *= .3
        radius = int(settings.pin_radius*1.2) if i == data.pin_index else settings.pin_radius
        draw_shape(px, py, radius, (*pin.color, alpha), 'CIRCLE')
        if lens_points is not None:
            lens_points.append((px, py, radius, (*pin.color, alpha), 'CIRCLE'))
        if _editor is not None and context.region == _editor.region and i == _editor.hover_index:
            draw_circle_outline(px, py, radius+3, (*pin.color, settings.overlay_opacity))
            if lens_points is not None:
                lens_points.append((px, py, radius+3, (*pin.color, settings.overlay_opacity), 'RING'))
        if settings.show_name_solve:
            color = settings.text_color[:3] if settings.text_use_custom_color else pin.color
            blf.size(0, settings.text_size)
            blf.position(0, px+10, py+10, 0)
            blf.color(0, *color, alpha)
            blf.draw(0, '2D: %s' % pin.name)


@defer_camera_format_in_draw
def draw_preview(lens_points=None, restore=False):
    from .. import depth_pick
    if depth_pick._rendering or _scale_picker is not None:
        return
    context = bpy.context
    sync_preview_display(context)
    if _editor is not None or not context.scene:
        return
    if context.scene.camera and context.scene.camera.pinsolver_data.ui_mode != 'RECONSTRUCTION':
        return
    if not context.scene.camera or not context.scene.camera.pinsolver_data.show_overlays:
        return
    data = context.scene.pinsolver_reconstruction
    if not data.show_preview or not result_ready(data):
        return
    if not restore and magnifier.defer_pin_overlays(context):
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    points = [world_point(data, pin) for pin in data.pins if pin.reconstructed]
    if points:
        shader.bind()
        shader.uniform_float('color', (.2, .9, .55, 1))
        marks = []
        for point in points:
            segments = []
            if lens_points is not None:
                from bpy_extras.view3d_utils import location_3d_to_region_2d
                center = location_3d_to_region_2d(context.region, context.region_data, point)
            for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                delta = Vector(axis) * (.015 * data.scale)
                marks.extend((point-delta, point+delta))
                if lens_points is not None and center is not None:
                    a = location_3d_to_region_2d(context.region, context.region_data, point-delta)
                    b = location_3d_to_region_2d(context.region, context.region_data, point+delta)
                    if a is not None and b is not None:
                        segments.append((tuple(a-center), tuple(b-center)))
            if segments:
                radius = max(Vector(p).length for line in segments for p in line)
                lens_points.append((center.x, center.y, radius, (.2, .9, .55, 1.), tuple(segments)))
        batch_for_shader(shader, 'LINES', {'pos': marks}).draw(shader)
    if not camera_preview_needed(data):
        return
    for i, view in enumerate(enabled_views(data)):
        matrix = np.array(view.estimated_intrinsics).reshape(3, 3)
        width, height = view_size(view)
        pose = camera_matrix(data, view)
        corners = []
        for x, y in ((0, 0), (width, 0), (width, height), (0, height)):
            depth = view.camera.data.display_size/max(width/matrix[0, 0], height/matrix[1, 1])
            local = Vector(((x - matrix[0, 2]) / matrix[0, 0], -(y - matrix[1, 2]) / matrix[1, 1], -1))*depth
            scale = view.camera.matrix_world.to_scale()
            local = Vector((local.x*scale.x, local.y*scale.y, local.z*scale.z))
            corners.append(pose @ local)
        lines = []
        for j in range(4):
            lines.extend((pose.translation, corners[j], corners[j], corners[(j + 1) % 4]))
        shader.bind()
        shader.uniform_float('color', (*colorsys.hsv_to_rgb((i * .33) % 1, .6, 1), 1))
        batch_for_shader(shader, 'LINES', {'pos': lines}).draw(shader)


classes = (ReconstructionObservation, ReconstructionPin, ReconstructionView, ReconstructionSettings, ReconstructionCameraFormat,
           PINSOLVER_OT_reconstruction_view, PINSOLVER_OT_reconstruction_images,
           PINSOLVER_OT_reconstruction_background_to_clip, PINSOLVER_OT_reconstruction_camera_settings,
           PINSOLVER_OT_reconstruction_pin, PINSOLVER_OT_reconstruction_solve,
           PINSOLVER_OT_reconstruction_lens_group,
           PINSOLVER_OT_reconstruction_select_view,
           PINSOLVER_OT_reconstruction_toggle_distortion,
           PINSOLVER_OT_reconstruction_pin_status,
           PINSOLVER_OT_reconstruction_observation,
           PINSOLVER_OT_reconstruction_frame,
           PINSOLVER_OT_reconstruction_scale, PINSOLVER_OT_reconstruction_scale_point,PINSOLVER_OT_reconstruction_scale_pick,
           PINSOLVER_OT_reconstruction_ground, PINSOLVER_OT_reconstruction_ground_pick, PINSOLVER_OT_reconstruction_placement,
           PINSOLVER_OT_reconstruction_reference,
           PINSOLVER_OT_reconstruction_points,
           PINSOLVER_OT_reconstruction_apply_transform,
           PINSOLVER_OT_reconstruction_apply_cameras, PINSOLVER_OT_reconstruction_layout, PINSOLVER_OT_reconstruction_edit,
           PINSOLVER_UL_reconstruction_views, PINSOLVER_UL_reconstruction_pins)


def initialize_scene_state():
    if not hasattr(bpy.types.Scene, 'pinsolver_reconstruction'):
        return None
    # Addon enable runs with restricted bpy.data until registration finishes.
    if not hasattr(bpy.data, 'scenes'):
        return .1
    migrate_views()
    remember_camera_formats()
    return None


def register():
    global _preview_handle, _pins_handle
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.pinsolver_reconstruction = PointerProperty(type=ReconstructionSettings)
    bpy.types.Object.pinsolver_reconstruction_format = PointerProperty(type=ReconstructionCameraFormat)
    _preview_handle = bpy.types.SpaceView3D.draw_handler_add(draw_preview, (), 'WINDOW', 'POST_VIEW')
    _pins_handle = bpy.types.SpaceView3D.draw_handler_add(draw_camera_pins, (), 'WINDOW', 'POST_PIXEL')
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
        handlers.append(stop_editor)
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        handlers.append(format_handler)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        handlers.append(remember_camera_formats)
    bpy.app.handlers.load_post.append(migrate_views)
    bpy.app.handlers.save_pre.append(restore_preview_display)
    bpy.app.handlers.save_post.append(preview_after_save)
    if initialize_scene_state() is not None and not bpy.app.timers.is_registered(initialize_scene_state):
        bpy.app.timers.register(initialize_scene_state, first_interval=0., persistent=True)


def unregister():
    global _preview_handle, _pins_handle
    if bpy.app.timers.is_registered(initialize_scene_state):
        bpy.app.timers.unregister(initialize_scene_state)
    stop_editor()
    restore_preview_display()
    if bpy.app.timers.is_registered(flush_preview_display):
        bpy.app.timers.unregister(flush_preview_display)
    if _pins_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_pins_handle, 'WINDOW')
        _pins_handle = None
    if _preview_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_preview_handle, 'WINDOW')
        _preview_handle = None
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
        if stop_editor in handlers:
            handlers.remove(stop_editor)
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        if format_handler in handlers:
            handlers.remove(format_handler)
    for scene in bpy.data.scenes:
        sync_display_optics(scene,restore=True)
    if bpy.app.timers.is_registered(flush_camera_formats):
        bpy.app.timers.unregister(flush_camera_formats)
    _format_pending.clear()
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        if remember_camera_formats in handlers:
            handlers.remove(remember_camera_formats)
    if migrate_views in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(migrate_views)
    if restore_preview_display in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(restore_preview_display)
    if preview_after_save in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.remove(preview_after_save)
    _format_cameras.clear()
    del bpy.types.Object.pinsolver_reconstruction_format
    del bpy.types.Scene.pinsolver_reconstruction
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
