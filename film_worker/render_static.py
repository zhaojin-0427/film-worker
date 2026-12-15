"""Prove adjacent frames equivalent within one immutable, rigid Cycles scene."""

TRANSFORMS = {'location', 'scale', 'rotation_quaternion', 'rotation_euler', 'hide_render', 'hide_viewport'}
SHADERS = {'BSDF_PRINCIPLED', 'OUTPUT_MATERIAL', 'EMISSION', 'OUTPUT_LIGHT', 'BACKGROUND', 'OUTPUT_WORLD'}


def fixed_shader(data):
    if data is None:
        return True
    tree = data.node_tree
    return not data.animation_data and (not tree or (
        not tree.animation_data and all(node.type in SHADERS for node in tree.nodes)))


def add_channels(data, allowed, channels):
    animation = data.animation_data
    if not animation:
        return True
    if (animation.drivers or animation.nla_tracks or animation.use_tweak_mode
            or animation.action_blend_type != 'REPLACE' or animation.action_influence != 1
            or animation.action_extrapolation != 'HOLD'):
        return False
    action = animation.action
    if action is None:
        return True
    if len(action.layers) != 1 or len(action.layers[0].strips) != 1:
        return False
    strip = action.layers[0].strips[0]
    if strip.type != 'KEYFRAME' or animation.action_slot is None:
        return False
    # A camera and its lens can share an Action but use different slots.
    bag = strip.channelbag(animation.action_slot)
    if bag is None:
        return False
    for curve in bag.fcurves:
        if curve.data_path not in allowed or curve.modifiers or curve.sampled_points:
            return False
        if len(curve.keyframe_points) > 1:
            channels.append(curve)
    return True


def rigid_channels(scene, handlers):
    render, cycles = scene.render, scene.cycles
    if (render.engine != 'CYCLES' or render.image_settings.file_format != 'PNG'
            or render.use_stamp or render.use_motion_blur or render.use_multiview
            or render.use_freestyle or render.frame_map_old != render.frame_map_new
            or cycles.use_animated_seed or cycles.time_limit or cycles.use_guiding or cycles.shading_system
            or (cycles.use_denoising and cycles.denoiser != 'OPENIMAGEDENOISE')
            or scene.animation_data or scene.background_set or scene.rigidbody_world
            or (scene.sequence_editor and scene.sequence_editor.strips)
            or scene.compositing_node_group or getattr(scene, 'compositor_effects', None)
            or not fixed_shader(scene.world) or len(scene.view_layers) != 1
            or scene.view_layers[0].material_override or getattr(scene.view_layers[0], 'world_override', None)):
        return None
    if any(getattr(handlers, name) for name in dir(handlers)
           if name.startswith(('frame_change_', 'depsgraph_update_', 'render_', 'composite_'))):
        return None
    channels = []
    objects = set(scene.objects)
    if scene.camera not in objects or any(m.camera and m.camera not in objects for m in scene.timeline_markers):
        return None
    for obj in objects:
        if (obj.type not in {'CAMERA', 'EMPTY', 'LIGHT', 'MESH'} or obj.instance_type != 'NONE'
                or obj.modifiers or obj.constraints or obj.rigid_body or obj.particle_systems
                or (obj.parent and (obj.parent not in objects or obj.parent_type != 'OBJECT'))
                or not add_channels(obj, TRANSFORMS, channels)):
            return None
        data = obj.data
        if obj.type == 'MESH':
            if (data.animation_data or data.shape_keys
                    or any(not fixed_shader(slot.material) for slot in obj.material_slots)):
                return None
        elif obj.type == 'LIGHT':
            if data.type != 'SUN' or not fixed_shader(data):
                return None
        elif obj.type == 'CAMERA':
            if data.type != 'PERSP' or data.dof.use_dof or not add_channels(data, {'lens'}, channels):
                return None
    return channels


def static_neighbors(scene, handlers, numbers):
    """Only compare requested neighbors. Include hidden and render-only objects' channels."""
    try:
        candidates = {n for a, n in zip(numbers, numbers[1:]) if a + 1 == n}
        if not candidates:
            return set()
        channels = rigid_channels(scene, handlers)
        if channels is None:
            return set()
        candidates.difference_update(m.frame for m in scene.timeline_markers if m.camera)
        # A viewport matrix may be stale for render-only objects. For this restricted
        # graph all time dependence is in the active camera and the raw action curves.
        for curve in channels:
            candidates = {n for n in candidates if curve.evaluate(n - 1) == curve.evaluate(n)}
            if not candidates:
                break
        return candidates
    except (AttributeError, IndexError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError) as exc:
        print(f'无法确认相邻帧完全静止，逐帧渲染：{exc}', flush=True)
        return set()
