"""Compile frame identities for native, rigid shot plans. Also runs in Blender's Python."""
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .shot_draft import COMPILE_MODULES
else:
    from shot_draft import COMPILE_MODULES

SIGNATURES = '.preview-signatures.json'
HERE = Path(__file__).resolve().parent


def checksum(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def renderer_version():
    modules = ('compile_shots.py', *COMPILE_MODULES,
               'prepare_render.py', 'render_frames.py', 'render_static.py', 'hardware_blender.py')
    return checksum({path.name: file_hash(path) for pattern in modules for path in HERE.glob(pattern)})


def frame_signatures(stage, scene, timeline, plan):
    """Use evaluated transforms, including parents, interpolation and post-build corrections.

    The compiler creates only rigid primitives, rigid L3 parts, static materials and a sun.
    An arbitrary script could introduce e.g. render-only geometry or frame handlers, so in
    that case rely on actual rendered pair hashes for visual review only.
    """
    import bpy
    from actor_guard import material_signature

    context = json.loads((stage / 'draft-context.json').read_bytes())
    if (not context.get('palette_version') or (stage / 'scene_details.py').is_file()
            or scene.render.use_motion_blur or scene.animation_data or scene.world.animation_data
            or scene.world.node_tree.animation_data or getattr(scene, 'compositing_node_group', None)):
        return None
    world = next(node for node in scene.world.node_tree.nodes if node.type == 'BACKGROUND')
    base = checksum([bpy.app.version, str(bpy.app.build_hash), timeline, context['palette_version'],
                     file_hash(stage / context['model']), list(world.inputs[0].default_value),
                     world.inputs[1].default_value, scene.cycles.max_bounces, scene.cycles.use_denoising])
    materials, objects = {}, []
    for obj in scene.objects:
        if (obj.type not in ('CAMERA', 'LIGHT', 'MESH', 'EMPTY') or obj.modifiers or obj.instance_type != 'NONE'
                or obj.constraints or (obj.animation_data and obj.animation_data.drivers)):
            return None
        if obj.type == 'MESH':
            if obj.data.shape_keys or obj.data.animation_data:
                return None
            slots = []
            for slot in obj.material_slots:
                mat = slot.material
                if mat not in materials:
                    if mat and (mat.animation_data or (mat.node_tree and mat.node_tree.animation_data)):
                        return None
                    materials[mat] = material_signature(mat)
                slots.append(materials[mat])
            objects.append((obj, checksum([obj.name, slots, obj.get('movie_palette_role'),
                                           obj.visible_shadow, obj.visible_diffuse])))
        elif obj.type == 'LIGHT':
            light = obj.data
            if light.type != 'SUN' or light.animation_data or (light.node_tree and light.node_tree.animation_data):
                return None
            objects.append((obj, checksum([obj.name, light.energy, light.angle, list(light.color)])))

    def matrix(obj):
        return [list(row) for row in obj.matrix_world]

    signatures = []
    initial = scene.frame_current
    try:
        for shot in plan['shots']:
            specs = {name: plan['objects'][name] for name in shot['tracks']}
            fixed = checksum([base, shot['start'], shot['end'], shot.get('bars'), specs])
            for number in range(shot['start'], shot['end'] + 1):
                scene.frame_set(number)
                camera = scene.camera
                lens = camera.data
                if lens.type != 'PERSP' or lens.dof.use_dof:
                    return None
                view = [matrix(camera), lens.lens, lens.sensor_width, lens.sensor_fit, lens.shift_x,
                        lens.shift_y, lens.clip_start, lens.clip_end]
                visible = [(tag, matrix(obj)) for obj, tag in objects if not obj.hide_render]
                signatures.append(checksum([fixed, number, view, visible]))
        return signatures
    finally:
        scene.frame_set(initial)


def write_signatures(folder, stage, scene, timeline, plan):
    """Publish alongside the saved scene. Unsupported scenes invalidate any previous index."""
    try:
        values = frame_signatures(stage, scene, timeline, plan)
        data = dict(scene=file_hash(folder / 'scene.blend'), renderer=renderer_version(),
                    timeline=checksum(timeline), frames=values)
    except (AttributeError, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f'无法确认逐帧场景状态，使用全片试渲：{exc}', flush=True)
        data = {'frames': None}
    (folder / SIGNATURES).write_text(json.dumps(dict(data, digest=checksum(data))), encoding='utf-8')


def valid_hashes(values, count):
    return (isinstance(values, list) and len(values) == count
            and all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in values))


def read_signatures(stage, scene_hash, timeline):
    try:
        data = json.loads((stage / SIGNATURES).read_bytes())
        if not isinstance(data, dict):
            return None
        stored = data.pop('digest', None)
        if (stored == checksum(data)
                and data.get('scene') == scene_hash and data.get('timeline') == checksum(timeline)
                and data.get('renderer') == renderer_version() and not (stage / 'scene_details.py').is_file()
                and valid_hashes(data.get('frames'), len(timeline['pts']))):
            return data['frames']
    except (OSError, ValueError, TypeError):
        pass
    return None
