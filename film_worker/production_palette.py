"""Built-in semantic body and scene materials for the white-model workflow."""
import re
from functools import lru_cache

if __package__:
    from .engineering_checks import EngineeringValidationError
else:
    from engineering_checks import EngineeringValidationError


PALETTE_VERSION = 2
# Numeric sRGB values in 正式规范/要求/b81ed96358dc90de1e6f944aff6667df.png.
PALETTE = {
    "lead": ("主角", "#D63A3A"),
    "second": ("第二角色", "#2962D9"),
    "third": ("第三角色", "#2E9E57"),
    "fourth": ("第四角色", "#D49917"),
    "foreground": ("前景", "#8C5F38"),
    "background": ("背景", "#A9A9A9"),
    "distant_interactive": ("远处可交互物体", "#D1649A"),
    "nearby_interactive": ("周围可交互物体", "#D87929"),
    "light": ("光源", "#F5F5F5"),
    "special": ("其他特殊目标", "#7848C2"),
    "extra": ("其他人物", "#787878"),
    "prop": ("普通道具", "#989898"),
}
ACTOR_ROLES = {"lead", "second", "third", "fourth", "extra"}
PROP_ROLES = PALETTE.keys() - ACTOR_ROLES
ROLE_PROPERTY = "movie_palette_role"
VERSION_PROPERTY = "movie_palette_version"
KEY_ENERGY = 2.2


def prompt_table():
    return "\n".join(f"- `{role}` {label} `{hex_value}`"
                     for role, (label, hex_value) in PALETTE.items())


def color(hex_value):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", hex_value):
        raise ValueError(f"颜色请用 #RRGGBB，收到 {hex_value!r}")
    srgb = [int(hex_value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1,)


@lru_cache(None)
def material(hex_value, template=None):
    import bpy

    mat = template.copy() if template is not None else bpy.data.materials.new(hex_value)
    mat.name = hex_value
    mat.diffuse_color = color(hex_value)
    if template is not None and not mat.use_nodes:
        return mat
    mat.use_nodes = True
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            node.inputs["Base Color"].default_value = mat.diffuse_color
            if template is None:
                node.inputs["Roughness"].default_value = .78
    return mat


def apply_palette(obj, role, *, body_template=None):
    if not isinstance(role, str) or role not in PALETTE or obj.type != "MESH":
        raise ValueError(f"{obj.name} 的配色类别无效：{role!r}")
    if obj.get("movie_actor_body"):
        if role not in ACTOR_ROLES:
            raise EngineeringValidationError(f"{obj.name} 缺少有效的人物角色色")
        # Only the compiler has a pristine L3 template. The shared DATA slot may
        # have been edited by a scene script after the OBJECT override was made.
        if body_template is None:
            if obj.get(ROLE_PROPERTY) != role:
                raise EngineeringValidationError(f"{obj.name} 的人体配色类别已改变")
            check_body(obj, role)
            return
    body = material(PALETTE[role][1], body_template)
    if not obj.material_slots:
        obj.data.materials.append(body)
    obj.material_slots[0].link = "OBJECT"
    obj.material_slots[0].material = body
    obj[ROLE_PROPERTY] = role


def check_body(obj, role):
    """Check the material Blender actually shades, independent of its display name."""
    slot = obj.material_slots[0] if obj.material_slots else None
    mat = slot.material if slot and slot.link == "OBJECT" else None
    tree = mat.node_tree if mat and mat.use_nodes else None
    if not tree or mat.animation_data or tree.animation_data:
        raise EngineeringValidationError(f"{obj.name} 的 L3 主体需要固定的对象材质")
    output = tree.get_output_node("CYCLES")
    surface = output.inputs["Surface"] if output else None
    shader = surface.links[0].from_node if surface and surface.is_linked else None
    if not shader or shader.type != "BSDF_PRINCIPLED" or shader.mute:
        raise EngineeringValidationError(f"{obj.name} 的 L3 主体着色器已改变")
    expected = color(PALETTE[role][1])
    base = shader.inputs["Base Color"]
    strength = shader.inputs["Emission Strength"]
    if (base.is_linked or strength.is_linked or strength.default_value != 0
            or any(abs(a - b) > 1e-6 for actual in (base.default_value, mat.diffuse_color)
                   for a, b in zip(actual, expected, strict=True))):
        raise EngineeringValidationError(f"{obj.name} 的 L3 主体应为 {PALETTE[role][1]}，不可叠加自发光或贴图")


def admit_skylight(meshes, actors):
    """Treat a broad background roof over the cast like a studio ceiling.

    Decide once per compiled shot. Keep the roof in camera and reflections,
    letting the existing sun and diffuse sky light reach the set below it.
    """
    from mathutils import Vector

    cast = [(parts["torso"].matrix_world.translation,
             max((part.matrix_world @ Vector(v)).z for part in parts.values() for v in part.bound_box))
            for parts in actors.values() if not parts["torso"].hide_render]
    if not cast:
        return
    # Probe a cone above the hips. A lintel, a distant roof or the empty
    # centre of a frame can overlap a bounding box without covering the sky.
    rays = [Vector((x, y, 1.5)) for x, y in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))]
    for obj in meshes:
        if obj.get(ROLE_PROPERTY) != "background" or obj.hide_render:
            continue
        bottom = min((obj.matrix_world @ Vector(v)).z for v in obj.bound_box)
        local = obj.matrix_world.inverted_safe()
        for center, top in cast:
            if bottom <= top:
                continue
            origin = local @ center
            if all(obj.ray_cast(origin, local.to_3x3() @ ray)[0] for ray in rays):
                obj.visible_shadow = obj.visible_diffuse = False
                break


def prepare_palette(scene):
    """Use identical color management for the draft, review, and delivered scene."""
    scene.display_settings.display_device = "sRGB"
    view = scene.view_settings
    view.view_transform, view.look = "Standard", "None"
    view.exposure, view.gamma = 0, 1
    view.use_curve_mapping = False
    if hasattr(view, "use_white_balance"):
        view.use_white_balance = False
    scene.render.image_settings.color_management = "FOLLOW_SCENE"
    # Keep the authored light directions and key/rim ratio. Strong tinted
    # sunlight and exposure compensation can wash saturated body colors out.
    lights = {obj.data for obj in scene.objects if obj.type == "LIGHT"}
    suns = [light for light in lights if light.type == "SUN"]
    factor = KEY_ENERGY / max([KEY_ENERGY, *(light.energy for light in suns)])
    for light in lights:
        light.color = (1, 1, 1)
        if light.type == "SUN":
            light.energy *= factor
    if scene.world and scene.world.node_tree:
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs["Color"].default_value = color(PALETTE["background"][1])
                node.inputs["Strength"].default_value = 1
    scene.cycles.max_bounces = max(1, scene.cycles.max_bounces)
    # Don't reuse prop shaders that a detail script might have edited in place.
    material.cache_clear()
    for obj in scene.objects:
        if ROLE_PROPERTY in obj:
            apply_palette(obj, obj[ROLE_PROPERTY])
