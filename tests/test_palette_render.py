"""Check the saved L3 materials across real Blender compile and render preparation runs."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from film_worker import blender_author, settings
from film_worker.actor_guard import ACTOR_GEOMETRY
from film_worker.production_palette import PALETTE_VERSION


HERE = settings.ROOT / "film_worker"
MODEL = HERE / "assets/基础模型.blend"
# Independent of production_palette so a change to the palette itself is detected.
COLORS = {"lead": "#D63A3A", "second": "#2962D9", "third": "#2E9E57", "fourth": "#D49917"}

DETAILS = """
scene.view_settings.exposure = .36
scene.view_settings.gamma = 1.25
scene.view_settings.view_transform = 'AgX'
scene.objects['Key'].data.color = (1, .1, .4)
scene.objects['Key'].data.energy = 4.5
background = next(n for n in scene.world.node_tree.nodes if n.type == 'BACKGROUND')
background.inputs['Strength'].default_value = 1.61
for parts in joints[1].values():
    for obj in parts.values():
        # The mesh template is shared. The effective body material is an object override.
        template = obj.data.materials[0]
        shader = next(n for n in template.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        shader.inputs['Base Color'].default_value = (.95, .4, .5, 1)
        shader.inputs['Emission Strength'].default_value = .28
        shader.inputs['Emission Color'].default_value = (.8, .8, .8, 1)
        if not shader.inputs['Base Color'].is_linked:
            pink = template.node_tree.nodes.new('ShaderNodeRGB')
            pink.outputs[0].default_value = (1, .03, .6, 1)
            template.node_tree.links.new(pink.outputs[0], shader.inputs['Base Color'])
"""

CHECK_SAVED = f"""
import bpy, json, os, sys
from pathlib import Path
from mathutils import Color
sys.path.insert(0, {str(HERE)!r})
from actor_guard import assert_unchanged, material_signature

def hex_color(rgba):
    srgb = Color(rgba[:3]).from_scene_linear_to_srgb()
    return '#' + bytes(round(v * 255) for v in srgb).hex().upper()

scene = bpy.context.scene
assert scene.get('movie_palette_version') == {PALETTE_VERSION}, scene.get('movie_palette_version')
with bpy.data.libraries.load({str(MODEL)!r}, link=False) as (_, loaded):
    loaded.objects = ['L3']
source = loaded.objects[0].data
marker = material_signature(source.materials[1])
marker_faces = sum(p.material_index == 1 for p in source.polygons)
assert marker_faces > 0
for role, expected in {COLORS!r}.items():
    parts = [o for o in scene.objects[role].children_recursive if o.get('movie_actor_body')]
    assert len(parts) == 10, (role, len(parts))
    assert sum(p.material_index == 1 for o in parts for p in o.data.polygons) == marker_faces, role
    for obj in parts:
        assert obj.get('movie_palette_role') == role, (role, obj.name)
        assert material_signature(obj.material_slots[1].material) == marker, obj.name
        body = obj.material_slots[0].material
        surface = body.node_tree.get_output_node('CYCLES').inputs['Surface']
        shader = surface.links[0].from_node
        assert shader.type == 'BSDF_PRINCIPLED' and not shader.mute, obj.name
        base = shader.inputs['Base Color']
        strength = shader.inputs['Emission Strength']
        assert not strength.is_linked and strength.default_value == 0, (obj.name, strength.default_value)
        assert not base.is_linked, obj.name
        for value in (body.diffuse_color, base.default_value):
            assert hex_color(value) == expected, (obj.name, hex_color(value), expected)
assert scene.view_settings.exposure == 0, scene.view_settings.exposure
assert scene.view_settings.gamma == 1
assert scene.view_settings.view_transform == 'Standard' and scene.view_settings.look == 'None'
assert scene.display_settings.display_device == 'sRGB'
assert tuple(scene.objects['Key'].data.color) == (1, 1, 1)
assert abs(scene.objects['Key'].data.energy - 2.2) < 1e-5
background = next(n for n in scene.world.node_tree.nodes if n.type == 'BACKGROUND')
assert background.inputs['Strength'].default_value == 1
assert hex_color(background.inputs['Color'].default_value) == '#A9A9A9'
snapshot = Path(os.environ['MOVIE_ACTOR_GEOMETRY'])
assert_unchanged(scene, json.loads(snapshot.read_text(encoding='utf-8')))
"""


@unittest.skipUnless(os.getenv("FILM_WORKER_TEST_MEDIA") == "1", "requires local Blender")
class PaletteRenderTests(unittest.TestCase):
    def setUp(self):
        self.blender = os.getenv("FILM_TEST_BLENDER") or settings.resolve_tools(settings.DEFAULTS)["blender"]
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="film-palette-")))
        stage = root / "scene"
        self.scene = stage / "scene.blend"
        self.timeline = root / "intake/timeline.json"
        self.snapshot = stage / ACTOR_GEOMETRY
        settings.atomic_json(self.timeline, dict(pts=[0, 1], width=320, height=180, fps="24"))
        objects = {role: dict(kind="actor", palette_role=role) for role in COLORS}
        tracks = {role: [dict(f=1, at=[index - 1.5, 0, 0])] for index, role in enumerate(COLORS)}
        shot = dict(start=1, end=2, description="Four actors", tracks=tracks,
                    camera=[dict(f=1, eye=[0, -6, 1], aim=[0, 0, 1])])
        settings.atomic_json(stage / "shot-plan.json", dict(objects=objects, shots=[shot]))
        (stage / "scene_details.py").write_text(DETAILS, encoding="utf-8")

    def compile_scene(self, version=PALETTE_VERSION):
        stage = self.scene.parent
        context = dict(timeline=str(self.timeline), model=str(MODEL), palette_version=version)
        settings.atomic_json(stage / "draft-context.json", context)
        self.run_blender("-P", HERE / "compile_shots.py", "--", stage)

    def run_blender(self, *args, expect_rejection=False):
        command = [self.blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                   *map(str, args)]
        with blender_author.background_environment(self.blender) as env:
            env.update(MOVIE_BUILTIN_RULES="1", MOVIE_JOB_TIMELINE=str(self.timeline),
                       MOVIE_ACTOR_GEOMETRY=str(self.snapshot))
            result = subprocess.run(command, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
        log = result.stdout + result.stderr
        if expect_rejection:
            self.assertNotEqual(result.returncode, 0, log)
            self.assertIn("actor_guard.py", log)
            self.assertIn("EngineeringValidationError", log)
        else:
            self.assertEqual(result.returncode, 0, log)

    def test_saved_palette_survives_template_emission_and_repeated_preparation(self):
        self.compile_scene()
        original = self.snapshot.read_bytes()
        self.run_blender(self.scene, "--python-expr", CHECK_SAVED)
        # Exercise render preparation independently of the draft's exposure reset.
        edit = "import bpy\nbpy.context.scene.view_settings.exposure = .36"
        for extra in (("--python-expr", edit), ()):
            self.run_blender(self.scene, *extra, "-P", HERE / "prepare_render.py")
            self.assertEqual(self.snapshot.read_bytes(), original)
            self.run_blender(self.scene, "--python-expr", CHECK_SAVED)

    def test_recompiled_v1_plan_produces_a_current_palette_scene(self):
        self.compile_scene(version=1)
        self.run_blender(self.scene, "--python-expr", CHECK_SAVED)

    def test_frozen_unversioned_scene_retains_its_color_management(self):
        self.compile_scene()
        edit = "import bpy\ns=bpy.context.scene\ndel s['movie_palette_version']\ns.view_settings.exposure=.36"
        self.run_blender(self.scene, "--python-expr", edit, "-P", HERE / "prepare_render.py")
        self.run_blender(self.scene, "--python-expr", "import bpy\nassert abs(bpy.context.scene.view_settings.exposure-.36)<1e-5")

    def test_prepare_still_rejects_emission_on_the_effective_body_material(self):
        self.compile_scene()
        edit = """import bpy
obj = next(o for o in bpy.context.scene.objects if o.get('movie_actor_body'))
body = obj.material_slots[0].material
shader = next(n for n in body.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
shader.inputs['Emission Strength'].default_value = .28
"""
        self.run_blender(self.scene, "--python-expr", edit, "-P", HERE / "prepare_render.py", expect_rejection=True)
