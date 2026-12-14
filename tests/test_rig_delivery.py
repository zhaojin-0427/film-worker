"""Exercise the Blender export command against a real two-shot L3 scene."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from film_worker import blender_author, settings


HERE = settings.ROOT / "film_worker"
EXPORTER = HERE / "rig_delivery.py"


@unittest.skipUnless(os.getenv("FILM_WORKER_TEST_MEDIA") == "1", "requires local Blender")
class RigDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.blender = os.getenv("FILM_TEST_BLENDER") or settings.resolve_tools(settings.DEFAULTS)["blender"]
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "approved.blend"
        self.output = self.root / "model_3d/scene.blend"
        self.report = self.root / "meta/rig.json"

    def run_blender(self, *args, success=True):
        command = [self.blender, "-b", "--disable-autoexec", "--python-exit-code", "1", *map(str, args)]
        with blender_author.background_environment(self.blender) as env:
            result = subprocess.run(command, capture_output=True, timeout=90, env=env, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    def create(self, setup=""):
        self.run_blender("--factory-startup", "--python-expr", f"""import bpy, sys, json
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
scene = bpy.context.scene
scene.frame_end = 6
folder = Path({str(self.root)!r})
{setup}
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath={str(self.input)!r})
""")

    def export(self):
        original = self.input.read_bytes()
        self.run_blender(self.input, "-P", EXPORTER, "--", self.output, self.report)
        self.assertEqual(original, self.input.read_bytes())
        self.assertTrue(self.output.is_file())
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertIs(result["verified"], True)
        self.assertEqual(result["frames"], 6)
        self.assertLess(result["max_matrix_error"], 1e-5)
        return result

    def test_two_shots_reopen_with_moves_and_editable_bone_parented_props(self):
        self.create(f"""from compile_shots import actor, key_rotation, rotation, span
from actor_guard import capture
for start, end in [(1, 3), (4, 6)]:
    root, parts = actor('Dancer', dict(palette_role='lead'), scene.collection, Path({str(HERE / 'assets/基础模型.blend')!r}))
    for obj in parts.values():
        span(obj, start, end, 6)
    for frame in (start, end):
        root.location = (frame / 3, 0.2, 0.1)
        root.keyframe_insert(data_path='location', frame=frame)
        key_rotation(root, rotation((0, 0, 20 * frame)), frame)
        key_rotation(parts['upper_arm.L'], rotation((0, frame * 12, 0)), frame)
        key_rotation(parts['forearm.L'], rotation((frame * 18, 0, 20)), frame)
    if start == 1:
        cube = scene.objects['Cube']
        cube.parent = parts['forearm.L']
        cube.location = (0.25, 0.1, 0.0)
        span(cube, start, end, 6)
(folder / 'appearance.json').write_text(json.dumps(capture(scene)), encoding='utf-8')
""")
        result = self.export()
        self.assertEqual((result["armatures"], result["bones_per_actor"], result["bones_checked"]), (2, 11, 22))
        self.run_blender(self.output, "--python-expr", f"""import bpy, json, sys
from pathlib import Path
from mathutils import Quaternion
sys.path.insert(0, {str(HERE)!r})
from actor_guard import capture
scene = bpy.context.scene
before = json.loads(Path({str(self.root / 'appearance.json')!r}).read_text(encoding='utf-8'))
after = capture(scene)
assert before['geometry'] == after['geometry']
for name, appearance in before['appearance'].items():
    assert appearance[1:] == after['appearance'][name][1:]
assert '骨骼编辑说明.txt' in bpy.data.texts
assert scene.camera.name == 'Camera'
rigs = {{o['l3_actor']: o for o in scene.objects if o.type == 'ARMATURE'}}
assert set(rigs) == {{'Dancer', 'Dancer.001'}}
for frame, visible in [(1, 'Dancer'), (3, 'Dancer'), (4, 'Dancer.001'), (6, 'Dancer.001')]:
    scene.frame_set(frame)
    assert [name for name, rig in rigs.items() if not rig.hide_viewport] == [visible]
scene.frame_set(2)
rig = rigs['Dancer']
assert rig.pose.bones['forearm.L'].parent.name == 'upper_arm.L'
assert rig.pose.bones['thigh.L'].parent.name == 'root'
cube = scene.objects['Cube']
assert cube.parent.parent == rig and cube.parent.parent_bone == 'forearm.L'
location = cube.matrix_world.translation.copy()
bone = rig.pose.bones['upper_arm.L']
bone.rotation_quaternion = bone.rotation_quaternion @ Quaternion((0, 0, 1), 0.4)
bpy.context.view_layer.update()
assert (cube.matrix_world.translation - location).length > 0.02
""")

    def test_empty_cast_is_a_byte_identical_copy(self):
        self.create()
        self.assertEqual(self.export()["armatures"], 0)
        self.assertEqual(self.output.read_bytes(), self.input.read_bytes())

    def test_incomplete_actor_and_original_path_are_rejected(self):
        self.create("scene.objects['Cube']['movie_actor_body'] = True")
        original = self.input.read_bytes()
        for path in (self.output, self.input):
            self.run_blender(self.input, "-P", EXPORTER, "--", path, self.report, success=False)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual(self.input.read_bytes(), original)
