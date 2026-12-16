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
        self.assertNotIn('subframes_checked', result)
        self.assertNotIn('subframe_rotations_checked', result)
        self.assertNotIn('subframe_locations_checked', result)
        self.run_blender(self.output, "--python-expr", f"""import bpy, json, sys
from pathlib import Path
from mathutils import Quaternion, Vector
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
assert len(rig.pose.bones) == 11
assert rig.pose.bones['forearm.L'].parent.name == 'upper_arm.L'
assert rig.pose.bones['thigh.L'].parent.name == 'root'
cube = scene.objects['Cube']
assert cube.parent.parent == rig and cube.parent.parent_bone == 'forearm.L'
segments = [obj for obj in rig.children if obj.get('movie_actor_body')]
assert len(segments) == 10
originals = {{obj: obj.matrix_world.translation.copy() for obj in [*segments, cube]}}
shift = Vector((0.4, -0.2, 0.1))
rig.pose.bones['root'].location += shift
bpy.context.view_layer.update()
for obj, original in originals.items():
    assert (obj.matrix_world.translation - original - shift).length < 1e-5
location = cube.matrix_world.translation.copy()
bone = rig.pose.bones['upper_arm.L']
bone.rotation_quaternion = bone.rotation_quaternion @ Quaternion((0, 0, 1), 0.4)
bpy.context.view_layer.update()
assert (cube.matrix_world.translation - location).length > 0.02
""")

    def test_drivers_and_shared_nla_motion_are_baked_once(self):
        self.create(f"""from compile_shots import actor, key_rotation, rotation, span
root, parts = actor('Dancer', dict(palette_role='lead'), scene.collection, Path({str(HERE / 'assets/基础模型.blend')!r}))
arm = parts['forearm.L']
arm.driver_add('rotation_euler', 0).driver.expression = 'frame / 10.0'
arm.driver_add('show_name').driver.expression = 'frame > 3'
torso = parts['torso']
for f in (1, 6):
    key_rotation(torso, rotation((0, f * 10, 0)), f)
    torso.show_axis = f == 6
    torso.keyframe_insert(data_path='show_axis', frame=f)
animation = torso.animation_data
action = animation.action
animation.nla_tracks.new().strips.new('Motion', 1, action)
animation.action = None
cube = scene.objects['Cube']
cube.rotation_mode = 'QUATERNION'
cube.animation_data_create().action = action
cube.animation_data.action_slot = action.slots[0]
for obj in parts.values():
    span(obj, 1, 6, 6)
""")
        result = self.export()
        self.assertEqual(result["bones_checked"], 11)
        self.run_blender(self.output, "--python-expr", """import bpy, math
scene = bpy.context.scene
arm = scene.objects['Dancer · forearm.L']
torso = scene.objects['Dancer · torso']
cube = scene.objects['Cube']
assert [d.data_path for d in arm.animation_data.drivers] == ['show_name']
for frame in (1, 6):
    scene.frame_set(frame)
    assert arm.show_name == torso.show_axis == (frame == 6)
    assert abs(cube.rotation_quaternion.to_euler().y - math.radians(10 * frame)) < 1e-5
""")

    def test_fractional_rotations_follow_their_own_bones_and_sparse_parent_motion(self):
        shots = {"Dancer": {"thigh.L": [2.0625, 2.25, 2.5], "shin.L": [2.0625, 2.25, 2.5]},
                 "Dancer.001": {"upper_arm.R": [4.5], "forearm.R": [4.5, 5.375], "head": [5.5]}}
        self.create(f"""from compile_shots import actor, key_rotation, rotation, span
from rig_delivery import channel_bags
lib = Path({str(HERE / 'assets/基础模型.blend')!r})
other, still = actor('Other', dict(palette_role='second'), scene.collection, lib)
still['head'].keyframe_insert(data_path='show_axis', frame=2.5)
key_rotation(still['torso'], rotation((0, 0, 25)), 8.5)
key_rotation(still['head'], rotation((0, 0, 25)), 4.5)
key_rotation(still['head'], rotation((0, 0, 0)), 1)
for bag in channel_bags(still['head'].animation_data):
    for curve in bag.fcurves:
        if curve.data_path == 'rotation_quaternion':
            curve.mute = True
world = []
for first, schedule in zip((1,4), {shots!r}.values()):
    root, parts = actor('Dancer', dict(palette_role='lead'), scene.collection, lib)
    for obj in parts.values():
        span(obj, first, first + 2, 6)
    for t in (first, first + 2):
        key_rotation(root, rotation((0, 0, (t - first) * 65)), t)
        key_rotation(parts['torso'], rotation(((t - first) * 45, 0, 0)), t)
        for tag in schedule:
            key_rotation(parts[tag], rotation((0, 0, 0)), t)
    for tag, times in schedule.items():
        for i, t in enumerate(times):
            # An authored key on a flat interval must survive as an editable key.
            angle = 0 if tag == 'head' else (i + 1) * 17
            key_rotation(parts[tag], rotation((angle, 0, -angle / 3)), t)
    # Match the compiler's explicit linearization.
    for obj in (root, *parts.values()):
        for bag in channel_bags(obj.animation_data):
            for curve in bag.fcurves:
                if curve.data_path == 'rotation_quaternion':
                    for key in curve.keyframe_points:
                        key.interpolation = 'LINEAR'
    if 'forearm.R' in schedule:
        scene.objects['Cube'].parent = parts['forearm.R']
    for tag, times in schedule.items():
        for t in times:
            scene.frame_set(int(t), subframe=t % 1)
            for obj in [parts[tag]] + ([scene.objects['Cube']] if tag == 'forearm.R' else []):
                world.append((obj.name, t, [list(row) for row in obj.matrix_world]))
(folder / 'fractional.json').write_text(json.dumps(world))
""")
        result = self.export()
        times = [t for shot in shots.values() for keys in shot.values() for t in keys]
        self.assertEqual(result['subframes_checked'], len(set(times)))
        self.assertEqual(result['subframe_rotations_checked'], len(times))
        self.assertNotIn('subframe_locations_checked', result)
        self.run_blender(self.output, "--python-expr", f"""import bpy, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
from rig_delivery import channel_bags
scene = bpy.context.scene
for name, t, expected in json.loads(Path({str(self.root / 'fractional.json')!r}).read_text()):
    scene.frame_set(int(t), subframe=t % 1)
    assert np.max(np.abs(np.asarray(scene.objects[name].matrix_world) - expected)) < 1e-5, (name, t)
for rig in (o for o in scene.objects if o.type == 'ARMATURE'):
    schedule = {shots!r}.get(rig['l3_actor'], {{}})
    expected = {{rig.pose.bones[tag].path_from_id('rotation_quaternion'): times for tag, times in schedule.items()}}
    seen = set()
    for bag in channel_bags(rig.animation_data):
        for curve in bag.fcurves:
            keys = [k for k in curve.keyframe_points if not k.co.x.is_integer()]
            assert [k.co.x for k in keys] == expected.get(curve.data_path, []), (rig.name, curve.data_path)
            assert all(k.interpolation == 'LINEAR' for k in keys)
            if keys:
                seen.add((curve.data_path, curve.array_index))
    assert seen == {{(path, axis) for path in expected for axis in range(4)}}
""")

    def test_fractional_root_location_shares_checks_but_not_keys_with_rotations(self):
        self.create(f"""from compile_shots import actor, key_rotation, rotation
from rig_delivery import channel_bags
lib = Path({str(HERE / 'assets/基础模型.blend')!r})
root, parts = actor('Dancer', dict(palette_role='lead'), scene.collection, lib)
peer, _ = actor('Other', dict(palette_role='second'), scene.collection, lib)
shin = parts['shin.L']
for f in (1, 2, 3, 6):
    for obj in (root, peer):
        obj.keyframe_insert(data_path='location', frame=f)
for f, z in ((2.25, .1), (2.5, -.2), (2.875, .15)):
    root.location.z = z
    root.keyframe_insert(data_path='location', index=2, frame=f)
# The X key is authored even though this axis stays flat.
root.keyframe_insert(data_path='location', index=0, frame=2.25)
peer.location.y = .25
peer.keyframe_insert(data_path='location', index=1, frame=2.5)
root.keyframe_insert(data_path='location', index=1, frame=4.5)
peer.keyframe_insert(data_path='location', index=0, frame=9.5)
shin.keyframe_insert(data_path='location', frame=3.25)
for f, angle in ((1, 0), (2.25, 30), (3.5, 115), (6, 120)):
    key_rotation(root, rotation((0, 0, angle)), f)
for f, angle in ((1, 0), (2.5, 50), (2.75, 25), (6, 0)):
    key_rotation(shin, rotation((angle, 0, 0)), f)
for obj in (root, peer, shin):
    for bag in channel_bags(obj.animation_data):
        for curve in bag.fcurves:
            if obj == root and curve.data_path == 'location' and curve.array_index == 1:
                curve.mute = True
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
world = []
for i in range(33):
    scene.frame_set(2, subframe=i / 32)
    for obj in (root, shin, peer):
        world.append((obj.name, i, [list(row) for row in obj.matrix_world]))
(folder / 'world.json').write_text(json.dumps(world))
""")
        result = self.export()
        self.assertEqual(result['subframes_checked'], 5)
        self.assertEqual(result['subframe_rotations_checked'], 4)
        self.assertEqual(result['subframe_locations_checked'], 4)
        self.run_blender(self.output, '--python-expr', f"""import bpy, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
from rig_delivery import channel_bags
scene = bpy.context.scene
for name, i, world in json.loads(Path({str(self.root / 'world.json')!r}).read_text()):
    scene.frame_set(2, subframe=i / 32)
    assert np.max(np.abs(np.asarray(scene.objects[name].matrix_world) - world)) < 1e-5, (name, i)
for rig in (o for o in scene.objects if o.type == 'ARMATURE'):
    bones = rig.pose.bones
    location = bones['root'].path_from_id('location')
    expected = {{(location, 1): [2.5]}}
    if rig['l3_actor'] == 'Dancer':
        expected = {{(location, 0): [2.25], (location, 2): [2.25, 2.5, 2.875]}}
        for tag, times in [('root', [2.25, 3.5]), ('shin.L', [2.5, 2.75])]:
            for axis in range(4):
                expected[bones[tag].path_from_id('rotation_quaternion'), axis] = times
    for bag in channel_bags(rig.animation_data):
        for curve in bag.fcurves:
            keys = [k for k in curve.keyframe_points if not k.co.x.is_integer()]
            assert [k.co.x for k in keys] == expected.pop((curve.data_path, curve.array_index), [])
            assert all(k.interpolation == 'LINEAR' for k in keys)
    assert not expected, expected
""")

    def test_verification_rejects_an_error_only_on_a_fractional_location(self):
        self.run_blender('--factory-startup', '--python-expr', f"""import bpy, io, sys
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
from compile_shots import actor, key_rotation, rotation
import rig_delivery as rd
scene = bpy.context.scene
root, parts = actor('Dancer', dict(palette_role='lead'), scene.collection, Path({str(HERE / 'assets/基础模型.blend')!r}))
for f, angle in [(1, 0), (6, 140)]:
    key_rotation(root, rotation((0, 0, angle)), f)
for f, z in [(2, 0), (2.125, .12), (3, 0)]:
    root.location.z = z
    root.keyframe_insert(data_path='location', index=2, frame=f)
for bag in rd.channel_bags(root.animation_data):
    for curve in bag.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'
frames, actors, reference = range(1, 7), rd.find_actors(scene), io.BytesIO()
samples = rd.RotationSamples(actors, frames)
assert samples.schedule == {{2.125: ['Dancer']}}
tracks, names = rd.sample(scene, actors, frames, reference, samples)
details = rd.bind_actor(actors['Dancer'], tracks, frames, samples)
assert rd.verify(scene, [details], frames, names, reference, samples.schedule) < 1e-5
rig = scene.objects[details['armature']]
for bag in rd.channel_bags(rig.animation_data):
    for curve in bag.fcurves:
        for key in curve.keyframe_points:
            if key.co.x == 2.125:
                assert curve.data_path == rig.pose.bones['root'].path_from_id('location') and curve.array_index == 2
                key.co.y = 0
        curve.update()
assert rd.verify(scene, [details], frames, names, reference) < 1e-5
try:
    rd.verify(scene, [details], frames, names, reference, samples.schedule)
except RuntimeError as error:
    assert '2.125' in str(error) and 'Dancer' in str(error), error
else:
    raise AssertionError('Fractional root translation was silently lost')
""")

    def test_verification_rejects_an_error_only_between_frames(self):
        self.run_blender("--factory-startup", "--python-expr", f"""import bpy, io, sys
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
from compile_shots import actor, key_rotation, rotation
from rig_delivery import RotationSamples, bind_actor, channel_bags, find_actors, sample, verify
scene = bpy.context.scene
root, parts = actor('Dancer', dict(palette_role='lead'), scene.collection, Path({str(HERE / 'assets/基础模型.blend')!r}))
for f, angle in [(1, 0), (1.5, 40), (2, 0)]:
    key_rotation(parts['shin.L'], rotation((angle, 0, 0)), f)
frames, actors, reference = range(1, 3), find_actors(scene), io.BytesIO()
rotations = RotationSamples(actors, frames)
tracks, names = sample(scene, actors, frames, reference, rotations)
assert reference.tell() == (len(names) * len(frames) + 1) * 16 * 4
details = bind_actor(actors['Dancer'], tracks, frames, rotations)
rig = scene.objects[details['armature']]
for bag in channel_bags(rig.animation_data):
    for curve in bag.fcurves:
        for key in curve.keyframe_points:
            if key.co.x == 1.5:
                key.co.y = float(curve.array_index == 0)
        curve.update()
assert verify(scene, [details], frames, names, reference) < 1e-5
try:
    verify(scene, [details], frames, names, reference, rotations.schedule)
except RuntimeError as error:
    assert '1.5' in str(error) and 'shin.L' in str(error), error
else:
    raise AssertionError('Fractional rotation was silently lost')
""")

    def test_detached_bone_fails_verification_even_for_static_pose(self):
        self.run_blender("--factory-startup", "--python-expr", f"""import bpy, io, sys
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
from compile_shots import actor
from rig_delivery import bind_actor, find_actors, sample, verify
scene = bpy.context.scene
actor('Dancer', dict(palette_role='lead'), scene.collection, Path({str(HERE / 'assets/基础模型.blend')!r}))
actors = find_actors(scene)
reference = io.BytesIO()
frames = range(1, 3)
tracks, names = sample(scene, actors, frames, reference)
details = bind_actor(actors['Dancer'], tracks, frames)
rig = scene.objects[details['armature']]
bpy.ops.object.mode_set(mode='EDIT')
rig.data.edit_bones['head'].parent = None
bpy.ops.object.mode_set(mode='OBJECT')
try:
    verify(scene, [details], frames, names, reference)
except RuntimeError as error:
    assert '骨骼层级' in str(error), str(error)
else:
    raise AssertionError('Detached head bone passed verification')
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
