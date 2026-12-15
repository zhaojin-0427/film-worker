"""Exercise L3 self-contact, quaternion baking and editable binding in Blender."""
import os
import subprocess
import unittest
from pathlib import Path

from film_worker import blender_author


HERE = Path(__file__).resolve().parents[1] / 'film_worker'
SETUP = f'''import json, sys, tempfile
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0, {str(HERE)!r})
import actor_guard
from compile_shots import actor, pose, key_rotation, rotation
from contact_solver import repair_actor, audit_actor
from rig_delivery import channel_bags, sample, bind_actor, verify
scene = bpy.context.scene
scene.frame_end = 23
frames = range(1, 24)
model = Path({str(HERE / 'assets/基础模型.blend')!r})
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class ContactSolverTests(unittest.TestCase):
    def blender(self, script):
        binary = os.getenv('FILM_TEST_BLENDER')
        if not binary:
            from film_worker import settings
            binary = settings.resolve_tools(settings.DEFAULTS)['blender']
        with blender_author.background_environment(binary) as env:
            result = subprocess.run([binary, '-b', '--factory-startup', '--disable-autoexec',
                                     '--python-exit-code', '1', '--python-expr', SETUP + script],
                                    capture_output=True, timeout=90, env=env, encoding='utf-8', errors='replace')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sparse_animation_preserves_unaffected_frames_geometry_and_11_bones(self):
        self.blender('''
def snapshot():
    matrices = []
    for f in frames:
        scene.frame_set(f)
        matrices.append(np.array([o.matrix_world for o in parts.values()]))
    return np.array(matrices)

for interpolation, height in [('LINEAR', 1.72), ('BEZIER', 2.06)]:
    root, limbs = actor(interpolation, dict(height=height, palette_role='lead'), scene.collection, model)
    parts = dict(limbs, root=root)
    open_arms = {'upper_arm.L': [0, -27, 0], 'upper_arm.R': [0, 27, 0]}
    for f, v in ((1, -22), (10, 10), (19, -22)):
        pose(limbs, {'pose': {**open_arms, 'thigh.L': [0, v, 0], 'thigh.R': [0, -v, 0]}}, f, True)
    for f in (20, 21, 22):
        pose(limbs, {'pose': {'forearm.L': [0, 53, 0], 'forearm.R': [0, -53, 0]}}, f, True)
    pose(limbs, {'pose': open_arms}, 23, True)
    for f in (1, 23):
        key_rotation(root, rotation([0, 0, 4 * f]), f)
    for obj in limbs.values():
        for bag in channel_bags(obj.animation_data):
            for curve in bag.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = interpolation
    original = snapshot()
    scene.frame_set(13, subframe=.25)
    appearance = actor_guard.capture(scene)
    offsets = {k: tuple(o.location) for k, o in parts.items()}
    before = audit_actor(scene, parts, 1, 23)
    pairs = {(row['a'], row['b']) for row in before['contacts']}
    for left in ('thigh.L', 'shin.L'):
        for right in ('thigh.R', 'shin.R'):
            assert (left, right) in pairs, pairs
    assert ('forearm.L', 'forearm.R') in pairs and ('forearm.L', 'torso') in pairs, pairs
    assert ('thigh.L', 'shin.L') not in pairs and ('upper_arm.R', 'forearm.R') not in pairs
    report = repair_actor(scene, parts, 1, 23)
    json.dumps(report, allow_nan=False)
    assert report['before'] == before
    assert report['after'] == audit_actor(scene, parts, 1, 23)
    assert report['after']['collision_frames'] == 0, report['after']
    assert report['corrected_frames'] == before['collision_frames']
    assert 0 < report['max_rotation_deg'] <= 32
    assert scene.frame_current == 13 and scene.frame_subframe == .25
    assert offsets == {k: tuple(o.location) for k, o in parts.items()}
    actor_guard.assert_unchanged(scene, appearance)
    changed = set(report['corrected_numbers'])
    assert changed == {row['frame'] for row in before['contacts']}
    differences = np.max(np.abs(snapshot() - original), axis=(1, 2, 3))
    assert all((differences[f - 1] > 1e-5) == (f in changed) for f in frames), differences
    assert repair_actor(scene, parts, 1, 23)['corrected_numbers'] == []
    with tempfile.TemporaryFile() as reference:
        tracks, names = sample(scene, {root.name: parts}, frames, reference)
        details = bind_actor(parts, tracks, frames)
        assert details['bones'] == 11
        assert verify(scene, [details], frames, names, reference) < 1e-5
''')

    def test_rotation_limit_leaves_a_measured_severe_contact(self):
        self.blender('''
root, limbs = actor('Limit', {}, scene.collection, model)
parts = dict(limbs, root=root)
pose(limbs, {'pose': {'thigh.L': [0, 88, 0], 'thigh.R': [0, -88, 0],
                      'upper_arm.L': [0, -27, 0], 'upper_arm.R': [0, 27, 0]}}, 5, True)
report = repair_actor(scene, parts, 5, 5)
assert report['max_rotation_deg'] <= 32
assert report['after'] == audit_actor(scene, parts, 5, 5)
assert report['after']['severe_frames'] == 1, report
assert any(c['frame'] == 5 and c['a'] == 'thigh.L' and c['b'] == 'thigh.R' and c['severe']
           for c in report['after']['contacts']), report
''')
