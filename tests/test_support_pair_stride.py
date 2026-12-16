"""Evidence, support exchange and rollback for a widening shoulder pull."""
import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class StrideEvidenceTests(unittest.TestCase):
    def test_two_support_changes_require_a_wide_stance_and_travel(self):
        import numpy as np
        from film_worker.support_pair_stride import _exchange, _steer

        frames = range(51, 87)
        camera = np.array([[300., 0., 0., 480.], [0., 0., -300., 540.], [0., 0., 0., 1.]])
        motion = SimpleNamespace(geometry={'a': (None, 1.)}, size=(960, 540),
                                 extension_context=(dict.fromkeys(frames, camera),))
        poses = {f: np.tile(np.eye(4), (10, 1, 1)) for f in frames}
        seen = {n: {f: np.array([[x, 350.], [x, 490.]]) for f in frames} for n, x in ((0, 580.), (2, 380.))}
        args = motion, 'a', dict(start=58, end=69), poses, seen, 30
        self.assertIsNone(_exchange(*args, 85))
        poses[86][8, 0, 3] = .24
        self.assertEqual(_exchange(*args, 85), (54, 63, 73, 78))
        self.assertIsNone(_exchange(*args, 79))
        seen[2][62][1, 0] = 470.
        self.assertIsNone(_exchange(*args, 85))
        foot = np.array([.05, .1])
        for t in (0., 1.):
            np.testing.assert_allclose(_steer(foot, 0., 1., camera, np.zeros(3), 580., t, 540), foot)
        for sign in (-1., 1.):
            p = _steer(foot * sign, 0., 1., camera, np.zeros(3), 480. + 100. * sign, .5, 540)
            self.assertGreater(p[0] * sign, .05)
            self.assertAlmostEqual(p[1] * sign, .1)

    def test_late_improvement_cannot_hide_an_early_stance_collapse(self):
        import numpy as np
        from film_worker.support_pair_stride import _improves

        frames = range(41, 54)
        camera = np.array([[300., 0., 0., 480.], [0., 0., -300., 540.], [0., 0., 0., 1.]])
        motion = SimpleNamespace(refs={'a': {0: np.zeros(3), 2: np.zeros(3)}}, size=(960, 540),
                                 extension_context=(dict.fromkeys(frames, camera),))
        seen = {n: {f: np.array([[x, 540.], [x, 540.]]) for f in frames} for n, x in ((0, 570.), (2, 390.))}
        poses = {f: np.tile(np.eye(4), (10, 1, 1)) for f in frames}
        keys = {f: p.copy() for f, p in poses.items()}
        for p in keys.values():
            p[1, 0, 3], p[3, 0, 3] = .3, -.3
        args = motion, 'a', seen, 46, poses, keys
        self.assertTrue(_improves(*args, contact_start=42))
        keys[44][1, 0, 3] = 0.
        self.assertTrue(_improves(*args))
        self.assertFalse(_improves(*args, contact_start=42))

    def test_transfer_requires_consistent_tracks_free_legs_and_both_supports(self):
        from film_worker.support_pair_stride import _observations

        frames = range(30, 43)
        row = dict(start=33, end=37)
        pairs = {f: {'stand': 6} for f in frames}
        locked, busy, rows = set(), {}, []
        motion = SimpleNamespace(shot_rows=rows, size=(960, 540),
                                 extension_context=(frames, pairs, locked, busy, {}))
        for f in frames:
            points = {tag: dict(source='pose', confidence=.9, x=x, y=y) for tag, x, y in (
                ('left_hip', 420, 300), ('left_knee', 440, 410), ('left_ankle', 460 + 4 * (f - 30), 525),
                ('right_knee', 365, 410), ('right_ankle', 330, 490))}
            state = dict(left_ankle='support_candidate', right_ankle='support_candidate')
            rows.append(dict(frame=f, shot=4, people=[dict(id=6, joints=points, foot_state=state)]))

        def sample():
            return _observations(motion, 'stand', row, frames)

        self.assertEqual(sample()[0], 0)
        locked.add(('stand', 2))
        self.assertIsNone(sample())
        locked.clear()
        busy[33] = {('stand', 0)}
        self.assertIsNone(sample())
        busy.clear()
        pairs[35]['other'] = 6
        self.assertIsNone(sample())
        del pairs[35]['other']
        rows[2]['people'][0]['foot_state']['right_ankle'] = 'raised_candidate'
        self.assertIsNone(sample())
        for sample_row in rows:
            sample_row['people'][0]['foot_state']['right_ankle'] = 'unknown'
        self.assertIsNone(sample())
        for sample_row in rows:
            sample_row['people'][0]['foot_state']['right_ankle'] = 'support_candidate'
            sample_row['people'][0]['joints']['left_ankle']['x'] = 460
        self.assertIsNone(sample())

    def test_fixed_contact_must_be_reachable_throughout_the_hold(self):
        import numpy as np
        from film_worker.support_pair_stride import _goals

        poses = np.tile(np.eye(4), (3, 4, 1, 1))
        poses[:, :2, 2, 3] = [.91, .46]
        poses[:, :2, 0, 3] = np.array([0., .12, .08])[:, None]
        tip = np.array([.05, .04, -.45])
        candidates = _goals(poses, 0, tip, .04)
        self.assertGreater(len(candidates), 0)
        feet = np.column_stack((candidates, np.full(len(candidates), .04)))
        distance = np.linalg.norm(poses[:, None, 0, :3, 3] - feet, axis=2)
        self.assertLess(distance.max(), .45 + np.linalg.norm(tip))
        poses[1, :2, 0, 3] = 1.
        self.assertIsNone(_goals(poses, 0, tip, .04))
        poses[1, :2, 0, 3] = 0.
        poses[1, :2, 2, 3] += .05
        self.assertIsNone(_goals(poses, 0, tip, .04))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class StrideBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_adjusting_height_protects_reserved_arms_and_restores_sparse_keys(self):
        self.run_blender('''
from types import SimpleNamespace
from compile_shots import pose
from contact_solver import _geometry
from support_handoff import _curves
from support_pair_stride import _lower, rollback

for f in (1, 10):
    key(root, f, (0,0,.1))
    pose(limbs, dict(pose={'upper_arm.L': (0,-65,0)}), f, True)
for ob in [root, *limbs.values()]:
    for curve in _curves(ob):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
reserved = {f: {('actor', 4)} for f in (5, 6, 7)}
motion = SimpleNamespace(extension_context=({}, {}, set(), reserved, {}), geometry={'actor': _geometry(limbs)})
saved = {}
args = motion, scene, dict(start=1, end=10), dict(actor='actor', side='L', start=5, end=7), root, limbs, 3, saved
def snapshot():
    return [[tuple(p.co) for p in c.keyframe_points] for ob in [root, *limbs.values()] for c in _curves(ob)]
before = snapshot()
reserved[8] = {('actor', 4)}
assert not _lower(*args) and not saved
del reserved[8]
reserved[6].add(('actor', 6))
assert not _lower(*args) and not saved
reserved[6].remove(('actor', 6))
root.lock_location[2] = True
assert not _lower(*args) and not saved
root.lock_location[2] = False
assert _lower(*args) and snapshot() != before
scene.frame_set(7)
assert .06 < root.location.z < .09
rollback(saved)
assert snapshot() == before
''')

    def test_fractional_rollback_and_transfer_preserve_roots_partner_and_upper_body(self):
        self.run_blender('''
import math
import numpy as np
from unittest.mock import patch
from compile_shots import load_actor, pose
from contact_solver import _curves, _pose
from motion_fit import SourceMotion, _camera, _pixels, _chain
from support_pair_foot import ground_pair
from support_pair_stride import fit_pair_stride
other, peer = actor('receiver', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['partner'] = other
joints = {'actor': limbs, 'partner': peer}
scene.frame_end = 20
shot = dict(start=1, end=20, support={a:dict(ground_z=0.) for a in joints},
            tracks={a:[dict(f=1, at=[0, 0, 0])] for a in joints},
            reaches=[dict(actor='actor', side='L', target='partner', target_side='R',
                          part='shoulder', start=5, end=12)])
frames = range(1, 21)
rows = [dict(frame=f, shot=1, people=[]) for f in frames]
cam = scene.camera
cam.location = (0, -3.5, 1.)
cam.rotation_euler = (math.pi / 2, 0, 0)
cam.data.lens = 32
scene.render.resolution_x, scene.render.resolution_y = size = (1280, 720)
motion = SourceMotion(rows, size, load_actor(here / 'assets/基础模型.blend')[0],
                      {a:dict(kind='actor') for a in joints})
pose(limbs, dict(pose={'upper_arm.L':(0,-35,0), 'upper_arm.R':(0,35,0),
                       'thigh.L':(-25,-14,0), 'shin.L':(45,0,0),
                       'thigh.R':(-15,12,0), 'shin.R':(23,0,0)}), 1, True)
pose(peer, dict(pose={}), 1, True)
for ob in limbs.values():
    for curve in _curves(ob):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
for f in frames:
    key(root, f, (-.014*f, 0., .08))
    key(other, f, (2., 0., max(0, f-12)*.1))
    key(cam, f, (-.014*f, -3.5, 1.))
motion.frame_cast(scene, shot, objects, joints, cam)
planted = {root.name:set(), other.name:set()}
matrices, pairs = {}, {}
for f in frames:
    scene.frame_set(f)
    matrices[f] = _camera(scene,cam,size)
    pairs[f] = {'actor':3, 'partner':7}
    points = {tag:dict(source='pose', confidence=.9, x=x, y=y) for tag,x,y in (
        ('right_hip', 610, 390), ('right_knee',580,520), ('right_ankle',565-5*f,660),
        ('left_knee',690,513), ('left_ankle',724,633))}
    state = dict(right_ankle='support_candidate', left_ankle='support_candidate')
    rows[f-1]['people'] = [dict(id=3, joints=points, foot_state=state)]
motion.extension_context = matrices, pairs, set(), {}, {}
result = ground_pair(motion, scene, shot, objects, joints, planted)
assert result == {root.name:list(frames)}, result
motion.changes[root.name]['pair_foot'] = result[root.name]

def run():
    scene.frame_set(3, subframe=.5)
    result = fit_pair_stride(motion, scene, shot, objects, joints, planted)
    assert scene.frame_current == 3 and scene.frame_subframe == .5
    return result

def snapshot():
    return [[(p.co.x, p.co.y, p.interpolation) for p in c.keyframe_points]
            for ob in limbs.values() for c in _curves(ob)]

assert not run()
motion.changes[root.name]['inferred_pull'] = list(range(13, 21))
limbs['shin.L'].lock_rotation[0] = True
assert not run()
limbs['shin.L'].lock_rotation[0] = False
scene.frame_set(4, subframe=.25)
limbs['shin.R'].keyframe_insert(data_path='rotation_quaternion', frame=4.25)
original = snapshot()
with patch('support_pair_stride._verify', return_value=False) as verify:
    assert not run()
    verify.assert_called_once()
assert snapshot() == original
poses = {}
for f in frames:
    scene.frame_set(f)
    poses[f] = _pose(limbs), _pose(peer), np.array(root.matrix_world)
result = run()
assert result == {root.name:list(frames)}, result
for f in frames:
    scene.frame_set(f)
    p, q, anchor = poses[f]
    current = _pose(limbs)
    np.testing.assert_array_equal(_pose(peer), q)
    np.testing.assert_array_equal(current[4:], p[4:])
    np.testing.assert_array_equal(root.matrix_world, anchor)
    for j in (0, 2):
        if j == 0 and f < 8 or j == 2 and 8 < f < 20:
            continue
        shin = current[j+1]
        foot = motion.geometry['actor'][0][j+1].vertices @ shin[:3,:3].T + shin[:3,3]
        assert 0 < foot[:,2].min() < .001
def width(pose):
    ankles = [_chain(pose, j, motion.refs['actor'][j])[2] for j in (0, 2)]
    return np.ptp(_pixels(matrices[20], ankles)[:, 0])
assert width(current) > width(p) + 50
assert planted == {root.name:set(range(1, 20)), other.name:set()}
''')
