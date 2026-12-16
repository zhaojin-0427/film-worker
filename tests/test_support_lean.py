"""The receiver's short evasion belongs to the same side of the same interaction."""
import copy
import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_lean import _bend, _guide


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class LeanTests(unittest.TestCase):
    def setUp(self):
        self.size = (1000, 560)
        self.matrix = np.array([[800., 500., 0., 2000.], [0., 280., -800., 1120.], [0., 1., 0., 4.]])
        self.row = dict(actor='a', target='b', end=50)
        self.points = {'nose': (580, 155), 'left_shoulder': (570, 180), 'right_shoulder': (520, 180),
                       'left_hip': (520, 280), 'right_hip': (480, 280)}

    def inputs(self, sign=1):
        src = np.tile(np.eye(4), (10, 1, 1))
        src[9, 2, 3] = .85
        other = src.copy()
        other[9, 0, 3] = -sign * .9
        frames = range(50, 59)
        poses = {f: {'a': other, 'b': src} for f in frames}
        ids = {f: {'a': 1, 'b': 2} if f < 53 else {'a': 1} for f in frames}
        points = {k: fixture.point(500 + sign * (x - 500), y) for k, (x, y) in self.points.items()}
        rows = [dict(frame=f, shot=2, people=[dict(id=2, joints=copy.deepcopy(points))] if f < 53 else [])
                for f in frames]
        return (SimpleNamespace(size=self.size, shot_rows=rows, centers={'b': np.zeros(3)}), self.row,
                poses, {f: self.matrix.copy() for f in frames}, ids, {})

    def test_mirrored_release_preserves_hip_leg_matrices_and_lengths(self):
        for sign in (1, -1):
            args = self.inputs(sign)
            views, lean, pitch = _guide(*args, 30.)
            self.assertGreater(lean * sign, .1)
            src = args[2][50]['b']
            trial = _bend(src, views[51], lean, pitch)
            np.testing.assert_array_equal(trial[:4], src[:4])
            np.testing.assert_array_equal(trial[8, :3, 3], src[8, :3, 3])
            self.assertAlmostEqual(np.linalg.norm(trial[9, :3, 3]), .85)
            self.assertGreater(sign * trial[9, 0, 3], 0.)
            self.assertLess(trial[9, 2, 3], .85)

    def test_no_lean_from_an_isolated_pose_cut_switch_or_new_grip(self):
        for risk in ('excluded', 'weak', 'switch', 'ambiguous', 'cut', 'yaw', 'grip', 'long', 'reused', 'same'):
            with self.subTest(risk=risk):
                args = self.inputs()
                motion, _, _, matrices, pairs, occupied = args
                rows = motion.shot_rows
                person = rows[1]['people'][0]
                if risk == 'excluded':
                    rows[2]['excluded'] = 1
                if risk == 'weak':
                    person['joints']['right_shoulder']['confidence'] = .2
                if risk == 'switch':
                    pairs[51]['b'] = 12
                if risk == 'ambiguous':
                    person['ambiguous'] = True
                if risk == 'cut':
                    rows[6]['shot'] = 3
                if risk == 'yaw':
                    matrices[54][2, :3] = [1., 0., 0.]
                if risk == 'grip':
                    occupied[54] = {('b', 4)}
                if risk == 'reused':
                    pairs[54]['new'] = 2
                if risk == 'same':
                    rows[4]['people'] = [person]
                self.assertIsNone(_guide(*args, 25. if risk == 'long' else 30.))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class LeanBlenderTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_read_back_evasion_does_not_move_legs_and_stops_for_a_neighbour(self):
        self.run_blender(fixture.L3 + '''
from contact_support import _links
from contact_solver import _geometry, _pose
from support_lean import fit_lean, _safe
other, body = actor('other', definitions['actor'], scene.collection, here / 'assets/基础模型.blend')
other.location.x = -1.3
joints['other'], objects['other'] = body, other
definitions['other'] = definitions['actor']
shot['reaches'] = [dict(actor='other', part='shoulder', target='actor', end=3)]
scene.render.fps = 30
motion = SourceMotion(rows, size, source, definitions)
motion.shot_rows = rows
motion.centers = {k: np.mean(p['head'].bound_box, axis=0) for k, p in joints.items()}
motion.geometry = {a: _geometry(p) for a, p in joints.items()}
motion.links = {a: _links(dict(p, root=objects[a]), objects, shot['support']) for a, p in joints.items()}
pairs = {}
for f in frames:
    observe(f)
    rows[-1]['people'] = [dict(id=4, joints={})]
    pairs[f] = {'other': 4}
    if f <= 6:
        pairs[f]['actor'] = 7
        points = {}
        for name, x, y in (('nose', 735, 240), ('left_shoulder', 720, 270), ('right_shoulder', 670, 270),
                           ('left_hip', 665, 360), ('right_hip', 615, 360)):
            points[name] = dict(source='pose', confidence=.95, x=x, y=y)
        rows[-1]['people'].append(dict(id=7,joints=points))
poses, matrices, _ = motion._sample(scene, rows, joints, camera)
initial = poses[10]['actor'].copy()
assert fit_lean(motion, scene, shot, objects, joints, poses, matrices, pairs, set(), {}, {}) == {root.name}
for f in frames:
    scene.frame_set(f)
    actual = _pose(limbs)
    assert np.allclose(actual, poses[f]['actor'], atol=1e-6)
    assert np.allclose(actual[:4], initial[:4], atol=1e-6)
    if f <= 3:
        assert np.allclose(actual, initial, atol=1e-6)
assert actual[9,0,3] > initial[9,0,3] + .06
assert not _safe(motion, {'other':actual}, 'actor', actual, 0.)
assert not _safe(motion, poses[10], 'actor', actual, 2.)
''')
