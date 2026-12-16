"""Only corroborated face observations can extend a scripted look."""
import math
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    import numpy as np

    from film_worker.support_head_turn import _confirmed, _front, _profile, _turn, _yaw, fit_turn


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class HeadTurnTests(unittest.TestCase):
    def setUp(self):
        self.size = (1000, 560)
        self.points = {'nose': fixture.point(410, 210), 'left_eye': fixture.point(419, 200),
                       'right_eye': fixture.point(411, 201), 'left_ear': fixture.point(448, 209)}

    def test_profile_requires_a_visible_ear_and_both_unambiguous_eyes(self):
        person = {'joints': self.points}
        self.assertEqual(_profile(person, self.size), (-1, 38))
        self.assertIsNone(_front(person, self.size))
        for change in ({'right_ear': fixture.point(379, 210)}, {'left_eye': fixture.point(411, 200)},
                       {'nose': fixture.point(410, 210, .65)}, {'left_ear': dict(fixture.point(448, 209), source='flow')}):
            with self.subTest(change=change):
                self.assertIsNone(_profile({'joints': dict(self.points, **change)}, self.size))
        mirror = {k.replace('left', 'tmp').replace('right', 'left').replace('tmp', 'right'):
                  dict(v, x=1000 - v['x']) for k, v in self.points.items()}
        self.assertEqual(_profile({'joints': mirror}, self.size), (1, 38))
        front = dict(self.points, left_eye=fixture.point(421, 200), right_eye=fixture.point(399, 200))
        self.assertEqual(_front({'joints': front}, self.size), 22)
        self.assertIsNone(_profile({'joints': front}, self.size))

    def test_stable_profile_cut_or_singleton_does_not_create_a_new_turn(self):
        values = {n: ((1, 7, -1), -.6, 40) for n in range(3, 8)}
        front = {(1, 1, 7): 20, (2, 1, 7): 20}
        self.assertFalse(_confirmed(values, {}, 1, 8, .12))
        self.assertFalse(_confirmed(values, {(1, 1, 7): 20, (2, 2, 7): 20}, 1, 8, .12))
        self.assertFalse(_confirmed({3: values[3]}, front, 1, 8, .12))
        self.assertFalse(_confirmed({3: values[3], 4: values[4], 5: ((1, 8, -1), -.5, 40)}, front, 1, 8, .12))
        np.testing.assert_allclose(list(_confirmed(values, front, 1, 8, .12).values()),
                                   [-.12, -.24, -.36, -.24, -.12])
        self.assertEqual(fit_turn(None, None, {}, None, None, None, None, None, None), set())

    def test_camera_relative_rotation_preserves_the_pivot_and_respects_the_neck_limit(self):
        matrix = np.array([[800., 500., 0., 2000.], [0., 280., -800., 1120.], [0., 1., 0., 4.]])
        pose = np.tile(np.eye(4), (10, 1, 1))
        pose[9, :3, 3] = [.8, 0., .1]
        center = np.zeros(3)
        angle = _yaw(pose, matrix, center, 1)
        self.assertGreater(angle, 0.)
        self.assertLessEqual(angle, math.radians(45))
        self.assertIsNone(_yaw(pose, matrix, center, -1))
        trial = _turn(pose, angle)
        np.testing.assert_array_equal(trial[:9], pose[:9])
        np.testing.assert_array_equal(trial[9, :, 3], pose[9, :, 3])
        np.testing.assert_array_equal(trial[9, :, 2], pose[9, :, 2])
        self.assertIsNone(_yaw(_turn(pose, math.radians(80)), matrix, center, 1))
        self.assertIsNone(_yaw(pose, np.zeros_like(matrix), center, 1))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class HeadBakeTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_real_l3_rigid_head_collision_veto_and_bake(self):
        self.run_blender(fixture.L3 + '''
from contact_solver import _pose
from motion_pairing import pair_tracks
from support_head_turn import fit_turn

other, other_parts = actor('other', definitions['actor'], scene.collection, here / 'assets/基础模型.blend')
other.location.x = 1.0
objects['other'], joints['other'] = other, other_parts
definitions['other'] = definitions['actor']
shot['tracks']['other'] = [dict(f=1, at=[1, 0, 0])]
motion = SourceMotion(rows, size, source, definitions)
for f in (1, 10):
    key_rotation(limbs['head'], rotation((0, 0, -18)), f)
for f in frames:
    points = observe(f)['joints']
    x, y = pixel('head')
    eyes = (11, -11) if f < 4 else (9, 0)
    for label, u, v in (('nose', 0, 0), ('left_eye', eyes[0], -10), ('right_eye', eyes[1], -10),
                        ('left_ear', 38, 1)):
        points[label] = dict(x=x + u, y=y + v, source='pose', confidence=.95)
motion.frame_cast(*args)
poses, matrices, projected = motion._sample(scene, rows, joints, camera)
pairs = pair_tracks(rows, projected, *size)
shot['reaches'] = [dict(actor='actor', side='L', target='other', target_side='R',
                        part='upper_arm', start=2, end=4)]
original = poses[1]['actor'].copy()
# A bystander's torso overlaps the head. With no clear orientation, no
# keyframe may be written, including a guard on a neighbouring frame.
others = {f: cast['other'] for f, cast in poses.items()}
for cast in poses.values():
    obstacle = cast['actor'].copy()
    obstacle[:, 2, 3] += .5
    cast['other'] = obstacle
assert not fit_turn(motion, scene, shot, objects, joints, poses, matrices, projected, pairs)
assert not motion.changes
for f, cast in poses.items():
    cast['other'] = others[f]
assert fit_turn(motion, scene, shot, objects, joints, poses, matrices, projected, pairs) == {root.name}
assert motion.changes[root.name]['head_turn'] == list(range(4, 11))
for f in frames:
    scene.frame_set(f)
    actual = _pose(limbs)
    np.testing.assert_allclose(actual, poses[f]['actor'], atol=1e-6)
    np.testing.assert_allclose(actual[:9], original[:9], atol=1e-6)
    if f <= 3:
        np.testing.assert_allclose(actual[9], original[9], atol=1e-6)
assert limbs['head'].rotation_quaternion.to_euler().z < math.radians(-50)
''')
