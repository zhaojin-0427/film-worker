"""Inverted leg evidence and fixed-length fitting in the calibrated shot."""
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec('numpy'):
    import numpy as np

    from film_worker import motion_flight as flight
    from film_worker.contact_math import _rotations, moved

    if __package__:
        from .test_support_balance import sequence
    else:
        from test_support_balance import sequence


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class FlightTests(unittest.TestCase):
    def setUp(self):
        self.size = (960, 540)
        self.images = {0: np.array([[400, 300], [360, 220], [340, 90]]),
                       2: np.array([[470, 300], [580, 230], [610, 100]])}
        self.support = SimpleNamespace(j=6, opening={'right_wrist': (470, 510)})

    def test_camera_preserves_foreground_at_the_reference_depth(self):
        matrix = np.array([[640., 0, 480, 0], [0, 640., 270, 0], [0, 0, 1., 0]])
        xyz = np.array([[.2, .4, 2], [1., .2, 5]])
        rotation = _rotations(np.array([0., 0., .3]))
        shift = np.array([.3, -.2, 0.])
        zoom, depth = .12, 2.
        camera = flight._view(matrix, (rotation, shift, zoom, depth), self.size)
        screen = flight._pixels(camera, xyz @ rotation.T + shift)
        center = np.array(self.size) / 2
        factor = (1 + zoom) * xyz[:, 2:] / (xyz[:, 2:] + depth * zoom)
        np.testing.assert_allclose(screen, center + (flight._pixels(matrix, xyz) - center) * factor)

    def test_assign_by_complete_chain_and_reject_two_people_or_duplicate_targets(self):
        def joint(x, y):
            return dict(source='pose', x=x, y=y, confidence=.9)

        joints = dict(right_wrist=joint(475, 510), left_knee=joint(582, 225), left_ankle=joint(596, 94))
        person = dict(box=[100, 10, 700, 530], detection_confidence=.95, joints=joints)

        def read(*people):
            return flight._observations(dict(people=people), self.images, self.support, self.size)

        self.assertEqual(read(person), {2: ((582, 225), (596, 94), False)})
        self.assertFalse(read(person, person))
        self.assertFalse(read(dict(person, box_source='interpolated')))
        joints.update(right_ankle=joint(609, 110))
        self.assertFalse(read(person))
        joints.clear()
        joints.update(right_wrist=joint(470, 510), left_knee=joint(362, 230), left_ankle=joint(609, 101))
        self.assertFalse(read(person))

    def test_complementary_observations_and_conflicting_repeats(self):
        votes = [((352, 225), None, False), (None, (343, 89), False)]
        args = self.images[0], self.images[2], None, self.size
        goal, inferred = flight._goal(votes, *args)
        np.testing.assert_array_equal(goal, [[352, 225], [343, 89]])
        self.assertTrue(inferred)
        votes.append(((350, 213), (274, 105), False))
        self.assertIsNone(flight._goal(votes, *args))

    def test_micro_pan_cannot_split_the_following_compressed_hold(self):
        plane = np.random.default_rng(42).integers(25, 210, (90, 160), dtype=np.uint8)
        rows, keys, views = [], {}, {}
        for f in range(3):
            gray = plane.copy()
            gray[::3] += f
            rows.append(dict(frame=f, luma=gray))
            keys[f] = np.tile(np.eye(4), (10, 1, 1))
            views[f] = np.eye(3, 4)
            views[f][0, 3] = .01 if f else 0.
        self.assertTrue(flight._same(rows[0]['luma'], rows[1]['luma'], .5))
        self.assertFalse(flight._same(rows[0]['luma'], rows[2]['luma'], .5))
        pictures = flight._pictures(rows, keys, views, 3)
        self.assertEqual({f: [r['frame'] for r in g] for f, g in pictures.items()}, {0: [0], 1: [1, 2]})
        self.assertEqual(len(flight._pictures(rows, keys, views, 2)), 3)

    def test_shin_requires_two_flanks_and_a_distinct_end(self):
        gray = np.full((90, 160), 200, np.uint8)
        for dark in (True, False):
            plane = gray.copy()
            plane[12:34, 55:60] = 35
            if not dark:
                plane = 255 - plane
            goal = flight._outline(plane, self.images[0], self.size)
            self.assertIsNotNone(goal)
            self.assertLess(abs(goal[1, 0] - 345), 14)
        for region in (np.s_[:, 55:60], np.s_[:, 55:], np.s_[15:17, 55:60]):
            plane = gray.copy()
            plane[region] = 35
            self.assertIsNone(flight._outline(plane, self.images[0], self.size))
        self.assertIsNone(flight._goal([], self.images[0], self.images[0], plane, self.size))

    def test_airborne_fit_keeps_rigid_lengths_and_other_joints(self):
        poses, views, _, (shapes, scale), floor, _, ref, _, h = sequence()
        for j in (0, 2):
            pose, matrix = poses[14], views[14]
            before = flight._chain(pose, j, ref)
            angles = np.zeros((8, 3))
            angles[j, 1] = .12
            target = flight._pixels(matrix, flight._chain(moved(pose, angles)[0], j, ref))[1:]
            trial = flight._air(pose, j, matrix, target, ref, shapes, scale, floor, h)
            self.assertIsNotNone(trial)
            actual = flight._chain(trial, j, ref)
            np.testing.assert_allclose(flight._pixels(matrix, actual)[1:], target, atol=4)
            np.testing.assert_allclose(np.linalg.norm(np.diff(actual, axis=0), axis=1),
                                       np.linalg.norm(np.diff(before, axis=0), axis=1))
            np.testing.assert_array_equal(trial[:j], pose[:j])
            np.testing.assert_array_equal(trial[j + 2:], pose[j + 2:])
            self.assertIsNone(flight._air(pose, j, matrix, flight._pixels(matrix, before)[1:],
                                           ref, shapes, scale, floor, h))

    def test_stance_never_leaves_floor_or_translates_hips(self):
        poses, views, _, (shapes, scale), floor, tips, ref, _, h = sequence()
        pose = poses[10]
        matrix = views[10]
        before = flight._pixels(matrix, flight._chain(pose, 0, ref))[1:]
        target = before + [[18, -8], [32, -2]]
        trial = flight._plant(pose, 0, matrix, target, ref, tips[0], shapes, scale, floor, h)
        self.assertIsNotNone(trial)
        self.assertAlmostEqual(flight._low(trial, shapes, floor)[1], .0005, delta=.0003)
        np.testing.assert_array_equal(trial[2:], pose[2:])
        np.testing.assert_array_equal(trial[0, :3, 3], pose[0, :3, 3])
        self.assertLess(np.linalg.norm(flight._pixels(matrix, flight._chain(trial, 0, ref))[1:] - target),
                        np.linalg.norm(before - target))
