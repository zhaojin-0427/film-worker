"""Camera depth, shin evidence, and rigid pose selection in a single compile."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec('numpy'):
    import numpy as np

    from film_worker import motion_depth as depth, motion_flight as flight
    from film_worker.contact_math import contacts, moved

    if __package__:
        from .test_support_balance import rotation, sequence
    else:
        from test_support_balance import rotation, sequence


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class DepthTests(unittest.TestCase):
    def setUp(self):
        poses, _, _, self.geometry, self.floor, _, self.ref, _, self.height = sequence()
        self.pose = poses[14]
        self.camera = np.array([[800., 480, 0, 1920], [0, 270, -800., 1880], [0, 1, 0, 4.]])

    def trial(self, j):
        angles = np.zeros((8, 3))
        angles[j, 1], angles[j + 1, 0] = .3, .12
        fitted = moved(self.pose, angles)[0]
        target = flight._pixels(self.camera, flight._chain(fitted, j, self.ref))[1:]
        return fitted, target

    def test_both_ray_intersections_and_face_on_bone(self):
        origins = np.array([[.3, 0, 4], [0, 0, 4], [1, 0, 4]])
        paths = depth._rays(origins, np.array([0., 0., 2.]), .5)
        np.testing.assert_allclose(np.linalg.norm(paths, axis=2), .5)
        np.testing.assert_allclose(paths[0, :2], [[-.3, 0, .4], [-.3, 0, -.4]])
        np.testing.assert_allclose(paths[1, :2], [[0, 0, .5], [0, 0, -.5]])

    def test_rigid_candidates_preserve_other_chains_pole_and_lengths(self):
        for j in (0, 2):
            fitted, target = self.trial(j)
            args = self.ref, target, self.height, self.geometry, self.floor
            options = depth._options(self.pose, fitted, j, self.camera, *args)
            self.assertGreater(len(options), 1)
            before = flight._chain(self.pose, j, self.ref)
            original = np.diff(before, axis=0)
            errors = []
            for pose in options:
                self.assertFalse(contacts(self.geometry[0], pose))
                np.testing.assert_array_equal(pose[:j], self.pose[:j])
                np.testing.assert_array_equal(pose[j + 2:], self.pose[j + 2:])
                chain = flight._chain(pose, j, self.ref)
                bones = np.diff(chain, axis=0)
                np.testing.assert_allclose(np.linalg.norm(bones, axis=1), np.linalg.norm(original, axis=1))
                self.assertGreaterEqual(np.cross(*bones) @ np.cross(*original), -1e-10)
                errors.append(np.linalg.norm(flight._pixels(self.camera, chain)[1:] - target))
            self.assertLess(min(errors), 1e-6)

    def test_singular_projection_floor_or_contact_has_no_alternative(self):
        fitted, target = self.trial(0)
        args = self.ref, target, self.height, self.geometry
        for camera, floor in ((np.eye(3, 4) * 0., self.floor), (self.camera, 10.)):
            self.assertEqual(len(depth._options(self.pose, fitted, 0, camera, *args, floor)), 0)
        with patch.object(depth, 'clear_poses', side_effect=lambda s, p, m, pairs: np.zeros(len(p), bool)):
            self.assertEqual(len(depth._options(self.pose, fitted, 0, self.camera, *args, self.floor)), 0)

    def test_fast_authored_swing_kept_and_depth_flip_rejected_using_later_evidence(self):
        draft = np.array([[-.3, -.8], [.1, .25], [.2, .6]])
        samples = [draft[0:1], np.array([[.1, -.1], draft[1]]), draft[2:]]
        offsets = [points - original for points, original in zip(samples, draft)]
        costs = [np.zeros(1), np.array([0., .0015]), np.zeros(1)]
        self.assertEqual(depth._path(costs, offsets, [False] * 3), [0, 1, 0])
        self.assertEqual(depth._path(costs[:2], offsets[:2], [False] * 2), [0, 0])
        self.assertEqual(depth._path(costs[:2], offsets[:2], [False, True]), [0, 1])

    def test_hold_is_atomic_and_unobserved_key_unchanged(self):
        fitted, target = self.trial(0)
        keys = dict.fromkeys(range(1, 5), self.pose)
        groups = {1: [{'frame': 1}, {'frame': 2}], 3: [{'frame': 3}], 4: [{'frame': 4}]}
        views = dict.fromkeys(keys, self.camera)
        revised = keys.copy()
        args = [False] * 3, 0, self.ref, self.height, self.geometry, self.floor
        self.assertFalse(depth.fit_depth(keys, revised, groups, views, {1: target}, *args))
        with patch.object(depth, '_options', return_value=[fitted]):
            changed = depth.fit_depth(keys, revised, groups, views, {1: target, 4: target}, *args)
        self.assertEqual(changed, [1, 2, 4])
        self.assertIs(revised[1], revised[2])
        self.assertIs(revised[3], keys[3])

    def test_shin_needs_a_transition_and_two_edges(self):
        gray = np.full((90, 160), 210, np.uint8)
        gray[10:25, 50:55] = 135
        gray[25:33, 48:60] = 40
        ankle = np.array([420., 84.])
        estimate = np.array([390., 182.])
        for image in (gray, 255 - gray):
            knee = flight._knee(image, ankle, estimate, (1280, 720))
            np.testing.assert_allclose(knee, [420, 212], atol=12)
        for region in (np.s_[10:, 50:55], np.s_[10:25, 50:]):
            blank = np.full_like(gray, 210)
            blank[region] = 110
            np.testing.assert_array_equal(flight._knee(blank, ankle, estimate, (1280, 720)), estimate)

    def test_raised_ankle_does_not_hide_a_clipped_shin(self):
        j = 0
        fitted, target = self.trial(j)
        camera = self.camera.copy()
        camera[1] = 540 * camera[2] - camera[1]
        camera[1] -= (540 - target[1, 1] - 42) * camera[2]
        target = flight._pixels(camera, flight._chain(fitted, j, self.ref))[1:]
        self.assertTrue(depth._near_top(target, self.height))
        keys = {1: self.pose, 2: self.pose}
        revised = {1: fitted, 2: fitted}
        depth.fit_depth(keys, revised, {f: [dict(frame=f)] for f in keys}, dict.fromkeys(keys, camera),
                        dict.fromkeys(keys, target), [False, False], j, self.ref, self.height, self.geometry, self.floor)
        for pose in revised.values():
            shin = pose[j + 1]
            vertices = self.geometry[0][j + 1].vertices @ shin[:3, :3].T + shin[:3, 3]
            self.assertGreater(flight._pixels(camera, vertices)[:, 1].min(), 0.)

    def test_close_camera_rejects_vertex_behind_lens_without_poisoning_next_pose(self):
        ideal = self.pose.copy()
        ideal[1, :3, 3] = ideal[0, :3, 3] + [0., -.297, 0.]
        ideal[1, :3, :3] = rotation(-90, 0, 0)
        camera = self.camera.copy()
        camera[0, 0], camera[1, 2] = 200., -200.
        camera[:, 3] = -camera[:, :3] @ [-.2, -.59701, 1.3367892]
        angles = np.zeros((8, 3))
        angles[0, 0] = .01
        draft = moved(ideal, angles)[0]
        target = flight._pixels(camera, flight._chain(ideal, 0, self.ref))[1:]
        fitted = flight._air(draft, 0, camera, target, self.ref, *self.geometry, self.floor, self.height)
        self.assertIsNotNone(fitted)
        keys = dict.fromkeys((1, 2), draft)
        revised = dict.fromkeys(keys, fitted)
        depth.fit_depth(keys, revised, {f: [dict(frame=f)] for f in keys}, dict.fromkeys(keys, camera),
                        dict.fromkeys(keys, target), [False, False], 0, self.ref, self.height, self.geometry, self.floor)
        np.testing.assert_allclose(revised[1], revised[2])
        for pose in revised.values():
            shin = pose[1]
            vertices = self.geometry[0][1].vertices @ shin[:3, :3].T + shin[:3, 3]
            self.assertTrue(np.isfinite(flight._pixels(camera, vertices)).all())
