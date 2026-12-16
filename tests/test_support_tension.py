"""Regressions for inferred pulls, separate from explicit mesh touches."""
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

if find_spec('numpy'):
    import numpy as np
    from film_worker.motion_fit import _chain
    from film_worker.support_tension import _behind, _distance, _follow, _improves, fit_tension


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class PullTests(unittest.TestCase):
    def test_closest_point_in_screen_and_world_coordinates(self):
        lines = np.array([[[0., 0., 1.], [1., 0., 1.], [1., 1., 1.]],
                          [[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]]])
        point = np.array([1., .5, 3.])
        np.testing.assert_allclose(_distance(lines, point), [2., np.sqrt(5.25)])
        self.assertEqual(_distance(lines[0, :, :2], point[:2]), 0.)
        self.assertEqual(_distance(lines[0, :, :2], [1., 2.]), 1.)

    def test_hidden_arm_mirrors_and_scales_with_the_contour(self):
        p, h = np.array([340., 240.]), np.array([315., 218.])
        result = _behind(p, h, 60, 1.)
        self.assertGreater(result[1, 1], h[1])
        mirror = np.array([-2., 2.])
        np.testing.assert_allclose(_behind(p * mirror, h * mirror, 120, -1.), result * mirror)

    def test_already_connected_draft_or_an_interruption_is_preserved(self):
        old = np.tile([.84, .46, .55], (7, 1))
        better = np.tile([.12, .29, .23], (7, 1))
        self.assertTrue(_improves(old, better, 1.))
        self.assertFalse(_improves(better, .5 * better, 1.))
        for field, value in ((0, .7), (1, 4.), (2, .6), (0, np.nan)):
            bad = better.copy()
            bad[2, field] = value
            self.assertFalse(_improves(old, bad, 1.))

    def test_follow_moves_only_one_chain_and_rejects_blocked_candidates(self):
        original = np.tile(np.eye(4), (10, 1, 1))
        original[5, 0, 3] = .28
        tip = np.array([.24, 0., 0.])
        matrix = np.array([[400., 0., 0., 100.], [0., 0., -400., 100.], [0., 0., 0., 1.]])
        peer = original.copy()
        peer[:, 0, 3] += .9
        shapes = [None] * 10
        args = (original, 4, tip, original, (shapes, 1.), matrix, np.array([[200., 80.], [278., 45.]]),
                (12., 8.), (peer, shapes), (np.array([280., 50.]), np.array([.45, 0., .1]), 90.))
        with patch('film_worker.support_tension.clear_poses') as clear:
            clear.side_effect = lambda shapes, poses, *_: np.ones(len(poses), dtype=bool)
            pose = _follow(*args)
            self.assertGreaterEqual(clear.call_count, 2)
            clear.side_effect = lambda shapes, poses, *_: np.zeros(len(poses), dtype=bool)
            self.assertIsNone(_follow(*args))
        np.testing.assert_array_equal(pose[:4], original[:4])
        np.testing.assert_array_equal(pose[6:], original[6:])
        points = _chain(pose, 4, tip)
        self.assertGreater(points[2, 2], .08)
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), [.28, .24])

    def test_no_image_evidence_leaves_timed_contact_untouched(self):
        motion = SimpleNamespace(extension_context=({}, {}, set(), {}, {}))
        reach = dict(actor='a', target='b', part='shoulder', start=2, end=7)
        scene = SimpleNamespace(frame_current=1, frame_subframe=.25, frame_set=lambda *a, **k: None)
        self.assertEqual(fit_tension(motion, scene, dict(reaches=[reach], end=8), {}, {}, {}), {})
        self.assertEqual(reach['end'], 7)
