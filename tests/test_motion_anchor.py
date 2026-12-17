"""Synthetic moving-camera shots with known support positions, in metres."""
import unittest
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np

    from film_worker import motion_anchor as anchor
    from film_worker import support_balance as balance
    if __package__:
        from .test_support_balance import sequence
    else:
        from test_support_balance import sequence


def moving_shot(j):
    args = sequence(j)
    poses = {f: pose.copy() for f, pose in balance._solve(*args).items()}
    _, matrices, support, geometry, floor, tips, _, center, _ = args
    image = np.random.default_rng(5).integers(0, 256, (90, 160), dtype=np.uint8)
    rows = []
    for f, pose in poses.items():
        # A lateral dolly erroneously applied to both subject and camera.
        dx = (f - min(poses)) * .025
        pose[:, 0, 3] += dx
        matrices[f] = np.array([[800., 640, 0, 1280 - 800 * dx],
                                [0, 360, -800, 1520], [0, 1, 0, 2]])
        rows.append(dict(frame=f, people=[dict(box=[250, 250, 900, 720])], luma=image.copy()))
    return [poses, dict.fromkeys(poses, np.eye(3)), matrices, support, geometry, floor,
            tips[j], center, rows, (1280, 720), np.empty((0, 3))]


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class AnchorTests(unittest.TestCase):
    def test_either_hand_then_overlap_then_only_the_head(self):
        for j in (4, 6):
            args = moving_shot(j)
            before = np.stack(list(args[0].values()))
            poses, axes, locks = anchor.calibrate(*args)
            self.assertEqual((locks.head_on, locks.last_hand), (13, 15))
            for f, pose in poses.items():
                palm = balance._chain(pose, j, locks.tip)[2, :2]
                if f <= 15:
                    np.testing.assert_allclose(palm, locks.palm, atol=1e-6)
                else:
                    self.assertGreater(np.linalg.norm(palm - locks.palm), .1)
                if f >= 13:
                    np.testing.assert_allclose(anchor._head(pose, locks.center), locks.head, atol=1e-6)
                turn, shift, zoom, _ = locks.transforms[f]
                np.testing.assert_allclose(turn, np.eye(3), atol=1e-6)
                np.testing.assert_allclose(shift, [-(f - 10) * .025, 0., 0.], atol=1e-6)
                self.assertEqual(zoom, 0)
                np.testing.assert_allclose(axes[f], turn)
            np.testing.assert_array_equal(before, list(args[0].values()))

    def test_missing_or_ambiguous_background_cannot_drive_camera(self):
        args = moving_shot(6)
        row = args[8][3]
        original = row['luma']
        for data in (None, np.zeros_like(original), np.tile(original[:, :4], (1, 40))):
            row['luma'] = data
            self.assertIsNone(anchor.calibrate(*args))
        row['luma'] = original
        row['people'] = [dict(box=[0, 0, 1280, 720])]
        self.assertIsNone(anchor.calibrate(*args))
        row['people'] = []
        args[2] = dict.fromkeys(args[0], args[2][10])
        self.assertIsNone(anchor.calibrate(*args))

    def test_matching_rejects_flat_and_repetitive_regions_and_masks_actors(self):
        row = dict(people=[], luma=np.random.default_rng(31).integers(0, 256, (90, 160)))
        size = (1280, 720)
        matrix = np.array([[800., 640, 0, 1280], [0, 360, -800, 1520], [0, 1, 0, 2]])
        first = anchor._features(row, size, matrix, 5.)
        row.update(luma=np.roll(row['luma'], (1, -3), (0, 1)), people=[dict(box=[240, 0, 900, 720])])
        world, target = anchor._matches(first, row, size, matrix)
        self.assertTrue(np.all((target[:, 0] < 240) | (target[:, 0] > 900)))
        np.testing.assert_allclose(target, anchor._pixels(matrix, world) + [-24, 8])
        for tile in (row['luma'][:, :4], np.zeros((90, 4))):
            row['luma'] = np.tile(tile, (1, 40))
            first = anchor._features(row, size, matrix, 5.)
            self.assertFalse(first and anchor._matches(first, row, size, matrix))

    def test_foreground_compensation_preserves_horizontal_motion_at_different_depths(self):
        view = np.eye(4)
        view[:3, :3] = anchor._rotations(np.array([np.pi / 2, 0., 0.]))
        for zoom in (-.08, .09):
            for y in (1.6, 2., 4.):
                point = np.array([.9, y, .6])
                offset = anchor.lateral_offset(view, point, zoom, 2.)
                self.assertAlmostEqual((point[0] + offset[0]) * (1 + zoom) / (y + 2 * zoom), .9 / y)
                self.assertEqual(offset[2], 0.)
        with self.assertRaises(ValueError):
            anchor.lateral_offset(view, [1., -1., 1.], .1, 2.)

    def test_dual_arm_uses_rigid_lengths_and_declines_an_impossible_target(self):
        args = moving_shot(4)
        poses, _, locks = anchor.calibrate(*args)
        q = poses[13]
        original = balance._chain(q, 4, locks.tip)
        locks.palm[0] += .012
        updated = anchor.dual_arm(q, locks, *args[4], args[5])
        chain = balance._chain(updated, 4, locks.tip)
        np.testing.assert_allclose(chain[2, :2], locks.palm, atol=.0001)
        np.testing.assert_allclose(np.linalg.norm(np.diff(chain, axis=0), axis=1),
                                   np.linalg.norm(np.diff(original, axis=0), axis=1))
        np.testing.assert_array_equal(q[9], updated[9])
        locks.palm[1] += .4
        self.assertIsNone(anchor.dual_arm(q, locks, *args[4], args[5]))
