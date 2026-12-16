"""Screen-space limb fitting checked through the contact solver's hierarchy."""
import unittest
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np

    from film_worker.contact_math import moved
    from film_worker.motion_limb_fit import fit_limb


def pixels(points, projection):
    image = points @ projection[:, :3].T + projection[:, 3]
    return image[:, :2] / image[:, 2:]


def evaluate(points, angles, joint=4):
    pose = np.tile(np.eye(4), (10, 1, 1))
    pose[joint:joint + 2, :3, 3] = points[:2]
    delta = np.zeros((8, 3))
    delta[joint:joint + 2] = angles
    first, second = moved(pose, delta)[0, joint:joint + 2]
    ref = second[:3, :3] @ (points[2] - points[1]) + second[:3, 3]
    return np.stack((first[:3, 3], second[:3, 3], ref))


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class LimbFitTests(unittest.TestCase):
    def setUp(self):
        self.perspective = np.array([[945., 0, 640, 0], [0, -970, 360, 0], [0, 0, 1, 0]])
        self.ortho = np.array([[270., 0, 0, 640], [0, -240, 0, 360], [0, 0, 0, 1]])
        self.arm = np.array([[-.6, .1, 3], [-.35, -.02, 2.81], [-.12, .12, 2.89]])
        self.leg = np.array([[.35, -.46, 2], [.55, -.08, 2.21], [.43, .25, 2.45]])

    def test_perspective_arms_and_inverted_orthographic_legs(self):
        for joint, points, projection, delta in (
            (4, self.arm, self.perspective, [[.07, -.12, .18], [.09, .2, -.13]]),
            (0, self.leg, self.ortho, [[-.04, .02, -.22], [.09, .1, .20]]),
        ):
            for sign in (1, -1):
                with self.subTest(joint=joint, sign=sign):
                    xyz = points * [sign, 1, 1]
                    slot = joint if sign == 1 else joint + 2
                    target = pixels(evaluate(points, delta, joint) * [sign, 1, 1], projection)[1:]
                    fit = fit_limb(*xyz, *target, projection)
                    result = evaluate(xyz, fit, slot)
                    np.testing.assert_array_equal(result[0], xyz[0])
                    before = np.diff(xyz, axis=0)
                    after = np.diff(result, axis=0)
                    np.testing.assert_allclose(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1), atol=1e-12)
                    np.testing.assert_allclose((fit * before).sum(axis=1), 0., atol=1e-12)
                    self.assertLess(np.linalg.norm(pixels(result, projection)[1:] - target), 1.)

    def test_wrist_alone_and_missing_observations(self):
        target = pixels(self.arm, self.perspective)[-1] + [12., -21.]
        fit = fit_limb(*self.arm, None, target, self.perspective)
        result = pixels(evaluate(self.arm, fit), self.perspective)
        self.assertLess(np.linalg.norm(result[-1] - target), 1.)
        for missing in (None, (None, None), (400., np.nan), (np.inf, 220.)):
            np.testing.assert_allclose(fit_limb(*self.arm, missing, target, self.perspective), fit)
            np.testing.assert_array_equal(fit_limb(*self.arm, (4., 7.), missing, self.perspective,
                                                   previous=fit), np.zeros((2, 3)))
        exact = pixels(self.arm, self.perspective)[1:]
        np.testing.assert_array_equal(fit_limb(*self.arm, *exact, self.perspective, previous=fit), 0.)

    def test_camera_roll_and_resolution_do_not_change_pose(self):
        target = pixels(self.arm, self.perspective)[1:] + [[14., -21.], [12., -21.]]
        fit = fit_limb(*self.arm, *target, self.perspective)
        # Express the same arm and camera in a rotated, translated world.
        rotation = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        shift = np.array([2., -1., .5])
        inverse = np.eye(4)
        inverse[:3, :3] = rotation.T
        inverse[:3, 3] = -rotation.T @ shift
        projection = np.diag([2., 2., 1.]) @ self.perspective @ inverse
        transformed = fit_limb(*(self.arm @ rotation.T + shift), *(2 * target), projection)
        np.testing.assert_allclose(transformed, fit @ rotation.T, atol=1e-10)

    def test_symmetric_depth_follows_last_accepted_branch(self):
        straight = np.array([[0., 0., 3.], [.3, 0., 3.], [.6, 0., 3.]])
        for sign in (-1, 1):
            prior = sign * np.array([[0., .45, 0.], [0., .25, 0.]])
            for x in (778, 777, 779, 776, 778):
                fit = fit_limb(*straight, None, (x, 360), self.ortho, previous=prior)
                self.assertLess(np.linalg.norm(fit - prior), .05)
                self.assertGreater(sign * fit[0, 1], .3)
                self.assertAlmostEqual(pixels(evaluate(straight, fit), self.ortho)[2, 0], x, delta=1.)
                prior = fit

    def test_unreachable_target_limits_both_rotations_and_preserves_bend(self):
        for z in (2.92, 3.08):
            points = np.array([[0., 0., 3.], [.3, 0., z], [.6, 0., 3.]])
            prior = np.sign(z - 3.) * np.array([[0., .25, 0], [0., -.5, 0]])
            fit = fit_limb(*points, (701, 358), (500, 40), self.ortho, previous=prior, limit_deg=20.)
            self.assertGreater(np.linalg.norm(fit), .1)
            self.assertLessEqual(np.degrees(np.linalg.norm(fit, axis=1)).max(), 20. + 1e-9)
            result = evaluate(points, fit)
            upper, line = result[1:] - result[0]
            pole = upper - line * (upper @ line) / (line @ line)
            self.assertGreater(pole[2] * (z - 3.), 0.)
            self.assertGreater(np.cross(*np.diff(points, axis=0)) @ np.cross(*np.diff(result, axis=0)), 0.)

    def test_invalid_pose_and_camera(self):
        for pose, projection in ((self.arm, np.zeros((3, 4))), (self.arm, -self.perspective),
                                 (self.arm[[0, 1, 1]], self.ortho), (self.leg * np.nan, self.ortho)):
            np.testing.assert_array_equal(fit_limb(*pose, None, (300, 120), projection), 0.)

    def test_candidate_passing_through_camera_does_not_break_other_trials(self):
        points = np.array([[-.178, -.143, .153], [-.132, -.009, .196], [.277, .135, .113]])
        fit = fit_limb(*points, (600, 350), (120, 360), self.perspective)
        self.assertTrue(np.isfinite(fit).all())
        self.assertGreater(evaluate(points, fit)[:, 2].min(), 0.)
