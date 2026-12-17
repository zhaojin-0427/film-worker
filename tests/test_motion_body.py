"""Rigid full-body fit through the palm, foot and head support changes."""
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

if find_spec('numpy'):
    import numpy as np

    from film_worker import motion_body as body, motion_flight as flight, support_balance as balance

    if __package__:
        from .test_support_balance import rotation, sequence
    else:
        from test_support_balance import rotation, sequence


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class BodyTests(unittest.TestCase):
    def setup_transfer(self, side):
        args = sequence(side)
        _, self.views, self.support, self.geometry, self.floor, self.tips, ref, self.center, h = args
        self.keys = balance._solve(*args)
        self.size = (1000, h)
        self.refs = dict.fromkeys(body.CHAINS, ref)
        self.axis = rotation(63, -12, 7)

    def image(self, f):
        return flight._projection(self.views[f], self.keys[f], self.refs, self.center)

    def targets(self, f, dx=6):
        return {k: ((x + dx, y), .9) for k, (x, y) in self.image(f).items()}

    def row(self, f):
        joints = {k: dict(x=x, y=y, confidence=c, source='pose') for k, ((x, y), c) in self.targets(f).items()}
        person = dict(id=1, detection_confidence=.9, joints=joints)
        return dict(frame=f, people=[person], luma=np.arange(100, dtype=np.uint8).reshape(10, 10))

    def test_both_sides_fit_together_without_stretching_or_losing_either_contact(self):
        for j in (4, 6):
            self.setup_transfer(j)
            for f, other in ((10, j - 4), (14, 9)):
                with self.subTest(side=j, frame=f):
                    pose, camera = self.keys[f].copy(), self.views[f].copy()
                    targets = self.targets(f)
                    fitted, axis = body.solve_body(pose, self.axis, camera, self.refs, self.tips, self.center,
                                                   self.geometry, self.floor, (j, other), targets, self.size[1])
                    np.testing.assert_array_equal(self.keys[f], pose)
                    np.testing.assert_array_equal(self.views[f], camera)
                    np.testing.assert_array_equal(fitted[9, :3, :3], pose[9, :3, :3])
                    delta = axis @ self.axis.T
                    thorax = fitted[8, :3, :3] @ pose[8, :3, :3].T
                    self.assertGreater(np.linalg.norm(delta - np.eye(3)), .001)
                    self.assertGreater(np.linalg.norm(thorax - delta), .001)
                    for k in body.CHAINS:
                        turn = delta if k < 4 else thorax
                        np.testing.assert_allclose(fitted[k, :3, 3] - fitted[8, :3, 3],
                                                   turn @ (pose[k, :3, 3] - pose[8, :3, 3]), atol=1e-10)
                        def lengths(p):
                            return np.linalg.norm(np.diff(flight._chain(p, k, self.refs[k]), axis=0), axis=1)
                        np.testing.assert_allclose(lengths(fitted), lengths(pose), atol=1e-10)
                    low = balance._low(fitted, self.geometry[0], self.floor)
                    for k in (j, other):
                        i, point = (9, self.center) if k == 9 else (k + 1, self.tips[k])
                        np.testing.assert_allclose(fitted[i, :2] @ np.r_[point, 1.],
                                                   pose[i, :2] @ np.r_[point, 1.], atol=5e-5)
                        self.assertAlmostEqual(low[i], .0005, delta=5e-5)
                    projected = flight._projection(camera, fitted, self.refs, self.center)
                    error = [np.subtract(projected[name], xy) for name, (xy, _) in targets.items()]
                    self.assertLess(np.linalg.norm(error), .9 * 6 * np.sqrt(len(targets)))

    def test_weak_or_impossible_corrections_keep_the_draft(self):
        self.setup_transfer(4)
        pose = self.keys[10].copy()
        targets = self.targets(10)

        def fit(points, pins=(0, 4), view=self.views[10]):
            return body.solve_body(pose, self.axis, view, self.refs, self.tips, self.center,
                                   self.geometry, self.floor, pins, points, self.size[1])

        self.assertIsNone(fit(targets, ()))
        self.assertIsNone(fit(targets, (9, 4)))
        self.assertIsNone(fit(targets, (0, 6)))
        self.assertIsNone(fit(targets, view=np.zeros((3, 4))))
        self.assertIsNone(fit(self.targets(10, 0)))
        self.assertIsNone(fit(self.targets(10, 300)))
        self.assertIsNone(fit({k: v for k, v in targets.items() if k.endswith(('elbow', 'knee', 'ankle'))}))
        with patch.object(body, 'contacts', return_value=[object()]) as check:
            self.assertIsNone(fit(targets))
            check.assert_called_once()
        np.testing.assert_array_equal(pose, self.keys[10])

    def test_unreliable_person_and_mixed_sides_do_not_supply_targets(self):
        self.setup_transfer(4)

        def targets(*people):
            return flight._body_targets([dict(people=people)], self.image(10), self.support, self.size)

        person = self.row(10)['people'][0]
        self.assertIn('left_shoulder', targets(person))
        self.assertFalse(targets(person, dict(person, id=2)))
        self.assertFalse(targets(dict(person, ambiguous=True)))
        self.assertFalse(targets(dict(person, box_source='interpolated')))
        joints = person['joints']
        joints['right_elbow']['source'] = 'flow'
        joints['left_hip'], joints['right_hip'] = joints['right_hip'], joints['left_hip']
        self.assertTrue({'left_hip', 'right_hip', 'right_elbow'}.isdisjoint(targets(person)))
        joints['left_wrist'], joints['right_wrist'] = joints['right_wrist'], joints['left_wrist']
        self.assertFalse(targets(person))

    def test_identical_pictures_share_evidence_but_do_not_bridge_release(self):
        self.setup_transfer(6)
        rows = [self.row(f) for f in self.keys]
        rows[1]['people'] = []
        axes = dict.fromkeys(self.keys, self.axis)
        transforms = dict.fromkeys(self.keys, (np.eye(3), np.zeros(3), 0., 1.))
        anchors = SimpleNamespace(transforms=transforms, center=self.center, head_on=13)
        args = (self.keys, axes, self.views, anchors, rows, self.size, self.refs, self.tips,
                self.geometry, self.floor, self.support)
        keys, turns, changed = flight.fit_transfer(*args)
        self.assertEqual(changed, list(range(10, 16)))
        self.assertIs(keys[10], keys[11])
        self.assertIs(turns[13], turns[15])
        for f in (16, 17):
            self.assertIs(keys[f], self.keys[f])
            self.assertIs(turns[f], axes[f])
        with patch.object(flight, 'continuous', return_value=False):
            keys, turns, changed = flight.fit_transfer(*args)
            self.assertIs(keys, self.keys)
            self.assertIs(turns, axes)
            self.assertFalse(changed)

    def test_continuity_checks_distal_points_even_with_a_fixed_elbow(self):
        self.setup_transfer(4)
        trial = self.keys[11].copy()
        updated = {**self.keys, 11: trial}
        self.assertTrue(body.continuous(self.keys, updated, self.refs, self.center, 1.))
        trial[7, :3, :3] = rotation(45, 0, 0)
        self.assertFalse(body.continuous(self.keys, updated, self.refs, self.center, 1.))
