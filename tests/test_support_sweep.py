"""Interpolation quality is part of choosing a contact path."""
import itertools
import unittest
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np
    from film_worker.contact_math import Shape, _rotations
    from film_worker.support_reach import _sequence
    from film_worker.support_sweep import _arc, _detour, release_cost, sweep_cost


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class SweepTests(unittest.TestCase):
    def setUp(self):
        cube = np.array(list(itertools.product((-.04, .04), repeat=3)))
        shape = Shape(cube, np.eye(3), np.eye(3), None)
        self.shapes = (shape,) * 3
        self.arms = np.tile(np.eye(4), (2, 2, 1, 1))
        self.arms[:, :, 0, 3] = -.15
        self.arms[1, :, 1, 3] = .3
        self.person = np.tile(np.eye(4), (2, 1, 1))
        self.person[1, 2, 3] = .4

    def test_two_clear_endpoints_can_sweep_through_a_partner(self):
        arms = self.arms.copy()
        arms[:, :, 0, 3] += .3
        costs = sweep_cost((self.arms, self.person), (arms, self.person), self.shapes, 1.)
        self.assertGreater(costs[0, 0], 50.)
        self.assertEqual(costs[1, 1], 0.)
        # Prefer a different elbow only when both samples belong to the same run.
        sample = np.arange(2), np.array([0., 1.]), np.array([[0.], [.25]])
        self.assertEqual(dict(_sequence({4: sample, 5: sample, 7: sample}, {5: costs})), {4: 1, 5: 1, 7: 0})

    def test_rotation_takes_short_arc_and_preserves_rigidity_at_a_half_turn(self):
        start = np.tile(np.eye(3), (3, 1, 1))
        end = _rotations(np.radians(np.array([[0., 0., 350.], [0., 180., 0.], [0., 0., 0.]])))
        arc = _arc(start, end)
        np.testing.assert_allclose(arc(0.), start, atol=1e-7)
        np.testing.assert_allclose(arc(1.), end, atol=1e-7)
        np.testing.assert_allclose(arc(.5) @ arc(.5), end, atol=1e-7)
        np.testing.assert_allclose(np.linalg.det(arc(.5)), np.ones(3))
        self.assertGreater(arc(.5)[0, 0, 0], .99)

    def test_release_needs_space_at_torso_but_not_a_gap_to_the_arm(self):
        self.person[1, :3, 3] = [-.06, 0., 0.]
        costs = release_cost((self.arms, self.person), self.shapes, 1.)
        self.assertGreater(costs[0], costs[1])
        self.assertEqual(costs[1], 0.)
        self.person[0, :3, 3] = self.arms[0, 1, :3, 3]
        self.assertFalse(list(_detour(self.arms[0, 1], self.person, self.shapes, 1.)))

    def test_local_detour_keeps_the_elbow_pivot(self):
        arm = np.eye(4)
        self.shapes[0].vertices = self.shapes[0].vertices + [0., 0., -.30]
        self.person[0, :3, 3] = [.075, 0., -.3]
        turn, trial = next(_detour(arm, self.person, self.shapes, 1.))
        np.testing.assert_array_equal(trial[:, 3], arm[:, 3])
        np.testing.assert_allclose(trial[:3, :3], _rotations(turn))
        self.assertLessEqual(np.linalg.norm(turn), np.radians(5.))
