"""Numerical regression tests for repeated L3 contacts, without Blender."""
import importlib.util
import itertools
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from film_worker import contact_math as cm


@unittest.skipIf(np is None, 'requires NumPy')
class ContactReuseTests(unittest.TestCase):
    def setUp(self):
        cube = np.array(list(itertools.product((-1., 1.), repeat=3)))
        edges = np.array([(i, j) for i in range(8) for j in range(i) if i ^ j in (1, 2, 4)])

        def box(x, y, z):
            vertices = (cube - (0, 0, 1)) * (x / 2, y / 2, z / 2)
            return cm.Shape.from_mesh(vertices, edges, np.eye(3))

        self.shapes = [box(.1, .1, .36)] * 4 + [box(.1, .1, .25)] * 4 + [box(.4, .2, .5), box(.15, .15, .2)]
        self.pose = np.tile(np.eye(4), (10, 1, 1))
        self.pose[:, :3, 3] = [(-.11, 0, 0), (-.11, 0, -.36), (.11, 0, 0), (.11, 0, -.36),
                               (-.238, 0, .5), (-.238, 0, .25), (.26, 0, .5), (.26, 0, .25),
                               (0, 0, .5), (0, 0, .75)]
        self.eye = np.array([1., -4., 2.])

    def test_all_pair_derivatives_match_full_49_sample_calculation(self):
        batch = cm.moved(self.pose, cm._OFFSETS + np.linspace(-.3, .2, 24))
        for i, j in cm.PAIRS:
            with self.subTest(pair=(i, j)):
                distance, axes = cm._separation(self.shapes, batch, i, j)
                valid = np.isfinite(distance).all(axis=0)
                gradient = (distance[1:25, valid] - distance[25:, valid]).T / (2 * cm._STEP)
                d, g, normals, mask = cm._linearize(self.shapes, batch, i, j, .0015)
                np.testing.assert_array_equal(mask, valid)
                np.testing.assert_array_equal(normals, axes)
                np.testing.assert_array_equal(d, distance[0, valid] + .0015)
                np.testing.assert_array_equal(g, gradient)

    def test_all_pairs_match_individual_bounds_checks_in_order(self):
        for pose in cm.moved(self.pose, np.random.default_rng(2).normal(0., .45, (6, 24))):
            for margin in (0., .0015, .1):
                expected = cm.contacts(self.shapes, pose, margin, list(cm.PAIRS))
                self.assertEqual(list(cm.contacts(self.shapes, pose, margin).items()), list(expected.items()))

    def test_camera_and_pose_changes_are_exact_and_run_local(self):
        moved = self.pose.copy()
        moved[9, 2, 3] = np.nextafter(moved[9, 2, 3], 1.)
        eye = np.nextafter(self.eye, 0.)
        samples = [(self.pose, self.eye), (self.pose.copy(), self.eye.copy()), (self.pose, eye),
                   (moved, eye), (moved, None), (moved, None), (self.pose, self.eye)]
        with (patch.object(cm, '_weights', wraps=cm._weights) as weights,
              patch.object(cm, '_landmarks', wraps=cm._landmarks) as landmarks):
            result = cm.solve_run(self.shapes, samples, 1.)
            self.assertEqual(weights.call_count, 5)
            self.assertEqual(landmarks.call_count, 3)
            cm.solve_run(self.shapes, samples[:1], 1.)
            self.assertEqual(weights.call_count, 6)
            self.assertEqual(landmarks.call_count, 4)
        self.assertEqual(len(result), len(samples))
        self.assertFalse(np.shares_memory(result[0], result[1]))

    def test_two_arm_history_matches_recomputing_every_frame(self):
        self.pose[6:8, 0, 3] -= .02
        samples = [(self.pose, self.eye)] * 7 + [(self.pose, self.eye + 1)] * 2
        # Vary an unused homogeneous row to force fresh calculations with
        # identical 3D geometry, while keeping a single continuous trajectory.
        fresh = []
        for frame, (pose, eye) in enumerate(samples):
            unique = pose.copy()
            unique[0, 3, 0] = frame
            fresh.append((unique, eye))
        expected = cm.solve_run(self.shapes, fresh, 1.)
        with patch.object(cm, '_fixed_candidates', wraps=cm._fixed_candidates) as fixed:
            actual = cm.solve_run(self.shapes, samples, 1.)
            self.assertEqual(fixed.call_count, 2)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(any(not np.array_equal(actual[0], angles) for angles in actual[1:7]))

    def test_long_hold_keeps_frame_numbers_bake_and_fresh_world_recheck(self):
        spec = importlib.util.find_spec('film_worker.contact_solver')
        solver = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, mathutils=SimpleNamespace(Quaternion=object, Vector=object)):
            spec.loader.exec_module(solver)
        parts = {tag: SimpleNamespace(matrix_world=matrix, parent_type='OBJECT', rotation_mode='QUATERNION')
                 for tag, matrix in zip(cm.TAGS, self.pose)}
        parts['root'] = SimpleNamespace(name='background')
        frames = list(range(11, 915))
        visited = []

        def set_frame(frame, subframe=0.):
            visited.append((frame, subframe))

        scene = SimpleNamespace(frame_current=9, frame_subframe=.25, frame_set=set_frame, camera=None)
        # Leave evaluated transforms unchanged: the report must expose the
        # residual penetration even if numeric projections predicted success.
        with (patch.object(solver, '_geometry', return_value=(self.shapes, 1.)),
              patch.object(solver, '_bake') as bake,
              patch.object(solver, 'contacts', wraps=cm.contacts) as measure,
              patch.object(cm, '_project', wraps=cm._project) as project):
            report = solver.repair_actor(scene, parts, frames[0], frames[-1])
            self.assertEqual(project.call_count, 1)
            self.assertEqual(measure.call_count, 2)
            self.assertEqual(visited, [(f, 0.) for f in frames] * 2 + [(9, .25)])
            self.assertEqual(list(bake.call_args.args[2]), frames)
            self.assertEqual(report['corrected_numbers'], frames)
            self.assertEqual([r['frame'] for r in report['after']['contacts']], frames)
            self.assertEqual(report['before'], report['after'])
            self.assertEqual(solver.audit_actor(scene, parts, frames[0], frames[-1]), report['after'])
            self.assertEqual(measure.call_count, 3)
