"""A sustained two-person reach can preserve proximity in the image only."""
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec('numpy'):
    import numpy as np

    from film_worker.support_extension import _distance, _fit, _follow


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.shot = dict(start=51, end=61)
        self.row = dict(actor='A', side='R', target='B', target_side='L', part='forearm', start=51, end=52)
        self.source = np.array([[500., 180.], [426., 194.], [350., 205.]])
        self.receiver = np.array([[270., 110.], [298., 201.], [294., 307.]])
        self.pose = np.tile(np.eye(4), (10, 1, 1))
        self.pose[9, 2, 3] = 1.
        self.poses = {f: dict(A=self.pose, B=self.pose) for f in range(51, 62)}
        self.pairs = {f: dict(A=2, B=4) for f in self.poses}
        self.matrix = np.array([[400., 0., 0., 0.], [0., 0., -400., 400.], [0., 0., 0., 1.]])
        self.matrices = dict.fromkeys(self.poses, self.matrix)
        self.occupied = {52: {('A', 6), ('B', 4)}}

        def person(key, side, points):
            joints = {side + '_' + name: dict(source='pose', confidence=.8, x=x, y=y)
                      for name, (x, y) in zip(('shoulder', 'elbow', 'wrist'), points)}
            return dict(id=key, joints=joints)

        rows = [dict(frame=f, shot=3, people=[person(2, 'right', self.source), person(4, 'left', self.receiver)])
                for f in self.poses]
        self.motion = SimpleNamespace(shot_rows=rows, size=(960, 540), reaches={})

    def follow(self):
        return _follow(self.motion, self.shot, self.row, self.poses, self.matrices, self.pairs, self.occupied)

    def test_require_extension_on_the_declared_side_through_the_last_contact(self):
        self.assertEqual(list(self.follow()), list(range(53, 62)))
        self.row['side'] = 'L'
        self.assertFalse(self.follow())
        self.row['side'] = 'R'
        self.row['part'] = 'wrist'
        self.assertFalse(self.follow())
        self.row['part'] = 'upper_arm'
        del self.pairs[52]['B']
        self.assertFalse(self.follow())

    def test_bridge_two_frames_only_with_direct_observations_on_both_sides(self):
        for f in (56, 57):
            self.motion.shot_rows[f - 51]['people'][0]['joints']['right_wrist'].update(source='flow', x=42)
        goals = self.follow()
        self.assertTrue(np.allclose(goals[56][0], self.source))
        for f in (59, 60):
            del self.pairs[f]['B']
        self.assertIn(60, self.follow())
        del self.pairs[61]['B']
        self.assertEqual(max(self.follow()), 58)
        self.pairs[59]['C'] = 4
        self.pairs[61]['B'] = 4
        self.assertEqual(max(self.follow()), 58)

    def test_stop_at_release_cut_reassignment_or_a_conflicting_hand(self):
        row = self.motion.shot_rows[7]
        values = [(row, 'excluded', True), (row, 'shot', 4), (row['people'][0], 'ambiguous', True),
                  (self.pairs[58], 'A', 5), (self.occupied, 58, {('B', 4)}),
                  (self.motion.reaches, 58, {(2, 'R'): (4, 'R', 'upper_arm')}),
                  (row['people'][0]['joints']['right_wrist'], 'y', 95.)]
        for obj, key, value in values:
            with self.subTest(key=key):
                old = obj.copy()
                obj[key] = value
                self.assertEqual(max(self.follow()), 57)
                obj.clear()
                obj.update(old)

    def test_project_the_end_face_and_reject_a_blocked_reach(self):
        cap = np.array([[350., 180.], [352., 180.], [352., 210.], [350., 210.]])
        # The same rightward goal can be solved either by reaching from the
        # shoulder or by flexing the receiving elbow. No scaling is allowed.
        vertices = np.array([[x, y, z] for x in (-.05, .05) for y in (-.03, .03) for z in (-.26, 0.)])
        shapes = [SimpleNamespace(vertices=vertices)] * 10
        self.pose[4, :3, 3] = [.75, 0., .75]
        self.pose[5, :3, 3] = [.75, 0., .50]
        tip = np.array([0., 0., -.25])

        def fit(clear):
            return _fit(self.pose, 4, tip, shapes, self.matrix, cap, self.source, self.receiver, None, clear)

        self.assertIsNone(fit(lambda trial: False))
        angles, trial = fit(lambda trial: True)
        self.assertFalse(angles[:4].any() or angles[6:].any())
        self.assertAlmostEqual(np.linalg.norm(trial[5, :3, 3] - trial[4, :3, 3]), .25)
        self.assertAlmostEqual(np.linalg.norm(trial[5, :3, :3] @ tip), .25)
        self.assertTrue(np.array_equal(trial[6:], self.pose[6:]))
        self.assertLess(_distance(cap, cap[None] + [1, 0])[0], 0.)
        cap[:, 0] -= 31
        self.assertIsNone(fit(lambda trial: True))
