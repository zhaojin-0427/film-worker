import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec('numpy'):
    import numpy as np

    from film_worker.support_roll import TAGS, _arm, _entry, moved


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class RollEntryTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.pairs, self.projected = [], {}, {}
        # The observed head stays low while the hips rise. The projected head
        # only reaches the observed height as the roll completes.
        for f, hip in enumerate((800, 790, 770, 755, 740, 725, 700, 630), start=11):
            joints = {name: dict(x=x, y=y, source='pose', confidence=.95)
                      for name, x, y in [('nose', 500, 820), ('left_shoulder', 455, 800),
                                         ('right_shoulder', 545, 800), ('left_hip', 460, hip),
                                         ('right_hip', 540, hip)]}
            self.rows.append(dict(frame=f, shot=2, people=[dict(id=7, joints=joints)]))
            self.pairs[f] = {'actor': 7}
            self.projected[f] = {'actor': {'nose': (500, 680 + (f - 11) * 20)}}

    def entry(self):
        return _entry(self.rows, self.pairs, 'actor', self.projected, (1000, 1000))

    def test_requires_both_hip_rise_and_projected_head_descent(self):
        self.assertEqual(self.entry(), 18)
        self.assertIsNone(_entry(self.rows[:-1], self.pairs, 'actor', self.projected, (1000, 1000)))
        for frame in self.projected.values():
            frame['actor']['nose'] = (500, 680)
        self.assertIsNone(self.entry())

    def test_rejects_cut_ambiguity_and_reassignment(self):
        row = self.rows[3]
        for target, key, value in [(row, 'shot', 3), (row, 'excluded', True),
                                   (row['people'][0], 'ambiguous', True),
                                   (self.pairs[14], 'actor', 8)]:
            with self.subTest(key=key):
                original = target.copy()
                target[key] = value
                self.assertIsNone(self.entry())
                target.clear()
                target.update(original)

    def test_bridges_only_short_uncontested_interpolations(self):
        for f in (13, 14, 15):
            self.pairs[f].clear()
            self.projected.pop(f)
            person = self.rows[f - 11]['people'][0]
            person['joints'] = {}
            self.assertIsNone(self.entry())
            person['box_source'] = 'interpolated'
            if f == 15:  # Five observations remain, but the gap is too long.
                self.assertIsNone(self.entry())
            else:
                self.assertEqual(self.entry(), 18)
                self.pairs[f]['other'] = 7
                self.assertIsNone(self.entry())
                self.pairs[f].clear()


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class RollArmTests(unittest.TestCase):
    def setUp(self):
        self.ground = 1.35
        self.pose = np.tile(np.eye(4), (len(TAGS), 1, 1))
        self.pose[:, 0, 3] = 10.  # Keep unrelated parts away from the moving arm.
        self.pose[4, :3, 3] = [0., 0., self.ground + .35]
        self.shapes = [SimpleNamespace(vertices=np.zeros((2, 3))) for _ in TAGS]

    def solve(self, upper, forearm, drop):
        self.pose[5, :3, 3] = self.pose[4, :3, 3] + upper
        self.shapes[4].vertices[1] = upper
        self.shapes[5].vertices[1] = forearm
        matrix = np.array([[500., 0., 0., 0.], [0., 0., -500., 0.], [0., 0., 0., 1.]])
        return _arm(self.shapes, self.pose, 4, forearm, matrix, drop, np.zeros((2, 3)),
                    1., self.ground)

    def test_lift_clears_raised_floor_and_preserves_bone_lengths(self):
        upper, forearm = np.array([.24, 0., -.23]), np.array([.28, 0., -.12])
        drop = .18
        angles = self.solve(upper, forearm, drop)
        self.assertIsNotNone(angles)
        delta = np.zeros((8, 3))
        delta[4:6] = angles
        trial = moved(self.pose, delta)[0]
        trial[:, 2, 3] -= drop
        shoulder, elbow = trial[4:6, :3, 3]
        wrist = elbow + trial[5, :3, :3] @ forearm
        clearance = min(shoulder[2], elbow[2], wrist[2]) - self.ground
        self.assertGreater(clearance, 0.)
        self.assertLess(clearance, .085)
        self.assertAlmostEqual(np.linalg.norm(elbow - shoulder), np.linalg.norm(upper))
        self.assertAlmostEqual(np.linalg.norm(wrist - elbow), np.linalg.norm(forearm))

    def test_no_solution_for_straight_arm_or_submerged_shoulder(self):
        straight = np.array([.24, 0., -.175])
        self.assertIsNone(self.solve(straight, straight, .18))
        self.assertIsNone(self.solve(np.array([.24, 0., -.23]), np.array([.28, 0., -.12]), .4))
