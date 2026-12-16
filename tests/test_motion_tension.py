"""Only a continuous moving contour can continue an authored shoulder reach."""
import unittest
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec('numpy'):
    import numpy as np
    from film_worker.motion_tension import evidence


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class TensionTests(unittest.TestCase):
    def setUp(self):
        self.shot = dict(start=71, end=82)
        self.reach = dict(start=71, end=74, actor='one', target='two', side='L', target_side='L', part='shoulder')
        self.rows, self.pairs = [], {}
        self.motion = SimpleNamespace(shot_rows=self.rows, size=(1000, 600), extension_context=(None, self.pairs))
        y, x = (np.indices((96, 160)) + .5) * 6.25

        def point(x, y):
            return dict(x=x, y=y, confidence=.77, source='pose')

        for f in range(71, 83):
            height = 350 - 13 * (f - 74)
            actor = dict(id=12, detection_confidence=.8, joints=dict(left_shoulder=point(340, height),
                         left_elbow=point(420, height), left_wrist=point(500, height)))
            other = dict(id=41, detection_confidence=.8, box=[505, 80, 825, 550], joints={})
            gray = np.full(x.shape, 190, dtype=np.uint8)
            gray[(x < 534) & (abs(y - height) < 10)] = 140
            gray[(x >= 485) & (x <= 630) & (y > height + 12)] = 32
            if f >= 79:
                elbow_y = height - 26 - 13 * (f - 79)
                other['joints'] = dict(right_elbow=point(600, elbow_y), right_shoulder=point(675, elbow_y + 16))
                slope = (elbow_y - height - 5) / 66
                gray[(x > 530) & (x <= 605) & (abs(y - height - 5 - slope * (x - 534)) < 14)] = 32
                gray[(x >= 530) & (x <= 555) & (y > height - 10)] = 32
            self.rows.append(dict(frame=f, time_s=f / 25, shot=7, people=[actor, other], luma=gray))
            self.pairs[f] = {'one': 12, 'two': 41} if f <= 73 or f >= 79 else {'one': 12}

    def result(self):
        return evidence(self.motion, self.shot, self.reach)

    def test_occlusion_and_opposite_elbow_on_both_sides_and_contrast_polarities(self):
        for mirror in (False, True):
            if mirror:
                self.reach.update(side='R', target_side='R')
                for row in self.rows:
                    row['luma'] = row['luma'][:, ::-1]
                    for p in row['people']:
                        p['joints'] = {k.replace('left', 'right') if k.startswith('left') else k.replace('right', 'left'):
                                       dict(v, x=1000-v['x']) for k, v in p['joints'].items()}
                    row['people'][1]['box'] = [175, 80, 495, 550]
            for _ in range(2):
                switch, signals = self.result()
                self.assertEqual(switch, 79)
                self.assertEqual(list(signals), list(range(75, 83)))
                for f, (shoulder, elbow, wrist, other) in signals.items():
                    self.assertTrue(all(isinstance(v, np.ndarray) for v in (shoulder, elbow, wrist)))
                    if f < switch:
                        self.assertIsNone(other)
                    else:
                        self.assertEqual(other[0], 400 if mirror else 600)
                for row in self.rows:
                    row['luma'] = 255 - row['luma']

    def test_reject_lost_identity_cut_low_confidence_and_nonshoulder_contacts(self):
        for n, changes in [(3, dict(shot=9)), (5, dict(frame=0)), (6, dict(excluded=1)), (6, dict(people=[])),
                           (7, dict(luma=None)), (9, dict(shot=8)), (-1, dict(time_s=9))]:
            old = self.rows[n]
            self.rows[n] = dict(old, **changes)
            self.assertIsNone(self.result(), (n, changes))
            self.rows[n] = old
        for f, changes in [(71, {}), (74, {'one': 99}), (76, {'one': 12, 'third': 41}), (80, {'one': 12})]:
            original = self.pairs[f]
            self.pairs[f] = changes
            if f == 71:
                self.pairs[72] = {}
            self.assertIsNone(self.result(), f)
            self.pairs[f] = original
            self.pairs[72] = dict(self.pairs[71])
        for i, who, name, changes in [(6, 0, 'left_wrist', dict(source='flow')),
                                      (8, 1, 'right_elbow', dict(confidence=.2)),
                                      (9, 1, 'right_elbow', dict(y=480))]:
            joints = self.rows[i]['people'][who]['joints']
            original = joints[name]
            joints[name] = dict(original, **changes)
            self.assertIsNone(self.result())
            joints[name] = original
        self.reach['part'] = 'wrist'
        self.assertIsNone(self.result())

    def test_reject_unrelated_foreground_gaps_static_background_or_release(self):
        original = deepcopy(self.rows)
        for change in ('blank', 'separated', 'same_background', 'release', 'ambiguous', 'distant', 'wrong_arm'):
            self.rows[:] = deepcopy(original)
            if change == 'blank':
                self.rows[6]['luma'][:] = 90
            elif change == 'separated':
                self.rows[-1]['luma'][:, 90:95] = 190
            elif change == 'same_background':
                self.rows[-1]['luma'][:, 84:] = 32
            elif change == 'release':
                self.rows[-1]['luma'] = self.rows[4]['luma']
            elif change == 'ambiguous':
                self.rows[6]['people'][1]['ambiguous'] = True
            elif change == 'distant':
                self.rows[6]['people'][1]['box'] = [800, 250, 925, 500]
            else:
                self.reach['target_side'] = 'R'
            self.assertIsNone(self.result(), change)
