"""Local source evidence must survive scale, mirroring and conservative ID checks."""
import unittest
from copy import deepcopy
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np

    from film_worker.support_balance_evidence import evidence


SIZE = (1000, 600)
OPEN = dict(nose=(582, 413), right_shoulder=(550, 410), right_elbow=(553, 480),
            right_wrist=(585, 565), right_hip=(350, 325), right_knee=(260, 435), right_ankle=(190, 525),
            left_shoulder=(536, 318), left_hip=(347, 290), left_knee=(236, 320), left_ankle=(95, 320))
PLANT = dict(right_elbow=(575, 463), right_wrist=(596, 559))
HEAD = dict(nose=(500, 515), right_shoulder=(543, 463), right_elbow=(600, 451), right_wrist=(610, 549),
            right_hip=(527, 255), right_knee=(568, 177))
LIFT = dict(right_elbow=(569, 425), right_wrist=(596, 469))


def person(key, pose, ambiguous=False):
    return dict(id=key, ambiguous=ambiguous, detection_confidence=.84,
                joints={k: dict(x=x, y=y, source='pose', confidence=.82) for k, (x, y) in pose.items()})


def sample():
    people = [person(7, OPEN) for _ in range(3)] + [person(7, PLANT), None]
    people += [person(k, PLANT, True) for k in (9, 10, 11)]
    people += [person(21, HEAD), person(21, dict(HEAD, nose=(502, 514))),
               person(26, LIFT, True), person(28, LIFT, True), None]
    return [dict(shot=3, frame=f, people=[p] if p else []) for f, p in enumerate(people, 101)]


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class BalanceEvidenceTests(unittest.TestCase):
    def test_direct_endpoints_and_absolute_release_after_dropout(self):
        rows = sample()
        rows[9]['people'].append(dict(person(35, HEAD), detection_confidence=.33))
        rows[9]['people'][0]['joints']['right_shoulder']['confidence'] = .43
        original = deepcopy(rows)
        result = evidence(rows, SIZE, 24)
        self.assertEqual((result.j, result.release), (6, 111))
        self.assertEqual(result.opening, OPEN)
        self.assertEqual(result.closing, dict(nose=(502, 514), right_shoulder=(543, 463),
                                             right_elbow=(600, 451), right_wrist=(610, 549)))
        self.assertEqual(rows, original)

    def test_continuous_track_mirrored_at_double_resolution(self):
        rows = sample()
        for row in rows:
            for p in row['people']:
                p.update(id=7, ambiguous=False)
                p['joints'] = {k.replace('right_', 'other_').replace('left_', 'right_').replace('other_', 'left_'):
                               dict(v, x=2 * (1000 - v['x']), y=2 * v['y']) for k, v in p['joints'].items()}
        result = evidence(rows, (2000, 1200), 24)
        self.assertEqual((result.j, result.release), (4, 111))
        self.assertEqual(result.closing['left_wrist'], (780, 1098))

    def test_free_arm_needs_consistent_shoulders_and_elbows_and_at_least_one_direct_wrist(self):
        rows = sample()
        arm = dict(left_shoulder=(422, 461), left_elbow=(339, 429), left_wrist=(266, 393))
        for row in rows[8:10]:
            row['people'][0]['joints'].update(person(21, arm)['joints'])
        del rows[8]['people'][0]['joints']['left_wrist']
        self.assertEqual(evidence(rows, SIZE, 24).free_arm, tuple(arm.values()))
        for i, joint, change in ((8, 'left_elbow', dict(x=378)), (8, 'left_elbow', dict(y=498)),
                                 (9, 'left_wrist', dict(source='flow')), (9, 'left_wrist', dict(y=459)),
                                 (9, 'left_shoulder', dict(confidence=.39))):
            with self.subTest(joint=joint, change=change):
                invalid = deepcopy(rows)
                invalid[i]['people'][0]['joints'][joint].update(change)
                self.assertIsNone(evidence(invalid, SIZE, 24).free_arm)

    def test_require_supported_body_and_direct_joints_in_all_three_phases(self):
        for i, name, change in ((0, 'right_hip', dict(x=529)), (1, 'right_ankle', dict(y=404)),
                                (1, 'left_ankle', dict(source='flow')), (2, 'right_wrist', dict(x=634)),
                                (1, 'right_elbow', dict(confidence=.4)), (8, 'nose', dict(y=449)),
                                (9, 'nose', dict(source='ik')), (8, 'right_shoulder', dict(source='unknown')),
                                (9, 'right_hip', dict(y=485)), (9, 'right_wrist', dict(x=751)),
                                (10, 'right_wrist', dict(y=549)), (11, 'right_elbow', dict(source='flow'))):
            with self.subTest(index=i, name=name, change=change):
                rows = sample()
                rows[i]['people'][0]['joints'][name].update(change)
                self.assertIsNone(evidence(rows, SIZE, 24))

    def test_do_not_borrow_a_track_or_a_competing_hand(self):
        for i, change in ((1, dict(id=17)), (0, dict(ambiguous=True)), (2, dict(box_source='interpolated')),
                          (6, dict(ambiguous=False)), (8, dict(id=20)), (9, dict(ambiguous=True)),
                          (9, dict(detection_confidence=.42)), (10, dict(ambiguous=False))):
            with self.subTest(index=i, change=change):
                rows = sample()
                rows[i]['people'][0].update(change)
                self.assertIsNone(evidence(rows, SIZE, 24))
        for i, other in ((0, person(99, OPEN)), (2, person(7, {})), (5, person(99, PLANT, True)),
                         (8, person(7, {})), (9, person(35, HEAD)), (10, person(99, LIFT, True)),
                         (10, person(21, dict(right_wrist=HEAD['right_wrist'])))):
            with self.subTest(index=i, key=other['id']):
                rows = sample()
                rows[i]['people'].append(other)
                self.assertIsNone(evidence(rows, SIZE, 24))
        rows = sample()
        rows[8]['people'][0]['joints']['left_wrist'] = dict(x=386, y=549, source='pose', confidence=.8)
        self.assertIsNone(evidence(rows, SIZE, 24))

    def test_reject_cut_missing_frame_long_dropout_and_incomplete_exit(self):
        for change in (dict(shot=9), dict(frame=102), dict(excluded=1)):
            rows = sample()
            rows[5].update(change)
            self.assertIsNone(evidence(rows, SIZE, 24))
        rows = sample()
        for row in rows[3:8]:
            row['people'] = []
        self.assertIsNone(evidence(rows, SIZE, 24))
        self.assertIsNone(evidence(sample()[:-2], SIZE, 24))
        self.assertIsNone(evidence(sample(), SIZE, 5))

    def test_independent_scan_vetoes_unchanged_wrist_or_global_flash(self):
        rows = sample()
        rows[9]['luma'] = np.full((60, 100), 200, np.uint8)
        rows[10]['luma'] = rows[9]['luma'].copy()
        self.assertIsNone(evidence(rows, SIZE, 24))
        rows[10]['luma'][:] = 100
        self.assertIsNone(evidence(rows, SIZE, 24))
        rows[10]['luma'][:] = 200
        rows[10]['luma'][51:59, 58:65] = 130
        self.assertEqual(evidence(rows, SIZE, 24).release, 111)
        rows[10]['repeat_previous'] = True
        self.assertIsNone(evidence(rows, SIZE, 24))
