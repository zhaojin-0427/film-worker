import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from film_worker import media, motion_observations as observations, visual_plan
from film_worker.engineering_checks import EngineeringValidationError


SIZE = (640, 360)


def point(x, y, confidence=.9, source='pose'):
    return dict(x=x, y=y, confidence=confidence, source=source)


def actor(key, **points):
    return dict(id=key, joints=points)


def reach(n, y=150):
    a = actor(8, left_shoulder=point(250, 100), right_shoulder=point(190, 100),
              left_hip=point(240, 200), right_hip=point(200, 200),
              left_elbow=point(300, 120), left_wrist=point(345, y))
    b = actor(4, right_shoulder=point(360, 60), right_elbow=point(360, 120), right_wrist=point(360, 180))
    return dict(frame=n, shot=1, people=[a, b])


class MotionObservationsTest(unittest.TestCase):
    def context(self, rows, numbers=None, cuts=()):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.worker = SimpleNamespace(root=root, count=len(rows), final_size=SIZE,
                                      timeline=dict(fps='30', display_size=SIZE))
        motion = root / 'motion'
        motion.mkdir()
        media.write_json(motion / 'report.json', dict(cuts=cuts))
        (motion / 'tracks.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        raw = visual_plan.motion_context(self.worker, numbers)
        self.assertLessEqual(len(raw), 12000 if numbers is None else 6400)
        result = json.loads(raw)
        selected = {n: dict(people) for n, people in result['poses']}
        for n, kind, key, *fields in result['observations']:
            self.assertIn(key, selected[n])
            if kind == '腕部接近':
                self.assertIn(fields[3], selected[n])
        return result

    def test_segment_and_endpoints_are_distinct_and_keep_anatomical_sides(self):
        for y, part in [(50, 'shoulder'), (90, 'upper_arm'), (150, 'forearm'), (190, 'wrist')]:
            with self.subTest(part=part):
                rows = [reach(n, y) for n in (1, 2, 3)]
                before = deepcopy(rows)
                targets = observations.reach_targets(iter(rows), SIZE)
                for n in (1, 2, 3):
                    self.assertEqual(targets[n][8, 'L'], (4, 'R', part))
                self.assertEqual(rows, before)
                self.assertIn([2, '腕部接近', 8, 1, 3, 'L', 4, 'R', part, 15 if 60 <= y <= 180 else 18],
                              self.context(rows)['observations'])

    def test_two_outstretched_hands_keep_independent_targets(self):
        rows = [reach(n) for n in range(1, 4)]
        for row in rows:
            row['people'][0]['joints']['right_wrist'] = point(80, 120)
            row['people'].append(actor(5, left_shoulder=point(76, 122)))
        expected = {(8, 'L'): (4, 'R', 'forearm'), (8, 'R'): (5, 'L', 'shoulder')}
        self.assertEqual(observations.reach_targets(rows, SIZE)[2], expected)
        cues = self.context(rows)['observations']
        self.assertEqual([cue[5:9] for cue in cues if cue[1] == '腕部接近'],
                         [['L', 4, 'R', 'forearm'], ['R', 5, 'L', 'shoulder']])

    def test_no_borrowing_across_gaps_cuts_weak_joint_or_ambiguous_id(self):
        for reason in ('shot', 'gap', 'excluded', 'ambiguous', 'duplicate', 'interpolated', 'flow', 'weak', 'legacy',
                       'side_tie', 'other_person', 'coincident_wrists', 'resting'):
            with self.subTest(reason=reason):
                rows = [reach(n) for n in (1, 2)]
                row = rows[-1]
                a, b = row['people']
                if reason == 'shot':
                    row['shot'] += 1
                elif reason == 'gap':
                    row['frame'] += 1
                elif reason == 'excluded':
                    row['excluded'] = 1
                elif reason == 'ambiguous':
                    b['ambiguous'] = True
                elif reason == 'duplicate':
                    row['people'].append(deepcopy(a))
                elif reason == 'interpolated':
                    b['box_source'] = 'interpolated'
                elif reason == 'flow':
                    b['joints']['right_elbow']['source'] = 'flow'
                elif reason == 'weak':
                    a['joints']['left_wrist']['confidence'] = .599
                elif reason == 'legacy':
                    del a['joints']['left_wrist']['source']
                    data = self.context(rows)
                    self.assertIn('left_wrist', dict(dict(data['poses'])[2])[8])
                    self.assertFalse(any(c[1] == '腕部接近' for c in data['observations']))
                elif reason == 'side_tie':
                    b['joints'].update(left_elbow=point(361, 120), left_wrist=point(361, 180))
                elif reason == 'other_person':
                    row['people'].append(actor(9, left_shoulder=point(361, 150)))
                elif reason == 'coincident_wrists':
                    a['joints']['right_wrist'] = point(344, 149)
                elif reason == 'resting':
                    a['joints']['left_hip'] = point(345, 150)
                self.assertEqual(observations.reach_targets(rows, SIZE), {})
        self.assertFalse(any(c[1] == '腕部接近' for c in self.context([reach(1), reach(2)], cuts=[2])['observations']))
        self.assertFalse(any(c[1] == '腕部接近' for c in self.context([reach(n) for n in (1, 2, 3)], [1, 3])['observations']))

    def test_only_distinctly_better_chain_can_disambiguate_duplicate_arms_at_crop(self):
        rows = [reach(n) for n in range(1, 4)]
        for row in rows:
            a, b = row['people']
            for p in [*a['joints'].values(), *b['joints'].values()]:
                p['x'] += 264
            b['joints'].update(left_shoulder=point(623, 61, .72), left_elbow=point(623, 121, .72),
                               left_wrist=point(623, 181, .72))
        self.assertEqual(observations.reach_targets(rows, SIZE)[2][8, 'L'], (4, 'R', 'forearm'))
        for row in rows:
            for p in row['people'][1]['joints'].values():
                p['confidence'] = .90
        self.assertEqual(observations.reach_targets(rows, SIZE), {})

    def test_widths_keep_sign_and_reject_profile_twist_and_single_reversal(self):
        rows = [reach(n) for n in range(1, 13)]
        for n, item in enumerate(rows, 1):
            p = item['people'][0]['joints']
            if n in (4, 5, 6):
                p['left_shoulder']['x'] = 192
            if n >= 7:
                p['right_shoulder']['x'] = 310
            if n >= 10:
                p['right_hip']['x'] = 280
            if n == 2:
                p['left_shoulder']['x'] += 20
        cues = [item for item in self.context(rows)['observations'] if item[1] == '肩髋横距']
        self.assertEqual([item[2:] for item in cues], [[8, 1, 3, 60, 40], [8, 10, 12, -60, -40]])
        rows[1]['people'][0]['joints']['left_shoulder']['x'] = 170
        self.assertFalse(any(c[1] == '肩髋横距' for c in self.context(rows[:3])['observations']))

    def test_ground_candidates_require_consistent_chain_and_keep_weak_coordinates_private(self):
        rows = []
        for n in range(1, 15):
            p = actor(5, nose=point(315, 270), left_shoulder=point(290, 266),
                      left_hip=point(265, 175), left_ankle=point(275, 42))
            p['foot_state'] = {'left_ankle': 'support_candidate'}
            if n <= 2:
                p['joints'].update(left_hip=point(160, 278), left_ankle=point(144, 168))
            if n == 3:
                p['ambiguous'] = True
            if 7 <= n <= 11:
                p['joints'].update(left_elbow=point(282, 283), left_wrist=point(278, 334, .48 if n < 10 else .9))
            if n >= 12:
                p['joints'].update(nose=point(240, 50), left_shoulder=point(255, 90), left_ankle=point(265, 318))
            rows.append(dict(frame=n, people=[p]))
        data = self.context(rows)
        self.assertEqual([cue[3:] for cue in data['observations'] if cue[1] == '支撑核对'], [
            [1, 2, '横身，查头肩背'], [4, 6, '倒置，双腕缺测'], [7, 9, '倒置，L腕低（弱）'],
            [10, 11, '倒置，L腕低'], [12, 14, 'L脚候选']])
        for n, people in data['poses']:
            if n < 10:
                self.assertNotIn('left_wrist', dict(people)[5])
        self.assertNotIn(3, dict(data['poses']))
        self.assertEqual(observations.reach_targets(rows, SIZE), {})

    def test_first_request_explains_optional_ground_and_validates_confirmed_reaches(self):
        self.context([reach(n) for n in range(1, 5)])
        with patch.object(visual_plan, 'sheets', return_value=[]), patch.object(visual_plan, 'checked_call') as call:
            visual_plan.first_pass(self.worker, dict(shots=[]), 'codex', '')
        call.assert_called_once()
        _, _, prompt, _, validate = call.call_args.args
        self.assertIn('ground_z', prompt)
        self.assertIn('仅原片确认手贴对方时写 reaches', prompt)
        self.assertIn('不猜支撑侧', prompt)
        self.assertIn('腕部接近', prompt)
        shot = dict(start=1, end=4, description='演员', camera=[dict(f=1)], tracks={k: [dict(f=1)] for k in 'AB'})
        reply = dict(action='write', notes='核对演员', plan=dict(objects={k: dict(kind='actor') for k in 'AB'}, shots=[shot]))
        validate(reply)
        self.assertNotIn('reaches', shot)
        shot['reaches'] = [dict(actor='A', side='L', target='B', target_side='R', part='forearm', start=2, end=4)]
        validate(reply)
        shot['reaches'][0]['end'] = 5
        with self.assertRaises(EngineeringValidationError):
            validate(reply)

    def test_segment_cannot_assign_a_prop_to_a_hand_in_contact(self):
        objects = dict(A=dict(kind='actor'), B=dict(kind='actor'), card=dict(kind='box', size=[.1, .05, .01]))
        reach_entry = dict(actor='A', side='L', target='B', target_side='R', part='forearm', start=5, end=9)
        handoff = dict(actor='A', side='L', object='card', start=1, end=3)
        shot = dict(start=1, end=18, reaches=[reach_entry], handoffs=[handoff], tracks={k: [dict(f=1)] for k in objects})
        before = deepcopy(shot)
        with self.assertRaises(EngineeringValidationError):
            visual_plan.segment_handoffs(shot, objects, 4, 7, [dict(handoff, start=4, end=5)])
        other = dict(handoff, side='R', start=4, end=5)
        self.assertEqual(visual_plan.segment_handoffs(shot, objects, 4, 7, [other]), [handoff, other])
        self.assertEqual(shot, before)

    def test_segments_include_only_overlapping_contacts_and_do_not_change_layout(self):
        self.context([reach(n) for n in range(1, 121)])
        self.worker.request = dict(model_slots=1)
        self.worker.progress = Mock()
        objects = {k: dict(kind='actor') for k in 'AB'}
        shot = dict(start=1, end=120, description='两人接触', camera=[dict(f=1)],
                    tracks={k: [dict(f=1)] for k in objects}, support={'A': dict(ground_z=0), 'B': dict(ground_z=None)},
                    reaches=[dict(actor='A', side='L', target='B', target_side='R', part='forearm', start=5, end=9)])
        before = deepcopy(shot)
        with (patch.object(visual_plan, 'sheets', return_value=[]),
              patch.object(visual_plan, 'checked_call', return_value=dict(action='pass', notes='已核对')) as call):
            visual_plan.refine(self.worker, 'codex', dict(objects=objects, shots=[shot]), '')
        first, second = [c.args[2] for c in call.call_args_list]
        self.assertIn('本段布局只读', first)
        self.assertIn('"target":"B"', first)
        self.assertNotIn('"target":"B"', second)
        self.assertIn('地面高度（米）{"A":0}', second)
        self.assertEqual(shot, before)
