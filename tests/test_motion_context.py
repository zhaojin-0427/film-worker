import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from film_worker import media, visual_plan
from film_worker.motion_pose import JOINTS


def joint(x, **fields):
    return {'x': x, 'y': 90, 'confidence': .9, 'source': 'pose', **fields}


def actor(key, x, **fields):
    return dict(id=key, joints={'left_wrist': joint(x)}, **fields)


class MotionContextTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.motion = root / 'motion'
        self.motion.mkdir()
        self.worker = SimpleNamespace(root=root, stage=root, count=100,
                                      timeline=dict(display_size=[320, 180], source_sha256='clip'))

    def tracks(self, rows, **report):
        self.worker.count = len(rows)
        media.write_json(self.motion / 'report.json', report)
        with (self.motion / 'tracks.jsonl').open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')

    def test_only_direct_confident_unambiguous_observations_include_legacy_points(self):
        joints = dict(nose=dict(x=42, y=32, confidence=.78), left_wrist=joint(98.4, confidence=.60),
                      left_hip=joint(45, confidence=.599), left_ankle=joint(2, source='flow'),
                      right_ankle=joint(8, source='ik'), right_hip=joint(None), left_elbow=joint(321))
        people = [actor(1, 20, ambiguous=True), actor(2, 35, detection_confidence=.3),
                  actor(3, 50, box_source='interpolated'), actor(4, 70), actor(4, 89), dict(id=5, joints=joints)]
        self.tracks([dict(frame=1, people=people)], cuts=[1], review_frames=[1])
        context = json.loads(visual_plan.motion_context(self.worker))
        self.assertEqual(context['poses'], [[1, [[5, dict(nose=[42, 32, .78], left_wrist=[98, 90, .6])]]]])

    def test_dense_crowd_keeps_two_interacting_tracks_past_first_four_and_bounds_json(self):
        rows = []
        for n in range(1, 113):
            people = [dict(id=key, joints={name: joint(15 * key) for name in JOINTS}) for key in range(1, 13)]
            people[5]['joints']['left_wrist'] = joint(270 - abs(n - 47))
            people[6]['joints']['right_wrist'] = joint(271 + abs(n - 47) // 2)
            rows.append(dict(frame=n, people=people, shot=1))
        self.tracks(rows, cuts=[1], review_frames=list(range(1, 97)))
        for numbers, budget in ((None, 12000), (range(1, 113), 6400)):
            raw = visual_plan.motion_context(self.worker, numbers)
            self.assertLessEqual(len(raw), budget)
            poses = dict(json.loads(raw)['poses'])
            self.assertEqual([min(poses), max(poses)], [1, 112])
            self.assertIn(47, poses)
            self.assertTrue({6, 7} <= dict(poses[47]).keys())

    def test_turn_scoring_never_spans_a_cut_or_an_omitted_range(self):
        rows = [dict(frame=n, people=[actor(2, 10 if n <= 3 else 270), actor(1, 90)]) for n in range(1, 9)]
        for cuts, visible in (([1, 4], [1, 2, 3, 4, 5, 6]), ([1], [2, 3, 5, 6])):
            self.tracks(rows, cuts=cuts, review_frames=[2, 3, 4, 5])
            context = json.loads(visual_plan.motion_context(self.worker, visible))
            poses = dict(context['poses'])
            self.assertEqual(list(poses), visible)
            self.assertEqual(context['cuts'], sorted(set(visible) & set(cuts)))
            self.assertEqual(context['review_frames'], sorted(set(visible) & {2, 3, 4, 5}))
            self.assertEqual(poses[3][0][0], 1)
        self.assertEqual(json.loads(visual_plan.motion_context(self.worker, []))['poses'], [])

    def test_isolated_joint_reversal_keeps_priority_over_static_frames(self):
        self.tracks([dict(frame=n, people=[actor(1, 200 - abs(n - 28) * 2)]) for n in range(1, 101)])
        poses = dict(json.loads(visual_plan.motion_context(self.worker, range(1, 101)))['poses'])
        self.assertTrue({1, 28, 100} <= poses.keys())

    def test_two_visible_wrists_at_entrance_and_exit_with_another_person_already_present(self):
        rows = []
        for n in range(1, 110):
            people = [actor(1, 280)]
            if 8 <= n <= 91:
                guest = actor(2, 10)
                if n in (8, 91):
                    guest['joints']['right_wrist'] = joint(20)
                people.append(guest)
            rows.append(dict(frame=n, people=people, shot=1))
        self.tracks(rows)
        for visible in (None, range(1, 110)):
            poses = dict(json.loads(visual_plan.motion_context(self.worker, visible))['poses'])
            for n in (8, 91):
                self.assertEqual(poses[n][0][0], 2)
                self.assertIn('right_wrist', poses[n][0][1])

    def test_shoulders_and_wrists_keep_actor_side_and_only_confident_direct_measurements(self):
        rows = []
        for n in range(1, 101):
            y = min(125, 25 + 3 * abs(n - 44))
            joints = dict(left_shoulder=joint(185), left_wrist=joint(215, y=y),
                          right_shoulder=joint(130), right_wrist=joint(110, y=y))
            weak = dict(id=7, joints=dict(left_shoulder=joint(33), left_wrist=joint(42, y=5, source='flow'),
                                          right_shoulder=joint(22), right_wrist=joint(9, y=6, confidence=.59)))
            rows.append(dict(frame=n, people=[weak, dict(id=9, joints=joints)]))
        self.tracks(rows)
        for visible in (None, range(1, 101)):
            context = json.loads(visual_plan.motion_context(self.worker, visible))
            self.assertEqual(context['observations'], [[44, '腕高于肩', 9, 'LR']])
            self.assertEqual(dict(context['poses'])[44][0][0], 9)

    def test_nearby_hands_keep_local_minimum_and_surrounding_sides_without_asserting_ownership(self):
        rows = []
        for n in range(1, 101):
            distance = min(40, abs(45 - n) * 5 + 1)
            a = dict(id=2, joints=dict(left_wrist=joint(100), right_wrist=joint(100 - min(40, abs(20 - n) * 5 + 1))))
            b = dict(id=3, joints=dict(left_wrist=joint(290), right_wrist=joint(100 + distance)))
            rows.append(dict(frame=n, people=[a, b]))
        self.tracks(rows)
        context = json.loads(visual_plan.motion_context(self.worker, range(1, 101)))
        self.assertEqual(context['observations'], [[20, '腕近', 2, 'L', 2, 'R'], [45, '腕近', 2, 'L', 3, 'R']])
        poses = dict(context['poses'])
        for n in (42, 45, 48):
            self.assertEqual({key for key, _ in poses[n]}, {2, 3})
            for _, points in poses[n]:
                self.assertEqual(set(points), {'left_wrist', 'right_wrist'})

    def test_inversion_and_possible_landing_stop_at_ambiguity_cut_or_omission(self):
        rows = []
        for n in range(1, 81):
            inverted = 30 <= n <= 34
            joints = dict(left_shoulder=joint(140, y=130 if inverted else 40),
                          left_hip=joint(100, y=45 if inverted else 100),
                          left_ankle=joint(80, y=15 if inverted else 165))
            rows.append(dict(frame=n, people=[dict(id=4, joints=joints)]))
        self.tracks(rows)
        context = json.loads(visual_plan.motion_context(self.worker, range(1, 81)))
        self.assertEqual(context['observations'], [[29, '核对支撑', 4], [30, '髋高于肩', 4], [35, '核对落地', 4]])
        for cuts, visible, ambiguous in (([35], None, False), ([], [*range(1, 35), 36, 37], False), ([], None, True)):
            rows[34]['people'][0]['ambiguous'] = ambiguous
            self.tracks(rows, cuts=cuts)
            context = json.loads(visual_plan.motion_context(self.worker, visible))
            self.assertNotIn('核对落地', [cue[1] for cue in context['observations']])

    def test_border_motion_and_clipping_use_visible_measured_frames_only(self):
        rows = [dict(frame=n, people=[actor(5, 20, box=[0, 20, 145, 180]),
                                      actor(6, 250, box=[148, 0, 320, 120], ambiguous=True)],
                     camera_shift=[7, -2] if n != 5 else None, shot=1 if n < 7 else 2) for n in range(1, 9)]
        self.tracks(rows, cuts=[1, 4])
        context = json.loads(visual_plan.motion_context(self.worker, [1, 2, 4, 5, 6, 7, 8]))
        self.assertEqual(context['border_shift'], [[1, 2, 7, -2], [5, 6, 7, -2], [7, 8, 7, -2]])
        self.assertEqual(context['observations'], [[1, '框贴边', 5, '左下']])

    def test_absent_report_and_only_dense_alignment_risks(self):
        self.assertEqual(json.loads(visual_plan.motion_context(self.worker, [1, 2]))['poses'], [])
        media.write_json(self.motion / 'alignment.json', dict(source_sha256='clip', risk_frames=list(range(1, 91))))
        priority, required = visual_plan.risk_frames(self.worker)
        focus = visual_plan.focus_frames(priority, range(1, 101))
        self.assertEqual(len(focus), 3)
        self.assertGreaterEqual(min(b - a for a, b in zip(focus, focus[1:])), 10)
        self.assertFalse(required)

    def test_detail_selection_balances_each_segment_and_reserves_unresolved_neighbours(self):
        media.write_json(self.worker.stage / 'contacts.json',
                         dict(peak_frames=[4, 5, 6, 48, 49], focus_frames=[2, 47],
                              unresolved=[dict(start=2, end=8)]))
        media.write_json(self.motion / 'alignment.json', dict(source_sha256='clip', risk_frames=[5, 15, 29, 60],
                         samples=[dict(frame=n, median_px=px) for n, px in
                                  [(3, 99), (15, 50), (12, 20), (55, 8), (65, 18)]]))
        priority, required = visual_plan.risk_frames(self.worker)
        self.assertEqual(required, set(range(2, 9)))
        self.assertEqual(visual_plan.neighbours(required, self.worker.count), set(range(1, 11)))
        self.assertEqual(visual_plan.focus_frames(priority, range(1, 41)), [4, 15, 29])
        self.assertEqual(visual_plan.focus_frames(priority, range(41, 75)), [48, 65, 60])
        self.assertEqual(visual_plan.focus_frames(priority, [2, 4, 5, 6, 55]), [4])

    def test_offscreen_only_is_not_a_detail_but_unknown_and_independent_risks_are(self):
        media.write_json(self.worker.stage / 'contacts.json', dict(peak_frames=[4, 17], focus_frames=[4, 8],
                         unresolved=[dict(start=3, end=9), dict(start=15, end=18)],
                         visibility=dict(offscreen_frames=[4, 8, 17], unknown_frames=[9], risk_frames=[9, 16])))
        media.write_json(self.motion / 'alignment.json', dict(source_sha256='clip', risk_frames=[4]))
        priority, required = visual_plan.risk_frames(self.worker)
        self.assertEqual(required, {9, 16})
        self.assertEqual(priority[0], [9, 16])
        self.assertEqual(visual_plan.focus_frames(priority, [4, 8, 17]), [4])

    def test_tracking_without_alignment_and_mismatched_source(self):
        media.write_json(self.motion / 'report.json', dict(issues=[dict(kind='identity', focus=33)]))
        priority, required = visual_plan.risk_frames(self.worker)
        self.assertEqual(visual_plan.focus_frames(priority, [33, 34]), [33])
        self.assertFalse(required)
        media.write_json(self.motion / 'alignment.json', dict(source_sha256='old'))
        with self.assertRaises(ValueError):
            visual_plan.risk_frames(self.worker)
