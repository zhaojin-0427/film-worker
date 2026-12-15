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
