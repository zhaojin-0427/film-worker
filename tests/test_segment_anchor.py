import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from film_worker import visual_plan


def edit(**changes):
    return dict(action='patch', notes='调整人物位置', changes=changes)


class SegmentAnchorTest(unittest.TestCase):
    objects = dict(A=dict(kind='actor'), B=dict(kind='actor'), cup=dict(kind='box'))

    def test_refine_keeps_face_at_f499_across_batches_but_stops_at_cut(self):
        shot = dict(start=1, end=560, description='走近', camera=[dict(f=1)],
                    tracks=dict(A=[dict(f=1, uv=[.3, .6], depth=5, anchor=.5)]))
        cut = dict(start=561, end=561, description='切镜', camera=[dict(f=561)], tracks=dict(A=[dict(f=561)]))
        worker = SimpleNamespace(count=561, final_size=(1920, 1080), request={'model_slots': 2}, root=None,
                                 progress=Mock())
        answers = {
            'codex-00337-00448': edit(A=[dict(f=448, uv=[.4, .3], anchor=.92)]),
            'codex-00449-00560': edit(A=[dict(f=499, uv=[.5, .3], screen_h=1.4)]),
            'codex-00561-00561': edit(A=[dict(f=561, uv=[.5, .7], depth=4)]),
        }

        def reply(worker, tag, prompt, images, validate):
            self.assertIn('anchor=0', prompt)
            answer = answers.get(tag, dict(action='pass', notes='保持'))
            validate(answer)
            return answer

        with (patch.object(visual_plan, 'sheets', return_value=[]),
              patch.object(visual_plan, 'motion_context', return_value=''),
              patch.object(visual_plan, 'checked_call', side_effect=reply)):
            visual_plan.refine(worker, 'codex', dict(objects=self.objects, shots=[shot, cut]), '')
        self.assertEqual(shot['tracks']['A'][-1], dict(f=499, uv=[.5, .3], screen_h=1.4, anchor=.92))
        self.assertEqual(cut['tracks']['A'][0], dict(f=561, uv=[.5, .7], depth=4))

    def test_frame_order_same_frame_merges_and_explicit_zero(self):
        track = [dict(f=1, uv=[.2, .3], depth=2, anchor=.92), dict(f=3, uv=[.5, .4]),
                 dict(f=4, uv=[.4, .4], depth=3, anchor=0)]
        answer = edit(A=[dict(f=5, uv=[.4, .7], screen_h=.5), dict(f=3, depth=4),
                         dict(f=2, uv=[.4, .4], anchor=.7), dict(f=4, screen_h=.8),
                         dict(f=3, pose={'head': [0, 0, 1]}), dict(f=6, uv=[.6, .7], depth=5),
                         dict(f=6, anchor=0)])
        shot = dict(tracks=dict(A=track))
        before = deepcopy((shot, answer))
        visual_plan.apply_changes(shot, 1, 6, answer, objects=self.objects, check_only=True)
        self.assertEqual((shot, answer), before)
        visual_plan.apply_changes(shot, 1, 6, answer, objects=self.objects)
        self.assertEqual(answer, before[1])
        self.assertEqual([k['anchor'] for k in track], [.92, .7, .7, 0, 0, 0])
        self.assertEqual(track[2]['pose'], {'head': [0, 0, 1]})
        self.assertNotIn('depth', track[3])

    def test_tracks_are_independent_and_at_ends_calibration(self):
        tracks = {name: [dict(f=1, uv=[.5, .5], screen_h=.5, anchor=anchor)]
                  for name, anchor in [('A', .92), ('B', .45), ('cup', .1)]}
        key = dict(f=2, uv=[.5, .4], depth=4)
        answer = edit(A=[key, dict(f=3, at=[0, 0, 0]), dict(key, f=4)], B=[key], cup=[key])
        visual_plan.apply_changes(dict(tracks=tracks), 1, 4, answer, objects=self.objects)
        self.assertEqual(tracks['A'][1]['anchor'], .92)
        self.assertEqual(tracks['B'][1]['anchor'], .45)
        self.assertNotIn('anchor', tracks['cup'][1])
        self.assertNotIn('anchor', tracks['A'][-1])

    def test_editing_an_existing_uv_or_its_scale_keeps_the_previous_anchor(self):
        for change in (dict(uv=[.3, .3]), dict(screen_h=.8), dict(depth=2)):
            with self.subTest(change=change):
                track = [dict(f=1, uv=[.3, .2], screen_h=.9, anchor=.92),
                         dict(f=2, uv=[.4, .3], screen_h=1.1)]
                answer = edit(A=[dict(f=2, **change)])
                visual_plan.apply_changes(dict(tracks=dict(A=track)), 2, 2, answer, objects=self.objects)
                self.assertEqual(track[1]['anchor'], .92)
                self.assertEqual({k: track[1][k] for k in change}, change)
                self.assertNotEqual('depth' in track[1], 'screen_h' in track[1])

    def test_layout_reset_still_applies_when_only_pose_changes(self):
        reset = dict(f=4, uv=[.3, .6], depth=3)
        track = [dict(f=1, uv=[.5, .2], screen_h=.8, anchor=.92), reset,
                 dict(f=7, uv=[.3, .6], screen_h=.7)]
        pose = {'head': [2, 0, 0]}
        answer = edit(A=[dict(f=2, uv=[.4, .2]), dict(f=3, uv=[.4, .2], depth=2),
                         dict(reset, pose=pose), dict(f=5, uv=[.3, .7], screen_h=.6)])
        visual_plan.apply_changes(dict(tracks=dict(A=track)), 2, 5, answer, objects=self.objects)
        self.assertNotIn('anchor', track[1])
        self.assertEqual(track[2]['anchor'], .92)
        self.assertEqual(track[3], dict(reset, pose=pose))
        self.assertTrue(all('anchor' not in key for key in track[3:]))
