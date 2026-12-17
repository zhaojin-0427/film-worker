import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from film_worker import media, visual_plan


class FirstPassObservationsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.worker = SimpleNamespace(root=root, stage=root, count=200, final_size=(320, 180),
                                      request={'model_slots': 1}, progress=Mock(),
                                      timeline=dict(fps='30', display_size=[320, 180]))
        motion = root / 'motion'
        motion.mkdir()
        media.write_json(motion / 'report.json', dict(cuts=[1, 121], review_frames=list(range(1, 90))))
        with (motion / 'tracks.jsonl').open('w', encoding='utf-8') as stream:
            for n in range(1, 201):
                y = 18 if n in (58, 90) else 120
                joints = dict(right_shoulder=dict(x=100, y=70, confidence=.95),
                              right_wrist=dict(x=100, y=y, confidence=.95))
                stream.write(json.dumps(dict(frame=n, people=[dict(id=1, joints=joints)],
                                             camera_shift=[3, 1] if 51 <= n <= 55 else None)) + '\n')

    def test_layout_uses_observed_images_and_shot_boundaries_with_one_call(self):
        old = dict(shots=[dict(start=1, end=120), dict(start=121, end=200)])
        with (patch.object(visual_plan, 'sheets', return_value=['overview.jpg']) as sheets,
              patch.object(visual_plan, 'checked_call') as calls):
            visual_plan.first_pass(self.worker, old, 'codex', '')
        calls.assert_called_once()
        sheets.assert_called_once()
        self.assertFalse(sheets.call_args.kwargs['paired'])
        numbers = sheets.call_args.kwargs['numbers']
        self.assertEqual(numbers, sorted(set(numbers)))
        self.assertLessEqual(len(numbers), 4 + len(range(1, 201, 200 // 32)))
        self.assertTrue({1, 50, 55, 58, 90, 120, 121, 200} <= set(numbers))
        prompt = calls.call_args.args[2]
        context = json.loads(prompt.split(visual_plan.SOURCE_MEASUREMENTS)[1])
        self.assertTrue(set(context['review_frames']) <= set(numbers))
        self.assertTrue(set(context['cuts']) <= set(numbers))
        self.assertTrue(set(dict(context['poses'])) <= set(numbers))
        self.assertEqual(context['border_shift'], [[50, 55, 15, 5]])
        self.assertIn([58, '腕高于肩', 1, 'R'], context['observations'])
        self.assertIn(visual_plan.SOURCE_ACTIONS, prompt)
        self.assertRegex(visual_plan.SOURCE_ACTIONS, r'分散[^。]*静景[^。]*近景承重关节[^。]*联合校准')
        self.assertRegex(prompt, r'鞋底朝向[^。]*透视缩短[^。]*相对镜头的远近')
        self.assertRegex(prompt, r'遮挡后重新出现[^。]*肩髋朝向[^。]*续接角色')
        self.assertRegex(prompt, r'承重点[^。]*骨盆和胸腔[^。]*双臂双腿')

    def test_hand_to_head_support_keeps_projection_and_holds_in_one_short_request(self):
        self.worker.count = 8
        self.worker.timeline['source_sha256'] = 'clip'
        scene = self.worker.root / 'scene'
        scene.mkdir()
        media.write_json(scene / 'draft-context.json', dict(cadence=dict(source_sha256='clip', runs=[[2, 4], [6, 8]])))
        with (patch.object(visual_plan, 'sheets', return_value=[]), patch.object(visual_plan, 'checked_call') as calls):
            visual_plan.first_pass(self.worker, dict(shots=[dict(start=1, end=8)]), 'codex', '')
        calls.assert_called_once()
        prompt = calls.call_args.args[2]
        self.assertIn(visual_plan.SOURCE_ACTIONS, prompt)
        self.assertRegex(prompt, r'anchor=0(?![.\d])')
        for cue in ('Rz·Ry·Rx', '脚底根→腰→颈→头顶', 'rot·torso·head', '掌在头哪侧', '自身L/R',
                    '画面投影', '头顶触地与松手', '各自承重期保持同一世界支点', '投影随机位变化',
                    '共同承重时同时稳住两点', '松手即解除掌面约束', '肘腕高差', '原片重复画格',
                    '全场人物', '配角独立微动', '髋→膝→踝和鞋端轮廓', '从两端沿同侧骨链续接', '保留弧顶'):
            self.assertIn(cue, visual_plan.SOURCE_ACTIONS)
        self.assertRegex(visual_plan.SOURCE_ACTIONS, r'腕点[^。]*遮挡[^。]*存疑不贴地')
        self.assertIn('勿把腕点压到地面', prompt)
        context = json.loads(prompt.split(visual_plan.SOURCE_MEASUREMENTS)[1])
        self.assertEqual(context['holds'], [[2, 4], [6, 8]])

    def test_source_segments_measure_the_same_neighbours_the_model_sees(self):
        shots = [dict(start=a, end=b, description='抬腕', camera=[dict(f=a)], tracks={'A': [dict(f=a)]})
                 for a, b in [(1, 120), (121, 200)]]
        plan = dict(objects=dict(A=dict(kind='actor')), shots=shots)
        before = deepcopy(plan)
        with (patch.object(visual_plan, 'sheets', return_value=[]) as sheets,
              patch.object(visual_plan, 'motion_context', wraps=visual_plan.motion_context) as observations,
              patch.object(visual_plan, 'checked_call', return_value=dict(action='pass', notes='已核对')) as calls):
            visual_plan.refine(self.worker, 'codex', plan, '')
        self.assertEqual(calls.call_count, 3)
        self.assertEqual([c.args[1] for c in observations.call_args_list],
                         [c.kwargs['numbers'] for c in sheets.call_args_list])
        for call in calls.call_args_list:
            self.assertIn(visual_plan.SOURCE_ACTIONS, call.args[2])
        self.assertIn('范围 F61 至 F120', calls.call_args_list[1].args[2])
        self.assertEqual(plan, before)

    def test_dense_cuts_keep_budget_and_every_observation_has_a_picture(self):
        old = dict(shots=[dict(start=n, end=min(n + 5, 200)) for n in range(1, 201, 6)])
        with (patch.object(visual_plan, 'sheets', return_value=[]) as sheets,
              patch.object(visual_plan, 'checked_call') as calls):
            visual_plan.first_pass(self.worker, old, 'codex', '')
        shown = set(sheets.call_args.kwargs['numbers'])
        self.assertEqual(shown, {s[k] for s in old['shots'] for k in ('start', 'end')})
        context = json.loads(calls.call_args.args[2].split(visual_plan.SOURCE_MEASUREMENTS)[1])
        self.assertTrue(all(row[0] in shown for row in context['poses'] + context['observations']))
        self.assertTrue(all(a in shown and b in shown for a, b, *_ in context['border_shift']))
        self.assertEqual(visual_plan._direct_poses({'excluded': True, 'people': []}, 320, 180), {})

    def test_sparse_sample_preserves_real_position_and_pose_only_predecessor(self):
        track = [dict(f=1, uv=[.3, .6], depth=5, anchor=.92), dict(f=10, uv=[.4, .5]),
                 dict(f=16, pose={'torso': [15, 0, 0]}), dict(f=20, pose={'torso': [25, 0, 0]}),
                 dict(f=41, uv=[.6, .4])]
        original = deepcopy(track)
        samples = visual_plan.sample_track(track, 17, 40)
        self.assertEqual(samples, [dict(track[1], depth=5, anchor=.92), track[2], track[3],
                                   dict(track[4], depth=5, anchor=.92)])
        self.assertEqual(original, track)

    def test_dense_sample_resolves_omitted_keys_and_world_position_resets_calibration(self):
        track = [dict(f=n, uv=[.1, .2]) for n in range(1, 34)]
        track[0].update(depth=6, anchor=.92)
        track[3].update(anchor=.65)
        track[12].update(screen_h=1.3)
        track[23] = dict(f=24, at=[0, 0, 0])
        track[24].update(depth=5)
        original = deepcopy(track)
        samples = visual_plan.sample_track(track, 2, 32)
        self.assertEqual(len(samples), 9)
        self.assertIn(dict(f=7, uv=[.1, .2], depth=6, anchor=.65), samples)
        self.assertIn(dict(f=17, uv=[.1, .2], screen_h=1.3, anchor=0), samples)
        self.assertIn(dict(f=27, uv=[.1, .2], depth=5, anchor=0), samples)
        self.assertEqual(track, original)
        interrupted = [track[0], track[23], dict(f=25, uv=[.1, .2])]
        self.assertEqual(visual_plan.sample_track(interrupted, 25, 25), interrupted[-2:])

    def test_camera_keeps_its_calibration_after_partial_keys(self):
        camera = [dict(f=1, eye=[1, -4, 1], aim=[0, 0, 1], lens=36), dict(f=20, roll=8),
                  dict(f=35, eye=[2, -3, 2]), dict(f=50, lens=45)]
        original = deepcopy(camera)
        samples = visual_plan.sample_track(camera, 30, 40)
        self.assertEqual(samples[-1], dict(f=50, eye=[2, -3, 2], aim=[0, 0, 1], lens=45, roll=8))
        self.assertEqual(camera, original)
