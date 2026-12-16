import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from film_worker import media, model, settings, visual_plan
from film_worker.engineering_checks import EngineeringValidationError


class VisualPlanTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.stage = self.root / "白模 工程"
        self.stage.mkdir()
        self.worker = SimpleNamespace(root=self.root, stage=self.stage, frames=self.stage, count=3,
                                      tools={"codex": "codex.exe"}, final_size=(1920, 1080),
                                      profile={"codex_model": "aj-sub/gpt-6.3-astra", "reasoning_effort": "xhigh"},
                                      request={"resources": str(self.root / "slots"), "model_slots": 1},
                                      env={}, progress=Mock(), accept_evidence=Mock(),
                                      timeline={"fps": "30", "display_size": [320, 180]})

    def test_direct_invocation_uses_read_only_and_requires_evidence(self):
        def call(command, **options):
            self.assertIn("read-only", command)
            self.assertEqual(command[-4:], ["-i", "中文 帧.jpg", "--", "-"])
            self.assertEqual(options["input"].decode(), "制作请求")
            self.assertNotIn("FILM_WORKER_TOKEN", options["env"])
            options["stdout"].write(f"model: aj-sub/gpt-6.3-astra\nreasoning effort: {effort}\n".encode())
            media.write_json(Path(command[command.index("-o") + 1]), {"action": "write"})
            return SimpleNamespace(returncode=0)

        with patch.object(visual_plan.subprocess, "run", side_effect=call):
            for effort in ("high", "xhigh"):
                args = (self.worker, "codex", "制作请求", [Path("中文 帧.jpg")])
                if effort == "high":
                    with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                        visual_plan.invoke(*args)
                else:
                    self.assertEqual(visual_plan.invoke(*args)["action"], "write")
        self.worker.accept_evidence.assert_called_once()

    def test_visual_evidence_and_plan_gate(self):
        for index in range(1, 4):
            Image.new("RGB", (320, 180), (index * 15, 40, 60)).save(media.frame_path(self.stage, index))
        plan = self.stage / "shot-plan.json"
        media.write_json(plan, {"shots": [], "objects": {}})
        (self.root / "motion").mkdir()
        media.write_json(self.root / "motion/report.json", {"cuts": [1], "review_frames": [2]})
        joint = {"x": 75, "y": 130, "confidence": .93}
        row = {"frame": 1, "people": [{"id": 1, "joints": {"left_knee": joint}}]}
        (self.root / "motion/tracks.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        with patch.object(visual_plan, "invoke", return_value={"action": "pass", "notes": "未制作"}) as invoke:
            with self.assertRaises(EngineeringValidationError):
                visual_plan.author(self.worker, "codex", "")
            self.assertIn('"left_knee":[75,130,0.93]', invoke.call_args.args[2])
            self.assertTrue(invoke.call_args.args[3][0].is_file())
            self.assertEqual(media.read_json(plan)["shots"], [])
            shot = dict(start=1, end=3, description="舞者", camera=[dict(f=1)], tracks={"舞者": [dict(f=1)]})
            reply = {"action": "write", "notes": "核对动作", "plan": {"objects": {"舞者": {}}, "shots": [shot]}}
            invoke.return_value = reply
            visual_plan.author(self.worker, "codex", "")
            self.assertEqual(media.read_json(plan), reply["plan"])
            self.assertIn("白模制作员", (self.stage / "制作记录.md").read_text(encoding="utf-8"))

    def test_frame_ranges_cover_exactly_one_shot_and_never_cross_a_cut(self):
        shots = [dict(start=a, end=b, description="演员", camera=[dict(f=a)], tracks={"A": [dict(f=a)]})
                 for a, b in [(1, 97), (98, 482)]]
        segments = list(visual_plan.segments(shots, 482))
        self.assertEqual(len(segments), 5)
        self.assertEqual([i for _, a, b in segments for i in range(a, b + 1)], list(range(1, 483)))
        self.assertTrue(all(s["start"] <= a <= b <= s["end"] and b - a < 112 for s, a, b in segments))
        shots[1]["start"] = 99
        with self.assertRaises(EngineeringValidationError):
            list(visual_plan.segments(shots, 482))

    def test_short_clip_uses_one_source_request_with_every_frame(self):
        self.worker.request['local_batch'] = True
        self.worker.count = visual_plan.SEGMENT_LIMIT
        plan = self.stage / 'shot-plan.json'
        media.write_json(plan, {'shots': [], 'objects': {}})
        shot = dict(start=1, end=self.worker.count, description='交接', camera=[dict(f=1)], tracks={'A': [dict(f=1)]})
        answer = dict(action='write', notes='核对全片', plan=dict(objects={'A': dict(kind='actor')}, shots=[shot]))
        with (patch.object(visual_plan, 'sheets', return_value=[]) as sheets,
              patch.object(visual_plan, 'invoke', return_value=answer) as calls):
            visual_plan.author(self.worker, 'codex', '')
        self.assertEqual(calls.call_count, 1)
        self.assertIn('同时完成布局与动作', calls.call_args.args[2])
        self.assertEqual(list(sheets.call_args.kwargs['numbers']), list(range(1, self.worker.count + 1)))
        self.assertEqual(media.read_json(plan), answer['plan'])

    def test_handoff_changes_are_bounded_and_cannot_clear_a_serious_issue(self):
        objects = dict(A=dict(kind='actor'), B=dict(kind='actor'), card=dict(kind='box', size=[.10, .06, .01]))
        a = dict(actor='A', side='L', object='card', start=1, end=12)
        b = dict(actor='B', side='R', object='card', start=5, end=7)
        shot = dict(start=1, end=12, description='递交', camera=[dict(f=1)], handoffs=[a],
                    tracks={k: [dict(f=1)] for k in objects})
        expected = [dict(a, end=4), b, dict(a, start=8)]
        self.assertEqual(visual_plan.segment_handoffs(shot, objects, 5, 7, [b]), expected)
        self.assertEqual(visual_plan.segment_handoffs(shot, objects, 5, 7, []), expected[::2])
        for bad in ([a], [dict(b, end=8)], [b, b], 'none'):
            with self.subTest(bad=bad), self.assertRaises(EngineeringValidationError):
                visual_plan.segment_handoffs(shot, objects, 5, 7, bad)
        self.worker.count = 12
        answer = dict(action='patch', notes='改变持物手', handoffs=[b])
        plan = dict(objects=objects, shots=[shot])
        with (patch.object(visual_plan, 'sheets', return_value=[]),
              patch.object(visual_plan, 'invoke', return_value=dict(answer, severity='severe')) as invoke):
            with self.assertRaisesRegex(EngineeringValidationError, '严重偏差'):
                visual_plan.refine(self.worker, 'codex', plan, '')
            self.assertEqual(shot['handoffs'], [a])
            invoke.return_value = answer
            visual_plan.refine(self.worker, 'codex', plan, '')
            self.assertEqual(shot['handoffs'], [b])

    def test_group_parts_keep_names_order_and_shot_tracks_when_resuming(self):
        parts = {'floor': dict(kind='box', size=[6, 3, .1]), 'walls': dict(kind='group', parts={
                 'wall': dict(kind='box', size=[3, .1, 2])})}
        plan = dict(objects={'hall': dict(kind='group', parts=parts),
                             'scarf': dict(kind='group', parts={'tip': dict(kind='sphere')})},
                    shots=[dict(tracks={'hall': [dict(f=1, at=[1, 0, 0])]})])
        path = self.stage / 'shot-plan.json'
        media.write_json(path, plan)
        with patch.object(visual_plan, 'invoke', side_effect=AssertionError('do not re-author')):
            visual_plan.author(self.worker, 'codex', '')
            normalized = media.read_json(path)
            self.assertEqual(normalized['shots'], plan['shots'])
            hall = normalized['objects']['hall']['parts']
            self.assertEqual([part['name'] for part in hall], ['floor', 'walls'])
            self.assertEqual(hall[1]['parts'][0]['name'], 'wall')
            self.assertEqual(normalized['objects']['scarf']['parts'], [dict(name='tip', kind='sphere')])
            visual_plan.author(self.worker, 'codex', '')
            self.assertEqual(media.read_json(path), normalized)
        for bad in [{'floor': dict(name='wall', kind='box')}, {'floor': 3}, ['floor'], {'': dict(kind='box')}]:
            with self.subTest(parts=bad), self.assertRaises(EngineeringValidationError):
                visual_plan.normalize_parts({'hall': dict(kind='group', parts=bad)})

    def test_motion_edges_share_read_only_neighbours_but_stop_at_cuts(self):
        self.worker.count = 120
        plan = dict(objects={'A': dict(kind='actor')}, shots=[
            dict(start=a, end=b, description='连续动作', tracks={'A': [dict(f=a)]}, camera=[dict(f=a)])
            for a, b in [(1, 114), (115, 120)]])
        with (patch.object(visual_plan, 'sheets', return_value=[]) as sheets,
              patch.object(visual_plan, 'motion_context', return_value=''),
              patch.object(visual_plan, 'invoke', return_value=dict(action='pass', notes='已核对')) as calls):
            visual_plan.refine(self.worker, 'codex', plan, '')
        self.assertEqual([list(c.kwargs['numbers']) for c in sheets.call_args_list],
                         [list(range(1, 60)), list(range(56, 115)), list(range(115, 121))])
        self.assertIn('范围 F58 至 F114', calls.call_args_list[1].args[2])

    def test_segment_patch_retains_pose_and_never_changes_neighbours(self):
        track = [dict(f=1, pose={"head": [2, 1, 0], "shin.L": [1, 2, 3]}), dict(f=4, rot=[0, 0, 55])]
        shot = dict(camera=[dict(f=1)], tracks={"A": track})
        answer = dict(action="patch", notes="抬头", changes={"A": [dict(f=1, pose={"head": [3, 2, 1]}),
                                                               dict(f=3, rot=[0, 0, 49])]})
        with self.assertRaises(EngineeringValidationError):
            visual_plan.apply_changes(shot, 1, 2, answer)
        self.assertEqual(track[0]["pose"]["head"], [2, 1, 0])
        visual_plan.apply_changes(shot, 1, 3, answer)
        self.assertEqual(track[0]["pose"], {"head": [3, 2, 1], "shin.L": [1, 2, 3]})
        self.assertEqual([key["f"] for key in track], [1, 3, 4])
        self.assertEqual(track[-1]["rot"], [0, 0, 55])

    def test_segment_checkpoint_only_reuses_validated_inputs(self):
        frame = self.root / "source.jpg"
        frame.write_bytes(b"1")
        self.worker.env.update(self.worker.profile)
        answer = dict(action="pass", notes="复核")
        args = self.worker, "author", "F1", [frame], visual_plan.check_notes
        with patch.object(visual_plan, "invoke", side_effect=[{}, answer, answer]) as call:
            with self.assertRaises(EngineeringValidationError):
                visual_plan.checked_call(*args)
            self.assertEqual(visual_plan.checked_call(*args), answer)
            self.assertEqual(visual_plan.checked_call(*args), answer)
            self.assertEqual(call.call_count, 2)
            self.worker.accept_evidence.assert_called_once()
            frame.write_bytes(b"2")
            visual_plan.checked_call(*args)
            self.assertEqual(call.call_count, 3)

    def test_truncated_comparison_cannot_be_signed_off(self):
        frames = visual_plan.Frames(self.worker, True)
        frames.decoded = iter(())
        with self.assertRaisesRegex(EngineeringValidationError, "F1"):
            list(frames.read([1]))

    def test_update_migration_and_review_opt_in(self):
        config = self.root / "config.json"
        for source, expected in [(settings.LEGACY_REMOTE, settings.UPDATE_REMOTE), ("custom", "custom")]:
            config.write_text(json.dumps(dict(update_remote=source, dual_role_review=True)), encoding="utf-8-sig")
            loaded = settings.load(config)
            self.assertEqual(loaded["update_remote"], expected)
            self.assertTrue(loaded["dual_role_review"])
        self.assertEqual(model.ROLES["production"], {"白模制作员": "xhigh", "独立审核员": "xhigh"})

    def paired_fixture(self, count=14):
        self.worker.count = count
        self.worker.env.update(self.worker.profile)
        self.worker.timeline.update(source_sha256='a' * 64, time_base='1/24', end=count,
                                    fps='24', pts=list(range(count)), audio_index=None)
        (self.root / 'motion').mkdir()
        media.write_json(self.root / 'motion/report.json', dict(cuts=[1], review_frames=[]))
        (self.root / 'motion/tracks.jsonl').write_text('', encoding='utf-8')
        shot = dict(start=1, end=count, description='舞者', camera=[dict(f=1)], tracks={'A': [dict(f=1)]})
        plan = dict(objects={'A': dict(kind='actor', palette_role='lead')}, shots=[shot])
        media.write_json(self.stage / 'shot-plan.json', plan)
        movie = self.stage / visual_plan.draft_review.MOVIE
        media.encode_images(movie, self.worker.timeline, (160, 180),
                            lambda n: Image.new('RGB', (160, 180), (n * 11, 0, 0)), preview=True)
        return plan

    def test_first_review_covers_all_then_only_changes_and_neighbours(self):
        plan = self.paired_fixture()
        media.write_json(self.stage / 'contacts.json', dict(focus_frames=[9], unresolved=[]))
        pairs = [str(n).zfill(64) for n in range(self.worker.count)]
        patch_answer = dict(action='patch', notes='修正手肘', changes={'A': [dict(f=9, rot=[1, 0, 0])]})
        ok = dict(action='pass', notes='手肘接触已连续')
        with (patch.object(visual_plan.draft_review, 'pair_signatures', return_value=pairs),
              patch.object(visual_plan, 'invoke', side_effect=[patch_answer, ok, ok]) as model_call):
            visual_plan.author(self.worker, 'codex-self-review', '初检')
            self.assertIn('范围 F1 至 F14', model_call.call_args.args[2])
            self.assertTrue(any('-detail-' in path.name for path in model_call.call_args.args[3]))
            pairs[9] = 'b' * 64
            visual_plan.author(self.worker, 'codex-self-review', '复检')
            self.assertIn('范围 F7 至 F12', model_call.call_args.args[2])
            self.assertEqual(model_call.call_count, 2)
            # An identical approved snapshot needs no more visual requests.
            visual_plan.author(self.worker, 'codex-self-review', '本轮只复核')
            self.assertEqual(model_call.call_count, 2)
            # Corrupt review evidence must never suppress review of other ranges.
            (self.root / '.checked-pairs.json').write_text('{}')
            visual_plan.author(self.worker, 'codex-self-review', '本轮只复核')
            self.assertIn('范围 F1 至 F14', model_call.call_args.args[2])
            self.assertEqual(model_call.call_count, 3)
        self.assertEqual(media.read_json(self.stage / 'shot-plan.json')['shots'][0]['tracks']['A'][-1]['f'], 9)
        self.assertEqual(len(plan['shots'][0]['tracks']['A']), 1)

    def test_skipped_video_frames_preserve_numbering_and_validate_tail(self):
        frames = visual_plan.Frames(self.worker, True)
        frames.decoded = iter([SimpleNamespace(to_image=lambda: 'one'), SimpleNamespace(to_image=lambda: 'two')])
        self.assertEqual(list(frames.read([2])), ['two'])
        with self.assertRaisesRegex(EngineeringValidationError, 'F3'):
            frames.finish()
        frames = visual_plan.Frames(self.worker, True)
        frames.decoded = iter([object()] * 4)
        with self.assertRaisesRegex(EngineeringValidationError, '超出'):
            frames.finish()

    def test_one_pass_review_reuses_only_completed_segments_after_transport_timeout(self):
        plan = self.paired_fixture()
        self.worker.request['local_batch'] = True
        plan['shots'] = [dict(start=a, end=b, description='演员', camera=[dict(f=a)], tracks={'A': [dict(f=a)]})
                         for a, b in [(1, 6), (7, 14)]]
        ok = dict(action='pass', notes='画面核对通过')
        with patch.object(visual_plan, 'invoke', side_effect=[ok, RuntimeError('timeout'), ok]) as calls:
            with self.assertRaisesRegex(RuntimeError, 'timeout'):
                visual_plan.refine(self.worker, 'codex-self-review', plan, '')
            self.assertFalse((self.root / '.checked-pairs.json').exists())
            visual_plan.refine(self.worker, 'codex-self-review', plan, '')
        self.assertEqual([call.args[1] for call in calls.call_args_list], [
            'codex-self-review-00001-00006', 'codex-self-review-00007-00014', 'codex-self-review-00007-00014'])
        self.assertTrue(all('禁止改动轨道' in call.args[2] for call in calls.call_args_list))

    def test_local_review_never_overwrites_external_edits(self):
        plan = self.paired_fixture()
        self.worker.request['local_batch'] = True
        path = self.stage / 'shot-plan.json'

        def edit(*args):
            media.write_json(path, dict(plan, edited=True))
            return dict(action='pass', notes='核对完毕')

        with patch.object(visual_plan, 'invoke', side_effect=edit):
            visual_plan.author(self.worker, 'codex-self-review', '')
        self.assertTrue(media.read_json(path)['edited'])

    def test_missing_record_uses_one_local_format_retry_and_caches_it(self):
        plan = self.paired_fixture()
        self.worker.request['local_batch'] = True
        media.write_json(self.stage / 'contacts.json', dict(visibility=dict(risk_frames=[3, 4], offscreen_frames=[9]),
                         peak_frames=[9], unresolved=[dict(start=3, end=9)]))
        ok = dict(action='pass', notes='确认 F3 至 F4 为遮挡')
        with patch.object(visual_plan, 'invoke', side_effect=[dict(action='pass'), ok]) as model_call:
            for _ in range(2):
                notes = visual_plan.refine(self.worker, 'codex-self-review', plan, '')
                self.assertIn(ok['notes'], notes[0])
        self.assertEqual([call.args[1] for call in model_call.call_args_list], [
            'codex-self-review-00001-00014', 'codex-self-review-00001-00014-format'])
        self.assertIn('脱手风险在 F3 至 F4', model_call.call_args_list[0].args[2])
        self.assertNotIn('F9', model_call.call_args_list[0].args[2])

    def test_visible_reach_is_checked_in_the_same_read_only_review(self):
        plan = self.paired_fixture()
        self.worker.request['local_batch'] = True
        plan['objects']['B'] = dict(kind='actor', palette_role='second')
        shot = plan['shots'][0]
        shot['tracks']['B'] = [dict(f=1)]
        shot['reaches'] = [dict(actor='A', side='L', target='B', target_side='R', part='forearm', start=4, end=7)]
        media.write_json(self.stage / 'contacts.json', dict(visibility=dict(risk_frames=[4, 5], offscreen_frames=[7]),
                         focus_frames=[4, 5, 7], unresolved=[dict(start=4, end=7)]))
        ok = dict(action='pass', notes='核对双方前臂，遮挡部分无法确认')
        with patch.object(visual_plan, 'invoke', return_value=ok) as model_call:
            visual_plan.refine(self.worker, 'codex-self-review', plan, '')
        model_call.assert_called_once()
        prompt = model_call.call_args.args[2]
        self.assertIn('禁止改动轨道', prompt)
        self.assertIn('F4 至 F5', prompt)
        self.assertNotIn('F7', prompt)
        self.assertIn('对方肩、臂或腕', prompt)
        self.assertNotIn(visual_plan.SOURCE_ACTIONS, prompt)

    def test_malformed_review_stops_after_one_retry(self):
        plan = self.paired_fixture()
        self.worker.request['local_batch'] = True
        with (patch.object(visual_plan, 'invoke', side_effect=visual_plan.ReviewFormatError('JSON')) as model_call,
              self.assertRaises(visual_plan.ReviewFormatError)):
            visual_plan.refine(self.worker, 'codex-self-review', plan, '')
        self.assertEqual(model_call.call_count, 2)
        self.assertFalse((self.root / '.checked-pairs.json').exists())

    def test_block_takes_precedence_over_another_segment_timeout(self):
        plan = self.paired_fixture()
        self.worker.request['local_batch'] = True
        plan['shots'] = [dict(start=a, end=b, description='演员', camera=[dict(f=a)], tracks={'A': [dict(f=a)]})
                         for a, b in [(1, 6), (7, 14)]]
        blocked = dict(action='block', notes='手臂穿墙', issues=[
            dict(start=8, end=10, source='手扶墙', difference='手臂穿入墙内', fix='移回手臂')])
        with (patch.object(visual_plan, 'invoke', side_effect=[RuntimeError('timeout'), blocked]) as calls,
              self.assertRaisesRegex(visual_plan.SelfReviewBlocked, '手臂穿入墙内')):
            visual_plan.refine(self.worker, 'codex-self-review', plan, '')
        self.assertEqual(calls.call_count, 2)

    def test_final_review_blocks_visible_severe_residual_and_cannot_be_record_only(self):
        self.paired_fixture(3)
        old = dict(action='record', notes='只记录剩余偏差')
        blocked = dict(action='block', notes='脚穿过地板', issues=[
            dict(start=2, end=3, source='脚掌位于地板上', difference='小腿穿入地板', fix='抬高骨盆并调整膝盖')])
        with (patch.object(visual_plan.draft_review, 'pair_signatures', return_value=['a' * 64] * 3),
              patch.object(visual_plan, 'invoke', side_effect=[old, blocked]) as invoke):
            with self.assertRaises(visual_plan.SelfReviewBlocked) as exc:
                visual_plan.author(self.worker, 'codex-self-review', '本轮只复核')
        self.assertIn('小腿穿入地板', exc.exception.issues[0]['issue'])
        self.assertEqual(invoke.call_count, 2)
        self.assertFalse((self.root / '.checked-pairs.json').exists())
        self.assertFalse((self.stage / '制作记录.md').exists())
        blocked['issues'][0]['start'] = 0
        with self.assertRaises(EngineeringValidationError):
            visual_plan.blocking_issues(blocked, 1, 3)

    def test_visual_repair_is_local_and_never_crosses_a_shot(self):
        shots = [dict(start=a, end=b, description='演员', camera=[dict(f=a)], tracks={'A': [dict(f=a)]})
                 for a, b in ((1, 9), (10, 16))]
        scope = visual_plan.neighbours(visual_plan.repair_frames('返修要求\n[{"start":10,"end":11}]', 16), 16)
        self.assertEqual(scope, set(range(8, 14)))
        self.assertEqual([numbers for _, numbers in visual_plan.selected_segments(shots, 16, scope)],
                         [[8, 9], [10, 11, 12, 13]])
        self.assertIsNone(visual_plan.repair_frames('帧号不详', 16))
        self.assertIsNone(visual_plan.repair_frames('[{"start":9,"end":17}]', 16))

    def test_targeted_repair_never_approves_itself_when_pixels_unchanged(self):
        self.paired_fixture()
        ok = dict(action='pass', notes='已核对')
        change = dict(action='patch', notes='回正朝向', changes={'A': [dict(f=8, rot=[1, 0, 0])]})
        with (patch.object(visual_plan.draft_review, 'pair_signatures', return_value=['a' * 64] * 14),
              patch.object(visual_plan.draft_review, 'current', return_value=True),
              patch.object(visual_plan, 'invoke', side_effect=[ok, change, ok]) as invoke):
            visual_plan.author(self.worker, 'codex-self-review', '首次')
            visual_plan.author(self.worker, 'codex-visual-repair', '返修\n[{"start":7,"end":9}]')
            self.assertIn('范围 F5 至 F11', invoke.call_args.args[2])
            self.assertIn('上为原片，下为白模', invoke.call_args.args[2])
            visual_plan.author(self.worker, 'codex-self-review', '本轮只复核')
            self.assertEqual(invoke.call_count, 3)
            self.assertIn('范围 F5 至 F11', invoke.call_args.args[2])

    def test_sparse_review_combines_nearby_ranges_but_rejects_edits_to_unseen_gaps(self):
        self.paired_fixture()
        ok = dict(action='pass', notes='已核对')
        gap = dict(action='patch', notes='误改原样保留的帧', changes={'A': [dict(f=8, rot=[1, 0, 0])]})
        pairs = ['a' * 64] * 14
        with (patch.object(visual_plan.draft_review, 'pair_signatures', return_value=pairs),
              patch.object(visual_plan, 'invoke', side_effect=[ok, gap, ok, ok]) as invoke):
            visual_plan.author(self.worker, 'codex-self-review', '初检')
            pairs[1] = pairs[12] = 'b' * 64
            visual_plan.author(self.worker, 'codex-self-review', '复核')
            self.assertEqual(invoke.call_count, 3)
            self.assertIn('范围 F1 至 F4、F11 至 F14', invoke.call_args.args[2])
            self.assertIn('修改越过未附图的帧段', invoke.call_args.args[2])
            media.write_json(self.stage / 'contacts.json', dict(unresolved=[dict(start=6, end=6)]))
            visual_plan.author(self.worker, 'codex-self-review', '本轮只复核')
            self.assertIn('范围 F4 至 F8', invoke.call_args.args[2])
