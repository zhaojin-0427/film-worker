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
