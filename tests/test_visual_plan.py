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
                                      accept_evidence=Mock(), timeline={"fps": "30", "display_size": [320, 180]})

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
            reply = {"action": "write", "notes": "核对动作", "plan": {"objects": {"舞者": {}}, "shots": [{}]}}
            invoke.return_value = reply
            visual_plan.author(self.worker, "codex", "")
            self.assertEqual(media.read_json(plan), reply["plan"])
            self.assertIn("白模制作员", (self.stage / "制作记录.md").read_text(encoding="utf-8"))

    def test_update_migration_and_review_opt_in(self):
        config = self.root / "config.json"
        for source, expected in [(settings.LEGACY_REMOTE, settings.UPDATE_REMOTE), ("custom", "custom")]:
            config.write_text(json.dumps(dict(update_remote=source, dual_role_review=True)), encoding="utf-8-sig")
            loaded = settings.load(config)
            self.assertEqual(loaded["update_remote"], expected)
            self.assertTrue(loaded["dual_role_review"])
        self.assertEqual(model.ROLES["production"], {"白模制作员": "xhigh", "独立审核员": "xhigh"})
