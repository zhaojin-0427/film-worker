"""Exercise the local panel with real HTTP, isolated files and no production credentials."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from film_worker import panel
from film_worker.progress import Progress
from film_worker.settings import atomic_json, load
from film_worker.state import InstanceBusy, instance_lock


class LocalPanelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.video = self.root / "样片 1.mp4"
        self.video.touch()
        self.payload = dict(inputs=[str(self.video)], motion_models=str(self.root), output=str(self.root / "交付"))
        self.server = panel.Panel(self.root, 0, False)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.stop_batch)
        self.enterContext(patch.object(panel, "read_oss_keys", return_value=None))
        self.enterContext(patch.object(panel, "read_token", return_value=None))

    def stop_batch(self):
        self.server.batch.cancelled.set()
        if self.server.batch.runner:
            self.server.batch.runner.join(3)
            self.assertFalse(self.server.batch.running)

    def request(self, action, body=None, code=200, key=None):
        server = self.server
        req = Request(server.origin + "/api/" + action,
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={"Origin": server.origin, "X-Panel-Key": server.csrf if key is None else key})
        try:
            response = urlopen(req, timeout=3)
        except HTTPError as exc:
            response = exc
        with response:
            result = json.load(response)
            self.assertEqual(response.status, code, result)
            return result

    def test_local_run_without_node_token_polls_progress_and_cancels(self):
        started = threading.Event()

        def simulate(root, config, inputs, output, retries, *, notify, cancelled):
            directory = root / "batch" / "abc"
            Progress(directory)("render_final_optix", 3, 16, render_size=(1920, 1080))
            notify(dict(items=[dict(source=str(inputs[0]), directory=str(directory), state="running", attempt=1)],
                        hardware={"backend": "optix"}))
            started.set()
            cancelled.wait(5)
            notify(dict(items=[dict(source=str(inputs[0]), state="cancelled")]))

        run = self.enterContext(patch.object(panel.batch, "run_batch", side_effect=simulate))
        self.request("batch/start", self.payload, code=403, key="")
        self.request("batch/start", self.payload)
        self.assertTrue(started.wait(2))
        self.assertEqual(run.call_args.args[2:], ([self.video], self.root / "交付"))
        self.assertEqual(run.call_args.kwargs["retries"], 1)
        self.assertEqual(run.call_args.args[1]["motion_models"], str(self.root))
        info = self.request("status")["batch"]
        self.assertTrue(info["running"])
        self.assertFalse(info["dual_role_review"])
        self.assertEqual(info["hardware"]["backend"], "optix")
        self.assertEqual(info["items"][0]["progress"]["completed"], 3)
        self.assertEqual(info["items"][0]["details"]["render_size"], [1920, 1080])
        with self.assertRaises(InstanceBusy), instance_lock(self.root / "batch"):
            self.fail("批次锁提前释放")
        for action in ("start", "batch/start", "probe", "model-test"):
            self.request(action, self.payload, code=400)
        run.assert_called_once()
        self.request("batch/cancel", {})
        self.server.batch.runner.join(3)
        self.assertFalse(self.server.batch.running)
        self.assertEqual(self.request("status")["batch"]["items"][0]["state"], "cancelled")
        with instance_lock(self.root / "batch"):
            self.request("batch/start", self.payload, code=400)

    def test_node_and_batch_mutually_exclusive(self):
        atomic_json(self.server.config, {"server": "https://test.invalid"})
        halt = threading.Event()
        with patch.object(panel, "read_token", return_value="test"), patch.object(panel, "Scheduler") as scheduler:
            scheduler.return_value.run.side_effect = lambda: halt.wait(3)
            try:
                self.server.start()
                self.request("batch/start", self.payload, code=400)
                with self.assertRaises(InstanceBusy), instance_lock(self.root / "batch"):
                    self.fail("节点锁提前释放")
            finally:
                halt.set()
                self.server.runner.join(3)

    def test_external_batch_reports_progress_without_control_and_blocks_setup(self):
        folder = self.root / "batch" / "work"
        Progress(folder)("motion_analysis", 2, 50)
        atomic_json(self.root / "batch/latest.json", {
            "items": [dict(source=str(self.video), state="running", directory=str(folder))]})
        with instance_lock(self.root / "batch"):
            status = self.request("status")["batch"]
            self.assertTrue(status["external"] and status["running"])
            self.assertEqual(status["items"][0]["progress"]["completed"], 2)
            self.request("batch/cancel", {}, code=400)
            with patch.object(panel, "read_token", return_value="test"), patch.object(panel, "Scheduler") as scheduler:
                self.request("start", {}, code=400)
                scheduler.assert_not_called()
        self.assertEqual(self.request("status")["batch"]["items"][0]["state"], "interrupted")

    def test_real_batch_publishes_folder_cache_and_failed_item(self):
        atomic_json(self.server.config, dict(render_backend="cpu", performance_preset="manual", slots=1))
        with (patch.object(panel.batch.settings, "resolve_tools", return_value={}),
              patch.object(panel.batch.settings, "inspect_tools", return_value={"blender": "5.2"}),
              patch.object(panel.batch, "completed", return_value=True) as cached,
              patch.object(panel.batch, "execute") as execute):
            inputs = [str(self.root), str(self.video), str(self.root / "missing.mp4")]
            self.request("batch/start", dict(self.payload, inputs=inputs))
            self.server.batch.runner.join(3)
            report = self.request("status")["batch"]
            self.assertFalse(report["running"])
            self.assertEqual([item["state"] for item in report["items"]], ["reused", "failed"])
            self.assertIn("missing.mp4", report["items"][1]["error"])
            self.assertEqual(report["hardware"]["limits"]["slots"], 1)
            self.assertEqual(report["versions"]["blender"], "5.2")
            saved = json.loads((self.root / "batch/latest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["items"], report["items"])
            cached.assert_called_once()
            execute.assert_not_called()

    def test_reopen_latest_and_only_open_known_delivery(self):
        target = self.root / "交付" / "镜头 2"
        target.mkdir(parents=True)
        atomic_json(self.root / "batch/latest.json", {"items": [
            {"source": str(self.video), "state": "reused", "output": str(target)},
            {"source": "b.mp4", "state": "failed", "error": "解码失败"},
            {"source": "c.mp4", "state": "running"}]})
        saved = self.request("status")["batch"]
        self.assertFalse(saved["running"])
        self.assertEqual(saved["output"], str(target.parent))
        self.assertEqual([item["state"] for item in saved["items"]], ["reused", "failed", "interrupted"])
        with (patch.object(panel.os, "startfile", create=True) as explorer,
              patch.object(panel.subprocess, "Popen") as opener):
            self.request("batch/open", {"output": str(target.parent)}, code=400)
            self.request("batch/open", {"output": str(target)})
            self.assertEqual(explorer.call_count + opener.call_count, 1)

    def test_invalid_paths_and_background_errors(self):
        for invalid in ([], "video.mp4", [""], ["relative.mov"], [None]):
            self.request("batch/start", dict(self.payload, inputs=invalid), code=400)
        self.request("batch/start", dict(self.payload, output="relative"), code=400)
        with patch.object(panel.batch, "run_batch", side_effect=ValueError("找不到工具")):
            self.request("batch/start", self.payload)
            self.server.batch.runner.join(3)
            self.assertEqual(self.request("status")["batch"]["error"], "找不到工具")
        self.request("batch/cancel", {}, code=400)

    def test_legacy_settings_resource_plan_and_retired_routes(self):
        atomic_json(self.server.config, {"slots": 3, "profiles": [{"final_width": 1280}]})
        data = self.request("config")
        self.assertEqual(set(data["production_roles"]), {"白模制作员", "独立审核员"})
        config = data["config"]
        self.assertEqual((config["performance_preset"], config["final_width"]), ("manual", 1280))
        self.assertFalse(config["dual_role_review"])
        config.update(dual_role_review=True, motion_models=str(self.root), performance_preset="batch")
        self.request("config", {"config": config})
        self.assertTrue(load(self.server.config)["dual_role_review"])
        self.assertEqual(load(self.server.config)["motion_models"], str(self.root))
        tools = {"blender": "blender"}
        with (patch.object(panel, "resolve_tools", return_value=tools),
              patch.object(panel, "inspect_tools", return_value={"blender": "5.2"}),
              patch.object(panel.hardware, "configure", return_value=({}, {"backend": "cpu"})) as configure):
            report = self.request("probe", {})
            configure.assert_called_once_with(load(self.server.config), tools, self.root)
            self.assertEqual(report["hardware"]["backend"], "cpu")
        self.request("local-review", code=404)
        self.request("local-review/sample", code=404)
        self.request("local-review", {}, code=404)
