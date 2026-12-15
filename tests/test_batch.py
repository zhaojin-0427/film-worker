"""Exercise local batch scheduling and delivery with a file-based stand-in for the child."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from film_worker import batch, bundles, media, model_recovery, settings
from film_worker.protocol import digest
from film_worker.rig_checks import SNAPSHOT
from film_worker.settings import atomic_json


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.inputs = self.root / "待制作 样片"
        self.inputs.mkdir()
        self.video = self.inputs / "镜头 01.MP4"
        self.video.write_bytes(b"source")
        self.output = self.root / "交付 成片"
        models = self.root / "姿态 模型"
        models.mkdir()
        self.config = settings.validate_config(dict(render_backend="cpu", performance_preset="manual",
                                                    motion_models=str(models)))
        self.enterContext(patch.object(settings, "resolve_tools", return_value={}))
        self.enterContext(patch.object(settings, "inspect_tools", return_value={"blender": "5.2"}))
        self.enterContext(patch.object(batch.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)))
        self.process = self.enterContext(patch.object(batch, "ProcessTree", side_effect=self.child))
        self.respond = self.package

    def child(self, command, **kwargs):
        directory = Path(command[-1])
        request = media.read_json(directory / "request.json")
        error = self.respond(directory, request)
        if error:
            atomic_json(directory / "error.json", error)
        code = int(bool(error))
        return Mock(child=Mock(returncode=code, poll=Mock(return_value=code)))

    def package(self, directory, request, *, omit=None, job_id=None, bad_rig=False):
        order = request["assignment"]["input_manifest"]
        source = Path(request["paths"]["source_video"])
        report = dict(schema_version=2, type="local_batch", frame_count=4,
                      job_id=job_id or order["job_id"], source_sha256=digest(source),
                      dual_role_review=request["review_settings"]["dual_role_review"])
        stage = directory / "fixture"
        for name in ("model_3d/scene.blend", "white_model/white.mp4", "comparison/comparison.mp4",
                     "meta/video-technical.jsonl", "meta/motion/report.json",
                     "meta/制作记录.md", "meta/scene.jsonl", "meta/timeline.json", "target/source.mp4"):
            if name != omit:
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source.read_bytes() if name.startswith("target/") else name.encode())
            else:
                (stage / name).unlink(missing_ok=True)
        atomic_json(stage / "meta/rig.json", dict(verified=True, armatures=0, actors=[], frames=4,
                    bones_per_actor=11, bones_checked=0, objects_checked=0, max_matrix_error=0, tolerance=0.0001))
        atomic_json(stage / "meta/timeline.json", dict(pts=[0, 1, 2, 3], source_sha256=report["source_sha256"]))
        if omit != SNAPSHOT:
            atomic_json(stage / SNAPSHOT, dict(schema_version=2, geometry={"missing": []} if bad_rig else {}))
        else:
            (stage / SNAPSHOT).unlink(missing_ok=True)
        archive = directory / "out/delivery.zip"
        archive.parent.mkdir(exist_ok=True)
        bundles.build(stage, report, archive)
        atomic_json(directory / "result.json", dict(report=report, sha256=digest(archive)))

    def run_jobs(self, *sources, expected=0, **options):
        code = batch.run_batch(self.root, self.config, sources or [self.video], self.output,
                               notify=lambda summary: None, **options)
        latest = media.read_json(self.root / "batch/latest.json")
        self.assertEqual(code, expected, latest)
        return latest["items"]

    def test_chinese_directory_deduplication_and_dual_role_cache_identity(self):
        (self.inputs / "备注.txt").touch()
        first, = self.run_jobs(self.inputs, self.video)
        self.assertEqual((first["state"], first["source"]), ("done", str(self.video)))
        target = Path(first["output"])
        self.assertEqual(target.parent, self.output)
        self.assertIn(self.video.stem, target.name)
        self.assertEqual((target / "files/target/source.mp4").read_bytes(), self.video.read_bytes())
        self.assertTrue((target / "files/meta/制作记录.md").is_file())
        self.assertEqual(self.run_jobs()[0]["state"], "reused")
        self.process.assert_called_once()

        self.config["dual_role_review"] = True
        second, = self.run_jobs()
        self.assertEqual(second["state"], "done")
        requests = [media.read_json(Path(row["directory"]) / "request.json") for row in (first, second)]
        self.assertEqual([r["review_settings"]["dual_role_review"] for r in requests], [False, True])
        single, dual = (r["assignment"] for r in requests)
        self.assertNotEqual(single["input_manifest_sha256"], dual["input_manifest_sha256"])
        self.assertNotEqual(single["input_manifest"]["job_id"], dual["input_manifest"]["job_id"])
        self.assertNotEqual(first["output"], second["output"])
        self.config["dual_role_review"] = False
        again, = self.run_jobs()
        self.assertEqual((again["state"], again["output"]), ("reused", first["output"]))
        self.assertEqual(self.process.call_count, 2)

    def test_nonretryable_and_exhausted_jobs_do_not_block_next_job(self):
        broken = self.inputs / "坏片.mp4"
        broken.write_bytes(b"broken")
        stalled = self.inputs / "超时.mp4"
        stalled.write_bytes(b"stalled")
        attempts = []

        def respond(directory, request):
            source = Path(request["paths"]["source_video"])
            attempts.append(source)
            if source == broken:
                return dict(message="解码失败", retryable=False)
            if source == stalled or attempts.count(source) == 1:
                return dict(message="制作进程中断", retryable=True)
            self.package(directory, request)

        self.respond = respond
        cancelled = threading.Event()
        with patch.object(cancelled, "wait", return_value=False):
            rows = self.run_jobs(broken, stalled, self.video, retries=2, cancelled=cancelled, expected=1)
        self.assertEqual(attempts, [broken] + [stalled] * 3 + [self.video] * 2)
        self.assertEqual([(r["state"], r["attempt"]) for r in rows], [("failed", 1), ("failed", 3), ("done", 2)])
        self.assertEqual([r["error"] for r in rows[:2]], ["解码失败", "制作进程中断"])
        self.assertEqual(list(self.output.iterdir()), [Path(rows[2]["output"])])

    def test_model_timeout_budget_resets_only_on_a_new_batch(self):
        def timeout(directory, request):
            recovery = model_recovery.location(directory)
            for folder in (recovery, recovery / "auditor"):
                atomic_json(folder / "state.json", {"state": "timed_out"})
            return dict(message="模型暂不可用", retryable=True)

        self.respond = timeout
        cancelled = threading.Event()
        with patch.object(cancelled, "wait", return_value=False):
            failed, = self.run_jobs(retries=1, cancelled=cancelled, expected=1)
        self.assertEqual(failed["attempt"], 2)
        recovery = model_recovery.location(Path(failed["directory"]))
        checkpoints = [recovery / "state.json", recovery / "auditor/state.json"]
        self.assertTrue(all(p.is_file() and not p.with_name("last-timeout.json").exists() for p in checkpoints))
        self.respond = self.package
        self.assertEqual(self.run_jobs()[0]["state"], "done")
        for path in checkpoints:
            self.assertFalse(path.exists())
            self.assertEqual(media.read_json(path.with_name("last-timeout.json"))["state"], "timed_out")

    def test_publication_retry_does_not_repeat_production_or_skip_integrity_checks(self):
        cancelled = threading.Event()
        publish = batch.deliver
        attempts = []

        def locked(directory, target, result):
            attempts.append(result)
            if len(attempts) == 1:
                raise PermissionError('输出目录被占用')
            return publish(directory, target, result)

        with patch.object(cancelled, 'wait', return_value=False), patch.object(batch, 'deliver', side_effect=locked):
            row, = self.run_jobs(cancelled=cancelled)
        self.process.assert_called_once()
        self.assertEqual((row['state'], row['attempt'], len(attempts)), ('done', 2, 2))
        self.assertIs(attempts[0], attempts[1])
        self.assertTrue(batch.completed(Path(row['output']), attempts[0]['report']['job_id']))

    def test_restart_after_failed_publication_reuses_package_with_current_reserve(self):
        with patch.object(batch, 'deliver', side_effect=PermissionError('目录被占用')):
            failed, = self.run_jobs(retries=0, expected=1)
        self.config['disk_reserve_gib'] = 2
        self.output = self.root / '新交付盘'
        with patch.object(batch, 'job_timeline', side_effect=AssertionError('不需要重新解码')):
            resumed, = self.run_jobs()
        self.process.assert_called_once()
        self.assertEqual(resumed['state'], 'reused')
        directory = Path(failed['directory'])
        request = media.read_json(directory / 'request.json')
        self.assertEqual(request['disk_reserve_gib'], 2)
        self.assertTrue(batch.completed(Path(resumed['output']), request['assignment']['input_manifest']['job_id']))

    def test_restart_rebuilds_damaged_or_unrelated_staging_package(self):
        with patch.object(batch, 'deliver', side_effect=PermissionError('输出磁盘不可用')):
            row, = self.run_jobs(retries=0, expected=1)
        directory = Path(row['directory'])
        for name in ('request.json', 'result.json', 'out/delivery.zip'):
            with self.subTest(name=name):
                path = directory / name
                if name == 'request.json':
                    old = media.read_json(path)
                    old['assignment']['input_manifest_sha256'] = '0' * 64
                    atomic_json(path, old)
                else:
                    path.write_bytes(b'incomplete')
                self.output = self.root / Path(name).stem
                self.process.reset_mock()
                rebuilt, = self.run_jobs()
                self.assertEqual(rebuilt['state'], 'done')
                self.process.assert_called_once()

    def test_incomplete_or_foreign_package_is_never_published(self):
        for defect in (dict(omit="meta/motion/report.json"), dict(job_id="f" * 64), dict(omit=SNAPSHOT), dict(bad_rig=True)):
            with self.subTest(defect=defect):
                self.respond = lambda directory, request: self.package(directory, request, **defect)
                row, = self.run_jobs(expected=1)
                self.assertEqual((row["state"], row["attempt"]), ("failed", 1))
                self.assertFalse(list(self.output.glob("*")))

    def test_corrupt_delivery_is_neither_reused_nor_overwritten(self):
        row, = self.run_jobs()
        target = Path(row["output"])
        for name in ("files/white_model/white.mp4", "files/index.json", "delivery.zip", "receipt.json"):
            with self.subTest(name=name):
                path = target / name
                saved = path.read_bytes()
                if name == "receipt.json":
                    receipt = media.read_json(path)
                    receipt["report"]["job_id"] = "0" * 64
                    atomic_json(path, receipt)
                else:
                    # Trailing whitespace leaves both ZIP and JSON parsable.
                    path.write_bytes(saved + b" ")
                damaged = path.read_bytes()
                self.assertEqual(self.run_jobs(expected=1)[0]["state"], "failed")
                self.assertEqual(path.read_bytes(), damaged)
                path.write_bytes(saved)
        self.process.assert_called_once()

    def test_cancel_stops_running_child_and_skips_queued_work(self):
        other = self.inputs / "镜头 02.mp4"
        other.write_bytes(b"other")
        cancelled = threading.Event()
        running = Mock()
        running.child.poll.side_effect = cancelled.set
        self.process.side_effect = [running]
        rows = self.run_jobs(self.video, other, cancelled=cancelled, expected=1)
        self.assertEqual([r["state"] for r in rows], ["cancelled", "cancelled"])
        self.process.assert_called_once()
        running.close.assert_called_once_with(wait_for_children=True)
        self.assertTrue((Path(rows[0]["directory"]) / "request.json").is_file())
        self.assertFalse(self.output.exists())

    def test_missing_motion_models_fails_before_starting_child(self):
        self.config["motion_models"] = ""
        with patch.dict(os.environ, FILM_WORKER_MOTION_MODELS=""):
            failed, = self.run_jobs(expected=1)
        self.assertEqual(failed["state"], "failed")
        self.assertIn("动作模型", failed["error"])
        self.process.assert_not_called()
        self.assertFalse(self.output.exists())
