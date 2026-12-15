import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from film_worker import batch, hardware, media, settings


class BatchCapacityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.inputs = [self.root / f"clip-{n}.mp4" for n in range(2)]
        for source in self.inputs:
            source.write_bytes(source.name.encode())
        self.cfg = settings.validate_config(dict(render_backend="cpu", slots=2, motion_models=str(self.root),
                                                 disk_reserve_gib=1))
        plan = dict(backend="cpu", limits={"slots": 2}, disk_estimate_bytes=hardware.GIB)
        self.enterContext(patch.object(hardware, "configure", return_value=(self.cfg, plan)))
        self.enterContext(patch.object(settings, "resolve_tools", return_value={}))
        self.enterContext(patch.object(settings, "inspect_tools", return_value={}))
        self.execute = self.enterContext(patch.object(batch, "execute"))
        self.deliver = self.enterContext(patch.object(batch, "deliver"))
        self.disk = SimpleNamespace(free=2 * hardware.GIB)
        self.both_checked = threading.Event()
        callers = set()

        def usage(path):
            callers.add(threading.get_ident())
            if len(callers) == 2:
                self.both_checked.set()
            return self.disk

        self.enterContext(patch.object(batch.shutil, "disk_usage", side_effect=usage))

    def run_jobs(self, expected, *, cancelled=None, notify=lambda summary: None, retries=0):
        status = batch.run_batch(self.root, self.cfg, self.inputs, self.root / "out", retries=retries,
                                 cancelled=cancelled, notify=notify)
        rows = media.read_json(self.root / "batch/latest.json")["items"]
        self.assertEqual(status, expected, rows)
        return rows

    def test_one_reservation_through_delivery_then_release_even_on_failure(self):
        def deliver(*args):
            if self.deliver.call_count == 1:
                self.assertTrue(self.both_checked.wait(3))
                self.assertEqual(self.execute.call_count, 1)
                raise ValueError("delivery failed")

        self.deliver.side_effect = deliver
        rows = self.run_jobs(1)
        self.assertCountEqual([r["state"] for r in rows], ["failed", "done"])
        self.assertEqual([r["error"] for r in rows if "error" in r], ["delivery failed"])
        self.assertEqual(self.execute.call_count, 2)

    def test_enough_space_allows_concurrent_jobs(self):
        self.disk.free = 3 * hardware.GIB
        running = threading.Barrier(2, timeout=3)
        self.execute.side_effect = lambda *args: running.wait()
        self.assertEqual([r["state"] for r in self.run_jobs(0)], ["done", "done"])

    def test_new_working_directory_exists_before_disk_probe(self):
        self.root = self.root / '新目录' / '批量数据'
        self.inputs = self.inputs[:1]
        config, plan = hardware.configure.return_value

        def configure(cfg, tools, root):
            self.assertTrue(root.is_dir())
            return config, plan

        hardware.configure.side_effect = configure
        self.assertEqual(self.run_jobs(0)[0]['state'], 'done')

    def test_shortage_is_per_job_and_disk_is_measured_again(self):
        self.cfg["slots"] = 1
        other = self.root / "another.mp4"
        other.write_bytes(b"another")
        self.inputs.append(other)
        self.deliver.side_effect = lambda *args: setattr(self.disk, "free", self.disk.free - 1)
        with patch.object(batch, "job_disk_bytes", side_effect=[hardware.GIB + 1, hardware.GIB, hardware.GIB]):
            rows = self.run_jobs(1)
        self.assertEqual([r["state"] for r in rows], ["failed", "done", "failed"])
        for row in (rows[0], rows[2]):
            self.assertIn("磁盘", row["error"])
        self.execute.assert_called_once()

    def test_retry_uses_actual_timeline_and_releases_its_initial_reservation(self):
        self.inputs = self.inputs[:1]
        cancelled = threading.Event()

        def execute(directory, *args):
            settings.atomic_json(directory / "intake/timeline.json", dict(pts=list(range(300))))
            raise RuntimeError("retry after intake")

        self.execute.side_effect = execute
        with patch.object(cancelled, "wait", return_value=False):
            row, = self.run_jobs(1, cancelled=cancelled, retries=1)
        self.assertIn("磁盘空间不足", row["error"])
        self.execute.assert_called_once()

    def test_waiting_job_cancels_before_the_active_reservation_is_released(self):
        cancelled = threading.Event()
        waiter_stopped = threading.Event()

        def notify(summary):
            if any(row["state"] == "cancelled" for row in summary["items"]):
                waiter_stopped.set()

        def execute(*args):
            self.assertTrue(self.both_checked.wait(3))
            cancelled.set()
            self.assertTrue(waiter_stopped.wait(3))
            raise InterruptedError("active job stopped")

        self.execute.side_effect = execute
        rows = self.run_jobs(1, cancelled=cancelled, notify=notify)
        self.assertEqual([r["state"] for r in rows], ["cancelled", "cancelled"])
        self.assertIn("active job stopped", [r["error"] for r in rows])
        self.execute.assert_called_once()
        self.deliver.assert_not_called()

    def test_probe_uses_configured_tool_and_final_resolution_then_prefers_cached_timeline(self):
        video = dict(width=1440, height=1080, sample_aspect_ratio="4:3", nb_frames="N/A", nb_read_packets="300")
        rotated = dict(video, side_data_list=[dict(rotation=-90)])
        self.assertEqual(media.source_dimensions(rotated, 1080), (1080, 1920, 1080, 1920))
        tool = str(self.root / "media tools/ffprobe.exe")
        request = batch.job_request(self.inputs[0], self.root, self.cfg, dict(ffprobe=tool),
                                    dict(backend="cpu", limits={}), {})
        profile = request["production"]
        order = request["assignment"]["input_manifest"]
        with patch.object(batch.subprocess, "run") as probe:
            probe.return_value.stdout = json.dumps(dict(streams=[video]))
            hd = batch.job_disk_bytes(self.root, request)
            self.assertEqual(probe.call_args.args[0][0], tool)
            self.assertEqual(probe.call_args.args[0][-1], str(self.inputs[0]))
            profile["final_width"] = 3840
            uhd = batch.job_disk_bytes(self.root, request)
            self.assertGreater(uhd, hd)
            timeline = dict(width=3840, height=2160, display_size=[1920, 1080], pts=list(range(300)))
            self.assertEqual(uhd, hardware.estimate_bytes(profile, dict(order, kind="finalize"), timeline))
            timeline["pts"].append(300)
            settings.atomic_json(self.root / "intake/timeline.json", timeline)
            self.assertGreater(batch.job_disk_bytes(self.root, request), uhd)
            self.assertEqual(probe.call_count, 2)
        self.assertEqual(order["kind"], "prepare")
