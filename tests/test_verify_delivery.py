import io
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import av
from PIL import Image

from film_worker import batch, bundles, media
from film_worker.rig_checks import PARENT, SNAPSHOT
from scripts import verify_delivery as verify


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.files = self.root / "files"
        self.source = self.files / "target/source.mp4"
        for name in verify.REQUIRED | {"target/source.mp4"}:
            path = self.files / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.files / "model_3d/scene.blend").write_bytes(b"fixture scene")
        self.timeline = dict(pts=[0, 200, 600, 900], time_base="1/1000", end=1200, duration="6/5",
                             fps="10/3", width=128, height=72, source_size=[128, 72], audio_index=None)
        parts = {tag: "Dancer · " + tag if parent else "Dancer" for tag, parent in PARENT.items()}
        self.rig = dict(verified=True, armatures=1, bones_per_actor=11, bones_checked=11, frames=4, objects_checked=15,
                        actors=[dict(name="Dancer", armature="Dancer · 骨架", bones=11, parts=parts)],
                        tolerance=0.0001, max_matrix_error=1e-6)

    def make(self, *, swap=False, black=False, shift=False, fewer=False, version=1, **review):
        size = (128, 72)
        sources = [Image.new("RGB", size, (v, 20, 10)) for v in (20, 110, 160, 230)]
        whites = [Image.new("RGB", size, "black" if black and n == 3 else "white") for n in range(4)]
        pairs = []
        for a, b in zip(sources, whites):
            pair = Image.new("RGB", (128, 144))
            pair.paste(b if swap else a, (0, 0))
            pair.paste(a if swap else b, (0, 72))
            pairs.append(pair)
        for name, images in (("target/source.mp4", sources), (verify.WHITE, whites), (verify.PAIR, pairs)):
            clock = self.timeline.copy()
            if name == verify.PAIR and shift:
                clock["pts"] = [0, 220, 600, 900]
            if name == verify.WHITE and fewer:
                clock["pts"] = clock["pts"][:-1]
            media.encode_images(self.files / name, clock, images[0].size, lambda n: images[n - 1], preview=True)
        sha = verify.digest(self.source)
        media.write_json(self.files / "meta/timeline.json", dict(self.timeline, source_sha256=sha))
        media.write_json(self.files / "meta/motion/report.json", dict(source_sha256=sha, status="review", frame_count=4))
        media.write_json(self.files / "meta/rig.json", self.rig)
        report = dict(schema_version=version, job_id="test", type="local_batch", frame_count=4, source_sha256=sha,
                      final_size=dict(width=128, height=72), **review)
        archive = self.root / "delivery.zip"
        bundles.build(self.files, report, archive)
        with zipfile.ZipFile(archive) as zipped:
            (self.files / "index.json").write_bytes(zipped.read("index.json"))
        media.write_json(self.root / "receipt.json", dict(report=report, sha256=verify.digest(archive)))

    def test_decodes_variable_rate_timeline_and_reports_still_ranges(self):
        self.make()
        result = verify.verify(self.root, self.source)
        self.assertTrue(result["technical_passed"] and result["visual_review_required"])
        self.assertEqual(result["still_ranges_1s_mae_le_0_5"]["white"], [[1, 4]])
        for video in result["videos"].values():
            self.assertEqual((video["frames"], video["duration_s"], video["audio"]), (4, "6/5", None))
        for row in result["rgb_mae_128x72"].values():
            self.assertLess(row["max"], row["other_reference"])

    def test_swapped_panes_show_up_in_distances(self):
        self.make(swap=True)
        for row in verify.verify(self.root)["rgb_mae_128x72"].values():
            self.assertGreater(row["mean"], row["other_reference"])

    def test_unattended_delivery_only_requires_enabled_reviews(self):
        (self.files / "meta/制作记录.md").write_text("白模制作员全段自检记录", encoding="utf-8")
        for dual, review, missing in [(False, None, False), (True, None, True), (True, {"inspected": [1, 4]}, False)]:
            self.make(production_method="codex_trial", environment={"model_evidence": "observed"},
                      dual_role_review=dual, automatic_review=review)
            result = verify.verify(self.root)
            self.assertTrue(result["author_review_recorded"])
            self.assertEqual(result["visual_review_required"], missing)

    def test_black_tail_in_lower_pane_and_white(self):
        self.make(black=True)
        result = verify.verify(self.root)
        self.assertFalse(result["technical_passed"])
        for role in ("white", "bottom"):
            self.assertEqual(result["black_frames"][role], [4])

    def test_pts_shift_and_truncated_video(self):
        self.make(shift=True)
        with self.assertRaisesRegex(ValueError, "comparison PTS mismatch at frame 2"):
            verify.verify(self.root)
        self.make(fewer=True)
        with self.assertRaisesRegex(ValueError, "white frame count mismatch"):
            verify.verify(self.root)

    def test_invalid_rig_and_package(self):
        self.rig["max_matrix_error"] = 0.1
        self.make()
        with self.assertRaisesRegex(ValueError, "rig report"):
            verify.verify(self.root)
        self.source.write_bytes(b"changed")
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(verify.main([str(self.root)]), 1)
        self.assertIn("file mismatch", json.loads(out.getvalue())["error"])

    def test_offline_and_reuse_check_snapshot_even_with_consistent_digests(self):
        self.make()
        self.assertTrue(batch.completed(self.root, "test"))
        for snapshot in (None, {}, {"geometry": {"wrong": []}}):
            with self.subTest(snapshot=snapshot):
                if snapshot is not None:
                    media.write_json(self.files / SNAPSHOT, snapshot)
                self.make(version=2)
                with self.assertRaises(ValueError):
                    batch.completed(self.root, "test")
                with self.assertRaisesRegex(ValueError, "rig report"):
                    verify.verify(self.root)
        self.rig.update(armatures=0, bones_checked=0, objects_checked=0, actors=[], max_matrix_error=0)
        media.write_json(self.files / SNAPSHOT, dict(schema_version=2, geometry={}, appearance={}))
        self.make(version=2)
        self.assertTrue(batch.completed(self.root, "test"))
        self.assertTrue(verify.verify(self.root)["technical_passed"])
        (self.files / "model_3d/scene.blend").write_bytes(b"")
        self.make(version=2)
        with self.assertRaisesRegex(ValueError, "交付工程为空"):
            batch.completed(self.root, "test")
        with self.assertRaisesRegex(ValueError, "交付工程为空"):
            verify.verify(self.root)

    def test_audio_decodes_aac_and_checks_presence_and_length(self):
        path = self.root / "audio.m4a"
        with av.open(str(path), "w") as output:
            stream = output.add_stream("aac", rate=48000)
            for n in range(8):
                frame = av.AudioFrame(format="fltp", layout="stereo", samples=1024)
                frame.sample_rate, frame.pts = 48000, n * 1024
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
        with self.assertRaisesRegex(ValueError, "track count"):
            verify.audio(path, "white", self.timeline)
        self.timeline["audio_index"] = 0
        with self.assertRaisesRegex(ValueError, "duration"):
            verify.audio(path, "white", self.timeline)
        self.timeline["duration"] = "8192/48000"
        self.assertEqual(verify.audio(path, "white", self.timeline)["samples"], 8192)

    @unittest.skipUnless(os.getenv("FILM_WORKER_TEST_MEDIA") == "1", "requires bundled FFmpeg")
    def test_resampling_rebuilds_audio_pts_after_source_tick_jump(self):
        from unittest.mock import patch
        from film_worker import settings

        path = self.root / "跳点.m4a"
        with av.open(str(path), "w") as output:
            stream = output.add_stream("aac", rate=44100)
            for n in range(52):
                frame = av.AudioFrame(format="fltp", layout="stereo", samples=1024)
                frame.sample_rate, frame.pts = 44100, n * 1024 + int(n >= 20)
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
        self.make()
        target = self.root / "同步.mp4"
        timeline = dict(self.timeline, audio_index=0, audio_offset="0")
        tool = settings.resolve_tools(settings.DEFAULTS)["ffmpeg"]
        with patch.dict(os.environ, FILM_WORKER_FFMPEG=tool):
            media.add_audio(self.files / verify.WHITE, target, timeline, path)
        media.check_audio_timing(target, timeline["duration"])
        self.assertEqual(verify.audio(target, "white", timeline)["samples"], 57600)
