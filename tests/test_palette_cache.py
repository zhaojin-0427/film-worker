"""Palette changes invalidate new productions without changing frozen render identities."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from film_worker import batch, draft_review, media, production_palette, settings, visual_review
from film_worker.actor_guard import ACTOR_GEOMETRY
from film_worker.production import Production
from film_worker.protocol import digest
from film_worker.settings import atomic_json


class PaletteCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def worker(self, kind="prepare"):
        request = dict(assignment=dict(input_manifest=dict(kind=kind), input_manifest_sha256="a" * 64),
                       tools={"blender": "blender"}, environment=dict(render_backend="cpu"), paths={}, cpu_threads=1)
        worker = Production(self.root, request)
        worker.previous = None
        worker.count = 1
        worker.review_size = (32, 18)
        return worker

    def test_batch_identity_includes_palette_version(self):
        source = self.root / "sample.mp4"
        source.write_bytes(b"source")
        config = settings.validate_config(dict(motion_models=str(self.root), render_backend="cpu"))

        def assignment():
            return batch.job_request(source, self.root, config, {}, dict(backend="cpu", limits={}), {})["assignment"]

        current = assignment()
        with patch.object(production_palette, "PALETTE_VERSION", 1):
            prior = assignment()
        self.assertNotEqual(current["input_manifest"]["job_id"], prior["input_manifest"]["job_id"])
        self.assertNotEqual(current["input_manifest_sha256"], prior["input_manifest_sha256"])
        self.assertEqual(assignment(), current)

    def test_stale_preparation_and_pending_repair_cannot_skip_rebuild(self):
        worker = self.worker()
        worker.dual_role = True
        scene, meta = worker.stage / "scene.blend", worker.stage / "meta.jsonl"
        scene.write_bytes(b"scene")
        meta.write_bytes(b"metadata")
        key = worker.request["assignment"]["input_manifest_sha256"]
        prepared, repair = self.root / "prepared.json", self.root / "visual-repair.json"
        atomic_json(prepared, dict(input=key, scene=digest(scene), meta=digest(meta), environment=worker.env))
        issues = [dict(start=1, end=1, issue="颜色偏差")]
        atomic_json(repair, dict(input=key, round=1, issues=issues))
        with (patch.object(worker, "author_and_validate") as author, patch.object(worker, "accept_evidence"),
              patch.object(worker, "package_review"), patch.object(worker, "repair_visual") as fix,
              patch.object(worker, "preview_review", side_effect=[None, visual_review.RevisionNeeded(issues), None, None])):
            worker.create_review(None)
            author.assert_called_once()
            fix.assert_not_called()
            worker.create_review(None)
            fix.assert_called_once()
            worker.create_review(None)
            author.assert_called_once()
        for path in (prepared, repair):
            self.assertEqual(media.read_json(path)["palette_version"], production_palette.PALETTE_VERSION)

    def test_previous_attempt_cannot_restore_legacy_scene_and_actor_snapshot(self):
        worker = self.worker()
        worker.env["compatibility"] = {}
        prior = self.root / "prior"
        worker.previous_attempts = [prior]
        stage = prior / "scene"
        stage.mkdir(parents=True)
        scene, meta = stage / "scene.blend", stage / "meta.jsonl"
        scene.write_bytes(b"old scene")
        meta.write_bytes(b"old meta")
        atomic_json(stage / ACTOR_GEOMETRY, dict(schema_version=2, appearance={}))
        atomic_json(prior / "prepared.json", dict(input=worker.request["assignment"]["input_manifest_sha256"],
                    scene=digest(scene), meta=digest(meta), environment=worker.env))
        folder = prior / "review-cpu"
        tag = worker.render_tag(digest(scene), worker.review_size, "cpu")
        del tag["palette_version"]
        atomic_json(folder / "checkpoint.json", tag)
        Image.new("RGB", worker.review_size, "gray").save(media.frame_path(folder, 1))

        def rebuild(source, target, metadata, **kwargs):
            self.assertFalse(target.exists())
            self.assertFalse((worker.stage / ACTOR_GEOMETRY).exists())
            target.write_bytes(b"new scene")
            metadata.write_bytes(b"new meta")

        with (patch.object(worker, "author_and_validate", side_effect=rebuild) as author,
              patch.object(worker, "package_review")):
            worker.create_review(None)
            author.assert_called_once()
        self.assertEqual(scene.read_bytes(), b"old scene")

    def test_prepared_frame_is_replaced_once_but_frozen_render_tags_stay_compatible(self):
        worker = self.worker()
        scene = worker.stage / "scene.blend"
        scene.write_bytes(b"scene")
        size = worker.review_size
        old = dict(scene_sha256=digest(scene), dimensions=list(size), renderer="blender", blender=None,
                   count=1, backend="cpu")
        folder = self.root / "review-cpu"
        atomic_json(folder / "checkpoint.json", old)
        frame = media.frame_path(folder, 1)
        Image.new("RGB", size, "gray").save(frame)

        def render(*args, **kwargs):
            self.assertFalse(frame.exists())
            Image.new("RGB", size, "red").save(frame)

        with patch.object(worker, "run_tool", side_effect=render) as run:
            worker.render_locked(scene, size, "review")
            worker.render_locked(scene, size, "review")
            run.assert_called_once()
        for kind in ("revise", "finalize"):
            self.assertEqual(self.worker(kind).render_tag(digest(scene), size, "cpu"), old)

    def test_legacy_draft_movie_is_rejected_even_for_unchanged_scene_bytes(self):
        scene, movie = self.root / "scene.blend", self.root / draft_review.MOVIE
        scene.write_bytes(b"scene")
        movie.write_bytes(b"movie")
        stamp = dict(scene=digest(scene), movie=digest(movie), version=2)
        atomic_json(self.root / draft_review.STAMP, stamp)
        self.assertFalse(draft_review.current(self.root))
        atomic_json(self.root / draft_review.STAMP, dict(stamp, version=draft_review.REVIEW_VERSION))
        self.assertTrue(draft_review.current(self.root))
