"""Missing optional Blender counters must neither reject valid frames nor certify invalid ones."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from film_worker import draft_review, job_metrics, media, render_stats
from film_worker.production import Production


class RenderStatsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.counts = dict(rendered=1, reused=2, existing=0)

    def test_legacy_and_current_counts_and_locked_publication(self):
        render_stats.write_counts(self.root, self.counts)
        self.assertEqual(render_stats.read_counts(self.root, 3), self.counts)
        render_stats.write_counts(self.root, self.counts, stats_id='previous')
        for operation in ('write_text', 'replace'):
            with (self.subTest(operation=operation), self.assertLogs(level='WARNING'),
                  patch.object(Path, operation, side_effect=PermissionError('locked'))):
                render_stats.write_counts(self.root, self.counts, stats_id='new')
                self.assertIsNone(render_stats.read_counts(self.root, 3, stats_id='new'))
        self.assertEqual(render_stats.read_counts(self.root, 3, stats_id='previous'), self.counts)

    def test_invalid_missing_or_unreadable_counts_are_unknown(self):
        path = self.root / render_stats.FILE
        with self.assertLogs(level='WARNING'):
            self.assertIsNone(render_stats.read_counts(self.root, 3))
            path.write_text('{')
            self.assertIsNone(render_stats.read_counts(self.root, 3))
            for invalid in ([], {}, dict(self.counts, rendered=True), dict(self.counts, rendered=1.0),
                            dict(self.counts, rendered=4, reused=-1), dict(self.counts, existing=1, reused=1),
                            dict(self.counts, rendered=0, reused=3), dict(self.counts, rendered=2)):
                media.write_json(path, invalid)
                self.assertIsNone(render_stats.read_counts(self.root, 3), invalid)
            with patch.object(Path, 'read_bytes', side_effect=PermissionError('locked')):
                self.assertIsNone(render_stats.read_counts(self.root, 3))
        self.assertEqual(render_stats.preview_metrics({}, 3), dict(unknown_previews=3))
        self.assertEqual(render_stats.preview_metrics(dict(rendered_frames=1, reused_frames=2), 3),
                         dict(rendered_previews=1, reused_previews=2))

    def test_preview_counts_only_verified_cache_hits_and_still_requires_each_png(self):
        frames = self.root / 'intake/frames'
        frames.mkdir(parents=True)
        stage = self.root / 'scene'
        cache = stage / draft_review.CACHE
        cache.mkdir(parents=True)
        source = self.root / 'source.mp4'
        source.write_bytes(b'source')
        (stage / 'scene.blend').write_bytes(b'compiled')
        timeline = frames.parent / 'timeline.json'
        media.write_json(timeline, dict(pts=[0, 1, 2], fps='24', width=32, height=18, time_base='1/24',
                                        end=3, audio_index=None, source_sha256=media.intake.digest(source)))
        image = Image.new('RGB', (32, 18), 'blue')
        for n in (1, 2, 3):
            image.save(media.frame_path(frames, n))
        image.save(media.frame_path(cache, 1))
        previous = dict(png=[media.intake.digest(media.frame_path(cache, 1))], pairs=['old'] * 3)

        def blender(args, **kwargs):
            if '--draft' in args:
                out = Path(args[args.index('--') + 1])
                out.mkdir()
                image.save(media.frame_path(out, 2))
                if complete:
                    image.save(media.frame_path(out, 3))

        with (patch.object(draft_review.subprocess, 'run', side_effect=blender),
              patch.object(draft_review, 'cached_frames', return_value=previous),
              patch.object(draft_review, 'reusable_frames', return_value={1}),
              patch.object(draft_review, 'validate_encoded') as verify, self.assertLogs(level='WARNING')):
            def generate():
                draft_review.generate(stage, source, 'blender', 1, timeline_path=timeline, reuse_static=True)

            complete = False
            with self.assertRaises(FileNotFoundError):
                generate()
            self.assertFalse(draft_review.current(stage))
            complete = True
            generate()
            verify.assert_called_once()
        self.assertTrue(draft_review.current(stage))
        stamp = media.read_json(stage / draft_review.STAMP)
        self.assertNotIn('rendered_frames', stamp)
        self.assertEqual(render_stats.preview_metrics(stamp, 3), dict(unknown_previews=2, reused_previews=1))

    def test_resume_ignores_stale_final_counts_but_rejects_damaged_frames(self):
        request = dict(assignment=dict(input_manifest=dict(kind='prepare')), local_batch=True,
                       paths={}, tools=dict(blender='blender'), environment=dict(render_backend='cpu'), cpu_threads=1)
        worker = Production(self.root, request)
        worker.count = 3
        scene = worker.stage / 'scene.blend'
        scene.write_bytes(b'scene')
        size = (32, 18)
        image = Image.new('RGB', size, 'red')

        def render(name, command, *, frames, **kwargs):
            self.assertIn('--stats-id', command)
            image.save(media.frame_path(frames, 1))
            image.save(media.frame_path(frames, 2))
            last = media.frame_path(frames, 3)
            if bad:
                last.write_bytes(b'bad png')
            else:
                image.save(last)
            render_stats.write_counts(frames, dict(rendered=1, reused=0, existing=2), stats_id='old')

        with patch.object(worker, 'run_tool', side_effect=render):
            bad = True
            with self.assertRaisesRegex(ValueError, '第 3 帧'):
                worker.render_locked(scene, size, 'final')
            bad = False
            with self.assertLogs(level='WARNING'):
                worker.render_locked(scene, size, 'final')
        stats = job_metrics.snapshot(self.root)
        self.assertEqual((stats['unknown_final'], stats['existing_final']), (1, 2))
        self.assertNotIn('rendered_final', stats)
        self.assertNotIn('reused_final', stats)
        with patch.object(worker, 'run_tool', side_effect=AssertionError('should not re-render')):
            worker.render_locked(scene, size, 'final')
            self.assertEqual(job_metrics.snapshot(self.root), stats)
            (self.root / job_metrics.FILE).unlink()
            for _ in range(2):
                worker.render_locked(scene, size, 'final')
            self.assertEqual(job_metrics.snapshot(self.root)['existing_final'], 3)
            image.save(media.frame_path(self.root / 'final-cpu', 4))
            with self.assertRaisesRegex(ValueError, '编号帧数'):
                worker.render_locked(scene, size, 'final')
