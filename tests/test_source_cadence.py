"""Source-frame similarity must preserve transitions even in a static close-up."""
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from film_worker import motion_binding, shot_draft, source_cadence, visual_plan


class CadenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.intake, self.stage = self.root / 'intake', self.root / 'scene'
        self.intake.mkdir()
        self.stage.mkdir()
        self.frame = b'\x85' * (160 * 90) + b'\x80' * (80 * 90)
        self.size = 160, 90
        self.timeline = dict(display_size=[1280, 720], pts=[0, 30, 60, 90], source_sha256='c' * 64)
        self.rows = [dict(frame=n, shot=1, people=[]) for n in range(1, 5)]

    def test_luma_chroma_small_motion_or_cut_prevent_freezing(self):
        for i, values in ((87, b'\x40'), (160 * 90 + 20, b'\x60'), (0, b'\x92' * 180), (0, b'\x86' * 12000)):
            b = bytearray(self.frame)
            b[i:i + len(values)] = values
            runs, planes = source_cadence.measure(self.frame * 2 + b * 2, self.size, 4, set())
            self.assertEqual(runs, [[1, 2], [3, 4]])
            self.assertEqual(planes[:14400], self.frame[:14400])
        self.assertEqual(source_cadence.measure(self.frame * 4, self.size, 4, {2, 4})[0], [[2, 3]])
        self.assertIsNone(source_cadence.measure(self.frame * 3, self.size, 4, {}))

    def test_no_repeats_or_single_hold_do_not_require_secondary_files(self):
        record = source_cadence.record(self.frame * 4, self.size, self.timeline, {1}, self.intake)
        self.assertEqual(record['runs'], [[1, 4]])
        self.assertFalse(list(self.intake.iterdir()))
        self.rows[-1]['shot'] = 2
        motion_binding.bind_cadence(self.stage, self.rows, record, self.timeline)
        self.assertEqual([r['repeat_previous'] for r in self.rows], [False, True, True, False])
        for change in (dict(source_sha256='b'), dict(runs=[[0, 1]]), dict(runs=[[1, 3], [3, 4]])):
            with self.assertRaises(ValueError):
                motion_binding.bind_cadence(self.stage, self.rows, dict(record, **change), self.timeline)

    def test_subtle_local_motion_does_not_accumulate_into_a_false_hold(self):
        def level(n):
            pixels = bytearray(self.frame)
            for y in range(5):
                pixels[y * 160:y * 160 + 5] = bytes([133 + 2 * n]) * 5
            return bytes(pixels)

        # The moving patch passes all adjacent-frame thresholds. Across
        # several frames the change is clear. A cut starts fresh evidence.
        raw = b''.join(level(i) for i in range(8)) + self.frame * 3
        self.assertEqual(source_cadence.measure(raw, self.size, 11, {9})[0], [[9, 11]])

    def test_luma_digest_and_geometry_are_bound_to_the_source(self):
        record = source_cadence.record(self.frame * 4, self.size, self.timeline, {1, 3}, self.intake)
        if find_spec('numpy'):
            motion_binding.bind_cadence(self.stage, self.rows, record, self.timeline)
            self.assertEqual(self.rows[0]['luma'].shape, (90, 160))
            self.assertFalse(self.rows[1]['luma'].flags.writeable)
        path = self.intake / 'source-luma.bin'
        for change in (dict(size=[160, 10]), dict(sha256='a')):
            with self.assertRaises(ValueError):
                motion_binding.bind_cadence(self.stage, self.rows, dict(record, **change), self.timeline)
        path.write_bytes(b'\0' * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, '摘要'):
            motion_binding.bind_cadence(self.stage, self.rows, record, self.timeline)

    def test_failed_extra_scan_preserves_existing_cut_detection(self):
        legacy = SimpleNamespace(returncode=0, stdout='frame:0\nlavfi.scd.score=0.0\nframe:1\nlavfi.scd.score=13.4')
        context = {}
        with patch.object(source_cadence, 'scan', return_value=None), patch.object(shot_draft.subprocess, 'run',
                                                                                  return_value=legacy):
            starts, _ = shot_draft.detect('movie', dict(streams=[dict(index=0, codec_type='video')]), 2,
                                          self.intake, timeline=self.timeline, context=context)
        self.assertEqual(starts, [1, 2])
        self.assertFalse(context)

    def test_first_action_prompt_includes_only_holds_inside_the_segment(self):
        motion = self.root / 'motion'
        motion.mkdir()
        (motion / 'tracks.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        (motion / 'report.json').write_text('{}')
        context = dict(cadence=dict(source_sha256=self.timeline['source_sha256'], runs=[[1, 2], [3, 4]]))
        (self.stage / 'draft-context.json').write_text(json.dumps(context))
        worker = SimpleNamespace(root=self.root, timeline=self.timeline, count=4)
        self.assertEqual(json.loads(visual_plan.motion_context(worker, [2, 3, 4]))['holds'], [[3, 4]])
        self.assertEqual(json.loads(visual_plan.motion_context(worker))['holds'], [[1, 2], [3, 4]])

    def test_holds_are_clipped_at_authoring_boundaries_and_missing_frames(self):
        motion = self.root / 'motion'
        motion.mkdir()
        rows = [dict(frame=n, shot=1, people=[]) for n in range(1, 225)]
        (motion / 'tracks.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (motion / 'report.json').write_text('{}')
        context = dict(cadence=dict(source_sha256=self.timeline['source_sha256'], runs=[[110, 115]]))
        (self.stage / 'draft-context.json').write_text(json.dumps(context))
        worker = SimpleNamespace(root=self.root, timeline=self.timeline, count=224)
        for visible, expected in [(range(1, 115), [[110, 114]]), (range(111, 225), [[111, 115]]),
                                  ([110, 111, 113, 114, 115], [[110, 111], [113, 115]])]:
            self.assertEqual(json.loads(visual_plan.motion_context(worker, visible))['holds'], expected)

    @unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires FFmpeg')
    def test_single_ffmpeg_pass_collects_scores_and_planes_in_a_chinese_path(self):
        from film_worker.media import ffmpeg
        from PIL import Image
        for f, level in enumerate((30, 30, 200, 200), 1):
            Image.new('RGB', (48, 32), (level,) * 3).save(self.root / f'{f}.png')
        source = self.root / '翻腾 画格.mkv'
        ffmpeg('-i', self.root / '%d.png', '-vcodec', 'ffv1', source)
        scores, pixels, size = source_cadence.scan(source, 0, dict(self.timeline, display_size=[48, 32]))
        self.assertEqual(len(scores), 4)
        self.assertEqual(size, (160, 106))
        self.assertEqual(source_cadence.measure(pixels, size, 4, set())[0], [[1, 2], [3, 4]])
