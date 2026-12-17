"""Only verified, source-space observations may influence draft compilation."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import patch

from film_worker import (contact_checks, draft_review, media, motion_cache, preview_cache, production, shot_draft,
                         source_cadence)
from film_worker.motion_binding import load_observations
from film_worker.production_palette import PALETTE_VERSION
from film_worker.protocol import digest
from film_worker.settings import atomic_json


class MotionBindingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / 'source.mp4'
        self.source.write_bytes(b'source')
        request = dict(local_batch=True, motion_models='fixture', resources=str(self.root / 'resources'),
                       assignment=dict(input_manifest=dict(kind='prepare'), input_manifest_sha256='a' * 64),
                       tools={}, paths={}, environment={})
        self.worker = production.Production(self.root, request)
        self.worker.previous = None
        self.worker.count = 3
        self.timeline = dict(source_sha256=digest(self.source), pts=[0, 100, 240], time_base='1/1000',
                             width=1920, height=1080, display_size=[1280, 720])
        self.worker.timeline = self.timeline
        self.stage = self.worker.stage
        self.context = dict(candidates=[1], palette_version=PALETTE_VERSION, note='保留原镜头信息')
        self.path = self.stage / 'draft-context.json'
        atomic_json(self.path, self.context)
        self.rows = [dict(frame=i, pts=pts, people=[dict(id=1)] if i != 2 else [])
                     for i, pts in enumerate(self.timeline['pts'], 1)]
        self.motion = self.root / 'motion'
        self.motion.mkdir()
        self.inputs = motion_cache.identity(digest(self.source), [1], self.worker.count)
        self.write_motion(self.rows)

    def write_motion(self, rows, **fields):
        tracks = self.motion / 'tracks.jsonl'
        tracks.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        report = dict(source_sha256=digest(self.source), frame_count=3, width=1280, height=720, cuts=[1],
                      status='review', time_base='1/1000', track_count=1, tracks_sha256=digest(tracks),
                      models=self.inputs['weights'], evidence=[])
        atomic_json(self.motion / 'report.json', dict(report, **fields))
        files = {name: digest(self.motion / name) for name in ('report.json', 'tracks.jsonl')}
        atomic_json(self.root / 'motion-ready.json', dict(inputs=self.inputs, files=files))
        return dict(self.context, motion_fit=files)

    def test_verified_source_is_bound_once_and_preserves_gaps_and_display_coordinates(self):
        before = shot_draft.inputs_hash(self.stage)
        self.worker.prepare_motion(self.source)
        context = media.read_json(self.path)
        files = media.read_json(self.root / 'motion-ready.json')['files']
        self.assertEqual(context, dict(self.context, motion_fit=files))
        self.assertNotEqual(shot_draft.inputs_hash(self.stage), before)
        self.assertEqual(load_observations(self.stage, context, self.timeline), self.rows)
        with patch.object(production, 'atomic_json') as write, patch.object(self.worker, 'analyze_motion') as analyze:
            self.worker.prepare_motion(self.source)
            analyze.assert_not_called()
            write.assert_not_called()

    def test_first_analysis_and_restore_rebind_the_same_original_files(self):
        stamp = self.root / 'motion-ready.json'
        stamp.unlink()
        with patch.object(production.subprocess, 'run', return_value=CompletedProcess([], 0)) as child:
            self.worker.prepare_motion(self.source)
            files = media.read_json(stamp)['files']
            self.assertEqual(media.read_json(self.path)['motion_fit'], files)
            (self.motion / 'tracks.jsonl').unlink()
            self.worker.prepare_motion(self.source)
            child.assert_called_once()
            self.assertEqual(media.read_json(self.path)['motion_fit'], files)
            self.assertEqual(load_observations(self.stage, media.read_json(self.path), self.timeline), self.rows)

    def test_disabled_nonlocal_legacy_and_empty_analysis_clear_stale_binding(self):
        context = self.write_motion(self.rows)
        for local, models, palette in ((True, '', True), (False, 'fixture', True), (True, 'fixture', False)):
            with self.subTest(local=local, models=models, palette=palette):
                self.worker.request.update(local_batch=local, motion_models=models)
                atomic_json(self.path, dict(context, palette_version=PALETTE_VERSION if palette else None))
                self.worker.prepare_motion(self.source)
                self.assertNotIn('motion_fit', media.read_json(self.path))
        self.worker.request.update(local_batch=True, motion_models='fixture')
        atomic_json(self.path, context)
        empty = self.write_motion([dict(row, people=[]) for row in self.rows], track_count=0)
        self.worker.prepare_motion(self.source)
        self.assertEqual(media.read_json(self.path), self.context)
        self.assertEqual(load_observations(self.stage, empty, self.timeline), [])
        self.assertEqual(load_observations(self.stage, self.context, self.timeline), [])

    def test_invalid_analysis_cannot_leave_a_previous_binding(self):
        self.worker.prepare_motion(self.source)
        (self.motion / 'tracks.jsonl').write_bytes(b'incomplete')
        with (patch.object(production.subprocess, 'run', return_value=CompletedProcess([], 0)),
              self.assertRaisesRegex(ValueError, '动作分析未完成')):
            self.worker.prepare_motion(self.source)
        self.assertEqual(media.read_json(self.path), self.context)

    def luma_fixture(self):
        intake = self.root / 'intake'
        intake.mkdir()
        atomic_json(intake / 'probe.json', dict(streams=[
            dict(index=0, codec_type='video', disposition=dict(attached_pic=1)), dict(index=2, codec_type='video')]))
        atomic_json(self.stage / 'shot-plan.json', {'authored': True})
        y = b'\x45' * (160 * 90)
        uv = b'\x80' * (80 * 90)
        data = dict(source_sha256=digest(self.source), size=[160, 90], runs=[[1, 2]],
                    sha256=hashlib.sha256(y * 3).hexdigest())
        atomic_json(self.path, dict(self.write_motion(self.rows), cadence=data))
        return intake / 'source-luma.bin', ([0., 0., 0.], (y + uv) * 3, (160, 90)), y * 3

    def test_resumed_windows_compile_recovers_only_the_bound_luma(self):
        target, decoded, expected = self.luma_fixture()
        files = (self.path, self.stage / 'shot-plan.json', self.root / 'motion-ready.json',
                 self.motion / 'tracks.jsonl', self.motion / 'report.json')
        before = [digest(p) for p in files]
        with (patch.object(production, 'os', SimpleNamespace(name='nt')),
              patch.object(self.worker, 'draft_commands', return_value=([], [])),
              patch.object(self.worker, 'scene_slot', side_effect=RuntimeError('before Blender')),
              patch.object(self.worker, 'run_model') as model, patch.object(self.worker, 'analyze_motion') as analyze,
              patch.object(source_cadence, 'scan', return_value=decoded) as scan):
            for existing in (None, b'bad', b'\x00' * len(expected), expected):
                if existing is not None:
                    target.write_bytes(existing)
                scan.reset_mock()
                with self.assertRaisesRegex(RuntimeError, 'before Blender'):
                    self.worker.complete_draft(self.source, '')
                if existing == expected:
                    scan.assert_not_called()
                else:
                    scan.assert_called_once_with(self.source, 2, self.timeline)
                self.assertEqual(target.read_bytes(), expected)
                self.assertEqual([digest(p) for p in files], before)
            model.assert_not_called()
            analyze.assert_not_called()

    def test_new_windows_draft_uses_only_the_initial_scan(self):
        _, decoded, _ = self.luma_fixture()
        (self.stage / 'shot-plan.json').unlink()
        self.worker.recovery_at_start = dict(phase='codex', state='completed')
        with (patch.object(production, 'os', SimpleNamespace(name='nt')),
              patch.object(self.worker, 'author_prompt', return_value=''), patch.object(self.worker, 'accept_evidence'),
              patch.object(self.worker, 'draft_commands', return_value=([], [])),
              patch.object(self.worker, 'scene_slot', side_effect=RuntimeError('before Blender')),
              patch.object(self.worker, 'run_model') as model, patch.object(shot_draft, 'restore_luma') as restore,
              patch.object(source_cadence, 'scan', return_value=decoded) as scan):
            with self.assertRaisesRegex(RuntimeError, 'before Blender'):
                self.worker.author(self.source)
            scan.assert_called_once_with(self.source, 2, self.timeline)
            restore.assert_not_called()
            model.assert_not_called()

    def test_rescan_must_reproduce_the_original_bytes_before_replacement(self):
        target, decoded, _ = self.luma_fixture()
        target.write_bytes(b'old')
        _, raw, size = decoded
        for replacement in (None, ([], raw, (90, 160)), ([], raw[:-1], size), ([], b'0' + raw[1:], size)):
            with (patch.object(source_cadence, 'scan', return_value=replacement),
                  self.assertRaisesRegex(ValueError, '亮度帧')):
                shot_draft.restore_luma(self.stage, self.source, self.timeline)
            self.assertEqual(target.read_bytes(), b'old')
        with patch.object(source_cadence, 'scan') as scan, self.assertRaisesRegex(ValueError, '原片'):
            shot_draft.restore_luma(self.stage, self.source, dict(self.timeline, source_sha256='other'))
        scan.assert_not_called()

    def test_unbound_or_legacy_drafts_do_not_require_a_luma_scan(self):
        target, _, _ = self.luma_fixture()
        bound = media.read_json(self.path)
        with patch.object(source_cadence, 'scan') as scan:
            for context in (self.write_motion(self.rows), dict(bound, cadence={'runs': []}),
                            dict(bound, motion_fit=None), dict(bound, palette_version=None)):
                atomic_json(self.path, context)
                shot_draft.restore_luma(self.stage, self.source, self.timeline)
            atomic_json(self.path, bound)
            (self.stage / 'scene_details.py').touch()
            shot_draft.restore_luma(self.stage, self.source, self.timeline)
            scan.assert_not_called()
        self.assertFalse(target.exists())

    def test_prepared_resume_checks_binding_when_inputs_are_replaced_or_disabled(self):
        def prepare(source, scene, meta, **kwargs):
            self.worker.prepare_motion(source)
            for name in ('.author-review.json', '制作记录.md', draft_review.MOVIE, draft_review.STAMP,
                         production.ACTOR_GEOMETRY, contact_checks.REPORT, scene.name, meta.name):
                (self.stage / name).write_bytes(b'review evidence')

        with (patch.object(self.worker, 'author_and_validate', side_effect=prepare) as author,
              patch.object(self.worker, 'accept_evidence'), patch.object(self.worker, 'package_review')):
            self.worker.create_review(self.source)
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 1)
            changed = self.write_motion(self.rows, status='ok')
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 2)
            self.assertEqual(media.read_json(self.path), changed)
            self.worker.request['motion_models'] = ''
            self.worker.create_review(self.source)
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 3)
            self.assertEqual(media.read_json(self.path), self.context)

    def test_rejects_changed_bytes_or_rebound_reports_for_another_timeline(self):
        for name in ('tracks.jsonl', 'report.json'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, '摘要'):
                context = self.write_motion(self.rows)
                path = self.motion / name
                path.write_bytes(path.read_bytes() + b' ')
                load_observations(self.stage, context, self.timeline)
        for field, value in (('source_sha256', 'f' * 64), ('width', 1920), ('height', 1080), ('time_base', '1/24'),
                             ('frame_count', 4), ('tracks_sha256', '0' * 64), ('cuts', [1, 3]), ('status', 'degraded')):
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_observations(self.stage, self.write_motion(self.rows, **{field: value}), self.timeline)

    def test_rejects_rehashed_missing_duplicate_or_mistimed_frames(self):
        first, second, last = self.rows
        for rows in ([first, last], [first, second, last, last], [first, first, last],
                     [first, dict(second, pts=120), last], [dict(first, frame=True), second, last]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                load_observations(self.stage, self.write_motion(rows), self.timeline)

    def test_fit_code_invalidates_compile_and_preview_without_changing_inference(self):
        modules = self.root / 'scripts'
        modules.mkdir()
        for name in ('compile_shots', 'motion', 'motion_pose', 'motion_qc', 'motion_tracking'):
            (modules / (name + '.py')).write_text(name)
        with (patch.object(shot_draft, 'HERE', modules), patch.object(preview_cache, 'HERE', modules),
              patch.object(motion_cache, '__file__', str(modules / 'motion_cache.py'))):
            inputs = motion_cache.identity(digest(self.source), [1], 3)
            for name in ('motion_fit', 'motion_binding', 'motion_framing', 'motion_limb_fit', 'motion_pairing',
                         'motion_facing', 'motion_observations', 'support_inversion', 'support_reach',
                         'motion_body', 'motion_anchor', 'motion_cast_holds', 'motion_depth', 'motion_flight'):
                with self.subTest(name=name):
                    before = shot_draft.inputs_hash(self.stage), preview_cache.renderer_version()
                    (modules / (name + '.py')).write_text('updated')
                    self.assertNotEqual(before[0], shot_draft.inputs_hash(self.stage))
                    self.assertNotEqual(before[1], preview_cache.renderer_version())
                    self.assertEqual(inputs, motion_cache.identity(digest(self.source), [1], 3))
            (modules / 'motion_pose.py').write_text('revised inference')
            self.assertNotEqual(inputs, motion_cache.identity(digest(self.source), [1], 3))
