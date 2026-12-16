"""Only verified, source-space observations may influence draft compilation."""
import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from film_worker import contact_checks, draft_review, media, motion_cache, preview_cache, production, shot_draft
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
                         'motion_facing', 'motion_observations', 'support_inversion', 'support_reach'):
                with self.subTest(name=name):
                    before = shot_draft.inputs_hash(self.stage), preview_cache.renderer_version()
                    (modules / (name + '.py')).write_text('updated')
                    self.assertNotEqual(before[0], shot_draft.inputs_hash(self.stage))
                    self.assertNotEqual(before[1], preview_cache.renderer_version())
                    self.assertEqual(inputs, motion_cache.identity(digest(self.source), [1], 3))
            (modules / 'motion_pose.py').write_text('revised inference')
            self.assertNotEqual(inputs, motion_cache.identity(digest(self.source), [1], 3))
