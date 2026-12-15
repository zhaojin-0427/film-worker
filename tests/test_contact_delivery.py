"""Contact and self-review gates must hold before rendering, publishing and reusing local work."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from film_worker import (batch, bundles, contact_checks as contacts, draft_review, job_metrics, media, shot_draft,
                         visual_plan)
from film_worker.engineering_checks import EngineeringValidationError
from film_worker.actor_guard import ACTOR_GEOMETRY
from film_worker.protocol import digest
from film_worker.rig_checks import PARENT, SNAPSHOT
from film_worker.settings import atomic_json


def hit(frame, depth=.03, *, severe=True):
    return dict(frame=frame, a='shin.L', b='shin.R', penetration_m=depth, severe=severe)


def measurements(rows):
    return dict(frames=4, contacts=rows, collision_frames=len({row['frame'] for row in rows}),
                severe_frames=len({row['frame'] for row in rows if row['severe']}),
                max_penetration_m=max((row['penetration_m'] for row in rows), default=0))


def report_for(source, scene, residual=()):
    body = dict(corrected_numbers=[1, 2, 3], before=measurements([hit(1), hit(2, .05), hit(3)]),
                after=measurements(list(residual)))
    support = dict(corrected_numbers=[2, 4], before=measurements([hit(2), hit(4)]), after=measurements([]))
    actor = dict(name='A', start=1, end=4, body=body, support=support)
    return contacts.summarize(dict(version=contacts.VERSION, frames=4, source_sha256=digest(source),
                                   prepared=digest(scene), verified=True, actors=[actor]))


class ContactDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / '原片.mp4'
        self.source.write_bytes(b'movie')
        profile = dict(codex_model='gpt-6.3-astra', reasoning_effort='xhigh')
        request = dict(local_batch=True, environment=dict(profile, render_backend='cpu'), production=profile,
                       assignment=dict(input_manifest=dict(kind='prepare', job_id='demo'), input_manifest_sha256='d' * 64),
                       paths=dict(source_video=str(self.source)), resources=str(self.root / 'resources'),
                       tools=dict(blender='blender', ffmpeg='ffmpeg', ffprobe='ffprobe'), cpu_threads=1, render_slots=1)
        self.worker = batch.LocalProduction(self.root, request)
        self.worker.count, self.worker.final_size = 4, (160, 90)
        self.worker.timeline = dict(source_sha256=digest(self.source), pts=[0, 1, 2, 3])
        self.worker.previous = None
        self.worker.progress = Mock()
        self.stage = self.worker.stage
        self.scene, self.meta = self.stage / 'scene.blend', self.stage / 'meta.jsonl'
        self.scene.write_bytes(b'prepared scene')
        atomic_json(self.stage / ACTOR_GEOMETRY, {'schema_version': 2})
        self.meta.write_text('{"start_frame":1,"end_frame":4,"description":"actor"}\n')
        self.report = self.stage / contacts.REPORT
        self.plan = self.stage / 'shot-plan.json'
        atomic_json(self.plan, {'version': 0})
        self.issue = dict(start=2, end=3, issue='左小腿穿过地板')

    def test_model_timing_separates_repairs_from_authoring_and_self_review(self):
        with patch.object(self.worker, 'author_segment'):
            for name in ('codex', 'codex-repair', 'codex-self-review', 'codex-visual-repair'):
                self.worker.run_model('prompt', name)
        stats = job_metrics.snapshot(self.root)
        self.assertEqual(stats['repairs'], 2)
        self.assertEqual(set(stats['seconds']), {'author', 'engineering_repair', 'visual_repair', 'self_review'})

    def test_counts_frames_once_and_separates_disjoint_ranges(self):
        report = report_for(self.source, self.scene, [hit(1), hit(2, .07), hit(4)])
        self.assertEqual(report['summary'], dict(actors=1, corrected_frames=4, before_frames=4,
                                                after_frames=3, severe_ranges=2))
        self.assertEqual(report['focus_frames'], [2, 4])
        self.assertEqual([(r['start'], r['end']) for r in report['unresolved']], [(1, 2), (4, 4)])
        self.assertIn('7.00 cm', report['unresolved'][0]['issue'])
        minor = report_for(self.source, self.scene, [hit(1, .001, severe=False)])
        self.assertEqual(contacts.check(minor, 4, digest(self.source), scene=self.scene)['severe_ranges'], 0)

    def test_handoff_rejects_missing_measurements_and_unreported_separation(self):
        report = report_for(self.source, self.scene)
        report['actors'][0]['objects'] = dict(actor='A', item='card')
        row = dict(actor='A', object='card', side='L', start=1, end=4,
                   before_m=[.2] * 4, after_m=[0, .03, 0, 0])
        report['handoffs'] = [row]
        contacts.summarize(report)
        self.assertEqual(contacts.check(report, 4, digest(self.source))['after_frames'], 0)
        for invalid in ([0] * 3, [False] * 4, [-1] * 4, [float('nan')] * 4, None, '1234'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, '距离复检不完整'):
                contacts.check(dict(report, handoffs=[dict(row, after_m=invalid)]), 4, digest(self.source))
        row['after_m'] = [.032, .05, 0, .08]
        with self.assertRaisesRegex(ValueError, '接触检测未通过'):
            contacts.check(report, 4, digest(self.source))
        contacts.summarize(report)
        self.assertEqual([(r['start'], r['end']) for r in report['unresolved']], [(1, 2), (4, 4)])
        self.assertIn('F2 最大间距 5.00 cm', report['unresolved'][0]['issue'])
        self.assertEqual(report['summary']['after_frames'], 3)

    def test_reopening_project_measures_handoff_instead_of_using_compiler_gaps(self):
        report = report_for(self.source, self.scene)
        report.update(compiled=digest(self.scene), verified=False, handoffs=[dict(
            actor='A', object='card', side='L', start=3, end=4, before_m=[.23, .21], after_m=[0, 0])])
        report['actors'][0].update(objects={'actor': 'A', 'prop': 'card'}, settings=None)
        scene = SimpleNamespace(objects={'A': object(), 'card': object()})
        cast = {'A': {'root': scene.objects['A']}}
        modules = dict(contact_solver=SimpleNamespace(audit_actor=Mock(return_value=measurements([]))),
                       contact_support=SimpleNamespace(audit_support=Mock(return_value=measurements([]))),
                       rig_delivery=SimpleNamespace(find_actors=lambda _: cast))
        atomic_json(self.report, report)

        def measure(current, rows, actors, field):
            self.assertEqual((current, actors, field), (scene, cast, 'after_m'))
            rows[0][field] = [0, .06]

        with patch.dict(sys.modules, modules), patch.object(contacts, '_measure_handoffs', side_effect=measure):
            result = contacts.recheck(scene, self.report, self.scene, self.worker.timeline)
        self.assertEqual(result['unresolved'][0]['start'], 4)
        with self.assertRaisesRegex(ValueError, '接触检测未通过'):
            contacts.check(result, 4, digest(self.source))

    def test_saved_project_recheck_requires_matching_source_project_and_complete_cast(self):
        report = report_for(self.source, self.scene)
        report.update(compiled=digest(self.scene), verified=False)
        report['actors'][0].update(objects={'actor': 'A'}, settings=None)
        scene = SimpleNamespace(objects={'A': object()})
        cast = {'A': {'root': scene.objects['A']}}
        body = Mock(return_value=measurements([]))
        support = Mock(return_value=measurements([hit(3)]))
        modules = dict(contact_solver=SimpleNamespace(audit_actor=body),
                       contact_support=SimpleNamespace(audit_support=support),
                       rig_delivery=SimpleNamespace(find_actors=lambda _: cast))
        with patch.dict(sys.modules, modules):
            for field, value in [('compiled', '0' * 64), ('source_sha256', '0' * 64), ('frames', 5), ('actors', [])]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    atomic_json(self.report, dict(report, **{field: value}))
                    contacts.recheck(scene, self.report, self.scene, self.worker.timeline)
            atomic_json(self.report, report)
            result = contacts.recheck(scene, self.report, self.scene, self.worker.timeline)
        body.assert_called_once_with(scene, cast['A'], 1, 4)
        support.assert_called_once_with(scene, cast['A'], 1, 4, objects={'actor': scene.objects['A']}, support=None)
        self.assertTrue(result['verified'])
        self.assertEqual(result['unresolved'][0]['start'], 3)
        with self.assertRaisesRegex(ValueError, '穿模'):
            contacts.check(result, 4, digest(self.source))

    def test_no_formal_render_when_contact_report_is_absent_unverified_stale_or_severe(self):
        valid = report_for(self.source, self.scene)
        incomplete = report_for(self.source, self.scene)
        incomplete['actors'][0]['support']['after']['frames'] = 3
        hidden = report_for(self.source, self.scene, [hit(2)])
        hidden['unresolved'] = []
        hidden['actors'][0]['body']['after']['severe_frames'] = 0
        cases = [None, dict(valid, verified=False), dict(valid, prepared='0' * 64),
                 dict(valid, source_sha256='0' * 64), dict(valid, summary={}), incomplete, hidden]
        with patch.object(self.worker, 'render', side_effect=AssertionError('render reached')) as render:
            for case in cases:
                with self.subTest(case=case), self.assertRaises((ValueError, FileNotFoundError)):
                    if case is not None:
                        atomic_json(self.report, case)
                    self.worker.package_review(self.scene, self.meta)
            render.assert_not_called()
            atomic_json(self.report, valid)
            with self.assertRaisesRegex(AssertionError, 'render reached'):
                self.worker.package_review(self.scene, self.meta)
            render.assert_called_once_with(self.scene, self.worker.final_size, 'final')

    def test_prepared_job_rechecks_shot_plan_and_contact_report_after_cache_hit(self):
        evidence = ['.author-review.json', '制作记录.md', draft_review.MOVIE, draft_review.STAMP, ACTOR_GEOMETRY]

        def prepare(*args, **kwargs):
            atomic_json(self.report, report_for(self.source, self.scene))
            for name in evidence:
                (self.stage / name).write_bytes(b'fixture')

        with (patch.object(self.worker, 'author_and_validate', side_effect=prepare) as author,
              patch.object(self.worker, 'package_review')):
            self.worker.create_review(self.source)
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 1)
            atomic_json(self.plan, {'version': 1})
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 2)
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 2)
            self.report.write_bytes(self.report.read_bytes() + b' ')
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 3)
            self.report.unlink()
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 4)
            prepared = media.read_json(self.root / 'prepared.json')
            self.assertEqual(prepared['draft_inputs'], shot_draft.inputs_hash(self.stage))
            self.assertEqual(prepared['contacts'], digest(self.report))
            self.assertEqual(prepared['contact_version'], contacts.VERSION)
            for index, name in enumerate(evidence, 5):
                (self.stage / name).unlink()
                self.worker.create_review(self.source)
                self.assertEqual(author.call_count, index)
            (self.stage / '制作记录.md').write_bytes(b'overwritten')
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 10)
            (self.stage / ACTOR_GEOMETRY).write_bytes(b'updated')
            self.worker.create_review(self.source)
            self.assertEqual(author.call_count, 11)

    def package(self, version, *, contact_report=None, declare=True, record=None):
        """Rebuild every digest to exercise semantic checks independent of zip integrity."""
        files, archive = self.root / 'fixture', self.worker.output / 'delivery.zip'
        for name in ('white_model/white.mp4', 'comparison/comparison.mp4', 'meta/video-technical.jsonl',
                     'model_3d/scene.blend', 'meta/motion/report.json'):
            path = files / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        parts = {tag: 'A · ' + tag if parent else 'A' for tag, parent in PARENT.items()}
        rig = dict(verified=True, armatures=1, actors=[dict(name='A', armature='armature', bones=11, parts=parts)],
                   frames=4, bones_per_actor=11, bones_checked=11, objects_checked=12, max_matrix_error=0, tolerance=.0001)
        atomic_json(files / 'meta/rig.json', rig)
        atomic_json(files / 'meta/timeline.json', self.worker.timeline)
        if version >= 2:
            atomic_json(files / SNAPSHOT, dict(schema_version=2, geometry={v: [] for k, v in parts.items() if k != 'root'}))
        report = dict(schema_version=version, type='local_batch', job_id='demo', frame_count=4,
                      source_sha256=digest(self.source))
        if declare:
            report['contact_version'] = contact_report['version'] if contact_report else contacts.VERSION
        target = files / 'meta/制作记录.md'
        if record:
            target.write_bytes(record.read_bytes())
        else:
            target.unlink(missing_ok=True)
        if contact_report is not None:
            contact_report.setdefault('rigged', digest(files / 'model_3d/scene.blend'))
            atomic_json(files / 'meta' / contacts.REPORT, contact_report)
        bundles.build(files, report, archive)
        atomic_json(self.root / 'request.json', self.worker.request)
        return dict(report=report, sha256=digest(archive))

    def reviewed_residual(self):
        report = report_for(self.source, self.scene, [hit(3)])
        report.update(compiled=digest(self.scene), visibility=dict(risk_frames=[3], offscreen_frames=[]))
        atomic_json(self.report, dict(report, verified=False))
        movie, record = self.stage / draft_review.MOVIE, self.stage / '制作记录.md'
        movie.write_bytes(b'comparison')
        record.write_text('F1 至 F4 全片核对，F3 遮挡无法确认。', encoding='utf-8')
        evidence = dict(review_version=contacts.REVIEW_VERSION, frame_count=4, verdict='pass',
                        source=digest(self.source), scene=digest(self.scene), contacts=digest(self.report),
                        movie=digest(movie), record=digest(record))
        atomic_json(self.stage / '.author-review.json', evidence)
        return report, record, evidence

    def test_matching_review_covers_residual_through_render_publish_and_reuse(self):
        report, record, _ = self.reviewed_residual()
        contacts.attach_review(report, self.report)
        atomic_json(self.report, report)
        with (patch.object(self.worker, 'render', side_effect=AssertionError('render reached')),
              self.assertRaisesRegex(AssertionError, 'render reached')):
            self.worker.package_review(self.scene, self.meta)
        result = self.package(3, contact_report=report, record=record)
        dest = self.root / 'published'
        batch.deliver(self.root, dest, result)
        self.assertTrue(batch.completed(dest, 'demo'))

    def test_stale_review_block_and_changed_measurement_cannot_approve_risk(self):
        report, record, evidence = self.reviewed_residual()
        receipt = self.stage / '.author-review.json'
        for key in evidence:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, '全片自检记录'):
                atomic_json(receipt, dict(evidence, **{key: 'block' if key == 'verdict' else 'b' * 64}))
                contacts.attach_review(report, self.report)
        atomic_json(receipt, evidence)
        contacts.attach_review(report, self.report)
        for changed in (dict(report, visual_review=dict(report['visual_review'], verdict='block')),
                        dict(report, visual_review=dict(report['visual_review'], contacts='0' * 64)),
                        dict(report, version=1), dict(report, visibility={'risk_frames': []})):
            with self.assertRaisesRegex(ValueError, '全片自检记录'):
                contacts.check(changed, 4, digest(self.source), scene=self.scene, record=record)
        result = self.package(3, contact_report=report)
        with self.assertRaisesRegex(ValueError, '制作记录'):
            batch.deliver(self.root, self.root / 'bad-package', result)
        report['actors'][0]['body']['after'] = measurements([hit(4)])
        contacts.summarize(report)
        with self.assertRaisesRegex(ValueError, '全片自检记录'):
            contacts.check(report, 4, digest(self.source), record=record)

    def test_clean_legacy_contact_report_reusable_but_never_approves_residuals(self):
        report = dict(report_for(self.source, self.scene), version=1)
        result = self.package(3, contact_report=report)
        batch.deliver(self.root, self.root / 'legacy', result)
        self.assertTrue(batch.completed(self.root / 'legacy', 'demo'))
        report = dict(report_for(self.source, self.scene, [hit(3)]), version=1)
        with self.assertRaisesRegex(ValueError, '全片自检记录'):
            contacts.check(report, 4, digest(self.source))

    def test_historical_packages_remain_reusable_and_current_packages_require_contacts(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                report = report_for(self.source, self.scene) if version == 3 else None
                result = self.package(version, contact_report=report, declare=version == 3)
                dest = self.root / f'published-{version}'
                batch.deliver(self.root, dest, result)
                self.assertTrue(batch.completed(dest, 'demo'))
        (dest / 'files/meta' / contacts.REPORT).write_bytes(b'changed')
        with self.assertRaises(ValueError):
            batch.completed(dest, 'demo')

    def test_invalid_current_packages_are_isolated_before_publication(self):
        dest = self.root / 'published'
        valid = report_for(self.source, self.scene)
        wrong_actor = report_for(self.source, self.scene)
        wrong_actor['actors'][0]['name'] = 'unrelated'
        for report, declare in [(None, False), (None, True), (dict(valid, rigged='0' * 64), True),
                                (wrong_actor, True), (report_for(self.source, self.scene, [hit(3)]), True)]:
            with self.subTest(report=report):
                result = self.package(3, contact_report=report, declare=declare)
                with self.assertRaisesRegex(ValueError, '接触|穿模'):
                    batch.deliver(self.root, dest, result)
                self.assertFalse(dest.exists())

    def draft(self, *, residual=False, measured=False):
        """Use real draft receipts and invalidation. Fake only Blender, encoding and model I/O."""
        calls = []
        self.receipt = self.stage / '.author-review.json'
        self.block = self.root / 'quality-blocked.json'

        def tool(name, command, **options):
            if name == 'compile-draft':
                self.scene.write_bytes(self.plan.read_bytes())
                (self.stage / '.draft-inputs').write_text(shot_draft.inputs_hash(self.stage))
                issues = [self.issue] if measured else []
                atomic_json(self.report, dict(version=contacts.VERSION, compiled=digest(self.scene), unresolved=issues))
            else:
                self.assertEqual(name, 'draft-review')
                self.assertIn('--reuse-static', command)
                movie = self.stage / draft_review.MOVIE
                movie.write_bytes(self.scene.read_bytes())
                atomic_json(self.stage / draft_review.STAMP,
                            dict(version=draft_review.REVIEW_VERSION, movie=digest(movie), scene=digest(self.scene),
                                 rendered_frames=2, reused_frames=2))

        def answer(prompt, phase, **kwargs):
            self.assertTrue(kwargs['context_hash'])
            calls.append(phase)
            self.assertEqual(phase, 'codex-self-review')
            self.assertIn('本轮只复核', prompt)
            if residual and not media.read_json(self.plan)['version']:
                raise visual_plan.SelfReviewBlocked([self.issue])
            with (self.stage / '制作记录.md').open('a', encoding='utf-8') as log:
                log.write('核对 F1 至 F4\n')

        self.enterContext(patch.object(self.worker, 'run_tool', side_effect=tool))
        self.enterContext(patch.object(self.worker, 'run_model', side_effect=answer))
        return calls

    def test_one_local_review_and_no_repeat_after_resume(self):
        calls = self.draft()
        self.worker.complete_draft(self.source, '')
        self.assertEqual(calls, ['codex-self-review'])
        self.assertEqual(media.read_json(self.receipt)['scene'], digest(self.scene))
        self.assertFalse(self.block.exists())
        metrics = job_metrics.snapshot(self.root)
        self.assertEqual((metrics['previews'], metrics['rendered_previews'], metrics['reused_previews']), (1, 2, 2))
        self.worker.run_tool.reset_mock()
        self.worker.complete_draft(self.source, '')
        self.worker.run_tool.assert_not_called()
        self.assertEqual(len(calls), 1)

    def test_visual_block_stays_isolated_until_input_changes(self):
        calls = self.draft(residual=True)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, '隔离'):
                self.worker.complete_draft(self.source, '')
        self.assertEqual(calls, ['codex-self-review'])
        self.assertEqual(media.read_json(self.block)['issues'], [self.issue])
        self.assertFalse(self.receipt.exists())
        atomic_json(self.plan, {'version': 1})
        self.worker.complete_draft(self.source, '')
        self.assertEqual(len(calls), 2)
        self.assertTrue(self.receipt.is_file())
        self.assertFalse(self.block.exists())

    def test_retry_at_final_review_does_not_start_new_preview_or_edit(self):
        self.draft()
        answer = self.worker.run_model.side_effect
        self.worker.run_model.side_effect = RuntimeError('分段超时')
        with self.assertRaisesRegex(RuntimeError, '分段超时'):
            self.worker.complete_draft(self.source, '')
        self.assertFalse(self.block.exists())
        self.assertEqual(job_metrics.snapshot(self.root)['repairs'], 0)
        self.worker.run_model.side_effect = answer
        self.worker.run_model.reset_mock()
        self.worker.run_tool.reset_mock()
        self.worker.complete_draft(self.source, '')
        self.assertIn('本轮只复核', self.worker.run_model.call_args_list[0].args[0])
        self.assertEqual(self.worker.run_model.call_count, 1)
        self.worker.run_tool.assert_not_called()
        self.assertTrue(self.receipt.is_file())

    def test_measured_issue_reaches_one_preview_and_one_visual_verdict(self):
        calls = self.draft(measured=True)
        for _ in range(2):
            self.worker.complete_draft(self.source, '')
        self.assertEqual(calls, ['codex-self-review'])
        self.assertEqual(self.worker.run_tool.call_count, 2)
        self.assertEqual(job_metrics.snapshot(self.root)['previews'], 1)
        self.assertEqual(job_metrics.snapshot(self.root)['self_review_rounds'], 1)
        self.assertFalse(self.block.exists())
        self.assertEqual(media.read_json(self.receipt)['verdict'], 'pass')

    def test_measured_visible_defect_still_blocks_without_extra_attempt(self):
        calls = self.draft(measured=True, residual=True)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, '隔离.*左小腿'):
                self.worker.complete_draft(self.source, '')
        self.assertEqual(calls, ['codex-self-review'])
        self.assertEqual(media.read_json(self.block)['issues'], [self.issue])
        self.assertFalse(self.receipt.exists())

    def test_read_only_pass_requires_fresh_notes_and_unchanged_inputs(self):
        self.draft()
        answer = self.worker.run_model.side_effect
        (self.stage / '制作记录.md').write_text('只有制作记录', encoding='utf-8')
        self.worker.run_model.side_effect = None
        with self.assertRaisesRegex(ValueError, '本次自检记录'):
            self.worker.complete_draft(self.source, '')
        self.assertFalse(self.receipt.exists())
        atomic_json(self.plan, {'version': 1})

        def edit(*args, **kwargs):
            answer(*args, **kwargs)
            atomic_json(self.plan, {'version': 2})

        self.worker.run_model.side_effect = edit
        with self.assertRaisesRegex(ValueError, '工程或对比片已变化'):
            self.worker.complete_draft(self.source, '')
        self.assertFalse(self.receipt.exists())
        self.assertEqual(self.worker.run_model.call_count, 2)

    def test_final_validation_failure_cannot_restart_authoring(self):
        with (patch.object(self.worker, 'author') as author,
              patch.object(self.worker, 'validate_scene', side_effect=EngineeringValidationError('保存后穿模')),
              self.assertRaisesRegex(ValueError, '工程复检未通过.*保存后穿模')):
            self.worker.create_review(self.source)
        author.assert_called_once_with(self.source)
        self.assertFalse((self.root / 'quality-blocked.json').exists())
        self.assertFalse((self.stage / '.engineering-repair-attempted').exists())

    def test_invalid_visual_patch_has_no_verdict_or_engineering_retry(self):
        self.worker.request['model_slots'] = 1
        self.worker.timeline.update(display_size=[160, 90], time_base='1/24', end=4, fps='24', audio_index=None)
        atomic_json(self.stage / 'draft-context.json', {'candidates': [1]})
        shot = dict(start=1, end=4, description='演员', camera=[dict(f=1)], tracks={'A': [dict(f=1)]})
        plan = dict(objects={'A': dict(kind='actor')}, shots=[shot])
        atomic_json(self.plan, plan)
        (self.stage / '.draft-inputs').write_text(shot_draft.inputs_hash(self.stage))
        atomic_json(self.report, dict(version=contacts.VERSION, compiled=digest(self.scene), unresolved=[]))
        movie = self.stage / draft_review.MOVIE
        media.encode_images(movie, self.worker.timeline, (160, 180),
                            lambda n: Image.new('RGB', (160, 180), (n * 20, 0, 0)), preview=True)
        atomic_json(self.stage / draft_review.STAMP,
                    dict(version=draft_review.REVIEW_VERSION, scene=digest(self.scene), movie=digest(movie)))

        def review(prompt, phase, **kwargs):
            return visual_plan.author(self.worker, phase, prompt)

        invalid = dict(action='patch', notes='修改', changes={'A': [dict(f=2, rot=[0, 0, 1])]})
        with (patch.object(self.worker, 'author_prompt', return_value=''),
              patch.object(self.worker, 'run_model', side_effect=review),
              patch.object(self.worker, 'run_tool', side_effect=AssertionError('unexpected Blender call')),
              patch.object(visual_plan, 'motion_context', return_value=''),
              patch.object(visual_plan, 'invoke', return_value=invalid) as invoke,
              self.assertRaisesRegex(ValueError, '自检记录未完成.*只接受 pass')):
            self.worker.create_review(self.source)
        self.assertEqual([call.args[1] for call in invoke.call_args_list], ['codex-self-review-00001-00004'])
        self.assertFalse((self.root / 'quality-blocked.json').exists())
        self.assertEqual(media.read_json(self.plan), plan)
        self.assertFalse((self.stage / '.engineering-repair-attempted').exists())
        self.assertFalse((self.stage / '.author-review.json').exists())
        self.assertFalse((self.root / 'prepared.json').exists())
