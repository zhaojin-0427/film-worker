"""Exercise local motion reuse with real reports and evidence files, without running inference."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from film_worker import contact_checks, job_metrics, media, motion_cache, production
from film_worker.protocol import digest
from film_worker.settings import atomic_json, object_hash


class MotionReuseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / '原片.mp4'
        self.source.write_bytes(b'motion fixture')
        self.inputs = motion_cache.identity(digest(self.source), [1, 3], 4)
        self.cache = self.root / 'motion-cache'
        self.folder = self.root / 'analysis'
        self.entry = self.cache / object_hash(self.inputs)
        self.evidence = 'evidence/F00003.jpg'
        self.analyze(self.folder)

    def analyze(self, folder):
        (folder / 'evidence').mkdir(parents=True, exist_ok=True)
        tracks = folder / 'tracks.jsonl'
        tracks.write_text(''.join(json.dumps(dict(frame=n, pts=n - 1, people=[])) + '\n' for n in range(1, 5)))
        Image.new('RGB', (80, 48), 'orange').save(folder / self.evidence)
        report = dict(schema_version=1, source_sha256=digest(self.source), frame_count=4, cuts=[1, 3],
                      status='review', tracks='tracks.jsonl', tracks_sha256=digest(tracks),
                      models=self.inputs['weights'], review_frames=[3], evidence=[self.evidence])
        atomic_json(folder / 'report.json', report)

    def worker(self, name, *, local=True):
        directory = self.root / name
        directory.mkdir()
        request = dict(assignment=dict(input_manifest=dict(kind='prepare')), paths={}, tools={}, environment={},
                       resources=str(self.root / 'resources'), motion_models='fixture', local_batch=local)
        worker = production.Production(directory, request)
        worker.count = self.inputs['frames']
        worker.timeline = dict(source_sha256=self.inputs['source'])
        atomic_json(worker.stage / 'draft-context.json', dict(candidates=self.inputs['cuts']))
        return worker

    def test_only_source_artifacts_survive_publish_and_restore(self):
        atomic_json(self.folder / 'alignment.json', {'scene': 'old'})
        self.assertTrue(motion_cache.publish(self.cache, self.folder, self.inputs))
        self.assertFalse((self.entry / 'alignment.json').exists())
        target = self.root / 'motion'
        atomic_json(target / 'alignment.json', {'scene': 'stale'})
        self.assertTrue(motion_cache.restore(self.cache, target, self.inputs))
        expected = {'tracks.jsonl', 'report.json', self.evidence}
        self.assertEqual({p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()}, expected)
        self.assertEqual(media.read_json(self.entry / 'manifest.json'), {p: digest(target / p) for p in expected})
        (target / self.evidence).write_bytes(b'incomplete local copy')
        self.assertEqual(digest(self.entry / self.evidence), digest(self.folder / self.evidence))
        self.assertTrue(motion_cache.restore(self.cache, target, self.inputs))
        self.assertEqual(digest(target / self.evidence), digest(self.folder / self.evidence))

    def test_key_separates_video_cuts_length_weights_and_analysis_code(self):
        self.assertTrue(motion_cache.publish(self.cache, self.folder, self.inputs))
        for field, value in [('source', '0' * 64), ('cuts', [1]), ('frames', 5), ('weights', {}), ('code', [])]:
            with self.subTest(field=field):
                inputs = dict(self.inputs, **{field: value})
                self.assertNotEqual(object_hash(inputs), object_hash(self.inputs))
                self.assertFalse(motion_cache.restore(self.cache, self.root / 'out', inputs))
        self.assertFalse((self.root / 'out').exists())

    def test_invalid_source_report_is_never_published(self):
        path = self.folder / 'report.json'
        valid = media.read_json(path)
        for field, value in [('status', 'degraded'), ('source_sha256', '0' * 64), ('cuts', [1]), ('frame_count', 5),
                             ('models', {}), ('tracks_sha256', '0' * 64), ('evidence', ['evidence/F00004.jpg']),
                             ('evidence', ['alignment.json']), ('evidence', ['tracks.jsonl'])]:
            with self.subTest(field=field):
                atomic_json(path, dict(valid, **{field: value}))
                self.assertFalse(motion_cache.publish(self.cache, self.folder, self.inputs))
                self.assertFalse(self.entry.exists())

    def test_corrupt_cache_is_a_miss_and_preserves_destination(self):
        target = self.root / 'motion'
        atomic_json(target / 'report.json', {'original': True})
        for name in ('report.json', 'tracks.jsonl', self.evidence, 'manifest.json'):
            for defect in ('modified', 'missing'):
                with self.subTest(name=name, defect=defect):
                    self.assertTrue(motion_cache.publish(self.cache, self.folder, self.inputs))
                    path = self.entry / name
                    if defect == 'missing':
                        path.unlink()
                    elif name == 'manifest.json':
                        path.write_text('{')
                    else:
                        path.write_bytes(path.read_bytes() + b' ')
                    self.assertFalse(motion_cache.restore(self.cache, target, self.inputs))
                    self.assertEqual(media.read_json(target / 'report.json'), {'original': True})

    def test_failed_install_restores_previous_motion_or_keeps_backup_if_rollback_fails(self):
        self.assertTrue(motion_cache.publish(self.cache, self.folder, self.inputs))
        replace = Path.replace
        for fail_rollback in (False, True):
            with self.subTest(fail_rollback=fail_rollback):
                target = self.root / str(fail_rollback) / 'motion'
                atomic_json(target / 'alignment.json', {'original': True})
                attempts = []

                def fail_install(path, destination):
                    if destination == target:
                        attempts.append(path)
                        if len(attempts) == 1 or fail_rollback:
                            raise PermissionError('motion directory locked')
                    return replace(path, destination)

                with patch.object(Path, 'replace', fail_install):
                    self.assertFalse(motion_cache.restore(self.cache, target, self.inputs))
                self.assertEqual(len(attempts), 2)
                previous = attempts[1] if fail_rollback else target
                self.assertEqual(list(target.parent.iterdir()), [previous])
                self.assertEqual(media.read_json(previous / 'alignment.json'), {'original': True})
                self.assertFalse((previous / 'tracks.jsonl').exists())

    def test_prepared_job_rechecks_motion_evidence_before_skipping_authoring(self):
        worker = self.worker('resume')
        worker.previous = None
        worker.request['assignment']['input_manifest_sha256'] = 'a' * 64
        worker.env.update(codex_model='gpt-6.3-astra', reasoning_effort='xhigh')
        self.assertTrue(motion_cache.publish(self.cache, self.folder, self.inputs))

        def prepare(source, scene, meta, **kwargs):
            worker.prepare_motion(source)
            scene.write_bytes(b'prepared scene')
            meta.write_bytes(b'meta')
            for name in ('.author-review.json', '制作记录.md', production.draft_review.MOVIE, production.draft_review.STAMP,
                         production.ACTOR_GEOMETRY):
                (worker.stage / name).write_bytes(b'review evidence')
            atomic_json(worker.stage / contact_checks.REPORT, {'version': contact_checks.VERSION})

        with (patch.object(worker, 'author_and_validate', side_effect=prepare) as author,
              patch.object(worker, 'package_review'), patch.object(production.subprocess, 'run') as child):
            worker.create_review(self.source)
            worker.create_review(self.source)
            author.assert_called_once()
            evidence = worker.root / 'motion' / self.evidence
            evidence.write_bytes(b'damaged')
            worker.create_review(self.source)
            self.assertEqual(author.call_count, 2)
            self.assertEqual(digest(evidence), digest(self.folder / self.evidence))
            worker.create_review(self.source)
            self.assertEqual(author.call_count, 2)
            child.assert_not_called()

    def test_worker_reuses_verified_source_across_local_jobs_and_reanalyzes_on_damage(self):
        def child(command, **kwargs):
            self.assertEqual(command[1:3], ['-m', 'film_worker.motion_child'])
            self.analyze(Path(command[3]) / 'motion')
            return SimpleNamespace(returncode=0)

        first, second = self.worker('first'), self.worker('second')
        with patch.object(production.subprocess, 'run', side_effect=child) as analyze:
            first.prepare_motion(self.source)
            self.assertTrue((self.entry / 'manifest.json').exists())
            second.prepare_motion(self.source)
            second.prepare_motion(self.source)
            self.assertEqual(job_metrics.snapshot(second.root)['motion_reused'], 2)
            self.assertEqual(analyze.call_count, 1)
            (second.root / 'motion/tracks.jsonl').write_bytes(b'cut short')
            second.prepare_motion(self.source)
            self.assertEqual(analyze.call_count, 1)
            self.assertEqual(digest(second.root / 'motion/tracks.jsonl'), digest(self.folder / 'tracks.jsonl'))
            (self.entry / self.evidence).write_bytes(b'damaged')
            self.worker('third').prepare_motion(self.source)
            self.assertEqual(analyze.call_count, 2)
            self.assertTrue(motion_cache.restore(self.cache, self.root / 'restored', self.inputs))
            self.worker('remote', local=False).prepare_motion(self.source)
            self.assertEqual(analyze.call_count, 3)

    def test_same_job_checks_evidence_and_report_digests_before_reusing(self):
        worker = self.worker('resume')
        self.assertTrue(motion_cache.publish(self.cache, self.folder, self.inputs))
        with patch.object(production.subprocess, 'run') as child:
            worker.prepare_motion(self.source)
            stamp = media.read_json(worker.root / 'motion-ready.json')
            self.assertEqual(stamp['inputs'], self.inputs)
            for name in (self.evidence, 'report.json'):
                path = worker.root / 'motion' / name
                self.assertEqual(stamp['files'][name], digest(path))
                path.write_bytes(path.read_bytes() + b' ')
                worker.prepare_motion(self.source)
                self.assertEqual(digest(path), stamp['files'][name])
            child.assert_not_called()

    def test_successful_child_exit_cannot_certify_mismatched_results(self):
        worker = self.worker('bad-analysis')
        folder = worker.root / 'motion'
        self.analyze(folder)
        atomic_json(worker.root / 'motion-ready.json', self.inputs)
        (folder / 'tracks.jsonl').write_bytes(b'cut short')
        with (patch.object(production.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as child,
              self.assertRaisesRegex(ValueError, '动作分析未完成')):
            worker.prepare_motion(self.source)
        child.assert_called_once()
        self.assertFalse((worker.root / 'motion-ready.json').exists())
        self.assertFalse(self.entry.exists())
