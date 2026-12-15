"""Input scan failures are reported per path without stopping the rest of a batch."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from film_worker import batch, media, panel, settings


class BatchScanTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.folder = self.root / '素材'
        self.folder.mkdir()
        self.movie = self.folder / '可读.MP4'
        self.movie.write_bytes(b'video')
        self.locked = self.root / '无权读取'
        self.locked.mkdir()
        self.output = self.root / 'output'
        self.cfg = settings.validate_config(dict(motion_models=str(self.root), render_backend='cpu',
                                                 performance_preset='manual'))
        self.tools = self.enterContext(patch.object(settings, 'resolve_tools', return_value={}))
        self.enterContext(patch.object(settings, 'inspect_tools', return_value={'blender': '5.2'}))
        self.enterContext(patch.object(batch, 'job_disk_bytes', return_value=1))
        self.enterContext(patch.object(batch.shutil, 'disk_usage', return_value=SimpleNamespace(free=2**40)))
        self.execute = self.enterContext(patch.object(batch, 'execute'))
        self.deliver = self.enterContext(patch.object(batch, 'deliver'))

    def test_unreadable_directory_and_file_do_not_block_panel_or_retry(self):
        bad = self.folder / '坏片.mov'
        bad.touch()
        iterdir, is_file = Path.iterdir, Path.is_file

        def scan(path):
            if path == self.locked:
                raise PermissionError('目录拒绝访问')
            return iterdir(path)

        def check_file(path):
            if path == bad:
                raise PermissionError('文件拒绝访问')
            return is_file(path)

        local = panel.LocalBatch(self.root)
        local.inputs = [self.locked, self.folder, self.movie, self.locked]
        local.snapshot = {'items': []}
        with patch.object(Path, 'iterdir', scan), patch.object(Path, 'is_file', check_file):
            local.run(self.cfg)
        result = local.summary()
        self.assertIsNone(result['error'])
        self.assertEqual(result['items'], media.read_json(local.latest)['items'])
        rows = {row['source']: row for row in result['items']}
        self.assertEqual(len(result['items']), 3)
        self.assertEqual(rows[str(self.movie)]['state'], 'done')
        for path, reason in ((self.locked, '目录拒绝访问'), (bad, '文件拒绝访问')):
            self.assertEqual(rows[str(path)]['state'], 'failed')
            self.assertIn(reason, rows[str(path)]['error'])
        self.execute.assert_called_once()
        self.deliver.assert_called_once()
        (self.locked / '恢复.avi').write_bytes(b'restored')
        local.inputs = [Path(row['source']) for row in result['items'] if row['state'] == 'failed']
        local.run(self.cfg)
        self.assertEqual([row['state'] for row in local.summary()['items']], ['done', 'done'])

    def test_partial_listing_and_bad_resolve_are_visible_in_cli(self):
        bad = self.folder / '循环.webm'
        bad.touch()
        resolve = Path.resolve

        def realpath(path, *args, **kwargs):
            if path == bad:
                raise RuntimeError('Symlink loop')
            return resolve(path, *args, **kwargs)

        def partial(path):
            yield bad
            yield self.movie
            raise OSError('目录读取中断')

        stdout = io.StringIO()
        with (patch.object(Path, 'resolve', realpath), patch.object(Path, 'iterdir', partial),
              redirect_stdout(stdout)):
            with self.assertLogs(level='WARNING') as warnings:
                self.assertEqual(batch.discover([self.folder]), [self.movie])
            self.assertEqual(len(warnings.output), 2)
            status = batch.run_batch(self.root, self.cfg, [self.folder], self.output)
        self.assertEqual(status, 1)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([r['state'] for r in rows], ['failed', 'failed', 'running', 'done'])
        self.assertIn('目录读取中断', rows[0]['error'])
        self.assertIn('Symlink loop', rows[1]['error'])
        self.assertEqual(rows[-1]['source'], str(self.movie))
        self.execute.assert_called_once()

    def test_all_unreadable_reports_failures_without_probing_tools(self):
        with patch.object(Path, 'iterdir', side_effect=PermissionError('拒绝访问')):
            status = batch.run_batch(self.root, self.cfg, [self.locked], self.output, notify=lambda _: None)
        self.assertEqual(status, 1)
        row, = media.read_json(self.root / 'batch/latest.json')['items']
        self.assertEqual((row['state'], row['source']), ('failed', str(self.locked)))
        self.assertIn('拒绝访问', row['error'])
        self.tools.assert_not_called()
        self.execute.assert_not_called()
        with self.assertRaisesRegex(ValueError, '没有支持的视频'):
            batch.run_batch(self.root, self.cfg, [self.locked], self.output)
