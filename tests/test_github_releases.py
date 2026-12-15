"""Verify official channel discovery, signed manifests and source archive integrity."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from film_worker import github_release, settings
from film_worker.protocol import digest
from film_worker.releases import Releases, platform_key, portable_requirements


class GitHubReleaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.key = self.root / 'release'
        self.signers = self.root / '可信发布者'
        self.meta = dict(version='0.2.0', sequence=7, platforms=[platform_key()], protocol=1, state_format=1)
        self.release = dict(tag_name='v0.2.0', draft=False, prerelease=False)
        self.zip = b'signed payload'
        self.index = dict(repository=github_release.REPO, commit='c' * 40, release=self.meta,
                          size=len(self.zip), sha256=hashlib.sha256(self.zip).hexdigest())
        self.data = json.dumps(self.index).encode()
        self.config = dict(update_remote=settings.UPDATE_REMOTE, update_tag='stable', update_signers=str(self.signers))
        self.signers.touch()

    def test_published_release_only_and_strict_version_pin(self):
        for payload, channel in [(dict(self.release, draft=True), 'latest'),
                                 (dict(self.release, prerelease=True), 'stable'),
                                 (self.release, 'v0.1.9'), (self.release, 'main')]:
            with patch.object(github_release, 'download', return_value=json.dumps(payload).encode()), \
                    self.assertRaises(ValueError):
                github_release.resolve(channel, self.signers)

    def test_published_release_does_not_need_git_and_never_downgrades(self):
        repo = Releases(self.root)
        with (patch.object(github_release, 'resolve', return_value=self.index) as resolve,
              patch.object(repo, 'prepare') as prepare):
            candidate = repo.stage(self.config, tools=(None, 'uv'))
            self.assertEqual(candidate['version'], '0.2.0')
            prepare.assert_called_once()
            resolve.assert_called_once_with('stable', self.signers)
            repo.queue(candidate)
            self.assertIsNone(repo.stage(self.config, tools=(None, 'uv')))
            prepare.assert_called_once()

    @unittest.skipUnless(shutil.which('ssh-keygen'), 'requires OpenSSH')
    def test_real_signature_and_tamper_rejection(self):
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(self.key)], check=True)
        self.signers.write_text('film-worker namespaces="git,film-worker-release" ' +
                                self.key.with_suffix('.pub').read_text(), encoding='utf-8')
        message = self.root / 'update.json'
        message.write_bytes(self.data)
        subprocess.run(['ssh-keygen', '-Y', 'sign', '-f', str(self.key), '-n', github_release.NAMESPACE,
                        str(message)], check=True, capture_output=True, timeout=15)
        signature = message.with_suffix('.json.sig').read_bytes()
        with patch.object(github_release, 'download', side_effect=[json.dumps(self.release).encode(), self.data,
                                                                signature, self.zip]) as download:
            index = github_release.resolve('latest', self.signers)
            self.assertEqual(index, self.index)
            github_release.fetch(index, self.root / 'new')
            self.assertIn('/releases/latest', download.call_args_list[0].args[0])
        with self.assertRaisesRegex(ValueError, '签名'):
            github_release.verify_signature(self.data + b' ', signature, self.signers)
        with patch.object(github_release, 'download', return_value=b'X' * len(self.zip)), self.assertRaises(ValueError):
            github_release.fetch(index, self.root / 'bad')

    def test_bundled_version_is_shown_and_sets_update_floor(self):
        with patch('film_worker.releases.bundled_release', return_value=(self.root, self.meta)):
            state = Releases(self.root).state()
        self.assertEqual(state['active'], dict(version='0.2.0', sequence=7, commit=''))
        self.assertEqual(state['floor'], 7)

    def test_only_known_official_default_signers_migrate(self):
        config = self.root / 'config.json'
        old = self.root / '旧版' / 'release.allowed_signers'
        old.parent.mkdir()
        original = (b'film-worker namespaces="git" ssh-ed25519 '
                    b'AAAAC3NzaC1lZDI1NTE5AAAAIPZF3IxSqNkXMpiwYTgKD+Ni1UqFWaIaMPOAtXhWWJyE\r\n')
        old.write_bytes(original)
        renamed = old.with_name('custom')
        renamed.write_bytes(original)
        current = self.root / 'release.allowed_signers'
        current.write_bytes(b'new')
        with patch.object(settings, 'bundled_release', return_value=(self.root, self.meta)):
            for path, remote, expected in [(old, settings.UPDATE_REMOTE, current), (old, settings.LEGACY_REMOTE, current),
                                           (old, 'https://example.test/custom', old), (renamed, settings.UPDATE_REMOTE, renamed)]:
                settings.atomic_json(config, dict(update_remote=remote, update_signers=str(path)))
                self.assertEqual(settings.load(config)['update_signers'], str(expected))
            settings.atomic_json(config, dict(update_signers=str(old)))
            old.write_bytes(original + b'# custom\n')
            self.assertEqual(settings.load(config)['update_signers'], str(old))
            old.unlink()
            loaded = settings.load(config)
            self.assertEqual(loaded['update_signers'], str(old))
            with self.assertRaisesRegex(ValueError, '清空可信公钥文件'):
                Releases(self.root).stage(loaded)
            old.write_bytes(original)
            original_config = dict(update_signers=str(old), extra='保留其他设置')
            settings.atomic_json(config, original_config)
            with patch('film_worker.releases.bundled_release',
                       return_value=(self.root, dict(self.meta, update_remote=settings.UPDATE_REMOTE))):
                Releases(self.root).prefer_new_bundle()
            old.unlink()
            self.assertEqual(json.loads(config.read_bytes()), dict(original_config, update_signers=''))
            self.assertEqual(settings.load(config)['update_signers'], str(current))

    def test_new_official_installer_stages_once_and_preserves_rollback(self):
        repo = Releases(self.root)
        old = dict(version='0.1.5', sequence=6, commit='b' * 40)
        older = dict(version='0.1.4', sequence=5, commit='a' * 40)
        state = dict(active=old, previous=older, pending=None, floor=6, error='')
        bundle = dict(self.meta, update_remote=settings.UPDATE_REMOTE)
        with patch('film_worker.releases.bundled_release', return_value=(self.root, bundle)):
            repo.write(state)
            repo.prefer_new_bundle()
            staged = repo.state()
            self.assertEqual(staged['active'], old)
            self.assertEqual(staged['pending'], dict(version='0.2.0', sequence=7, commit=''))
            self.assertEqual(staged['floor'], 7)
            with self.assertRaisesRegex(ValueError, '0.3.0'):
                repo.directory(dict(commit='', sequence=8, version='0.3.0'))
            for skip in (dict(state, floor=8), dict(state, pending=older), dict(state, active=older, previous=old),
                         dict(staged, pending=None, error='启动失败')):
                repo.write(skip)
                repo.prefer_new_bundle()
                self.assertEqual(repo.state(), skip)
            settings.atomic_json(self.root / 'config.json', dict(update_remote='https://example.test/custom'))
            repo.write(state)
            repo.prefer_new_bundle()
            self.assertEqual(repo.state(), state)

    def test_only_virtual_version_may_change_when_reusing_offline_wheels(self):
        runtime = self.root / 'runtime'
        (runtime / 'wheels').mkdir(parents=True)
        wheel = runtime / 'wheels/example.whl'
        wheel.write_bytes(b'wheel')
        requirements = runtime / 'wheels.txt'
        requirements.write_text(f'example==1 --hash=sha256:{digest(wheel)}\n')
        manifest = runtime / 'manifest.json'
        settings.atomic_json(manifest, dict(files=[dict(path=p.relative_to(runtime).as_posix(), sha256=digest(p))
                                                  for p in (wheel, requirements)]))
        (self.root / 'installed.txt').write_text(digest(manifest))
        lock = self.root / 'uv.lock'
        lock.write_bytes(b'[[package]]\nname = "film-worker"\nversion = "0.1.0"\nsource = { virtual = "." }\n'
                         b'[[package]]\nname = "example"\nversion = "1"\n')
        settings.atomic_json(self.root / 'release.json', dict(lock_sha256=digest(lock)))
        candidate = self.root / 'new.lock'
        candidate.write_bytes(lock.read_bytes().replace(b'0.1.0', b'0.2.0'))
        env = dict(FILM_WORKER_BOOTSTRAP=str(self.root), FILM_WORKER_BOOTSTRAP_PYTHON=str(self.root / 'env/bin/python'))
        with patch.dict(os.environ, env):
            self.assertEqual(portable_requirements(digest(candidate), candidate), requirements)
            with self.assertRaisesRegex(ValueError, '依赖摘要'):
                portable_requirements(digest(lock), candidate)
            wheel.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'wheel'):
                portable_requirements(digest(candidate), candidate)
            candidate.write_bytes(candidate.read_bytes().replace(b'"1"', b'"2"'))
            self.assertIsNone(portable_requirements(digest(candidate), candidate))
