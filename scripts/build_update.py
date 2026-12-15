"""Build the small signed updater payload from a verified immutable Git version tag."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from film_worker import github_release as release


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args]).strip()


def build(tag, key, output):
    if not release.VERSION.fullmatch(tag):
        raise ValueError('请提供 v主版本.次版本.修订号')
    signers = ROOT / 'release.allowed_signers'
    git('-c', 'gpg.format=ssh', '-c', f'gpg.ssh.allowedSignersFile={signers}', 'verify-tag', tag)
    commit = git('rev-parse', f'refs/tags/{tag}^{{commit}}').decode()
    meta = json.loads(git('show', f'{commit}:release.json'))
    version = tomllib.loads(git('show', f'{commit}:pyproject.toml').decode())['project']['version']
    if meta['version'] != tag[1:] or version != tag[1:] or commit != git('rev-parse', 'HEAD').decode():
        raise ValueError('版本、标签与当前构建提交不符')
    output.mkdir(parents=True, exist_ok=True)
    path = output / release.ARCHIVE
    git('-c', 'core.autocrlf=false', 'archive', '--format=zip', '--output', str(path), commit)
    data = dict(repository=release.REPO, commit=commit, release=meta, size=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    body = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    with tempfile.TemporaryDirectory() as folder:
        unsigned = Path(folder) / release.INDEX
        unsigned.write_bytes(body)
        subprocess.run(['ssh-keygen', '-Y', 'sign', '-f', str(key), '-n', release.NAMESPACE, str(unsigned)],
                       check=True, timeout=120)
        signed = unsigned.with_suffix('.json.sig').read_bytes()
    release.verify_signature(body, signed, signers)
    (output / release.INDEX).write_bytes(body)
    (output / (release.INDEX + '.sig')).write_bytes(signed)
    print(tag, commit, data['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--key', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/release')
    args = parser.parse_args()
    build(args.tag, args.key, args.output.resolve())
