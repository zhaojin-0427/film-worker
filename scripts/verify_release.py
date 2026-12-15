"""Check both installation packages and the signed updater before publishing a GitHub Release."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from film_worker import github_release as release
from film_worker.protocol import digest


def verify(tag, commit, folder):
    if not release.VERSION.fullmatch(tag):
        raise ValueError('请指定 v主版本.次版本.修订号')
    body = (folder / release.INDEX).read_bytes()
    signature = (folder / (release.INDEX + '.sig')).read_bytes()
    index = release.read_index(tag, body, signature, ROOT / 'release.allowed_signers')
    archive = folder / release.ARCHIVE
    if index['commit'] != commit or index['size'] != archive.stat().st_size or index['sha256'] != digest(archive):
        raise ValueError('更新包与签名清单或指定提交不一致')
    meta = index['release']
    with zipfile.ZipFile(archive) as source:
        if (json.loads(source.read('release.json')) != meta or
                hashlib.sha256(source.read('uv.lock')).hexdigest() != meta['lock_sha256'] or
                source.read('release.allowed_signers') != (ROOT / 'release.allowed_signers').read_bytes()):
            raise ValueError('更新包内的版本、依赖或签名公钥不一致')
        for target in meta['platforms']:
            package = folder / f'film-worker-{tag}-{target}.zip'
            checksum = package.with_suffix('.zip.sha256').read_text(encoding='utf-8').split()
            if checksum != [digest(package), package.name]:
                raise ValueError(f'{target} 安装包摘要或文件名不符')
            with zipfile.ZipFile(package) as bundle:
                build = json.loads(bundle.read('film-worker/runtime/build.json'))
                manifest = json.loads(bundle.read('film-worker/runtime/manifest.json'))
                if build['commit'] != commit or manifest['target'] != target:
                    raise ValueError(f'{target} 安装包提交或平台不符')
                for name in source.namelist():
                    if name.endswith('/') or not (name.startswith('film_worker/') or name in
                            {'release.json', 'release.allowed_signers', 'uv.lock', 'scripts/verify_delivery.py'}):
                        continue
                    if source.read(name) != bundle.read('film-worker/' + name):
                        raise ValueError(f'{target} 安装包与更新包内容不一致，涉及 {name}')
            print(target, checksum[0])
    print(tag, commit, '发布文件验证通过')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('commit')
    parser.add_argument('folder', type=Path, nargs='?', default=ROOT / 'dist/release')
    args = parser.parse_args()
    verify(args.tag, args.commit, args.folder)
