"""Resolve the public worker release and verify its signed, platform-neutral source archive."""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from .protocol import digest

REPO = 'zhaojin-0427/film-worker'
VERSION = re.compile(r'v[0-9]+\.[0-9]+\.[0-9]+')
INDEX = 'film-worker-update.json'
ARCHIVE = 'film-worker-update.zip'
NAMESPACE = 'film-worker-release'
MAX_ARCHIVE = 128 * 1024 * 1024


def download(url, limit):
    request = Request(url, headers={'User-Agent': 'film-worker-release-client', 'Accept': 'application/octet-stream'
                                   if '/download/' in url else 'application/vnd.github+json'})
    with urlopen(request, timeout=60) as reply:
        data = reply.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Release 文件超出大小限制')
    return data


def asset(tag, name, limit):
    return download(f'https://github.com/{REPO}/releases/download/{tag}/{name}', limit)


def verify_signature(body, signature, signers):
    tool = shutil.which('ssh-keygen')
    if not tool:
        raise ValueError('请安装 OpenSSH 客户端以验证 Release 签名')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'manifest.sig'
        path.write_bytes(signature)
        # Windows OpenSSH can stall on anonymous stdin pipes. Use a seekable binary stream.
        message = Path(temp) / 'manifest.json'
        message.write_bytes(body)
        with message.open('rb') as stream:
            try:
                result = subprocess.run([tool, '-Y', 'verify', '-q', '-f', str(signers.resolve()), '-I', 'film-worker',
                                         '-n', NAMESPACE, '-s', str(path)], stdin=stream,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            except subprocess.TimeoutExpired as exc:
                raise ValueError('OpenSSH 签名验证超时，保留当前版本') from exc
    if result.returncode:
        raise ValueError('Release 公钥或清单签名验证失败，保留当前版本')


def resolve(channel, signers):
    selector = 'latest' if channel in ('latest', 'stable') else 'tags/' + channel
    if selector != 'latest' and not VERSION.fullmatch(channel):
        raise ValueError('发布版本请填写 latest 或 v主版本.次版本.修订号')
    data = json.loads(download(f'https://api.github.com/repos/{REPO}/releases/{selector}', 2 * 1024 * 1024))
    tag = data['tag_name']
    if (data.get('draft') is not False or data.get('prerelease') is not False or not VERSION.fullmatch(tag)
            or (selector != 'latest' and tag != channel)):
        raise ValueError('需要指定已正式发布的版本')
    return read_index(tag, asset(tag, INDEX, 65536), asset(tag, INDEX + '.sig', 8192), signers)


def read_index(tag, body, signature, signers):
    verify_signature(body, signature, signers)
    index = json.loads(body)
    if (index.get('repository') != REPO or index['release']['version'] != tag[1:]
            or not re.fullmatch('[0-9a-f]{40}', index['commit'])
            or not re.fullmatch('[0-9a-f]{64}', index['sha256'])
            or type(index['size']) is not int or not 0 < index['size'] <= MAX_ARCHIVE):
        raise ValueError('签名清单与发布版本不一致')
    return index


def fetch(index, path):
    tag = 'v' + index['release']['version']
    path.write_bytes(asset(tag, ARCHIVE, index['size']))
    if path.stat().st_size != index['size'] or digest(path) != index['sha256']:
        raise ValueError('Release 更新包与签名清单不符')
