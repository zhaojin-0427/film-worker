"""Only source-space motion is reusable between local jobs. Scene alignment is per job."""
import hashlib
import json
import logging
import re
import shutil
from uuid import uuid4
from pathlib import Path

from .artifact_staging import staging_directory
from .motion_pose import MODELS
from .protocol import digest
from .settings import atomic_json, object_hash


def identity(source_sha, cuts, count):
    modules = ('motion', 'motion_pose', 'motion_qc', 'motion_tracking')
    return dict(source=source_sha, cuts=cuts, frames=count, weights=MODELS,
                code=[digest(Path(__file__).with_name(name + '.py')) for name in modules])


def manifest(folder, inputs):
    """Validate the analysis and bind every source artifact to both reuse paths."""
    try:
        raw = (folder / 'report.json').read_bytes()
        report = json.loads(raw)
        evidence = report['evidence']
        if (report['status'] not in ('ok', 'review') or report['frame_count'] != inputs['frames']
                or report['cuts'] != inputs['cuts'] or report['models'] != inputs['weights']
                or report['source_sha256'] != inputs['source'] or not isinstance(evidence, list)
                or len(evidence) != len(set(evidence))
                or any(not re.fullmatch(r'evidence/F[0-9]{5}\.jpg', name) for name in evidence)):
            return None
        if 'review_frames' in report:
            numbers = report['review_frames']
            if (not isinstance(numbers, list) or any(type(n) is not int or not 1 <= n <= inputs['frames'] for n in numbers)
                    or evidence != [f'evidence/F{n:05d}.jpg' for n in numbers]):
                return None
        tracks = digest(folder / 'tracks.jsonl')
        if tracks != report['tracks_sha256']:
            return None
        return {'tracks.jsonl': tracks, 'report.json': hashlib.sha256(raw).hexdigest(),
                **{name: digest(folder / name) for name in evidence}}
    except (KeyError, ValueError, OSError, TypeError):
        return None


def verified(folder, inputs):
    return manifest(folder, inputs) is not None


def copy_verified(source, ready, files):
    (ready / 'evidence').mkdir(parents=True)
    for name, expected in files.items():
        shutil.copyfile(source / name, ready / name)
        if digest(ready / name) != expected:
            return False
    return True


def install(ready, destination):
    if not destination.exists():
        ready.replace(destination)
        return
    # Keep the previous cache outside the temporary directory, including on failed rollback.
    backup = destination.with_name('.motion-backup-' + uuid4().hex)
    destination.replace(backup)
    try:
        ready.replace(destination)
    except OSError:
        backup.replace(destination)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def restore(cache, target, inputs):
    source = cache / object_hash(inputs)
    try:
        files = manifest(source, inputs)
        if not files or files != json.loads((source / 'manifest.json').read_bytes()):
            return False
        with staging_directory(target.parent, prefix='.restore-motion-') as pending:
            ready = pending / 'motion'
            if not copy_verified(source, ready, files):
                return False
            install(ready, target)
        return True
    except (TypeError, ValueError, OSError):
        return False


def publish(cache, source, inputs):
    files = manifest(source, inputs)
    if not files:
        return False
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with staging_directory(cache, prefix='.publish-') as pending:
            ready = pending / 'result'
            if not copy_verified(source, ready, files):
                return False
            atomic_json(ready / 'manifest.json', files)
            path = cache / object_hash(inputs)
            install(ready, path)
        return True
    except OSError:
        logging.warning('未保存动作缓存，将继续当前工单')
        return False
