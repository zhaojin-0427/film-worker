"""Small per-job event ledger. It stores counts and durations, never prompts or images."""
import json
import logging
import re
import threading
import time
from contextlib import contextmanager

from .settings import atomic_json

_LOCK = threading.Lock()
FILE = 'production-stats.json'


def snapshot(root):
    try:
        result = json.loads((root / FILE).read_bytes())
        if isinstance(result, dict) and result.get('schema') == 1:
            return result
    except (OSError, ValueError):
        pass
    return dict(schema=1, seconds={}, calls=0, known_tokens=0, calls_without_usage=0,
                repairs=0, previews=0, rendered_previews=0, reused_previews=0)


def record(root, *, seconds=None, review_context=None, review_coverage=None, final_tag=None, **increments):
    # Model segments can finish on different threads. Only the parent worker writes this file.
    try:
        with _LOCK:
            result = snapshot(root)
            if final_tag:
                result['final_tag'] = final_tag
            if review_context and result.get('review_context') != review_context:
                result['review_context'] = review_context
                result['self_review_rounds'] = result.get('self_review_rounds', 0) + 1
                result.pop('self_review_checked_frames', None)
                result.pop('self_review_total_frames', None)
            if review_coverage is not None:
                result['self_review_checked_frames'], result['self_review_total_frames'] = review_coverage
            for field, count in increments.items():
                result[field] = result.get(field, 0) + count
            for phase, elapsed in (seconds or {}).items():
                values = result['seconds']
                values[phase] = round(values.get(phase, 0) + elapsed, 3)
            atomic_json(root / FILE, result)
    except (OSError, TypeError, ValueError, KeyError):
        logging.warning('工单耗时统计未写入，不影响生产')


def record_review_coverage(root, checked, total):
    """Replace the current review's coverage, including valid reused frames only once."""
    record(root, review_coverage=(checked, total))


def record_call(root, phase, log):
    try:
        # The CLI can echo a complete shot plan after the usage line.
        count = None
        with log.open('rb') as stream:
            for line in stream:
                if line.strip().lower() == b'tokens used':
                    value = next(stream, b'').strip()
                    if re.fullmatch(rb'\d[\d,]*', value):
                        count = int(value.replace(b',', b''))
    except (OSError, ValueError):
        count = None
    review = phase.startswith('codex-self-review-')
    record(root, calls=1, known_tokens=count or 0, calls_without_usage=int(count is None),
           self_review_calls=int(review), self_review_format_retries=int(review and phase.endswith('-format')))


def record_contacts(root, visibility):
    """Snapshot the current scene, without accumulating counts across retries."""
    try:
        with _LOCK:
            result = snapshot(root)
            result['contact_frames'] = {k: len(visibility[k + '_frames']) for k in ('risk', 'offscreen', 'unknown')}
            atomic_json(root / FILE, result)
    except (OSError, TypeError, ValueError, KeyError):
        logging.warning('接触统计未写入，不影响生产')


@contextmanager
def timed(root, phase):
    started = time.monotonic()
    try:
        yield
    finally:
        record(root, seconds={phase: time.monotonic() - started})
