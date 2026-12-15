"""Best-effort frame counts shared with Blender. PNGs are validated separately."""
import json
import logging

FILE = '.render-stats.json'


def write_counts(folder, counts, *, stats_id=None):
    path = folder / FILE
    pending = path.with_suffix('.partial')
    try:
        data = counts if stats_id is None else dict(counts, stats_id=stats_id)
        pending.write_text(json.dumps(data), encoding='utf-8')
        pending.replace(path)
    except OSError as exc:
        logging.warning('未能写入渲染统计，继续核验实际帧：%s', exc)


def _total(values, count):
    return all(type(v) is int and v >= 0 for v in values) and sum(values) == count


def read_counts(folder, count, *, existing=0, stats_id=None):
    """Reject stale results even when Windows kept an earlier file locked."""
    try:
        data = json.loads((folder / FILE).read_bytes())
        if (isinstance(data, dict) and data.pop('stats_id', None) == stats_id
                and data.keys() == {'rendered', 'reused', 'existing'} and _total(data.values(), count)
                and data['existing'] == existing and (data['rendered'] or existing == count)):
            return data
    except (OSError, ValueError, RecursionError):
        pass
    logging.warning('未取得本轮有效渲染统计，继续核验实际帧')
    return None


def preview_metrics(stamp, count):
    """A lost Blender count still leaves the verified preview cache hits known."""
    reused = stamp.get('reused_frames')
    if 'unknown_frames' in stamp:
        unknown = stamp['unknown_frames']
        if 'rendered_frames' not in stamp and _total((unknown, reused), count):
            return dict(unknown_previews=unknown, reused_previews=reused)
    elif _total((stamp.get('rendered_frames'), reused), count):
        return dict(rendered_previews=stamp['rendered_frames'], reused_previews=reused)
    return dict(unknown_previews=count)
