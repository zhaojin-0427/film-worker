"""Read only the source observations bound to this draft, also in Blender's Python."""
import hashlib
import json
from fractions import Fraction


def load_observations(stage, context, timeline) -> list[dict]:
    files = context.get('motion_fit')
    if not files or not context.get('palette_version'):
        return []

    def read(name):
        raw = (stage.parent / 'motion' / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != files.get(name):
            raise ValueError(f'动作分析文件 {name} 与草稿绑定的摘要不符')
        return raw

    report = json.loads(read('report.json'))
    pts = timeline['pts']
    if (report.get('status') not in ('ok', 'review') or report.get('source_sha256') != timeline['source_sha256']
            or report.get('tracks_sha256') != files.get('tracks.jsonl')
            or report.get('frame_count') != len(pts)
            or [report.get('width'), report.get('height')] != timeline['display_size']
            or Fraction(report['time_base']) != Fraction(timeline['time_base'])
            or ('candidates' in context and report.get('cuts') != context['candidates'])):
        raise ValueError('动作分析报告与原片、时间线或轨迹不符')

    lines = read('tracks.jsonl').splitlines()
    if len(lines) != len(pts):
        raise ValueError('动作轨迹行数与原片时间线不符')
    rows = []
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get('people'), list)
                or type(row.get('frame')) is not int or row['frame'] != number
                or type(row.get('pts')) is not int or row['pts'] != pts[number - 1]):
            raise ValueError(f'动作轨迹 F{number} 的帧号、PTS 或人物列表与原片时间线不符')
        # Only the independent scan can supply these in-memory fields.
        row.pop('repeat_previous', None)
        row.pop('luma', None)
        rows.append(row)
    if not any(row['people'] for row in rows):
        return []
    if 'cadence' in context:
        bind_cadence(stage, rows, context['cadence'], timeline)
    return rows


def bind_cadence(stage, rows, data, timeline):
    """Join the independent source scan to this exact motion analysis in memory."""
    if data.get('source_sha256') != timeline['source_sha256']:
        raise ValueError('停顿观测与原片不符')
    for row in rows:
        row['repeat_previous'] = False
    last = 0
    for first, end in data['runs']:
        if not (type(first) is int and type(end) is int and last < first < end <= len(rows)):
            raise ValueError('停顿帧段与时间线不符')
        for i in range(first, end):
            if rows[i].get('shot') == rows[i - 1].get('shot'):
                rows[i]['repeat_previous'] = True
        last = end
    if 'sha256' not in data:
        return
    w, h = data['size']
    path = stage.parent / 'intake' / 'source-luma.bin'
    if not path.is_file():
        raise ValueError(f'缺少原片亮度数据 {path}')
    if not (type(w) is int and type(h) is int and 2 <= min(w, h) and max(w, h) == 160
            and path.stat().st_size == w * h * len(rows)):
        raise ValueError('原片亮度帧的尺寸或长度不符')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != data['sha256']:
        raise ValueError('原片亮度帧与镜头草稿的摘要不符')
    import numpy as np
    for row, plane in zip(rows, np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w)):
        row['luma'] = plane
