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
        rows.append(row)
    return rows if any(row['people'] for row in rows) else []
