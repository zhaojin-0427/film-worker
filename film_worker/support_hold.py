"""Complete sparse pose keys only on corroborated source-frame holds."""
import math

MIN_JOINTS = 8


def _landmarks(row):
    # A capped crowd can hide a moving subject behind stationary bystanders.
    if row.get('excluded'):
        return {}
    points = {}
    for person in row['people']:
        if person.get('ambiguous') or person.get('box_source') == 'interpolated':
            return {}
        joints = {name: (p['x'], p['y']) for name, p in person.get('joints', {}).items()
                  if p.get('source') == 'pose' and .5 <= p.get('confidence', 0) <= 1
                  and p.get('x') is not None and p.get('y') is not None
                  and math.isfinite(p['x']) and math.isfinite(p['y'])}
        if joints:
            points[person['id']] = joints
    return points


def _stationary(first, other, unit):
    # Ignore a one-off partial detection, never a disappearing tracked body.
    reliable = {i for i, points in first.items() if len(points) >= MIN_JOINTS}
    if not reliable or reliable != {i for i, points in other.items() if len(points) >= MIN_JOINTS}:
        return False
    for identity in first.keys() & other.keys():
        a, b = first[identity], other[identity]
        common = a.keys() & b.keys()
        if not common or (identity in reliable and len(common) < MIN_JOINTS):
            return False
        distances = [math.dist(a[k], b[k]) for k in common]
        # Check individual tips, average jitter and coherent translation. A
        # slow pan or a small reach must not vanish in a median over the cast.
        drift = math.hypot(*(math.fsum(a[k][i] - b[k][i] for k in common) for i in (0, 1)))
        if (max(distances) > 3 * unit or sum(distances) > 1.25 * unit * len(common)
                or drift > .75 * unit * len(common)):
            return False
    return True


def _shift(row):
    delta = row.get('camera_shift')
    if (isinstance(delta, (list, tuple)) and len(delta) == 2
            and all(type(v) in (float, int) and math.isfinite(v) for v in delta)):
        return math.hypot(*delta)


def _transition(a, b, unit):
    return (a.get('shot') and b.get('shot') and a['shot'] != b['shot']) or (_shift(b) or 0) >= 2 * unit


def camera_holds(camera, rows, size):
    """Require a repeated camera key, near-zero measured flow and stable people.

    A stationary camera alone must never turn slow action into a freeze. Only
    consider brief stops bracketed by visible movement or a source cut.
    """
    holds = {}
    # Thresholds use display pixels at a 720-pixel short edge. Compare each
    # frame with the first so consecutive small displacements cannot add up.
    unit = min(size) / 720
    previous = {}
    for key in camera:
        current = {**previous, **key}
        start, end = previous.get('f'), key['f']
        if (start and 1 <= end - start <= 4 and end < len(rows)
                and all(previous.get(k) == current.get(k) for k in ('eye', 'aim', 'lens', 'roll'))
                and (start == 1 or _transition(rows[start - 2], rows[start - 1], unit))
                and _transition(rows[end - 1], rows[end], unit)):
            head = rows[start - 1]
            first = _landmarks(head)
            for row in rows[start:end]:
                shift = _shift(row)
                if (shift is None or shift > .025 * unit
                        or not head.get('shot') or row.get('shot') != head['shot']
                        or not _stationary(first, _landmarks(row), unit)):
                    break
            else:
                holds[start] = end
        previous = current
    return holds


def hold_pose_keys(entries, holds):
    """The two resolved actor keys must also explicitly repeat the root."""
    start = prior = previous = None
    for f, entry in entries:
        if start is None:
            start = f
        if (previous and holds.get(previous['f']) == f and (previous.get('pose') or 'preset' in previous)
                and 'pose' not in entry and 'preset' not in entry
                and 'rot' in entry and ('uv' in entry or 'at' in entry)
                and all(previous.get(k) == entry.get(k)
                        for k in ('rot', 'at', 'uv', 'anchor', 'depth', 'screen_h'))):
            # A partial pose can inherit channels from the immediately preceding
            # frame. Never reach across a gap and flatten an earlier transition.
            source = {k: previous[k] for k in ('pose', 'preset') if k in previous}
            if previous['f'] == start:
                source.setdefault('preset', 'stand')
            if prior and prior['f'] == previous['f'] - 1 and 'preset' not in previous:
                source['pose'] = {**prior.get('pose', {}), **previous['pose']}
                if 'preset' in prior or prior['f'] == start:
                    source['preset'] = prior.get('preset', 'stand')
            entry = dict(entry, **source)
        prior, previous = previous, entry
        yield f, entry
