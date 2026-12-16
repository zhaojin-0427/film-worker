"""Complete sparse pose keys only on corroborated source-frame holds."""
import math
from itertools import pairwise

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


def _same_root(first, last):
    return ((first.get('pose') or 'preset' in first) and 'pose' not in last and 'preset' not in last
            and 'rot' in last and ('uv' in last or 'at' in last)
            and all(first.get(k) == last.get(k) for k in ('rot', 'at', 'uv', 'anchor', 'depth', 'screen_h')))


def hold_pose_keys(entries, holds):
    """The two resolved actor keys must also explicitly repeat the root."""
    start = prior = previous = None
    for f, entry in entries:
        if start is None:
            start = f
        if previous and holds.get(previous['f']) == f and _same_root(previous, entry):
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


def source_holds(rows, start, end):
    """Return the start of each repeated source run by frame, or None for legacy jobs."""
    window = rows[start - 1:end]
    if not any('repeat_previous' in r for r in window):
        return None
    result = {}
    for prev, row in pairwise(window):
        f = row['frame']
        if (row.get('repeat_previous') is True and prev['frame'] == f - 1
                and row.get('shot') == prev.get('shot')):
            result[f] = result.get(f - 1, f - 1)
    return result


def _empty_key(a, b):
    return (b.get('pose') == {} and 'rot' not in b and 'preset' not in b and ('uv' in b or 'at' in b)
            and all(a.get(k) == b.get(k) for k in ('at', 'uv', 'anchor', 'depth', 'screen_h')))


def actor_holds(entries, repeats):
    """Intersect each draft hold with the verified repeats ending at its final key.

    A move followed by a duplicate can lie within a single pair of draft keys.
    Keep the movement into the first repeated image, including its interpolation.
    """
    return {max(start, repeats[end]): end for (start, a), (end, b) in pairwise(entries)
            if end in repeats and (_same_root(a, b) or ((a.get('pose') or 'preset' in a) and _empty_key(a, b)))}


def empty_holds(rows, entries):
    """Map repeated pictures in a shot-local slice to the original absolute frame."""
    repeats = source_holds(rows, 1, len(rows)) or {}
    empty = {f for f, entry in entries if entry.get('pose') == {} and 'rot' not in entry}
    return {f: first for first, last in actor_holds(entries, repeats).items()
            if last in empty for f in range(first + 1, last + 1)}


def rotation_tails(entries, holds, camera, rows, size):
    """Allow one extra empty key after a decoded pair, only on this actor's rotation curves."""
    if not size:
        return {}
    unit = min(size) / 720
    track = dict(entries)
    views = {k['f']: tuple(k.get(field) for field in ('eye', 'aim', 'lens', 'roll')) for k in camera}
    tails = {}
    for first, middle in holds.items():
        last = middle + 1
        if (middle != first + 1 or last > len(rows) or last not in views
                or views.get(first) != views[last] or views.get(middle) != views[last]
                or not track.get(first, {}).get('pose') or not _empty_key(track[first], track.get(middle, {}))
                or not _empty_key(track[first], track.get(last, {}))):
            continue
        a, b, c = rows[first - 1:last]
        if ((a['frame'], b['frame'], c['frame']) == (first, middle, last)
                and a.get('shot') and a['shot'] == b.get('shot') == c.get('shot')
                and a.get('repeat_previous') is False and b.get('repeat_previous') is True
                and c.get('repeat_previous') is False
                and all((shift := _shift(row)) is not None and shift < .025 * unit for row in (b, c))
                and _stationary(_landmarks(a), _landmarks(c), 1.2 * unit)):
            tails[first] = last
    return tails


def _hold_channels(obj, holds, end, *, rotations=None):
    from support_handoff import _curves

    if not holds and not rotations:
        return
    for curve in _curves(obj):
        if curve.data_path not in {'location', 'rotation_quaternion', 'lens', 'scale'}:
            continue
        runs = rotations if curve.data_path == 'rotation_quaternion' and rotations is not None else holds
        if not runs:
            continue
        # Python-inserted keys can ignore the linear interpolation preference.
        # Sample all guards before changing this curve.
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
        keys = {}
        for first, last in runs.items():
            value = curve.evaluate(first)
            if value == curve.evaluate(last):
                continue
            keys[first] = keys[last] = value
            if last < end:
                keys[last + 1] = curve.evaluate(last + 1)
        for f, value in sorted(keys.items()):
            curve.keyframe_points.insert(f, value, options={'FAST'}).interpolation = 'LINEAR'
        if keys:
            curve.update()


def _camera_runs(shot, groups):
    # Moving the camera also moves every other screen-space key. Protect
    # authored placements except the duplicate endpoints being repaired.
    fixed = {k['f'] for k in shot['camera']}
    for name, track in shot['tracks'].items():
        endpoints = set(groups.get(name, {}).values())
        fixed.update(k['f'] for k in track if 'uv' in k and k['f'] not in endpoints)
    # Overlapping actor holds must share a single camera and guard frame.
    runs = {}
    start = None
    for first, last in sorted(pair for holds in groups.values() for pair in holds.items()):
        if start is None or first > runs[start]:
            start = first
        runs[start] = max(runs.get(start, last), last)
    return {a: b for a, b in runs.items() if fixed.isdisjoint(range(a + 1, b + 1))}


def lock_repeats(camera, shot, roots, joints, groups, tails=None):
    """Protect whole poses before motion fitting. Do not move an authored camera key."""
    if not groups:
        return
    end = shot['end']
    runs = _camera_runs(shot, groups)
    held = {f for a, b in runs.items() for f in range(a + 1, b + 1)}
    for name, holds in groups.items():
        # A moving camera keeps its calibrated roots. Only fill missing
        # rotations here: re-keying authored quaternions can change rounding.
        positions = {a: b for a, b in holds.items() if b in held}
        omitted = {k['f'] for k in shot['tracks'][name] if k.get('pose') == {} and 'rot' not in k}
        rotations = holds | (tails or {}).get(name, {})
        root_rotations = {a: b for a, b in rotations.items() if b in held or b in omitted}
        _hold_channels(roots[name], positions, end, rotations=root_rotations)
        for obj in joints[name].values():
            _hold_channels(obj, holds, end, rotations=rotations)
    if runs:
        for obj in (camera, camera.data, *camera.children):
            _hold_channels(obj, runs, end)
