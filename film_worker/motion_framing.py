"""Frame cropped UV actors from corroborated source poses, in source pixels."""
import math
from collections import defaultdict
from itertools import groupby, pairwise

if __package__:
    from .motion_pairing import pair_tracks
else:
    from motion_pairing import pair_tracks


_SHOULDERS = ('left_shoulder', 'right_shoulder')
_ANKLES = ('left_ankle', 'right_ankle')


def _anchors(track, end):
    # Match compile_shots.object_keys. Pose-only keys do not move the root.
    # A new depth/size resets the anchor unless that key explicitly sets it.
    keys = []
    anchor = None
    for key in track:
        if 'at' in key:
            anchor = None
        elif 'uv' in key:
            if 'screen_h' in key or 'depth' in key:
                anchor = 0
            if anchor is not None:
                anchor = key.get('anchor', anchor)
        else:
            continue
        keys.append((key['f'], anchor, key.get('uv')))
    if not keys:
        return
    keys.append((end + 1, *keys[-1][1:]))
    for (first, anchor, uv), (last, other, target) in pairwise(keys):
        if anchor is None or not (.90 <= anchor <= .94 or .50 <= anchor <= .54):
            continue
        # Never interpolate a screen target into a world- or foot-anchored key.
        for f in range(first, last if anchor == other else first + 1):
            t = (f - first) / (last - first)
            point = tuple(a + (b - a) * t for a, b in zip(uv, target)) if t else uv
            yield f, anchor >= .90, point


def _cropped(points, height):
    required = ('nose', *_SHOULDERS, 'left_hip', 'right_hip', *_ANKLES)
    if not all(k in points and all(map(math.isfinite, points[k])) for k in required):
        return False
    # Both ankles must be well below frame, even after the proposed move.
    hips = (points['left_hip'][1] + points['right_hip'][1]) / 2
    return (hips - points['nose'][1] > .36 * height
            and min(points[k][1] for k in _ANKLES) > 1.06 * height)


def _measure(person, points, target, width, height):
    joints = person['joints']
    if (person.get('detection_confidence', 1) < .50
            or ('box' in person and person['box'][3] < .90 * height)
            or any(state != 'unknown' for state in person.get('foot_state', {}).values())
            or any(joints.get(k, {}).get('y') is not None for k in _ANKLES)):
        return None
    errors = {}
    for k in ('nose', *_SHOULDERS):
        j = joints.get(k, {})
        minimum = .65 if k == 'nose' else .45
        if (j.get('source') != 'pose' or not minimum <= j.get('confidence', 0) <= 1
                or j.get('x') is None or j.get('y') is None
                or not (0 <= j['x'] < width and 0 <= j['y'] < height)):
            return None
        errors[k] = (j['x'] - points[k][0], j['y'] - points[k][1])
    if max(joints[k]['confidence'] for k in _SHOULDERS) < .55:
        return None
    head = errors['nose']
    shoulders = tuple((a + b) / 2 for a, b in zip(*(errors[k] for k in _SHOULDERS)))
    if target is not None:
        # A face UV is authored evidence. The measured nose (not necessarily
        # the head centre) must corroborate it independently of body matching.
        delta = tuple(a - b for a, b in zip(target, points['nose']))
        if math.dist(delta, head) > .10 * height:
            return None
    else:
        # A waist UV says nothing about head position. Only correct common
        # translation, never a head tilt or an opposing shoulder displacement.
        dot = sum(a * b for a, b in zip(head, shoulders))
        if dot < .5 * math.hypot(*head) * math.hypot(*shoulders):
            return None
        delta = tuple(.7 * a + .3 * b for a, b in zip(head, shoulders))
        scale = min(1., .15 * height / max(1., math.hypot(*delta)))
        # Keep the head centre inside the crop even when the shoulders
        # suggest a larger shift towards the edge than the face does.
        inset = .02 * min(width, height)
        delta = tuple(max(inset - p, min(size - inset - p, d * scale))
                      for p, d, size in zip(points['nose'], delta, (width, height)))
    if (min(points[k][1] for k in _ANKLES) + delta[1] <= 1.06 * height
            or any(math.dist(v, delta) + .015 * height >= math.hypot(*v) for v in (head, shoulders))):
        return None
    return delta


def _continuous(samples, start, end, height):
    moves = {}
    # Gaps, tracker resets and cuts break confirmation. A singleton cannot
    # borrow support from another cast member, camera or anchor mode.
    for _, group in groupby(enumerate(samples), lambda item: (item[1] - item[0], samples[item[1]][0])):
        frames = [f for _, f in group]
        if len(frames) >= 3:
            moves.update((f, samples[f][1]) for f in frames)
    # Taper into and out of missing data, without filling it. Limiting each
    # axis in both directions can only reduce the proposed translation.
    for direction, edge in ((1, start), (-1, end)):
        for f in sorted(moves, reverse=direction < 0):
            if f == edge:
                continue
            step = (.05 if samples[f][0][2] else .03) * height
            adjacent = moves.get(f - direction, (0., 0.))
            moves[f] = tuple(math.copysign(min(abs(v), abs(u) + step if u * v >= 0 else step / 2), v)
                             for v, u in zip(moves[f], adjacent))
    return moves


def framing_offsets(shot, rows, projections, width, height) -> dict[int, dict[str, tuple[float, float]]]:
    """Return sparse per-frame actor translations, with positive y down.

    The temporary projections restore face UVs before matching, since leaning
    can displace the rendered head past another person. No input is modified.
    """
    start, end = shot['start'], shot['end']
    rows = [row for row in rows if start <= row['frame'] <= end]
    proxy = {r['frame']: dict(projections.get(r['frame']) or {}) for r in rows}
    targets = {}
    for actor, track in shot['tracks'].items():
        for f, face, (u, v) in _anchors(track, end):
            points = proxy.get(f, {}).get(actor)
            if not points or not _cropped(points, height):
                continue
            if face:
                if not (0 <= u < 1 and 0 <= v < 1):
                    continue
                x, y = points['nose']
                dx, dy = u * width - x, v * height - y
                if math.hypot(dx, dy) > .85 * height:
                    continue
                proxy[f][actor] = {k: (p + dx, q + dy) for k, (p, q) in points.items()}
            elif not (0 <= points['nose'][0] < width and 0 <= points['nose'][1] < height):
                continue
            targets[f, actor] = (u * width, v * height) if face else None
    if not targets:
        return {}
    pairs = pair_tracks(rows, proxy, width, height)
    original = pair_tracks(rows, projections, width, height) if any(targets.values()) else pairs
    samples = defaultdict(dict)
    for row in rows:
        f = row['frame']
        people = {p['id']: p for p in row['people']}
        for actor, track in pairs[f].items():
            # A UV can recover a missing match but cannot displace a confirmed one.
            if ((f, actor) not in targets or original[f].get(actor, track) != track
                    or (actor not in original[f] and track in original[f].values())):
                continue
            target = targets[f, actor]
            delta = _measure(people[track], projections[f][actor], target, width, height)
            if delta is not None:
                samples[actor][f] = (row.get('shot'), track, target is not None), delta
    result = {}
    for actor, observations in samples.items():
        for f, delta in _continuous(observations, start, end, height).items():
            result.setdefault(f, {})[actor] = delta
    return result
