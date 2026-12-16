"""Resolve a short foreground stride across a grounded inverted performer."""
import math

import numpy as np

if __package__:
    from .contact_cast import _bake, _contacts, _geometry, _movable, _pose, _windows
    from .motion_fit import _camera, _observed, _pixels
else:
    from contact_cast import _bake, _contacts, _geometry, _movable, _pose, _windows
    from motion_fit import _camera, _observed, _pixels


_MAX_DEPTH_CM = 18


def _pair(hit):
    a, left = hit['a'].rsplit(' · ', 1)
    b, right = hit['b'].rsplit(' · ', 1)
    if left.startswith('shin.') and right.startswith('forearm.'):
        return a, b
    if right.startswith('shin.') and left.startswith('forearm.'):
        return b, a


def _track(row, head, size, upright):
    # In a crossing one hip often disappears. Require a unique nearby face,
    # plus direct evidence for the relevant direction of the body axis.
    nearby = []
    for person in row['people']:
        nose = _observed(person, 'nose', size, .55)
        if nose and math.dist(nose, head) <= .13 * min(size):
            nearby.append((person, nose))
    if len(nearby) != 1:
        return None
    person, nose = nearby[0]
    if (person.get('ambiguous') or person.get('box_source') == 'interpolated'
            or sum(p['id'] == person['id'] for p in row['people']) != 1
            or person.get('detection_confidence', 1.) < .5):
        return None
    joint = 'knee' if upright else 'hip'
    for side in ('left_', 'right_'):
        point = _observed(person, side + joint, size, .55 if upright else .45)
        if point and (point[1] - nose[1]) * (1 if upright else -1) > .12 * size[1]:
            return person['id'], nose[0]


def _stance(world, indices, ground, upright):
    points, low, high = world
    head = points[indices['head']].mean(0)
    chest = points[indices['torso']].mean(0)
    legs = [indices['shin.' + s] for s in 'LR']
    if upright:
        valid = (head[2] > chest[2] + .09 and chest[2] > high[legs, 2].max() + .15
                 and abs(low[legs, 2].min() - ground) < .02)
    else:
        support = [indices[tag] for tag in ('head', 'forearm.L', 'forearm.R')]
        valid = (head[2] < chest[2] - .10 and chest[2] < low[legs, 2].min() - .15
                 and abs(low[support, 2].min() - ground) < .02)
    if valid:
        return head, chest


def resolve_crossing(scene, cast, start, end, hits, *, camera, fixed, planted, motion):
    """Try one unambiguous crossing. Preserve every planted inter-frame offset."""
    if (not motion or not camera or camera.data.type != 'PERSP' or not any(h['severe'] for h in hits)
            or max(h['penetration_m'] for h in hits) > _MAX_DEPTH_CM / 100):
        return {}
    pair = _pair(hits[0])
    if not pair or any(_pair(h) != pair for h in hits):
        return {}
    mover, base = pair
    links = {link.root.name: link for link in motion.links.values()}
    if (not planted or mover not in planted or mover in fixed or not _movable(cast[mover])
            or any(k not in links for k in pair)
            or links[mover].held or links[mover].shoes or links[mover].solids):
        return {}
    floor = links[base].ground.get('z')
    if floor is None or floor != links[mover].ground.get('z'):
        return {}
    fps = scene.render.fps / scene.render.fps_base
    fade = max(4, round(.2 * fps))
    first, last = hits[0]['frame'], hits[-1]['frame']
    if (first - fade < start or not 1 <= last - first <= .3 * fps
            or {h['frame'] for h in hits} != set(range(first, last + 1))):
        return {}
    lo, weights, _ = next(_windows(hits, start, end, fade))
    ramps = set(np.flatnonzero(np.diff(weights)) + lo)
    if not ramps.isdisjoint(planted[mover]):
        return {}
    rows = {r['frame']: r for r in motion.shot_rows}
    parts = _geometry(cast)
    indices = {k: {tag: i for i, (tag, _, _) in enumerate(parts[k])} for k in pair}
    current, subframe = scene.frame_current, scene.frame_subframe
    samples = []
    try:
        for f, weight in enumerate(weights, lo):
            row = rows.get(f)
            if not row or row.get('excluded') or row.get('shot') != rows[lo].get('shot'):
                return {}
            scene.frame_set(f)
            world = _pose(parts)
            front = _stance(world[mover], indices[mover], floor, True)
            back = _stance(world[base], indices[base], floor, False)
            if not front or not back:
                return {}
            matrix = _camera(scene, camera, motion.size)
            a = _track(row, _pixels(matrix, front[0]), motion.size, True)
            b = _track(row, _pixels(matrix, back[0]), motion.size, False)
            if f == lo:
                if not a or not b or a[0] == b[0]:
                    return {}
                ids = a[0], b[0]
                gap = abs(a[1] - b[1])
                origin, anchor = front[1], back[1]
            # A clipped outgoing ramp may have one unobserved final frame.
            if not a or not b:
                if not (f == end == last + 1 and not a and not b and
                        all(p['id'] not in ids for p in row['people'])):
                    return {}
            elif (a[0], b[0]) != ids:
                return {}
            eye = np.asarray(camera.matrix_world.translation)
            ray = eye - front[1]
            ray[2] = 0.
            distance = np.linalg.norm(ray)
            if distance < 1. or np.linalg.norm(back[1] - anchor) > .10:
                return {}
            ray /= distance
            if first <= f <= last:
                # The authored chest already passes in front of the support.
                # Require actual travel through world space and closing tracks.
                axis = np.asarray(camera.matrix_world)[:3, 2]
                if ((front[1] - back[1])[:2] @ axis[:2] < .03 or (front[1] - origin) @ ray < .12
                        or abs(a[1] - b[1]) > gap - .04 * min(motion.size)):
                    return {}
            samples.append((world, weight, distance, matrix, front[0]))
            if f == first:
                direction = ray
        offsets = {k: np.zeros(3) for k in cast}
        # One world-space vector through the whole run keeps planted intervals
        # invariant even with an animated camera. Test the entire cosine ramp.
        minimum = math.ceil(max(h['penetration_m'] for h in hits) * 100)
        for cm in range(minimum, _MAX_DEPTH_CM + 1):
            if np.abs(np.diff(weights)).max() * cm > 5:
                break
            step = direction * (cm / 100)
            for world, weight, distance, matrix, head in samples:
                delta = step * weight
                offsets[mover] = delta
                if (np.linalg.norm(delta) > .06 * distance
                        or math.dist(_pixels(matrix, head), _pixels(matrix, head + delta)) > .02 * min(motion.size)
                        or any(mover in (a, b) for a, b, *_ in _contacts(world, offsets))):
                    break
            else:
                move = np.zeros((end - start + 1, 2))
                move[lo - start:lo - start + len(weights)] = weights[:, None] * step[:2]
                return _bake(scene, cast, start, end, {mover: move})
        return {}
    finally:
        scene.frame_set(current, subframe=subframe)
