"""Measure cross-actor contacts and separate short runs by horizontal root motion."""
from itertools import combinations

import numpy as np

if __package__:
    from .support_solids import penetration
else:
    from support_solids import penetration


_LIMIT = .05  # metres per actor, independent of shot length or number of neighbours


def _geometry(cast):
    return {name: [(key, ob, np.array([v.co[:] for v in ob.data.vertices]))
                   for key, ob in actor.items() if key != 'root'] for name, actor in cast.items()}


def _pose(parts):
    world = {}
    for name, limbs in parts.items():
        points = []
        for _, ob, vertices in limbs:
            matrix = np.asarray(ob.matrix_world)
            points.append(vertices @ matrix[:3, :3].T + matrix[:3, 3])
        lo = np.stack([p.min(axis=0) for p in points])
        hi = np.stack([p.max(axis=0) for p in points])
        world[name] = points, lo, hi
    return world


def _contacts(world, offsets=None, weight=1.):
    for a, b in combinations(world, 2):
        left, low, high = world[a]
        right, lo, hi = world[b]
        delta = (offsets[b] - offsets[a]) * weight if offsets is not None else 0.
        overlap = (high[:, None] > lo + delta) & (hi + delta > low[:, None])
        for i, j in zip(*np.nonzero(overlap.all(axis=2))):
            hit = penetration(left[i], right[j] + delta)
            if hit and hit[0] > .0001:
                yield a, b, i, j, *hit


def between(scene, cast, start, end):
    if len(cast) < 2:
        return []
    current, subframe = scene.frame_current, scene.frame_subframe
    parts = _geometry(cast)
    hits = []
    try:
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            for a, b, i, j, depth, _ in _contacts(_pose(parts)):
                hits.append(dict(frame=frame, a=a + ' · ' + parts[a][i][0], b=b + ' · ' + parts[b][j][0],
                                 penetration_m=round(depth, 7), severe=depth >= .01))
    finally:
        scene.frame_set(current, subframe=subframe)
    return hits


def _movable(actor):
    root = actor['root']
    animation = root.animation_data
    if (root.parent or any(root.lock_location[:2]) or
            set(root.children_recursive) != set(actor.values()) - {root} or
            any(ob.constraints or (ob.animation_data and ob.animation_data.drivers) for ob in actor.values())):
        return False
    if not animation:
        return True
    if animation.nla_tracks or (animation.action and animation.action.users > 1):
        return False
    if animation.action:
        for layer in animation.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if any(c.data_path == 'location' and (c.modifiers or c.lock or c.mute) for c in bag.fcurves):
                        return False
    return True


def _windows(hits, start, end, fade):
    # One translation through a run avoids alternating sides when the nearest
    # contacting faces change. Cosine ramps never overlap neighbouring runs.
    frames = [hit['frame'] for hit in hits]
    boundaries = [0, *(np.flatnonzero(np.diff(frames) >= 2 * fade) + 1), len(hits)]
    for begin, stop in zip(boundaries, boundaries[1:]):
        first, last = frames[begin], frames[stop - 1]
        lo, hi = max(first - fade, start), min(last + fade, end)
        t = np.arange(lo, hi + 1)
        distance = np.maximum(0, np.maximum(first - t, t - last))
        yield lo, .5 + .5 * np.cos(np.pi * distance / fade), hits[begin:stop]


def _separate(samples, movable):
    offsets = {name: np.zeros(3) for name in samples[0][0]}
    # Project the worst remaining contact, including third parties and fades.
    # Only accept a trajectory that clears the entire window within the budget.
    for _ in range(12 * len(movable)):
        worst = None
        for world, eye, weight in samples:
            for a, b, i, j, depth, normal in _contacts(world, offsets, weight):
                if worst is None or depth > worst[0]:
                    worst = depth, normal, a, b, world[a][0][i], world[b][0][j], eye, weight
        if worst is None:
            return offsets
        depth, normal, a, b, left, right, eye, weight = worst
        active = [name for name in (a, b) if name in movable]
        if not active or weight < 1e-6:
            break
        direction = normal[:2].copy()
        if eye is not None:
            ray = (left[:, :2].mean(0) + right[:, :2].mean(0)) * .5 - eye
            ray /= max(np.linalg.norm(ray), 1e-8)
            direction = .15 * direction + .85 * (ray @ direction) * ray
        direction /= max(np.linalg.norm(direction), 1e-8)
        projection = normal[:2] @ direction
        if projection < 1e-5:
            break
        step = min(.025, (depth + .0006) / (projection * weight)) / len(active)
        for name in active:
            offsets[name][:2] += direction * (step if name == b else -step)
            if np.linalg.norm(offsets[name]) > _LIMIT:
                return None
    return None


def _bake(scene, cast, start, end, moves):
    # Sample the full shot first: inserting keys can alter sparse Bezier handles.
    def locations():
        result = {name: np.empty_like(delta) for name, delta in moves.items()}
        for i, frame in enumerate(range(start, end + 1)):
            scene.frame_set(frame)
            for name in moves:
                result[name][i] = cast[name]['root'].location[:2]
        return result

    before = locations()
    for name, delta in moves.items():
        root = cast[name]['root']
        for axis in range(2):
            if delta[:, axis].any():
                for i, value in enumerate(before[name][:, axis] + delta[:, axis]):
                    root.location[axis] = float(value)
                    root.keyframe_insert(data_path='location', index=axis, frame=start + i)
    changes = {}
    for name, values in locations().items():
        actual = values - before[name]
        if not np.allclose(actual, moves[name], atol=1e-5, rtol=0):
            raise ValueError(f'{name} 的多人接触位移未能安全写入，请检查根节点动画')
        lengths = np.linalg.norm(actual, axis=1)
        changes[name] = dict(corrected_numbers=(np.flatnonzero(lengths > 1e-6) + start).tolist(),
                             max_shift_m=float(lengths.max()))
    return changes


def repair_cast(scene, cast, start, end, hits, *, camera=None, fixed=(), planted=None):
    """Bake only independent, unconstrained roots. Re-audit the result with between()."""
    if not hits or len(cast) < 2:
        return {}
    current, subframe = scene.frame_current, scene.frame_subframe
    parts = _geometry(cast)
    eligible = {name for name, actor in cast.items() if name not in fixed and _movable(actor)}
    fade = max(3, round(.16 * scene.render.fps / scene.render.fps_base))
    moves = {}
    try:
        for lo, weights, run in _windows(hits, start, end, fade):
            ramps = set(np.flatnonzero(np.diff(weights)) + lo)
            pairs = [(hit['a'].rsplit(' · ', 1)[0], hit['b'].rsplit(' · ', 1)[0]) for hit in run]
            involved = {name for pair in pairs for name in pair}
            movable = {name for name in eligible & involved if ramps.isdisjoint((planted or {}).get(name, ()))}
            if any(hit['penetration_m'] > _LIMIT * sum(name in movable for name in pair)
                   for hit, pair in zip(run, pairs)):
                continue
            samples = []
            for i, weight in enumerate(weights):
                scene.frame_set(lo + i)
                eye = np.array(camera.matrix_world.translation)[:2] if camera else None
                samples.append((_pose(parts), eye, weight))
            offsets = _separate(samples, movable)
            for name, delta in (offsets or {}).items():
                if np.linalg.norm(delta) > 1e-6:
                    if name not in moves:
                        moves[name] = np.zeros((end - start + 1, 2))
                    moves[name][lo - start:lo - start + len(weights)] = weights[:, None] * delta[:2]
        return _bake(scene, cast, start, end, moves) if moves else {}
    finally:
        scene.frame_set(current, subframe=subframe)
