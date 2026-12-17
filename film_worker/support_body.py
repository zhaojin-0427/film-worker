"""Fit an uninterrupted, independently grounded L3 stance in the original camera."""
import numpy as np

if __package__:
    from .contact_math import TAGS, contacts
    from .motion_fit import CHAINS, _chain, _observed, _same_view
    from .motion_pairing import pair_tracks
    from .support_cartwheel import _low
else:
    from contact_math import TAGS, contacts
    from motion_fit import CHAINS, _chain, _observed, _same_view
    from motion_pairing import pair_tracks
    from support_cartwheel import _low


_LANDMARKS = ('nose', *(name for chain in CHAINS.values() for name in chain))
_TORSO = {chain[0] for chain in CHAINS.values()}
_FREE = {'framing', *(chain[-1] for chain in CHAINS.values())}


def _observations(rows, pairs, projected, a, support, size):
    """Require direct evidence for both sides throughout one continuous shot."""
    track = pairs[rows[0]['frame']].get(a)
    if track is None:
        return
    required = _TORSO | {CHAINS[j][-1] for j in support}
    result = {}
    for row in rows:
        f = row['frame']
        if pairs[f].get(a) != track:
            return
        person = next(p for p in row['people'] if p['id'] == track)
        if not .6 <= person.get('detection_confidence', 0.) <= 1:
            return
        image = projected[f][a]
        # Require an independent landmark beyond both shoulders, hips and
        # loaded ankles before considering any temporal evidence.
        points = {k: p for k in _LANDMARKS if (p := _observed(person, k, size))}
        if not required < points.keys() <= image.keys():
            return
        for j in support:
            ankle = CHAINS[j][-1]
            if (person.get('foot_state', {}).get(ankle) in ('raised_candidate', 'slide_candidate')
                    or np.linalg.norm(np.subtract(points[ankle], image[ankle])) > .045 * size[1]):
                return
        for part in ('hip', 'shoulder'):
            left, right = 'left_' + part, 'right_' + part
            span = points[left][0] - points[right][0]
            if abs(span) < .025 * size[1] or span * (image[left][0] - image[right][0]) <= 0:
                return
        for side in ('left_', 'right_'):
            y = [points[side + name][1] for name in ('shoulder', 'hip', 'knee', 'ankle') if side + name in points]
            if min(np.diff(y)) < .045 * size[1] or ('nose' in points and points['nose'][1] >= y[0]):
                return
        result[f] = {k: (p, person['joints'][k]['confidence']) for k, p in points.items()}
    return result


def _bridge(rows, targets, projected, a, size):
    """Carry a consistent correction across one dropout, keeping the draft's motion."""
    inferred = {}
    for i in range(2, len(rows) - 2):
        f = rows[i]['frame']
        if any(r.get('repeat_previous') for r in rows[i - 1:i + 3]):
            continue
        times = [r.get('pts', r['frame']) for r in rows[i - 1:i + 2]]
        if not times[0] < times[1] < times[2]:
            continue
        t = (times[1] - times[0]) / (times[2] - times[0])
        edges = (f - 2, f - 1, f + 1, f + 2)
        for name in _LANDMARKS:
            if name in targets[f] or name not in projected[f][a] or any(name not in targets[n] for n in edges):
                continue
            delta = np.array([np.subtract(targets[n][name][0], projected[n][a][name]) for n in edges])
            if (np.linalg.norm(delta, axis=1).max() > .10 * size[1]
                    or np.linalg.norm(np.ptp(delta, axis=0)) > .02 * size[1] or delta[1] @ delta[2] <= 0):
                continue
            point = projected[f][a][name] + (1 - t) * delta[1] + t * delta[2]
            if np.all((point >= 0) & (point < size)):
                inferred.setdefault(f, {})[name] = (point, min(targets[n][name][1] for n in edges))
    return inferred


def _stance(pose, shapes, scale, floor):
    low = _low(pose, shapes, floor) / scale
    if (low.min() < -.00001 or low[4:].min() < .10 or pose[8, 2, 2] < .65
            or min(low[0], low[2]) < .18 or any(.002 < low[j] < .025 for j in (1, 3))):
        return ()
    return tuple(j for j in (0, 2) if low[j + 1] <= .002)


def _feet(pose, support, tips):
    return np.array([_chain(pose, j, tips[j])[2, :2] for j in support])


def _bake(scene, joints, a, actor, channels, frames, keys, axes, geometry, floor, support, tips, feet):
    """Accept the actual interpolated feet. Never pull a floating pose down to a floor."""
    from contact_cast import _contacts
    from contact_solver import _pose
    from support_balance_bake import _STEPS, _rollback, _write
    from support_handoff import _world

    shapes, scale = geometry[a]
    saved = {}
    try:
        scene.frame_set(frames.start)
        _write(actor, channels, frames, keys, axes, saved)
        for tick in range(frames.start * _STEPS, frames[-1] * _STEPS + 1):
            f, sub = divmod(tick, _STEPS)
            scene.frame_set(f, subframe=sub / _STEPS)
            pose = _pose(actor)
            if not sub:
                axis = np.asarray(actor['root'].matrix_world)[:3, :3]
                if not (np.abs(pose - keys[f]).max() <= 1e-5 and np.abs(axis - axes[f]).max() <= 1e-5):
                    return False
            expected = feet[f] if not sub else feet[f] + (feet[f + 1] - feet[f]) * (sub / _STEPS)
            error = np.linalg.norm(_feet(pose, support, tips) - expected, axis=1)
            if (not error.max() <= (.001 if sub else .0001) * scale or _stance(pose, shapes, scale, floor) != support
                    or contacts(shapes, pose, .0001 * scale)):
                return False
            if len(joints) > 1:
                world = _world(shapes, pose, range(len(TAGS)))
                for b, parts in joints.items():
                    if b != a:
                        other = _world(geometry[b][0], _pose(parts), range(len(TAGS)))
                        if next(_contacts({a: world, b: other}), None):
                            return False
        saved.clear()
        return True
    finally:
        _rollback(saved)


def _fit(motion, scene, joints, a, root, frames, poses, views, projected, pairs):
    from contact_support import _tip
    from support_balance_bake import _channels

    actor = dict(joints[a], root=root)
    channels = _channels(actor)
    if not channels:
        return
    geometry, floor = motion.geometry[a], motion.links[a].ground['z']
    original = {f: poses[f][a] for f in frames}
    support = _stance(original[frames.start], *geometry, floor)
    if not support or any(_stance(original[f], *geometry, floor) != support for f in frames[1:]):
        return
    rows, size = motion.shot_rows, motion.size
    targets = _observations(rows, pairs, projected, a, support, size)
    if not targets:
        return
    tips = {j: _tip(actor[TAGS[j + 1]]) for j in support}
    feet = {f: _feet(p, support, tips) for f, p in original.items()}
    if np.linalg.norm(np.stack(list(feet.values())) - feet[frames.start], axis=2).max() > .004 * geometry[1]:
        return
    from motion_body import continuous, solve_body

    refs, center = motion.refs[a], motion.centers[a]
    inferred = _bridge(rows, targets, projected, a, size)
    changes, axes, keys = [], {}, original.copy()
    for row, f in zip(rows, frames):
        scene.frame_set(f)
        axes[f] = np.array(root.matrix_world)[:3, :3]
        if f > frames.start and row.get('repeat_previous'):
            if (not _same_view(views[f], views[f - 1])
                    or not np.allclose(original[f], original[f - 1], atol=5e-6, rtol=1e-6)):
                return
            if changes and changes[-1] == f - 1:
                keys[f], axes[f] = keys[f - 1], axes[f - 1]
                changes.append(f)
            continue
        solved = solve_body(keys[f], axes[f], views[f], refs, tips, center, geometry, floor, support,
                            targets[f] | inferred.get(f, {}), size[1])
        if solved is not None:
            keys[f], axes[f] = solved
            changes.append(f)
    if len(changes) < 2 or not continuous(original, keys, refs, center, geometry[1]):
        return
    if _bake(scene, joints, a, actor, channels, frames, keys, axes, motion.geometry, floor, support, tips, feet):
        for f in changes:
            for name in inferred.get(f, {}):
                frames_used = motion.inferred[root.name][name]
                if f not in frames_used:
                    frames_used.append(f)
        return changes


def fit_body(motion, scene, shot, objects, joints, camera, planted, fixed=()):
    """Preserve interactions, specialized fits, existing foot locks and ambiguous tracks."""
    frames, rows = range(shot['start'], shot['end'] + 1), motion.shot_rows
    if (shot.get('reaches') or shot.get('handoffs') or shot.get('holds') or motion.reaches
            or len(rows) != len(frames) or len(rows) < 3 or not rows[0].get('shot')
            or any(r['frame'] != f or r.get('shot') != rows[0]['shot'] or r.get('excluded') or not r['people']
                   for r, f in zip(rows, frames))):
        return set()
    candidates = []
    for a in joints:
        root, links = objects[a], motion.links[a]
        if (root.name in fixed or links.held or links.shoes or links.solids or links.ground.get('source') != 'explicit'
                or not CHAINS.keys() <= motion.refs[a].keys() or motion.changes.get(root.name, {}).keys() - _FREE
                or not planted[root.name].issuperset(frames[:-1])):
            continue
        candidates.append(a)
    if not candidates:
        return set()
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        poses, views, projected = motion._sample(scene, rows, joints, camera)
        pairs = pair_tracks(rows, projected, *motion.size)
        fitted = set()
        for a in candidates:
            changes = _fit(motion, scene, joints, a, objects[a], frames, poses, views, projected, pairs)
            if changes:
                motion.changes[objects[a].name]['body_fit'] = changes
                fitted.add(objects[a].name)
        return fitted
    finally:
        scene.frame_set(current, subframe=sub)
