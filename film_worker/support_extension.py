"""Keep an observed extended hand near the same arm after a declared touch."""
from collections import defaultdict

import numpy as np

if __package__:
    from .contact_math import TAGS, _points, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .support_reach import _ARM, _cap
else:
    from contact_math import TAGS, _points, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from support_reach import _ARM, _cap


def _follow(motion, shot, row, poses, matrices, pairs, occupied):
    """A brief loss of pairing may be bracketed by the same two identities."""
    a, b = row['actor'], row['target']
    j, k = _ARM[row['side']], _ARM[row['target_side']]
    first = row['end']
    s, t = (pairs[first].get(name) for name in (a, b))
    if s is None or t is None or s == t or row['part'] not in ('upper_arm', 'forearm'):
        return {}
    source_id = motion.shot_rows[first - shot['start']].get('shot')
    result, paired, direct = {}, first, first
    for f in range(first, shot['end'] + 1):
        sample = motion.shot_rows[f - shot['start']]
        if (f not in poses or sample.get('excluded') or sample.get('shot') != source_id or
                f > first and any(hand in occupied.get(f, ()) for hand in ((a, j), (b, k)))):
            break
        match = motion.reaches.get(f, {}).get((s, row['side']))
        if match and match[:2] != (t, row['target_side']):
            break
        chains = []
        for name, track, arm in ((a, s, j), (b, t, k)):
            ids = pairs[f]
            if ids.get(name, track) != track or (name not in ids and track in ids.values()):
                break
            people = [p for p in sample['people'] if p['id'] == track]
            if len(people) != 1:
                break
            person = people[0]
            pose = poses[f][name]
            shoulders = {CHAINS[n][0]: tuple(_pixels(matrices[f], pose[n, :3, 3])) for n in (4, 6)}
            if (person.get('ambiguous') or person.get('box_source') == 'interpolated'
                    or person.get('detection_confidence', 1.) < .5 or pose[9, 2, 3] <= pose[8, 2, 3]
                    or _reversed(person, shoulders, motion.size, arm)):
                break
            chains.append([_observed(person, key, motion.size, .55 if n == 1 else .60)
                           for n, key in enumerate(CHAINS[arm])])
        if len(chains) != 2:
            break
        if a in pairs[f] and b in pairs[f]:
            paired = f
        if f - paired > 2:
            break
        if not all(map(all, chains)):
            if f == first or f - direct > 2:
                break
            continue
        source, target = np.array(chains)
        direction = source[2] - source[0]
        length = np.linalg.norm(direction)
        offset = target[1] - source[2]
        distance = np.linalg.norm(offset)
        if (length < .10 * min(motion.size) or not .08 * length < distance < .47 * length
                or direction @ offset < .88 * length * distance
                or np.linalg.norm(source[2] - source[1]) < .35 * length
                or np.linalg.norm(source[1] - source[0]) < .32 * length
                or np.linalg.norm(target[1] - target[0]) < .45 * length):
            break
        if f > first and np.linalg.norm(offset - prior) > .14 * length:
            break
        prior = offset
        direct = f
        result[f] = source, target
    result = {f: obs for f, obs in result.items() if f <= paired}
    if len(result) < 5 or first + 1 not in result:
        return {}
    del result[first]
    # Only interpolate between agreeing direct observations. In particular,
    # a predicted wrist alone cannot continue the hold beyond a release.
    frames = list(result)
    for lo, hi in zip(frames, frames[1:]):
        for f in range(lo + 1, hi):
            result[f] = np.array(result[lo]) + (np.subtract(result[hi], result[lo]) * ((f - lo) / (hi - lo)))
    return dict(sorted(result.items()))


def _distance(cap, arm):
    """Projected convex hull separation using both sets of edge normals."""
    axes = []
    for points in (np.broadcast_to(cap, (len(arm), *cap.shape)), arm):
        i, j = np.triu_indices(points.shape[1], 1)
        edge = points[:, i] - points[:, j]
        axes.append(edge[:, :, ::-1] * [-1., 1.])
    axes = np.concatenate(axes, axis=1)
    axes /= np.maximum(np.linalg.norm(axes, axis=2, keepdims=True), 1e-8)
    x, y = (points @ axes.transpose(0, 2, 1) for points in (cap, arm))
    return np.maximum(x.min(1) - y.max(1), y.min(1) - x.max(1)).max(1)


def _fit(pose, k, ref, shapes, matrix, cap, source, target, previous, clear):
    shoulder, elbow, wrist = _chain(pose, k, ref)
    uv = _pixels(matrix, elbow)
    length = np.linalg.norm(source[2] - source[0])
    # Keep the fitted wrist. Rotate the receiving arm toward the hand,
    # allowing its elbow to bend independently of its shoulder.
    grad = matrix[:2, :3] - np.outer(uv, matrix[2, :3])
    toward = grad.T @ (source[0] - source[2])
    axes = np.cross([elbow - shoulder, wrist - elbow], toward)
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-8)
    grid = np.stack(np.meshgrid(np.arange(0, 31, 2), np.arange(-30, 31, 3)), axis=-1).reshape(-1, 2)
    options = np.radians(grid)[:, :, None] * axes
    angles = np.zeros((len(options) + 1, 8, 3))
    angles[1:, k:k + 2] = options
    trial = moved(pose, angles)
    fore = trial[:, k + 1]
    elbows = _pixels(matrix, fore[:, :3, 3])
    wrists = _pixels(matrix, fore[:, :3, 3] + fore[:, :3, :3] @ ref)
    surfaces = [_pixels(matrix, _points(trial[:, i], shapes[i].vertices)) for i in (k, k + 1)]
    gap = np.minimum(*[_distance(cap, polygon) for polygon in surfaces])
    if gap[0] < .025 * length:
        return
    de = np.linalg.norm(elbows - target[1], axis=1)
    dw = np.linalg.norm(wrists - target[2], axis=1)
    delta = angles[:, k:k + 2]
    pole = np.linalg.norm(elbows - cap.mean(axis=0), axis=1)
    # A better silhouette cannot justify a reversal of the receiving arm.
    valid = ((de < de[0] + .18 * length) & (dw < dw[0] + .24 * length)
             & (gap < gap[0] - .01 * length) & (gap > -.035 * length)
             & ((wrists - elbows) @ (target[2] - target[1]) > 0))
    cost = (240 * (gap + .010 * length)**2 + .8 * de**2 + dw**2 + .3 * pole**2
            + (.25 * length)**2 * np.sum(delta**2, axis=(1, 2)))
    if previous is not None:
        cost += (.65 * length)**2 * np.sum((delta - previous)**2, axis=(1, 2))
    for index in np.argsort(cost, kind='stable'):
        if not cost[index] < cost[0]:
            break
        if valid[index] and clear(trial[index]):
            return angles[index], trial[index]


def fit_extension(motion, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support):
    from contact_solver import _bake
    from contact_support import _sample
    from support_handoff import _clear

    start, end = shot['start'], shot['end']
    changes = defaultdict(dict)
    for row in shot.get('reaches', []):
        a, b = row['actor'], row['target']
        j, k = _ARM[row['side']], _ARM[row['target_side']]
        if ((a, j) in locked or (b, k) in locked or motion.links[a].held or motion.links[b].held):
            continue
        goals = _follow(motion, shot, row, poses, matrices, pairs, occupied)
        if not goals:
            continue
        if b not in support:
            parts, links = dict(joints[b], root=objects[b]), motion.links[b]
            support[b] = _sample(scene, parts, links, start, end, False), links.solids
        cap_samples = _cap(joints[a][TAGS[j + 1]])
        corners = cap_samples[1:1 + len(cap_samples) // 2]
        for f, (source, target) in goals.items():
            if f in changes[b] or support[b][0].bottom[TAGS[k + 1]][f - start] <= .025:
                continue
            world = poses[f]
            fore = world[a][j + 1]
            cap = _pixels(matrices[f], corners @ fore[:3, :3].T + fore[:3, 3])
            prior = changes[b].get(f - 1)
            solved = _fit(world[b], k, motion.refs[b][k], motion.geometry[b][0], matrices[f], cap, source, target,
                          None if prior is None else prior[k:k + 2],
                          lambda trial: _clear((b, k), {**world, b: trial}, motion.geometry, support, f - start))
            if solved:
                changes[b][f], world[b] = solved
                motion.changes[objects[b].name]['extension_' + row['target_side']].append(f)
    for b, keys in changes.items():
        if keys:
            _bake(scene, joints[b], keys, start, end)
    return {objects[b].name for b, keys in changes.items() if keys}
