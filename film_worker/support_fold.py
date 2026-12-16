"""Recover a foreshortened leg between an inverted extension and a folded landing."""
import math
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .support_inversion import _turn
else:
    from contact_math import TAGS, _rotations, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from support_inversion import _turn


def _stripe(gray, size, points):
    """Sample along the projected leg and neighboring parallel lines."""
    if gray is None or gray.ndim != 2:
        return
    height, width = gray.shape
    uv = points * (np.array([width, height]) / size) - .5
    if not np.isfinite(uv).all() or uv.min() < 0 or (uv >= [width - 1, height - 1]).any():
        return
    x, y = np.moveaxis(uv.astype(int), -1, 0)
    dx, dy = np.moveaxis(uv - np.floor(uv), -1, 0)
    return ((gray[y, x] * (1 - dx) + gray[y, x + 1] * dx) * (1 - dy) +
            (gray[y + 1, x] * (1 - dx) + gray[y + 1, x + 1] * dx) * dy)


def _shortening(images, size, hips, axis):
    """Require disappearance in two stages, first the shoe end, then the thigh.

    An unchanged high leg, a blank wall or a uniformly moving background
    cannot locate the remaining short section after the tracker loses it.
    """
    along = np.arange(4, 20) / 20
    across = np.arange(-6, 7) / 40
    normal = np.array([-axis[1], axis[0]])
    rays = along[None, :, None] * axis + across[:, None, None] * normal
    samples = [_stripe(image, size, hip + rays) for image, hip in zip(images, hips)]
    if any(v is None for v in samples):
        return
    high, short, low = samples
    middle = np.abs(across) <= .025
    tone = np.median(high[middle])
    if np.mean(abs(high[middle] - tone) < 14) < .78:
        return
    # The entire distal section must have cleared the high silhouette.
    if any(np.mean(abs(v[middle, 9:] - tone) > 16) < .80 for v in (short, low)):
        return
    remaining = (abs(short - tone) < 14) & (abs(low - tone) > 25)
    lines = np.flatnonzero(remaining[:, :6].sum(1) >= 5)
    if len(lines) < 3 or np.diff(lines).max() > 1:
        return
    extent = np.flatnonzero(remaining[lines].mean(0) > .55)
    if not len(extent) or not 5 <= extent[-1] <= 8:
        return
    return hips[1] + along[extent[-1]] * axis + np.mean(across[lines]) * normal


def _revealed(rows, pairs, projected, a, j, size):
    """A previously hidden actor is visible again behind the lowering leg.

    This corroborates a release. Never treat that person's legs as IK goals.
    """
    before, first, following = rows[:3]
    f, h = first['frame'], size[1]
    hip, _, ankle = CHAINS[j]
    x0, x1 = sorted(projected[f][a][k][0] for k in (hip, ankle))
    for b, identity in pairs[f].items():
        if (b == a or b in pairs[f - 1] or pairs[f + 1].get(b) != identity
                or any(p['id'] == identity for p in before['people'])):
            continue
        for row in (first, following):
            people = [p for p in row['people'] if p['id'] == identity]
            if (len(people) != 1 or people[0].get('ambiguous') or people[0].get('box_source') == 'interpolated'
                    or people[0].get('detection_confidence', 0) < .60):
                break
            nose = _observed(people[0], 'nose', size, .7)
            if not nose or not x0 < nose[0] < x1 or nose[1] > projected[f][a][hip][1] - .13 * h:
                break
            if not any((p := _observed(people[0], k, size, .65)) and x0 < p[0] < x1 and p[1] > nose[1] + .25 * h
                       for k in ('left_knee', 'right_knee')):
                break
        else:
            return b


def _runs(rows, pairs, projected, a, j, size):
    """Only a short, unpaired release between verified holds on one take."""
    hip, knee, ankle = CHAINS[j]
    h = size[1]
    for i in range(1, len(rows) - 3):
        if (not rows[i - 1].get('repeat_previous') or rows[i].get('repeat_previous')
                or rows[i + 1].get('repeat_previous') or not rows[i + 2].get('repeat_previous')):
            continue
        stop = i + 3
        while stop < len(rows) and rows[stop].get('repeat_previous'):
            stop += 1
        if stop == len(rows) or stop - i > 5:
            continue
        group = rows[i - 1:stop + 1]
        f = rows[i]['frame']
        if any(r.get('excluded') or r.get('shot') != group[0].get('shot') or r['frame'] != f + n - 1
               or a not in projected.get(r['frame'], {}) for n, r in enumerate(group)):
            continue
        if any(a in pairs[r['frame']] for r in group[1:-1]):
            continue
        cast = [projected[r['frame']][a] for r in group]
        if not all(all(k in p for k in (hip, knee, ankle, 'nose')) for p in cast):
            continue
        high, short, low, landing = (np.array([p[hip], p[knee], p[ankle]]) for p in (*cast[:3], cast[-1]))
        axis = high[2] - high[0]
        # The authored leg must already have left its peak but still reach
        # laterally over the reappearing actor. Do not initiate a descent.
        if (axis[1] > -.24 * h or abs(axis[0]) < .20 * h or cast[0]['nose'][1] < high[0, 1] + .15 * h
                or abs(short[2, 0] - short[0, 0]) < .22 * h or short[2, 1] < short[0, 1]
                or (short[2, 0] - short[0, 0]) * axis[0] <= 0 or low[2, 1] < short[2, 1]
                or landing[2, 1] < h or abs(landing[2, 0] - landing[0, 0]) > .14 * h
                or abs(cast[1]['nose'][1] - short[0, 1]) > .18 * h):
            continue
        other = _revealed(group, pairs, projected, a, j, size)
        if other is None:
            continue
        end = _shortening([r.get('luma') for r in group[:3]], size, (high[0], short[0], low[0]), axis)
        if end is None:
            continue
        # Use the last visible section as the apex of a flexed knee. Once
        # hidden, follow the next authored knee and ankle relative to the hip.
        near = np.stack((end, end + .35 * (short[0] - end)))
        down = low[0] + (landing[1:] - landing[0]) * [[.38, .72], [.42, .90]]
        yield range(f, group[-1]['frame']), other, near, down


def _options(pose, j, ref, matrix, goal, scale, floor, prior=None):
    """Vary depth and swivel while bending the knee about its existing hinge."""
    hip, knee, ankle = _chain(pose, j, ref)
    upper, lower = knee - hip, ankle - knee
    axis = np.cross(upper, lower)
    norm = np.linalg.norm(axis)
    xy = _pixels(matrix, hip)
    basis = matrix[:2, :3] - np.outer(xy, matrix[2, :3])
    ray = np.cross(*basis)
    if norm < .005 * scale**2 or np.linalg.norm(ray) < 1e-8:
        return
    axis /= norm
    bend = math.atan2(norm, upper @ lower)
    ray /= np.linalg.norm(ray)
    right = basis[0] / np.linalg.norm(basis[0])
    frame = np.stack((right, np.cross(ray, right), ray))
    grid = np.meshgrid(np.arange(-40, 41, 10), np.arange(-75, 80, 10), np.arange(-50, 51, 10),
                       np.arange(45, 146, 10))
    yaw, tilt, twist, flex = np.radians(np.stack(grid, -1).reshape(-1, 4)).T
    yaw += math.atan2(goal[0, 1] - xy[1], goal[0, 0] - xy[0])
    aim = np.column_stack((np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), np.sin(tilt))) @ frame
    rotation = _rotations(aim * twist[:, None]) @ _rotations(_turn(upper, aim))
    knees = hip + rotation @ upper
    ankles = (rotation @ _rotations(axis * (flex - bend)[:, None])) @ lower + knees
    screen = _pixels(matrix, np.stack((knees, ankles), axis=1))
    angle = np.arccos(np.clip((rotation.trace(axis1=1, axis2=2) - 1) / 2, -1, 1))
    loss = np.sum((screen - goal)**2, axis=(1, 2))
    length = np.linalg.norm(goal[1] - xy) + np.linalg.norm(goal[0] - xy)
    cost = loss + (.065 * length)**2 * (angle**2 + .35 * (flex - bend)**2 + .5 * twist**2)
    if prior is not None:
        # Image-equivalent knees can swing through opposite depth branches.
        # Prefer the shin orientation closest to the preceding fold.
        previous = prior[j + 1, :3, :3] @ ref
        cost += (.32 * length / scale)**2 * np.sum((ankles - knees - previous)**2, axis=1)
    valid = (np.isfinite(cost) & (angle < math.radians(85)) & (ankles[:, 2] > floor + .1 * scale)
             & (ankles[:, 2] < knees[:, 2]) & (loss < (.20 * length)**2))
    for i in np.argsort(np.where(valid, cost, np.inf), kind='stable')[:32]:
        if not valid[i]:
            break
        delta = np.zeros((8, 3))
        skew = rotation[i] - rotation[i].T
        delta[j] = skew[[2, 0, 1], [1, 2, 0]] * (.5 * angle[i] / max(math.sin(angle[i]), 1e-10))
        delta[j + 1] = axis * (flex[i] - bend)
        yield delta


def _solve(motion, a, j, frames, other, near, down, poses, matrices):
    from support_handoff import _clear, _world

    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    support = {a: (SimpleNamespace(floor=[floor + .025 * scale]), [])}
    keys = {}
    for f in frames:
        pose = poses[f][a]
        if (_world(shapes, pose, (j, j + 1))[1][:, 2].min() < floor + .04 * scale
                or matrices[f][2, :3] @ (poses[f][other][8, :3, 3] - pose[8, :3, 3]) < .2 * scale):
            return
        if f > frames.start + 1:
            # Repeat the same correction only if the underlying leg is held.
            if not np.allclose(pose[j:j + 2], poses[f - 1][a][j:j + 2], atol=1e-5):
                return
            candidates = [keys[f - 1][0]]
        else:
            goal = near if f == frames.start else down
            prior = keys[f - 1][1] if f - 1 in keys else None
            candidates = _options(pose, j, motion.refs[a][j], matrices[f], goal, scale, floor, prior)
        for delta in candidates:
            trial = moved(pose, delta)[0]
            if _clear((a, j), {**poses[f], a: trial}, motion.geometry, support, 0):
                keys[f] = delta, trial
                break
        else:
            return
    return keys


def fit_fold(motion, scene, shot, objects, joints, poses, matrices, pairs, projected, planted, occupied):
    from contact_cast import _movable
    from contact_solver import _bake
    from support_handoff import _editable

    changed = set()
    for a, parts in joints.items():
        root, links = objects[a], motion.links[a]
        if (links.ground.get('source') != 'explicit' or links.held or links.shoes or links.solids
                or any(x['actor'] == a for x in shot.get('handoffs', []))
                or any(a in (x['actor'], x['target']) for x in shot.get('reaches', []))):
            continue
        for j in (0, 2):
            for run in _runs(motion.shot_rows, pairs, projected, a, j, motion.size):
                frames = run[0]
                thigh, shin = parts[TAGS[j]], parts[TAGS[j + 1]]
                if (j not in motion.refs[a] or not _movable(dict(parts, root=root))
                        or set(thigh.children) != {shin} or shin.children
                        or any(any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or not _editable(ob)
                               for ob in (thigh, shin))
                        or not planted[root.name].isdisjoint(range(frames.start - 1, frames.stop))
                        or any((a, j) in occupied.get(f, ()) for f in frames)):
                    continue
                keys = _solve(motion, a, j, *run, poses, matrices)
                if keys:
                    _bake(scene, parts, {f: v[0] for f, v in keys.items()}, shot['start'], shot['end'])
                    for f, (_, pose) in keys.items():
                        poses[f][a] = pose
                    motion.changes[root.name]['fold_' + TAGS[j][-1]].extend(keys)
                    changed.add(root.name)
    return changed
