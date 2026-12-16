"""Recover sustained elbow bends on free arms during and after a declared reach."""
from collections import defaultdict
from itertools import groupby

import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
else:
    from contact_math import TAGS, _rotations, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed


def _signals(person, j, size):
    """Classify a raised forearm or a cross-body return in shoulder coordinates."""
    arm = CHAINS[j]
    shoulder, elbow, wrist = (_observed(person, k, size, c) for k, c in zip(arm, (.60, .55, .42)))
    opposite = _observed(person, CHAINS[10 - j][0], size)
    hip = _observed(person, CHAINS[j - 4][0], size)
    if not (shoulder and elbow and opposite and hip):
        return
    s, e, other, hip = np.array([shoulder, elbow, opposite, hip])
    height = hip[1] - s[1]
    if height < .09 * min(size) or abs(s[0] - other[0]) < .20 * height:
        return
    if not wrist:
        return s, e, None, None, False
    w = np.array(wrist)
    rise = e[1] - w[1]
    inward = np.sign(other[0] - s[0])
    if rise > .25 * height and w[1] < s[1] + .12 * height and e[1] > s[1] + .10 * height:
        action = 'raise'
    elif (inward * (w[0] - e[0]) > .30 * height and abs(w[0] - .5 * (s[0] + other[0])) < .25 * height
          and .24 * height < w[1] - s[1] < .85 * height and e[1] > s[1] + .20 * height):
        action = 'return'
    else:
        return
    strong = min(person['joints'][k]['confidence'] for k in arm) >= .60
    return s, e, w, action, strong


def _runs(samples, fps):
    """Only strong consecutive frames seed a run. A lone missing wrist can
    interpolate between similar forearms with observed shoulders and elbows.
    """
    data = dict(samples)
    for f, (s, e, w, action, _) in samples.items():
        if w is not None:
            continue
        a, b = samples.get(f - 1), samples.get(f + 1)
        if (not a or not b or not a[3] or a[3] != b[3]
                or np.linalg.norm((a[2] - a[1]) - (b[2] - b[1])) > .35 * np.linalg.norm(a[1] - a[0])):
            del data[f]
            continue
        data[f] = s, e, e + .5 * (a[2] - a[1] + b[2] - b[1]), a[3], False
    for _, group in groupby(enumerate(sorted(data)), lambda item: (item[1] - item[0], data[item[1]][3])):
        group = [f for _, f in group]
        strong = {f for f in group if data[f][4]}
        seeds = {k for f in strong if f - 1 in strong and f + 1 in strong for k in (f - 1, f, f + 1)}
        if not seeds:
            continue
        allowed = set(seeds)
        for _ in range(round(.2 * fps)):
            allowed.update(k for f in tuple(allowed) for k in (f - 1, f + 1) if group[0] <= k <= group[-1])
        for _, run in groupby(enumerate(sorted(allowed)), lambda item: item[1] - item[0]):
            yield {f: data[f] for _, f in run}


def _tracks(motion, shot, poses, matrices, pairs, locked, occupied, fps, free=None):
    # A later pairing to another identity must not inherit a reach even if
    # the new pairing has enough frames to form a strong gesture on its own.
    actors = defaultdict(set)
    cuts = {row['frame']: row.get('shot') for row in motion.shot_rows if not row.get('excluded')}
    for entry in shot.get('reaches', []):
        for key in ('actor', 'target'):
            a = entry[key]
            contact = range(entry['start'], entry['end'] + 1)
            identities = {(pairs[f][a], cuts[f]) for f in contact if f in cuts and a in pairs.get(f, {})}
            for track, cut in identities:
                actors[a, track, cut].update(range(entry['start'], entry['end'] + round(.9 * fps) + 1))
    samples = defaultdict(dict)
    for row in motion.shot_rows:
        f = row['frame']
        if row.get('excluded') or f not in poses:
            continue
        for a, track in pairs[f].items():
            key = a, track, cuts[f]
            if f not in actors.get(key, ()):
                continue
            people = [p for p in row['people'] if p['id'] == track]
            if len(people) != 1:
                continue
            person, pose = people[0], poses[f][a]
            if (person.get('ambiguous') or person.get('box_source') == 'interpolated'
                    or person.get('detection_confidence', 1.) < .5 or pose[9, 2, 3] <= pose[8, 2, 3]):
                continue
            shoulders = {CHAINS[k][0]: tuple(_pixels(matrices[f], pose[k, :3, 3])) for k in (4, 6)}
            if _reversed(person, shoulders, motion.size, 4):
                continue
            for j in (4, 6):
                if (a, j) in locked or (a, j) in occupied.get(f, ()):
                    continue
                signal = _signals(person, j, motion.size)
                if signal and (free is None or free(a, j, f)):
                    samples[a, j, track, row.get('shot')][f] = signal
    for (a, j, _, _), data in samples.items():
        for run in _runs(data, fps):
            yield a, j, run


def _turn(source, target):
    axis = np.cross(source, target)
    length = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(length, target @ source)
    return axis * (angle / np.maximum(length, 1e-10))[:, None]


def _trials(chain, matrix, elbow, wrist):
    """Sample the wrist viewing ray, then intersect the two fixed bone spheres.
    Swivels explore both elbow bends, including the branch missed by local IK.
    """
    root = chain[0]
    upper, lower = np.diff(chain, axis=0)
    a, b = np.linalg.norm(upper), np.linalg.norm(lower)
    # At each pixel, the two view planes fix a ray even for an orthographic lens.
    planes = matrix[:2] - np.array([elbow, wrist])[:, :, None] * matrix[2]
    axes = planes[:, :, :3]
    if (min(a, b) < 1e-7 or not np.isfinite(chain).all() or not np.isfinite(planes).all()
            or np.any(np.linalg.matrix_rank(axes) < 2)):
        return np.empty((0, 2, 3))
    rhs = -(axes @ root + planes[:, :, 3])
    x, y = np.linalg.pinv(axes) @ rhs[..., None]
    ray = np.cross(*axes[1])
    ray /= max(np.linalg.norm(ray), 1e-10)
    lines = y.ravel() + np.linspace(-.8, .65, 16)[:, None] * (a + b) * ray
    lengths = np.linalg.norm(lines, axis=1, keepdims=True)
    axis = lines / np.maximum(lengths, 1e-8)
    lengths = np.clip(lengths, max(abs(a - b), .26 * (a + b)), .98 * (a + b))
    return _swivels(upper, lower, axis, lengths, x.ravel())


def _swivels(upper, lower, axis, lengths, preferred):
    """Fixed-length elbow circles for one or more reachable wrist targets."""
    a, b = np.linalg.norm(upper), np.linalg.norm(lower)
    along = (a * a - b * b + lengths**2) / (2 * lengths)
    radius = np.sqrt(np.maximum(0., a * a - along**2))
    pole = preferred - (axis @ preferred)[:, None] * axis
    # An elbow on the wrist ray does not define a preferred bend plane.
    flat = np.linalg.norm(pole, axis=1) < 1e-8
    pole[flat] = np.cross(axis[flat], np.eye(3)[np.argmin(abs(axis[flat]), axis=1)])
    pole /= np.maximum(np.linalg.norm(pole, axis=1, keepdims=True), 1e-10)
    angles = np.radians(np.arange(-180, 180, 12))[:, None, None]
    circle = np.cos(angles) * pole + np.sin(angles) * np.cross(axis, pole)
    arm = axis * along + radius * circle
    fore = lengths * axis - arm
    first = _turn(upper, arm.reshape(-1, 3))
    second = _turn(lower, (_rotations(-first) @ fore.reshape(-1, 3, 1))[..., 0])
    return np.stack((first, second), axis=1)


def _error(points, matrix, target, px):
    screen = _pixels(matrix, points)
    offset = (screen - target) / px
    return np.sum(offset**2, axis=(1, 2)) + .65 * np.sum((offset[:, 1] - offset[:, 0])**2, axis=1)


def _options(pose, j, ref, matrix, sample, prior, fade):
    s, e, w, _, _ = sample
    chain = _chain(pose, j, ref)
    projected = _pixels(matrix, chain)
    # Shoulders are fixed. Correct the missed shape in shoulder coordinates,
    # retaining some absolute wrist position when the draft torso is offset.
    target = np.array([e, w]) + .4 * (projected[0] - s)
    bones = np.diff(chain, axis=0)
    span = np.linalg.norm(bones, axis=1).sum()
    px = np.linalg.norm(e - s) + np.linalg.norm(w - e)
    if px < 1 or not np.isfinite(projected).all() or np.linalg.norm(projected[1:] - target) < .05 * px:
        return
    trials = _trials(chain, matrix, *target)
    if not len(trials):
        return
    delta = np.zeros((len(trials) + 1, 8, 3))
    delta[1:, j:j + 2] = trials
    poses = moved(pose, delta)
    fore = poses[:, j + 1]
    elbows = fore[:, :3, 3]
    wrists = elbows + fore[:, :3, :3] @ ref
    points = np.stack((elbows, wrists), axis=1)
    cost = _error(points, matrix, target, px)
    valid = np.isfinite(cost) & (cost < cost[0] - .0005)
    cost += .002 * np.sum(delta**2, axis=(1, 2))
    relative = points - chain[0]
    if prior is not None:
        cost += .55 * np.sum(((relative - prior) / span)**2, axis=(1, 2))
        cost += .7 * np.sum(((relative[:, 1] - relative[:, 0] - prior[1] + prior[0]) / span)**2, axis=1)
    valid &= np.linalg.norm(delta, axis=2).max(axis=1) < np.radians(155)
    if fade < 1.:
        # Pick a complete bend before tapering it. Scoring a shortened turn
        # alone can favour near-180 degree rotations on the first frame.
        delta *= fade
        poses = moved(pose, delta)
        fore = poses[:, j + 1]
        elbows = fore[:, :3, 3]
        tapered = np.stack((elbows, elbows + fore[:, :3, :3] @ ref), axis=1)
        error = _error(tapered, matrix, target, px)
        valid &= error < error[0]
    for i in np.argsort(np.where(valid, cost, np.inf)):
        if not valid[i]:
            break
        yield delta[i, j:j + 2], poses[i], relative[i]


def fit_gestures(motion, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support):
    from contact_solver import _bake
    from contact_support import _sample
    from support_handoff import _clear

    start, end = shot['start'], shot['end']
    fps = scene.render.fps / scene.render.fps_base
    changes = defaultdict(dict)

    def free(a, j, f):
        if a not in support:
            links = motion.links[a]
            track = _sample(scene, dict(joints[a], root=objects[a]), links, start, end, False)
            support[a] = track, links.solids
        return support[a][0].bottom[TAGS[j + 1]][f - start] >= .05

    # Recover an earlier withdrawal before checking another participant's
    # new bend against it. Every accepted pose still clears the entire cast.
    tracks = _tracks(motion, shot, poses, matrices, pairs, locked, occupied, fps, free)
    for a, j, run in sorted(tracks, key=lambda item: min(item[2])):
        first, last = min(run), max(run)
        prior, ref = None, motion.refs[a][j]
        # A solved contact can leave the hand already folded in the right
        # direction. Tapering from the uncorrected pose would undo it first.
        if ((a, j) in occupied.get(first - 1, ()) and first - 1 in poses
                and pairs[first - 1].get(a) == pairs[first][a]
                and motion.shot_rows[first - start - 1].get('shot') == motion.shot_rows[first - start].get('shot')):
            before = _chain(poses[first - 1][a], j, ref)
            current = _chain(poses[first][a], j, ref)
            relative = before[1:] - before[0]
            desired = np.array(run[first][1:3]) - run[first][0]
            origin = _pixels(matrices[first], current[0])
            previous = _pixels(matrices[first], relative + current[0]) - origin
            draft = _pixels(matrices[first], current[1:]) - origin
            if np.linalg.norm(previous - desired) < np.linalg.norm(draft - desired):
                prior = relative
        taper_in = prior is None and first > start
        for f, sample in run.items():
            i = f - start
            fade = min(1., (f - first + 1) / 4 if taper_in else 1., 1. if last == end else (last - f + 1) / 4)
            for delta, trial, relative in _options(poses[f][a], j, ref, matrices[f], sample, prior, fade):
                if _clear((a, j), {**poses[f], a: trial}, motion.geometry, support, i):
                    changes[a].setdefault(f, np.zeros((8, 3)))[j:j + 2] = delta
                    poses[f][a] = trial
                    motion.changes[objects[a].name]['gesture_' + TAGS[j][-1]].append(f)
                    prior = relative
                    break
            else:
                prior = None
    for a, keys in changes.items():
        _bake(scene, joints[a], keys, start, end)
    return {objects[a].name for a in changes}
