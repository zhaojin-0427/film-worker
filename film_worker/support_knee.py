"""Align a cropped airborne knee between two verified source-frame holds."""
import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, clear_poses, contacts
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _projection
    from .support_inversion import _turn
else:
    from contact_math import PAIRS, TAGS, _rotations, clear_poses, contacts
    from motion_fit import CHAINS, _chain, _observed, _pixels, _projection
    from support_inversion import _turn


def _continuous(a, b):
    """Check the textured background above the airborne performer across a possible cut."""
    if a.shape != b.shape or min(a.shape) < 44:
        return False
    h, w = a.shape
    dy, dx = np.mgrid[-3:4, -10:11].reshape(2, -1)
    y, x = np.mgrid[4:int(h * .38) - 4:2, 11:w - 11:2].reshape(2, -1)
    prior = a[y, x].astype(float)
    current = b[y + dy[:, None], x + dx[:, None]].astype(float)
    error = np.abs(prior - current).clip(0, 30).mean(1)
    matched = current[error.argmin()]
    return (error.min() < 6 and min(prior.std(), matched.std()) > 10
            and np.corrcoef(prior, matched)[0, 1] > .93)


def _windows(rows):
    """A single moving frame separates two short holds, followed by a distinct exit."""
    for i in range(2, len(rows) - 3):
        if (not rows[i - 1].get('repeat_previous') or rows[i].get('repeat_previous')
                or rows[i + 1].get('repeat_previous') or not rows[i + 2].get('repeat_previous')):
            continue
        lo, hi = i - 1, i + 2
        while lo and rows[lo].get('repeat_previous'):
            lo -= 1
        while hi + 1 < len(rows) and rows[hi + 1].get('repeat_previous'):
            hi += 1
        if (not 2 <= i - lo <= 4 or hi - i > 4 or hi + 1 == len(rows)
                or any(r.get('excluded') or r.get('luma') is None or r['frame'] != n
                       for n, r in enumerate(rows[lo:hi + 2], rows[lo]['frame']))
                or any(r.get('shot') != rows[lo].get('shot') for r in rows[lo:i])
                or any(r.get('shot') != rows[i].get('shot') for r in rows[i:hi + 1])):
            continue
        views = [rows[n]['luma'] for n in (lo, i, i + 1, hi + 1)]
        if all(_continuous(a, b) for a, b in zip(views, views[1:])):
            yield rows[lo]['frame'], rows[i]['frame'], rows[hi]['frame']


def _raised(row, paired, size):
    """Require one unclaimed, cropped detection with a raised arm and missing legs."""
    options = []
    h = size[1]
    for p in row['people']:
        box = p.get('box')
        if (p['id'] in paired.values() or p.get('ambiguous') or p.get('box_source') == 'interpolated'
                or p.get('detection_confidence', 0) < .50 or not box or box[3] < .95 * h
                or box[2] - box[0] < .45 * h
                or any(_observed(p, k, size, .45) for j in (0, 2) for k in CHAINS[j])):
            continue
        for j in (4, 6):
            points = [_observed(p, k, size, c) for k, c in zip(CHAINS[j], (.50, .40, .55))]
            if all(points):
                arm = np.array(points)
                if np.diff(arm[:, 1]).max() < -.07 * h and np.ptp(arm[:, 0]) < .06 * h:
                    options.append((j, arm))
    if len(options) == 1:
        return options[0]


def _strip(image, other, size, center, vector, radius):
    """Score paired edges, internal consistency and motion without assuming a clothing colour."""
    grid = np.stack(np.meshgrid(*([np.arange(-3, 4)] * 4)), -1).reshape(-1, 4)
    left = center + .025 * size[1] * grid[:, :2]
    delta = vector + .025 * size[1] * grid[:, 2:]
    lengths = np.linalg.norm(delta, axis=1)
    normal = delta[:, ::-1] * [-1, 1] / np.maximum(lengths[:, None], 1e-6)
    t = np.linspace(.05, .95, 14)
    line = left[:, None] + t[None, :, None] * delta[:, None]
    offsets = np.array([0., .5, -.5, 1.35, -1.35]) * radius
    xy = line[:, :, None] + offsets[None, None, :, None] * normal[:, None, None]
    x, y = (xy / size * image.shape[::-1]).astype(int).transpose(3, 0, 1, 2)
    x = x.clip(0, image.shape[1] - 1)
    y = y.clip(0, image.shape[0] - 1)
    sample = image[y, x].astype(float)
    inner = sample[:, :, :3]
    core = np.median(inner, axis=2)
    edge = np.abs(sample[:, :, 3:] - core[:, :, None]).clip(0, 50)
    diff = np.abs(other[y[:, :, 0], x[:, :, 0]].astype(float) - core).clip(0, 42).mean(1)
    error = np.abs(core - np.median(core, axis=1)[:, None]).clip(0, 65).mean(1)
    error += np.abs(inner - core[:, :, None]).mean((1, 2))
    score = .4 * edge.mean((1, 2)) + .6 * edge.min(2).mean(1) + .48 * diff - .95 * error
    score -= .65 * np.linalg.norm(grid, axis=1) + 3. * np.abs(grid[:, 3 if vector[1] == 0 else 2])
    score[np.any((line < 0) | (line >= size), axis=(1, 2)) | (lengths < .89 * np.linalg.norm(vector))] = -np.inf
    k = score.argmax()
    if score[k] > 14 and diff[k] > 10:
        return np.array([left[k], left[k] + delta[k]])


def _rays(m, origin, radius, uv):
    """Try both depths of a projected point on a fixed-length bone."""
    inv = np.linalg.inv(m[:, :3])
    eye = -inv @ m[:, 3]
    rays = np.c_[uv, np.ones(len(uv))] @ inv.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    offset = origin - eye
    along = (rays * offset).sum(1)
    distance = np.sqrt((along**2 + radius**2 - (offset * offset).sum(-1)).clip(0))
    depth = along[:, None] + [-1, 1] * distance[:, None]
    return (eye + depth[:, :, None] * rays[:, None]).reshape(-1, 3)


def _fit(pose, j, tip, m, goal, shapes, scale, floor, height):
    hip, knee, ankle = _chain(pose, j, tip)
    u, v = knee - hip, ankle - knee
    grid = np.stack(np.meshgrid(*([[-1., 0., 1.]] * 4)), -1).reshape(-1, 2, 2)
    target = goal + np.concatenate((grid * .025, grid * .05)) * height
    mid = _rays(m, hip, np.linalg.norm(u), target[:, 0])
    end = _rays(m, mid, np.linalg.norm(v), target[:, 1].repeat(2, axis=0))
    mid = mid.repeat(2, axis=0)
    x, y = mid - hip, end - mid
    # Follow the original plane of the knee or elbow as far as a bounded
    # twist permits. Rebuild rigid rotations even for rays missing the sphere.
    swing = _rotations(_turn(u, x))
    axis = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    start, normal = swing @ np.cross(u, v), np.cross(x, y)
    phi = np.arctan2((np.cross(start, normal) * axis).sum(1), (start * normal).sum(1))
    upper = _rotations(np.clip(phi, -1., 1.)[:, None] * axis) @ swing
    bend = _turn(v, (upper.transpose(0, 2, 1) @ y[..., None])[..., 0])
    trial = np.broadcast_to(pose, (len(x), *pose.shape)).copy()
    trial[:, j, :3, :3] = upper @ pose[j, :3, :3]
    trial[:, j + 1, :3, :3] = upper @ _rotations(bend) @ pose[j + 1, :3, :3]
    trial[:, j + 1, :3, 3] = hip + upper @ u
    shin = trial[:, j + 1]
    new = shin[:, :3, 3]
    points = _pixels(m, np.stack([new, new + shin[:, :3, :3] @ tip], axis=1))
    error = np.linalg.norm((points - goal) / height, axis=2)
    angle = np.arccos(((np.trace(upper, axis1=1, axis2=2) - 1) / 2).clip(-1, 1))
    cost = (error**2).sum(1) + .0008 * (angle**2 + (bend**2).sum(1))
    low = (shin[:, 2, :3] @ shapes[j + 1].vertices.T).min(1) + new[:, 2]
    ok = ((error.max(1) < .115) & (angle < np.radians(135)) & (np.linalg.norm(bend, axis=1) < np.radians(105))
          & (low > floor + .01 * scale))
    ids = np.flatnonzero(ok)
    ids = ids[np.argsort(cost[ids], kind='stable')[:120]]
    if len(ids):
        ids = ids[clear_poses(shapes, trial[ids], .0002 * scale, PAIRS)]
        if len(ids):
            return trial[ids[0]]


def _candidate(a, window, arm, frames, matrices, tip, height):
    first, f, last = window
    j, observed = arm
    # The clip must already describe the opposite leg passing from a long
    # lateral extension to a downward fold. Only refine its timing and shape.
    old, now, after = [_pixels(matrices[n], _chain(frames[n][a], 6 - j, tip)) for n in (first, f, f + 1)]
    shoulder = _pixels(matrices[f + 1], frames[f + 1][a][j, :3, 3])
    if not np.isfinite([old, now, after]).all() or not np.isfinite(shoulder).all():
        return
    direction = np.sign(old[2, 0] - old[0, 0])
    width = abs(old[2, 0] - old[0, 0])
    if (width < .50 * height or direction * (now[2, 0] - now[0, 0]) < .40 * height
            or now[1, 1] - now[2, 1] < .12 * height or after[1, 1] - after[0, 1] < .15 * height
            or np.linalg.norm(after[0] - now[0]) > .10 * height or np.linalg.norm(now[0] - old[0]) > .16 * height
            or np.linalg.norm(shoulder - observed[0]) > .12 * height):
        return
    # Require the preceding pass to have actually held the camera and pose.
    for start, end in ((first, f - 1), (f + 1, last)):
        for n in range(start + 1, end + 1):
            if (not np.allclose(frames[n][a], frames[start][a], rtol=0, atol=1e-5)
                    or not np.allclose(matrices[n], matrices[start], rtol=0, atol=1e-4)):
                return
    return old, now, width, direction


def _solve(motion, a, parts, window, arm, frames, matrices, evidence):
    from contact_cast import _contacts
    from contact_support import _tip
    from support_handoff import _world

    first, f, last = window
    j, observed = arm
    side = 6 - j
    size = motion.size
    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    rows = motion.shot_rows
    views = [rows[n - rows[0]['frame']]['luma'] for n in (first, f, f + 1, last + 1)]
    start, bridge, held = [frames[n][a].copy() for n in (first, f, f + 1)]
    old, now, width, direction = evidence
    # Centre the search on a shortening leg span, using the incoming extended
    # leg as the scale. Contrast the fold with the next distinct exposure.
    near = now[0] + width * np.array([.33 * direction, -.10])
    far = near + width * np.array([-.05 * direction, -.02])
    goals = [
        _strip(views[0], views[1], size, old[1] + [0, -.09 * width], width * np.array([direction * .53, 0]), .088 * width),
        _strip(views[1], views[2], size, near, width * np.array([direction * .34, 0]), .08 * width),
        _strip(views[2], views[3], size, far, width * np.array([0, .44]), .092 * width),
    ]
    if any(g is None for g in goals):
        return
    # The higher-confidence edge strip ends before the shoe. Preserve the
    # boundary of the original extension and allow for the distal cap.
    goals[0][1] += .5 * (old[2] - goals[0][1])
    goals[2][1] += .14 * (goals[2][1] - goals[2][0])
    # The isolated pose has a misplaced shoulder under an observed raised
    # wrist. Transfer only the better aligned upper body around the same hip.
    bridge[4:] = held[4:]
    bridge[4:, :3, 3] += frames[f][a][8, :3, 3] - held[8, :3, 3]
    target = observed[1:].copy()
    target[1] += .2 * (target[1] - target[0])
    bridge = _fit(bridge, j, _tip(parts[TAGS[j + 1]]), matrices[f], target, shapes, scale, floor, size[1])
    if bridge is None:
        return
    tip = _tip(parts[TAGS[side + 1]])
    keys = {}
    for n, base, goal, end in zip((first, f, f + 1), (start, bridge, held), goals, (f - 1, f, last)):
        trial = _fit(base, side, tip, matrices[n], goal, shapes, scale, floor, size[1])
        if trial is None:
            return
        for k in range(n, end + 1):
            world = {b: _world(motion.geometry[b][0], trial if a == b else p, range(len(TAGS)))
                     for b, p in frames[k].items()}
            if (world[a][1][:, 2].min() < floor + .01 * scale or contacts(shapes, trial, .0001 * scale)
                    or any(a in (b, c) for b, c, *_ in _contacts(world))):
                return
            keys[k] = trial
    return keys


def _write_leg(scene, root, parts, keys, j, shot):
    from contact_solver import _curves
    from mathutils import Matrix

    for k in (j, j + 1):
        ob = parts[TAGS[k]]
        values = {}
        for n in range(max(min(keys) - 1, shot['start']), min(max(keys) + 1, shot['end']) + 1):
            scene.frame_set(n)
            q = ob.rotation_quaternion.copy()
            if n in keys:
                parent = root.matrix_world.to_quaternion() if k == j else Matrix(keys[n][j, :3, :3]).to_quaternion()
                q = parent.inverted() @ Matrix(keys[n][k, :3, :3]).to_quaternion()
                q.make_compatible(values.get(n - 1, ob.rotation_quaternion))
            values[n] = q
        for n, q in values.items():
            ob.rotation_quaternion = q
            ob.keyframe_insert(data_path='rotation_quaternion', frame=n)
        for curve in _curves(ob):
            for key in curve.keyframe_points:
                if key.co.x in values:
                    key.interpolation = 'LINEAR'


def fit_knee(motion, scene, shot, objects, joints, poses, matrices, pairs, projected, planted):
    from contact_cast import _movable
    from contact_support import _tip
    from support_handoff import _editable, _world
    from support_plant import _write

    changes = set()
    for window in _windows(motion.shot_rows):
        first, f, last = window
        arm = _raised(motion.shot_rows[f - shot['start']], pairs.get(f, {}), motion.size)
        if not arm or any(n not in poses for n in range(first, last + 1)):
            continue
        candidates = {}
        for a, parts in joints.items():
            if any(a in pairs.get(n, {}) for n in range(first, last + 1)):
                continue
            tip = _tip(parts[TAGS[7 - arm[0]]])
            evidence = _candidate(a, window, arm, poses, matrices, tip, motion.size[1])
            if evidence:
                candidates[a] = evidence
        if len(candidates) != 1:
            continue
        a, evidence = next(iter(candidates.items()))
        parts, links, root = joints[a], motion.links[a], objects[a]
        shapes, scale = motion.geometry[a]
        if (links.ground.get('source') != 'explicit' or links.held or links.shoes or links.solids
                or any(a in (r['actor'], r.get('target')) for r in [*shot.get('reaches', []), *shot.get('handoffs', [])])
                or not planted[root.name].isdisjoint(range(first - 1, last + 1))
                or any(_world(shapes, poses[n][a], range(len(TAGS)))[1][:, 2].min() < links.ground['z'] + .01 * scale
                       for n in range(first, last + 1))
                or not _movable(dict(parts, root=root))
                or any(any(ob.lock_rotation) or not _editable(ob) or ob.rotation_mode != 'QUATERNION'
                       for ob in parts.values())):
            continue
        keys = _solve(motion, a, parts, window, arm, poses, matrices, evidence)
        if not keys:
            continue
        _write(scene, root, parts, {f: keys[f]}, {}, shot['start'], last)
        _write_leg(scene, root, parts, keys, 6 - arm[0], shot)
        for n, p in keys.items():
            poses[n][a] = p
            projected[n][a] = _projection(matrices[n], p, motion.refs[a], motion.centers[a])
        motion.changes[root.name]['knee'].extend(sorted(keys))
        changes.add(root.name)
    return changes
