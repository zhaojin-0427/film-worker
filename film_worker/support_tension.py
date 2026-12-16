"""Continue a visible pull across an occluded sleeve, without declaring a new 3D grip."""
import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, clear_poses, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .motion_tension import _person, evidence
    from .support_gesture import _trials
    from .support_pair_touch import _free, _lean, _verify, _write, rollback
    from .support_reach import _ARM, _cap, _gap
else:
    from contact_math import PAIRS, TAGS, clear_poses, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from motion_tension import _person, evidence
    from support_gesture import _trials
    from support_pair_touch import _free, _lean, _verify, _write, rollback
    from support_reach import _ARM, _cap, _gap


def _distance(lines, palm):
    """Closest point on either bone, in image pixels or world metres."""
    start = lines[..., :-1, :]
    axis = np.diff(lines, axis=-2)
    delta = palm - start
    along = np.sum(delta * axis, axis=-1) / np.maximum(1e-9, np.sum(axis**2, axis=-1))
    return np.linalg.norm(delta - np.clip(along, 0., 1.)[..., None] * axis, axis=-1).min(axis=-1)


def _follow(pose, j, tip, previous, geometry, matrix, goals, weights, partner, contour=None):
    """Solve a fixed-length arm in the camera, keeping its bend and depth continuous."""
    shapes, scale = geometry
    origin = pose[j, :3, 3]
    chain = _chain(previous, j, tip)
    chain += origin - chain[0]
    turns = _trials(chain, matrix, *goals)
    if not len(turns):
        return
    seed = pose.copy()
    seed[j:j + 2, :3, :3] = previous[j:j + 2, :3, :3]
    seed[j + 1, :3, 3] = chain[1]
    delta = np.zeros((len(turns) + 1, 8, 3))
    delta[1:, j:j + 2] = turns
    options = moved(seed, delta)
    lower = options[:, j + 1]
    points = np.stack((lower[:, :3, 3], lower[:, :3, 3] + lower[:, :3, :3] @ tip), axis=1)
    screen = _pixels(matrix, points)
    error = (screen - goals) / np.array(weights)[:, None]
    cost = np.sum(error**2, axis=(1, 2)) + np.sum((points - chain[1:])**2, axis=(1, 2)) / (.14 * scale)**2
    cost += np.sum(delta**2, axis=(1, 2))
    if contour is not None:
        palm, world, length = contour
        lines = np.empty((len(points), 3, 2))
        lines[:, 0] = _pixels(matrix, origin)
        lines[:, 1:] = screen
        cost += (_distance(lines, palm) / (.105 * length))**2
        arms = np.concatenate((np.broadcast_to(origin, (len(points), 1, 3)), points), axis=1)
        cost += (_distance(arms, world) / (.16 * scale))**2
    order = np.argsort(cost, kind='stable')
    order = order[np.isfinite(cost[order])]
    pairs = [(i, k) for i, k in PAIRS if j in (i, k) or j + 1 in (i, k)]
    other, other_shapes = partner
    cross = [(i, k + len(shapes)) for i in (j, j + 1) for k in range(4, 9)]
    for off in range(0, len(order), 32):
        trial = options[order[off:off + 32]]
        valid = clear_poses(shapes, trial, .002 * scale, pairs)
        if not valid.any():
            continue
        cast = np.concatenate((trial, np.broadcast_to(other, trial.shape)), axis=1)
        valid &= clear_poses(shapes + other_shapes, cast, .004 * scale, cross)
        if valid.any():
            return trial[valid][0]


def _behind(shoulder, palm, length, sign):
    """A hidden arm trails the upper back, bending below the visible contour."""
    down = np.array([0., length])
    offset = palm - shoulder
    reach = np.linalg.norm(offset) / length
    elbow = shoulder + offset / max(1., reach) + .10 * down
    elbow[0] -= sign * max(0., 1.12 - reach) * .43 * length
    # Initially the upper arm is under the palm. As the shoulder recedes,
    # continue along the forearm instead of lengthening the upper arm.
    tip = palm + .04 * down + min(1., max(0., (1.28 - reach) / .38)) * length * np.array([-.74 * sign, .95])
    return np.stack((elbow, tip))


def _residual(a, b, j, k, tip, sleeve, m, signal):
    """Normalise image errors to the observed forearm, independent of the lens and resolution."""
    _, elbow, wrist, _ = signal
    arm = wrist - elbow
    point = _chain(a, j, tip)[-1]
    line = _chain(b, k, sleeve)
    hand = _pixels(m, point)
    length = np.linalg.norm(arm)
    return np.array([_distance(_pixels(m, line), hand) / length,
                     np.linalg.norm(hand - wrist - .36 * arm) / length, _distance(line, point)])


def _improves(before, after, scale):
    # Resist inventing a new gesture on an already connected pair. The new
    # contour must follow the image throughout, including the change of arm.
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        return False
    old, new = np.mean(before, axis=0), np.mean(after, axis=0)
    return (old[0] > .45 and new[0] < .5 * old[0] and new[1] <= old[1] + .05
            and new[2] < old[2] and np.max(after[:, 0]) <= .32 and np.max(after[:, 2]) <= .4 * scale)


def _torsos(a, b, signal, m, j, k, low, height, relief=0.):
    shoulder, elbow, wrist, seen = signal
    arm = wrist - elbow
    length, sign = np.linalg.norm(arm), np.sign(arm[0])
    # Carry the forward lean through the pull, then let the rising
    # partner turn away while its far elbow takes up the load.
    projected = _pixels(m, a[j, :3, 3])
    phase = np.clip(sign * (shoulder[0] - projected[0]) / (.5 * length), 0., 1.)
    rise = np.clip((b[8, 2, 3] - low) / height, 0., 1.)
    x = _lean(a, j, b[k, :3, 3], max(0., .20 + .115 * phase - .025 * rise - relief))
    y = _lean(b, k, a[j, :3, 3], .29 * (1. - rise))
    y = _lean(y, 10 - k, a[j, :3, 3], .14 * rise)
    if seen is not None:
        # When the incoming elbow is too far from the lead, allow both
        # torsos to cover the remaining distance instead of stretching.
        offset = (_pixels(m, y[11-k, :3, 3])[0] - seen[0]) * sign
        bend = np.clip(offset / length, 0., .65)
        y = _lean(y, 10 - k, a[j, :3, 3], .18 * bend)
        x = _lean(x, j, y[10 - k, :3, 3], .078 * bend)
    return x, y


def _rise(poses):
    low = min(p[1][8, 2, 3] for p in poses.values())
    return low, poses[max(poses)][1][8, 2, 3] - low


def _inclination(points, unit):
    dx, dy = points[:2].mean(axis=0) - points[2:].mean(axis=0)
    if -dy > .08 * unit and np.isfinite(dx) and np.isfinite(dy):
        return np.arctan2(dx, -dy)


def _relief(motion, poses, signals, switch, actor, j, k):
    """Ease excess lean between the last shoulder touch and the incoming sleeve."""
    matrices, pairs = motion.extension_context[:2]
    rows = {r['frame']: r for r in motion.shot_rows}
    frames = list(range(min(signals), switch + 1))
    low, height = _rise(poses)
    unit = min(motion.size)
    parts = [4, 6, 0, 2]
    # Leave both transitions alone. An immediate counter-rotation can sweep
    # the hand through the shoulder even when the integer poses are clear.
    amount = dict.fromkeys(frames, 0.)
    for f in frames[1:-1]:
        person = _person(rows[f], pairs[f][actor])
        if not person:
            continue
        points = [_observed(person, CHAINS[n][0], motion.size) for n in parts]
        if not all(points):
            continue
        a, b = poses[f]
        m = matrices[f]
        leaned, _ = _torsos(a, b, signals[f], m, j, k, low, height)
        target = _inclination(np.array(points), unit)
        before = _inclination(_pixels(m, a[parts, :3, 3]), unit)
        after = _inclination(_pixels(m, leaned[parts, :3, 3]), unit)
        if None not in (target, before, after):
            excess = (after - target) * np.sign(after - before)
            amount[f] = np.clip(excess, 0., min(abs(after - before), np.radians(7.)))
    # A missing observation also acts as a zero anchor. Use source time for
    # both ramps so the speed limit holds on variable frame rate material.
    for order in (frames, frames[::-1]):
        for prev, f in zip(order, order[1:]):
            dt = abs(rows[f]['time_s'] - rows[prev]['time_s'])
            amount[f] = min(amount[f], amount[prev] + np.radians(120.) * dt)
    return {f: v for f, v in amount.items() if v > 0.}


def _still(f, poses, matrices, signals, holds):
    # The wrist tracker can drift on identical images. Check the supporting
    # poses and shoulder pivots independently of the arms we are solving.
    if (f not in holds or f - 1 not in signals or (signals[f][3] is None) != (signals[f - 1][3] is None)
            or not np.allclose(matrices[f], matrices[f - 1], atol=.001, rtol=0)):
        return False
    for p, q in zip(poses[f], poses[f - 1]):
        if (not np.allclose(p[[0, 1, 2, 3, 8, 9]], q[[0, 1, 2, 3, 8, 9]], atol=1e-5, rtol=0)
                or not np.allclose(p[[4, 6], :3, 3], q[[4, 6], :3, 3], atol=1e-5, rtol=0)):
            return False
    return True


def _path(matrices, signals, switch, poses, geometry, tips, j, k, holds, relief):
    lead, back, sleeve = tips
    first = min(signals)
    prev, other = poses[first - 1]
    akeys, bkeys, residuals = {}, {}, []
    low, height = _rise(poses)
    if height < .10 * geometry[1][1]:
        return
    for f, (_, elbow, wrist, seen) in signals.items():
        m = matrices[f]
        a, b = poses[f]
        if _still(f, poses, matrices, signals, holds):
            x, y = prev, other
        else:
            arm = wrist - elbow
            length = np.linalg.norm(arm)
            sign = np.sign(arm[0])
            # The tracked joint ends at the wrist. The grasp lies beyond it,
            # first on top of a contour, then lifting the opposite sleeve.
            palm = wrist + .36 * arm + [0., .14 * length if f < switch else -.20 * length]
            x, y = _torsos(a, b, signals[f], m, j, k, low, height, relief.get(f, 0.))
            x = _follow(x, j, lead, prev, geometry[0], m, np.stack((elbow, palm)),
                        (.28 * length, .105 * length), (y, geometry[1][0]))
            if x is None:
                return
            point = _chain(x, j, lead)[-1]
            hand = _pixels(m, point)
            goals = _behind(_pixels(m, y[k, :3, 3]), hand, length, sign)
            base = _pixels(m, _chain(y, k, back)[1:])
            base += np.array([[0., .28], [-.27 * sign, .51]]) * length
            mix = np.clip((f - switch + 1) / 3., 0., 1.)
            goals += mix * (base - goals)
            y = _follow(y, k, back, other, geometry[1], m, goals, (.155 * length, .174 * length),
                        (x, geometry[0][0]), (hand, point, length) if f < switch else None)
            if y is None:
                return
            # Anticipate the visible elbow by a short motion from the authored pose.
            blend = np.clip(1. - (switch - f) / 4., 0., 1.)
            if blend:
                base = _pixels(m, _chain(y, 10 - k, sleeve)[1:])
                goals = np.stack((signals[switch][3] if seen is None else seen, hand))
                goals = base + blend * (goals - base)
                if seen is not None:
                    goals[1] -= .13 * arm
                y = _follow(y, 10 - k, sleeve, other, geometry[1], m, goals, (.115 * length, .10 * length),
                            (x, geometry[0][0]), (hand, point, length) if seen is not None else None)
                if y is None:
                    return
        side, end = (k, back) if seen is None else (10 - k, sleeve)
        residuals.append([_residual(left, right, j, side, lead, end, m, signals[f])
                          for left, right in ((a, b), (x, y))])
        akeys[f], bkeys[f] = prev, other = x, y
    before, after = np.transpose(residuals, (1, 0, 2))
    if _improves(before, after, geometry[1][1]):
        return akeys, bkeys


def _solve(motion, scene, shot, objects, joints, row, switch, signals, planted):
    from contact_solver import _pose

    a, b = row['actor'], row['target']
    j, k = _ARM[row['side']], _ARM[row['target_side']]
    matrices, _, locked, occupied, _ = motion.extension_context
    hands = {(c, i) for c in (a, b) for i in (4, 6)}
    segment = dict(row, start=row['end'] + 1, end=shot['end'])
    if (hands & locked or any(f not in matrices or hands.intersection(occupied.get(f, ())) for f in signals)
            or any(not _free(motion, shot, objects[c], joints[c], c, segment) for c in (a, b))):
        return
    cap = _cap(joints[a][TAGS[j + 1]])
    scene.frame_set(row['end'])
    if _gap(cap, _pose(joints[a])[j + 1], joints[b][TAGS[k]], 'shoulder') > .035 * motion.geometry[a][1]:
        return
    poses = {}
    for f in range(row['end'], shot['end'] + 1):
        scene.frame_set(f)
        poses[f] = _pose(joints[a]), _pose(joints[b])
        if any(p[9, 2, 3] <= p[8, 2, 3] for p in poses[f]):
            return
    if poses[shot['end']][1][8, 2, 3] - poses[min(signals)][1][8, 2, 3] < .15 * motion.geometry[b][1]:
        return
    tips = cap[0], _cap(joints[b][TAGS[k + 1]])[0], _cap(joints[b][TAGS[11 - k]])[0]
    from support_headroom import offsets

    # The projected crown only depends on the torso. Set the root height
    # before solving the three arm chains so they meet in the same pose.
    low, height = _rise(poses)
    guides = {f: _torsos(*poses[f], signals[f], matrices[f], j, k, low, height)[1]
              for f in range(switch, shot['end'] + 1)}
    drops = offsets(motion, objects[b], b, guides, switch, planted)
    holds = {r['frame'] for r in motion.shot_rows if r.get('repeat_previous')}
    geometry = motion.geometry[a], motion.geometry[b]
    relief = _relief(motion, poses, signals, switch, a, j, k)
    for changes in (drops, {}) if drops else ({},):
        trial = poses.copy()
        for f, amount in changes.items():
            p, q = poses[f]
            trial[f] = p, q.copy()
            trial[f][1][:, 2, 3] -= amount
        for offsets_by_frame in (relief, {}) if relief else ({},):
            path = _path(matrices, signals, switch, trial, geometry, tips, j, k, holds, offsets_by_frame)
            if path and _apply(motion, scene, shot, objects[b], joints, a, b, j, k, path, changes):
                return True


def _apply(motion, scene, shot, root, joints, a, b, j, k, path, drops):
    from support_handoff import _curves

    saved = {}
    try:
        if drops:
            curve = next(c for c in _curves(root) if c.data_path == 'location' and c.array_index == 2)
            frames = range(min(drops) - 1, shot['end'] + 1)
            values = {f: curve.evaluate(f) - drops.get(f, 0.) for f in frames}
            saved[curve] = frames, {p.co.x: p.co.y for p in curve.keyframe_points if p.co.x in frames}
            for f, v in values.items():
                curve.keyframe_points.insert(f, v, options={'FAST'}).interpolation = 'LINEAR'
            curve.update()
        for c, arms, keys in ((a, (j,), path[0]), (b, (k, 10 - k), path[1])):
            channels = [(8, None)] + [pair for i in arms for pair in ((i, 8), (i + 1, i))]
            if not _write(scene, shot, joints[c], keys, channels, saved):
                return
        if _verify(motion, scene, joints, min(path[0]), max(path[0]), shot['end'], a, b,
                   lower_from=min(drops, default=None)):
            if drops:
                motion.changes[root.name]['headroom'] = sorted(drops)
            saved.clear()
            return True
    finally:
        rollback(saved)


def fit_tension(motion, scene, shot, objects, joints, planted):
    """The inferred interval is separate from the measured reach in the report."""
    if not getattr(motion, 'extension_context', None):
        return {}
    current, sub = scene.frame_current, scene.frame_subframe
    changed = {}
    try:
        for row in shot.get('reaches', ()):
            result = evidence(motion, shot, row)
            if result and _solve(motion, scene, shot, objects, joints, row, *result, planted):
                for c in (row['actor'], row['target']):
                    changed[objects[c].name] = sorted(result[1])
        return changed
    finally:
        scene.frame_set(current, subframe=sub)
