"""Transfer support during a widening step under an established shoulder pull."""
import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, contacts, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .support_pair_foot import _bend, _support
    from .support_pair_touch import _write, rollback
else:
    from contact_math import PAIRS, TAGS, contacts, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from support_pair_foot import _bend, _support
    from support_pair_touch import _write, rollback


def _goals(poses, j, vertex, level):
    """Intersect the reachable ground disks of the hips over this hold."""
    hips = np.stack([p[j, :3, 3] for p in poses])
    knees = np.stack([p[j + 1, :3, 3] for p in poses])
    reach = np.linalg.norm(hips - knees, axis=1) + np.linalg.norm(vertex)
    radii = (.9998 * reach)**2 - (hips[:, 2] - level)**2
    if radii.min() <= 0:
        return
    low = (hips[:, :2] - np.sqrt(radii[:, None])).max(0)
    high = (hips[:, :2] + np.sqrt(radii[:, None])).min(0)
    if (low >= high).any():
        return
    xy = np.stack(np.meshgrid(*np.linspace(low, high, 21).T), -1).reshape(-1, 2)
    feasible = (np.sum((xy[:, None] - hips[:, :2])**2, axis=2) < radii).all(1)
    return xy[feasible]


def _hold(motion, a, j, frames, poses, seen, *, wide=False):
    """Choose one reachable inside corner, world point and knee bend plane for a hold."""
    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    matrices = motion.extension_context[0]
    ref, vertices = motion.refs[a][j], shapes[j + 1].vertices
    first = poses[frames.start]
    inside = first[2 - j, :3, 3] - first[j, :3, 3]
    distal = vertices[np.linalg.norm(vertices, axis=1) > .8 * np.linalg.norm(ref)]
    best, choice = np.inf, None
    for vertex in distal[(distal @ first[j + 1, :3, :3].T @ inside).argsort()[-2:]]:
        points = _goals([poses[f] for f in frames], j, vertex, floor + .0005 * scale)
        if points is None or not len(points):
            continue
        turns = np.radians(np.arange(-180, 180, 12 if wide else 15))
        xy = np.repeat(points, len(turns), axis=0)
        twist = np.tile(turns, len(points))
        cost = np.zeros(len(xy))
        previous = None
        for f in frames:
            angles, drop = _bend(poses[f], j, vertex, xy, twist, 0., floor, scale)
            shins = moved(poses[f], angles)[:, j + 1]
            knee = shins[:, :3, 3]
            gap = (shins[:, 2, :3] @ vertices.T).min(1) + knee[:, 2] - floor
            actual = knee + shins[:, :3, :3] @ vertex
            valid = ((gap > .00049 * scale) & (drop < 1e-7 * scale) & (gap < .00051 * scale)
                     & (np.linalg.norm(actual[:, :2] - xy, axis=1) < 1e-5 * scale)
                     & (np.linalg.norm(angles, axis=2).max(1) < np.radians(55)))
            if not valid.any():
                break
            if f in seen:
                ankle = knee + shins[:, :3, :3] @ ref
                error = _pixels(matrices[f], np.stack((knee, ankle), 1)) - seen[f]
                # During the transfer the shoe extends outwards beyond the
                # ankle. Prefer a small outward bias to a collapsed stance.
                if wide and frames[-1] != max(poses):
                    outward = seen[f][1, 0] - _pixels(matrices[f], poses[f][8, :3, 3])[0]
                    error[:, 1, 0] -= np.sign(outward) * .014 * min(motion.size)
                weights = [[.8, .5], [2.8, 1.4]] if wide else [[1., .5], [2., .7]]
                cost += np.sum((error * weights)**2, axis=(1, 2)) / (.05 * min(motion.size))**2
            cost += np.sum(angles**2, axis=(1, 2))
            if previous is not None:
                cost += np.sum((knee - previous)**2, axis=1) / (.021 * scale)**2
            previous = knee[valid]
            xy, twist, cost = xy[valid], twist[valid], cost[valid]
        else:
            k = cost.argmin()
            if cost[k] < best:
                best, choice = cost[k], (vertex, xy[k], twist[k])
    return choice


def _steer(xy, level, scale, matrix, hip, ankle, t, unit):
    """Move the free foot toward its observed image column in the ground plane."""
    x = ankle + np.sign(ankle - _pixels(matrix, hip)[0]) * .009 * unit
    plane = matrix[0] - x * matrix[2]
    norm = plane[:2] @ plane[:2]
    if norm < 1e-10 or not np.isfinite(norm):
        return xy
    error = plane @ np.array([*xy, level + .04 * scale, 1.])
    return xy - .65 * np.sin(np.pi * t)**2 * plane[:2] * error / norm


def _step(motion, a, j, poses, seen, shift, land, approach, exchange=None):
    """Overlap the two plants at transfer and settle both feet at the end."""
    scale = motion.geometry[a][1]
    floor = motion.links[a].ground['z']
    k = 2 - j
    spans = [(j, range(min(poses), shift + 1)), (k, range(shift, max(poses) + 1)),
             (j, range(land, max(poses) + 1))]
    if exchange:
        middle, late = exchange
        spans[1:2] = [(k, range(shift, middle + 1)), (j, range(middle, late + 1)),
                      (k, range(late, max(poses) + 1))]
    anchors = [_hold(motion, a, n, frames, poses, seen[n], wide=bool(exchange)) for n, frames in spans]
    if not all(anchors):
        return
    keys = {f: np.zeros((8, 3)) for f in poses}
    for (n, frames), (vertex, xy, swivel) in zip(spans, anchors):
        for f in frames:
            keys[f] += _bend(poses[f], n, vertex, xy[None], np.array([swivel]), 0., floor, scale)[0][0]
    for f in range(shift - approach + 1, shift):
        keys[f][k:k + 2] = keys[shift][k:k + 2] * (.5 + .5 * np.cos(np.pi * (shift - f) / approach))
    # Move out as the shoulder releases, then follow the hip into the landing.
    # On the swing _bend's reach deficit is clearance, never a root offset.
    for i in range(len(spans) - 2):
        n, contact = spans[i]
        start, end = contact[-1], spans[i + 2][1].start
        origin, point, angle = anchors[i]
        target, goal, turn = anchors[i + 2]
        for f in range(start + 1, end):
            t = (f - start) / (end - start)
            s = .5 - .5 * np.cos(np.pi * t)
            v = origin + (target - origin) * s
            if exchange:
                xy = point + (goal - point) * s
                guide = seen[n].get(f, seen[n].get(f - 1))
                if guide is not None:
                    xy = _steer(xy, floor, scale, motion.extension_context[0][f], poses[f][8, :3, 3],
                                guide[1, 0], t, min(motion.size))
            else:
                xy = point + (goal - point) * (.6 * (.5 - .5 * np.cos(np.pi * min(1., 3 * t))) + .4 * s)
            twist = angle + s * ((turn - angle + np.pi) % (2 * np.pi) - np.pi)
            level = floor + .024 * scale * np.sin(np.pi * t)**2
            bend = np.radians(6 if exchange else 10)
            keys[f] += _bend(poses[f], n, v, xy[None], np.array([twist]), bend, level, scale)[0][0]
    return {f: moved(poses[f], delta)[0] for f, delta in keys.items()}, spans


def _improves(motion, a, seen, end, poses, keys, *, contact_start=None):
    """Require a sustained width deficit and a better fit to both observed legs."""
    matrices = motion.extension_context[0]
    late = [f > end for f in seen[0]]
    if sum(late) < 3:
        return False
    source = np.array([[seen[j][f] for j in (0, 2)] for f in seen[0]])
    width = source[:, 0, 1, 0] - source[:, 1, 1, 0]

    def errors(samples):
        image = np.array([_pixels(matrices[f], [_chain(samples[f], j, motion.refs[a][j])[1:] for j in (0, 2)])
                          for f in seen[0]])
        deficit = np.abs(width) - np.sign(width) * (image[:, 0, 1, 0] - image[:, 1, 1, 0])
        return np.mean((image - source)**2), deficit

    before, missing = errors(poses)
    after, remaining = errors(keys)
    unit = min(motion.size)
    if contact_start is not None:
        during = [contact_start <= f <= end for f in seen[0]]
        if (np.max(remaining[during]) > .06 * unit
                or np.mean(abs(remaining[during])) > np.mean(abs(missing[during])) + .01 * unit):
            return False
    return (np.median(missing[late]) > .075 * unit and after < .8 * before
            and np.mean(abs(remaining[late])) < .6 * np.mean(abs(missing[late])))


def _observations(motion, a, row, frames):
    matrices, pairs, locked, occupied, _ = motion.extension_context
    both = {(a, j) for j in (0, 2)}
    if (both & locked or [s['frame'] for s in motion.shot_rows] != list(frames)
            or any(f not in matrices or both.intersection(occupied.get(f, ())) for f in frames)):
        return
    support = _support(motion.shot_rows, pairs, a, row, motion.size)
    if not support:
        return
    j, lead = support
    k = 2 - j
    other, widths, confirmed = {}, [], set()
    for sample in motion.shot_rows:
        f = sample['frame']
        if f not in lead:
            continue
        identity = pairs[f][a]
        if list(pairs[f].values()).count(identity) != 1:
            return
        person = next(p for p in sample['people'] if p['id'] == identity)
        values = [_observed(person, tag, motion.size, .6) for tag in CHAINS[k][1:]]
        state = person.get('foot_state', {}).get(CHAINS[k][2])
        if (not all(values) or values[1][1] - values[0][1] < .07 * min(motion.size)
                or state == 'raised_candidate'):
            return
        if state == 'support_candidate' and f > row['end']:
            confirmed.add(f)
        other[f] = np.array(values)
        widths.append(other[f][1, 0] - lead[f][1, 0])
    sign = np.sign(widths[0])
    if (not any(f + 1 in confirmed for f in confirmed) or min(sign * np.array(widths)) < .15 * min(motion.size)
            or sign * (widths[-1] - widths[0]) < .045 * min(motion.size)):
        return
    return j, {j: lead, k: other}


def _exchange(motion, a, row, poses, seen, fps, land):
    """Locate two distinct support changes around a sustained, wide shoulder pull."""
    start, end = row['start'], row['end']
    settle = max(2, round(.13 * fps))
    shift = end - max(2, round(.2 * fps))
    middle = end + settle
    late = middle + max(2, round(.16 * fps))
    if start - settle < min(poses) or shift <= start or late + settle > land:
        return
    frames = [f for f in seen[0] if start <= f <= end]
    if len(frames) < end - start:
        return
    unit = min(motion.size)
    matrices = motion.extension_context[0]
    ankles = np.array([[seen[n][f][1, 0] for n in (0, 2)] for f in frames])
    hips = np.array([_pixels(matrices[f], poses[f][8, :3, 3])[0] for f in frames])
    width = np.abs(ankles[:, 0] - ankles[:, 1])
    if (not np.isfinite(hips).all() or np.min(width) < .21 * unit
            or (hips - ankles.min(1)).min() < .07 * unit or (ankles.max(1) - hips).min() < .07 * unit):
        return
    # A long pan can make a single fixed contact migrate inward relative
    # to the source. Do not alter the pelvis on an ordinary short step.
    final = max(poses)
    travel = np.linalg.norm(poses[final][8, :2, 3] - poses[shift][8, :2, 3])
    if travel >= .18 * motion.geometry[a][1]:
        return start - settle, shift, middle, late


def _lower(motion, scene, shot, row, root, parts, first, saved):
    """Make room for bent knees and carry the existing grasp through the small height change."""
    from contact_solver import _curves, _pose
    from support_handoff import _curves as channels, _editable
    from support_inversion import _turn
    from support_reach import _ARM, _cap

    a, arm = row['actor'], _ARM[row['side']]
    upper = parts[TAGS[arm]]
    _, _, locked, occupied, _ = motion.extension_context
    frames = range(first, shot['end'] + 1)
    height = [c for c in channels(root) if c.data_path == 'location' and c.array_index == 2]
    rotations = list(_curves(upper))
    # Exclude only this reach's own reservation. Other contacts on the
    # standing performer must not move when the root goes down.
    for f in frames:
        reserved = {(a, arm)} if row['start'] <= f <= row['end'] else set()
        if any(c == a and (c, i) not in reserved for c, i in occupied.get(f, ())):
            return False
    if (root.lock_location[2] or not _editable(root) or len(height) != 1 or not _editable(upper)
            or upper.rotation_mode != 'QUATERNION' or any(upper.lock_rotation) or len(rotations) != 4
            or any(c == a for c, _ in locked)
            or any(p.interpolation != 'LINEAR' or first < p.co.x < shot['end'] and p.co.x % 1
                   for c in height + rotations for p in c.keyframe_points)):
        return False
    start, end = row['start'], row['end']
    settle = start - first
    drop = .028 * motion.geometry[a][1]
    shifts = {f: drop * min(1., (f - first) / settle) for f in frames}
    curve = height[0]
    saved[curve] = frames, {p.co.x: p.co.y for p in curve.keyframe_points if p.co.x in frames}
    values = {f: curve.evaluate(f) - amount for f, amount in shifts.items()}
    for f, value in values.items():
        curve.keyframe_points.insert(f, value, options={'FAST'}).interpolation = 'LINEAR'
    curve.update()
    tip = _cap(parts[TAGS[arm + 1]])[0]
    keys = {}
    for f, amount in shifts.items():
        if not amount:
            continue
        scene.frame_set(f)
        pose = _pose(parts)
        joint, _, palm = _chain(pose, arm, tip)
        axis = palm - joint
        # Keep the near wrist face clear of the shoulder while the upper
        # arm rotates. Release the clearance allowance with the contact.
        margin = np.clip(1. - (f - end) / max(1, round(.75 * settle)), 0., 1.)
        target = axis + [0., 0., amount * (1. + .23 * margin)]
        delta = np.zeros((8, 3))
        delta[arm] = _turn(axis, target[None])[0]
        if np.linalg.norm(delta[arm]) > np.radians(10):
            return False
        keys[f] = moved(pose, delta)[0]
    return _write(scene, shot, parts, keys, [(arm, 8)], saved)


def _verify(motion, scene, joints, a, spans, reach=None):
    from contact_solver import _pose
    from support_handoff import _world
    from contact_cast import _contacts

    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    legs = [pair for pair in PAIRS if pair[0] < 4]
    if reach:
        from support_reach import _ARM, _cap, _gap
        hand = _ARM[reach['side']] + 1
        cap = _cap(joints[a][TAGS[hand]])
        target = joints[reach['target']][TAGS[_ARM[reach['target_side']]]]
    anchors = {}
    # _bridge may add sixteenth-frame keys. Check every interval between those keys.
    steps = 32
    for tick in range(spans[0][1].start * steps, spans[-1][1][-1] * steps + 1):
        scene.frame_set(tick // steps, subframe=tick % steps / steps)
        pose = _pose(joints[a])
        world = _world(shapes, pose, range(len(TAGS) if reach else 4))
        if world[1][:, 2].min() < floor or contacts(shapes, pose, .0001 * scale, PAIRS if reach else legs):
            return False
        if (reach and reach['start'] * steps <= tick <= reach['end'] * steps
                and _gap(cap, pose[hand], target, 'shoulder') > .035 * scale):
            return False
        for b, parts in joints.items():
            if b != a:
                rest = _world(motion.geometry[b][0], _pose(parts), range(len(TAGS)))
                if next(_contacts({a: world, b: rest}), None):
                    return False
        for n, frames in spans:
            if frames.start * steps <= tick <= frames[-1] * steps:
                shin = world[0][n + 1]
                vertex = shin[shin[:, 2].argmin()]
                anchor = anchors.setdefault(frames.start, vertex)
                if vertex[2] > floor + .001 * scale or np.linalg.norm(vertex - anchor) > .0005 * scale:
                    return False
    return True


def fit_pair_stride(motion, scene, shot, objects, joints, planted):
    """Keep the standing actor's support and shoulder reach consistent through the pull."""
    if not getattr(motion, 'extension_context', None) or len(shot.get('reaches', ())) != 1 or shot.get('handoffs'):
        return {}
    row = shot['reaches'][0]
    a = row['actor']
    root, parts, links = objects[a], joints[a], motion.links[a]
    changes = motion.changes.get(root.name, {})
    frames = range(shot['start'], shot['end'] + 1)
    if (row.get('part') != 'shoulder' or links.ground.get('source') != 'explicit' or links.shoes or links.solids
            or links.held or root.parent or set(root.children_recursive) != set(parts.values())
            or changes.get('pair_foot') != list(frames) or changes.get('pair_stride')
            or changes.get('inferred_pull') != list(range(row['end'] + 1, frames.stop))
            or planted.get(root.name) != set(frames[:-1]) or any(j not in motion.refs[a] for j in (0, 2))):
        return {}
    support = _observations(motion, a, row, frames)
    if not support:
        return {}
    from contact_solver import _curves, _pose
    from support_handoff import _editable
    from support_stance import _bridge

    j, seen = support
    curves = []
    for tag in TAGS[:4]:
        ob = parts[tag]
        channels = list(_curves(ob))
        if (not _editable(ob) or any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or len(channels) != 4
                or any(p.interpolation != 'LINEAR' for c in channels for p in c.keyframe_points)):
            return {}
        curves.extend(channels)
    fps = scene.render.fps / scene.render.fps_base
    approach = max(3, round(.16 * fps))
    shift = row['end'] - approach
    land = frames[-1]
    if shift < max(row['start'], frames.start + approach) or land - row['end'] < approach:
        return {}
    saved, upper = {}, {}
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        poses = {}
        for f in frames:
            scene.frame_set(f)
            poses[f] = _pose(parts)
        scale = motion.geometry[a][1]
        while land > row['end'] + approach and np.linalg.norm(
                poses[land - 1][j, :3, 3] - poses[frames[-1]][j, :3, 3]) < .012 * scale:
            land -= 1
        exchange = _exchange(motion, a, row, poses, seen, fps, land)
        if exchange:
            first, shift, middle, late = exchange
            if not _lower(motion, scene, shot, row, root, parts, first, upper):
                return {}
            for f in range(first + 1, frames.stop):
                scene.frame_set(f)
                poses[f] = _pose(parts)
        result = _step(motion, a, j, poses, seen, shift, land, approach, exchange[2:] if exchange else None)
        if not result or not _improves(motion, a, seen, row['end'], poses, result[0],
                                       contact_start=row['start'] if exchange else None):
            return {}
        keys, spans = result
        # The previous single-foot fix can contain fractional keys. Keep a
        # full snapshot so failed subframe checks restore that path as well.
        for curve in curves:
            points = curve.keyframe_points
            saved[curve] = {p.co.x: p.co.y for p in points if frames.start <= p.co.x <= frames[-1]}
            for i in reversed(range(len(points))):
                if frames.start < points[i].co.x < frames[-1] and points[i].co.x % 1:
                    points.remove(points[i], fast=True)
            curve.update()
        if not _write(scene, shot, parts, keys, [(0, None), (1, 0), (2, None), (3, 2)], {}):
            return {}
        for n, span in spans:
            _bridge(motion, scene, joints, a, n, span, span.start)
        if not _verify(motion, scene, joints, a, spans, row if exchange else None):
            return {}
        if exchange:
            changes['support_exchange'] = [shift, middle, late, land]
        upper.clear()
        saved.clear()
        return {root.name: list(frames)}
    finally:
        rollback(upper)
        rollback({c: ({p.co.x for p in c.keyframe_points if frames.start <= p.co.x <= frames[-1]}, values)
                  for c, values in saved.items()})
        scene.frame_set(current, subframe=sub)
