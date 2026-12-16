"""Recover a split between a trailing leg and a tucked leg during a pull."""
import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, clear_poses, contacts, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .motion_tension import _person
    from .support_gesture import _trials
    from .support_pair_touch import _write, rollback
else:
    from contact_math import PAIRS, TAGS, clear_poses, contacts, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from motion_tension import _person
    from support_gesture import _trials
    from support_pair_touch import _write, rollback


_LEGS = tuple(pair for pair in PAIRS if pair[0] < 4)


def _sole(gray, size, ankle):
    """Find the end of the contrasting strip below an ankle, of either polarity."""
    if gray is None or gray.ndim != 2:
        return
    w, h = gray.shape[::-1]
    scale = np.array([w, h]) / size
    x, y = (ankle * scale).astype(int)
    radius = max(2, round(.06 * min(size) * scale[0]))
    depth = max(4, round(.16 * min(size) * scale[1]))
    if x < radius * 2 or x + radius * 2 >= w or y + depth > h:
        return
    patch = gray[y:y + depth, x - 2 * radius:x + 2 * radius + 1].astype(float)
    rim = max(1, radius // 2)
    background = np.median(np.hstack((patch[:, :rim], patch[:, -rim:])), axis=1)
    contrast = patch[:, radius:-radius] - background[:, None]
    start = contrast[:max(2, depth // 4)]
    sign = np.sign(start.flat[np.abs(start).argmax()])
    band = contrast * sign > 50.
    if band[:len(start)].sum() < radius:
        return
    empty = np.flatnonzero(~band.any(axis=1))
    if len(empty) and empty[0] >= depth // 4:
        return (y + empty[0]) / scale[1]


def _observations(motion, frames, actor):
    """Follow both ankles back to the overlap at takeoff, before they separate."""
    matrices, pairs, locked, occupied, _ = motion.extension_context
    ends = {(actor, j) for j in (0, 2)}
    track = pairs.get(frames[-1], {}).get(actor)
    if track is None or ends & locked:
        return
    rows = {row['frame']: row for row in motion.shot_rows}
    size = motion.size
    unit = min(size)
    split, guides, holds = [], {}, set()
    for f in reversed(frames):
        row = rows.get(f)
        ids = pairs.get(f, {})
        if actor not in ids:
            break
        if (not row or row.get('excluded') or row.get('shot') != rows[frames[-1]].get('shot')
                or ids[actor] != track or list(ids.values()).count(track) != 1 or f not in matrices
                or ends.intersection(occupied.get(f, ()))):
            return
        person = _person(row, track)
        if not person:
            return
        values = [_observed(person, tag, size, .6 if f == frames[-1] else .42)
                  for j in (0, 2) for tag in CHAINS[j][1:]]
        if not all(values):
            return
        points = np.array(values).reshape(2, 2, 2)
        ankle = points[:, 1]
        if (ankle[:, 1] - points[:, 0, 1]).min() < .07 * unit:
            return
        states = [person.get('foot_state', {}).get(CHAINS[j][2]) for j in (0, 2)]
        if 'support_candidate' in states:
            break
        if abs(ankle[0, 1] - ankle[1, 1]) > .09 * unit:
            low = int(ankle[:, 1].argmax())
            if (len(split) != len(guides) or split and low != side
                    or points[low, 0, 1] < points[1 - low, 0, 1]):
                return
            side = low
            split.append(f)
            soles = [_sole(row.get('luma'), size, foot) for foot in ankle]
            if None in soles or soles[side] - soles[1 - side] < .075 * unit:
                return
        elif (split and all(state == 'raised_candidate' for state in states)
              and np.linalg.norm(ankle[0] - ankle[1]) < .05 * unit):
            # The overlapping shoes share a contour. Only its bottom is known.
            bottom = _sole(row.get('luma'), size, ankle.mean(axis=0))
            if bottom is None:
                return
            soles = list(ankle[:, 1] + .06 * unit)
            soles[side] = bottom
        else:
            break
        guides[f] = points, np.array(soles)
        if row.get('repeat_previous'):
            holds.add(f)
    if (len(split) >= 3 and len(guides) > len(split) and len(set(split) - holds) >= 2
            and guides[min(guides)][1][side] - guides[max(guides)][1][side] > .05 * unit):
        return 2 * side, split, guides, holds


def _project(matrix, shin, ref, vertices):
    knee = shin[:, :3, 3]
    ankle = knee + shin[:, :3, :3] @ ref
    world = vertices @ shin[:, :3, :3].transpose(0, 2, 1) + knee[:, None]
    return (_pixels(matrix, np.stack((knee, ankle), axis=1)),
            _pixels(matrix, world)[:, :, 1].max(1), world[:, :, 2].min(1))


def _leg(pose, j, matrix, ref, geometry, points, sole, unit, floor, trailing):
    shapes, scale = geometry
    chain = _chain(pose, j, ref)
    knee, ankle = points
    # The rigid shin ends near the ankle. Aim its tip at the visible sole
    # instead of treating the detector's ankle centre as the foot extremity.
    goal = np.array([ankle[0], sole - .04 * unit])
    if not trailing:
        goal[1] += .4 * (ankle[1] - goal[1])
    trials = _trials(chain, matrix, knee, goal)
    if not len(trials):
        return
    delta = np.zeros((len(trials) + 1, 8, 3))
    delta[1:, j:j + 2] = trials
    poses = moved(pose, delta)
    projected, bottom, z = _project(matrix, poses[:, j + 1], ref, shapes[j + 1].vertices)
    error = (projected - points) / (unit * np.array([[.055, .075], [.028, .058]]))
    cost = np.sum(error**2, axis=(1, 2)) + np.sum(delta**2, axis=(1, 2))
    cost += ((bottom - sole) / (unit * (.014 if trailing else .025)))**2
    # The same knee can be reached on opposite sides of the camera ray.
    # Penalise a branch switch even when the image-space error is small.
    shins = poses[:, j + 1]
    travel = shins[:, :3, 3] - chain[1]
    step = shins[:, :3, 3] + shins[:, :3, :3] @ ref - chain[2]
    cost += (np.sum(travel**2, axis=1) + np.sum(step**2, axis=1)) / (scale * (.38 if trailing else .16))**2
    valid = (np.isfinite(cost) & (z > floor + .003 * scale)
             & (np.linalg.norm(step, axis=1) < .42 * scale)
             & (np.linalg.norm(delta, axis=2).max(1) < np.radians(85.)))
    order = np.argsort(np.where(valid, cost, np.inf), kind='stable')[:valid.sum()]
    pairs = [pair for pair in _LEGS if j in pair or j + 1 in pair]
    for offset in range(0, len(order), 32):
        options = poses[order[offset:offset + 32]]
        clear = clear_poses(shapes, options, .003 * scale, pairs)
        if clear.any():
            return options[clear][0]


def _path(motion, actor, poses, side, split, guides, holds):
    matrices = motion.extension_context[0]
    geometry = motion.geometry[actor]
    shapes, scale = geometry
    refs = motion.refs[actor]
    floor = motion.links[actor].ground['z']
    unit = min(motion.size)
    keys, errors = {}, []
    previous = poses[min(guides) - 1]
    for f in sorted(guides):
        original = poses[f]
        pose = original.copy()
        points, soles = guides[f]
        for j in (side, 2 - side):
            pose[j:j + 2, :3, :3] = previous[j:j + 2, :3, :3]
            pose[j + 1, :3, 3] = pose[j, :3, 3] + previous[j + 1, :3, 3] - previous[j, :3, 3]
        for j in (side, 2 - side):
            if f not in holds or f - 1 not in keys:
                pose = _leg(pose, j, matrices[f], refs[j], geometry, points[j // 2], soles[j // 2],
                            unit, floor, j == side)
                if pose is None:
                    return
            if f in split:
                _, bottom, _ = _project(matrices[f], np.stack((original[j + 1], pose[j + 1])),
                                        refs[j], shapes[j + 1].vertices)
                errors.append(np.abs(bottom - soles[j // 2]))
        keys[f] = previous = pose
    before, after = np.mean(errors, axis=0)
    if before > .025 * unit and after < .75 * before:
        return keys


def _verify(motion, scene, joints, actor, first, last):
    from contact_cast import _contacts
    from contact_solver import _pose
    from support_handoff import _world

    shapes, scale = motion.geometry[actor]
    floor = motion.links[actor].ground['z']
    for tick in range((first - 1) * 16, last * 16 + 1):
        scene.frame_set(tick // 16, subframe=tick % 16 / 16)
        pose = _pose(joints[actor])
        legs = _world(shapes, pose, range(4))
        if legs[1][:, 2].min() < floor - 1e-5 or contacts(shapes, pose, .0001 * scale, _LEGS):
            return False
        for other, parts in joints.items():
            if other != actor:
                world = _world(motion.geometry[other][0], _pose(parts), range(len(TAGS)))
                if next(_contacts({actor: legs, other: world}), None):
                    return False
    return True


def fit_pair_lift(motion, scene, shot, objects, joints, planted):
    """Fit the airborne receiver's legs after an established pull, leaving roots alone."""
    if not getattr(motion, 'extension_context', None) or len(shot.get('reaches', ())) != 1 or shot.get('handoffs'):
        return {}
    row = shot['reaches'][0]
    actor = row['target']
    root = objects[actor]
    frames = range(row['end'] + 1, shot['end'] + 1)
    if (row.get('part') != 'shoulder' or len(frames) < 4
            or motion.changes.get(root.name, {}).get('inferred_pull') != list(frames)):
        return {}
    links = motion.links[actor]
    if (links.ground.get('source') != 'explicit' or links.solids or links.held or links.shoes
            or root.name not in planted or any(j not in motion.refs[actor] for j in (0, 2))):
        return {}
    data = _observations(motion, frames, actor)
    if not data:
        return {}
    first, last = min(data[2]), frames[-1]
    if not planted[root.name].isdisjoint(range(first - 1, last + 1)):
        return {}
    from contact_solver import _curves, _pose
    from support_handoff import _editable

    parts = joints[actor]
    for i in range(4):
        part = parts[TAGS[i]]
        curves = list(_curves(part))
        children = {parts[TAGS[i + 1]]} if not i % 2 else set()
        if (set(part.children) != children or not _editable(part) or any(part.lock_rotation)
                or part.rotation_mode != 'QUATERNION' or len(curves) != 4
                or any(p.interpolation != 'LINEAR' or first - 1 < p.co.x < last and p.co.x % 1
                       for curve in curves for p in curve.keyframe_points)):
            return {}
    current, sub = scene.frame_current, scene.frame_subframe
    saved = {}
    try:
        poses = {}
        for f in range(first - 1, last + 1):
            scene.frame_set(f)
            poses[f] = _pose(parts)
        keys = _path(motion, actor, poses, *data)
        channels = [(0, None), (1, 0), (2, None), (3, 2)]
        if (keys and _write(scene, shot, parts, keys, channels, saved)
                and _verify(motion, scene, joints, actor, first, last)):
            saved.clear()
            return {root.name: sorted(keys)}
        return {}
    finally:
        rollback(saved)
        scene.frame_set(current, subframe=sub)
