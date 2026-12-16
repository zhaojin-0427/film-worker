"""Share a shortfall in a declared shoulder reach between the two torsos."""
import math

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, _separation, clear_poses, contacts, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .support_reach import _ARM, _cap, _contact_angles, _gap, _sequence
    from .support_rise_path import _insert, _linear, _trial
    from .support_sweep import sweep_cost
else:
    from contact_math import PAIRS, TAGS, _rotations, _separation, clear_poses, contacts, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from support_reach import _ARM, _cap, _contact_angles, _gap, _sequence
    from support_rise_path import _insert, _linear, _trial
    from support_sweep import sweep_cost


_UPPER = tuple(pair for pair in PAIRS if pair[1] >= 4)


def _angle(pose, j, point, reach):
    """Minimum bend about the torso pivot for a shoulder-to-point distance in metres."""
    hip = pose[8, :3, 3]
    arm, target = pose[j, :3, 3] - hip, point - hip
    a, b = np.linalg.norm(arm), np.linalg.norm(target)
    if np.linalg.norm(arm - target) <= reach or min(a, b) < 1e-8:
        return 0.
    current = math.atan2(np.linalg.norm(np.cross(arm, target)), arm @ target)
    limit = math.acos(np.clip((a * a + b * b - reach * reach) / (2 * a * b), -1., 1.))
    return max(0., current - limit)


def _lean(pose, j, point, angle):
    """Bend the entire upper body toward the point by an angle in radians."""
    hip = pose[8, :3, 3]
    axis = np.cross(pose[j, :3, 3] - hip, point - hip)
    rotation = _rotations(axis * (angle / max(np.linalg.norm(axis), 1e-10)))
    trial = pose.copy()
    trial[4:, :3, :3] = rotation @ pose[4:, :3, :3]
    trial[4:, :3, 3] = hip + (pose[4:, :3, 3] - hip) @ rotation.T
    return trial


def _bends(poses, a, j, b, k, reach, fps):
    """Share a reach deficit. Start bending before the first unreachable frame."""
    values = {}
    for f, cast in poses.items():
        p, q = cast[a], cast[b]
        # The wrist cap and the near face of the shoulder permit contact a
        # little beyond the centre-line span. Keep some elbow flexion.
        angles = np.array([.48 * _angle(p, j, q[k, :3, 3], reach),
                           .58 * _angle(q, k, p[j, :3, 3], reach)])
        if angles.max() > math.radians(23.):
            return
        values[f] = angles
    step = np.radians([100., 116.]) / fps
    for order in (list(values), list(reversed(values))):
        for prev, f in zip(order, order[1:]):
            values[f] = np.maximum(values[f], values[prev] - step)
    return values


def _observations(motion, frames, a, j, b):
    """Only use the original reaching hand. A turning receiver can lose its shoulder ID."""
    matrices, pairs, locked, *_ = motion.extension_context
    anchors = pairs.get(frames.start, {})
    if a not in anchors or b not in anchors or any((c, arm) in locked for c in (a, b) for arm in (4, 6)):
        return
    rows = {r['frame']: r for r in motion.shot_rows}
    seen = {}
    for f in frames:
        row, ids = rows.get(f), pairs.get(f, {})
        if (not row or row.get('excluded') or f not in matrices or row.get('shot') != rows[frames.start].get('shot')
                or any(ids.get(c, anchors[c]) != anchors[c] or c not in ids and anchors[c] in ids.values()
                       for c in (a, b))):
            return
        person = next((p for p in row['people'] if p['id'] == ids.get(a)), None)
        if not person or person.get('ambiguous') or person.get('box_source') == 'interpolated':
            continue
        points = [_observed(person, name, motion.size, .55) for name in CHAINS[j][1:]]
        if all(points):
            seen[f] = np.array(points)
    # Interpolate a single weak observation, never a switch of performer.
    for f in frames:
        if f not in seen:
            if f - 1 not in seen or f + 1 not in seen:
                return
            seen[f] = (seen[f - 1] + seen[f + 1]) * .5
    return seen


def _options(p, j, q, k, arm, other, anchor, cap, target, ref, matrix, observed, size):
    from mathutils import Matrix

    shapes, scale = arm
    # Take the bend plane and wrist roll from a clear touch. The broken
    # frames can have the opposite elbow bend or a large axial twist.
    p = p.copy()
    p[j + 1, :3, 3] = p[j, :3, 3] + anchor[j + 1, :3, 3] - anchor[j, :3, 3]
    p[j:j + 2, :3, :3] = anchor[j:j + 2, :3, :3]
    transform = Matrix(q[k])
    options = _contact_angles(_chain(p, j, cap[0]), target, 'shoulder', transform, scale)
    angles = np.zeros((len(options), 8, 3))
    angles[:, j:j + 2] = options
    trials = moved(p, angles)
    fore = trials[:, j + 1]
    wrist = fore[:, :3, 3] + fore[:, :3, :3] @ ref
    points = np.stack((fore[:, :3, 3], wrist), axis=1)
    error = (_pixels(matrix, points) - observed) / (np.array([[.048], [.039]]) * min(size))
    # Prefer the top edge facing the reaching hand. A low cost at the far
    # shoulder face can otherwise wrap the arm around the receiver's neck.
    toward = p[j, :3, 3] - q[k, :3, 3]
    toward[2] = 0.
    toward /= max(np.linalg.norm(toward), 1e-9)
    goal = q[k, :3, 3] + scale * (.065 * toward + [0., 0., .095])
    tip = fore[:, :3, 3] + fore[:, :3, :3] @ cap[0]
    cost = np.sum(error**2, axis=(1, 2)) + .40 * np.sum(options**2, axis=(1, 2))
    cost += np.sum(((tip - goal) / (.054 * scale))**2, axis=1)
    selected = []
    order = np.argsort(cost, kind='stable')
    combined = shapes + other
    pairs = [(u, len(shapes) + v) for u in (j, j + 1) for v in (k, k + 1, 8)]
    for start in range(0, len(order), 128):
        batch = order[start:start + 128]
        trial = trials[batch]
        cast = np.concatenate((trial, np.broadcast_to(q, trial.shape)), axis=1)
        # The unsigned cap distance alone also accepts a buried wrist.
        gap = -_separation(combined, cast, j + 1, len(shapes) + k)[0].min(1)
        near = (gap >= .002 * scale) & (gap < .020 * scale)
        if not near.any():
            continue
        clear = clear_poses(combined, cast[near], .002 * scale, pairs)
        for i in batch[near][clear]:
            if not np.isfinite(cost[i]) or (selected and
                    np.linalg.norm(points[selected] - points[i], axis=(1, 2)).min() < .016 * scale):
                continue
            distance = _gap(cap, fore[i], target, 'shoulder', transform)
            if distance < .012 * scale and not contacts(shapes, trials[i], .0003 * scale, _UPPER):
                cost[i] += (distance / (.008 * scale))**2
                selected.append(i)
                if len(selected) == 32:
                    break
        if len(selected) == 32:
            break
    if selected:
        relative = (points[selected] - q[k, :3, 3]).reshape(-1, 6)
        state = np.column_stack((1.25 * relative / scale, .02 * error[selected].reshape(-1, 4)))
        return trials[selected], cost[selected], state, (trials[selected, j:j + 2], q[[k, 8]])


def _plan(motion, scene, joints, row, a, j, b, k, cap, target):
    from contact_solver import _pose

    frames = range(row['start'], row['end'] + 1)
    if len(frames) < 3 or j not in motion.refs[a]:
        return
    arm, other = motion.geometry[a], motion.geometry[b][0]
    shapes, scale = arm
    poses, broken = {}, []
    for f in frames:
        scene.frame_set(f)
        p, q = (_pose(joints[c]) for c in (a, b))
        if any(c[9, 2, 3] <= c[8, 2, 3] for c in (p, q)):
            return
        poses[f] = {a: p, b: q}
        gap = _gap(cap, p[j + 1], target, 'shoulder')
        pair = np.stack((p[j + 1], q[k]))[None]
        depth = _separation((shapes[j + 1], other[k]), pair, 0, 1)[0].min()
        if gap > .035 * scale or depth > .001 * scale:
            broken.append(f)
    # Require an established clear contact before any correction. Leave
    # solved touches and their existing subframe paths completely alone.
    if not broken or broken[0] == frames.start:
        return
    seen = _observations(motion, frames, a, j, b)
    if not seen:
        return
    anchor = poses[frames.start][a]
    upper, fore = np.diff(_chain(anchor, j, cap[0]), axis=0)
    reach = np.linalg.norm(upper) + 1.16 * np.linalg.norm(fore)
    bends = _bends(poses, a, j, b, k, reach, scene.render.fps / scene.render.fps_base)
    if bends is None or bends[frames.start].any():
        return
    first = min(broken[0], next((f for f, bend in bends.items() if bend.any()), broken[0]))
    previous = poses[first - 1]
    start = previous[a][None, j:j + 2], previous[b][[k, 8]]
    samples, steps, receiver = {}, {}, {}
    for f in range(first, frames.stop):
        p, q = poses[f][a], poses[f][b]
        alpha, beta = bends[f]
        x = _lean(p, j, q[k, :3, 3], alpha)
        y = _lean(q, k, p[j, :3, 3], beta)
        option = _options(x, j, y, k, arm, other, anchor, cap, target,
                          motion.refs[a][j], motion.extension_context[0][f], seen[f], motion.size)
        if not option:
            return
        choices, cost, state, end = option
        sweep = sweep_cost(start, end, (shapes[j + 1], other[k], other[8]), scale)
        if f == first:
            cost += sweep[:, 0]
        else:
            steps[f] = sweep
        samples[f] = choices, cost, state
        if beta:
            receiver[f] = y
        start = end
    source = dict(sorted(_sequence(samples, steps)))
    return source, receiver


def _write(scene, shot, parts, keys, channels, originals):
    from contact_solver import _curves
    from mathutils import Matrix

    # Write only the affected local rotations. Raw interpolated guards keep
    # sparse tracks outside the interval identical, including their lengths.
    for i, parent in channels:
        ob = parts[TAGS[i]]
        curves = list(_curves(ob))
        frames = range(max(shot['start'], min(keys) - 1), min(shot['end'], max(keys) + 1) + 1)
        values = {}
        for f in frames:
            scene.frame_set(f)
            value = ob.rotation_quaternion.copy()
            if f in keys:
                base = ob.parent.matrix_world.to_quaternion() if parent is None else Matrix(
                    keys[f][parent, :3, :3]).to_quaternion()
                value = base.inverted() @ Matrix(keys[f][i, :3, :3]).to_quaternion()
                value.make_compatible(values.get(f - 1, ob.rotation_quaternion))
            elif f - 1 in values and values[f - 1].dot(value) < 0:
                return False
            values[f] = value
        for curve in curves:
            originals[curve] = (frames, {p.co.x: p.co.y for p in curve.keyframe_points if p.co.x in frames})
            for f, q in values.items():
                curve.keyframe_points.insert(f, q[curve.array_index], options={'FAST'}).interpolation = 'LINEAR'
            curve.update()
    return True


def rollback(saved):
    """Restore the exact sparse linear rotation samples captured by _write."""
    for curve, (frames, values) in saved.items():
        points = curve.keyframe_points
        for i in reversed(range(len(points))):
            if points[i].co.x in frames:
                points.remove(points[i], fast=True)
        for f, value in values.items():
            points.insert(f, value, options={'FAST'}).interpolation = 'LINEAR'
        curve.update()
    saved.clear()


def _verify(motion, scene, joints, first, last, end, a, b, j=None, cap=None, target=None, *, lower_from=None):
    from contact_cast import _contacts
    from contact_solver import _pose
    from support_handoff import _world

    # Evaluate the real hierarchy with both moving torsos and all other
    # performers. A separately solved shin crossing never touches these keys.
    stop = (last + 1) * 12 if last < end else last * 12 + 1
    for tick in range((first - 1) * 12, stop):
        scene.frame_set(tick // 12, subframe=tick % 12 / 12)
        poses = {c: _pose(parts) for c, parts in joints.items()}
        for c in (a, b):
            shapes, scale = motion.geometry[c]
            pose = poses[c]
            # A root height key moves the legs as well, starting in the preceding interval.
            lowered = c == b and lower_from is not None and tick > (lower_from - 1) * 12
            body = _world(shapes, pose, range(0 if lowered else 4, len(TAGS)))
            floor = motion.links[c].ground['z']
            if (body[1][-6:, 2].min() < floor + .015 * scale
                    or lowered and body[1][:4, 2].min() < floor
                    or contacts(shapes, pose, .0001 * scale, _UPPER)):
                return False
            for name, other in poses.items():
                if name == c:
                    continue
                world = _world(motion.geometry[name][0], other, range(len(TAGS)))
                if next(_contacts({c: body, name: world}), None):
                    return False
        if (target is not None and tick <= last * 12 and
                _gap(cap, poses[a][j + 1], target, 'shoulder') > .035 * motion.geometry[a][1]):
            return False
    return True


def _free(motion, shot, root, parts, a, row):
    from contact_solver import _curves
    from support_handoff import _editable

    links = motion.links[a]
    if (links.ground.get('source') != 'explicit' or links.solids or links.held
            or any(r['actor'] == a for r in shot.get('handoffs', []))
            or any(a in (r['actor'], r['target']) and r is not row
                   and row['start'] <= r['end'] and r['start'] <= row['end'] for r in shot['reaches'])
            or set(root.children_recursive) != set(parts.values())):
        return False
    for tag in TAGS[4:]:
        ob = parts[tag]
        if not _editable(ob) or any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION':
            return False
        curves = list(_curves(ob))
        if len(curves) != 4 or any(p.interpolation != 'LINEAR' or row['start'] < p.co.x < row['end'] and p.co.x % 1
                                   for c in curves for p in c.keyframe_points):
            return False
    return True


def fit_pair_touch(motion, scene, shot, objects, joints, planted):
    """Repair a broken declared shoulder contact without editing roots or planted feet."""
    if not getattr(motion, 'extension_context', None):
        return {}
    changed = {}
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        for row in shot.get('reaches', []):
            a, b = row['actor'], row['target']
            if (row.get('part') != 'shoulder' or any(objects[c].name in changed
                    or not _free(motion, shot, objects[c], joints[c], c, row) for c in (a, b))):
                continue
            j, k = _ARM[row['side']], _ARM[row['target_side']]
            cap, target = _cap(joints[a][TAGS[j + 1]]), joints[b][TAGS[k]]
            path = _plan(motion, scene, joints, row, a, j, b, k, cap, target)
            if not path:
                continue
            source, receiver = path
            saved = {}
            try:
                if receiver:
                    torso = {f: source[f] for f in receiver}
                    if (not _write(scene, shot, joints[b], receiver, [(8, None)], saved)
                            or not _write(scene, shot, joints[a], torso, [(8, None)], saved)):
                        continue
                if (not _write(scene, shot, joints[a], source, [(j, 8), (j + 1, j)], saved)
                        or not _verify(motion, scene, joints, min(source), max(source), shot['end'],
                                       a, b, j, cap, target)):
                    continue
                saved.clear()
                changed[objects[a].name] = sorted(source)
                if receiver:
                    changed[objects[b].name] = sorted(receiver)
            finally:
                rollback(saved)
        return changed
    finally:
        scene.frame_set(current, subframe=sub)


def _avoid(samples, j, receiver, shapes, scale, tip):
    """Choose one local upper-arm key between clear, unmodified approach poses."""
    cast = np.concatenate((samples[:, j:j + 2], receiver), axis=1)
    pairs = [(u, v) for u in (0, 1) for v in (2, 3)]
    depths = np.maximum.reduce([_separation(shapes, cast, u, v)[0].min(1) for u, v in pairs])
    peak = int(depths.argmax())
    # Use the same absolute penetration threshold as contact_cast. Shifting
    # one actor onto the floor can also cause a shallow mid-sweep crossing.
    if depths[peak] <= .0001 or max(depths[0], depths[-1]) > -.001 * scale:
        return
    axes = np.stack(np.meshgrid(*[np.arange(-2., 3)] * 3), -1).reshape(-1, 3)
    axes = axes[np.abs(axes).max(1) == 2]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    turns = (np.radians(np.arange(2., 21, 2))[:, None, None] * axes).reshape(-1, 3)
    pose = samples[peak]
    choices = pose[8, :3, :3].T @ _rotations(turns) @ pose[j, :3, :3]
    cost = .25 * scale**2 * np.sum(turns**2, axis=1)
    for i in np.argsort(-depths, kind='stable'):
        arms = _trial(samples, j, choices, peak, i)[:, j:j + 2]
        partner = np.broadcast_to(receiver[i], arms.shape)
        valid = clear_poses(shapes, np.concatenate((arms, partner), axis=1), .0005 * scale, pairs)
        if not valid.any():
            return
        fore = arms[:, 1] - samples[i, j + 1]
        drift = fore[:, :3, :3] @ tip + fore[:, :3, 3]
        cost += np.sum(drift**2, axis=1)
        choices, cost = choices[valid], cost[valid]
    return peak / (len(samples) - 1), choices[cost.argmin()]


def bridge_approach(motion, scene, shot, objects, joints, planted):
    """Keep the reaching forearm outside the partner on its way to a declared shoulder."""
    from contact_solver import _pose
    from contact_support import _tip

    if not getattr(motion, 'extension_context', None):
        return {}
    _, pairs, locked, occupied, _ = motion.extension_context
    rows = {r['frame']: r for r in motion.shot_rows}
    approach = round(.4 * scene.render.fps / scene.render.fps_base)
    current, sub = scene.frame_current, scene.frame_subframe
    changed = {}
    try:
        for row in shot.get('reaches', []):
            a, b, start = row['actor'], row['target'], row['start']
            if row.get('part') != 'shoulder' or not _free(motion, shot, objects[a], joints[a], a, row):
                continue
            j, k = _ARM[row['side']], _ARM[row['target_side']]
            hands = {(a, j), (b, k)}
            ids = pairs.get(start, {})
            if (hands & locked or a not in ids or b not in ids or start not in rows or rows[start].get('excluded')
                    or any(motion.links[who].held or motion.links[who].solids for who in (a, b))):
                continue
            arm, scale = motion.geometry[a]
            shapes = arm[j:j + 2] + motion.geometry[b][0][k:k + 2]
            floor = motion.links[a].ground['z']
            upper, fore = (joints[a][TAGS[n]] for n in (j, j + 1))
            for f in range(start - 1, max(shot['start'], start - approach) - 1, -1):
                if (f not in rows or rows[f].get('excluded') or rows[f].get('shot') != rows[start].get('shot')
                        or hands.intersection(occupied.get(f, ()))
                        or any(pairs.get(f, {}).get(c) != ids[c] for c in (a, b))):
                    break
                if f + 1 == start or not _linear(upper, f) or not _linear(fore, f):
                    continue
                samples, receiver = [], []
                for i in range(33):
                    scene.frame_set(f + i // 32, subframe=i % 32 / 32)
                    samples.append(_pose(joints[a]))
                    receiver.append(_pose(joints[b])[k:k + 2])
                samples = np.stack(samples)
                low = (samples[:, j + 1, 2, :3] @ shapes[1].vertices.T).min(1) + samples[:, j + 1, 2, 3]
                if low.min() < floor + .06 * scale:
                    continue
                path = _avoid(samples, j, np.stack(receiver), shapes, scale, _tip(fore))
                if path and _insert(scene, joints, motion.geometry, a, j, f, path, floor):
                    changed.setdefault(objects[a].name, []).append(f)
        return {name: sorted(frames) for name, frames in changed.items()}
    finally:
        scene.frame_set(current, subframe=sub)
