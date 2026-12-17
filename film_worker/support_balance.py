"""Resolve pitch, support changes and camera motion in a lateral hand-to-head balance."""
import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, clear_poses, contacts, moved
    from .motion_anchor import calibrate
    from .motion_fit import CHAINS, _camera, _chain, _pixels, _projection, _same_view
    from .motion_flight import fit_flight, fit_transfer
    from .motion_limb_fit import fit_limb
    from .support_balance_evidence import evidence
    from .support_cartwheel import _bend, _low
    from .support_inversion import _anchor, _plant
else:
    from contact_math import TAGS, _rotations, clear_poses, contacts, moved
    from motion_anchor import calibrate
    from motion_fit import CHAINS, _camera, _chain, _pixels, _projection, _same_view
    from motion_flight import fit_flight, fit_transfer
    from motion_limb_fit import fit_limb
    from support_balance_evidence import evidence
    from support_cartwheel import _bend, _low
    from support_inversion import _anchor, _plant


def _pitch(pose, axis, origin):
    # In Rz Ry Rx, the last row fixes X modulo pi. Reversing pitch adds
    # -2X in the local root basis and preserves the authored Y and Z turns.
    if np.linalg.norm(axis[2, 1:]) < .05:
        return
    pitch = np.arctan2(axis[2, 1], axis[2, 2])
    corrected = axis @ _rotations(np.array([-2 * pitch, 0., 0.]))
    turn = corrected @ axis.T
    result = pose.copy()
    result[:, :3, :3] = turn @ pose[:, :3, :3]
    result[:, :3, 3] = (pose[:, :3, 3] - origin) @ turn.T + origin
    return result, corrected


def _match(before, after, matrix, refs, center, observed, height):
    keys = ('nose', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
    target = np.array([observed[k] for k in keys])

    def image(pose):
        points = _projection(matrix, pose, refs, center)
        return np.array([points.get(k, (np.nan, np.nan)) for k in keys])

    original, revised = image(before), image(after)
    direction = target[0, 0] - target[1:3, 0].mean()
    return (np.isfinite(original).all() and (original[0, 0] - original[1:3, 0].mean()) * direction < 0
            and np.linalg.norm(original[0] - target[0]) > .45 * height
            and np.linalg.norm(revised - target, axis=1).max() < .14 * height)


def _lift(pose, shapes, j, floor, minimum):
    """Raise a free arm away from the floor around the shoulder only."""
    low = _low(pose, shapes, floor)
    if low[j:j + 2].min() >= minimum:
        return pose
    vector = pose[j + 1, :3, 3] - pose[j, :3, 3]
    axis = np.cross(vector, [0., 0., 1.])
    angles = np.zeros((50, 8, 3))
    angles[:, j] = np.radians(np.arange(1, 51))[:, None] * axis / max(np.linalg.norm(axis), 1e-7)
    options = moved(pose, angles)
    for trial in options:
        if _low(trial, shapes, floor)[j:j + 2].min() >= minimum:
            return trial


def _place(pose, shapes, scale, floor, j, tip, matrix, ref, elbow, wrist, prior, height):
    """Find a reachable support close to both observed endpoints, with continuous elbow bend."""
    goal = _anchor(matrix, wrist, floor + np.linalg.norm(tip - ref))
    if goal is None:
        return
    # A reversed root can also reverse the pole of the existing forearm.
    # Compare both bends against the measured elbow and the previous pose.
    x, y, bend = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4), np.arange(-180, 180, 15))
    xy = goal + .035 * scale * np.column_stack((x.ravel(), y.ravel()))
    angles, trials, valid = _plant(pose, j, tip, shapes[j + 1].vertices, xy, np.radians(bend.ravel()),
                                   floor, scale, None, recover_bend=True)
    fore = trials[:, j + 1]
    elbows = fore[:, :3, 3]
    wrists = elbows + fore[:, :3, :3] @ ref
    error = np.linalg.norm((_pixels(matrix, wrists) - wrist) / height, axis=1)
    valid &= (error < .085) & (np.linalg.norm(angles[:, j:j + 2], axis=2).max(axis=1) < np.radians(155))
    cost = 3 * error**2 + np.sum(((_pixels(matrix, elbows) - elbow) / height)**2, axis=1)
    cost += .0006 * np.sum(angles**2, axis=(1, 2))
    if prior is not None:
        cost += .001 * np.sum((trials[:, j:j + 2, :3, :3] - prior[j:j + 2, :3, :3])**2, axis=(1, 2, 3))
    candidates = np.flatnonzero(valid)
    candidates = candidates[np.argsort(cost[candidates], kind='stable')[:240]]
    if not len(candidates):
        return
    clear = clear_poses(shapes, trials[candidates], .035 * scale, [(j, 9), (j + 1, 9)])
    for i in candidates[clear][:32]:
        if not contacts(shapes, trials[i], .001 * scale):
            return trials[i]


def _foot(pose, j, tip, shapes, scale, floor):
    end = _chain(pose, j, tip)[2, :2]
    x, y, bend = np.meshgrid(np.arange(-4, 5), np.arange(-4, 5), np.arange(-30, 31, 10))
    xy = end + .035 * scale * np.column_stack((x.ravel(), y.ravel()))
    trials, cost = _bend(pose, j, tip, shapes, scale, floor, xy, bend.ravel())
    cost += np.sum(((xy - end) / scale)**2, axis=1) * 10
    if np.isfinite(cost.min()):
        return trials[cost.argmin()]


def _solve(poses, matrices, support, geometry, floor, tips, ref, center, height):
    shapes, scale = geometry
    j = support.j
    first = min(poses)
    _, elbow, wrist = CHAINS[j]
    levels = {f: _low(p, shapes, floor) for f, p in poses.items()}
    head_on = next((f for f, low in levels.items() if low[9] < .065 * scale), None)
    if (head_on is None or not first + 2 < head_on < support.release
            or levels[first][j - 3] >= .04 * scale or levels[first][7 - j] < .12 * scale
            or any(low[:4].min() < .25 * scale for f, low in levels.items() if f >= head_on)):
        return
    keys = {}
    for f, base in poses.items():
        pose = base.copy()
        matrix = matrices[f]
        if (f > first and f != support.release and _same_view(matrix, matrices[f - 1])
                and np.allclose(base, poses[f - 1], rtol=1e-6, atol=5e-6)):
            keys[f] = keys[f - 1]
            continue
        low = levels[f]
        if f >= head_on:
            dz = .0005 - low[9]
        else:
            dz = min(0., .43 * scale - (pose[j, 2, 3] - floor))
        if abs(dz) > .12 * scale:
            return
        pose[:, 2, 3] += dz
        if low[j - 3] < .04 * scale:
            pose = _foot(pose, j - 4, tips[j - 4], shapes, scale, floor)
            if pose is None:
                return
        if f < support.release:
            head = pose[9, :3, :3] @ center + pose[9, :3, 3]
            ratio = np.clip((support.opening['nose'][1] - _pixels(matrix, head)[1]) /
                            (support.opening['nose'][1] - support.closing['nose'][1]), 0., 1.)
            e, w = [(1 - ratio) * np.array(support.opening[k]) + ratio * np.array(support.closing[k])
                    for k in (elbow, wrist)]
            pose = _lift(pose, shapes, 10 - j, floor, .15 * scale)
            if pose is not None:
                pose = _place(pose, shapes, scale, floor, j, tips[j], matrix, ref, e, w, keys.get(f - 1), height)
        else:
            pose = _lift(pose, shapes, j, floor, .10 * scale)
        if pose is None or _low(pose, shapes, floor).min() < 0 or contacts(shapes, pose, .0001 * scale):
            return
        keys[f] = pose
    return keys


def _spread(keys, matrices, support, geometry, floor, ref, height):
    """Retain the shoulder-relative sweep of the unloaded arm during the head plant."""
    if not support.free_arm:
        return {}
    shapes, scale = geometry
    j = 10 - support.j
    shoulder, elbow, wrist = np.asarray(support.free_arm)
    offsets = np.array([elbow, wrist]) - shoulder
    changes = {}
    for f, pose in keys.items():
        if f >= support.release:
            break
        gap = _low(pose, shapes, floor)[9] / scale
        if gap > .12:
            continue
        matrix = matrices[f]
        chain = _chain(pose, j, ref)
        image = _pixels(matrix, chain)
        if (not np.isfinite(image).all() or (image[2, 0] - image[0, 0]) * offsets[1, 0] <= 0
                or image[2, 1] <= image[1, 1] or np.linalg.norm(image[0] - shoulder) > .16 * height):
            continue
        target = image[0] + offsets
        angles = np.zeros((8, 3))
        angles[j:j + 2] = fit_limb(*chain, *target, matrix, limit_deg=55.)
        trial = moved(pose, angles)[0]
        actual = _pixels(matrix, _chain(trial, j, ref))[1:]
        if (actual[1, 1] < actual[0, 1] and np.linalg.norm(actual - target, axis=1).max() < .06 * height
                and _low(trial, shapes, floor)[j:j + 2].min() > .10 * scale
                and not contacts(shapes, trial, .001 * scale)):
            changes[f] = trial
    return changes


def _candidate(motion, shot, objects, joints, fixed, planted):
    """Restrict the recovery to one independently movable lateral-to-inverted track."""
    if shot.get('reaches') or shot.get('handoffs') or shot['end'] - shot['start'] + 1 < 8:
        return
    for a in joints:
        root, links = objects[a], motion.links[a]
        track = shot['tracks'][a]
        if (root.name in fixed or planted[root.name] or links.ground.get('source') != 'explicit'
                or links.held or links.shoes or links.solids or root.parent or len(track) < 3
                or not all('uv' in k and 'rot' in k for k in track) or track[-1]['f'] != shot['end']
                or any(k not in motion.refs[a] for k in CHAINS)):
            continue
        angles = np.radians([k['rot'][0] for k in track])
        if (abs(np.sin(angles[0])) > .7 and np.cos(angles[-1]) < -.9
                and np.max(np.abs(np.diff(np.unwrap(angles)))) < 1.):
            yield a


def _cast(motion, shot, objects, joints, a, planted, fixed):
    from contact_cast import _movable

    movers, stationary = {}, []
    for name, parts in joints.items():
        if name == a:
            continue
        ob = objects[name]
        track = shot['tracks'][name]
        if len(track) == 1:
            head = np.asarray(parts['head'].matrix_world)
            stationary.append(head[:3, :3] @ motion.centers[name] + head[:3, 3])
        elif (ob.name not in fixed and not planted[ob.name] and _movable(dict(parts, root=ob))
              and sum('uv' in key for key in track) >= 2 and not any('at' in key for key in track)):
            movers[name] = ob
        else:
            return
    return movers, np.asarray(stationary)


def fit_balance(motion, scene, shot, objects, joints, camera, planted, fixed=()):
    """Reject an ambiguous cast or a partial transfer before touching any F-curves."""
    from contact_solver import _pose
    from contact_support import _tip
    from support_balance_bake import bake

    candidates = list(_candidate(motion, shot, objects, joints, fixed, planted))
    if len(candidates) != 1:
        return set()
    support = evidence(motion.shot_rows, motion.size, scene.render.fps / scene.render.fps_base)
    if support is None:
        return set()
    a, = candidates
    root = objects[a]
    parts = joints[a]
    height = motion.size[1]
    refs, center = motion.refs[a], motion.centers[a]
    floor = motion.links[a].ground['z']
    _, scale = motion.geometry[a]
    first, last = shot['start'], shot['end']
    original, sub = scene.frame_current, scene.frame_subframe
    poses, matrices, axes = {}, {}, {}
    reverse = False
    try:
        for f in range(first, last + 1):
            scene.frame_set(f)
            source = _pose(parts)
            matrix = matrices[f] = _camera(scene, camera, motion.size)
            axis = np.asarray(root.rotation_quaternion.to_matrix())
            if f == first or reverse:
                frame = _pitch(source, axis, np.asarray(root.location))
                if frame is None:
                    return set()
                if f == first:
                    reverse = _match(source, frame[0], matrix, refs, center, support.opening, height)
                    if not reverse:
                        image = _projection(matrix, source, refs, center)
                        names = ('nose', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
                        if any(k not in image or np.linalg.norm(image[k] - np.array(support.opening[k]))
                               > .14 * height for k in names):
                            return set()
            pose, axes[f] = frame if reverse else (source, axis)
            if f >= support.release - 1:
                point = pose[9, :3, :3] @ center + pose[9, :3, 3]
                if (pose[8, 2, 3] - point[2] < .45 * scale
                        or not np.linalg.norm(_pixels(matrix, point) - support.closing['nose']) < .13 * height):
                    return set()
            poses[f] = pose
        j = support.j
        tips = {k: _tip(parts[TAGS[k + 1]]) for k in (j, 0, 2)}
        if not reverse:
            # Leave an already stable authored plant and its camera intact.
            xy = [_chain(p, j, tips[j])[2, :2] for f, p in poses.items() if f < support.release]
            if np.linalg.norm(np.subtract(xy, xy[0]), axis=1).max() <= .025 * scale:
                return set()
        keys = _solve(poses, matrices, support, motion.geometry[a], floor, tips, refs[j], center, height)
        if not keys:
            return set()
        spread = _spread(keys, matrices, support, motion.geometry[a], floor, refs[10 - j], height)
        # A secondary arm sweep may collide between two clear poses. Preserve
        # the load-bearing solution if the optional sweep has to be discarded.
        args = scene, shot, joints, a, motion.geometry, root, floor
        scene.frame_set(first)
        cast = _cast(motion, shot, objects, joints, a, planted, fixed)
        if cast is not None:
            movers, stationary = cast
            calibrated = calibrate(keys | spread, axes, matrices, support, motion.geometry[a], floor,
                                   tips[j], center, motion.shot_rows, motion.size, stationary)
            if calibrated:
                locked, turns, anchors = calibrated
                grounds = {b: motion.links[b].ground['z'] for b in movers
                           if motion.links[b].ground.get('source') == 'explicit'}
                flight, edits = fit_flight(locked, matrices, anchors, motion.shot_rows, motion.size,
                                           refs, tips, motion.geometry[a], floor, support)
                options = dict(support=support, anchors=anchors, camera=camera,
                               movers=movers, grounds=grounds, trace=[])
                body, axes_fit, coupled = fit_transfer(flight, turns, matrices, anchors, motion.shot_rows,
                                                      motion.size, refs, tips, motion.geometry[a], floor, support)
                # Keep the calibrated contacts if a coupled pose or an intervening
                # swing collides in Blender. No extra preview or review is needed.
                joint_fit = bool(coupled) and bake(*args, body, axes_fit, foot_tips=tips, **options)
                fitted = joint_fit or (edits and bake(*args, flight, turns, **options))
                if fitted or bake(*args, locked, turns, **options):
                    changes = motion.changes[root.name]
                    if joint_fit:
                        changes['body_fit'] = coupled
                    if fitted:
                        changes.update(edits)
                    if spread:
                        changes['spread_' + TAGS[10 - j][-1]] = list(spread)
                    changes['balance_' + TAGS[j][-1]] = list(keys)
                    changes['anchor_' + TAGS[j][-1]] = list(range(first, anchors.last_hand + 1))
                    changes['anchor_head'] = list(range(anchors.head_on, last + 1))
                    for ob in movers.values():
                        motion.changes[ob.name]['camera_fit'] = list(keys)
                    return {root.name, *(ob.name for ob in movers.values())}
                print('World support unchanged:', options['trace'])
        if not reverse:
            return set()
        changes = motion.changes[root.name]
        if spread and bake(*args, keys | spread, axes, support=support):
            changes['spread_' + TAGS[10 - j][-1]] = list(spread)
        elif not bake(*args, keys, axes, support=support):
            return set()
        changes['balance_' + TAGS[j][-1]] = list(keys)
        return {root.name}
    finally:
        scene.frame_set(original, subframe=sub)
