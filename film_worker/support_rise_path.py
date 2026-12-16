"""Clear interpolated arm sweeps while keeping the authored integer poses."""
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, _separation, clear_poses
    from .support_sweep import _arc
else:
    from contact_math import PAIRS, TAGS, _rotations, _separation, clear_poses
    from support_sweep import _arc


def _trial(samples, j, choices, peak, index):
    """Interpolate the upper arm in the moving torso's frame."""
    pose = samples[index]
    end = 0 if index < peak else len(samples) - 1
    anchor = samples[end, 8, :3, :3].T @ samples[end, j, :3, :3]
    t = (index - peak) / (end - peak)
    local = _arc(choices, np.broadcast_to(anchor, choices.shape))(t)
    rotation = pose[8, :3, :3] @ local @ pose[j, :3, :3].T
    trials = np.broadcast_to(pose, (len(local), *pose.shape)).copy()
    trials[:, j:j + 2, :3, :3] = rotation[:, None] @ pose[j:j + 2, :3, :3]
    shoulder = pose[j, :3, 3]
    trials[:, j + 1, :3, 3] = shoulder + rotation @ (pose[j + 1, :3, 3] - shoulder)
    return trials


def _detour(samples, shapes, scale, j, floor, tip, *, torso=False):
    """Require a clear pair of endpoints and actual penetration between them."""
    if torso:
        depths = _separation(shapes, samples, j + 1, 8)[0].min(1)
    else:
        if samples[-1, j, 2, 3] - samples[0, j, 2, 3] < .05 * scale:
            return
        depths = np.maximum.reduce([_separation(shapes, samples, k, j + 1)[0].min(1) for k in range(4)])
    peak = int(depths.argmax())
    if depths[peak] <= .0001 * scale or max(depths[0], depths[-1]) > -.001 * scale:
        return
    vertices = shapes[j + 1].vertices
    bottom = (samples[:, j + 1, 2, :3] @ vertices.T).min(1) + samples[:, j + 1, 2, 3]
    if bottom.min() < floor + .06 * scale:
        return
    axes = np.stack(np.meshgrid(*[np.arange(-2., 3)] * 3), -1).reshape(-1, 3)
    axes = axes[np.abs(axes).max(1) == 2]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    turns = (axes[None] * np.radians(np.arange(3., 34, 3))[:, None, None]).reshape(-1, 3)
    pose = samples[peak]
    choices = pose[8, :3, :3].T @ _rotations(turns) @ pose[j, :3, :3]
    pairs = [p for p in PAIRS if j in p or j + 1 in p]
    cost = .1 * scale**2 * np.sum(turns**2, axis=1)
    # Reject at the deepest samples first. Compare the whole wrist path for
    # surviving options, including the approach and departure from the key.
    for index in np.argsort(-depths, kind='stable'):
        trials = _trial(samples, j, choices, peak, index)
        fore = trials[:, j + 1]
        low = (fore[:, 2, :3] @ vertices.T).min(1) + fore[:, 2, 3]
        valid = (low > floor + .025 * scale) & clear_poses(shapes, trials, .002 * scale, pairs)
        if not valid.any():
            return
        original = samples[index, j + 1]
        drift = (fore[:, :3, :3] - original[:3, :3]) @ tip + fore[:, :3, 3] - original[:3, 3]
        cost += np.sum(drift**2, axis=1)
        cost, choices = cost[valid], choices[valid]
    return peak / (len(samples) - 1), choices[cost.argmin()]


def _linear_edges(ob):
    from contact_solver import _curves

    curves = list(_curves(ob))
    if len(curves) != 4:
        return set()
    edges = []
    for curve in curves:
        keys = curve.keyframe_points
        # Inserting a key can change neighbouring automatic Bezier handles.
        if any(p.interpolation != 'LINEAR' for p in keys):
            return set()
        edges.append({int(p.co.x) for p, q in pairwise(keys) if p.co.x % 1 == 0 and q.co.x == p.co.x + 1})
    return set.intersection(*edges)


def _linear(ob, frame):
    return frame in _linear_edges(ob)


def _insert(scene, joints, geometry, a, j, frame, solution, floor):
    from contact_solver import _curves, _pose
    from mathutils import Matrix
    from support_handoff import _clear

    offset, local = solution
    ob = joints[a][TAGS[j]]
    quat = Matrix(local).to_quaternion()
    scene.frame_set(frame)
    quat.make_compatible(ob.rotation_quaternion)
    scene.frame_set(frame + 1)
    if quat.dot(ob.rotation_quaternion) <= 0:
        return False
    at = frame + offset
    ob.rotation_quaternion = quat
    ob.keyframe_insert(data_path='rotation_quaternion', frame=at)
    for curve in _curves(ob):
        for key in curve.keyframe_points:
            if key.co.x == at:
                key.interpolation = 'LINEAR'
    # Verify Blender's own interpolation with the entire cast, including
    # the real parent transforms. Never leave a partially successful edit.
    support = {a: (SimpleNamespace(floor=[floor + .01 * geometry[a][1]]), [])}
    for i in range(1, 64):
        scene.frame_set(frame, subframe=i / 64)
        poses = {b: _pose(parts) for b, parts in joints.items()}
        if not _clear((a, j), poses, geometry, support, 0):
            ob.keyframe_delete(data_path='rotation_quaternion', frame=at)
            return False
    return True


def bridge_wrists(motion, scene, shot, objects, joints, fixed):
    """Clear fitted wrists that cross a stationary actor's trunk between observations."""
    from contact_cast import _movable
    from contact_solver import _pose
    from contact_support import _tip
    from support_handoff import _editable

    if shot.get('reaches') or shot.get('handoffs'):
        return
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        for a, parts in joints.items():
            root, links = objects[a], motion.links[a]
            fitted = motion.changes.get(root.name, {})
            if (not fitted or fitted.keys() - {'left_wrist', 'right_wrist'} or len(shot['tracks'][a]) != 1
                    or root.name in fixed or links.ground.get('source') != 'explicit' or links.solids
                    or links.held or links.shoes or not _movable(dict(parts, root=root))):
                continue
            floor = links.ground['z']
            shapes, scale = motion.geometry[a]
            changed = set()
            for j, side in ((4, 'left_wrist'), (6, 'right_wrist')):
                frames = set(fitted.get(side, ()))
                upper, fore = parts[TAGS[j]], parts[TAGS[j + 1]]
                if (not frames or set(upper.children) != {fore} or fore.children
                        or any(any(ob.lock_rotation) or ob.lock_rotation_w or ob.rotation_mode != 'QUATERNION'
                               or not _editable(ob) for ob in (upper, fore))):
                    continue
                for f in sorted(frames & _linear_edges(upper) & _linear_edges(fore)):
                    if f + 1 not in frames:
                        continue
                    scene.frame_set(f, subframe=.5)
                    middle = _pose(parts)
                    if _separation(shapes, middle[None], j + 1, 8)[0].min() <= .0001 * scale:
                        continue
                    samples = []
                    for i in range(33):
                        scene.frame_set(f + i // 32, subframe=(i % 32) / 32)
                        samples.append(_pose(parts))
                    solution = _detour(np.stack(samples), shapes, scale, j, floor, _tip(fore), torso=True)
                    if solution and _insert(scene, joints, motion.geometry, a, j, f, solution, floor):
                        changed.add(f)
            if changed:
                fitted['wrist_arc'] = sorted(changed)
    finally:
        scene.frame_set(current, subframe=sub)


def bridge_rise(motion, scene, shot, objects, joints, planted):
    from contact_cast import _movable
    from contact_solver import _pose
    from contact_support import _tip
    from support_handoff import _editable

    current, subframe = scene.frame_current, scene.frame_subframe
    changed = {}
    for a, parts in joints.items():
        root, links = objects[a], motion.links[a]
        recovery = motion.changes.get(root.name, {}).get('recovery')
        if (not recovery or links.ground.get('source') != 'explicit' or links.solids or links.held or links.shoes
                or any(row['actor'] == a for row in shot.get('handoffs', []))
                or any(a in (row['actor'], row['target']) for row in shot.get('reaches', []))
                or not _movable(dict(parts, root=root))):
            continue
        frame = min(recovery) - 1
        if not shot['start'] <= frame < shot['end'] or not planted[root.name].isdisjoint((frame, frame + 1)):
            continue
        rows = motion.shot_rows[frame - shot['start']:frame - shot['start'] + 2]
        if ([row['frame'] for row in rows] != [frame, frame + 1] or any(row.get('excluded') for row in rows)
                or rows[0].get('shot') != rows[1].get('shot') or rows[1].get('repeat_previous')):
            continue
        floor = links.ground['z']
        shapes, scale = motion.geometry[a]
        for j in (4, 6):
            upper, fore = (parts[TAGS[k]] for k in (j, j + 1))
            if (set(upper.children) != {fore} or fore.children
                    or any(any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION'
                           or not _editable(ob) or not _linear(ob, frame) for ob in (upper, fore))):
                continue
            samples = []
            for i in range(33):
                scene.frame_set(frame + i // 32, subframe=(i % 32) / 32)
                samples.append(_pose(parts))
            solution = _detour(np.stack(samples), shapes, scale, j, floor, _tip(fore))
            if solution and _insert(scene, joints, motion.geometry, a, j, frame, solution, floor):
                changed[root.name] = [frame]
    if (scene.frame_current, scene.frame_subframe) != (current, subframe):
        scene.frame_set(current, subframe=subframe)
    return changed
