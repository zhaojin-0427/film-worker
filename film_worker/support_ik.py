"""Repair brief losses of a marked two-hand grip using rigid L3 rotations."""
import math

import numpy as np
from mathutils import Quaternion, Vector

if __package__:
    from .contact_math import PAIRS, TAGS, contacts, moved
    from .contact_solver import _bake, _geometry, _pose
else:
    from contact_math import PAIRS, TAGS, contacts, moved
    from contact_solver import _bake, _geometry, _pose


def _gaps(errors, scale, fps):
    """Accept only synchronous loss and recovery of both authored grips."""
    lengths = np.linalg.norm(errors, axis=2) / scale
    loose = lengths.max(axis=1) > .055
    if np.mean(lengths.max(axis=1) < .05) < .60:
        return
    indices = np.flatnonzero(np.diff(np.r_[False, loose, False]))
    for a, b in zip(indices[::2], indices[1::2]):
        if a < 2 or b + 2 > len(errors) or b - a > max(2, round(.45 * fps)):
            continue
        if loose[a - 2] or loose[b + 1]:
            continue
        k = a + lengths[a:b].mean(axis=1).argmax()
        # The target has moved coherently away from both hands. Independent
        # releases, a thrown prop and persistent gaps are not grip evidence.
        if lengths[k].min() < .09 or np.linalg.norm(errors[k, 0] - errors[k, 1]) > .45 * scale * lengths[k].min():
            continue
        yield range(int(a), int(b))


def _rotvec(q):
    if q.w < 0:
        q.negate()
    return np.array(q.axis) * q.angle


def _choices(shoulder, elbow, wrist, grip):
    """Intersect both fixed bone spheres and vary swivel about shoulder→grip."""
    a, b = elbow - shoulder, wrist - elbow
    line = grip - shoulder
    length = line.length
    if not abs(a.length - b.length) + 1e-5 < length < a.length + b.length - 1e-5:
        return
    axis = line.normalized()
    along = (a.length_squared - b.length_squared + length**2) / (2 * length)
    radius = math.sqrt(max(0., a.length_squared - along**2))
    pole = a - axis * a.dot(axis)
    if pole.length < 1e-6:
        return
    pole.normalize()
    for angle in (0, 12, -12, 24, -24, 36, -36, 50, -50, 65, -65, 85, -85, 110, -110):
        upper = axis * along + (Quaternion(axis, math.radians(angle)) @ pole) * radius
        first = a.rotation_difference(upper)
        # Account for inherited shoulder rotation when keying the forearm.
        second = b.rotation_difference(first.inverted() @ (line - upper))
        yield np.array((_rotvec(first), _rotvec(second)))


def _candidates(shoulder, elbow, wrist, target, head, scale):
    # When the marker sits inside the head or chest, keep some gap rather
    # than forcing the rigid forearm through the body to reach its centre.
    offset = wrist - target
    outward = (target - head).normalized()
    directions = (offset.normalized(), outward, (outward + offset.normalized()).normalized(),
                  (shoulder - target).normalized(), (elbow - target).normalized(),
                  *[Vector(sign * axis) for sign in (-1, 1) for axis in np.eye(3)])
    for distance in (0., .02, .04, .06, .08, .10):
        if distance * scale >= offset.length * .75:
            break
        for direction in directions if distance else (outward,):
            for trial in _choices(shoulder, elbow, wrist, target + direction * (distance * scale)):
                yield trial, distance


def _fit(shapes, pose, tips, targets, scale, previous, floor):
    result = np.zeros((8, 3))
    for s in 'LR':
        index = TAGS.index('upper_arm.' + s)
        pairs = [p for p in PAIRS if index in p or index + 1 in p]
        # The second arm tests the final pair of rotated arms together.
        if s == 'L':
            pairs = [p for p in pairs if not any(TAGS[i] in ('upper_arm.R', 'forearm.R') for i in p)]
        best, cost = None, math.inf
        head = pose[-1, :3, :3] @ shapes[-1].vertices.mean(axis=0) + pose[-1, :3, 3]
        options = _candidates(Vector(pose[index, :3, 3]), Vector(pose[index + 1, :3, 3]),
                              Vector(tips[s]), Vector(targets[s]), Vector(head), scale)
        for trial, distance in options:
            if distance * 200 > cost:
                break
            result[index:index + 2] = trial
            score = distance * 200 + float(np.sum(trial**2) + .65 * np.sum((trial - previous[index:index + 2])**2))
            if score >= cost:
                continue
            candidate = moved(pose, result)[0]
            if contacts(shapes, candidate, .0002 * scale, pairs):
                continue
            if any((shapes[j].vertices @ candidate[j, 2, :3]).min() + candidate[j, 2, 3] < floor - 1e-5
                   for j in (index, index + 1)):
                continue
            best, cost = trial.copy(), score
        if best is None:
            return None
        result[index:index + 2] = best
    return result


def repair_grips(scene, parts, start, track, grips, reference):
    """Change only complete, collision-free runs. Return verified frame numbers."""
    if len(grips) != 2 or grips[0][0] != grips[1][0] or set(g[2] for g in grips) != {'L', 'R'}:
        return []
    arms = [parts[tag] for tag in TAGS if 'arm.' in tag]
    if any(ob.rotation_mode != 'QUATERNION' or ob.constraints or ob.children_recursive and
           any(child not in arms for child in ob.children_recursive) or
           ob.animation_data and (ob.animation_data.drivers or ob.animation_data.nla_tracks) for ob in arms):
        return []
    targets = {s: track.matrices[handle][:, :3, 3] for _, handle, s, _ in grips}
    tips = {s: track.tips['forearm.' + s] for s in 'LR'}
    initial = reference or track.tips
    errors = np.stack([targets[s] - initial['forearm.' + s] for s in 'LR'], axis=1)
    shapes, scale = _geometry(parts)
    fps = scene.render.fps / scene.render.fps_base
    accepted = []
    for run in _gaps(errors, scale, fps):
        changes = {}
        previous = np.zeros((8, 3))
        for i in run:
            pose = np.array([track.matrices[parts[tag]][i] for tag in TAGS])
            solution = _fit(shapes, pose, {s: tips[s][i] for s in 'LR'}, {s: targets[s][i] for s in 'LR'},
                            scale, previous, track.floor[i])
            if solution is None:
                break
            changes[start + i] = previous = solution
        if len(changes) != len(run):
            continue
        backup = {}
        for frame in changes:
            scene.frame_set(frame)
            backup[frame] = [o.rotation_quaternion.copy() for o in arms]
        _bake(scene, parts, changes, start, start + len(errors) - 1)
        for frame in changes:
            scene.frame_set(frame)
            if contacts(shapes, _pose(parts)):
                for f, values in backup.items():
                    for ob, value in zip(arms, values):
                        ob.rotation_quaternion = value
                        ob.keyframe_insert(data_path='rotation_quaternion', frame=f)
                break
        else:
            accepted.extend(changes)
    return accepted
