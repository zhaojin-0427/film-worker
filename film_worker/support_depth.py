"""Restore depth at cropped handoffs when lifting a performer onto the floor."""
from itertools import groupby

import numpy as np


def _ease(frames, offsets):
    """Blend a depth correction into adjacent frames of the same observed take."""
    active = {f: offsets[f] for f in frames if f in offsets}
    if not active:
        return {}
    result = {}
    for f in frames:
        # Extend each correction two frames. Don't blur the peak that clears
        # the other performer, and never carry a position across a lost ID.
        values = [active[n] * (1 - abs(n - f) / 3) for n in range(f - 2, f + 3) if n in active]
        if values:
            result[f] = max(values, key=np.linalg.norm)
    for direction in (1, -1):
        for f in sorted(result, reverse=direction < 0):
            other = result.get(f - direction, np.zeros(3))
            delta = result[f] - other
            result[f] = other + delta / max(1., np.linalg.norm(delta) / .08)
    return result


def align_depth(motion, scene, shot, objects, joints, camera, planted):
    """Keep feet on the floor, reach unchanged and the face near its measured UV."""
    from mathutils import Vector
    from contact_cast import _contacts, _movable
    from contact_math import TAGS
    from contact_solver import _pose
    from motion_fit import _camera, _pixels
    from support_handoff import _schedule, _world, _write_prop

    schedule = _schedule(shot)
    shared = {a for props in schedule.values() for hands in props.values() if len(hands) == 2 for a, _ in hands}
    for a in sorted(shared.intersection(motion.framed)):
        root = objects[a]
        if not _movable(dict(joints[a], root=root)):
            continue
        samples, desired = {}, {}
        for f, (identity, target, z) in motion.framed[a].items():
            if f not in schedule or f in planted[root.name] or f - 1 in planted[root.name]:
                continue
            scene.frame_set(f)
            if root.location.z - z < .01:
                continue
            props = {name: hands for name, hands in schedule[f].items() if any(h[0] == a for h in hands)}
            if not props:
                continue
            pose = {name: _pose(parts) for name, parts in joints.items()}
            world = {b: _world(motion.geometry[b][0], p, range(len(TAGS))) for b, p in pose.items()}
            head = pose[a][9]
            center = head[:3, :3] @ motion.centers[a] + head[:3, 3]
            matrix = _camera(scene, camera, motion.size)
            ray = center - camera.matrix_world.translation[:]
            ray[2] = 0
            distance = np.linalg.norm(ray)
            if distance < .1:
                continue
            ray /= distance
            samples[f] = identity, pose, world, props, center, matrix, target
            partners = {b for n in range(f - 2, f + 3) for label in props
                        for b, _ in schedule.get(n, {}).get(label, ()) if b != a}
            if not any(d >= .01 and a in (b, c) and (b in partners or c in partners)
                       for b, c, _, _, d, _ in _contacts(world)):
                continue
            across = np.array([ray[1], -ray[0], 0.])
            # A horizontal step along the line of sight reduces the vertical
            # framing error caused by grounding, with at most 5 cm lateral slack.
            candidates = [ray * depth + across * side for depth in (.05, .10, .15, .175, .20)
                          if depth <= .20 * distance for side in (0., -.025, .025, -.05, .05)]

            def score(step):
                return np.linalg.norm(_pixels(matrix, center + step) - target) + abs(step @ across) * motion.size[1]

            for step in sorted(candidates, key=score):
                if _safe(a, step, samples[f], joints, objects):
                    desired[f] = step
                    break
        if not desired:
            continue
        moves = {}
        for _, group in groupby(enumerate(sorted(samples)), lambda t: (t[1] - t[0], samples[t[1]][0])):
            frames = [f for _, f in group]
            trial = _ease(frames, desired)
            if len(trial) < 2:
                continue
            for f, step in trial.items():
                scene.frame_set(f)
                if not _safe(a, step, samples[f], joints, objects):
                    break
            else:
                moves.update((f, Vector(d)) for f, d in trial.items())
        if moves:
            locations = {}
            for f in range(shot['start'], shot['end'] + 1):
                scene.frame_set(f)
                locations[f] = root.location.copy()
            _write_prop(root, locations, moves)
            motion.changes[root.name]['depth'] = sorted(moves)


def _safe(a, step, sample, joints, objects):
    from contact_cast import _contacts
    from motion_fit import _pixels, _protect_grips

    _, pose, world, props, center, matrix, target = sample
    if np.linalg.norm(_pixels(matrix, center + step) - target) >= np.linalg.norm(_pixels(matrix, center) - target):
        return False
    shifts = {b: np.zeros(3) for b in pose}
    shifts[a] = step.copy()
    _protect_grips(pose, shifts, props, objects, joints)
    if not np.allclose(shifts[a], step):
        return False
    return not any(a in (b, c) and d >= .01 for b, c, _, _, d, _ in _contacts(world, shifts))
