"""Recover back support when a low arm lifts a whole supine-to-inverted roll."""
import math

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _points, _rotations, clear_poses, contacts, moved
    from .motion_fit import _observed, _pixels
else:
    from contact_math import PAIRS, TAGS, _points, _rotations, clear_poses, contacts, moved
    from motion_fit import _observed, _pixels


def _entry(rows, pairs, actor, projected, size):
    """Require a sustained low head while the hips roll up above the shoulders."""
    if len(rows) < 5:
        return
    height = size[1]
    first = rows[0]['frame']
    track = pairs[first].get(actor)
    if track is None:
        return
    evidence = {}
    for i, row in enumerate(rows):
        f = row['frame']
        if f != first + i or row.get('excluded') or row.get('shot') != rows[0].get('shot'):
            return
        people = [p for p in row['people'] if p['id'] == track]
        if len(people) != 1 or people[0].get('ambiguous'):
            return
        person = people[0]
        if pairs[f].get(actor) != track:
            # Only bridge a short interpolation bounded by direct observations.
            if (not evidence or f - max(evidence) > 2 or actor in pairs[f] or track in pairs[f].values()
                    or person.get('box_source') != 'interpolated'):
                return
            continue
        face = _observed(person, 'nose', size, .65)
        hips = [_observed(person, s + '_hip', size, .45) for s in ('left', 'right')]
        shoulders = [_observed(person, s + '_shoulder', size, .5) for s in ('left', 'right')]
        if not (face and face[1] > .74 * height and all(shoulders) and any(hips)):
            return
        shoulder = np.mean(shoulders, axis=0)
        hip = np.mean(list(filter(None, hips)), axis=0)
        if shoulder[1] < .76 * height or abs(face[1] - shoulder[1]) > .13 * height:
            return
        elevation = shoulder[1] - hip[1]
        if not evidence and abs(elevation) > .06 * height:
            return
        head = projected[f][actor].get('nose')
        if head is None or not math.isfinite(head[1]):
            return
        y = head[1]
        evidence[f] = face[1], elevation, y
        if (i >= 4 and len(evidence) >= 5 and f - 1 in evidence and first + 1 in evidence
                and elevation >= .14 * height and evidence[f - 1][1] >= .06 * height
                and abs(face[1] - evidence[first][0]) < .09 * height
                and min(evidence[n][0] - evidence[n][2] for n in (first, first + 1)) > .035 * height
                and y - evidence[first][2] > .085 * height):
            return f


def _arm(shapes, pose, j, tip, matrix, drop, prior, scale, ground):
    """Test fixed-length shoulder elevation and flexion in the original elbow plane."""
    shoulder, elbow = pose[j:j + 2, :3, 3]
    wrist = pose[j + 1, :3, :3] @ tip + elbow
    upper = elbow - shoulder
    axis = np.cross(upper, [0., 0., 1.])
    hinge = np.cross(upper, wrist - elbow)
    strength = np.linalg.norm(hinge)
    if np.linalg.norm(axis) < .01 * scale or strength < .002 * scale**2:
        return
    axis /= np.linalg.norm(axis)
    hinge /= strength
    flex = math.atan2(strength, upper @ (wrist - elbow))
    angles = np.stack(np.meshgrid(np.arange(0, 69, 4), np.arange(-45, 46, 5), np.arange(-45, 46, 15)), -1)
    lift, bend, yaw = np.radians(angles.reshape(-1, 3)).T
    normals = _rotations(yaw[:, None] * [0., 0., 1.]) @ axis
    delta = np.zeros((len(lift), 8, 3))
    delta[:, j] = normals * lift[:, None]
    delta[:, j + 1] = hinge * bend[:, None]
    trial = moved(pose, delta)
    low = np.minimum.reduce([_points(trial[:, k], shapes[k].vertices)[:, :, 2].min(axis=1)
                             for k in (j, j + 1)])
    margin = low - ground - drop
    valid = ((margin >= .0002 * scale) & (margin < .085 * scale) & (flex + bend > .02)
             & (flex + bend < math.radians(155)))
    if not valid.any():
        return
    pairs = [pair for pair in PAIRS if j in pair or j + 1 in pair]
    valid[valid] = clear_poses(shapes, trial[valid], .0001 * scale, pairs)
    if not valid.any():
        return
    points = trial[:, j + 1, :3, :3] @ tip + trial[:, j + 1, :3, 3]
    displacement = np.linalg.norm(_pixels(matrix, points) - _pixels(matrix, wrist + [0, 0, drop]), axis=1)
    length = np.linalg.norm(_pixels(matrix, shoulder) - _pixels(matrix, shoulder + [0, 0, .5 * scale]))
    if not math.isfinite(length) or length < 1.:
        return
    cost = ((displacement / length)**2 + .1 * (lift**2 + bend**2)
            + (margin / (.07 * scale))**2 + .15 * np.sum((delta[:, j:j + 2] - prior)**2, axis=(1, 2)))
    valid &= np.isfinite(cost)
    if valid.any():
        return delta[np.argmin(np.where(valid, cost, np.inf)), j:j + 2]


def _roll(motion, actor, parts, poses, matrices, first, end):
    from contact_cast import _contacts
    from contact_support import _tip
    from support_handoff import _world

    ground = motion.links[actor].ground['z']
    shapes, scale = motion.geometry[actor]
    tips = {j: _tip(parts[TAGS[j + 1]]) for j in (4, 6)}
    prior = np.zeros((8, 3))
    keys = {}
    for f in range(first, end + 1):
        pose = poses[f][actor]
        low = np.array([(shape.vertices @ p[2, :3]).min() + p[2, 3] - ground
                        for shape, p in zip(shapes, pose)])
        if (low[:4].min() < .15 * scale or abs(low[4:8].min()) > .01 * scale or
                low[9] > .43 * scale or (f == first and abs(low[8] - low[9]) > .10 * scale)):
            return
        # A real support transition ends when the head is already near the floor.
        if f == end:
            if low[9] <= .08 * scale and len(keys) >= 4:
                return keys
            return
        if low[9] < .12 * scale:
            return
        step = min(.30 * scale, low[9] - .027 * scale, min(low[8], low[:4].min()) - .001 * scale)
        if step < .08 * scale:
            return
        angles = np.zeros((8, 3))
        for j in (4, 6):
            choice = _arm(shapes, pose, j, tips[j], matrices[f], step, prior[j:j + 2], scale, ground)
            if choice is None:
                return
            angles[j:j + 2] = choice
        trial = moved(pose, angles)[0]
        # Settle on the actual lowest vertex. The search margin is only for
        # filtering arm directions, not a gap to leave beneath the performer.
        step = min((shape.vertices @ p[2, :3]).min() + p[2, 3] - ground for shape, p in zip(shapes, trial))
        if step > .33 * scale:
            return
        trial[:, 2, 3] -= step
        if contacts(shapes, trial, .0001 * scale):
            return
        world = {a: _world(motion.geometry[a][0], trial if a == actor else p, range(len(TAGS)))
                 for a, p in poses[f].items()}
        if any(actor in (a, b) for a, b, *_ in _contacts(world)):
            return
        keys[f] = step, angles, trial
        prior = angles


def fit_roll(motion, scene, shot, objects, joints, poses, matrices, pairs, projected, planted):
    from contact_cast import _movable
    from contact_solver import _bake
    from mathutils import Vector
    from support_handoff import _editable, _write_prop

    first, last = shot['start'], shot['end']
    rows = motion.shot_rows[:max(5, round(.6 * scene.render.fps / scene.render.fps_base))]
    changes = set()
    for a in pairs[first]:
        links = motion.links[a]
        if (links.held or links.shoes or links.solids or links.ground.get('source') != 'explicit'
                or any(h['actor'] == a for h in shot.get('handoffs', []))):
            continue
        end = _entry(rows, pairs, a, projected, motion.size)
        if end is None:
            continue
        root, parts = objects[a], joints[a]
        if (any(root.lock_location) or not _movable(dict(parts, root=root)) or not _editable(root)
                or any(f in planted[root.name] for f in range(first, end))
                or any(any(ob.lock_rotation) or not _editable(ob) or ob.rotation_mode != 'QUATERNION'
                       for ob in (parts[k] for k in TAGS[4:8]))):
            continue
        keys = _roll(motion, a, parts, poses, matrices, first, end)
        if keys:
            locations = {}
            for f in range(first, last + 1):
                scene.frame_set(f)
                locations[f] = root.location.copy()
            _bake(scene, parts, {f: v[1] for f, v in keys.items()}, first, last)
            _write_prop(root, locations, {f: Vector((0, 0, -v[0])) for f, v in keys.items()})
            for f, v in keys.items():
                poses[f][a] = v[2]
            changes.add(root.name)
            motion.changes[root.name]['roll'] = sorted(keys)
    return changes
