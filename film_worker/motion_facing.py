"""Twist an upright L3 torso when a sustained reach confirms foreshortening."""
import math
from collections import defaultdict
from itertools import groupby
from statistics import median

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, clear_poses, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _projection
else:
    from contact_math import PAIRS, TAGS, _rotations, clear_poses, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _projection


_CORE = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')
_TURNS = np.radians(np.arange(-72, 73, 4))


def _widths(points):
    """Use the signed transverse axis of this body, including camera roll."""
    left, right, hip, other = (np.asarray(points[key]) for key in _CORE)
    down = (hip + other - left - right) / 2
    length = np.linalg.norm(down)
    across = np.array((down[1], -down[0])) / max(length, 1.)
    return length, across, (left - right) @ across, (hip - other) @ across


def _axis(pose):
    delta = pose[9, :3, 3] - pose[8, :3, 3]
    return delta / max(np.linalg.norm(delta), 1e-9)


def _choose(pose, matrix, refs, observed, projected, j, size):
    """Require agreement of hips, shoulders and arm, never a wrist-side swap."""
    if (not all(k in observed and k in projected for k in _CORE)
            or not all(k in refs for k in (4, 6)) or _axis(pose)[2] < .6):
        return
    height, across, width, hip = _widths(observed)
    length, _, span, pelvis = _widths(projected)
    if (min(height, length) < .075 * min(size) or across[0] < .6
            or not .35 * height <= abs(width) <= 1.05 * height
            or not .30 <= hip / width <= .85
            or not -.65 < span / width < .85 or not -.65 < pelvis / hip < .85
            or span / length / (width / height) > .90):
        return
    # Compare both rotation senses in the actual lens. A yaw toward the
    # optical axis can *narrow* the shoulders near the edge of the frame.
    origin = pose[8, :3, 3]
    rotation = _rotations(_TURNS[:, None] * _axis(pose))
    points = np.vstack([_chain(pose, k, refs[k]) for k in (j, 10 - j)])
    screen = _pixels(matrix, origin + (points - origin) @ rotation.transpose(0, 2, 1))
    side = 1 if j == 4 else -1
    trial = side * (screen[:, 0] - screen[:, 3])
    width_error = np.abs(trial @ across - width)
    delta = np.subtract(*(observed[k] for k in _CORE[:2]))
    loss = np.sum((trial - delta)**2, axis=1) + (.14 * height * _TURNS)**2
    baseline = len(_TURNS) // 2
    valid = (width_error + .04 * height < width_error[baseline]) & (trial @ across * width > 0)
    _, elbow, wrist = CHAINS[j]
    if elbow in observed and wrist in observed:
        direction = np.subtract(observed[wrist], observed[elbow])
        if np.linalg.norm(direction) < .1 * height:
            return
        arm = screen[:, 2] - screen[:, 1]
        loss += .5 * np.sum((arm - direction)**2, axis=1)
    # Give the reaching chain priority, but protect the other arm too.
    for k, name in enumerate((*CHAINS[j], *CHAINS[10 - j])):
        if name not in observed:
            continue
        error = np.linalg.norm(screen[:, k] - observed[name], axis=1)
        loss += error**2 * (1. if k < 3 else .55)
        if k in (1, 2):
            valid &= error < error[baseline]
        if k == 5:
            valid &= error < error[baseline] + .3 * height
    valid &= np.isfinite(loss) & (loss < .88 * loss[baseline])
    if valid.any():
        return float(_TURNS[np.argmin(np.where(valid, loss, np.inf))])


def _edge_follow(person, cast, row, a, side, size):
    # Match only an existing track walking out of the image. Its head can
    # have just crossed the boundary while one arm remains fully visible.
    shoulder, elbow, wrist = CHAINS[side]
    hip = shoulder.replace('shoulder', 'hip')
    head = cast.get(a, {}).get('nose')
    face = _observed(person, 'nose', size)
    if (not head or not face or 0 <= head[0] < size[0] or math.dist(face, head) >= .085 * min(size)
            or not all(_observed(person, key, size) for key in (shoulder, elbow, wrist, hip))):
        return False
    if any(b != a and p.get('nose') and math.dist(p['nose'], face) < .16 * min(size) for b, p in cast.items()):
        return False
    return not any(p is not person and (q := _observed(p, 'nose', size, .45)) and
                   math.dist(q, head) < .16 * min(size) for p in row['people'])


def _observations(rows, pairs, reaches, size, projected=None):
    """Both the extending and receiving actor must be independently paired."""
    tracks = defaultdict(dict)
    last = {}
    for row in rows:
        f = row['frame']
        if row.get('excluded') or f not in pairs:
            continue
        actors = {key: a for a, key in pairs[f].items()}
        active = defaultdict(set)
        for (key, side), (other, arm, _) in reaches.get(f, {}).items():
            if key in actors and other in actors and key != other:
                event = key, side, other, arm
                active[key, side].add(event)
                active[other, arm].add(event)
        for person in row['people']:
            key = person['id']
            if (person.get('ambiguous') or sum(p['id'] == key for p in row['people']) != 1
                    or person.get('box_source') == 'interpolated'
                    or person.get('detection_confidence', 1.) < .5):
                continue
            idx = row.get('shot'), key
            a = actors.get(key)
            if a is not None:
                last[idx] = a
            elif (not projected or f not in projected or idx not in last or last[idx] in pairs[f]):
                continue
            else:
                a = last[idx]
            points = {k: p for k in (*_CORE, *CHAINS[4][1:], *CHAINS[6][1:])
                      if (p := _observed(person, k, size))}
            # A marginal direct torso can corroborate a short hole between
            # strong arm samples. It cannot create an interaction or a turn.
            weak = {k: p for k in _CORE if (p := _observed(person, k, size, .55))}
            for j, side in ((4, 'L'), (6, 'R')):
                shoulder, elbow, wrist = CHAINS[j]
                label = a, *idx, j
                if key not in actors and (f - 1 not in tracks[label] or
                        not _edge_follow(person, projected[f], row, a, j, size)):
                    continue
                if shoulder in weak and (elbow in points or wrist in points or all(k in weak for k in _CORE)):
                    reliable = elbow in points and wrist in points and all(k in points for k in _CORE)
                    tracks[label][f] = {**points, **weak}, active[key, side] if reliable else set()
    return tracks


def _cropped(obs, anchor, j, size):
    # A crop can duplicate the one visible arm on both sides. Never use
    # those coincident shoulders to establish orientation. Only continue
    # the adjacent turn if the visible forearm is still pointing that way.
    shoulder, elbow, wrist = CHAINS[j]
    hip = shoulder.replace('shoulder', 'hip')
    x, y = obs[shoulder]
    return (wrist in obs and elbow in obs and hip in obs and obs[hip][1] > y
            and min(x, size[0] - x) < .24 * min(size)
            and (not all(k in obs for k in _CORE[:2]) or
                 math.dist(*(obs[k] for k in _CORE[:2])) < .03 * min(size))
            and np.subtract(obs[wrist], obs[elbow]) @ np.subtract(anchor[wrist], anchor[elbow]) > 0)


def _bridge(values, raw, j, size):
    """Bracket at most two missing elbow observations on the same track."""
    for f, angle in raw.items():
        if not angle or not all(k in values[f][0] for k in CHAINS[j]):
            continue
        for n in (f + 2, f + 3):
            if not raw.get(n) or raw[n] * angle <= 0 or not all(k in values[n][0] for k in CHAINS[j]):
                continue
            start, end = values[f][0], values[n][0]
            if any(math.dist(start[k], end[k]) >= .07 * min(size) for k in CHAINS[j]):
                continue
            for i in range(f + 1, n):
                points = values[i][0]
                if (CHAINS[j][1] in points or not all(k in points for k in _CORE)
                        or any(math.dist(start[k], points[k]) > .08 * min(size) for k in _CORE)
                        or _widths(points)[2] * _widths(start)[2] <= 0
                        or _widths(points)[3] * _widths(start)[3] <= 0):
                    continue
                t = (i - f) / (n - f)
                hints = {k: tuple(x + t * (y - x) for x, y in zip(start[k], end[k])) for k in CHAINS[j][1:]}
                yield i, (angle + t * (raw[n] - angle), {**hints, **points})


def _proposals(tracks, poses, matrices, refs, projected, size, ramp):
    turns = defaultdict(dict)
    source = {}
    for (a, shot, identity, j), values in tracks.items():
        for _, run in groupby(enumerate(values), lambda item: item[1] - item[0]):
            frames = [f for _, f in run]
            if sum(bool(values[f][1]) for f in frames) < 2:
                continue
            raw = {f: _choose(poses[f][a], matrices[f], refs[a], values[f][0], projected[f][a], j, size)
                   for f in frames}
            seeds = {f for f in frames if raw[f] and values[f][1]}
            strong = {f for f in seeds if any(n in seeds and raw[n] * raw[f] > 0 and values[f][1] & values[n][1]
                                              for n in (f - 1, f + 1))}
            if not strong:
                continue
            # After the wrist separates, keep following only the same actor,
            # side and shot. A continuation never extends its own deadline.
            bridge = dict(_bridge(values, raw, j, size))
            for f in frames:
                nearby = (n for n in range(f - ramp * 2, f + ramp + 1) if n in strong)
                anchor = min(nearby, key=lambda n: abs(n - f), default=None)
                if anchor is None or _axis(poses[f][a])[2] < .6:
                    continue
                obs = values[f][0]
                if f in bridge and bridge[f][0] * raw[anchor] > 0:
                    turn, obs = bridge[f]
                elif raw[f] and raw[f] * raw[anchor] > 0 and CHAINS[j][1] in obs:
                    turn = median(raw[n] for n in (f - 1, f, f + 1) if raw.get(n) and raw[n] * raw[f] > 0)
                elif _cropped(obs, values[anchor][0], j, size):
                    turn = raw[anchor]
                else:
                    continue
                if abs(turn) > abs(turns[a].get(f, 0.)):
                    turns[a][f] = turn
                    # When the interaction ends there is no paired IK goal.
                    # Fit the arm independently to avoid an early retraction.
                    source[a, f] = obs, j if f in strong or f < anchor else None, (shot, identity)
    return turns, source


def _limit(turns, start, end, step):
    """Taper changes on both sides of any unsupported frame or geometry veto."""
    for direction, edge in ((1, start), (-1, end)):
        for f in sorted(turns, reverse=direction < 0):
            if f == edge:
                continue
            near = turns.get(f - direction, 0.)
            limit = abs(near) + step if turns[f] * near >= 0 else step / 2
            turns[f] = math.copysign(min(abs(turns[f]), limit), turns[f])


def _twist(pose, radians):
    # The axis through the actual torso and head pivots leaves the neck in
    # place. Counter-rotating the head preserves its entire world matrix.
    rotation = _rotations(_axis(pose) * radians)
    origin = pose[8, :3, 3]
    trial = pose.copy()
    trial[4:9, :3, :3] = rotation @ pose[4:9, :3, :3]
    trial[4:9, :3, 3] = origin + (pose[4:9, :3, 3] - origin) @ rotation.T
    return trial


_FREE = [(x, y, z) for x in range(-32, 33, 8) for y in range(-16, 17, 8) for z in range(-32, 33, 8)
         if x*x + y*y + z*z <= 38**2]


def _arm_options(shapes, scale, pose, j, matrix, ref, observed, protect, previous, turn):
    # Leave the reaching arm for the downstream two-bone solve. Its partner
    # may need an independent shoulder rotation to keep a wrist in frame.
    sign = -1 if j == 4 else 1
    options = [(0, sign * d, 0) for d in range(7)]
    options.extend((0, 0, k * d) for d in range(4, 33, 4) for k in (1, -1))
    if protect:
        options.extend(_FREE)
    local = np.radians(options)
    angles = np.zeros((len(local), 8, 3))
    angles[:, j] = local @ pose[8, :3, :3].T
    choices = moved(pose, angles)
    pairs = [p for p in PAIRS if j in p or j + 1 in p]
    valid = clear_poses(shapes, choices, .0002 * scale, pairs)
    cost = .2 * np.sum(local**2, axis=1)
    if protect:
        valid &= np.linalg.norm(local, axis=1) <= abs(turn) * .85 + math.radians(1)
        delta = np.linalg.norm(local - previous, axis=1)
        cost += .55 * delta**2 + 5. * np.maximum(0., delta - math.radians(16))**2
        cost += 3. * np.maximum(0., np.linalg.norm(local, axis=1) - abs(turn))**2
        if CHAINS[j][0] in observed:
            shoulder, elbow, wrist = CHAINS[j]
            length, _, width, _ = _widths(observed) if all(k in observed for k in _CORE) else (0., 0., 0., 0.)
            if abs(width) > .25 * length or (elbow in observed and wrist in observed):
                hand = observed.get(wrist, observed[shoulder])
                width = max(1., abs(width), .65 * math.dist(observed[shoulder], hand))
                fore = choices[:, j + 1]
                middle = fore[:, :3, 3]
                end = middle + fore[:, :3, :3] @ ref
                for point, key in zip((middle, end), CHAINS[j][1:]):
                    if key in observed:
                        cost += np.sum((_pixels(matrix, point) - observed[key])**2, axis=1) / width**2
    indices = np.flatnonzero(valid & np.isfinite(cost))
    for i in indices[np.argsort(cost[indices], kind='stable')]:
        yield choices[i], local[i]


def _occluded(meshes, matrix, heads):
    """Conservative screen bounds, with the camera depth of each head centre."""
    covered = np.zeros(len(heads), dtype=bool)
    for vertices in meshes:
        depth = vertices @ matrix[2, :3] + matrix[2, 3]
        if depth.min() <= 1e-6:
            return np.ones(len(heads), dtype=bool)
        xy = _pixels(matrix, vertices)
        covered |= ((depth.min() < heads[:, 2]) & (heads[:, :2] >= xy.min(axis=0)).all(axis=1)
                    & (heads[:, :2] <= xy.max(axis=0)).all(axis=1))
    return covered


def _safe(motion, poses, a, turn, matrix, observed, primary, prior):
    from contact_cast import _contacts
    from support_handoff import _world

    shapes, scale = motion.geometry[a]
    pose = _twist(poses[a], turn)
    # Support has not run yet. Leave its lowest mesh undisturbed, even if
    # the authored feet currently penetrate the floor.
    floor = _world(shapes, poses[a], range(4))[1][:, 2].min() + .08 * scale
    ground = motion.links[a].ground.get('z')
    if ground is not None:
        floor = max(floor, ground + .02 * scale)
    before = _world(shapes, poses[a], range(4, 9))
    if before[1][:, 2].min() < floor:
        return
    cast = {b: _world(motion.geometry[b][0], p, range(len(TAGS))) for b, p in poses.items() if b != a}
    centers = np.array([p[9, :3, :3] @ motion.centers[b] + p[9, :3, 3] for b, p in poses.items()])
    xy = _pixels(matrix, centers)
    heads = np.column_stack((xy, centers @ matrix[2, :3] + matrix[2, 3]))
    heads = heads[((xy >= 0) & (xy < motion.size)).all(axis=1)]
    visible = heads[~_occluded(before[0], matrix, heads)]

    def clear(trial, indices):
        world = _world(shapes, trial, indices)
        return (world[1][:, 2].min() >= floor and not _occluded(world[0], matrix, visible).any()
                and not any(next(_contacts({a: world, b: other}), None) for b, other in cast.items()))

    if not clear(pose, [8]):
        return
    corrections = []
    for i, j in enumerate((4, 6)):
        previous = prior[i] if prior is not None else np.zeros(3)
        options = _arm_options(shapes, scale, pose, j, matrix, motion.refs[a][j], observed, j != primary, previous, turn)
        for trial, rotation in options:
            if clear(trial, (j, j + 1)):
                pose = trial
                corrections.append(rotation)
                break
        else:
            return
    return pose, corrections


def _write(scene, parts, keys, start, end):
    from contact_solver import _curves
    from mathutils import Quaternion, Vector

    # Like contact_solver._bake, keep raw components at the guard frames.
    # The compiler owns linear channels. Guard sparse Bezier curves too.
    targets = [parts[tag] for tag in ('torso', 'head', 'upper_arm.L', 'upper_arm.R')]
    frames = {n for f in keys for n in (f - 1, f, f + 1) if start <= n <= end}
    if any(key.interpolation != 'LINEAR' for ob in targets for curve in _curves(ob) for key in curve.keyframe_points):
        frames = range(start, end + 1)
    values = []
    for f in sorted(frames):
        scene.frame_set(f)
        quats = [ob.rotation_quaternion.copy() for ob in targets]
        if f in keys:
            angle, spread = keys[f]
            q = Quaternion(parts['head'].location, angle)
            quats[0] = quats[0].normalized() @ q
            quats[1] = q.inverted() @ quats[1].normalized()
            for i, amount in enumerate(spread, 2):
                if amount.any():
                    quats[i] = Quaternion(Vector(amount), np.linalg.norm(amount)) @ quats[i].normalized()
        values.append((f, quats))
    for f, quats in values:
        for ob, q in zip(targets, quats):
            ob.rotation_quaternion = q
            ob.keyframe_insert(data_path='rotation_quaternion', frame=f)
    for ob in targets:
        for curve in _curves(ob):
            for key in curve.keyframe_points:
                if key.co.x in frames:
                    key.interpolation = 'LINEAR'


def fit_facing(motion, scene, shot, objects, joints, poses, matrices, projected, pairs):
    """Use the existing frame_cast sample, before support and free-arm IK."""
    if not getattr(motion, 'reaches', {}):
        return
    from contact_cast import _movable
    from support_handoff import _editable

    fps = scene.render.fps / scene.render.fps_base
    tracks = _observations(motion.shot_rows, pairs, motion.reaches, motion.size, projected)
    ramp = max(2, round(.16 * fps))
    proposals, source = _proposals(tracks, poses, matrices, motion.refs, projected, motion.size, ramp)
    for a, turns in proposals.items():
        root, parts, links = objects[a], joints[a], motion.links[a]
        if (links.held or links.shoes or links.solids or any(row['actor'] == a for row in shot.get('handoffs', []))
                or not _movable(dict(parts, root=root)) or not _editable(root)
                or any(any(ob.lock_rotation) or not _editable(ob) or ob.rotation_mode != 'QUATERNION'
                       for ob in (parts[tag] for tag in TAGS[4:]))):
            continue
        # A veto changes the ramp as well. Recheck the actual smaller turns
        # since a smaller angle need not be collision-free.
        while turns:
            _limit(turns, shot['start'], shot['end'], math.radians(min(18., 450. / fps)))
            solved = {}
            for f in sorted(turns):
                obs, arm, identity = source[a, f]
                prior = solved[f - 1][1] if f - 1 in solved and source[a, f - 1][2] == identity else None
                result = _safe(motion, poses[f], a, turns[f], matrices[f], obs, arm, prior)
                if result:
                    solved[f] = result
            if len(solved) == len(turns):
                break
            turns = {f: turns[f] for f in solved}
        if not turns:
            continue
        keys = {}
        for f, angle in turns.items():
            pose, spread = solved[f]
            poses[f][a] = pose
            projected[f][a] = _projection(matrices[f], pose, motion.refs[a], motion.centers[a])
            keys[f] = angle, spread
        _write(scene, parts, keys, shot['start'], shot['end'])
        motion.changes[root.name]['facing'] = sorted(keys)
