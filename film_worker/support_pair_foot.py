"""Recover an unreachable planted foot on the standing side of a shoulder hold."""
import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, clear_poses, contacts, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .support_inversion import _turn
else:
    from contact_math import TAGS, _rotations, clear_poses, contacts, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from support_inversion import _turn


def _support(rows, pairs, a, row, size):
    """Require the same lower ankle and independent support evidence on both sides of contact."""
    track = pairs.get(row['start'], {}).get(a)
    if track is None or not rows:
        return
    samples, holds = {}, set()
    side = None
    for r in rows:
        f = r['frame']
        ids = pairs.get(f, {})
        if (r.get('excluded') or r.get('shot') != rows[0].get('shot') or ids.get(a, track) != track
                or a not in ids and track in ids.values()):
            return
        people = [p for p in r['people'] if p['id'] == track]
        if len(people) != 1 or a not in ids:
            continue
        person = people[0]
        if person.get('ambiguous') or person.get('box_source') == 'interpolated':
            continue
        feet = [_observed(person, CHAINS[j][2], size, .65) for j in (0, 2)]
        if not all(feet):
            continue
        lower = int(feet[1][1] > feet[0][1])
        j = 2 * lower
        if (side is not None and side != j or abs(feet[1][1] - feet[0][1]) < .025 * min(size)
                or abs(feet[1][0] - feet[0][0]) < .15 * min(size)):
            return
        state = person.get('foot_state', {}).get(CHAINS[j][2])
        if state == 'raised_candidate':
            return
        hip, knee = (_observed(person, tag, size, .6) for tag in CHAINS[j][:2])
        if not hip or not knee:
            continue
        if min(knee[1] - hip[1], feet[lower][1] - knee[1]) < .08 * min(size):
            return
        side = j
        samples[f] = np.array([knee, feet[lower]])
        if state == 'support_candidate':
            holds.add(f)
    if (len(samples) < max(6, len(rows) - 1) or rows[0]['frame'] not in samples or rows[-1]['frame'] not in samples
            or not any(f + 1 in holds and f + 1 < row['start'] for f in holds)
            or not any(f - 1 in holds and f - 1 > row['end'] for f in holds)):
        return
    # A step or a jump is incompatible with one world-space landing.
    ankles = np.stack(list(samples.values()))[:, 1]
    if np.linalg.norm(np.diff(ankles, axis=0), axis=1).max() <= .04 * min(size):
        return side, samples


def _unreachable(poses, shapes, floor, scale):
    """Use the most distant vertex as an upper bound, even with both bones fully extended."""
    bounds = []
    for p in poses:
        gaps = []
        for j in (0, 2):
            length = np.linalg.norm(p[j, :3, 3] - p[j + 1, :3, 3])
            length += np.linalg.norm(shapes[j + 1].vertices, axis=1).max()
            gaps.append(p[j, 2, 3] - floor - length)
        bounds.append(min(gaps))
    return np.count_nonzero(np.asarray(bounds) > .01 * scale) >= .65 * len(bounds)


def _bend(pose, j, vertex, targets, twist, bend, floor, scale):
    """Lower the hip only by the amount required for a fixed sole corner and knee flexion."""
    hip, knee, foot = _chain(pose, j, vertex)
    upper, lower = knee - hip, foot - knee
    a, b = np.linalg.norm(upper), np.linalg.norm(lower)
    xy = targets - hip[:2]
    reach = a*a + b*b + 2*a*b * np.cos(bend)
    height = np.sqrt(np.maximum(reach - np.sum(xy**2, axis=1), 0.))
    maximum = hip[2] - floor - .0005 * scale
    height = np.minimum(height, maximum)
    line = np.column_stack((xy, -height))
    distance = np.linalg.norm(line, axis=1, keepdims=True)
    axis = line / distance
    along = (a*a - b*b + distance**2) / (2 * distance)
    radius = np.sqrt(np.maximum(0., a*a - along**2))
    pole = upper - axis * (axis @ upper)[:, None]
    pole /= np.maximum(np.linalg.norm(pole, axis=1, keepdims=True), 1e-8)
    bone = axis * along + radius * (_rotations(axis * twist[:, None]) @ pole[..., None])[..., 0]
    angles = np.zeros((len(targets), 8, 3))
    angles[:, j] = _turn(upper, bone)
    angles[:, j + 1] = _turn(lower, (_rotations(-angles[:, j]) @ (line - bone)[..., None])[..., 0])
    return angles, maximum - height


def _solve(motion, a, j, row, poses, observations):
    from contact_cast import _contacts
    from support_handoff import _world

    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    ref = motion.refs[a][j]
    vertices = shapes[j + 1].vertices
    first = next(iter(poses.values()))[a]
    outward = first[j, :3, 3] - first[2 - j, :3, 3]
    vertex = vertices[(vertices @ first[j + 1, :3, :3].T @ outward).argmax()]
    center = np.median([cast[a][j, :2, 3] for cast in poses.values()], axis=0)
    offsets = np.linspace(-.16, .16, 11)
    grid = np.meshgrid(offsets, offsets, np.arange(-60, 61, 20), np.arange(5, 21, 5))
    x, y, twist, bend = np.stack(grid, -1).reshape(-1, 4).T
    goals = center + scale * np.column_stack((x, y))
    cost = np.zeros(len(x))
    matrices = motion.extension_context[0]
    keys = {}
    for f, cast in poses.items():
        p = cast[a]
        angles, drop = _bend(p, j, vertex, goals, np.radians(twist), np.radians(bend), floor, scale)
        trials = moved(p, angles)
        trials[:, :, 2, 3] -= drop[:, None]
        shins = trials[:, j + 1]
        knee = shins[:, :3, 3]
        gap = (shins[:, 2, :3] @ vertices.T).min(1) + knee[:, 2] - floor
        tip = knee + shins[:, :3, :3] @ vertex
        other = 3 - j
        free = (p[other, 2, :3] @ shapes[other].vertices.T).min() + p[other, 2, 3] - floor - drop
        valid = (np.isfinite(cost) & (gap >= .00049 * scale) & (gap < .001 * scale) & (free > .032 * scale)
                 & (drop < .14 * scale) & (np.linalg.norm(angles, axis=2).max(1) < np.radians(47))
                 & (np.linalg.norm(tip[:, :2] - goals, axis=1) < .0001 * scale))
        if not valid.any():
            return
        valid[valid] = clear_poses(shapes, trials[valid], .001 * scale, [(0, 2), (0, 3), (1, 2), (1, 3)])
        if f in observations:
            ankle = knee + shins[:, :3, :3] @ ref
            error = _pixels(matrices[f], np.stack((knee, ankle), axis=1)) - observations[f]
            cost += np.sum(error**2, axis=(1, 2)) / (min(motion.size) / 18)**2
        # Favour small shoulder shifts throughout the approach and hold.
        cost += np.sum(angles**2, axis=(1, 2)) / np.radians(25)**2
        cost += (drop / (.025 * scale))**2 * (6. if f <= row['end'] else .2)
        cost[~valid] = np.inf
        keys[f] = angles[:, j:j + 2], drop
    for index in np.argsort(cost, kind='stable')[:12]:
        if not np.isfinite(cost[index]):
            break
        solution, shifts = {}, {}
        for f, (options, drop) in keys.items():
            angles = np.zeros((8, 3))
            angles[j:j + 2] = options[index]
            candidate = moved(poses[f][a], angles)[0]
            candidate[:, 2, 3] -= drop[index]
            if contacts(shapes, candidate):
                break
            world = _world(shapes, candidate, range(len(TAGS)))
            if world[1][:, 2].min() < floor - 1e-6:
                break
            # Only intersections between the declared pair of arms may be
            # handled by the next pass. The legs must clear the entire cast.
            obstacles = {b: _world(motion.geometry[b][0], pose, range(len(TAGS)))
                         for b, pose in poses[f].items() if b != a}
            if any(not (row['start'] <= f <= row['end'] and b == row['target']
                        and i == TAGS.index('forearm.' + row['side'])
                        and k == TAGS.index('upper_arm.' + row['target_side'])) for b, rest in obstacles.items()
                   for _, _, i, k, _, _ in _contacts({a: world, b: rest})):
                break
            solution[f], shifts[f] = angles, drop[index]
        else:
            return solution, shifts


def ground_pair(motion, scene, shot, objects, joints, planted):
    """Keep a single supported actor grounded before solving the declared shoulder."""
    if not getattr(motion, 'extension_context', None) or len(shot.get('reaches', ())) != 1 or shot.get('handoffs'):
        return {}
    row = shot['reaches'][0]
    a = row['actor']
    links, root = motion.links[a], objects[a]
    if (row.get('part') != 'shoulder' or links.ground.get('source') != 'explicit' or links.held or links.shoes
            or links.solids or root.name not in planted or planted[root.name] or root.parent or root.lock_location[2]
            or set(root.children_recursive) != set(joints[a].values())):
        return {}
    matrices, pairs, locked, occupied, _ = motion.extension_context
    support = _support(motion.shot_rows, pairs, a, row, motion.size)
    if not support:
        return {}
    from contact_solver import _pose, _bake
    from mathutils import Vector
    from support_handoff import _editable, _write_prop
    from support_stance import _bridge

    j, observed = support
    frames = range(shot['start'], shot['end'] + 1)
    parts = joints[a]
    if (j not in motion.refs[a] or (a, j) in locked or not _editable(root)
            or any(f not in matrices or (a, j) in occupied.get(f, ()) for f in frames)
            or any(any(ob.lock_rotation) or not _editable(ob) or ob.rotation_mode != 'QUATERNION'
                   for ob in (parts[TAGS[j]], parts[TAGS[j + 1]]))):
        return {}
    original, sub = scene.frame_current, scene.frame_subframe
    shapes, scale = motion.geometry[a]
    poses, locations = {}, {}
    try:
        for f in frames:
            scene.frame_set(f)
            poses[f] = {actor: _pose(group) for actor, group in joints.items()}
            locations[f] = root.location.copy()
        if not _unreachable([poses[f][a] for f in range(row['start'], row['end'] + 1)], shapes,
                            links.ground['z'], scale):
            return {}
        result = _solve(motion, a, j, row, poses, observed)
        if not result:
            return {}
        keys, shifts = result
        _write_prop(root, locations, {f: Vector((0., 0., -value)) for f, value in shifts.items()})
        _bake(scene, parts, keys, frames.start, frames.stop - 1)
        _bridge(motion, scene, joints, a, j, frames, frames.start)
        planted[root.name].update(range(frames.start, frames.stop - 1))
        return {root.name: list(frames)}
    finally:
        scene.frame_set(original, subframe=sub)
