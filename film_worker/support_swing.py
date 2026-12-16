"""Match an airborne leg's descent during an already confirmed cartwheel plant."""
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import TAGS, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .motion_pairing import pair_tracks
    from .motion_tension import _person
    from .support_hold import empty_holds
    from .support_inversion import _turn
    from .support_pair_touch import _write, rollback
else:
    from contact_math import TAGS, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from motion_pairing import pair_tracks
    from motion_tension import _person
    from support_hold import empty_holds
    from support_inversion import _turn
    from support_pair_touch import _write, rollback


def _targets(rows, pairs, projected, actor, j, size, fps):
    """Only bridge weak ankles between strong raised and outstretched legs."""
    h = size[1]
    groups = []
    for row in rows:
        if not groups or not row.get('repeat_previous'):
            groups.append([])
        groups[-1].append(row)
    vectors, strong = {}, set()
    for i, group in enumerate(groups):
        observations = []
        for row in group:
            f = row['frame']
            identity = pairs.get(f, {}).get(actor)
            person = _person(row, identity) if identity is not None else None
            if not person or _reversed(person, projected[f][actor], size, j):
                continue
            hip, knee, ankle = (_observed(person, name, size, c) for name, c in zip(CHAINS[j], (.5, .55, .42)))
            if not hip or not ankle:
                continue
            line = np.subtract(ankle, hip)
            length = np.linalg.norm(line)
            if length < .18 * h:
                continue
            observations.append(line)
            if (knee and _observed(person, CHAINS[j][2], size, .55)
                    and np.linalg.norm(np.subtract(knee, hip) - .5 * line) < .20 * length):
                strong.add(i)
        if observations and np.ptp(observations, axis=0).max() < .04 * h:
            vectors[i] = np.median(observations, axis=0)
    high = [i for i in vectors if i in strong and vectors[i][1] < -.25 * h]
    low = [i for i in vectors if i in strong and abs(vectors[i][0]) > .22 * h and vectors[i][1] > -.09 * h]
    if not high or not low or high[-1] >= low[-1]:
        return {}
    start, end = high[-1], low[-1]
    frames = [row for group in groups[start:end + 1] for row in group]
    track = pairs[frames[0]['frame']].get(actor)
    if track is None or len(frames) > .65 * fps:
        return {}
    for n, row in enumerate(frames):
        f = row['frame']
        person = _person(row, track)
        if (not person or row.get('excluded') or row.get('shot') != frames[0].get('shot')
                or f != frames[0]['frame'] + n or pairs.get(f, {}).get(actor) != track
                or person.get('foot_state', {}).get(CHAINS[j][2]) == 'support_candidate'
                or _reversed(person, projected[f][actor], size, j)):
            return {}
    # Work in polar coordinates. A chord would artificially shorten the leg
    # at the apex of a fast sweep. Repeated images contribute a single pose.
    seen = [i for i in vectors if start <= i <= end]
    x, y = np.stack([vectors[i] for i in seen]).T
    angles = np.unwrap(np.arctan2(y, x))
    if max(np.diff(seen)) > 2 or max(abs(np.diff(angles))) > np.radians(65):
        return {}
    centers = [np.mean([r['frame'] for r in group]) for group in groups]
    times = [centers[i] for i in seen]
    goals = {}
    for i in range(start + 1, end + 1):
        theta = np.interp(centers[i], times, angles)
        length = np.interp(centers[i], times, np.hypot(x, y))
        for row in groups[i]:
            goals[row['frame']] = length * np.array([np.cos(theta), np.sin(theta)])
    return goals


def _aim(pose, j, ref, matrix, delta, shapes, size):
    """Intersect the observation ray with the rigid hip-ankle sphere, retaining depth side."""
    hip, _, ankle = _chain(pose, j, ref)
    line = ankle - hip
    origin, tip = _pixels(matrix, [hip, ankle])
    goal = origin + delta
    if np.linalg.norm(goal - tip) < .014 * size[1]:
        return
    try:
        inverse = np.linalg.inv(matrix[:, :3])
    except np.linalg.LinAlgError:
        return
    eye = -inverse @ matrix[:, 3] - hip
    if not np.isfinite(eye).all() or not np.isfinite(goal).all():
        return
    angles = np.zeros((8, 3))
    pad = .005 * min(size)
    pixel = np.clip(goal, pad, np.asarray(size) - pad)
    for _ in range(4):
        ray = inverse @ [*pixel, 1.]
        ray /= np.linalg.norm(ray)
        closest = eye - ray * (ray @ eye)
        radius = np.sqrt(max(0., line @ line - closest @ closest))
        offset = closest + np.copysign(radius, line @ ray) * ray
        turn = _turn(line, offset[None])[0]
        angles[j] = turn / max(1., np.linalg.norm(turn) / np.radians(32))
        trial = moved(pose, angles)[0]
        # Keep the shin inside the side edges. A cropped sole at the bottom
        # is compatible with a visible ankle as the actor sits down.
        shin = trial[j + 1]
        vertices = _pixels(matrix, shapes[j + 1].vertices @ shin[:3, :3].T + shin[:3, 3])
        if not np.isfinite(vertices).all():
            return
        shift = max(0., pad - vertices[:, 0].min()) - max(0., vertices[:, 0].max() + pad - size[0])
        if shift:
            pixel[0] += 1.08 * shift + np.sign(shift)
            continue
        end = _pixels(matrix, _chain(trial, j, ref)[2])
        if np.linalg.norm(end - goal) < np.linalg.norm(tip - goal):
            return trial
        break


def _commit(motion, scene, shot, joints, actor, j, keys, knees):
    """Reject the complete edit if interpolation sweeps through any obstacle."""
    from contact_solver import _pose
    from support_handoff import _clear

    parts = joints[actor]
    support = {actor: (SimpleNamespace(floor=[motion.links[actor].ground['z']]), [])}
    first = max(shot['start'], min(keys) - 1)
    last = min(shot['end'], max(keys) + 1)
    saved = {}
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        if not _write(scene, shot, parts, keys, [(j, None)], saved):
            return False
        if knees and not _write(scene, shot, parts, knees, [(j + 1, j)], saved):
            return False
        for tick in range(first * 16, last * 16 + 1):
            scene.frame_set(tick // 16, subframe=tick % 16 / 16)
            cast = {a: _pose(p) for a, p in joints.items()}
            if not _clear((actor, j), cast, motion.geometry, support, 0):
                return False
        saved.clear()
        return True
    finally:
        rollback(saved)
        scene.frame_set(current, subframe=sub)


def _bend(pose, j):
    return pose[j, :3, :3].T @ pose[j + 1, :3, :3]


def _editable_leg(parts, j):
    from contact_solver import _curves
    from support_handoff import _editable

    thigh, shin = parts[TAGS[j]], parts[TAGS[j + 1]]
    if set(thigh.children_recursive) != {shin}:
        return False
    for ob in (thigh, shin):
        curves = list(_curves(ob))
        if (any(ob.lock_rotation) or not _editable(ob) or ob.rotation_mode != 'QUATERNION'
                or len(curves) != 4 or any(p.interpolation != 'LINEAR' or p.co.x % 1
                                         for c in curves for p in c.keyframe_points)):
            return False
    return True


def fit_swing(motion, scene, shot, objects, joints, camera, planted):
    from compile_shots import object_keys
    from support_handoff import _world

    changed = set()
    fps = scene.render.fps / scene.render.fps_base
    for a, parts in joints.items():
        actor = objects[a].name
        reports = motion.changes.get(actor, {})
        marks = [reports[key] for key in ('cartwheel_L', 'cartwheel_R') if reports.get(key)]
        links = motion.links[a]
        if (len(marks) != 1 or links.ground.get('source') != 'explicit' or links.shoes or links.solids or links.held):
            continue
        window = set(marks[0])
        rows = [r for r in motion.shot_rows if r['frame'] in window]
        entries = list(object_keys(shot['tracks'][a], shot['start'], shot['end']))
        holds = empty_holds(rows, entries)
        poses, matrices, projected = motion._sample(scene, rows, joints, camera)
        pairs = pair_tracks(rows, projected, *motion.size)
        original = motion.cartwheels[a][-1]
        if any(pairs.get(f, {}).get(a) != original for f in window):
            continue
        shapes, scale = motion.geometry[a]
        ground = links.ground['z']
        for j in (0, 2):
            if j not in motion.refs[a] or not _editable_leg(parts, j):
                continue
            goals = _targets(rows, pairs, projected, a, j, motion.size, fps)
            if not goals or not planted[actor].isdisjoint(range(min(goals) - 1, max(goals) + 1)):
                continue
            # Use the same contact threshold as support_steps.plant. The
            # pelvis itself can be on the floor without anchoring this foot.
            if any(_world(shapes, poses[f][a], (j + 1,))[1][0, 2] <= ground + .008 * scale for f in goals):
                continue
            keys, knees = {}, {}
            for f, goal in goals.items():
                pose = poses[f][a]
                if holds.get(f) in keys:
                    first = keys[holds[f]]
                    if np.linalg.norm(first[j, :3, 3] - pose[j, :3, 3]) > 1e-5 * scale:
                        keys.clear()
                        break
                    keys[f] = first
                    # Keep the exact local shin curves unless a separate free-leg
                    # fit introduced knee noise inside this authored pause.
                    if np.max(abs(_bend(first, j) - _bend(pose, j))) > 1e-5:
                        knees[f] = first
                else:
                    trial = _aim(pose, j, motion.refs[a][j], matrices[f], goal, shapes, motion.size)
                    if trial is not None:
                        keys[f] = trial
            if keys and _commit(motion, scene, shot, joints, a, j, keys, knees):
                motion.changes[actor]['swing_' + TAGS[j][-1]] = sorted(keys)
                changed.add(actor)
                break
    return changed
