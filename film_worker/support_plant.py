"""Follow a fast weight transfer from a wide stance onto one hand at a cut."""
import math

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, clear_poses, contacts, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .support_inversion import _anchor, _plant, _turn
else:
    from contact_math import PAIRS, TAGS, _rotations, clear_poses, contacts, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from support_inversion import _anchor, _plant, _turn


def _entry(rows, pairs, projected, actor, j, size, fps):
    """Require an observed descent, shoulder crossing the hip, then a steady wrist.

    The ankle must stay on the far side of the hip. A wrist beside the knees
    or two wrists at foot level cannot establish a single supporting side.
    """
    if not rows:
        return
    end = rows[-1]['frame']
    track = pairs.get(end, {}).get(actor)
    if track is None:
        return
    shoulder, elbow, wrist = CHAINS[j]
    hip, _, ankle = CHAINS[j - 4]
    other, _, second = CHAINS[10 - j]
    h = size[1]
    lead = max(3, round(.14 * fps))
    landing, goals = None, {}
    for offset, row in enumerate(reversed(rows)):
        f = row['frame']
        if (row.get('excluded') or row.get('shot') != rows[-1].get('shot') or f != end - offset
                or pairs.get(f, {}).get(actor) != track):
            return
        people = [p for p in row['people'] if p['id'] == track]
        if (len(people) != 1 or people[0].get('ambiguous') or people[0].get('box_source') == 'interpolated'
                or people[0].get('detection_confidence', 1.) < .5):
            return
        person = people[0]
        if any(_reversed(person, projected[f][actor], size, k) for k in (0, 4)):
            return
        pts = [_observed(person, k, size) for k in ('nose', shoulder, other, wrist, hip, ankle)]
        if not all(pts):
            return
        nose, s, o, w, pelvis, foot = pts
        e = _observed(person, elbow, size)
        goals[f] = nose, s, o, e, w
        if landing is None:
            if (math.dist(w, goals[end][-1]) < .025 * h and abs(w[1] - foot[1]) < .055 * h
                    and s[1] > pelvis[1] + .04 * h):
                free = _observed(person, second, size, .5)
                if (not e or not s[1] + .07 * h < e[1] < w[1] - .06 * h or nose[1] < pelvis[1]
                        or s[1] < o[1] + .04 * h or abs(w[0] - foot[0]) < .35 * h
                        or (w[0] - pelvis[0]) * (foot[0] - pelvis[0]) >= 0
                        or free and free[1] >= w[1] - .08 * h or offset > round(.4 * fps)):
                    return
                continue
            if offset < 2 or not e or w[1] >= goals[end][-1][1] - .025 * h:
                return
            landing = f + 1
        if w[1] > goals[f + 1][-1][1] + .025 * h:
            return
        if f == landing - lead:
            opposite = _observed(person, CHAINS[6 - j][2], size)
            if (opposite and abs(foot[0] - opposite[0]) > .25 * h and pelvis[1] > s[1] + .07 * h
                    and goals[landing][-1][1] - w[1] > .18 * h):
                return landing, goals
            return


def _bend(pose, j, angles, drop):
    """Roll the weight onto the low shoulder around the hip-to-neck axis.

    Preserve the head and supporting arm directions in world space for IK.
    The trailing arm follows part of the turn to keep room beside the leg.
    """
    hip = pose[8, :3, 3]
    spine = pose[9, :3, 3] - hip
    pitch = np.cross([0., 0., 1.], spine)
    pitch /= max(np.linalg.norm(pitch), 1e-8)
    spine /= max(np.linalg.norm(spine), 1e-8)
    bend, twist, yaw = angles.T
    turn = (_rotations(yaw[:, None] * [0., 0., 1.]) @ _rotations(bend[:, None] * pitch)
            @ _rotations(twist[:, None] * spine))
    out = np.broadcast_to(pose, (len(angles), *pose.shape)).copy()
    out[:, 8, :3, :3] = turn @ pose[8, :3, :3]
    for k in (4, 6, 9):
        out[:, k, :3, 3] = hip + turn @ (pose[k, :3, 3] - hip)
    for k in (4, 6):
        arm = np.eye(3) if k == j else _rotations(.35 * twist[:, None] * spine)
        out[:, k, :3, :3] = arm @ pose[k, :3, :3]
        out[:, k + 1, :3, :3] = arm @ pose[k + 1, :3, :3]
        out[:, k + 1, :3, 3] = out[:, k, :3, 3] + arm @ (pose[k + 1, :3, 3] - pose[k, :3, 3])
    out[:, :, 2, 3] -= drop
    return out


def _hold(motion, a, j, landing, goals, poses, matrices, drops, tip):
    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    vertices = shapes[j + 1].vertices
    ref = motion.refs[a][j]
    pose = poses[landing][a]
    reach = np.linalg.norm(np.diff(_chain(pose, j, tip), axis=0), axis=1).sum()
    anchor = _anchor(matrices[landing], goals[landing][-1], floor + np.linalg.norm(tip - ref))
    if anchor is None:
        return
    # Cull unreachable shoulders and body collisions before solving elbows.
    grid = np.meshgrid(np.arange(0, 25, 2), np.arange(0, 69, 4), np.arange(-16, 17, 4))
    turns = np.radians(np.stack(grid, -1).reshape(-1, 3))
    if j == 4:
        turns[:, 1] *= -1
    tried = _bend(pose, j, turns, drops[landing])
    shoulder = tried[:, j, :3, 3]
    height = shoulder[:, 2] - floor
    valid = (height > .65 * reach) & (height < reach + .01 * scale)
    pairs = [pair for pair in PAIRS if j not in pair and j + 1 not in pair]
    valid[valid] = clear_poses(shapes, tried[valid], .0002 * scale, pairs)
    if not valid.any():
        return
    # Bound the memory of the full mesh IK, even on a low crouch where most
    # turns are reachable. Rank the shoulder span in the original camera.
    goal = np.array(goals[landing][1:3])
    projected = _pixels(matrices[landing], tried[:, :, :3, 3][:, [j, 10 - j]])
    loss = np.sum((projected - goal)**2, axis=(1, 2))
    indices = np.flatnonzero(valid & np.isfinite(loss))
    if not len(indices):
        return
    indices = indices[np.argsort(loss[indices], kind='stable')[:128]]
    # Explore a fan directed at the back-projected wrist, near full extension.
    i, slack, azimuth, swivel = np.stack(np.meshgrid(indices, [.003, .012],
        [-45, -25, -5, 15, 35, 55], [-30, 0, 30]), -1).reshape(-1, 4).T
    i = i.astype(int)
    turns = turns[i]
    direction = anchor - shoulder[i, :2]
    azimuth = np.arctan2(direction[:, 1], direction[:, 0]) + np.radians(azimuth)
    radius = np.sqrt(np.maximum(0., (reach - slack * scale)**2 - (height[i] - .028 * scale)**2))
    xy = shoulder[i, :2] + radius[:, None] * np.column_stack((np.cos(azimuth), np.sin(azimuth)))
    cost = .001 * motion.size[1]**2 * np.sum(turns**2, axis=1)
    contact, previous, trials = None, None, {}
    for f in range(landing, max(goals) + 1):
        pose = poses[f][a]
        body = _bend(pose, j, turns, drops[f])
        # All shoulders have the same original arm orientation. Solve in its
        # untranslated frame, then place each rigid chain at its new pivot.
        shift = body[:, j, :3, 3] - pose[j, :3, 3]
        fixed = (contact[0], contact[1] - shift) if contact else None
        _, arms, ok = _plant(pose, j, tip, vertices, xy - shift[:, :2], np.radians(swivel),
                             floor - shift[:, 2], scale, fixed)
        body[:, j:j + 2] = arms[:, j:j + 2]
        body[:, j:j + 2, :3, 3] += shift[:, None, :]
        fore = body[:, j + 1]
        elbow = fore[:, :3, 3]
        wrist = elbow + fore[:, :3, :3] @ ref
        end = elbow + fore[:, :3, :3] @ tip
        # Verify the same corner of the distal cap stays lowest throughout.
        levels = fore[:, 2, :3] @ vertices.T
        local = vertices[levels.argmin(1)] - tip
        ok &= (local @ tip > -.5 * (tip @ tip)) & (levels.min(1) + elbow[:, 2] - floor < .001 * scale)
        if contact is None:
            contact = local, end + (fore[:, :3, :3] @ local[..., None])[..., 0]
        else:
            ok &= (local == contact[0]).all(axis=1) & (np.linalg.norm(elbow - previous, axis=1) < .045 * scale)
        previous = elbow
        head = body[:, 9, :3, 3] + body[:, 9, :3, :3] @ motion.centers[a]
        points = np.stack((head, body[:, j, :3, 3], body[:, 10 - j, :3, 3], elbow, wrist), axis=1)
        error = np.linalg.norm(_pixels(matrices[f], points) - goals[f], axis=2)
        old = np.linalg.norm(_pixels(matrices[f], _chain(pose, j, ref)[1:]) - goals[f][3:], axis=1)
        ok &= (error[:, -2:] < old).all(axis=1) & (error.max(axis=1) < .13 * motion.size[1])
        cost += np.sum(error**2 * [.4, .3, .25, 1., 2.], axis=1)
        ok &= np.isfinite(cost)
        ok[ok] = clear_poses(shapes, body[ok], .0002 * scale, PAIRS)
        if not ok.any():
            return
        trials[f] = body
        trials = {n: values[ok] for n, values in trials.items()}
        turns, cost, xy, swivel, previous = turns[ok], cost[ok], end[ok, :2], swivel[ok], previous[ok]
        contact = tuple(item[ok] for item in contact)
    for k in np.argsort(cost, kind='stable')[:48]:
        yield turns[k], {f: values[k] for f, values in trials.items()}


def _solve(motion, a, j, landing, goals, poses, matrices, tip, fps):
    from contact_cast import _contacts
    from support_handoff import _world

    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    first, last = min(goals), max(goals)
    drops, low, pitch = {}, {}, {}
    for f in range(first, last + 1):
        pose = poses[f][a]
        low[f] = _world(shapes, pose, range(len(TAGS)))[1][:, 2] - floor
        bottom = min(low[f][:4])
        spine = pose[9, :3, 3] - pose[8, :3, 3]
        pitch[f] = math.atan2(spine[2], np.linalg.norm(spine[:2]))
        if (not -.0001 * scale <= bottom < .16 * scale or low[f][4:].min() < .03 * scale
                or f >= landing and (pose[j, 2, 3] >= pose[j - 4, 2, 3] or low[f][j + 1] > .4 * scale)):
            return
        drops[f] = max(0., bottom) * min(1., (f - first) / (landing - first - 1))
        if abs(drops[f] - drops.get(f - 1, 0.)) > 1.5 * scale / fps:
            return
    # The planted foot remains behind while the other leg starts to lift.
    if (low[landing][j - 3] > .12 * scale or low[landing][7 - j] < low[landing][j - 3] + .06 * scale
            or low[landing][7 - j] < low[first][7 - j] + .04 * scale
            or poses[first][a][j, 2, 3] < poses[first][a][j - 4, 2, 3] + .12 * scale):
        return
    # The first reliable sample guards the incoming swing. Begin easing on
    # the next frame so the correction cannot amplify the preceding step.
    initial = _chain(poses[first][a], j, tip)[2]
    descent = goals[landing][-1][1] - goals[first][-1][1]
    for turn, keys in _hold(motion, a, j, landing, goals, poses, matrices, drops, tip):
        if np.linalg.norm(turn) > math.radians(650) * (landing - first - .5) / fps:
            continue
        target = _chain(keys[landing], j, tip)[2]
        prev = initial
        for f in range(first + 1, last + 1):
            if f < landing:
                t = (f - first) / (landing - first - .5)
                # Ease the largest pitch change into the adjoining samples.
                angles = turn * t
                curve = 2 * pitch[f] - pitch.get(f - 1, pitch[f]) - pitch[f + 1]
                angles[0] += np.clip(.14 * curve, -angles[0], math.radians(5))
                trial = _bend(poses[f][a], j, angles[None], drops[f])[0]
                # Align the horizontal swing to the eventual contact. Following
                # the noisy 2D wrist depth independently can reverse the arm.
                shoulder, _, hand = _chain(trial, j, tip)
                progress = np.clip((goals[f][-1][1] - goals[first][-1][1]) / descent, 0., 1.)
                aim = hand.copy()
                aim[:2] = initial[:2] + (.5 * t + .5 * progress) * (target[:2] - initial[:2])
                original = _chain(poses[f][a], j, tip)[2]
                aim[:2] += .35 * (1 - progress) * (original[:2] - aim[:2])
                delta = np.zeros((8, 3))
                delta[j] = _turn(hand - shoulder, (aim - shoulder)[None])[0]
                if np.linalg.norm(delta[j]) > math.radians(32):
                    break
                trial = moved(trial, delta)[0]
                keys[f] = trial
            trial = keys[f]
            hand = _chain(trial, j, tip)[-1]
            if hand[2] > prev[2] + .02 * scale or math.dist(hand, prev) > 12 * scale / fps:
                break
            prev = hand
            world = _world(shapes, trial, range(len(TAGS)))
            if (world[1][:, 2].min() < floor - 1e-5 or contacts(shapes, trial, .0002 * scale)
                    or f < landing and world[1][j + 1, 2] < floor + .005 * scale
                    or any(next(_contacts({a: world, b: _world(motion.geometry[b][0], p, range(len(TAGS)))}), None)
                           for b, p in poses[f].items() if b != a)):
                break
        else:
            return keys, drops


def _write(scene, root, parts, keys, drops, start, end):
    from contact_solver import _curves
    from mathutils import Matrix, Vector
    from support_handoff import _write_prop

    # Convert world rotations to the existing local hierarchy. Retain the
    # raw guard samples even if the source quaternions were interpolated.
    parents = {8: None, 9: 8, 4: 8, 5: 4, 6: 8, 7: 6}
    values, locations = {}, {}
    for f in range(start, end + 1):
        scene.frame_set(f)
        locations[f] = root.location.copy()
        values[f] = {k: parts[TAGS[k]].rotation_quaternion.copy() for k in parents}
        if f in keys:
            world = {k: Matrix(keys[f][k, :3, :3]).to_quaternion() for k in parents}
            world[None] = root.matrix_world.to_quaternion()
            for k, parent in parents.items():
                q = world[parent].inverted() @ world[k]
                q.make_compatible(values.get(f - 1, values[f])[k])
                values[f][k] = q
    for k in parents:
        ob = parts[TAGS[k]]
        frames = range(max(start, min(keys) - 1), end + 1)
        if any(key.interpolation != 'LINEAR' for curve in _curves(ob) for key in curve.keyframe_points):
            frames = range(start, end + 1)
        for f in frames:
            ob.rotation_quaternion = values[f][k]
            ob.keyframe_insert(data_path='rotation_quaternion', frame=f)
        for curve in _curves(ob):
            for point in curve.keyframe_points:
                if point.co.x in frames:
                    point.interpolation = 'LINEAR'
    _write_prop(root, locations, {f: Vector((0., 0., -drop)) for f, drop in drops.items()})


def fit_plant(motion, scene, shot, objects, joints, poses, matrices, pairs, projected, planted, occupied):
    from contact_cast import _movable
    from contact_support import _tip
    from support_handoff import _editable

    fps = scene.render.fps / scene.render.fps_base
    motion.plant_support = {}
    changed = set()
    for a, parts in joints.items():
        links, root = motion.links[a], objects[a]
        if (links.ground.get('source') != 'explicit' or links.held or links.shoes or links.solids
                or any(row['actor'] == a for row in shot.get('handoffs', []))
                or not _movable(dict(parts, root=root)) or any(root.lock_location) or not _editable(root)
                or any(any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or not _editable(ob)
                       for ob in (parts[tag] for tag in TAGS[4:]))):
            continue
        for j in (4, 6):
            run = _entry(motion.shot_rows, pairs, projected, a, j, motion.size, fps)
            if not run or j not in motion.refs[a]:
                continue
            landing, goals = run
            if (not planted[root.name].isdisjoint(range(min(goals) - 1, max(goals) + 1))
                    or any((a, k) in occupied.get(f, ()) for f in goals for k in (4, 6))):
                continue
            solved = _solve(motion, a, j, landing, goals, poses, matrices, _tip(parts[TAGS[j + 1]]), fps)
            if not solved:
                continue
            keys, drops = solved
            _write(scene, root, parts, keys, drops, shot['start'], shot['end'])
            for f, pose in keys.items():
                poses[f][a] = pose
                occupied.setdefault(f, set()).update(((a, 4), (a, 6)))
            planted[root.name].update(range(landing, max(goals)))
            motion.plant_support[a] = j - 4, min(goals), landing, pairs[landing][a]
            motion.changes[root.name]['plant_' + TAGS[j][-1]] = sorted(keys)
            changed.add(root.name)
            break
    return changed
