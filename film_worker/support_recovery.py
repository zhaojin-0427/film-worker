"""Refit the upper body as a cropped performer comes out of a lateral inversion."""
import math

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, clear_poses, contacts
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .support_inversion import _turn
else:
    from contact_math import PAIRS, TAGS, _rotations, clear_poses, contacts
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from support_inversion import _turn


_SHOULDERS = ('left_shoulder', 'right_shoulder')
_HIPS = ('left_hip', 'right_hip')


def _middle(points, names):
    return np.mean([points[k] for k in names], axis=0)


def _inverted(points, h):
    if not all(k in points for k in (*_SHOULDERS, *_HIPS)):
        return False
    hip = _middle(points, _HIPS)
    return (_middle(points, _SHOULDERS)[1] > hip[1] + .08 * h and
            any((p := points.get(k)) and p[1] < hip[1] - .16 * h and abs(p[0] - hip[0]) > .18 * h
                for k in ('left_ankle', 'right_ankle')))


def _sample(row, cast, pairs, a, identity, size, *, tail=False):
    """Bridge a missed *pairing* only at an unambiguous, observed pelvis."""
    people = [p for p in row['people'] if p['id'] == identity]
    if (row.get('excluded') or a not in cast or len(people) != 1 or people[0].get('ambiguous')
            or people[0].get('box_source') == 'interpolated' or people[0].get('detection_confidence', 0.) < .60
            or pairs.get(a, identity) != identity or a not in pairs and identity in pairs.values()):
        return
    person = people[0]
    box = person.get('box')
    h = size[1]
    if not box or box[3] < .94 * h or not 0 < box[1] < .5 * h:
        return
    pts = {k: p for k in person['joints'] if (p := _observed(person, k, size, .48))}
    if not all(k in pts and k in cast[a] for k in ('nose', *_SHOULDERS, *_HIPS)):
        return
    hip, neck = _middle(pts, _HIPS), _middle(pts, _SHOULDERS)
    if (hip[1] - neck[1] < .14 * h or not box[1] < pts['nose'][1] < hip[1]
            or math.dist(hip, _middle(cast[a], _HIPS)) > .095 * h
            or any(b != a and all(k in points for k in _HIPS) and
                   math.dist(hip, _middle(points, _HIPS)) < .14 * h for b, points in cast.items())):
        return
    if tail:
        # A turn away can hide both wrists. Require the same reversed
        # shoulder order on screen and in the rig, plus a narrow silhouette.
        if (box[2] - box[0] < .5 * h and _observed(person, 'nose', size)
                and all(p['right_shoulder'][0] - p['left_shoulder'][0] > .06 * h for p in (pts, cast[a]))
                and not any(_observed(person, k, size, .4) for k in ('left_wrist', 'right_wrist'))):
            return box[0], box[2]
        return
    # An arm alongside the leg or a new support must stop the recovery.
    # A profile can hide the far arm, but the near elbow and wrist must stay
    # visible and between shoulder and waist throughout the turn.
    seen = set()
    for j in (4, 6):
        shoulder, elbow, wrist = CHAINS[j]
        w = pts.get(wrist)
        if w and (w[1] > hip[1] + .07 * h or math.dist(w, neck) > .38 * h):
            return
        if w and elbow in pts and _observed(person, elbow, size, .6) and w[1] > pts[shoulder][1]:
            seen.add(j)
    if seen:
        return dict(pts, top=box[1]), seen


def _entry(rows, pairs, projected, a, size, fps):
    """Require a roll, a low frontal recovery, then a confirmed inward fold."""
    h = size[1]
    last_inverted = None
    for i, row in enumerate(rows):
        f = row['frame']
        if (not i or row.get('shot') != rows[i - 1].get('shot') or row.get('excluded')
                or f != rows[i - 1]['frame'] + 1):
            last_inverted = None
        if row.get('excluded') or f not in pairs:
            continue
        if _inverted(projected.get(f, {}).get(a, {}), h):
            last_inverted = i
            continue
        identity = pairs[f].get(a)
        if (identity is None or last_inverted is None or i - last_inverted > .55 * fps
                or pairs.get(f - 1, {}).get(a) == identity or pairs.get(f + 1, {}).get(a) != identity):
            continue
        # Never resume after a lost observation. The unmatched prefix must
        # terminate at two normal pairings of this exact track, inside one cut.
        start = i
        while start > last_inverted + 1 and any(p['id'] == identity for p in rows[start - 1]['people']):
            start -= 1
        if i - start > max(2, round(.14 * fps)):
            continue
        goals, sides = {}, {4, 6}
        for n in range(start, min(len(rows), start + max(6, round(.55 * fps)))):
            r = rows[n]
            frame = r['frame']
            if (frame != f + n - i or r.get('shot') != row.get('shot')
                    or n >= i and pairs[frame].get(a) != identity):
                break
            result = _sample(r, projected.get(frame, {}), pairs[frame], a, identity, size)
            if not result:
                break
            pts, visible = result
            if sides.isdisjoint(visible):
                break
            sides &= visible
            goals[frame] = pts
        if len(goals) < 5 or f + 1 not in goals:
            continue
        first, last = min(goals), max(goals)
        low, high = goals[first], goals[last]
        if (low['top'] - high['top'] < .16 * h or min(goals[k]['nose'][1] for k in (first, first + 1)) < .39 * h or
                low['left_shoulder'][0] - low['right_shoulder'][0] < .15 * h or
                max(goals[k]['nose'][1] - projected[k][a]['nose'][1] for k in goals) < .12 * h):
            continue
        for j in sorted(sides):
            _, elbow, wrist = CHAINS[j]
            # Both a strong visible wrist during the rise and sustained
            # movement back towards the torso are needed to infer a tuck.
            sign = 1 if j == 4 else -1
            folded = {k for k, p in goals.items() if sign * (p[elbow][0] - p[wrist][0]) > .065 * h}
            if (any(k - 1 in folded for k in folded) and
                    all(_observed(next(p for p in rows[start + k]['people'] if p['id'] == identity), wrist, size)
                        for k in (0, 1))):
                return goals, j


def _tail(rows, pairs, projected, a, size, last):
    """Never extend through a cut, a missing actor or into another action."""
    if not 0 < rows[-1]['frame'] - last <= 2:
        return {}
    index = last - rows[0]['frame']
    identity = pairs[last].get(a)
    boxes = {}
    for f, row in enumerate(rows[index + 1:], last + 1):
        if (row['frame'] != f or row.get('shot') != rows[index].get('shot')
                or identity is None or pairs.get(f, {}).get(a) != identity):
            return {}
        box = _sample(row, projected.get(f, {}), pairs[f], a, identity, size, tail=True)
        if not box:
            return {}
        boxes[f] = box
    return boxes


def _overflow(shapes, pose, matrix, bounds):
    from support_handoff import _world

    left, right = bounds
    points = np.vstack(_world(shapes, pose, range(4, 8))[0])
    x = _pixels(matrix, points)[:, 0]
    return np.maximum(left - x, x - right).max()


def _body(pose, matrix, center, shape, pts):
    """Rotate at the hip. Project the actual ellipsoid against the box's top ray."""
    hip = pose[8, :3, 3]
    head = pose[9, :3, :3] @ center + pose[9, :3, 3]
    points = np.stack((head, pose[4, :3, 3], pose[6, :3, 3]))
    face = np.mean([pts[k] for k in ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear') if k in pts], axis=0)
    targets = np.stack((face, pts['left_shoulder'], pts['right_shoulder']))
    grid = np.meshgrid(np.arange(-64, 65, 4), np.arange(-10, 41, 2), np.arange(-14, 15, 2))
    yaw, bend, lean = np.radians(np.stack(grid, -1).reshape(-1, 3)).T
    turn = (_rotations(yaw[:, None] * [0, 0, 1]) @
            _rotations(bend[:, None] * pose[8, :3, 0] + lean[:, None] * pose[8, :3, 1]))
    world = hip + (points - hip) @ turn.transpose(0, 2, 1)
    screen = _pixels(matrix, world)
    plane = matrix[1] - pts['top'] * matrix[2]
    radii = np.ptp(shape.vertices, axis=0) / 2
    margin = np.linalg.norm((plane[:3] @ turn @ pose[9, :3, :3]) * radii, axis=1)
    depth = world[:, 0] @ matrix[2, :3] + matrix[2, 3]
    top = (world[:, 0] @ plane[:3] + plane[3] - margin) / np.maximum(depth, 1e-6)
    scale = math.dist(_pixels(matrix, hip), _pixels(matrix, hip + [0, 0, np.linalg.norm(points[1] - hip)]))
    error = np.sum(((screen - targets) * [[1.85, .2], [.85, .7], [.85, .7]])**2, axis=(1, 2))
    cost = error + (2 * top)**2 + scale**2 * (.018 * yaw**2 + .025 * bend**2 + .05 * lean**2)
    valid = np.isfinite(cost) & ((turn @ pose[8, :3, 2])[:, 2] > .26)
    if not valid.any():
        return
    r = turn[np.argmin(np.where(valid, cost, np.inf))]
    trial = pose.copy()
    trial[4:, :3, :3] = r @ pose[4:, :3, :3]
    trial[4:, :3, 3] = hip + (pose[4:, :3, 3] - hip) @ r.T
    return trial


def _arm(pose, matrix, pts, j, ref, geometry, prior, near):
    """Select a rigid two-link bend in the torso frame, with free swivel."""
    shapes, scale = geometry
    _, elbow, wrist = CHAINS[j]
    shoulder, middle, hand = _chain(pose, j, ref)
    upper, lower = middle - shoulder, hand - middle
    side = 1 if j == 4 else -1
    body = pose[8, :3, :3]
    grid = np.meshgrid(np.arange(8, 49, 5), np.arange(-35, 81, 5), np.arange(55, 151, 10), np.arange(-45, 76, 10))
    out, pitch, bend, twist = np.radians(np.stack(grid, -1).reshape(-1, 4)).T
    d, s = np.cos(out), np.sin(out)
    h, c = np.sin(pitch), np.cos(pitch)
    arm = np.column_stack((side * s, d * h, -d * c))
    forward = np.column_stack((np.zeros(len(c)), -c, -h))
    inward = side * np.cross(arm, forward)
    pole = np.cos(twist[:, None]) * forward + np.sin(twist[:, None]) * inward
    fore = arm * np.cos(bend[:, None]) + np.sin(bend[:, None]) * pole
    elbows = shoulder + (arm @ body.T) * np.linalg.norm(upper)
    tips = (fore @ body.T) * np.linalg.norm(lower) + elbows
    xy = _pixels(matrix, np.stack((elbows, tips), axis=1))
    length = math.dist(_pixels(matrix, shoulder), _pixels(matrix, shoulder + [0, 0, np.linalg.norm(upper)]))
    if not math.isfinite(length) or length < 1:
        return
    directions = np.column_stack((arm, fore))
    cost = .025 * ((out - .45)**2 + (pitch - .25)**2 + (bend - 1.65)**2 + (twist - .48)**2)
    for i, name in enumerate((elbow, wrist)):
        if name in pts:
            cost += np.sum((xy[:, i] - pts[name])**2, axis=1) / length**2
    if prior is not None:
        cost += .04 * np.sum((directions - prior)**2, axis=1)
    if near is not None:
        mirror = near * [-1, 1, 1, -1, 1, 1]
        cost += (.08 if wrist in pts else .35) * np.sum((directions - mirror)**2, axis=1)
    rel = (tips - shoulder) @ body / scale
    valid = ((rel[:, 0] * side < .15) & (rel[:, 0] * side > -.16) & (rel[:, 1] < .03) &
             (rel[:, 2] < .04) & np.isfinite(cost))
    indices = np.flatnonzero(valid)
    ids = indices[np.argsort(cost[indices], kind='stable')[:512]]
    if not len(ids):
        return
    trials = np.broadcast_to(pose, (len(ids), *pose.shape)).copy()
    trials[:, j, :3, :3] = _rotations(_turn(upper, elbows[ids] - shoulder)) @ pose[j, :3, :3]
    trials[:, j + 1, :3, :3] = _rotations(_turn(lower, tips[ids] - elbows[ids])) @ pose[j + 1, :3, :3]
    trials[:, j + 1, :3, 3] = elbows[ids]
    pending = {10 - j, 11 - j} if near is None else set()
    pairs = [p for p in PAIRS if (j in p or j + 1 in p) and pending.isdisjoint(p)]
    clear = np.flatnonzero(clear_poses(shapes, trials, .0002 * scale, pairs))
    if len(clear):
        k = clear[0]
        return trials[k], directions[ids[k]]


def _held_pose(a, f, poses, matrices, projected, changes):
    """Compare this performer before and after the free-wrist pass."""
    old, current = poses[f - 1][a], poses[f][a]
    # Blender may round two identical quaternion samples one float32 step apart.
    same = np.max(abs(old - current), axis=(1, 2)) <= 1e-6
    if not np.array_equal(matrices[f - 1], matrices[f]) or not same[:4].all() or not same[8:].all():
        return False
    for j in (4, 6):
        if same[j:j + 2].all():
            continue
        # A previous wrist solve can add jitter to one arm. Only discount
        # changes on that side if the original projected chain was identical.
        chain = CHAINS[j]
        fitted = changes.get(chain[-1], ())
        before, now = projected[f - 1][a], projected[f][a]
        if (f - 1 not in fitted or f not in fitted
                or not np.allclose(old[j, :3, 3], current[j, :3, 3], rtol=0, atol=1e-6)
                or not all(k in before and k in now and math.dist(before[k], now[k]) <= .001 for k in chain)):
            return False
    return True


def _solve(motion, a, poses, matrices, goals, side, boxes, repeats):
    from contact_cast import _contacts
    from support_handoff import _world

    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    keys, prior = {}, {}
    for f in (*goals, *boxes):
        pose = poses[f][a]
        if _world(shapes, pose, range(4, 10))[1][:, 2].min() < floor + .06 * scale:
            break
        if f in boxes:
            # Keep the authored back turn and carry only the measured local
            # elbow fold. Require a real improvement of the silhouette.
            before = keys[max(goals)]
            trial = pose.copy()
            trial[4:8] = pose[8] @ np.linalg.inv(before[8]) @ before[4:8]
            limit = .04 * motion.size[1]
            if not (_overflow(shapes, trial, matrices[f], boxes[f]) < limit
                    < _overflow(shapes, pose, matrices[f], boxes[f])):
                break
        elif f in repeats:
            # Keep the prior from the first image. Recheck the current cast
            # below since a different performer may have moved into the way.
            trial = pose.copy()
            trial[4:] = keys[f - 1][4:]
        else:
            pts = goals[f]
            trial = _body(pose, matrices[f], motion.centers[a], shapes[9], pts)
            if trial is None:
                return
            near = None
            for j in (side, 10 - side):
                arm = _arm(trial, matrices[f], pts, j, motion.refs[a][j], motion.geometry[a], prior.get(j), near)
                if not arm:
                    return
                trial, near = arm
                prior[j] = near
        world = {b: _world(motion.geometry[b][0], trial if b == a else p, range(len(TAGS)))
                 for b, p in poses[f].items()}
        if (world[a][1][4:, 2].min() < floor + .06 * scale or contacts(shapes, trial, .0001 * scale)
                or any(a in (b, c) for b, c, *_ in _contacts(world))):
            break
        keys[f] = trial
    if len(keys) >= len(goals):
        return keys if len(keys) == len(goals) + len(boxes) else {f: keys[f] for f in goals}


def fit_recovery(motion, scene, shot, objects, joints, poses, matrices, pairs, projected, planted, occupied):
    from contact_cast import _movable
    from support_handoff import _editable
    from support_plant import _write

    fps = scene.render.fps / scene.render.fps_base
    changed = set()
    for a, parts in joints.items():
        links, root = motion.links[a], objects[a]
        if (links.ground.get('source') != 'explicit' or links.held or links.shoes or links.solids
                or not all(j in motion.refs[a] for j in (4, 6))
                or any(row['actor'] == a for row in shot.get('handoffs', []))
                or any(a in (r['actor'], r['target']) for r in shot.get('reaches', []))):
            continue
        run = _entry(motion.shot_rows, pairs, projected, a, motion.size, fps)
        if not run:
            continue
        goals, side = run
        if (not _movable(dict(parts, root=root)) or not _editable(root)
                or not planted[root.name].isdisjoint(range(min(goals) - 1, max(goals) + 1))
                or any((a, j) in occupied.get(f, ()) for f in goals for j in (4, 6))
                or any(any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or not _editable(ob)
                       for ob in (parts[tag] for tag in TAGS[4:]))):
            continue
        boxes = _tail(motion.shot_rows, pairs, projected, a, motion.size, max(goals))
        if any(f in planted[root.name] or (a, j) in occupied.get(f, ()) for f in boxes for j in (4, 6)):
            boxes = {}
        repeats = {f for f in goals if f - 1 in goals
                   and motion.shot_rows[f - shot['start']].get('repeat_previous') is True
                   and _held_pose(a, f, poses, matrices, projected, motion.changes.get(root.name, {}))}
        keys = _solve(motion, a, poses, matrices, goals, side, boxes, repeats)
        if keys:
            _write(scene, root, parts, keys, {}, shot['start'], shot['end'])
            for f, pose in keys.items():
                poses[f][a] = pose
            motion.changes[root.name]['recovery'] = sorted(keys)
            changed.add(root.name)
    return changed
