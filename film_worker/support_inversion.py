"""Recover a lost hand plant during a grounded, inverted hold."""
import math
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .support_steps import _runs
else:
    from contact_math import TAGS, _rotations, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from support_steps import _runs


def _inverted(pose, shapes, scale, floor):
    """Heights relative to the declared floor, with hips raised and feet clear."""
    if pose is None or pose[:4:2, 2, 3].mean() < pose[4:8:2, 2, 3].mean() + .20 * scale:
        return
    low = np.array([(s.vertices @ p[2, :3]).min() + p[2, 3] - floor for s, p in zip(shapes, pose)]) / scale
    if low[:4].min() > .16 and low.min() >= -.0001:
        return low


def _gap(pose, shapes, scale, floor):
    # Recover support only with the head already grounded and NEITHER arm
    # on the floor. A handstand with the head raised is not a missing grip.
    low = _inverted(pose, shapes, scale, floor)
    return low is not None and low[9] < .04 and .015 < low[4:8].min() < .21


def reserve_plants(motion, poses, occupied):
    """Keep free-arm fitting from lifting either existing hand during inversion."""
    for a, links in motion.links.items():
        if links.ground.get('source') != 'explicit':
            continue
        shapes, scale = motion.geometry[a]
        floor = links.ground['z']
        for f, cast in poses.items():
            pose = cast.get(a)
            low = _inverted(pose, shapes, scale, floor)
            if low is None:
                continue
            for j in (4, 6):
                # An elbow scraping the floor is not a planted wrist.
                vertices = shapes[j + 1].vertices
                center = vertices.mean(0)
                distal = vertices[(vertices - center) @ center > 0]
                fore = pose[j + 1]
                if len(distal) and (distal @ fore[2, :3]).min() + fore[2, 3] - floor <= .015 * scale:
                    occupied.setdefault(f, set()).add((a, j))


def _evidence(rows, pairs, projected, actor, size, fps):
    """Only a single continuous track may identify the supporting side."""
    ids = {pairs[r['frame']][actor] for r in rows if actor in pairs[r['frame']]}
    if len(ids) != 1:
        return
    track = ids.pop()
    arms = {4: {}, 6: {}}
    missing = 0
    height = size[1]
    for i, row in enumerate(rows):
        f = row['frame']
        if (row.get('excluded') or row.get('shot') != rows[0].get('shot') or f != rows[0]['frame'] + i):
            return
        people = [p for p in row['people'] if p['id'] == track]
        if len(people) > 1 or people and people[0].get('ambiguous'):
            return
        if actor not in pairs[f]:
            # A short tracking gap contributes no observations. Never borrow
            # a nearby person's wrist or continue through reassignment.
            missing += 1
            if track in pairs[f].values() or missing > max(1, round(.12 * fps)):
                return
            continue
        if (not people or people[0].get('box_source') == 'interpolated'
                or people[0].get('detection_confidence', 1.) < .5):
            return
        person = people[0]
        missing = 0
        if _reversed(person, projected[f][actor], size, 4):
            return
        for j, arm in arms.items():
            shoulder, elbow, wrist = CHAINS[j]
            s, e, w, h = (_observed(person, k, size, .45) for k in (shoulder, elbow, wrist, CHAINS[j - 4][0]))
            if e:
                arm[f] = e, None, False
            if not (s and e and w and h and h[1] < s[1] - .09 * height):
                continue
            if w[1] <= max(e[1] + .055 * height, s[1] + .03 * height):
                if _observed(person, wrist, size):
                    return
                continue
            strong = all(_observed(person, k, size, .55) for k in (shoulder, elbow, wrist))
            arm[f] = e, w, strong
    if missing > 1:
        return
    sides = [j for j, arm in arms.items() if any(w for _, w, _ in arm.values())]
    if len(sides) != 1:
        return
    j = sides[0]
    arm = arms[j]
    strong = {f for f, (_, _, ok) in arm.items() if ok}
    wrists = [f for f, (_, w, _) in arm.items() if w]
    # Weak wrists can extend a corroborated plant, never initiate one.
    if (not any(f - 1 in strong for f in strong) or len(wrists) < max(3, round(.13 * fps))
            or wrists[0] - rows[0]['frame'] > round(.22 * fps)
            or rows[-1]['frame'] - wrists[-1] > round(.30 * fps)
            or rows[-1]['frame'] - max(arm) > 1
            or max(np.diff(wrists)) > max(2, round(.15 * fps))):
        return
    return j, arm


def _anchor(matrix, pixel, height):
    # Intersect the wrist ray with a plane one hand-length above the floor.
    # This seeds the search only. The distal mesh determines true contact.
    plane = matrix[:2] - np.outer(pixel, matrix[2])
    try:
        xy = np.linalg.solve(plane[:, :2], -plane[:, 2] * height - plane[:, 3])
    except np.linalg.LinAlgError:
        return
    if np.isfinite(xy).all() and matrix[2] @ [*xy, height, 1.] > 1e-6:
        return xy


def _turn(a, b):
    cross = np.cross(a, b)
    length = np.linalg.norm(cross, axis=1)
    angle = np.arctan2(length, b @ a)
    return cross * (angle / np.maximum(length, 1e-10))[:, None]


def _plant(pose, j, tip, vertices, xy, swivel, floor, scale, contact, *, recover_bend=False):
    """Intersect the two rigid bone spheres and settle the actual distal cap."""
    shoulder, elbow, hand = _chain(pose, j, tip)
    upper, lower = elbow - shoulder, hand - elbow
    target = np.column_stack((xy, np.full(len(xy), floor + .025 * scale)))
    angles = np.zeros((len(xy), 8, 3))
    for _ in range(7):
        line = target - shoulder
        distance = np.maximum(np.linalg.norm(line, axis=1)[:, None], 1e-8)
        axis = line / distance
        along = (upper @ upper - lower @ lower + distance**2) / (2 * distance)
        radius = np.sqrt(np.maximum(0., upper @ upper - along**2))
        pole = upper - axis * (axis @ upper)[:, None]
        pole /= np.maximum(np.linalg.norm(pole, axis=1)[:, None], 1e-8)
        arm = axis * along + radius * (_rotations(axis * swivel[:, None]) @ pole[..., None])[..., 0]
        angles[:, j] = _turn(upper, arm)
        angles[:, j + 1] = _turn(lower, (_rotations(-angles[:, j]) @ (line - arm)[..., None])[..., 0])
        trial = moved(pose, angles)
        fore = trial[:, j + 1]
        gap = (fore[:, 2, :3] @ vertices.T).min(1) + fore[:, 2, 3] - floor
        if contact is not None:
            local, fixed = contact
            offset = (fore[:, :3, :3] @ local[..., None])[..., 0]
            target[:, :2] = fixed[:, :2] - offset[:, :2]
        target[:, 2] += .0005 * scale - gap
    end = fore[:, :3, 3] + fore[:, :3, :3] @ tip
    valid = ((np.linalg.norm(end - target, axis=1) < .0005 * scale)
             & (end[:, 2] < fore[:, 2, 3] - .17 * scale) & (gap > .0001 * scale))
    if not recover_bend:
        valid &= ((np.linalg.norm(angles, axis=2).max(1) < math.radians(60))
                  & (np.cross(arm, line) @ np.cross(upper, lower) > 0))
    if contact is not None:
        valid &= np.linalg.norm(end + offset - fixed, axis=1) < .0001 * scale
    return angles, trial, valid


def _solve(motion, actor, j, frames, arm, poses, matrices, tip, fps):
    from support_handoff import _clear

    shapes, scale = motion.geometry[actor]
    floor = motion.links[actor].ground['z']
    ref = motion.refs[actor][j]
    anchors = {f: _anchor(matrices[f], w, floor + np.linalg.norm(tip - ref))
               for f, (_, w, _) in arm.items() if w}
    if any(xy is None for xy in anchors.values()):
        return
    xy = np.stack(list(anchors.values()))
    center = np.median(xy, axis=0)
    if np.linalg.norm(xy - center, axis=1).max() > .15 * scale:
        return
    # Compare the same small grid of landings and swivels for the whole
    # hold. A moving camera must not drag the hand along with the image.
    offsets = [-.06, -.03, 0., .03, .06]
    grid = np.meshgrid(offsets, offsets, np.arange(-40, 41, 5))
    x, y, twist = np.stack(grid, -1).reshape(-1, 3).T
    goals = center + scale * np.column_stack((x, y))
    first, landing = frames[0], min(anchors)
    start = poses.get(first - 1, {}).get(actor)
    if start is None:
        landing = first
    else:
        start = _chain(start, j, tip)
    previous = start[1:] if start is not None else None
    stop = poses.get(frames[-1] + 1, {}).get(actor)
    step = 2.4 * scale / fps
    cost = np.zeros(len(goals))
    before = 0.
    keys, contact = {}, None
    vertices = shapes[j + 1].vertices
    for f in frames:
        pose = poses[f][actor]
        weight = .5 - .5 * math.cos(math.pi * min(1., (f - first + 1) / (landing - first + 1)))
        targets = goals if start is None else start[2, :2] + (goals - start[2, :2]) * weight
        angles, trial, valid = _plant(pose, j, tip, vertices, targets, weight * np.radians(twist), floor, scale, contact)
        fore = trial[:, j + 1]
        elbows = fore[:, :3, 3]
        side = pose[j, :3, 3] - pose[10 - j, :3, 3]
        valid &= (elbows - pose[j, :3, 3]) @ side > 0
        wrists = elbows + fore[:, :3, :3] @ ref
        end = elbows + fore[:, :3, :3] @ tip
        if f == landing:
            # Pin the very same corner of the distal cap, not just its centre.
            local = vertices[(fore[:, 2, :3] @ vertices.T).argmin(1)] - tip
            contact = local, end + (fore[:, :3, :3] @ local[..., None])[..., 0]
        if previous is not None:
            valid &= np.linalg.norm(end - previous[1], axis=1) < step
            valid &= np.linalg.norm(elbows - previous[0], axis=1) < step
        if f == frames[-1] and stop is not None:
            _, elbow, hand = _chain(stop, j, tip)
            valid &= np.linalg.norm(end - hand, axis=1) < step
            valid &= np.linalg.norm(elbows - elbow, axis=1) < step
        previous = elbows, end
        if f in arm:
            original = _pixels(matrices[f], _chain(pose, j, ref)[1:])
            for goal, points, old in zip(arm[f][:2], (elbows, wrists), original):
                if goal:
                    before += np.sum((old - goal)**2)
                    error = np.sum((_pixels(matrices[f], points) - goal)**2, axis=1)
                    valid &= error < (.08 * motion.size[1])**2
                    cost += error
        cost += (.006 * motion.size[1])**2 * np.sum(angles**2, axis=(1, 2))
        cost[~valid] = np.inf
        if not np.isfinite(cost).any():
            return
        keys[f] = angles
    support = {actor: (SimpleNamespace(floor=[floor]), [])}
    for k in np.argsort(cost, kind='stable')[:32]:
        if not cost[k] < before:
            break
        solution = {}
        for f, angles in reversed(keys.items()):
            trial = moved(poses[f][actor], angles[k])[0]
            if not _clear((actor, j), {**poses[f], actor: trial}, motion.geometry, support, 0):
                break
            solution[f] = angles[k], trial
        else:
            return solution


def fit_inversion(motion, scene, shot, objects, joints, poses, matrices, pairs, projected, planted):
    from contact_cast import _movable
    from contact_solver import _bake
    from contact_support import _tip
    from support_handoff import _editable

    first, last = shot['start'], shot['end']
    fps = scene.render.fps / scene.render.fps_base
    changed = set()
    for a, parts in joints.items():
        links = motion.links[a]
        if (links.ground.get('source') != 'explicit' or links.held or links.shoes or links.solids
                or any(row['actor'] == a for row in shot.get('handoffs', []))
                or any(a in (r['actor'], r['target']) for r in shot.get('reaches', []))):
            continue
        root = objects[a]
        if (not _movable(dict(parts, root=root)) or any(root.lock_location) or not _editable(root)):
            continue
        shapes, scale = motion.geometry[a]
        gaps = [_gap(poses.get(f, {}).get(a), shapes, scale, links.ground['z']) for f in range(first, last + 1)]
        keys = {}
        for lo, hi in _runs(gaps):
            frames = range(first + int(lo), first + int(hi))
            if len(frames) < 3 or not planted[root.name].isdisjoint(range(frames.start - 1, frames.stop)):
                continue
            observed = _evidence(motion.shot_rows[lo:hi], pairs, projected, a, motion.size, fps)
            if not observed:
                continue
            j, arm = observed
            if j not in motion.refs[a] or any(any(ob.lock_rotation) or not _editable(ob)
                    or ob.rotation_mode != 'QUATERNION' for ob in (parts[TAGS[j]], parts[TAGS[j + 1]])):
                continue
            solved = _solve(motion, a, j, frames, arm, poses, matrices, _tip(parts[TAGS[j + 1]]), fps)
            if solved:
                for f in frames:
                    keys[f], poses[f][a] = solved[f]
                motion.changes[root.name]['inversion_' + TAGS[j][-1]].extend(frames)
        if keys:
            _bake(scene, parts, keys, first, last)
            changed.add(root.name)
    return changed
