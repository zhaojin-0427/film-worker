"""Carry a confirmed evasive lean through a short occlusion after release."""
import math

import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, contacts
    from .motion_fit import _observed, _pixels
else:
    from contact_math import TAGS, _rotations, contacts
    from motion_fit import _observed, _pixels


def _offset(person, size):
    if (person.get('ambiguous') or person.get('box_source') == 'interpolated'
            or person.get('detection_confidence', 1.) < .5):
        return
    points = [_observed(person, 'nose', size, .6)] + [
        _observed(person, side + '_' + part, size, .5)
        for part in ('shoulder', 'hip') for side in ('left', 'right')]
    if not all(points):
        return
    head, left, right, a, b = np.array(points)
    hip, shoulder = (a + b) / 2, (left + right) / 2
    height = hip[1] - head[1]
    if (height > .08 * min(size) and .55 * height < hip[1] - shoulder[1] < .96 * height
            and .2 * height < abs(shoulder[0] - hip[0]) < abs(head[0] - hip[0]) < height
            and (head[0] - hip[0]) * (shoulder[0] - hip[0]) > 0):
        return head, hip, shoulder


def _bend(pose, view, lean, pitch):
    right = np.cross(view, [0., 0., 1.])
    rot = _rotations(right * pitch) @ _rotations(view * lean)
    trial = pose.copy()
    origin = pose[8, :3, 3]
    trial[4:, :3, :3] = rot @ pose[4:, :3, :3]
    trial[4:, :3, 3] = origin + (pose[4:, :3, 3] - origin) @ rot.T
    return trial


def _guide(motion, row, poses, matrices, pairs, occupied, fps):
    """Require agreement across release. Never use another person's ID to fill the gap."""
    a, b, last = row['actor'], row['target'], row['end']
    start, end = motion.shot_rows[0]['frame'], motion.shot_rows[-1]['frame']
    ids = pairs.get(last, {})
    if a not in ids or b not in ids or not 3 <= end - last <= .5 * fps:
        return
    seen, views = [], {}
    cut = motion.shot_rows[last - start].get('shot')
    for f in range(last, end + 1):
        sample = motion.shot_rows[f - start]
        assigned = pairs.get(f, {})
        if (sample.get('excluded') or sample.get('shot') != cut or f not in poses
                or assigned.get(a, ids[a]) != ids[a]
                or assigned.get(b, ids[b]) != ids[b] or (b not in assigned and ids[b] in assigned.values())
                or (f > last and any(actor == b for actor, _ in occupied.get(f, ())))):
            return
        view = matrices[f][2, :3].copy()
        view[2] = 0.
        if np.linalg.norm(view) < .7 or poses[f][b][8, 2, 2] < .75:
            return
        views[f] = view / np.linalg.norm(view)
        if views[f] @ views[last] < .99:
            return
        if b not in assigned:
            # Continue only an established gesture, with no switch or reacquisition.
            if (len(seen) < 3 or f - (last + len(seen) - 1) > .2 * fps
                    or any(p['id'] == ids[b] and not p.get('ambiguous') for p in sample['people'])):
                return
            continue
        if f != last + len(seen):
            return
        people = [p for p in sample['people'] if p['id'] == ids[b]]
        obs = _offset(people[0], motion.size) if len(people) == 1 else None
        if obs is None:
            return
        head, hip, shoulder = obs
        src, other = poses[f][b], poses[f][a]
        point = src[9, :3, :3] @ motion.centers[b] + src[9, :3, 3]
        nose, pivot, partner = _pixels(matrices[f], [point, src[8, :3, 3], other[9, :3, 3]])
        height = pivot[1] - nose[1]
        side = np.sign(head[0] - hip[0])
        if not (height > 0 and side * (hip[0] - partner[0]) > 0
                and .12 * height < head[1] - nose[1] < .55 * height
                and side * (head[0] - nose[0]) > .06 * height):
            return
        # Compare slopes relative to the hips, so a moving root cannot mimic a lean.
        angle = np.mean([math.atan2(p[0] - hip[0], hip[1] - p[1]) for p in (head, shoulder)])
        delta = angle - math.atan2(nose[0] - pivot[0], height)
        if side * delta < .1 or (seen and side * seen[-1][0] <= 0):
            return
        seen.append((delta, (head[1] - nose[1]) / height))
    if len(seen) >= 3:
        lean, drop = np.median(seen[-3:], axis=0)
        return views, np.clip(lean, -.32, .32), min(.35, drop * 1.25)


def _safe(motion, poses, b, trial, ground):
    from contact_cast import _contacts
    from support_handoff import _world

    shapes, scale = motion.geometry[b]
    world = _world(shapes, trial, range(4, len(TAGS)))
    if world[1][:, 2].min() < ground + .015 * scale:
        return False
    if contacts(shapes, trial, .0002 * scale):
        return False
    for a, pose in poses.items():
        if a != b:
            other = _world(motion.geometry[a][0], pose, range(len(TAGS)))
            if next(_contacts({b: world, a: other}), None):
                return False
    return True


def fit_lean(motion, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support):
    from contact_support import _sample
    from contact_cast import _movable
    from support_handoff import _editable
    from support_plant import _write

    changed = set()
    fps = scene.render.fps / scene.render.fps_base
    for row in shot.get('reaches', []):
        b, last = row['target'], row['end']
        root, parts, links = objects[b], joints[b], motion.links[b]
        if (row['part'] != 'shoulder' or root.name in changed or links.held or links.solids
                or any((b, j) in locked for j in (4, 6)) or not _movable(dict(parts, root=root))
                or any(any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or not _editable(ob)
                       for ob in (parts[tag] for tag in TAGS[4:]))
                or any(e['actor'] == b for e in shot.get('handoffs', []))):
            continue
        guide = _guide(motion, row, poses, matrices, pairs, occupied, fps)
        if not guide:
            continue
        if b not in support:
            sample = _sample(scene, dict(parts, root=root), links, last, shot['end'], False)
            floor = sample.floor[1:]
        else:
            floor = support[b][0].floor[last + 1 - shot['start']:]
        views, lean, pitch = guide
        step = min(1., math.radians(110) / fps / max(abs(lean), pitch))
        keys, weight = {}, 0.
        for f in range(last + 1, shot['end'] + 1):
            for candidate in np.linspace(min(weight + step, 1.), weight, 6):
                trial = _bend(poses[f][b], views[f], lean * candidate, pitch * candidate)
                if _safe(motion, poses[f], b, trial, floor[f - last - 1]):
                    keys[f], weight = trial, candidate
                    break
            if f not in keys:
                break
        if shot['end'] not in keys or weight < .5:
            continue
        _write(scene, root, parts, keys, {}, shot['start'], shot['end'])
        for f, trial in keys.items():
            poses[f][b] = trial
        motion.changes[root.name]['lean'] = sorted(keys)
        changed.add(root.name)
    return changed
