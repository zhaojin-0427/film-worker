"""Keep a confirmed profile visible through camera and root rotation."""
import math
from itertools import groupby

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, _rotations, contacts
    from .motion_fit import _observed, _pixels, _projection
else:
    from contact_math import PAIRS, TAGS, _rotations, contacts
    from motion_fit import _observed, _pixels, _projection


_HEAD_PAIRS = tuple(pair for pair in PAIRS if 9 in pair)


def _profile(person, size):
    """Infer a side only. Ear separation alone cannot yield a 3-D angle."""
    if (person.get('ambiguous') or person.get('box_source') == 'interpolated'
            or person.get('detection_confidence', 1.) < .5):
        return
    nose = _observed(person, 'nose', size, .8)
    eyes = [_observed(person, s + '_eye', size, .65) for s in ('left', 'right')]
    if not nose or not all(eyes):
        return
    left, right = eyes
    gap = math.dist(left, right)
    if left[0] - right[0] < max(.004 * min(size), .8 * gap) or max(y for x, y in eyes) >= nose[1]:
        return
    for near, far, side in (('left', 'right', -1), ('right', 'left', 1)):
        ear = _observed(person, near + '_ear', size, .7)
        if not ear:
            continue
        span = side * (nose[0] - ear[0])
        # A visible ear, two compressed eyes on its side of the nose,
        # and no equally plausible ear on the opposite side.
        if (span < max(.025 * min(size), 3 * gap) or abs(ear[1] - nose[1]) > .4 * span
                or side * (nose[0] - (left[0] + right[0]) / 2) < .2 * gap):
            continue
        other = _observed(person, far + '_ear', size, .6)
        if other and (abs(other[0] - nose[0]) > .3 * span or math.dist(other, ear) < .65 * span):
            continue
        return side, span


def _front(person, size):
    """A frontal sample immediately before a turn disambiguates a stable profile."""
    nose = _observed(person, 'nose', size, .75)
    left, right = (_observed(person, s + '_eye', size, .65) for s in ('left', 'right'))
    if nose and left and right and right[0] < nose[0] < left[0]:
        gap = left[0] - right[0]
        if abs(left[1] - right[1]) < .25 * gap and abs(left[0] + right[0] - 2 * nose[0]) <= .45 * gap:
            return gap


def _yaw(pose, matrix, center, side):
    """Real camera ray, including an off-axis or moving camera. L3's stripe faces local -Y."""
    head, torso = pose[9], pose[8]
    if head[2, 2] < .75 or torso[2, 2] < .7 or abs(np.linalg.det(matrix[:, :3])) < 1e-8:
        return
    point = head[:3, :3] @ center + head[:3, 3]
    if matrix[2, :3] @ point + matrix[2, 3] <= 0:
        return
    camera = np.linalg.solve(matrix[:, :3], -matrix[:, 3])
    view = head[:3, :3].T @ (camera - point)
    current = math.atan2(-view[0], -view[1])
    local = torso[:3, :3].T @ head[:3, :3]
    twist = math.atan2(local[1, 0], local[0, 0])
    # Do not turn a back view into a face or reverse a scripted look.
    if not 0 <= side * current <= math.radians(60):
        return
    # A bounded three-quarter turn is sufficient to read the side. Retain
    # pitch, roll, the neck pivot and any already stronger authored profile.
    angle = min(math.radians(45), math.radians(64) - side * current, math.radians(75) - side * twist)
    if angle <= 0:
        return
    front = head[:3, :3] @ np.array([0., -1., 0.])
    marker = _pixels(matrix, point + .1 * front) - _pixels(matrix, point)
    if side * marker[0] < 0 or not np.isfinite(marker).all():
        return
    return side * angle


def _turn(pose, angle):
    trial = pose.copy()
    trial[9, :3, :3] = pose[9, :3, :3] @ _rotations(np.array([0., 0., angle]))
    return trial


def _confirmed(values, front, start, end, step):
    angles = {}
    for _, group in groupby(enumerate(values), lambda item: (item[1] - item[0], values[item[1]][0])):
        frames = [f for _, f in group]
        first = frames[0]
        key, _, span = values[first]
        if len(frames) < 3 or not all(front.get((n, *key[:2]), 0.) > .38 * span for n in (first - 2, first - 1)):
            continue
        for f in frames:
            angles[f] = values[f][1]
    for direction, edge in ((1, start), (-1, end)):
        for f in sorted(angles, reverse=direction < 0):
            if f == edge:
                continue
            n = f - direction
            prev = angles[n] if n in angles and values[n][0] == values[f][0] else 0.
            angles[f] = math.copysign(min(abs(angles[f]), abs(prev) + step), angles[f])
    return angles


def _safe(motion, poses, a, trial, matrix, span):
    from contact_cast import _contacts
    from support_handoff import _world

    shapes, scale = motion.geometry[a]
    center = motion.centers[a]
    head = trial[9]
    point = head[:3, :3] @ center + head[:3, 3]
    radius = np.ptp(shapes[9].vertices[:, 0]) / 2
    side = head[:3, 0] * radius
    extent = math.dist(*_pixels(matrix, [point + side, point - side]))
    if not .18 * extent <= span <= 2.2 * extent:
        return False
    world = _world(shapes, trial, (9,))
    ground = motion.links[a].ground.get('z')
    if ground is not None and world[1][0, 2] < ground + .05 * scale:
        return False
    if contacts(shapes, trial, .0005 * scale, _HEAD_PAIRS):
        return False
    for b, p in poses.items():
        if b != a:
            other = _world(motion.geometry[b][0], p, range(len(TAGS)))
            if next(_contacts({a: world, b: other}), None):
                return False
    return True


def _write(scene, ob, angles, start, end):
    from contact_solver import _curves
    from mathutils import Quaternion

    frames = {n for f in angles for n in (f - 1, f, f + 1) if start <= n <= end}
    if any(key.interpolation != 'LINEAR' for curve in _curves(ob) for key in curve.keyframe_points):
        frames = range(start, end + 1)
    values = {}
    for f in sorted(frames):
        scene.frame_set(f)
        q = ob.rotation_quaternion.copy()
        values[f] = q.normalized() @ Quaternion((0, 0, 1), angles[f]) if f in angles else q
    for f, q in values.items():
        ob.rotation_quaternion = q
        ob.keyframe_insert(data_path='rotation_quaternion', frame=f)
    for curve in _curves(ob):
        for key in curve.keyframe_points:
            if key.co.x in frames:
                key.interpolation = 'LINEAR'


def fit_turn(motion, scene, shot, objects, joints, poses, matrices, projected, pairs):
    actors = {row[k] for row in shot.get('reaches', []) for k in ('actor', 'target')}
    if not actors:
        return set()
    from support_handoff import _editable

    changed = set()
    start, end = shot['start'], shot['end']
    step = math.radians(min(14., 300. * scene.render.fps_base / scene.render.fps))
    for a in sorted(actors):
        links, head = motion.links[a], joints[a]['head']
        if (links.held or links.solids or head.children or any(head.lock_rotation) or not _editable(head)
                or head.rotation_mode != 'QUATERNION' or any(row['actor'] == a for row in shot.get('handoffs', []))):
            continue
        values, front = {}, {}
        for row in motion.shot_rows:
            f = row['frame']
            if row.get('excluded') or a not in pairs.get(f, {}):
                continue
            key = pairs[f][a]
            person = next(p for p in row['people'] if p['id'] == key)
            gap = _front(person, motion.size)
            if gap:
                front[f, row.get('shot'), key] = gap
            profile = _profile(person, motion.size)
            if profile:
                angle = _yaw(poses[f][a], matrices[f], motion.centers[a], profile[0])
                if angle:
                    values[f] = (row.get('shot'), key, profile[0]), angle, profile[1]
        while angles := _confirmed(values, front, start, end, step):
            trials = {f: _turn(poses[f][a], angle) for f, angle in angles.items()}
            blocked = [f for f, trial in trials.items()
                       if not _safe(motion, poses[f], a, trial, matrices[f], values[f][2])]
            if not blocked:
                break
            for f in blocked:
                del values[f]
        if not angles:
            continue
        _write(scene, head, angles, start, end)
        for f, trial in trials.items():
            poses[f][a] = trial
            projected[f][a] = _projection(matrices[f], trial, motion.refs[a], motion.centers[a])
        changed.add(objects[a].name)
        motion.changes[objects[a].name]['head_turn'] = sorted(angles)
    return changed
