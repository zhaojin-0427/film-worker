"""Fit a grounded rise into a top crop after the actor releases a prop."""
import math

import numpy as np

if __package__:
    from .contact_math import _rotations
    from .motion_fit import _observed, _pixels
    from .motion_framing import _cropped
else:
    from contact_math import _rotations
    from motion_fit import _observed, _pixels
    from motion_framing import _cropped


def _exit_run(rows, pairs, actor, projected, released, size):
    """Only extend an observed exit to the end of this same take, by at most two frames."""
    if len(rows) < 4:
        return {}
    _, height = size
    run, track = {}, None
    unmatched = set()
    last = rows[-1]
    for offset, row in enumerate(reversed(rows)):
        f = row['frame']
        if (f != last['frame'] - offset or f <= released or row.get('excluded')
                or row.get('shot') != last.get('shot')):
            break
        identity = pairs[f].get(actor)
        if identity is None:
            if not run and offset < 2:
                unmatched.update(p['id'] for p in row['people'])
                continue
            break
        # If our track is still visible but contested, it did not exit.
        if identity in unmatched or (track is not None and identity != track):
            break
        track = identity
        p = next(person for person in row['people'] if person['id'] == track)
        points = projected[f][actor]
        if (not _cropped(points, height) or p.get('box', [0, height])[1] > .025 * height
                or any(p['joints'].get(k, {}).get('y') is not None for k in ('left_ankle', 'right_ankle'))):
            break
        nose = _observed(p, 'nose', size, .65)
        shoulders = [_observed(p, side + '_shoulder', size, .45) for side in ('left', 'right')]
        if not (nose and all(shoulders)):
            break
        neck = np.mean(shoulders, axis=0)
        delta = points['nose'][1] - nose[1]
        if (delta < .04 * height or neck[1] < nose[1] + .06 * height or
                min(points[k][1] for k in ('left_shoulder', 'right_shoulder')) < neck[1] + .02 * height):
            break
        ears = [_observed(p, side + '_ear', size, .60) for side in ('left', 'right')]
        head = np.mean([nose, *filter(None, ears)], axis=0)
        run[f] = np.stack((head, neck))
    if len(run) < 4:
        return {}
    first, end = min(run), max(run)
    if (run[end][0, 1] > .09 * height or min(run[first][:, 1] - run[end][:, 1]) < .09 * height or
            projected[first][actor]['nose'][1] - projected[end][actor]['nose'][1] < .04 * height):
        return {}
    # A crop truncates the face at the boundary. Continue only the existing
    # upward motion, without fitting a new ID or propagating hand contacts.
    if end < last['frame']:
        speed = (run[end] - run[end - 3]) / 3
        if max(speed[:, 1]) >= 0:
            return {}
        velocity = np.clip(speed, -.06 * height, .06 * height)
        for n in range(end + 1, last['frame'] + 1):
            run[n] = run[end] + (n - end) * velocity
    return run


def _candidate(matrix, pose, center, ground, target, prior):
    # The root stays at the original foot position. Rotate only a few degrees
    # toward the lens and straighten the authored bend about the hip.
    head = pose[9, :3, :3] @ center + pose[9, :3, 3]
    hip = pose[8, :3, 3]
    try:
        eye = np.linalg.solve(matrix[:, :3], -matrix[:, 3])
    except np.linalg.LinAlgError:
        return
    up = np.array([0., 0., 1.])
    axis = np.cross(up, eye - head)
    bend = np.cross(head - hip, up)
    if np.linalg.norm(axis) < .1 or np.linalg.norm(bend) < .04 or head[2] <= hip[2]:
        return
    axis /= np.linalg.norm(axis)
    bend /= np.linalg.norm(bend)
    # Evaluate the whole small angle grid together. The secondary axis lets
    # the observed head and shoulder centre stay on the same side of the frame.
    params = np.stack(np.meshgrid(np.arange(0, 12), np.arange(-6, 7, 2), np.arange(0, 15, 2)), -1).reshape(-1, 3)
    params = np.radians(params)
    roots = params[:, :1] * axis + params[:, 1:2] * np.cross(up, axis)
    torsos = params[:, 2:] * bend
    angles = np.stack((roots, torsos), axis=1)
    first, second = _rotations(angles).swapaxes(0, 1)
    neck = (pose[4, :3, 3] + pose[6, :3, 3]) * .5
    points = np.stack((head, neck))
    upper = (points - hip) @ second.transpose(0, 2, 1) + hip
    world = (upper - ground) @ first.transpose(0, 2, 1) + ground
    pixels = _pixels(matrix, world)
    # Normalise by projected head-to-hip distance. Prefer the least change
    # among poses with similar reprojection and cap angular change per frame.
    scale = np.linalg.norm(_pixels(matrix, head) - _pixels(matrix, hip))
    if not np.isfinite(scale) or scale < 1.:
        return
    loss = np.sum(((pixels - target) * [0.65, 1.]) ** 2, axis=(1, 2)) / scale**2
    changes = np.linalg.norm(angles - prior, axis=2)
    cost = loss + .08 * np.sum(angles**2, axis=(1, 2)) + .15 * np.sum(changes**2, axis=1)
    base = np.argmin(np.sum(params**2, axis=1))
    valid = ((changes.max(axis=1) <= math.radians(4.5)) & (loss < loss[base]) &
             (pixels[:, 0, 1] < pixels[base, 0, 1]) & (pixels[:, 1, 1] < pixels[base, 1, 1]))
    if valid.any():
        return angles[np.argmin(np.where(valid, cost, np.inf))]


def fit_exit(motion, scene, shot, objects, joints, camera):
    from contact_cast import _contacts, _movable
    from contact_math import TAGS, contacts
    from contact_solver import _curves, _pose
    from mathutils import Quaternion, Vector
    from motion_fit import _camera
    from motion_pairing import pair_tracks
    from support_handoff import _editable, _world

    released = {}
    for row in shot.get('handoffs', []):
        a = row['actor']
        released[a] = max(released.get(a, 0), row['end'])
    eligible = []
    for a, last in released.items():
        track = shot['tracks'][a]
        links = motion.links[a]
        if (last > shot['end'] - 4 or not any('at' in k for k in track) or any('uv' in k for k in track)
                or links.held or links.shoes or links.solids or links.ground.get('z') is None):
            continue
        eligible.append(a)
    if not eligible:
        return
    # Only adjust the tail, but let identity conflicts anywhere in the take
    # veto a match, just as they do for limb fitting.
    rows = motion.shot_rows[-max(6, round(scene.render.fps / scene.render.fps_base)):]
    projected = motion._sample(scene, motion.shot_rows, joints, camera)[2]
    pairs = pair_tracks(motion.shot_rows, projected, *motion.size)
    for a in eligible:
        links = motion.links[a]
        root, torso = objects[a], joints[a]['torso']
        if (not _movable(dict(joints[a], root=root)) or any(
                    any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or not _editable(ob)
                    for ob in (root, torso))):
            continue
        run = _exit_run(rows, pairs, a, projected, released[a], motion.size)
        if not run:
            continue
        keys, prior = {}, np.zeros((2, 3))
        start, end = min(run), shot['end']
        for f in range(start - 1, end + 1):
            scene.frame_set(f)
            if f < start:
                keys[f] = root.rotation_quaternion.copy(), torso.rotation_quaternion.copy()
                anchor = np.array(root.matrix_world.translation)
                continue
            pose = _pose(joints[a])
            base = np.array(root.matrix_world.translation)
            if np.linalg.norm(base - anchor) > .001 or abs(base[2] - links.ground['z']) > .04:
                break
            matrix = _camera(scene, camera, motion.size)
            trial = _candidate(matrix, pose, motion.centers[a], base, run[f], prior)
            if trial is None:
                break
            prior = trial
            first, second = _rotations(prior)
            hip = pose[8, :3, 3].copy()
            pose[4:, :3, 3] = (pose[4:, :3, 3] - hip) @ second.T + hip
            pose[4:, :3, :3] = second @ pose[4:, :3, :3]
            pose[:, :3, 3] = (pose[:, :3, 3] - base) @ first.T + base
            pose[:, :3, :3] = first @ pose[:, :3, :3]
            shapes, scale = motion.geometry[a]
            if contacts(shapes, pose, .0002 * scale):
                break
            world = {b: _world(motion.geometry[b][0], pose if b == a else _pose(parts), range(len(TAGS)))
                     for b, parts in joints.items()}
            if any(a in (b, c) for b, c, *_ in _contacts(world)):
                break
            r = root.rotation_quaternion.normalized()
            t = torso.rotation_quaternion.normalized()
            keys[f] = (Quaternion(Vector(prior[0]), np.linalg.norm(prior[0])) @ r,
                       Quaternion(r.inverted() @ Vector(prior[1]), np.linalg.norm(prior[1])) @ t)
            for value, previous in zip(keys[f], keys[f - 1]):
                value.make_compatible(previous)
        else:
            for ob, values in zip((root, torso), zip(*keys.values())):
                for f, value in zip(keys, values):
                    ob.rotation_quaternion = value
                    ob.keyframe_insert(data_path='rotation_quaternion', frame=f)
                for curve in _curves(ob):
                    for key in curve.keyframe_points:
                        if key.co.x in keys:
                            key.interpolation = 'LINEAR'
            motion.changes[root.name]['rise'] = list(range(start, end + 1))
    scene.frame_set(shot['start'])
