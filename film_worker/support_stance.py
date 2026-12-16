"""Transfer a wide step onto the feet before a confirmed hand plant."""
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, clear_poses, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels
    from .support_inversion import _plant
else:
    from contact_math import PAIRS, TAGS, clear_poses, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels
    from support_inversion import _plant


def _legs(person, projected, size):
    """A broad stance permits resolving a full hip/knee/ankle label reversal."""
    legs = [[_observed(person, k, size, c) for k, c in zip(CHAINS[j], (.6, .55, .6))] for j in (0, 2)]
    if not all(all(leg) for leg in legs):
        return
    points = np.array(legs)
    recorded = np.array([[projected.get(k, (np.nan, np.nan)) for k in CHAINS[j]] for j in (0, 2)])
    width = points[0, :, 0] - points[1, :, 0]
    expected = recorded[0, :, 0] - recorded[1, :, 0]
    if (not np.isfinite(recorded).all() or np.any(np.diff(points[:, :, 1]) < .06 * size[1])
            or np.any(abs(width) < size[1] * np.array([.05, .12, .27]))
            or np.any(width * width[-1] <= 0) or np.any(expected * expected[-1] <= 0)):
        return
    if width[-1] * expected[-1] < 0:
        points = points[::-1]
    if np.all(abs(points - recorded) < size[1] * np.array([.10, .16])):
        return points


def _transfer(rows, pairs, projected, actor, track, rear, first, landing, size):
    """Follow one stationary foot and time the second contact from the ankle drop."""
    by_frame = {row['frame']: row for row in rows}
    samples = {}
    for f in range(first, rows[-1]['frame'] + 1):
        row = by_frame.get(f)
        if (not row or row.get('excluded') or row.get('shot') != rows[-1].get('shot')
                or pairs.get(f, {}).get(actor) != track):
            return
        # The lifting leg can be occluded as the hand takes over.
        if f >= landing - 1:
            continue
        people = [p for p in row['people'] if p['id'] == track]
        if (len(people) != 1 or people[0].get('ambiguous') or people[0].get('box_source') == 'interpolated'
                or people[0].get('detection_confidence', 1.) < .5):
            return
        observed = _legs(people[0], projected[f][actor], size)
        if observed is None:
            return
        samples[f] = observed
    feet = np.stack([v[:, 2] for v in samples.values()])
    h = size[1]
    if np.ptp(feet[:, 1 - rear // 2], axis=0).max() > .05 * h:
        return
    steps = np.diff(feet[:, rear // 2, 1])
    landing_index = int(steps.argmax()) + 1
    if steps.max() >= .03 * h and np.ptp(feet[landing_index:, rear // 2], axis=0).max() < .05 * h:
        return samples, first + landing_index


def _foot(motion, actor, j, frames, poses, matrices, samples, tip):
    from support_handoff import _clear

    shapes, scale = motion.geometry[actor]
    floor = motion.links[actor].ground['z']
    vertices = shapes[j + 1].vertices
    ref = motion.refs[actor][j]
    center = np.median([_chain(poses[f][actor], j, tip)[2, :2] for f in frames], axis=0)
    offsets = np.arange(-.16, .17, .04)
    x, y, swivel = np.stack(np.meshgrid(offsets, offsets, [-24, -12, 0, 12, 24]), -1).reshape(-1, 3).T
    targets = center + scale * np.column_stack((x, y))
    cost = np.zeros(len(x))
    keys = {}
    contact = prior = None
    pairs = [pair for pair in PAIRS if j in pair or j + 1 in pair]
    for f in frames:
        pose = poses[f][actor]
        angles, trial, ok = _plant(pose, j, tip, vertices, targets, np.radians(swivel), floor, scale, contact)
        shin = trial[:, j + 1]
        knee = shin[:, :3, 3]
        ankle = knee + shin[:, :3, :3] @ ref
        end = knee + shin[:, :3, :3] @ tip
        levels = shin[:, 2, :3] @ vertices.T
        local = vertices[levels.argmin(1)] - tip
        ok &= (levels.min(1) + knee[:, 2] - floor < .001 * scale) & (local @ tip > -.5 * (tip @ tip))
        if contact is None:
            contact = local, end + (shin[:, :3, :3] @ local[..., None])[..., 0]
        else:
            ok &= (local == contact[0]).all(1) & (np.linalg.norm(knee - prior, axis=1) < .19 * scale)
        prior = knee
        ok &= np.linalg.norm(angles, axis=2).max(1) < np.radians(36)
        ok[ok] = clear_poses(shapes, trial[ok], .0002 * scale, pairs)
        if f in samples:
            error = _pixels(matrices[f], np.stack((knee, ankle), axis=1)) - samples[f][j // 2, 1:]
            ok &= np.linalg.norm(error, axis=2).max(1) < .10 * motion.size[1]
            cost += np.sum(error**2, axis=(1, 2))
        cost += (.03 * motion.size[1])**2 * np.sum(angles**2, axis=(1, 2))
        cost[~ok] = np.inf
        if not np.isfinite(cost).any():
            return
        keys[f] = angles
    support = {actor: (SimpleNamespace(floor=[floor]), [])}
    for k in np.argsort(cost, kind='stable')[:48]:
        if not np.isfinite(cost[k]):
            break
        solution = {}
        for f, options in keys.items():
            trial = moved(poses[f][actor], options[k])[0]
            if not _clear((actor, j), {**poses[f], actor: trial}, motion.geometry, support, 0):
                break
            solution[f] = options[k], trial
        else:
            return solution


def _stance(motion, a, parts, rear, first, landing, track, poses, matrices, projected, pairs):
    from contact_support import _tip
    from support_handoff import _world
    from contact_cast import _contacts
    from contact_math import contacts

    run = _transfer(motion.shot_rows, pairs, projected, a, track, rear, first, landing, motion.size)
    if not run:
        return
    samples, touchdown = run
    shapes, scale = motion.geometry[a]
    floor = motion.links[a].ground['z']
    shifts, poses = {}, {f: {**cast, a: cast[a].copy()} for f, cast in poses.items() if f >= first}
    for f, points in samples.items():
        pose = poses[f][a]
        low = _world(shapes, pose, range(4))[1][:, 2].min() - floor
        hip = pose[:4:2, :3, 3].mean(0)
        orig, down = _pixels(matrices[f], [hip, hip - [0., 0., .1 * scale]])[:, 1]
        if not .01 * scale < low < .20 * scale or down <= orig or points[:, 0, 1].mean() < orig:
            return
        drop = min(low + .015 * scale, .14 * scale, .1 * scale * (points[:, 0, 1].mean() - orig) / (down - orig))
        shifts[f] = drop
        pose[:, 2, 3] -= drop
    keys = {}
    holds = {2 - rear: range(first, landing - 1), rear: range(touchdown, max(poses) + 1)}
    for j, frames in holds.items():
        solved = _foot(motion, a, j, frames, poses, matrices, samples, _tip(parts[TAGS[j + 1]]))
        if not solved:
            return
        for f, (angles, trial) in solved.items():
            keys.setdefault(f, np.zeros((8, 3)))[:] += angles
            poses[f][a] = trial
    for f in keys:
        pose = poses[f][a]
        world = _world(shapes, pose, range(len(TAGS)))
        if (world[1][:, 2].min() < floor - 1e-5 or contacts(shapes, pose, .0002 * scale)
                or any(next(_contacts({a: world, b: _world(motion.geometry[b][0], p, range(len(TAGS)))}), None)
                       for b, p in poses[f].items() if b != a)):
            return
    return keys, shifts, holds


def _bridge(motion, scene, joints, actor, j, frames, start):
    """Subdivide only where local rotation interpolation bends the planted corner's path."""
    from contact_solver import _curves, _pose
    from mathutils import Quaternion, Vector
    from support_handoff import _clear

    shapes, scale = motion.geometry[actor]
    floor = motion.links[actor].ground['z']
    support = {actor: (SimpleNamespace(floor=[floor]), [])}
    parts = joints[actor]
    vertices = shapes[j + 1].vertices
    scene.frame_set(frames.start)
    segment = _pose(parts)[j + 1]
    vertex = vertices[(vertices @ segment[2, :3]).argmin()]

    def point(segment):
        return segment[:3, 3] + segment[:3, :3] @ vertex

    def split(f, width, left, right):
        mid = f + width / 2
        scene.frame_set(int(mid), subframe=mid % 1)
        pose = _pose(parts)
        target = (left + right) * .5
        if np.linalg.norm(point(pose[j + 1]) - target) < .0003 * scale:
            return
        # Use the actual supporting vertex as the end of the rigid chain.
        # The approach segment can begin above ground, before contact.
        angles, trial, ok = _plant(pose, j, vertex, vertices, target[None, :2], np.zeros(1),
                                   target[2] - .0005 * scale, scale, None)
        if (not ok[0] or np.linalg.norm(angles[0], axis=1).max() > np.radians(12)
                or np.linalg.norm(point(trial[0, j + 1]) - target) > .0001 * scale):
            return
        others = {a: _pose(p) for a, p in joints.items() if a != actor}
        if not _clear((actor, j), {**others, actor: trial[0]}, motion.geometry, support, 0):
            return
        for k in (j, j + 1):
            ob = parts[TAGS[k]]
            delta = Vector(angles[0, k])
            local = ob.matrix_world.to_quaternion().inverted() @ delta
            ob.rotation_quaternion = ob.rotation_quaternion.normalized() @ Quaternion(local, delta.length)
            ob.keyframe_insert(data_path='rotation_quaternion', frame=mid)
            for curve in _curves(ob):
                for key in curve.keyframe_points:
                    if key.co.x == mid:
                        key.interpolation = 'LINEAR'
        if width > 1 / 8:
            split(f, width / 2, left, target)
            split(mid, width / 2, target, right)

    first = max(frames.start - 1, start)
    scene.frame_set(first)
    left = point(_pose(parts)[j + 1])
    for f in range(first + 1, frames.stop):
        scene.frame_set(f)
        right = point(_pose(parts)[j + 1])
        split(f - 1, 1, left, right)
        left = right


def fit_stance(motion, scene, shot, objects, joints, camera, planted):
    if not getattr(motion, 'plant_support', None):
        return set()

    from contact_solver import _bake
    from mathutils import Vector
    from motion_pairing import pair_tracks
    from support_handoff import _editable, _write_prop

    changes = set()
    fps = scene.render.fps / scene.render.fps_base
    for a, (rear, start, landing, track) in motion.plant_support.items():
        parts, root = joints[a], objects[a]
        # The confirmed hand hold is independent of the earlier step. Keep
        # its incoming swing and all authored integer samples unchanged.
        _bridge(motion, scene, joints, a, rear + 4, range(landing, shot['end'] + 1), landing)
        first = start - max(2, round(.1 * fps))
        if (first < shot['start'] or not planted[root.name].isdisjoint(range(first - 1, landing))
                or any(row['end'] >= first and a in (row['actor'], row['target'])
                       for row in shot.get('reaches', []))
                or any(j not in motion.refs[a] for j in (0, 2))
                or any(any(ob.lock_rotation) or ob.rotation_mode != 'QUATERNION' or not _editable(ob)
                       for ob in (parts[tag] for tag in TAGS[:4]))):
            continue
        poses, matrices, projected = motion._sample(scene, motion.shot_rows, joints, camera)
        pairs = pair_tracks(motion.shot_rows, projected, *motion.size)
        solved = _stance(motion, a, parts, rear, first, landing, track, poses, matrices, projected, pairs)
        if not solved:
            continue
        keys, shifts, holds = solved
        locations = {}
        for f in range(shot['start'], shot['end'] + 1):
            scene.frame_set(f)
            locations[f] = root.location.copy()
        _bake(scene, parts, keys, shot['start'], shot['end'])
        _write_prop(root, locations, {f: Vector((0., 0., -value)) for f, value in shifts.items()})
        for j, frames in holds.items():
            _bridge(motion, scene, joints, a, j, frames, shot['start'])
        motion.changes[root.name]['stance'] = sorted(keys)
        changes.add(root.name)
    return changes
