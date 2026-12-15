"""Fit explicitly timed contacts on independent small props before L3 binding."""
import math
from collections import defaultdict

import numpy as np
from mathutils import Vector

if __package__:
    from .contact_cast import _contacts
    from .contact_math import PAIRS, TAGS, contacts, moved
    from .contact_solver import _bake, _geometry, _pose
    from .contact_support import _links, _sample, _tip
    from .support_ik import _choices
    from .support_solids import penetration
else:
    from contact_cast import _contacts
    from contact_math import PAIRS, TAGS, contacts, moved
    from contact_solver import _bake, _geometry, _pose
    from contact_support import _links, _sample, _tip
    from support_ik import _choices
    from support_solids import penetration


def _schedule(shot):
    """Expand the intervals validated by contact_checks.handoff_ranges."""
    schedule = defaultdict(lambda: defaultdict(list))
    for row in shot.get('handoffs', []):
        hand = row['actor'], TAGS.index('upper_arm.' + row['side'])
        for frame in range(row['start'], row['end'] + 1):
            schedule[frame][row['object']].append(hand)
    return schedule


def _curves(ob):
    animation = ob.animation_data
    if not animation or not animation.action:
        return
    for layer in animation.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if bag.slot_handle == animation.action_slot_handle:
                    yield from bag.fcurves


def _editable(ob):
    animation = ob.animation_data
    if ob.constraints or animation and (animation.drivers or animation.nla_tracks):
        return False
    if not animation or not animation.action:
        return True
    return animation.action.users == 1 and not any(curve.modifiers or curve.lock or curve.mute
        for curve in _curves(ob) if curve.data_path in ('rotation_quaternion', 'location'))


def _write_prop(prop, locations, moves):
    keys = {f for frame, delta in moves.items() if delta.length_squared
            for f in (frame - 1, frame, frame + 1) if f in locations}
    if not keys:
        return
    # As in contact_solver._bake, sparse Bezier handles can affect samples well
    # beyond the two guard keys. Preserve those authored values as well.
    for curve in _curves(prop):
        points = curve.keyframe_points
        if curve.data_path == 'location' and any(points[i].interpolation != 'LINEAR' and
                points[i + 1].co.x - points[i].co.x > 1 for i in range(len(points) - 1)):
            keys.update(locations)
            break
    for frame in sorted(keys):
        prop.location = locations[frame] + moves.get(frame, Vector())
        prop.keyframe_insert(data_path='location', frame=frame)
    for curve in _curves(prop):
        if curve.data_path == 'location':
            for point in curve.keyframe_points:
                if point.co.x in keys:
                    point.interpolation = 'LINEAR'


def _world(shapes, pose, indices):
    points = [shapes[i].vertices @ pose[i, :3, :3].T + pose[i, :3, 3] for i in indices]
    return points, np.stack([p.min(0) for p in points]), np.stack([p.max(0) for p in points])


def _clear(hand, poses, geometry, support, i):
    actor, j = hand
    shapes, scale = geometry[actor]
    arm = (j, j + 1)
    pairs = [pair for pair in PAIRS if any(k in arm for k in pair)]
    if contacts(shapes, poses[actor], .0002 * scale, pairs):
        return False
    world = _world(shapes, poses[actor], arm)
    track, solids = support[actor]
    if world[1][:, 2].min() < track.floor[i] - 1e-5:
        return False
    for box in solids:
        matrix = track.matrices[box.obj][i]
        obstacle = box.corners @ matrix[:3, :3].T + matrix[:3, 3]
        if any(TAGS[k] not in box.allow and penetration(points, obstacle) for k, points in zip(arm, world[0])):
            return False
    for other, pose in poses.items():
        if other != actor:
            rest = _world(geometry[other][0], pose, range(len(TAGS)))
            if next(_contacts({actor: world, other: rest}), None):
                return False
    return True


def _targets(prop, camera, arms, previous):
    # A single translation shared by both hands keeps the authored screen centre.
    # Find the closest point on the actual surface for each shoulder separately.
    world = prop.matrix_world.copy()
    inverse = world.inverted()
    ray = (world.translation - camera.matrix_world.translation) if camera else Vector()
    limit = min(.24, .18 * ray.length)
    if camera and camera.data.type == 'ORTHO':
        ray = camera.matrix_world.col[2].xyz
    ray.normalize()
    options = []
    for depth in range(-int(limit * 100), int(limit * 100) + 1):
        shift = ray * (.01 * depth)
        score = shift.length_squared + .7 * (shift - previous).length_squared
        grips = []
        for shoulder, elbow, wrist in arms:
            found, point, _, _ = prop.closest_point_on_mesh(inverse @ (shoulder - shift))
            if not found:
                break
            surface = world @ point + shift
            delta = shoulder - surface
            reach = (shoulder - elbow).length + (elbow - wrist).length
            # Leave a small bend near full extension. Never scale a segment to fit.
            gap = max(0., delta.length - reach + .003)
            if gap > .025:
                break
            score += 200 * gap**2 + 20 * max(0., delta.length - reach + .015)**2
            grips.append(surface + delta.normalized() * gap)
        else:
            options.append((score, shift, grips))
    return sorted(options, key=lambda item: item[0])


def _fit(prop, hands, camera, poses, geometry, support, tips, i, previous, prior_shift):
    arms = []
    already_held = set()
    for actor, j in hands:
        pose = poses[actor]
        wrist = Vector(pose[j + 1, :3, :3] @ tips[actor, j] + pose[j + 1, :3, 3])
        arms.append((Vector(pose[j, :3, 3]), Vector(pose[j + 1, :3, 3]), wrist))
        found, point, _, _ = prop.closest_point_on_mesh(prop.matrix_world.inverted() @ wrist)
        if found and (prop.matrix_world @ point - wrist).length < .003:
            already_held.add((actor, j))
    if len(already_held) == len(hands):
        return {}, Vector()
    for _, shift, grips in _targets(prop, camera, arms, prior_shift):
        trial = poses.copy()
        solution = {}
        for hand, arm, grip in zip(hands, arms, grips):
            if hand in already_held and not shift.length_squared:
                continue
            actor, j = hand
            prior = previous.get(hand, 0.)
            options = sorted(_choices(*arm, grip), key=lambda a: np.sum(a**2 + 3 * (a - prior)**2))
            base = trial[actor]
            angles = np.zeros((8, 3))
            for angles_arm in options:
                angles[j:j + 2] = angles_arm
                trial[actor] = moved(base, angles)[0]
                if _clear(hand, trial, geometry, support, i):
                    solution[hand] = angles_arm
                    break
            else:
                break
        else:
            poses.update(trial)
            return solution, shift


def _transitions(scene, shot, schedule, changes, joints, geometry, support):
    # Blend toward the original keys on either side, stopping at any other
    # declaration on this arm. Check the evaluated pose of the other hands too.
    start, end = shot['start'], shot['end']
    fade = max(1, min(5, round(.17 * scene.render.fps / scene.render.fps_base)))
    ramps = defaultdict(dict)
    for row in shot['handoffs']:
        actor, j = row['actor'], TAGS.index('upper_arm.' + row['side'])
        for edge, step in ((row['start'], -1), (row['end'], 1)):
            source = changes.get(edge, {}).get((actor, j))
            if source is None:
                continue
            span = fade + 1
            for k in range(1, fade + 1):
                frame = edge + step * k
                if any((actor, j) in h for h in schedule.get(frame, {}).values()):
                    span = k
                    break
            for k in range(1, span):
                frame = edge + step * k
                if not start <= frame <= end:
                    break
                weight = .5 + .5 * math.cos(math.pi * k / span)
                ramps[frame][actor, j] = ramps[frame].get((actor, j), 0.) + weight * source
    for frame, entries in ramps.items():
        scene.frame_set(frame)
        poses = {actor: _pose(parts) for actor, parts in joints.items()}
        for (actor, j), delta in changes.get(frame, {}).items():
            angles = np.zeros((8, 3))
            angles[j:j + 2] = delta
            poses[actor] = moved(poses[actor], angles)[0]
        for hand, delta in entries.items():
            actor, j = hand
            base = poses[actor]
            angles = np.zeros((8, 3))
            for weight in (1., .75, .5, .25):
                angles[j:j + 2] = weight * delta
                poses[actor] = moved(base, angles)[0]
                if _clear(hand, poses, geometry, support, frame - start):
                    changes[frame][hand] = weight * delta
                    break
            else:
                poses[actor] = base


def solve_handoffs(scene, shot, objects, joints, camera):
    """Return keyed frame numbers by plan actor. The caller rechecks actual gaps."""
    schedule = _schedule(shot)
    if not schedule:
        return {}
    start, end = shot['start'], shot['end']
    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(start)
        geometry = {actor: _geometry(parts) for actor, parts in joints.items()}
        support, tips = {}, {}
        props = {row['object']: objects[row['object']] for row in shot['handoffs']}
        for ob in props.values():
            if (ob.type != 'MESH' or ob.parent or ob.children or ob.modifiers or ob.data.shape_keys or
                    not _editable(ob) or any(ob.lock_location) or max(ob.dimensions) > .400001):
                return {}
        for row in shot['handoffs']:
            actor, side = row['actor'], row['side']
            parts = dict(joints[actor], root=objects[actor])
            upper, fore = parts['upper_arm.' + side], parts['forearm.' + side]
            if (set(upper.children_recursive) != {fore} or any(not _editable(ob) or any(ob.lock_rotation)
                    or ob.rotation_mode != 'QUATERNION' or ob.parent_type == 'BONE' for ob in (upper, fore))):
                return {}
            tips[actor, TAGS.index('upper_arm.' + side)] = _tip(fore)
            if actor not in support:
                links = _links(parts, objects, shot.get('support'))
                support[actor] = _sample(scene, parts, links, start, end, False), links.solids
        shifts = defaultdict(dict)
        changes = defaultdict(dict)
        locations = defaultdict(dict)
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            for name, prop in props.items():
                locations[name][frame] = prop.location.copy()
            if frame not in schedule:
                continue
            poses = {actor: _pose(parts) for actor, parts in joints.items()}
            for name, hands in schedule[frame].items():
                fit = _fit(props[name], hands, camera, poses, geometry, support, tips, frame - start,
                           changes.get(frame - 1, {}), shifts[name].get(frame - 1, Vector()))
                if fit is not None:
                    solution, shifts[name][frame] = fit
                    changes[frame].update(solution)
        _transitions(scene, shot, schedule, changes, joints, geometry, support)
        by_actor = defaultdict(dict)
        for frame, entries in changes.items():
            for (actor, j), delta in entries.items():
                by_actor[actor].setdefault(frame, np.zeros((8, 3)))[j:j + 2] = delta
        for actor, keys in by_actor.items():
            _bake(scene, joints[actor], keys, start, end)
        for name, moves in shifts.items():
            _write_prop(props[name], locations[name], moves)
        return {actor: sorted(keys) for actor, keys in by_actor.items()}
    finally:
        scene.frame_set(current, subframe=subframe)
