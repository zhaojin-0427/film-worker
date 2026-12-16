"""Fit explicitly timed contacts on independent small props before L3 binding."""
import math
from collections import defaultdict
from itertools import islice, product

import numpy as np
from mathutils import Vector

if __package__:
    from .contact_cast import _contacts
    from .contact_math import PAIRS, TAGS, clear_poses, contacts, moved
    from .contact_solver import _bake, _geometry, _pose
    from .contact_support import _links, _sample, _tip
    from .support_ik import _choices
    from .support_solids import penetration
else:
    from contact_cast import _contacts
    from contact_math import PAIRS, TAGS, clear_poses, contacts, moved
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


def can_fit(row, objects, joints):
    prop = objects[row['object']]
    parts, side = joints[row['actor']], row['side']
    upper, fore = parts['upper_arm.' + side], parts['forearm.' + side]
    return (prop.type == 'MESH' and not (prop.parent or prop.children or prop.modifiers or prop.data.shape_keys)
            and _editable(prop) and not any(prop.lock_location) and max(prop.dimensions) <= .400001
            and set(upper.children_recursive) == {fore}
            and all(_editable(ob) and not any(ob.lock_rotation) and ob.rotation_mode == 'QUATERNION'
                    and ob.parent_type != 'BONE' for ob in (upper, fore)))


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


def _pairs(hand, pending):
    actor, j = hand
    arm = (j, j + 1)
    pairs = [pair for pair in PAIRS if any(k in arm for k in pair)]
    if pending and pending[0] == actor:
        pairs = [pair for pair in pairs if pending[1] not in pair and pending[1] + 1 not in pair]
    return pairs


def _clear(hand, poses, geometry, support, i, pending=None, *, self_checked=False):
    actor, j = hand
    shapes, scale = geometry[actor]
    arm = (j, j + 1)
    if not self_checked and contacts(shapes, poses[actor], .0002 * scale, _pairs(hand, pending)):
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
            indices = range(len(TAGS))
            if pending and pending[0] == other:
                indices = [k for k in indices if k not in (pending[1], pending[1] + 1)]
            rest = _world(geometry[other][0], pose, indices)
            if next(_contacts({actor: world, other: rest}), None):
                return False
    return True


def _surfaces(prop, world, inverse, shoulders):
    nearest = []
    for shoulder in shoulders:
        found, point, _, _ = prop.closest_point_on_mesh(inverse @ shoulder)
        if not found:
            return
        nearest.append(world @ point)
    yield nearest
    if len(nearest) != 2 or (nearest[0] - nearest[1]).length >= .10:
        return
    # When both shoulders see the same corner, try opposite ends of a short
    # span along the long axis. Reproject onto the actual mesh, even for boxes.
    k = max(range(3), key=lambda index: prop.dimensions[index])
    axis = world.col[k].xyz.normalized()
    if axis.dot(shoulders[0] - shoulders[1]) < 0:
        axis.negate()
    half = min(.05, prop.dimensions[k] / 2)
    spare = prop.dimensions[k] / 2 - half
    offset = max(-spare, min(spare, axis.dot((nearest[0] + nearest[1]) * .5 - world.translation)))
    spread = []
    for p, side in zip(nearest, (half, -half)):
        query = p + axis * (offset + side - axis.dot(p - world.translation))
        found, point, _, _ = prop.closest_point_on_mesh(inverse @ query)
        if not found:
            return
        spread.append(world @ point)
    if (spread[0] - spread[1]).length > (nearest[0] - nearest[1]).length + .002:
        yield spread


def _targets(prop, camera, arms, previous, contact_points=None, *, fit_caps=False, sustained=False):
    # A single translation shared by both hands keeps the authored screen centre.
    # Find the closest point on the actual surface for each shoulder separately.
    world = prop.matrix_world.copy()
    inverse = world.inverted()
    ray = (world.translation - camera.matrix_world.translation) if camera else Vector()
    limit = min(.24, .18 * ray.length)
    if camera and camera.data.type == 'ORTHO':
        ray = camera.matrix_world.col[2].xyz
    ray.normalize()
    options, clearance = [], []
    reaches = [(s - e).length + (e - w).length for s, e, w in arms]
    for depth in range(-int(limit * 100), int(limit * 100) + 1):
        shift = ray * (.01 * depth)
        shoulders = [s - shift for s, _, _ in arms]
        alternatives = list(_surfaces(prop, world, inverse, shoulders))
        if contact_points and alternatives:
            # A hand arriving from below can touch the lower edge of a card.
            # Always retain the original nearest and spread alternatives.
            measured = [p if p is not None else nearest for p, nearest in zip(contact_points, alternatives[0])]
            # When sharing the item, one wrist may be occluded or just beyond
            # reach. Retain a useful observation on the other side of the prop.
            if len(measured) == 2 and all(p is not None for p in contact_points):
                alternatives[0:0] = [[measured[0], alternatives[0][1]], [alternatives[0][0], measured[1]]]
            alternatives.insert(0, measured)
        if sustained:
            # The nearest corner to the shoulder may be on the far side of
            # the bent forearm. Include the surfaces facing the actual arm.
            shoulder, elbow, wrist = arms[0]
            for point in (elbow, wrist, (elbow + shoulder) * .5):
                hit, local, _, _ = prop.closest_point_on_mesh(inverse @ (point - shift))
                if hit:
                    alternatives.append([world @ local])
        for surfaces in alternatives:
            score = shift.length_squared + .7 * (shift - previous).length_squared
            if contact_points:
                score += .25 * sum((p - q).length_squared for p, q in zip(surfaces, contact_points)
                                   if q is not None)
            grips = []
            for shoulder, surface, reach in zip(shoulders, surfaces, reaches):
                delta = shoulder - surface
                # Leave a small bend near full extension. Never scale a segment to fit.
                gap = max(0., delta.length - reach + .003)
                if gap > .025:
                    break
                score += 200 * gap**2 + 20 * max(0., delta.length - reach + .015)**2
                grips.append(surface + shift + delta.normalized() * gap)
            else:
                options.append((score, shift, grips))
                # The centres of two flat distal caps cannot always touch the
                # same small mesh without the caps colliding with one another.
                if fit_caps or (len(grips) == 2 and (grips[0] - grips[1]).length < .14):
                    pads = (.008, .019, .024) if sustained else ((.008, .019) if fit_caps else (.008,))
                    for pad in pads:
                        spare = [g + (s - p).normalized() * pad for g, s, p in zip(grips, shoulders, surfaces)]
                        if all((g - shift - p).length < .025 for g, p in zip(spare, surfaces)):
                            clearance.append((score + pad**2, shift, spare))
    return [row for group in (options, clearance) for row in sorted(group, key=lambda item: item[0])]


def _arm_options(hand, arm, grip, prior, poses, geometry, support, i, pending, rank=None, obstacle=None, other_props=()):
    actor, j = hand
    options = [(float(np.sum(a**2 + 3 * (a - prior)**2)), a) for a in _choices(*arm, grip)]
    if rank and hand in rank and options:
        # Compare swivel options for the SAME physical grip. Source observations
        # cannot move the prop or relax any reach, clearance or ownership rule.
        costs = rank[hand](poses[actor], [a for _, a in options])
        options = [(c + extra, a) for (c, a), extra in zip(options, costs, strict=True)]
    if not options:
        return
    trial = poses.copy()
    angles = np.zeros((len(options), 8, 3))
    angles[:, j:j + 2] = [delta for _, delta in options]
    candidates = moved(poses[actor], angles)
    shapes, scale = geometry[actor]
    valid = clear_poses(shapes, candidates, .0002 * scale, _pairs(hand, pending))
    for k in sorted(np.flatnonzero(valid), key=lambda k: options[k][0]):
        cost, delta = options[k]
        trial[actor] = candidates[k]
        if obstacle:
            # A low 2D error on the far face is not a valid grasp through the
            # object. Trace the forearm to the contact in the shifted prop frame.
            prop, inverse, shift, vertices = obstacle
            elbow = inverse @ (Vector(trial[actor][j + 1, :3, 3]) - shift)
            line = inverse @ (grip - shift) - elbow
            if line.length > .002 and prop.ray_cast(elbow, line, distance=line.length - .002)[0]:
                continue
            # A thick forearm can still enter the side of the prop tangentially.
            fore = trial[actor][j + 1]
            world = geometry[actor][0][j + 1].vertices @ fore[:3, :3].T + fore[:3, 3]
            hit = penetration(world, vertices)
            if hit and hit[0] > .01:
                continue
            if any(_through(world, item) for item in other_props):
                continue
        if _clear(hand, trial, geometry, support, i, pending, self_checked=True):
            yield cost, delta, trial[actor][j:j + 2]


def _through(points, item):
    hit = penetration(points, item)
    return hit is not None and hit[0] > .01


def _fit(prop, hands, camera, poses, geometry, support, tips, i, previous, prior_shift, rank=None, *,
         sustained=False, other_props=()):
    hands = sorted(hands)
    if rank:
        rank = {hand: rank[hand] for hand in hands if hand in rank}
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
    contact_points = None
    if rank:
        contact_points = [rank[hand].surface(prop) if hand in rank else None for hand in hands]
        if not any(p is not None for p in contact_points):
            contact_points = None
    if rank or sustained:
        vertices = np.array([prop.matrix_world @ v.co for v in prop.data.vertices])
    if sustained:
        other_arms = [p[j + 1, :3, 3] + geometry[a][0][j + 1].vertices @ p[j + 1, :3, :3].T
                      for a, p in poses.items() for j in (4, 6) if (a, j) not in hands]
        blocked = {}
    best = None
    cache = {}
    for depth_cost, shift, grips in _targets(prop, camera, arms, prior_shift, contact_points,
                                            fit_caps=bool(rank) or sustained, sustained=sustained):
        if best is not None and depth_cost > best[1] + .006:
            break
        if sustained:
            key = tuple(shift)
            if key not in blocked:
                blocked[key] = any(_through(arm, vertices + shift[:]) for arm in other_arms)
            if blocked[key]:
                continue
        active = [k for k, hand in enumerate(hands) if shift.length_squared or hand not in already_held]
        # Only defer contact with the other moving arm. A stationary grip and
        # the rest of either performer remain obstacles during this search.
        choices = []
        for k in active:
            pending = hands[1 - k] if len(active) == 2 else None
            key = k, pending, tuple(shift), tuple(grips[k])
            if key not in cache:
                obstacle = None
                if sustained or (rank and hands[k] in rank):
                    obstacle = prop, prop.matrix_world.inverted(), shift, vertices + shift[:]
                options = _arm_options(hands[k], arms[k], grips[k], previous.get(hands[k], 0.),
                                       poses, geometry, support, i, pending, rank, obstacle, other_props)
                cache[key] = list(islice(options, 4 if pending else 1))
            choices.append(cache[key])
            if not choices[-1]:
                break
        else:
            # Each arm has its own fixed pivots. Combine their two matrix rows
            # before checking the final pose, including same-actor handoffs.
            for combo in sorted(product(*choices), key=lambda items: sum(item[0] for item in items)):
                trial = poses.copy()
                solution = {}
                for k, (_, delta, matrices) in zip(active, combo):
                    actor, j = hands[k]
                    if trial[actor] is poses[actor]:
                        trial[actor] = poses[actor].copy()
                    trial[actor][j:j + 2] = matrices
                    solution[hands[k]] = delta
                if len(active) == 1 or all(_clear(hand, trial, geometry, support, i) for hand in hands):
                    # The first reachable depth can force a sudden swivel across
                    # the face. Search nearby depths only for such discontinuities.
                    jump = max((np.linalg.norm(delta - previous[hand]) for hand, delta in solution.items()
                                if hand in previous), default=0.)
                    if (not rank and not sustained) or jump < .45:
                        poses.update(trial)
                        return solution, shift
                    cost = sum(item[0] for item in combo) + 200 * depth_cost
                    if best is None or cost < best[0]:
                        best = cost, depth_cost, trial, solution, shift
                    break
    if best is not None:
        _, _, trial, solution, shift = best
        poses.update(trial)
        return solution, shift


def _clearance_fit(frame, label, prop, schedule, camera, poses, geometry, support, tips, i, previous, prior_shift,
                   rank=None):
    """A hand just entering or leaving the exchange may obstruct the declared grip."""
    hands = schedule[frame][label]
    busy = {hand for pair in schedule[frame].values() for hand in pair}
    nearby = {hand for n in (frame - 2, frame - 1, frame + 1, frame + 2)
              for hand in schedule.get(n, {}).get(label, ())}
    for holding in sorted(hands):
        actor = holding[0]
        free = next((hand for hand in nearby - busy if hand[0] == actor), None)
        if free is None:
            continue
        k = free[1]
        for angle, joint, axis, sign in product((6, 12), (k, k + 1), range(3), (-1, 1)):
            angles = np.zeros((8, 3))
            angles[joint, axis] = math.radians(angle * sign)
            trial = poses.copy()
            trial[actor] = moved(poses[actor], angles)[0]
            if not _clear(free, trial, geometry, support, i, holding):
                continue
            fit = _fit(prop, hands, camera, trial, geometry, support, tips, i, previous, prior_shift, rank)
            if fit is not None and _clear(free, trial, geometry, support, i):
                solution, shift = fit
                solution[free] = angles[k:k + 2]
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
        poses = _posed(joints, changes.get(frame, {}))
        for hand, delta in entries.items():
            if hand in changes.get(frame, {}):
                continue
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


def _posed(joints, entries):
    poses = {actor: _pose(parts) for actor, parts in joints.items()}
    for (actor, j), delta in entries.items():
        angles = np.zeros((8, 3))
        angles[j:j + 2] = delta
        poses[actor] = moved(poses[actor], angles)[0]
    return poses


def solve_handoffs(scene, shot, objects, joints, camera, *, ranks=None):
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
        persistent = {row['object'] for row in shot['handoffs'] if row.get('persistent')}
        for row in shot['handoffs']:
            if not can_fit(row, objects, joints):
                return {}
            actor, side = row['actor'], row['side']
            parts = dict(joints[actor], root=objects[actor])
            tips[actor, TAGS.index('upper_arm.' + side)] = _tip(parts['forearm.' + side])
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
                if name in persistent:
                    actor, j = hands[0]
                    matrix = poses[actor][j + 1]
                    tip = Vector(matrix[:3, :3] @ tips[actor, j] + matrix[:3, 3])
                    prop = props[name]
                    hit, point, _, _ = prop.closest_point_on_mesh(prop.matrix_world.inverted() @ tip)
                    if hit and (prop.matrix_world @ point - tip).length <= .03:
                        continue
                args = (camera, poses, geometry, support, tips, frame - start,
                        changes.get(frame - 1, {}), shifts[name].get(frame - 1, Vector()),
                        ranks.get(frame) if ranks else None)
                other_props = ()
                if name in persistent:
                    other_props = [np.array([props[k].matrix_world @ v.co for v in props[k].data.vertices]) +
                                   shifts[k].get(frame, Vector())[:] for k in schedule[frame] if k != name]
                fit = _fit(props[name], hands, *args, sustained=name in persistent, other_props=other_props)
                if fit is None and len(hands) == 2:
                    fit = _clearance_fit(frame, name, props[name], schedule, *args)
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
