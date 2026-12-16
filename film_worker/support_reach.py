"""Fit a reaching arm to a particular person's arm, without inferring touch from overlap."""
import math
from collections import defaultdict

import numpy as np

if __package__:
    from .contact_math import TAGS, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .motion_limb_fit import fit_limb
    from .motion_observations import direct_poses
else:
    from contact_math import TAGS, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from motion_limb_fit import fit_limb
    from motion_observations import direct_poses


_ARM = {'L': 4, 'R': 6}
_SEGMENT = {'shoulder': (0, 0), 'upper_arm': (0, 1), 'forearm': (1, 2), 'wrist': (2, 2)}


def _landmark(wrist, target, part):
    """Interpolate the same point on the other arm in both images."""
    i, j = _SEGMENT[part]
    if target[i] is None or target[j] is None:
        return
    p = np.asarray(target[i])
    v = target[j] - p
    t = float(np.clip((wrist - p) @ v / max(v @ v, 1.), 0., 1.))
    return i, j, t, wrist - p - t * v


def _surface(ob, part, point, matrix=None):
    """Use the actual receiving mesh. Restrict endpoint contacts to its end region."""
    from contact_support import _tip
    from mathutils import Vector

    if matrix is None:
        matrix = ob.matrix_world
    query = matrix.inverted() @ Vector(point)
    if part in ('shoulder', 'wrist'):
        end = Vector(_tip(ob))
        axis = end.normalized()
        along = query.dot(axis)
        limit = .22 * end.length if part == 'shoulder' else .78 * end.length
        query += axis * ((min if part == 'shoulder' else max)(limit, along) - along)
    hit, point, _, _ = ob.closest_point_on_mesh(query)
    if hit:
        return np.array(matrix @ point)


def _cap(arm):
    """The wrist endpoint of an L3 arm is a face several centimetres wide."""
    face = max(arm.data.polygons, key=lambda p: p.center.length_squared)
    corners = np.array([arm.data.vertices[i].co for i in face.vertices])
    return np.vstack((np.array(face.center), corners, .5 * (corners + np.roll(corners, 1, axis=0))))


def _gap(cap, pose, target, part, transform=None):
    samples = cap @ pose[:3, :3].T + pose[:3, 3]
    distances = (math.dist(p, q) for p in samples if (q := _surface(target, part, p, transform)) is not None)
    return min(distances, default=math.inf)


def _mesh(parts, j, part):
    return parts[TAGS[j + int(part in ('forearm', 'wrist'))]]


def measure(scene, rows, actors, field):
    """Re-measure declared touches from the evaluated animation, including after reopening."""
    original, sub = scene.frame_current, scene.frame_subframe
    try:
        for row in rows:
            arm = actors[row['actor']]['forearm.' + row['side']]
            target = _mesh(actors[row['target']], _ARM[row['target_side']], row['part'])
            cap = _cap(arm)
            gaps = []
            for f in range(row['start'], row['end'] + 1):
                scene.frame_set(f)
                distance = _gap(cap, np.asarray(arm.matrix_world), target, row['part'])
                if not math.isfinite(distance) or target.hide_render or arm.hide_render:
                    raise ValueError(f'F{f} 无法测量已声明的人物接触')
                gaps.append(round(distance, 7))
            row[field] = gaps
    finally:
        scene.frame_set(original, subframe=sub)


def _identity(motion, f, cast, poses):
    """Only recover a pre-floor match when its sole displacement is vertical."""
    actors = {track: a for a, track in cast.items()}
    for a, (track, origin) in motion.reach_pairs.get(f, {}).items():
        if a in cast or track in actors:
            continue
        dx, dy, dz = poses[a][8, :3, 3] - origin
        if (motion.links[a].ground.get('source') == 'explicit' and math.hypot(dx, dy) <= .05
                and .01 < dz < .72 * motion.geometry[a][1]):
            actors[track] = a
    return actors


def _goals(motion, shot, poses, matrices, pairs, locked, occupied):
    goals = defaultdict(dict)
    for f in sorted(motion.reaches.keys() & poses.keys()):
        row = motion.shot_rows[f - shot['start']]
        identities = _identity(motion, f, pairs[f], poses[f])
        points = direct_poses(row, motion.size)
        people = {p['id']: p for p in row['people'] if p['id'] in points}
        for (s, side), (t, other, part) in motion.reaches.get(f, {}).items():
            if any(key not in identities or key not in points for key in (s, t)):
                continue
            a, b, j, k = identities[s], identities[t], _ARM[side], _ARM[other]
            if (a == b or any(hand in locked or hand in occupied.get(f, ()) for hand in ((a, j), (b, k)))
                    or any(motion.links[key].held for key in (a, b))):
                continue
            observations = []
            for key, name, arm in ((s, a, j), (t, b, k)):
                p = poses[f][name]
                shoulders = {CHAINS[n][0]: tuple(_pixels(matrices[f], p[n, :3, 3])) for n in (4, 6)}
                if p[9, 2, 3] <= p[8, 2, 3] or _reversed(people[key], shoulders, motion.size, arm):
                    break
                observations.append([np.asarray(points[key][tag][:2]) if tag in points[key] else None
                                     for tag in CHAINS[arm]])
            if len(observations) != 2:
                continue
            source, target = observations
            if any(v is None for v in source):
                continue
            where = _landmark(source[2], target, part)
            if where is not None:
                goals[a, j, b, k, row.get('shot'), s, t][f] = source, target, where
    return goals


def _options(points, matrix, elbow, wrist, prior, strength):
    alternatives = []
    delta = fit_limb(*points, tuple(elbow), tuple(wrist), matrix, previous=prior,
                     limit_deg=52., alternatives=alternatives)
    for option in (delta, *alternatives, .6 * delta, .3 * delta):
        if option.any():
            yield strength * option


def _grip_options(ob, part, points, scale, matrix, limit):
    from mathutils import Vector
    from support_ik import _choices

    shoulder, _, tip = points
    surface = _surface(ob, part, tip, matrix)
    if surface is None or not .012 * scale < math.dist(tip, surface) < .24 * scale:
        return
    reach = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    for query in (tip, shoulder, .5 * (tip + matrix.translation[:])):
        contact = _surface(ob, part, query, matrix)
        if contact is None:
            continue
        if np.linalg.norm(shoulder - contact) > reach + .045 * scale:
            continue
        # Grazing contacts need clearance for the finite width of the cap.
        # With a near-parallel pair a retreat along the upper arm alone can
        # still send the elbow through the receiving arm.
        for anchor in (shoulder, tip, points[1]):
            direction = anchor - contact
            distance = np.linalg.norm(direction)
            if distance < .001 * scale:
                continue
            for pad in (.003, .016, .032, .044, .052, .058):
                goal = contact + direction * (pad * scale / distance)
                for angles in _choices(*map(Vector, (*points, goal))):
                    if np.linalg.norm(angles, axis=1).max() <= math.radians(limit):
                        yield angles


def _choose(pose, j, ref, matrix, observations, relative, prior, weight, clear):
    """Keep the original elbow/wrist solution unless the new joint fit improves it."""
    _, elbow, wrist = observations
    chain = _chain(pose, j, ref)
    baseline = _pixels(matrix, chain)
    objective = wrist if relative is None else .45 * wrist + .55 * relative
    choices = list(_options(chain, matrix, elbow, objective, prior, weight))
    if not choices:
        return
    angles = np.zeros((1 + len(choices), 8, 3))
    angles[1:, j:j + 2] = choices
    candidates = moved(pose, angles)
    fore = candidates[:, j + 1]
    tips = fore[:, :3, 3] + fore[:, :3, :3] @ ref
    image = _pixels(matrix, tips)
    err = np.linalg.norm(image - wrist, axis=1)
    elbow_error = np.linalg.norm(_pixels(matrix, fore[:, :3, 3]) - elbow, axis=1)
    length = max(1., np.linalg.norm(np.diff(baseline, axis=0), axis=1).sum())
    cost = err**2 + .65 * elbow_error**2 + (.09 * length)**2 * np.sum(angles**2, axis=(1, 2))
    valid = (err <= err[0] + .04 * length) & (elbow_error <= elbow_error[0] + .25 * length)
    if relative is not None:
        offset = np.linalg.norm(image - relative, axis=1)
        cost += 1.4 * offset**2
        valid &= offset <= offset[0] + 1.
    if prior is not None:
        cost += (.22 * length)**2 * np.sum((angles[:, j:j + 2] - prior)**2, axis=(1, 2))
    valid &= np.isfinite(cost) & (cost + 1. < cost[0])
    for index in np.argsort(np.where(valid, cost, np.inf)):
        if not valid[index]:
            break
        if clear(candidates[index]):
            return angles[index, j:j + 2], candidates[index]


def _fade(values, f, start, end):
    # Ease a correction in/out at a missing observation. An actual shot
    # boundary needs no blend into an unrelated shot.
    for d in (1, 2):
        if any(n not in values and start <= n <= end for n in (f - d, f + d)):
            return d * .38
    return 1.


def reserve(shot, occupied):
    """Keep the ordinary 2D wrist solver from pulling an authored grip apart."""
    for row in shot.get('reaches', []):
        for f in range(row['start'], row['end'] + 1):
            occupied.setdefault(f, set()).update(((row['actor'], _ARM[row['side']]),
                                                 (row['target'], _ARM[row['target_side']])))


def fit_reaches(motion, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support):
    from contact_solver import _bake
    from contact_support import _sample
    from support_handoff import _clear

    if not motion.reaches:
        return set()
    goals = _goals(motion, shot, poses, matrices, pairs, locked, occupied)
    changes = defaultdict(dict)
    start, end = shot['start'], shot['end']
    for (a, j, b, k, _, _, _), values in goals.items():
        for f, (source, target, (l, r, t, offset)) in values.items():
            if f - 1 not in values and f + 1 not in values:
                continue
            # Refine the receiving arm first so the other wrist follows the
            # final projected segment. Never infer a 3D grasp from proximity.
            matrix, world = matrices[f], poses[f]
            for name, arm, observed in ((b, k, target), (a, j, source)):
                if (any(q is None for q in observed) or
                        (f in changes[name] and changes[name][f][arm:arm + 2].any())):
                    continue
                i = f - start
                if name not in support:
                    links = motion.links[name]
                    parts = dict(joints[name], root=objects[name])
                    support[name] = _sample(scene, parts, links, start, end, False), links.solids
                floor = support[name][0].floor[i]
                if world[name][arm, 2, 3] - floor < .3:
                    continue
                relative = None
                if name == a:
                    guide = _pixels(matrix, _chain(world[b], k, motion.refs[b][k]))
                    relative = guide[l] + t * (guide[r] - guide[l]) + offset
                prior = changes[name].get(f - 1) if f - 1 in values else None
                if prior is not None:
                    prior = prior[arm:arm + 2]
                fade = _fade(values, f, start, end)

                def safe(trial):
                    return _clear((name, arm), {**world, name: trial}, motion.geometry, support, i)

                choice = _choose(world[name], arm, motion.refs[name][arm], matrix, observed, relative,
                                 prior, fade, safe)
                if choice:
                    delta, world[name] = choice
                    changes[name].setdefault(f, np.zeros((8, 3)))[arm:arm + 2] = delta
                    motion.changes[objects[name].name]['reach_' + TAGS[arm][-1]].append(f)
    for name, keys in changes.items():
        if keys:
            _bake(scene, joints[name], keys, start, end)
    return {objects[a].name for a, keys in changes.items() if keys}


def _touch(pose, j, cap, target, part, transform, scale, prior, clear, guide=None):
    """A declared touch may survive a missing detection. Never move either root."""
    old = _gap(cap, pose[j + 1], target, part, transform)
    if not .008 * scale < old < .24 * scale:
        return
    tip = cap[0]
    chain = _chain(pose, j, tip)
    options = list(_grip_options(target, part, chain, scale, transform, 92 if guide else 45))
    if not options:
        return
    angles = np.zeros((len(options), 8, 3))
    angles[:, j:j + 2] = options
    candidates = moved(pose, angles)
    fore = candidates[:, j + 1]
    tips = fore[:, :3, 3] + fore[:, :3, :3] @ tip
    normal = np.cross(*np.diff(chain, axis=0))
    bends = np.cross(fore[:, :3, 3] - chain[0], tips - fore[:, :3, 3])
    cost = np.sum(angles**2, axis=(1, 2))
    if prior is not None:
        cost += .8 * np.sum((angles[:, j:j + 2] - prior)**2, axis=(1, 2))
    if guide:
        matrix, ref, goal = guide
        wrists = fore[:, :3, 3] + fore[:, :3, :3] @ ref
        screen = _pixels(matrix, np.stack((fore[:, :3, 3], wrists), axis=1))
        span = max(1., np.linalg.norm(np.diff(goal, axis=0), axis=1).sum())
        cost += np.sum(((screen - goal[1:]) / (.25 * span))**2, axis=(1, 2))
        cost[~np.isfinite(cost)] = math.inf
    for i, point in enumerate(tips):
        hit = _surface(target, part, point, transform)
        gap = math.dist(point, hit) if hit is not None else math.inf
        if gap > .07 * scale or bends[i] @ normal < 0:
            cost[i] = math.inf
        else:
            cost[i] += (gap / (.08 * scale))**2
    best, score = None, math.inf
    for i in np.argsort(cost, kind='stable'):
        if cost[i] >= score:
            break
        if clear(candidates[i]):
            gap = _gap(cap, fore[i], target, part, transform)
            value = cost[i] + (gap / (.012 * scale))**2
            if gap < min(.035 * scale, old - .002 * scale) and value < score:
                best, score = i, value
    if best is not None:
        return angles[best, j:j + 2], candidates[best]


def touch_guides(motion, shot, poses, matrices, pairs, locked, occupied):
    """Reserve joint solving of both arms for unambiguous, corroborated contacts."""
    guides = {}
    motion.touch_edges = {}
    for row in shot.get('reaches', []):
        a, j = row['actor'], _ARM[row['side']]
        b, k = row['target'], _ARM[row['target_side']]
        hands = {(a, j), (b, k)}
        if locked & hands or any(motion.links[name].held for name in (a, b)):
            continue
        seen = defaultdict(dict)
        for f in range(row['start'], row['end'] + 1):
            if (f not in poses or hands.intersection(occupied.get(f, ()))
                    or a not in pairs[f] or b not in pairs[f]):
                continue
            r = motion.shot_rows[f - shot['start']]
            points = direct_poses(r, motion.size)
            observations = []
            for name, arm in ((a, j), (b, k)):
                key = pairs[f][name]
                landmarks = points.get(key, {})
                if any(tag not in landmarks for tag in CHAINS[arm]):
                    break
                pose = poses[f][name]
                shoulders = {CHAINS[n][0]: tuple(_pixels(matrices[f], pose[n, :3, 3])) for n in (4, 6)}
                person = next(p for p in r['people'] if p['id'] == key)
                if pose[9, 2, 3] <= pose[8, 2, 3] or _reversed(person, shoulders, motion.size, arm):
                    break
                observations.append(np.array([landmarks[tag][:2] for tag in CHAINS[arm]]))
            if len(observations) == 2:
                seen[r.get('shot'), pairs[f][a], pairs[f][b]][f] = (matrices[f], *observations)
        for group in seen.values():
            for f, guide in group.items():
                if f - 1 in group or f + 1 in group:
                    guides[f, a, j] = guide
    if not guides:
        return guides
    _edge_samples(motion, shot, matrices, pairs, occupied, guides)
    return guides


def _edge_samples(motion, shot, matrices, pairs, occupied, guides):
    # Transition only inside the same source shot and identity. Stop at a new
    # declaration, an occupied hand or a frame with a missing elbow.
    blocked = {}
    reserve(shot, blocked)
    for row in shot['reaches']:
        a, j = row['actor'], _ARM[row['side']]
        for edge, step in ((row['start'], -1), (row['end'], 1)):
            if (edge, a, j) not in guides:
                continue
            for name, arm in ((a, j), (row['target'], _ARM[row['target_side']])):
                track = pairs[edge][name]
                cut = motion.shot_rows[edge - shot['start']].get('shot')
                previous = None
                weak = 0
                for d in range(1, 10):
                    f = edge + d * step
                    if (pairs.get(f, {}).get(name) != track or (name, arm) in occupied.get(f, ())
                            or (name, arm) in blocked.get(f, ())):
                        break
                    r = motion.shot_rows[f - shot['start']]
                    if r.get('shot') != cut:
                        break
                    points = direct_poses(r, motion.size).get(track, {})
                    shoulder, elbow, wrist = CHAINS[arm]
                    if shoulder not in points:
                        break
                    if elbow not in points:
                        person = next(p for p in r['people'] if p['id'] == track)
                        e, w = (_observed(person, tag, motion.size, .55) for tag in (elbow, wrist))
                        if not e or not w or previous is None or weak >= 2:
                            break
                        direction = np.subtract(w, e)
                        if np.linalg.norm(direction - previous) > .4 * np.linalg.norm(previous):
                            break
                        observations = [points[shoulder][:2], e, w]
                        weak += 1
                    else:
                        observations = [points[tag][:2] for tag in (shoulder, elbow, wrist) if tag in points]
                        weak = 0
                    previous = np.subtract(observations[2], observations[1]) if len(observations) == 3 else None
                    motion.touch_edges.setdefault((edge, name, arm, step), {})[f] = matrices[f], observations


def _receivers(pose, k, ref, matrix, goal, prior):
    """Find plausible elbow depths with the same projected wrist and fixed bone lengths."""
    from support_gesture import _trials

    points = _chain(pose, k, ref)
    options = _trials(points, matrix, *goal[1:])
    angles = np.zeros((len(options) + 1, 8, 3))
    angles[1:, k:k + 2] = options
    poses = moved(pose, angles)
    fore = poses[:, k + 1]
    ends = fore[:, :3, 3] + fore[:, :3, :3] @ ref
    screen = _pixels(matrix, np.stack((fore[:, :3, 3], ends), axis=1))
    span = max(1., np.linalg.norm(np.diff(goal, axis=0), axis=1).sum())
    cost = np.sum(((screen - goal[1:]) / span)**2, axis=(1, 2))
    cost += .016 * np.sum(angles**2, axis=(1, 2))
    if prior is not None:
        cost += .02 * np.sum((angles[:, k:k + 2] - prior)**2, axis=(1, 2))
    valid = np.isfinite(cost) & (cost <= cost[0]) & (np.linalg.norm(angles, axis=2).max(1) <= math.radians(100))
    for i in np.argsort(np.where(valid, cost, np.inf), kind='stable')[:56]:
        if not valid[i] or not i:
            break
        yield angles[i, k:k + 2], poses[i]


def _transitions(scene, start, joints, motion, support, changes):
    """Damp a discontinuity at the contact boundary without moving protected frames."""
    from contact_solver import _pose
    from support_handoff import _clear

    for (edge, a, j, _), frames in motion.touch_edges.items():
        first = changes.get(a, {}).get(edge)
        if first is None or not first[j:j + 2].any():
            continue
        source = first[j:j + 2]
        scene.frame_set(edge)
        ref = motion.refs[a][j]
        pose = moved(_pose(joints[a]), first)[0]
        points = _chain(pose, j, ref)
        previous = points[1:] - points[0]
        history = source
        for f, (matrix, observations) in frames.items():
            i = f - start
            existing = changes[a].get(f)
            if (support[a][0].bottom[TAGS[j + 1]][i] < .05 or
                    existing is not None and existing[j:j + 2].any()):
                break
            scene.frame_set(f)
            world = {b: _pose(parts) for b, parts in joints.items()}
            for b, keys in changes.items():
                if f in keys:
                    world[b] = moved(world[b], keys[f])[0]
            weight = .5 + .5 * math.cos(math.pi * abs(f - edge) / (len(frames) + 1))
            options = list(np.linspace(0., weight, 6)[:, None, None] * source)
            observed = np.array(observations)
            if len(observed) == 3:
                fade = min(1., (len(frames) - abs(f - edge) + 1) / 4)
                options.extend(fade * delta for delta, _ in _receivers(world[a], j, ref, matrix, observed, history))
            angles = np.zeros((len(options), 8, 3))
            angles[:, j:j + 2] = options
            poses = moved(world[a], angles)
            points = np.stack([_chain(p, j, ref) for p in poses])
            relative = points[:, 1:] - points[:, :1]
            screen = _pixels(matrix, points[:, 1:len(observed)])
            error = np.linalg.norm(screen - observed[1:], axis=(1, 2)) / min(motion.size)
            step = np.linalg.norm(relative - previous, axis=(1, 2)) / motion.geometry[a][1]
            turn = np.sum(angles**2, axis=(1, 2))
            cost = error**2 + .24 * step**2 + (.001 + (1 - weight)**4 * .025) * turn
            for index in np.argsort(cost):
                if index == 0 or not cost[index] < cost[0]:
                    break
                if (error[index] <= error[0] + .02 and step[index] < step[0]
                        and _clear((a, j), {**world, a: poses[index]}, motion.geometry, support, i)):
                    history = angles[index, j:j + 2]
                    changes[a].setdefault(f, np.zeros((8, 3)))[j:j + 2] = history
                    previous = relative[index]
                    break
            if f not in changes[a] or not changes[a][f][j:j + 2].any():
                break


def fit_declared(scene, shot, objects, joints, motion=None):
    """Fit only explicitly timed contacts, using final cast positions and actual mesh caps."""
    from contact_solver import _bake, _geometry, _pose
    from contact_support import _links, _sample
    from mathutils import Matrix
    from support_handoff import _clear, _editable

    start, end = shot['start'], shot['end']
    geometry = motion.geometry if motion else {a: _geometry(parts) for a, parts in joints.items()}
    guides = getattr(motion, 'touch_guides', {})
    receiving = {r['target'] for r in shot['reaches']} if guides else set()
    reserved = {(f, row['actor'], _ARM[row['side']]) for row in shot['reaches']
                for f in range(row['start'], row['end'] + 1)}
    schedule, support, changes = defaultdict(list), {}, defaultdict(dict)
    for row in shot['reaches']:
        a, j = row['actor'], _ARM[row['side']]
        upper, fore = (joints[a][TAGS[n]] for n in (j, j + 1))
        if (set(upper.children_recursive) != {fore} or any(not _editable(ob) or any(ob.lock_rotation)
                or ob.rotation_mode != 'QUATERNION' for ob in (upper, fore))):
            continue
        if a not in support:
            parts = dict(joints[a], root=objects[a])
            links = _links(parts, objects, shot.get('support'))
            support[a] = _sample(scene, parts, links, start, end, False), links.solids
        cap = _cap(fore)
        for f in range(row['start'], row['end'] + 1):
            schedule[f].append((a, j, row, cap))
    for b in receiving.difference(support):
        parts = dict(joints[b], root=objects[b])
        links = motion.links[b]
        support[b] = _sample(scene, parts, links, start, end, False), links.solids
    for f, entries in sorted(schedule.items()):
        scene.frame_set(f)
        world = {a: _pose(parts) for a, parts in joints.items()}
        protected = set()
        for a, j, row, cap in entries:
            b, k, part = row['target'], _ARM[row['target_side']], row['part']
            # Do not displace an endpoint already used by another contact.
            guide = guides.get((f, a, j))
            if ((b, k) in protected or (f, b, k) in reserved or
                    guide and support[b][0].bottom[TAGS[k + 1]][f - start] <= .025):
                guide = None
            protected.add((b, k))
            track = support[a][0]
            if ((a, j) in protected or track.bottom[TAGS[j + 1]][f - start] <= .025
                    or world[a][9, 2, 3] <= world[a][8, 2, 3]):
                continue
            previous = changes[a].get(f - 1) if f > row['start'] else None
            prior = previous[j:j + 2] if previous is not None else None
            index = k + int(part in ('forearm', 'wrist'))
            target = joints[b][TAGS[index]]

            def solve(receiver, arm_guide):
                def clear(trial):
                    return _clear((a, j), {**world, a: trial, b: receiver}, geometry, support, f - start)

                return _touch(world[a], j, cap, target, part, Matrix(receiver[index]), geometry[a][1],
                              prior, clear, arm_guide)

            choice = None
            if guide and _gap(cap, world[a][j + 1], target, part, Matrix(world[b][index])) > .01:
                matrix, source, goal = guide
                receiver = changes[b].get(f - 1) if f > row['start'] else None
                history = receiver[k:k + 2] if receiver is not None else None
                attempts = 0
                for angles, trial in _receivers(world[b], k, motion.refs[b][k], matrix, goal, history):
                    if not _clear((b, k), {**world, b: trial}, geometry, support, f - start, pending=(a, j)):
                        continue
                    choice = solve(trial, (matrix, motion.refs[a][j], source))
                    if choice:
                        world[b] = trial
                        changes[b].setdefault(f, np.zeros((8, 3)))[k:k + 2] = angles
                        break
                    attempts += 1
                    if attempts >= 3:
                        break
            if not choice:
                choice = solve(world[b], None)
            if choice:
                delta, world[a] = choice
                changes[a].setdefault(f, np.zeros((8, 3)))[j:j + 2] = delta
    if guides:
        _transitions(scene, start, joints, motion, support, changes)
    for a, keys in changes.items():
        if keys:
            _bake(scene, joints[a], keys, start, end)
    return {objects[a].name: sorted(keys) for a, keys in changes.items() if keys}
