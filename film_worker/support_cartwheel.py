"""Resolve a one-handed inversion through a foot landing and a seated finish."""
import numpy as np

if __package__:
    from .contact_math import PAIRS, TAGS, clear_poses, contacts
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .motion_tension import _person
    from .support_inversion import _anchor, _plant
    from .support_pair_touch import _lean, _write, rollback
else:
    from contact_math import PAIRS, TAGS, clear_poses, contacts
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from motion_tension import _person
    from support_inversion import _anchor, _plant
    from support_pair_touch import _lean, _write, rollback


def _low(pose, shapes, floor):
    return np.array([(s.vertices @ p[2, :3]).min() + p[2, 3] - floor for s, p in zip(shapes, pose)])


def _evidence(rows, pairs, projected, a, j, size, fps):
    """Require one track and the same load-bearing wrist on both sides of the turn."""
    first = rows[0]['frame']
    track = pairs.get(first, {}).get(a)
    if track is None or not rows[0].get('shot'):
        return
    strong, wrists, seated = [], {}, []
    h = size[1]
    for i, row in enumerate(rows):
        f = row['frame']
        if (f != first + i or row.get('shot') != rows[0]['shot'] or row.get('excluded')
                or pairs.get(f, {}).get(a) != track):
            return
        person = _person(row, track)
        if not person or _reversed(person, projected[f][a], size, j):
            return
        shoulder, elbow, wrist = (_observed(person, name, size, .45) for name in CHAINS[j])
        hip = _observed(person, CHAINS[j - 4][0], size, .45)
        if not (wrist and shoulder and hip and wrist[1] > shoulder[1] + .13 * h):
            return
        wrists[f] = wrist
        if elbow and shoulder[1] < elbow[1] < wrist[1] - .035 * h and _observed(person, CHAINS[j][2], size, .65):
            strong.append(f)
        if i == 0 and hip[1] > shoulder[1] - .10 * h:
            return
        if shoulder[1] + .11 * h < hip[1] and abs(wrist[1] - hip[1]) < .08 * h:
            seated.append(f)
        other = _observed(person, CHAINS[10 - j][2], size, .60)
        if other and abs(other[1] - wrist[1]) < .045 * h and abs(other[0] - wrist[0]) > .10 * h:
            return
    last = rows[-1]['frame']
    if (len(strong) < .55 * len(rows) or first not in strong or last not in strong
            or max(np.diff(strong), default=0) > max(2, round(.25 * fps))
            or len(seated) < 2 or seated != list(range(seated[0], last + 1))
            or np.ptp(list(wrists.values()), axis=0).max() > .24 * h):
        return
    return seated[0], wrists


def transitions(motion, shot, objects, poses, matrices, pairs, projected, planted, fps):
    """Use the existing motion samples. Normal shots require no extra Blender pass."""
    result = {}
    for a, links in motion.links.items():
        root = objects[a].name
        if (links.ground.get('source') != 'explicit' or links.shoes or links.held or links.solids
                or any(a in (r['actor'], r['target']) for r in shot.get('reaches', ()))
                or any(r['actor'] == a for r in shot.get('handoffs', ()))
                or any(k not in motion.refs[a] for k in CHAINS)):
            continue
        shapes, scale = motion.geometry[a]
        end = shot['end']
        if end not in poses:
            continue
        floor = links.ground['z']
        last = _low(poses[end][a], shapes, floor) / scale
        if not .02 < last[[0, 2, 8]].min() < .23:
            continue
        levels, first = {}, None
        for f in range(end, max(shot['start'], end - round(1.6 * fps)), -1):
            if f not in poses or f - 1 in planted[root]:
                break
            pose = poses[f][a]
            levels[f] = _low(pose, shapes, floor) / scale
            if (pose[0:4:2, 2, 3].mean() > pose[4:8:2, 2, 3].mean() + .20 * scale
                    and levels[f][[1, 3]].min() > .06 and f - 1 in poses
                    and _low(poses[f - 1][a], shapes, floor)[[1, 3]].min() < .015 * scale):
                first = f
                break
        if (first is None or len(levels) < max(6, round(.30 * fps))
                or not planted[root].isdisjoint(range(first - 1, end + 1))):
            continue
        hand = 4 if levels[first][5] < levels[first][7] else 6
        if levels[first][hand + 1] > .19 or levels[first][11 - hand] < .16:
            continue
        rows = motion.shot_rows[first - shot['start']:]
        evidence = _evidence(rows, pairs, projected, a, hand, motion.size, fps)
        if not evidence:
            continue
        seat, wrists = evidence
        landing = next((n for n in range(first + 1, seat) if levels[n][[1, 3]].min() < .04), None)
        if (landing is None or landing - first < .2 * fps or seat - landing > .30 * fps
                or sum(levels[n][hand + 1] > .03 for n in range(first, landing)) < 2):
            continue
        foot = 0 if levels[landing][1] < levels[landing][3] else 2
        if any(levels[n][foot + 1] > .14 or levels[n][3 - foot] < .10 for n in range(landing, end + 1)):
            continue
        result[a] = hand, foot, landing, seat, wrists, matrices, pairs[first][a]
    return result


def _pivot(matrices, wrists, ref, tip, floor, scale):
    height = floor + np.linalg.norm(tip - ref) + .015 * scale
    anchors = [_anchor(matrices[f], wrist, height) for f, wrist in wrists.items()]
    if any(x is None for x in anchors):
        return
    center = np.median(anchors, axis=0)
    # The wrist can roll a palm-width around the support. Do not chase the
    # tracker in depth during the occluded part of a turn.
    offsets = np.array(anchors) - center
    distances = np.linalg.norm(offsets, axis=1)
    if distances.max() > .36 * scale:
        return
    offsets /= np.maximum(1., distances[:, None] / (.043 * scale))
    return dict(zip(wrists, center + offsets))


def _bend(pose, j, tip, shapes, scale, floor, xy, swivel):
    angles, trials, ok = _plant(pose, j, tip, shapes[j + 1].vertices, xy, np.radians(swivel), floor, scale, None)
    pairs = [pair for pair in PAIRS if j in pair or j + 1 in pair]
    ok[ok] = clear_poses(shapes, trials[ok], .0002 * scale, pairs)
    return trials, np.where(ok, np.sum(angles**2, axis=(1, 2)), np.inf)


def _settle(pose, j, tip, shapes, scale, floor, goal):
    """Choose a rigid bend that grounds the palm and clears the body."""
    span = np.arange(-4, 5) * .06
    x, y, swivel = np.stack(np.meshgrid(span, span, np.arange(-60, 61, 15)), -1).reshape(-1, 3).T
    before = _chain(pose, j, tip)[2, :2]
    xy = before + np.stack((x, y), axis=-1) * scale
    trials, cost = _bend(pose, j, tip, shapes, scale, floor, xy, swivel)
    delta = goal - xy
    cost += np.sum(delta**2, axis=1) / (.15 * scale)**2
    cost[np.linalg.norm(delta, axis=1) > .25 * scale] = np.inf
    k = cost.argmin()
    if np.isfinite(cost[k]):
        trials[k, :, :2, 3] += delta[k]
        return trials[k]


def _land(keys, j, tip, shapes, scale, floor, landing, holds):
    """Find one sole centre reachable at touchdown and throughout the sit."""
    samples = {f: _chain(p, j, tip)[2, :2] for f, p in keys.items() if f >= landing and f not in holds}
    center = np.median(list(samples.values()), axis=0)
    offsets = np.arange(-6, 7) * (.03 * scale)
    goals = center + np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
    twists = np.arange(-30, 31, 10)
    xy = np.repeat(goals, len(twists), axis=0)
    swivel = np.tile(twists, len(goals))
    cost = np.zeros(len(goals))
    plan = {}
    for f, before in samples.items():
        trials, bends = _bend(keys[f], j, tip, shapes, scale, floor, xy, swivel)
        bends = bends.reshape(len(goals), -1)
        best = bends.argmin(1)
        cost += bends.min(1) + np.sum((goals - before)**2, axis=1) / (.16 * scale)**2
        if not np.isfinite(cost).any():
            return
        plan[f] = trials[np.arange(len(goals)) * len(twists) + best]
    k = cost.argmin()
    return {f: plan[holds.get(f, f)][k] if f >= landing else pose for f, pose in keys.items()}


def _solve(geometry, floor, poses, hand, foot, tips, goals, landing, seat, holds):
    shapes, scale = geometry
    holds = {f: start for f, start in holds.items() if start in poses
             and not (start < landing <= f or start < seat <= f)}
    keys = {}
    for f, original in poses.items():
        if holds.get(f) in keys:
            keys[f] = keys[holds[f]]
            continue
        pose = original.copy()
        low = _low(pose, shapes, floor)
        drop = low[hand + 1]
        if f > landing:
            supported = low[[0, 2, 8]].min()
            drop = supported if f >= seat else max(drop, min(supported, .18 * scale) * (f - landing) / (seat - landing))
        if not -.0001 * scale <= drop < .23 * scale:
            return
        pose[:, 2, 3] += .0005 * scale - drop
        if f < landing:
            pose[:, :2, 3] += goals[f] - _chain(pose, hand, tips[hand])[2, :2]
        else:
            # Once seated, keep the supporting shoulder high enough to carry
            # the load without dragging the pelvis along the floor.
            if f >= seat:
                hip = pose[8, :3, 3]
                shoulder = pose[hand, :3, 3] - hip
                length = max(1e-8, np.linalg.norm(shoulder))
                angle = np.arccos(np.clip(shoulder[2] / length, -1., 1.))
                target = np.arccos(np.clip((floor + .45 * scale - hip[2]) / length, -1., 1.))
                pose = _lean(pose, hand, hip + [0., 0., 1.], np.clip(angle - target, 0., np.radians(15)))
            pose = _settle(pose, hand, tips[hand], shapes, scale, floor, goals[f])
            if pose is None:
                return
        keys[f] = pose
    return _land(keys, foot, tips[foot], shapes, scale, floor, landing, holds)


def _root_keys(curves, poses, keys, saved):
    first, last = min(keys), max(keys)
    for curve in curves:
        frames = set(range(first - 1, last + 1))
        saved[curve] = frames, {k.co.x: k.co.y for k in curve.keyframe_points if k.co.x in frames}
        axis = curve.array_index
        values = {f: curve.evaluate(f) + (p[8, axis, 3] - poses[f][8, axis, 3]) for f, p in keys.items()}
        values[first - 1] = curve.evaluate(first - 1)
        for time, value in values.items():
            curve.keyframe_points.insert(time, value, options={'FAST'}).interpolation = 'LINEAR'
        curve.update()


def _share(scene, parts, shapes, floor, scale, saved, landing, last, tips):
    """Keep the two supports level between keys before moving the root."""
    from contact_solver import _curves, _pose
    from support_step import _write as turn

    for f in range(landing, last):
        for portion in (.5, .25, .75, .125, .375, .625, .875):
            scene.frame_set(f, subframe=portion)
            pose = _pose(parts)
            low = _low(pose, shapes, floor)
            for j, tip in tips.items():
                if low[j + 1] - low.min() < .0008 * scale:
                    continue
                target = _chain(pose, j, tip)[2, :2]
                angles, _, ok = _plant(pose, j, tip, shapes[j + 1].vertices, target[None], np.zeros(1),
                                       floor + low.min() - .0005 * scale, scale, None)
                if ok[0] and np.linalg.norm(angles[0], axis=1).max() < np.radians(10):
                    for i in (j, j + 1):
                        for curve in _curves(parts[TAGS[i]]):
                            saved[curve][0].add(f + portion)
                    turn(parts, j, f + portion, angles[0])


def _bridge(scene, parts, shapes, floor, scale, curve, saved, first, last):
    """Preserve the curved lower envelope of the actual rotating support meshes."""
    from contact_solver import _pose

    def split(left, right):
        t = (left + right) / 2
        scene.frame_set(int(t), subframe=t % 1)
        dz = .00065 * scale - _low(_pose(parts), shapes, floor).min()
        if abs(dz) < .00024 * scale and right - left <= .25:
            return True
        if abs(dz) > .10 * scale:
            return False
        if abs(dz) >= .00024 * scale:
            saved[curve][0].add(t)
            curve.keyframe_points.insert(t, curve.evaluate(t) + dz, options={'FAST'}).interpolation = 'LINEAR'
            curve.update()
        return right - left <= 1 / 16 or (split(left, t) and split(t, right))

    return all(split(f, f + 1) for f in range(first - 1, last))


def _verify(scene, joints, a, geometry, floor, first, last, hand, foot, landing, seat):
    from contact_cast import _contacts
    from contact_solver import _pose
    from support_handoff import _world

    shapes, scale = geometry[a]
    caps = {}
    for j in (hand, foot):
        mesh = joints[a][TAGS[j + 1]].data
        caps[j] = list(max(mesh.polygons, key=lambda face: face.center.length_squared).vertices)
    for tick in range((first - 1) * 32, last * 32 + 1):
        scene.frame_set(tick // 32, subframe=tick % 32 / 32)
        pose = _pose(joints[a])
        world = _world(shapes, pose, range(len(TAGS)))
        gaps = world[1][:, 2] - floor
        if (gaps.min() < -1e-5 or gaps.min() > .004 * scale or contacts(shapes, pose, .0001 * scale)
                or tick >= first * 32 and world[0][hand + 1][caps[hand], 2].min() > floor + .012 * scale
                or tick >= landing * 32 and world[0][foot + 1][caps[foot], 2].min() > floor + .04 * scale
                or tick >= seat * 32 and gaps[[0, 2, 8]].min() > .02 * scale):
            return False
        for b, parts in joints.items():
            if b != a:
                rest = _world(geometry[b][0], _pose(parts), range(len(TAGS)))
                if next(_contacts({a: world, b: rest}), None):
                    return False
    return True


def fit_cartwheel(motion, scene, shot, objects, joints, camera, planted, fixed=()):
    if not getattr(motion, 'cartwheels', None):
        return set()
    from compile_shots import object_keys
    from contact_cast import _movable
    from contact_solver import _pose
    from contact_support import _tip
    from motion_fit import _same_view
    from support_handoff import _curves, _editable
    from support_hold import empty_holds
    from support_swing import fit_swing

    changed = set()
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        for a, (hand, foot, landing, seat, wrists, matrices, _) in motion.cartwheels.items():
            first, last = min(wrists), max(wrists)
            parts, root = joints[a], objects[a]
            channels = [(8, None), (hand, 8), (hand + 1, hand), (foot, None), (foot + 1, foot)]
            bones = [parts[TAGS[i]] for i, _ in channels]
            curves = [c for c in _curves(root) if c.data_path == 'location']
            if (root.name in fixed or len(curves) != 3 or not _movable(dict(parts, root=root)) or any(root.lock_location)
                    or not _editable(root) or any(not _editable(o) or any(o.lock_rotation)
                    or o.rotation_mode != 'QUATERNION'
                    or sum(c.data_path == 'rotation_quaternion' for c in _curves(o)) != 4 for o in bones)
                    or any(p.interpolation != 'LINEAR' or p.co.x % 1 for o in [root, *bones]
                           for c in _curves(o) if c.data_path in ('location', 'rotation_quaternion')
                           for p in c.keyframe_points)):
                continue
            shapes, scale = motion.geometry[a]
            tips = {j: _tip(parts[TAGS[j + 1]]) for j in (hand, foot)}
            floor = motion.links[a].ground['z']
            goals = _pivot(matrices, wrists, motion.refs[a][hand], tips[hand], floor, scale)
            if not goals:
                continue
            entries = list(object_keys(shot['tracks'][a], shot['start'], shot['end']))
            holds = empty_holds(motion.shot_rows, entries)
            poses = {}
            for f in wrists:
                scene.frame_set(f)
                poses[f] = _pose(parts)
            # With an intentional camera move, equal screen placement need
            # not imply a repeated world pose. Keep those samples independent.
            holds = {f: h for f, h in holds.items() if h in poses and f in poses
                     and _same_view(matrices[f], matrices[h])
                     and np.allclose(poses[f][8], poses[h][8], atol=4e-6)}
            keys = _solve((shapes, scale), floor, poses, hand, foot, tips, goals, landing, seat, holds)
            if not keys:
                continue
            ref = motion.refs[a][hand]
            errors = [np.linalg.norm(_pixels(matrices[f], _chain(p, hand, ref)[2]) - wrists[f])
                      for f, p in keys.items()]
            if not np.isfinite(errors).all() or max(errors) > .10 * min(motion.size):
                continue
            saved = {}
            try:
                if not _write(scene, shot, parts, keys, channels, saved):
                    continue
                for curve, (frames, values) in saved.items():
                    saved[curve] = set(frames), values
                _root_keys(curves, poses, keys, saved)
                height = next(c for c in curves if c.array_index == 2)
                _share(scene, parts, shapes, floor, scale, saved, landing, last, tips)
                if (_bridge(scene, parts, shapes, floor, scale, height, saved, first, last)
                        and _verify(scene, joints, a, motion.geometry, floor, first, last, hand, foot, landing, seat)):
                    saved.clear()
                    motion.changes[root.name]['cartwheel_' + TAGS[hand][-1]] = list(keys)
                    changed.add(root.name)
            finally:
                rollback(saved)
        if changed:
            fit_swing(motion, scene, shot, objects, joints, camera, planted)
        return changed
    finally:
        scene.frame_set(current, subframe=sub)
