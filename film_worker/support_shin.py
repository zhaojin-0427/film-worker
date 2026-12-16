"""Clear a short shin crossing with one airborne leg after root separation failed."""
from collections import defaultdict
from itertools import groupby
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import TAGS, clear_poses, moved
    from .motion_fit import _camera, _chain, _pixels
    from .support_solids import penetration
else:
    from contact_math import TAGS, clear_poses, moved
    from motion_fit import _camera, _chain, _pixels
    from support_solids import penetration


def _runs(hits):
    # A deep arm overlap may make the whole cast window impossible to translate.
    # Group only shin pairs here. Every other mesh remains an obstacle to the leg.
    groups = defaultdict(list)
    for hit in hits:
        pair = tuple(value.rsplit(' · ', 1) for value in (hit['a'], hit['b']))
        if all(tag in ('shin.L', 'shin.R') for _, tag in pair):
            groups[tuple((name, TAGS.index(tag) - 1) for name, tag in pair)].append(hit)
    for pair, group in groups.items():
        for _, run in groupby(enumerate(group), lambda row: row[1]['frame'] - row[0]):
            rows = [hit for _, hit in run]
            if len(rows) >= 2 and any(hit['severe'] for hit in rows):
                yield pair, rows[0]['frame'], rows[-1]['frame']


def _relative_shins(first, second, shapes):
    # Remove common motion before taking swept hulls. Otherwise two actors
    # travelling together can be mistaken for a collision between frames.
    left, right = (shape.vertices @ pose[:3, :3].T + pose[:3, 3]
                   for shape, pose in zip(shapes, (first, second)))
    center = .5 * (left.mean(0) + right.mean(0))
    return left - center, right - center


def _solve(motion, leg, other, poses, matrices, eye, tip, fps):
    from support_handoff import _clear

    actor, j = leg
    target, k = other
    shapes, scale = motion.geometry[actor]
    floor = motion.links[actor].ground['z']
    ref = motion.refs[actor][j]
    shins = shapes[j + 1], motion.geometry[target][0][k + 1]
    frames = list(poses)
    middle = poses[frames[len(frames) // 2]][actor][j + 1, :3, 3]
    direction = middle - eye
    if np.linalg.norm(direction[:2]) < .1 * scale:
        return
    # Swing the hip towards or away from the camera. Let the knee compensate
    # around its own bend axis. One choice through the entire cosine envelope
    # prevents the foot flipping sides as the closest faces change.
    angles = np.arange(-12, 13)
    grid = np.meshgrid(angles, angles, [-12, -6, -1, 0, 1, 6, 12])
    swing, flex, yaw = np.radians(np.stack(grid, -1).reshape(-1, 3)).T
    yaw += np.arctan2(-direction[0], direction[1])
    forward = direction / np.linalg.norm(direction)
    hip = swing[:, None] * np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)))
    weights = np.sin(np.linspace(0., np.pi, len(frames))) ** 2
    size = min(motion.size)
    prior, keys = None, {}
    cost = np.zeros(len(swing))
    for f, weight in zip(frames, weights):
        base = poses[f][actor]
        top, knee, ankle = _chain(base, j, ref)
        upper, lower = knee - top, ankle - knee
        axis = np.cross(upper, lower)
        strength = np.linalg.norm(axis)
        # A straight or inverted leg has no reliable downward swing and pole.
        low = min((shapes[n].vertices @ base[n, 2, :3]).min() + base[n, 2, 3] for n in (j, j + 1))
        if (strength < .005 * scale**2 or upper[2] > -.1 * scale or lower[2] > -.1 * scale
                or base[9, 2, 3] < top[2] or low < floor + .03 * scale):
            return
        bend = np.arctan2(strength, upper @ lower) + flex * weight
        delta = np.zeros((len(swing), 8, 3))
        delta[:, j] = weight * hip
        delta[:, j + 1] = weight * flex[:, None] * (axis / strength)
        trial = moved(base, delta)
        shin = trial[:, j + 1]
        knees = shin[:, :3, 3]
        points = np.stack((knees, knees + shin[:, :3, :3] @ ref, knees + shin[:, :3, :3] @ tip), axis=1)
        original = np.stack((knee, ankle, knee + base[j + 1, :3, :3] @ tip))
        shift = (points - original) / scale
        image = (_pixels(matrices[f], points) - _pixels(matrices[f], original)) / size
        distance = np.linalg.norm(shift, axis=2).max(axis=1)
        error = np.linalg.norm(image, axis=2).max(axis=1)
        valid = ((bend > .02) & (bend < np.radians(155)) & (distance < .12) & (error < .008))
        if prior is not None:
            valid &= np.linalg.norm(shift - prior[0], axis=2).max(axis=1) * fps < .9
            valid &= np.linalg.norm(image - prior[1], axis=2).max(axis=1) * fps < .09
            # Keep a travelling foot moving in its authored depth direction.
            step = (original[-1] - prior[2]) @ forward
            if abs(step) * fps > .3 * scale:
                valid &= ((points[:, -1] - prior[3]) @ forward) * step >= 0.
        prior = shift, image, original[-1], points[:, -1]
        # Reject collisions against the partner's shin in bulk before checking
        # the remaining cast, self contacts and floor on the best candidates.
        pair = np.stack((shin, np.broadcast_to(poses[f][target][k + 1], shin.shape)), axis=1)
        valid &= np.isfinite(cost)
        valid[valid] = clear_poses(shins, pair[valid], .0008 * scale, [(0, 1)])
        if not valid.any():
            return
        cost = np.where(valid, np.maximum(cost, error + .04 * distance), np.inf)
        keys[f] = delta[:, j:j + 2].copy()
    support = {actor: (SimpleNamespace(floor=[floor + .02 * scale]), [])}
    for option in np.argsort(cost, kind='stable')[:32]:
        if not np.isfinite(cost[option]):
            break
        changes, previous = {}, None
        for f in frames:
            delta = np.zeros((8, 3))
            delta[j:j + 2] = keys[f][option]
            trial = moved(poses[f][actor], delta)[0]
            current = _relative_shins(trial[j + 1], poses[f][target][k + 1], shins)
            if previous is not None and penetration(*(np.vstack(pair) for pair in zip(previous, current))):
                break
            previous = current
            if f in (frames[0], frames[-1]):
                continue
            if not _clear(leg, {**poses[f], actor: trial}, motion.geometry, support, 0):
                break
            changes[f] = delta
        else:
            return cost[option], changes


def resolve_shins(scene, cast, start, end, hits, *, camera, fixed, planted, motion):
    """Preserve roots, planted intervals, attached props and unrelated contacts."""
    from contact_cast import _movable
    from contact_solver import _bake, _pose
    from contact_support import _tip
    from support_handoff import _editable

    if not camera or camera.data.type != 'PERSP' or not planted:
        return {}
    fps = scene.render.fps / scene.render.fps_base
    fade = max(3, round(.15 * fps))
    names = {link.root.name: key for key, link in motion.links.items()}
    current, subframe = scene.frame_current, scene.frame_subframe
    changes, reserved = {}, defaultdict(set)
    try:
        for pair, first, last in _runs(hits):
            lo, hi = first - fade, last + fade
            if (lo < start or hi > end or last - first > .3 * fps or
                    any(row.get('excluded') or row.get('shot') != motion.shot_rows[0].get('shot')
                        for row in motion.shot_rows[lo - start:hi - start + 1])):
                continue
            frames = range(lo, hi + 1)
            poses, matrices = {}, {}
            for f in frames:
                scene.frame_set(f)
                poses[f] = {names[name]: _pose(parts) for name, parts in cast.items()}
                matrices[f] = _camera(scene, camera, motion.size)
                if f == frames[len(frames) // 2]:
                    eye = np.array(camera.matrix_world.translation)
            best = None
            for (name, j), (other, k) in (pair, pair[::-1]):
                a = names[name]
                parts, links = cast[name], motion.links[a]
                thigh, shin = parts[TAGS[j]], parts[TAGS[j + 1]]
                if (name in fixed or name not in planted or not reserved[name, j].isdisjoint(frames)
                        or links.ground.get('source') != 'explicit' or links.held or links.shoes
                        or links.solids or j not in motion.refs[a] or not _movable(parts)
                        or not planted[name].isdisjoint(range(lo, hi)) or set(thigh.children) != {shin}
                        or shin.children or any(any(ob.lock_rotation) or not _editable(ob)
                        or ob.rotation_mode != 'QUATERNION' for ob in (thigh, shin))):
                    continue
                trial = _solve(motion, (a, j), (names[other], k), poses, matrices, eye, _tip(shin), fps)
                if trial and (best is None or trial[0] < best[0]):
                    best = trial[0], name, j, trial[1]
            if best:
                _, name, j, keys = best
                _bake(scene, cast[name], keys, start, end)
                reserved[name, j].update(keys)
                change = changes.setdefault(name, dict(corrected_numbers=[], max_shift_m=0., max_rotation_deg=0.))
                change['corrected_numbers'] = sorted(set(change['corrected_numbers']).union(keys))
                tag = TAGS[j + 1]
                change[tag] = sorted([*change.get(tag, []), *keys])
                peak = max(np.linalg.norm(value, axis=1).max() for value in keys.values())
                change['max_rotation_deg'] = max(change['max_rotation_deg'], round(float(np.degrees(peak)), 5))
        return changes
    finally:
        scene.frame_set(current, subframe=subframe)
