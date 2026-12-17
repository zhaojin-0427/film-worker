"""Keep the cast on the same source picture as a calibrated support and camera."""
from itertools import groupby, pairwise

import numpy as np

_STEPS = 24


def _same(a, b, limit):
    if (not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray) or a.shape != b.shape
            or a.ndim != 2 or min(a.shape) < 5 or a.dtype != np.uint8 or b.dtype != np.uint8):
        return False
    delta = np.abs(a.astype(np.int16) - b)
    # A small moving hand can be invisible in the full-frame mean. Allow
    # compression noise, but require texture and check local differences too.
    return (delta.max() <= 15 and delta.mean() <= limit and a.std() >= 8
            and np.lib.stride_tricks.sliding_window_view(delta, (5, 5)).sum((2, 3)).max() <= 100)


def _holds(rows, locks):
    """Short runs corroborated by the actual camera and the entire supported pose."""
    repeats = []
    for prev, row in pairwise(rows):
        f = row['frame']
        if (row.get('shot') is not None and row.get('shot') == prev.get('shot')
                and not prev.get('excluded') and not row.get('excluded') and f == prev['frame'] + 1
                and f in locks and f - 1 in locks and np.max(np.abs(locks[f] - locks[f - 1])) <= 1e-5
                and _same(prev.get('luma'), row.get('luma'), .4)):
            repeats.append(f)
    planes = {r['frame']: r.get('luma') for r in rows}
    runs = {}
    for _, group in groupby(enumerate(repeats), lambda item: item[1] - item[0]):
        frames = [f for _, f in group]
        first = frames[0] - 1
        # Compare with the first picture as well. Never keep a prefix of a slow drift.
        if len(frames) <= 4 and all(_same(planes[first], planes[f], .5) for f in frames[1:]):
            runs[first] = frames[-1]
    return runs


def _view(camera):
    return np.r_[np.asarray(camera.matrix_world).ravel(), camera.data.lens, camera.data.shift_x, camera.data.shift_y]


def _samples(curve, runs, end):
    values, changed = {}, set()
    times = [p.co.x for p in curve.keyframe_points]
    for first, last in runs.items():
        value = curve.evaluate(first)
        inside = [t for t in times if first < t < last]
        if all(curve.evaluate(t) == value for t in (*inside, last)):
            continue
        # Keep raw quaternion components, including their length between sparse keys.
        # Flatten fractional detours only inside the hold, not the outgoing arc.
        values.update(dict.fromkeys((first, *inside, last), value))
        if last < end:
            values[last + 1] = curve.evaluate(last + 1)
        changed.update(range(first + 1, last + 1))
    return values, changed


def _plan(motion, shot, objects, joints, lead, runs, planted, fixed):
    from contact_cast import _movable
    from rig_checks import PARENT
    from support_handoff import _curves, _editable

    samples, changes, heights = {}, {}, {}
    for a, parts in joints.items():
        root = objects[a]
        fit = motion.changes.get(root.name, {})
        mover = fit.get('camera_fit')
        arms = {tag + side for key, side in (('left_wrist', 'L'), ('right_wrist', 'R'))
                if fit.get(key) for tag in ('upper_arm.', 'forearm.')}
        if a == lead or not (mover or arms):
            continue
        actor, links = dict(parts, root=root), motion.links[a]
        if (root.name in fixed or (mover and planted.get(root.name)) or links.held or links.solids or links.shoes
                or links.ground.get('source') != 'explicit' or not _movable(actor)):
            return
        changed = set()
        for tag, ob in actor.items():
            if not mover and tag not in arms:
                continue
            if (not _editable(ob) or ob.parent != actor.get(PARENT[tag]) or ob.parent_type != 'OBJECT'
                    or ob.rotation_mode != 'QUATERNION' or any(ob.lock_rotation) or ob.lock_rotation_w
                    or (ob == root and any(ob.lock_location))):
                return
            for c in _curves(ob):
                if c.data_path in ('hide_viewport', 'hide_render'):
                    continue
                if (not (c.data_path == 'rotation_quaternion' or ob == root and c.data_path == 'location')
                        or not c.keyframe_points or any(p.interpolation != 'LINEAR' for p in c.keyframe_points)):
                    return
                if c.data_path == 'location' and c.array_index == 2:
                    heights[a] = c
                values, frames = _samples(c, runs, shot['end'])
                if values:
                    samples[c] = values
                    changed.update(frames)
        if changed:
            changes[a] = sorted(changed)
    return samples, changes, heights


def _floor_keys(curve, times, gap, scale):
    # The old path can have off-grid corrections of its own. Keep those knots
    # and both guards, then add just the bends missing from the revised path.
    z = np.array([curve.evaluate(t) for t in times])
    z[1:-1] += .0003 * scale - gap[1:-1]
    keep = np.isin(times, [p.co.x for p in curve.keyframe_points])
    keep[[0, -1]] = True
    while not keep.all():
        error = np.abs(z - np.interp(times, times[keep], z[keep]))
        if error.max() <= .00015 * scale:
            break
        keep[error.argmax()] = True
    return dict(zip(times[keep].tolist(), z[keep].tolist()))


def _ground(motion, scene, joints, runs, changes, heights, end):
    """Recompute only the outgoing interpolation between two grounded poses."""
    from contact_solver import _pose
    from support_cartwheel import _low

    samples = {}
    for a, curve in heights.items():
        shapes, scale = motion.geometry[a]
        for f in runs.values():
            if f >= end or f not in changes.get(a, ()):
                continue
            times = {float(np.float32(f + i / _STEPS)) for i in range(_STEPS + 1)}
            times.update(p.co.x for p in curve.keyframe_points if f < p.co.x < f + 1)
            times = np.array(sorted(times))
            gap = np.empty(len(times))
            for i, t in enumerate(times):
                scene.frame_set(int(t), subframe=t % 1)
                low = _low(_pose(joints[a]), shapes, motion.links[a].ground['z'])
                gap[i] = min(low[1], low[3])
            if gap[[0, -1]].max() > .001 * scale or -1e-5 <= gap.min() <= gap.max() <= .0006 * scale:
                continue
            if not np.abs(gap).max() <= .025 * scale:
                return
            samples.setdefault(curve, {}).update(_floor_keys(curve, times, gap, scale))
    return samples


def _verify(motion, scene, joints, camera, runs, changes, poses, views):
    from contact_cast import _contacts
    from contact_math import TAGS, contacts
    from contact_solver import _pose
    from support_handoff import _world

    # Include the transition back into motion, and sample between the new height keys.
    steps = 2 * _STEPS
    for first, last in runs.items():
        stop = min(last + 1, max(poses))
        for tick in range(first * steps, stop * steps + 1):
            f, sub = divmod(tick, steps)
            scene.frame_set(f, subframe=sub / steps)
            reference = first if tick <= last * steps else stop if f == stop else None
            if reference is not None and not np.max(np.abs(_view(camera) - views[reference])) <= 1e-5:
                return False
            cast = {}
            for a, parts in joints.items():
                pose = _pose(parts)
                if reference is not None and not np.max(np.abs(pose - poses[reference][a])) <= 1e-5:
                    return False
                shapes, scale = motion.geometry[a]
                cast[a] = _world(shapes, pose, range(len(TAGS)))
                if a in changes and (cast[a][1][:, 2].min() < motion.links[a].ground['z'] - 1e-5
                                     or contacts(shapes, pose, .0001 * scale)):
                    return False
            if next(_contacts(cast), None):
                return False
    return True


def sync_cast(motion, scene, shot, objects, joints, camera, planted, fixed):
    """Use a locked hand-to-head take as the clock. Commit all followers together."""
    leads = [a for a in joints if (fit := motion.changes.get(objects[a].name, {})).get('anchor_head')
             and (fit.get('anchor_L') or fit.get('anchor_R'))]
    if len(leads) != 1 or shot.get('handoffs') or shot.get('reaches'):
        return set()
    from contact_solver import _pose
    from support_balance_bake import _commit, _rollback

    lead, = leads
    current, sub = scene.frame_current, scene.frame_subframe
    saved, outgoing = {}, {}
    try:
        poses, views, locks = {}, {}, {}
        for f in range(shot['start'], shot['end'] + 1):
            scene.frame_set(f)
            poses[f] = {a: _pose(parts) for a, parts in joints.items()}
            views[f] = _view(camera)
            locks[f] = np.r_[views[f], poses[f][lead].ravel()]
        runs = _holds(motion.shot_rows, locks)
        if not runs:
            return set()
        plan = _plan(motion, shot, objects, joints, lead, runs, planted, fixed)
        if not plan:
            return set()
        samples, changes, heights = plan
        if not samples:
            return set()
        _commit(samples, saved)
        ground = _ground(motion, scene, joints, runs, changes, heights, shot['end'])
        if ground is None:
            return set()
        _commit(ground, outgoing)
        if not _verify(motion, scene, joints, camera, runs, changes, poses, views):
            return set()
        for a, frames in changes.items():
            motion.changes[objects[a].name]['cast_hold'] = frames
        outgoing.clear()
        saved.clear()
        return {objects[a].name for a in changes}
    finally:
        _rollback(outgoing)
        _rollback(saved)
        scene.frame_set(current, subframe=sub)
