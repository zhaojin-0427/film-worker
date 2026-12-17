"""Write a complete rigid L3 balance take and verify Blender's interpolated poses."""
import numpy as np
from mathutils import Matrix

if __package__:
    from .contact_cast import _contacts, _movable
    from .contact_math import TAGS, contacts
    from .contact_solver import _pose
    from .motion_anchor import _head, dual_arm, lateral_offset
    from .rig_checks import PARENT
    from .support_cartwheel import _low
    from .support_handoff import _curves, _editable, _world
else:
    from contact_cast import _contacts, _movable
    from contact_math import TAGS, contacts
    from contact_solver import _pose
    from motion_anchor import _head, dual_arm, lateral_offset
    from rig_checks import PARENT
    from support_cartwheel import _low
    from support_handoff import _curves, _editable, _world


_STEPS = 24


def _linear(ob, path, size):
    curves = sorted((c for c in _curves(ob) if c.data_path == path), key=lambda c: c.array_index)
    if ([c.array_index for c in curves] == list(range(size)) and all(
            c.keyframe_points and not (c.group and (c.group.lock or c.group.mute))
            and all(p.interpolation == 'LINEAR' and not p.co.x % 1 for p in c.keyframe_points) for c in curves)):
        return curves


def _channels(actor):
    root = actor['root']
    if not _movable(actor) or any(root.lock_location):
        return
    channels = {}
    for tag, parent in PARENT.items():
        ob = actor[tag]
        if (ob.parent != actor.get(parent) or ob.parent_type != 'OBJECT' or not _editable(ob)
                or ob.rotation_mode != 'QUATERNION' or any(ob.lock_rotation) or ob.lock_rotation_w):
            return
        paths = {'rotation_quaternion': 4}
        if tag == 'root':
            paths['location'] = 3
        action = ob.animation_data
        if (not action or action.action_influence != 1. or action.action_blend_type != 'REPLACE'
                or any(c.data_path not in paths and c.data_path in ('location', 'scale', 'delta_location',
                       'delta_scale', 'delta_rotation_euler', 'delta_rotation_quaternion') for c in _curves(ob))):
            return
        for path, size in paths.items():
            curves = _linear(ob, path, size)
            if not curves:
                return
            channels[tag if path == 'rotation_quaternion' else 'location'] = curves
    return channels


def _write(actor, channels, frames, keys, axes, saved):
    offset = np.asarray(actor['torso'].location)
    previous = {tag: ob.rotation_quaternion.copy() for tag, ob in actor.items()}
    samples = {c: {} for curves in channels.values() for c in curves}
    for f in frames:
        pose = keys[f]
        world = {tag: Matrix(p[:3, :3]).to_quaternion() for tag, p in zip(TAGS, pose)}
        world['root'] = Matrix(axes[f]).to_quaternion()
        values = {'location': pose[8, :3, 3] - axes[f] @ offset}
        for tag, parent in PARENT.items():
            q = world[parent].inverted() @ world[tag] if parent else world[tag]
            q.make_compatible(previous[tag])
            previous[tag] = values[tag] = q
        for tag, curves in channels.items():
            for c, value in zip(curves, values[tag]):
                samples[c][f] = value
    _commit(samples, saved)


def _commit(samples, saved):
    # Leave original points in place to preserve key types and selection on rollback.
    for curve, values in samples.items():
        points = curve.keyframe_points
        saved[curve] = {p.co.x: p.co.y for p in points}
        for p in points:
            if p.co.x in values:
                p.co.y = values.pop(p.co.x)
        for f, value in values.items():
            points.insert(f, value, options={'FAST'}).interpolation = 'LINEAR'
        curve.update()


def _camera_track(scene, camera, movers, joints, frames, anchors, saved):
    """Write the shot camera and freely screen-keyed roots as one transaction."""
    lens = _linear(camera.data, 'lens', 1)
    animation = camera.data.animation_data
    motion = camera.animation_data
    if (not lens or not motion or not motion.action or camera.data.users != 1
            or camera.data.type != 'PERSP' or camera.data.shift_x
            or camera.data.shift_y or animation.drivers or animation.nla_tracks
            or motion.drivers or motion.nla_tracks or camera.constraints or lens[0].modifiers
            or lens[0].lock or lens[0].mute or camera.children):
        raise ValueError('Camera optics are constrained')
    # Blender may store object and lens channels in two slots of one action.
    shared = motion.action == animation.action
    if (shared and motion.action_slot_handle == animation.action_slot_handle
            or any(track.action.users != 1 + shared for track in (motion, animation))):
        raise ValueError('Camera action has external users')
    tracks = {}
    centers = {ob: joints[name]['torso'] for name, ob in movers.items()}
    for ob in [camera, *movers.values()]:
        location = _linear(ob, 'location', 3)
        rotation = _linear(ob, 'rotation_quaternion', 4)
        if (not location or not rotation or ob.parent or (ob != camera and not _editable(ob))
                or any(c.lock or c.mute or c.modifiers for c in location + rotation) or any(ob.lock_location)
                or ob.rotation_mode != 'QUATERNION' or any(ob.lock_rotation) or ob.lock_rotation_w):
            raise ValueError('Constrained transform in camera calibration')
        tracks[ob] = location + rotation
    samples = {c: {} for curves in tracks.values() for c in curves}
    samples[lens[0]] = {}
    previous = {}
    for f in frames:
        scene.frame_set(f)
        turn, shift, zoom, depth = anchors.transforms[f]
        samples[lens[0]][f] = camera.data.lens * (1 + zoom)
        for ob, curves in tracks.items():
            position = turn @ np.asarray(ob.location) + shift
            q = Matrix(turn).to_quaternion() @ ob.rotation_quaternion.normalized()
            q.make_compatible(previous.get(ob, ob.rotation_quaternion))
            previous[ob] = q
            if ob == camera:
                position += np.asarray(q.to_matrix())[:, 2] * depth * zoom
            else:
                hip = np.asarray(centers[ob].matrix_world)[:3, 3]
                position += turn @ lateral_offset(np.asarray(camera.matrix_world), hip, zoom, depth)
            for curve, value in zip(curves, (*position, *q)):
                samples[curve][f] = value
    _commit(samples, saved)
    return {name: tracks[ob][2] for name, ob in movers.items()}


def _rollback(saved):
    for curve, original in saved.items():
        points = curve.keyframe_points
        for i in reversed(range(len(points))):
            p = points[i]
            if p.co.x in original:
                p.co.y = original[p.co.x]
            else:
                points.remove(p, fast=True)
        curve.update()


def _overlap(scene, parts, shapes, scale, floor, channels, anchors):
    # Interpolating a folded arm in local space can separate the two supports.
    # Close the chain before fitting the root path, using the same rigid IK.
    samples = []
    j = anchors.j
    for tick in range(anchors.head_on * _STEPS, anchors.last_hand * _STEPS, 4):
        f, sub = divmod(tick, _STEPS)
        if not sub:
            continue
        scene.frame_set(f, subframe=sub / _STEPS)
        pose = _pose(parts)
        low = _low(pose, shapes, floor)
        offset = _head(pose, anchors.center) + anchors.delta(pose, f) - anchors.head
        if np.linalg.norm(offset) < .00015 and abs(low[j + 1] - low[9]) < .0002:
            continue
        pose[:, 2, 3] += .0005 - low[9]
        pose = dual_arm(pose, anchors, shapes, scale, floor)
        if pose is None:
            raise ValueError('Dual support out of reach')
        for i, parent in ((j, 8), (j + 1, j)):
            tag = TAGS[i]
            q = Matrix(pose[parent, :3, :3].T @ pose[i, :3, :3]).to_quaternion()
            q.make_compatible(parts[tag].rotation_quaternion)
            samples.extend((c, tick / _STEPS, v) for c, v in zip(channels[tag], q))
    for curve, t, value in samples:
        curve.keyframe_points.insert(t, value, options={'FAST'}).interpolation = 'LINEAR'
    for curve in {c for c, _, _ in samples}:
        curve.update()


def _sparse(curve, f, path):
    pending = [(0, _STEPS)]
    samples = {}
    while pending:
        left, right = pending.pop()
        line = np.linspace(path[left], path[right], right - left + 1)
        error = np.abs(path[left:right + 1] - line)
        if error.max() <= .0002:
            continue
        i = left + int(error.argmax())
        t = f + i / _STEPS
        samples[t] = curve.evaluate(t) + path[i]
        pending.extend(((left, i), (i, right)))
    for t, value in sorted(samples.items()):
        curve.keyframe_points.insert(t, value, options={'FAST'}).interpolation = 'LINEAR'
    if samples:
        curve.update()


def _bridge(scene, parts, shapes, scale, floor, location, frames, anchors, floors):
    # Sample before writing any keys. Retain just the bends needed to follow
    # each component of the support path within 0.2 mm.
    for f in frames[:-1]:
        delta = np.zeros((3, _STEPS + 1))
        lifts = {c: np.zeros(_STEPS + 1) for c in floors}
        for i in range(1, _STEPS):
            scene.frame_set(f, subframe=i / _STEPS)
            pose = _pose(parts)
            delta[2, i] = .0005 - _low(pose, shapes, floor).min()
            if anchors:
                delta[:2, i] = anchors.delta(pose, f + i / _STEPS)
            for c, (limbs, meshes, ground) in floors.items():
                gap = _low(_pose(limbs), meshes, ground).min()
                if gap < 0:
                    lifts[c][i] = .0003 - gap
        if not np.abs(delta).max() <= .10 * scale:
            raise ValueError('Support path exceeds the correction range')
        for curve, path in lifts.items():
            if not path.max() <= .025 * scale:
                raise ValueError('Mover lost floor contact')
            _sparse(curve, f, path)
        for curve, path in zip(location, delta):
            _sparse(curve, f, path)


def _foot_holds(parts, shapes, scale, floor, frames, keys, foot_tips):
    """Only a grounded, stationary distal cap at both ends establishes a hold."""
    holds = {}
    for j in (0, 2):
        if j not in foot_tips:
            continue
        i, tip = j + 1, foot_tips[j]
        mesh = parts[TAGS[i]].data
        cap = list(max(mesh.polygons, key=lambda p: p.center.length_squared).vertices)
        vertices = shapes[i].vertices[cap]
        previous = None
        for f in frames:
            m = keys[f][i]
            gap = (vertices @ m[2, :3]).min() + m[2, 3] - floor
            xy = m[:2, :3] @ tip + m[:2, 3] if gap <= .002 * scale else None
            if previous is not None and xy is not None and np.linalg.norm(xy - previous) <= .0004 * scale:
                holds.setdefault(f - 1, []).append((i, tip, cap, previous, xy))
            previous = xy
    return holds


def _verify(scene, joints, a, geometry, root, floor, frames, keys, axes, support, anchors, movers, grounds,
            foot_tips=None):
    shapes, scale = geometry[a]
    holds = _foot_holds(joints[a], shapes, scale, floor, frames, keys, foot_tips) if foot_tips else {}
    if support:
        palm = support.j + 1
        mesh = joints[a][TAGS[palm]].data
        cap = list(max(mesh.polygons, key=lambda p: p.center.length_squared).vertices)
    for tick in range(frames[0] * _STEPS, frames[-1] * _STEPS + 1):
        f, sub = divmod(tick, _STEPS)
        scene.frame_set(f, subframe=sub / _STEPS)
        t = tick / _STEPS
        pose = _pose(joints[a])
        if not sub:
            errors = np.abs(pose - keys[f]).max(axis=(1, 2))
            turn = np.abs(np.asarray(root.matrix_world)[:3, :3] - axes[f]).max()
            errors = np.append(errors, turn)
            if not errors.max() <= 1e-5:
                i = int(errors.argmax())
                return dict(kind='pose', frame=f, tag=(*TAGS, 'root')[i], error=float(errors[i]))
        world = _world(shapes, pose, range(len(TAGS)))
        gap = world[1][:, 2] - floor
        if not -1e-5 <= gap.min() <= .004:
            return dict(kind='ground', frame=t, tag=TAGS[gap.argmin()], gap_m=float(gap.min()))
        if sub:
            for i, tip, sole, left, right in holds.get(f, ()):
                xy = pose[i, :2, :3] @ tip + pose[i, :2, 3]
                drift = np.linalg.norm(xy - (left + (right - left) * (sub / _STEPS)))
                height = world[0][i][sole, 2].min() - floor
                if not (drift <= .001 * scale and height <= .002 * scale):
                    return dict(kind='foot', frame=t, tag=TAGS[i], drift_m=float(drift), gap_m=float(height))
        if support:
            # An unrelated foot or elbow on the floor cannot stand in for the load-bearing part.
            if t <= support.release - 1 and world[0][palm][cap, 2].min() - floor > .012 * scale:
                return dict(kind='palm', frame=t)
            if t >= support.release and gap[9] > .004 * scale:
                return dict(kind='head', frame=t)
        if anchors:
            if np.linalg.norm(anchors.delta(pose, t)) > .0004 * scale:
                return dict(kind='horizontal', frame=t)
            if t >= anchors.head_on and (gap[9] > .002 * scale or
                    np.linalg.norm(_head(pose, anchors.center) - anchors.head) > .001 * scale):
                return dict(kind='overlap', frame=t)
        hits = contacts(shapes, pose, .0001 * scale)
        if hits:
            (i, j), depth = max(hits.items(), key=lambda item: item[1])
            return dict(kind='self', frame=t, parts=[TAGS[i], TAGS[j]], depth_m=depth)
        cast = {a: world}
        for b, parts in joints.items():
            if b != a:
                cast[b] = _world(geometry[b][0], _pose(parts), range(len(TAGS)))
                if b in grounds and cast[b][1][:, 2].min() < grounds[b] - .0001:
                    return dict(kind='ground', frame=t, other=b)
        for x, y, i, j, depth, _ in _contacts(cast):
            if x == a or x in movers or y in movers:
                return dict(kind='cast', frame=t, other=y, parts=[TAGS[i], TAGS[j]], depth_m=float(depth))


def _invalid(frames, keys, axes, floor):
    if not frames or not np.isfinite(floor):
        return dict(kind='range', frame=frames.start)
    for f in frames:
        if f not in keys or f not in axes:
            return dict(kind='range', frame=f)
        if (keys[f].shape != (len(TAGS), 4, 4) or axes[f].shape != (3, 3)
                or not np.isfinite(keys[f]).all() or not np.isfinite(axes[f]).all()):
            return dict(kind='input', frame=f)
    extra = (keys.keys() | axes.keys()) - set(frames)
    if extra:
        return dict(kind='range', frame=min(extra))


def bake(scene, shot, joints, a, geometry, root, floor, keys, axes, *, support=None, trace=None,
         anchors=None, camera=None, movers=None, grounds=None, foot_tips=None) -> bool:
    """Commit only a complete, clear shot. Restore sparse channels and playhead on failure."""
    current, sub = scene.frame_current, scene.frame_subframe
    saved = {}
    try:
        frames = range(shot['start'], shot['end'] + 1)
        parts = joints[a]
        actor = dict(parts, root=root)
        channels = _channels(actor)
        failure = _invalid(frames, keys, axes, floor)
        if not channels:
            failure = dict(kind='channels', frame=frames.start)
        if not failure:
            scene.frame_set(frames.start)
            _write(actor, channels, frames, keys, axes, saved)
            floors = {}
            if anchors:
                heights = _camera_track(scene, camera, movers or {}, joints, frames, anchors, saved)
                floors = {heights[b]: (joints[b], geometry[b][0], z) for b, z in (grounds or {}).items()}
                _overlap(scene, parts, *geometry[a], floor, channels, anchors)
            _bridge(scene, parts, *geometry[a], floor, channels['location'], frames, anchors, floors)
            failure = _verify(scene, joints, a, geometry, root, floor, frames, keys, axes, support,
                              anchors, movers or {}, grounds or {}, foot_tips)
            if not failure:
                saved.clear()
                return True
    except Exception as exc:
        failure = dict(kind='error', frame=scene.frame_current + scene.frame_subframe, error=repr(exc))
    finally:
        _rollback(saved)
        scene.frame_set(current, subframe=sub)
    if isinstance(trace, list):
        trace.append(failure)
    return False
