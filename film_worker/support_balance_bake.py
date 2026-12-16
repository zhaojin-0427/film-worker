"""Write a complete rigid L3 balance take and verify Blender's interpolated poses."""
import numpy as np
from mathutils import Matrix

if __package__:
    from .contact_cast import _contacts, _movable
    from .contact_math import TAGS, contacts
    from .contact_solver import _pose
    from .rig_checks import PARENT
    from .support_cartwheel import _low
    from .support_handoff import _curves, _editable, _world
else:
    from contact_cast import _contacts, _movable
    from contact_math import TAGS, contacts
    from contact_solver import _pose
    from rig_checks import PARENT
    from support_cartwheel import _low
    from support_handoff import _curves, _editable, _world


_STEPS = 24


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
        for path, size in paths.items():
            curves = sorted((c for c in _curves(ob) if c.data_path == path), key=lambda c: c.array_index)
            if ([c.array_index for c in curves] != list(range(size))
                    or any(not c.keyframe_points or any(p.interpolation != 'LINEAR' or p.co.x % 1
                           for p in c.keyframe_points) for c in curves)):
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


def _bridge(scene, parts, shapes, scale, floor, height, frames):
    # Sample the actual rotating meshes before adding any height keys. Keep only
    # the bends needed to follow their lower envelope within 0.2 mm.
    for f in frames[:-1]:
        delta = np.zeros(_STEPS + 1)
        for i in range(1, _STEPS):
            scene.frame_set(f, subframe=i / _STEPS)
            delta[i] = .0005 - _low(_pose(parts), shapes, floor).min()
            if not abs(delta[i]) <= .10 * scale:
                raise ValueError('Support path exceeds the height correction range')
        pending = [(0, _STEPS)]
        samples = {}
        while pending:
            left, right = pending.pop()
            line = np.linspace(delta[left], delta[right], right - left + 1)
            error = np.abs(delta[left:right + 1] - line)
            if error.max() <= .0002:
                continue
            i = left + int(error.argmax())
            t = f + i / _STEPS
            samples[t] = height.evaluate(t) + delta[i]
            pending.extend(((left, i), (i, right)))
        for t, value in sorted(samples.items()):
            height.keyframe_points.insert(t, value, options={'FAST'}).interpolation = 'LINEAR'
        if samples:
            height.update()


def _verify(scene, joints, a, geometry, root, floor, frames, keys, axes, support):
    shapes, scale = geometry[a]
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
        if support:
            # An unrelated foot or elbow on the floor cannot stand in for the load-bearing part.
            if t <= support.release - 1 and world[0][palm][cap, 2].min() - floor > .012 * scale:
                return dict(kind='palm', frame=t)
            if t >= support.release and gap[9] > .004 * scale:
                return dict(kind='head', frame=t)
        hits = contacts(shapes, pose, .0001 * scale)
        if hits:
            (i, j), depth = max(hits.items(), key=lambda item: item[1])
            return dict(kind='self', frame=t, parts=[TAGS[i], TAGS[j]], depth_m=depth)
        for b, parts in joints.items():
            if b != a:
                other = _world(geometry[b][0], _pose(parts), range(len(TAGS)))
                hit = next(_contacts({a: world, b: other}), None)
                if hit:
                    _, _, i, j, depth, _ = hit
                    return dict(kind='cast', frame=t, other=b, parts=[TAGS[i], TAGS[j]], depth_m=float(depth))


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


def bake(scene, shot, joints, a, geometry, root, floor, keys, axes, *, support=None, trace=None) -> bool:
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
            _bridge(scene, parts, *geometry[a], floor, channels['location'][2], frames)
            failure = _verify(scene, joints, a, geometry, root, floor, frames, keys, axes, support)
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
