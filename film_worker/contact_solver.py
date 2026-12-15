"""Self-contact pass for unbound L3 actors compiled by compile_shots."""
import math

import numpy as np
from mathutils import Quaternion, Vector

if __package__:
    from .contact_math import LIMBS, TAGS, Shape, contacts, solve_run
else:
    from contact_math import LIMBS, TAGS, Shape, contacts, solve_run


def _geometry(parts):
    shapes = []
    for tag in TAGS:
        mesh = parts[tag].data
        vertices = np.array([v.co for v in mesh.vertices], dtype=float)
        if tag == "head":
            shapes.append(Shape(vertices, None, None, None))
        else:
            shapes.append(Shape.from_mesh(vertices, np.array([e.vertices for e in mesh.edges]),
                                          np.array([p.normal for p in mesh.polygons])))
    # All linear tolerances scale with the model, including custom cast heights.
    return shapes, np.ptp(shapes[TAGS.index("torso")].vertices, axis=0).max() / .5


def _pose(parts):
    return np.array([parts[tag].matrix_world for tag in TAGS], dtype=float)


def _measure_frames(scene, parts, shapes, frames, scale):
    # Evaluate Blender at every frame, including during the independent post-bake
    # check. Only the numeric depth calculation can be shared by identical poses.
    previous = None
    for frame in frames:
        scene.frame_set(frame)
        pose = _pose(parts)
        key = pose.tobytes()
        if key != previous:
            depths = contacts(shapes, pose)
            previous = key
        rows = [dict(frame=frame, a=TAGS[i], b=TAGS[j], penetration_m=round(depth, 7),
                     severe=bool(depth >= .01 * scale))
                for (i, j), depth in depths.items() if depth > .0001 * scale]
        yield frame, pose, rows


def _report(start, end, rows):
    return dict(frames=end - start + 1, contacts=rows, collision_frames=len({r["frame"] for r in rows}),
                severe_frames=len({r["frame"] for r in rows if r["severe"]}),
                max_penetration_m=max((r["penetration_m"] for r in rows), default=0.))


def audit_actor(scene, parts, start, end):
    """Measure actual world poses. No keys or object transforms are edited."""
    shapes, scale = _geometry(parts)
    current, subframe = scene.frame_current, scene.frame_subframe
    rows = []
    try:
        for _, _, issues in _measure_frames(scene, parts, shapes, range(start, end + 1), scale):
            rows.extend(issues)
        return _report(start, end, rows)
    finally:
        scene.frame_set(current, subframe=subframe)


def _curves(obj):
    animation = obj.animation_data
    if not animation or not animation.action:
        return
    for layer in animation.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if bag.slot_handle == animation.action_slot_handle:
                    yield from (curve for curve in bag.fcurves if curve.data_path == "rotation_quaternion")


def _bake(scene, parts, changes, start, end):
    # Guard both sides of each run. Blender linearly interpolates the four
    # *raw* quaternion components, which need not have unit length between keys.
    # Sample all guards before inserting anything to preserve sparse tracks.
    keys = {}
    for frame, angles in changes.items():
        for tag, vector in zip(LIMBS, angles.reshape(-1, 3)):
            if np.linalg.norm(vector) <= 1e-7:
                continue
            for f in (frame - 1, frame, frame + 1):
                if scene.frame_start <= f <= scene.frame_end:
                    keys.setdefault(f, {}).setdefault(tag, None)
            keys[frame][tag] = Vector(vector)
    affected = {name for entries in keys.values() for name in entries}
    for tag in affected:
        # Inserting into sparse Bezier curves changes neighbouring handles.
        # Sample these channels across the shot to preserve every other pose.
        for curve in _curves(parts[tag]):
            points = curve.keyframe_points
            if any(point.interpolation != "LINEAR" and points[i + 1].co.x - point.co.x > 1
                   for i, point in enumerate(points) if i + 1 < len(points)):
                for frame in range(start, end + 1):
                    keys.setdefault(frame, {}).setdefault(tag, None)
                break
    values = []
    for frame, entries in sorted(keys.items()):
        scene.frame_set(frame)
        for tag, delta in entries.items():
            obj = parts[tag]
            value = obj.rotation_quaternion.copy()
            if delta is not None:
                local_axis = obj.matrix_world.to_quaternion().inverted() @ delta
                value = value.normalized() @ Quaternion(local_axis, delta.length)
            values.append((frame, obj, value))
    for frame, obj, value in values:
        obj.rotation_quaternion = value
        obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    for tag in affected:
        for curve in _curves(parts[tag]):
            for key in curve.keyframe_points:
                if tag in keys.get(key.co.x, {}):
                    key.interpolation = "LINEAR"


def repair_actor(scene, parts, start, end, *, camera=None):
    """Correct rigid limb rotations for one actor in one inclusive shot range."""
    if any(parts[tag].parent_type == "BONE" or parts[tag].rotation_mode != "QUATERNION" for tag in LIMBS):
        raise ValueError("人体自碰撞修正需要绑定前的 L3 四元数动作")
    shapes, scale = _geometry(parts)
    current, subframe = scene.frame_current, scene.frame_subframe
    before, after, changes = [], [], {}
    runs = []
    try:
        for frame, pose, issues in _measure_frames(scene, parts, shapes, range(start, end + 1), scale):
            if not issues:
                continue
            before.extend(issues)
            cam = camera or scene.camera
            eye = np.array(cam.matrix_world.translation, dtype=float) if cam else None
            if not runs or runs[-1][-1][0] + 1 != frame:
                runs.append([])
            runs[-1].append((frame, pose, eye, issues))
        for run in runs:
            trajectory = solve_run(shapes, [(pose, eye) for _, pose, eye, _ in run], scale)
            for (frame, _, _, issues), angles in zip(run, trajectory):
                if np.linalg.norm(angles.reshape(-1, 3), axis=1).max() > 1e-7:
                    changes[frame] = angles
                else:
                    after.extend(issues)
        _bake(scene, parts, changes, start, end)
        # Verify the evaluated Blender result, not the numeric model's prediction.
        for _, _, issues in _measure_frames(scene, parts, shapes, changes, scale):
            after.extend(issues)
        after.sort(key=lambda row: row["frame"])
        peak = max((np.linalg.norm(a.reshape(-1, 3), axis=1).max() for a in changes.values()), default=0.)
        return dict(actor=parts["root"].name, start=start, end=end, frames=end - start + 1,
                    corrected_frames=len(changes), corrected_numbers=list(changes),
                    max_rotation_deg=round(math.degrees(peak), 5),
                    before=_report(start, end, before), after=_report(start, end, after))
    finally:
        scene.frame_set(current, subframe=subframe)
