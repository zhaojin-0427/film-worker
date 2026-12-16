"""Export an approved L3 scene with editable rigid-body FK armatures inside Blender."""
import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from artifact_staging import staging_directory
from rig_checks import PARENT, TOLERANCE


TRANSFORMS = {"location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale",
              "delta_location", "delta_rotation_quaternion", "delta_rotation_euler", "delta_scale"}
GUIDE = """L3 人物骨骼编辑

停在要修改的镜头，选中该镜头人物的「骨架」对象，切换到姿态模式。
移动或旋转 root 调整人物整体位置、朝向。torso 控制躯干，head 控制头部。
upper_arm 和 forearm 控制上臂、前臂，thigh 和 shin 控制大腿、小腿。
.L 和 .R 分别代表人物自身的左侧、右侧。转动上臂时，前臂和挂接道具会一起跟随。
在修改帧为选中骨骼插入旋转关键帧，移动 root 后也插入位置关键帧。
动画保存在骨架的动作中。原始十段网格按骨骼刚性绑定，保留了各自的材质和镜头显隐轨道。
"""


def find_actors(scene):
    parts = {}
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        tag = re.sub(r"\.\d{3,}$", "", obj.data.name.removeprefix("L3 "))
        if obj.get("movie_actor_body") and tag not in PARENT:
            tag = re.sub(r"\.\d{3,}$", "", obj.name.rsplit(" · ", 1)[-1])
        if not obj.get("movie_actor_body") and not obj.data.name.startswith("L3 "):
            continue
        if obj.parent_type == "BONE":
            raise ValueError(f"{obj.name} 已绑定外部骨架，不能作为未绑定的 L3 工程交付")
        if tag in PARENT and tag != "root":
            parts[obj] = tag
        else:
            raise ValueError(f"无法识别 L3 人体分段 {obj.name}")

    actors = {}
    for obj, tag in parts.items():
        root = obj.parent
        while root in parts:
            root = root.parent
        if root is None or root.type != "EMPTY":
            raise ValueError(f"{obj.name} 缺少 L3 人物根节点")
        actor = actors.setdefault(root.name, {"root": root})
        if tag in actor:
            raise ValueError(f"{root.name} 存在重复分段 {tag}")
        actor[tag] = obj
    for name, actor in actors.items():
        if actor.keys() != PARENT.keys() or any(actor[tag].parent != actor[parent]
                                                for tag, parent in PARENT.items() if parent):
            raise ValueError(f"{name} 的 L3 十段骨骼层级不完整")
    return actors


def channel_bags(animation):
    if animation and animation.action:
        for layer in animation.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if bag.slot_handle == animation.action_slot_handle:
                        yield bag


def nla_clips(strips):
    for strip in strips:
        if strip.type == "CLIP":
            yield strip
        elif strip.type == "META":
            yield from nla_clips(strip.strips)


def remove_baked_transforms(obj):
    animation = obj.animation_data
    if not animation:
        return
    for driver in list(animation.drivers):
        if driver.data_path in TRANSFORMS:
            animation.drivers.remove(driver)

    # The sampled pose already includes both the active action and NLA layers.
    clips = (clip for track in animation.nla_tracks for clip in nla_clips(track.strips))
    for source in (animation, *clips):
        if not any(curve.data_path in TRANSFORMS for bag in channel_bags(source) for curve in bag.fcurves):
            continue
        if source.action.users > 1:
            slot = source.action_slot_handle
            source.action = source.action.copy()
            source.action_slot_handle = slot
        for bag in channel_bags(source):
            for curve in list(bag.fcurves):
                if curve.data_path in TRANSFORMS:
                    bag.fcurves.remove(curve)


@contextmanager
def evaluate_hidden(scene):
    # Inactive shots otherwise expose stale matrices from the last visible frame.
    muted, hidden = [], []
    try:
        for obj in scene.objects:
            for bag in channel_bags(obj.animation_data):
                for curve in bag.fcurves:
                    if curve.data_path == "hide_viewport" and not curve.mute:
                        curve.mute = True
                        muted.append(curve)
            if obj.hide_viewport:
                hidden.append(obj)
                obj.hide_viewport = False
        yield
    finally:
        for obj in hidden:
            obj.hide_viewport = True
        for curve in muted:
            curve.mute = False


def fractional_keys(obj, frames, prop):
    """Read active, authored keys on one transform property in the scene range."""
    for bag in channel_bags(obj.animation_data):
        for curve in bag.fcurves:
            if curve.data_path != prop or curve.mute or not curve.keyframe_points:
                continue
            coords = np.empty((len(curve.keyframe_points), 2), dtype=np.float32)
            curve.keyframe_points.foreach_get("co", coords.ravel())
            x = coords[:, 0]
            for time in x[(x > frames.start) & (x < frames.stop - 1) & (x != np.floor(x))].tolist():
                yield time, curve.array_index


def fractional_rotations(obj, frames):
    prop = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        obj.rotation_mode, "rotation_euler")
    return {time for time, _ in fractional_keys(obj, frames, prop)}


class RotationSamples:
    """Sparse rotation and root translation keys share a world-matrix check per object and time."""

    def __init__(self, actors, frames):
        times = defaultdict(list)
        self.anchors = defaultdict(set)
        self.local = {}
        self.locations = defaultdict(dict)
        self.location_count = 0
        self.weights = defaultdict(dict)
        for actor in actors.values():
            for tag, obj in actor.items():
                rotations = fractional_rotations(obj, frames)
                if rotations:
                    self.local[obj] = dict.fromkeys(rotations)
                locations = set()
                if tag == "root":
                    for time, axis in fractional_keys(obj, frames, "location"):
                        locations.add(time)
                        self.locations[obj].setdefault(axis, {})[time] = None
                    self.location_count += len(locations)
                for time in rotations | locations:
                    times[time].append(obj.name)
                    # Normalizing an interpolated quaternion at each whole frame
                    # changes the motion between keys. Preserve its length on
                    # the enclosing samples up to the root, without adding keys
                    # to ancestor bones at the child's fractional times.
                    joint = tag
                    while joint:
                        part = actor[joint]
                        if part.rotation_mode == "QUATERNION":
                            self.anchors[math.floor(time)].add(part)
                            self.anchors[math.ceil(time)].add(part)
                        joint = PARENT[joint]
        self.schedule = dict(sorted(times.items()))

    def record(self, scene, reference):
        for time, names in self.schedule.items():
            scene.frame_set(math.floor(time), subframe=time % 1)
            for name in names:
                obj = scene.objects[name]
                local = local_matrix(obj)
                if time in self.local.get(obj, {}):
                    self.local[obj][time] = local.copy()
                    if obj.rotation_mode == "QUATERNION":
                        self.weights[obj][time] = obj.rotation_quaternion.magnitude
                # The root bone starts at the origin with the rig's local axes.
                for axis, keys in self.locations.get(obj, {}).items():
                    if time in keys:
                        keys[time] = local[axis][3]
                reference.write(np.ascontiguousarray(obj.matrix_world, dtype=np.float32))


def local_matrix(obj):
    return obj.matrix_local if obj.constraints else obj.matrix_parent_inverse @ obj.matrix_basis


def sample(scene, actors, frames, reference, rotations=None):
    objects = list(scene.objects)
    matrices = np.empty((len(objects), 4, 4), dtype=np.float32)
    tracks = {obj: np.empty((len(frames), 4, 4), dtype=np.float32)
              for actor in actors.values() for obj in actor.values()}
    with evaluate_hidden(scene):
        for index, frame in enumerate(frames):
            scene.frame_set(frame)
            scene.objects.foreach_get("matrix_world", matrices.ravel())
            reference.write(matrices)
            for obj, track in tracks.items():
                track[index] = local_matrix(obj)
            if rotations:
                for obj in rotations.anchors.get(frame, ()):
                    rotations.weights[obj][frame] = obj.rotation_quaternion.magnitude
        if rotations:
            rotations.record(scene, reference)
    return tracks, [obj.name for obj in objects]


def make_rig(actor, tracks):
    root = actor["root"]
    data = bpy.data.armatures.new(f"{root.name} · 骨架")
    rig = bpy.data.objects.new(data.name, data)
    for collection in root.users_collection:
        collection.objects.link(rig)
    rig.parent = root.parent
    rig.show_in_front = True
    rig["l3_actor"] = root.name
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    offsets = {tag: Vector(tracks[obj][0, :3, 3]) if tag != "root" else Vector() for tag, obj in actor.items()}
    pivots = {}
    for tag, parent in PARENT.items():
        bone = data.edit_bones.new(tag)
        pivots[tag] = offsets[tag] + pivots[parent] if parent else Vector()
        bone.head = pivots[tag]
        if parent:
            bone.parent = data.edit_bones[parent]
        if tag == "root":
            direction = Vector((0, max(0.1, offsets["torso"].length * 0.32), 0))
        elif tag == "torso":
            direction = offsets["head"]
        elif tag.startswith(("upper_arm.", "thigh.")):
            direction = offsets[next(child for child in PARENT if PARENT[child] == tag)]
        else:
            # Distal bones point into the corresponding rigid mesh in its bind pose.
            bounds = [Vector(point) for point in actor[tag].bound_box]
            direction = sum(bounds, Vector()).normalized()
            direction *= max(direction.dot(point) for point in bounds)
        bone.tail = bone.head + (direction if direction.length > 1e-5 else Vector((0, 0, 0.15)))
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.animation_data_create().action = bpy.data.actions.new(f"{root.name} · 11骨动作")
    return rig, offsets


def key_track(rig, path, group, start, values, times=None, locations=None):
    # Keep the endpoints of flat runs so inactive shots do not fill the editor with redundant keys.
    change = np.any(np.abs(np.diff(values, axis=0)) > 1e-7, axis=1)
    keep = np.r_[True, change] | np.r_[change, True]
    if times is not None:
        keep |= times != np.floor(times)
    indices = np.flatnonzero(keep)
    positions = indices + start if times is None else times[indices]
    for axis in range(values.shape[1]):
        coords = np.column_stack((positions, values[indices, axis]))
        if locations and axis in locations:
            # A brief excursion on a flat track needs both enclosing integer keys.
            extra = locations[axis].copy()
            for time, value in locations[axis].items():
                for frame in (math.floor(time), math.ceil(time)):
                    index = frame - start
                    if not keep[index] and values[index, axis] != value:
                        extra[frame] = values[index, axis]
            coords = np.vstack((coords, list(extra.items())))
        curve = rig.animation_data.action.fcurve_ensure_for_datablock(rig, path, index=axis, group_name=group)
        curve.keyframe_points.add(len(coords))
        curve.keyframe_points.foreach_set("co", coords.astype(np.float32).ravel())
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"
        curve.update()


def bind_part(rig, obj, tag, offset, track, start, rotations=None):
    bone = rig.data.bones[tag]
    orientation = bone.matrix_local.to_3x3().to_4x4()
    # A pose matrix uses the bone's local axes. Blender bone parenting attaches
    # at its tail, while the original mesh origin is at the joint (bone head).
    from_parent = orientation.inverted() @ Matrix.Translation(-offset)
    times = None
    extra = rotations.local.get(obj) if rotations else None
    if extra:
        times = np.sort(np.r_[np.arange(start, start + len(track)), list(extra)])
        whole = times == np.floor(times)
        merged = np.empty((len(times), 4, 4), dtype=track.dtype)
        merged[whole] = track
        merged[~whole] = [extra[t] for t in times[~whole]]
        track = merged
    poses = np.empty((len(track), 10), dtype=np.float32)
    previous = None
    for index, local in enumerate(track):
        position, rotation, scale = (from_parent @ Matrix(local) @ orientation).decompose()
        if previous is not None:
            rotation.make_compatible(previous)
        previous = rotation
        poses[index] = (*position, *rotation, *scale)
    if rotations:
        for time, weight in rotations.weights.get(obj, {}).items():
            index = time - start if times is None else np.searchsorted(times, time)
            if weight > 1e-7:
                poses[index, 3:7] *= weight
    pose = rig.pose.bones[tag]
    pose.rotation_mode = "QUATERNION"
    for prop, values, default in (("location", poses[:, :3], 0), ("rotation_quaternion", poses[:, 3:7], None),
                                  ("scale", poses[:, 7:], 1)):
        if times is not None and prop != "rotation_quaternion":
            values = values[whole]
        if default is None or (prop == "location" and tag == "root") or np.max(np.abs(values - default)) > 1e-6:
            locations = rotations.locations.get(obj) if rotations and prop == "location" else None
            key_track(rig, pose.path_from_id(prop), tag, start, values,
                      times if prop == "rotation_quaternion" else None, locations)

    remove_baked_transforms(obj)
    obj.constraints.clear()
    obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", tag
    obj.matrix_parent_inverse = (orientation @ Matrix.Translation((0, bone.length, 0))).inverted()
    obj.delta_location = obj.delta_rotation_euler = (0, 0, 0)
    obj.delta_rotation_quaternion = (1, 0, 0, 0)
    obj.delta_scale = (1, 1, 1)
    obj.matrix_basis = Matrix.Identity(4)


def bind_actor(actor, tracks, frames, rotations=None):
    rig, offsets = make_rig(actor, tracks)
    for tag in PARENT:
        obj = actor[tag]
        bind_part(rig, obj, tag, offsets[tag], tracks[obj], frames.start, rotations)
    for bag in channel_bags(actor["torso"].animation_data):
        for curve in bag.fcurves:
            if curve.data_path == "hide_viewport" and not curve.mute:
                for point in curve.keyframe_points:
                    rig.hide_viewport = bool(point.co.y)
                    rig.keyframe_insert(data_path="hide_viewport", frame=point.co.x)
    return {"name": actor["root"].name, "armature": rig.name, "bones": len(rig.data.bones),
            "parts": {tag: obj.name for tag, obj in actor.items()}}


def verify(scene, actors, frames, names, reference, subframes=None):
    lookup = {obj.name: index for index, obj in enumerate(scene.objects)}
    indices = [lookup[name] for name in names]
    expected = np.empty((len(names), 4, 4), dtype=np.float32)
    actual = np.empty((len(lookup), 4, 4), dtype=np.float32)
    reference.seek(0)
    maximum = 0.0
    with evaluate_hidden(scene):
        for frame in frames:
            scene.frame_set(frame)
            if reference.readinto(expected) != expected.nbytes:
                raise RuntimeError("原始场景的矩阵记录不完整")
            scene.objects.foreach_get("matrix_world", actual.ravel())
            error = np.abs(actual[indices] - expected)
            largest = float(error.max())
            if not largest <= TOLERANCE:
                name = names[np.argmax(error) // 16]
                raise RuntimeError(f"第 {frame} 帧 {name} 的世界矩阵误差为 {largest:.8g}")
            maximum = max(maximum, largest)

        if subframes:
            for time, parts in subframes.items():
                scene.frame_set(math.floor(time), subframe=time % 1)
                for name in parts:
                    if reference.readinto(expected[0]) != expected[0].nbytes:
                        raise RuntimeError("原始场景的子帧矩阵记录不完整")
                    largest = float(np.abs(np.asarray(scene.objects[name].matrix_world) - expected[0]).max())
                    if not largest <= TOLERANCE:
                        raise RuntimeError(f"第 {time} 帧 {name} 的世界矩阵误差为 {largest:.8g}")
                    maximum = max(maximum, largest)

        # Exercise the reloaded poses, without saving the temporary rotations.
        for actor in actors:
            rig = scene.objects[actor["armature"]]
            hierarchy = {bone.name: bone.parent.name if bone.parent else None for bone in rig.data.bones}
            if hierarchy != PARENT:
                raise RuntimeError(f"{rig.name} 的 L3 骨骼层级不完整")
            for tag, name in actor["parts"].items():
                pose = rig.pose.bones[tag]
                obj = scene.objects[name]
                before = obj.matrix_world.copy()
                original = pose.rotation_quaternion.copy()
                pose.rotation_quaternion = original @ Quaternion((0, 0, 1), 0.1)
                bpy.context.view_layer.update()
                if obj.parent != rig or obj.parent_type != "BONE" or obj.parent_bone != tag or obj.matrix_world == before:
                    raise RuntimeError(f"{name} 未跟随骨骼 {tag} 运动")
                pose.rotation_quaternion = original
                bpy.context.view_layer.update()
    return maximum


def export(output, report, *, local_palette=False):
    source = Path(bpy.data.filepath).resolve()
    if len({source, output, report}) != 3:
        raise ValueError("原始工程、交付工程、检查报告须使用不同路径")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    frames = range(scene.frame_start, scene.frame_end + 1)
    current = scene.frame_current
    actors = find_actors(scene)
    details, error = [], 0.0
    subframes = {}
    with staging_directory(output.parent, prefix=".rig-") as folder:
        candidate = folder / "scene.blend"
        if actors:
            with tempfile.TemporaryFile(dir=folder) as reference:
                rotations = RotationSamples(actors, frames)
                subframes = rotations.schedule
                rotation_count = sum(map(len, rotations.local.values()))
                location_count = rotations.location_count
                if not subframes:
                    rotations = None
                tracks, names = sample(scene, actors, frames, reference, rotations)
                details = [bind_actor(actor, tracks, frames, rotations) for actor in actors.values()]
                del tracks, rotations
                bpy.data.texts.new("骨骼编辑说明.txt").write(GUIDE)
                scene.frame_set(current)
                bpy.ops.object.select_all(action="DESELECT")
                for actor in details:
                    rig = scene.objects[actor["armature"]]
                    if not rig.hide_viewport:
                        rig.select_set(True)
                        bpy.context.view_layer.objects.active = rig
                        break
                bpy.context.preferences.filepaths.save_version = 0
                if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(candidate), compress=True, relative_remap=False):
                    raise RuntimeError("导出带骨骼的交付工程失败")
                if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(candidate), load_ui=False, use_scripts=False):
                    raise RuntimeError("无法重新打开交付工程")
                error = verify(bpy.context.scene, details, frames, names, reference, subframes)
        else:
            shutil.copyfile(source, candidate)
        if local_palette:
            from palette_check import visible_samples

            samples = visible_samples(bpy.context.scene)
            report.with_name("palette.json").write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
        result = dict(verified=True, armatures=len(details), frames=len(frames), bones_per_actor=len(PARENT),
                      objects_checked=len(names) if actors else 0, bones_checked=len(PARENT) * len(details),
                      max_matrix_error=error, tolerance=TOLERANCE, actors=details)
        if subframes:
            result.update(subframes_checked=len(subframes), subframe_rotations_checked=rotation_count)
            if location_count:
                result.update(subframe_locations_checked=location_count)
        candidate.replace(output)
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    local = args[:1] == ["--local-palette"]
    export(*(Path(path).resolve() for path in (args[1:] if local else args)), local_palette=local)
