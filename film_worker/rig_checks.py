"""Shared L3 skeleton and report checks for Blender, the worker and offline verification."""
import json
import re


PARENT = {"root": None, "torso": "root", "head": "torso"}
for side in ("L", "R"):
    PARENT.update({f"upper_arm.{side}": "torso", f"forearm.{side}": f"upper_arm.{side}",
                   f"thigh.{side}": "root", f"shin.{side}": f"thigh.{side}"})
TOLERANCE = 0.0001
SNAPSHOT = "meta/actor-geometry.json"


def validate_rig(report, frames, snapshot=None):
    """Match the reopened scene's report against the original, unbound body meshes."""
    if (not isinstance(report, dict) or report.get("verified") is not True
            or type(frames) is not int or frames < 1 or not isinstance(report.get("actors"), list)):
        raise ValueError("骨骼报告未通过全片验证")
    actors = report["actors"]
    counts = dict(frames=frames, armatures=len(actors), bones_per_actor=len(PARENT),
                  bones_checked=len(PARENT) * len(actors))
    checked = report.get("objects_checked")
    if (any(type(report.get(key)) is not int or report[key] != value for key, value in counts.items())
            or type(checked) is not int or checked < counts["bones_checked"]):
        raise ValueError("骨骼报告帧数、人物数或逐骨检查数量不符")
    error, tolerance = report.get("max_matrix_error"), report.get("tolerance")
    if (type(error) not in (int, float) or type(tolerance) not in (int, float)
            or not 0 <= error <= tolerance <= TOLERANCE or tolerance == 0):
        raise ValueError("骨骼驱动的世界矩阵误差或容差无效")

    appearance = None
    if snapshot is not None:
        if not isinstance(snapshot, dict):
            raise ValueError("原工程人物快照无效")
        # Older projects saved the mesh dictionary directly, before appearance was tracked.
        geometry = snapshot.get("geometry", snapshot)
        appearance = snapshot.get("appearance")
        if (not isinstance(geometry, dict) or len(geometry) != len(actors) * (len(PARENT) - 1)
                or ("schema_version" in snapshot and snapshot["schema_version"] != 2)
                or (appearance is not None and (not isinstance(appearance, dict) or appearance.keys() != geometry.keys()))):
            raise ValueError("原工程人体分段与交付人物数量不符")
    elif not actors:
        raise ValueError("缺少证明原工程无 L3 人物的快照")

    used = set()
    for actor in actors:
        if (not isinstance(actor, dict) or type(actor.get("bones")) is not int or actor["bones"] != len(PARENT)
                or not isinstance(actor.get("parts"), dict) or actor["parts"].keys() != PARENT.keys()
                or actor.get("name") != actor["parts"]["root"]):
            raise ValueError("每个 L3 人物必须具备固定的 11 根骨骼")
        parts = actor["parts"]
        for name in (actor.get("armature"), *parts.values()):
            if not isinstance(name, str) or not name.strip() or name in used:
                raise ValueError("人物、骨架或分段名称缺失或重复")
            used.add(name)
        for tag, parent in PARENT.items():
            if parent is None:
                continue
            name = parts[tag]
            if snapshot is not None and name not in geometry:
                raise ValueError(f"原工程人物快照中缺少 {name}")
            # Blender duplicates a shot by suffixing each object, e.g. 'A · torso.001' belongs to 'A.001'.
            base, sep, joint = name.rpartition(" · ")
            label = re.sub(r"\.\d{3,}$", "", joint)
            if sep and label in PARENT and label != tag:
                raise ValueError(f"人体分段 {name} 未绑定至对应骨骼")
            if appearance is not None:
                row = appearance[name]
                if not isinstance(row, list) or not row or row[0] != parts[parent]:
                    raise ValueError(f"人体分段 {name} 与原工程人物层级不符")
            elif not sep or label != tag or base + joint[len(label):] != parts["root"]:
                raise ValueError(f"无法确认人体分段 {name} 所属的 L3 人物")


def delivery_rig(folder, report, entries):
    """Version 1 shipped the rig report alone. Version 2 pins the independent cast snapshot too."""
    version = report.get("schema_version")
    if type(version) is not int or version not in (1, 2, 3) or (version >= 2 and SNAPSHOT not in entries):
        raise ValueError("交付版本无效或缺少原工程人物快照")
    if not (folder / "model_3d/scene.blend").stat().st_size:
        raise ValueError("交付工程为空")
    timeline = json.loads((folder / "meta/timeline.json").read_bytes())
    if (not isinstance(timeline, dict) or not isinstance(timeline.get("pts"), list)
            or len(timeline["pts"]) != report.get("frame_count")
            or timeline.get("source_sha256") != report.get("source_sha256")):
        raise ValueError("交付人物骨架与原片时间线不符")
    rig = json.loads((folder / "meta/rig.json").read_bytes())
    snapshot = json.loads((folder / SNAPSHOT).read_bytes()) if SNAPSHOT in entries else None
    if SNAPSHOT in entries and not isinstance(snapshot, dict):
        raise ValueError("原工程人物快照无效")
    validate_rig(rig, report.get("frame_count"), snapshot)
    return rig
