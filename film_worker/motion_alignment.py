"""Compare L3 pivots in camera space to measured, unambiguous source joints."""
import hashlib
import json
import math
from collections import Counter
from statistics import median


# L3 has no separate hand or foot pivot. Using the mesh tips as wrists or ankles
# would introduce a systematic error even with an exact pose.
PIVOTS = {f"{side}_{name}": f"{part}.{suffix}"
          for side, suffix in (("left", "L"), ("right", "R"))
          for name, part in (("shoulder", "upper_arm"), ("elbow", "forearm"),
                             ("hip", "thigh"), ("knee", "shin"))}
MIN_CONFIDENCE = .60


def compare(rows, project, width, height):
    errors, measured, skipped = [], [], Counter()
    for number, row in enumerate(rows, 1):
        if row["frame"] != number:
            raise ValueError("姿态轨迹帧号不连续")
        if len(row["people"]) != 1:
            skipped["ambiguous_cast" if row["people"] else "no_detection"] += 1
            continue
        person = row["people"][0]
        points = {name: (joint["x"], joint["y"]) for name, joint in person["joints"].items()
                  if name in PIVOTS and joint["source"] == "pose" and joint["confidence"] >= MIN_CONFIDENCE
                  and 0 <= joint["x"] < width and 0 <= joint["y"] < height}
        if len(points) < 2:
            skipped["insufficient_joints"] += 1
            continue
        projected = project(number, points)
        if not projected:
            skipped["ambiguous_scene"] += 1
            continue
        if not points.keys() <= projected.keys():
            skipped["behind_camera"] += 1
            continue
        offset = {name: [round(u - x, 2) for u, x in zip(projected[name], point, strict=True)]
                  for name, point in points.items()}
        distances = [math.hypot(*delta) for delta in offset.values()]
        errors.extend(distances)
        measured.append(dict(frame=number, track=person["id"], median_px=round(median(distances), 2),
                             offset_px=offset))
    return dict(assessed_frames=len(measured), joints=len(errors), skipped=dict(skipped),
                median_px=round(median(errors), 2) if errors else None,
                p90_px=round(sorted(errors)[math.ceil(.9 * len(errors)) - 1], 2) if errors else None,
                min_confidence=MIN_CONFIDENCE, display_size=[width, height], samples=measured)


def measure(scene, timeline, folder):
    from bpy_extras.object_utils import world_to_camera_view
    from rig_delivery import find_actors

    tracks = folder / "tracks.jsonl"
    report = json.loads((folder / "report.json").read_bytes())
    with tracks.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if (report["tracks_sha256"] != sha or report["source_sha256"] != timeline["source_sha256"]
            or report["frame_count"] != len(timeline["pts"])):
        raise ValueError("原片和姿态轨迹不匹配")
    actors = find_actors(scene)
    width, height = report["width"], report["height"]

    def project(frame, points):
        scene.frame_set(frame)
        cast = [actor for actor in actors.values() if not actor["torso"].hide_render]
        if len(cast) != 1 or not scene.camera:
            return None
        result = {}
        for name in points:
            location = cast[0][PIVOTS[name]].matrix_world.translation
            p = world_to_camera_view(scene, scene.camera, location)
            if p.z > 0:
                result[name] = (p.x * width, (1 - p.y) * height)
        return result

    previous = scene.frame_current
    try:
        with tracks.open(encoding="utf-8") as stream:
            data = compare(map(json.loads, stream), project, width, height)
    finally:
        scene.frame_set(previous)
    if data["assessed_frames"] + sum(data["skipped"].values()) != report["frame_count"]:
        raise ValueError("姿态轨迹与原始时间线帧数不一致")
    data.update(source_sha256=report["source_sha256"], tracks_sha256=sha, schema_version=1,
                notes="单人镜头中可测关节的投影减原片检测值，单位为原片像素。检测可能误判，未测帧不参与统计。")
    temp = folder / "alignment.partial"
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(folder / "alignment.json")
