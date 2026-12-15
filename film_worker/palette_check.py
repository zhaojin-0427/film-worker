"""Sample visible L3 body surfaces in Blender and measure them after H.264 encoding."""
import colorsys
import json
from bisect import bisect_right
from collections import defaultdict
from statistics import median

if __package__:
    from .production_palette import ACTOR_ROLES, PALETTE, PALETTE_VERSION, ROLE_PROPERTY, VERSION_PROPERTY, check_body
else:
    from production_palette import ACTOR_ROLES, PALETTE, PALETTE_VERSION, ROLE_PROPERTY, VERSION_PROPERTY, check_body


def visible_samples(scene):
    """Run on the reopened delivery so the real camera, cuts and occluders are used."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    if scene.get(VERSION_PROPERTY) != PALETTE_VERSION:
        raise ValueError("本机批量工程未使用当前固定配色，请重新编译镜头表")
    width, height = scene.render.resolution_x, scene.render.resolution_y
    bodies = [obj for obj in scene.objects if obj.get("movie_actor_body")]
    for obj in bodies:
        check_body(obj, obj[ROLE_PROPERTY])
    roles = {obj[ROLE_PROPERTY]: PALETTE[obj[ROLE_PROPERTY]][1] for obj in bodies}
    step = max(1, round(scene.render.fps / scene.render.fps_base / 2))
    cuts = sorted({scene.frame_start} | {m.frame for m in scene.timeline_markers
                                        if m.camera and scene.frame_start < m.frame <= scene.frame_end})
    numbers = set(range(scene.frame_start, scene.frame_end + 1, step)) | {scene.frame_end}
    for start, stop in zip(cuts, cuts[1:] + [scene.frame_end + 1], strict=True):
        numbers.update((start, (start + stop - 1) // 2, stop - 1))
    samples = []
    for frame in sorted(numbers) if bodies else ():
        scene.frame_set(frame)
        camera = scene.camera
        if not camera or camera.data.type != "PERSP":
            continue
        origin = camera.matrix_world.translation
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in bodies:
            if obj.hide_render or not obj.visible_camera or not obj.visible_get():
                continue
            center = obj.matrix_world @ (sum(map(Vector, obj.bound_box), Vector()) / 8)
            point = world_to_camera_view(scene, camera, center)
            x, y = int(point.x * width), int((1 - point.y) * height)
            if not (camera.data.clip_start < point.z < camera.data.clip_end
                    and 2 <= x < width - 2 and 2 <= y < height - 2):
                continue
            hit, _, _, face, first, _ = scene.ray_cast(graph, origin, center - origin)
            # A prop, another person, or the cyan direction marker is not a body sample.
            if hit and first == obj and 0 <= face < len(obj.data.polygons) and obj.data.polygons[face].material_index == 0:
                samples.append(dict(frame=frame, role=obj[ROLE_PROPERTY], part=obj.name, x=x, y=y))
    return dict(version=PALETTE_VERSION, size=[width, height], base_srgb=roles, cuts=cuts, samples=samples)


def patch_rgb(image, x, y):
    pixels = [image.getpixel((x + i, y + j))[:3] for i in (-1, 0, 1) for j in (-1, 0, 1)]
    return [median(channel) for channel in zip(*pixels)]


def matches(rgb, target):
    """Allow light and shade but reject washed-out pink even if the hue is still red."""
    hue, saturation, value = colorsys.rgb_to_hsv(*rgb)
    expected, strength, _ = colorsys.rgb_to_hsv(*bytes.fromhex(target[1:]))
    if value < 35:
        return None
    if strength == 0:
        return saturation < .25
    distance = abs(hue - expected)
    return min(distance, 1 - distance) * 360 <= 18 and saturation >= strength * .70


def summarize(samples, base, channel):
    results = {}
    for role, target in base.items():
        valid = []
        for row in samples:
            if row["role"] == role and (ok := matches(row[channel], target)) is not None:
                valid.append((row["frame"], ok))
        frames = len({frame for frame, _ in valid})
        passed = sum(ok for _, ok in valid)
        # Sparse, occluded or out-of-frame actors must not stop an unattended batch.
        sufficient = frames >= 3 and len(valid) >= 9
        status = "ok" if passed * 2 > len(valid) else "mismatch"
        results[role] = dict(frames=frames, points=len(valid), matched=passed,
                             status=status if sufficient else "insufficient")
    return results


def audit_samples(report):
    cuts = report["cuts"]
    if not cuts or cuts[0] != 1 or sorted(set(cuts)) != cuts:
        raise ValueError("配色报告的镜头范围无效")
    for role, target in report["base_srgb"].items():
        if role not in ACTOR_ROLES or PALETTE[role][1] != target:
            raise ValueError("配色报告的人物基础色与工作台不一致")
    groups = {start: [] for start in cuts}
    for row in report["samples"]:
        if row["role"] not in report["base_srgb"] or row["frame"] < 1 or not all(
                channel in row for channel in ("png", "white", "comparison")):
            raise ValueError("配色取样缺少对应的角色或画面")
        groups[cuts[bisect_right(cuts, row["frame"]) - 1]].append(row)

    def inspect(rows, label):
        summary = {}
        for channel in ("png", "white", "comparison"):
            summary[channel] = summarize(rows, report["base_srgb"], channel)
            for role, result in summary[channel].items():
                if result["status"] == "mismatch":
                    raise ValueError(f"{label} {channel} 中{PALETTE[role][0]}身体颜色偏离 {PALETTE[role][1]}，"
                                     f"仅 {result['matched']}/{result['points']} 处符合")
        return summary

    shots = {str(start): inspect(rows, f"F{start} 起的镜头") for start, rows in groups.items()}
    return dict(shots=shots, summary=inspect(report["samples"], "全片"))


class PaletteAudit:
    """Collect RGB values during PNG encoding and the existing black-frame scan."""

    def __init__(self, path):
        if not path.is_file():
            raise ValueError("缺少交付工程的人物配色采样报告")
        self.path = path
        self.report = json.loads(path.read_bytes())
        if self.report.get("version") != PALETTE_VERSION:
            raise ValueError("交付工程的配色版本不一致")
        self.by_frame = defaultdict(list)
        for row in self.report["samples"]:
            self.by_frame[row["frame"]].append(row)

    def png(self, number, image):
        for row in self.by_frame.get(number, ()):
            row["png"] = patch_rgb(image, row["x"], row["y"])
        return image

    def video(self, role, number, frame):
        if number not in self.by_frame:
            return
        width, height = self.report["size"]
        channel = {"white_video": "white", "comparison_video": "comparison"}[role]
        offset = height if channel == "comparison" else 0
        if (frame.width, frame.height) != (width, height + offset):
            raise ValueError("角色颜色取样与编码画幅不一致")
        image = frame.to_image(src_colorspace="ITU709")
        for row in self.by_frame[number]:
            row[channel] = patch_rgb(image, row["x"], row["y"] + offset)

    def finish(self):
        from .settings import atomic_json

        atomic_json(self.path, dict(self.report, **audit_samples(self.report)))


def delivery_palette(folder, index, entries):
    if "palette_version" not in index:  # Before palette v2 the report was not generated.
        return None
    if "meta/palette.json" not in entries:
        raise ValueError("交付包缺少配色核验报告")
    report = json.loads((folder / "meta/palette.json").read_bytes())
    if report.get("version") != index["palette_version"] or report.get("version") != PALETTE_VERSION:
        raise ValueError("交付包配色版本不匹配")
    snapshot = json.loads((folder / "meta/actor-geometry.json").read_bytes())
    appearance = snapshot["appearance"]
    if set(report["base_srgb"]) != {row[1] for row in appearance.values()} or any(
            row["part"] not in appearance or row["role"] != appearance[row["part"]][1]
            or row["frame"] > index["frame_count"] for row in report["samples"]):
        raise ValueError("配色取样与人物快照或时间线不匹配")
    result = audit_samples(report)
    if any(report.get(key) != value for key, value in result.items()):
        raise ValueError("配色核验结果与分镜取样不一致")
    return result["summary"]
