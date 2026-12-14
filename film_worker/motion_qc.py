"""Conservative 2D limb constraints and source-linked motion review evidence."""
import math
from collections import defaultdict
from statistics import median

from .motion_pose import JOINTS
from .motion_tracking import person_height, position, reliable


CHAINS = [tuple(side + "_" + part for part in parts) for side in ("left", "right")
          for parts in (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle"))]
BONES = [(a, b) for chain in CHAINS for a, b in zip(chain, chain[1:])] + [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip")]
ANKLES = ("left_ankle", "right_ankle")
CHECKS = {
    "joint_jump": "相邻帧关节位移过大，核对旋转、交叉换边和动作突变。",
    "foot_slide": "靠近局部低点的脚踝疑似横移，核对支撑脚、换步与镜头运动。",
    "identity": "多人距离接近或跟踪中断，核对人物身份。",
    "bone_length": "肢段投影长度变化明显，核对透视缩短和遮挡。",
    "airborne": "双脚踝和髋部同时抬升，核对起跳、落地和运镜。",
    "no_pose": "未检出可靠人体，核对道具遮挡、出画或无人镜头。",
    "occlusion": "人体关节缺失或被遮挡，按相邻原片核对。",
    "repaired": "短缺口或弱关节经过约束修正，核对前后锚点。",
    "crowd_limit": "人数超过本帧推理上限，请复核未纳入的背景人物。",
}


def solve_ik(root, middle, end, upper, lower):
    """Intersect the projected limb circles and preserve the observed bend direction."""
    distance = math.dist(root, end)
    if distance <= 1e-6 or distance > upper + lower or distance < abs(upper - lower):
        return None
    ux, uy = (end[0] - root[0]) / distance, (end[1] - root[1]) / distance
    along = (upper ** 2 - lower ** 2 + distance ** 2) / (2 * distance)
    normal = math.sqrt(max(0., upper ** 2 - along ** 2))
    bend = (middle[1] - root[1]) * ux - (middle[0] - root[0]) * uy
    if abs(bend) < 1e-6 and normal > 1e-6:
        return None
    normal = math.copysign(normal, bend)
    return root[0] + along * ux - normal * uy, root[1] + along * uy + normal * ux


def _limbs(person, neighbors, width, height, flag):
    joints = person["joints"]
    for chain in CHAINS:
        a, b, c = [joints[k] for k in chain]
        if not reliable(a) or not reliable(c) or b["source"] == "unknown":
            continue
        lengths = []
        for other in neighbors:
            pts = [other["joints"][k] for k in chain]
            if all(map(reliable, pts)):
                lengths.append([math.dist(position(p), position(q)) for p, q in zip(pts, pts[1:])])
        if len(lengths) < 3:
            continue
        upper, lower = map(median, zip(*lengths))
        if min(upper, lower) < 4:
            continue
        root, middle, end = map(position, (a, b, c))
        ratios = math.dist(root, middle) / upper, math.dist(middle, end) / lower
        if min(ratios) < .48 or max(ratios) > 1.65:
            flag("bone_length", chain)
        if reliable(b) or person.get("ambiguous"):
            continue
        candidate = solve_ik(root, middle, end, upper, lower)
        if candidate is None or not (0 <= candidate[0] < width and 0 <= candidate[1] < height):
            continue
        if .5 <= math.dist(middle, candidate) <= min(.06 * person_height(person), .30 * min(upper, lower)):
            b.update(before_ik=dict(x=b["x"], y=b["y"], source=b["source"], confidence=b["confidence"]),
                     x=round(candidate[0], 2), y=round(candidate[1], 2), source="ik",
                     confidence=min(.38, b["confidence"]), lengths_px=[round(upper, 2), round(lower, 2)])


def _feet(window, current, scale, flag):
    # COCO-17 has ankles but no sole. Only infer contact candidates on stabilized observations.
    row, person = current
    contact = person["foot_state"] = {side: "unknown" for side in ANKLES}
    if len(window) < 4 or not row["camera_shift"]:
        return
    floor = {}
    for name in (*ANKLES, "left_hip", "right_hip"):
        point = person["joints"][name]
        if not reliable(point):
            continue
        samples = [(r, p["joints"][name]) for r, p in window
                   if r["camera_segment"] == row["camera_segment"] and reliable(p["joints"][name])]
        if len(samples) < 4:
            continue
        low = sorted(j["y"] - r["camera_offset"][1] for r, j in samples)[-2]
        floor[name] = low - point["y"] + row["camera_offset"][1]
        if name not in ANKLES:
            continue
        contact[name] = "raised_candidate" if floor[name] > .055 * scale else "unknown"
        previous = [(r, j) for r, j in samples if 0 < row["frame"] - r["frame"] <= 2]
        if len(previous) != 2:
            continue
        first, joint = previous[0]
        dx = point["x"] - joint["x"] - (row["camera_offset"][0] - first["camera_offset"][0])
        dt = row["time_s"] - first["time_s"]
        if abs(floor[name]) < .025 * scale and all(
                abs(low - j["y"] + r["camera_offset"][1]) < .025 * scale for r, j in previous):
            contact[name] = "support_candidate"
            if abs(dx) > max(4, .6 * dt * scale):
                flag("foot_slide", [name])
                contact[name] = "slide_candidate"
    if (all(floor.get(name, 0.) > .07 * scale for name in ANKLES)
            and all(floor.get(name, 0.) > .035 * scale for name in ("left_hip", "right_hip"))):
        flag("airborne", ANKLES)


def inspect_tracks(rows, width, height):
    tracks = defaultdict(list)
    issues, last = [], {}

    def record(row, key, kind, names=()):
        token = (row["shot"], key, kind)
        number = row["frame"]
        item = last.get(token)
        if item is None or number > item["end"] + 1:
            item = dict(kind=kind, start=number, end=number, track_id=key, joints=[])
            last[token] = item
            issues.append(item)
        item["joints"] = sorted(set(item["joints"]).union(names))
        item["end"] = number
        item["focus"] = (item["start"] + number) // 2

    offset = [0., 0.]
    segment = 0
    for row in rows:
        if row["camera_shift"] is None:
            offset = [0., 0.]
            segment += 1
        else:
            offset = [round(x + dx, 3) for x, dx in zip(offset, row["camera_shift"])]
        row.update(camera_offset=offset, camera_segment=segment)
        if not any(p["detection_confidence"] for p in row["people"]):
            record(row, None, "no_pose")
        if row.get("excluded"):
            record(row, None, "crowd_limit")
        for p in row["people"]:
            tracks[p["id"]].append((row, p))

    for key, track in tracks.items():
        for i, (row, person) in enumerate(track):
            def flag(kind, names=()):
                record(row, key, kind, names)

            if person.get("ambiguous") or (i and track[i - 1][0]["frame"] != row["frame"] - 1):
                flag("identity")
            points = person["joints"]
            window = [(r, p) for r, p in track[max(i - 7, 0):i + 8]
                      if abs(row["time_s"] - r["time_s"]) <= .3 and not p.get("ambiguous")]
            _limbs(person, [p for _, p in window if p is not person], width, height, flag)
            absent = [k for k in JOINTS[5:] if points[k]["source"] == "unknown"]
            if len(absent) >= 3 or all(k in absent for k in ANKLES) or all(
                    points[k]["source"] == "unknown" for k in JOINTS[:5]):
                flag("occlusion", [k for k in JOINTS if points[k]["source"] == "unknown"])
            corrected = [k for k in JOINTS if points[k]["source"] in ("ik", "flow")]
            if corrected:
                flag("repaired", corrected)
            scale = person_height(person)
            _feet(window, (row, person), scale, flag)
            if not i or track[i - 1][0]["frame"] != row["frame"] - 1:
                continue
            previous, other = track[i - 1]
            dt = row["time_s"] - previous["time_s"]
            dx, dy = row["camera_shift"] or (0., 0.)
            jumps = []
            for name in JOINTS[5:]:
                start, end = other["joints"][name], points[name]
                if start["source"] == end["source"] == "pose":
                    error = math.dist(position(end), (start["x"] + dx, start["y"] + dy))
                    if error > max(8., max(.11, 5.4 * dt) * max(scale, person_height(other))):
                        jumps.append(name)
            if jumps:
                flag("joint_jump", jumps)
    return sorted(issues, key=lambda item: item["start"])


def review_frames(rows, issues, starts, limit=96):
    selected = {1, len(rows)}
    priorities = sorted(issues, key=lambda i: (list(CHECKS).index(i["kind"]), i["start"] - i["end"]))
    # Reserve space for each distinct failure type before adding repeat examples.
    first = {}
    for issue in priorities:
        first.setdefault(issue["kind"], issue)
    for issue in first.values():
        selected.add(issue["focus"])
    for start in starts[1:]:
        if len(selected) + 2 > limit // 2:
            break
        selected.update([start - 1, start])
    for issue in priorities:
        if len(selected) < limit:
            selected.add(issue["focus"])
    for issue in [*first.values(), *priorities]:
        focus = issue["focus"]
        if len(selected) + 3 <= limit:
            selected.update(range(max(1, focus - 1), min(len(rows), focus + 1) + 1))
    for issue in issues:
        issue["evidence"] = [f"evidence/F{n:05d}.jpg" for n in range(issue["focus"] - 1, issue["focus"] + 2)
                             if n in selected]
    return sorted(selected)


def save_evidence(image, row, path):
    from PIL import Image, ImageDraw, ImageOps

    raw = Image.fromarray(image[:, :, ::-1])
    width, height = raw.size
    raw.thumbnail((800, 600), Image.Resampling.LANCZOS)
    sx, sy = raw.width / width, raw.height / height
    lifted = raw.convert("L").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0)) <= 40
    overlay = ImageOps.autocontrast(raw, cutoff=.3, preserve_tone=True) if lifted else raw.copy()
    draw = ImageDraw.Draw(overlay)
    colors = {"pose": "#54ff98", "flow": "#ffc945", "ik": "#ef84ff"}
    for x, y, u, v in row.get("scene_flow", []):
        draw.line((x * sx, y * sy, u * sx, v * sy), fill="#ff9966", width=2)
        draw.ellipse((u * sx - 2, v * sy - 2, u * sx + 2, v * sy + 2), fill="#ff9966")
    for person in row["people"]:
        points = {k: (j["x"] * sx, j["y"] * sy) for k, j in person["joints"].items() if j["source"] in colors}
        for a, b in BONES:
            if a in points and b in points:
                draw.line([points[a], points[b]], fill="#4be8ff", width=2)
        for name, (x, y) in points.items():
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colors[person["joints"][name]["source"]], outline="black")
        x, y = person["box"][:2]
        draw.text((x * sx, y * sy), f"#{person['id']}", fill="white", stroke_fill="black", stroke_width=2)
    sheet = Image.new("RGB", (max(415, raw.width), 2 * raw.height + 24), "#111111")
    sheet.paste(raw)
    sheet.paste(overlay, (0, raw.height))
    draw = ImageDraw.Draw(sheet)
    draw.text((5, 2 * raw.height + 5), f"F{row['frame']:05d}   {row['time_s']:.3f}s", fill="white")
    for i, (source, color) in enumerate(colors.items()):
        draw.text((135 + 46 * i, 2 * raw.height + 5), source, fill=color)
    if row.get("scene_flow"):
        draw.text((270, 2 * raw.height + 5), "texture", fill="#ff9966")
    if lifted:
        draw.text((335, 2 * raw.height + 5), "lifted", fill="white")
    sheet.save(path, quality=90)
