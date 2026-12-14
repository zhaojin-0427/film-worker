"""Direct image and JSON transport for unattended Windows sessions without desktop shell tools."""
import json
import math
import os
import subprocess
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageOps

from . import draft_review, media, model, quality
from .engineering_checks import EngineeringValidationError
from .settings import atomic_json
from .state import slot


def sheets(root, frames, *, paired):
    """Every numbered frame is included. Crop nothing, lift only the dark reference half."""
    count = len(frames)
    width = max(84, min(224, round(4000 / math.sqrt(count))))
    height = round(width * frames.width_ratio)
    height = max(48, min(height, 256))
    columns = max(1, 1820 // width)
    row_height = height * (2 if paired else 1) + 18
    rows = max(1, 1750 // row_height)
    per_page = rows * columns
    pages = []
    prefix = "pairs" if paired else "source"
    for index, image in enumerate(frames):
        cell = index % per_page
        if cell == 0:
            page = Image.new("RGB", (columns * width, row_height * min(rows, math.ceil((count-index)/columns))), "#1d2025")
            draw = ImageDraw.Draw(page)
        x, y = cell % columns * width, cell // columns * row_height
        upper = image.crop((0, 0, image.width, image.height // 2)) if paired else image
        thumb = ImageOps.contain(upper, (width - 2, height))
        if thumb.convert("L").resize((1, 1)).getpixel((0, 0)) < 55:
            thumb = ImageOps.autocontrast(thumb, cutoff=.3, preserve_tone=True)
        page.paste(thumb, (x, y))
        if paired:
            lower = image.crop((0, image.height // 2, image.width, image.height))
            page.paste(ImageOps.contain(lower, (width - 2, height)), (x, y + height))
        draw.text((x + 2, y + row_height - 16), f"F{index + 1}", fill="white")
        if cell + 1 == per_page or index + 1 == count:
            file = root / f"{prefix}-{len(pages):03}.jpg"
            page.save(file, quality=89)
            pages.append(file)
    return pages


class Frames:
    def __init__(self, worker, paired):
        self.worker, self.paired = worker, paired
        self.width_ratio = worker.final_size[1] / worker.final_size[0]

    def __len__(self):
        return self.worker.count

    def __iter__(self):
        if self.paired:
            with av.open(str(self.worker.stage / draft_review.MOVIE)) as video:
                for frame in video.decode(video=0):
                    yield frame.to_image()
        else:
            for n in range(1, len(self) + 1):
                yield media.rgb(media.frame_path(self.worker.frames, n))


def motion_context(worker):
    folder = worker.root / "motion"
    report = media.read_json(folder / "report.json")
    stride = max(3, worker.count // 80)
    samples = []
    with (folder / "tracks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["frame"] % stride != 1 and row["frame"] not in report["cuts"]:
                continue
            people = []
            for person in row["people"][:4]:
                points = {k: [round(v["x"]), round(v["y"]), round(v["confidence"], 2)]
                          for k, v in person["joints"].items() if v["x"] is not None and v["y"] is not None}
                if points:
                    people.append([person["id"], points])
            samples.append([row["frame"], people])
    return json.dumps(dict(cuts=report["cuts"], size=worker.timeline["display_size"], poses=samples,
                           review_frames=report["review_frames"]), ensure_ascii=False, separators=(",", ":"))


def invoke(worker, phase, prompt, images, role="白模制作员"):
    profile = model.production_profile(worker.profile, role)
    receipt = worker.root / f"{phase}-visual.json"
    log = worker.root / f"{phase}-visual.log"
    options = model.options(worker.tools["codex"], profile, worker.stage, sandbox="read-only")
    command = [*options, "--ephemeral", "-o", str(receipt)]
    for image in images:
        command.extend(("-i", str(image)))
    command.extend(("--", "-"))
    receipt.unlink(missing_ok=True)
    with (slot(Path(worker.request["resources"]), "codex", worker.request["model_slots"]), log.open("wb") as output):
        result = subprocess.run(command, cwd=worker.stage, input=prompt.encode(), env=model.command_environment(os.environ),
                                stdout=output, stderr=subprocess.STDOUT, timeout=3600,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode or not receipt.is_file():
        raise RuntimeError(f"{role}未完成，详见 {log.name}")
    with log.open("rb") as stream:
        actual = model.evidence(stream.read(32768).decode("utf-8", "replace"))
    model.verify_profile(profile, actual)
    if role == "白模制作员":
        worker.accept_evidence(actual)
    text = receipt.read_text(encoding="utf-8-sig").strip()
    if text.startswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    try:
        return json.loads(text)
    except ValueError as exc:
        raise RuntimeError(f"{role}返回的 JSON 不完整，详见 {receipt.name}") from exc


def author(worker, phase, instruction):
    paired = phase == "codex-self-review"
    plan = worker.stage / "shot-plan.json"
    old = media.read_json(plan)
    pictures = sheets(worker.root, Frames(worker, paired), paired=paired)
    reference = Path(__file__).with_name("skills") / "movie-shot-workflow/references/镜头表.md"
    schema = reference.read_text(encoding="utf-8").split("- 复杂场景")[0]
    mode = ("复核全部对比图，上为原片，下为当前白模。若能接受则 action=pass。若有明显偏差，输出修改后的完整 plan。"
            if paired else "参考图是按时间排序的原片，请输出完整镜头表。")
    prompt = f"""你是白模制作员，禁止执行任何工具、读写文件或委派。直接根据本次提供的图像和数据独立定稿。
{mode} 每格标有源帧号，暗部已提亮，合计 {worker.count} 帧，帧率 {worker.timeline['fps']}。
用 JSON 对象返回，禁止代码块和省略号。格式 {{"action":"write","notes":"中文制作记录，含帧段、标定与残留偏差","plan":{{"objects":...,"shots":[...]}}}}。
pass 时省略 plan。你的输出会由程序使用 Blender 编译、全片渲染、自动转为11骨可编辑绑定。按画面投影和时间还原，
细分关键转折，保持原始构图、相机、道具几何、背景层次、双脚接触、髋部运动、手持位置与关节方向。复杂道具用 group 和 parts 组合并单独设密集关键帧。
所有动作按源帧连续覆盖。不要用图片贴片、重塑人体、凭空增加演员。{quality.L3_RULES}
{schema}
当前镜头表 {json.dumps(old, ensure_ascii=False, separators=(',', ':'))}
动作测量为[源帧号,人物列表]，关节是原画面 x、y 像素和置信度，遮挡缺失的点用相邻帧和固定骨长推断。{motion_context(worker)}
{instruction}"""
    result = invoke(worker, phase, prompt, pictures)
    if not isinstance(result, dict) or not isinstance(result.get("notes"), str) or not result["notes"].strip():
        raise EngineeringValidationError("白模制作员未返回有效制作记录")
    if result.get("action") == "write":
        candidate = result.get("plan")
        if not isinstance(candidate, dict) or not candidate.get("objects") or not candidate.get("shots"):
            raise EngineeringValidationError("镜头表缺少场景物件或镜头")
        atomic_json(plan, candidate)
    elif result.get("action") != "pass" or not paired:
        raise EngineeringValidationError("尚无可定稿的制作结果")
    with (worker.stage / "制作记录.md").open("a", encoding="utf-8") as record:
        record.write(f"\n白模制作员 · {phase}\n{result['notes']}\n")
