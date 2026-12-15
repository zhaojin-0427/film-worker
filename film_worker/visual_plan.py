"""Direct image and JSON transport for unattended Windows sessions without desktop shell tools."""
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageOps

from . import draft_review, job_metrics, media, model, quality
from .engineering_checks import EngineeringValidationError
from .preview_cache import valid_hashes
from .production_palette import prompt_table
from .protocol import digest
from .settings import atomic_json, object_hash
from .state import slot


class SelfReviewBlocked(EngineeringValidationError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('自检仍有严重偏差，禁止交付。' + '。'.join(
            f"F{row['start']}–{row['end']} {row['issue']}" for row in issues))


def sheets(root, frames, *, paired, numbers=None, prefix=None, detail=False):
    """Every numbered frame is included. Crop nothing, lift only the dark reference half."""
    numbers = numbers or range(1, len(frames) + 1)
    count = len(numbers)
    width = (max(64, round(480 / max(1, frames.width_ratio))) if detail
             else max(84, min(224, round(4000 / math.sqrt(count)))))
    height = round(width * frames.width_ratio)
    height = max(48, min(height, 480 if detail else 256))
    columns = min(count, max(1, 1820 // width))
    row_height = height * (2 if paired else 1) + 18
    rows = max(1, 1750 // row_height)
    per_page = rows * columns
    pages = []
    prefix = prefix or ("pairs" if paired else "source")
    for index, (number, image) in enumerate(zip(numbers, frames.read(numbers), strict=True)):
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
        draw.text((x + 2, y + row_height - 16), f"F{number}", fill="white")
        if cell + 1 == per_page or index + 1 == count:
            file = root / f"{prefix}-{len(pages):03}.jpg"
            page.save(file, quality=89)
            pages.append(file)
    return pages


class Frames:
    def __init__(self, worker, paired):
        self.worker, self.paired = worker, paired
        self.width_ratio = worker.final_size[1] / worker.final_size[0]
        self.position = 0
        self.focus = set()
        self.details = {}

    def __len__(self):
        return self.worker.count

    def advance(self, number):
        while self.position < number:
            try:
                frame = next(self.decoded)
            except StopIteration:
                raise EngineeringValidationError(f"自检对比片在 F{self.position + 1} 前意外结束") from None
            self.position += 1
        return frame

    def read(self, numbers):
        for n in numbers:
            if not self.paired:
                yield media.rgb(media.frame_path(self.worker.frames, n))
            elif n in self.details:
                yield self.details.pop(n)
            else:
                if n <= self.position:
                    raise EngineeringValidationError(f'对比片帧号顺序错误 F{n}')
                image = self.advance(n).to_image()
                if n in self.focus:
                    self.details[n] = image
                yield image

    def finish(self):
        if self.position < len(self):
            self.advance(len(self))
        if next(self.decoded, None) is not None:
            raise EngineeringValidationError('自检对比片帧数超出原片')


def motion_context(worker, numbers=None):
    folder = worker.root / "motion"
    report = media.read_json(folder / "report.json")
    numbers = numbers or range(1, worker.count + 1)
    stride = max(3, math.ceil(len(numbers) / 16))
    visible = set(numbers)
    selected = set(numbers[::stride]) | (visible & set(report['cuts']))
    samples = []
    with (folder / "tracks.jsonl").open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if n > numbers[-1]:
                break
            if n not in selected:
                continue
            row = json.loads(line)
            if row['frame'] != n:
                raise EngineeringValidationError('动作轨道帧号与原片不一致')
            people = []
            for person in row["people"][:4]:
                points = {k: [round(v["x"]), round(v["y"]), round(v["confidence"], 2)]
                          for k, v in person["joints"].items() if v["x"] is not None and v["y"] is not None}
                if points:
                    people.append([person["id"], points])
            samples.append([row["frame"], people])
    return json.dumps(dict(cuts=[n for n in report["cuts"] if n in visible],
                           size=worker.timeline["display_size"], poses=samples,
                           review_frames=[n for n in report["review_frames"] if n in visible]),
                      ensure_ascii=False, separators=(",", ":"))


def projection_context(worker, numbers):
    path = worker.root / "motion/alignment.json"
    if not path.is_file():
        return ""
    report = media.read_json(path)
    if report.get("source_sha256") != worker.timeline["source_sha256"]:
        raise ValueError("关节投影与当前原片不一致")
    visible = set(numbers)
    samples = [row for row in report["samples"] if row['frame'] in visible]
    largest = sorted(samples, key=lambda row: -row["median_px"])[:5]
    if not largest:
        return "本段没有可靠关节对照。根据连续画面检查遮挡与支撑位置。"
    return ("以下为片段中偏差较大的关节，offset_px 是白模投影减去原片检测坐标（向右、向下为正）。"
            "先看原片排除关节左右混淆和遮挡，确认偏差后再平滑修正相邻动作。" + compact(largest))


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
        try:
            result = subprocess.run(command, cwd=worker.stage, input=prompt.encode(), env=model.command_environment(os.environ),
                                    stdout=output, stderr=subprocess.STDOUT, timeout=900,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f'{role}分段 {phase} 超时，重试将复用已完成片段') from exc
        finally:
            output.flush()
            job_metrics.record_call(worker.root, phase, log)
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


def checked_call(worker, phase, prompt, images, validate):
    key = object_hash([worker.profile, prompt, [digest(image) for image in images]])
    checkpoint = worker.root / 'visual-checkpoints' / f'{key}.json'
    if checkpoint.is_file():
        try:
            saved = media.read_json(checkpoint)
        except ValueError:
            saved = None
        if (isinstance(saved, dict) and isinstance(saved.get('model'), dict)
                and saved.get('digest') == object_hash([key, saved.get('answer'), saved.get('model')])):
            worker.accept_evidence(saved['model'])
            validate(saved['answer'])
            return saved['answer']
    result = invoke(worker, phase, prompt, images)
    validate(result)
    evidence = {k: worker.env.get(k) for k in ('codex_model', 'codex_provider', 'reasoning_effort')}
    atomic_json(checkpoint, dict(model=evidence, answer=result, digest=object_hash([key, result, evidence])))
    return result


def check_notes(result):
    if not isinstance(result, dict) or not isinstance(result.get('notes'), str) or not result['notes'].strip():
        raise EngineeringValidationError('白模制作员未返回有效制作记录')


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def first_pass(worker, old, phase, instruction):
    frames = Frames(worker, False)
    numbers = sorted({1, worker.count, *range(1, worker.count + 1, max(1, worker.count // 32)),
                      *(shot[k] for shot in old['shots'] for k in ('start', 'end'))})
    pictures = sheets(worker.root, frames, paired=False, numbers=numbers, prefix='overview')
    reference = Path(__file__).with_name("skills") / "movie-shot-workflow/references/镜头表.md"
    schema = reference.read_text(encoding="utf-8").split("- 复杂场景")[0]
    prompt = f"""你是白模制作员，禁止执行任何工具、读写文件或委派。直接根据本次提供的图像和数据独立定稿。
按原片概览搭建镜头、人物与关键道具。源片 {worker.count} 帧，帧率 {worker.timeline['fps']}，每格标有源帧号。
用 JSON 对象返回，禁止代码块和省略号。格式 {{"action":"write","notes":"中文制作记录，含帧段、标定与残留偏差","plan":{{"objects":...,"shots":[...]}}}}。
程序稍后另按连续帧分段细化动作。本轮只建可渲染的精简初稿，每镜每轨先写首帧和1至2个关键转折，
优先给出主角、主要道具结构和机位。用 group 和 parts 表现复杂道具。控制在约 2000 token 内。不要使用图片贴片。{quality.L3_RULES}
{prompt_table()}
{schema}
候选镜头 {compact(old)}
动作测量为[源帧号,人物列表]，关节是原画面 x、y 像素和置信度，遮挡缺失的点用相邻帧和固定骨长推断。{motion_context(worker)}
{instruction}"""

    def validate(result):
        check_notes(result)
        candidate = result.get('plan')
        if (result.get('action') != 'write' or not isinstance(candidate, dict)
                or not isinstance(candidate.get('objects'), dict) or not candidate['objects']
                or not isinstance(candidate.get('shots'), list) or not candidate['shots']):
            raise EngineeringValidationError('镜头表缺少场景物件或镜头')
        list(segments(candidate['shots'], worker.count))

    return checked_call(worker, phase + '-layout', prompt, pictures, validate)


def segments(shots, count, limit=112):
    expected = 1
    for shot in shots:
        if not isinstance(shot, dict):
            raise EngineeringValidationError('镜头格式无效')
        first, last = shot.get('start'), shot.get('end')
        if (type(first) is not int or type(last) is not int or first != expected or not first <= last <= count
                or not isinstance(shot.get('tracks'), dict) or not shot['tracks'] or not shot.get('description')):
            raise EngineeringValidationError(f'F{expected} 起的镜头、轨道或描述不完整')
        for track in (shot.get('camera'), *shot['tracks'].values()):
            previous = first - 1
            if not isinstance(track, list) or not track:
                raise EngineeringValidationError(f'F{first} 缺少相机或物体关键帧')
            for key in track:
                frame = key.get('f') if isinstance(key, dict) else None
                if (type(frame) is not int or not previous < frame <= last
                        or (previous < first and frame != first)):
                    raise EngineeringValidationError(f'轨道帧号必须从 F{first} 开始连续递增至 F{last} 以内')
                previous = frame
        length = last - first + 1
        step = math.ceil(length / math.ceil(length / limit))
        for start in range(first, last + 1, step):
            yield shot, start, min(last, start + step - 1)
        expected = last + 1
    if expected != count + 1:
        raise EngineeringValidationError('镜头表未覆盖完整时间线')


def sample_track(track, start, end):
    inside = [key for key in track if start <= key['f'] <= end]
    if len(inside) > 7:
        return [inside[round(i * (len(inside) - 1) / 6)] for i in range(7)]
    before = [key for key in track if key['f'] < start]
    after = [key for key in track if key['f'] > end]
    return before[-1:] + inside + after[:1]


def apply_changes(shot, start, end, answer, *, check_only=False):
    """Merge local keyframe fields without dropping other joints or adjacent shots."""
    check_notes(answer)
    if answer.get('action') == 'pass' and not answer.get('changes'):
        return
    changes = answer.get('changes')
    if answer.get('action') != 'patch' or not isinstance(changes, dict) or not changes:
        raise EngineeringValidationError('分段制作缺少有效轨道修改')
    updates = []
    for name, rows in changes.items():
        camera = name == '$camera'
        track = shot['camera'] if camera else shot['tracks'].get(name)
        if not track or not isinstance(rows, list) or not rows:
            raise EngineeringValidationError(f'无效的修改轨道 {name}')
        keys = {k['f']: k for k in track}
        for row in rows:
            f = row.get('f') if isinstance(row, dict) else None
            if type(f) is not int or not start <= f <= end:
                raise EngineeringValidationError(f'{name} 修改越过 F{start} 至 F{end} 的范围')
            allowed = {'eye', 'aim', 'lens', 'roll'} if camera else {'at', 'uv', 'depth', 'anchor', 'screen_h',
                                                                    'rot', 'pose', 'preset'}
            if not set(row) - {'f'} or (set(row) - {'f'} - allowed) or ('at' in row and 'uv' in row):
                raise EngineeringValidationError(f'{name} 在 F{f} 的修改字段无效')
            current = dict(keys.get(f, {}))
            if 'at' in row:
                for field in ('uv', 'depth', 'screen_h', 'anchor'):
                    current.pop(field, None)
            if 'uv' in row:
                current.pop('at', None)
                if 'screen_h' in row and 'depth' not in row:
                    current.pop('depth', None)
                if 'depth' in row and 'screen_h' not in row:
                    current.pop('screen_h', None)
            if 'pose' in row:
                if not isinstance(row['pose'], dict):
                    raise EngineeringValidationError(f'{name} 的 pose 无效')
                row = dict(row, pose={**current.get('pose', {}), **row['pose']})
            keys[f] = dict(current, **row)
        updated = [keys[f] for f in sorted(keys)]
        if updated != track:
            updates.append((track, updated))
    if not updates:
        raise EngineeringValidationError(f'F{start} 至 F{end} 修正未改变轨道')
    if not check_only:
        for track, updated in updates:
            track[:] = updated


def neighbours(numbers, count):
    return {other for n in numbers for other in range(max(1, n - 2), min(count, n + 2) + 1)}


def checked_snapshot(worker):
    try:
        saved = media.read_json(worker.root / '.checked-pairs.json')
        if not isinstance(saved, dict):
            return None
        stored = saved.pop('digest', None)
        if (stored == object_hash(saved) and valid_hashes(saved.get('pairs'), worker.count)
                and isinstance(saved.get('model'), dict) and isinstance(saved.get('pending'), list)
                and all(type(n) is int and 1 <= n <= worker.count for n in saved['pending'])):
            return saved
    except (OSError, ValueError, TypeError):
        pass
    return None


def review_scope(worker):
    """Compare against the last successfully reviewed snapshot, including across interrupted runs."""
    pairs = draft_review.pair_signatures(worker.stage, worker.count)
    if not pairs:
        return None, None
    motion = worker.root / 'motion'
    context = object_hash([worker.profile, worker.timeline.get('source_sha256'), quality.L3_RULES, prompt_table(),
                           digest(Path(__file__)), *[digest(path) if path.is_file() else None
                           for path in (motion / 'report.json', motion / 'tracks.jsonl')]])
    snapshot = dict(context=context, pairs=pairs)
    saved = checked_snapshot(worker)
    if not saved or saved.get('context') != context:
        return None, snapshot
    worker.accept_evidence(saved['model'])
    changed = {n for n, sha in enumerate(pairs, 1) if sha != saved['pairs'][n - 1]}
    return neighbours(changed.union(saved['pending']), worker.count), snapshot


def repair_frames(instruction, count):
    # Production appends a JSON issue list. If it is absent or incomplete, inspect every frame.
    try:
        issues = json.loads(instruction.strip().splitlines()[-1])
        if not isinstance(issues, list) or not issues:
            return None
        numbers = set()
        for issue in issues:
            start, end = issue['start'], issue['end']
            if type(start) is not int or type(end) is not int or not 1 <= start <= end <= count:
                return None
            numbers.update(range(start, end + 1))
        return numbers
    except (IndexError, KeyError, ValueError, TypeError):
        return None


def selected_segments(shots, count, scope):
    """Group sparse changes in one call per original batch, excluding unaffected gaps."""
    for shot, start, end in segments(shots, count):
        numbers = [n for n in range(start, end + 1) if scope is None or n in scope]
        if numbers:
            yield shot, numbers


def frame_ranges(numbers):
    labels = []
    for _, rows in groupby(enumerate(numbers), lambda pair: pair[1] - pair[0]):
        run = [n for _, n in rows]
        labels.append(f'F{run[0]} 至 F{run[-1]}')
    return '、'.join(labels)


def risk_frames(worker):
    contacts = worker.stage / 'contacts.json'
    priority, required = [], set()
    if contacts.is_file():
        report = media.read_json(contacts)
        for row in report.get('unresolved', []):
            priority.append((row['start'] + row['end']) // 2)
            required.update(range(row['start'], row['end'] + 1))
        priority.extend(report.get('peak_frames', []))
        priority.extend(report.get('focus_frames', []))
    alignment = worker.root / 'motion/alignment.json'
    if alignment.is_file():
        data = media.read_json(alignment)
        if data.get('source_sha256') != worker.timeline['source_sha256']:
            raise ValueError('关节投影与当前原片不一致')
        threshold = .05 * min(worker.timeline['display_size'])
        priority.extend(row['frame'] for row in sorted(data['samples'], key=lambda item: -item['median_px'])
                        if row['median_px'] >= threshold)
    return list(dict.fromkeys(priority)), neighbours(required, worker.count)


def blocking_issues(answer, start, end):
    check_notes(answer)
    items = answer.get('issues')
    if (answer.get('action') != 'block' or not isinstance(items, list) or not items or answer.get('changes')):
        raise EngineeringValidationError('严重偏差需要给出本段内的帧号、画面依据和修正措施')
    issues = []
    for item in items:
        if not isinstance(item, dict):
            raise EngineeringValidationError('严重偏差必须返回结构化帧段')
        first, last = item.get('start'), item.get('end')
        if (type(first) is not int or type(last) is not int or not start <= first <= last <= end
                or any(not isinstance(item.get(k), str) or not item[k].strip() for k in ('source', 'difference', 'fix'))):
            raise EngineeringValidationError('严重偏差的帧段越界或缺少画面依据、修正措施')
        issues.append(dict(start=first, end=last, notes=answer['notes'], source=item['source'],
                           difference=item['difference'], fix=item['fix'],
                           issue=f"原片 {item['source']}，白模 {item['difference']}，修改 {item['fix']}"))
    return issues


def refine(worker, phase, plan, instruction):
    reviewing = phase == 'codex-self-review'
    paired = reviewing or (phase == 'codex-visual-repair' and draft_review.current(worker.stage))
    final = reviewing and '本轮只复核' in instruction
    priority, required = risk_frames(worker) if paired else ([], set())
    scope, snapshot, targeted = None, None, None
    if reviewing:
        scope, snapshot = review_scope(worker)
        if scope is not None:
            scope.update(required)
    elif phase == 'codex-visual-repair':
        targeted = repair_frames(instruction, worker.count)
        if targeted:
            scope = neighbours(targeted, worker.count)
    batches = list(selected_segments(plan['shots'], worker.count, scope))
    frames = Frames(worker, paired)
    tasks = []
    with (av.open(str(worker.stage / draft_review.MOVIE)) if paired else nullcontext()) as video:
        if paired:
            frames.decoded = video.decode(video=0)
        for shot, numbers in batches:
            start, end = numbers[0], numbers[-1]
            tag = f'{phase}-{start:05}-{end:05}'
            focus = [n for n in priority if n in numbers][:3]
            detail = paired and len(numbers) <= 6
            if focus and not detail:
                frames.focus = {n for f in focus for n in (f - 1, f, f + 1) if n in numbers}
            images = sheets(worker.root, frames, paired=paired, numbers=numbers, prefix=tag, detail=detail)
            if frames.focus:
                images += sheets(worker.root, frames, paired=True, numbers=sorted(frames.focus),
                                 prefix=tag + '-detail', detail=True)
                frames.focus.clear()
            tasks.append((shot, numbers, tag, images, focus))
        if paired:
            frames.finish()

    def run(task):
        shot, numbers, tag, images, focus = task
        start, end = numbers[0], numbers[-1]
        tracks = {'$camera': shot['camera'], **shot['tracks']}
        objects = {key: {field: value for field, value in spec.items() if field != 'parts'}
                   for key, spec in plan['objects'].items() if key in tracks}
        samples = {name: sample_track(keys, start, end) for name, keys in tracks.items()}
        dense = [name for name, keys in tracks.items() if len(keys) == shot['end'] - shot['start'] + 1]
        mode = ('每格上为原片，下为白模。逐帧核对可见穿模、接触、位置、朝向、裁切、遮挡及动作连续性。'
                if paired else '原片连续帧。按动作、转向和接触点细化当前初稿，补足关键帧，警惕长时间静止。')
        if focus:
            mode += f'重点对照 F{compact(focus)} 及相邻画面。算法提示只用来定位，凭可见差异判断。'
        if final:
            response = '''本轮只复核，禁止改动轨道。确实存在明显穿模、角色缺失、严重动作错位等影响交付的问题，必须阻断，返回
{"action":"block","notes":"严重可见问题","issues":[{"start":起帧,"end":末帧,"source":"原片可见现象","difference":"白模具体可见偏差或量化差值","fix":"本段修正措施"}]}。
禁止仅记录严重问题。纯遮挡、微差或仅有推测时不阻断，在 pass 的 notes 注明依据。'''
        else:
            response = f"""对有确切依据的明显偏差做连续修正。严禁把可见穿模或严重偏差仅记在 notes 中放行。
若修改，给 {{"action":"patch","notes":"中文修改记录","changes":{{"对象ID":[{{"f":帧号,"pose":{{"torso":[角度,0,0]}}}}]}}}}。
只给需要修改的字段，限本段。先处理最重要的转折，约 1200 token 内。不要返回完整镜头表。
轨道是世界坐标 at 米或左上原点的 uv 比例搭配 screen_h 和 anchor，rot、pose 为本地XYZ角度绝对值，
朝向 -Y，Z 朝上，前伸手臂为负 X。pose 允许 torso、head、upper_arm.L/R、forearm.L/R、thigh.L/R、shin.L/R。
相机 $camera 可用 eye、aim、lens、roll。密集轨道 {compact(dense)} 每帧已有键，避免单帧跳变。其余轨道线性插值。
对象和挂接关系 {compact(objects)}。有父物体时 at、rot 使用父级局部坐标，不要修改为 uv。
片段内轨道抽样 {compact(samples)}
动作分析为[帧号,人物列表]，点为[源图x,y,置信度]。注意遮挡和误识别。{motion_context(worker, numbers)}
{projection_context(worker, numbers) if paired else ''}"""
        prompt = f"""你是白模制作员，只根据附图和数据判断，不使用工具，不委派。{mode}
范围 {frame_ranges(numbers)}，每格底部是源帧号。{shot['description']}。{instruction}
执行端另行处理其它片段。本次只核对以上帧号，不能跨过未附图的帧段。自动定稿，不安排人工复核。
使用 JSON，不要代码块。可通过时只给 {{"action":"pass","notes":"实际核对的帧段及偏差"}}。
{response}
{quality.L3_RULES}
{prompt_table()}"""

        def validate(answer):
            check_notes(answer)
            if final and answer.get('action') == 'block':
                for row in blocking_issues(answer, start, end):
                    if any(n not in numbers for n in range(row['start'], row['end'] + 1)):
                        raise EngineeringValidationError('阻断范围越过未附图的帧段')
                return
            if answer.get('issues') or answer.get('severity') in ('serious', 'critical', 'severe', 'block'):
                raise EngineeringValidationError('有严重偏差时不得放行，请按本轮要求返回修正或阻断')
            if final and answer.get('action') != 'pass':
                raise EngineeringValidationError('最后一轮复核只接受 pass 或含可见证据的 block')
            apply_changes(shot, start, end, answer, check_only=True)
            if answer['action'] == 'patch' and any(key['f'] not in numbers
                    for keys in answer['changes'].values() for key in keys):
                raise EngineeringValidationError('修改越过未附图的帧段')

        try:
            return checked_call(worker, tag, prompt, images, validate)
        except EngineeringValidationError as exc:
            retry = prompt + f'\n上次分段答复不符合镜头约束，请仅修正本段。原因是 {exc}'
            return checked_call(worker, tag + '-fix', retry, images, validate)

    # Read one snapshot in parallel. Merge in time order only after every range is valid.
    answers = [None] * len(tasks)
    completed = worker.count - sum(len(numbers) for _, numbers in batches)
    with ThreadPoolExecutor(max_workers=min(2, worker.request['model_slots'])) as pool:
        jobs = {pool.submit(run, task): i for i, task in enumerate(tasks)}
        for future in as_completed(jobs):
            index = jobs[future]
            answers[index] = future.result()
            completed += len(batches[index][1])
            worker.progress('codex_author' if phase == 'codex' else phase.replace('-', '_'), completed, worker.count)
    issues = [issue for (_, numbers), answer in zip(batches, answers, strict=True)
              if answer['action'] == 'block' for issue in blocking_issues(answer, numbers[0], numbers[-1])]
    if issues:
        raise SelfReviewBlocked(issues)
    notes, pending = [], set()
    for (shot, numbers), answer in zip(batches, answers, strict=True):
        if answer['action'] == 'patch':
            apply_changes(shot, numbers[0], numbers[-1], answer)
            pending.update(key['f'] for track in answer['changes'].values() for key in track)
        notes.append(f"{frame_ranges(numbers)} {answer['notes']}")
    if reviewing and scope is not None and len(scope) < worker.count:
        notes.append(f'复用已核对且画面一致的 {worker.count - len(scope)} 帧，本轮核对 {len(scope)} 帧。')
    if snapshot:
        snapshot.update(pending=sorted(pending), model={k: worker.env.get(k) for k in
                        ('codex_model', 'codex_provider', 'reasoning_effort')})
    elif phase == 'codex-visual-repair' and pending:
        # A targeted repair cannot approve its own work, even if a correction leaves identical pixels.
        snapshot = checked_snapshot(worker)
        if snapshot:
            pending.update(targeted or range(1, worker.count + 1))
            snapshot['pending'] = sorted(pending.union(snapshot['pending']))
    if snapshot:
        atomic_json(worker.root / '.checked-pairs.json', dict(snapshot, digest=object_hash(snapshot)))
    return notes


def author(worker, phase, instruction):
    path = worker.stage / 'shot-plan.json'
    plan = media.read_json(path)
    notes = []
    if phase == 'codex' and plan.get('objects'):
        # Existing work still goes through compilation, comparison and the author's review.
        return
    if not plan.get('objects') or phase == 'codex-repair':
        result = first_pass(worker, plan, phase, instruction)
        plan = result['plan']
        notes.append(result['notes'])
    if worker.count > 24 or phase in ('codex-self-review', 'codex-visual-repair'):
        notes.extend(refine(worker, phase, plan, instruction))
    if plan != media.read_json(path):
        atomic_json(path, plan)
    with (worker.stage / '制作记录.md').open('a', encoding='utf-8') as record:
        record.write(f'\n白模制作员 · {phase}\n' + '\n'.join(notes) + '\n')
