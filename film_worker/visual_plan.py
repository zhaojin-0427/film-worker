"""Direct image and JSON transport for unattended Windows sessions without desktop shell tools."""
import json
import math
import os
import subprocess
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from itertools import combinations, groupby
from pathlib import Path
from statistics import median
from threading import Event

import av
from PIL import Image, ImageDraw, ImageOps

from . import contact_checks, draft_review, job_metrics, media, model, motion_observations, quality
from .engineering_checks import EngineeringValidationError
from .preview_cache import valid_hashes
from .production_palette import prompt_table
from .protocol import digest
from .settings import atomic_json, object_hash
from .state import slot

SEGMENT_LIMIT = 112
SOURCE_ACTIONS = '''移动机位时，用分散在画面各处的静景特征和近景承重关节的连续投影联合校准推拉、摇移、滚转，考虑远近视差。遮挡后重新出现时，按前后的脸、衣着、肩髋朝向和运动方向续接角色，检测编号仅供局部参考。多人交叉先辨清各自躯干，再接同侧肢体。
保留近景裁切和画外位置。screen_h 按完整直立身高估算，可大于 1。anchor 是从根沿世界竖直方向的高度比例，0.92 只在直立时近似面部。倾身、腾空或倒置时从髋与支点推回根位置。原片重复画格逐人核对，整幅重复时相机和全场人物的根与全身姿态首尾设相同键。保留配角独立微动，停顿间即使只有一帧过渡也单独设键。
翻腾时逐侧跟住髋→膝→踝和鞋端轮廓，标出蹬离、过顶、交叉、屈膝、回落与出入画。根据鞋底朝向、遮挡次序和透视缩短，连续核对膝踝相对镜头的远近。短时遮挡从两端沿同侧骨链续接，保留弧顶与快速摆腿。丢点或腿交叉时不按屏幕左右换腿，不凭缺测推断落地或出画。
按连续髋宽、肩宽及左右次序分别校准骨盆 rot 和胸口 torso。以承重点为约束，同步设骨盆和胸腔的朝向、重心与双臂双腿的屈伸。由接地脚或掌头支点反推髋肩，核对两侧膝踝、肘腕和头位，换撑时分清离地和接地帧。侧身重叠、遮挡或单帧换序时看前后轮廓，不据此翻身或交换双手。
逐人沿自身肩→肘→腕追踪两手，手或物先入画就从首次可见帧设键。分清伸向谁的哪侧手、前臂、上臂、肩或道具。接近、保持、松开、收手时双方同步设键。换接触部位时对齐换点前后两帧的肘弯和手端轨迹，靠近时屈肘，避免前臂穿过对方胸口。松手后看被碰者的头相对髋向哪边避让，短时遮挡按前后肩线续接倾身。保留投影间距和纵深，近不等于接触。凭轮廓确认持物手，交接小件用独立单件和 handoffs。
手离肩后若袖口或衣缘仍被拉紧，同步给牵拉者的支撑脚、上身、伸手和被拉者的转背、抬肘、腾起设键，保持受力方向至实际松开。按肩髋中点的相对偏移核对牵拉者倾向，伸臂与躯干回正分开设键。从接近到松手逐人核对脚相对髋的位置、站距和两人近侧鞋的间距，按承重分段设换脚、迈步与站稳键。腾起时核对左右膝踝、两鞋高差和头顶留白。只在直接接触时填 reaches，隔衣牵拉的推断写进记录，不延长贴肩，不另建服饰。
翻腾按蓄力、离地、横身、倒置、回正和落地缓冲分设整身 rot 与重心键，防插值反转。看头肩背和手脚何时承重。宽跨步分清承重脚、跨出脚、下探、落掌和抬脚时刻。弱腕或缺测查原图，不猜支撑侧。
横身手撑转头撑，先看画面中头在腰哪侧、掌在头哪侧，沿掌肘肩认自身L/R。XYZ按Rz·Ry·Rx乘列向量。以身高为单位，脚底根→腰→颈→头顶的局部偏移约(0,.027,.496)、(0,-.039,.381)、(0,0,.124)，分别用rot、rot·torso、rot·torso·head旋转。由腰反推根，首帧及换撑逐键核对腰颈头和掌的画面投影，若左右相反，复查根的X俯仰、Z转角与胸背朝向。头顶触地与松手分别设键。掌面、头顶在各自承重期保持同一世界支点，投影随机位变化。随肩下沉调臂屈肘，共同承重时同时稳住两点，松手即解除掌面约束。腕点只定位前臂，遮挡时查前后帧，接触存疑不贴地。自由臂单独沿肩肘腕核对展开方向、肘腕高差和扫过身体的时刻，跟住头撑转体和离地手。
单手倒立翻转到坐地时，按原片脚→掌→掌脚→臀掌的支撑变化设键。稳撑时固定掌端落点，按臂长定肩髋高度，跟住胸口从朝地到朝上的翻转。展腿高点区分上举腿和横伸腿，逐腿看髋→膝→踝和鞋尖，分设展腿、屈膝、回落键，核对出画时刻及与旁人的间距。鞋底先触地时髋仍悬空，臀部落地后掌撑到实际松开。按掌端、鞋底和臀部各自的接触面定根位置，防悬空、入地、滑移。若落地回身，按头顶、髋位和肘腕轮廓先缓冲再收臂起身，保留转背时的肘弯。'''
SOURCE_MEASUREMENTS = ('holds 为原片高相似连续画格[首帧,末帧]，不要把前一运动帧并入。poses 为[源帧,[[局部编号,关节表],…]]，点为[原图x,y,置信度]，右下为正。'
                       'observations 为[样帧,核对项,编号,…]。腕近列两组编号和自身L/R，框贴边指画面边缘。'
                       '区间项续列[起帧,末帧,…]，肩髋横距列左右肩、左右髋的横坐标差中位数(自身L减R，像素)，'
                       '腕部接近列己侧、对方编号、对方侧、部位、腕到点或臂段的像素距离中位数，支撑核对列待查现象。'
                       'border_shift 为[起帧,末帧,边缘纹理dx,dy]像素。以上仅为二维线索，缺测不等于出画。')


class SelfReviewBlocked(EngineeringValidationError):
    def __init__(self, issues, *, coverage=''):
        self.issues = issues
        super().__init__('自检仍有严重偏差，禁止交付。' + coverage + '。'.join(
            f"F{row['start']}–{row['end']} {row['issue']}" for row in issues))


class ReviewFormatError(EngineeringValidationError):
    """The reply has no usable verdict. A valid block must never be retried as a pass."""


def sheets(root, frames, *, paired, numbers=None, prefix=None, detail=False, single_pass=False):
    """Every numbered frame is included. Crop nothing, lift only the dark reference half."""
    numbers = numbers or range(1, len(frames) + 1)
    count = len(numbers)
    width = (max(64, round(480 / max(1, frames.width_ratio))) if detail
             else max(84, min(224, round(4000 / math.sqrt(count)))))
    height = round(width * frames.width_ratio)
    height = max(48, min(height, 480 if detail else 256))
    cells = zip(numbers, frames.read(numbers), strict=True)
    if single_pass and not detail and frames.focus:
        # Decode in timeline order, but send cached detail pairs only on the large sheets.
        count -= len(frames.focus)
        cells = ((n, image) for n, image in cells if n not in frames.focus)
    columns = max(1, min(count, 1820 // width))
    row_height = height * (2 if paired else 1) + 18
    rows = max(1, 1750 // row_height)
    per_page = rows * columns
    pages = []
    prefix = prefix or ("pairs" if paired else "source")
    for index, (number, image) in enumerate(cells):
        cell = index % per_page
        if cell == 0:
            if single_pass and count - index < per_page:
                # Fit the last page to its actual cells without shrinking either image.
                left = count - index
                columns = min(range(math.ceil(left / rows), columns + 1),
                              key=lambda c: (c * math.ceil(left / c), -c))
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
            page.save(file, quality=89, optimize=single_pass)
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
    size = worker.timeline['display_size']
    if not (folder / 'report.json').is_file():
        return compact(dict(cuts=[], size=size, poses=[], review_frames=[]))
    report = media.read_json(folder / "report.json")
    visible = set(range(1, worker.count + 1) if numbers is None else numbers)
    cuts = visible.intersection(report.get('cuts', []))
    result = dict(cuts=sorted(cuts), size=size, poses=[],
                  review_frames=[n for n in report.get('review_frames', []) if n in visible])
    context = worker.root / 'scene/draft-context.json'
    if context.is_file() and (numbers is not None or worker.count <= SEGMENT_LIMIT):
        scan = media.read_json(context).get('cadence', {})
        if scan and scan.get('source_sha256') == worker.timeline.get('source_sha256'):
            runs = []
            # The two-frame overlap of adjacent authoring segments may not
            # cover a whole hold. Never bridge a gap in the supplied frames.
            for a, b in scan['runs']:
                first = None
                for f in range(a, b + 1):
                    if f not in visible:
                        continue
                    if first is None or f - 1 not in visible:
                        first = f
                    if f > first and (f == b or f + 1 not in visible):
                        runs.append([first, f])
            if runs:
                result['holds'] = runs
    frames, measured = {}, {}
    shifts, edges, support = {}, {}, []
    previous_shot = None
    last = max(visible, default=0)
    with (folder / "tracks.jsonl").open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if n > last:
                break
            if n not in visible:
                continue
            row = json.loads(line)
            if row['frame'] != n:
                raise EngineeringValidationError('动作轨道帧号与原片不一致')
            if n - 1 not in frames or previous_shot != row.get('shot'):
                cuts.add(n)
            previous_shot = row.get('shot')
            if n not in cuts and row.get('camera_shift'):
                shifts[n] = row['camera_shift']
            measured[n] = frames[n] = motion_observations.direct_poses(row, size, support=support)
            # Legacy coordinates without provenance can still illustrate a
            # frame, but cannot establish a reach, a turn or a support phase.
            if any('source' not in j for person in row['people'] for j in person.get('joints', {}).values()):
                frames[n] = _direct_poses(row, *size)
            for person in row['people']:
                if person['id'] in frames[n] and person.get('box'):
                    x, y, right, bottom = person['box']
                    gaps = x, y, size[0] - right, size[1] - bottom
                    sides = ''.join(side for gap, side in zip(gaps, '左上右下') if gap <= .01 * min(size))
                    if sides:
                        edges[n, person['id']] = sides

    # Track cuts also include omitted ranges, unlike the source cut list in the prompt.
    scale = min(size)
    peaks = _action_peaks(frames, cuts, scale)
    intervals = _intervals(peaks, measured, support, cuts, size)
    shifts = _border_motion(shifts, scale)
    if shifts:
        result['border_shift'] = shifts
    scores, ranked = {}, {}
    for n, people in frames.items():
        if not people:
            continue
        # Never infer a turn or a continuous group across a cut or an unseen gap.
        before = frames.get(n - 1, {}) if n not in cuts else {}
        after = frames.get(n + 1, {}) if n + 1 not in cuts else {}
        score, ranked[n] = _motion_rank(people, before, after, scale)
        if n in peaks:
            bonus, keys, _ = peaks[n]
            ranked[n].sort(key=lambda k: k not in keys)
            score += bonus
        scores[n] = score + 2 * (not before or not after)

    # Bound the serialized payload even for crowds. Leave room for both ends and
    # several turns, then prefer strong motion away from already selected poses.
    budget, limit = (12000, 24) if numbers is None else (6400, 16)
    overview = numbers is None and len(visible) > SEGMENT_LIMIT
    # A hand changing target or support can be important even when the two
    # observations are close together in a sparse, whole-film layout.
    base = .5 if overview and intervals else .35
    result['observations'] = []
    # Very long clips can spend the whole layout budget on candidate cuts
    # alone. All cuts still delimit measurements, even when the list is thinned.
    for field in ('cuts', 'review_frames'):
        while len(compact(result[field])) > budget // 4:
            result[field] = result[field][::2]
    remaining = budget - len(compact(result))
    spacing = max(3, len(visible) / limit)
    distance = dict.fromkeys(scores, spacing)
    ends = [min(scores), max(scores)] if scores else []
    while scores and len(result['poses']) < limit:
        n = ends.pop(0) if ends else max(scores, key=lambda f: scores[f] * (base + (1 - base) * distance[f] / spacing))
        del scores[n]
        selected = []
        _, keys, cue = peaks.get(n, (0, (), None))
        observations = [(keys, cue)] if cue else []
        observations.extend(intervals.get(n, []))
        actors = {key for participants, _ in observations for key in participants}
        # Reserve room for the pair, then include other people when there is space.
        slots = min(1 + len(scores), limit - len(result['poses']))
        for key in ranked[n]:
            points = frames[n][key]
            if overview:
                # Keep the participant chains. Bystander landmarks can locate
                # the cast without crowding out another action's picture.
                if key not in actors and key not in keys and selected:
                    points = {k: v for k, v in points.items() if k.endswith(('nose', 'shoulder', 'hip'))} or points
                elif any(label[1] == '腕部接近' for actors, label in intervals.get(n, []) if key in actors):
                    points = {k: v for k, v in points.items() if not k.endswith(('knee', 'ankle'))}
            person = [key, _rounded(points)]
            cap = remaining if len(selected) < 2 else remaining // slots
            if len(compact([n, selected + [person]])) + 1 <= min(cap, budget // 6):
                selected.append(person)
        if not selected:
            break
        result['poses'].append([n, selected])
        remaining -= len(compact([n, selected])) + 1
        included = dict(selected).keys()
        for participants, label in observations:
            if set(participants) <= included and len(compact(label)) + 1 <= remaining:
                result['observations'].append(label)
                remaining -= len(compact(label)) + 1
        for other in scores:
            distance[other] = min(distance[other], abs(n - other))
    result['poses'].sort()
    previous_edges = {}
    for n, people in result['poses']:
        for key, _ in people:
            sides = edges.get((n, key))
            cue = [n, '框贴边', key, sides]
            if sides and sides != previous_edges.get(key) and len(compact(cue)) + 1 <= remaining:
                result['observations'].append(cue)
                remaining -= len(compact(cue)) + 1
            previous_edges[key] = sides
    result['observations'].sort()
    return compact(result)


def _border_motion(shifts, scale):
    """Summarize only uninterrupted, measured border flow. Never bridge missing estimates."""
    spans = []
    for _, run in groupby(enumerate(shifts), key=lambda pair: pair[1] - pair[0]):
        numbers = [n for _, n in run]
        dx, dy = (round(sum(axis)) for axis in zip(*(shifts[n] for n in numbers)))
        if math.hypot(dx, dy) >= .02 * scale:
            spans.append([numbers[0] - 1, numbers[-1], dx, dy])
    return sorted(sorted(spans, key=lambda r: -math.hypot(*r[2:]))[:3])


def _pose_cues(people, scale):
    """Yield screen-space relations only. Proximity alone cannot establish a grip."""
    hands = []
    for key, points in sorted(people.items()):
        span = 0
        raised, inverted = {}, 0
        if 'left_shoulder' in points and 'right_shoulder' in points:
            span = math.dist(points['left_shoulder'][:2], points['right_shoulder'][:2])
        for side in ('left', 'right'):
            shoulder = points.get(side + '_shoulder')
            hip = points.get(side + '_hip')
            wrist = points.get(side + '_wrist')
            if wrist:
                hands.append((key, side[0].upper(), wrist[:2], span))
            if shoulder and hip:
                inverted = max(inverted, (shoulder[1] - hip[1]) / scale)
            if shoulder and wrist and shoulder[1] - wrist[1] > .04 * scale:
                raised[side[0].upper()] = (shoulder[1] - wrist[1]) / scale
        if inverted > .06:
            yield ('髋高于肩', key), inverted
        elif raised:
            yield ('腕高于肩', key, ''.join(raised)), max(raised.values())
    for (a, left, p, sa), (b, right, q, sb) in combinations(hands, 2):
        # Allow for a close-up. Coincident wrists of one detection can be duplicates.
        radius = max(.08 * scale, min(.2 * scale, .45 * max(sa, sb)))
        gap = math.dist(p, q)
        if gap <= radius and (a != b or gap):
            yield ('腕近', a, left, b, right), 1 - gap / radius


def _action_peaks(frames, cuts, scale):
    """Keep one extremum per uninterrupted observation and check both sides of the action."""
    runs, peaks = defaultdict(list), {}
    for n, people in frames.items():
        for cue, strength in _pose_cues(people, scale):
            groups = runs[cue]
            if not groups or n in cuts or n > groups[-1][-1][0] + 1:
                groups.append([])
            groups[-1].append((n, strength))

    def keep(n, score, keys, label=None):
        if n not in peaks or score > peaks[n][0]:
            peaks[n] = score, keys, label

    for cue, groups in runs.items():
        kind, actor = cue[:2]
        keys = cue[1::2]
        for group in groups:
            peak, strength = max(group, key=lambda p: p[1])
            bonus = {'髋高于肩': 11, '腕近': 7, '腕高于肩': 5}[kind]
            keep(peak, bonus + 3 * strength, keys, [peak, *cue])
            if kind == '腕高于肩':
                continue
            # Stop at a shot boundary or lost identity. A visible ankle after inversion
            # is an opportunity to inspect the landing, never proof of ground contact.
            for edge, step in ((group[0][0], -1), (group[-1][0], 1)):
                for n in range(edge + step, edge + step * 13, step):
                    if max(n, n - step) in cuts or not set(keys) <= frames.get(n, {}).keys():
                        break
                    people = frames[n]
                    if kind == '腕近':
                        if all(any(j.endswith('_wrist') for j in people[k]) for k in keys):
                            keep(n, 4, keys)
                            break
                    else:
                        points = people[actor]
                        if any(all(side + joint in points for joint in ('_shoulder', '_hip', '_ankle')) and
                               points[side + '_shoulder'][1] < points[side + '_hip'][1] < points[side + '_ankle'][1]
                               for side in ('left', 'right')):
                            keep(n, 8, keys, [n, '核对落地' if step > 0 else '核对支撑', actor])
                            break
    return peaks


def _rounded(points):
    return {name: [round(x), round(y), round(confidence, 2)] for name, (x, y, confidence) in points.items()}


def _direct_poses(row, width, height):
    people = motion_observations.direct_poses(row, (width, height), legacy=True)
    return {key: _rounded(points) for key, points in people.items()}


def _intervals(peaks, frames, support, cuts, size):
    """Use one representative picture per run. Keep coincident cues together."""
    intervals = defaultdict(list)

    def highlight(n, score, keys, label):
        old, actors, cue = peaks.get(n, (0, (), None))
        if score > old:
            peaks[n] = score, keys, None
            if cue:
                intervals[n].append((actors, cue))
        intervals[n].append((keys, label))

    for (actor, side, target, other, part), run in motion_observations.reach_runs(frames, cuts, size):
        first, last = run[0][0], run[-1][0]
        n = (first + last) // 2
        gap = round(median(distance for _, distance in run))
        highlight(n, 12 + min(5, len(run) / 2), (actor, target),
                  [n, '腕部接近', actor, first, last, side, target, other, part, gap])
    for actor, first, last, n, state in motion_observations.support_runs(support, cuts):
        score = 3 if state.endswith('脚候选') else 11 + min(last - first, 10)
        highlight(n, score, (actor,), [n, '支撑核对', actor, first, last, state])
    for actor, first, last, shoulder, hip in motion_observations.width_runs(frames, cuts, size):
        # Pair the widths with the interaction where possible, even if a
        # higher-scoring isolated wrist or inversion occupies the same frame.
        candidates = [n for n in range(first, last + 1) if n in intervals and
                      any(actor in keys and label[1] == '腕部接近' for keys, label in intervals[n])]
        n = max(candidates, key=lambda n: peaks[n][0]) if candidates else (first + last) // 2
        highlight(n, 4, (actor,), [n, '肩髋横距', actor, first, last, shoulder, hip])
    return intervals


def _motion_rank(people, before, after, scale):
    """Rank direct observations by continuity, joint reversals and nearby moving hands."""
    stable = people.keys() & (before.keys() | after.keys())
    hands = [(key, point[:2]) for key in stable for name, point in people[key].items() if name.endswith('_wrist')]
    near = {key for key, hand in hands for other, point in hands
            if key != other and math.dist(hand, point) < .08 * scale}
    motion = {}
    for key, points in people.items():
        left, right = before.get(key, {}), after.get(key, {})
        # Twice the displacement from a straight path peaks at a reversal.
        turn = max((math.hypot(*(left[k][i] + right[k][i] - 2 * points[k][i] for i in (0, 1)))
                    for k in points.keys() & left.keys() & right.keys()), default=0)
        # A stationary actor can hide another person's entrance from a frame-level detector.
        edge = before and after and (key in before) != (key in after)
        both_wrists = 'left_wrist' in points and 'right_wrist' in points
        motion[key] = min(4, turn / (.04 * scale)) + (key in near) + (5 if edge and both_wrists else 0)
    ranked = sorted(people, key=lambda k: (k not in stable, -motion[k], -len(people[k]), k))
    group = min(3, max(0, len(stable) - 1))
    return 1 + max(motion.values()) + .75 * group, ranked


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
        if worker.request.get('local_batch') and phase.startswith('codex-self-review-'):
            raise ReviewFormatError(f'自检分段 {phase} 返回的 JSON 无效，详见 {receipt.name}') from exc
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
    try:
        result = invoke(worker, phase, prompt, images)
        validate(result)
    except ReviewFormatError as exc:
        # Keep the original cache key so a later transport failure in a different
        # segment cannot cause this segment to be sent again.
        retry = prompt + f'\n上次未收到完整自检记录。{exc}。请仅补齐本段的 JSON 和 notes，保留原有判断。'
        result = invoke(worker, phase + '-format', retry, images)
        validate(result)
    evidence = {k: worker.env.get(k) for k in ('codex_model', 'codex_provider', 'reasoning_effort')}
    atomic_json(checkpoint, dict(model=evidence, answer=result, digest=object_hash([key, result, evidence])))
    return result


def check_notes(result):
    if not isinstance(result, dict) or not isinstance(result.get('notes'), str) or not result['notes'].strip():
        raise EngineeringValidationError('白模制作员未返回有效制作记录')


def check_review_format(answer):
    if not isinstance(answer, dict):
        raise ReviewFormatError('未返回 JSON 对象')
    # A refusal, a change request or a claim of serious defects needs the normal
    # semantic checks. Never clear such a verdict by asking for another one.
    if (answer.get('action') not in (None, 'pass') or 'handoffs' in answer
            or any(answer.get(k) for k in ('changes', 'issues', 'severity'))):
        return
    if not answer.get('action') or not isinstance(answer.get('notes'), str) or not answer['notes'].strip():
        raise ReviewFormatError('缺少 action 或有效制作记录')


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def normalize_parts(objects):
    """Keep the names of keyed group parts when converting them to the compiler's ordered lists."""
    def normalize(name, spec):
        if not isinstance(name, str) or not name.strip() or not isinstance(spec, dict):
            raise EngineeringValidationError(f'无效的场景物件或部件名称 {name!r}')
        if 'parts' not in spec:
            return
        parts = spec['parts']
        if isinstance(parts, dict):
            ordered = []
            for label, part in parts.items():
                if not isinstance(part, dict) or part.get('name', label) != label:
                    raise EngineeringValidationError(f'{name} 的部件 {label} 类型无效或名称冲突')
                ordered.append(dict(part, name=label))
            spec['parts'] = parts = ordered
        if not isinstance(parts, list):
            raise EngineeringValidationError(f'{name} 的 parts 必须为部件数组')
        for index, part in enumerate(parts, 1):
            if not isinstance(part, dict) or part.get('kind') not in ('group', 'box', 'sphere', 'cylinder', 'cone'):
                raise EngineeringValidationError(f'{name} 的第 {index} 个部件类型无效')
            normalize(part.get('name', str(index)), part)

    for name, spec in objects.items():
        normalize(name, spec)


def _overview_frames(count, shots, context):
    """Spend the existing overview slots on measured actions, then fill the largest gaps."""
    numbers = {1, count, *(shot[k] for shot in shots for k in ('start', 'end'))}
    target = len(numbers.union(range(1, count + 1, max(1, count // 32))))
    # A dense cut list can already contain almost all the uniform samples.
    # Keep every shot boundary, then prioritize motion cues over ordinary poses.
    cues = {n for n, label, *_ in context.get('observations', []) if label != '框贴边'}
    for n in sorted((n for n, _ in context['poses']), key=lambda f: f not in cues):
        if len(numbers) >= target:
            break
        numbers.add(n)
    for start, end, *_ in context.get('border_shift', []):
        if len(numbers.union((start, end))) <= target:
            numbers.update((start, end))
    while len(numbers) < target:
        ordered = sorted(numbers)
        a, b = max(zip(ordered, ordered[1:]), key=lambda pair: pair[1] - pair[0])
        numbers.add((a + b) // 2)
    return sorted(numbers)


def first_pass(worker, old, phase, instruction):
    frames = Frames(worker, False)
    measurements = motion_context(worker)
    if worker.count <= SEGMENT_LIMIT:
        numbers = range(1, worker.count + 1)
        scope = ('附图覆盖全部源帧。本次同时完成布局与动作关键帧，按转折、接触、交接和停顿设键。'
                 '用 uv 和 screen_h 或 depth 定位，执行端负责投影换算。省略不变字段，约 2400 token。')
    else:
        context = json.loads(measurements)
        numbers = _overview_frames(worker.count, old['shots'], context)
        shown = set(numbers)
        for field in ('cuts', 'review_frames'):
            context[field] = sorted(set(context[field]).intersection(shown))
        for field in ('poses', 'observations', 'border_shift'):
            if field in context:
                context[field] = [row for row in context[field] if row[0] in shown and
                                  (field != 'border_shift' or row[1] in shown)]
        measurements = compact(context)
        scope = ('本次只做全片布局。每轨先写首帧和关键转折，约 2000 token。'
                 '程序稍后按连续帧分段补充动作，只能细化已有轨道，不能增补人物。')
    pictures = sheets(worker.root, frames, paired=False, numbers=numbers, prefix='overview')
    reference = Path(__file__).with_name("skills") / "movie-shot-workflow/references/镜头表.md"
    schema = reference.read_text(encoding="utf-8").split("- 复杂场景")[0]
    prompt = f"""你是白模制作员，禁止执行任何工具、读写文件或委派。直接根据本次提供的图像和数据独立定稿。
按原片概览搭建镜头、人物与关键道具。源片 {worker.count} 帧，帧率 {worker.timeline['fps']}，每格标有源帧号。
用 JSON 对象返回，禁止代码块和省略号。格式 {{"action":"write","notes":"中文制作记录，含帧段、标定与残留偏差","plan":{{"objects":...,"shots":[...]}}}}。
候选切点只供参考。遮挡、甩动、闪光、转身和快速运镜时，空间连续就保持同一镜头、机位轨迹和人物 ID。
先建齐会入画的角色和关键道具，人物按身份固定配色，不随左右位置、遮挡或跟踪编号交换。保留进出画轨迹、前后层次、支撑面和动作转折。
{scope}持续手持可挂接前臂，交接或抛接用独立轨道。静止段保持。
确认水平地面时，本次就按角色在 support 填实际 ground_z（米），包括翻腾者，地面不明时省略。仅原片确认手贴对方时写 reaches，按接触处标定两人纵深，让手臂够到。同一只手从上臂移到肩膀等情况按真实换点帧分段，松手即结束。只因投影靠近不填。
优先把关键帧用于人物和交互物。保留支撑、遮挡、透视所需的几何，远景按主要轮廓合并，不逐个搭建装饰、文字和灯具。
复杂物件用 group，parts 为数组，如 [{{"name":"floor","kind":"box","size":[8,8,0.1],"at":[0,0,-0.05]}}]。不要使用图片贴片。{quality.L3_RULES}
{prompt_table()}
{schema}
候选镜头 {compact(old)}
{SOURCE_ACTIONS}
{SOURCE_MEASUREMENTS}{measurements}
{instruction}"""

    def validate(result):
        check_notes(result)
        candidate = result.get('plan')
        if (result.get('action') != 'write' or not isinstance(candidate, dict)
                or not isinstance(candidate.get('objects'), dict) or not candidate['objects']
                or not isinstance(candidate.get('shots'), list) or not candidate['shots']):
            raise EngineeringValidationError('镜头表缺少场景物件或镜头')
        normalize_parts(candidate['objects'])
        list(segments(candidate['shots'], worker.count))
        for shot in candidate['shots']:
            try:
                contact_checks.handoff_ranges(shot, candidate['objects'])
                contact_checks.reach_ranges(shot, candidate['objects'])
            except ValueError as exc:
                raise EngineeringValidationError(str(exc)) from exc

    return checked_call(worker, phase + '-layout', prompt, pictures, validate)


def segments(shots, count, limit=SEGMENT_LIMIT):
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
    """Show the compiler's effective calibration at real keys, without editing the plan."""
    inside = [key for key in track if start <= key['f'] <= end]
    if len(inside) > 7:
        inside = [inside[round(i * (len(inside) - 1) / 6)] for i in range(7)]
    before = [key for key in track if key['f'] < start]
    after = [key for key in track if key['f'] > end]
    selected = {key['f'] for key in before[-1:] + inside + after[:1]}
    # A pose-only predecessor does not locate the actor. Preserve the last position as well.
    position = next((key for key in reversed(before) if 'uv' in key or 'at' in key), None)
    if position:
        selected.add(position['f'])
    samples, calibration, camera = [], {}, {}
    for key in track:
        if 'at' in key:
            calibration = {}
        if 'uv' in key:
            if 'screen_h' in key or 'depth' in key:
                calibration = {'anchor': 0}
            calibration.update({k: key[k] for k in ('anchor', 'depth', 'screen_h') if k in key})
            key = {**calibration, **key}
        if any(k in key for k in ('eye', 'aim', 'lens', 'roll')):
            camera.update(key)
            key = camera.copy()
        if key['f'] in selected:
            samples.append(key)
    return samples


def segment_handoffs(shot, objects, start, end, ranges):
    """Replace only this segment's ownership, preserving both sides of spanning grips."""
    try:
        contact_checks.handoff_ranges(dict(shot, start=start, end=end, handoffs=ranges), objects)
    except ValueError as exc:
        raise EngineeringValidationError(str(exc)) from exc
    result = list(ranges)
    for row in shot.get('handoffs', []):
        if row['start'] < start:
            result.append(dict(row, end=min(start - 1, row['end'])))
        if row['end'] > end:
            result.append(dict(row, start=max(end + 1, row['start'])))
    try:
        contact_checks.reach_ranges(dict(shot, handoffs=result), objects)
    except ValueError as exc:
        raise EngineeringValidationError(str(exc)) from exc
    return sorted(result, key=lambda row: row['start'])


def _inherit_actor_anchors(updated, original):
    """Resolve edited projections in frame order, including earlier segments of this shot."""
    anchor = None
    for index, key in enumerate(updated):
        if 'at' in key:
            anchor = None
        elif 'uv' in key:
            if 'anchor' in key:
                anchor = key['anchor']
            elif 'screen_h' in key or 'depth' in key:
                old = original.get(key['f'], {})
                if anchor is not None and any(key.get(k) != old.get(k) for k in ('uv', 'screen_h', 'depth')):
                    updated[index] = dict(key, anchor=anchor)
                else:
                    # An unchanged layout calibration without an anchor resets to the feet.
                    anchor = None


def apply_changes(shot, start, end, answer, *, objects=None, check_only=False):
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
        actor = not camera and objects is not None and objects.get(name, {}).get('kind') == 'actor'
        keys = {k['f']: k for k in track}
        original = keys.copy() if actor else None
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
            if 'uv' in row or (actor and 'uv' in current):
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
        if actor:
            _inherit_actor_anchors(updated, original)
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
    peaks, errors, uncertain, required = [], [], [], set()
    if contacts.is_file():
        report = media.read_json(contacts)
        visibility = report.get('visibility', {})
        offscreen = set(visibility.get('offscreen_frames', []))
        if 'risk_frames' in visibility:
            # Includes contacts for which the camera projection failed.
            required.update(visibility['risk_frames'])
        else:
            for row in report.get('unresolved', []):
                required.update(range(row['start'], row['end'] + 1))
        offscreen.difference_update(required)
        for key in ('peak_frames', 'focus_frames'):
            peaks.extend(n for n in report.get(key, []) if n in required)
        # A peak may be off screen while part of the same handoff remains visible.
        for _, run in groupby(enumerate(sorted(required)), lambda item: item[1] - item[0]):
            numbers = [n for _, n in run]
            peaks.append(numbers[len(numbers) // 2])
        for key in ('peak_frames', 'focus_frames'):
            peaks.extend(n for n in report.get(key, []) if n not in offscreen)
        peaks = list(dict.fromkeys(peaks))
    tracking = worker.root / 'motion/report.json'
    if tracking.is_file():
        uncertain.extend(row['focus'] for row in media.read_json(tracking).get('issues', [])
                         if row['kind'] in ('identity', 'crowd_limit'))
    alignment = worker.root / 'motion/alignment.json'
    if alignment.is_file():
        data = media.read_json(alignment)
        if data.get('source_sha256') != worker.timeline['source_sha256']:
            raise ValueError('关节投影与当前原片不一致')
        threshold = .05 * min(worker.timeline['display_size'])
        errors.extend(row['frame'] for row in sorted(data.get('samples', []), key=lambda item: -item['median_px'])
                      if row['median_px'] >= threshold)
        uncertain.extend(data.get('risk_frames', []))
    return (peaks, errors, uncertain), required


def focus_frames(priority, numbers):
    """Share three detail strips across risks in this batch. Each covers its neighbours too."""
    visible = set(numbers)
    spacing = max(3, len(visible) // 8)
    focus = []
    while len(focus) < 3:
        before = len(focus)
        for group in priority:
            candidates = [n for n in group if n in visible]
            if not candidates:
                continue
            selected = next((n for n in candidates if all(abs(n - f) >= spacing for f in focus)), candidates[0])
            focus.append(selected)
            visible.difference_update(range(selected - 2, selected + 3))
            if len(focus) == 3:
                break
        if len(focus) == before:
            break
    return focus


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
    single_pass = reviewing and worker.request.get('local_batch', False)
    final = single_pass or (reviewing and '本轮只复核' in instruction)
    priority, required = risk_frames(worker) if paired else ([], set())
    scope, snapshot, targeted = None, None, None
    if reviewing:
        scope, snapshot = review_scope(worker)
        if scope is not None:
            scope.update(neighbours(required, worker.count))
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
            focus = focus_frames(priority, numbers) if paired else []
            detail = paired and len(numbers) <= 6
            if focus and not detail:
                frames.focus = {n for f in focus for n in (f - 1, f, f + 1) if n in numbers}
            # Source context may overlap. The writable frame ranges never do.
            visible = numbers if paired or scope is not None else range(max(shot['start'], start - 2),
                                                                        min(shot['end'], end + 2) + 1)
            images = sheets(worker.root, frames, paired=paired, numbers=visible, prefix=tag, detail=detail,
                            single_pass=single_pass)
            if frames.focus:
                images += sheets(worker.root, frames, paired=True, numbers=sorted(frames.focus),
                                 prefix=tag + '-detail', detail=True, single_pass=single_pass)
                frames.focus.clear()
            tasks.append((shot, numbers, tag, images, focus, visible))
        if paired:
            frames.finish()

    stop_dispatch = Event()

    def run(task):
        shot, numbers, tag, images, focus, visible = task
        start, end = numbers[0], numbers[-1]
        mode = ('每格上为原片，下为白模。逐帧核对可见穿模、接触、位置、朝向、裁切、遮挡及动作连续性。'
                if paired else '原片连续帧。范围外相邻帧只供衔接参考。逐人核对身份、前后遮挡、出入画和支撑脚。'
                               '按同一镜头的运镜细化转向、接触、交接和停顿，动作跨段时核对两端速度及重心，避免换人或跳变。')
        if single_pass:
            mode += '附图已从对比片解出，按源帧号合并大小图，逐帧核对整段。'
        if focus:
            mode += f'重点对照 F{compact(focus)} 及相邻画面。算法提示只用来定位，凭可见差异判断。'
        if single_pass and (risks := [n for n in numbers if n in required]):
            mode += (f'本段可能入画或无法确定的相交、脱手风险在 {frame_ranges(risks)}。'
                     '仅以对比画面为依据。画外接触、遮挡下无法确认的现象和轻微偏差只记入 notes。')
            if any(entry['start'] <= n <= entry['end'] for entry in shot.get('reaches', []) for n in risks):
                mode += '核对原片中手与对方肩、臂或腕的接触是否在白模里明显分离。'
        if phase == 'codex':
            mode += SOURCE_ACTIONS + ('如有明确交接，补充本段全部持物时间。可在 patch 中单独给出 handoffs 数组或同时修改 changes，'
                     '例 [{"object":"物件ID","actor":"人物ID","side":"R","start":起帧,"end":末帧}]。'
                     '仅无挂接的独立单件小道具，各边不超过 0.4 米。角色自身 L/R，同时最多两手。'
                     f"当前镜头持物声明 {compact(shot.get('handoffs', []))}。")
            reaches = [entry for entry in shot.get('reaches', []) if entry['start'] <= end and entry['end'] >= start]
            ground = {actor: spec['ground_z'] for actor, spec in (shot.get('support') or {}).items()
                      if spec.get('ground_z') is not None}
            if reaches or ground:
                mode += (f'本段布局只读，人物接触 {compact(reaches)}，各人地面高度（米）{compact(ground)}。'
                         '按原图核对可达距离与支撑变化，接触中的手不可同时交接物品。')
        if final:
            response = '''本轮只复核，禁止改动轨道。确实存在明显穿模、角色缺失、严重动作错位等影响交付的问题，必须阻断，返回
{"action":"block","notes":"严重可见问题","issues":[{"start":起帧,"end":末帧,"source":"原片可见现象","difference":"白模具体可见偏差或量化差值","fix":"本段修正措施"}]}。
禁止仅记录严重问题。纯遮挡、微差或仅有推测时不阻断，在 pass 的 notes 注明依据。'''
        else:
            tracks = {'$camera': shot['camera'], **shot['tracks']}
            objects = {key: {field: value for field, value in spec.items() if field != 'parts'}
                       for key, spec in plan['objects'].items() if key in tracks}
            samples = {name: sample_track(keys, start, end) for name, keys in tracks.items()}
            dense = [name for name, keys in tracks.items() if len(keys) == shot['end'] - shot['start'] + 1]
            response = f"""对有确切依据的明显偏差做连续修正。严禁把可见穿模或严重偏差仅记在 notes 中放行。
若修改，给 {{"action":"patch","notes":"中文修改记录","changes":{{"对象ID":[{{"f":帧号,"pose":{{"torso":[角度,0,0]}}}}]}}}}。
只给需要修改的字段，限本段。先处理最重要的转折，约 1200 token 内。不要返回完整镜头表。
轨道用世界坐标 at 米或左上原点的 uv 比例搭配 screen_h 或 depth。人物在同一镜头同一轨道改动 uv 或重标定时，
省略 anchor 沿用当前定位点，切回脚底须显式写 anchor=0。切镜或从 at 切回 uv 时重新标定。
rot、pose 为本地XYZ角度绝对值，
朝向 -Y，Z 朝上，前伸手臂为负 X。pose 允许 torso、head、upper_arm.L/R、forearm.L/R、thigh.L/R、shin.L/R。
相机 $camera 可用 eye、aim、lens、roll。密集轨道 {compact(dense)} 每帧已有键，避免单帧跳变。其余轨道线性插值。
对象和挂接关系 {compact(objects)}。有父物体时 at、rot 使用父级局部坐标，不要修改为 uv。
轨道抽样（含邻键，uv 已展开继承标定）{compact(samples)}
{SOURCE_MEASUREMENTS}{motion_context(worker, visible)}
{projection_context(worker, numbers) if paired else ''}"""
        prompt = f"""你是白模制作员，只根据附图和数据判断，不使用工具，不委派。{mode}
范围 {frame_ranges(numbers)}，每格底部是源帧号。{shot['description']}。{instruction}
执行端另行处理其它片段。本次只核对以上帧号，不能跨过未附图的帧段。自动定稿，不安排人工复核。
使用 JSON，不要代码块。可通过时只给 {{"action":"pass","notes":"实际核对的帧段及偏差"}}。
{response}
{quality.L3_RULES}
{prompt_table()}"""

        def validate(answer):
            if single_pass:
                check_review_format(answer)
            check_notes(answer)
            if 'handoffs' in answer and (phase != 'codex' or answer.get('action') != 'patch'):
                raise EngineeringValidationError('仅连续帧制作时可修改持物声明')
            if final and answer.get('action') == 'block':
                for row in blocking_issues(answer, start, end):
                    if any(n not in numbers for n in range(row['start'], row['end'] + 1)):
                        raise EngineeringValidationError('阻断范围越过未附图的帧段')
                if single_pass:
                    # The other slot can finish while checked_call is writing this checkpoint.
                    stop_dispatch.set()
                return
            if answer.get('issues') or answer.get('severity') in ('serious', 'critical', 'severe', 'block'):
                raise EngineeringValidationError('有严重偏差时不得放行，请按本轮要求返回修正或阻断')
            if 'handoffs' in answer:
                segment_handoffs(shot, plan['objects'], start, end, answer['handoffs'])
                if answer.get('changes', {}) == {}:
                    return
            if final and answer.get('action') != 'pass':
                raise EngineeringValidationError('最后一轮复核只接受 pass 或含可见证据的 block')
            apply_changes(shot, start, end, answer, objects=plan['objects'], check_only=True)
            if answer['action'] == 'patch' and any(key['f'] not in numbers
                    for keys in answer['changes'].values() for key in keys):
                raise EngineeringValidationError('修改越过未附图的帧段')

        try:
            return checked_call(worker, tag, prompt, images, validate)
        except EngineeringValidationError as exc:
            if single_pass:
                raise
            retry = prompt + f'\n上次分段答复不符合镜头约束，请仅修正本段。原因是 {exc}'
            return checked_call(worker, tag + '-fix', retry, images, validate)

    # Read one snapshot in parallel. Merge in time order only after every range is valid.
    answers = [None] * len(tasks)
    failure = None
    completed = worker.count - sum(len(numbers) for _, numbers in batches)
    slots = min(2, worker.request['model_slots'])
    window = slots if single_pass else len(tasks)
    dispatched = 0
    jobs = {}
    with ThreadPoolExecutor(max_workers=slots) as pool:
        while True:
            # Keep local reviews out of the executor queue so a block only leaves in-flight work.
            while dispatched < len(tasks) and len(jobs) < window and not stop_dispatch.is_set():
                jobs[pool.submit(run, tasks[dispatched])] = dispatched
                dispatched += 1
            if not jobs:
                break
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for future in done:
                index = jobs.pop(future)
                try:
                    answers[index] = future.result()
                except (ValueError, RuntimeError, OSError) as exc:
                    if not single_pass:
                        raise
                    # A later confirmed block takes precedence over a timeout.
                    failure = failure or exc
                    continue
                completed += len(batches[index][1])
                worker.progress('codex_author' if phase == 'codex' else phase.replace('-', '_'), completed, worker.count)
    if single_pass:
        job_metrics.record_review_coverage(worker.root, completed, worker.count)
    issues = [issue for (_, numbers), answer in zip(batches, answers, strict=True)
              if answer and answer['action'] == 'block' for issue in blocking_issues(answer, numbers[0], numbers[-1])]
    if issues:
        coverage = f'已核对 {completed}/{worker.count} 帧，未送出 {len(tasks) - dispatched} 段。' if single_pass else ''
        raise SelfReviewBlocked(issues, coverage=coverage)
    if failure:
        raise failure
    notes, pending = [], set()
    for (shot, numbers), answer in zip(batches, answers, strict=True):
        if answer['action'] == 'patch':
            if 'handoffs' in answer:
                shot['handoffs'] = segment_handoffs(shot, plan['objects'], numbers[0], numbers[-1], answer['handoffs'])
            if answer.get('changes'):
                apply_changes(shot, numbers[0], numbers[-1], answer, objects=plan['objects'])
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
        normalize_parts(plan['objects'])
        if plan != media.read_json(path):
            atomic_json(path, plan)
        return
    if phase == 'codex-self-review' and not plan.get('objects'):
        raise EngineeringValidationError('自检时缺少镜头表物件，禁止重新起稿')
    if not plan.get('objects') or phase == 'codex-repair':
        result = first_pass(worker, plan, phase, instruction)
        plan = result['plan']
        notes.append(result['notes'])
    if worker.count > SEGMENT_LIMIT or phase in ('codex-self-review', 'codex-visual-repair'):
        notes.extend(refine(worker, phase, plan, instruction))
    readonly = phase == 'codex-self-review' and worker.request.get('local_batch')
    if not readonly and plan != media.read_json(path):
        atomic_json(path, plan)
    with (worker.stage / '制作记录.md').open('a', encoding='utf-8') as record:
        record.write(f'\n白模制作员 · {phase}\n' + '\n'.join(notes) + '\n')
