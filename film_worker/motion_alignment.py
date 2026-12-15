"""Compare L3 pivots in camera space to measured, unambiguous source joints."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from statistics import median


# L3 has no separate hand or foot pivot. Using the mesh tips as wrists or ankles
# would introduce a systematic error even with an exact pose.
PIVOTS = {f"{side}_{name}": f"{part}.{suffix}"
          for side, suffix in (("left", "L"), ("right", "R"))
          for name, part in (("shoulder", "upper_arm"), ("elbow", "forearm"),
                             ("hip", "thigh"), ("knee", "shin"))}
MIN_CONFIDENCE = .60
MAX_RELATIVE_ERROR = .35
PAIR_MARGIN = .15
MIN_SPAN = 8
SCALE_RANGE = (.5, 2.)
PAIR_RISKS = {'ambiguous_cast', 'ambiguous_scene', 'behind_camera', 'ambiguous_pair',
              'identity_conflict', 'no_close_actor', 'unconfirmed_pair'}


def _span(points):
    xs, ys = zip(*points)
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def _score(points, actor, width, height):
    if not points.keys() <= actor.keys():
        return math.inf
    span = _span(points.values())
    if span < MIN_SPAN or not SCALE_RANGE[0] <= _span(actor[k] for k in points) / span <= SCALE_RANGE[1]:
        return math.inf
    if sum(0 <= actor[k][0] < width and 0 <= actor[k][1] < height for k in points) < 2:
        return math.inf
    return median(math.dist(p, actor[k]) for k, p in points.items()) / span


def _match_cast(observed, cast, width, height):
    # Never force a full assignment. A runner-up on either side can veto a match.
    scores = {key: {name: _score(points, actor, width, height) for name, actor in cast.items()}
              for key, points in observed.items() if len(points) >= 2}
    for key, points in observed.items():
        if (len(points) < 3 or not any(k.endswith('_shoulder') for k in points)
                or not any(k.endswith('_hip') for k in points)):
            yield key, None, 'insufficient_joints'
            continue
        costs = scores[key]
        name = min(costs, key=costs.get)
        best = costs[name]
        if best > MAX_RELATIVE_ERROR:
            yield key, None, 'no_close_actor'
        elif (any(cost < best + PAIR_MARGIN for other, cost in costs.items() if other != name)
              or any(other[name] < best + PAIR_MARGIN for track, other in scores.items() if track != key)):
            yield key, None, 'ambiguous_pair'
        else:
            yield key, name, None


def _frame(row, project, width, height):
    people = row['people']
    if not people:
        return [], Counter(no_detection=1), False
    multi = len(people) > 1
    if (row.get('excluded') or any(p.get('ambiguous') for p in people)
            or len({p['id'] for p in people}) != len(people)):
        return [], Counter(ambiguous_cast=len(people)), multi
    observed = {p['id']: {name: (j['x'], j['y']) for name, j in p['joints'].items()
                          if name in PIVOTS and j['source'] == 'pose' and j['confidence'] >= MIN_CONFIDENCE
                          and 0 <= j['x'] < width and 0 <= j['y'] < height}
                for p in people}
    if not any(len(points) >= 2 for points in observed.values()):
        return [], Counter(insufficient_joints=len(people)), multi
    cast = project(row['frame'], {k: p for points in observed.values() for k, p in points.items()})
    if not cast:
        return [], Counter(ambiguous_scene=len(people)), multi
    if not isinstance(next(iter(cast.values())), dict):  # Original single-actor projector.
        if multi:
            return [], Counter(ambiguous_scene=len(people)), multi
        cast = {None: cast}
    multi = multi or len(cast) > 1
    if multi:
        pairs = _match_cast(observed, cast, width, height)
    else:
        pairs = [(next(iter(observed)), next(iter(cast)), None)]
    samples, rejected = [], Counter()
    for key, name, reason in pairs:
        if reason:
            rejected[reason] += 1
            continue
        points, projected = observed[key], cast[name]
        if not points.keys() <= projected.keys():
            rejected['behind_camera'] += 1
            continue
        offset = {k: [round(u - x, 2) for u, x in zip(projected[k], point, strict=True)]
                  for k, point in points.items()}
        samples.append(dict(frame=row['frame'], track=key, actor=name, offset_px=offset))
    return samples, rejected, multi


def compare(rows, project, width, height):
    frames, candidates = [], defaultdict(set)
    multi_tracks = set()
    for number, row in enumerate(rows, 1):
        if row['frame'] != number:
            raise ValueError('姿态轨迹帧号不连续')
        samples, rejected, multi = _frame(row, project, width, height)
        shot = row.get('shot')
        frames.append((shot, samples, rejected, multi))
        for sample in samples:
            candidates[shot, sample['track'], sample['actor']].add(number)
        if multi:
            multi_tracks.update((shot, p['id']) for p in row['people'])

    # Look in both directions so the first frame of a stable run is measurable.
    # Contradictory sustained pairings invalidate the track within this shot.
    actors = defaultdict(set)
    for (shot, key, name), numbers in candidates.items():
        if any(n + 1 in numbers for n in numbers):
            actors[shot, key].add(name)
    errors, measured, risks = [], [], {}
    skipped, skipped_people = Counter(), Counter()
    partial = multi_assessed = multi_pairs = 0
    for number, (shot, samples, rejected, multi) in enumerate(frames, 1):
        count = 0
        for sample in samples:
            key = sample['track']
            # A temporary single-person view must not reset the established cast.
            if (shot, key) in multi_tracks and sample['actor'] is not None:
                numbers = candidates[shot, key, sample['actor']]
                if number - 1 not in numbers and number + 1 not in numbers:
                    rejected['unconfirmed_pair'] += 1
                    continue
                if len(actors[shot, key]) != 1:
                    rejected['identity_conflict'] += 1
                    continue
            distances = [math.hypot(*delta) for delta in sample['offset_px'].values()]
            errors.extend(distances)
            sample['median_px'] = round(median(distances), 2)
            measured.append(sample)
            count += 1
        if not count:
            skipped[rejected.most_common(1)[0][0]] += 1
        elif rejected:
            partial += 1
        multi_assessed += int(multi and count > 0)
        multi_pairs += int(count > 1)
        if 'no_detection' not in rejected:
            skipped_people.update(rejected)
        reasons = rejected.keys() & PAIR_RISKS
        if reasons:
            risks[number] = sorted(reasons)
    return dict(assessed_frames=len(frames) - sum(skipped.values()), assessed_people=len(measured),
                multi_assessed_frames=multi_assessed, multi_pair_frames=multi_pairs, partial_frames=partial,
                joints=len(errors), skipped=dict(skipped), skipped_people=dict(skipped_people),
                risk_frames=list(risks), risk_reasons={str(n): reasons for n, reasons in risks.items()},
                multi_thresholds=dict(min_joints=3, min_consecutive_frames=2, min_span_px=MIN_SPAN,
                                      scale_range=list(SCALE_RANGE), max_median_over_span=MAX_RELATIVE_ERROR,
                                      min_margin_over_span=PAIR_MARGIN),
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
        if not scene.camera:
            return None
        result = {}
        for key, actor in actors.items():
            if actor['torso'].hide_render:
                continue
            projected = result[key] = {}
            for name in points:
                part = actor[PIVOTS[name]]
                if part.hide_render:
                    continue
                p = world_to_camera_view(scene, scene.camera, part.matrix_world.translation)
                if p.z > 0 and math.isfinite(p.x) and math.isfinite(p.y):
                    projected[name] = (p.x * width, (1 - p.y) * height)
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
                notes="投影减原片直接检测值，单位为原片像素。多人只计镜内连续、双向唯一且尺度接近的配对。"
                      "跳过的人物不参与误差统计，低偏差不能证明身份或动作正确。")
    temp = folder / "alignment.partial"
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(folder / "alignment.json")
