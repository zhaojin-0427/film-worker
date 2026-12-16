"""Shot-local image measurements shared by the author and the Blender compiler.

Input IDs and anatomical sides belong to detections, never to the draft cast.
None of the screen-space relations here establishes contact or depth.
"""
import math
from collections import Counter, defaultdict
from statistics import median


SIDES = {'L': 'left_', 'R': 'right_'}
MIN_CONFIDENCE = .60


def direct_poses(row, size, *, support=None, legacy=False):
    """Retain unrounded image data for geometry, without filling even short gaps."""
    if row.get('excluded'):
        return {}
    minimum = .45 if support is not None else MIN_CONFIDENCE
    ids = Counter(p['id'] for p in row['people'])
    poses = {}
    for person in row['people']:
        key = person['id']
        if (person.get('ambiguous') or ids[key] != 1 or person.get('box_source') == 'interpolated'
                or person.get('detection_confidence', 1) < .5):
            continue
        points = {name: (j['x'], j['y'], j['confidence']) for name, j in person['joints'].items()
                  if (j.get('source') == 'pose' or legacy and 'source' not in j) and minimum <= j['confidence'] <= 1
                  and j['x'] is not None and j['y'] is not None and 0 <= j['x'] < size[0] and 0 <= j['y'] < size[1]
                  and not name.endswith(('_ear', '_eye'))}
        if points:
            poses[key] = points
    if support is not None:
        # Isolate weak observations: neither limb targets nor serialized poses
        # should contain the below-threshold coordinates used for hints.
        support.extend(_support_samples(row, poses, size))
        poses = {key: {name: p for name, p in points.items() if p[2] >= MIN_CONFIDENCE}
                 for key, points in poses.items()}
        poses = {key: p for key, p in poses.items() if p}
    return poses


def _runs(events, cuts):
    groups = defaultdict(list)
    for n, label, value in events:
        runs = groups[label]
        if not runs or n in cuts or n != runs[-1][-1][0] + 1:
            runs.append([])
        runs[-1].append((n, value))
    for label, runs in groups.items():
        for run in runs:
            if len(run) >= 2:
                yield label, run


def _torso(points):
    lengths = [math.dist(points[side + 'shoulder'][:2], points[side + 'hip'][:2])
               for side in SIDES.values() if side + 'shoulder' in points and side + 'hip' in points]
    if lengths:
        return median(lengths)
    if 'left_shoulder' in points and 'right_shoulder' in points:
        return 1.5 * math.dist(points['left_shoulder'][:2], points['right_shoulder'][:2])
    return 0


def _nearest(wrist, arm):
    """Distance to the projected chain, retaining the segment or exposed endpoint."""
    shoulder, elbow, hand = arm
    if hand:
        yield math.dist(wrist, hand[:2]), 'wrist', hand[:2]
    if shoulder:
        yield math.dist(wrist, shoulder[:2]), 'shoulder', shoulder[:2]
    for part, a, b in (('upper_arm', shoulder, elbow), ('forearm', elbow, hand)):
        if not a or not b:
            continue
        x, y = b[0] - a[0], b[1] - a[1]
        length2 = x * x + y * y
        if length2 < 4:
            continue
        t = min(1., max(0., ((wrist[0] - a[0]) * x + (wrist[1] - a[1]) * y) / length2))
        point = a[0] + t * x, a[1] + t * y
        yield math.dist(wrist, point), part, point


def _unambiguous(choices, size):
    if not choices:
        return
    best = min(choices, key=lambda item: item[0])
    scale = min(size)
    close = [item for item in choices if item[0] - best[0] < .012 * scale]
    if len(close) == 1:
        return best
    # At a crop the tracker can duplicate the one visible arm as both sides.
    # Only consider a better complete chain of the SAME person at that edge.
    if (len(close) != 2 or close[0][1] != close[1][1] or not all(all(c[4]) for c in close)
            or min(min(p[0], size[0] - p[0]) for p in best[4]) > .08 * scale
            or max(math.dist(a[:2], b[:2]) for a, b in zip(close[0][4], close[1][4])) > .02 * scale):
        return

    def confidence(item):
        return sum(p[2] for p in item[4]) / 3

    best, other = sorted(close, key=confidence, reverse=True)
    if confidence(best) - confidence(other) >= .06:
        return best


def _reaches(frames, size):
    scale = min(size)
    for n, people in frames.items():
        if len(people) < 2:
            continue
        lengths = {k: _torso(p) for k, p in people.items()}
        arms = {(k, side): [points.get(prefix + j) for j in ('shoulder', 'elbow', 'wrist')]
                for k, points in people.items() for side, prefix in SIDES.items()}
        for (actor, side), (shoulder, _, wrist) in arms.items():
            if not wrist or not shoulder:
                continue
            opposite = arms[actor, 'R' if side == 'L' else 'L'][2]
            if opposite and math.dist(wrist[:2], opposite[:2]) < .012 * scale:
                continue
            extension = math.dist(shoulder[:2], wrist[:2])
            if extension < max(.04 * scale, .45 * lengths[actor]):
                continue
            hip = people[actor].get(SIDES[side] + 'hip')
            hanging = hip and math.dist(wrist[:2], hip[:2]) < .32 * lengths[actor]
            choices = []
            for (target, other), arm in arms.items():
                if target == actor:
                    continue
                match = min(_nearest(wrist[:2], arm), key=lambda item: item[0], default=None)
                if not match:
                    continue
                distance, part, point = match
                # A hand resting beside the actor's hip can appear to cross
                # another person's arm. Retain only wrist pairs in that case.
                if hanging and part != 'wrist':
                    continue
                radius = min(.09 * scale, max(.035 * scale, .34 * max(lengths[actor], lengths[target])))
                if distance > radius or math.dist(shoulder[:2], point) < distance + .35 * extension:
                    continue
                choices.append((distance, target, other, part, arm))
            if best := _unambiguous(choices, size):
                distance, target, other, part, _ = best
                yield n, (actor, side, target, other, part), distance


def reach_runs(frames, cuts, size):
    """Yield consecutive observations of one wrist and one specific target."""
    yield from _runs(_reaches(frames, size), cuts)


def reach_targets(rows, size):
    """Map frame -> (source ID, side) -> (target ID, side, part) for fitting."""
    frames, cuts = {}, set()
    previous = None
    for row in rows:
        n = row['frame']
        if previous != row.get('shot'):
            cuts.add(n)
        previous = row.get('shot')
        frames[n] = direct_poses(row, size)
    result = {}
    for (actor, side, target, other, part), run in reach_runs(frames, cuts, size):
        for n, _ in run:
            result.setdefault(n, {})[actor, side] = target, other, part
    return result


def _widths(frames, scale):
    for n, people in frames.items():
        for actor, p in people.items():
            if not all(k in p for k in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')):
                continue
            # Near profile, a tilted camera, a twist or a limb swap can change
            # the order of just one pair. Report neither a turn nor a yaw angle.
            trunk = _torso(p)
            shoulder = p['left_shoulder'][0] - p['right_shoulder'][0]
            hip = p['left_hip'][0] - p['right_hip'][0]
            down = min(p[s + 'hip'][1] - p[s + 'shoulder'][1] for s in SIDES.values())
            if (shoulder * hip <= 0 or abs(shoulder) < max(.02 * scale, .18 * trunk)
                    or abs(hip) < max(.012 * scale, .10 * trunk) or down < max(.04 * scale, .45 * trunk)):
                continue
            yield n, (actor, shoulder > 0), (shoulder, hip)


def width_runs(frames, cuts, size):
    """Only summarize mutually consistent left-minus-right widths in upright runs."""
    for (actor, _), run in _runs(_widths(frames, min(size)), cuts):
        if len(run) >= 3:
            shoulder, hip = zip(*(widths for _, widths in run))
            yield actor, run[0][0], run[-1][0], round(median(shoulder)), round(median(hip))


def _support_samples(row, people, size):
    """Find poses worth checking against a real floor, never infer a plane from y.

    The author sees a weak-point warning only. Unlike fitting targets, these
    location hints can use direct observations down to .45 during inversion.
    """
    n = row['frame']
    scale = min(size)
    for person in row['people']:
        actor = person['id']
        p = people.get(actor, {})
        for side, s in SIDES.items():
            if person.get('foot_state', {}).get(s + 'ankle') != 'support_candidate':
                continue
            shoulder, hip, foot = (p.get(s + k) for k in ('shoulder', 'hip', 'ankle'))
            if (shoulder and hip and foot and min(shoulder[2], hip[2], foot[2]) >= MIN_CONFIDENCE
                    and shoulder[1] + .04 * scale < hip[1] < foot[1] - .10 * scale):
                yield n, (actor, side + '脚候选'), True
    for actor, p in people.items():
        shoulders = [p[s + 'shoulder'] for s in SIDES.values() if s + 'shoulder' in p]
        hips = [p[s + 'hip'] for s in SIDES.values() if s + 'hip' in p]
        head = p.get('nose')
        if not shoulders or not hips or not head:
            continue
        sx, sy = (median(q[i] for q in shoulders) for i in (0, 1))
        hx, hy = (median(q[i] for q in hips) for i in (0, 1))
        if (abs(sx - hx) > .12 * scale and abs(sy - hy) < .3 * abs(sx - hx)
                and abs(head[1] - sy) < .5 * abs(sx - hx)
                and min(head[2], max(q[2] for q in shoulders), max(q[2] for q in hips)) >= MIN_CONFIDENCE):
            yield n, (actor, '横身，查头肩背'), True
            continue
        ankles = [p[s + 'ankle'] for s in SIDES.values() if s + 'ankle' in p]
        if (sy - hy < .06 * scale or head[1] <= hy or not ankles
                or min(q[1] for q in ankles) >= hy - .06 * scale):
            continue
        # A still ankle above the pelvis is not a planted foot. Check visible
        # wrists against the shoulder AND the head, not the bottom image edge.
        anchor = any(q[2] >= MIN_CONFIDENCE for q in [*ankles, *shoulders, head])
        if not any(s + 'wrist' in p for s in SIDES.values()):
            yield n, (actor, '倒置，双腕缺测'), anchor
        for side, s in SIDES.items():
            wrist, elbow, shoulder = (p.get(s + k) for k in ('wrist', 'elbow', 'shoulder'))
            if not (wrist and elbow and shoulder):
                continue
            drop = wrist[1] - max(shoulder[1], elbow[1], head[1])
            if drop > .015 * scale:
                weak = min(wrist[2], elbow[2], shoulder[2]) < MIN_CONFIDENCE
                yield n, (actor, '倒置，' + side + ('腕低（弱）' if weak else '腕低')), anchor


def support_runs(samples, cuts):
    for (actor, state), run in _runs(samples, cuts):
        anchors = [n for n, reliable in run if reliable]
        if len(anchors) >= 2:
            yield actor, run[0][0], run[-1][0], anchors[len(anchors) // 2], state
