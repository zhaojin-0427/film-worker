"""Conservative shot-local pairing of source detections and projected draft actors."""
import math
from collections import Counter, defaultdict
from itertools import groupby


# Use the two shoulders/hips as a unit. Anatomical left and right are often
# interchanged on turns, and a reaching hand can be closer to another actor.
GROUPS = (('nose',), ('left_shoulder', 'right_shoulder'), ('left_hip', 'right_hip'))
CORE = tuple(k for group in GROUPS for k in group)
SEED_COST = .42
FOLLOW_COST = .60
MARGIN = .10
FOLLOW_FRAMES = 4


def _inside(p, width, height):
    return 0 <= p[0] < width and 0 <= p[1] < height


def _observed(person, width, height):
    points = {}
    for name in CORE:
        joint = person['joints'].get(name)
        if joint and joint.get('source') == 'pose' and .45 <= joint.get('confidence', 0.) <= 1.:
            point = joint['x'], joint['y']
            if None not in point and _inside(point, width, height):
                points[name] = point
    return points


def _center(points, names):
    if len(names) == 1:
        return points[names[0]]
    a, b = (points[k] for k in names)
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def _torso(points, groups):
    centers = [_center(points, group) for group in groups if group]
    # Measure along the body, even during a cartwheel. For a cropped close-up
    # the head-to-shoulder distance is only part of the normalizing length.
    length = math.dist(centers[0], centers[-1])
    if not groups[2]:
        length *= 2
    return centers, length


def _cost(points, anchors, actor, width, height):
    names = [k for k in points if actor.get(k) and all(map(math.isfinite, actor[k]))]
    # A partially obscured shoulder can complete a crop but two shared
    # landmarks must still meet the source tracker's anchor confidence.
    if len(names) < 3 or len(anchors.intersection(names)) < 2:
        return math.inf
    if sum(_inside(actor[k], width, height) for k in names) < 2:
        return math.inf
    groups = [[k for k in group if k in names] for group in GROUPS]
    if not groups[1]:
        return math.inf
    observed, a = _torso(points, groups)
    projected, b = _torso(actor, groups)
    if min(a, b) < 8 or not .55 <= b / a <= 1.8:
        return math.inf
    # Reject opposing body axes, without assuming the head is above the hips.
    dx, dy = (v - u for u, v in zip(observed[0], observed[-1]))
    ex, ey = (v - u for u, v in zip(projected[0], projected[-1]))
    if dx * ex + dy * ey <= 0:
        return math.inf
    error = sum(map(math.dist, observed, projected)) / len(observed)
    return error / math.sqrt(a * b) + .12 * abs(math.log(b / a))


def _candidates(row, cast, width, height):
    if row.get('excluded') or not cast:
        return {}
    counts = Counter(p['id'] for p in row['people'])
    scores = {}
    for person in row['people']:
        if person.get('box_source') == 'interpolated' or person.get('detection_confidence', 1) < .30:
            continue
        points = _observed(person, width, height)
        if len(points) < 3:
            continue
        anchors = {k for k in points if person['joints'][k]['confidence'] >= .50}
        for actor, projected in cast.items():
            cost = _cost(points, anchors, projected, width, height)
            if cost <= FOLLOW_COST + MARGIN:
                key = actor, person['id']
                scores[key] = min(cost, scores.get(key, math.inf))
    # An ambiguous detection can veto an overlapping claim but should not
    # suppress a well-separated actor elsewhere in the image.
    usable = {p['id'] for p in row['people'] if not p.get('ambiguous') and counts[p['id']] == 1}
    unique = {}
    for (actor, track), cost in scores.items():
        if track not in usable or cost > FOLLOW_COST:
            continue
        if any(other < cost + MARGIN for (a, t), other in scores.items()
               if (a == actor and t != track) or (a != actor and t == track)):
            continue
        unique[actor, track] = cost
    return unique


def _supported(values):
    seeds = {f for f, cost in values.items() if cost <= SEED_COST}
    confirmed = {f for f in seeds if f - 1 in seeds or f + 1 in seeds}
    # Never jump a missing projection, an occlusion or a tie to confirm an
    # isolated detection on the other side. No synthetic gap filling here.
    for _ in range(FOLLOW_FRAMES):
        confirmed.update({n for f in confirmed for n in (f - 1, f + 1) if n in values})
    return confirmed


def _pair_shot(rows, projections, width, height, result):
    costs = defaultdict(dict)
    visible = defaultdict(set)
    for row in rows:
        frame = row['frame']
        result[frame] = {}
        for person in row['people']:
            visible[person['id']].add(frame)
        for pair, cost in _candidates(row, projections.get(frame), width, height).items():
            costs[pair][frame] = cost

    # Require a consecutive, low-error run in the shot. A weaker observation
    # can extend it in either direction but cannot start or change an identity.
    actors = defaultdict(set)
    confirmed = {}
    for (actor, track), values in costs.items():
        frames = _supported(values)
        if frames:
            actors[track].add(actor)
            confirmed[actor, track] = frames
    # A track cannot play two roles. A role can acquire a new ID after a
    # tracker reset, but cannot alternate between two coexisting people.
    tracks = defaultdict(set)
    for actor, track in confirmed:
        if len(actors[track]) == 1:
            tracks[actor].add(track)
    for actor in sorted(tracks):
        keys = tracks[actor]
        for track in keys:
            if any(not visible[track].isdisjoint(visible[other]) for other in keys if other != track):
                continue
            for frame in confirmed[actor, track]:
                result[frame][actor] = track


def pair_tracks(rows, projections, width, height) -> dict[int, dict[str, int]]:
    """Return actor -> source ID per source frame. No match leaves the draft intact."""
    result = {}
    for _, shot in groupby(rows, key=lambda row: row.get('shot')):
        _pair_shot(shot, projections, width, height, result)
    return result
