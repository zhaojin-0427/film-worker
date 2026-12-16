"""Screen evidence for a short lateral hand-and-foot plant turning onto the head."""
import math
from dataclasses import dataclass
from itertools import pairwise

if __package__:
    from .motion_fit import CHAINS, _observed
else:
    from motion_fit import CHAINS, _observed


@dataclass(frozen=True)
class Evidence:
    j: int
    opening: dict[str, tuple[float, float]]
    closing: dict[str, tuple[float, float]]
    release: int
    free_arm: tuple | None = None


def _direct(person):
    return (person.get('box_source') != 'interpolated'
            and .5 <= person.get('detection_confidence', 0.) <= 1.)


def _identity(person, row):
    key = person.get('id')
    if (key is not None and not person.get('ambiguous') and person['detection_confidence'] >= .6
            and sum(p.get('id') == key for p in row['people']) == 1):
        return key


def _opening(row, size):
    h = size[1]
    for p in row['people']:
        if not _direct(p) or (key := _identity(p, row)) is None:
            continue
        for j in (4, 6):
            names = ('nose', *CHAINS[j], *CHAINS[j - 4], CHAINS[10 - j][0], *CHAINS[6 - j])
            points = {k: _observed(p, k, size, .6) for k in names}
            if not all(points.values()):
                continue
            nose, shoulder, elbow, wrist, hip, knee, foot, far, pelvis, _, ankle = points.values()
            dx = shoulder[0] - hip[0]
            if (abs(dx) > .18 * h and abs(shoulder[1] - hip[1]) < .75 * abs(dx)
                    and (far[0] - pelvis[0]) * dx > 0 and ankle[1] < foot[1] - .12 * h
                    and (hip[0] - foot[0]) * dx > 0 and abs(wrist[0] - foot[0]) > .42 * h
                    and hip[1] < knee[1] < foot[1] and abs(foot[1] - wrist[1]) < .105 * h
                    and wrist[1] > .85 * h and abs(wrist[0] - shoulder[0]) < .15 * h
                    and shoulder[1] + .045 * h < elbow[1] < wrist[1] - .06 * h
                    and math.dist(nose, shoulder) < .18 * h and nose[1] < wrist[1] - .16 * h):
                yield key, j, points


def _plants(row, size, anchor):
    """Any second credible wrist in the support area makes the sample unsafe."""
    for p in row['people']:
        if _direct(p):
            for j in (4, 6):
                wrist = _observed(p, CHAINS[j][2], size, .5)
                if (wrist and abs(anchor[1] - wrist[1]) < .07 * size[1]
                        and math.dist(anchor, wrist) < .125 * size[1]):
                    yield p, j, wrist


def _head(person, size, j, opening):
    # Weak shoulder and hip detections only corroborate a compact inverted
    # torso. Require a clear forearm and the face just above the planted wrist.
    h = size[1]
    names = ('nose', *CHAINS[j])
    points = {k: _observed(person, k, size, c) for k, c in zip(names, (.52, .42, .6, .6))}
    hip, knee = (_observed(person, k, size, .42) for k in CHAINS[j - 4][:2])
    if not (all(points.values()) and hip and knee):
        return
    nose, shoulder, elbow, wrist = points.values()
    side = math.copysign(1, opening[names[1]][0] - opening[CHAINS[j - 4][0]][0])
    if (knee[1] < hip[1] < shoulder[1] - .15 * h and abs(shoulder[0] - hip[0]) < .15 * h
            and nose[1] > max(shoulder[1] + .035 * h, opening['nose'][1] + .09 * h)
            and .015 * h < wrist[1] - nose[1] < .11 * h and wrist[1] > .84 * h
            and .06 * h < side * (wrist[0] - nose[0]) < .32 * h
            and math.dist(shoulder, nose) < .18 * h and math.dist(shoulder, elbow) < .22 * h
            and .065 * h < wrist[1] - elbow[1] < .24 * h and abs(elbow[0] - wrist[0]) < .11 * h):
        return points


def _lift(row, size, j, closing, final):
    # A lost track can date the release, never supply an ID or target joint.
    h = size[1]
    _, e, w = CHAINS[j]
    matches = 0
    for p in row['people']:
        if not _direct(p):
            continue
        elbow = _observed(p, e, size, .5)
        wrist = _observed(p, w, size, .6)
        if (elbow and wrist and math.dist(elbow, closing[e]) < .14 * h
                and abs(wrist[0] - closing[w][0]) < .10 * h
                and .075 * h < closing[w][1] - wrist[1] < .26 * h
                and .04 * h < math.dist(wrist, elbow) < .22 * h):
            if not p.get('ambiguous') and _identity(p, row) != final:
                return False
            matches += 1
    return matches == 1


def _changed(before, after, size, wrist):
    if after.get('repeat_previous'):
        return False
    a, b = before.get('luma'), after.get('luma')
    if a is None or b is None:
        return a is b
    if a.shape != b.shape or a.ndim != 2:
        return False
    height, width = a.shape
    x, y = int(wrist[0] * width / size[0]), int(wrist[1] * height / size[1])
    r = max(1, round(.05 * height))
    region = slice(max(0, y - r), y + r + 1), slice(max(0, x - r), x + r + 1)
    difference = abs(a.astype(float) - b)
    return difference[region].mean() > max(8., 1.2 * difference.mean())


def _free_arm(people, j, size):
    """Read a raised free arm only from the two identified, grounded poses."""
    h = size[1]
    chains = []
    for person in people:
        shoulder, elbow, wrist = (_observed(person, key, size, c)
                                  for key, c in zip(CHAINS[10 - j], (.45, .50, .48)))
        plant = _observed(person, CHAINS[j][0], size, .42)
        if not shoulder or not elbow or not plant:
            return
        side = math.copysign(1, shoulder[0] - plant[0])
        if (not .08 * h < side * (shoulder[0] - plant[0]) < .34 * h
                or not .07 * h < side * (elbow[0] - shoulder[0]) < .22 * h
                or not .025 * h < shoulder[1] - elbow[1] < .18 * h
                or wrist and (not .04 * h < side * (wrist[0] - elbow[0]) < .20 * h
                              or not .02 * h < elbow[1] - wrist[1] < .16 * h)):
            return
        chains.append((shoulder, elbow, wrist))
    a, b = chains
    if any(math.dist(x, y) > .045 * h for x, y in zip(a, b) if x and y):
        return
    if a[2] or b[2]:
        return b if b[2] else a


def evidence(rows, size, fps) -> Evidence | None:
    """Return direct pixel samples at the first frame and immediately before release."""
    if (len(rows) < 8 or not math.isfinite(fps) or fps <= 0 or not .25 <= len(rows) / fps <= 1.2
            or not rows[0].get('shot') or any(r.get('excluded') or r.get('shot') != rows[0]['shot']
                or r['frame'] != rows[0]['frame'] + i for i, r in enumerate(rows))):
        return
    h = size[1]
    for i, row in enumerate(rows[:3]):
        options = list(_opening(row, size))
        if len(options) != 1:
            return
        key, arm, points = options[0]
        if not i:
            first, j, opening = key, arm, points
        elif (key != first or arm != j or any(math.dist(points[k], p) > .05 * h for k, p in opening.items())):
            return

    wrist = CHAINS[j][2]
    anchor = opening[wrist]
    plants = {}
    for i, row in enumerate(rows):
        matches = list(_plants(row, size, anchor))
        if not matches:
            continue
        if len(matches) != 1 or matches[0][1] != j:
            return
        person, _, point = matches[0]
        opposite = _observed(person, CHAINS[10 - j][2], size, .5)
        if opposite and opposite[1] >= anchor[1] - .08 * h:
            return
        elbow = _observed(person, CHAINS[j][1], size, .5)
        if not elbow or elbow[1] >= point[1] - .045 * h or math.dist(elbow, point) >= .25 * h:
            return
        plants[i] = person
    if not plants or any(b - a - 1 > .16 * fps for a, b in pairwise(plants)):
        return
    last = max(plants)
    if (last - 1 not in plants or last < len(rows) // 2 or not 2 <= len(rows) - last - 1 <= .30 * fps):
        return
    final = _identity(plants[last], rows[last])
    if final is None or _identity(plants[last - 1], rows[last - 1]) != final:
        return
    # A new number may confirm the same local contact after a dropout. Never
    # join two coexisting tracks or silently switch to a third performer.
    for i, p in plants.items():
        if not p.get('ambiguous') and _identity(p, rows[i]) not in (first, final):
            return
    if first != final:
        tracks = [{p.get('id') for p in row['people'] if not p.get('ambiguous')} for row in rows]
        old_end = max(i for i, ids in enumerate(tracks) if first in ids)
        new_start = next(i for i, ids in enumerate(tracks) if final in ids)
        if new_start <= old_end + 1:
            return

    prior, closing = (_head(plants[i], size, j, opening) for i in (last - 1, last))
    if (not prior or not closing or any(math.dist(closing[k], p) > .045 * h for k, p in prior.items())
            or not _changed(rows[last], rows[last + 1], size, closing[wrist])
            or not all(_lift(r, size, j, closing, final) for r in rows[last + 1:last + 3])):
        return
    arm = _free_arm((plants[last - 1], plants[last]), j, size)
    return Evidence(j, opening, closing, rows[last + 1]['frame'], arm)
