"""Check for a continuous pull on a visible contour after a declared shoulder touch."""
import numpy as np

if __package__:
    from .motion_fit import CHAINS, _observed
else:
    from motion_fit import CHAINS, _observed


def _sample(gray, size, points):
    xy = points * (np.array(gray.shape[::-1]) / size)
    if (xy < 0).any() or (xy >= gray.shape[::-1]).any():
        return
    x, y = np.moveaxis(xy.astype(int), -1, 0)
    return gray[y, x].astype(float)


def _edge(gray, size, wrist, arm):
    # The hand rests over the contour at first. Later the same contrasting
    # material moves in front of the fingertips. No fixed colour is assumed.
    down = arm[::-1] * [-1, 1] * np.sign(arm[0])
    core = wrist + np.arange(-3, 2)[:, None] * arm / 10
    below = wrist + (np.arange(2, 6)[:, None, None] * arm + np.array([2, 3])[:, None] * down) / 10
    ahead = wrist + (np.arange(5, 8)[:, None, None] * arm + np.arange(-1, 2)[:, None] * down) / 10
    levels = _sample(gray, size, np.vstack((core, below.reshape(-1, 2), ahead.reshape(-1, 2))))
    if levels is not None:
        hand, cloth, front = (np.median(p) for p in np.split(levels, [len(core), len(core) + below.size // 2]))
        if abs(hand - cloth) >= 45:
            return hand, hand - cloth, (hand - front) / (hand - cloth), wrist + .43 * arm + .06 * down


def _sleeve(gray, size, palm, elbow, shoulder, length, sign, hand, contrast):
    # A projection near an elbow is insufficient. Require a connected strip
    # up to that elbow and a separate background on the outside of the bend.
    ray = elbow - palm
    distance = np.linalg.norm(ray)
    if (not .35 * length < distance < 1.85 * length or ray[0] * sign < .2 * length
            or ray[1] > -.12 * length or (shoulder[0] - elbow[0]) * sign < .3 * length
            or not .4 * length < np.linalg.norm(shoulder - elbow) < 1.6 * length):
        return False
    axis = palm + np.arange(1, 10)[:, None] * ray / 10
    outer = axis + ray[::-1] * [1, -1] * sign * (.38 * length / distance)
    levels = _sample(gray, size, np.stack((axis, outer)))
    if levels is None:
        return False
    inside, outside = (hand - levels) / contrast
    return (inside > .45).sum() >= 7 and np.median(inside - outside) > .6


def _person(sample, identity):
    people = [p for p in sample['people'] if p['id'] == identity]
    if (len(people) == 1 and not people[0].get('ambiguous') and people[0].get('box_source') != 'interpolated'
            and people[0].get('detection_confidence', 0) >= .5):
        return people[0]


def evidence(motion, shot, row):
    """Return the onset of the opposite sleeve and per-frame image guides, never depth."""
    edge, end = row['end'], shot['end']
    if row.get('part') != 'shoulder' or end - edge < 6:
        return
    rows = motion.shot_rows[edge - shot['start']:]
    if len(rows) != end - edge + 1 or not rows[0].get('shot'):
        return
    times = [r.get('time_s') for r in rows]
    if (any(t is None for t in times) or not all(a < b for a, b in zip(times, times[1:]))
            or times[-1] - times[0] > .700001):
        return
    pairs = motion.extension_context[1]
    a, b = row['actor'], row['target']
    s, t = (pairs.get(end, {}).get(name) for name in (a, b))
    if s is None or t is None or s == t:
        return
    # The bent torso can temporarily lose its 3D pairing, but both original
    # tracks must have been paired together before and after the occlusion.
    anchors = set()
    for f in range(max(row['start'], edge - 6), edge + 1):
        ids = pairs.get(f, {})
        if (motion.shot_rows[f - shot['start']].get('shot') != rows[0]['shot']
                or ids.get(a, s) != s or ids.get(b, t) != t):
            return
        if a in ids and b in ids:
            anchors.add(f)
    if not any(f - 1 in anchors for f in anchors):
        return
    source = CHAINS[4 if row['side'] == 'L' else 6]
    target = CHAINS[6 if row['target_side'] == 'L' else 4]
    signals, switch = {}, None
    size = motion.size
    for f, sample in enumerate(rows, edge):
        ids, gray = pairs.get(f, {}), sample.get('luma')
        if (sample['frame'] != f or sample.get('shot') != rows[0]['shot'] or sample.get('excluded')
                or gray is None or gray.ndim != 2 or ids.get(a) != s or ids.get(b, t) != t
                or any(name not in (a, b) and identity in (s, t) for name, identity in ids.items())):
            return
        actor, other = _person(sample, s), _person(sample, t)
        match = getattr(motion, 'reaches', {}).get(f, {}).get((s, row['side']))
        if not actor or not other or match and match[0] != t:
            return
        points = [_observed(actor, k, size, .6) for k in source]
        if not all(points):
            return
        shoulder, elbow, wrist = np.array(points, dtype=float)
        upper, arm = elbow - shoulder, wrist - elbow
        length = np.linalg.norm(arm)
        if (length < .06 * min(size) or not .6 * length < np.linalg.norm(upper) < 1.5 * length
                or abs(arm[0]) < .8 * length or upper @ arm < .8 * np.linalg.norm(upper) * length):
            return
        profile = _edge(gray, size, wrist, arm)
        if profile is None:
            return
        hand, contrast, front, palm = profile
        if b not in ids:
            # A loose garment may extend beyond the fitted torso box. Reject
            # unrelated silhouettes when there is no 3D pairing to confirm it.
            if not other.get('box'):
                return
            x0, y0, x1, y1 = other['box']
            if not (x0 - length < palm[0] < x1 + length and y0 - length < palm[1] < y1):
                return
        if f == edge:
            sign, polarity, start, previous = np.sign(arm[0]), np.sign(contrast), palm, palm
            continue
        if (sign * arm[0] <= 0 or polarity * contrast <= 0 or np.linalg.norm(palm - previous) > .65 * length):
            return
        previous = palm
        tip = None
        if front > .5:
            joint, tip = (_observed(other, k, size, c) for k, c in zip(target, (.5, .45)))
            if b not in ids or joint is None or tip is None:
                return
            tip = np.array(tip, dtype=float)
            if not _sleeve(gray, size, palm, tip, np.array(joint), length, sign, hand, contrast):
                return
            if switch is None:
                switch = f
        elif switch is not None:
            return
        signals[f] = shoulder, elbow, wrist, tip
    if (switch is not None and edge + 3 < switch <= end - 2 and start[1] - palm[1] > .65 * length
            and signals[switch][3][1] - tip[1] > .5 * length):
        return switch, signals
