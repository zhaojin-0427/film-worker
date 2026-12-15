"""Shot-local identity association, camera motion and two-sided gap recovery."""
import math
from collections import Counter, defaultdict, deque
from statistics import median

from .motion_pose import JOINTS, MAX_PEOPLE, unknown


MAX_GAP = 3
MAX_GAP_SECONDS = .18
ANCHOR_CONFIDENCE = .50
MAX_MATCH_COST = .54
AMBIGUITY_MARGIN = .05
NEW_TRACK_COST = .60
MAX_HISTORIES = 4 * MAX_PEOPLE


def position(joint):
    return joint["x"], joint["y"]


def reliable(joint):
    return joint["source"] == "pose" and joint["confidence"] >= ANCHOR_CONFIDENCE


def person_height(person):
    return max(1., person["box"][3] - person["box"][1])


def _center(person):
    x1, y1, x2, y2 = person["box"]
    return (x1 + x2) / 2, (y1 + y2) / 2


def _match_cost(history, person, time_s):
    last_time, last = history[-1]
    x, y = _center(last)
    scale = max(person_height(person), person_height(last))
    dx = dy = 0.
    if len(history) == 2:
        t, previous = history[0]
        u, v = _center(previous)
        factor = min(2., (time_s - last_time) / (last_time - t))
        dx, dy = (x - u) * factor, (y - v) * factor
    a, b, c, d = last["box"]
    u, v, w, h = person["box"]
    overlap = max(0, min(c + dx, w) - max(a + dx, u)) * max(0, min(d + dy, h) - max(b + dy, v))
    iou = overlap / max(1., (c - a) * (d - b) + (w - u) * (h - v) - overlap)
    dist = math.dist((x + dx, y + dy), _center(person)) / scale
    distances = []
    for name in JOINTS[5:]:
        first, second = last["joints"][name], person["joints"][name]
        if reliable(first) and reliable(second):
            distances.append(math.dist((first["x"] + dx, first["y"] + dy), position(second)) / scale)
    pose = median(distances) if len(distances) >= 2 else dist
    if min(dist, pose) > .5 or (iou < .05 and min(dist, pose) > .24):
        return math.inf
    return .35 * dist + .45 * pose + .2 * (1 - iou) + .35 * (time_s - last_time)


def _area(person):
    x1, y1, x2, y2 = person["box"]
    return max(1., (x2 - x1) * (y2 - y1))


def _assignment(costs):
    """Rectangular Hungarian assignment. Each detection also has its own new-ID column."""
    n, m = len(costs), len(costs[0])
    # Column zero is the root of each alternating path. Indices here are 1-based.
    u, v, owner = [0.] * (n + 1), [0.] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        owner[0] = row
        slack, parent = [math.inf] * (m + 1), [0] * (m + 1)
        seen = set()
        column = 0
        while owner[column]:
            seen.add(column)
            i = owner[column]
            delta, best = math.inf, 0
            for j, cost in enumerate(costs[i - 1], 1):
                if j in seen:
                    continue
                reduced = cost - u[i] - v[j]
                if reduced < slack[j]:
                    slack[j], parent[j] = reduced, column
                if slack[j] < delta:
                    delta, best = slack[j], j
            if not best:
                return math.inf, []
            for j in range(m + 1):
                if j in seen:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            column = best
        while column:
            owner[column] = owner[parent[column]]
            column = parent[column]
    chosen = [None] * n
    for j, i in enumerate(owner[1:]):
        if i:
            chosen[i - 1] = j
    return -v[0], chosen


class IdTracker:
    def __init__(self):
        self.histories = {}
        self.next_id = 1
        self.previous_time = None

    def assign(self, people, time_s, *, cut=False):
        self.histories = {key: history for key, history in self.histories.items()
                          if not cut and time_s - history[-1][0] <= .32}
        previous_time, self.previous_time = self.previous_time, time_s
        if not people:
            return
        keys = list(self.histories)
        costs, candidates = [], []
        for i, person in enumerate(people):
            row = [_match_cost(self.histories[key], person, time_s) for key in keys]
            if len(keys) > 1 or len(people) > 1:
                # A small background detection can fall inside a foreground box.
                for j, cost in enumerate(row):
                    if cost > MAX_MATCH_COST:
                        continue
                    last = self.histories[keys[j]][-1][1]
                    row[j] += .15 * abs(math.log(_area(person) / _area(last)))
            row = [cost if cost <= MAX_MATCH_COST else math.inf for cost in row]
            candidates.append([j for j, cost in enumerate(row) if cost < math.inf])
            row.extend([math.inf] * len(people))
            row[len(keys) + i] = NEW_TRACK_COST
            costs.append(row)
        total, matches = _assignment(costs)
        demand = Counter(j for choices in candidates for j in choices)
        for i, j in enumerate(matches):
            # Check the best complete alternative for this observation, including
            # an unmatched detection competing for another person's track.
            contested = len(candidates[i]) > 1 or any(demand[k] > 1 for k in candidates[i])
            if contested:
                chosen, costs[i][j] = costs[i][j], math.inf
                alternative, _ = _assignment(costs)
                costs[i][j] = chosen
                if alternative - total < AMBIGUITY_MARGIN:
                    people[i]["ambiguous"] = True
                    continue
            if j >= len(keys):
                continue
            last_time, last = self.histories[keys[j]][-1]
            reappeared = len(keys) > 1 and last_time != previous_time
            if (contested or reappeared) and sum(reliable(last["joints"][k]) and reliable(people[i]["joints"][k])
                                                 for k in JOINTS[5:]) < 3:
                people[i]["ambiguous"] = True
            else:
                people[i]["id"] = keys[j]
        for p in people:
            if "id" not in p:
                p["id"] = self.next_id
                self.next_id += 1
            if not p.get("ambiguous"):
                self.histories.setdefault(p["id"], deque(maxlen=2)).append((time_s, p))
        if len(self.histories) > MAX_HISTORIES:
            latest = sorted(self.histories, key=lambda key: self.histories[key][-1][0], reverse=True)
            self.histories = {key: self.histories[key] for key in latest[:MAX_HISTORIES]}


def _lk(first, second, points):
    import cv2
    import numpy as np

    moved, status, error = cv2.calcOpticalFlowPyrLK(first, second, points, None, winSize=(21, 21), maxLevel=3)
    valid = ((status[:, 0] == 1) & (error[:, 0] < 18) & np.isfinite(moved).all(axis=1)
             & (moved >= 0).all(axis=1) & (moved < second.shape[::-1]).all(axis=1))
    return moved, valid


def camera_shift(previous, current, scale):
    """Estimate translation from a consensus of border features; decline unstable estimates."""
    import cv2
    import numpy as np

    h, w = previous.shape
    mask = np.full_like(previous, 255)
    mask[h // 6:5 * h // 6, w // 6:5 * w // 6] = 0
    corners = cv2.goodFeaturesToTrack(previous, 96, .01, 10, mask=mask)
    if corners is None or len(corners) < 8:
        return None
    pts = corners[:, 0, :]
    moved, valid = _lk(previous, current, pts)
    delta = (moved - pts)[valid]
    if len(delta) < 8:
        return None
    shift = np.median(delta, axis=0)
    if np.mean(np.linalg.norm(delta - shift, axis=1) < 2.) < .55:
        return None
    return (shift / scale).round(3).tolist()


def scene_flow(previous, current, scale):
    """Texture vectors for obscured shots, independent of human identities and joints."""
    import cv2
    import numpy as np

    corners = cv2.goodFeaturesToTrack(previous, 48, .015, max(6, min(previous.shape) // 12))
    if corners is None:
        return []
    old = corners[:, 0, :]
    moved, valid = _lk(previous, current, old)
    returned, back = _lk(current, previous, np.where(valid[:, None], moved, old))
    valid &= back & (np.linalg.norm(returned - old, axis=1) <= 1.0)
    vectors = np.hstack((old[valid] / scale, moved[valid] / scale))
    return vectors[:16].round(2).tolist()


def flow_bridge(gray, start, end, times, max_error):
    """Only return paths whose independent forward and backward passes agree throughout."""
    import numpy as np

    if not 1 <= len(gray) - 2 <= MAX_GAP or not 0 < times[-1] - times[0] <= MAX_GAP_SECONDS:
        return {}

    def follow(images, points):
        valid = np.ones(len(points), dtype=bool)
        path = [np.asarray(points, dtype=np.float32)]
        for a, b in zip(images, images[1:]):
            moved, success = _lk(a, b, path[-1])
            valid &= success
            path.append(np.where(valid[:, None], moved, path[-1]))
        return np.stack(path), valid

    forward, valid = follow(gray, start)
    backwards, success = follow(gray[::-1], end)
    backwards = backwards[::-1]
    error = np.linalg.norm(forward - backwards, axis=2).max(axis=0)
    valid &= success & (error <= np.asarray(max_error))
    t = ((np.asarray(times) - times[0]) / (times[-1] - times[0]))[:, None, None]
    blended = (1 - t) * forward + t * backwards
    return {i: (blended[1:-1, i], float(error[i])) for i in np.flatnonzero(valid)}


class GapRepair:
    def __init__(self):
        self.history = deque(maxlen=MAX_GAP + 2)

    def add(self, row, gray, scale):
        import numpy as np

        if self.history and self.history[-1][0]["shot"] != row["shot"]:
            self.history.clear()
        current = {p["id"]: p for p in row["people"]}
        self.history.append((row, gray, current))
        groups = defaultdict(list)
        for key, person in current.items():
            if person.get("ambiguous"):
                continue
            for name, end in person["joints"].items():
                if not reliable(end):
                    continue
                for gap in range(len(self.history) - 1):
                    old, _, people = self.history[-2 - gap]
                    if row["time_s"] - old["time_s"] > MAX_GAP_SECONDS:
                        break
                    if key not in people:
                        if any(p.get("ambiguous") for p in people.values()):
                            break
                        continue
                    previous = people[key]
                    if previous.get("ambiguous"):
                        break
                    start = previous["joints"][name]
                    if start["source"] == "unknown":
                        continue
                    if gap and reliable(start):
                        groups[gap].append((key, name, start, end))
                    break
        for gap, items in groups.items():
            window = list(self.history)[-gap - 2:]
            starts = np.array([position(start) for _, _, start, _ in items]) * scale
            ends = np.array([position(end) for _, _, _, end in items]) * scale
            tolerance = [min(6., max(1.5, .025 * person_height(current[key]) * min(scale)))
                         for key, _, _, _ in items]
            paths = flow_bridge([g for _, g, _ in window], starts, ends,
                                [r["time_s"] for r, _, _ in window], tolerance)
            for i, (points, error) in paths.items():
                key, name, start, end = items[i]
                for (target, _, people), point in zip(window[1:-1], points):
                    if key not in people:
                        first = window[0][2][key]
                        fraction = ((target["time_s"] - window[0][0]["time_s"]) /
                                    (row["time_s"] - window[0][0]["time_s"]))
                        box = [round(a + (b - a) * fraction, 2) for a, b in zip(first["box"], current[key]["box"])]
                        people[key] = dict(id=key, box=box, detection_confidence=0., box_source="interpolated",
                                           joints={k: unknown() for k in JOINTS})
                        target["people"].append(people[key])
                    joint = people[key]["joints"][name]
                    x, y = point / scale
                    confidence = min(.40, min(start["confidence"], end["confidence"]) * .8 ** gap)
                    joint.update(x=round(float(x), 2), y=round(float(y), 2), source="flow",
                                 confidence=round(confidence * (1 - .5 * error / tolerance[i]), 4),
                                 anchors=[window[0][0]["frame"], row["frame"]],
                                 flow_error_px=round(error / min(scale), 3))
