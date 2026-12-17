"""Calibrate a moving shot against a near support and distant image features."""
from dataclasses import dataclass

import numpy as np

if __package__:
    from .contact_math import _rotations, contacts
    from .motion_fit import _chain, _pixels, _same_view
    from .support_cartwheel import _low
    from .support_inversion import _plant
else:
    from contact_math import _rotations, contacts
    from motion_fit import _chain, _pixels, _same_view
    from support_cartwheel import _low
    from support_inversion import _plant


def _background(row, size):
    gray = row['luma'].astype(float)
    h, w = gray.shape
    mask = np.ones((h, w), bool)
    mask[round(.72 * h):] = False
    for person in row['people']:
        if person.get('box'):
            x, y, u, v = np.array(person['box']) * np.tile((w, h), 2) / np.tile(size, 2)
            mask[max(int(y), 0):int(v) + 1, max(int(x), 0):int(u) + 1] = False
    patches = np.lib.stride_tricks.sliding_window_view
    return patches(gray, (9, 9)), patches(mask, (9, 9)).all(axis=(2, 3))


def _features(row, size, matrix, depth):
    """Sample textured tiles across the frame and back-project onto a distant plane."""
    grid, clear = _background(row, size)
    step = np.asarray(size) / row['luma'].shape[::-1]
    image, patches = [], []
    for y, x in zip(*np.nonzero(clear[::5, ::5])):
        tile = grid[y * 5, x * 5]
        if tile.std() < 10:
            continue
        image.append((np.array([x, y]) * 5 + 4.5) * step)
        patches.append(tile)
    if len(patches) < 5:
        return
    rays = np.column_stack((image, np.ones(len(image))))
    world = (depth * rays - matrix[:, 3]) @ np.linalg.inv(matrix[:, :3]).T
    return step, world, patches


def _matches(first, row, size, matrix):
    """Match to the first picture directly, so occlusions cannot accumulate drift."""
    step, world, patches = first
    grid, clear = _background(row, size)
    predicted = _pixels(matrix, world)
    points, targets = [], []
    for point, guess, tile in zip(world, predicted, patches):
        if not np.isfinite(guess).all():
            continue
        x, y = np.rint(guess / step - 4.5).astype(int)
        if x < -9 or y < -6:
            continue
        x0, y0 = max(0, x - 9), max(0, y - 6)
        area = np.s_[y0:y + 7, x0:x + 10]
        v, u = np.nonzero(clear[area])
        if len(u) < 2:
            continue
        errors = np.abs(grid[area][v, u] - tile).mean(axis=(1, 2))
        k = errors.argmin()
        far = (u - u[k])**2 + (v - v[k])**2 > 4
        if errors[k] > 12 or not far.any() or errors[far].min() < errors[k] * 1.3 + 2:
            continue
        points.append(point)
        targets.append((np.array([x0 + u[k], y0 + v[k]]) + 4.5) * step)
    if len(points) < 5 or np.ptp(targets, axis=0)[0] < .32 * size[0]:
        return
    return np.asarray(points), np.asarray(targets)


@dataclass(frozen=True)
class Anchors:
    j: int
    tip: np.ndarray
    center: np.ndarray
    palm: np.ndarray
    head: np.ndarray
    head_on: int
    last_hand: int
    transforms: dict

    def delta(self, pose, time):
        if time <= self.last_hand:
            return self.palm - _chain(pose, self.j, self.tip)[2, :2]
        return self.head - _head(pose, self.center)


def _head(pose, center):
    return pose[9, :2, :3] @ center + pose[9, :2, 3]


def lateral_offset(view, point, zoom, depth):
    """Undo zoom parallax at a moving extra's own depth, on the horizontal plane."""
    right, _, backward = view[:3, :3].T
    offset = point - view[:3, 3]
    distance = -offset @ backward
    axis = np.cross([0., 0., 1.], backward)
    if distance <= 0 or abs(axis @ right) < .5:
        raise ValueError('Cannot preserve foreground projection')
    delta = (offset @ right) * zoom * (depth / distance - 1) / (1 + zoom)
    return axis * (delta / (axis @ right))


def _align(matrix, source, target, matches, stationary, size):
    # Share a horizontal transform with the foreground. Couple a focal
    # adjustment to a dolly so scale at the support plane stays unchanged.
    height = size[1]
    depth = matrix[2, :3] @ source + matrix[2, 3]
    if depth <= 0:
        return
    points, pixels = matches
    if len(stationary):
        points = np.vstack((points, stationary))
        pixels = np.vstack((pixels, _pixels(matrix, stationary)))
    rays = np.zeros((121, 3))
    rays[:, 2] = np.radians(np.linspace(-12., 12., len(rays)))
    rotations = _rotations(rays)
    trial = (points - np.r_[target, 0.]) @ rotations + np.r_[source[:2], 0.]
    image = trial @ matrix[:, :3].T + matrix[:, 3]
    zoom = np.arange(-16, 17)[:, None, None] * .01
    distance = image[..., 2] + depth * zoom
    if distance.min() <= 0:
        return
    mid = np.asarray(size) / 2
    slope = (image[..., :2] - image[..., 2:] * mid) / height
    factor = (1 + zoom) / distance
    errors = sum((slope[..., i] * factor - (pixels[:, i] - mid[i]) / height)**2 for i in range(2))
    # Limit the influence of a moving or repeated texture. Give each side
    # equal weight even when one side of the picture has more features.
    cost = np.minimum(errors[..., :len(matches[0])], .08**2)
    left = matches[1][:, 0] < matches[1][:, 0].mean()
    score = cost[..., left].mean(2) + cost[..., ~left].mean(2) + (.10 * zoom[..., 0])**2
    if len(stationary):
        fixed = errors[..., -len(stationary):]
        score += 2 * fixed.mean(2)
        score[fixed.max(2) > .045**2] = np.inf
    score[~np.isfinite(score)] = np.inf
    z, k = np.unravel_index(score.argmin(), score.shape)
    if (k in (0, len(rays) - 1) or not score[z, k] < .007
            or np.median(errors[z, k, :len(matches[0])]) > .035**2):
        return
    turn = rotations[k]
    return turn, np.r_[target - turn[:2, :2] @ source[:2], 0.], float(zoom[z, 0, 0]), depth


def dual_arm(pose, anchors, shapes, scale, floor):
    """Keep the head grounded while closing the arm chain at the same palm XY."""
    j = anchors.j
    target = _head(pose, anchors.center) + anchors.palm - anchors.head
    if np.linalg.norm(target - _chain(pose, j, anchors.tip)[2, :2]) > .12 * scale:
        return
    twist = np.radians(np.arange(-24, 25, 2))
    angles, trials, valid = _plant(pose, j, anchors.tip, shapes[j + 1].vertices,
                                   np.tile(target, (len(twist), 1)), twist, floor, scale, None)
    cost = np.sum(angles**2, axis=(1, 2))
    candidates = np.flatnonzero(valid)
    for i in candidates[np.argsort(cost[candidates], kind='stable')]:
        if not contacts(shapes, trials[i], .0001 * scale):
            return trials[i]


def calibrate(keys, axes, matrices, support, geometry, floor, tip, center, rows, size, stationary):
    """Reconcile the shot in one coordinate system. Keep static surroundings fixed."""
    shapes, scale = geometry
    first, end = min(keys), max(keys)
    last = support.release - 1
    j = support.j
    if (any(r.get('luma') is None or min(r['luma'].shape) < 18 for r in rows)
            or all(_same_view(m, matrices[first]) for m in matrices.values())):
        return
    palms = {f: _chain(keys[f], j, tip)[2, :2] for f in range(first, last + 1)}
    slide = max(np.linalg.norm(p - palms[first]) for p in palms.values())
    if not .025 * scale < slide < .75 * scale:
        return
    head_on = next((f for f in palms if _low(keys[f], shapes, floor)[9] < .003 * scale), None)
    if head_on is None or head_on >= last:
        return
    m = matrices[first]
    near = m[2] @ [*palms[first], floor, 1.]
    far = np.median(stationary @ m[2, :3] + m[2, 3]) if len(stationary) else 2.5 * near
    if not .5 * scale < near < far / 1.4 or abs(np.linalg.det(m[:, :3])) < 1e-6:
        return
    features = _features(rows[0], size, m, far)
    if not features:
        return
    def align(f, source, target):
        matches = _matches(features, rows[f - first], size, matrices[f])
        if matches:
            return _align(matrices[f], np.r_[source, floor], target, matches, stationary, size)

    # The last reliable wrist gives the baseline from palm to head. Resolve
    # that frame first, then use the head as the pivot throughout the overlap.
    closing = align(last, palms[last], palms[first])
    if not closing:
        return
    turn, shift, _, _ = closing
    head = turn[:2, :2] @ _head(keys[last], center) + shift[:2]
    transforms = {first: (np.eye(3), np.zeros(3), 0., near), last: closing}
    for f in range(first + 1, end + 1):
        if f == last:
            continue
        prior = last if f == last - 1 else f - 1
        if (_same_view(matrices[f], matrices[prior])
                and np.allclose(keys[f], keys[prior], rtol=1e-6, atol=5e-6)):
            transforms[f] = transforms[prior]
            continue
        transforms[f] = (align(f, palms[f], palms[first]) if f < head_on
                         else align(f, _head(keys[f], center), head))
        if not transforms[f]:
            return

    anchors = Anchors(j, tip, center, palms[first], head, head_on, last, transforms)
    poses, turns = {}, {}
    for f, base in keys.items():
        turn, shift, zoom, depth = transforms[f]
        turns[f] = turn @ axes[f]
        pose = base.copy()
        pose[:, :3, :3] = turn @ base[:, :3, :3]
        pose[:, :3, 3] = base[:, :3, 3] @ turn.T + shift
        if head_on <= f <= last and np.linalg.norm(anchors.delta(pose, f)) > 1e-5:
            pose = dual_arm(pose, anchors, shapes, scale, floor)
            if pose is None:
                return
        # Reject a calibration that saves the palm at the cost of a large
        # foreground reprojection error. Compare the pivots and support tip.
        points = np.vstack((pose[:, :3, 3], _chain(pose, j, tip)[2]))
        previous = np.vstack((base[:, :3, 3], _chain(base, j, tip)[2]))
        m = matrices[f]
        image = ((points - shift) @ turn) @ m[:, :3].T + m[:, 3]
        mid = np.asarray(size) / 2
        denominator = image[:, 2:] + zoom * depth
        if denominator.min() <= 0:
            return
        projected = mid + (image[:, :2] - image[:, 2:] * mid) * (1 + zoom) / denominator
        if not np.linalg.norm(projected - _pixels(m, previous), axis=1).max() < .05 * size[1]:
            return
        poses[f] = pose
    return poses, turns, anchors
