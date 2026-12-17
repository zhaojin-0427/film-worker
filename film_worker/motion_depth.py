"""Select a consistent depth branch for a calibrated airborne leg."""
import numpy as np

if __package__:
    from .contact_math import PAIRS, _rotations, clear_poses, moved
    from .motion_fit import _chain, _pixels
    from .motion_limb_fit import _pole_depth
    from .support_inversion import _turn
else:
    from contact_math import PAIRS, _rotations, clear_poses, moved
    from motion_fit import _chain, _pixels
    from motion_limb_fit import _pole_depth
    from support_inversion import _turn


def _rays(origins, ray, length):
    """Both intersections of the image ray and bone sphere, plus nearby bends."""
    ray = ray / np.linalg.norm(ray)
    radial = (origins @ ray)[:, None] * ray - origins
    distance = np.linalg.norm(radial, axis=1, keepdims=True)
    tangent = radial / np.maximum(distance, 1e-8)
    exact = np.arccos(np.minimum(distance / length, 1.))
    samples = np.radians(np.arange(-80, 81, 5))
    angles = np.broadcast_to(samples, (len(origins), len(samples)))
    tilt = np.column_stack((exact, -exact, angles))[..., None]
    result = length * (tangent[:, None] * np.cos(tilt) + ray * np.sin(tilt))
    # Face-on bones have no transverse direction. Only the two axial ends exist.
    axial = distance[:, 0] < 1e-8
    result[axial] = length * ray * np.where(tilt[axial] < 0, -1., 1.)
    return result


def _near_top(target, height):
    return .06 * height < target[1, 1] < .18 * height and target[1, 1] < target[0, 1]


def _options(base, fitted, j, matrix, ref, target, height, geometry, floor):
    """Keep plausible alternatives near the measured pixels and on the authored knee side."""
    shapes, scale = geometry
    chain = _chain(base, j, ref)
    upper, lower = np.diff(chain, axis=0)
    lengths = np.linalg.norm([upper, lower], axis=1)
    if lengths.min() < 1e-6:
        return []
    try:
        inverse = np.linalg.inv(matrix[:, :3])
    except np.linalg.LinAlgError:
        return []
    hip = chain[0] + inverse @ matrix[:, 3]
    rays = np.column_stack((target, np.ones(2))) @ inverse.T
    if not np.isfinite(rays).all() or np.linalg.norm(hip) <= lengths.sum():
        return []
    thigh = _rays(hip[None], rays[0], lengths[0])[0]
    shins = _rays(hip + thigh, rays[1], lengths[1])
    near_top = _near_top(target, height)
    if near_top:
        # A coarse shoe outline near the upper border admits a slightly lower ankle.
        inside = rays[1] + inverse[:, 1] * (.015 * height)
        shins = np.concatenate((shins, _rays(hip + thigh, inside, lengths[1])), axis=1)
    shin = shins.reshape(-1, 3)
    thigh = np.repeat(thigh, shins.shape[1], axis=0)
    line = thigh + shin
    valid = np.cross(thigh, shin) @ np.cross(upper, lower) >= 0
    ray = hip / np.linalg.norm(hip)
    pole = _pole_depth(upper, upper + lower, ray)
    if abs(pole) > .02 * lengths[0]:
        valid &= _pole_depth(thigh, line, ray) * pole >= 0
    angles = np.zeros((len(line), 8, 3))
    angles[:, j] = _turn(upper, thigh)
    local = (_rotations(-angles[:, j]) @ shin[..., None])[..., 0]
    angles[:, j + 1] = _turn(lower, local)
    valid &= np.linalg.norm(angles[:, j:j + 2], axis=2).max(1) <= np.radians(72.)
    trial = moved(base, angles[valid])
    if not len(trial):
        return []
    knees = trial[:, j + 1, :3, 3]
    ankles = knees + trial[:, j + 1, :3, :3] @ ref
    pixels = _pixels(matrix, np.stack((knees, ankles), axis=1))
    errors = np.linalg.norm(pixels - target, axis=(1, 2)) / height
    start = np.linalg.norm(_pixels(matrix, chain)[1:] - target) / height
    current = np.linalg.norm(_pixels(matrix, _chain(fitted, j, ref))[1:] - target) / height
    allowed = (errors + .004 < start) & (errors < current + .025)
    # Sample each part of the depth range before the more expensive mesh tests.
    depth = (np.stack((knees, ankles), axis=1) - chain[0]) @ matrix[2, :3]
    ranked = np.flatnonzero(allowed)
    ranked = ranked[np.argsort(errors[ranked], kind='stable')]
    bins = np.rint(depth / (.05 * scale))
    if near_top:
        bins = np.column_stack((bins, np.rint(pixels[:, 1, 1] / (.01 * height))))
    _, unique = np.unique(bins[ranked], axis=0, return_index=True)
    trial = trial[ranked[np.sort(unique)]]
    if not len(trial):
        return []
    for i in (j, j + 1):
        low = (trial[:, i, 2, :3] @ shapes[i].vertices.T).min(1) + trial[:, i, 2, 3]
        view = matrix[2] @ trial[:, i]
        nearest = (view[:, :3] @ shapes[i].vertices.T).min(1) + view[:, 3]
        trial = trial[(low > floor + .025 * scale) & (nearest > 1e-6)]
    pairs = [(a, b) for a, b in PAIRS if a in (j, j + 1) or b in (j, j + 1)]
    return trial[clear_poses(shapes, trial, .0002 * scale, pairs)]


def _path(costs, offsets, shared):
    """Viterbi on changes to the draft, so a real fast swing has no smoothing cost."""
    links = []
    total = costs[0]
    for before, after, cost, same in zip(offsets, offsets[1:], costs[1:], shared[1:]):
        distance = ((after[:, None] - before)**2).sum(axis=2)
        choices = total + (1. if same else .008) * distance
        links.append(choices.argmin(axis=1))
        total = cost + choices.min(axis=1)
    path = [total.argmin()]
    for parent in reversed(links):
        path.append(parent[path[-1]])
    return path[::-1]


def fit_depth(keys, revised, groups, views, targets, shared, j, ref, height, geometry, floor):
    """Use one vote per pose. A hold, a plant or an unobserved leg cannot drift."""
    if len(targets) < 2:
        return []
    options, costs, offsets = [], [], []
    for f in groups:
        matrix = views[f]
        base = revised[f].copy()
        base[j:j + 2] = keys[f][j:j + 2]
        target = targets.get(f)
        trials = [revised[f]]
        if target is not None:
            trials.extend(_options(base, revised[f], j, matrix, ref, target, height, geometry, floor))
        options.append(trials)
        points = np.array([_chain(p, j, ref)[1:] for p in trials])
        chain = _chain(base, j, ref)
        length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
        delta = (points - chain[1:]) @ matrix[2, :3] / max(length, 1e-6)
        offsets.append(delta)
        error = 0.
        if target is not None and len(trials) > 1:
            error = np.sum(((_pixels(matrix, points) - target) / height)**2, axis=(1, 2))
            if _near_top(target, height):
                # A visible shoe can be cropped even with the ankle in frame.
                shin = np.array([p[j + 1] for p in trials])
                vertices = geometry[0][j + 1].vertices @ shin[:, :3, :3].transpose(0, 2, 1) + shin[:, None, :3, 3]
                top = _pixels(matrix, vertices)[..., 1].min(1)
                error += 12 * np.minimum(top / height - .005, 0.)**2
        cost = error + .003 * (delta**2).sum(axis=1)
        cost[~np.isfinite(cost)] = np.inf
        if not np.isfinite(cost).any():
            # A clipped original and no valid alternative must not poison adjacent poses.
            cost[0] = 0.
        costs.append(cost)
    changed = []
    for group, trials, choice in zip(groups.values(), options, _path(costs, offsets, shared)):
        if choice:
            for row in group:
                f = row['frame']
                revised[f] = trials[choice]
                changed.append(f)
    return changed
