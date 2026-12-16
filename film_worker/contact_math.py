"""Rigid L3 contact geometry and joint-space separation, in metres and radians."""
import itertools
from dataclasses import dataclass

import numpy as np


# Adjacent meshes overlap by design at each joint. The hip and shoulder
# neighbours are defined anatomically, independently of root parenting.
LIMBS = tuple(f"{part}.{side}" for chain in (("thigh", "shin"), ("upper_arm", "forearm"))
              for side in "LR" for part in chain)
TAGS = LIMBS + ("torso", "head")
PAIRS = tuple((i, j) for i, j in itertools.combinations(range(len(TAGS)), 2)
              if i < 8 and i // 2 != j // 2 and not (j == 8 and i % 2 == 0))
_PAIR_INDICES = np.array(PAIRS).T


def _directions(vectors):
    unique = []
    for v in vectors:
        length = np.linalg.norm(v)
        if length > 1e-9 and all(abs(v @ w) < length * (1 - 1e-9) for w in unique):
            unique.append(v / length)
    return np.stack(unique)


@dataclass
class Shape:
    vertices: np.ndarray
    edges: np.ndarray
    normals: np.ndarray
    ends: np.ndarray

    @classmethod
    def from_mesh(cls, vertices, edges, normals):
        ends = vertices[edges]
        return cls(vertices, _directions(ends[:, 1] - ends[:, 0]), _directions(normals), ends)


def _rotate(matrices, vectors):
    return vectors @ matrices[:, :3, :3].transpose(0, 2, 1)


def _points(matrices, vertices):
    return _rotate(matrices, vertices) + matrices[:, None, :3, 3]


def _separation(shapes, poses, i, j):
    """Both orientations of every SAT axis. Negative depth means separated."""
    a, b = shapes[i], shapes[j]
    ma, mb = poses[:, i], poses[:, j]
    va, vb = _points(ma, a.vertices), _points(mb, b.vertices)
    na = _rotate(ma, a.normals)
    if j == 9:
        # Transform to the unit sphere of the L3 ellipsoidal head. A nearest
        # point on a convex limb is on a face, an edge or a vertex.
        center = vb.mean(axis=1, keepdims=True)
        radii = np.ptp(b.vertices, axis=0) / 2
        to_sphere = mb[:, :3, :3] / radii
        start = (_points(ma, a.ends[:, 0]) - center) @ to_sphere
        edge = _rotate(ma, a.ends[:, 1] - a.ends[:, 0]) @ to_sphere
        t = -np.sum(start * edge, axis=-1) / np.maximum(np.sum(edge * edge, axis=-1), 1e-12)
        closest = start + edge * np.clip(t, 0, 1)[..., None]
        axes = np.concatenate((na, closest @ to_sphere.transpose(0, 2, 1)), axis=1)
    else:
        ea, eb = _rotate(ma, a.edges), _rotate(mb, b.edges)
        cross = np.cross(ea[:, :, None], eb[:, None]).reshape(len(poses), -1, 3)
        axes = np.concatenate((na, _rotate(mb, b.normals), cross), axis=1)
    norm = np.linalg.norm(axes, axis=2, keepdims=True)
    axes /= np.maximum(norm, 1e-8)
    av = axes @ va.transpose(0, 2, 1)
    if j == 9:
        mid = (axes @ center.transpose(0, 2, 1))[..., 0]
        radius = np.linalg.norm((axes @ mb[:, :3, :3]) * radii, axis=2)
        low, high = mid - radius, mid + radius
    else:
        bv = axes @ vb.transpose(0, 2, 1)
        low, high = bv.min(axis=2), bv.max(axis=2)
    depth = np.stack((av.max(axis=2) - low, high - av.min(axis=2)), axis=2)
    depth[norm[..., 0] < 1e-5] = np.inf
    return depth.reshape(len(poses), -1), axes[0]


def _overlapping(bounds, margin, pairs):
    if pairs is PAIRS:
        # Filter all body pairs in one pass, retaining the original constraint order.
        lo, hi = np.asarray(bounds).transpose(1, 0, 2)
        i, j = _PAIR_INDICES
        apart = (lo[i] > hi[j] + margin) | (lo[j] > hi[i] + margin)
        yield from itertools.compress(pairs, ~apart.any(axis=1))
        return
    for i, j in pairs:
        lo, hi = bounds[i]
        low, high = bounds[j]
        if (lo > high + margin).any() or (low > hi + margin).any():
            continue
        yield i, j


def contacts(shapes, pose, margin=0.0, pairs=PAIRS):
    bounds = []
    for shape, matrix in zip(shapes, pose):
        v = shape.vertices @ matrix[:3, :3].T + matrix[:3, 3]
        bounds.append((v.min(axis=0), v.max(axis=0)))
    result = {}
    for i, j in _overlapping(bounds, margin, pairs):
        depth = float(_separation(shapes, pose[None], i, j)[0].min())
        if depth > -margin:
            result[i, j] = depth
    return result


def clear_poses(shapes, poses, margin, pairs):
    """Batch the same separating-axis queries for alternative grip swivels."""
    valid = np.ones(len(poses), dtype=bool)
    bounds = {}
    for i in {k for pair in pairs for k in pair}:
        v = _points(poses[:, i], shapes[i].vertices)
        bounds[i] = v.min(axis=1), v.max(axis=1)
    for i, j in pairs:
        low, high = bounds[i]
        lo, hi = bounds[j]
        possible = valid & ~((low > hi + margin) | (lo > high + margin)).any(axis=1)
        if possible.any():
            depth = _separation(shapes, poses[possible], i, j)[0].min(axis=1)
            valid[possible] = depth <= -margin
            if not valid.any():
                break
    return valid


def _rotations(vectors):
    angle = np.linalg.norm(vectors, axis=-1, keepdims=True)
    x, y, z = np.moveaxis(vectors / np.maximum(angle, 1e-12), -1, 0)
    zero = x * 0
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*x.shape, 3, 3)
    return np.eye(3) + np.sin(angle[..., None]) * skew + (1 - np.cos(angle[..., None])) * (skew @ skew)


def moved(base, angles):
    """World-axis rotation deltas at the authored pivots. Each second joint
    inherits its parent's delta, so bone lengths are invariant by construction.
    """
    rot = _rotations(angles.reshape(-1, 8, 3))
    out = np.broadcast_to(base, (len(rot), *base.shape)).copy()
    parent = rot[:, ::2]
    rot[:, 1::2] = parent @ rot[:, 1::2]
    out[:, :8, :3, :3] = rot @ base[None, :8, :3, :3]
    pivots = base[:8, :3, 3]
    out[:, 1:8:2, :3, 3] = pivots[::2] + (parent @ (pivots[1::2] - pivots[::2])[..., None])[..., 0]
    return out


# Central differences of all candidate axes include rotation of the separating
# plane. A fixed contact normal gives the wrong torque for edge-on-edge contact.
_STEP = 1e-4
_OFFSETS = np.vstack((np.zeros(24), np.eye(24), -np.eye(24))) * _STEP


def _pair_offsets(i, j):
    # In moved(), only a limb and its parent can move that limb's mesh. The
    # torso and head are fixed. All other perturbations repeat the centre row.
    joints = sorted({joint for limb in (i, j) if limb < 8 for joint in (limb - limb % 2, limb)})
    columns = (3 * np.array(joints)[:, None] + np.arange(3)).ravel()
    return columns, np.r_[0, columns + 1, columns + 25]


_PAIR_OFFSETS = {pair: _pair_offsets(*pair) for pair in PAIRS}


def _linearize(shapes, batch, i, j, margin):
    columns, rows = _PAIR_OFFSETS[i, j]
    distance, axes = _separation(shapes, batch[rows], i, j)
    valid = np.isfinite(distance).all(axis=0)
    d = distance[0, valid] + margin
    split = 1 + len(columns)
    g = np.zeros((len(d), 24))
    g[:, columns] = (distance[1:split, valid] - distance[split:, valid]).T / (2 * _STEP)
    return d, g, axes, valid


def _landmarks(shapes, base):
    # World points and their derivatives stay valid while only the camera moves.
    batch = moved(base, _OFFSETS)
    landmarks = []
    for i in range(1, 8, 2):
        vertices = shapes[i].vertices
        center = vertices.mean(axis=0)
        tip = vertices[(vertices - center) @ center > 0].mean(axis=0)
        points = _points(batch[:, i], np.array([np.zeros(3), tip]))
        jac = (points[1:25] - points[25:]) / (2 * _STEP * np.linalg.norm(tip))
        landmarks.append((i, points[0], jac))
    return landmarks


def _weights(landmarks, eye):
    # Penalise changes in projected knee/elbow and endpoint positions most.
    # A rotation toward the camera remains inexpensive unless it foreshortens
    # the limb. Use each point's ray, including for off-centre performers.
    weight = np.eye(24)
    for i, points, jac in landmarks:
        ray = points - eye if eye is not None else np.zeros((2, 3))
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8)
        screen = jac - ray * np.sum(jac * ray, axis=-1, keepdims=True)
        weight += 2 * screen[:, 0] @ screen[:, 0].T + 8 * screen[:, 1] @ screen[:, 1].T
        if i < 4:
            # Retain planted ankles, including displacement toward the camera.
            weight += 4 * jac[:, 1] @ jac[:, 1].T
    return weight


def _project(shapes, base, mobility, scale, initial, pairs=PAIRS, limit_deg=32):
    """Iteratively project the least costly joint update onto contact constraints."""
    margin = .0015 * scale
    angles = initial.copy()
    best, loss = angles.copy(), np.inf
    for _ in range(18):
        batch = moved(base, angles + _OFFSETS)
        active = contacts(shapes, batch[0], margin, pairs)
        error = sum(max(depth + margin, 0)**2 for depth in active.values())
        if error < loss:
            best, loss = angles.copy(), error
        if error < (margin * .2)**2:
            break
        constraints = []
        for i, j in active:
            d, g, axes, valid = _linearize(shapes, batch, i, j, margin)
            response = g @ mobility
            # When a joint reaches its angular limit, project the remaining
            # correction tangent to that limit, freeing the other joints.
            for joint in np.flatnonzero(np.linalg.norm(angles.reshape(-1, 3), axis=1) > np.radians(limit_deg - .5)):
                radial = np.zeros(24)
                sl = slice(joint * 3, joint * 3 + 3)
                radial[sl] = angles[sl]
                response -= np.minimum(0, response @ radial)[:, None] * (radial @ mobility) / (radial @ mobility @ radial)
            influence = np.sum(g * response, axis=1)
            cost = d / (.3 * scale + np.sqrt(np.maximum(influence, 1e-12)))
            # Avoid using a near-parallel pair's unstable cross product.
            cost[np.linalg.norm(g, axis=1) > 3 * scale] = np.inf
            if j < 4:
                # On near ties, keep the two legs in hip order. This also
                # avoids changing depth order at the instant of a crossing.
                side = base[2, :3, 3] - base[0, :3, 3]
                normal = np.stack((axes, -axes), axis=1).reshape(-1, 3)[valid]
                cost *= 1.5 - normal @ (side / max(1e-8, np.linalg.norm(side)))
            k = cost.argmin()
            if influence[k] > 1e-10:
                constraints.append((g[k], response[k] / influence[k], d[k]))
        delta = np.zeros(24)
        for _ in range(4):
            for g, response, d in constraints:
                delta -= max(0., d + g @ delta) * response
        update = np.linalg.norm(delta.reshape(-1, 3), axis=1).max()
        if update < 1e-7:
            break
        angles += delta * min(1., .14 / update)
        size = np.linalg.norm(angles.reshape(-1, 3), axis=1)
        angles /= np.repeat(np.maximum(1, size / np.radians(limit_deg)), 3)
    return best


_LEGS = tuple(pair for pair in PAIRS if pair[1] < 4)


def _leg_angles(shapes, base, mobility, scale, active):
    """Allow genuine crossed steps, retaining the original ankle depth order."""
    zero = np.zeros(24)
    if not any(pair in active for pair in _LEGS):
        return zero
    tips = []
    for i in (1, 3):
        v = shapes[i].vertices
        tips.append(v[(v - v.mean(axis=0)) @ v.mean(axis=0) > 0].mean(axis=0))

    def ankles(pose):
        shins = pose[[1, 3]]
        return shins[:, :3, 3] + (shins[:, :3, :3] @ np.array(tips)[..., None])[..., 0]

    original = ankles(base)
    candidates = [zero]
    side = base[0, :3, 3] - base[2, :3, 3]
    # For a crossed step, try bending knees to either side of the plane of
    # the legs. Counter-rotate shins to avoid moving both feet with the knees.
    if (original[0] - original[1]) @ side < 0:
        for sign in (1, -1):
            seed = np.zeros((8, 3))
            for i in (0, 2):
                bone = base[i + 1, :3, 3] - base[i, :3, 3]
                seed[i] = np.cross(bone, base[8, :3, 1]) * sign * .105 / np.linalg.norm(bone)
                seed[i + 1] = -1.75 * seed[i]
                sign = -sign
            candidates.append(seed.ravel())
    best, minimum = zero, np.inf
    for seed in candidates:
        delta = _project(shapes, base, mobility, scale, seed, _LEGS)
        pose = moved(base, delta)[0]
        residual = sum(contacts(shapes, pose, pairs=_LEGS).values()) / scale
        drift = (ankles(pose) - original) / scale
        cost = 1e5 * residual + 120 * np.sum(drift**2) + delta @ delta
        if cost < minimum:
            best, minimum = delta, cost
    return best


def _fixed_candidates(shapes, base, mobility, scale, active):
    legs = _leg_angles(shapes, base, mobility, scale, active)
    options = [_project(shapes, base, mobility, scale, legs)]
    # Only explore alternative elbow placements on multi-contact or deeply
    # penetrating frames. Ordinary slight contacts need one projection.
    arms = [d for (i, j), d in active.items() if i >= 4]
    if not arms or (len(arms) == 1 and arms[0] < .06 * scale):
        return options, None
    up = base[8, :3, 2]
    for sign in (1, -1):
        seed = legs.copy().reshape(8, 3)
        for i in (4, 6):
            bone = base[i + 1, :3, 3] - base[i, :3, 3]
            seed[i] = np.cross(bone, up) * (1.4 * sign / scale)
            sign = -sign
        options.append(_project(shapes, base, mobility, scale, seed.ravel()))
        for i in (4, 6):
            seed = legs.copy().reshape(8, 3)
            seed[i] = sign * up * .4
            options.append(_project(shapes, base, mobility, scale, seed.ravel()))
    return options, legs


def _errors(shapes, base, angles):
    return [sum(contacts(shapes, pose).values()) for pose in moved(base, angles)]


def solve_run(shapes, samples, scale):
    """Select a coherent sequence across a contiguous run of contacts."""
    costs = np.zeros(1)
    prior = np.zeros((1, 24))
    path = []
    last_pose = last_sample = None
    for base, eye in samples:
        pose = base.tobytes()
        sample = (pose, None if eye is None else np.asarray(eye, dtype=float).tobytes())
        if pose != last_pose:
            active = contacts(shapes, base)
            landmarks = _landmarks(shapes, base)
            last_pose = pose
        if sample != last_sample:
            weight = _weights(landmarks, eye)
            mobility = np.linalg.inv(weight)
            options, legs = _fixed_candidates(shapes, base, mobility, scale, active)
            # The authored pose remains the last option, including on ties.
            fixed = np.stack([*options, np.zeros(24)])
            fixed_errors = _errors(shapes, base, fixed)
            history = None
            last_sample = sample

        # The two best preceding arm placements can change even in a static
        # shot. Cache only the last pair of seeds and always advance the path.
        previous = prior[np.argsort(costs)[:2], 12:] if legs is not None and path else ()
        seeds = tuple(old.tobytes() for old in previous)
        if seeds != history:
            extra = []
            for old in previous:
                seed = legs.copy().reshape(8, 3)
                seed[4:] = .82 * old.reshape(-1, 3) @ base[8, :3, :3].T
                extra.append(_project(shapes, base, mobility, scale, seed.ravel()))
            angles, errors = fixed, fixed_errors
            if extra:
                angles = np.vstack((fixed[:-1], extra, fixed[-1:]))
                errors = fixed_errors[:-1] + _errors(shapes, base, np.stack(extra)) + fixed_errors[-1:]
            history = seeds
        local = (angles.reshape(-1, 8, 3) @ base[8, :3, :3]).reshape(-1, 24)
        sequence = costs + 20 * np.sum((local[:, None] - prior[None])**2, axis=2)
        cost = np.sum(angles * (.85 * angles + .15 * (angles @ weight)), axis=1)
        costs = sequence.min(axis=1) + cost + 1e5 * np.array(errors) / scale
        path.append((angles, sequence.argmin(axis=1)))
        prior = local
    index = costs.argmin()
    result = []
    for angles, links in reversed(path):
        result.append(angles[index].copy())
        index = links[index]
    return result[::-1]
