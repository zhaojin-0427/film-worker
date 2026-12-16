"""Bounded screen-space IK for an authored L3 arm or airborne leg."""
import math

import numpy as np

if __package__:
    from .contact_math import _rotations
else:
    from contact_math import _rotations


_POSE_WEIGHT = .003
_HISTORY_WEIGHT = .012


def _bounded(angles, limit):
    return angles / np.maximum(1., np.linalg.norm(angles, axis=-1, keepdims=True) / limit)


def _left_jacobian(angles):
    """Map a change in rotation vector to a small rotation in world axes."""
    x, y, z = angles.T
    zero = x * 0
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(-1, 3, 3)
    size = np.maximum(np.linalg.norm(angles, axis=1), 1e-5)[:, None, None]
    return (np.eye(3) + ((1 - np.cos(size)) / size**2) * skew
            + ((size - np.sin(size)) / size**3) * (skew @ skew))


def _forward(angles, bones, camera, origin):
    # The second rotation acts on the *reference point* in the child mesh
    # before the parent rotation. This is the hierarchy used by moved/_bake.
    first, second = _rotations(angles).swapaxes(0, 1)
    upper = first @ bones[0]
    lower = (first @ second) @ bones[1]
    offsets = np.stack((upper, upper + lower), axis=1)
    image = origin + offsets @ camera.T
    depth = image[..., 2:]
    screen = image[..., :2] / np.maximum(depth, 1e-8)
    return screen, depth, offsets, lower, first


def _step(angles, bones, camera, origin, tangent, target, weights, prior, temporal, near):
    screen, depth, offsets, lower, first = _forward(angles, bones, camera, origin)
    # d(pixel)/d(world) includes perspective division for each point. For
    # an orthographic camera the third row of the linear part is zero.
    grad = (camera[:2] - screen[..., None] * camera[2]) / np.maximum(depth[..., None], near)
    # A trial can swing through the camera even if the input was visible.
    # Drop its equations before they can destabilise the batch solve.
    grad[depth.min(axis=(1, 2)) < near] = 0.
    axes = _left_jacobian(angles.reshape(-1, 3)).reshape(-1, 2, 3, 3) @ tangent
    jac = np.zeros((len(angles), 2, 2, 6))
    jac[..., :3] = np.cross(offsets[:, :, None], grad) @ axes[:, :1]
    jac[:, 1, :, 3:] = np.cross(lower[:, None], grad[:, 1]) @ first @ axes[:, 1]
    jac = (jac * weights[..., None]).reshape(-1, 4, 6)
    residual = ((target - screen) * weights).reshape(-1, 4, 1)
    transposed = jac.swapaxes(1, 2)
    penalty = _POSE_WEIGHT + temporal
    system = transposed @ jac + penalty * np.eye(6)
    rhs = transposed @ residual + (temporal * prior - penalty * angles).reshape(-1, 6, 1)
    return np.linalg.solve(system, rhs).reshape(-1, 2, 3)


def _pole_depth(upper, line, ray):
    along = (upper * line).sum(axis=-1) / np.maximum((line * line).sum(axis=-1), 1e-12)
    return (upper - along[..., None] * line) @ ray


def fit_limb(shoulder, elbow, wrist, elbow_px, wrist_px, projection, *, previous=None, limit_deg=32.,
             alternatives=None):
    """Return (2, 3) world-axis rotation deltas in radians for one frame.

    Supply three world points, using the actual wrist/ankle reference inside
    the rigid mesh. The 3x4 projection maps [x,y,z,1] to [u*w,v*w,w], w>0.
    Pass None for an untrusted observation. A missing tip gives zero. Previous
    is the last accepted delta for this limb, reset at track or shot gaps.
    An optional list receives other feasible bends for a crowded grasp.
    """
    zero = np.zeros((2, 3))
    points = np.asarray((shoulder, elbow, wrist), dtype=float)
    matrix = np.asarray(projection, dtype=float)
    tip = np.asarray(wrist_px, dtype=float)
    limit = math.radians(limit_deg)
    if (points.shape != (3, 3) or matrix.shape != (3, 4) or tip.shape != (2,)
            or not np.isfinite(points).all() or not np.isfinite(matrix).all()
            or not np.isfinite(tip).all() or not 0 < limit < math.pi):
        return zero
    bones = np.diff(points, axis=0)
    lengths = np.linalg.norm(bones, axis=1)
    image = points @ matrix[:, :3].T + matrix[:, 3]
    near = max(1e-8, .01 * image[0, 2])
    if lengths.min() < 1e-7 or image[:, 2].min() < near:
        return zero
    screen = image[:, :2] / image[:, 2:]
    camera, origin = matrix[:, :3], image[0]
    grad = (camera[:2] - screen[0, :, None] * camera[2]) / origin[2]
    ray = np.cross(*grad)
    ray_length = np.linalg.norm(ray)
    if ray_length < 1e-10:
        return zero
    ray /= ray_length
    # Normalise residuals by the unforeshortened chain length in pixels so
    # distance to camera, cast height and video resolution do not tune IK.
    scale = lengths.sum() * np.linalg.norm(grad) / math.sqrt(2)
    middle = np.asarray(elbow_px, dtype=float)
    observed = middle.shape == (2,) and np.isfinite(middle).all()
    target = np.stack((middle if observed else screen[1], tip))
    weights = np.array([[1. if observed else 0.], [1.]]) / scale
    if np.linalg.norm((target - screen[1:]) * weights) < 1e-7:
        return zero

    # No axial twist around either original bone. Preserve roll even when
    # the endpoint alone would admit an entire circle of elbow positions.
    unit = bones / lengths[:, None]
    tangent = np.eye(3) - unit[:, :, None] * unit[:, None, :]
    prior = np.asarray(previous, dtype=float)
    temporal = 0.
    if prior.shape == zero.shape and np.isfinite(prior).all():
        prior = _bounded((tangent @ prior[..., None])[..., 0], limit)
        temporal = _HISTORY_WEIGHT
    else:
        prior = zero

    # A straight limb in the image plane has no first-order response along
    # its length. Seed both depth branches as well as the authored solution.
    tilt = np.cross(unit, ray) * min(.22, limit)
    bend = tilt * np.array([[1.], [-2.]])
    angles = _bounded(np.stack((zero, prior, tilt, -tilt, bend, -bend)), limit)
    candidates = [angles]
    for _ in range(3):
        delta = _step(angles, bones, camera, origin, tangent, target, weights, prior, temporal, near)
        angles = _bounded(angles + _bounded(delta, .35), limit)
        candidates.append(angles)
    # Include partial corrections when the optimum crosses a depth branch.
    trials = np.concatenate([*candidates, .25 * angles, .5 * angles, .75 * angles])
    pixel, depth, offsets, lower, _ = _forward(trials, bones, camera, origin)
    upper, line = offsets.swapaxes(0, 1)
    valid = (depth >= near).all(axis=(1, 2))
    # Keep the bend plane and the elbow/knee's side of the shoulder-tip
    # line in depth. A nearly straight chain has no reliable pole.
    normal = np.cross(*unit)
    if np.linalg.norm(normal) > .03:
        valid &= np.cross(upper, lower) @ normal >= 0
    pole = _pole_depth(bones[0], bones.sum(axis=0), ray)
    if abs(pole) > .02 * lengths[0]:
        valid &= _pole_depth(upper, line, ray) * pole >= 0
    error = (((pixel - target) * weights)**2).sum(axis=(1, 2))
    cost = error + (_POSE_WEIGHT * trials**2 + temporal * (trials - prior)**2).sum(axis=(1, 2))
    # The authored pose always wins ties. A prior alone cannot move a limb.
    valid &= error < error[0]
    valid[0] = True
    cost[~valid] = np.inf
    best = cost.argmin()
    if alternatives is not None and best != 0:
        for index in np.argsort(cost, kind='stable')[1:]:
            if cost[index] >= cost[0] or len(alternatives) >= 3:
                break
            delta = trials[index]
            if all(np.linalg.norm(delta - other) > .02 for other in (trials[best], *alternatives)):
                alternatives.append(delta.copy())
    return trials[best].copy()
