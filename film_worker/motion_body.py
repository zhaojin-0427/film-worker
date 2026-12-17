"""Joint screen-space fit of the rigid L3 skeleton with world-space supports."""
import numpy as np

if __package__:
    from .contact_math import _rotations, contacts
    from .motion_fit import CHAINS, _pixels
    from .support_cartwheel import _low
else:
    from contact_math import _rotations, contacts
    from motion_fit import CHAINS, _pixels
    from support_cartwheel import _low


_NAMES = tuple(name for chain in CHAINS.values() for name in chain) + ('nose',)
_STEP = 1e-5
_PROBES = np.vstack((np.zeros(33), _STEP * np.eye(33), -_STEP * np.eye(33)))


def _forward(pose, scale, offsets):
    """Move the waist, pelvis, chest and eight limb segments without stretching a socket."""
    offsets = offsets.reshape(-1, 11, 3)
    turns = _rotations(offsets[:, 1:])
    result = np.broadcast_to(pose, (len(turns), *pose.shape)).copy()
    waist = pose[8, :3, 3] + scale * offsets[:, 0]
    result[:, 8, :3, 3] = waist
    result[:, 8, :3, :3] = turns[:, 1] @ pose[8, :3, :3]
    # Hips are siblings of the torso. Shoulders and neck move with the
    # chest. Keep the authored head orientation, including through contact.
    for i in (0, 2, 4, 6, 9):
        result[:, i, :3, 3] = waist + turns[:, int(i >= 4)] @ (pose[i, :3, 3] - pose[8, :3, 3])
    result[:, :8, :3, :3] = turns[:, 2:] @ pose[:8, :3, :3]
    bones = pose[1:8:2, :3, 3] - pose[:8:2, :3, 3]
    result[:, 1:8:2, :3, 3] = result[:, :8:2, :3, 3] + (turns[:, 2::2] @ bones[..., None])[..., 0]
    return result, turns[:, 0]


def _points(poses, local):
    joints = poses[:, :8, :3, 3].reshape(len(poses), 4, 2, 3)
    distal = poses[:, 1::2]
    ends = distal[:, :, :3, 3] + (distal[:, :, :3, :3] @ local[..., None])[..., 0]
    limbs = np.concatenate((joints, ends[:, :4, None]), axis=2)
    return np.concatenate((limbs.reshape(len(poses), 12, 3), ends[:, 4:]), axis=1)


def _supports(poses, pins, shapes):
    anchors = []
    for i, local in pins:
        m = poses[:, i]
        xy = m[:, :2, 3] + m[:, :2, :3] @ local
        z = m[:, 2, 3] + (m[:, 2, :3] @ shapes[i].vertices.T).min(axis=1)
        anchors.append(np.column_stack((xy, z)))
    return np.hstack(anchors)


def continuous(original, fitted, refs, center, scale):
    """Check corrections, including the wrist and ankle inside each rigid part."""
    frames = sorted(original)
    if len(frames) < 2:
        return True
    local = np.array([*(refs[j] for j in CHAINS), center])
    delta = (_points(np.stack([fitted[f] for f in frames]), local)
             - _points(np.stack([original[f] for f in frames]), local))
    return np.linalg.norm(np.diff(delta, axis=0), axis=2).max() <= .055 * scale


def _bend_preserved(before, after):
    # Reject a change of bend plane through a straight knee or elbow.
    def normals(points):
        segments = np.diff(points[:12].reshape(4, 3, 3), axis=1)
        return np.cross(segments[:, 0], segments[:, 1])

    old, new = normals(before), normals(after)
    return np.all((old * new).sum(axis=1) >= -1e-10)


def solve_body(pose, axis, matrix, refs, tips, center, geometry, floor, support, targets, height):
    """Return world part matrices and root rotation, or None if the draft should stand.

    Targets are COCO names mapped to (pixel position, weight). The support set
    contains chain indices or 9 for the head. Only existing contacts may be pinned.
    """
    shapes, scale = geometry
    if (not support or not targets or not all(j in refs for j in CHAINS)
            or not all(j == 9 or j in CHAINS and j in tips for j in support)
            or not scale > 0 or not height > 0):
        return
    local = np.array([*(refs[j] for j in CHAINS), center])
    pins = [(9, center) if j == 9 else (j + 1, tips[j]) for j in support]
    anchors = _supports(pose[None], pins, shapes)
    before = _points(pose[None], local)[0]
    image = _pixels(matrix, before)
    if not np.isfinite(image).all() or np.max(abs(anchors[0, 2::3] - floor)) > .012 * scale:
        return
    goal, weights = image.copy(), np.zeros(len(image))
    for i, name in enumerate(_NAMES):
        if name in targets:
            point, weight = targets[name]
            if 0 < weight <= 1 and np.linalg.norm(image[i] - point) <= .16 * height:
                goal[i], weights[i] = point, weight
    if not any(weights[[0, 3, 6, 9]]) or np.count_nonzero(weights) < 4:
        return
    initial = np.sum(weights[:, None] * ((image - goal) / height)**2)
    if initial < .004**2:
        return

    # A single damped least-squares system couples all four chains. Distances
    # use character scale and image height so the fit is resolution independent.
    preserve_weight = np.full(len(image), .35)
    transfer = any(j >= 4 for j in support)
    if transfer:
        # Preserve the two calibrated legs and the bearing arm more strongly
        # than individual detections. Keep the shoulders and hips free to turn.
        for i, j in enumerate(CHAINS):
            if j < 4 or j in support:
                preserve_weight[3 * i + 1:3 * i + 3] = 4.

    def residual(offsets):
        poses, _ = _forward(pose, scale, offsets)
        points = _points(poses, local)
        pixels = _pixels(matrix, points)
        error = (pixels - goal) * np.sqrt(weights[:, None]) / height
        preserve = (pixels - image) * preserve_weight[:, None] / height
        depth = (points - before) @ matrix[2, :3] * .2 / scale
        contact = (_supports(poses, pins, shapes) - anchors) * (80. / scale)
        return np.hstack((error.reshape(len(poses), -1), preserve.reshape(len(poses), -1), depth, contact))

    penalty = np.repeat([.20, .10, .065] + [.04] * 8, 3)**2
    x = np.zeros(33)
    for _ in range(6):
        samples = residual(x + _PROBES)
        if not np.isfinite(samples).all():
            return
        jac = (samples[1:34] - samples[34:]) / (2 * _STEP)
        step = np.linalg.solve(jac @ jac.T + np.diag(penalty), jac @ samples[0] + penalty * x)
        x -= step
        if np.linalg.norm(step) < 1e-6:
            break
    if transfer:
        trial, _ = _forward(pose, scale, x)
        displacement = np.linalg.norm(_points(trial, local)[0] - before, axis=1).max()
        x /= max(1., displacement / (.05 * scale))
    # Flat soles can change the active corner during a turn. Project just
    # the outstanding contact error back onto the articulated skeleton.
    for _ in range(3):
        poses, _ = _forward(pose, scale, x + _PROBES)
        gap = (_supports(poses, pins, shapes) - anchors) / scale
        if np.abs(gap[0]).max() < 1e-6:
            break
        normal = (gap[1:34] - gap[34:]) / (2 * _STEP)
        x -= normal @ np.linalg.solve(normal.T @ normal + 1e-8 * np.eye(gap.shape[1]), gap[0])
    magnitudes = np.linalg.norm(x.reshape(-1, 3), axis=1)
    if (magnitudes[0] > .09 or magnitudes[1:3].max() > np.radians(14)
            or magnitudes[3:].max() > np.radians(28)):
        return
    fitted, turns = _forward(pose, scale, x)
    points = _points(fitted, local)[0]
    pixels = _pixels(matrix, points)
    loss = np.sum(weights[:, None] * ((pixels - goal) / height)**2)
    # A single large outlier can lower squared error by pulling many good
    # landmarks away from the source. Also require a shorter total distance.
    if (not loss < .98 * initial
            or weights @ np.linalg.norm(pixels - goal, axis=1) >= weights @ np.linalg.norm(image - goal, axis=1)
            or not _bend_preserved(before, points)
            or np.max(abs(_supports(fitted, pins, shapes) - anchors)) > .00005 * scale):
        return
    trial = fitted[0]
    low = _low(trial, shapes, floor)
    # The elbow or the opposite leg must not become a new support.
    if (low.min() < -1e-5 or np.any((_low(pose, shapes, floor) > .025 * scale) & (low < .015 * scale))
            or contacts(shapes, trial, .0001 * scale)):
        return
    for i, shape in enumerate(shapes):
        projected = _pixels(matrix, shape.vertices @ trial[i, :3, :3].T + trial[i, :3, 3])
        if not np.isfinite(projected).all():
            return
        if i in (1, 3) and projected[:, 1].min() < 0:
            old = _pixels(matrix, shape.vertices @ pose[i, :3, :3].T + pose[i, :3, 3])
            if projected[:, 1].min() < old[:, 1].min():
                return
    return trial, turns[0] @ axis
