"""Retain the source headroom on an airborne turn without moving the camera."""
import numpy as np

if __package__:
    from .motion_fit import _observed, _pixels
    from .motion_tension import _person
else:
    from motion_fit import _observed, _pixels
    from motion_tension import _person


def _crown(gray, size, nose, eyes, diameter):
    """Find a persistent foreground edge above both eyes with visible space above it."""
    if gray is None or gray.ndim != 2:
        return
    w, h = size
    rows, cols = gray.shape
    x = int(round(np.mean(eyes, axis=0)[0] * cols / w))
    y = int(round(nose[1] * rows / h))
    radius = max(2, round(.24 * diameter * cols / w))
    if not (radius <= x <= cols - radius and 5 <= y < rows):
        return
    profile = np.median(gray[:y, x-radius:x+radius], axis=1)
    for i in range(2, y - 2):
        top = i * h / rows
        if not (.42 * diameter <= nose[1] - top <= .86 * diameter and top < min(p[1] for p in eyes)):
            continue
        above = profile[max(0, i-3):i]
        contrast = profile[i:i+3] - np.mean(above)
        if (np.ptp(above) < 30 and abs(contrast[0]) >= 38 and
                np.min(contrast * np.sign(contrast[0])) >= 38 and abs(np.mean(contrast)) > 62):
            return top


def _guide(sample, track, size, head, m, scale):
    p = _person(sample, track)
    if not p or 'support_candidate' in p.get('foot_state', {}).values():
        return
    face = [_observed(p, key, size, conf) for key, conf in (('nose', .7), ('left_eye', .6), ('right_eye', .6))]
    if not all(face):
        return
    pixels = _pixels(m, head)
    if not np.isfinite(pixels).all():
        return
    diameter = np.ptp(pixels[:, 1])
    if diameter < .06 * min(size) or abs(face[0][0] - pixels[:, 0].mean()) > .65 * diameter:
        return
    top = _crown(sample.get('luma'), size, face[0], face[1:], diameter)
    if top is None:
        return
    shift = _pixels(m, head - [0, 0, .1 * scale])[:, 1].min() - pixels[:, 1].min()
    offset = top - pixels[:, 1].min()
    if shift <= 1 or not .24 * diameter < offset < .9 * diameter:
        return
    return .1 * scale * offset / shift, pixels[:, 1].min(), top


def offsets(motion, root, actor, poses, switch, planted):
    from support_handoff import _curves, _editable, _world

    matrices, pairs, locked, occupied, _ = motion.extension_context
    shapes, scale = motion.geometry[actor]
    links = motion.links[actor]
    last = max(poses)
    frames = range(switch, last + 1)
    legs = {(actor, 0), (actor, 2)}
    if (len(frames) < 3 or root.parent or root.lock_location[2] or not _editable(root) or links.shoes
            or root.name not in planted or not planted[root.name].isdisjoint(range(switch - 1, last + 1)) or legs & locked
            or any(legs.intersection(occupied.get(f, ())) for f in frames)):
        return {}
    curves = [c for c in _curves(root) if c.data_path == 'location' and c.array_index == 2]
    if len(curves) != 1 or any(p.interpolation != 'LINEAR' or p.co.x % 1 for p in curves[0].keyframe_points):
        return {}
    rows = {r['frame']: r for r in motion.shot_rows}
    track = pairs[last][actor]
    targets, limits = {}, {}
    for f in frames:
        pose = poses[f]
        head = shapes[9].vertices @ pose[9, :3, :3].T + pose[9, :3, 3]
        guide = _guide(rows[f], track, motion.size, head, matrices[f], scale)
        clearance = _world(shapes, pose, range(4))[1][:, 2].min() - links.ground['z']
        if guide is None or clearance < .11 * scale:
            return {}
        targets[f] = guide
        limits[f] = min(.18 * scale, clearance - .06 * scale)
    if targets[last][1] >= 0 or targets[switch][2] - targets[last][2] < .08 * min(motion.size):
        return {}
    # A single small height error through the airborne phase can cause a
    # large top crop. Keep the same drop across repeated source images.
    drop = np.median([v[0] for v in targets.values()])
    return {f: min(drop, limits[f]) for f in frames}
