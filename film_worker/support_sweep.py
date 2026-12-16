"""Prefer shoulder-contact paths that also clear the partner between keys."""
import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, _separation
else:
    from contact_math import TAGS, _rotations, _separation


def _arc(a, b):
    """Return a short local rotation arc for linear quaternion interpolation."""
    delta = a.transpose(0, 2, 1) @ b
    cos = np.clip((delta.trace(axis1=1, axis2=2) - 1) / 2, -1., 1.)
    axis = np.column_stack((delta[:, 2, 1] - delta[:, 1, 2], delta[:, 0, 2] - delta[:, 2, 0],
                            delta[:, 1, 0] - delta[:, 0, 1]))
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    axis /= np.maximum(length, 1e-12)
    for i in np.flatnonzero((length[:, 0] < 1e-8) & (cos < 0)):
        # At a half-turn the skew part vanishes. The fixed axis remains.
        axis[i] = np.linalg.eigh(delta[i] + delta[i].T)[1][:, -1]
    half = .5 * np.arccos(cos)
    sine, cosine = np.sin(half), np.cos(half)

    def at(t):
        angle = 2 * np.arctan2(t * sine, 1 - t + t * cosine)
        return a @ _rotations(axis * angle[:, None])

    return at


def sweep_cost(before, after, shapes, scale):
    """Score transitions in a batch. Interpolate the elbow in the upper arm's frame.

    Endpoint gaps do not capture a forearm twisting through a shoulder. The
    moving partner's receiving arm and trunk form the two closest obstacles.
    """
    left, prior = before
    right, following = after
    i, j = np.indices((len(right), len(left))).reshape(2, -1)
    a, b = left[j], right[i]
    upper, next_upper = a[:, 0, :3, :3], b[:, 0, :3, :3]
    local = upper.transpose(0, 2, 1) @ a[:, 1, :3, :3]
    goal = next_upper.transpose(0, 2, 1) @ b[:, 1, :3, :3]
    offset = upper.transpose(0, 2, 1) @ (a[:, 1, :3, 3] - a[:, 0, :3, 3])[..., None]
    swing, turn = _arc(upper, next_upper), _arc(local, goal)
    partner = _arc(prior[:, :3, :3], following[:, :3, :3])
    twist = np.sum((local - goal)**2 + (upper - next_upper)**2, axis=(1, 2))
    deepest = np.zeros(len(a))
    trial = np.broadcast_to(np.eye(4), (len(a), 3, 4, 4)).copy()
    for t in (.25, .5, .75):
        u = swing(t)
        trial[:, 0, :3, :3] = u @ turn(t)
        trial[:, 0, :3, 3] = (1 - t) * a[:, 0, :3, 3] + t * b[:, 0, :3, 3] + (u @ offset)[..., 0]
        trial[:, 1:, :3, :3] = partner(t)
        trial[:, 1:, :3, 3] = (1 - t) * prior[:, :3, 3] + t * following[:, :3, 3]
        for k in (1, 2):
            deepest = np.maximum(deepest, _separation(shapes, trial, 0, k)[0].min(1))
    penalty = 25. * np.maximum(0., twist - 3.)**2
    penalty += (deepest / (.002 * scale))**2 + 48 * (deepest > 0.)
    return (twist + penalty).reshape(len(right), len(left))


def release_cost(sample, shapes, scale):
    """Leave room beside the neck for the hand to peel off the shoulder."""
    arms, receiver = sample
    trial = np.concatenate((arms[:, 1:], np.broadcast_to(receiver, arms.shape)), axis=1)
    depth = _separation(shapes, trial, 0, 2)[0].min(1)
    return np.square(np.maximum(0., depth / scale + .018) / .002)


def _detour(arm, receiver, shapes, scale):
    """Try small rotations about the elbow. Keep the upper arm and both ends of the interval fixed."""
    from itertools import product

    axes = np.array(list(product((-1., 0., 1.), repeat=3)))
    axes = axes[np.any(axes, axis=1)]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    turns = (np.deg2rad([.5, 1, 2, 3, 5])[:, None, None] * axes).reshape(-1, 3)
    trials = np.broadcast_to(np.concatenate((arm[None], receiver)), (len(turns), 3, 4, 4)).copy()
    trials[:, 0, :3, :3] = _rotations(turns) @ arm[:3, :3]
    gaps = -np.maximum(*[_separation(shapes, trials, 0, k)[0].min(1) for k in (1, 2)])
    for i in np.flatnonzero(gaps > .0016 * scale):
        yield turns[i], trials[i, 0]


def bridge_touches(motion, scene, joints):
    """Correct small residuals on the real parented curves, never move the sampled frames."""
    from contact_solver import _curves, _pose
    from mathutils import Quaternion, Vector
    from support_handoff import _clear
    from types import SimpleNamespace

    keyed = {}
    for f, a, j, b, k in getattr(motion, 'shoulder_arcs', ()):
        links = motion.links[a]
        if links.solids or links.held or links.ground.get('source') != 'explicit':
            continue
        ob = joints[a][TAGS[j + 1]]
        if ob not in keyed:
            curves = list(_curves(ob))
            times = [{p.co.x for p in curve.keyframe_points if p.interpolation == 'LINEAR'} for curve in curves]
            keyed[ob] = curves, set.intersection(*times) if len(times) == 4 else set()
        curves, times = keyed[ob]
        if f not in times or f + 1 not in times:
            continue
        arm, scale = motion.geometry[a]
        other = motion.geometry[b][0]
        shapes = arm[j + 1], other[k], other[8]
        support = {a: (SimpleNamespace(floor=[links.ground['z']]), [])}
        # Refine next to a correction only. Ordinary intervals need no extra keys.
        pending = [.875, .625, .375, .125, .75, .25, .5]
        extra = set()
        while pending or extra:
            t = pending.pop() if pending else min(extra)
            extra.discard(t)
            scene.frame_set(f, subframe=t)
            fore = np.asarray(ob.matrix_world)
            receiver = np.array([joints[b][TAGS[n]].matrix_world for n in (k, 8)])
            at = np.concatenate((fore[None], receiver))[None]
            if max(_separation(shapes, at, 0, i)[0].min() for i in (1, 2)) < -.0003 * scale:
                continue
            poses = {name: _pose(parts) for name, parts in joints.items()}
            for turn, trial in _detour(fore, receiver, shapes, scale):
                poses[a][j + 1] = trial
                if _clear((a, j), poses, motion.geometry, support, 0):
                    axis = ob.matrix_world.to_quaternion().inverted() @ Vector(turn)
                    ob.rotation_quaternion = ob.rotation_quaternion.normalized() @ Quaternion(axis, axis.length)
                    ob.keyframe_insert(data_path='rotation_quaternion', frame=f + t)
                    if t * 8 == int(t * 8):
                        extra.update((t - .0625, t + .0625))
                    for curve in curves:
                        for key in curve.keyframe_points:
                            if key.co.x == f + t:
                                key.interpolation = 'LINEAR'
                    break
