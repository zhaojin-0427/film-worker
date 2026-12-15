"""Horizontal foot planting for a rigid actor with no independent foot bones."""
import numpy as np


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def plant(xy, height, fps, scale):
    """Find slow contacts, then remove their drift by a common root offset.

    xy and height are N x 2 x 2 and N x 2 after vertical correction.  Each
    constraint is on the motion between two sampled frames.  When both legs
    carry weight we favour the more stationary one.  A root translation
    preserves all local rotations, bone lengths and self-collision distances.
    """
    count = len(height)
    delta = np.diff(xy, axis=0)
    speed = np.linalg.norm(delta, axis=-1) * fps / scale
    close = height <= .008 * scale
    eligible = close[1:] & close[:-1] & (speed <= .32)
    for side in range(2):
        for lo, hi in _runs(eligible[:, side]):
            if hi - lo < max(2, round(.08 * fps)):
                eligible[lo:hi, side] = False
    # This also keeps a truly stationary foot planted through double support.
    cost = np.where(eligible, speed, np.inf)
    choice = np.argmin(cost, axis=1)
    active = np.any(eligible, axis=1)
    steps = np.flatnonzero(active)
    desired = delta[steps, choice[steps]]
    correction = np.zeros((count, 2))
    if len(steps):
        # Least squares on inter-frame error and absolute change to the
        # original track. The tridiagonal system is linear in shot length.
        # Inactive edges blend into the authored track at exchanges of support.
        weight = np.where(active, 1., .035)
        diagonal = (np.r_[weight, 0.] + np.r_[0., weight] + (.9 / fps)**2)
        diagonal[~np.any(close, axis=1)] += 1e6  # airborne samples stay fixed
        correction[steps] += desired
        correction[steps + 1] -= desired
        for i in range(1, count):
            ratio = weight[i - 1] / diagonal[i - 1]
            diagonal[i] -= weight[i - 1] * ratio
            correction[i] += correction[i - 1] * ratio
        correction[-1] /= diagonal[-1]
        for i in range(count - 2, -1, -1):
            correction[i] = (correction[i] + weight[i] * correction[i + 1]) / diagonal[i]
        # Long continuous travel should not drag the actor away from the shot.
        correction /= np.maximum(1., np.linalg.norm(correction, axis=1, keepdims=True) / (.035 * scale))
        correction[~np.any(close, axis=1)] = 0.
    return correction, steps, choice[steps]
