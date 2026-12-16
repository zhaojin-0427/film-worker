"""Clear a crossing on the approach to a declared touch without translating either actor."""
from collections import defaultdict
from itertools import groupby
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import TAGS, clear_poses, moved
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from .motion_limb_fit import fit_limb
    from .support_gesture import _trials
    from .support_shin import _relative_shins
    from .support_solids import penetration
    from .support_sweep import _arc
else:
    from contact_math import TAGS, clear_poses, moved
    from motion_fit import CHAINS, _chain, _observed, _pixels, _reversed
    from motion_limb_fit import fit_limb
    from support_gesture import _trials
    from support_shin import _relative_shins
    from support_solids import penetration
    from support_sweep import _arc


def _guide(row, track, pose, matrix, size, j):
    if track is None or row.get('excluded'):
        return
    people = [p for p in row['people'] if p['id'] == track]
    if len(people) != 1:
        return
    person = people[0]
    if (person.get('ambiguous') or person.get('box_source') == 'interpolated'
            or person.get('detection_confidence', 1.) < .5 or pose[9, 2, 3] <= pose[8, 2, 3]):
        return
    sides = (4, 6) if j >= 4 else (0, 2)
    pivots = {CHAINS[n][0]: tuple(_pixels(matrix, pose[n, :3, 3])) for n in sides}
    limits = (.60, .55, .42) if j >= 4 else (.60, .60, .60)
    observed = [_observed(person, k, size, c) for k, c in zip(CHAINS[j], limits)]
    if all(observed) and not _reversed(person, pivots, size, j):
        return np.array(observed[1:])


def _arc_samples(base, other):
    """Interpolate elbow rotations in the parent frame, preserving both bone lengths."""
    end = np.broadcast_to(other, base.shape)
    upper = base[:, 0, :3, :3]
    transpose = upper.transpose(0, 2, 1)
    offset = transpose @ (base[:, 1, :3, 3:] - base[:, 0, :3, 3:])
    goal = end[:, 0, :3, :3]
    swing = _arc(upper, goal)
    bend = _arc(transpose @ base[:, 1, :3, :3], goal.transpose(0, 2, 1) @ end[:, 1, :3, :3])
    torso = _arc(base[:, 2, :3, :3], end[:, 2, :3, :3])

    def at(t):
        sample = (1 - t) * base + t * end
        arm = swing(t)
        sample[:, 0, :3, :3] = arm
        sample[:, 1, :3, :3] = arm @ bend(t)
        sample[:, 1, :3, 3:] = sample[:, 0, :3, 3:] + arm @ offset
        sample[:, 2, :3, :3] = torso(t)
        return sample

    return at


def _arm_options(motion, hand, other, world, following, matrix, target, support):
    from support_handoff import _clear

    a, j = hand
    ref = motion.refs[a][j]
    chain = _chain(world[a], j, ref)
    prior = _chain(following[a], j, ref)
    wrist = _pixels(matrix, chain[-1])
    # Foreshortened wrists may be out of reach. Include a partial correction
    # and the original arm, even when its partner will need to change bend.
    options = np.concatenate([_trials(chain, matrix, target[0], wrist + t * (target[1] - wrist))
                              for t in (1., .55)])
    angles = np.zeros((len(options) + 1, 8, 3))
    angles[1:, j:j + 2] = options
    trials = moved(world[a], angles)
    fore = trials[:, j + 1]
    elbow = fore[:, :3, 3]
    points = np.stack((elbow, elbow + fore[:, :3, :3] @ ref), axis=1)
    offset = _pixels(matrix, points) - target
    error = np.linalg.norm(offset, axis=(1, 2)) / min(motion.size)
    shift = np.linalg.norm(points - chain[0] - (prior[1:] - prior[0]), axis=(1, 2))
    cost = error + .16 * shift / motion.geometry[a][1] + .02 * np.linalg.norm(angles, axis=(1, 2))
    valid = np.isfinite(cost) & (error <= error[0]) & (np.linalg.norm(angles, axis=2).max(1) < np.radians(95))
    valid &= np.linalg.norm(offset[:, 1], axis=1) <= np.linalg.norm(offset[0, 1]) + 1e-6
    selected = []
    for n in np.argsort(np.where(valid, cost, np.inf), kind='stable'):
        if not valid[n] or len(selected) >= 64:
            break
        if _clear(hand, {**world, a: trials[n]}, motion.geometry, support, 0, pending=other):
            selected.append(n)
    return angles[selected], trials[selected][:, [j, j + 1, 8]], cost[selected]


def _arms(motion, pair, f, poses, matrices, goals, support):
    # A single-arm solve against an already embedded partner can reject both
    # good solutions. Search the Cartesian product, testing the actual meshes.
    choices = [_arm_options(motion, hand, pair[1 - i], poses[f], poses[f + 1], matrices[f], goals[hand], support)
               for i, hand in enumerate(pair)]
    (_, left, u), (_, right, v) = choices
    shapes = [motion.geometry[a][0][k] for a, j in pair for k in (j, j + 1, 8)]
    i, k = np.indices((len(left), len(right))).reshape(2, -1)
    if not len(i):
        return
    scale = min(motion.geometry[a][1] for a, j in pair)
    # Each triple contains the upper arm, forearm and torso. Check the two
    # forearms against both torsos as well when traversing the bend.
    between = [(0, 3), (0, 4), (1, 3), (1, 4)]
    swept = between + [(1, 5), (2, 4), (1, 2), (4, 5)]
    valid = clear_poses(shapes, np.concatenate((left[i], right[k]), axis=1), .001 * scale, between)
    for frame in (f - 1, f + 1):
        if frame not in poses:
            continue
        arcs = [_arc_samples(choice[1], poses[frame][a][[j, j + 1, 8]]) for choice, (a, j) in zip(choices, pair)]
        for t in (.5, .25, .75, .125, .375, .625, .875):
            if not valid.any():
                return
            trials = np.concatenate((arcs[0](t)[i[valid]], arcs[1](t)[k[valid]]), axis=1)
            valid[valid] = clear_poses(shapes, trials, .0025 * scale, swept)
    if valid.any():
        n = np.where(valid, u[i] + v[k], np.inf).argmin()
        return choices[0][0][i[n]], choices[1][0][k[n]]


def _leg(motion, leg, other, poses, matrices, goals, weights, support):
    from support_handoff import _clear

    a, j = leg
    b, k = other
    shapes, scale = motion.geometry[a]
    shins = shapes[j + 1], motion.geometry[b][0][k + 1]
    ref = motion.refs[a][j]
    # A single correction throughout the overlap avoids switching direction
    # when the nearest faces change, including a brief loss of the ankle.
    samples = [fit_limb(*_chain(poses[f][a], j, ref), *goal, matrices[f], limit_deg=20.)
               for f, goal in goals.items()]
    delta = np.median(samples, axis=0)
    if not delta.any():
        return
    for gain in (1., 1.1, 1.2, .85, .7, .5):
        prior, keys = None, {}
        for f, weight in weights.items():
            angles = np.zeros((8, 3))
            angles[j:j + 2] = delta * weight * gain
            original = poses[f][a]
            trial = moved(original, angles)[0]
            current = _relative_shins(trial[j + 1], poses[f][b][k + 1], shins)
            if prior and penetration(*(np.vstack(p) for p in zip(prior, current))):
                break
            prior = current
            if not weight:
                continue
            chain = _chain(trial, j, ref)
            before = _chain(original, j, ref)
            if np.linalg.norm(chain - before, axis=1).max() > .16 * scale:
                break
            if f in goals:
                old = np.linalg.norm(_pixels(matrices[f], before[1:]) - goals[f])
                new = np.linalg.norm(_pixels(matrices[f], chain[1:]) - goals[f])
                if not new < old:
                    break
            if not _clear(leg, {**poses[f], a: trial}, motion.geometry, support, 0):
                break
            keys[f] = angles
        else:
            return keys


def _crossings(motion, shot, poses, fps):
    from contact_cast import _contacts
    from support_handoff import _world

    arms, legs = set(), defaultdict(set)
    for row in shot['reaches']:
        a, b = row['actor'], row['target']
        pair = (a, TAGS.index('upper_arm.' + row['side'])), (b, TAGS.index('upper_arm.' + row['target_side']))
        for f in range(max(shot['start'], row['start'] - round(.5 * fps)), row['end'] + 1):
            if f not in poses:
                continue
            approach = f < row['start']
            world = {key: _world(motion.geometry[key][0], poses[f][key], (j, j + 1) if approach else (1, 3))
                     for key, j in pair}
            for _, _, i, k, depth, _ in _contacts(world):
                if approach and depth >= .01:
                    arms.add((f, pair))
                if not approach:
                    legs[(a, 2 * i), (b, 2 * k)].add(f)
    return sorted(arms), legs


def _windows(hits, rows, poses, fps):
    """Taper a short, contiguous crossing to zero at both unmodified guards."""
    fade = max(3, round(.15 * fps))
    for _, group in groupby(enumerate(sorted(hits)), lambda item: item[1] - item[0]):
        run = [f for _, f in group]
        if not 2 <= len(run) <= max(2, round(.4 * fps)):
            continue
        lo, hi = run[0] - fade, run[-1] + fade
        if any(f not in poses or rows[f].get('excluded') or rows[f].get('shot') != rows[run[0]].get('shot')
               for f in range(lo, hi + 1)):
            continue
        weights = {f: .5 + .5 * np.cos(max(0, run[0] - f, f - run[-1]) * np.pi / fade)
                   for f in range(lo, hi + 1)}
        yield run, range(lo + 1, hi), weights


def _airborne(rows, pairs, leg, frames, track):
    """A support observation or identity change vetoes even a tapered leg key."""
    a, j = leg
    for f in frames:
        if pairs[f].get(a, track) != track:
            return False
        for person in rows[f]['people']:
            if person['id'] == track and person.get('foot_state', {}).get(CHAINS[j][-1]) == 'support_candidate':
                return False
    return True


def clear_pair(motion, scene, shot, objects, joints, planted):
    """Only key free chains. Reserve the timed reach for the shoulder solver."""
    if not shot.get('reaches') or not getattr(motion, 'extension_context', None):
        return {}
    from contact_solver import _bake, _pose
    from support_handoff import _editable

    matrices, pairs, locked, occupied, _ = motion.extension_context
    start, end = shot['start'], shot['end']
    fps = scene.render.fps / scene.render.fps_base
    rows = {row['frame']: row for row in motion.shot_rows}
    poses, support, changes = {}, {}, defaultdict(dict)
    original, sub = scene.frame_current, scene.frame_subframe

    def free(limb, frames):
        a, j = limb
        links = motion.links[a]
        upper, lower = (joints[a][TAGS[n]] for n in (j, j + 1))
        if (links.held or links.shoes or links.solids or links.ground.get('source') != 'explicit'
                or limb in locked or j not in motion.refs[a] or set(upper.children_recursive) != {lower}
                or any(ob.rotation_mode != 'QUATERNION' or not _editable(ob) or any(ob.lock_rotation)
                       for ob in (upper, lower))
                or any(limb in occupied.get(f, ()) or f in changes[a] for f in frames)):
            return False
        floor = links.ground['z']
        if j < 4 and (objects[a].name not in planted
                      or not planted[objects[a].name].isdisjoint(range(frames.start - 1, frames.stop))):
            return False
        shapes, scale = motion.geometry[a]
        support[a] = SimpleNamespace(floor=[floor + .02 * scale]), []
        return all((shapes[n].vertices @ poses[f][a][n, 2, :3]).min() + poses[f][a][n, 2, 3] > floor + .03 * scale
                   for f in frames for n in (j, j + 1))

    def guide(f, limb):
        a, j = limb
        return _guide(rows[f], pairs[f].get(a), poses[f][a], matrices[f], motion.size, j)

    def apply(a, keys):
        for f, delta in keys.items():
            if delta.any():
                poses[f][a] = moved(poses[f][a], delta)[0]
                changes[a][f] = delta

    try:
        for f in matrices:
            scene.frame_set(f)
            poses[f] = {a: _pose(parts) for a, parts in joints.items()}
        arms, legs = _crossings(motion, shot, poses, fps)
        for f, pair in arms:
            if (f + 1 not in poses or rows[f].get('shot') != rows[f + 1].get('shot')
                    or any(not free(hand, range(f, f + 1)) or pairs[f].get(hand[0]) != pairs[f + 1].get(hand[0])
                           for hand in pair)):
                continue
            goals = {hand: guide(f, hand) for hand in pair}
            if all(goal is not None for goal in goals.values()):
                solution = _arms(motion, pair, f, poses, matrices, goals, support)
                if solution:
                    for hand, delta in zip(pair, solution):
                        apply(hand[0], {f: delta})
        for pair, hits in legs.items():
            for run, frames, weights in _windows(hits, rows, poses, fps):
                for leg, other in (pair, pair[::-1]):
                    if not free(leg, frames):
                        continue
                    goals = {f: g for f in run if (g := guide(f, leg)) is not None}
                    if len(goals) < max(2, len(run) - 1):
                        continue
                    if not _airborne(rows, pairs, leg, frames, pairs[next(iter(goals))][leg[0]]):
                        continue
                    keys = _leg(motion, leg, other, poses, matrices, goals, weights, support)
                    if keys:
                        apply(leg[0], keys)
                        break
        for a, keys in changes.items():
            if keys:
                _bake(scene, joints[a], keys, start, end)
        return {objects[a].name: sorted(keys) for a, keys in changes.items() if keys}
    finally:
        scene.frame_set(original, subframe=sub)
