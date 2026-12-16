"""Repair the interpolation of a short, previously separated shin crossing."""
from itertools import groupby
from types import SimpleNamespace

import numpy as np

if __package__:
    from .contact_math import TAGS, PAIRS, clear_poses, _separation, moved
else:
    from contact_math import TAGS, PAIRS, clear_poses, _separation, moved


def _edges(row, limit):
    body = row['body']
    active = set(body['corrected_numbers'])
    fixes = {c['frame'] for c in body['before']['contacts']
             if c['frame'] in active and {c['a'], c['b']} == {'shin.L', 'shin.R'}}
    edges = set()
    for _, run in groupby(enumerate(sorted(fixes)), lambda item: item[1] - item[0]):
        frames = [f for _, f in run]
        if len(frames) <= limit:
            edges.update(range(max(row['start'], frames[0] - 1), min(row['end'], frames[-1] + 1)))
    return edges


def _solve(shapes, scale, samples, j, floor):
    """Select a single small detour through the whole interval. Independent
    corrections can swap the separating side and create a second contact.
    """
    poses = np.array(samples)
    depth = _separation(shapes, poses, 1, 3)[0].min(1)
    if depth.max() < .0001 * scale:
        return
    times = np.arange(1, len(poses) + 1) / (len(poses) + 1)
    peak = float(np.clip(times[depth.argmax()], .125, .875))
    axes = np.stack(np.meshgrid(*[[-1., 0., 1.]] * 3), -1).reshape(-1, 3)
    axes = axes[axes.any(1)]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    turns = np.concatenate([np.radians(n) * axes for n in (.25, .5, 1., 1.5, 2., 3., 4.)])
    angles = np.zeros((len(turns) * 3, 8, 3))
    angles[:, j] = np.tile(turns, (3, 1))
    angles[:, j + 1] = np.vstack((-1.75 * turns, np.zeros_like(turns), turns))
    vertices = shapes[j + 1].vertices
    tip = vertices.mean(0) * 2
    cost = np.sum(angles**2, axis=(1, 2)) * scale**2
    pairs = [pair for pair in PAIRS if j in pair or j + 1 in pair]
    for i in np.argsort(-depth):
        t = times[i]
        pose = poses[i]
        trial = moved(pose, angles * min(t / peak, (1 - t) / (1 - peak)))
        shin = trial[:, j + 1]
        height = (shin[:, 2, :3] @ vertices.T).min(1) + shin[:, 2, 3] - floor
        valid = (height > .005 * scale) & clear_poses(shapes, trial, .0003 * scale, pairs)
        if not valid.any():
            return
        drift = (shin[:, :3, :3] - pose[j + 1, :3, :3]) @ tip + shin[:, :3, 3] - pose[j + 1, :3, 3]
        cost += np.sum(drift**2, axis=1)
        cost, angles = cost[valid], angles[valid]
    return peak, angles[cost.argmin()]


def _write(parts, j, at, angles):
    from contact_solver import _curves
    from mathutils import Vector, Quaternion

    for k in (j, j + 1):
        ob = parts[TAGS[k]]
        turn = ob.matrix_world.to_quaternion().inverted() @ Vector(angles[k])
        ob.rotation_quaternion = ob.rotation_quaternion.normalized() @ Quaternion(turn, turn.length)
        ob.keyframe_insert(data_path='rotation_quaternion', frame=at)
        for curve in _curves(ob):
            for key in curve.keyframe_points:
                if key.co.x == at:
                    key.interpolation = 'LINEAR'


def bridge_steps(scene, group, actors, shot, planted):
    from contact_solver import _curves, _geometry, _pose
    from support_handoff import _clear, _editable

    limit = max(2, round(.4 * scene.render.fps / scene.render.fps_base))
    geometry = None
    for row in group:
        a = row['name']
        links = row['support']['after']
        edges = _edges(row, limit) - planted[a]
        if (not edges or links['ground'].get('source') != 'explicit' or links['solids']
                or links['shoes'] or links['held'] or row['body']['after']['contacts']):
            continue
        parts = actors[a]
        if any(parts[TAGS[j + 1]].children or set(parts[TAGS[j]].children) != {parts[TAGS[j + 1]]}
               for j in (0, 2)):
            continue
        legs = [parts[tag] for tag in TAGS[:4]]
        if any(ob.rotation_mode != 'QUATERNION' or any(ob.lock_rotation) or not _editable(ob) for ob in legs):
            continue
        for ob in legs:
            curves = list(_curves(ob))
            if len(curves) != 4:
                edges.clear()
                break
            for curve in curves:
                # Require consecutive linear keys bordering the interval. This
                # protects earlier fractional fixes and sparse guard samples.
                keys = list(curve.keyframe_points)
                edges.intersection_update(int(left.co.x) for left, right in zip(keys, keys[1:])
                                          if left.co.x in edges and left.interpolation == 'LINEAR'
                                          and right.co.x == left.co.x + 1)
        if not edges:
            continue
        if geometry is None:
            geometry = {name: _geometry(limbs) for name, limbs in actors.items()}
        shapes, scale = geometry[a]
        floor = links['ground']['z']
        support = {a: (SimpleNamespace(floor=[floor]), [])}
        for f in sorted(edges):
            if not shot['start'] <= f < shot['end']:
                continue
            samples = [None] * 15
            for i in (4, 8, 12):
                scene.frame_set(f, subframe=i / 16)
                samples[i - 1] = _pose(parts)
            if _separation(shapes, np.array(samples[3::4]), 1, 3)[0].min(1).max() < 0:
                continue
            for i in range(1, 16):
                if i % 4:
                    scene.frame_set(f, subframe=i / 16)
                    samples[i - 1] = _pose(parts)
            pose = samples[7]
            high = [(shapes[k].vertices @ pose[k, 2, :3]).min() + pose[k, 2, 3] - floor for k in (1, 3)]
            if max(high) < .012 * scale:
                continue
            j = 2 * int(np.argmax(high))
            solved = _solve(shapes, scale, samples, j, floor)
            if not solved:
                continue
            t, angles = solved
            scene.frame_set(f, subframe=t)
            _write(parts, j, f + t, angles)
            # Check the evaluated local quaternion path in the real cast.
            # Reject the entire interval if any leg or floor contact remains.
            for i in range(1, 32):
                scene.frame_set(f, subframe=i / 32)
                cast = {name: _pose(limbs) for name, limbs in actors.items()}
                if not _clear((a, j), cast, geometry, support, 0):
                    for k in (j, j + 1):
                        parts[TAGS[k]].keyframe_delete(data_path='rotation_quaternion', frame=f + t)
                    break
