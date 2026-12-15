"""Check interactions between different rigid actors, excluding adjacent parts of the same body."""
from itertools import combinations

import numpy as np

if __package__:
    from .support_solids import penetration
else:
    from support_solids import penetration


def between(scene, cast, start, end):
    if len(cast) < 2:
        return []
    current, subframe = scene.frame_current, scene.frame_subframe
    parts = {name: [(key, ob, np.array([v.co[:] for v in ob.data.vertices]))
                    for key, ob in actor.items() if key != 'root'] for name, actor in cast.items()}
    hits = []
    try:
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            world = {}
            for name, limbs in parts.items():
                points = []
                for _, ob, vertices in limbs:
                    matrix = np.asarray(ob.matrix_world)
                    points.append(vertices @ matrix[:3, :3].T + matrix[:3, 3])
                lo = np.stack([p.min(axis=0) for p in points])
                hi = np.stack([p.max(axis=0) for p in points])
                world[name] = points, lo, hi
            for a, b in combinations(parts, 2):
                left, low, high = world[a]
                right, lo, hi = world[b]
                overlap = (high[:, None] > lo) & (hi > low[:, None])
                for i, j in zip(*np.nonzero(overlap.all(axis=2))):
                    hit = penetration(left[i], right[j])
                    if hit and hit[0] > .0001:
                        hits.append(dict(frame=frame, a=a + ' · ' + parts[a][i][0], b=b + ' · ' + parts[b][j][0],
                                         penetration_m=round(hit[0], 7), severe=hit[0] >= .01))
    finally:
        scene.frame_set(current, subframe=subframe)
    return hits
