"""Convex contact queries for the L3 foot props and explicit obstacle boxes."""
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class Solid:
    obj: object
    corners: np.ndarray
    allow: set


def _vector(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 3 or
            any(type(x) not in (int, float) for x in value) or not np.isfinite(value).all()):
        raise ValueError('solids 的 at 和 size 需要三个有限数值')
    return np.asarray(value, dtype=float)


def parse_solids(entries, objects, parts):
    """OBBs are local to the named prop. Exceptions apply to a single box."""
    if not isinstance(entries, list):
        raise ValueError('solids 必须是碰撞盒列表')
    tags = (parts.keys() - {'root'}) | {'shoe.L', 'shoe.R'}
    result = []
    for item in entries:
        if isinstance(item, str):
            item = {'object': item}
        if not isinstance(item, dict) or item.keys() - {'object', 'size', 'at', 'allow'}:
            raise ValueError('solids 仅接受物体名称或 object、at、size、allow 定义')
        name = item.get('object')
        ob = objects.get(name) if isinstance(name, str) else None
        if ob is None or ob in parts.values() or ob.type not in ('MESH', 'EMPTY'):
            raise ValueError(f'本镜头没有有效的碰撞道具 {name!r}')
        allow = item.get('allow', [])
        if not isinstance(allow, list) or any(not isinstance(k, str) or k not in tags for k in allow):
            raise ValueError(f'{name} 的 allow 只能列出 L3 身体分段或 shoe.L、shoe.R')
        if 'size' in item:
            center = _vector(item.get('at', (0, 0, 0)))
            size = _vector(item['size'])
            corners = center + np.array(list(product((-.5, .5), repeat=3))) * size
        elif ob.type == 'MESH' and 'at' not in item:
            corners = np.array(ob.bound_box)
            size = np.ptp(corners, axis=0)
        else:
            raise ValueError(f'{name} 的碰撞盒需要指定 size')
        if np.any(size <= 0):
            raise ValueError(f'{name} 的碰撞盒三轴尺寸必须大于零')
        result.append(Solid(ob, corners, set(allow)))
    return result


def penetration(a, b):
    """Return (depth, normal A→B) for two convex hulls of world-space vertices.

    Expand a tetrahedron inside the Minkowski difference A−B. A negative
    support plane proves separation. When its closest face reaches the outer
    support plane, its distance gives the minimum translation for separation.
    This also handles one object completely enclosed by a declared solid.
    """
    if np.any(a.max(0) <= b.min(0)) or np.any(b.max(0) <= a.min(0)):
        return None

    def extreme(direction):
        return a[(a @ direction).argmax()] - b[(b @ direction).argmin()]

    def farthest(direction):
        return max((extreme(direction), extreme(-direction)), key=lambda point: abs((point - p) @ direction))

    axis = np.eye(3)[0]
    p, q = extreme(axis), extreme(-axis)
    edge = p - q
    r = farthest(np.cross(edge, np.eye(3)[np.argmin(np.abs(edge))]))
    normal = np.cross(edge, r - p)
    s = farthest(normal)
    if abs((s - p) @ normal) < 1e-14:
        return None  # degenerate, coplanar hulls have no volume
    points = np.array([p, q, r, s])
    center = points.mean(0)
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    for _ in range(96):
        u, v, w = points[faces].transpose(1, 0, 2)
        normals = np.cross(v - u, w - u)
        lengths = np.linalg.norm(normals, axis=1)
        normals[np.sum(normals * (u - center), axis=1) < 0] *= -1
        normals /= np.maximum(lengths[:, None], 1e-15)
        distance = np.sum(normals * u, axis=1)
        distance[lengths < 1e-14] = np.inf
        nearest = distance.argmin()
        axis = normals[nearest]
        point = extreme(axis)
        depth = point @ axis
        if depth <= 0:
            return None
        if depth - distance[nearest] <= 1e-6:
            return float(depth), axis
        # Remove all visible faces and join the new point to the silhouette.
        visible = normals @ point - distance > 1e-10
        edges = set()
        for i, j, k in faces[visible]:
            for e in ((i, j), (j, k), (k, i)):
                edges.symmetric_difference_update([tuple(sorted(e))])
        if not edges:
            break
        new = [(i, j, len(points)) for i, j in sorted(edges)]
        faces = np.vstack((faces[~visible], new))
        points = np.vstack((points, point))
    # The support distance remains a separating translation even for a
    # nearly spherical mesh where the per-query iteration limit was reached.
    return float(depth), axis
