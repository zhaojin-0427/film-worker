"""Measure real L3 meshes against a horizontal support surface inside Blender.

Call capture_support before joint-space changes, then repair_support with its
reference. The optional shot-level support mapping is keyed by actor name.
Its members are ground_z (metres or None), shoes ({'L': name, 'R': name})
held ([name, ...] or {name: 'L' | 'R' | 'both'}) and solids (object names
or local boxes with object, at, size and allow). Set grip_ik to False for
intentional two-handed releases. The compiler's objects
mapping disambiguates repeated names in successive shots.
"""
import math
import re
from dataclasses import dataclass

import numpy as np

if __package__:
    from .contact_checks import held_sides
    from .support_steps import plant
    from .support_solids import parse_solids, penetration
else:
    from contact_checks import held_sides
    from support_steps import plant
    from support_solids import parse_solids, penetration


_EPS = .0001
_SEVERE = .01
_SIDES = 'LR'
_FLOORS = {'floor', 'ground', 'roof', 'rooftop', 'stage', 'platform', '地面', '地板', '天台', '屋顶', '舞台'}
_HANDLES = {'grip', 'handle', '手柄', '把手', '握把', '握点'}
_SHOES = {'L': {'左鞋', '左脚', '左靴', 'shoel', 'leftshoe', 'shoeleft', 'bootl', 'leftboot', 'footl'},
          'R': {'右鞋', '右脚', '右靴', 'shoer', 'rightshoe', 'shoeright', 'bootr', 'rightboot', 'footr'}}


def _name(name):
    return re.sub(r'[\s._-]', '', re.sub(r'\.\d{3,}$', '', name).lower())


def _meshes(obj):
    return [o for o in (obj, *obj.children_recursive) if o.type == 'MESH' and len(o.data.vertices)]


def _vertices(mesh):
    data = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', data.ravel())
    return data.astype(float)


def _flat_top(vertices, transform):
    world = vertices @ transform.T
    if not np.isfinite(world).all():
        return False
    z = world[:, 2]
    levels = (z - z.min() < _EPS) | (z.max() - z < _EPS)
    top = world[z.max() - z < _EPS]
    return levels.all() and len(top) >= 3 and np.linalg.matrix_rank(top - top[0], tol=1e-5) == 2


def _floor_name(ob):
    return ob.type == 'MESH' and _name(ob.name.rsplit(' · ', 1)[-1]) in _FLOORS


def _floor(objects):
    # The compiler names grouped props "hall · floor.001". A name alone
    # cannot establish which level to use in a multi-level set.
    floors = [ob for ob in objects if _floor_name(ob) and not ob.hide_render]
    if len(floors) != 1:
        return None
    ob = floors[0]
    if not len(ob.data.vertices) or ob.modifiers or ob.data.shape_keys:
        return None
    parent = ob.parent
    while parent:
        if parent.type != 'EMPTY' or any(c.type == 'MESH' and c.data.name.startswith('L3 torso')
                                         for c in parent.children):
            return None
        parent = parent.parent
    if _flat_top(_vertices(ob.data), np.asarray(ob.matrix_world)[:3, :3]):
        return ob


@dataclass
class _Links:
    root: object
    shoes: dict
    held: dict
    handles: dict
    ground: dict
    floor: object
    solids: list
    grip_ik: bool
    other_floors: tuple


def _links(parts, objects, support):
    root = parts['root']
    members = {o for col in root.users_collection for o in col.all_objects}
    if objects is None:
        objects = {o.name: o for o in members if o.parent is None}
    name = next((name for name, ob in objects.items() if ob == root), root.name)
    if support is not None and not isinstance(support, dict):
        raise ValueError('support 必须按本镜头的人物名称分组')
    options = (support or {}).get(name, {})
    if not isinstance(options, dict) or options.keys() - {'ground_z', 'shoes', 'held', 'solids', 'grip_ik'}:
        raise ValueError(f'{name} 的 support 可指定 ground_z、shoes、held、solids 和 grip_ik')
    floor = None
    if 'ground_z' in options:
        z = options['ground_z']
        if z is not None and (type(z) not in (float, int) or not math.isfinite(z)):
            raise ValueError('ground_z 应填写有限高度（米）或 null')
        ground = dict(source='disabled' if z is None else 'explicit', z=z)
    else:
        floor = _floor(sorted(members, key=lambda o: o.name))
        ground = dict(source='mesh', object=floor.name) if floor else dict(source='unavailable')

    def target(label):
        if not isinstance(label, str) or label not in objects:
            raise ValueError(f'{name} 的接触道具 {label!r} 不在本镜头')
        ob = objects[label]
        if ob in parts.values() or ob == floor or ob.type not in ('EMPTY', 'MESH'):
            raise ValueError(f'{label} 不能作为 {name} 的跟随道具')
        return ob

    shoe_names = options.get('shoes', {})
    if not isinstance(shoe_names, dict) or shoe_names.keys() - {'L', 'R'}:
        raise ValueError('shoes 应按 L、R 指定鞋物体名')
    shoes = {s: target(label) for s, label in shoe_names.items()}
    held_names = held_sides(options.get('held', {}))
    held = {target(label): side for label, side in held_names.items()}
    # Never guess which performer owns a loose prop in a crowd.
    solo = not any(o != parts['torso'] and o.type == 'MESH' and
                   o.data.name.startswith('L3 torso') for o in members)
    handles = {}
    for label, ob in objects.items():
        if ob in parts.values() or ob.type not in ('EMPTY', 'MESH'):
            continue
        key = _name(label)
        for s in _SIDES:
            if 'shoes' not in options and (ob.parent == parts['shin.' + s] or solo and key in _SHOES[s]):
                shoes[s] = ob
        if ob.parent or ob in shoes.values() or ob == floor:
            continue
        candidates = [child for child in ob.children_recursive if child.type == 'EMPTY' and
                      _name(child.name) in _HANDLES and child.animation_data]
        if solo and 'held' not in options and (candidates or key in ('carrier', '手持道具')):
            held[ob] = 'root'
        if ob in held and candidates:
            handles[ob] = candidates
    if len(set(shoes.values())) != len(shoes) or set(shoes.values()) & held.keys():
        raise ValueError('同一个物体不能重复指定为鞋子或手持物')
    solids = parse_solids(options.get('solids', []), objects, parts)
    ik = options.get('grip_ik', True)
    if type(ik) is not bool:
        raise ValueError('grip_ik 应为布尔值')
    if floor and any(floor in ob.children_recursive for ob in (*shoes.values(), *held)):
        floor, ground = None, dict(source='unavailable')
    others = tuple(ob for ob in members if ob != floor and _floor_name(ob)) if floor else ()
    return _Links(root, shoes, held, handles, ground, floor, solids, ik, others)


def _tip(ob):
    # The L3 distal cap is the face farthest from the joint in local space.
    return np.array(max(ob.data.polygons, key=lambda p: p.center.length_squared).center)


def _world(matrix, point):
    return matrix[:, :3, :3] @ point + matrix[:, :3, 3]


def _endpoints(parts, matrices):
    return {k: _world(matrices[ob], _tip(ob)) for k, ob in parts.items()
            if k.startswith(('forearm.', 'shin.')) and ob in matrices}


def capture_support(scene, parts, start, end, *, objects=None, support=None):
    """Remember independent attachments before a self-collision pass."""
    original, subframe = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(start)
        links = _links(parts, objects, support)
        wanted = {parts['shin.' + s] for s, ob in links.shoes.items() if not ob.parent}
        if links.handles or any(side != 'root' and not ob.parent for ob, side in links.held.items()):
            wanted.update(parts['forearm.' + s] for s in _SIDES)
        matrices = {ob: np.empty((end - start + 1, 4, 4)) for ob in wanted}
        if matrices:
            for i, frame in enumerate(range(start, end + 1)):
                scene.frame_set(frame)
                for ob in wanted:
                    matrices[ob][i] = ob.matrix_world
        return _endpoints(parts, matrices)
    finally:
        scene.frame_set(original, subframe=subframe)


@dataclass
class _Track:
    matrices: dict
    locations: dict
    to_local: dict
    floor: np.ndarray
    bottom: dict
    tips: dict
    shapes: dict

    def cloud(self, tag, i):
        return np.concatenate([verts @ matrices[i, :3, :3].T + matrices[i, :3, 3]
                               for verts, matrices in self.shapes[tag]])


def _sample(scene, parts, links, start, end, editing):
    n = end - start + 1
    meshes = {key: [ob] for key, ob in parts.items() if key != 'root'}
    for s, shoe in links.shoes.items():
        geometry = _meshes(shoe)
        if geometry:
            meshes['shoe.' + s] = geometry
    movable = {links.root, *links.held, *links.shoes.values()}
    for group in links.handles.values():
        movable.update(group)
    tracked = movable | {o for group in meshes.values() for o in group}
    tracked.update(box.obj for box in links.solids)
    if links.floor:
        tracked.add(links.floor)
    matrices = {ob: np.empty((n, 4, 4)) for ob in tracked}
    locations = {ob: np.empty((n, 3)) for ob in movable} if editing else {}
    to_local = {ob: np.empty((n, 3, 3)) for ob in locations if ob.parent}
    visible = True
    for i, frame in enumerate(range(start, end + 1)):
        scene.frame_set(frame)
        if links.floor and (links.floor.hide_render or any(not ob.hide_render for ob in links.other_floors)):
            visible = False
        for ob, values in matrices.items():
            values[i] = ob.matrix_world
        for ob, values in locations.items():
            values[i] = ob.location
        for ob, values in to_local.items():
            values[i] = (ob.parent.matrix_world @ ob.matrix_parent_inverse).to_3x3().inverted()
    floor = np.full(n, -np.inf if links.ground.get('z') is None else links.ground['z'], dtype=float)
    if links.floor:
        # Re-evaluate the parent's motion too. Vertical travel is supported;
        # a platform that tips over requires explicit support for this shot.
        m = matrices[links.floor]
        vertices = _vertices(links.floor.data)
        transforms, index = np.unique(m[:, :3, :3], axis=0, return_inverse=True)
        if visible and np.isfinite(m).all() and all(_flat_top(vertices, t) for t in transforms):
            levels = np.array([(vertices @ t[2]).max() for t in transforms])
            floor = levels[index.reshape(-1)] + m[:, 2, 3]
        else:
            links.ground = dict(source='unavailable')
    bottom, shapes = {}, {}
    for key, group in meshes.items():
        shapes[key] = []
        low = np.full(n, np.inf)
        for ob in group:
            z = matrices[ob][:, 2]
            vertices = _vertices(ob.data)
            shapes[key].append((vertices, matrices[ob]))
            # Bound temporary allocations on long takes and detailed soles.
            for i in range(0, n, 256):
                row = slice(i, i + 256)
                h = (z[row, :3] @ vertices.T).min(axis=1) + z[row, 3]
                low[row] = np.minimum(low[row], h)
        bottom[key] = low - floor
    return _Track(matrices, locations, to_local, floor, bottom, _endpoints(parts, matrices), shapes)


def _grips(links, track):
    for held, handles in links.handles.items():
        # Stable assignment for the whole shot, including crossed wrists.
        costs = []
        for handle in handles:
            for side in _SIDES:
                dist = np.linalg.norm(track.matrices[handle][:, :3, 3] - track.tips['forearm.' + side], axis=1)
                costs.append((float(np.median(dist)), side, handle, dist))
        used = set()
        for _, side, handle, dist in sorted(costs, key=lambda row: row[:2]):
            if side not in used and handle not in used:
                used.update((side, handle))
                yield held, handle, side, dist


def _intersections(links, track, moves=None):
    pair = {'shoe.L', 'shoe.R'} <= track.shapes.keys()
    if not pair and not links.solids:
        return
    for i in range(len(track.floor)):
        clouds = {}
        if pair:
            for side in _SIDES:
                shoe = links.shoes[side]
                cloud = track.cloud('shoe.' + side, i)
                if moves and shoe in moves:
                    cloud += moves[shoe][i]
                clouds['shoe.' + side] = cloud
            hit = penetration(clouds['shoe.L'], clouds['shoe.R'])
            if hit and hit[0] > _EPS:
                yield i, 'shoe.L', 'shoe.R', *hit
        if moves is not None:
            continue
        for box in links.solids:
            m = track.matrices[box.obj][i]
            obstacle = box.corners @ m[:3, :3].T + m[:3, 3]
            for tag in track.shapes:
                if tag in box.allow:
                    continue
                if tag not in clouds:
                    clouds[tag] = track.cloud(tag, i)
                hit = penetration(clouds[tag], obstacle)
                if hit and hit[0] > _EPS:
                    yield i, tag, 'solid:' + box.obj.name, *hit


def _separate_shoes(links, track, moves):
    # Use a common root for body/ground corrections. Only the short local
    # contact between two independently animated props needs a relative move.
    if len(links.shoes) != 2 or any(o.parent for o in links.shoes.values()):
        return
    left, right = (links.shoes[s] for s in _SIDES)
    offsets = np.zeros((len(track.floor), 3))
    for i, _, _, depth, axis in _intersections(links, track, moves):
        offsets[i] = axis * min(.07, depth + .0006) * .5
    if not offsets.any():
        return
    # Taper into and out of the contact, keeping the anchor samples exact.
    neighbour = np.zeros_like(offsets)
    neighbour[:-1] += .28 * offsets[1:]
    neighbour[1:] += .28 * offsets[:-1]
    mask = ~offsets.any(axis=1)
    offsets[mask] = neighbour[mask]
    moves[left] = moves.get(left, 0.) - offsets
    moves[right] = moves.get(right, 0.) + offsets


def _report(start, links, track):
    contacts = []
    for key, low in track.bottom.items():
        for i in np.flatnonzero(low < -_EPS):
            depth = float(-low[i])
            contacts.append(dict(frame=start + int(i), a=key, b='ground', penetration_m=depth,
                                 severe=depth >= _SEVERE))
    for i, a, b, depth, _ in _intersections(links, track):
        contacts.append(dict(frame=start + i, a=a, b=b, penetration_m=depth, severe=depth >= _SEVERE))
    contacts.sort(key=lambda c: c['frame'])
    # A grip and its forearm, or a shoe and its own foot, overlap intentionally.
    # Report loss of contact separately from interpenetration.
    grips = [dict(prop=held.name, handle=handle.name, side=side, max_gap_m=float(dist.max()),
                  farthest_frame=start + int(np.argmax(dist)))
             for held, handle, side, dist in _grips(links, track)]
    return dict(frames=len(track.floor), collision_frames=len({c['frame'] for c in contacts}),
                severe_frames=len({c['frame'] for c in contacts if c['severe']}),
                max_penetration_m=max((c['penetration_m'] for c in contacts), default=0.),
                contacts=contacts, ground=links.ground, grips=grips,
                solids=len(links.solids), shoes={s: ob.name for s, ob in links.shoes.items()}, held=[ob.name for ob in links.held])


def _followers(links, track, reference):
    delta = {k: track.tips[k] - tip for k, tip in (reference or {}).items()}
    moves = {ob: delta['shin.' + s] for s, ob in links.shoes.items()
             if not ob.parent and 'shin.' + s in delta}
    for ob, side in links.held.items():
        if not ob.parent and side != 'root' and 'forearm.L' in delta:
            moves[ob] = np.mean([delta['forearm.' + s] for s in (_SIDES if side == 'both' else side)], axis=0)
    for held, handle, side, _ in _grips(links, track):
        # Only animated, flexible grips are moved relative to the held root.
        if 'forearm.' + side in delta:
            moves[handle] = delta['forearm.' + side] - moves.get(held, 0.)
    return moves


def _solution(scene, parts, links, track, moves):
    _separate_shoes(links, track, moves)
    low = track.bottom.copy()
    for side, ob in links.shoes.items():
        if ob in moves and 'shoe.' + side in low:
            low['shoe.' + side] = low['shoe.' + side] + moves[ob][:, 2]
    lift = np.maximum(0., -np.minimum.reduce(list(low.values())))
    lift[lift <= _EPS] = 0.
    points, heights = [], []
    for s in _SIDES:
        shoe = links.shoes.get(s)
        if 'shoe.' + s in low:
            tip = track.matrices[shoe][:, :3, 3] + moves.get(shoe, 0.)
            height = low['shoe.' + s]
        else:
            tip = track.tips['shin.' + s]
            height = low['shin.' + s]
        # Avoid anchoring the ankle when the knee is the contact point.
        upright = tip[:, 2] < track.matrices[parts['shin.' + s]][:, 2, 3]
        points.append(tip[:, :2])
        heights.append(np.where(upright, height + lift, np.inf))
    xy = np.stack(points, axis=1)
    scale = np.linalg.norm(_tip(parts['shin.L'])) / .45
    shift, steps, sides = plant(xy, np.stack(heights, axis=1), scene.render.fps / scene.render.fps_base, scale)
    root = np.column_stack((shift, lift))
    moves[links.root] = root
    for ob in (*links.shoes.values(), *links.held):
        if not ob.parent:
            moves[ob] = moves.get(ob, 0.) + root
    return steps, sides, xy


def _write(start, track, moves):
    changed = np.zeros(len(track.floor), dtype=bool)
    for ob, delta in moves.items():
        if ob in track.to_local:
            delta = (track.to_local[ob] @ delta[..., None])[..., 0]
        active = np.abs(delta) > 1e-6
        if not active.any():
            continue
        if ob.constraints or (ob.animation_data and any(d.data_path == 'location' for d in ob.animation_data.drivers)):
            # Leave controlled channels intact. The independent re-audit catches
            # any resulting penetration so it cannot silently pass.
            continue
        changed |= active.any(axis=1)
        for axis in np.flatnonzero(active.any(axis=0)):
            for i, value in enumerate(track.locations[ob][:, axis] + delta[:, axis]):
                ob.location[int(axis)] = float(value)
                ob.keyframe_insert(data_path='location', index=int(axis), frame=start + i)
    return changed


def audit_support(scene, parts, start, end, *, objects=None, support=None):
    """Evaluate actual world transforms on every frame without editing keys."""
    original, subframe = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(start)
        links = _links(parts, objects, support)
        return _report(start, links, _sample(scene, parts, links, start, end, False))
    finally:
        scene.frame_set(original, subframe=subframe)


def repair_support(scene, parts, start, end, *, objects=None, support=None, reference=None, planted=None):
    """Bake support translations and collision-checked, short two-hand repairs."""
    original, subframe = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(start)
        links = _links(parts, objects, support)
        track = _sample(scene, parts, links, start, end, True)
        before = _report(start, links, track)
        moves = _followers(links, track, reference)
        ik_frames = []
        if links.grip_ik and links.handles and not links.solids:
            if __package__:
                from .support_ik import repair_grips
            else:
                from support_ik import repair_grips
            ik_frames = repair_grips(scene, parts, start, track, list(_grips(links, track)), reference)
            for ob, handles in links.handles.items():
                for target in (ob, *handles):
                    if target in moves:
                        moves[target][[f - start for f in ik_frames]] = 0.
        steps, sides, xy = _solution(scene, parts, links, track, moves)
        if planted is not None:
            planted.update((steps + start).tolist())
        changed = _write(start, track, moves)
        for f in ik_frames:
            changed[f - start] = True
        final = _sample(scene, parts, links, start, end, False) if changed.any() else track
        after = _report(start, links, final)
        dx = np.diff(xy, axis=0)[steps, sides]
        root = links.root
        actual = final.matrices[root][:, :3, 3] - track.matrices[root][:, :3, 3]
        slip = dict(intervals=len(steps), before_m=float(np.linalg.norm(dx, axis=1).sum()),
                    after_m=float(np.linalg.norm(dx + np.diff(actual[:, :2], axis=0)[steps], axis=1).sum()))
        numbers = (np.flatnonzero(changed) + start).tolist()
        return dict(actor=root.name, start=start, end=end, frames=end - start + 1,
                    corrected_frames=len(numbers), corrected_numbers=numbers, before=before, after=after,
                    slip=slip, grip_ik_frames=ik_frames, max_lift_m=float(actual[:, 2].max(initial=0.)))
    finally:
        scene.frame_set(original, subframe=subframe)
