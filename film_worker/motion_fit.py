"""Fit observed L3 motion in the original camera. Runs inside the native compile."""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

if __package__:
    from .contact_math import TAGS, _rotations, moved
    from .motion_limb_fit import fit_limb
    from .motion_pairing import CORE, SEED_COST, _candidates, pair_tracks
else:
    from contact_math import TAGS, _rotations, moved
    from motion_limb_fit import fit_limb
    from motion_pairing import CORE, SEED_COST, _candidates, pair_tracks


# Match COCO landmarks, not the ends of the hand/foot meshes. The original
# rig is available only while compiling, before the ten rigid parts are bound.
CHAINS = {j: tuple(('left_' if j % 4 == 0 else 'right_') + name for name in names)
          for j, names in ((0, ('hip', 'knee', 'ankle')), (2, ('hip', 'knee', 'ankle')),
                           (4, ('shoulder', 'elbow', 'wrist')), (6, ('shoulder', 'elbow', 'wrist')))}


def _references(source):
    bones = source.parent.data.bones
    transform = (source.matrix_parent_inverse @ source.matrix_basis).inverted().to_3x3()
    height = np.ptp([v.co.z for v in source.data.vertices])
    points = {}
    for j in CHAINS:
        part, side = TAGS[j + 1].split('.')
        end = bones.get(('DEF-foot.' if j < 4 else 'DEF-hand.') + side)
        if end:
            vector = end.head_local - bones[part + '_fk.' + side].head_local
            points[j] = np.asarray(transform @ vector) / height
    return points


def _camera(scene, camera, size):
    import bpy

    w, h = size
    lens = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),
                                     x=scene.render.resolution_x, y=scene.render.resolution_y)
    m = np.asarray(lens @ camera.matrix_world.normalized().inverted())
    return np.stack(((m[3] + m[0]) * (.5 * w), (m[3] - m[1]) * (.5 * h), m[3]))


def _same_view(m, n):
    return (np.allclose(m[:2], n[:2], atol=.003, rtol=1e-6)
            and np.allclose(m[2], n[2], atol=3e-6, rtol=1e-6))


def _fit_groups(repeats, poses, matrices, a, j, *, inferred=False):
    """Only the first picture may drive an unchanged chain, even if a tip disappears."""
    groups = {}
    for f, head in repeats.items():
        if f in poses and head in poses:
            base = poses[head][a][j:j + 2]
            current = poses[f][a][j:j + 2]
            if not _same_view(matrices[head], matrices[f]):
                continue
            # Sub-millimetre floor adjustments can translate a held chain.
            # Share the inferred rotation only if both parts moved together.
            if inferred:
                shift = current[0, :3, 3] - base[0, :3, 3]
                if np.linalg.norm(shift) <= .0005:
                    current = current.copy()
                    current[:, :3, 3] -= shift
            if not np.allclose(base, current, atol=4e-6, rtol=1e-6):
                continue
        groups.setdefault(head, [head]).append(f)
        groups[f] = ()
    return groups


def _pixels(matrix, world):
    image = np.asarray(world) @ matrix[:, :3].T + matrix[:, 3]
    return image[..., :2] / np.where(image[..., 2:] > 1e-6, image[..., 2:], np.nan)


def _chain(pose, j, ref):
    a, b = pose[j:j + 2]
    return np.stack((a[:3, 3], b[:3, 3], b[:3, 3] + b[:3, :3] @ ref))


def _projection(matrix, pose, refs, center):
    names, values = ['nose'], [pose[9, :3, :3] @ center + pose[9, :3, 3]]
    for j, chain in CHAINS.items():
        if j in refs:
            names.extend(chain)
            values.extend(_chain(pose, j, refs[j]))
    return {k: p for k, p in zip(names, _pixels(matrix, values).tolist()) if math.isfinite(p[0])}


def _observed(person, name, size, confidence=.60):
    point = person['joints'].get(name)
    if point and point.get('source') == 'pose' and confidence <= point.get('confidence', 0) <= 1:
        x, y = point['x'], point['y']
        if x is not None and y is not None and 0 <= x < size[0] and 0 <= y < size[1]:
            return x, y


def _raised(person, names, size, end):
    hip, _, ankle = names
    # A stationary inverted ankle can look like a support in optical flow.
    upper = _observed(person, hip.replace('hip', 'shoulder'), size, .45)
    lower = _observed(person, hip, size, .45)
    if upper and lower and end[1] < lower[1] < upper[1]:
        return True
    return person.get('foot_state', {}).get(ankle) == 'raised_candidate'


def _reversed(person, projected, size, j):
    # A crossed wrist does not imply a side swap. Only trust clearly separated
    # shoulders/hips when deciding if the detector reversed anatomical labels.
    left, right = (CHAINS[k][0] for k in ((0, 2) if j < 4 else (4, 6)))
    a, b = (_observed(person, k, size) for k in (left, right))
    p, q = (projected.get(k) for k in (left, right))
    if not all((a, b, p, q)):
        return False
    span = min(math.dist(a, b), math.dist(p, q))
    if span < .05 * min(size):
        return False
    return math.dist(a, p) + math.dist(b, q) > math.dist(a, q) + math.dist(b, p) + span


def _inverted_pair(person, size):
    """Only a corroborated pair of airborne legs can extend a strong ankle run."""
    ankles = []
    for side in ('left_', 'right_'):
        ankle = _observed(person, side + 'ankle', size, .55)
        knee = _observed(person, side + 'knee', size, .48)
        hip = _observed(person, side + 'hip', size, .48)
        shoulder = _observed(person, side + 'shoulder', size, .48)
        if not (ankle and knee and hip and shoulder and ankle[1] < knee[1] < hip[1] < shoulder[1] - .06 * size[1]):
            return
        ankles.append(ankle)
    if math.dist(*ankles) >= .06 * min(size):
        return np.subtract(*ankles)


def _extend_ankles(tracks, inverted, size):
    """Follow two strong observations for at most three corroborated frames."""
    for (actor, shot, identity), vectors in inverted.items():
        legs = [tracks.get((actor, j, shot, identity), {}) for j in (0, 2)]
        strong = {f for f in vectors if all(f in leg and leg[f][2] for leg in legs)}
        for f in strong:
            if f - 1 not in strong:
                continue
            for n in range(f + 1, f + 4):
                if (n not in vectors or math.dist(vectors[n], vectors[n - 1]) > .06 * min(size)
                        or vectors[n] @ vectors[f] <= 0 or any(n not in leg or
                        math.dist(leg[n][1], leg[n - 1][1]) > .12 * min(size) for leg in legs)):
                    break
                for leg in legs:
                    middle, tip, _ = leg[n]
                    leg[n] = middle, tip, True


def _targets(rows, pairs, size, locked, occupied, projected=None, held=(), radii=None):
    """Separate continuous observations at cuts, identity changes and lost tips."""
    tracks = defaultdict(dict)
    inverted = defaultdict(dict)
    for row in rows:
        f = row['frame']
        people = {p['id']: p for p in row['people']}
        for actor, identity in pairs[f].items():
            person = people[identity]
            vector = _inverted_pair(person, size)
            if vector is not None:
                inverted[actor, row.get('shot'), identity][f] = vector
            for j, names in CHAINS.items():
                if (actor, j) in locked or (actor, j) in occupied.get(f, ()):
                    continue
                if projected and _reversed(person, projected[f][actor], size, j):
                    continue
                root, middle, tip = names
                end = _observed(person, tip, size, .50 if j >= 4 and actor in held else .55)
                if end is None:
                    continue
                if j < 4 and not _raised(person, names, size, end):
                    continue
                mid = _observed(person, middle, size, .55)
                confidence = person['joints'][tip]['confidence']
                supported = confidence >= .60
                # Near a declared sustained grip the free hand can be partly
                # hidden. Require the elbow, the other wrist and a continuous
                # reach beside that item. This never grants another grip.
                anchor = _observed(person, root, size, .45)
                if j >= 4 and actor in held and (not anchor or not supported):
                    other = _observed(person, CHAINS[10 - j][2], size, .50 if anchor else .60)
                    item = held[actor].get(f)
                    radius = radii.get((actor, f), 0.) if radii else 0.
                    if (other and item is not None and math.dist(end, other) < .25 * min(size)
                            and max(math.dist(p, item) for p in (other, end)) < .20 * min(size) + radius):
                        if anchor and mid:
                            supported = True
                        # Hands may enter before the shoulder. Only two strong
                        # wrists beside the declared prop can confirm this crop.
                        if not anchor and supported and projected:
                            p = projected[f][actor].get(root)
                            if p and any(u < 0 or u >= bound for u, bound in zip(p, size)):
                                anchor = p
                if not anchor or (not supported and confidence < .55):
                    continue
                tracks[actor, j, row.get('shot'), identity][f] = mid, end, supported
    _extend_ankles(tracks, inverted, size)
    for values in tracks.values():
        # Never turn an isolated wrist briefly visible through another person
        # into a one-frame pose. Also discard jumps that immediately reverse.
        accepted = {}
        for f, (middle, tip, supported) in values.items():
            neighbors = [values[n] for n in (f - 1, f + 1) if n in values]
            if not neighbors:
                continue
            if len(neighbors) == 2:
                a, b = [v[1] for v in neighbors]
                if min(math.dist(tip, p) for p in (a, b)) > max(.13 * min(size), 2 * math.dist(a, b)):
                    continue
            # A single marginal direct detection can bridge two reliable ones.
            # A run of weak detections or a predicted point cannot start a move.
            if not supported and (len(neighbors) < 2 or any(not v[2] or
                    math.dist(tip, v[1]) > .08 * min(size) for v in neighbors)):
                continue
            accepted[f] = middle, tip
        values.clear()
        values.update((f, v) for f, v in accepted.items() if f - 1 in accepted or f + 1 in accepted)
    return tracks


def _bridge_gap(observed, draft, times, names, size, anchors, *, extended=False):
    """Carry the observed offsets along the draft arc, including a hidden apex."""
    _, left, right, _ = anchors
    residual = np.stack([observed[f] - draft[f] for f in anchors])
    if (np.linalg.norm(residual, axis=2).max() > .15 * min(size) or
            np.linalg.norm(np.diff(residual, axis=0), axis=2).max() > .09 * min(size)):
        return {}
    # Opposing tip corrections do not locate the reversal inside a long gap.
    if extended and residual[1, 1] @ residual[2, 1] < 0:
        return {}
    gap = {}
    for f in range(left + 1, right):
        t = (times[f] - times[left]) / (times[right] - times[left])
        estimate = draft[f] + (1 - t) * residual[1] + t * residual[2]
        points = observed[f]
        if (not ((estimate >= 0) & (estimate < size)).all() or
                any(p and math.dist(p, q) > .06 * min(size) for p, q in zip(points, estimate))):
            return {}
        goal = tuple(p or tuple(q) for p, q in zip(points, estimate))
        gap[f] = goal, [k for k, p in zip(names, points) if p is None]
    return gap


def _overlap(torso, other, limit):
    # Compare unordered shoulders and hips. A crossing actor may be facing
    # the opposite direction or have swapped anatomical labels.
    for start in (0, 2):
        points = [other.get(k) for k in CORE[start + 1:start + 3] if other.get(k) is not None]
        roots = torso[start:start + 2]
        if any(math.dist(p, q) < limit for p in points for q in roots):
            return True
        if len(points) == 2 and math.dist(np.mean(points, axis=0), roots.mean(0)) < limit:
            return True
    return False


def _continuous_cast(window, pairs, projected, size, actor, identity, successor, left, right, *, translated=False):
    """Require independent torso matches on both sides. Never create a source ID."""
    previous = offset = None
    for row in window:
        f = row['frame']
        cast = projected.get(f, {})
        image = cast.get(actor, {})
        if not all(k in image and all(0 <= x < bound for x, bound in zip(image[k], size)) for k in CORE[1:]):
            return False
        torso = np.array([image[k] for k in CORE[1:]])
        length = np.linalg.norm(torso[:2].mean(0) - torso[2:].mean(0))
        if length < 12 or (previous is not None and np.linalg.norm(torso - previous, axis=1).max() > .6 * length):
            return False
        previous = torso
        track = pairs[f].get(actor)
        if row.get('repeat_previous') and f > window[0]['frame'] and track != pairs[f - 1].get(actor):
            return False
        if track is None:
            if not left < f < right:
                return False
            # A nearby unmatched detection or a crossing cast member could be
            # a tracker conflict. Only a genuine disappearance is bridgeable.
            for person in row['people']:
                box = person.get('box')
                if box and any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in torso):
                    return False
                points = {k: _observed(person, k, size, .45) for k in CORE[1:]}
                if person['id'] in (identity, successor) or _overlap(torso, points, .5 * length):
                    return False
            if any(a != actor and _overlap(torso, other, .4 * length) for a, other in cast.items()):
                return False
            continue
        if track != (identity if f < right else successor):
            return False
        if _candidates(row, cast, *size).get((actor, track), math.inf) > SEED_COST:
            return False
        person = next(p for p in row['people'] if p['id'] == track)
        points = [_observed(person, k, size, .50) for k in CORE[1:]]
        if not all(points):
            return False
        delta = np.subtract(points, torso)
        # Only the original, pre-support projection measures source drift
        # when a verified whole-body translation accounts for the difference.
        if (np.linalg.norm(delta, axis=1).max() > .55 * length or
                not translated and offset is not None and np.linalg.norm(delta - offset, axis=1).max() > .35 * length):
            return False
        offset = delta
    return True


def _before_support(window, before, projected, actor, names, size):
    """Recover the original free-arm arc only under a common body translation."""
    reference = {}
    for row in window:
        f = row['frame']
        base = before.get(f, {}).get(actor, {})
        current = projected.get(f, {}).get(actor, {})
        if not all(k in base and k in current for k in (*CORE[1:], *names)):
            return {}
        shift = np.array([np.subtract(current[k], base[k]) for k in (*CORE[1:], *names)])
        # A change in bend, scale or heading invalidates the original arc.
        if (np.linalg.norm(shift, axis=1).max() > .09 * min(size) or
                np.linalg.norm(shift - shift[:4].mean(0), axis=1).max() > .01 * min(size)):
            return {}
        reference[f] = np.array([base[k] for k in names])
    return reference


def _occluded(rows, pairs, projected, size, key, values, occupied, bottom, planted, fps, tracks=None, initial=None):
    """Bridge a free chain between two pairs of complete observations in one shot."""
    actor, j, shot, identity = key
    root, middle, tip = CHAINS[j]
    names = middle, tip
    opposite = CHAINS[j ^ 2][0]
    start = rows[0]['frame']
    # Count each repeated picture once. The physical gap still includes
    # every frame, including repeats, when checking time and collisions.
    heads, ends, times = {}, {}, {}
    for row in rows:
        f = row['frame']
        head = heads.get(f - 1, f) if row.get('repeat_previous') else f
        heads[f] = head
        ends[head] = f
        times[f] = row.get('time_s', f / fps) if f == head else times[head]
    # Only the preceding track owns a gap. Keep direct observations and the
    # global pairing table separate, even after a confirmed tracker restart.
    direct = values.copy()
    for other, points in (tracks or {}).items():
        if other[:3] == key[:3] and other != key:
            direct.update(points)
    anchors = {f for f, (mid, _) in direct.items() if mid}
    inferred = {}
    for left, right in pairwise(sorted(anchors)):
        missing = right - left - 1
        if not (left in values and 1 <= missing <= .5 * fps and heads[left + 1] == left + 1 and heads[right] == right):
            continue
        prior, following = heads[left] - 1, ends[right] + 1
        if prior not in anchors or following not in anchors:
            continue
        window = rows[prior - start:following + 1 - start]
        duration = times[right] - times[left + 1]
        if (not 0 < duration <= .5 + 1e-6 or len(window) != following - prior + 1
                or any(row['frame'] != f or row.get('shot') != shot or row.get('excluded')
                       for f, row in enumerate(window, prior))
                or any(not times[f] > times[f - 1] for f in range(heads[left], following + 1) if heads[f] == f)):
            continue
        successor = pairs[right].get(actor)
        extended = (missing > .15 * fps or duration > .15 + 1e-6 or successor != identity
                    or any(actor not in pairs[f] for f in range(left + 1, right)))
        if successor != identity and any(
                (p['id'] == identity and row['frame'] >= right) or (p['id'] == successor and row['frame'] < right)
                for row in rows if row.get('shot') == shot for p in row['people']):
            continue
        base = {}
        if extended:
            bounds = size, actor, identity, successor, left, right
            if initial:
                before, matches = initial
                if any(matches[r['frame']].get(actor) != pairs[r['frame']].get(actor) for r in window):
                    continue
                if j >= 4:
                    base = _before_support(window, before, projected, actor, names, size)
                    if base and not _continuous_cast(window, pairs, before, *bounds):
                        continue
            if not _continuous_cast(window, pairs, projected, *bounds, translated=bool(base)):
                continue
        observed, draft = {}, {}
        for row in window:
            f = row['frame']
            track = pairs[f].get(actor)
            if ((not extended and track != identity)
                    or (actor, j) in occupied.get(f, ()) or bottom[f - start] < .02
                    or j < 4 and (f in planted or f - 1 in planted)):
                break
            person = next((p for p in row['people'] if p['id'] == track), None)
            if j < 4 and person and person.get('foot_state', {}).get(tip) in ('support_candidate', 'slide_candidate'):
                break
            image = projected.get(f, {}).get(actor, {})
            if not {root, opposite, middle, tip} <= image.keys():
                break
            origin = _observed(person, root, size, .55) if person else image[root]
            other = _observed(person, opposite, size, .55) if person else image[opposite]
            if (not origin or not other
                    or np.subtract(origin, other) @ np.subtract(image[root], image[opposite]) < (.03 * min(size))**2):
                break
            draft[f] = np.array([image[middle], image[tip]])
            if left < f < right:
                # A rejected direct point (weak, stationary foot or outlier) is not an occlusion.
                points = (_observed(person, middle, size, .55) if person else None, direct.get(f, (None, None))[1])
                if person and any(p is None and person['joints'].get(k, {}).get('source') == 'pose'
                                  for k, p in zip((middle, tip), points)):
                    break
                observed[f] = points
                if heads[f] != f and (np.linalg.norm(draft[f] - draft[heads[f]]) > .01 * min(size)
                                      or points != observed[heads[f]]):
                    break
            elif person and f in anchors and _observed(person, middle, size) and _observed(person, tip, size):
                observed[f] = direct[f]
            else:
                break
        else:
            edges = prior, left, right, following
            gap = _bridge_gap(observed, base or draft, times, names, size, edges, extended=extended)
            # Bound both the measured and inferred corrections against the
            # supported pose that will actually be fitted and collision tested.
            if base and (any(np.linalg.norm(observed[f] - draft[f], axis=1).max() > .15 * min(size) for f in edges)
                         or any(np.linalg.norm(goal - draft[f], axis=1).max() > .15 * min(size)
                                for f, (goal, _) in gap.items())):
                continue
            inferred.update(gap)
    return inferred


def _empty_rows(rows, fps):
    """Bound detector dropouts identically before and after support correction."""
    empty = []
    visible = (i for i, row in enumerate(rows) if row['people'] and not row.get('excluded'))
    for left, right in pairwise(visible):
        if not 1 <= right - left - 1 <= .5 * fps:
            continue
        first, after = rows[left + 1], rows[right]
        elapsed = after.get('time_s', after['frame'] / fps) - first.get('time_s', first['frame'] / fps)
        if 0 < elapsed <= .5 + 1e-6 and all(not r.get('excluded') and r.get('shot') == rows[left].get('shot')
                                          for r in rows[left + 1:right + 1]):
            empty.extend(rows[left + 1:right])
    return empty


def _support_pose(row, identity, before, after, size):
    """Retain an upside-down match displaced by the floor pass, legs only."""
    person = next(p for p in row['people'] if p['id'] == identity)
    for j in (0, 2):
        hip, _, ankle = CHAINS[j]
        shoulder = hip.replace('hip', 'shoulder')
        foot = _observed(person, ankle, size, .55)
        upper = _observed(person, shoulder, size, .45)
        lower = _observed(person, hip, size, .45)
        if not (foot and upper and lower and foot[1] < lower[1] < upper[1] - .06 * size[1]):
            continue
        if all(hip in p and shoulder in p and p[hip][1] < p[shoulder][1] - .06 * size[1]
               for p in (before, after)) and 0 < before[hip][1] - after[hip][1] < .30 * size[1]:
            return True
    return False


def held_contacts(shot, definitions, objects):
    """Make unambiguous single-hand small-prop declarations measurable too."""
    if __package__:
        from .contact_checks import held_sides
    else:
        from contact_checks import held_sides

    hands = []
    for a, settings in (shot.get('support') or {}).items():
        if a not in objects or definitions[a]['kind'] != 'actor':
            continue
        for name, side in held_sides(settings.get('held', {})).items():
            hands.append((a, name, side))
    owners = Counter(name for _, name, _ in hands)
    occupied = Counter((a, s) for a, _, side in hands for s in ('LR' if side == 'both' else side))
    for a, name, side in hands:
        if (side == 'both' or not shot['support'][a].get('grip_ik', True)
                or name not in objects or owners[name] != 1 or occupied[a, side] != 1
                or objects[name].parent or objects[name].children):
            continue
        spec = definitions[name]
        size = spec.get('size')
        if (spec['kind'] in ('box', 'sphere', 'cylinder', 'cone') and not spec.get('parts')
                and isinstance(size, (list, tuple)) and len(size) == 3 and all(0 < d <= .4 for d in size)):
            yield dict(actor=a, object=name, side=side, start=shot['start'], end=shot['end'], persistent=True)


def _protect_grips(poses, moves, props, objects, joints):
    from contact_support import _tip
    from mathutils import Vector

    for name, hands in props.items():
        prop = objects[name]
        world = prop.matrix_world
        for a, j in hands:
            if not moves[a].any():
                continue
            shoulder, elbow, tip = _chain(poses[a], j, _tip(joints[a][TAGS[j + 1]]))
            reach = np.linalg.norm(shoulder - elbow) + np.linalg.norm(tip - elbow)

            def gap(point):
                hit, contact, _, _ = prop.closest_point_on_mesh(world.inverted() @ Vector(point))
                return (world @ contact - Vector(point)).length if hit else math.inf

            if gap(tip) <= .03:
                moves[a][:] = 0
                continue
            # Keep any already reachable prop in range. Moving away to improve
            # head framing cannot justify breaking a declared hand contact.
            limit = max(reach, gap(shoulder))
            if gap(shoulder + moves[a]) > limit:
                low, high = 0., 1.
                for _ in range(7):
                    mid = (low + high) / 2
                    if gap(shoulder + mid * moves[a]) <= limit:
                        low = mid
                    else:
                        high = mid
                moves[a] *= low


def _limit_shifts(shifts, offsets, start, end, height):
    """Reapply the image motion limit after a grip or collision veto."""
    for a, moves in shifts.items():
        for direction, edge in ((1, start), (-1, end)):
            for f in sorted(moves, reverse=direction < 0):
                if f == edge:
                    continue
                adjacent = offsets.get(f - direction, {}).get(a, (0., 0.)) if f - direction in moves else (0., 0.)
                x, y = offsets[f][a]
                limit = max(abs(v) for v in adjacent) + .05 * height
                scale = min(1., limit / max(abs(x), abs(y), 1.))
                moves[f] *= scale
                offsets[f][a] = x * scale, y * scale


def _loss(points, middle, end):
    distal = np.linalg.norm(points[2] - end)
    return distal, distal**2 + (np.sum((points[1] - middle)**2) if middle else 0.)


def _grip_cost(matrix, j, ref, target, pose, choices):
    """Projected elbow and wrist error among feasible fixed-grip alternatives."""
    start, middle, end = _chain(pose, j, ref)
    first, second = _rotations(np.stack(choices)).swapaxes(0, 1)
    elbows = start + first @ (middle - start)
    wrists = elbows + (first @ second) @ (end - middle)
    image = matrix[:, :3] @ start + matrix[:, 3]
    scale = np.linalg.norm(matrix[0, :3] - image[0] / image[2] * matrix[2, :3]) / image[2]
    scale *= np.linalg.norm(middle - start) + np.linalg.norm(end - middle)
    cost = np.zeros(len(choices))
    for goal, points, weight in zip(target, (elbows, wrists), (18., 54.)):
        if goal:
            errors = np.linalg.norm(_pixels(matrix, points) - goal, axis=1)
            cost += weight * np.minimum(1., errors / max(1., scale)) ** 2
    return np.nan_to_num(cost, nan=100.)


@dataclass
class _GripObservation:
    matrix: np.ndarray
    joint: int
    reference: np.ndarray
    target: tuple

    def __call__(self, pose, choices):
        return _grip_cost(self.matrix, self.joint, self.reference, self.target, pose, choices)

    def surface(self, prop):
        from mathutils import Vector

        wrist = self.target[1]
        if not wrist:
            return
        world = prop.matrix_world
        projected = self.matrix @ np.array([*world.translation, 1.])
        if projected[2] <= 0:
            return
        point = np.linalg.solve(self.matrix[:, :3], np.array([*wrist, 1.]) * projected[2] - self.matrix[:, 3])
        # Do not use a wrist on the other side of the scene to choose a grip.
        if np.linalg.norm(point - world.translation) > .20:
            return
        hit, nearest, _, _ = prop.closest_point_on_mesh(world.inverted() @ Vector(point))
        if hit:
            return world @ nearest


def _refine(poses, matrix, actor, j, ref, goal, previous, clear, fade, *, beside_prop=False):
    base = poses[actor]
    points = _chain(base, j, ref)
    before, loss = _loss(_pixels(matrix, points), *goal)
    if not np.isfinite(loss) or loss < 4:
        return
    alternatives = [] if beside_prop else None
    delta = fit_limb(*points, *goal, matrix, previous=previous, alternatives=alternatives)
    if not delta.any():
        return
    angles = np.zeros((8, 3))
    # A free arm reaching across the chest may be blocked along the entire
    # shortest route. Check other bends already computed in the same IK pass.
    for candidate in (delta, *(alternatives or ()), .75 * delta, .5 * delta, .25 * delta):
        angles[j:j + 2] = fade * candidate
        trial = moved(base, angles)[0]
        after, error = _loss(_pixels(matrix, _chain(trial, j, ref)), *goal)
        if error < loss and after <= before + 1:
            poses[actor] = trial
            if clear():
                return angles[j:j + 2].copy()
            poses[actor] = base


class SourceMotion:
    def __init__(self, rows, size, source, definitions):
        self.rows, self.size = rows, size
        refs = _references(source)
        self.refs = {name: {j: vector * spec.get('height', 1.72) for j, vector in refs.items()}
                     for name, spec in definitions.items() if spec['kind'] == 'actor'}
        self.count = 0
        self.frames = set()
        self.initial_cast = None
        self.changes = defaultdict(lambda: defaultdict(list))
        self.inferred = defaultdict(lambda: defaultdict(list))

    def summary(self):
        corrected = {f for entries in self.changes.values() for frames in entries.values() for f in frames}
        report = dict(schema_version=1, paired_person_frames=self.count, paired_frames=len(self.frames),
                      corrected_numbers=sorted(corrected), actors=self.changes)
        if self.inferred:
            report['inferred'] = self.inferred
        return report

    def _sample(self, scene, rows, joints, camera, *, include_empty=False):
        from contact_solver import _pose

        poses, matrices, projected = {}, {}, {}
        for row in rows:
            f = row['frame']
            if row.get('excluded') or (not include_empty and not row['people']):
                continue
            scene.frame_set(f)
            matrices[f] = _camera(scene, camera, self.size)
            poses[f] = {a: _pose(parts) for a, parts in joints.items()}
            projected[f] = {a: _projection(matrices[f], pose, self.refs[a], self.centers[a])
                            for a, pose in poses[f].items()}
        return poses, matrices, projected

    def frame_cast(self, scene, shot, objects, joints, camera):
        from contact_cast import _contacts, _separate
        from contact_solver import _geometry
        from contact_support import _links
        from mathutils import Vector
        from motion_facing import fit_facing
        from motion_framing import framing_offsets
        from motion_observations import reach_targets
        from support_handoff import _world, _write_prop, _schedule

        start, end = shot['start'], shot['end']
        self.shot_rows = self.rows[start - 1:end]
        self.initial_cast = None
        self.reaches = reach_targets(self.shot_rows, self.size) if len(joints) > 1 else {}
        self.reach_pairs = {}
        self.inverted = {}
        self.framed = defaultdict(dict)
        self.geometry = {a: _geometry(parts) for a, parts in joints.items()}
        self.centers = {a: np.mean(parts['head'].bound_box, axis=0) for a, parts in joints.items()}
        self.links = {a: _links(dict(parts, root=objects[a]), objects, shot.get('support'))
                      for a, parts in joints.items()}
        if shot.get("handoffs"):
            from support_rise import fit_exit
            fit_exit(self, scene, shot, objects, joints, camera)
        uv = any('uv' in entry for a in joints for entry in shot['tracks'][a])
        free = not shot.get('reaches') and not shot.get('handoffs')
        empty = _empty_rows(self.shot_rows, scene.render.fps / scene.render.fps_base) if free else []
        if not uv and not self.reaches and not empty:
            return
        poses, matrices, projected = self._sample(scene, self.shot_rows, joints, camera)
        initial = pair_tracks(self.shot_rows, projected, *self.size)
        if free:
            reference = projected
            if empty:
                _, _, extra = self._sample(scene, empty, joints, camera, include_empty=True)
                reference = projected | extra
            self.initial_cast = reference, initial
            if not uv and not self.reaches:
                scene.frame_set(start)
                return
        if self.reaches:
            fit_facing(self, scene, shot, objects, joints, poses, matrices, projected, initial)
            # A subsequent floor correction can move a whole person up. Keep
            # these SAME-frame identities only for the corroborated reach.
            for f in self.reaches:
                self.reach_pairs[f] = {a: (key, poses[f][a][8, :3, 3].copy()) for a, key in initial[f].items()}
            if not uv:
                scene.frame_set(start)
                return
        for f, group in initial.items():
            for a, track in group.items():
                points = projected[f][a]
                if any(points.get(side + '_hip', (0, math.inf))[1] <
                       points.get(side + '_shoulder', (0, -math.inf))[1] for side in ('left', 'right')):
                    self.inverted[f, a] = track, points
        offsets = framing_offsets(shot, self.shot_rows, projected, *self.size)
        schedule = _schedule(shot)
        shifts = defaultdict(dict)
        realized = defaultdict(dict)
        for f, actors in offsets.items():
            matrix = matrices[f]
            moves = {a: np.zeros(3) for a in joints}
            for a, xy in actors.items():
                links = self.links[a]
                if (links.held or links.shoes or links.solids or objects[a].parent
                        or any(objects[a].lock_location)):
                    continue
                # Translate in the camera's image plane at head depth, including
                # roll/pitch. Never zoom, change animation scale or move scenery.
                head = poses[f][a][9]
                depth = matrix[2, :3] @ (head[:3, :3] @ self.centers[a] + head[:3, 3]) + matrix[2, 3]
                if depth > 0:
                    moves[a] = np.linalg.solve(matrix[:, :3], [xy[0] * depth, xy[1] * depth, 0.])
            if f in schedule:
                scene.frame_set(f)
                _protect_grips(poses[f], moves, schedule[f], objects, joints)
            world = {a: _world(self.geometry[a][0], pose, range(len(TAGS))) for a, pose in poses[f].items()}
            # When the authored cast already overlaps, a torso-sized error can
            # hide a remaining centimetre of contact. Resolve the latter using
            # the same small horizontal clearance as the ordinary cast pass.
            moving = {a for a in moves if moves[a].any()}
            before = []
            if moving and next(_contacts(world, moves), None):
                before = [depth for a, b, _, _, depth, _ in _contacts(world) if a in moving or b in moving]
            if before:
                translated = {a: ([p + moves[a] for p in points], lo + moves[a], hi + moves[a])
                              for a, (points, lo, hi) in world.items()}
                eye = np.linalg.solve(matrix[:, :3], -matrix[:, 3])[:2]
                correction = _separate([(translated, eye, 1.)], moving)
                if correction:
                    for a in moving:
                        moves[a] += correction[a]
                    if f in schedule:
                        _protect_grips(poses[f], moves, schedule[f], objects, joints)
            for weight in (1., .75, .5, .25):
                residual = max((d for a, b, _, _, d, _ in _contacts(world, moves, weight)
                                if a in moving or b in moving), default=0.)
                # Never add a severe contact. If already interpenetrating,
                # keep a sub-centimetre remainder over a larger known overlap.
                if not residual or residual < min(.01, max(before, default=0.)):
                    for a, delta in moves.items():
                        if delta.any():
                            shifts[a][f] = Vector(delta * weight)
                            head = poses[f][a][9]
                            point = head[:3, :3] @ self.centers[a] + head[:3, 3]
                            realized[f][a] = _pixels(matrix, point + delta * weight) - _pixels(matrix, point)
                    break
        if shifts:
            _limit_shifts(shifts, realized, start, end, self.size[1])
            locations = defaultdict(dict)
            for f in range(start, end + 1):
                scene.frame_set(f)
                for a in shifts:
                    locations[a][f] = objects[a].location.copy()
            for a, moves in shifts.items():
                _write_prop(objects[a], locations[a], moves)
                self.changes[objects[a].name]['framing'] = sorted(moves)
            if schedule and len(shifts) > 1:
                _, _, adjusted = self._sample(scene, [r for r in self.shot_rows if r['frame'] in realized], joints, camera)
                pairs = pair_tracks(self.shot_rows, adjusted, *self.size)
                for f, names in realized.items():
                    row = self.shot_rows[f - start]
                    for a in names:
                        track = pairs[f].get(a)
                        if track is None:
                            continue
                        person = next(p for p in row['people'] if p['id'] == track)
                        target = _observed(person, 'nose', self.size, .65)
                        if target:
                            z = locations[a][f].z + shifts[a][f].z
                            self.framed[a][f] = (row.get('shot'), track), target, z
        scene.frame_set(start)

    def matched_actors(self, scene, joints, camera):
        _, _, projected = self._sample(scene, self.shot_rows, joints, camera)
        return {a for group in pair_tracks(self.shot_rows, projected, *self.size).values() for a in group}

    def grip_ranks(self, scene, shot, joints, camera):
        from support_handoff import _schedule

        schedule = _schedule(shot)
        rows = self.shot_rows
        _, matrices, projected = self._sample(scene, rows, joints, camera)
        pairs = pair_tracks(rows, projected, *self.size)
        tracks = _targets(rows, pairs, self.size, (), {}, projected)
        ranks = defaultdict(dict)
        for row in rows:
            f = row['frame']
            if f not in schedule:
                continue
            people = {p['id']: p for p in row['people']}
            for hands in schedule[f].values():
                for a, j in hands:
                    if a not in pairs[f] or j not in self.refs[a]:
                        continue
                    person = people[pairs[f][a]]
                    if _reversed(person, projected[f][a], self.size, j):
                        continue
                    confirmed = tracks.get((a, j, row.get('shot'), person['id']), {})
                    target = confirmed.get(f) or (_observed(person, CHAINS[j][1], self.size), None)
                    if any(target):
                        ranks[f][a, j] = _GripObservation(matrices[f], j, self.refs[a][j], target)
        return ranks

    def fit_free(self, scene, shot, objects, joints, camera, planted):
        from compile_shots import object_keys
        from contact_solver import _bake
        from contact_support import _sample
        from support_cartwheel import transitions
        from support_handoff import _clear, _editable, _schedule
        from support_inversion import fit_inversion, reserve_plants
        from support_plant import fit_plant
        from support_reach import fit_reaches, reserve, touch_guides
        from support_recovery import fit_recovery
        from support_fold import fit_fold
        from support_knee import fit_knee
        from support_roll import fit_roll
        from support_hold import empty_holds

        start, end = shot['start'], shot['end']
        poses, matrices, projected = self._sample(scene, self.shot_rows, joints, camera)
        pairs = pair_tracks(self.shot_rows, projected, *self.size)
        folded = fit_knee(self, scene, shot, objects, joints, poses, matrices, pairs, projected, planted)
        rolling = fit_roll(self, scene, shot, objects, joints, poses, matrices, pairs, projected, planted)
        if rolling:
            for a in joints:
                actor = objects[a].name
                if actor in rolling:
                    for f in self.changes[actor]['roll']:
                        projected[f][a] = _projection(matrices[f], poses[f][a], self.refs[a], self.centers[a])
            pairs = pair_tracks(self.shot_rows, projected, *self.size)
        inverted = fit_inversion(self, scene, shot, objects, joints, poses, matrices, pairs, projected, planted)
        turned = set()
        if shot.get('reaches'):
            from support_head_turn import fit_turn
            turned = fit_turn(self, scene, shot, objects, joints, poses, matrices, projected, pairs)
        legs_only = set()
        for (f, a), (identity, before) in self.inverted.items():
            if a in pairs[f] or identity in pairs[f].values():
                continue
            row = self.shot_rows[f - start]
            if _support_pose(row, identity, before, projected[f][a], self.size):
                pairs[f][a] = identity
                legs_only.add((f, a))
        self.count += sum(map(len, pairs.values()))
        self.frames.update(f for f, group in pairs.items() if group)
        locked = set()
        for a, parts in joints.items():
            links = self.links[a]
            for j in CHAINS:
                side = TAGS[j][-1]
                if (j not in self.refs[a] or parts[TAGS[j + 1]].children or
                        (j >= 4 and set(parts[TAGS[j]].children) != {parts[TAGS[j + 1]]}) or
                        any(any(ob.lock_rotation) or not _editable(ob) for ob in
                            (parts[TAGS[j]], parts[TAGS[j + 1]])) or
                        (j < 4 and side in links.shoes) or
                        (j >= 4 and any(s in (side, 'both', 'root') for s in links.held.values()))):
                    locked.add((a, j))
        occupied = {f: {item for hands in props.values() for item in hands}
                    for f, props in _schedule(shot).items()}
        for a in joints:
            if objects[a].name in rolling:
                for f in self.changes[objects[a].name]['roll']:
                    occupied.setdefault(f, set()).update(((a, 4), (a, 6)))
            if objects[a].name in inverted:
                for j in (4, 6):
                    for f in self.changes[objects[a].name].get('inversion_' + TAGS[j][-1], ()):
                        occupied.setdefault(f, set()).add((a, j))
        for f, a in legs_only:
            occupied.setdefault(f, set()).update(((a, 4), (a, 6)))
        reserve_plants(self, poses, occupied)
        self.touch_guides = touch_guides(self, shot, poses, matrices, pairs, locked, occupied)
        reserve(shot, occupied)
        held, radii = defaultdict(dict), {}
        for row in shot.get('handoffs', []):
            if not row.get('persistent'):
                continue
            for f, matrix in matrices.items():
                scene.frame_set(f)
                prop = objects[row['object']]
                world = np.asarray(prop.matrix_world)
                center = _pixels(matrix, world[:3, 3])
                bounds = _pixels(matrix, np.asarray(prop.bound_box) @ world[:3, :3].T + world[:3, 3])
                # A close-up prop spans many pixels. Measure from its extent
                # with a small cap to avoid accepting a distant free hand.
                held[row['actor']][f] = center
                radii[row['actor'], f] = min(.05 * min(self.size), np.linalg.norm(bounds - center, axis=1).max())
        tracks = _targets(self.shot_rows, pairs, self.size, locked, occupied, projected, held, radii)
        changes, support = defaultdict(dict), {}
        holds = {}
        fps = scene.render.fps / scene.render.fps_base
        free = not shot.get('reaches') and not shot.get('handoffs')
        # Sample only bounded detector dropouts, after pairing. The extra
        # scene poses are local to this pass and never count as detections.
        empty = [r for r in _empty_rows(self.shot_rows, fps) if r['frame'] not in poses] if free and tracks else []
        if empty:
            extra = self._sample(scene, empty, joints, camera, include_empty=True)
            reserve_plants(self, extra[0], occupied)
            poses.update(extra[0])
            matrices.update(extra[1])
            projected.update(extra[2])
        if free and any(r.get('repeat_previous') for r in self.shot_rows):
            for a in joints:
                if not self.links[a].held and any(k.get('pose') == {} for k in shot['tracks'][a]):
                    repeats = empty_holds(self.shot_rows, list(object_keys(shot['tracks'][a], start, end)))
                    for j in CHAINS:
                        holds[a, j] = _fit_groups(repeats, poses, matrices, a, j)
        for key, values in tracks.items():
            if not values:
                continue
            a, j, _, track_id = key
            if a not in support:
                parts, links = dict(joints[a], root=objects[a]), self.links[a]
                support[a] = _sample(scene, parts, links, start, end, False), links.solids
            track = support[a][0]
            actor = objects[a].name
            groups = holds.get((a, j), {})
            inferred = {}
            if free and not self.links[a].held:
                inferred = _occluded(self.shot_rows, pairs, projected, self.size, key, values, occupied,
                                     track.bottom[TAGS[j + 1]], planted[actor], fps, tracks, self.initial_cast)
                if inferred:
                    repeated = {}
                    for f in inferred:
                        if self.shot_rows[f - start].get('repeat_previous'):
                            repeated[f] = repeated.get(f - 1, f - 1)
                    shared = _fit_groups(repeated, poses, matrices, a, j, inferred=True)
                    # Never solve a rejected copy independently of its head.
                    rejected = {head for f, head in repeated.items() if f not in shared}
                    for f in list(inferred):
                        if repeated.get(f, f) in rejected:
                            del inferred[f]
                            shared.pop(f, None)
                    groups = groups | shared
                    combined = values | {f: goal for f, (goal, _) in inferred.items()}
                    values = dict(sorted(combined.items()))
            for f, target in values.items():
                i = f - start
                group = groups.get(f, (f,))
                if not group or any(n not in poses or (a, j) in occupied.get(n, ())
                                    or (n not in inferred and pairs[n].get(a) != track_id) for n in group[1:]):
                    continue
                if j < 4 and any(track.bottom[TAGS[j + 1]][n - start] < .02 or
                                 n in planted[actor] or n - 1 in planted[actor] for n in group):
                    continue
                prior = changes[a].get(f - 1) if f - 1 in values else None
                previous = prior[j:j + 2] if prior is not None and prior[j:j + 2].any() else None
                # Tracker cuts suppress the temporal prior, but two observed
                # runs that meet at a cut do not need an artificial rest pose.
                lost = [(n, pairs.get(n, {}).get(a)) for n in (f - 1, f + 1)
                        if start <= n <= end and n not in values]
                fade = 1.
                for n, identity in lost:
                    if (a, j) in occupied.get(n, ()):
                        continue
                    # A successfully fitted bridge under the previous ID ends
                    # the loss, but its rotation is not a prior for this ID.
                    if n == f - 1 and n in changes[a] and changes[a][n][j:j + 2].any():
                        continue
                    other = self.shot_rows[n - start]
                    if identity is not None and n in tracks.get((a, j, other.get('shot'), identity), {}):
                        continue
                    fade = .6
                base = poses[f][a]
                delta = _refine(poses[f], matrices[f], a, j, self.refs[a][j], target, previous,
                                lambda: _clear((a, j), poses[f], self.geometry, support, i), fade,
                                beside_prop=j >= 4 and f in held.get(a, {}))
                if delta is None:
                    continue
                if len(group) > 1:
                    # Test the same rotation against each frame's own cast and floor before baking any of it.
                    angles = np.zeros((8, 3))
                    angles[j:j + 2] = delta
                    trials = {n: moved(poses[n][a], angles)[0] for n in group[1:]}
                    if not all(_clear((a, j), {**poses[n], a: trial}, self.geometry, support, n - start)
                               for n, trial in trials.items()):
                        poses[f][a] = base
                        continue
                    for n, trial in trials.items():
                        poses[n][a] = trial
                for n in group:
                    changes[a].setdefault(n, np.zeros((8, 3)))[j:j + 2] = delta
                    if n in inferred:
                        for name in inferred[n][1]:
                            self.inferred[actor][name].append(n)
                self.changes[actor][CHAINS[j][2]].extend(group)
        for a, keys in changes.items():
            if keys:
                _bake(scene, joints[a], keys, start, end)
        for row in empty:
            for samples in (poses, matrices, projected):
                del samples[row['frame']]
        reached = fit_reaches(self, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support)
        if shot.get('reaches'):
            from support_gesture import fit_gestures
            reached.update(fit_gestures(self, scene, shot, objects, joints, poses, matrices, pairs,
                                        locked, occupied, support))
            self.extension_context = matrices, pairs, locked, occupied, support
        plants = fit_plant(self, scene, shot, objects, joints, poses, matrices, pairs, projected, planted, occupied)
        plants.update(fit_recovery(self, scene, shot, objects, joints, poses, matrices, pairs,
                                   projected, planted, occupied))
        folded.update(fit_fold(self, scene, shot, objects, joints, poses, matrices, pairs, projected, planted, occupied))
        self.cartwheels = transitions(self, shot, objects, poses, matrices, pairs, projected, planted, fps)
        fitted = rolling | inverted | turned | reached | plants | folded
        return fitted | {objects[a].name for a, keys in changes.items() if keys}

    def finish_reach(self, scene, shot, objects, joints):
        from contact_solver import _pose
        from support_extension import fit_extension
        from support_lean import fit_lean
        from support_sweep import bridge_touches

        # The projected outline should follow the final cast. Aiming for it
        # earlier could use the space needed to separate a different pair.
        matrices, pairs, locked, occupied, support = self.extension_context
        poses = {}
        first = min(row['end'] for row in shot['reaches'])
        for f in matrices:
            if f >= first:
                scene.frame_set(f)
                poses[f] = {a: _pose(parts) for a, parts in joints.items()}
        changed = fit_extension(self, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support)
        changed.update(fit_lean(self, scene, shot, objects, joints, poses, matrices, pairs, locked, occupied, support))
        bridge_touches(self, scene, joints)
        return changed
