"""Resolve the two leg arcs of a verified hand-to-head transfer before baking."""
from collections import defaultdict

import numpy as np

if __package__:
    from .contact_math import TAGS, contacts, moved
    from .motion_body import continuous, solve_body
    from .motion_cast_holds import _same
    from .motion_depth import fit_depth
    from .motion_fit import CHAINS, _chain, _observed, _pixels, _projection, _same_view
    from .motion_limb_fit import fit_limb
    from .support_balance_evidence import _plants
    from .support_cartwheel import _bend, _low
    from .support_inversion import _anchor
else:
    from contact_math import TAGS, contacts, moved
    from motion_body import continuous, solve_body
    from motion_cast_holds import _same
    from motion_depth import fit_depth
    from motion_fit import CHAINS, _chain, _observed, _pixels, _projection, _same_view
    from motion_limb_fit import fit_limb
    from support_balance_evidence import _plants
    from support_cartwheel import _bend, _low
    from support_inversion import _anchor


def _view(matrix, transform, size):
    """Project in the same translated, rotated and zoomed camera as the final curves."""
    turn, shift, zoom, depth = transform
    axes = matrix[:, :3] @ turn.T
    result = np.column_stack((axes, matrix[:, 3] - axes @ shift))
    mid = np.asarray(size)[:, None] / 2
    result[:2] = (result[:2] - mid * result[2]) * (1 + zoom)
    result[2, 3] += depth * zoom
    result[:2] += mid * result[2]
    return result


def _outline(gray, image, size):
    """Look for a narrow raised shin, with contrast on both sides and a visible end."""
    hip, knee, ankle = image
    height = size[1]
    if (ankle[1] > knee[1] - .06 * height or knee[1] > hip[1] + .04 * height
            or abs(ankle[0] - knee[0]) > .16 * height or gray is None):
        return
    h, w = gray.shape
    if min(h, w) < 48:
        return
    step = np.array(size) / [w, h]
    knee, ankle = image[1:] / step - .5
    # Search a small family of inclined strips. Both sides must contrast
    # with the same interior over most of the run, not just at the shoe.
    gap = round(.06 * h)
    pixels = gray.astype(float)
    middle = (pixels + np.roll(pixels, 1, 1) + np.roll(pixels, -1, 1)) / 3
    left, right = np.roll(middle, gap, 1) - middle, np.roll(middle, -gap, 1) - middle
    contrast = np.where(left * right > 0, np.sign(left) * np.minimum(abs(left), abs(right)), 0.)
    x, y, dx = np.meshgrid(np.arange(round(ankle[0] - .15 * h), round(ankle[0] + .15 * h)),
                           np.arange(max(0, round(ankle[1] - .09 * h)), round(ankle[1] + .19 * h)),
                           np.arange(-6, 7, 2))
    length = round(.17 * h)
    valid = ((x > gap + 7) & (x < w - gap - 8) & (y + length < h)
             & (abs(x + dx - knee[0]) < .17 * h) & (abs(y + length - knee[1]) < .14 * h))
    if not valid.any():
        return
    x, y, dx = x[valid], y[valid], dx[valid]
    t = np.arange(-round(.045 * h), length)
    paths = contrast[np.maximum(0, y[:, None] + t), x[:, None] + np.rint(dx[:, None] * t / length).astype(int)]
    values = np.clip(paths, -70., 70.)
    score = abs(values.mean(axis=1))
    score -= 7 * (((x - ankle[0])**2 + (y - ankle[1])**2 + (x + dx - knee[0])**2
                   + (y + length - knee[1])**2) / (.16 * h)**2)
    i = score.argmax()
    consistent = paths[i] * np.sign(values[i].mean()) > 15
    # A continuing stripe (pillar, doorway) is not evidence of a shoe.
    ahead = np.arange(-round(.12 * h), t[0])
    above = contrast[np.maximum(0, y[i] + ahead), x[i] + np.rint(dx[i] * ahead / length).astype(int)]
    if (score[i] > 16 and consistent.mean() > .65 and consistent[:len(t) // 2].mean() >= .5
            and np.median(abs(above)) < .6 * abs(values[i].mean())):
        return (np.array([[x[i] + dx[i], y[i] + length], [x[i], y[i]]]) + .5) * step


def _observations(row, images, support, size):
    """Attribute local leg measurements to a unique supported body, never an ID alone."""
    h = size[1]
    pelvis = (images[0][0] + images[2][0]) / 2
    wrist = CHAINS[support.j][-1]
    candidates = []
    for person in row['people']:
        if (person.get('box_source') == 'interpolated' or not person.get('box')
                or not .6 <= person.get('detection_confidence', 0.) <= 1):
            continue
        x, y, u, v = person['box']
        if not (x < pelvis[0] < u and y < pelvis[1] < v and v > .85 * h):
            continue
        hand = _observed(person, wrist, size, .5)
        hips = [_observed(person, CHAINS[j][0], size, .45) for j in (0, 2)]
        if ((hand and np.linalg.norm(np.subtract(hand, support.opening[wrist])) < .12 * h)
                or (all(hips) and np.linalg.norm(np.mean(hips, axis=0) - pelvis) < .09 * h)):
            candidates.append(person)
    if len(candidates) != 1:
        return {}
    person, = candidates
    votes = {}
    for side in (0, 2):
        knee, ankle = (_observed(person, k, size, .42) for k in CHAINS[side][1:])
        if not ankle and not knee:
            continue
        # Assign a complete chain to just one leg. A detector can reverse
        # anatomical labels as the body rolls, even within one tracking ID.
        def error(j):
            return max(np.linalg.norm(p - q) for p, q in zip(images[j][1:], (knee, ankle)) if q)

        a, b = sorted((0, 2), key=error)
        if error(a) > .21 * h or error(b) - error(a) < .055 * h:
            continue
        if a in votes:
            return {}
        strong = (side == a and not person.get('ambiguous') and all(
            _observed(person, name, size) for name in CHAINS[side]))
        votes[a] = knee, ankle, strong
    return votes


def _knee(gray, ankle, estimate, size):
    """Follow a raised shin to a sustained tone change where it enters the thigh."""
    if gray is None or min(gray.shape) < 48 or ankle[1] > estimate[1] - .08 * size[1]:
        return estimate
    h, w = gray.shape
    step = np.array(size) / [w, h]
    x, y = np.rint(ankle / step - .5).astype(int)
    gap = round(.06 * h)
    t = np.arange(min(round(.30 * h), h - y))
    if y < 0 or len(t) < round(.11 * h) + 3:
        return estimate
    paths = x + np.rint(np.linspace(-.9, .9, 37)[:, None] * t).astype(int)
    paths = paths[((paths > gap) & (paths < w - gap - 1)).all(axis=1)]
    if not len(paths):
        return estimate
    pixels = gray.astype(float)
    smooth = (pixels + np.roll(pixels, 1, 1) + np.roll(pixels, -1, 1)) / 3
    center = smooth[y + t, paths]
    a, b = smooth[y + t, paths - gap] - center, smooth[y + t, paths + gap] - center
    contrast = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.)
    best, knee = 40., estimate
    for n in range(round(.11 * h), len(t) - 2):
        strip = np.clip(contrast[:, 1:n - 1], -70, 70)
        mean = strip.mean(1)
        sign = np.sign(mean)
        edge = sign * (center[:, n - 3:n] - center[:, n:n + 3]).mean(1)
        score = abs(mean) + .4 * edge - 1.5 * abs(n - .18 * h)
        score[(edge < 25) | ((sign[:, None] * strip > 14).mean(1) < .6)] = 0.
        i = score.argmax()
        if score[i] > best:
            point = (np.array([paths[i, n], y + n + 1]) + .5) * step
            if np.linalg.norm(point - estimate) < .13 * size[1]:
                best, knee = score[i], point
    return knee


def _goal(votes, image, other, gray, size):
    h = size[1]
    ankles = [v[1] for v in votes if v[1]]
    if ankles:
        knees = [v[0] for v in votes if v[0]]
        if (np.ptp(ankles, axis=0).max() > .055 * h
                or knees and np.ptp(knees, axis=0).max() > .055 * h):
            return
        ankle = np.median(ankles, axis=0)
        if not knees:
            if np.linalg.norm(ankle - image[2]) > .09 * h:
                return
            knee = _knee(gray, ankle, image[1] + .5 * (ankle - image[2]), size)
            if np.linalg.norm(knee - other[1]) <= np.linalg.norm(knee - image[1]):
                return
        else:
            knee = np.median(knees, axis=0)
        return np.array([knee, ankle]), not any(v[2] for v in votes)
    outline = _outline(gray, image, size)
    if outline is None:
        return
    outline[0] = _knee(gray, outline[1], outline[0], size)
    distance = np.linalg.norm(outline - image[1:], axis=1)
    if (distance.max() < .20 * h and np.linalg.norm(outline - other[1:], axis=1).mean()
            > distance.mean() + .06 * h and all(np.linalg.norm(outline[0] - v[0]) < .09 * h for v in votes)):
        return outline, True


def _plant(pose, j, matrix, target, ref, tip, shapes, scale, floor, height):
    """Fit the opening stance to the ankle ray with the actual distal cap on the floor."""
    xy = _anchor(matrix, target[1], floor + np.linalg.norm(tip - ref))
    if xy is None:
        return
    x, y, twist = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7), np.arange(-50, 51, 10))
    goals = xy + np.column_stack((x.ravel(), y.ravel())) * .04 * scale
    options, penalty = _bend(pose, j, tip, shapes, scale, floor, goals, twist.ravel())
    shin = options[:, j + 1]
    knees = shin[:, :3, 3]
    ankles = knees + shin[:, :3, :3] @ ref
    errors = (_pixels(matrix, np.stack((knees, ankles), axis=1)) - target) / height
    cost = np.sum(errors**2, axis=(1, 2)) + .0006 * penalty
    i = cost.argmin()
    before = _pixels(matrix, _chain(pose, j, ref))[1:]
    if cost[i] < np.sum(((before - target) / height)**2):
        return options[i]


def _air(pose, j, matrix, target, ref, shapes, scale, floor, height):
    chain = _chain(pose, j, ref)
    before = _pixels(matrix, chain)[1:]
    alternatives = []
    delta = fit_limb(*chain, *target, matrix, limit_deg=72., alternatives=alternatives)
    angles = np.zeros((8, 3))
    for correction in (delta, *alternatives, .5 * delta):
        angles[j:j + 2] = correction
        trial = moved(pose, angles)[0]
        actual = _pixels(matrix, _chain(trial, j, ref))[1:]
        if (np.linalg.norm(actual - target) + .004 * height < np.linalg.norm(before - target)
                and _low(trial, shapes, floor)[j:j + 2].min() > .025 * scale
                and not contacts(shapes, trial, .0002 * scale)):
            return trial


def _pictures(rows, keys, views, release):
    """Partition exact pose holds before pooling evidence from neighbouring views."""
    groups = {}
    for row in rows:
        f = row['frame']
        if (not groups or f == release or not _same_view(views[f], views[head])
                or not np.allclose(keys[f], keys[head], rtol=1e-6, atol=5e-6)
                or not _same(groups[head][0].get('luma'), row.get('luma'), .5)):
            head = f
            groups[head] = []
        groups[head].append(row)
    return groups


def fit_flight(keys, matrices, anchors, rows, size, refs, tips, geometry, floor, support):
    """Share one rigid solution per identical camera and pose, including across lost detections."""
    shapes, scale = geometry
    views = {f: _view(m, anchors.transforms[f], size) for f, m in matrices.items()}
    groups = _pictures(rows, keys, views, support.release)
    first = min(keys)
    observations, projections, shared = {}, {}, []
    for f, group in groups.items():
        images = projections[f] = {j: _pixels(views[f], _chain(keys[f], j, refs[j])) for j in (0, 2)}
        # A subpixel pan may share measurements, but never split a later
        # exact hold when compression noise accumulates across the pan.
        if (f == first or f == support.release or any(np.max(abs(images[j] - origin[j])) > 1 for j in images)
                or not _same(sample.get('luma'), group[0].get('luma'), .5)):
            sample, origin, pool = group[0], images, []
        if f < support.release:
            pool.extend(_observations(row, images, support, size) for row in group)
        shared.append(sample is not group[0])
        observations[f] = pool
    revised, changes = dict(keys), defaultdict(list)
    targets = {0: {}, 2: {}}
    for f, group in groups.items():
        pose, matrix, images = keys[f], views[f], projections[f]
        if not all(np.isfinite(image).all() for image in images.values()):
            continue
        for j in (0, 2):
            votes = [obs[j] for obs in observations[f] if j in obs]
            evidence = _goal(votes, images[j], images[2 - j], group[0].get('luma'), size)
            if not evidence:
                continue
            target, inferred = evidence
            gap = _low(pose, shapes, floor)[j:j + 2].min()
            if gap > .025 * scale:
                trial = _air(pose, j, matrix, target, refs[j], shapes, scale, floor, size[1])
            elif (f == first and not inferred and j == support.j - 4 and len(group) < len(keys)
                    and _low(keys[f + len(group)], shapes, floor)[j + 1] > .025 * scale):
                trial = _plant(pose, j, matrix, target, refs[j], tips[j], shapes, scale, floor, size[1])
            else:
                continue
            if trial is not None:
                pose = trial
                if inferred and gap > .025 * scale:
                    targets[j][f] = target
                for r in group:
                    revised[r['frame']] = pose
                    changes['flight_' + TAGS[j][-1]].append(r['frame'])
                    if inferred:
                        changes['inferred_leg_' + TAGS[j][-1]].append(r['frame'])
    for j in (0, 2):
        changed = fit_depth(keys, revised, groups, views, targets[j], shared, j, refs[j], size[1], geometry, floor)
        if changed:
            changes['depth_' + TAGS[j][-1]] = changed
    return revised, changes


def _body_targets(group, image, support, size):
    """Use the verified supporting hand to disambiguate the torso in an inversion."""
    wrist = CHAINS[support.j][-1]
    candidates = defaultdict(list)
    for row in group:
        matches = list(_plants(row, size, support.opening[wrist]))
        if not matches:
            continue
        if len(matches) != 1 or matches[0][1] != support.j:
            return {}
        person, _, point = matches[0]
        if (person['detection_confidence'] < .6 or person.get('ambiguous')
                or np.linalg.norm(np.subtract(image[wrist], point)) > .06 * size[1]):
            continue
        for j, names in CHAINS.items():
            for index, name in enumerate(names):
                xy = _observed(person, name, size, .42)
                if not xy or name not in image:
                    continue
                error = np.linalg.norm(np.subtract(image[name], xy))
                other = CHAINS[j ^ 2][index]
                far = _observed(person, other, size)
                paired = (far and _observed(person, name, size)
                          and np.subtract(xy, far) @ np.subtract(image[name], image[other]) > (.03 * size[1])**2)
                if (error > .13 * size[1] or (not paired and
                        error > np.linalg.norm(np.subtract(image[other], xy)) - .015 * size[1])):
                    continue
                confidence = person['joints'][name]['confidence']
                if confidence < .45 and error > .045 * size[1]:
                    continue
                if confidence < .6:
                    confidence *= .5
                candidates[name].append((*xy, confidence))
        nose = _observed(person, 'nose', size, .65)
        if nose:
            candidates['nose'].append((*nose, .5))
    targets = {}
    for name, votes in candidates.items():
        if np.ptp(votes, axis=0)[:2].max() <= .05 * size[1]:
            x, y, confidence = np.median(votes, axis=0)
            targets[name] = ((x, y), confidence)
    return targets


def fit_transfer(keys, axes, matrices, anchors, rows, size, refs, tips, geometry, floor, support):
    """Couple the four chains to the calibrated palm, head and any planted foot."""
    views = {f: _view(m, anchors.transforms[f], size) for f, m in matrices.items()}
    groups = _pictures(rows, keys, views, support.release)
    updated, turns, changed = dict(keys), dict(axes), []
    shapes, scale = geometry
    evidence = {}
    for f, group in groups.items():
        if f >= support.release:
            break
        image = _projection(views[f], keys[f], refs, anchors.center)
        if len(image) != 13:
            continue
        # A subpixel camera pan can split one source pose into several
        # distinct transforms. Pool observations, never the transforms.
        projected = np.array(list(image.values()))
        if (not evidence or f == anchors.head_on or np.max(abs(projected - previous)) > 1.
                or not _same(group[0].get('luma'), first.get('luma'), .5)):
            previous, first, pool = projected, group[0], []
        pool.extend(group)
        evidence[f] = image, pool
    for f, (image, pool) in evidence.items():
        pose = keys[f]
        targets = _body_targets(pool, image, support, size)
        if not targets:
            continue
        low = _low(pose, shapes, floor)
        pins = [support.j]
        if f >= anchors.head_on:
            pins.append(9)
        pins.extend(j for j in (0, 2) if low[j + 1] < .012 * scale)
        result = solve_body(pose, axes[f], views[f], refs, tips, anchors.center, geometry,
                            floor, pins, targets, size[1])
        if result is None:
            continue
        for row in groups[f]:
            number = row['frame']
            updated[number], turns[number] = result
            changed.append(number)
    if len(changed) < 2 or not continuous(keys, updated, refs, anchors.center, scale):
        return keys, axes, []
    return updated, turns, changed
