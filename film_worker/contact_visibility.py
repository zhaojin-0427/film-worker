"""Conservative camera checks for residual contacts on the unbound L3 scene."""
import math
from collections import defaultdict

if __package__:
    from . import contact_checks
else:
    import contact_checks


_EPS = 1e-5
_UNAVAILABLE = (ArithmeticError, AttributeError, ImportError, LookupError, ReferenceError,
                RuntimeError, TypeError, ValueError)


def _samples(report):
    frames = defaultdict(list)
    for actor in report['actors']:
        for kind in contact_checks.KINDS:
            for hit in actor[kind]['after']['contacts']:
                if hit['severe']:
                    frames[hit['frame']].append((actor['name'], kind, hit['a'], hit['b'], hit['penetration_m']))
    for grip in report.get('handoffs', []):
        for frame, gap in enumerate(grip['after_m'], grip['start']):
            if gap > contact_checks.MAX_HANDOFF_GAP_M:
                frames[frame].append((grip['actor'], 'handoff', 'forearm.' + grip['side'], grip['object'], gap))
    for reach in report.get('reaches', []):
        # L3 has no separate shoulder or wrist mesh. Use the same proximal
        # or distal arm segment as the surface measurement in support_reach.
        segment = 'upper_arm.' if reach['part'] in ('shoulder', 'upper_arm') else 'forearm.'
        target = reach['target'] + ' · ' + segment + reach['target_side']
        for frame, gap in enumerate(reach['after_m'], reach['start']):
            if gap > contact_checks.MAX_REACH_GAP_M:
                frames[frame].append((reach['actor'], 'reach', 'forearm.' + reach['side'], target, gap))
    return frames


def _screen_box(points):
    """Return () only if one clip plane excludes the entire convex hull."""
    if not points or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError('Missing or invalid bounds')
    for axis in range(3):
        for sign in (-1, 1):
            if all(sign * p[axis] > p[3] + _EPS * max(1, abs(p[3])) for p in points):
                return ()
    # Perspective division across the camera plane cannot bound the projection.
    if any(p[3] <= _EPS for p in points):
        raise ValueError('Bounds cross the camera plane')
    x = [p[0] / p[3] for p in points]
    y = [p[1] / p[3] for p in points]
    return min(x), max(x), min(y), max(y)


def _frame_bounds(scene, actors, shoes):
    import bpy
    from mathutils import Vector

    camera, render = scene.camera, scene.render
    if camera.data.type not in ('PERSP', 'ORTHO') or render.use_multiview:
        raise ValueError('Unsupported camera')
    projection = camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(), x=render.resolution_x, y=render.resolution_y,
        scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y)
    projection = projection @ camera.matrix_world.normalized().inverted()
    cache = {}

    def bounds(actor, tag):
        # Cross-actor labels include the root; self-contact labels are local.
        if actor is not None and ' · ' in tag:
            actor, tag = tag.rsplit(' · ', 1)
        key = actor, tag
        if key in cache:
            return cache[key]
        if actor is None:  # Handoff prop names are actual Blender object names.
            meshes = [scene.objects[tag]]
        elif tag in ('shoe.L', 'shoe.R'):
            root = scene.objects[shoes[actor][tag[-1]]]
            meshes = [ob for ob in (root, *root.children_recursive) if ob.type == 'MESH']
        else:
            meshes = [actors[actor][tag]]
        points = []
        for ob in meshes:
            corners = ob.bound_box
            if ob.hide_viewport or len(corners) != 8 or all(tuple(c) == (-1, -1, -1) for c in corners):
                raise ValueError('Unavailable mesh bounds')
            transform = projection @ ob.matrix_world
            points.extend(transform @ Vector((*c, 1.0)) for c in corners)
        cache[key] = _screen_box(points)
        return cache[key]

    return bounds


def _status(bounds, actor, kind, a, b):
    if bounds is None:
        return 'unknown'
    left = bounds(actor, a)
    if kind in ('handoff', 'reach'):
        # Either endpoint can reveal a detached hand. Unlike a penetration,
        # a large gap often has two disjoint projected bounding boxes.
        right = bounds(None if kind == 'handoff' else actor, b)
        possible = left or right
    elif kind == 'support' and (b == 'ground' or b.startswith('solid:')):
        # The ground is a plane. A local solid can be offset from its mesh or
        # specified on an empty. Only the penetrating part can exclude the hit.
        possible = left
    else:
        right = bounds(actor, b)
        possible = (left and right and left[0] <= right[1] + _EPS and right[0] <= left[1] + _EPS
                    and left[2] <= right[3] + _EPS and right[2] <= left[3] + _EPS)
    return 'visible' if possible else 'offscreen'


def classify(scene, report, actors):
    """Sample each affected frame once. Visible and unknown samples both require review.

    Actors are keyed by Blender root name, as returned by rig_delivery.find_actors.
    A frame with different sample statuses may be both visible and unknown, but
    is offscreen only if every sample was excluded. No occlusion is inferred.
    """
    frames = _samples(report)
    shoes = {row['name']: row['support']['after'].get('shoes', {}) for row in report['actors']}
    current, subframe = getattr(scene, 'frame_current', None), getattr(scene, 'frame_subframe', 0.)
    seek = getattr(scene, 'frame_set', None) if current is not None else None
    visible, unknown = set(), set()
    counts = dict(visible=0, unknown=0, offscreen=0)
    examples = []
    try:
        for frame in sorted(frames):
            bounds = None
            if seek is not None:
                try:
                    seek(frame)
                    bounds = _frame_bounds(scene, actors, shoes)
                except _UNAVAILABLE:
                    pass  # All samples on this frame remain in the review set.
            for actor, kind, a, b, distance in frames[frame]:
                try:
                    status = _status(bounds, actor, kind, a, b)
                except _UNAVAILABLE:
                    status = 'unknown'
                if status == 'visible':
                    visible.add(frame)
                elif status == 'unknown':
                    unknown.add(frame)
                counts[status] += 1
                if counts[status] <= 3:
                    examples.append(dict(frame=frame, actor=actor, kind=kind, a=a, b=b,
                                         distance_m=distance, status=status))
    finally:
        if frames and seek is not None:
            seek(current, subframe=subframe)
    risk = visible | unknown
    return dict(risk_frames=sorted(risk), visible_frames=sorted(visible), unknown_frames=sorted(unknown),
                offscreen_frames=sorted(frames.keys() - risk), counts=counts, examples=examples)
