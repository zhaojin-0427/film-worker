"""Exercise the Blender-facing classifier with translations in clip space."""
import json
import sys
import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from film_worker import contact_visibility as visibility


class Shift:
    def __init__(self, x=0):
        self.x = x

    def normalized(self):
        return self

    def inverted(self):
        return Shift(-self.x)

    def __matmul__(self, other):
        if isinstance(other, Shift):
            return Shift(self.x + other.x)
        x, y, z, w = other
        return x + self.x * w, y, z, w


def mesh(x):
    return NS(type='MESH', matrix_world=Shift(x), bound_box=list(product((-.1, .1), repeat=3)),
              hide_viewport=False, children_recursive=[])


def hit(frame, a='shin.L', b='shin.R', severe=True):
    return dict(frame=frame, a=a, b=b, severe=severe, penetration_m=.04 if severe else .001)


def report(*body, support=(), handoffs=()):
    actor = dict(name='A', body=dict(before=dict(contacts=[hit(1)]), after=dict(contacts=list(body))),
                 support=dict(after=dict(contacts=list(support), shoes={'L': 'boot.001', 'R': 'boot.002'})))
    return dict(actors=[actor], handoffs=list(handoffs))


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.actors = {'A': {'shin.L': mesh(0), 'shin.R': mesh(.1), 'forearm.L': mesh(4), 'forearm.R': mesh(.3)},
                       'B · 乙.001': {'torso': mesh(4.1)}}
        self.props = {'card': mesh(.5), 'card.001': mesh(5)}
        self.scene = NS(frame_current=12, frame_subframe=.25, objects=self.props,
                        render=NS(resolution_x=800, resolution_y=1200, pixel_aspect_x=1.,
                                  pixel_aspect_y=1.25, use_multiview=False))
        self.calc = Mock(return_value=Shift())
        self.cameras = {}
        self.calls = []

        def seek(frame, subframe=0.):
            self.calls.append((frame, subframe))
            self.scene.frame_current, self.scene.frame_subframe = frame, subframe
            self.scene.camera = self.cameras.get(frame, NS(data=NS(type='PERSP'), matrix_world=Shift(),
                                                           calc_matrix_camera=self.calc))

        self.scene.frame_set = seek
        bpy = NS(context=NS(evaluated_depsgraph_get=lambda: 'depsgraph'))
        self.enterContext(patch.dict(sys.modules, bpy=bpy, mathutils=NS(Vector=tuple)))

    def classify(self, data):
        original = deepcopy(data)
        result = visibility.classify(self.scene, data, self.actors)
        self.assertEqual(data, original)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual((self.scene.frame_current, self.scene.frame_subframe), (12, .25))
        return result

    def test_no_residual_samples_leaves_the_timeline_untouched(self):
        grip = dict(actor='A', object='card', side='L', start=1, before_m=[.1, .1], after_m=[0, .03])
        result = self.classify(report(hit(1, severe=False), handoffs=[grip]))
        self.assertEqual(result['risk_frames'], [])
        self.assertEqual(result['offscreen_frames'], [])
        self.assertEqual(result['examples'], [])
        self.assertEqual(self.calls, [])

    def test_one_seek_per_affected_frame_and_new_camera_at_cut(self):
        self.cameras[8] = NS(data=NS(type='ORTHO'), matrix_world=Shift(4), calc_matrix_camera=self.calc)
        pair = ('A · forearm.L', 'B · 乙.001 · torso')
        result = self.classify(report(hit(8), hit(5), hit(3, 'shin.L', 'forearm.R'),
                                      support=[hit(f, *pair) for f in (8, 3, 5)]))
        self.assertEqual(self.calls, [(3, 0), (5, 0), (8, 0), (12, .25)])
        self.assertEqual(self.calc.call_count, 3)
        self.calc.assert_called_with('depsgraph', x=800, y=1200, scale_x=1., scale_y=1.25)
        self.assertEqual(result['visible_frames'], [5, 8])
        self.assertEqual(result['risk_frames'], [5, 8])
        self.assertEqual(result['offscreen_frames'], [3])
        self.assertEqual(result['counts'], dict(visible=2, offscreen=4, unknown=0))
        self.assertEqual(len(result['examples']), 5)

    def test_handoff_keeps_either_endpoint_in_view_even_if_far_apart(self):
        grips = [dict(actor='A', object=prop, side=side, start=n, after_m=[.030001])
                 for n, (prop, side) in enumerate(product(('card', 'card.001'), 'LR'), 1)]
        result = self.classify(report(handoffs=grips))
        self.assertEqual(result['risk_frames'], [1, 2, 4])
        self.assertEqual(result['offscreen_frames'], [3])
        self.assertEqual(result['counts'], dict(visible=3, offscreen=1, unknown=0))
        self.assertEqual(result['examples'][0], dict(frame=1, actor='A', kind='handoff', a='forearm.L',
                                                    b='card', distance_m=.030001, status='visible'))

    def test_reach_checks_both_actor_meshes_and_never_requires_screen_overlap(self):
        target = 'B · 乙.001'
        self.actors[target].update({'upper_arm.R': mesh(-.7), 'forearm.R': mesh(5)})
        cases = [('L', 'shoulder'), ('R', 'upper_arm'), ('R', 'forearm'), ('L', 'wrist')]
        reaches = [dict(actor='A', side=side, target=target, part=part, target_side='R',
                        start=n, after_m=[.060001]) for n, (side, part) in enumerate(cases, 1)]
        reaches += [dict(reaches[0], start=5, target_side='L'), dict(reaches[0], start=6, after_m=[.06])]
        result = self.classify(dict(report(), reaches=reaches))
        self.assertEqual(result['risk_frames'], [1, 2, 3, 5])
        self.assertEqual(result['visible_frames'], [1, 2, 3])
        self.assertEqual(result['offscreen_frames'], [4])
        self.assertEqual(result['unknown_frames'], [5])
        self.assertEqual(result['examples'][0], dict(frame=1, actor='A', kind='reach', a='forearm.L',
                                                    b='B · 乙.001 · upper_arm.R', distance_m=.060001, status='visible'))
        self.assertEqual(result['examples'][3]['b'], 'B · 乙.001 · forearm.R')
        self.assertEqual(self.calls, [(n, 0.) for n in range(1, 6)] + [(12, .25)])

    def test_camera_evaluation_failure_is_local_and_original_subframe_is_restored(self):
        self.calc.side_effect = [RuntimeError('unavailable'), Shift(), Shift(-4)]
        result = self.classify(report(hit(2), hit(2), hit(4), hit(8)))
        self.assertEqual(self.calls, [(2, 0), (4, 0), (8, 0), (12, .25)])
        self.assertEqual(result['unknown_frames'], [2])
        self.assertEqual(result['visible_frames'], [4])
        self.assertEqual(result['offscreen_frames'], [8])
        self.assertEqual(result['risk_frames'], [2, 4])
        self.assertEqual(result['counts']['unknown'], 2)

    def test_ground_grouped_shoes_and_local_obstacle_boxes(self):
        self.props.update({'boot.001': NS(type='EMPTY', children_recursive=[mesh(4), mesh(.25)]),
                           'boot.002': mesh(.3), 'mask': mesh(6)})
        result = self.classify(report(support=[hit(1, 'shin.L', 'ground'), hit(2, 'forearm.L', 'ground'),
            hit(3, 'shoe.L', 'shoe.R'), hit(4, 'shoe.L', 'ground'), hit(5, 'shin.L', 'solid:mask')]))
        self.assertEqual(result['visible_frames'], [1, 3, 4, 5])
        self.assertEqual(result['offscreen_frames'], [2])
        self.assertEqual(result['unknown_frames'], [])

    def test_missing_geometry_or_camera_never_clears_a_frame(self):
        self.cameras[1] = None
        self.cameras[3] = NS(data=NS(type='PANO'))
        self.actors['A']['head'] = mesh(5)
        self.actors['A']['head'].bound_box = [(-1, -1, -1)] * 8
        self.actors['A']['torso'] = mesh(float('nan'))
        result = self.classify(report(hit(1), hit(2), hit(2, 'missing'), hit(3), hit(4, 'head'), hit(5, 'torso'),
            handoffs=[dict(actor='A', object='missing', side='L', start=6, after_m=[.1])]))
        self.assertEqual(result['visible_frames'], [2])
        self.assertEqual(result['unknown_frames'], list(range(1, 7)))
        self.assertEqual(result['risk_frames'], list(range(1, 7)))
        self.assertEqual(result['offscreen_frames'], [])
        self.assertEqual(result['counts']['unknown'], 6)
        self.assertEqual(len(result['examples']), 4)
        self.assertEqual(visibility.classify(NS(), report(hit(1)), {})['risk_frames'], [1])

    def test_frustum_rejects_only_on_a_common_plane_and_keeps_contact_at_border(self):
        box = visibility._screen_box
        self.assertEqual(box([(x, y, 0, 1) for x, y in product((-2, 2), repeat=2)]), (-2, 2, -2, 2))
        self.assertTrue(box([(1 + 1e-7, 0, 0, 1)]))
        for point in [(3, 0, 0, 2), (0, -2, 0, 1), (0, 0, -2, 1), (0, 0, 2, 1), (0, 0, 0, -1)]:
            self.assertEqual(box([point]), ())
        with self.assertRaises(ValueError):
            box([(0, 0, 0, -1), (0, 0, 0, 1)])
