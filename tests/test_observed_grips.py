"""Boundaries between observed wrists, sustained grips and feasible arm poses."""
import os
import unittest
from importlib.util import find_spec
from itertools import product

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    import numpy as np

    from film_worker.contact_math import Shape, TAGS, clear_poses, contacts
    from film_worker.motion_fit import _targets


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class GripEvidenceTests(unittest.TestCase):
    def test_two_strong_wrists_may_enter_before_the_shoulder_at_a_confirmed_grip(self):
        rows = [fixture.observation(f) for f in (1, 2)]
        for row in rows:
            points = row['people'][0]['joints']
            del points['left_shoulder']
            points['right_wrist'] = fixture.point(460, 260, .61)
        pairs = {f: {'actor': 7} for f in (1, 2)}
        held = {'actor': dict.fromkeys(pairs, (440, 260))}

        def selected(x):
            projected = {f: {'actor': {'left_shoulder': (x, 180)}} for f in pairs}
            tracks = _targets(rows, pairs, (960, 540), {('actor', 6)}, {}, projected, held)
            return set(tracks.get(('actor', 4, 1, 7), {}))

        self.assertEqual(selected(-30), {1, 2})
        self.assertFalse(selected(10))
        rows[1]['people'][0]['joints']['right_wrist']['confidence'] = .59
        self.assertFalse(selected(-30))

    def test_weak_free_wrist_needs_elbow_and_both_wrists_near_the_same_prop(self):
        point = fixture.point
        for elbow, other, item, accepted in (
            (.55, point(460, 260, .50), (440, 260), True),
            (.54, point(460, 260), (440, 260), False),
            (.90, point(460, 260, .49), (440, 260), False),
            (.90, dict(point(460, 260), source='interpolated'), (440, 260), False),
            (.90, point(460, 260), (520, 260), False),
            (.90, point(460, 260), (360, 260), False),
            (.90, point(545, 260), (480, 260), False),
        ):
            with self.subTest(elbow=elbow, other=other, item=item):
                rows = [fixture.observation(f) for f in (1, 2)]
                for row in rows:
                    joints = row['people'][0]['joints']
                    joints['left_elbow']['confidence'] = elbow
                    joints['left_wrist']['confidence'] = .50
                    joints['right_wrist'] = other
                pairs = {f: {'actor': 7} for f in (1, 2)}
                held = {'actor': dict.fromkeys(pairs, item)}
                tracks = _targets(rows, pairs, (960, 500), {('actor', 6)}, {}, held=held)
                frames = tracks.get(('actor', 4, 1, 7), {})
                self.assertEqual(set(frames), {1, 2} if accepted else set())

    def test_distant_prop_cannot_lower_the_single_frame_bridge_threshold(self):
        rows = [fixture.observation(f) for f in range(1, 6)]
        rows[2]['people'][0]['joints']['left_wrist']['confidence'] = .51
        pairs = {f: {'actor': 7} for f in range(1, 6)}
        tracks = _targets(rows, pairs, (960, 540), (), {}, held={'actor': dict.fromkeys(pairs, (850, 440))})
        self.assertEqual(set(tracks['actor', 4, 1, 7]), {1, 2, 4, 5})

    def test_batched_clearance_matches_individual_arm_and_head_contacts(self):
        vertices = np.array(list(product((-.125, .125), repeat=3)))
        edges = np.array([(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                          (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)])
        shapes = [Shape.from_mesh(vertices, edges, np.eye(3))] * len(TAGS)
        shapes[9] = Shape.from_mesh(vertices * (2, 1, 1), edges, np.eye(3))
        # Include exact clearance, a rotated corner, and a near miss inside the head's bounds.
        margin = 1 / 4096
        poses = np.tile(np.eye(4), (6, len(TAGS), 1, 1))
        poses[:, 9, 0, 3] = 1
        poses[:, 5, :2, 3] = [(.25 + margin, 0), (.25, 0), (.5, 0), (.29, 0), (.74, .24), (.74, .20)]
        poses[3, 5, :2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        pairs = [(5, 7), (5, 9)]
        expected = [not contacts(shapes, pose, margin, pairs) for pose in poses]
        self.assertEqual(expected, [True, False, True, False, True, False])
        np.testing.assert_array_equal(clear_poses(shapes, poses, margin, pairs), expected)


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class ObservedGripTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_continuous_hold_without_visible_wrist_checks_actual_prop_surface(self):
        self.run_blender(fixture.L3 + '''
from support_solids import penetration

for f in frames:
    observe(f)
size_m = [.112, .029, .085]
token = box('token', (.46, -.19, 1.22), size_m)
definitions['token'] = dict(kind='box', size=size_m)
shot['tracks']['token'] = []
shot['support']['actor']['held'] = {'token': 'L'}
report = compile_motion()
entry, = report['handoffs']
assert entry['persistent'] and min(entry['before_m']) > .03 and max(entry['after_m']) <= .03, entry
for f in frames:
    scene.frame_set(f)
    def vertices(ob):
        return np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
    overlap = penetration(vertices(limbs['forearm.L']), vertices(token))
    assert not overlap or overlap[0] <= .01, (f, overlap)
''')

    def test_only_an_independent_small_prop_with_one_owner_and_one_free_hand_qualifies(self):
        self.run_blender('''
from motion_fit import held_contacts

spec = dict(kind='box', size=[.4, .06, .04])
definitions = dict(actor=dict(kind='actor'), other=dict(kind='actor'), token=spec, second=spec)
token = box('token', (.46, -.19, 1.22), spec['size'])
box('second', (-.46, -.19, 1.22), spec['size'])
objects['other'] = root.copy()

def selected(held, other=None, **settings):
    support = dict(actor=dict(held=held, **settings), other=dict(held=other or {}))
    return list(held_contacts(dict(start=3, end=8, support=support), definitions, objects))

left = {'token': 'L'}
assert selected(left) == [dict(actor='actor', object='token', side='L', start=3, end=8, persistent=True)]
assert not selected(['token']) and not selected(left, grip_ik=False)
assert not selected(dict(left, second='L'))
assert not selected(left, other={'token': 'R'})
spec['size'][0] = .401
assert not selected(left)
spec['size'][0] = .4
token.parent = root
assert not selected(left)
token.parent = None
box('badge', (0, 0, 0), (.02, .02, .02), token)
assert not selected(left)
''')

    def test_observed_elbow_prefers_a_nearby_depth_when_the_first_grip_jumps(self):
        self.run_blender(fixture.L3 + '''
from types import SimpleNamespace
from contact_solver import _geometry, _pose
from contact_support import _tip
from motion_fit import _camera, _GripObservation
from support_handoff import _fit

hand = ('actor', 4)
token = box('token', (.46, -.19, 1.22), (.08, .06, .04))
scene.frame_set(1)
base = _pose(limbs)
geometry = {'actor': _geometry(limbs)}
support = {'actor': (SimpleNamespace(floor=[0]), [])}
tips = {hand: _tip(limbs['forearm.L'])}
target = (pixel('forearm.L'), None)
rank = {hand: _GripObservation(_camera(scene, camera, size), 4, motion.refs['actor'][4], target)}

def elbow_distance(previous):
    poses = {'actor': base.copy()}
    _, shift = _fit(token, [hand], camera, poses, geometry, support, tips, 0, previous, Vector(), rank)
    fore = poses['actor'][5]
    tip = Vector(fore[:3, :3] @ tips[hand] + fore[:3, 3]) - shift
    hit, p, _, _ = token.closest_point_on_mesh(token.matrix_world.inverted() @ tip)
    assert hit and (token.matrix_world @ p - tip).length < .001
    return np.linalg.norm(fore[:3, 3] - base[5, :3, 3])

# Zero rotation has the same local cost with or without a preceding frame.
# Only the known previous pose should trigger the search beyond the first fit.
first = elbow_distance({})
continued = elbow_distance({hand: np.zeros((2, 3))})
assert first > .03 and continued < .5 * first, (first, continued)
''')
