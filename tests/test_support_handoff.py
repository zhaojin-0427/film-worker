"""Timed prop constraints on Blender's production L3 geometry."""
import os
import unittest

if __package__:
    from . import test_contact_support as support_fixture
else:
    import test_contact_support as support_fixture


class HandoffRangeTests(unittest.TestCase):
    def test_only_explicit_nonconflicting_hands(self):
        from film_worker.contact_checks import handoff_ranges

        card = dict(kind='box', size=[.11, .06, .01])
        objects = dict(first=dict(kind='actor'), second=dict(kind='actor'), card=card, token=card)
        giver = dict(actor='first', side='L', object='card', start=4, end=14)
        taker = dict(actor='second', side='R', object='card', start=11, end=21)
        shot = dict(start=4, end=21, tracks=dict.fromkeys(objects))
        self.assertEqual(handoff_ranges(shot, objects), [])
        self.assertEqual(handoff_ranges(dict(shot, handoffs=[giver, taker]), objects), [giver, taker])
        for row in (dict(taker, side='L'), dict(taker, object='token'), dict(giver, side='both'),
                    dict(giver, actor='unlisted'), dict(giver, start=3)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                handoff_ranges(dict(shot, handoffs=[giver, taker, row]), objects)
        active = dict(shot, handoffs=[giver])
        for support in ([], {'first': False}, {'first': {'held': 'card'}}, {'first': {'held': [False]}},
                        {'second': {'held': ['card']}}, {'first': {'held': {'token': 'L'}}}):
            with self.subTest(support=support), self.assertRaises(ValueError):
                handoff_ranges(dict(active, support=support), objects)
        self.assertEqual(handoff_ranges(dict(active, support={'first': {'held': {'token': 'R'}}}), objects), [giver])
        for parent in ('card', 'first:forearm.L'):
            with self.subTest(parent=parent), self.assertRaises(ValueError):
                handoff_ranges(active, dict(objects, token=dict(card, parent=parent)))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class HandoffTests(unittest.TestCase):
    run_blender = support_fixture.ContactSupportTests.run_blender

    def test_joint_fit_checks_final_arms_and_backtracks(self):
        self.run_blender('''
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import support_handoff as solver
from contact_math import TAGS
from contact_solver import _geometry

# Small cubes at the pivots isolate the moving-arm collision from other anatomy.
cube = box('pivot', (0,0,0), (.08,.08,.08))
case = box('case', (3,0,1), (.106,.032,.071))
case.rotation_quaternion = rotation((15,-8,6))
scene.frame_set(1)
world = case.matrix_world.copy()
shoulders = [world @ Vector(p) for p in ((.2,.4,.3),(.4,.3,.4))]
near, spread = solver._surfaces(case, world, world.inverted(), shoulders)
assert (near[0] - near[1]).length < 1e-5
assert (spread[0] - spread[1]).length > .095
for point in spread:
    hit, nearest, _, _ = case.closest_point_on_mesh(world.inverted() @ point)
    assert hit and (world @ nearest - point).length < 1e-5

shape = _geometry(dict.fromkeys(TAGS, cube))
turn = np.array([[0.,0.,np.pi / 2], [0.,0.,0.]])
for second in ('first', 'other'):
    left, right = ('first', TAGS.index('upper_arm.L')), (second, TAGS.index('upper_arm.R'))
    initial = {}
    for n, actor_name in enumerate(dict.fromkeys(('first', second))):
        initial[actor_name] = np.tile(np.eye(4), (len(TAGS), 1, 1))
        initial[actor_name][:,0,3] = 10 + 20*n + np.arange(len(TAGS))
    initial['first'][left[1]:left[1]+2,:3,3] = [(0,0,1), (0,-1,1)]
    initial[second][right[1]:right[1]+2,:3,3] = [(2,0,1), (1,0,1)]
    geometry = dict.fromkeys(initial, shape)
    support = dict.fromkeys(initial, (SimpleNamespace(floor=[0.]), []))
    tips = dict.fromkeys((left, right), np.zeros(3))
    def fit(a, b, hands):
        poses = {name: p.copy() for name, p in initial.items()}
        def choices(shoulder, *args):
            return a if shoulder.x == 0 else b
        with patch.object(solver, '_choices', choices), patch.object(solver, '_targets',
                return_value=[(0., Vector(), [Vector(), Vector()])]):
            result = solver._fit(case, hands, None, poses, geometry, support, tips, 0, {}, Vector())
        return poses, result

    # The first elbow needs the space vacated by the second elbow.
    poses, result = fit([turn], [turn], [left, right])
    assert result and set(result[0]) == {left, right}
    assert np.allclose(poses['first'][left[1]+1,:3,3], (1,0,1))
    assert np.allclose(poses[second][right[1]+1,:3,3], (2,-1,1))
    # Leaving the second elbow in place forces another first-arm candidate.
    still = np.zeros_like(turn)
    for hands in ([left, right], [right, left]):
        poses, result = fit([turn, 2*turn], [still], hands)
        assert result and np.allclose(result[0][left], 2*turn)
    poses, result = fit([turn], [still], [left, right])
    assert result is None and all(np.array_equal(poses[k], initial[k]) for k in initial)
''')

    def test_clearance_moves_only_an_idle_hand_near_the_same_exchange(self):
        self.run_blender('''
import numpy as np
from unittest.mock import patch
import support_handoff as solver

active, other, idle = ('a',4), ('b',6), ('a',6)
poses = {'a':np.tile(np.eye(4), (len(solver.TAGS),1,1))}
before = poses['a'].copy()
def solve(schedule):
    return solver._clearance_fit(10, 'case', None, schedule, None, poses, {}, {}, {}, 0, {}, Vector())

with patch.object(solver, '_fit', return_value=({}, Vector())) as fit, patch.object(solver, '_clear') as clear:
    for at, label, busy in ((7,'case',False), (13,'case',False), (9,'bag',False), (11,'case',True)):
        pair = {'case':[active,other]}
        if busy:
            pair['bag'] = [idle]
        assert solve({10:pair,at:{label:[idle]}}) is None
    fit.assert_not_called()
    schedule = {10:{'case':[active,other]},12:{'case':[idle]}}
    clear.side_effect = lambda *args: len(args) == 6
    assert solve(schedule) is None
    assert np.array_equal(before,poses['a'])
    clear.side_effect = None
    clear.return_value = True
    change, shift = solve(schedule)
    assert list(change) == [idle] and np.degrees(np.linalg.norm(change[idle])) <= 12.001
    assert np.array_equal(before[:6],poses['a'][:6])
''')

    def test_two_actors_share_a_projected_prop_then_release(self):
        self.run_blender('''
import numpy as np
from compile_shots import pose
from contact_cast import between
from contact_checks import handoff_ranges
from contact_solver import audit_actor
from contact_support import _tip
from support_handoff import solve_handoffs

scene.frame_end = 36
camera = scene.camera
camera.location = (0., -3., 1.2)
other, segments = actor('other', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['other'] = other
joints = {'actor': limbs, 'other': segments}
cast = {name: dict(bones, root=objects[name]) for name, bones in joints.items()}
for name, x in [('actor', -.58), ('other', .58)]:
    key(objects[name], 1, (x, 0., 0.))
    pose(joints[name], {'pose': {'upper_arm.L': (-15,-15,0), 'upper_arm.R': (-15,15,0)}}, 1, True)
    assert not audit_actor(scene, cast[name], 1, 1)['contacts']
card = box('card', (0,0,0), (.12,.05,.01))
for f, xyz in [(1, (0.,-.50,1.18)), (8, (0.,-.50,1.18)), (14, (0.,-.31,1.18)), (25, (.08,-.25,1.43))]:
    key(card, f, xyz)
shot = dict(start=4, end=32, tracks=dict.fromkeys(objects), support={'actor': {'grip_ik':False}}, handoffs=[
    dict(actor='actor', side='L', object='card', start=8, end=17),
    dict(actor='other', side='R', object='card', start=14, end=25)])
handoff_ranges(shot, dict(actor=dict(kind='actor'), other=dict(kind='actor'),
                          card=dict(kind='box', size=[.12,.05,.01])))
frames = range(1, 37)
before = {}
for f in frames:
    scene.frame_set(f)
    before[f] = {o: np.array(o.matrix_world) for o in (camera,card,*parts.values(),*cast['other'].values())}
scene.frame_set(11, subframe=.5)
result = solve_handoffs(scene, shot, objects, joints, camera)
assert scene.frame_current == 11 and scene.frame_subframe == .5
assert result == {'actor':list(range(4,22)), 'other':list(range(10,30))}, result
assert not between(scene, cast, 1, 36)
assert all(not audit_actor(scene, p, 1, 36)['contacts'] for p in cast.values())
changed = False
for f in frames:
    scene.frame_set(f)
    allowed = set()
    for row in shot['handoffs']:
        actor, side = row['actor'], row['side']
        upper = joints[actor]['upper_arm.' + side]
        fore = joints[actor]['forearm.' + side]
        if f in result[actor]:
            allowed.update((upper, fore))
        if row['start'] <= f <= row['end']:
            allowed.add(card)
            wrist = fore.matrix_world @ Vector(_tip(fore))
            hit, point, _, _ = card.closest_point_on_mesh(card.matrix_world.inverted() @ wrist)
            assert hit and (card.matrix_world @ point - wrist).length < .03, (f, actor, wrist)
            reach = (fore.matrix_world.translation - upper.matrix_world.translation).length
            assert abs(reach - np.linalg.norm(before[f][fore][:3,3] - before[f][upper][:3,3])) < 1e-5
            assert abs((wrist - fore.matrix_world.translation).length - np.linalg.norm(_tip(fore))) < 1e-5
    for ob, matrix in before[f].items():
        if ob not in allowed:
            assert np.allclose(matrix, ob.matrix_world, atol=1e-5), (ob.name, f)
    ray = Vector(before[f][card][:3,3]) - camera.location
    shift = card.location - Vector(before[f][card][:3,3])
    assert shift.cross(ray).length < 1e-5 and shift.length <= .24001
    changed |= shift.length > .01
assert changed
''')

    def test_preserves_authored_grip_and_unreachable_or_controlled_tracks(self):
        self.run_blender('''
from compile_shots import pose
from contact_checks import handoff_ranges
from contact_support import _tip
from support_handoff import solve_handoffs

pose(limbs, {}, 1, True)
scene.frame_set(1)
fore = limbs['forearm.R']
tip = fore.matrix_world @ Vector(_tip(fore))
token = box('token', list(tip + Vector((0,0,.02))), (.08,.06,.04))
shot = dict(start=1, end=10, tracks=dict.fromkeys(objects))
args = (scene, shot, objects, {'actor':limbs}, scene.camera)
assert solve_handoffs(*args) == {}
shot['handoffs'] = [dict(actor='actor', side='R', object='token', start=1, end=10)]
handoff_ranges(shot, dict(actor=dict(kind='actor'), token=dict(kind='box', size=[.08,.06,.04])))
assert solve_handoffs(*args) == {}
token.location = (6,0,2)
assert solve_handoffs(*args) == {}
token.location = tip + Vector((0,-.15,.15))
token.lock_location[0] = True
assert solve_handoffs(*args) == {}
token.lock_location[0] = False
fore.lock_rotation[2] = True
assert solve_handoffs(*args) == {}
assert (fore.matrix_world @ Vector(_tip(fore)) - tip).length < 1e-6
assert not token.animation_data
''')
