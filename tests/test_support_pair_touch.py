"""The wrist cap must approach the shoulder from outside at a fixed arm length."""
import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_pair_touch import _angle, _bends, _lean, _observations


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class PairTouchTests(unittest.TestCase):
    def setUp(self):
        self.p = np.tile(np.eye(4), (10, 1, 1))
        self.p[:, :3, 3] = np.array([-.4, .8, .9])
        self.p[6, :3, 3] += [.16, 0., .45]
        self.p[9, :3, 3] += [0., 0., .74]

    def test_bend_moves_head_and_arm_together_preserving_hips_and_legs(self):
        p = self.p
        target = p[6, :3, 3] + [.72, .12, -.2]
        angle = _angle(p, 6, target, .55)
        q = _lean(p, 6, target, angle)
        self.assertGreater(angle, 0.)
        self.assertAlmostEqual(np.linalg.norm(q[6, :3, 3] - target), .55)
        self.assertAlmostEqual(_angle(q, 6, target, .60), 0.)
        np.testing.assert_array_equal(q[:4], p[:4])
        np.testing.assert_array_equal(q[8, :3, 3], p[8, :3, 3])
        np.testing.assert_allclose(np.linalg.inv(q[8]) @ q[4:], np.linalg.inv(p[8]) @ p[4:], atol=1e-9)

    def test_anticipate_reach_and_reject_a_partner_too_far_away(self):
        poses = {}
        for f in range(5):
            q = self.p.copy()
            q[:, 0, 3] += .68 if f == 4 else .50
            poses[f] = {'left':self.p, 'right':q}
        def run():
            return _bends(poses, 'left', 6, 'right', 6, .55, 30)
        bends = run()
        self.assertTrue((bends[4] > bends[3]).all() and (bends[3] > 0.).all())
        self.assertTrue((bends[0] == 0.).all())
        poses[4]['right'][:, 0, 3] += 2.
        self.assertIsNone(run())

    def test_one_weak_wrist_can_bridge_but_identity_changes_cannot(self):
        rows, pairs = [], {}
        frames = range(71, 76)
        for f in frames:
            points = {tag: dict(source='pose', confidence=.9, x=f + dx, y=150)
                      for tag, dx in [('right_wrist', 125), ('right_elbow', 60)]}
            rows.append(dict(frame=f, shot=3, people=[dict(id=16, joints=points)]))
            pairs[f] = {'left':16, 'right':44}
        motion = SimpleNamespace(shot_rows=rows, size=(960,540), extension_context=(frames,pairs,set()))
        def run():
            return _observations(motion, frames, 'left', 6, 'right')
        pairs[73].pop('left')
        pairs[75].pop('right')
        np.testing.assert_array_equal(run()[73], [[133,150],[198,150]])
        pairs[75]['other'] = 44
        self.assertIsNone(run())
        del pairs[75]['other']
        pairs[73]['left'] = 19
        self.assertIsNone(run())
        del pairs[73]['left']
        rows[3]['shot'] = 8
        self.assertIsNone(run())
        rows[3]['shot'] = 3
        rows[3]['people'][0]['ambiguous'] = True
        self.assertIsNone(run())


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class PairTouchBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_approach_crossing_needs_only_one_intermediate_upper_arm_key(self):
        self.run_blender('''
from types import SimpleNamespace
import numpy as np
from compile_shots import pose
from contact_cast import _contacts
from contact_math import contacts
from contact_solver import _geometry, _pose
from contact_support import _links
from rig_delivery import RotationSamples
from support_handoff import _curves, _world
from support_pair_touch import bridge_approach

peer, arms = actor('partner', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['partner'] = peer
joints = {'actor':limbs, 'partner':arms}
actors = {a:dict(p,root=objects[a]) for a,p in joints.items()}
geometry = {a:_geometry(p) for a,p in joints.items()}
reach = dict(actor='actor', side='L', target='partner', target_side='L', part='shoulder', start=7, end=9)
shot = dict(start=3, end=9, support={a:dict(ground_z=0.) for a in joints}, reaches=[reach])
links = {a:_links(p, objects, shot['support']) for a,p in actors.items()}
frames = range(3,10)
rows = [dict(shot=1, frame=f) for f in frames]
ids = {f:dict(actor=31,partner=52) for f in frames}
occupied = {}
motion = SimpleNamespace(shot_rows=rows, geometry=geometry, links=links, extension_context=({},ids,set(),occupied,{}))
for f in frames:
    key(root, f, (0,0,.1))
    key(peer, f, (.91,0,.1))
    key_rotation(peer, rotation((0,0,180)), f)
    pose(limbs, dict(pose={'upper_arm.L':(0,-95,27 if f<5 else -27), 'upper_arm.R':(0,18,0)}), f, True)
    pose(arms, dict(pose={'upper_arm.L':(0,-10,0), 'upper_arm.R':(0,18,0)}), f, True)
for ob in [*objects.values(), *limbs.values(), *arms.values()]:
    for curve in _curves(ob):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'

def samples():
    values, depths = [], []
    for i in range(101):
        scene.frame_set(4 + i//100, subframe=(i%100)/100)
        poses = {a:_pose(p) for a,p in joints.items()}
        values.append(np.stack(list(poses.values())))
        assert all(not contacts(geometry[a][0], v) for a,v in poses.items())
        world = {a:_world(geometry[a][0],v,range(10)) for a,v in poses.items()}
        depths.append(max((d for _,_,_,_,d,_ in _contacts(world)),default=0.))
    return np.array(values), depths

def run():
    return bridge_approach(motion, scene, shot, objects, joints, {a:set(frames) for a in actors})

before, hits = samples()
assert max(hits) > .03 and hits[0] == hits[-1] == 0.
occupied[5] = {('partner',4)}
assert not run()
occupied.clear()
ids[5]['actor'] = 33
assert not run()
ids[5]['actor'] = 31
rows[2]['excluded'] = True
assert not run()
rows[2].pop('excluded')
assert run() == {'actor':[4]}
assert not run()
fixed, hits = samples()
assert max(hits) == 0.
assert np.array_equal(fixed[[0,-1]],before[[0,-1]])
assert np.array_equal(fixed[:,1],before[:,1])
assert np.array_equal(fixed[:,0,:4],before[:,0,:4]) and np.array_equal(fixed[:,0,6:],before[:,0,6:])
schedule = RotationSamples(actors,frames).schedule
assert list(schedule.values()) == [[limbs['upper_arm.L'].name]]
# At a slightly wider stance the same sweep only grazes the shoulder.
limbs['upper_arm.L'].keyframe_delete(data_path='rotation_quaternion', frame=next(iter(schedule)))
for f in frames:
    key(peer, f, (.94,0,.1))
before, hits = samples()
assert .001 < max(hits) < .01
assert run() == {'actor':[4]}
fixed, hits = samples()
assert max(hits) == 0. and np.array_equal(fixed[[0,-1]],before[[0,-1]])
''')

    def test_both_torsos_follow_a_separating_shoulder_without_moving_either_foot(self):
        self.run_blender('''
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from compile_shots import pose
from contact_cast import _contacts
from contact_math import contacts
from contact_solver import _geometry, _pose
from contact_support import _links
from motion_fit import _camera, _chain, _pixels
from support_handoff import _curves, _world
from support_pair_touch import fit_pair_touch
from support_reach import _cap, _gap

peer, arms = actor('partner', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['partner'] = peer
joints = {'actor':limbs, 'partner':arms}
geom = {a:_geometry(p) for a, p in joints.items()}
reach = dict(actor='actor', side='L', target='partner', target_side='L', part='shoulder', start=4, end=8)
shot = dict(start=3, end=9, support={a:dict(ground_z=0.) for a in joints}, reaches=[reach])
scene.camera.location = (.4,-3.,1.5)
scene.camera.rotation_euler = (Vector((.4,0,1.3))-scene.camera.location).to_track_quat('-Z','Y').to_euler()
cap = _cap(limbs['forearm.L'])
links = {a:_links(dict(p, root=objects[a]), objects, shot['support']) for a,p in joints.items()}
ref = cap[0] * .80
rows, matrices, ids = [], {}, {}
motion = SimpleNamespace(shot_rows=rows, geometry=geom, links=links, size=(960,540),
                         extension_context=(matrices,ids,set(),{},{}), refs={'actor':{4:ref}})
for f,x in zip(range(3,10), [.89, .89, .92, .97, 1.03, 1.08, 1.08]):
    key(root, f, (0,0,.1))
    key(peer, f, (x,0,.1))
    key_rotation(peer, rotation((0,0,180)), f)
    pose(limbs, dict(pose={'upper_arm.L':(0,-100,0), 'upper_arm.R':(0,18,0)}), f, True)
    pose(arms, dict(pose={'upper_arm.L':(0,-10,0), 'upper_arm.R':(0,18,0)}), f, True)
for ob in [*objects.values(), *limbs.values(), *arms.values()]:
    for curve in _curves(ob):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
for f in range(3,10):
    scene.frame_set(f)
    matrices[f] = _camera(scene, scene.camera, motion.size)
    ids[f] = {'actor':101, 'partner':102}
    screen = _pixels(matrices[f],_chain(_pose(limbs),4,ref)[1:])
    points = {name:dict(x=x,y=y,source='pose',confidence=.9) for (x,y), name in zip(screen,['left_elbow','left_wrist'])}
    rows.append(dict(frame=f, shot=1, people=[dict(id=101, joints=points)]))

def samples():
    values = []
    for tick in range(150,451):
        scene.frame_set(tick//50, subframe=tick%50/50)
        values.append([_pose(limbs), _pose(arms)])
    return np.array(values)

def run():
    scene.frame_set(3, subframe=.5)
    result = fit_pair_touch(motion, scene, shot, objects, joints, {a:set(range(3,10)) for a in joints})
    assert scene.frame_current == 3 and scene.frame_subframe == .5
    return result

before = samples()
scene.frame_set(8)
assert _gap(cap, _pose(limbs)[5], arms['upper_arm.L'], 'shoulder') > .14
links['actor'].held[root] = 'R'
assert not run()
links['actor'].held.clear()
arms['torso'].lock_rotation[0] = True
assert not run()
arms['torso'].lock_rotation[0] = False
shot['reaches'].append(dict(reach, side='R'))
assert not run()
shot['reaches'].pop()
reach['part'] = 'upper_arm'
assert not run()
reach['part'] = 'shoulder'
with patch('support_pair_touch._verify', return_value=False) as veto:
    assert not run() and veto.called
assert np.array_equal(before, samples())
assert run() == {a:[5,6,7,8] for a in joints}
fixed = samples()
assert np.array_equal(before[:51], fixed[:51]) and np.array_equal(before[-1],fixed[-1])
assert np.array_equal(before[:,:,:4], fixed[:,:,:4])
for i, (p,q) in enumerate(fixed[50:251]):
    scene.frame_set(4 + i//50, subframe=i%50/50)
    assert _gap(cap, p[5], arms['upper_arm.L'], 'shoulder') < .035, i
    world = {}
    for a, v in zip(joints, (p,q)):
        assert not contacts(geom[a][0], v)
        world[a] = _world(geom[a][0], v, range(10))
    assert not list(_contacts(world)), i
assert not run() and np.array_equal(fixed, samples())
''')
