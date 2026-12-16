"""Evidence and rigid-geometry tests for a stationary shoulder support."""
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
    from film_worker.support_pair_foot import _bend, _support, _unreachable, moved


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class FootEvidenceTests(unittest.TestCase):
    def test_same_foot_needs_support_on_both_sides_of_one_uninterrupted_hold(self):
        rows, pairs = [], {}
        hold = dict(start=33, end=37)
        for f in range(30, 41):
            points = {tag: dict(source='pose', confidence=.85, x=x, y=y)
                      for tag, x, y in [('left_hip', 410, 300), ('left_knee', 425, 410),
                                        ('left_ankle', 450, 530), ('right_ankle', 250, 500)]}
            person = dict(id=8, joints=points, foot_state={'left_ankle': 'support_candidate'})
            rows.append(dict(frame=f, shot=9, people=[person]))
            pairs[f] = {'stand': 8}

        def sample():
            return _support(rows, pairs, 'stand', hold, (960, 540))

        pairs[35].clear()
        side, goals = sample()
        self.assertEqual(side, 0)
        self.assertNotIn(35, goals)
        pairs[35]['partner'] = 8
        self.assertIsNone(sample())
        pairs[35].clear()
        rows[2]['excluded'] = True
        self.assertIsNone(sample())
        rows[2]['excluded'] = False
        rows[1]['people'][0]['foot_state'].clear()
        self.assertIsNone(sample())
        rows[1]['people'][0]['foot_state']['left_ankle'] = 'support_candidate'
        rows[6]['people'][0]['foot_state']['left_ankle'] = 'raised_candidate'
        self.assertIsNone(sample())
        rows[6]['people'][0]['foot_state'].clear()
        rows[6]['people'][0]['joints']['right_ankle']['y'] = 535
        self.assertIsNone(sample())

    def test_reachable_opposite_leg_or_an_isolated_high_frame_prevent_root_correction(self):
        shape = SimpleNamespace(vertices=np.array([[0., 0., -.43], [0., 0., .01]]))
        poses = np.tile(np.eye(4), (5, 4, 1, 1))
        poses[:, :, 2, 3] = [1., .56, 1., .56]
        self.assertTrue(_unreachable(poses, [shape] * 4, .1, 1.))
        poses[1:, 2:, 2, 3] -= .04
        self.assertFalse(_unreachable(poses, [shape] * 4, .1, 1.))
        poses[1:, :2, 2, 3] -= .04
        self.assertFalse(_unreachable(poses, [shape] * 4, .1, 1.))

    def test_lowering_never_lifts_and_preserves_the_actual_contact_corner(self):
        pose = np.tile(np.eye(4), (10, 1, 1))
        pose[2, 2, 3] = 1.
        pose[3, :3, 3] = [0., -.05, .55]
        corner = np.array([.04, .05, -.45])
        xy = np.array([[0., .03], [-.1, .01]])
        angles, drop = _bend(pose, 2, corner, xy, np.array([0., .12]), np.array([.25, .3]), .04, 1.)
        self.assertTrue(np.all(drop > 0.))
        shin = moved(pose, angles)[:, 3]
        point = shin[:, :3, 3] + shin[:, :3, :3] @ corner
        np.testing.assert_allclose(point[:, :2], xy, atol=1e-7)
        np.testing.assert_allclose(point[:, 2] - drop, .0405, atol=1e-7)
        pose[:4, 2, 3] -= .12
        _, drop = _bend(pose, 2, corner, xy, np.zeros(2), np.full(2, .15), .04, 1.)
        np.testing.assert_allclose(drop, 0.)


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class GroundPairBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_one_support_corner_keeps_its_world_position_while_the_receiver_leaves_the_floor(self):
        self.run_blender('''
import math
import numpy as np
from compile_shots import load_actor, pose
from contact_solver import _pose
from motion_fit import SourceMotion, _camera
from support_pair_foot import ground_pair
other, peer = actor('receiver', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['partner'] = other
joints = {'actor': limbs, 'partner': peer}
shot = dict(start=1, end=10, support={a:dict(ground_z=0.) for a in joints},
            tracks={a:[dict(f=1, at=[0, 0, 0])] for a in joints},
            reaches=[dict(actor='actor', side='L', target='partner', target_side='R',
                          part='shoulder', start=4, end=7)])
frames = range(1, 11)
rows = [dict(frame=f, shot=1, people=[]) for f in frames]
cam = scene.camera
cam.location = (0, -5., 1.)
cam.rotation_euler = (math.pi / 2, 0, 0)
cam.data.lens = 32
scene.render.resolution_x, scene.render.resolution_y = size = (1280, 720)
motion = SourceMotion(rows, size, load_actor(here / 'assets/基础模型.blend')[0],
                      {a:dict(kind='actor') for a in joints})
pose(limbs, dict(pose={'upper_arm.L':(0,-35,0), 'upper_arm.R':(0,35,0),
                       'thigh.L':(-28,-25,0), 'shin.L':(42,0,0),
                       'thigh.R':(-15,12,0), 'shin.R':(23,0,0)}), 1, True)
pose(peer, dict(pose={}), 1, True)
for f in frames:
    key(root, f, (-.01*f, 0., .04 + .005*f))
    key(other, f, (2., 0., max(0, f-7)*.18))
motion.frame_cast(scene, shot, objects, joints, cam)
planted = {root.name:set(), other.name:set()}
matrices, pairs, original = {}, {}, {}
for f in frames:
    scene.frame_set(f)
    matrices[f] = _camera(scene,cam,size)
    pairs[f] = {'actor':3, 'partner':7}
    original[f] = _pose(limbs), _pose(peer)
    points = {tag:dict(source='pose', confidence=.9, x=x, y=y) for tag,x,y in (
        ('right_hip', 610, 365), ('right_knee',580,480), ('right_ankle',550,600), ('left_ankle',740,560))}
    rows[f-1]['people'] = [dict(id=3, joints=points, foot_state={'right_ankle':'support_candidate'})]
motion.extension_context = matrices, pairs, set(), {}, {}

def run():
    scene.frame_set(3, subframe=.5)
    result = ground_pair(motion, scene, shot, objects, joints, planted)
    assert scene.frame_current == 3 and scene.frame_subframe == .5
    return result

root.lock_location[2] = True
assert not run()
root.lock_location[2] = False
motion.links['actor'].shoes['R'] = other
assert not run()
motion.links['actor'].shoes.clear()
result = run()
assert result == {root.name:list(frames)}, result
assert planted == {root.name:set(range(1,10)), other.name:set()}
assert not run()
anchor = None
for f in frames:
    scene.frame_set(f)
    p, q = original[f]
    corrected = _pose(limbs)
    np.testing.assert_allclose(_pose(peer), q, atol=1e-6)
    np.testing.assert_allclose(corrected[4:, :3, :3], p[4:, :3, :3], atol=1e-6)
    np.testing.assert_allclose(corrected[8, :2, 3], p[8, :2, 3], atol=1e-6)
    assert corrected[8, 2, 3] < p[8, 2, 3]
    points = [limbs['shin.R'].matrix_world @ v.co for v in limbs['shin.R'].data.vertices]
    corner = min(points, key=lambda v: v.z)
    assert 0 < corner.z < .001
    if anchor is None:
        anchor = corner
    assert (corner - anchor).length < .0001
''')
