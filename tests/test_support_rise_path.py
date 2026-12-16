"""A free arm can cut through a leg between two clear recovery poses."""
import itertools
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.contact_math import Shape, _rotations, contacts
    from film_worker.support_rise_path import _detour, _trial


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class RisePathTests(unittest.TestCase):
    def setUp(self):
        cube = np.array(list(itertools.product((-.03, .03), repeat=3)))
        self.shapes = [Shape(cube, np.eye(3), np.eye(3), None)] * 10
        p = self.samples = np.tile(np.eye(4), (33, 10, 1, 1))
        p[:, :, 0, 3] = 2. + np.arange(10)
        p[:, 6, :3, 3] = [0., 0., 1.]
        p[:, 6, 2, 3] += np.linspace(0., .1, 33)
        turns = np.zeros((33, 3))
        turns[:, 0] = np.linspace(-.8, .8, 33)
        p[:, 6, :3, :3] = p[:, 7, :3, :3] = _rotations(turns)
        p[:, 7, :3, 3] = p[:, 6, :3, 3] - .4 * p[:, 6, :3, 2]
        p[:, 3, :3, 3] = p[16, 7, :3, 3]

    def solve(self, floor=0.):
        return _detour(self.samples, self.shapes, 1., 6, floor, np.array([0., 0., -.28]))

    def test_avoid_shin_on_the_approach_and_departure(self):
        p = self.samples
        self.assertIn((3, 7), contacts(self.shapes, p[16]))
        t, local = self.solve()
        for i, pose in enumerate(p):
            trial, = _trial(p, 6, local[None], round(32 * t), i)
            self.assertFalse(contacts(self.shapes, trial))
            self.assertAlmostEqual(np.linalg.norm(trial[6, :3, 3] - trial[7, :3, 3]), .4)
            if i in (0, 32):
                np.testing.assert_allclose(trial, pose, atol=1e-6)

    def test_skip_floor_support_falling_arm_clear_sweep_and_colliding_endpoint(self):
        self.assertIsNone(self.solve(.60))
        self.samples = self.samples[::-1]
        self.assertIsNone(self.solve())
        self.samples = self.samples[::-1]
        self.samples[:, 3, :3, 3] = [1., 1., 1.]
        self.assertIsNone(self.solve())
        self.samples[:, 3, :3, 3] = self.samples[0, 7, :3, 3]
        self.assertIsNone(self.solve())

    def test_fitted_wrist_can_clear_stationary_trunk_without_lifting_the_shoulder(self):
        p = self.samples
        p[:, 3, :3, 3] = [1., 1., 1.]
        p[:, 6:8, 2, 3] -= np.linspace(0., .1, len(p))[:, None]
        p[:, 8, :3, 3] = p[16, 7, :3, 3]
        self.assertIsNone(self.solve())
        self.assertIn((7, 8), contacts(self.shapes, p[16]))
        t, local = _detour(p, self.shapes, 1., 6, 0., np.array([0., 0., -.28]), torso=True)
        for i in range(len(p)):
            trial, = _trial(p, 6, local[None], round(32 * t), i)
            self.assertFalse(contacts(self.shapes, trial))
            if i in (0, 32):
                np.testing.assert_allclose(trial, p[i], atol=1e-6)


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class RisePathBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_free_swing_changes_one_curve_group_and_survives_binding(self):
        self.run_blender('''
from io import BytesIO
from types import SimpleNamespace
import numpy as np
from compile_shots import pose
from contact_solver import _curves, _geometry, _pose
from contact_math import contacts
from contact_support import _links
from support_handoff import _curves as channels
from support_rise_path import bridge_rise
import rig_delivery as rd

for f, swing in [(5, -64), (6, 56)]:
    key(root, f, (.5, -.1, .2 if f == 5 else .32))
    pose(limbs, dict(pose={'thigh.L':(0,-20,0), 'upper_arm.L':(swing,0,0),
                           'upper_arm.R':(0,20,0)}), f, True)
for ob in parts.values():
    for channel in channels(ob):
        for point in channel.keyframe_points:
            point.interpolation = 'LINEAR'
shot = dict(start=4, end=7, support={'actor':{'ground_z':0}})
geometry = _geometry(limbs)
links = _links(parts, objects, shot['support'])
rows = [dict(frame=f, shot=2) for f in range(4,8)]
motion = SimpleNamespace(shot_rows=rows, geometry={'actor':geometry}, links={'actor':links}, changes={})
joints = {'actor':limbs}
upper = limbs['upper_arm.L']

def samples():
    values = []
    for i in range(301):
        scene.frame_set(4 + i//100, subframe=(i%100)/100)
        values.append(_pose(limbs))
    return np.array(values)

def run(planted=()):
    scene.frame_set(4, subframe=.25)
    result = bridge_rise(motion, scene, shot, objects, joints, {root.name:set(planted)})
    assert scene.frame_current == 4 and scene.frame_subframe == .25
    return result

source = samples()
assert contacts(geometry[0], source[150])[(0,5)] > .02
assert not run()
motion.changes[root.name] = dict(recovery=[6,7])
assert not run([5]) and not run([6])
rows[2]['shot'] = 3
assert not run()
rows[2]['shot'] = 2
rows[2]['repeat_previous'] = True
assert not run()
rows[2].pop('repeat_previous')
links.ground['source'] = 'disabled'
assert not run()
links.ground['source'] = 'explicit'
links.held[root] = 'L'
assert not run()
links.held.clear()
shot['reaches'] = [dict(actor='other', target='actor')]
assert not run()
shot.pop('reaches')
upper.lock_rotation[0] = True
assert not run()
upper.lock_rotation[0] = False
curve = next(_curves(upper))
curve.keyframe_points[0].interpolation = 'BEZIER'
assert not run()
curve.keyframe_points[0].interpolation = 'LINEAR'
# An overlapping second actor forces rollback after the local solve succeeds.
other, peer = actor('peer', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')
other.location = (.5, -.1, .2)
joints['peer'], objects['peer'] = peer, other
motion.geometry['peer'] = _geometry(peer)
motion.links['peer'] = _links(dict(peer, root=other), objects, shot['support'])
assert not run()
assert all(len(curve.keyframe_points) == 2 for curve in _curves(upper))
assert np.array_equal(source, samples())
other.location.x += 3.
assert run() == {root.name:[5]}
fixed = samples()
assert all(not contacts(geometry[0], p) for p in fixed)
assert np.array_equal(fixed[:101], source[:101]) and np.array_equal(fixed[200:], source[200:])
assert np.array_equal(fixed[:,:4], source[:,:4]) and np.array_equal(fixed[:,6:], source[:,6:])
assert not run() and np.array_equal(fixed, samples())
frames = range(4,8)
actors = {root.name:parts}
rotations = rd.RotationSamples(actors, frames)
assert list(rotations.schedule.values()) == [[upper.name]]
tracks, names = rd.sample(scene, actors, frames, BytesIO(), rotations)
rd.bind_actor(parts, tracks, frames, rotations)
assert np.allclose(fixed, samples(), rtol=0, atol=2e-6)
''')
