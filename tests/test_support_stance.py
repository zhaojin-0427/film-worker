"""Only a broad intact leg pair can resolve reversed side labels before a hand plant."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_stance import _legs, _transfer, fit_stance


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class StanceTests(unittest.TestCase):
    def setUp(self):
        self.points = dict(left_hip=(460, 330), left_knee=(530, 440), left_ankle=(565, 560),
                           right_hip=(380, 328), right_knee=(330, 454), right_ankle=(270, 565))
        self.joints = {name: dict(source='pose', confidence=.76, x=x, y=y)
                       for name, (x, y) in self.points.items()}

    def read(self):
        return _legs({'joints': self.joints}, self.points, (1100, 720))

    def test_swap_needs_the_whole_chain(self):
        expected = self.read()
        self.assertEqual(expected[0, 2].tolist(), [565, 560])
        for name in ('ankle', 'knee', 'hip'):
            a, b = 'left_' + name, 'right_' + name
            self.joints[a], self.joints[b] = self.joints[b], self.joints[a]
            if name != 'hip':
                self.assertIsNone(self.read())
        self.assertTrue(np.array_equal(self.read(), expected))

    def test_weak_occluded_crossed_and_narrow_legs_do_not_move_a_foot(self):
        for name, change in [('left_ankle', dict(confidence=.59)), ('right_knee', dict(source='ik')),
                             ('left_hip', dict(x=390)), ('right_knee', dict(y=555)),
                             ('right_ankle', dict(x=410)), ('left_knee', dict(x=310)),
                             ('right_ankle', dict(y=695))]:
            with self.subTest(name=name, change=change):
                saved = self.joints[name].copy()
                self.joints[name].update(change)
                self.assertIsNone(self.read())
                self.joints[name] = saved

    def test_foot_follows_the_observed_step_and_requires_a_continuous_track(self):
        rows, pairs, projected = [], {}, {}
        for f in range(60, 69):
            joints = {k: v.copy() for k, v in self.joints.items()}
            rows.append(dict(frame=f, shot=4, people=[dict(id=12, joints=joints)]))
            pairs[f] = {'actor': 12}
            projected[f] = {'actor': self.points}

        def run():
            return _transfer(rows, pairs, projected, 'actor', 12, 2, 60, 67, (1100, 720))

        self.assertEqual(fit_stance(object(), None, None, None, None, None, None), set())
        self.assertIsNone(run())
        for i in (4, 3, 2):
            for row in rows[i:]:
                row['people'][0]['joints']['right_ankle']['y'] = 606
            self.assertEqual(run()[1], 60 + i)
        for obj, key, value in [(rows[1], 'shot', 7), (rows[0], 'excluded', True),
                                (rows[1]['people'][0], 'detection_confidence', .45),
                                (rows[2]['people'][0]['joints']['left_ankle'], 'x', 508),
                                (rows[5]['people'][0]['joints']['right_ankle'], 'x', 315),
                                (pairs[68], 'actor', 14)]:
            with self.subTest(key=key, value=value):
                saved = obj.copy()
                obj[key] = value
                self.assertIsNone(run())
                obj.clear()
                obj.update(saved)


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class StanceBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_fixed_corner_stays_above_the_floor_between_integer_keys(self):
        self.run_blender('''
from types import SimpleNamespace
import numpy as np
from contact_solver import _geometry, _pose
from support_handoff import _curves
from support_stance import _bridge

floor = .17
geometry = _geometry(limbs)
motion = SimpleNamespace(geometry={'actor': geometry}, links={'actor': SimpleNamespace(ground={'z': floor})})
target = Vector((.24, -.04, floor + .0005))
mesh = limbs['shin.L']
def corner():
    return min(mesh.data.vertices, key=lambda v: (mesh.matrix_world @ v.co).z)

original = {}
for f, rotation_x in [(3, -18), (4, -37)]:
    key_rotation(limbs['thigh.L'], rotation((rotation_x, -12, 0)), f)
    key_rotation(mesh, rotation((46, 0, 0)), f)
    key(root, f, (0, 0, 0))
    scene.frame_set(f)
    key(root, f, target - mesh.matrix_world @ corner().co)
    scene.frame_set(f)
    original[f] = _pose(limbs)
# Match the linear integer samples produced by the stance solver's bake.
for ob in (limbs['thigh.L'], mesh, root):
    for curve in _curves(ob):
        for frame in curve.keyframe_points:
            frame.interpolation = 'LINEAR'
index = corner().index
scene.frame_set(3, subframe=.5)
assert (mesh.matrix_world @ corner().co).z < floor - .004
_bridge(motion, scene, {'actor': limbs}, 'actor', 0, range(3, 5), 3)
for f, source in original.items():
    scene.frame_set(f)
    assert np.allclose(_pose(limbs), source, rtol=0, atol=2e-6)
for t in range(64):
    scene.frame_set(3, subframe=t/64)
    assert corner().index == index
    pos = mesh.matrix_world @ corner().co
    assert pos.z > floor and (pos-target).length < .0004, (t, pos)
''')
