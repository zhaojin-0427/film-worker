"""A planted cartwheel may guide the free leg only through its own observed sweep."""
import os
import unittest
from copy import deepcopy
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_hold import empty_holds
    from film_worker.support_swing import _targets


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class SwingEvidenceTests(unittest.TestCase):
    def setUp(self):
        def point(xy, c):
            return dict(x=xy[0], y=xy[1], confidence=c, source='pose')

        self.rows, self.pairs, self.projected = [], {}, {}
        for f, angle in enumerate((95, 81, 81, None, 36, 0, 0, -10), 71):
            hip = np.array([610., 450.])
            joints = {'left_hip': point(hip, .7)}
            if angle is not None:
                line = -190 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                joints['left_ankle'] = point(hip + line, .46 if angle in (81, 36) else .74)
                joints['left_knee'] = point(hip + .52 * line, .7)
            person = dict(id=4, joints=joints, detection_confidence=.8)
            self.rows.append(dict(frame=f, shot=5, people=[person], repeat_previous=f in (73, 77)))
            self.pairs[f] = {'acrobat': 4}
            self.projected[f] = {'acrobat': {}}

    def run_swing(self, j=0):
        return _targets(self.rows, self.pairs, self.projected, 'acrobat', j, (1200, 680), 24.)

    def test_weak_tip_and_one_missing_sample_follow_both_mirrored_arcs(self):
        goals = self.run_swing()
        self.assertEqual(sorted(goals), list(range(72, 79)))
        np.testing.assert_array_equal(goals[72], goals[73])
        self.assertAlmostEqual(np.linalg.norm(goals[74]), 190.)
        x, y = goals[74]
        self.assertTrue(36 < np.degrees(np.arctan2(-y, -x)) < 81)
        self.assertFalse(self.run_swing(2))
        for row in self.rows:
            p = row['people'][0]
            p['joints'] = {name.replace('left', 'right'): dict(v, x=1200-v['x']) for name, v in p['joints'].items()}
        mirrored = self.run_swing(2)
        self.assertEqual(mirrored.keys(), goals.keys())
        for f, delta in mirrored.items():
            np.testing.assert_allclose(delta, goals[f] * [-1, 1], atol=1e-6)

    def test_require_track_continuity_and_strong_endpoints(self):
        saved = deepcopy(self.rows)
        for key, value in [('excluded', True), ('shot', 6), ('people', [])]:
            self.rows = deepcopy(saved)
            self.rows[3][key] = value
            self.assertFalse(self.run_swing(), key)
        self.rows = deepcopy(saved)
        self.rows[3]['people'][0]['ambiguous'] = True
        self.assertFalse(self.run_swing())
        self.rows = deepcopy(saved)
        self.rows[0]['people'][0]['joints']['left_ankle']['confidence'] = .48
        self.assertFalse(self.run_swing())
        self.rows = deepcopy(saved)
        self.rows[5]['people'][0]['foot_state'] = {'left_ankle': 'support_candidate'}
        self.assertFalse(self.run_swing())
        self.rows[5]['people'][0]['foot_state'] = {'right_ankle': 'support_candidate'}
        self.assertTrue(self.run_swing())
        self.rows = saved
        self.pairs[74] = {'acrobat': 14}
        self.assertFalse(self.run_swing())

    def test_knee_override_needs_a_decoded_repeat_and_an_empty_hold(self):
        start = dict(f=72, pose={'thigh.L': [5, -22, 0]}, at=[1, 0, 0])
        end = dict(f=73, pose={}, at=[1, 0, 0])

        def holds(**fields):
            return empty_holds(self.rows, [(72, start), (73, dict(end, **fields))])

        self.assertEqual(holds(), {73: 72})
        self.assertFalse(holds(rot=[0, 0, 0]))
        self.assertFalse(holds(pose={'shin.L': [5, 0, 0]}))
        self.assertFalse(holds(at=[1, 0, 1]))
        self.rows[2]['repeat_previous'] = False
        self.assertFalse(holds())


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class SwingBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_cartwheel_gate_guards_and_rollback_then_lock_the_repeated_knee(self):
        self.run_blender('''
from unittest.mock import patch
import numpy as np
from compile_shots import load_actor, pose
from contact_solver import _curves, _geometry, _pose
from contact_support import _links
from motion_fit import SourceMotion, _camera, _chain, _pixels
from support_handoff import _world
from support_swing import fit_swing

scene.frame_end = 6
scene.render.resolution_x, scene.render.resolution_y = size = (1200, 720)
scene.camera.location = (0, -3.8, 1.3)
scene.camera.rotation_euler = (Vector((0, 0, 1.2)) - scene.camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera.data.lens = 36
entries, original, rows = [], {}, []
for f in range(1, 7):
    entry = dict(f=f, at=[0, 0, .36], pose={'thigh.L': [-35, -57, 0], 'shin.L': [10, 0, 0],
                                            'upper_arm.L': [0, -56, 0], 'upper_arm.R': [0, 56, 0]})
    key(root, f, entry['at'])
    pose(limbs, entry, f, True)
    if f in (4, 5):
        entry['pose'] = {}
        key_rotation(limbs['shin.L'], rotation((19, 0, 0)), f)
    if f != 4:
        entries.append(entry)
    scene.frame_set(f)
    original[f] = _pose(limbs)
    rows.append(dict(frame=f, shot=2, people=[dict(id=12, joints={})], repeat_previous=f in (4, 5)))
for ob in limbs.values():
    for curve in _curves(ob):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
shot = dict(start=1, end=6, tracks={'actor':entries}, support={'actor':{'ground_z':0}})
motion = SourceMotion(rows, size, load_actor(here / 'assets/基础模型.blend')[0], {'actor':dict(kind='actor')})
motion.shot_rows = rows
motion.geometry = {'actor':_geometry(limbs)}
motion.centers = {'actor':np.mean(limbs['head'].bound_box, axis=0)}
motion.links = {'actor':_links(parts, objects, shot['support'])}
project = lambda p: _pixels(_camera(scene, scene.camera, size), _chain(p, 0, motion.refs['actor'][0]))
old = project(original[3])
goal = old[2] - old[0] + [-20, -35]
planted = {root.name:set()}
def solve():
    with patch('support_swing.pair_tracks', return_value={i:{'actor':12} for i in range(2,6)}), \
            patch('support_swing._targets', side_effect=lambda *args: {i:goal for i in (3,4,5)} if args[4]==0 else {}):
        return fit_swing(motion, scene, shot, objects, {'actor':limbs}, scene.camera, planted)
def curves():
    return [[tuple(p.co) for p in c.keyframe_points] for ob in limbs.values() for c in _curves(ob)]
before = curves()
assert not solve()
motion.changes[root.name]['cartwheel_R'] = [2, 3, 4, 5]
motion.cartwheels = {'actor': (6, 0, 3, 5, {}, {}, 19)}
assert not solve()
motion.cartwheels = {'actor': (6, 0, 3, 5, {}, {}, 12)}
planted[root.name].add(4)
assert not solve()
planted[root.name].clear()
limbs['shin.L'].lock_rotation[1] = True
assert not solve()
limbs['shin.L'].lock_rotation[1] = False
floor = motion.links['actor'].ground
floor['z'] = _world(motion.geometry['actor'][0], original[3], (1,))[1][0, 2]
with patch('support_swing._write') as write:
    assert not solve() and not write.called
floor['z'] = 0.
with patch('support_handoff._clear', side_effect=lambda *args: scene.frame_subframe != .5) as check:
    assert not solve()
    assert check.call_count > 1
assert curves() == before
assert solve() == {root.name}
assert motion.changes[root.name]['swing_L'] == [3, 4, 5]
for f in range(1, 7):
    scene.frame_set(f)
    world = _pose(limbs)
    np.testing.assert_array_equal(world[2:], original[f][2:])
    if f not in (3, 4, 5):
        np.testing.assert_allclose(world, original[f], atol=1e-6)
    elif f == 3:
        fixed = world[:2]
        new = project(world)
        assert np.linalg.norm(new[2] - new[0] - goal) < 1.
        np.testing.assert_array_equal(world[0, :3, 3], original[3][0, :3, 3])
    else:
        np.testing.assert_allclose(world[:2], fixed, atol=1e-6)
''')
