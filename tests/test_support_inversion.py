"""Ground evidence, single-hand continuity and integration with the production L3."""
import os
import unittest
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    import numpy as np

    from film_worker.motion_fit import _targets
    from film_worker.support_inversion import TAGS, _anchor, _evidence, _gap, _plant, reserve_plants


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class InversionTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.pairs, self.projected = [], {}, {}
        points = dict(right_hip=(400, 255), right_shoulder=(430, 480), right_elbow=(560, 450),
                      right_wrist=(565, 600), nose=(380, 530))
        for f in range(41, 51):
            joints = {k: dict(source='pose', confidence=.76, x=x, y=y) for k, (x, y) in points.items()}
            self.rows.append(dict(frame=f, shot=9, people=[dict(id=81, joints=joints)]))
            self.pairs[f] = {'model': 81}
            self.projected[f] = {'model': points}

    def evidence(self):
        return _evidence(self.rows, self.pairs, self.projected, 'model', (900, 750), 25)

    def test_one_supported_side_across_short_gaps(self):
        self.pairs[46].clear()
        self.rows[5]['people'].clear()
        for row in self.rows[6:]:
            del row['people'][0]['joints']['right_wrist']
        side, arm = self.evidence()
        self.assertEqual(side, 6)
        self.assertNotIn(46, arm)
        self.assertIsNone(arm[49][1])
        self.pairs[46]['other'] = 81
        self.assertIsNone(self.evidence())
        self.pairs[46].clear()
        for row in self.rows[6:]:
            self.pairs[row['frame']].clear()
        self.assertIsNone(self.evidence())

    def test_cuts_ambiguity_and_identity_changes_cancel_the_run(self):
        row = self.rows[4]
        for obj, key, value in ((row, 'shot', 99), (row, 'excluded', True), (row['people'][0], 'ambiguous', True),
                                (row['people'][0], 'box_source', 'interpolated'), (self.pairs[45], 'model', 5)):
            with self.subTest(key=key):
                saved = obj.copy()
                obj[key] = value
                self.assertIsNone(self.evidence())
                obj.clear()
                obj.update(saved)

    def test_no_plant_from_weak_predicted_raised_or_ambiguous_wrists(self):
        original = deepcopy(self.rows)
        for joint, key, value in [('right_wrist', 'confidence', .52), ('right_wrist', 'source', 'flow'),
                                  ('right_wrist', 'y', 400), ('right_elbow', 'y', 590), ('right_hip', 'y', 560)]:
            with self.subTest(joint=joint, key=key):
                self.rows = deepcopy(original)
                for row in self.rows:
                    row['people'][0]['joints'][joint][key] = value
                self.assertIsNone(self.evidence())
        self.rows = original
        for row in self.rows:
            joints = row['people'][0]['joints']
            joints.update({k.replace('right_', 'left_'): v for k, v in joints.items()})
        self.assertIsNone(self.evidence())

    def test_requires_head_contact_clear_feet_and_no_existing_arm_support(self):
        shapes = [SimpleNamespace(vertices=np.zeros((2, 3))) for _ in TAGS]
        pose = np.tile(np.eye(4), (len(TAGS), 1, 1))
        pose[:, 2, 3] = [2., 2.4, 2., 2.4, 1.3, 1.15, 1.3, 1.12, 1.6, 1.01]
        self.assertTrue(_gap(pose, shapes, 1., 1.))
        for k, z in ((9, 1.18), (1, 1.05), (5, 1.), (7, 1.01), (4, 2.5), (6, .98)):
            trial = pose.copy()
            trial[k, 2, 3] = z
            self.assertFalse(_gap(trial, shapes, 1., 1.))

    def test_preserve_both_hands_until_foot_landing_then_allow_free_fitting(self):
        shapes = [SimpleNamespace(vertices=np.zeros((2, 3))) for _ in TAGS]
        for j in (5, 7):
            shapes[j].vertices[1, 2] = -.28
        floor = SimpleNamespace(ground=dict(source='explicit', z=.7))
        motion = SimpleNamespace(links={'model': floor}, geometry={'model': (shapes, 1.)})
        poses, occupied = {}, {41: {('other', 4)}}
        for f in self.pairs:
            p = np.tile(np.eye(4), (len(TAGS), 1, 1))
            p[:, 2, 3] = [1.7, 2., 1.7, 2., 1.15, .98, 1.15, .98, 1.25, .86]
            if f == 45:
                p[5, 2, 3] = .7
                p[5, 2, 2] = -1.  # Only the left elbow remains on the floor.
            if f >= 46:
                p[3, 2, 3] = .7
            self.assertFalse(_gap(p, shapes, 1., .7))
            poses[f] = {'model': p}
        reserve_plants(motion, poses, occupied)
        self.assertEqual(occupied[41], {('other', 4), ('model', 4), ('model', 6)})
        self.assertEqual(occupied[45], {('model', 6)})
        self.assertEqual(max(occupied), 45)
        targets = _targets(self.rows, self.pairs, (900, 750), (), occupied)
        self.assertEqual(sorted(targets['model', 6, 9, 81]), list(range(46, 51)))
        floor.ground['source'] = 'mesh'
        occupied.clear()
        reserve_plants(motion, poses, occupied)
        self.assertFalse(occupied)

    def test_parallel_or_behind_camera_rays_and_out_of_reach_poses(self):
        matrix = np.column_stack((np.eye(3), np.zeros(3)))
        self.assertTrue(np.allclose(_anchor(matrix, (2, 3), .5), (1., 1.5)))
        self.assertIsNone(_anchor(matrix, (2, 3), -.2))
        matrix[:, 1] = 0.
        self.assertIsNone(_anchor(matrix, (2, 3), .5))
        pose = np.tile(np.eye(4), (len(TAGS), 1, 1))
        pose[6:8, :3, 3] = [[0., 0., .35], [.2, 0., .35]]
        tip = np.array([.2, 0., -.2])
        _, _, valid = _plant(pose, 6, tip, np.array([tip]), np.array([[2., 0.]]), np.zeros(1), 0., 1., None)
        self.assertFalse(valid.any())


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class InversionBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_lock_a_real_vertex_without_changing_the_other_arm_or_the_root(self):
        self.run_blender('''
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from compile_shots import pose, load_actor
from contact_support import _links, _tip
from contact_solver import _geometry, _pose, audit_actor
from motion_fit import _references, _camera, _projection, _chain, _pixels
from support_inversion import fit_inversion

scene.frame_end = 10
scene.render.resolution_x, scene.render.resolution_y = size = (1280, 720)
scene.camera.location = (0, -4, 1.25)
scene.camera.rotation_euler = (Vector((0, 0, .6)) - scene.camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera.data.lens = 32
key_rotation(root, rotation((-155, 0, -90)), 1)
pose(limbs, dict(pose={'torso': (-3, 0, 0), 'head': (48, 0, 24),
    'upper_arm.L': (-70, -5, 138), 'upper_arm.R': (-70, 5, -138),
    'forearm.L': (-96, 0, 0), 'forearm.R': (-96, 0, 0)}), 1, True)
scene.frame_set(1)
floor = .12
shift = floor - min((limbs['head'].matrix_world @ v.co).z for v in limbs['head'].data.vertices)
key(root, 1, (-.8, 0, shift))
key(root, 10, (-.77, 0, shift))
frames = range(1, 11)
shot = dict(start=1, end=10, support={'actor': {'ground_z': floor}})
links = _links(parts, objects, shot['support'])
geometry = _geometry(limbs)
refs = {j: r*1.72 for j, r in _references(load_actor(here / 'assets/基础模型.blend')[0]).items()}
tip = _tip(limbs['forearm.L'])
rows, pairs, projected, poses, matrices = [], {}, {}, {}, {}
for f in frames:
    scene.frame_set(f)
    p = _pose(limbs)
    poses[f] = {'actor': p}
    m = matrices[f] = _camera(scene, scene.camera, size)
    uv = _projection(m, p, refs, np.mean(limbs['head'].bound_box, axis=0))
    projected[f] = {'actor': uv}
    if f == 1:
        elbow = p[5, :3, 3]
        plant = _pixels(m, [elbow[0], elbow[1], floor+np.linalg.norm(tip-refs[4])])
    samples = {k: dict(x=x, y=y, confidence=.9, source='pose')
               for k, (x,y) in dict(uv, left_wrist=plant).items() if k != 'right_wrist'}
    rows.append(dict(frame=f, shot=5, people=[dict(id=19, joints=samples)]))
    pairs[f] = {'actor': 19}
motion = SimpleNamespace(shot_rows=rows, size=size, geometry={'actor': geometry}, links={'actor': links},
                         refs={'actor': refs}, changes=defaultdict(lambda: defaultdict(list)))
planted = {root.name: set()}
def run():
    return fit_inversion(motion, scene, shot, objects, {'actor': limbs}, poses, matrices, pairs, projected, planted)

original = {f: poses[f]['actor'].copy() for f in frames}
links.ground['source'] = 'mesh'
assert not run()
links.ground['source'] = 'explicit'
shot['handoffs'] = [dict(actor='actor')]
assert not run()
del shot['handoffs']
shot['reaches'] = [dict(actor='other', target='actor')]
assert not run()
del shot['reaches']
links.held[root] = 'L'
assert not run()
links.held.clear()
limbs['forearm.L'].lock_rotation[0] = True
assert not run()
limbs['forearm.L'].lock_rotation[0] = False
planted[root.name].add(6)
assert not run()
planted[root.name].clear()
# A sudden return to standing cannot be blended to the authored exit.
landing = original[10].copy()
landing[3, 2, 3] = floor
landing[4:6, 2, 3] += .8
poses[10]['actor'] = landing
assert not run() and not motion.changes
poses[10]['actor'] = original[10].copy()
# A second actor's head blocks only the last pose. No partial run may be written.
other = original[10].copy()
other[:, 0, 3] += 5.
other[9, :3, 3] = elbow - [0., 0., .18] - other[9, :3, :3] @ geometry[0][9].vertices.mean(axis=0)
poses[10]['other'] = other
motion.geometry['other'] = geometry
assert not run() and not motion.changes
assert all(np.array_equal(poses[f]['actor'], original[f]) for f in frames)
del poses[10]['other']
assert run() == {root.name}
assert motion.changes[root.name] == {'inversion_L': list(frames)}
assert not run()  # The same evidence cannot disturb an established support.
assert not audit_actor(scene, parts, 1, 10)['contacts']
for f in frames:
    scene.frame_set(f)
    actual = _pose(limbs)
    assert np.allclose(actual, poses[f]['actor'], rtol=0., atol=2e-6)
    assert np.allclose(actual[:4], original[f][:4]) and np.allclose(actual[6:], original[f][6:])
    chain = _chain(actual, 4, tip)
    old = _chain(original[f], 4, tip)
    assert np.allclose(np.linalg.norm(np.diff(chain, axis=0), axis=1), np.linalg.norm(np.diff(old, axis=0), axis=1))
    lowest = min((limbs['forearm.L'].matrix_world @ v.co for v in limbs['forearm.L'].data.vertices), key=lambda p: p.z)
    assert 0 < lowest.z - floor < .001
    if f == 1:
        planted_vertex = lowest
    assert (lowest - planted_vertex).length < .0001, (f, lowest, planted_vertex)
    wrist = _pixels(matrices[f], _chain(actual, 4, refs[4])[-1])
    assert np.linalg.norm(wrist - plant) < np.linalg.norm(projected[f]['actor']['left_wrist'] - plant)
''')
