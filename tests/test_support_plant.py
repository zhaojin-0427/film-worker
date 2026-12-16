"""The first hand plant inferred from a continuous foot-to-hand transfer."""
import os
import unittest
from copy import deepcopy
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    from film_worker.support_plant import _entry


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class PlantEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.pairs, self.projected = [], {}, {}
        for n, height in enumerate((360, 415, 475, 540, 590, 592, 591)):
            f = n + 80
            points = dict(right_shoulder=(520, height - 160), left_shoulder=(580, height - 210),
                          right_elbow=(530, height - 65), right_wrist=(560, height),
                          right_hip=(370, 350), right_ankle=(170, 610), left_ankle=(430, 600),
                          nose=(565, height - 140))
            joints = {k: dict(x=x, y=y, confidence=.8, source='pose') for k, (x, y) in points.items()}
            self.rows.append(dict(frame=f, shot=7, people=[dict(id=23, joints=joints)]))
            self.pairs[f] = {'lead': 23}
            self.projected[f] = {'lead': points}

    def entry(self, j=6):
        return _entry(self.rows, self.pairs, self.projected, 'lead', j, (1000, 700), 30.)

    def test_mirrored_transfer_finds_the_start_of_the_hold(self):
        landing, goals = self.entry()
        self.assertEqual(landing, 84)
        self.assertEqual(sorted(goals), list(range(80, 87)))
        self.assertIsNone(self.entry(4))
        for row in self.rows:
            person = row['people'][0]
            mirror = {k.replace('left_', 'temp_').replace('right_', 'left_').replace('temp_', 'right_'):
                      dict(p, x=1000 - p['x']) for k, p in person['joints'].items()}
            person['joints'] = mirror
            self.projected[row['frame']]['lead'] = {k: (p['x'], p['y']) for k, p in mirror.items()}
        self.assertEqual(self.entry(4)[0], 84)
        self.assertIsNone(self.entry())

    def test_no_support_from_bowing_beside_the_feet_or_an_uncertain_wrist(self):
        original = deepcopy(self.rows)
        for key, change in [('right_wrist', dict(source='flow')), ('right_wrist', dict(confidence=.59)),
                            ('right_elbow', dict(source='ik')), ('right_hip', dict(y=500)),
                            ('right_ankle', dict(x=510)), ('right_wrist', dict(y=490)),
                            ('left_wrist', dict(x=580, y=593, confidence=.85, source='pose'))]:
            with self.subTest(key=key, change=change):
                self.rows = deepcopy(original)
                for row in self.rows[-3:]:
                    row['people'][0]['joints'].setdefault(key, {}).update(change)
                self.assertIsNone(self.entry())
        self.rows = original
        self.rows[0]['people'][0]['joints']['left_ankle']['x'] = 200
        self.assertIsNone(self.entry())

    def test_no_transfer_through_a_cut_ambiguity_or_tracking_gap(self):
        row = self.rows[2]
        for obj, key, value in ((row, 'shot', 8), (row, 'excluded', True), (row, 'frame', 40),
                                (row['people'][0], 'ambiguous', True), (row['people'][0], 'box_source', 'interpolated'),
                                (self.pairs[82], 'lead', 51), (row, 'people', [])):
            with self.subTest(key=key):
                saved = obj.copy()
                obj[key] = value
                self.assertIsNone(self.entry())
                obj.clear()
                obj.update(saved)
        self.rows = self.rows[:-2]
        self.assertIsNone(self.entry())


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class PlantBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_landing_is_atomic_and_holds_one_real_vertex_without_rekeying_legs(self):
        self.run_blender('''
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from compile_shots import pose, load_actor
from contact_support import _links, _tip
from contact_solver import _geometry, _pose, audit_actor
from motion_fit import _references, _camera, _projection, _chain
from support_plant import fit_plant

scene.frame_end = 8
scene.render.resolution_x, scene.render.resolution_y = size = (1200, 720)
scene.camera.location = (0, -3.5, 1.2)
scene.camera.rotation_euler = (Vector((0, 0, .73)) - scene.camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera.data.lens = 34
floor = .12
shot = dict(start=1, end=8, support={'actor': {'ground_z': floor}})
geometry = _geometry(limbs)
refs = {j: r*1.72 for j, r in _references(load_actor(here / 'assets/基础模型.blend')[0]).items()}
center = np.mean(limbs['head'].bound_box, axis=0)
tip = _tip(limbs['forearm.R'])
rows, pairs, projected, poses, matrices = [], {}, {}, {}, {}
for f, inclination in enumerate((28, 35, 44, 54, 69, 87, 97, 97), 1):
    key_rotation(root, rotation((0, 0, 65)), f)
    pose(limbs, dict(pose={'torso': (inclination, 7, 23), 'head': (15, 0, 0),
        'upper_arm.R': (-inclination, 6, 0), 'forearm.R': (-12, 0, 0),
        'upper_arm.L': (-45, -12, 0), 'forearm.L': (-42, 0, 0),
        'thigh.R': (6, 24, 0), 'shin.R': (23, 0, 0),
        'thigh.L': (-28, -12, 0), 'shin.L': (30 + 7*f, 0, 0)}), f, f == 1)
    key(root, f, (-.28, 0, floor))
    scene.frame_set(f)
    p = _pose(limbs)
    poses[f] = {'actor': p}
    m = matrices[f] = _camera(scene, scene.camera, size)
    uv = _projection(m, p, refs, center)
    projected[f] = {'actor': uv}
    shoulder_y = (215, 245, 275, 290, 325, 370, 423, 423)[f-1]
    points = dict(right_shoulder=(615, shoulder_y), left_shoulder=(638, shoulder_y - 50),
                  right_elbow=(657, shoulder_y + 106), right_wrist=(691, shoulder_y + 185),
                  right_hip=(480, 370), right_ankle=(315, 615), left_ankle=(590, 575),
                  nose=(745, shoulder_y + 17))
    joints = {k: dict(x=x, y=y, confidence=.9, source='pose') for k, (x,y) in points.items()}
    rows.append(dict(frame=f, shot=3, people=[dict(id=14, joints=joints)]))
    pairs[f] = {'actor': 14}
links = _links(parts, objects, shot['support'])
motion = SimpleNamespace(shot_rows=rows, size=size, geometry={'actor': geometry}, links={'actor': links},
                         refs={'actor': refs}, centers={'actor': center}, changes=defaultdict(dict))
planted, occupied = {root.name: set()}, {}
def run():
    return fit_plant(motion, scene, shot, objects, {'actor': limbs}, poses, matrices, pairs, projected, planted, occupied)
original = {f: poses[f]['actor'].copy() for f in poses}
links.ground['source'] = 'mesh'
assert not run()
links.ground['source'] = 'explicit'
shot['handoffs'] = [dict(actor='actor')]
assert not run()
del shot['handoffs']
links.held[root] = 'L'
assert not run()
links.held.clear()
planted[root.name].add(6)
assert not run()
planted[root.name].clear()
occupied[5] = {('actor', 4)}
assert not run()
occupied.clear()
limbs['torso'].lock_rotation[0] = True
assert not run()
limbs['torso'].lock_rotation[0] = False
# Both feet bearing weight are a bend, even with an apparent low wrist.
poses[7]['actor'][1, 2, 3] = original[7][3, 2, 3] - .15
assert not run()
poses[7]['actor'] = original[7].copy()
# A blocked final frame cancels the entire proposed descent.
poses[8]['blocker'] = original[8].copy()
motion.geometry['blocker'] = geometry
assert not run() and not motion.changes and not occupied
assert all(np.array_equal(original[f], poses[f]['actor']) for f in poses)
del poses[8]['blocker']
assert run() == {root.name}, motion.changes
assert motion.changes[root.name] == {'plant_R': [5,6,7,8]}
assert not run()
assert not audit_actor(scene, parts, 4, 8)['contacts']
for f in poses:
    scene.frame_set(f)
    actual = _pose(limbs)
    assert np.allclose(actual, poses[f]['actor'], rtol=0., atol=2e-6)
    if f < 5:
        assert np.allclose(actual, original[f])
    assert np.allclose(actual[:4,:3,:3], original[f][:4,:3,:3], atol=2e-6)
    assert np.allclose(actual[:4,:2,3], original[f][:4,:2,3], atol=2e-6)
    lengths = lambda p: np.linalg.norm(np.diff(_chain(p, 6, tip), axis=0), axis=1)
    assert np.allclose(lengths(actual), lengths(original[f]), rtol=0., atol=2e-6)
    if f >= 7:
        mesh = limbs['forearm.R']
        lowest = min((mesh.matrix_world @ v.co for v in mesh.data.vertices), key=lambda p:p.z)
        assert 0 < lowest.z-floor < .001
        if f == 7:
            fixed = lowest
        else:
            assert (lowest-fixed).length < .0001
''')
