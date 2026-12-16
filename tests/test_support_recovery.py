"""Screen-space recovery evidence and the actual L3 upper-body bake."""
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
    from film_worker.support_recovery import _entry, _held_pose, _tail


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class RecoveryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.pairs, self.projected = [], {}, {}
        for i in range(8):
            f = 101 + i
            low = i < 4
            pts = dict(left_hip=(580, 510), right_hip=(460, 520), left_shoulder=(610, 340 if low else 250),
                       right_shoulder=(430, 340 if low else 245), nose=(500, 350 if low else 200),
                       left_elbow=(695, 365 if low else 285), left_wrist=(680, 482) if low else (600, 340))
            top = 250 if low else 97
            joints = {k: dict(x=x, y=y, confidence=.8, source='pose') for k, (x, y) in pts.items()}
            person = dict(id=71, detection_confidence=.82, box=(300, top, 729, 759), joints=joints)
            self.rows.append(dict(frame=f, shot=3, people=[person] if i else []))
            self.pairs[f] = {'runner': 71} if i > 3 else {}
            self.projected[f] = {'runner': dict(pts, nose=(515, 180))}
        self.projected[101]['runner'].update(left_shoulder=(600, 640), right_shoulder=(520, 620), left_ankle=(298, 94))

    def entry(self):
        return _entry(self.rows, self.pairs, self.projected, 'runner', (1024, 768), 25.)

    def test_allow_only_the_same_fitted_arm_on_a_matching_pose_and_camera(self):
        poses = {f: {'runner': np.tile(np.eye(4), (10, 1, 1))} for f in (102, 103)}
        matrices = {f: np.eye(3, 4) for f in poses}
        fitted = {'left_wrist': [102, 103]}

        def held(changes=fitted):
            return _held_pose('runner', 103, poses, matrices, self.projected, changes)

        self.assertTrue(held({}))
        current = poses[103]['runner']
        current[5, 0, 3] = .1
        self.assertTrue(held())
        self.assertFalse(held({'right_wrist': [102, 103]}))
        self.assertFalse(held({'left_wrist': [103]}))
        for k in (0, 4, 6, 7, 8, 9):
            current[k, 1, 3] = .02
            self.assertFalse(held(), k)
            current[k, 1, 3] = 0
        matrices[103][0, 3] = 1
        self.assertFalse(held())
        matrices[103][0, 3] = 0
        self.projected[103]['runner']['left_elbow'] = (695, 364)
        self.assertFalse(held())
        del self.projected[103]['runner']['left_elbow']
        self.assertFalse(held())

    def test_close_pelvis_and_two_normal_matches_confirm_a_short_gap(self):
        goals, side = self.entry()
        self.assertEqual(side, 4)
        self.assertEqual(list(goals), list(range(102, 109)))
        for row in self.rows:
            for p in row['people']:
                p['joints'] = {k.replace('right_', 'swap_').replace('left_', 'right_').replace('swap_', 'left_'):
                               dict(v, x=1024 - v['x']) for k, v in p['joints'].items()}
        self.assertEqual(self.entry()[1], 6)

    def test_do_not_override_an_existing_match_or_another_actor_at_the_hip(self):
        self.pairs[103]['runner'] = 87
        self.assertIsNone(self.entry())
        self.pairs[103] = {'extra': 71}
        self.assertIsNone(self.entry())
        self.pairs[103].clear()
        self.projected[103]['extra'] = dict(left_hip=(567, 499), right_hip=(430, 509))
        self.assertIsNone(self.entry())

    def test_reject_non_inversion_untrusted_data_and_normal_drafts(self):
        rows = deepcopy(self.rows)
        for key, value in [('excluded', True), ('shot', 8), ('frame', 9), ('people', [])]:
            self.rows = deepcopy(rows)
            self.rows[2][key] = value
            self.assertIsNone(self.entry(), key)
        for key, value in [('ambiguous', True), ('box_source', 'interpolated'), ('detection_confidence', .44)]:
            self.rows = deepcopy(rows)
            self.rows[2]['people'][0][key] = value
            self.assertIsNone(self.entry(), key)
        self.rows = deepcopy(rows)
        self.rows[2]['people'][0]['joints']['left_wrist']['source'] = 'prediction'
        self.assertIsNone(self.entry())
        self.rows = rows
        ankle = self.projected[101]['runner'].pop('left_ankle')
        self.assertIsNone(self.entry())
        self.projected[101]['runner']['left_ankle'] = ankle
        for f in range(102, 105):
            self.projected[f]['runner']['nose'] = (505, 350)
        self.assertIsNone(self.entry())

    def test_stop_before_new_support_and_do_not_resume_after_it(self):
        self.rows[-2]['people'][0]['joints']['left_wrist']['y'] = 725
        self.assertEqual(list(self.entry()[0]), list(range(102, 107)))
        self.rows[3]['people'][0]['joints']['right_wrist'] = dict(x=380, y=611, confidence=.8, source='pose')
        self.assertIsNone(self.entry())

    def test_no_fold_without_repeated_inward_wrists(self):
        for row in self.rows[1:]:
            row['people'][0]['joints']['left_wrist']['x'] = 710
        self.assertIsNone(self.entry())

    def test_hidden_wrists_only_carry_into_a_short_confirmed_back_turn(self):
        def tail():
            return _tail(self.rows, self.pairs, self.projected, 'runner', (1024, 768), 106)

        for row in self.rows[-2:]:
            person = row['people'][0]
            person['box'] = (370, 65, 690, 766)
            points = person['joints']
            del points['left_wrist']
            points['left_shoulder']['x'] = 460
            points['right_shoulder']['x'] = 575
        self.assertFalse(tail())
        for f in (107, 108):
            self.projected[f]['runner'].update(left_shoulder=(465, 249), right_shoulder=(580, 234))
        self.assertEqual(tail(), {107: (370, 690), 108: (370, 690)})
        self.rows[-1]['shot'] = 4
        self.assertFalse(tail())
        self.rows[-1]['shot'] = 3
        self.rows[-1]['people'][0]['joints']['right_wrist'] = dict(x=665, y=505, confidence=.73, source='pose')
        self.assertFalse(tail())


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class RecoveryBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_guard_contacts_locked_limbs_and_preserve_the_lower_body(self):
        self.run_blender('''
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from compile_shots import pose, load_actor
from contact_support import _links
from contact_solver import _geometry, _pose, audit_actor
from motion_fit import _references, _camera, _projection
from support_recovery import fit_recovery

scene.frame_end = 9
scene.render.resolution_x, scene.render.resolution_y = size = (1200, 720)
scene.camera.location = (0, -2.6, 1.05)
scene.camera.rotation_euler = (Vector((0, 0, 1.15)) - scene.camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera.data.lens = 36
shot = dict(start=1, end=9, support={'actor': {'ground_z': 0}})
geometry = _geometry(limbs)
refs = {j: r*1.72 for j, r in _references(load_actor(here / 'assets/基础模型.blend')[0]).items()}
center = np.mean(limbs['head'].bound_box, axis=0)
rows, pairs, projected, poses, matrices = [], {}, {}, {}, {}
for f in range(1, 10):
    key(root, f, (0, 0, 0))
    key_rotation(root, rotation((0, 0, 0)), f)
    pose(limbs, dict(pose={'torso': (22 if f < 5 else 5, 0, 0), 'upper_arm.L': (0, -60, 0),
        'upper_arm.R': (0, 59, 0), 'forearm.L': (-37, 0, 0), 'forearm.R': (-44, 0, 0)}), f, True)
    scene.frame_set(f)
    original = _pose(limbs)
    poses[f] = {'actor': original}
    matrix = matrices[f] = _camera(scene, scene.camera, size)
    projected[f] = {'actor': _projection(matrix, original, refs, center)}
    low = f < 5
    points = dict(nose=(600, 316 if low else 160), left_hip=(640, 470), right_hip=(560, 470),
                  left_shoulder=(694, 301 if low else 186), right_shoulder=(506, 313 if low else 193),
                  left_elbow=(755, 343 if low else 255), left_wrist=(749, 452) if low else (681, 294))
    person = dict(id=83, box=[395, 220 if low else 88, 810, 718], detection_confidence=.91,
                  joints={k:dict(x=x,y=y,confidence=.87,source='pose') for k,(x,y) in points.items()})
    if f == 6:
        person['joints']['left_wrist']['x'] += 40
    if f == 7:
        person['joints']['left_wrist']['x'] -= 40
    rows.append(dict(frame=f, shot=8, people=[person] if 1<f<9 else [], repeat_previous=f == 6))
    pairs[f] = {'actor': 83} if 5<=f<9 else {}
projected[1]['actor'].update(left_shoulder=(635, 590), right_shoulder=(553, 610), left_ankle=(321, 180))
links = _links(parts, objects, shot['support'])
motion = SimpleNamespace(shot_rows=rows, size=size, geometry={'actor': geometry}, links={'actor': links},
                         refs={'actor': refs}, centers={'actor': center}, changes=defaultdict(dict))
planted, occupied = {root.name: set()}, {}
def run():
    return fit_recovery(motion, scene, shot, objects, {'actor': limbs}, poses, matrices, pairs,
                        projected, planted, occupied)
old = {f: p['actor'].copy() for f,p in poses.items()}
for field, row in [('handoffs',dict(actor='actor')), ('reaches',dict(actor='other',target='actor'))]:
    shot[field] = [row]
    assert not run()
    del shot[field]
occupied[5] = {('actor',6)}
assert not run()
occupied.clear()
planted[root.name].add(4)
assert not run()
planted[root.name].clear()
limbs['torso'].lock_rotation[0] = True
assert not run()
limbs['torso'].lock_rotation[0] = False
poses[6]['actor'][5,2,3] = .01
assert not run()
poses[6]['actor'] = old[6].copy()
motion.geometry['other'] = geometry
poses[6]['other'] = old[6].copy()
assert not run()
del poses[6]['other']
assert not motion.changes
assert run() == {root.name}
assert motion.changes[root.name]['recovery'] == list(range(2, 9))
assert np.array_equal(poses[5]['actor'], poses[6]['actor'])
assert not np.shares_memory(poses[5]['actor'], poses[6]['actor'])
assert not np.allclose(poses[6]['actor'], poses[7]['actor'], atol=1e-4)
assert not audit_actor(scene, parts, 2, 8)['contacts']
for f in range(1, 10):
    scene.frame_set(f)
    p = _pose(limbs)
    assert np.allclose(poses[f]['actor'], p, atol=1e-5), f
    assert np.allclose(p[:4], old[f][:4], atol=1e-6)
    if f in (1,9):
        assert np.allclose(p, old[f], atol=1e-6)
    if 2 <= f < 5:
        before = projected[f]['actor']
        after = _projection(matrices[f], p, refs, center)
        assert after['nose'][1] > before['nose'][1] + 70, (before, after)
        assert after['left_wrist'][0] < before['left_wrist'][0] - 30, (before, after)
''')
