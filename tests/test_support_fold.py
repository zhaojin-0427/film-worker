"""A missed leg during an inverted landing needs independent source evidence."""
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
    from film_worker.support_fold import _runs


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class FoldEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.pairs, self.projected = [], {}, {}
        self.size = (1200, 750)
        y, x = np.indices((100, 160))
        offset = np.stack(((x + .5) * 7.5 - 600, (y + .5) * 7.5 - 465), axis=2)
        axis = np.array([-240, -240])
        along = (offset @ axis) / (axis @ axis)
        lateral = abs(offset @ [-axis[1], axis[0]]) / (axis @ axis)
        for i, length in enumerate((1., .5, 0., 0., 0.)):
            f = i + 71
            grey = np.where((along > 0) & (along < length) & (lateral < .09), 127, 42).astype('uint8')
            person = dict(id=64, detection_confidence=.85, joints={
                k:dict(source='pose', x=509, y=v, confidence=.8) for k, v in [('nose', 290), ('left_knee', 584)]})
            self.rows.append(dict(frame=f, shot=4, people=[person] if i else [], luma=grey, repeat_previous=i in (0,3)))
            self.pairs[f] = {'friend': 64} if i else {}
            ankle = [(360, 225), (346, 539), (402, 667), (402, 667), (599, 840)][i]
            self.projected[f] = {'performer':dict(nose=(900, 630 if not i else 550), left_hip=(600, 465),
                                                 left_knee=(640, 626), left_ankle=ankle)}

    def run_fold(self, j=0):
        return list(_runs(self.rows, self.pairs, self.projected, 'performer', j, self.size))

    def test_only_the_airborne_side_and_only_the_short_transition(self):
        (frames, other, short, down), = self.run_fold()
        self.assertEqual(list(frames), [72, 73, 74])
        self.assertEqual(other, 'friend')
        self.assertLess(short[0,1], 420)
        self.assertGreater(down[1,1], 750)
        self.assertFalse(self.run_fold(2))
        for row in self.rows:
            row['luma'] = row['luma'][:, ::-1]
            for person in row['people']:
                for point in person['joints'].values():
                    point['x'] = 1200 - point['x']
            cast = self.projected[row['frame']]
            cast['performer'] = {k.replace('left_', 'right_'): (1200-x,y) for k,(x,y) in cast['performer'].items()}
        self.assertEqual(self.run_fold(2)[0][0], frames)

    def test_high_hold_blank_background_and_missing_plane_are_not_a_fold(self):
        rows = deepcopy(self.rows)
        for idx, value in [(1, rows[0]['luma']), (2, rows[1]['luma']), (1, rows[2]['luma']), (0, None)]:
            self.rows = deepcopy(rows)
            self.rows[idx]['luma'] = value
            self.assertFalse(self.run_fold())
        for row in self.rows:
            row['luma'] = np.full((100,160), 147, dtype='uint8')
        self.assertFalse(self.run_fold())

    def test_no_release_on_cut_weak_reappearance_or_identified_foreground(self):
        rows = deepcopy(self.rows)
        for i, key, value in [(1,'shot',5), (1,'excluded',True), (3,'repeat_previous',False),
                              (1,'people',[]), (2,'people',[]), (2,'frame',63)]:
            self.rows = deepcopy(rows)
            self.rows[i][key] = value
            self.assertFalse(self.run_fold(), key)
        self.rows = deepcopy(rows)
        self.rows[1]['people'][0]['ambiguous'] = True
        self.assertFalse(self.run_fold())
        self.rows = rows
        self.pairs[73]['performer'] = 84
        self.assertFalse(self.run_fold())
        self.pairs[73].pop('performer')
        self.pairs[73]['friend'] = 95
        self.assertFalse(self.run_fold())

    def test_keep_a_high_or_already_folded_leg_and_require_a_landing(self):
        for f, xy in [(72, (380, 285)), (72, (585, 621)), (75, (300, 800)), (75, (609, 546))]:
            pts = self.projected[f]['performer']
            old = pts['left_ankle']
            pts['left_ankle'] = xy
            self.assertFalse(self.run_fold(), xy)
            pts['left_ankle'] = old


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class FoldBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_bake_only_the_free_leg_and_keep_its_repeat_and_guards(self):
        self.run_blender('''
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from compile_shots import pose, load_actor
from contact_support import _links
from contact_solver import _geometry, _pose, audit_actor
from motion_fit import _references, _camera, _chain, _pixels
from support_fold import fit_fold

scene.frame_end = 6
scene.render.resolution_x, scene.render.resolution_y = size = (1200, 720)
scene.camera.location = (0, -2.4, 1.1)
scene.camera.rotation_euler = (Vector((0, 0, 1.18)) - scene.camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera.data.lens = 35
shot = dict(start=1, end=6, support={'actor': {'ground_z': 0}})
geometry = _geometry(limbs)
refs = {j: r*1.72 for j, r in _references(load_actor(here / 'assets/基础模型.blend')[0]).items()}
poses, matrices = {}, {}
for f in range(1, 7):
    key(root, f, (0, 0, .18))
    key_rotation(root, rotation((0, -18, 175)), f)
    pose(limbs, dict(pose={'torso': (20, -65, 0), 'thigh.L': (-22, -55, 0), 'shin.L': (30,0,0),
                           'thigh.R': (-34, 44, 0), 'shin.R': (46, 0, 0),
                           'upper_arm.L': (-24, -56, 0), 'upper_arm.R': (28, 70, 0)}), f, True)
    scene.frame_set(f)
    p = _pose(limbs)
    behind = p.copy()
    behind[:,1,3] += 2.
    poses[f] = {'actor':p, 'rear':behind}
    matrices[f] = _camera(scene, scene.camera, size)
links = _links(parts, objects, shot['support'])
motion = SimpleNamespace(shot_rows=[], size=size, geometry={'actor': geometry, 'rear':geometry}, links={'actor': links},
                         refs={'actor': refs}, changes=defaultdict(lambda:defaultdict(list)))
planted, occupied = {root.name: set()}, {}
old = {f: p['actor'].copy() for f,p in poses.items()}
hip = _pixels(matrices[2], old[2][0,:3,3])
window = (range(2,5), 'rear', hip + [[-92,-120],[-67,-68]], hip + [[35,115],[-18,225]])
def run():
    with patch('support_fold._runs', side_effect=lambda *args: [window] if args[4] == 0 else []):
        return fit_fold(motion, scene, shot, objects, {'actor':limbs}, poses, matrices, {}, {}, planted, occupied)
occupied[3] = {('actor',0)}
assert not run()
occupied.clear()
limbs['shin.L'].lock_rotation[0] = True
assert not run()
limbs['shin.L'].lock_rotation[0] = False
planted[root.name].add(1)
assert not run()
planted[root.name].clear()
poses[3]['actor'][1,2,3] = .1
assert not run()
poses[3]['actor'] = old[3].copy()
poses[4]['rear'][:,1,3] -= 2.
assert not run()
poses[4]['rear'][:,1,3] += 2.
assert not motion.changes
assert run() == {root.name}
assert motion.changes[root.name]['fold_L'] == [2,3,4]
assert not audit_actor(scene, parts, 2, 4)['contacts']
for f in range(1,7):
    scene.frame_set(f)
    p = _pose(limbs)
    assert np.allclose(p, poses[f]['actor'], atol=1e-5), f
    assert np.allclose(p[2:], old[f][2:], atol=1e-6), f
    if f in (1,5,6):
        assert np.allclose(p, old[f], atol=1e-6), f
    if f == 4:
        assert np.allclose(p, poses[3]['actor'], atol=1e-6)
    if 2 <= f <= 4:
        new = _pixels(matrices[f], _chain(p,0,refs[0]))
        assert new[2,0] > hip[0] - 110, new
        assert (new[1,1] < hip[1]) == (f == 2), new
''')
