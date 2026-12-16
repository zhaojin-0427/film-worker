"""A single lifted foot needs independent joint and contour evidence."""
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
    from film_worker.support_pair_lift import _observations, _sole


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class PairLiftTests(unittest.TestCase):
    def make(self, reverse=False):
        rows, matrices, paired = [], {}, {}
        for f, (lower, upper) in enumerate(((81, 80), (76, 61), (76, 61), (67, 48)), 41):
            gray = np.full((100, 160), 160, dtype=np.uint8)
            joints = {}
            for side, x, y in zip(('left', 'right'), (80, 78), (lower, upper) if not reverse else (upper, lower)):
                gray[y:y + 7, x-2:x+3] = 40
                for tag, dx, dy in (('ankle', 0, 0), ('knee', 5, -15)):
                    joints[f'{side}_{tag}'] = dict(source='pose', x=6*x+dx, y=6*(y+dy), confidence=.82)
            states = dict.fromkeys(('left_ankle', 'right_ankle'), 'raised_candidate')
            person = dict(id=77, detection_confidence=.8, joints=joints, foot_state=states)
            rows.append(dict(frame=f, shot=3, people=[person], luma=gray, repeat_previous=f == 43))
            paired[f] = {'dancer':77}
            matrices[f] = np.eye(3, 4)
        return SimpleNamespace(shot_rows=rows, size=(960, 600), extension_context=(matrices, paired, set(), {}, {}))

    def test_detects_anatomical_side_and_silhouette_in_both_polarities(self):
        for reverse in (False, True):
            motion = self.make(reverse)
            if reverse:
                for row in motion.shot_rows:
                    row['luma'] = 255 - row['luma']
            side, split, guides, holds = _observations(motion, range(41, 45), 'dancer')
            self.assertEqual(side, 2 if reverse else 0)
            self.assertEqual(set(split), {42, 43, 44})
            self.assertEqual(holds, {43})
            self.assertEqual(guides[44][1][side // 2], 74*6)
            self.assertEqual(guides[44][1][1 - side // 2], 55*6)

    def test_no_inference_from_edges_or_open_ended_strips(self):
        gray = np.zeros((100, 160), dtype=np.uint8)
        gray[68:, 76:83] = 150
        for x, y in ((0, 68), (80, 95), (80, 68), (80, 40)):
            self.assertIsNone(_sole(gray, (160, 100), np.array([x, y])))

    def test_abstains_on_ambiguous_unpaired_and_reserved_legs(self):
        for change in (
            lambda row, p, ctx: row.update(excluded=True),
            lambda row, p, ctx: row.update(shot=4),
            lambda row, p, ctx: row['luma'].fill(0),
            lambda row, p, ctx: p.update(ambiguous=True),
            lambda row, p, ctx: p['foot_state'].update(right_ankle='support_candidate'),
            lambda row, p, ctx: p['joints']['left_knee'].update(source='interpolated'),
            lambda row, p, ctx: ctx[1][43].update(dancer=78),
            lambda row, p, ctx: ctx[1][43].update(bystander=77),
            lambda row, p, ctx: ctx[2].add(('dancer', 2)),
            lambda row, p, ctx: ctx[3].update({43:{('dancer', 0)}}),
        ):
            motion = self.make()
            row = motion.shot_rows[2]
            change(row, row['people'][0], motion.extension_context)
            self.assertIsNone(_observations(motion, range(41, 45), 'dancer'))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class PairLiftBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_root_and_arms_stay_fixed_and_an_unsafe_write_is_rolled_back(self):
        self.run_blender('''
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from compile_shots import pose
from contact_math import contacts
from contact_solver import _curves, _geometry, _pose
from contact_support import _links
from motion_fit import _chain, _pixels
from support_pair_lift import fit_pair_lift, _project

frames = range(5, 10)
shot = dict(start=1, end=9, reaches=[dict(actor='peer', target='actor', part='shoulder', end=4)])
geometry = _geometry(limbs)
links = _links(parts, objects, {'actor':dict(ground_z=0.)})
refs = {j:np.array([0., .04, -.40]) for j in (0, 2)}
matrix = np.array([[300.,0.,0.,480.], [0.,0.,-300.,600.], [0.,0.,0.,1.]])
motion = SimpleNamespace(geometry={'actor':geometry}, refs={'actor':refs}, links={'actor':links}, size=(960,600),
                         changes={'actor':dict(inferred_pull=list(frames))}, extension_context=(dict.fromkeys(frames,matrix),))
for f in range(1,10):
    key(root, f, (0,0,.35 if f < 8 else .48))
    pose(limbs, dict(pose={'upper_arm.L':(0,-20,0), 'upper_arm.R':(0,20,0),
                           'thigh.L':(-35,0,0), 'shin.L':(76,0,0),
                           'thigh.R':(-36,0,0), 'shin.R':(74,0,0)}), f, True)
for limb in limbs.values():
    for curve in _curves(limb):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
guides = {}
for f in frames:
    scene.frame_set(f)
    p = _pose(limbs)
    points = np.array([_pixels(matrix, _chain(p, j, refs[j])[1:]) for j in (0, 2)])
    hip = _pixels(matrix, p[0,:3,3])
    points[0] = hip + [[0,132],[0,255]]
    low = hip[1] + 274.
    guides[f] = points, np.array([low, points[1,1,1]+25.])
guidance = (0, [6,7,8,9], guides, {7,9})
planted = {'actor':set()}
def run():
    scene.frame_set(3, subframe=.25)
    with patch('support_pair_lift._observations',return_value=guidance):
        result = fit_pair_lift(motion,scene,shot,objects,{'actor':limbs},planted)
    assert scene.frame_current == 3 and scene.frame_subframe == .25
    return result
def sample():
    values = []
    for tick in range(3*24,9*24+1):
        scene.frame_set(tick//24, subframe=tick%24/24)
        values.append(_pose(limbs))
    return np.stack(values)

before = sample()
planted['actor'].add(4)
assert not run()
planted['actor'].clear()
limbs['shin.R'].lock_rotation[2] = True
assert not run()
limbs['shin.R'].lock_rotation[2] = False
with patch('support_pair_lift._verify', return_value=False) as veto:
    assert not run() and veto.called
np.testing.assert_array_equal(sample(), before)
assert run() == {'actor':list(frames)}
after = sample()
np.testing.assert_array_equal(after[:25], before[:25])
np.testing.assert_array_equal(after[:,4:], before[:,4:])
np.testing.assert_allclose(after[-1], after[-25], atol=1e-6)
for p in after:
    assert not contacts(geometry[0], p)
_, bottoms, ground = _project(matrix, np.stack([before[-1,1],after[-1,1]]), refs[0], geometry[0][1].vertices)
assert bottoms[1] > bottoms[0] + 20 and ground.min() > 0, (bottoms,ground)
assert not run()
''')
