"""Synthetic observations of a one-hand inversion, foot landing and seated finish."""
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
    from film_worker.support_cartwheel import CHAINS, TAGS, _evidence, _pivot, transitions


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class CartwheelTests(unittest.TestCase):
    size = (1200, 720)
    fps = 30.

    def fixture(self, mirror=False):
        # The leading foot leaves after frame 41. The other foot returns at
        # 52, then the hip reaches wrist height at 55. Only one wrist is low.
        arm, leg = (6, 0) if mirror else (4, 2)
        sign = -1 if mirror else 1
        rows, pairs, projected, poses, matrices = [], {}, {}, {}, {}
        floor = .35
        for f in range(41, 59):
            t = np.clip((f - 42) / 13., 0., 1.)
            hip_y = np.interp(f, [41, 46, 52, 54, 55], [360., 290., 475., 545., 625.])
            shoulder = 600 + sign * (t - .5) * 120
            points = dict(zip(CHAINS[arm], [(shoulder, 480.), ((shoulder + 600) / 2, 560.),
                                             (600 + sign * (t - .5) * 18, 630.)]))
            points[CHAINS[arm - 4][0]] = (600 + sign * (t - .5) * 270, hip_y)
            points[CHAINS[10 - arm][0]] = (shoulder + sign * 90, 475.)
            points[CHAINS[10 - arm][2]] = (600 + sign * 180, 390.)
            joints = {k: dict(x=x, y=y, confidence=.9, source='pose') for k, (x, y) in points.items()}
            person = dict(id=12, joints=joints, detection_confidence=.91)
            rows.append(dict(frame=f, shot=3, people=[person]))
            pairs[f], projected[f] = {'dancer': 12}, {'dancer': points}
            matrices[f] = np.array([[400., 0., 0., 600.], [0., 400., 0., 630.], [0., 0., 0., 1.]])

            # Only the vertical extrema are needed for transition detection.
            pose = np.tile(np.eye(4), (len(TAGS), 1, 1))
            z = pose[:, 2, 3]
            z[:] = .55
            z[[0, 2, 8]] = np.interp(f, [41, 46, 52, 55], [.92, 1.1, .44, .12])
            z[1], z[3] = .32, .32
            if f == 41:
                z[3 - leg] = 0.
            elif f >= 52:
                z[leg + 1] = .002
            z[arm + 1] = .085 if 44 <= f <= 49 else .005
            z[11 - arm] = .36
            z += floor
            poses[f] = {'dancer': pose}

        shapes = [SimpleNamespace(vertices=np.zeros((1, 3))) for _ in TAGS]
        links = SimpleNamespace(ground=dict(source='explicit', z=floor), held={}, solids=[], shoes={})
        motion = SimpleNamespace(size=self.size, shot_rows=rows, links={'dancer': links},
                                 geometry={'dancer': (shapes, 1.)}, refs={'dancer': dict.fromkeys(CHAINS)})
        objects = {'dancer': SimpleNamespace(name='rig')}
        shot = dict(start=41, end=58)
        return motion, shot, objects, poses, matrices, pairs, projected, {'rig': set()}

    def evidence(self, data, arm=4):
        motion, _, _, _, _, pairs, projected, _ = data
        return _evidence(motion.shot_rows[1:], pairs, projected, 'dancer', arm, self.size, self.fps)

    def test_mirrored_turns_retain_wrist_and_identify_the_single_landing_foot(self):
        for mirror, hand, foot in ((False, 4, 2), (True, 6, 0)):
            with self.subTest(mirror=mirror):
                data = self.fixture(mirror)
                seat, wrists = self.evidence(data, hand)
                self.assertEqual(seat, 55)
                self.assertEqual(list(wrists), list(range(42, 59)))
                self.assertIsNone(self.evidence(data, 10 - hand))
                result = transitions(*data, self.fps)['dancer']
                self.assertEqual(result[:5], (hand, foot, 52, seat, wrists))
                self.assertIs(result[5], data[4])
                self.assertEqual(result[6], 12)

    def test_stop_at_a_cut_gap_ambiguous_track_or_anatomical_reversal(self):
        for case in ('cut', 'excluded', 'gap', 'unpaired', 'reassigned', 'duplicate', 'ambiguous',
                     'interpolated', 'reversed'):
            with self.subTest(case=case):
                data = self.fixture()
                rows, pairs = data[0].shot_rows, data[5]
                row = rows[6]
                person = row['people'][0]
                if case == 'cut':
                    row['shot'] += 1
                elif case == 'excluded':
                    row['excluded'] = True
                elif case == 'gap':
                    rows.pop(6)
                elif case == 'unpaired':
                    pairs.pop(row['frame'])
                elif case == 'reassigned':
                    pairs[row['frame']]['dancer'] = person['id'] = 99
                elif case == 'duplicate':
                    row['people'].append(deepcopy(person))
                elif case == 'ambiguous':
                    person['ambiguous'] = True
                elif case == 'interpolated':
                    person['box_source'] = 'interpolated'
                else:
                    p = person['joints']
                    p['left_shoulder'], p['right_shoulder'] = p['right_shoulder'], p['left_shoulder']
                self.assertIsNone(self.evidence(data))
                self.assertFalse(transitions(*data, self.fps))

    def test_only_a_brief_weak_wrist_inside_a_strong_hold_can_be_used(self):
        data = self.fixture()
        rows = data[0].shot_rows
        rows[6]['people'][0]['joints']['left_wrist']['confidence'] = .51
        rows[7]['people'][0]['joints'].pop('left_elbow')
        self.assertEqual(self.evidence(data)[0], 55)
        for i in (1, 6, -1):
            with self.subTest(index=i):
                changed = deepcopy(data)
                point = changed[0].shot_rows[i]['people'][0]['joints']['left_wrist']
                point['confidence'] = .44 if i == 6 else .51
                self.assertIsNone(self.evidence(changed))
        for row in rows[3:13]:
            row['people'][0]['joints']['left_wrist']['confidence'] = .5
        self.assertIsNone(self.evidence(data))

    def test_require_inversion_one_low_wrist_and_a_continuous_seated_tail(self):
        for i, name, fields in ((1, 'left_hip', dict(y=490.)), (7, 'left_wrist', dict(y=540.)),
                                (7, 'left_wrist', dict(x=870.)), (7, 'right_wrist', dict(y=635.)),
                                (8, 'left_hip', dict(y=625.)), (-1, 'left_hip', dict(y=500.))):
            with self.subTest(index=i, joint=name, change=fields):
                data = self.fixture()
                data[0].shot_rows[i]['people'][0]['joints'][name].update(fields)
                self.assertIsNone(self.evidence(data))
        data = self.fixture()
        for row in data[0].shot_rows[-4:]:
            row['people'][0]['joints']['left_hip']['y'] = 510.
        self.assertFalse(transitions(*data, self.fps))

    def test_explicit_ground_and_free_actor_are_required(self):
        for key, value in (('ground', dict(source='mesh', z=.35)), ('ground', dict(source='disabled')),
                           ('shoes', {'R': 'shoe'}), ('held', {'bag': 'L'}), ('solids', ['box'])):
            with self.subTest(link=key):
                data = self.fixture()
                setattr(data[0].links['dancer'], key, value)
                self.assertFalse(transitions(*data, self.fps))
        for key, item in (('reaches', dict(actor='other', target='dancer')),
                          ('reaches', dict(actor='dancer', target='other')), ('handoffs', dict(actor='dancer'))):
            data = self.fixture()
            data[1][key] = [item]
            self.assertFalse(transitions(*data, self.fps))
        for f in (41, 49, 58):
            data = self.fixture()
            data[7]['rig'].add(f)
            self.assertFalse(transitions(*data, self.fps))
        data = self.fixture()
        data[0].refs['dancer'].pop(2)
        self.assertFalse(transitions(*data, self.fps))

    def test_missing_pose_bad_takeoff_double_landing_and_already_supported_turn(self):
        for f in (41, 48, 58):
            data = self.fixture()
            data[3].pop(f)
            self.assertFalse(transitions(*data, self.fps))
        for f, parts, height in ((41, [1], .2), (42, [0, 2], .55), (42, [5], .23), (42, [7], .09),
                                 (44, [3], .025), (53, [1], .01), (54, [3], .22),
                                 (58, [0, 2, 8], .6), (58, [0, 2, 8], 0.)):
            with self.subTest(frame=f, parts=parts, height=height):
                data = self.fixture()
                data[3][f]['dancer'][parts, 2, 3] = .35 + height
                self.assertFalse(transitions(*data, self.fps))
        for frames, part, height in ((range(42, 52), 5, .002), (range(52, 59), 3, .3)):
            data = self.fixture()
            for f in frames:
                data[3][f]['dancer'][part, 2, 3] = .35 + height
            self.assertFalse(transitions(*data, self.fps))

    def test_pivot_limits_drift_and_rejects_singular_or_divergent_rays(self):
        data = self.fixture()
        matrices = data[4]
        ref, tip = np.array([0., 0., -.25]), np.array([0., 0., -.31])
        wrists = {f: (600 + dx, 630.) for f, dx in enumerate((-60., -2., 0., 2., 60.), 42)}
        goals = _pivot(matrices, wrists, ref, tip, .35, 1.)
        self.assertEqual(goals.keys(), wrists.keys())
        np.testing.assert_allclose(goals[43], [-.005, 0.], atol=1e-9)
        np.testing.assert_allclose(goals[42], -goals[46], atol=1e-9)
        self.assertTrue(.005 < goals[46][0] < .06)
        self.assertIsNone(_pivot(matrices, {**wrists, 46: (990., 630.)}, ref, tip, .35, 1.))
        matrices[44] = np.zeros((3, 4))
        self.assertIsNone(_pivot(matrices, wrists, ref, tip, .35, 1.))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class CartwheelBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_ground_curve_between_keys_and_exact_rollback(self):
        self.run_blender('''
import numpy as np
from contact_solver import _geometry, _pose
from support_cartwheel import _bridge, _low, _root_keys, _verify, rollback
from support_handoff import _curves

shapes, scale = _geometry(limbs)
floor = .21
before, keys = {}, {}
for f, angle in [(3, -20), (4, -20), (5, -42)]:
    key_rotation(limbs['thigh.L'], rotation((angle, -12, 0)), f)
    key_rotation(limbs['shin.L'], rotation((48, 0, 0)), f)
    key_rotation(limbs['thigh.R'], rotation((-79, 35, 0)), f)
    key(root, f, (.1, .2, .33))
    scene.frame_set(f)
    gap = _low(_pose(limbs), shapes, floor).min()
    key(root, f, (.1, .2, .33 - gap + (.0005 if f == 3 else .09)))
    scene.frame_set(f)
    before[f] = _pose(limbs)
    if f > 3:
        keys[f] = before[f].copy()
        keys[f][:, 2, 3] -= .0895
for ob in parts.values():
    for curve in _curves(ob):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
curves = [c for c in _curves(root) if c.data_path == 'location']
height = next(c for c in curves if c.array_index == 2)
def snapshot():
    return [[tuple(k.co) for k in c.keyframe_points] for c in curves]

original = snapshot()
saved = {}
_root_keys(curves, before, keys, saved)
assert _bridge(scene, limbs, shapes, floor, scale, height, saved, 4, 5)
assert any(k.co.x % 1 for k in height.keyframe_points)
for i in range(65):
    scene.frame_set(4 + i // 64, subframe=i % 64 / 64)
    gap = _low(_pose(limbs), shapes, floor).min()
    assert 0 < gap < .002, (i, gap)
# A grounded foot does not establish a hand plant.
assert not _verify(scene, {'actor': limbs}, 'actor', {'actor': (shapes, scale)}, floor, 4, 5, 4, 0, 4, 5)
rollback(saved)
assert not saved and snapshot() == original
for f in before:
    scene.frame_set(f)
    np.testing.assert_allclose(_pose(limbs), before[f], atol=1e-6)
''')
