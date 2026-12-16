"""Sparse actor posture, repeated camera keys and source evidence must agree."""
import copy
import os
import unittest
from unittest.mock import patch

from film_worker.support_hold import (_camera_runs, actor_holds, camera_holds, hold_pose_keys, lock_repeats,
                                      rotation_tails, source_holds)

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture


def samples():
    camera = [dict(f=1, eye=[1, -5, 1], aim=[0, 0, 1]), dict(f=2, eye=[0, -5, 1], roll=1),
              dict(f=4, eye=[0, -5, 1]), dict(f=5, eye=[-1, -5, 1])]
    rows = []
    for f, dx in enumerate((None, 15, .002, -.005, 8), 1):
        joints = {side + '_' + joint: dict(x=x, y=y, confidence=.8, source='pose')
                  for side, x in [('left', 460), ('right', 550)]
                  for joint, y in [('shoulder', 200), ('elbow', 270), ('wrist', 310), ('hip', 350), ('knee', 420)]}
        rows.append(dict(frame=f, shot=1, camera_shift=[dx, 0] if dx is not None else None,
                         people=[dict(id=7, joints=joints)]))
    return camera, rows, (1280, 720)


def compact_tail():
    camera, rows, size = samples()
    camera[2:3] = [dict(camera[1], f=f) for f in (3, 4)]
    for row in rows:
        row['repeat_previous'] = row['frame'] == 3
    # The decoded middle frame has a jittery detector. Compare the tail to the onset.
    rows[2]['people'][0]['joints']['left_wrist']['x'] += 6
    rows[3]['people'][0]['joints']['left_wrist']['x'] += 3.5
    track = {f: dict(f=f, uv=[.4, .5], depth=5, pose={}) for f in range(2, 6)}
    track[2].update(rot=[0, 0, 5], pose={'torso': [15, 0, 0]})
    return track, camera, rows, size


class HoldTests(unittest.TestCase):
    def test_source_repeats_override_jitter_and_stop_at_actual_motion_or_a_cut(self):
        rows = [dict(frame=f, shot=1 if f <= 6 else 2, people=[], repeat_previous=f not in (1, 5, 9))
                for f in range(1, 11)]
        self.assertEqual(source_holds(rows, 1, 10), {2: 1, 3: 1, 4: 1, 6: 5, 8: 7, 10: 9})
        self.assertEqual(source_holds(rows, 3, 8), {4: 3, 6: 5, 8: 7})
        self.assertIsNone(source_holds(samples()[1], 1, 5))
        for flag in (False, None, 1, 'true'):
            rows[3]['repeat_previous'] = flag
            self.assertEqual(source_holds(rows, 3, 4), {})

    def test_only_protect_verified_frames_inside_a_sparse_root_hold(self):
        key = dict(uv=[.3, .4], depth=3, anchor=.5, rot=[10, 20, 30])
        start = dict(key, f=11, pose={'torso': [15, 0, 0]})
        end = dict(key, f=13)
        entries = [(11, start), (13, end)]
        self.assertEqual(actor_holds(entries, {13: 12}), {12: 13})
        self.assertEqual(actor_holds(entries, {12: 11, 13: 11}), {11: 13})
        self.assertEqual(actor_holds(entries, {}), {})
        for edit in (dict(anchor=.52), dict(rot=[10, 20, 31]), dict(pose={}), dict(preset='sit')):
            self.assertFalse(actor_holds([(11, start), (13, dict(end, **edit))], {13: 12}))
        self.assertFalse(actor_holds([(11, start), (12, dict(f=12, pose={'head': [3, 2, 1]})),
                                      (13, end)], {13: 12}))

    def test_empty_pose_without_rotation_requires_matching_position_and_decoded_repeats(self):
        for position, posture in [(dict(at=[1, 2, 0]), dict(preset='sit')),
                                  (dict(uv=[.4, .5], depth=5, anchor=.5), dict(pose={'torso': [15, 0, 0]}))]:
            start = dict(position, f=2, rot=[0, 0, 20], **posture)
            end = dict(position, f=5, pose={})
            entries = [(2, start), (5, end)]
            self.assertEqual(actor_holds(entries, {4: 3, 5: 3}), {3: 5})
            self.assertFalse(actor_holds(entries, {4: 3}))
            self.assertEqual(list(hold_pose_keys(entries, {2: 5})), entries)
            self.assertFalse(actor_holds([(2, dict(position, f=2)), (5, end)], {5: 2}))
            moved = dict(at=[1, 2, .01]) if 'at' in position else dict(uv=[.4, .51])
            for change in (moved, dict(anchor=.6), dict(depth=4), dict(rot=start['rot']),
                           dict(preset='sit'), dict(pose={'torso': [30, 0, 0]})):
                with self.subTest(position=position, change=change):
                    self.assertFalse(actor_holds([(2, start), (5, dict(end, **change))], {5: 2}))

    def test_extend_only_the_second_empty_key_and_only_for_rotations(self):
        track, camera, rows, size = compact_tail()
        entries = list(track.items())
        holds = actor_holds(entries, source_holds(rows, 1, 5))
        self.assertEqual(rotation_tails(entries, holds, camera, rows, size), {2: 4})
        self.assertEqual(holds, {2: 3})
        self.assertEqual(source_holds(rows, 1, 5), {3: 2})
        self.assertFalse(rotation_tails(entries, holds, camera, rows, (640, 360)))
        for f in (3, 4):
            for change in (dict(rot=track[2]['rot']), dict(preset='stand'), dict(pose={'head': [0, 1, 0]}),
                           dict(uv=[.401, .5]), dict(depth=4), dict(anchor=.1)):
                with self.subTest(frame=f, change=change):
                    altered = [(n, dict(k, **change) if f == n else k) for n, k in entries]
                    self.assertFalse(rotation_tails(altered, holds, camera, rows, size))

    def test_one_frame_tail_needs_a_decoded_pair_three_matching_views_and_stable_cast(self):
        for case in ('repeat', 'cut', 'no_shift', 'pan', 'missing_key', 'lens', 'aim', 'gap', 'absent',
                     'ambiguous', 'other_moves', 'new_id', 'moving_wrist', 'crowd'):
            with self.subTest(case=case):
                track, camera, rows, size = compact_tail()
                row = rows[3]
                if case == 'repeat':
                    rows[2]['repeat_previous'] = False
                elif case == 'cut':
                    row['shot'] = 2
                elif case == 'no_shift':
                    row['camera_shift'] = None
                elif case == 'pan':
                    row['camera_shift'] = [.025, 0]
                elif case == 'missing_key':
                    del camera[2]
                elif case == 'lens':
                    camera[2]['lens'] = 52
                elif case == 'aim':
                    camera[3]['aim'] = [1, 0, 0]
                elif case == 'gap':
                    del track[4]
                elif case == 'absent':
                    row['people'] = []
                elif case == 'ambiguous':
                    row['people'][0]['ambiguous'] = True
                elif case == 'other_moves':
                    for item in rows:
                        other = copy.deepcopy(item['people'][0])
                        other['id'] = 8
                        other['joints']['right_wrist']['x'] += 5 * item['frame']
                        item['people'].append(other)
                elif case == 'new_id':
                    row['people'][0]['id'] += 1
                elif case == 'moving_wrist':
                    row['people'][0]['joints']['left_wrist']['x'] += .2
                elif case == 'crowd':
                    row['excluded'] = 1
                self.assertFalse(rotation_tails(list(track.items()), {2: 3}, camera, rows, size))

    def test_shared_camera_respects_explicit_keys_and_other_screen_placements(self):
        shot = dict(camera=[dict(f=1), dict(f=7)], tracks={'a': [dict(f=4, uv=[.4, .5])],
                    'b': [dict(f=5, uv=[.5, .5])], 'prop': [dict(f=3, at=[1, 2, 3])]})
        groups = {'a': {2: 4}, 'b': {2: 5}}
        self.assertEqual(_camera_runs(shot, groups), {2: 5})
        self.assertEqual(_camera_runs(shot, dict(reversed(groups.items()))), {2: 5})
        shot['camera'].insert(1, dict(f=5, lens=52))
        self.assertFalse(_camera_runs(shot, groups))
        del shot['camera'][1]
        shot['tracks']['prop'] = [dict(f=3, uv=[.2, .3])]
        self.assertFalse(_camera_runs(shot, groups))

    def test_authored_camera_only_fills_missing_root_rotations_in_mixed_holds(self):
        start = dict(f=1, uv=[.4, .6], rot=[20, 0, 108], pose={'torso': [10, 0, 0]})
        track = [start, dict(f=3, uv=start['uv'], rot=start['rot']), dict(start, f=4),
                 dict(f=5, uv=start['uv'], pose={}), dict(f=6, uv=start['uv'], pose={})]
        shot = dict(end=7, tracks={'a': track}, camera=[dict(f=f) for f in (1, 3, 4, 5, 6)])
        holds = actor_holds([(k['f'], k) for k in track], {2: 1, 3: 1, 5: 4})
        self.assertEqual(holds, {1: 3, 4: 5})
        with patch('film_worker.support_hold._hold_channels') as bake:
            lock_repeats(None, shot, {'a': 'root'}, {'a': {'torso': 'body'}}, {'a': holds}, {'a': {4: 6}})
        bake.assert_any_call('root', {}, 7, rotations={4: 6})
        bake.assert_any_call('body', holds, 7, rotations={1: 3, 4: 6})

    def test_crowd_limit_at_either_endpoint_or_interior_vetoes_the_whole_hold(self):
        camera, rows, size = samples()
        for row in rows:
            row['excluded'] = 0
        self.assertEqual(camera_holds(camera, rows, size), {2: 4})
        for row in rows[1:4]:
            with self.subTest(frame=row['frame']):
                row['excluded'] = 3
                self.assertFalse(camera_holds(camera, rows, size))
                row['excluded'] = 0

    def test_compression_jitter_and_an_isolated_partial_detection(self):
        camera, rows, size = samples()
        for f in (2, 3):
            rows[f]['people'][0]['joints']['left_wrist']['x'] += .8
        rows[2]['people'].append(dict(id=11, joints={'nose': dict(x=820, y=640, confidence=.7, source='pose')}))
        rows[-1].update(shot=2, camera_shift=None)
        self.assertEqual(camera_holds(camera, rows, size), {2: 4})
        self.assertFalse(camera_holds(camera, [], size))

    def test_partial_or_moving_evidence_keeps_the_animation(self):
        for change in ('absent', 'missing_shift', 'small_pan', 'cut', 'new_id', 'ambiguous', 'flow',
                       'drift', 'wrist', 'different_lens', 'unbroken', 'no_camera_key', 'second_actor'):
            with self.subTest(change=change):
                camera, rows, size = samples()
                row = rows[2]
                person = row['people'][0]
                if change == 'absent':
                    row['people'] = []
                elif change == 'missing_shift':
                    row['camera_shift'] = None
                elif change == 'small_pan':
                    row['camera_shift'] = [0, .12]
                elif change == 'cut':
                    row['shot'] = 2
                elif change == 'new_id':
                    person['id'] += 1
                elif change == 'ambiguous':
                    person['ambiguous'] = True
                elif change == 'flow':
                    for p in person['joints'].values():
                        p['source'] = 'flow'
                elif change == 'drift':
                    for i, item in enumerate(rows[2:4], 1):
                        for p in item['people'][0]['joints'].values():
                            p['y'] += .5 * i
                elif change == 'wrist':
                    person['joints']['left_wrist']['x'] += 4
                elif change == 'different_lens':
                    camera[2]['lens'] = 30
                elif change == 'unbroken':
                    rows[-1]['camera_shift'] = [0, 0]
                elif change == 'no_camera_key':
                    del camera[2]
                elif change == 'second_actor':
                    for i, item in enumerate(rows):
                        other = copy.deepcopy(item['people'][0])
                        other['id'] = 8
                        other['joints']['right_wrist']['x'] += 5 * i
                        item['people'].append(other)
                self.assertFalse(camera_holds(camera, rows, size))

    def test_never_overwrite_or_extend_explicit_actor_motion(self):
        start = dict(f=2, at=[0, 1, 2], rot=[0, 0, 90], pose={'head': [0, 20, 0]})
        end = dict(f=4, at=start['at'], rot=start['rot'])
        for edits in (dict(pose={}), dict(pose={'head': [0, 0, 0]}), dict(preset='stand'),
                      dict(rot=[0, 0, 89]), dict(at=[0, 1, 2.01])):
            entries = [(2, start), (4, dict(end, **edits))]
            self.assertEqual(list(hold_pose_keys(entries, {2: 4})), entries)
        entries = [(2, start), (3, dict(f=3, pose={'head': [15, 0, 0]})), (4, end)]
        self.assertEqual(list(hold_pose_keys(entries, {2: 4})), entries)
        self.assertEqual(dict(hold_pose_keys([(2, start), (4, end)], {2: 4}))[4]['pose'], start['pose'])
        self.assertNotIn('pose', end)


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class BlenderHoldTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_stationary_tail_holds_through_subframe_without_moving_other_objects(self):
        track, camera, rows, size = compact_tail()
        track[1] = dict(track[2], f=1, rot=[0, 0, -20])
        track[5].update(rot=[0, 0, 65], pose={'torso': [55, 0, 0]})
        tracks = {'a': [track[f] for f in range(1, 6)],
                  'b': [dict(f=1, at=[1, 1, 1]), dict(f=4, rot=[0, 0, 60], pose={'head': [30, 0, 0]})]}
        shot = dict(start=1, end=5, description='tail', tracks=tracks, camera=camera)
        self.run_blender(f'''
from compile_shots import build_shot
from support_handoff import _curves
import numpy as np
shot, rows = {shot!r}, {rows!r}
def sample():
    cam, roots, joints = build_shot(shot, {{n: dict(kind='actor') for n in shot['tracks']}}, scene,
                                    here / 'assets/基础模型.blend', rows, {size!r})
    for ob in (cam, cam.data, *roots.values(), joints['a']['torso'], joints['b']['head']):
        for curve in _curves(ob):
            for k in curve.keyframe_points:
                k.interpolation = 'LINEAR'
    other, angles = [], []
    for f, sub in ((1,0), (2,0), (3,0), (3,.8), (4,0), (5,0)):
        scene.frame_set(f, subframe=sub)
        other.append([*np.array([cam.matrix_world, joints['b']['head'].matrix_world]).ravel(),
                      cam.data.lens, *roots['a'].location])
        angles.append([roots['a'].rotation_quaternion[:], joints['a']['torso'].rotation_quaternion[:]])
    return np.array(other), np.array(angles)
other, held = sample()
rows[3]['camera_shift'] = None
baseline, moving = sample()
assert np.all(np.linalg.norm(moving[3] - moving[1], axis=1) > .05)
np.testing.assert_allclose(other, baseline, atol=1e-5)
np.testing.assert_allclose(held, moving[[0,1,1,1,1,5]], atol=1e-5)
''')

    def test_hold_interpolated_source_onset_without_changing_surrounding_motion(self):
        self.run_blender('''
from compile_shots import build_shot
from rig_delivery import channel_bags
import numpy as np
from copy import deepcopy
camera = [dict(f=1, eye=[.2, -5, 1], aim=[0, 0, 1]), dict(f=7, eye=[1, -4, 1], lens=50, roll=12)]
track = [dict(f=1, uv=[.5,.65], anchor=.5, depth=5, pose={'forearm.L': [-40,0,0]}),
         dict(f=2, uv=[.4,.6], rot=[0,0,5], pose={'torso': [15,0,0]}),
         dict(f=5, uv=[.4,.6], rot=[0,0,5]),
         dict(f=7, uv=[.45,.6], rot=[0,0,50], pose={'torso': [55,0,0], 'forearm.L': [-83,0,0]})]
shot = dict(start=1, end=7, description='hold', camera=camera, bars=[.1, .1], tracks={'hero': track})
original = deepcopy(shot)
def build(repeats):
    rows = [dict(frame=f, shot=1, people=[], repeat_previous=f in repeats) for f in range(1,8)]
    cam, roots, joints = build_shot(shot, {'hero': dict(kind='actor')}, scene, here / 'assets/基础模型.blend',
                                    rows, (1280,720))
    objs = [cam, roots['hero'], *joints['hero'].values(), *cam.children]
    for obj in [*objs, cam.data]:
        for bag in channel_bags(obj.animation_data):
            for curve in bag.fcurves:
                for k in curve.keyframe_points:
                    k.interpolation = 'LINEAR'
    samples = {}
    for f in range(1,8):
        scene.frame_set(f)
        samples[f] = np.r_[np.array([o.matrix_world for o in objs]).ravel(), cam.data.lens]
    return samples
baseline, held = build([]), build([4,5])
assert shot == original
assert np.max(abs(baseline[3] - baseline[5])) > .1
for f in range(1,8):
    expected = 3 if f in (4,5) else f
    assert np.max(abs(held[f] - baseline[expected])) < 1e-5, (f, expected)
camera.insert(1, dict(f=4, eye=[.1, -6, .9], lens=46, roll=5))
baseline, held = build([]), build([4,5])
for f in range(1,8):
    # A deliberate pan in the interval must retain the lens and the world
    # matrices of both the camera and its screen-calibrated actor root.
    assert np.max(abs(held[f][:32] - baseline[f][:32])) < 1e-5, f
    assert abs(held[f][-1] - baseline[f][-1]) < 1e-5, f
''')

    def test_compact_hold_preserves_root_rotation_during_an_explicit_pan(self):
        self.run_blender('''
from compile_shots import build_shot
from support_handoff import _curves
import numpy as np
camera = [dict(f=1, eye=[0,-5,1], aim=[0,0,1]), dict(f=4, eye=[1,-5,1], lens=48)]
track = [dict(f=1, uv=[.4,.6], depth=5, anchor=.5, rot=[0,0,10], pose={'torso': [10,0,0]}),
         dict(f=4, uv=[.4,.6], pose={}), dict(f=6, uv=[.6,.6], rot=[0,0,80], pose={'torso': [50,0,0]})]
shot = dict(start=1, end=6, description='pan', camera=camera, tracks={'a': track})
def samples(repeated):
    rows = [dict(frame=f, shot=1, people=[], repeat_previous=f in repeated) for f in range(1,7)]
    cam, roots, parts = build_shot(shot, {'a': dict(kind='actor')}, scene, here / 'assets/基础模型.blend',
                                    rows, (1280,720))
    # Match compile_plan even if Blender ignored the interpolation preference.
    for obj in (cam, cam.data, roots['a'], parts['a']['torso']):
        for curve in _curves(obj):
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
    positions, angles = [], []
    for f in range(1,7):
        scene.frame_set(f)
        positions.append([*np.array(cam.matrix_world).ravel(), cam.data.lens, *roots['a'].location])
        angles.append([roots['a'].rotation_quaternion[:], parts['a']['torso'].rotation_quaternion[:]])
    return np.array(positions), np.array(angles)
original, moving = samples([])
positions, held = samples([3,4])
assert np.linalg.norm(original[1,-3:] - original[3,-3:]) > .1
assert np.all(np.linalg.norm(moving[1] - moving[3], axis=1) > .05)
np.testing.assert_allclose(positions, original, atol=1e-5)
np.testing.assert_allclose(held, moving[[0,1,1,1,4,5]], atol=1e-5)
''')

    def test_resolved_screen_calibration_and_inherited_forearm_survive_interpolation(self):
        camera, rows, size = samples()
        self.run_blender(f'''
from compile_shots import build_shot
track = [dict(f=1, uv=[.4,.6], anchor=.5, depth=5, pose={{'forearm.L': [-45,0,0]}}),
         dict(f=2, uv=[.45,.6], rot=[0,0,0], pose={{'torso': [40,0,0]}}),
         dict(f=4, uv=[.45,.6], rot=[0,0,0]),
         dict(f=5, uv=[.48,.6], rot=[0,0,5], preset='stand')]
shot = dict(start=1, end=5, description='hold', tracks={{'a': track}}, camera={camera!r})
legacy = {rows!r}
for rows, frozen in [(legacy, True), ([], False), ([dict(r, repeat_previous=False) for r in legacy], False)]:
    _, _, parts = build_shot(shot, {{'a': dict(kind='actor')}}, scene, here / 'assets/基础模型.blend',
                             rows, {size!r})
    for tag in ('torso', 'forearm.L'):
        poses = []
        for frame in (2, 3, 4, 5):
            scene.frame_set(frame)
            poses.append(parts['a'][tag].rotation_quaternion.copy())
        for i in (1, 2):
            delta = poses[0].rotation_difference(poses[i]).angle
            assert delta < .001 if frozen else delta > .01, (tag, poses)
        assert poses[0].rotation_difference(poses[-1]).angle > .1
assert 'pose' not in track[2]
''')
