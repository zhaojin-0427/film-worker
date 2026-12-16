"""Sparse actor posture, repeated camera keys and source evidence must agree."""
import copy
import os
import unittest

from film_worker.support_hold import _camera_runs, actor_holds, camera_holds, hold_pose_keys, source_holds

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
