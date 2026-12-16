"""Sparse actor posture, repeated camera keys and source evidence must agree."""
import copy
import os
import unittest

from film_worker.support_hold import camera_holds, hold_pose_keys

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

    def test_resolved_screen_calibration_and_inherited_forearm_survive_interpolation(self):
        camera, rows, size = samples()
        self.run_blender(f'''
from compile_shots import build_shot
track = [dict(f=1, uv=[.4,.6], anchor=.5, depth=5, pose={{'forearm.L': [-45,0,0]}}),
         dict(f=2, uv=[.45,.6], rot=[0,0,0], pose={{'torso': [40,0,0]}}),
         dict(f=4, uv=[.45,.6], rot=[0,0,0]),
         dict(f=5, uv=[.48,.6], rot=[0,0,5], preset='stand')]
shot = dict(start=1, end=5, description='hold', tracks={{'a': track}}, camera={camera!r})
for rows in ({rows!r}, []):
    _, _, parts = build_shot(shot, {{'a': dict(kind='actor')}}, scene, here / 'assets/基础模型.blend',
                             rows, {size!r})
    for tag in ('torso', 'forearm.L'):
        poses = []
        for frame in (2, 3, 4, 5):
            scene.frame_set(frame)
            poses.append(parts['a'][tag].rotation_quaternion.copy())
        for i in (1, 2):
            delta = poses[0].rotation_difference(poses[i]).angle
            assert delta < .001 if rows else delta > .01, (tag, poses)
        assert poses[0].rotation_difference(poses[-1]).angle > .1
assert 'pose' not in track[2]
''')
