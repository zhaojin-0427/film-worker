"""Evidence and fixed-length free arms after a declared contact."""
import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    import numpy as np

    from film_worker.motion_fit import _chain, _pixels
    from film_worker.support_gesture import _options, _signals, _tracks, _trials


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class GestureTests(unittest.TestCase):
    def setUp(self):
        self.size = 960, 540
        self.matrix = np.array([[300., 0, 0, 480], [0, 0, -300., 600], [0, 0, 0, 1.]])
        self.pose = np.tile(np.eye(4), (10, 1, 1))
        self.pose[[4, 5, 6, 8, 9], :3, 3] = [[.17, 0, 1.4], [.45, 0, 1.4], [-.17, 0, 1.4],
                                             [0, 0, .9], [0, 0, 1.58]]
        self.ref = np.array([.25, 0, 0])

    def person(self, wrist=(570, 180), confidence=.9):
        point = fixture.point
        joints = dict(left_shoulder=point(531, 180), left_elbow=point(570, 249), left_hip=point(510, 330),
                      left_wrist=point(*wrist, confidence), right_shoulder=point(429, 180))
        return dict(id=7, joints=joints)

    def tracks(self, rows, locked=(), occupied=None, declared=True):
        motion = SimpleNamespace(shot_rows=rows, size=self.size)
        reach = dict(actor='a', target='b', start=1, end=3)
        shot = dict(start=1, end=rows[-1]['frame'], reaches=[reach] if declared else [])
        pairs = {r['frame']: {'a': r['people'][0]['id'], 'extra': 8} for r in rows}
        poses = {f: {'a': self.pose, 'extra': self.pose} for f in pairs}
        return list(_tracks(motion, shot, poses, dict.fromkeys(pairs, self.matrix), pairs, locked, occupied or {}, 30))

    def test_actions_move_only_the_two_rigid_arm_parts(self):
        chain = _chain(self.pose, 4, self.ref)
        for wrist, action in [((570, 180), 'raise'), ((500, 264), 'return')]:
            with self.subTest(action=action):
                sample = _signals(self.person(wrist), 4, self.size)
                self.assertEqual(sample[3], action)
                _, trial, _ = next(_options(self.pose, 4, self.ref, self.matrix, sample, None, 1.))
                result = _chain(trial, 4, self.ref)
                np.testing.assert_allclose(np.linalg.norm(np.diff(result, axis=0), axis=1), [.28, .25])
                np.testing.assert_array_equal(trial[[0, 1, 2, 3, 6, 7, 8, 9]], self.pose[[0, 1, 2, 3, 6, 7, 8, 9]])
                self.assertLess(np.linalg.norm(_pixels(self.matrix, result)[1:] - sample[1:3]), 20)
        np.testing.assert_array_equal(chain, _chain(self.pose, 4, self.ref))
        self.assertFalse(len(_trials(chain, self.matrix * 0, *sample[1:3])))
        self.assertFalse(len(_trials(chain * 0, self.matrix, *sample[1:3])))
        already = (*_pixels(self.matrix, chain), 'raise', True)
        self.assertFalse(list(_options(self.pose, 4, self.ref, self.matrix, already, None, 1.)))

    def test_weak_run_requires_three_consecutive_strong_frames_and_allows_one_missing_wrist(self):
        rows = [dict(frame=f, people=[self.person(confidence=.48 if f <= 8 else .9)]) for f in range(1, 12)]
        del rows[5]['people'][0]['joints']['left_wrist']
        actor, arm, run = self.tracks(rows)[0]
        self.assertEqual((actor, arm), ('a', 4))
        self.assertEqual(list(run), list(range(3, 12)))
        np.testing.assert_array_equal(run[6][2], [570, 180])
        del rows[6]['people'][0]['joints']['left_wrist']
        self.assertEqual(list(self.tracks(rows)[0][2]), list(range(8, 12)))
        rows[9]['people'][0]['joints']['left_wrist']['confidence'] = .5
        self.assertFalse(self.tracks(rows))
        rows = [dict(frame=f, people=[self.person(confidence=.48 if f == 3 else .9)]) for f in range(1, 6)]
        self.assertFalse(self.tracks(rows))

    def test_cut_identity_interpolation_locks_and_occupied_contacts_break_the_run(self):
        rows = [dict(frame=f, shot=1, people=[self.person(), dict(self.person(), id=8)]) for f in (1, 2, 3)]
        self.assertEqual([(a, j) for a, j, _ in self.tracks(rows)], [('a', 4)])
        self.assertFalse(self.tracks(rows, declared=False))
        self.assertFalse(self.tracks(rows, locked={('a', 4)}))
        self.assertFalse(self.tracks(rows, occupied={2: {('a', 4)}}))
        for change in (dict(id=9), dict(ambiguous=True), dict(box_source='interpolated'), dict(detection_confidence=.2)):
            case = [rows[0], dict(rows[1], people=[dict(self.person(), **change)]), rows[2]]
            self.assertFalse(self.tracks(case))
        self.assertFalse(self.tracks([rows[0], dict(rows[1], shot=2), rows[2]]))
        self.assertFalse(self.tracks([rows[0], dict(rows[1], excluded=True), rows[2]]))
        for identity, cut in ((7, 2), (10, 1)):
            later = [dict(frame=f, shot=cut, people=[dict(self.person(), id=identity)]) for f in (4, 5, 6)]
            self.assertEqual([list(run) for _, _, run in self.tracks(rows + later)], [[1, 2, 3]])


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class GestureBakeTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_bake_preserves_reserved_and_support_frames_and_matches_evaluated_pose(self):
        self.run_blender(fixture.L3 + '''
from contact_solver import _pose
from contact_support import _sample
from support_gesture import fit_gestures
for f in frames:
    p = observe(f)['joints']
    x, y = pixel('upper_arm.L')
    height = p['left_hip']['y'] - y
    for key, dx, dy in [('left_elbow', .28, .42), ('left_wrist', .37, .01)]:
        p[key] = dict(x=x + dx * height, y=y + dy * height, source='pose', confidence=.95)
shot['reaches'] = [dict(actor='actor', target='other', start=1, end=2)]
motion.frame_cast(*args)
poses, matrices, _ = motion._sample(scene, rows, joints, camera)
initial = poses[1]['actor'].copy()
pairs = {f: {'actor': 7} for f in frames}
occupied = {f: {('actor', 4)} for f in (1, 2)}
track = _sample(scene, parts, motion.links['actor'], 1, 10, False)
track.bottom['forearm.L'][-1] = 0.
changed = fit_gestures(motion, scene, shot, objects, joints, poses, matrices, pairs, set(), occupied,
                       {'actor': (track, [])})
assert changed == {root.name}, motion.summary()
assert motion.changes[root.name]['gesture_L'] == list(range(3, 10)), motion.summary()
for f in frames:
    scene.frame_set(f)
    actual = _pose(limbs)
    np.testing.assert_allclose(actual, poses[f]['actor'], atol=1e-6)
    if f in (1, 2, 10):
        np.testing.assert_allclose(actual, initial, atol=1e-6)
    if f == 6:
        assert pixel('forearm.L', 4)[1] < pixel('forearm.L')[1] - .25 * height
assert not audit_actor(scene, parts, 1, 10)['severe_frames']
''')
