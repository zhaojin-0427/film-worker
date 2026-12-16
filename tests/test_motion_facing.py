"""Signed shoulder projection and a real L3 bake during a two-person reach."""
import copy
import math
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    import numpy as np

    from film_worker.motion_facing import _choose, _edge_follow, _limit, _observations, _occluded, _proposals, _twist
    from film_worker.motion_fit import _projection, _rotations


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class FacingTests(unittest.TestCase):
    def setUp(self):
        self.size = 1280, 720
        self.refs = {0: [0, 0, -.4], 2: [0, 0, -.4], 4: [.25, 0, 0], 6: [-.25, 0, 0]}
        self.front = np.tile(np.eye(4), (10, 1, 1))
        self.front[:, :3, 3] = [[.08, 0, .9], [.08, 0, .5], [-.08, 0, .9], [-.08, 0, .5],
                                [.17, 0, 1.4], [.45, 0, 1.4], [-.17, 0, 1.4], [-.45, 0, 1.4],
                                [0, 0, .86], [0, -.05, 1.57]]
        self.matrix = np.array([[1000., 640., 0., 2560.], [0., 360., -1000., 2440.], [0., 1., 0., 4.]])
        self.observed = self.project(self.front)
        self.pose = self.authored(-104)

    def project(self, pose):
        return _projection(self.matrix, pose, self.refs, np.zeros(3))

    def authored(self, angle):
        rotation = _rotations(np.array([0., 0., math.radians(angle)]))
        pose = self.front.copy()
        pose[:, :3, 3] = self.front[:, :3, 3] @ rotation.T
        pose[:, :3, :3] = rotation
        return pose

    def choose(self, pose, observed, arm=4):
        return _choose(pose, self.matrix, self.refs, observed, self.project(pose), arm, self.size)

    def test_turns_both_ways_in_perspective_preserving_head_legs_and_rigid_lengths(self):
        for sign, arm, side in ((-1, 4, 'left'), (1, 6, 'right')):
            with self.subTest(arm=arm):
                pose = self.authored(sign * 104)
                pose[:, 0, 3] += sign * .48
                front = self.front.copy()
                front[:, 0, 3] += sign * .48
                observed = self.project(front)
                angle = self.choose(pose, observed, arm)
                self.assertGreater(-sign * angle, 0.)
                self.assertLessEqual(abs(angle), math.radians(72))
                result = _twist(pose, angle)
                before, after = self.project(pose), self.project(result)
                self.assertLess(before['left_shoulder'][0], before['right_shoulder'][0])
                self.assertGreater(after['left_shoulder'][0], after['right_shoulder'][0])
                for name in ('shoulder', 'elbow', 'wrist'):
                    key = side + '_' + name
                    self.assertLess(math.dist(after[key], observed[key]), math.dist(before[key], observed[key]))
                np.testing.assert_array_equal(result[[0, 1, 2, 3, 9]], pose[[0, 1, 2, 3, 9]])
                np.testing.assert_allclose(np.linalg.norm(result[:, :3, 3] - result[8, :3, 3], axis=1),
                                           np.linalg.norm(pose[:, :3, 3] - pose[8, :3, 3], axis=1))

    def test_rejects_label_swap_inversion_and_an_already_correct_arm(self):
        hip = dict(self.observed, left_hip=self.observed['right_hip'], right_hip=self.observed['left_hip'])
        self.assertIsNone(self.choose(self.pose, hip))
        self.assertIsNone(self.choose(self.authored(180), self.observed))
        self.assertIsNone(self.choose(self.front, self.observed))
        inverted = self.pose.copy()
        inverted[9, 2, 3] = .2
        self.assertIsNone(self.choose(inverted, self.observed))
        arm = {k: self.project(self.pose)[k] for k in ('left_elbow', 'left_wrist')}
        self.assertIsNone(self.choose(self.pose, dict(self.observed, **arm)))

    def proposals(self, rows, pairs, reaches):
        tracks = _observations(rows, pairs, reaches, self.size)
        frames = list(pairs)
        poses = {f: {'lead': self.pose} for f in frames}
        cameras = dict.fromkeys(frames, self.matrix)
        projected = {f: {'lead': self.project(self.pose)} for f in frames}
        return _proposals(tracks, poses, cameras, {'lead': self.refs}, projected, self.size, 3)[0]

    def test_singletons_cuts_weak_observations_and_reassignments_cannot_confirm_a_turn(self):
        joints = {k: fixture.point(*p) for k, p in self.observed.items()}
        rows = [dict(frame=f, shot=2, people=[dict(id=17, joints=copy.deepcopy(joints))]) for f in (4, 5)]
        pairs = {f: {'lead': 17, 'other': 8} for f in (4, 5)}
        reaches = {f: {(17, 'L'): (8, 'R', 'upper_arm')} for f in (4, 5)}
        self.assertEqual(set(self.proposals(rows, pairs, reaches)['lead']), {4, 5})
        self.assertFalse(self.proposals(rows, pairs, {4: reaches[4]}))
        self.assertFalse(self.proposals(rows, {4: pairs[4], 5: {'lead': 17}}, reaches))
        switch = {5: {(17, 'L'): (9, 'R', 'upper_arm')}, 4: reaches[4]}
        self.assertFalse(self.proposals(rows, {4: pairs[4], 5: {'lead': 17, 'third': 9}}, switch))
        for label in ('excluded', 'cut', 'flow', 'ambiguous', 'identity', 'low'):
            with self.subTest(label=label):
                case = copy.deepcopy(rows)
                cast, goals = copy.deepcopy(pairs), copy.deepcopy(reaches)
                person = case[1]['people'][0]
                if label == 'cut':
                    case[1]['shot'] = 3
                elif label == 'flow':
                    person['joints']['left_elbow']['source'] = 'flow'
                elif label == 'ambiguous':
                    person['ambiguous'] = True
                elif label == 'identity':
                    person['id'] = cast[5]['lead'] = 19
                    goals[5] = {(19, 'L'): (8, 'R', 'upper_arm')}
                elif label == 'low':
                    person['joints']['left_hip']['confidence'] = .59
                else:
                    case[1]['excluded'] = True
                self.assertFalse(self.proposals(case, cast, goals))

    def test_taper_limits_sign_changes_and_both_sides_of_gaps(self):
        turns = {f: 1. if f < 7 else -1. for f in range(2, 12) if f != 4}
        _limit(turns, 1, 12, .2)
        self.assertNotIn(4, turns)
        for f in range(2, 13):
            self.assertLessEqual(abs(turns.get(f, 0.) - turns.get(f - 1, 0.)), .200001)

    def test_possible_head_occlusion_depends_on_screen_extent_and_depth(self):
        heads = np.array([[640., 360., 4.], [640., 360., 2.], [520., 360., 4.]])
        mesh = np.array([[-.15, -1., .9], [.15, -1., 1.1]])
        np.testing.assert_array_equal(_occluded([mesh], self.matrix, heads), [True, False, False])
        self.assertFalse(_occluded([mesh + [0., 2., 0.]], self.matrix, heads).any())

    def test_after_release_only_two_bracketed_missing_frames_follow_the_same_arm(self):
        joints = {k: fixture.point(*p) for k, p in self.observed.items()}
        rows = [dict(frame=f, shot=2, people=[dict(id=17, joints=copy.deepcopy(joints))]) for f in range(1, 8)]
        pairs = {f: {'lead': 17, 'other': 8} for f in range(1, 8)}
        reaches = {f: {(17, 'L'): (8, 'R', 'upper_arm')} for f in (1, 2)}
        for row in rows[3:5]:
            points = row['people'][0]['joints']
            del points['left_elbow'], points['left_wrist']
            points['left_shoulder']['confidence'] = .56
        self.assertEqual(set(self.proposals(rows, pairs, reaches)['lead']), set(range(1, 8)))
        self.assertNotIn(4, self.proposals(rows[:5], pairs, reaches)['lead'])
        rows[5]['shot'] = 3
        self.assertNotIn(4, self.proposals(rows, pairs, reaches)['lead'])

    def test_edge_continuation_needs_an_exclusive_face_and_visible_chain(self):
        person = dict(id=7, joints=dict(nose=fixture.point(1260, 100), right_shoulder=fixture.point(1160, 190),
                                       right_elbow=fixture.point(1140, 300), right_wrist=fixture.point(1140, 380),
                                       right_hip=fixture.point(1210, 390)))
        row = dict(people=[person])
        cast = {'actor': {'nose': (1290, 113)}}
        self.assertTrue(_edge_follow(person, cast, row, 'actor', 6, self.size))
        row['people'].append(dict(id=8, joints={'nose': fixture.point(1220, 109)}))
        self.assertFalse(_edge_follow(person, cast, row, 'actor', 6, self.size))
        row['people'].pop()
        del person['joints']['right_wrist']
        self.assertFalse(_edge_follow(person, cast, row, 'actor', 6, self.size))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class FacingBakeTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_actual_l3_sparse_keys_and_timed_grip(self):
        self.run_blender(fixture.L3 + '''
from compile_shots import pose
from contact_cast import between
from contact_solver import _pose

other, other_parts = actor('other', definitions['actor'], scene.collection, here / 'assets/基础模型.blend')
joints['other'], objects['other'] = other_parts, other
definitions['other'] = definitions['actor']
shot['tracks']['other'] = [dict(f=1, at=[.43, .32, 0])]
root.location.x, other.location = -.45, (.43, .32, 0)
motion = SourceMotion(rows, size, source, definitions)
for f in (1, 10):
    pose(limbs, {'pose': {'upper_arm.L': [0, -84, 0]}}, f, True)
    pose(other_parts, {}, f, True)
scene.frame_set(1)
for f in frames:
    person = observe(f)
    for name, joint in (('left_elbow', None), ('left_wrist', 4)):
        x, y = pixel('forearm.L', joint)
        person['joints'][name] = dict(x=x, y=y, source='pose', confidence=.96)
    if f in (1, 10):
        rows[-1]['people'] = []
        continue
    points = {}
    for side, prefix in (('L', 'left_'), ('R', 'right_')):
        for name, part in (('hip', 'thigh'), ('shoulder', 'upper_arm'), ('elbow', 'forearm')):
            p = world_to_camera_view(scene, camera, other_parts[part + '.' + side].matrix_world.translation)
            points[prefix + name] = dict(x=p.x * size[0], y=(1 - p.y) * size[1], source='pose', confidence=.95)
    rows[-1]['people'].append(dict(id=8, joints=points))
for f in (1, 10):
    key_rotation(root, rotation((0, 0, -98)), f)
scene.frame_set(1)
initial = _pose(limbs)
camera_before = np.asarray(camera.matrix_world).copy()
shot['handoffs'] = [dict(actor='actor', side='L', object='token', start=3, end=5)]
motion.frame_cast(*args)
assert motion.reaches, rows[2]
assert not motion.changes, motion.summary()
del shot['handoffs']
motion.frame_cast(*args)
assert motion.changes['actor']['facing'] == list(range(2, 10)), motion.summary()
for f in frames:
    scene.frame_set(f)
    actual = _pose(limbs)
    np.testing.assert_allclose(actual[[0, 1, 2, 3, 9]], initial[[0, 1, 2, 3, 9]], atol=1e-6)
    np.testing.assert_array_equal(camera.matrix_world, camera_before)
    if f in (1, 10):
        np.testing.assert_allclose(actual, initial, atol=1e-6)
    elif f in (5, 6):
        assert pixel('upper_arm.L')[0] > pixel('upper_arm.R')[0] + 45
assert not between(scene, {'actor': parts, 'other': dict(other_parts, root=other)}, 1, 10)
assert not audit_actor(scene, parts, 2, 9)['severe_frames']
''')
