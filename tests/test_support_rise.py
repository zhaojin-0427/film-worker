"""Observed top-crop exits and bounded corrections to the authored pose."""
import unittest
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np

    from film_worker.contact_math import _rotations
    from film_worker.motion_fit import _pixels
    from film_worker.support_rise import _candidate, _exit_run


SIZE = (1600, 1000)


def point(x, y):
    return dict(x=x, y=y, source='pose', confidence=.9)


def sequence(missing=0, speed=40):
    rows, pairs, projected = [], {}, {}
    for f in range(21, 25 + missing):
        x, y = 800 + 5 * (f - 24), 60 + speed * (24 - f)
        joints = dict(nose=point(x, y), left_shoulder=point(x - 90, y + 110),
                      right_shoulder=point(x + 90, y + 130))
        actor = dict(id=7, box=[500, 0, 1100, 999], joints=joints)
        rows.append(dict(frame=f, shot=3, people=[actor] if f <= 24 else []))
        pairs[f] = {'A': 7} if f <= 24 else {}
        projected[f] = {'A': dict(nose=(x, y + 60), left_shoulder=(x - 90, y + 180),
                                  right_shoulder=(x + 90, y + 180), left_hip=(x - 50, y + 500),
                                  right_hip=(x + 50, y + 500), left_ankle=(x - 50, 1250),
                                  right_ankle=(x + 50, 1250))}
    return rows, pairs, 'A', projected, 20, SIZE


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class ExitRunTests(unittest.TestCase):
    def test_four_observations_allow_at_most_two_missing_frames_and_limit_speed(self):
        for missing in (0, 1, 2):
            for speed in (40, 80):
                with self.subTest(missing=missing, speed=speed):
                    run = _exit_run(*sequence(missing, speed))
                    self.assertEqual(set(run), set(range(21, 25 + missing)))
                    np.testing.assert_allclose(run[21], [[785, 60 + 3 * speed], [785, 180 + 3 * speed]])
                    for n in range(missing + 1):
                        x, y = 800 + 5 * n, 60 - min(speed, 60) * n
                        np.testing.assert_allclose(run[24 + n], [[x, y], [x, y + 120]])
        self.assertEqual(_exit_run(*sequence(3)), {})

    def test_unpaired_track_seen_anywhere_in_tail_vetoes_extrapolation(self):
        for missing, index in ((1, 4), (2, 4), (2, 5)):
            with self.subTest(missing=missing, frame=21 + index):
                args = sequence(missing)
                rows = args[0]
                rows[index]['people'] = [dict(rows[3]['people'][0], id=8)]
                self.assertIn(24 + missing, _exit_run(*args))
                rows[index]['people'].append(rows[3]['people'][0])
                self.assertEqual(_exit_run(*args), {})

    def test_four_frames_must_follow_release_and_share_one_continuous_track(self):
        rows, pairs, actor, projected, _, size = sequence()
        self.assertEqual(_exit_run(rows, pairs, actor, projected, 21, size), {})
        for change in ('cut', 'excluded', 'identity', 'gap'):
            with self.subTest(change=change):
                args = sequence()
                rows, pairs = args[:2]
                if change == 'cut':
                    rows[1]['shot'] = 2
                elif change == 'excluded':
                    rows[1]['excluded'] = True
                elif change == 'identity':
                    rows[1]['people'][0]['id'] = pairs[22]['A'] = 8
                else:
                    rows[1]['people'], pairs[22] = [], {}
                self.assertEqual(_exit_run(*args), {})

    def test_missing_row_or_cut_in_tail_cannot_be_treated_as_a_detection_loss(self):
        for change in ('missing_row', 'cut', 'excluded'):
            with self.subTest(change=change):
                args = sequence(2)
                rows = args[0]
                if change == 'missing_row':
                    del rows[-2]
                elif change == 'cut':
                    rows[-1]['shot'] = 4
                else:
                    rows[-2]['excluded'] = True
                self.assertEqual(_exit_run(*args), {})

    def test_visible_feet_and_unreliable_or_stationary_landmarks_veto_rise(self):
        for change in ('ankle', 'projected_ankle', 'weak_nose', 'flow_shoulder', 'stationary', 'no_crop'):
            with self.subTest(change=change):
                args = sequence()
                person = args[0][-1]['people'][0]
                if change == 'ankle':
                    person['joints']['right_ankle'] = point(850, 990)
                elif change == 'projected_ankle':
                    args[3][24]['A']['left_ankle'] = (750, 990)
                elif change == 'weak_nose':
                    person['joints']['nose']['confidence'] = .64
                elif change == 'flow_shoulder':
                    person['joints']['left_shoulder']['source'] = 'flow'
                elif change == 'stationary':
                    args[3][24]['A']['nose'] = args[3][21]['A']['nose']
                else:
                    person['box'][1] = 26
                self.assertEqual(_exit_run(*args), {})


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class RiseCandidateTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.array([[1300., 800, 0, 4000], [0, 500, -1300, 3670], [0, 1, 0, 5]])
        self.pose = np.tile(np.eye(4), (10, 1, 1))
        self.pose[[4, 6, 8, 9], :3, 3] = [[.15, .1, 1.4], [.55, .1, 1.4], [0, 0, .9], [.5, .15, 1.62]]
        self.center = np.array([0., 0., .08])
        self.points = np.stack((self.pose[9, :3, 3] + self.center, self.pose[[4, 6], :3, 3].mean(axis=0)))
        self.base = _pixels(self.matrix, self.points)

    def test_head_and_shoulders_move_up_with_bounded_changes_from_previous_frame(self):
        target = self.base - [0, 100]
        prior = np.zeros((2, 3))
        hip = self.pose[8, :3, 3]
        for _ in range(3):
            angles = _candidate(self.matrix, self.pose, self.center, np.zeros(3), target, prior)
            self.assertIsNotNone(angles)
            self.assertLessEqual(np.degrees(np.linalg.norm(angles - prior, axis=1)).max(), 4.5)
            root, torso = _rotations(angles)
            world = ((self.points - hip) @ torso.T + hip) @ root.T
            pixels = _pixels(self.matrix, world)
            self.assertTrue(np.all(pixels[:, 1] < self.base[:, 1]))
            self.assertLess(np.linalg.norm(pixels - target), np.linalg.norm(self.base - target))
            prior = angles
        self.assertGreater(np.degrees(np.linalg.norm(prior, axis=1)).max(), 4.5)

    def test_no_change_for_exact_match_downward_target_or_straight_pose(self):
        for dy in (0, 100):
            self.assertIsNone(_candidate(self.matrix, self.pose, self.center, np.zeros(3),
                                         self.base + [0, dy], np.zeros((2, 3))))
        self.pose[9, :2, 3] = self.pose[8, :2, 3]
        self.assertIsNone(_candidate(self.matrix, self.pose, self.center, np.zeros(3),
                                     self.base - [0, 100], np.zeros((2, 3))))

    def test_singular_camera_behind_camera_and_subpixel_projection_are_rejected(self):
        tiny = np.diag([.001, .001, 1.]) @ self.matrix
        for matrix in (np.zeros((3, 4)), -self.matrix, tiny):
            with self.subTest(matrix=matrix):
                target = (self.base - [0, 100]) * .001
                self.assertIsNone(_candidate(matrix, self.pose, self.center, np.zeros(3),
                                             target, np.zeros((2, 3))))
