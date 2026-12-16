"""Rigid pitch correction and the foot-to-hand-to-head support sequence."""
import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

if find_spec('numpy'):
    import numpy as np

    from film_worker import support_balance as balance
    from film_worker.contact_math import Shape, TAGS
    from film_worker.support_balance_evidence import Evidence


def rotation(x, y, z):
    sx, sy, sz = np.sin(np.radians([x, y, z]))
    cx, cy, cz = np.cos(np.radians([x, y, z]))
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def cast(*names):
    objects = {a: SimpleNamespace(name='rig_' + a, parent=None) for a in names}
    links = {a: SimpleNamespace(ground=dict(source='explicit'), held={}, shoes={}, solids=[]) for a in names}
    motion = SimpleNamespace(links=links, refs={a: dict.fromkeys(balance.CHAINS) for a in names})
    tracks = {a: [dict(f=f, uv=(.5, .5), rot=(x, 8, -27))
                  for f, x in ((10, 90), (13, 140), (17, -175))] for a in names}
    return (motion, dict(start=10, end=17, tracks=tracks), objects, dict.fromkeys(names), set(),
            {root.name: set() for root in objects.values()})


def sequence(j=4):
    def box(length):
        vertices = np.array(list(product((-.01, .01), (-.01, .01), (-length, 0.))))
        return Shape.from_mesh(vertices, np.array([(0, 1), (0, 2), (0, 4)]), np.eye(3))

    shapes = [box(.30 if i in (1, 3, 5, 7) else .03) for i in range(len(TAGS))]
    floor = .2
    matrix = np.array([[400., 0, 0, 500], [0, 100, -400, 600], [0, 0, 0, 1]])
    poses = {}
    for f in range(10, 18):
        pose = np.tile(np.eye(4), (len(TAGS), 1, 1))
        pose[:, :3, 3] = [[-.2, 0, .53], [-.4, 0, .31], [-.8, 0, .95], [-.9, 0, .84],
                          [.3, 0, .42], [.5, 0, .30], [.65, 0, .59], [.75, 0, .46],
                          [0, 0, .73], [0, 0, .24]]
        # The source holds the same pose across release, so that frame must be solved anew.
        if f >= 13:
            pose[9, 2, 3] = .05
            pose[:2, 2, 3] += .65
        if j == 6:
            pose[:8] = pose[[2, 3, 0, 1, 6, 7, 4, 5]]
            pose[:, 0, 3] *= -1
        pose[:, 2, 3] += floor
        poses[f] = pose
    _, elbow, wrist = balance.CHAINS[j]
    x = 700 if j == 4 else 300
    opening = {'nose': (500, 424), elbow: (x, 400), wrist: (x, 504)}
    support = Evidence(j, opening, dict(opening, nose=(500, 508)), 16)
    tips = dict.fromkeys((j, j - 4), np.array([0., 0., -.30]))
    return (poses, dict.fromkeys(poses, matrix), support, (shapes, 1.), floor, tips,
            np.array([0., 0., -.26]), np.zeros(3), 600)


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class BalanceTests(unittest.TestCase):
    def test_pitch_reverses_only_local_x_about_the_authored_root(self):
        origin = np.array([.4, -.7, 1.3])
        local = np.tile(np.eye(4), (len(TAGS), 1, 1))
        local[:, :3, :3] = rotation(7, 53, -12)
        local[:, :3, 3] = np.arange(len(TAGS) * 3).reshape(-1, 3) / 20
        root = np.eye(4)
        root[:3, 3] = origin
        for x, y, z in ((78, 36, -119), (-153, -52, 88), (197, 122, 31)):
            with self.subTest(angles=(x, y, z)):
                root[:3, :3] = rotation(x, y, z)
                source = root @ local
                pose, axis = balance._pitch(source, root[:3, :3], origin)
                np.testing.assert_array_equal(source, root @ local)
                root[:3, :3] = rotation(-x, y, z)
                np.testing.assert_allclose(axis, root[:3, :3], atol=1e-12)
                np.testing.assert_allclose(pose, root @ local, atol=1e-12)
        for y in (-90, 88, 90):
            self.assertIsNone(balance._pitch(local, rotation(74, y, 12), origin))

    def test_match_requires_reversal_large_nose_error_and_all_five_revised_points(self):
        matrix = np.array([[1., 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        refs = dict.fromkeys(balance.CHAINS, np.zeros(3))
        target = dict(nose=(750, 400), left_hip=(480, 300), right_hip=(520, 300),
                      left_shoulder=(650, 370), right_shoulder=(700, 420))
        after = np.tile(np.eye(4), (len(TAGS), 1, 1))
        after[[9, 0, 2, 4, 6], :2, 3] = list(target.values())
        before = after.copy()

        def matches():
            return balance._match(before, after, matrix, refs, np.zeros(3), target, 1000)

        for x, expected in ((1250, False), (300, False), (299, True)):
            before[9, 0, 3] = x
            self.assertEqual(bool(matches()), expected)
        for i in (9, 0, 2, 4, 6):
            after[i, 1, 3] += 139
            self.assertTrue(matches())
            after[i, 1, 3] += 1
            self.assertFalse(matches())
            after[i, 1, 3] -= 140
        refs.pop(6)
        self.assertFalse(matches())

    def test_candidate_protects_existing_constraints_and_incomplete_tracks(self):
        self.assertEqual(list(balance._candidate(*cast('a'))), ['a'])
        for reason in ('fixed', 'planted', 'parent', 'held', 'shoes', 'solids', 'ground', 'reaches',
                       'handoffs', 'short', 'refs', 'uv', 'rot', 'partial', 'sparse', 'jump', 'upright', 'exit'):
            with self.subTest(reason=reason):
                args = cast('a')
                motion, shot, objects, _, fixed, planted = args
                track = shot['tracks']['a']
                if reason == 'fixed':
                    fixed.add('rig_a')
                elif reason == 'planted':
                    planted['rig_a'].add(13)
                elif reason == 'parent':
                    objects['a'].parent = object()
                elif reason in ('held', 'shoes', 'solids'):
                    setattr(motion.links['a'], reason, ['prop'])
                elif reason == 'ground':
                    motion.links['a'].ground['source'] = 'mesh'
                elif reason in ('reaches', 'handoffs'):
                    shot[reason] = [dict(actor='a')]
                elif reason == 'short':
                    shot['end'] = track[-1]['f'] = 16
                elif reason == 'refs':
                    motion.refs['a'].pop(2)
                elif reason in ('uv', 'rot'):
                    track[1].pop(reason)
                elif reason == 'partial':
                    track[-1]['f'] -= 1
                elif reason == 'sparse':
                    track.pop(1)
                    track[0]['rot'] = (120, 8, -27)
                    track[1]['rot'] = (170, 8, -27)
                else:
                    angles = dict(jump=(90, 155, 180), upright=(44, 100, 156), exit=(90, 110, 135))
                    for key, x in zip(track, angles[reason]):
                        key['rot'] = (x, 8, -27)
                self.assertFalse(list(balance._candidate(*args)))

    def test_ambiguous_cast_stops_before_observations_or_bake(self):
        motion, shot, objects, joints, fixed, planted = cast('a', 'b')
        modules = dict(contact_solver=SimpleNamespace(_pose=None), contact_support=SimpleNamespace(_tip=None),
                       support_balance_bake=SimpleNamespace(bake=None))
        with patch.dict('sys.modules', modules), patch.object(balance, 'evidence') as evidence:
            self.assertEqual(balance.fit_balance(motion, None, shot, objects, joints, None, planted), set())
            evidence.assert_not_called()
        fixed.add('rig_a')
        self.assertEqual(list(balance._candidate(motion, shot, objects, joints, fixed, planted)), ['b'])

    def test_both_sides_transfer_support_and_release_on_a_repeated_frame(self):
        for j in (4, 6):
            with self.subTest(arm=j):
                args = sequence(j)
                poses, _, support, (shapes, _), floor = args[:5]
                original = np.stack(list(poses.values()))
                keys = balance._solve(*args)
                self.assertEqual(list(keys), list(poses))
                np.testing.assert_array_equal(list(poses.values()), original)
                for f, pose in keys.items():
                    low = balance._low(pose, shapes, floor)
                    self.assertGreater(low.min(), 0)
                    self.assertFalse(balance.contacts(shapes, pose))
                    self.assertLess(low[j - 3] if f < 13 else low[9], .001)
                    if f >= 13:
                        self.assertGreater(low[:4].min(), .25)
                    if f < support.release:
                        self.assertLess(low[j + 1], .001)
                    else:
                        self.assertGreaterEqual(low[j:j + 2].min(), .10)

    def test_incomplete_support_or_unsafe_pose_returns_no_partial_keys(self):
        for reason in ('airborne', 'other_foot', 'foot_stays', 'early', 'late', 'missing',
                       'drop', 'ray', 'collision'):
            with self.subTest(reason=reason):
                args = sequence()
                poses, matrices = args[:2]
                if reason == 'airborne':
                    poses[10][:2, 2, 3] += .65
                elif reason == 'other_foot':
                    poses[10][:4] = poses[10][[2, 3, 0, 1]]
                elif reason == 'foot_stays':
                    poses[13][:2] = poses[10][:2]
                elif reason == 'early':
                    poses[12] = poses[13].copy()
                elif reason in ('late', 'missing'):
                    for f in range(13, 16 if reason == 'late' else 18):
                        poses[f][9] = poses[10][9]
                elif reason == 'drop':
                    poses[10][4, 2, 3] += .2
                elif reason == 'ray':
                    matrices[14] = np.array([[400., 0, 0, 500], [0, 0, -400, 600], [0, 0, 0, 1]])
                else:
                    poses[17][3] = poses[17][1]
                original = np.stack(list(poses.values()))
                self.assertTrue(balance._solve(*args) is None, reason)
                np.testing.assert_array_equal(list(poses.values()), original)

    def test_free_arm_follows_raised_wrist_without_moving_other_joints_or_release(self):
        for j in (4, 6):
            args = sequence(j)
            keys = balance._solve(*args)
            _, matrices, support, geometry, floor, _, ref, _, h = args
            k = 10 - j
            sign = 1 if k == 6 else -1
            angles = np.zeros((8, 3))
            angles[k, 1] = -sign * np.radians(34)
            pose = balance.moved(keys[13], angles)[0]
            keys.update(dict.fromkeys((13, 14, 15), pose))
            image = balance._pixels(matrices[13], balance._chain(pose, k, ref))
            self.assertGreater(image[2, 1], image[1, 1])
            self.assertFalse(balance._spread(keys, matrices, support, geometry, floor, ref, h))
            arm = image[0] + np.array([[0, 0], [sign * 55, -20], [sign * 145, -52]])
            support = replace(support, free_arm=tuple(map(tuple, arm)))
            changed = balance._spread(keys, matrices, support, geometry, floor, ref, h)
            self.assertEqual(list(changed), [13, 14, 15])
            for f, trial in changed.items():
                projection = balance._pixels(matrices[f], balance._chain(trial, k, ref))
                np.testing.assert_allclose(projection, arm, atol=5)
                np.testing.assert_array_equal(trial[:k], pose[:k])
                np.testing.assert_array_equal(trial[k + 2:], pose[k + 2:])
                self.assertFalse(balance.contacts(geometry[0], trial))
