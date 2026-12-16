"""Screen-space reaches and authored physical touches have different evidence."""
import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if __package__:
    from .test_motion_fit import L3, support_fixture
else:
    from test_motion_fit import L3, support_fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_reach import _choose, _fade, _identity, _landmark, _sequence, reserve, touch_guides


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class ReachTests(unittest.TestCase):
    def test_forearm_tracks_the_same_fraction_and_signed_offset(self):
        arm = [np.array(v) for v in ((1, 1), (2, 6), (10, 6))]
        wrist = np.array((4, 8))
        i, j, fraction, offset = _landmark(wrist, arm, 'forearm')
        self.assertEqual((i, j, fraction), (1, 2, .25))
        np.testing.assert_array_equal(offset, [0, 2])
        self.assertEqual(_landmark(wrist, arm, 'shoulder')[:3], (0, 0, 0))
        self.assertEqual(_landmark(wrist, arm, 'wrist')[:3], (2, 2, 0))
        self.assertIsNone(_landmark(wrist, [None, None, arm[2]], 'forearm'))

    def test_identity_survives_only_uncontested_vertical_ground_correction(self):
        pose = np.tile(np.eye(4), (10, 1, 1))
        pose[8, 2, 3] = .34
        motion = SimpleNamespace(reach_pairs={5: {'a': (17, np.zeros(3))}},
                                 links={'a': SimpleNamespace(ground={'source': 'explicit'})},
                                 geometry={'a': (None, 1.)})
        for cast, expected in (({}, {17:'a'}), ({'b':17}, {17:'b'}), ({'a':33}, {33:'a'})):
            self.assertEqual(_identity(motion, 5, cast, {'a': pose}), expected)
        self.assertFalse(_identity(motion, 6, {}, {'a': pose}))
        pose[8, 0, 3] = .12
        self.assertFalse(_identity(motion, 5, {}, {'a': pose}))
        pose[8, 0, 3] = 0.
        motion.links['a'].ground.clear()
        self.assertFalse(_identity(motion, 5, {}, {'a': pose}))

    def test_both_sides_of_touch_reserved_and_observation_gaps_taper(self):
        occupied = {3: {('c', 6)}}
        reserve({'reaches': [dict(actor='a', side='L', target='b', target_side='R', start=3, end=4)]}, occupied)
        self.assertEqual(occupied, {3: {('a', 4), ('b', 6), ('c', 6)}, 4: {('a', 4), ('b', 6)}})
        self.assertEqual([_fade(range(3, 9), f, 1, 8) for f in range(3, 9)], [.38, .76, 1., 1., 1., 1.])

    def test_guides_require_same_pair_and_stop_at_lock_cut_or_duplicate_track(self):
        hands = {'a': 3, 'b': 4}
        poses = {f: {} for f in range(1, 9)}
        matrix = np.array([[300., 0, 0, 480], [0, -300., 0, 270], [0, 0, 0, 1.]])
        rows = []
        for f in poses:
            people = []
            for a, track in hands.items():
                pose = np.tile(np.eye(4), (10, 1, 1))
                pose[9, 2, 3] = 1.
                poses[f][a] = pose
                points = {side + '_' + name: dict(x=400 + 12 * i, y=212, confidence=.9, source='pose')
                          for side in ('left', 'right') for i, name in enumerate(('shoulder', 'elbow', 'wrist'))}
                people.append(dict(id=track, joints=points))
            rows.append(dict(frame=f, people=people, shot=1 if f < 7 else 2))
        motion = SimpleNamespace(shot_rows=rows, links={a: SimpleNamespace(held={}) for a in hands}, size=(960, 540))
        shot = dict(start=1, end=8, reaches=[dict(actor='a', side='L', target='b', target_side='R', start=3, end=4)])
        args = motion, shot, poses, dict.fromkeys(poses, matrix), dict.fromkeys(poses, hands)
        guides = touch_guides(*args, set(), {2: {('b', 6)}})
        self.assertEqual(set(guides), {(3, 'a', 4), (4, 'a', 4)})
        self.assertNotIn((3, 'b', 6, -1), motion.touch_edges)
        self.assertEqual(set(motion.touch_edges[4, 'a', 4, 1]), {5, 6})
        self.assertFalse(touch_guides(*args, {('b', 6)}, {}))
        rows[3]['people'].append(rows[3]['people'][0])
        self.assertFalse(touch_guides(*args, set(), {}))

    def test_rejected_candidates_leave_pose_unchanged(self):
        matrix = np.array([[300., 0, 0, 480], [0, -300., 0, 270], [0, 0, 0, 1.]])
        pose = np.tile(np.eye(4), (10, 1, 1))
        pose[5, :3, 3] = [.3, 0, 0]
        before = pose.copy()
        points = np.array([[480., 270.], [561., 242.], [650., 210.]])
        args = pose, 4, np.array([.3, 0, 0]), matrix, points, np.array([645., 216.]), None, 1.
        self.assertIsNotNone(_choose(*args, lambda trial: True))
        self.assertIsNone(_choose(*args, lambda trial: False))
        np.testing.assert_array_equal(before, pose)

    def test_bend_path_uses_both_neighbours_and_stops_at_a_gap(self):
        options = np.array([0, 1])
        positions = np.array([[0.], [.25]])
        sequence = {f: (options, np.array(pair), positions) for f, pair in enumerate(
            ([0, 5], [1, 0], [0, 5], [0, 0], [2, 0]), 1)}
        del sequence[4]
        self.assertEqual(dict(_sequence(sequence)), {1: 0, 2: 0, 3: 0, 5: 1})

    def test_shoulder_evidence_does_not_require_the_receivers_wrist(self):
        def point(x, confidence=.9):
            return dict(source='pose', x=x, y=220, confidence=confidence)

        rows, poses, pairs, matrices = [], {}, {}, {}
        for f in range(1, 11):
            arm = dict(left_shoulder=point(350), left_elbow=point(400), left_wrist=point(450))
            receiver = dict(right_shoulder=point(462, .58 if f in (5, 6) else .84), right_elbow=point(470))
            if f > 6:
                del arm['left_elbow'], arm['left_wrist']
            rows.append(dict(frame=f, shot=1 if f < 9 else 2, people=[dict(id=1, joints=arm),
                                                                      dict(id=2, joints=receiver)]))
            pose = np.tile(np.eye(4), (10, 1, 1))
            pose[9, 2, 3] = 1.
            poses[f] = {'a': pose, 'b': pose}
            pairs[f] = {'a': 1, 'b': 2}
            matrices[f] = np.array([[200., 0, 0, 480], [0, -200., 0, 270], [0, 0, 0, 1.]])
        motion = SimpleNamespace(shot_rows=rows, size=(960, 540), links={a: SimpleNamespace(held={}) for a in 'ab'})
        contact = dict(actor='a', side='L', target='b', target_side='R')
        shot = dict(start=1, end=10, reaches=[dict(contact, part='upper_arm', start=1, end=2),
                                             dict(contact, part='shoulder', start=3, end=6)])
        args = motion, shot, poses, matrices, pairs
        guides = touch_guides(*args, set(), {})
        self.assertEqual(set(guides), {(f, 'a', 4) for f in range(1, 6)})
        self.assertTrue(all(guide[2] is None for guide in guides.values()))
        rows[5]['people'][1]['joints']['right_shoulder'] = point(468)
        rows[4]['people'][1]['joints']['right_shoulder'] = point(469)
        touch_guides(*args, set(), {8: {('a', 4)}})
        self.assertEqual(set(motion.touch_edges[6, 'a', 4, 1]), {7})
        self.assertFalse(touch_guides(*args, {('a', 4)}, {}))
        for row in rows:
            row['people'][1]['joints']['right_shoulder'] = point(620)
            row['people'][1]['joints']['right_elbow'] = point(640)
        self.assertFalse(touch_guides(*args, set(), {}))


TWO = L3 + '''
from contact_cast import between
from contact_solver import _pose
from support_reach import measure
second, other = actor('other', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')
for ob in other.values():
    for f in (1, 10):
        key_rotation(ob, rotation((0, 0, 0)), f)
objects['other'] = second
joints['other'] = other
definitions['other'] = dict(kind='actor')
shot['tracks']['other'] = [dict(f=1, at=[1.16, .17, .065])]
shot['support']['other'] = {'ground_z':0.}
row = dict(actor='actor', side='L', target='other', target_side='R', part='forearm', start=3, end=8)
shot['reaches'] = [row]
actors = {root.name: parts, second.name: dict(other, root=second)}
rows.extend(dict(frame=f, shot=1, people=[]) for f in frames)
motion = SourceMotion(rows, size, source, definitions)
second.location = (1.16, .17, .065)
scene.frame_set(1)
before = _pose(limbs)
receiver = _pose(other)
plan = dict(shots=[shot], objects=definitions)
timeline = dict(pts=list(frames), source_sha256='a'*64)
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class ReachMeshTests(unittest.TestCase):
    run_blender = support_fixture.ContactSupportTests.run_blender

    def test_embedded_hand_moves_from_upper_arm_to_shoulder_without_shifting_partner(self):
        self.run_blender(TWO + '''
from support_reach import fit_declared
from motion_fit import _camera, _pixels
from contact_solver import _geometry
from contact_support import _links
row.update(part='upper_arm', start=2, end=4)
shot['reaches'].append(dict(row, part='shoulder', start=5, end=8))
for f in (1, 10):
    key_rotation(limbs['upper_arm.L'], rotation((0, -28, 0)), f)
    key_rotation(limbs['forearm.L'], rotation((-14, 0, 0)), f)
second.location = (.8, -.04, 0.)
scene.frame_set(1)
before, receiver = _pose(limbs), _pose(other)
matrix = _camera(scene, camera, size)
target = _pixels(matrix, receiver[6, :3, 3])
shoulder = _pixels(matrix, before[4, :3, 3])
goal = np.stack([shoulder, .5 * (shoulder + target), target])
motion.touch_guides = {(f, 'actor', 4): (matrix, goal, None) for f in range(2, 9)}
motion.touch_pairs = dict.fromkeys(motion.touch_guides, (1, 2, 3))
motion.touch_edges = {}
motion.geometry = {a: _geometry(p) for a, p in joints.items()}
motion.links = {a: _links(dict(p, root=objects[a]), objects, shot['support']) for a, p in joints.items()}
measure(scene, shot['reaches'], joints, 'before_m')
assert max(row['before_m']) < .015 and max(h['penetration_m'] for h in between(scene, actors, 2, 8)) > .06
assert fit_declared(scene, shot, objects, joints, motion) == {'actor': list(range(2, 9))}
measure(scene, shot['reaches'], joints, 'after_m')
assert not between(scene, actors, 2, 8)
assert max(max(r['after_m']) for r in shot['reaches']) < .015
for f in frames:
    scene.frame_set(f)
    assert np.allclose(_pose(other), receiver, atol=1e-6)
    indices = [0, 1, 2, 3, 6, 7, 8, 9] if 2 <= f <= 8 else list(range(10))
    assert np.allclose(_pose(limbs)[indices], before[indices], atol=1e-6)
    assert not audit_actor(scene, parts, f, f)['contacts']
''')

    def test_missing_wrist_declared_touch_uses_mesh_and_survives_reopen(self):
        self.run_blender(TWO + '''
from contact_checks import recheck, checksum
report = solve(scene, plan, {1:objects}, {1:joints}, {1:camera}, timeline, motion=motion)
assert not report['unresolved'], report['unresolved']
assert not between(scene, actors, 1, 10)
result = report['reaches'][0]
assert min(result['before_m']) > .07 and max(result['after_m']) < .015, result
assert report['motion_fit']['actors'][root.name]['touch'] == list(range(3, 9))
for f in frames:
    scene.frame_set(f)
    after = _pose(limbs)
    assert np.allclose(_pose(other), receiver, atol=1e-6)
    if 3 <= f <= 8:
        assert abs(math.dist(*after[4:6, :3, 3]) - math.dist(*before[4:6, :3, 3])) < 1e-6
        assert np.allclose(after[5, :3, :3].T @ after[5, :3, :3], np.eye(3), atol=1e-6)
        assert np.allclose(after[[0,1,2,3,6,7,8,9]], before[[0,1,2,3,6,7,8,9]], atol=1e-6)
    else:
        assert np.allclose(after, before, atol=1e-6)
project = Path(__file__).with_suffix('.blend')
path = project.with_suffix('.json')
bpy.ops.wm.save_as_mainfile(filepath=str(project))
report['compiled'] = checksum(project)
expected = result['after_m']
result['after_m'] = [0.] * 6
path.write_text(json.dumps(report), encoding='utf-8')
bpy.ops.wm.open_mainfile(filepath=str(project))
reopened = recheck(bpy.context.scene, path, project, timeline)
assert reopened['verified'] and np.allclose(reopened['reaches'][0]['after_m'], expected, atol=1e-6)
''')

    def test_lock_and_unreachable_target_are_reported_without_forcing_contact(self):
        self.run_blender(TWO + '''
for locked, distance in ((True, 1.16), (False, 1.9)):
    limbs['forearm.L'].lock_rotation[0] = locked
    second.location.x = distance
    scene.frame_set(1)
    report = solve(scene, plan, {1:objects}, {1:joints}, {1:camera}, timeline, motion=motion)
    result = report['reaches'][0]
    assert result['before_m'] == result['after_m'] and len(report['unresolved']) == 1, report
    assert report['visibility']['risk_frames'] == list(range(3, 9)), report
    for f in frames:
        scene.frame_set(f)
        assert np.allclose(_pose(limbs), before, atol=1e-6)
''')
