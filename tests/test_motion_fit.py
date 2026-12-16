"""Observation filtering and contact-safe motion on the production L3 model."""
import copy
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as support_fixture
else:
    import test_contact_support as support_fixture

if find_spec('numpy'):
    import numpy as np

    from film_worker.motion_fit import _chain, _fit_groups, _pixels, _refine, _targets


def point(x, y, confidence=.9):
    return dict(x=x, y=y, confidence=confidence, source='pose')


def observation(frame, shot=1, identity=7):
    joints = dict(left_shoulder=point(300, 180), left_elbow=point(360, 220), left_wrist=point(420, 260))
    return dict(frame=frame, shot=shot, people=[dict(id=identity, joints=joints)])


def targets(rows, locked=(), occupied=None):
    pairs = {r['frame']: {'actor': r['people'][0]['id']} if r['people'] else {} for r in rows}
    tracks = _targets(rows, pairs, (960, 540), locked, occupied or {})
    return {k: v for k, v in tracks.items() if v}


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class MotionFitTests(unittest.TestCase):
    def test_repeat_groups_allow_blender_roundoff_but_respect_camera_and_chain_changes(self):
        frames = range(71, 76)
        poses = {f: {'actor': np.tile(np.eye(4), (10, 1, 1))} for f in frames}
        matrices = {f: np.eye(3, 4) for f in frames}
        matrices[72][:, 3] = [.0015, -.0015, .000002]
        poses[72]['actor'][4, 0, 3] += .000003
        matrices[73][0, 3] += .01
        matrices[74][2, 3] += .00001
        poses[75]['actor'][5, 0, 3] += .001
        repeats = dict.fromkeys(range(72, 76), 71)
        self.assertEqual(_fit_groups(repeats, poses, matrices, 'actor', 4), {71: [71, 72], 72: ()})
        self.assertEqual(_fit_groups(repeats, poses, matrices, 'actor', 6)[71], [71, 72, 75])

    def test_inverted_ankles_follow_only_continuous_confirmed_legs(self):
        rows = [observation(f) for f in range(1, 7)]
        for f, row in enumerate(rows, 1):
            person = row['people'][0]
            person['joints'] = {side + '_' + joint: point(x, y, .57 if f > 2 and joint == 'ankle' else .8)
                                for side, x in (('left', 350), ('right', 420))
                                for joint, y in (('shoulder', 420), ('hip', 290), ('knee', 175), ('ankle', 90))}
        key = 'actor', 2, 1, 7
        self.assertEqual(set(targets(rows)[key]), {1, 2, 3, 4, 5})
        for change in ('cut', 'missing_knee', 'cross', 'flow', 'foot_lock'):
            with self.subTest(change=change):
                case = copy.deepcopy(rows)
                p = case[2]['people'][0]['joints']
                if change == 'cut':
                    case[2]['shot'] = 2
                elif change == 'missing_knee':
                    del p['left_knee']
                elif change == 'cross':
                    p['left_ankle']['x'], p['right_ankle']['x'] = 425, 350
                elif change == 'flow':
                    p['left_ankle']['source'] = 'flow'
                occupied = {3: {('actor', 0)}} if change == 'foot_lock' else {}
                self.assertEqual(set(targets(case, occupied=occupied)[key]), {1, 2})

    def test_isolated_tips_cannot_borrow_neighbors_across_a_cut_id_change_or_gap(self):
        rows = [observation(1), observation(2, shot=2), observation(3, shot=2, identity=8),
                dict(frame=4, shot=2, people=[]), observation(5, shot=2, identity=8),
                observation(6, shot=2, identity=8)]
        groups = targets(rows)
        self.assertEqual(set(groups), {('actor', 4, 2, 8)})
        self.assertEqual(set(groups['actor', 4, 2, 8]), {5, 6})
        self.assertFalse(targets(rows, locked={('actor', 4)}))
        self.assertFalse(targets(rows, occupied={5: {('actor', 4)}}))

    def test_only_a_single_nearby_weak_direct_tip_can_bridge_good_samples(self):
        rows = [observation(f) for f in range(1, 6)]
        center = rows[2]['people'][0]['joints']
        center['left_elbow']['confidence'] = .2
        center['left_wrist']['confidence'] = .57
        key = 'actor', 4, 1, 7
        self.assertEqual(targets(rows)[key][3], (None, (420, 260)))
        for change in (dict(confidence=.54), dict(source='interpolated'), dict(x=None), dict(y=540),
                       dict(x=470, confidence=.57), dict(x=650, confidence=.95)):
            with self.subTest(change=change):
                center['left_wrist'] = dict(point(420, 260), **change)
                self.assertEqual(set(targets(rows)[key]), {1, 2, 4, 5})
        center['left_wrist'] = point(420, 260)
        center['left_shoulder']['confidence'] = .3
        self.assertNotIn(3, targets(rows)[key])
        for row in rows:
            row['people'][0]['joints']['left_wrist']['confidence'] = .58
        self.assertFalse(targets(rows))

    def test_stationary_ankle_is_airborne_only_with_evidence_of_inversion_or_lift(self):
        for shoulder, hip, ankle, state, expected in (
            (120, 240, 390, 'support_candidate', False), (120, 240, 390, 'raised_candidate', True),
            (120, 240, 100, 'unknown', False), (390, 240, 260, 'unknown', False),
            (390, 240, 100, 'support_candidate', True),
        ):
            with self.subTest(shoulder=shoulder, ankle=ankle, state=state):
                rows = [observation(f) for f in (1, 2)]
                for row in rows:
                    person = row['people'][0]
                    person['joints'] = dict(left_shoulder=point(300, shoulder), left_hip=point(300, hip),
                                            left_ankle=point(335, ankle))
                    person['foot_state'] = {'left_ankle': state}
                self.assertEqual(('actor', 0, 1, 7) in targets(rows), expected)

    def test_collision_retries_a_smaller_move_then_restores_the_pose_if_blocked(self):
        matrix = np.array([[300., 0, 0, 480], [0, -300., 0, 270], [0, 0, 0, 1.]])
        base = np.tile(np.eye(4), (10, 1, 1))
        base[5, :3, 3] = [.3, 0, 0]
        ref = np.array([.3, 0, 0])
        goal = (None, (650, 210))
        for blocked in (False, True):
            poses = {'actor': base.copy()}
            attempts = []

            def clear():
                wrist = _pixels(matrix, _chain(poses['actor'], 4, ref))[-1]
                attempts.append(wrist)
                return not blocked and wrist[1] >= 235

            result = _refine(poses, matrix, 'actor', 4, ref, goal, None, clear, 1.)
            self.assertGreater(len(attempts), 1)
            self.assertLess(attempts[0][1], 235)
            if blocked:
                self.assertIsNone(result)
                np.testing.assert_array_equal(poses['actor'], base)
            else:
                self.assertIsNotNone(result)
                wrist = _pixels(matrix, _chain(poses['actor'], 4, ref))[-1]
                np.testing.assert_allclose(wrist, attempts[-1])
                self.assertTrue(235 <= wrist[1] < 270)
                np.testing.assert_array_equal(poses['actor'][[0, 1, 2, 3, 6, 7, 8, 9]],
                                              base[[0, 1, 2, 3, 6, 7, 8, 9]])


# Generate observations and measure the baked animation with Blender's own
# projection, independently of the motion solver's camera matrix.
L3 = '''
import math
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from compile_shots import load_actor
from contact_checks import solve
from contact_solver import audit_actor
from motion_fit import SourceMotion

camera = scene.camera
camera.location = (0, -5, .9)
camera.rotation_euler = (math.pi / 2, 0, 0)
frames = range(1, 11)
for ob in limbs.values():
    for f in (1, 10):
        key_rotation(ob, rotation((0, 0, 0)), f)
scene.frame_set(1)
size = (1280, 720)
source = load_actor(here / 'assets/基础模型.blend')[0]
definitions = {'actor': dict(kind='actor')}
rows = []
motion = SourceMotion(rows, size, source, definitions)
joints = {'actor': limbs}
shot = dict(start=1, end=10, tracks={'actor': [dict(f=1, at=[0, 0, 0])]},
            support={'actor': {'ground_z': 0.}})
args = (scene, shot, objects, joints, camera)

def pixel(tag, joint=None):
    offset = Vector(motion.refs['actor'][joint]) if joint is not None else Vector()
    p = world_to_camera_view(scene, camera, limbs[tag].matrix_world @ offset)
    return p.x * size[0], (1 - p.y) * size[1]

def observe(f, cut=1):
    scene.frame_set(f)
    points = {}
    for side, prefix in (('L', 'left_'), ('R', 'right_')):
        for name, part in (('hip', 'thigh'), ('shoulder', 'upper_arm')):
            x, y = pixel(part + '.' + side)
            points[prefix + name] = dict(x=x, y=y, source='pose', confidence=.95)
    person = dict(id=7, joints=points)
    rows.append(dict(frame=f, shot=cut, people=[person]))
    return person

def reach(person):
    for side, prefix, joint, sign in (('L', 'left_', 4, 1), ('R', 'right_', 6, -1)):
        x, y = pixel('forearm.' + side, joint)
        person['joints'][prefix + 'wrist'] = dict(x=x+sign*12, y=y-36, confidence=.95, source='pose')

def compile_motion():
    plan = dict(shots=[shot], objects=definitions)
    report = solve(scene, plan, {1:objects}, {1:joints}, {1:camera}, {'pts':list(frames)}, motion=motion)
    json.dumps(report, allow_nan=False)
    assert not report['unresolved'], report
    assert report['actors'][0]['body']['after'] == audit_actor(scene, parts, 1, 10)
    return report
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class SourceMotionTests(unittest.TestCase):
    run_blender = support_fixture.ContactSupportTests.run_blender

    def test_empty_pose_hold_survives_missing_wrist_and_rejects_a_blocked_tail_as_a_group(self):
        self.run_blender(L3 + '''
shelf = box('shelf', (.6, .05, 1.4), (.08, .3, .1))
shot['support']['actor']['solids'] = ['shelf']
shot['tracks']['actor'] = [dict(f=f, at=[0, 0, 0], pose={} if f in (4, 6, 10) else {'torso': [0, 0, 0]})
                           for f in (1, 2, 4, 5, 6, 8, 10)]
initial = pixel('forearm.L', 4)
for f in frames:
    key(shelf, f, (.6, .05, 1.215 if f == 10 else 1.4))
    person = observe(f)
    rows[-1]['repeat_previous'] = f in (3, 4, 6, 9, 10)
    reach(person)
    del person['joints']['right_wrist']
    if f in (4, 5):
        del person['joints']['left_wrist']
    if f == 3:
        person['joints']['left_wrist']['y'] += 16
fit = compile_motion()['motion_fit']
assert fit['actors'] == {root.name: {'left_wrist': [1, 2, 3, 4, 7]}}, fit
for f in frames:
    scene.frame_set(f)
    actual = pixel('forearm.L', 4)
    if f == 2:
        held = actual
        assert math.dist(initial, held) > 15
    if f in (3, 4):
        assert math.dist(held, actual) < 1e-4, (f, held, actual)
    if f in (5, 6, 8, 9, 10):
        assert math.dist(initial, actual) < 1e-4, (f, initial, actual)
''')

    def test_planted_edge_protects_both_adjacent_ankle_holds(self):
        self.run_blender(L3 + '''
shot['tracks']['actor'] = [dict(f=f, at=[0, 0, .25], pose={} if f in (4, 6) else {'torso': [0, 0, 0]})
                           for f in (1, 3, 4, 5, 6)]
key(root, 1, (0, 0, .25))
for f in frames:
    person = observe(f)
    rows[-1]['repeat_previous'] = f in (4, 6)
    x, y = pixel('shin.L', 0)
    person['joints']['left_ankle'] = dict(x=x+45, y=y, confidence=.95, source='pose')
    person['foot_state'] = {'left_ankle': 'raised_candidate'}
motion.frame_cast(*args)
motion.fit_free(*args, {root.name: {4}})
fit = motion.summary()
assert fit['actors'] == {root.name: {'left_ankle': [1, 2, 7, 8, 9, 10]}}, fit
for f in range(3, 7):
    scene.frame_set(f)
    assert math.dist(pixel('shin.L', 0), (x, y)) < 1e-4, f
''')

    def test_floor_visibility_is_evaluated_after_an_empty_opening_shot(self):
        self.run_blender(L3 + '''
from compile_shots import span
floor = box('floor', (0, 0, -.1), (4, 4, .2))
for ob in (floor, *parts.values()):
    span(ob, 5, 10, 10)
first = dict(start=1, end=4, tracks={})
second = dict(start=5, end=10, tracks={'actor': [dict(f=5, at=[0, 0, 0])], 'floor': []})
rows.extend(dict(frame=f, shot=1, people=[]) for f in range(1, 5))
for f in range(5, 11):
    person = observe(f, 2)
    x, y = pixel('shin.L', 0)
    person['joints']['left_ankle'] = dict(x=x+45, y=y, confidence=.95, source='pose')
    person['foot_state'] = {'left_ankle': 'raised_candidate'}
scene.frame_set(4)
assert floor.hide_render
report = solve(scene, dict(shots=[first, second]), {1:{}, 5:objects}, {1:{}, 5:joints},
               {1:camera, 5:camera}, {'pts':list(frames)}, motion=motion)
assert motion.links['actor'].ground == dict(source='mesh', object=floor.name), motion.links['actor'].ground
assert report['motion_fit']['paired_frames'] == 6 and not report['motion_fit']['corrected_numbers'], report
''')

    def test_camera_cut_keeps_both_poses_but_occlusion_tapers_to_the_authored_wrist(self):
        self.run_blender(L3 + '''
initial = pixel('forearm.L', 4)
for f in frames:
    person = observe(f, 1 if f <= 4 else 2)
    reach(person)
    del person['joints']['right_wrist']
    wrist = person['joints']['left_wrist']
    if f <= 4:
        wrist.update(x=initial[0]-24, y=initial[1]+36)
    if f == 7:
        wrist['source'] = 'interpolated'
fit = compile_motion()['motion_fit']
assert fit['corrected_numbers'] == [f for f in frames if f != 7], fit
for f in frames:
    scene.frame_set(f)
    actual = pixel('forearm.L', 4)
    target = rows[f-1]['people'][0]['joints']['left_wrist']
    if f == 7:
        assert math.dist(actual, initial) < 1e-4, actual
    elif f in (6, 8):
        assert 10 < math.dist(actual, initial) < 30, (f, actual)
    else:
        assert math.dist(actual, (target['x'], target['y'])) < 5, (f, actual)
''')

    def test_lowering_shelf_limits_then_blocks_the_same_reach(self):
        self.run_blender(L3 + '''
shelf = box('shelf', (.6, .05, 1.4), (.08, .3, .1))
shot['support']['actor']['solids'] = ['shelf']
initial = pixel('forearm.L', 4)
for f in frames:
    key(shelf, f, (.6, .05, 1.4 if f <= 3 else 1.25 if f <= 6 else 1.215))
    person = observe(f)
    reach(person)
    del person['joints']['right_wrist']
report = compile_motion()
assert report['motion_fit']['corrected_numbers'] == list(range(1, 7)), report
after = audit_support(scene, parts, 1, 10, objects=objects, support=shot['support'])
assert after == report['actors'][0]['support']['after'] and not after['contacts'], after
for f in frames:
    scene.frame_set(f)
    distance = math.dist(initial, pixel('forearm.L', 4))
    if f <= 3:
        assert distance > 32, (f, distance)
    elif f <= 6:
        assert 1 < distance < 30, (f, distance)
    else:
        assert distance < 1e-4, (f, distance)
''')

    def test_fits_free_wrist_without_disturbing_held_hand_or_timed_grip(self):
        self.run_blender(L3 + '''
from contact_solver import _pose
from contact_support import _tip
for f in frames:
    reach(observe(f))
left = box('held', (.7, 0, 1.1), (.06, .05, .04))
fore = limbs['forearm.R']
tip = fore.matrix_world @ Vector(_tip(fore))
token = box('token', list(tip + Vector((0, 0, .02))), (.08, .06, .04))
definitions.update(held=dict(kind='box'), token=dict(kind='box', size=[.08,.06,.04]))
shot['tracks'].update(held=[], token=[])
shot['support']['actor']['held'] = {'held': 'L'}
shot['handoffs'] = [dict(actor='actor', side='R', object='token', start=4, end=7)]
scene.frame_set(1)
motion.frame_cast(*args)
ranks = motion.grip_ranks(scene, shot, joints, camera)
rank = ranks[4]['actor', 6]
up = np.array([[0., .2, 0.], [0., 0., 0.]])
cost = rank(_pose(limbs), [up, -up])
assert cost[0] < cost[1], cost
grip = rank.surface(token)
assert grip is not None and (grip - token.location).length < .06, grip
assert rank.surface(left) is None
original = capture(scene)
before = {ob: ob.matrix_world.copy() for ob in (camera, left, token, *parts.values())}
report = compile_motion()
changed = [1, 2, 3, 8, 9, 10]
fit = report['motion_fit']
assert fit['paired_frames'] == fit['paired_person_frames'] == 10, fit
assert fit['actors'] == {root.name: {'right_wrist': changed}} and fit['corrected_numbers'] == changed, fit
assert max(report['handoffs'][0]['after_m']) < 1e-5
assert_unchanged(scene, original)
for f in frames:
    scene.frame_set(f)
    for ob, matrix in before.items():
        if f in changed and ob in (fore, limbs['upper_arm.R']):
            continue
        assert np.allclose(ob.matrix_world, matrix, atol=1e-6), (f, ob.name)
    target = rows[f-1]['people'][0]['joints']['right_wrist']
    error = math.dist(pixel('forearm.R', 6), (target['x'], target['y']))
    assert (error < 5 if f in changed else error > 35), (f, error)
''')

    def test_locked_rotation_or_an_attachment_preserves_the_whole_arm(self):
        self.run_blender(L3 + '''
for f in frames:
    reach(observe(f))
before = {ob: ob.matrix_world.copy() for ob in limbs.values()}
for tag in ('upper_arm.L', 'forearm.R'):
    limbs[tag].lock_rotation[1] = True
motion.frame_cast(*args)
assert not motion.fit_free(*args, {'actor': set()})
assert motion.summary()['paired_frames'] == 10
for tag in ('upper_arm.L', 'forearm.R'):
    limbs[tag].lock_rotation[1] = False
box('badge', (.12, 0, -.1), (.02, .03, .02), limbs['forearm.L'])
motion.frame_cast(*args)
assert motion.fit_free(*args, {'actor': set()}) == {root.name}
assert motion.summary()['actors'] == {root.name: {'right_wrist': list(frames)}}
for f in frames:
    scene.frame_set(f)
    for ob, matrix in before.items():
        if ob not in (limbs['upper_arm.R'], limbs['forearm.R']):
            assert np.allclose(ob.matrix_world, matrix, atol=1e-6), (f, ob.name)
''')

    def test_actual_floor_and_planted_edges_override_ankle_observations_during_flip(self):
        self.run_blender(L3 + '''
before = {}
for f in frames:
    inverted = f >= 5
    key(root, f, (0, 0, 1.8 if inverted else 0))
    key_rotation(root, rotation((0, 180 if inverted else 0, 0)), f)
    person = observe(f, 2 if inverted else 1)
    before[f] = pixel('shin.L', 0)
    x, y = before[f]
    person['joints']['left_ankle'] = dict(x=x-45 if inverted else x+45, y=y, confidence=.95, source='pose')
    person['foot_state'] = {'left_ankle': 'support_candidate' if inverted else 'raised_candidate'}
motion.frame_cast(*args)
assert motion.fit_free(*args, {'actor': {6}}) == {root.name}
changed = [5, 8, 9, 10]
assert motion.summary()['actors'] == {root.name: {'left_ankle': changed}}, motion.summary()
for f in frames:
    scene.frame_set(f)
    x, y = pixel('shin.L', 0)
    if f in changed:
        assert math.dist((x, y), (before[f][0]-45, before[f][1])) < 5, (f, x, y)
    else:
        assert math.dist((x, y), before[f]) < 1e-4, (f, x, y)
assert not audit_actor(scene, parts, 1, 10)['contacts']
assert not audit_support(scene, parts, 1, 10, objects=objects, support=shot['support'])['contacts']
''')
