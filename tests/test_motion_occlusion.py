"""Short gaps on otherwise observed free limbs, including the baked L3 pose."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    from film_worker.motion_fit import CHAINS, _occluded, _targets


def sweep(j):
    root, middle, tip = CHAINS[j]
    other = CHAINS[j ^ 2][0]
    rows, pairs, projected = [], {}, {}
    for f in range(11, 18):
        lift = 80 - 20 * min(4, (f - 14)**2)
        points = {root: (300, 270), other: (200, 270), middle: (360, 210 - lift / 2), tip: (420, 150 - lift)}
        projected[f] = {'actor': points}
        joints = {k: fixture.point(*p) for k, p in points.items()}
        joints[middle]['x'] += f - 10
        joints[tip]['x'] += 2 * (f - 10)
        if f in (13, 14):
            del joints[tip]
        if f in (14, 15):
            joints[middle] = dict(source='unknown')
        person = dict(id=7, joints=joints, foot_state={tip: 'raised_candidate' if tip in joints else 'unknown'})
        rows.append(dict(frame=f, time_s=(f - 11) / 24, shot=1, people=[person]))
        pairs[f] = {'actor': 7}
    return dict(rows=rows, pairs=pairs, projected=projected, size=(960, 540), key=('actor', j, 1, 7),
                occupied={}, bottom=[.25] * len(rows), planted=set(), fps=24)


def infer(rows, pairs, projected, size, key, occupied, **options):
    tracks = _targets(rows, pairs, size, (), occupied, projected)
    return _occluded(rows, pairs, projected, size, key, tracks.get(key, {}), occupied, **options)


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class OcclusionTests(unittest.TestCase):
    def test_preserve_apex_and_each_direct_point_on_either_side(self):
        for j in CHAINS:
            with self.subTest(j=j):
                case = sweep(j)
                _, middle, tip = CHAINS[j]
                rows = case['rows']
                rows[2]['people'][0]['joints'][middle]['x'] = 367
                rows[3]['time_s'] = 2.5 / 24
                rows[4]['people'][0]['joints'][tip]['x'] = 438
                result = infer(**case)
                self.assertEqual(result[13], (((367, 180), (426, 90)), [tip]))
                self.assertEqual(result[14], (((363.5, 170), (427, 70)), [middle, tip]))
                self.assertEqual(result[15], (((365, 180), (438, 90)), [middle]))
                self.assertNotIn(tip, rows[3]['people'][0]['joints'])

    def test_require_continuity_of_time_identity_side_and_motion(self):
        for change in ('cut', 'repeat', 'id', 'reversal', 'duration', 'fps', 'occupied', 'weak_anchor',
                       'direct_outlier', 'lost_shoulder', 'jump'):
            with self.subTest(change=change):
                case = sweep(4)
                rows = case['rows']
                gap = rows[3]
                points = gap['people'][0]['joints']
                if change == 'cut':
                    gap['shot'] = 2
                elif change == 'repeat':
                    gap['repeat_previous'] = True
                elif change == 'id':
                    gap['people'][0]['id'] = case['pairs'][14]['actor'] = 8
                elif change == 'reversal':
                    points['left_shoulder'], points['right_shoulder'] = points['right_shoulder'], points['left_shoulder']
                elif change == 'duration':
                    rows[5]['time_s'] += .25
                elif change == 'fps':
                    case['fps'] = 12
                elif change == 'occupied':
                    case['occupied'][14] = {('actor', 4)}
                elif change == 'weak_anchor':
                    rows[0]['people'][0]['joints']['left_elbow']['confidence'] = .57
                elif change == 'direct_outlier':
                    points['left_wrist'] = fixture.point(850, 360)
                elif change == 'lost_shoulder':
                    del points['left_shoulder']
                elif change == 'jump':
                    rows[5]['people'][0]['joints']['left_wrist']['x'] += 60
                self.assertFalse(infer(**case))

    def test_ankle_requires_floor_clearance_and_no_contact_evidence(self):
        for change in ('planted', 'floor', 'support_candidate', 'slide_candidate'):
            with self.subTest(change=change):
                case = sweep(0)
                if change == 'planted':
                    case['planted'].add(13)
                elif change == 'floor':
                    case['bottom'][3] = .01
                else:
                    case['rows'][3]['people'][0]['foot_state']['left_ankle'] = change
                self.assertFalse(infer(**case))

    def test_repeated_gap_shares_one_estimate_and_checks_every_frame(self):
        case = sweep(4)
        rows = case['rows']
        for i in (2, 3, 4):
            person = rows[i]['people'][0]
            for name in ('left_elbow', 'left_wrist'):
                person['joints'].pop(name, None)
            case['projected'][11 + i] = case['projected'][14]
            rows[i]['repeat_previous'] = i > 2
        result = infer(**case)
        self.assertEqual(list(result), [13, 14, 15])
        self.assertEqual(result[13], result[14])
        self.assertEqual(result[13], result[15])
        case['occupied'][14] = {('actor', 4)}
        self.assertFalse(infer(**case))
        case['occupied'].clear()
        rows[4]['excluded'] = True
        self.assertFalse(infer(**case))
        rows[4]['excluded'] = False
        # Two identical pictures do not constitute two independent anchors.
        rows[1]['repeat_previous'] = True
        self.assertFalse(infer(**case))

    def test_repeated_flanks_need_distinct_neighbors_and_real_elapsed_time(self):
        case = sweep(4)
        rows = case['rows']
        for i, source in ((2, 1), (4, 5)):
            rows[i]['people'] = rows[source]['people']
            case['projected'][i + 11] = case['projected'][source + 11]
        rows[2]['repeat_previous'] = rows[5]['repeat_previous'] = True
        self.assertEqual(list(infer(**case)), [14])
        rows[4]['time_s'] = rows[3]['time_s'] + .16
        self.assertFalse(infer(**case))
        rows[4]['time_s'] = rows[3]['time_s'] - .01
        self.assertFalse(infer(**case))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class BakedOcclusionTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_airborne_leg_follows_the_lift_until_a_planted_edge(self):
        self.run_blender(fixture.L3 + '''
before = {}
for f in frames:
    key(root, f, (0, 0, .45 if f == 5 else .25))
    person = observe(f)
    before[f] = pixel('shin.L', 0)
    if f not in (4, 5, 8):
        x, y = before[f]
        u, v = pixel('shin.L')
        person['joints'].update(left_knee=dict(x=u+18, y=v, confidence=.95, source='pose'),
                                left_ankle=dict(x=x+36, y=y, confidence=.95, source='pose'))
        person['foot_state'] = {'left_ankle': 'raised_candidate'}
motion.frame_cast(*args)
motion.fit_free(*args, {root.name: {8}})
fit = motion.summary()
assert fit['inferred'] == {root.name: {'left_knee': [4, 5], 'left_ankle': [4, 5]}}, fit
for f in (4, 5, 8, 9):
    scene.frame_set(f)
    x, y = before[f]
    actual = pixel('shin.L', 0)
    if f in (8, 9):
        assert math.dist(before[f], actual) < 1e-4, (f, actual)
    else:
        assert math.dist((x+36, y), actual) < 6, (f, before[f], actual)
''')

    def test_only_safe_baked_inferences_are_reported(self):
        self.run_blender(fixture.L3 + '''
shelf = box('shelf', (.6, .05, 1.4), (.08, .3, .1))
shot['support']['actor']['solids'] = ['shelf']
initial = pixel('forearm.L', 4)
for f in frames:
    key(shelf, f, (.6, .05, 1.215 if f == 8 else 1.4))
    person = observe(f)
    if f not in (4, 5, 8):
        reach(person)
        del person['joints']['right_wrist']
    if f not in (5, 8):
        x, y = pixel('forearm.L')
        person['joints']['left_elbow'] = dict(x=x+6, y=y-18, confidence=.95, source='pose')
fit = compile_motion()['motion_fit']
assert fit['inferred'] == {root.name: {'left_wrist': [4, 5], 'left_elbow': [5]}}, fit
assert fit['corrected_numbers'] == [f for f in frames if f != 8], fit
for f in frames:
    scene.frame_set(f)
    actual = pixel('forearm.L', 4)
    if f == 8:
        assert math.dist(initial, actual) < 1e-4, actual
    else:
        assert math.dist(actual, (initial[0]+12, initial[1]-36)) < 6, (f, initial, actual)
''')
