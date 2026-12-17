"""Long free-chain gaps, including a disappearance followed by a tracker reset."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture

if find_spec('numpy'):
    from film_worker.motion_fit import CHAINS, _empty_rows, _occluded, _targets
    from film_worker.motion_pairing import pair_tracks


SIZE = (960, 540)


def sweep(j=4, *, disappear=False, reset=False):
    rows, projected = [], {}
    root, middle, tip = CHAINS[j]
    for i in range(16):
        f = 31 + i
        x = 300 + 2 * i
        lift = 50 - (i - 7)**2
        image = dict(left_shoulder=(x, 160), right_shoulder=(x-80, 160),
                     left_hip=(x, 270), right_hip=(x-80, 270))
        y = image[root][1]
        image.update({middle: (x+40, y+60-lift/2), tip: (x+80, y+120-lift)})
        projected[f] = {'actor': image}
        points = {k: fixture.point(*p) for k, p in image.items()}
        points[middle]['x'] += 4 + i
        points[tip]['x'] += 2 * (4 + i)
        gap = 2 <= i < 14
        if gap:
            del points[middle], points[tip]
        person = dict(id=9 if reset and i >= 14 else 7, joints=points,
                      foot_state={tip: 'unknown' if gap else 'raised_candidate'})
        rows.append(dict(frame=f, time_s=i / 24, shot=2, people=[] if gap and disappear else [person]))
    return dict(rows=rows, projected=projected, key=('actor', j, 2, 7), occupied={},
                bottom=[.12] * len(rows), planted=set(), fps=24)


def recover(rows, projected, key, occupied, **options):
    pairs = pair_tracks(rows, projected, *SIZE)
    tracks = _targets(rows, pairs, SIZE, (), occupied, projected)
    return _occluded(rows, pairs, projected, SIZE, key, tracks.get(key, {}), occupied, tracks=tracks, **options)


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class RecoveryTests(unittest.TestCase):
    def test_half_second_preserves_the_draft_arc_and_each_observed_joint(self):
        for j, (_, middle, tip) in CHAINS.items():
            with self.subTest(tip=tip):
                case = sweep(j)
                case['rows'][7]['people'][0]['joints'][middle] = fixture.point(369, 200 if j >= 4 else 310)
                result = recover(**case)
                self.assertEqual(list(result), list(range(33, 45)))
                self.assertEqual(result[38], (((369, 200 if j >= 4 else 310), (416, 230 if j >= 4 else 340)), [tip]))
                self.assertEqual(result[39][1], [middle, tip])

    def test_complete_loss_and_disjoint_reset_never_supply_an_id_in_the_gap(self):
        for reset in (False, True):
            case = sweep(disappear=True, reset=reset)
            before = pair_tracks(case['rows'], case['projected'], *SIZE)
            self.assertEqual(list(recover(**case)), list(range(33, 45)))
            self.assertEqual(before, pair_tracks(case['rows'], case['projected'], *SIZE))
            self.assertTrue(all(not before[f] for f in range(33, 45)))
            self.assertTrue(all(not r['people'] for r in case['rows'][2:14]))

    def test_veto_conflicting_identity_timing_and_projection(self):
        for change in ('cut', 'excluded', 'overlap', 'weak', 'prior_repeat', 'next_repeat', 'teleport',
                       'ambiguous', 'competitor', 'return', 'missing_projection', 'time', 'fps', 'occupied',
                       'opposing', 'duplicate_time', 'box_only'):
            with self.subTest(change=change):
                case = sweep(disappear=True, reset=True)
                rows, draft = case['rows'], case['projected']
                if change == 'cut':
                    rows[6]['shot'] = 3
                elif change == 'excluded':
                    rows[6]['excluded'] = True
                elif change == 'overlap':
                    rows[0]['people'].append(dict(id=9, joints={}))
                elif change == 'weak':
                    rows[0]['people'][0]['joints']['left_wrist']['confidence'] = .56
                elif change == 'prior_repeat':
                    rows[1]['repeat_previous'] = True
                elif change == 'next_repeat':
                    rows[-1]['repeat_previous'] = True
                elif change == 'teleport':
                    draft[37]['actor']['left_hip'] = (600, 270)
                elif change == 'ambiguous':
                    rows[6]['people'] = [dict(rows[0]['people'][0], id=3, ambiguous=True)]
                elif change == 'competitor':
                    draft[37]['other'] = draft[37]['actor']
                elif change == 'return':
                    rows[6]['people'] = [dict(id=7, joints={})]
                elif change == 'missing_projection':
                    del draft[37]
                elif change == 'time':
                    rows[14]['time_s'] += .01
                elif change == 'fps':
                    case['fps'] = 23
                elif change == 'occupied':
                    case['occupied'][37] = {('actor', 4)}
                elif change == 'opposing':
                    for row in rows[-2:]:
                        row['people'][0]['joints']['left_wrist']['x'] -= 60
                elif change == 'duplicate_time':
                    rows[1]['time_s'] = rows[0]['time_s']
                elif change == 'box_only':
                    rows[6]['people'] = [dict(id=3, box=[250, 100, 380, 400], ambiguous=True, joints={})]
                self.assertFalse(recover(**case))

    def test_only_a_verified_common_translation_can_explain_the_apparent_jump(self):
        case = sweep(disappear=True, reset=True)
        before = case['projected']
        matches = pair_tracks(case['rows'], before, *SIZE)
        shifted = {f: {'actor': {k: (x, y-3*(f-31)) for k, (x, y) in actors['actor'].items()}}
                   for f, actors in before.items()}
        case['projected'] = shifted
        self.assertFalse(recover(**case))
        case['initial'] = before, matches
        self.assertEqual(list(recover(**case)), list(range(33, 45)))
        shifted[37]['actor']['left_wrist'] = (425, 225)
        self.assertFalse(recover(**case))
        shifted[37]['actor']['left_wrist'] = (392, 213)
        self.assertEqual(list(recover(**case)), list(range(33, 45)))
        matches[45]['actor'] = 11
        self.assertFalse(recover(**case))

    def test_empty_samples_require_a_bounded_window_within_one_shot(self):
        rows = sweep(disappear=True)['rows']
        self.assertEqual(_empty_rows(rows, 24), rows[2:-2])
        self.assertFalse(_empty_rows(rows[:-2], 24))
        self.assertFalse(_empty_rows(rows[2:], 24))
        self.assertFalse(_empty_rows(rows, 23))
        rows[9]['shot'] = 3
        self.assertFalse(_empty_rows(rows, 24))

    def test_projected_crossing_veto_is_independent_of_anatomical_labels(self):
        for swapped in (False, True):
            case = sweep(disappear=True, reset=True)
            for f, cast in case['projected'].items():
                cast['other'] = {}
                for side, opposite in (('left_', 'right_'), ('right_', 'left_')):
                    for part in ('hip', 'shoulder'):
                        x, y = cast['actor'][(opposite if swapped else side)+part]
                        cast['other'][side+part] = x, y+(f-38)*18
            self.assertFalse(recover(**case))

    def test_floor_support_and_visible_conflicts_protect_a_lost_ankle(self):
        for change in ('plant', 'floor', 'support', 'side', 'weak_point'):
            with self.subTest(change=change):
                case = sweep(0)
                person = case['rows'][6]['people'][0]
                if change == 'plant':
                    case['planted'].add(37)
                elif change == 'floor':
                    case['bottom'][6] = .005
                elif change == 'support':
                    person['foot_state']['left_ankle'] = 'support_candidate'
                elif change == 'side':
                    person['joints']['left_hip']['x'] -= 100
                elif change == 'weak_point':
                    person['joints']['left_ankle'] = fixture.point(410, 350, .3)
                self.assertFalse(recover(**case))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class BakedRecoveryTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_unobserved_repeated_group_checks_each_collision_before_baking(self):
        self.run_blender(fixture.L3 + '''
scene.render.fps = 15
shelf = box('shelf', (.6, .05, 1.4), (.08, .3, .1))
shot['support']['actor']['solids'] = ['shelf']
initial = pixel('forearm.L', 4)
for f in frames:
    key(shelf, f, (.6, .05, 1.215 if f == 6 else 1.4))
    key(root, f, (.001 if f == 4 else .0003 if f == 8 else 0, 0, 0))
    person = observe(f)
    rows[-1]['repeat_previous'] = f in (4, 6, 8)
    if 3 <= f <= 8:
        rows[-1]['people'] = []
    else:
        person['id'] = 8 if f >= 9 else 7
        reach(person)
        del person['joints']['right_wrist']
        x, y = pixel('forearm.L')
        person['joints']['left_elbow'] = dict(x=x+6, y=y-18, confidence=.95, source='pose')
motion.frame_cast(*args)
motion.fit_free(*args, {root.name: set()})
fit = motion.summary()
assert fit['paired_person_frames'] == fit['paired_frames'] == 4, fit
assert fit['inferred'] == {root.name: {'left_wrist': [7, 8], 'left_elbow': [7, 8]}}, fit
for f in range(3, 10):
    scene.frame_set(f)
    actual = pixel('forearm.L', 4)
    if f in (3, 4, 5, 6):
        assert math.dist(initial, actual) < .5, (f, actual)
    else:
        assert math.dist((initial[0]+12, initial[1]-36), actual) < 6, (f, actual)
''')

    def test_frame_cast_and_support_use_the_same_bounded_missing_frames(self):
        self.run_blender(fixture.L3 + '''
from unittest.mock import patch
import support_inversion
scene.render.fps = 15
for f in frames:
    person = observe(f)
    if 3 <= f <= 8:
        rows[-1]['people'] = []
    else:
        person['id'] = 8 if f >= 9 else 7
        reach(person)
        del person['joints']['right_wrist']
        x, y = pixel('forearm.L')
        person['joints']['left_elbow'] = dict(x=x+6, y=y-18, confidence=.95, source='pose')
motion.frame_cast(*args)
reference, original = motion.initial_cast
assert sorted(reference) == list(frames)
assert all(not original[f] for f in range(3, 9))
for f in frames:
    key(root, f, (.11 if f <= 2 else -.11 if f >= 9 else 0., 0, 0))
with patch('support_inversion.reserve_plants', wraps=support_inversion.reserve_plants) as reserve:
    motion.fit_free(*args, {root.name: set()})
    assert any(set(range(3, 9)) <= set(call.args[1]) for call in reserve.call_args_list), reserve.call_args_list
fit = motion.summary()
assert fit['paired_person_frames'] == 4, fit
assert fit['inferred'][root.name]['left_wrist'] == list(range(3, 9)), fit
''')
