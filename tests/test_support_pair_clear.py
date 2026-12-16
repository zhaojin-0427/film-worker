"""A pre-contact crossing and an airborne shin must leave the declared hold intact."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
    from .test_support_shin import SCENE
else:
    import test_contact_support as fixture
    from test_support_shin import SCENE


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class PairEvidenceTests(unittest.TestCase):
    def test_crossings_need_two_guards_and_never_bridge_a_cut(self):
        from film_worker.support_pair_clear import _windows

        rows = {f: {'shot': 3} for f in range(30, 61)}
        hits = {32, 33, 38, 39, 40, 46, 55, 56, 57}
        rows[58]['shot'] = 4
        ((run, frames, weights),) = _windows(hits, rows, rows, 24)
        self.assertEqual(run, [38, 39, 40])
        self.assertEqual(frames, range(35, 44))
        self.assertEqual((weights[34], weights[44]), (0., 0.))
        self.assertAlmostEqual(weights[36], weights[42])
        self.assertTrue(all(weights[f] == 1. for f in run))
        rows[35]['excluded'] = True
        self.assertFalse(list(_windows(hits, rows, rows, 24)))

    def test_missing_match_does_not_hide_support_or_allow_an_identity_switch(self):
        from film_worker.support_pair_clear import _airborne

        frames = range(5, 10)
        pairs = {f: {'lead': 12} for f in frames}
        rows = {f: {'people': [{'id': 12}]} for f in frames}
        pairs[6] = {}
        self.assertTrue(_airborne(rows, pairs, ('lead', 2), frames, 12))
        rows[6]['people'][0]['foot_state'] = {'right_ankle': 'support_candidate'}
        self.assertFalse(_airborne(rows, pairs, ('lead', 2), frames, 12))
        self.assertTrue(_airborne(rows, pairs, ('lead', 0), frames, 12))
        pairs[9] = {'lead': 9}
        self.assertFalse(_airborne(rows, pairs, ('lead', 0), frames, 12))

    def test_arc_preserves_parented_elbow_length_during_a_turn(self):
        import numpy as np
        from film_worker.support_pair_clear import _arc_samples

        start = np.tile(np.eye(4), (3, 1, 1))
        start[1, 0, 3] = .3
        end = start.copy()
        end[0, :2, :2] = [[0., -1.], [1., 0.]]
        end[1, :2, 3] = [0., .3]
        arc = _arc_samples(start[None], end)
        np.testing.assert_allclose(arc(0.)[0], start)
        np.testing.assert_allclose(arc(1.)[0], end, atol=1e-8)
        mid = arc(.5)[0]
        self.assertAlmostEqual(float(np.linalg.norm(mid[1, :3, 3])), .3)
        np.testing.assert_allclose(mid[1, :3, :3], np.eye(3), atol=1e-8)


CROSSING = SCENE + '''
from contact_math import moved
from motion_fit import CHAINS, _chain
from support_pair_clear import clear_pair

# Different arm sides and root names. A hand/torso overlap during the hold
# is left for the grip pass, even when it is deeper than the shin crossing.
key(other, 1, (.81, .04, 0))
hits = between(scene, cast, 1, 14)
assert any(h['frame'] == 1 and h['severe'] for h in hits)
motion.frame_cast(scene, shot, objects, joints, camera)
shot['reaches'] = [dict(actor='actor', side='L', target='partner', target_side='R', start=6, end=9, part='shoulder')]
planted = {root.name: set(), other.name: set()}
matrices, pairs, original = {}, {}, {}
for f in frames:
    scene.frame_set(f)
    matrices[f] = _camera(scene, camera, size)
    pairs[f] = {'actor': 10, 'partner': 20}
    original[f] = {a: _pose(group) for a, group in joints.items()}
    for a, j, bend in [('actor', 4, 36), ('partner', 6, -36)]:
        delta = np.zeros((8, 3))
        delta[j, 0] = np.radians(bend)
        delta[0, 1] = np.radians(8)
        target = moved(original[f][a], delta)[0]
        kp = {}
        for n in ((0, j) if a == 'actor' else (j,)):
            pixels = _pixels(matrices[f], _chain(target, n, motion.refs[a][n]))
            for tag, (x, y) in zip(CHAINS[n], pixels):
                kp[tag] = dict(source='pose', x=float(x), y=float(y), confidence=.9)
        rows[f - 1]['people'].append(dict(id=pairs[f][a], joints=kp))
occupied = {f: {('actor', 4), ('partner', 6)} for f in range(6, 10)}
motion.extension_context = matrices, pairs, set(), occupied, {}

def attempt():
    scene.frame_set(4, subframe=.25)
    result = clear_pair(motion, scene, shot, objects, joints, planted)
    assert scene.frame_current == 4 and scene.frame_subframe == .25
    return result
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class PairBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_crossings_clear_while_authored_hold_roots_and_other_limbs_are_preserved(self):
        self.run_blender(CROSSING + '''
result = attempt()
assert result == {root.name: [1, *range(3, 13)], other.name: [1]}, result
remaining = [h for h in hits if h['frame'] != 1 and 'shin.' not in h['a']]
assert remaining and between(scene, cast, 1, 14) == remaining
for f in frames:
    scene.frame_set(f)
    for a, group in joints.items():
        edited = {4, 5} if a == 'actor' else {6, 7}
        if f != 1:
            edited = {0, 1} if a == 'actor' and 3 <= f <= 12 else set()
        keep = sorted(set(range(10)) - edited)
        np.testing.assert_allclose(_pose(group)[keep], original[f][a][keep], atol=1e-6)
assert not attempt()
''')

    def test_no_partial_keys_around_support_locks_occupied_hands_or_weak_observations(self):
        self.run_blender(CROSSING + '''
planted[root.name].add(2)
occupied[1] = {('partner', 6)}
assert not attempt()
del occupied[1]
second['forearm.R'].lock_rotation[0] = True
assert not attempt()
second['forearm.R'].lock_rotation[0] = False
rows[0]['people'][1]['ambiguous'] = True
assert not attempt()
planted[root.name].clear()
motion.links['actor'].shoes['L'] = other
assert not attempt()
motion.links['actor'].shoes.clear()
motion.links['actor'].ground['z'] = .085
assert not attempt()
assert between(scene, cast, 1, 14) == hits
''')
