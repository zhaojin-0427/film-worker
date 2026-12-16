"""A deep arm overlap must not suppress independent airborne shin clearance."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy in Blender or the motion environment')
class ShinTests(unittest.TestCase):
    def test_only_contiguous_shin_pairs_with_a_severe_sample(self):
        from film_worker.support_shin import _runs

        def hit(f, a='shin.R', b='shin.L', severe=True):
            return dict(frame=f, a='first · lead · ' + a, b='second · ' + b, severe=severe)

        rows = [hit(1), hit(2, 'forearm.R', 'torso'), hit(3, severe=False), hit(4), hit(5, b='forearm.L'),
                hit(6, 'shin.L', severe=False), hit(7, 'shin.L', severe=False), hit(8)]
        self.assertEqual(list(_runs(rows)), [((('first · lead', 2), ('second', 0)), 3, 4)])

    def test_swept_shins_detect_between_frame_crossing_and_ignore_common_motion(self):
        from itertools import product
        from types import SimpleNamespace

        import numpy as np

        from film_worker.support_shin import _relative_shins, penetration

        shin = SimpleNamespace(vertices=np.array(list(product((-.06, .06), (-.06, .06), (-.2, .2)))))

        def sweep(x, y):
            left, right = np.eye(4), np.eye(4)
            left[0, 3], right[0, 3] = x, y
            pair = _relative_shins(left, right, (shin, shin))
            self.assertIsNone(penetration(*pair))
            return pair

        start = sweep(0., .14)
        for end, overlap in ((sweep(.18, .32), False), (sweep(.18, .04), True)):
            hulls = [np.vstack(points) for points in zip(start, end)]
            self.assertEqual(bool(penetration(*hulls)), overlap)


SCENE = '''
import math
import numpy as np
from compile_shots import load_actor, pose
from contact_cast import between, repair_cast
from contact_solver import _pose, audit_actor
from contact_support import _tip
from motion_fit import SourceMotion, _camera, _pixels
from support_shin import resolve_shins

camera = scene.camera
camera.location = (0, -5, 1.)
camera.rotation_euler = (math.pi / 2, 0, 0)
camera.data.lens = 32
scene.frame_end = 14
scene.render.resolution_x, scene.render.resolution_y = size = (1280, 720)
source = load_actor(here / 'assets/基础模型.blend')[0]
other, second = actor('other', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['partner'] = other
cast = {root.name: parts, other.name: dict(second, root=other)}
joints = {'actor': limbs, 'partner': second}
frames = range(1, 15)
rows = [dict(frame=f, shot=2, people=[]) for f in frames]
definitions = {k: dict(kind='actor') for k in joints}
motion = SourceMotion(rows, size, source, definitions)
shot = dict(start=1, end=14, support={k: dict(ground_z=0.) for k in joints},
            tracks={k: [dict(f=1, at=[0, 0, 0])] for k in joints})
arms = {'upper_arm.L': (0, -57, 0), 'upper_arm.R': (0, 57, 0)}
pose(limbs, dict(pose={**arms, 'thigh.L': (-12, -20, 0), 'shin.L': (22, 0, 0)}), 1, True)
pose(second, dict(pose=arms), 1, True)
key(root, 1, (0, 0, .04))
for f in frames:
    key(other, f, (.53, .08, 0) if 6 <= f <= 9 else (1.8, .4, 0))
hits = between(scene, cast, 1, 14)
assert max(h['penetration_m'] for h in hits) > .10
assert {h['frame'] for h in hits if h['a'].endswith('shin.L')} == {6, 7, 8, 9}
assert not repair_cast(scene, cast, 1, 14, hits, camera=camera)
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class ShinMeshTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_deep_arm_overlap_remains_reported_while_free_leg_moves_smoothly(self):
        self.run_blender(SCENE + '''
from contact_checks import solve
ref = motion.refs['actor'][0]
tip = _tip(limbs['shin.L'])

def points(p):
    return p[1, :3, 3] + np.stack([np.zeros(3), ref, tip]) @ p[1, :3, :3].T

# The free foot is moving away from the lens. Do not reverse its travel to
# resolve the collision, even on the first and last frames of the transition.
originals, receiver = {}, {}
for f in frames:
    y = .015 * (f - 7)
    key(root, f, (0, y, .04))
    key(other, f, (.53, .08 + y, 0) if 6 <= f <= 9 else (1.8, .4, 0))
hits = between(scene, cast, 1, 14)
for f in frames:
    scene.frame_set(f)
    originals[f] = _pose(limbs)
    receiver[f] = _pose(second)
report = solve(scene, dict(shots=[shot], objects=definitions), {1: objects}, {1: joints}, {1: camera},
               dict(pts=list(frames)), motion=motion)
json.dumps(report, allow_nan=False)
change = report['actors'][0]['support']['cast']
assert change['corrected_numbers'] == change['shin.L'] == list(range(3, 13)), change
assert change['max_shift_m'] == 0. and 0 < change['max_rotation_deg'] <= 12
assert report['unresolved'] and all('shin.' not in row['issue'] for row in report['unresolved'])
assert between(scene, cast, 1, 14) == [h for h in hits if 'shin.' not in h['a']]
assert not audit_actor(scene, parts, 1, 14)['contacts']
prior = np.zeros((3, 3))
previous_depth = -math.inf
for f in frames:
    scene.frame_set(f)
    original = originals[f]
    before = points(original)
    after = _pose(limbs)
    assert np.allclose(_pose(second), receiver[f], atol=1e-6)
    assert np.allclose(after[2:], original[2:], atol=1e-6)
    assert np.allclose(root.location, (0, .015 * (f - 7), .04), atol=1e-6)
    assert abs(math.dist(*after[:2, :3, 3]) - math.dist(*original[:2, :3, 3])) < 1e-6
    if f not in change['corrected_numbers']:
        assert np.allclose(after, original, atol=1e-6)
    matrix = _camera(scene, camera, size)
    actual = points(after)
    error = _pixels(matrix, actual) - _pixels(matrix, before)
    assert np.linalg.norm(error, axis=1).max() < .008 * min(size)
    assert np.linalg.norm(actual - before - prior, axis=1).max() < .04
    assert actual[-1, 1] >= previous_depth
    previous_depth = actual[-1, 1]
    prior = actual - before
    assert min((limbs['shin.L'].matrix_world @ v.co).z for v in limbs['shin.L'].data.vertices) > .02
''')

    def test_rejects_attachment_locks_ground_contact_and_blocked_fades_without_partial_keys(self):
        self.run_blender(SCENE + '''
motion.frame_cast(scene, shot, objects, joints, camera)
links = motion.links['actor']
scene.frame_set(3, subframe=.25)
original = _pose(limbs)

def attempt(fixed=(), locks=()):
    result = resolve_shins(scene, cast, 1, 14, hits, camera=camera, fixed=fixed,
                           planted={root.name: set(locks), other.name: set()}, motion=motion)
    assert scene.frame_current == 3 and scene.frame_subframe == .25
    return result

assert not attempt(fixed={root.name})
assert not attempt(locks={2})  # Even the edge entering the first changed frame is protected.
links.shoes['L'] = other
assert not attempt()
links.shoes.clear()
limbs['thigh.L'].lock_rotation[0] = True
assert not attempt()
limbs['thigh.L'].lock_rotation[0] = False
links.ground['source'] = 'unavailable'
assert not attempt()
links.ground.update(source='explicit', z=.09)
assert not attempt()
links.ground['z'] = 0.
rows[4]['excluded'] = True
assert not attempt()
rows[4]['excluded'] = False
# An unrelated performer occupies the swinging leg's space on the exit ramp.
third, extra = actor('third', dict(palette_role='third'), scene.collection, here / 'assets/基础模型.blend')
cast[third.name] = dict(extra, root=third)
objects['third'], joints['third'] = third, extra
shot['tracks']['third'] = [dict(f=1, at=[3, 0, 0])]
for f in frames:
    key(third, f, (.4, -.1, 0) if f == 11 else (3, 0, 0))
motion.frame_cast(scene, shot, objects, joints, camera)
scene.frame_set(3, subframe=.25)
assert not attempt()
for f in frames:
    scene.frame_set(f)
    assert np.allclose(_pose(limbs), original, atol=1e-6)
key(third, 11, (3, 0, 0))
scene.frame_set(3, subframe=.25)
assert set(attempt()) == {root.name}
''')
