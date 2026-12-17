"""Ordinary standing shots on the real L3 hierarchy, including subframe checks."""
import os
import unittest

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture


_SETUP = fixture.L3 + '''
from contact_support import _tip
from support_body import fit_body
from support_handoff import _curves

camera.data.lens = 42
for f in (1, 10):
    key(root, f, (0, 0, 0))
    key_rotation(root, rotation((0, 0, 0)), f)
    key_rotation(limbs['torso'], rotation((0, 3 + .6 * f, 0)), f)
for f in frames:
    person = observe(f)
    person['detection_confidence'] = .95
    points = person['joints']
    head = limbs['head']
    nose = world_to_camera_view(scene, camera, head.matrix_world @ Vector(np.mean(head.bound_box, axis=0)))
    points['nose'] = dict(x=nose.x * size[0], y=(1 - nose.y) * size[1], source='pose', confidence=.95)
    for side, prefix, j in (('L', 'left_', 0), ('R', 'right_', 2)):
        for part, name, ref in (('shin', 'knee', None), ('shin', 'ankle', j),
                                ('forearm', 'elbow', None), ('forearm', 'wrist', j + 4)):
            x, y = pixel(part + '.' + side, ref)
            points[prefix + name] = dict(x=x, y=y, source='pose', confidence=.95)
for f in (1, 10):
    key_rotation(limbs['torso'], rotation((0, 0, 0)), f)
for ob in parts.values():
    for c in _curves(ob):
        for p in c.keyframe_points:
            p.interpolation = 'LINEAR'
scene.frame_set(1)
planted = {root.name: set(frames[:-1])}

def snapshot():
    return {c: [tuple(p.co) for p in c.keyframe_points] for ob in parts.values() for c in _curves(ob)}
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class StandingBodyTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_compile_fits_the_trunk_without_moving_either_foot_or_camera(self):
        self.run_blender(_SETUP + '''
original, view = capture(scene), camera.matrix_world.copy()
offsets = {name: tuple(part.location) for name, part in limbs.items()}
shins = [limbs['shin.' + side] for side in 'LR']
tips = [Vector(_tip(ob)) for ob in shins]
feet = [ob.matrix_world @ tip for ob, tip in zip(shins, tips)]
before = pixel('upper_arm.L')[0]
goals = [r['people'][0]['joints']['left_shoulder']['x'] for r in rows]
report = compile_motion()
assert report['motion_fit']['actors'][root.name].get('body_fit') == list(frames), report['motion_fit']
assert_unchanged(scene, original)
assert {name: tuple(part.location) for name, part in limbs.items()} == offsets
for tick in range(24, 241):
    scene.frame_set(tick // 24, subframe=tick % 24 / 24)
    assert camera.matrix_world == view
    goal = np.interp(tick / 24, frames, goals)
    assert abs(pixel('upper_arm.L')[0] - goal) < abs(before - goal) * .8
    for shin, tip, foot in zip(shins, tips, feet):
        assert ((shin.matrix_world @ tip) - foot).xy.length < .00011
        assert -1e-5 <= min((shin.matrix_world @ v.co).z for v in shin.data.vertices) < .00011
''')

    def test_partial_frames_do_not_use_flow_or_replace_visible_points(self):
        self.run_blender(_SETUP + '''
from unittest.mock import patch
from motion_body import solve_body
motion.frame_cast(*args)
missing = {2: ('nose',), 4: ('left_elbow', 'left_wrist', 'right_elbow', 'right_wrist'),
           6: ('left_elbow',), 8: ('right_knee',)}
for f, names in missing.items():
    for name in names:
        rows[f - 1]['people'][0]['joints'][name].update(source='flow', x=0, y=0)
with patch('motion_body.solve_body', wraps=solve_body) as solve:
    assert fit_body(motion, *args, planted) == {root.name}
    for f, names in missing.items():
        targets = solve.call_args_list[f - 1].args[-2]
        for name, point in rows[f - 1]['people'][0]['joints'].items():
            if name not in names:
                assert targets[name][0] == (point['x'], point['y'])
            elif name in targets:
                assert f in motion.inferred[root.name][name] and min(targets[name][0]) > 0
    assert 'nose' not in solve.call_args_list[1].args[-2]
assert motion.changes[root.name]['body_fit'] == list(frames)
''')

    def test_one_missing_head_observation_does_not_snap_back_to_the_draft(self):
        self.run_blender(_SETUP + '''
from motion_fit import _projection, _camera
from contact_solver import _pose
head = limbs['head']
center = np.mean(head.bound_box, axis=0)
def project(f):
    scene.frame_set(f)
    return _projection(_camera(scene, camera, size), _pose(limbs), motion.refs['actor'], center)
for row in rows:
    for name, (x, y) in project(row['frame']).items():
        dx = 25 if name == 'nose' else 14 if name.endswith('shoulder') else 0
        row['people'][0]['joints'][name].update(x=x + dx, y=y)
rows[4]['people'][0]['joints']['nose'].update(source='flow', x=0)
initial = project(5)['nose'][0]
report = compile_motion()['motion_fit']
assert report['inferred'][root.name]['nose'] == [5], report
assert report['actors'][root.name]['body_fit'] == list(frames), report
x = [project(f)['nose'][0] for f in frames]
assert min(x) > initial + 4 and np.ptp(x) < .01, x
assert rows[4]['people'][0]['joints']['nose']['x'] == 0
''')

    def test_one_bad_nose_target_cannot_pull_an_aligned_body_off_target(self):
        self.run_blender(_SETUP + '''
from motion_fit import _projection, _camera
from contact_solver import _pose
motion.frame_cast(*args)
for row in rows:
    scene.frame_set(row['frame'])
    view = _projection(_camera(scene, camera, size), _pose(limbs), motion.refs['actor'], motion.centers['actor'])
    for name, (x, y) in view.items():
        row['people'][0]['joints'][name].update(x=x + (25 if name == 'nose' else 0), y=y)
rows[4]['people'][0]['joints']['nose'].update(source='flow', x=0)
before = snapshot()
assert not fit_body(motion, *args, planted)
assert snapshot() == before and 'body_fit' not in motion.changes.get(root.name, {})
assert not motion.inferred
''')

    def test_isolated_wrist_jump_with_a_nearly_stationary_elbow_is_rejected(self):
        self.run_blender(_SETUP + '''
from unittest.mock import patch
from motion_body import continuous
from motion_fit import _chain
motion.frame_cast(*args)
wrist = rows[4]['people'][0]['joints']['left_wrist']
wrist['x'] += 20
wrist['y'] -= 36
before = snapshot()
with patch('motion_body.continuous', wraps=continuous) as check, patch('support_body._bake') as bake:
    assert not fit_body(motion, *args, planted)
    check.assert_called_once()
    bake.assert_not_called()
original, fitted, refs, center, scale = check.call_args.args
def correction(f):
    return _chain(fitted[f], 4, refs[4]) - _chain(original[f], 4, refs[4])
_, elbow, wrist = np.linalg.norm(correction(5) - correction(4), axis=1)
assert elbow < .025 * scale and wrist > .085 * scale, (elbow, wrist)
assert snapshot() == before and 'body_fit' not in motion.changes.get(root.name, {})
''')

    def test_incomplete_tracks_locks_special_motion_and_airtime_are_untouched(self):
        self.run_blender(_SETUP + '''
from unittest.mock import patch
motion.frame_cast(*args)
def reject():
    scene.frame_set(3, subframe=.375)
    before = snapshot()
    assert not fit_body(motion, *args, planted)
    assert snapshot() == before and scene.frame_current == 3 and scene.frame_subframe == .375
    assert 'body_fit' not in motion.changes.get(root.name, {})
for fields in (dict(id=8), dict(ambiguous=True), dict(foot_state={'left_ankle': 'raised_candidate'})):
    with patch.dict(rows[3]['people'][0], fields):
        reject()
with patch.dict(rows[3]['people'][0]['joints']['right_ankle'], source='flow'):
    reject()
with patch.dict(rows[3]['people'][0]['joints']['left_shoulder'], confidence=.2):
    reject()
points = rows[3]['people'][0]['joints']
with patch.dict(points, {k: v for k, v in points.items() if k.endswith(('shoulder', 'hip', 'ankle'))}, clear=True):
    reject()
with patch.dict(rows[4], shot=2):
    reject()
with patch.dict(shot, handoffs=[{}]):
    reject()
with patch.dict(motion.changes[root.name], stance=[3]):
    reject()
limbs['torso'].lock_rotation[1] = True
reject()
limbs['torso'].lock_rotation[1] = False
curve = next(_curves(limbs['torso']))
for target in (curve, curve.group):
    for field in ('lock', 'mute'):
        setattr(target, field, True)
        reject()
        setattr(target, field, False)
shared = limbs['torso'].copy()
reject()
bpy.data.objects.remove(shared)
driver = limbs['forearm.L'].driver_add('rotation_quaternion', 1)
driver.driver.expression = '0'
reject()
limbs['forearm.L'].driver_remove('rotation_quaternion', 1)
key_rotation(limbs['shin.L'], rotation((32, 0, 0)), 5)
reject()
key_rotation(limbs['shin.L'], rotation((0, 0, 0)), 5)
key(root, 5, (0, 0, .12))
reject()
''')

    def test_cast_crossing_only_between_frames_rolls_back_all_curves(self):
        self.run_blender(_SETUP + '''
from unittest.mock import patch
from motion_body import solve_body
other, other_parts = actor('other', definitions['actor'], scene.collection, here / 'assets/基础模型.blend')
definitions['other'] = definitions['actor']
objects['other'], joints['other'] = other, other_parts
shot['tracks']['other'] = [dict(f=1, at=[-3, 0, 0]), dict(f=2, at=[3, 0, 0])]
key(other, 1, (-3, 0, 0))
key(other, 2, (3, 0, 0))
planted[other.name] = set()
motion = SourceMotion(rows, size, source, definitions)
motion.frame_cast(*args)
before = snapshot()
with patch('motion_body.solve_body', wraps=solve_body) as solve:
    assert not fit_body(motion, *args, planted)
assert solve.call_count == len(frames) and snapshot() == before
assert 'body_fit' not in motion.changes.get(root.name, {})
key(other, 1, (3, 0, 0))
assert fit_body(motion, *args, planted) == {root.name}
assert motion.changes[root.name]['body_fit'] == list(frames)
assert other.name not in motion.changes
''')
