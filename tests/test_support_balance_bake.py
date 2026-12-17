"""Evaluate the unbound L3 hierarchy with Blender's native quaternion curves."""
import os
import unittest

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture


_SETUP = '''
import numpy as np
from contact_solver import _geometry, _pose
from support_balance_bake import bake
from support_cartwheel import _low
from support_handoff import _curves

floor = .21
shapes, scale = _geometry(limbs)
geometry = {'actor': (shapes, scale)}
joints = {'actor': limbs}
target, body = actor('target', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')

def prepare(start, angles, upper=0):
    end = start + len(angles) - 1
    for f in (start, end):
        key(root, f, (.05*f, .03, .2))
        for ob in parts.values():
            key_rotation(ob, rotation((0, 0, 0)), f)
    # compile_shots linearises its own transforms after building the clip.
    for ob in parts.values():
        for curve in _curves(ob):
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
    # Sample an independent actor. The rotation of the hip offset contributes
    # to all three coordinates of the root during a turn through 180 degrees.
    poses, axes = {}, {}
    for i, angle in enumerate(angles):
        f = start + i
        key(target, f, (.2 + i*.1, -.14, .57))
        key_rotation(target, rotation((angle, 9, -17)), f)
        key_rotation(body['torso'], rotation((7+i, 4, -8)), f)
        key_rotation(body['head'], rotation((-2*i, 0, 3)), f)
        key_rotation(body['upper_arm.L'], rotation((0, upper, 0)), f)
        key_rotation(body['forearm.R'], rotation((0, 12, 5)), f)
        key_rotation(body['thigh.R'], rotation((-21, 0, 0)), f)
        key_rotation(body['shin.R'], rotation((25, 0, 0)), f)
        scene.frame_set(f)
        pose = _pose(body)
        pose[:, 2, 3] += .0005 - _low(pose, shapes, floor).min()
        poses[f] = pose
        axes[f] = np.array(target.matrix_world)[:3, :3]
    scene.frame_set(3, subframe=.375)
    return scene, dict(start=start, end=end), joints, 'actor', geometry, root, floor, poses, axes

def snapshot():
    return {c: [(tuple(p.co), p.interpolation) for p in c.keyframe_points]
            for ob in parts.values() for c in _curves(ob)}

def rejected(args, reason, **options):
    trace = []
    before = snapshot()
    def properties():
        return [[(p.type, p.select_control_point, tuple(p.handle_left), tuple(p.handle_right))
                 for p in c.keyframe_points] for c in before]
    original = properties()
    pose = _pose(limbs)
    assert not bake(*args, trace=trace, **options)
    assert len(trace) == 1 and trace[0]['kind'] == reason, trace
    assert snapshot() == before
    assert properties() == original
    assert scene.frame_current == 3 and scene.frame_subframe == .375
    np.testing.assert_array_equal(_pose(limbs), pose)
    return trace[0]
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class BalanceBakeTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_turn_through_inversion_preserves_joints_world_keys_and_camera(self):
        self.run_blender(_SETUP + '''
args = prepare(4, (150, 178, 205))
poses, axes = args[-2:]
original = capture(scene)
camera = scene.camera.matrix_world.copy()
offsets = {tag: tuple(ob.location) for tag, ob in limbs.items()}
trace = []
assert bake(*args, trace=trace), trace
assert not trace and scene.frame_current == 3 and scene.frame_subframe == .375
assert_unchanged(scene, original)
assert scene.camera.matrix_world == camera
assert {tag: tuple(ob.location) for tag, ob in limbs.items()} == offsets
curves = snapshot()
assert len(curves) == 47
for c, samples in curves.items():
    times = [f for (f, _), interpolation in samples if interpolation == 'LINEAR']
    assert len(times) == len(samples) and set(poses).issubset(times)
    if c.data_path == 'location' and c.array_index == 2:
        assert len(times) > len(poses) and min(times) == 4 and max(times) == 6
    else:
        assert times == [4, 5, 6]
previous = {}
for tick in range(4*24, 6*24 + 1):
    f, sub = divmod(tick, 24)
    scene.frame_set(f, subframe=sub / 24)
    pose = _pose(limbs)
    gap = _low(pose, shapes, floor).min()
    assert 0 < gap < .001, (f, sub, gap)
    if not sub:
        np.testing.assert_allclose(pose, poses[f], rtol=0, atol=4e-6)
        np.testing.assert_allclose(np.array(root.matrix_world)[:3, :3], axes[f], rtol=0, atol=4e-6)
        for tag, ob in parts.items():
            q = ob.rotation_quaternion.copy()
            assert tag not in previous or q.dot(previous[tag]) > 0, (tag, f)
            previous[tag] = q
''')

    def test_invalid_pose_ground_or_self_collision_roll_back_sparse_keys(self):
        self.run_blender(_SETUP + '''
args = prepare(1, (154, 178, 205))
poses, axes = args[-2:]
point = next(_curves(root)).keyframe_points[0]
point.type = 'BREAKDOWN'
point.select_control_point = False
poses[3][1, 0, 3] += .002
error = rejected(args, 'pose')
assert error['frame'] == 3 and error['tag'] == 'shin.L', error
poses[3][1, 0, 3] -= .002
for dz in (-.003, .005):
    poses[1][:, 2, 3] += dz
    assert rejected(args, 'ground')['frame'] == 1
    poses[1][:, 2, 3] -= dz
axes[2][0, 1] = np.nan
assert rejected(args, 'input')['frame'] == 2
del axes[2]
assert rejected(args, 'range')['frame'] == 2
error = rejected(prepare(1, (170, 180, 195), upper=90), 'self')
assert 'forearm.L' in error['parts'] and error['depth_m'] > .01, error
''')

    def test_collision_only_between_frames_and_locked_channels(self):
        self.run_blender(_SETUP + '''
args = prepare(4, (162, 190))
other, rest = actor('other', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')
joints['other'] = rest
geometry['other'] = _geometry(rest)
for f, x in ((4, -3.), (5, 3.)):
    key(other, f, (x, -.1, floor))
scene.frame_set(3, subframe=.375)
error = rejected(args, 'cast')
assert 4 < error['frame'] < 5 and error['other'] == 'other', error
del joints['other']
limbs['head'].lock_rotation[1] = True
rejected(args, 'channels')
limbs['head'].lock_rotation[1] = False
curve = next(_curves(limbs['torso']))
for field in ('lock', 'mute'):
    setattr(curve.group, field, True)
    rejected(args, 'channels')
    setattr(curve.group, field, False)
action = limbs['torso'].animation_data
for field, value in (('action_influence', .75), ('action_blend_type', 'ADD')):
    old = getattr(action, field)
    setattr(action, field, value)
    rejected(args, 'channels')
    setattr(action, field, old)
next(_curves(root)).keyframe_points[0].interpolation = 'BEZIER'
rejected(args, 'channels')
''')

    def test_additional_transform_channels_are_preserved(self):
        self.run_blender(_SETUP + '''
args = prepare(4, (162, 190))
for ob, path in ((root, 'scale'), (root, 'delta_location'), (limbs['torso'], 'location')):
    ob.keyframe_insert(data_path=path, frame=4)
    rejected(args, 'channels')
    ob.keyframe_delete(data_path=path, frame=4)
''')

    def test_fixed_foot_cannot_slide_or_lift_between_grounded_endpoints(self):
        self.run_blender(_SETUP + '''
from contact_support import _tip
args = prepare(4, (0, 0))
poses, axes = args[-2:]
tips = {0: _tip(limbs['shin.L']), 2: _tip(limbs['shin.R']), 4: _tip(limbs['forearm.L'])}
start = poses[4] = _pose(limbs)
start[:, 2, 3] += .0005 - _low(start, shapes, floor).min()
axes[4] = np.eye(3)

# The root moves along a chord while the supporting foot rotates along an arc.
turn = axes[5] = np.array(rotation((0, 0, 40)).to_matrix())
for j, tag in ((0, 'shin.L'), (2, 'shin.R')):
    pivot = start[j + 1, :3, 3] + tips[j]
    finish = poses[5] = start.copy()
    finish[:, :3, :3] = turn @ start[:, :3, :3]
    finish[:, :3, 3] = (start[:, :3, 3] - pivot) @ turn.T + pivot
    error = rejected(args, 'foot', foot_tips=tips)
    assert 4 < error['frame'] < 5 and error['tag'] == tag and error['drift_m'] > .001 * scale, error

# Rolling across the flat sole lifts both corners midway. The other leg stays down.
axes[5] = np.eye(3)
finish = poses[5] = start.copy()
finish[1, :3, :3] = np.array(rotation((-7, 0, 0)).to_matrix())
finish[:, :2, 3] += tips[0][:2] - finish[1, :2, :3] @ tips[0]
error = rejected(args, 'foot', foot_tips=tips)
assert 4 < error['frame'] < 5 and error['tag'] == 'shin.L' and error['gap_m'] > .002 * scale, error
assert error['drift_m'] < .001 * scale, error
assert bake(*args)
''')

    def test_foot_checks_allow_liftoff_landing_and_moving_endpoints(self):
        self.run_blender(_SETUP + '''
from contact_support import _tip
args = prepare(4, (0, 0, 0, 0))
poses, axes = args[-2:]
tips = {0: _tip(limbs['shin.L']), 2: _tip(limbs['shin.R']), 6: None}
start = _pose(limbs)
start[:, 2, 3] += .0005 - _low(start, shapes, floor).min()
for f in poses:
    poses[f], axes[f] = start.copy(), np.eye(3)
lift = poses[5]
lift[1, :3, :3] = np.array(rotation((-22, 0, 0)).to_matrix())
lift[:, :2, 3] += tips[0][:2] - lift[1, :2, :3] @ tips[0]
assert _low(lift, shapes, floor)[1] > .002 * scale
# A turn about the root moves both grounded feet along curved paths.
turn = axes[7] = np.array(rotation((0, 0, 40)).to_matrix())
poses[7][:, :3, :3] = turn @ start[:, :3, :3]
poses[7][:, :3, 3] = start[:, :3, 3] @ turn.T
trace = []
assert bake(*args, foot_tips=tips, trace=trace), trace
''')

    def test_a_grounded_head_cannot_substitute_for_the_required_hand(self):
        self.run_blender(_SETUP + '''
from types import SimpleNamespace
args = prepare(4, (175, 179, 183))
before = snapshot()
errors = []
assert not bake(*args, support=SimpleNamespace(j=4, release=6), trace=errors)
assert errors == [dict(kind='palm', frame=4)], errors
assert snapshot() == before
''')
