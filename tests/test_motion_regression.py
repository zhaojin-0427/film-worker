"""Real L3 regressions spanning pairing, framing, contact solving and baked poses."""
import os
import unittest

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class MotionRegressionTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_wrist_on_far_face_or_bottom_edge_cannot_pull_forearm_through_held_box(self):
        for face, z, dims, wrist, tolerance in (
            ('far', 1.10, [.18, .14, .14], (835.77, 299.30), .001),
            ('bottom', 1.20, [.19, .17, .17], (797.832, 303.848), .01),
        ):
            with self.subTest(face=face):
                self.run_blender(fixture.L3 + f'''
from support_solids import penetration

camera.data.lens = 42
token = box('token', (.52, -.08, {z}), {dims})
definitions['token'] = dict(kind='box', size={dims})
shot['tracks']['token'] = []
shot['handoffs'] = [dict(actor='actor', side='L', object='token', start=1, end=10)]
for f in frames:
    person = observe(f)
    person['joints']['left_wrist'] = dict(x={wrist[0]}, y={wrist[1]}, source='pose', confidence=.95)
motion.frame_cast(*args)
ranks = motion.grip_ranks(scene, shot, joints, camera)
assert all(('actor', 4) in ranks[f] for f in frames), ranks
requested = ranks[1]['actor', 4].surface(token) - token.location
assert (requested.x > .08 if {face!r} == 'far' else requested.z < -.08), requested
report = compile_motion()
assert max(report['handoffs'][0]['after_m']) < .001, report['handoffs']

# An arm that crosses the whole box and ends flush on the opposite side also
# has zero tip-to-surface gap. Measure the two evaluated meshes independently.
def vertices(ob):
    return np.array([ob.matrix_world @ v.co for v in ob.data.vertices])

for f in frames:
    scene.frame_set(f)
    hit = penetration(vertices(limbs['forearm.L']), vertices(token))
    assert not hit or hit[0] < {tolerance}, (f, hit)
''')

    def test_grip_ranking_uses_identities_outside_the_handoff_interval(self):
        self.run_blender(fixture.L3 + '''
other, other_parts = actor('other', definitions['actor'], scene.collection, here / 'assets/基础模型.blend')
root.location.x, other.location.x = -.55, .55
joints['other'] = other_parts
objects['other'] = other
definitions['other'] = definitions['actor']
box('token', (0, 0, 1.1), (.08, .04, .04))
definitions['token'] = dict(kind='box', size=[.08, .04, .04])
shot['tracks']['token'] = [dict(f=1, at=[0, 0, 1.1])]
shot['tracks']['actor'] = [dict(f=1, at=[-.55, 0, 0])]
shot['tracks']['other'] = [dict(f=1, at=[.55, 0, 0])]
shot['handoffs'] = [dict(actor='actor', side='L', object='token', start=6, end=10)]
motion = SourceMotion(rows, size, source, definitions)
for f in frames:
    person = observe(f)
    reach(person)
    # Both people coexist throughout. Their tracker IDs exchange places
    # exactly when the grip starts, invisible to a grip-only pairing pass.
    person['id'], other_id = (7, 8) if f <= 5 else (8, 7)
    other_points = {}
    for side, prefix in (('L', 'left_'), ('R', 'right_')):
        for name, part in (('hip', 'thigh'), ('shoulder', 'upper_arm')):
            p = world_to_camera_view(scene, camera, other_parts[part + '.' + side].matrix_world.translation)
            other_points[prefix + name] = dict(x=p.x * size[0], y=(1 - p.y) * size[1], source='pose', confidence=.95)
    rows[-1]['people'].append(dict(id=other_id, joints=other_points))
motion.frame_cast(*args)
assert not motion.grip_ranks(scene, shot, joints, camera)
for row in rows[5:]:
    row['shot'] = 2
ranks = motion.grip_ranks(scene, shot, joints, camera)
assert set(ranks) == set(range(6, 11)) and all(('actor', 4) in group for group in ranks.values()), ranks
''')

    def test_close_up_reframing_preserves_an_existing_timed_grip(self):
        self.run_blender(fixture.L3 + '''
from compile_shots import pose, screen_location
from contact_support import _tip
from motion_framing import framing_offsets

camera.location = (0, -1.9, 1.3)
camera.data.lens = 42
scene.frame_set(1)
entry = dict(f=1, uv=[.30, .28], anchor=.92, depth=1.9,
             pose={'torso': [0, 30, 0], 'upper_arm.L': [0, -117, 0]})
shot['tracks']['actor'] = [entry]
shot.pop('support')
key(root, 1, screen_location(entry, camera, scene, 1.72))
for f in (1, 10):
    pose(limbs, entry, f, True)
scene.frame_set(1)
original = root.location.copy()
fore = limbs['forearm.L']
tip = fore.matrix_world @ Vector(_tip(fore))
box('token', list(tip + Vector((.04, 0, 0))), (.08, .04, .04))
definitions['token'] = dict(kind='box', size=[.08, .04, .04])
shot['tracks']['token'] = []
shot['handoffs'] = [dict(actor='actor', side='L', object='token', start=4, end=7)]
head = limbs['head']
center = head.matrix_world @ Vector(np.mean(head.bound_box, axis=0))
p = world_to_camera_view(scene, camera, center)
u, v = entry['uv']
for f in frames:
    points = observe(f)['joints']
    for side in ('left', 'right'):
        del points[side + '_hip']
        shoulder = points[side + '_shoulder']
        shoulder['x'] += (u - p.x) * size[0]
        shoulder['y'] += (v - (1 - p.y)) * size[1]
    points['nose'] = dict(x=u * size[0], y=v * size[1], source='pose', confidence=.95)
# Verify this case actually requested a large translation before contact protection.
motion.centers = {'actor': np.mean(head.bound_box, axis=0)}
_, _, projected = motion._sample(scene, rows, joints, camera)
offsets = framing_offsets(shot, rows, projected, *size)
assert abs(offsets[1]['actor'][0]) > 250, offsets
report = compile_motion()
assert max(report['handoffs'][0]['after_m']) < .001, report['handoffs']
positions = []
for f in frames:
    scene.frame_set(f)
    if 4 <= f <= 7:
        assert (root.location - original).length < 1e-5, (f, root.location, original)
    center = head.matrix_world @ Vector(np.mean(head.bound_box, axis=0))
    positions.append(world_to_camera_view(scene, camera, center).x * size[0])
# Applying a grip veto after the ordinary taper used to teleport the head 285 px.
assert abs(positions[0] - positions[3]) > 1 and abs(positions[-1] - positions[6]) > 1, positions
assert max(abs(x - y) for x, y in zip(positions, positions[1:])) <= .05 * size[1] + .01, positions
''')

    def test_swapped_side_labels_keep_the_identity_without_baking_a_wrist_jump(self):
        self.run_blender(fixture.L3 + '''
camera.data.lens = 42
scene.frame_set(1)
wrists = {side: pixel('forearm.' + side, j) for side, j in (('L', 4), ('R', 6))}
for f in frames:
    person = observe(f)
    points = person['joints']
    for side, prefix in (('L', 'left_'), ('R', 'right_')):
        x, y = wrists[side]
        points[prefix + 'wrist'] = dict(x=x, y=y, source='pose', confidence=.95)
    if f in (3, 4):
        for joint in ('shoulder', 'hip', 'wrist'):
            left, right = 'left_' + joint, 'right_' + joint
            points[left], points[right] = points[right], points[left]
fit = compile_motion()['motion_fit']
assert fit['paired_frames'] == len(frames), fit
for f in frames:
    scene.frame_set(f)
    for side, j in (('L', 4), ('R', 6)):
        actual = pixel('forearm.' + side, j)
        assert math.dist(actual, wrists[side]) < .01, (f, side, actual, wrists[side])
''')
