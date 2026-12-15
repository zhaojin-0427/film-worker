"""Run the support pass on the production L3 meshes in Blender's Python."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class ContactSupportTests(unittest.TestCase):
    def run_blender(self, script):
        from film_worker import blender_author, settings

        blender = os.getenv('FILM_TEST_BLENDER') or settings.resolve_tools(settings.DEFAULTS)['blender']
        with tempfile.TemporaryDirectory() as folder, blender_author.background_environment(blender) as env:
            path = Path(folder) / 'support.py'
            path.write_text(f'''import bpy, json, sys
from pathlib import Path
from mathutils import Vector
here = Path({str(settings.ROOT / 'film_worker')!r})
sys.path.insert(0, str(here))
from actor_guard import capture, assert_unchanged
from compile_shots import actor, key_rotation, rotation, prop
from contact_support import capture_support, repair_support, audit_support
scene = bpy.context.scene
scene.frame_end = 10
scene.render.fps = 24
bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
root, limbs = actor('actor', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')
parts = dict(limbs, root=root)
objects = {{'actor': root}}

def box(name, at, size, parent=None):
    ob = prop(name, dict(kind='box', size=size, at=at), scene.collection, parent=parent)
    objects[name] = ob
    return ob

def key(ob, f, position):
    ob.location = position
    ob.keyframe_insert(data_path='location', frame=f)

{script}
''', encoding='utf-8')
            result = subprocess.run([blender, '-b', '--factory-startup', '--disable-autoexec',
                                     '--python-exit-code', '1', '-P', str(path)], env=env, capture_output=True,
                                    timeout=90, encoding='utf-8', errors='replace')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sparse_projection_keys_keep_calibration_on_one_track_only(self):
        self.run_blender('''
from compile_shots import object_keys
short = dict(f=3, uv=[-.2,1.1])
keys = [dict(f=1, uv=[0,0], depth=1.5, anchor=.52), dict(f=2, pose={}), short,
        dict(f=4, uv=[0,0], anchor=.25), dict(f=5, uv=[0,0]), dict(f=6, uv=[0,0], screen_h=.9),
        dict(f=7, uv=[0,0])]
filled = dict(object_keys(keys, 1, 7))
assert filled[3] == dict(short, depth=1.5, anchor=.52) and 'anchor' not in short
assert filled[5] == dict(keys[4], depth=1.5, anchor=.25)
assert filled[7] == dict(keys[6], screen_h=.9)
for bad in [[short], [keys[0],dict(f=2,at=[0,0,0]),short], [dict(short,depth=1,screen_h=.5)]]:
    try:
        list(object_keys(bad, bad[0]['f'], 3))
    except ValueError as exc:
        assert 'uv' in str(exc)
    else:
        raise AssertionError(bad)
''')

    def test_grouped_floor_world_height_motion_and_explicit_overrides(self):
        self.run_blender('''
hall = prop('hall', dict(kind='group', parts=[dict(name='floor', kind='box',
            size=(10, 10, .2), at=(0, 0, -.06))]), scene.collection)
objects['hall'] = hall
floor = hall.children[0]
floor.name = 'hall · floor.001'
key(hall, 1, (0, 0, .01))
key(hall, 10, (0, 0, .1))
scene.frame_set(4, subframe=.5)
before = audit_support(scene, parts, 1, 10, objects=objects)
assert before['ground'] == dict(source='mesh', object=floor.name), before
assert abs(before['max_penetration_m'] - .14) < 1e-5
for z in (None, -.1, .08):
    explicit = audit_support(scene, parts, 1, 10, objects=objects, support={'actor': {'ground_z':z}})
    assert explicit['ground']['source'] == ('disabled' if z is None else 'explicit')
    assert abs(explicit['max_penetration_m'] - max(0., z or 0.)) < 1e-5
other = box('ground', (0,0,-.1), (4,4,.2))
assert audit_support(scene, parts, 1, 10)['ground']['source'] == 'unavailable'
other.hide_render = True
for f, angle in ((1,0), (5,10), (10,0)):
    key_rotation(hall, rotation((angle,0,0)), f)
assert audit_support(scene, parts, 1, 10)['ground']['source'] == 'unavailable'
key_rotation(hall, rotation((0,0,0)), 5)
result = repair_support(scene, parts, 1, 10, objects=objects)
assert result['after']['contacts'] == [], result
assert scene.frame_current == 4 and scene.frame_subframe == .5
for frame in range(1, 11):
    scene.frame_set(frame)
    top = max((floor.matrix_world @ v.co).z for v in floor.data.vertices)
    assert abs(root.location.z - top) < 1e-5, (frame, top, root.location.z)
''')

    def test_shin_floor_and_foot_lock_preserve_jump_and_attachments(self):
        self.run_blender('''
for f in range(1, 11):
    key(root, f, (.004*f, 0, .25 if f >= 8 else -.03))
loose = box('carrier', (0, 0, 1), (.1, .1, .1))
attached = box('token', (.21, 0, -.14), (.03, .04, .05), parts['forearm.L'])
scene.frame_set(3, subframe=.25)
assert audit_support(scene, parts, 1, 10)['ground']['source'] == 'unavailable'
box('Floor', (0, 0, -.08), (4, 4, .16))
original = capture(scene)
camera = scene.camera.matrix_world.copy()
result = repair_support(scene, parts, 1, 10, objects=objects)
json.dumps(result, allow_nan=False)
assert result['before']['collision_frames'] == 7, result
assert result['after']['collision_frames'] == 0
assert result['corrected_numbers'] == list(range(1, 8))
assert result['slip']['after_m'] < result['slip']['before_m'] * .1
assert scene.frame_current == 3 and scene.frame_subframe == .25
assert_unchanged(scene, original)
for f in range(1, 11):
    scene.frame_set(f)
    assert abs(root.location.z - (.25 if f >= 8 else 0)) < 1e-5
    assert scene.camera.matrix_world == camera
    assert (attached.location - Vector((.21, 0, -.14))).length < 1e-5
    expected = Vector((.004*f, 0, .25 if f >= 8 else -.03))
    assert (loose.location - Vector((0,0,1)) - root.location + expected).length < 1e-5
    if f >= 8:
        assert (root.location - expected).length < 1e-5
''')

    def test_shoe_pair_and_grip_follow_after_joint_adjustment(self):
        self.run_blender('''
left = box('left', (.055, 0, .01), (.12, .16, .06))
right = box('right', (-.055, 0, .01), (.12, .16, .06))
carried = box('carried', (0, 0, 1.8), (.1, .1, .1))
support = {'actor': {'shoes': {'L': 'left', 'R': 'right'}, 'ground_z': 0., 'held': {'carried': 'L'}}}
kw = dict(objects=objects, support=support)
ref = capture_support(scene, parts, 1, 10, **kw)
for f in (1, 10):
    key_rotation(parts['forearm.L'], rotation((10, 5, 0)), f)
    key_rotation(parts['shin.R'], rotation((0, 0, 2)), f)
original = capture(scene)
result = repair_support(scene, parts, 1, 10, reference=ref, **kw)
assert {c['b'] for c in result['before']['contacts']} >= {'ground', 'shoe.R'}
assert result['after']['collision_frames'] == 0, result
assert audit_support(scene, parts, 1, 10, **kw) == result['after']
assert_unchanged(scene, original)
now = capture_support(scene, parts, 1, 10, **kw)
scene.frame_set(5)
delta = Vector(now['forearm.L'][4] - ref['forearm.L'][4])
assert delta.length > .01
assert (carried.location - Vector((0,0,1.8)) - delta).length < 1e-5
assert left.location.x > .055 and right.location.x < -.055
assert min((left.matrix_world @ v.co).z for v in left.data.vertices) >= -1e-5
''')

    def test_explicit_solids_cavity_and_severe_residual(self):
        self.run_blender('''
ob = box('mask', (0, 0, 1.6), (.42, .4, .3))
ob.rotation_quaternion = rotation((0, 0, 25))
assert audit_support(scene, parts, 1, 1, objects=objects)['collision_frames'] == 0
settings = {'actor': {'solids': [{'object': 'mask', 'allow': ['head']}]}}
assert audit_support(scene, parts, 1, 1, objects=objects, support=settings)['collision_frames'] == 0
settings['actor']['solids'].append({'object': 'mask', 'size': [.1, .1, .1], 'at': [0, 0, 0]})
result = repair_support(scene, parts, 1, 1, objects=objects, support=settings)
assert result['after']['severe_frames'] == 1, result
assert result['after']['contacts'][0]['a'] == 'head'
assert result['after']['contacts'][0]['b'] == 'solid:mask'
assert result['after']['contacts'][0]['penetration_m'] > .1
for item in ({'object':'mask', 'size':[1,0,1]}, {'object':'mask', 'allow':['body']}, 'missing'):
    try:
        audit_support(scene, parts, 1, 1, objects=objects, support={'actor':{'solids':[item]}})
    except ValueError:
        pass
    else:
        raise AssertionError(item)
''')

    def test_brief_double_grip_recovery_and_intentional_release(self):
        self.run_blender('''
from contact_solver import audit_actor
from support_ik import _gaps
import numpy as np
scene.frame_end = 20
for ob in limbs.values():
    for f in (1, 20):
        key_rotation(ob, rotation((0,0,0)), f)
scene.frame_set(1)
held = prop('instrument', dict(kind='group'), scene.collection)
objects['held'] = held
for side in 'LR':
    ob = limbs['forearm.' + side]
    tip = ob.matrix_world @ max(ob.data.polygons, key=lambda p: p.center.length_squared).center
    h = prop('grip', dict(kind='group', at=list(tip)), scene.collection, parent=held)
    h.keyframe_insert(data_path='location', frame=1)
for f in range(1, 21):
    key(held, f, (0,-.08,.11) if 8 <= f <= 11 else (0,0,0))
ref = capture_support(scene, parts, 1, 20, objects=objects)
kw = dict(reference=ref, objects=objects)
assert not repair_support(scene, parts, 1, 20, support={'actor':{'grip_ik':False}}, **kw)['grip_ik_frames']
# Simulate a collision detected only during the evaluated post-bake check.
from unittest.mock import patch
import support_ik
real = support_ik.contacts
def evaluated(shapes, pose, *args):
    return real(shapes, pose, *args) if args else {(4,8):.05}
with patch.object(support_ik, 'contacts', evaluated):
    assert not repair_support(scene, parts, 1, 20, **kw)['grip_ik_frames']
for f in range(1, 21):
    scene.frame_set(f)
    assert all(ob.rotation_quaternion.angle < 1e-5 for ob in limbs.values())
result = repair_support(scene, parts, 1, 20, **kw)
assert result['grip_ik_frames'] == [8,9,10,11], result
assert max(g['max_gap_m'] for g in result['after']['grips']) < 1e-5
assert audit_actor(scene, parts, 1, 20)['collision_frames'] == 0
for f in range(1, 21):
    scene.frame_set(f)
    expected = Vector((0,-.08,.11) if 8 <= f <= 11 else (0,0,0))
    assert (held.location - expected).length < 1e-6
# A one-sided release, a long break and an open-ended break remain authored.
for span, hands in ((slice(5,7), 0), (slice(4,17), slice(None)), (slice(16,None), slice(None))):
    errors = np.zeros((20,2,3))
    errors[span,hands,0] = .15
    assert not list(_gaps(errors, 1, 24))
''')

    def test_cross_actor_overlap_checks_real_depth(self):
        self.run_blender('''
from contact_cast import between
other, segments = actor('second', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
cast = {'actor': parts, 'second': dict(segments, root=other)}
key(other, 1, (0., .06, 0.))
key(other, 2, (0., 1., 0.))
hits = between(scene, cast, 1, 2)
assert hits and all(h['frame'] == 1 for h in hits), hits
assert any(h['a'].endswith('torso') and h['b'].endswith('torso') and h['severe'] for h in hits)
''')

    def test_cast_run_preserves_planting_and_fades_without_third_party_contacts(self):
        self.run_blender('''
from contact_cast import between, repair_cast
other, second = actor('second', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
third, extra = actor('third', dict(palette_role='third'), scene.collection, here / 'assets/基础模型.blend')
cast = {'actor': parts, 'second': dict(second, root=other), 'third': dict(extra, root=third)}
scene.camera.location = (0,-4,1)
for f in range(1, 11):
    key(other, f, (0., .23 if f in (5, 6) else .3, 0.))
    key(third, f, (0., .47 if f in (5, 6) else .6, 0.))
scene.frame_set(3, subframe=.25)
original = capture(scene)
before = between(scene, cast, 1, 10)
assert {hit['frame'] for hit in before} == {5,6}
assert all(hit['severe'] for hit in before)
changes = repair_cast(scene, cast, 1, 10, before, camera=scene.camera, planted={'actor':{2,3}})
assert set(changes) == {'second', 'third'}, changes
assert not between(scene, cast, 1, 10)
assert not repair_cast(scene, cast, 1, 10, [], camera=scene.camera)
assert scene.frame_current == 3 and scene.frame_subframe == .25
assert_unchanged(scene, original)
for name, ob, normal, close in (('second',other,.3,.23), ('third',third,.6,.47)):
    shifts = []
    for f in range(1,11):
        scene.frame_set(f)
        assert root.location.length < 1e-6
        delta = ob.location - Vector((0,close if f in (5,6) else normal,0))
        assert abs(delta.z) < 1e-6 and abs(delta.x) < .002 and delta.length <= .050001, delta
        shifts.append(delta.y)
    assert abs(shifts[0]) < 1e-6 and abs(shifts[-1]) < 1e-6
    assert abs(shifts[4]-shifts[5]) < 1e-6 and 0 < shifts[1] < shifts[2] < shifts[3] < shifts[4]
    assert changes[name]['corrected_numbers'] == list(range(2,10))
''')

    def test_cast_report_protects_props_and_keeps_unresolvable_depth(self):
        self.run_blender('''
from contact_cast import between
from contact_checks import solve
other, second = actor('second', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
objects['second'] = other
held = box('held', (0,-.12,1), (.03,.03,.03))
scene.camera.location = (0,-4,1)
scene.frame_end = 24
for f in (1,24):
    for obj in (*limbs.values(), *second.values()):
        key_rotation(obj, rotation((0,0,0)), f)
for f in range(1, 25):
    key(other, f, (0., .23 if f == 6 else .06 if f == 19 else .3, 0.))
plan = {'shots':[dict(start=1, end=24, support={'actor':dict(held=['held'])})]}
args = (scene, plan, {1:objects}, {1:{'actor':limbs, 'second':second}}, {1:scene.camera}, {'pts':list(range(24))})
report = solve(*args)
json.dumps(report, allow_nan=False)
first, last = [row['support'] for row in report['actors']]
assert {c['frame'] for c in first['before']['contacts'] if c.get('between_actors')} == {6, 19}
assert 'cast' not in first and 6 in last['cast']['corrected_numbers']
assert last['cast']['max_shift_m'] <= .05
assert report['unresolved'] and {r['start'] for r in report['unresolved']} == {19}
cast = {'actor':parts, 'second':dict(second, root=other)}
hits = between(scene, cast, 1, 24)
assert first['after']['contacts'] == [dict(hit, between_actors=True) for hit in hits]
assert first['after']['max_penetration_m'] > .1
for f in range(1,25):
    scene.frame_set(f)
    assert root.location.length < 1e-6 and (held.location - Vector((0,-.12,1))).length < 1e-6
    if f == 19:
        assert abs(other.location.y - .06) < 1e-6
''')
