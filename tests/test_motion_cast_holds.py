"""Keep short, verified picture holds synchronized through the final cast pass."""
import os
import unittest
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np

    from film_worker.motion_cast_holds import _holds

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class PictureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(5).integers(20, 220, (45, 80), dtype=np.uint8)
        self.locks = {f: np.zeros(2) for f in range(31, 34)}
        self.rows = [dict(frame=f, shot=2, luma=self.image.copy(), repeat_previous=False) for f in self.locks]

    def test_compressed_duplicates_can_extend_the_scan_but_motion_and_cuts_split_them(self):
        self.rows[1]['luma'][::4, ::4] += 2
        self.assertEqual(_holds(self.rows, self.locks), {31: 33})
        self.locks[31][0] = .001
        self.assertEqual(_holds(self.rows, self.locks), {32: 33})
        self.rows[-1]['shot'] = 3
        self.assertFalse(_holds(self.rows, self.locks))

    def test_no_freeze_on_local_movement_missing_observations_or_accumulated_drift(self):
        for change in (dict(excluded=1), dict(luma=None), dict(frame=22), dict(luma=np.zeros_like(self.image))):
            rows = [self.rows[0], dict(self.rows[1], repeat_previous=True, **change), self.rows[2]]
            self.assertFalse(_holds(rows, self.locks))
        self.rows[1]['luma'][10:15, 20:25] += 6
        self.assertFalse(_holds(self.rows, self.locks))
        for index, row in enumerate(self.rows):
            row['luma'] = self.image.copy()
            row['luma'][::3] += index
        self.assertFalse(_holds(self.rows, self.locks))


_SETUP = '''
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from contact_solver import _geometry, _pose
from contact_support import _links
from motion_cast_holds import sync_cast
from support_cartwheel import _low
from support_handoff import _curves

walker, body = actor('extra.001', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')
observer, audience = actor('seated', dict(palette_role='lead'), scene.collection, here / 'assets/基础模型.blend')
objects.update(mover=walker, spectator=observer)
joints = dict(actor=limbs, mover=body, spectator=audience)
support = {a: dict(ground_z=0.) for a in joints}
shot = dict(start=4, end=8, support=support)
geometry = {a: _geometry(p) for a, p in joints.items()}
links = {a: _links(dict(p, root=objects[a]), objects, support) for a, p in joints.items()}
image = np.arange(32 * 48, dtype=np.uint8).reshape(32, 48)
rows = [dict(frame=f, shot=2, luma=np.roll(image, max(0, f-6), axis=1), repeat_previous=f==5) for f in range(4, 9)]
changes = {root.name: dict(anchor_head=[6, 7, 8], anchor_L=[4, 5, 6]),
           walker.name: dict(camera_fit=list(range(4, 9))),
           observer.name: dict(right_wrist=list(range(4, 8)), wrist_arc=[4, 6])}
motion = SimpleNamespace(geometry=geometry, links=links, shot_rows=rows, changes=changes)
planted = {ob.name: set() for ob in objects.values()}
args = motion, scene, shot, objects, joints, scene.camera, planted
for ob in (*objects.values(), *limbs.values(), *body.values(), *audience.values()):
    key_rotation(ob, rotation((0, 0, 0)), 4)
key(root, 4, (-4., 0., .01))
key(observer, 4, (0., 3., .01))
key_rotation(body['head'], rotation((0, 0, 30)), 8)
for f, angle in [(4.5, 10), (6, 7), (6.5, 12), (7, 4)]:
    key_rotation(audience['upper_arm.R'], rotation((0, 0, angle)), f)
key_rotation(audience['forearm.R'], rotation((0, 0, 15)), 8)
for f in range(4, 9):
    for side in 'LR':
        key_rotation(body['thigh.' + side], rotation((5 * (f-6), 0, 0)), f)
    scene.frame_set(f)
    floor = _low(_pose(body), geometry['mover'][0], 0.).min()
    key(walker, f, (f * .25, 0., walker.location.z - floor))
for t in (4.5, 6.5):
    scene.frame_set(int(t), subframe=.5)
    walker.location.z += .005
    walker.keyframe_insert(data_path='location', index=2, frame=t)
for ob in scene.objects:
    for c in _curves(ob):
        for point in c.keyframe_points:
            point.interpolation = 'LINEAR'
scene.frame_set(3, subframe=.375)

def snapshot():
    return {c: [(tuple(p.co), p.interpolation, p.type, p.select_control_point) for p in c.keyframe_points]
            for ob in scene.objects for c in _curves(ob)}
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class CastHoldTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_sparse_walk_and_fitted_wrist_share_hold_and_keep_the_exit_arc(self):
        self.run_blender(_SETUP + '''
original = capture(scene)
before = {}
for f in (4, 7, 8):
    scene.frame_set(f)
    before[f] = {a: _pose(p) for a, p in joints.items()}
scene.frame_set(6, subframe=.5)
arc = tuple(audience['upper_arm.R'].rotation_quaternion)
scene.frame_set(3, subframe=.375)
assert sync_cast(*args, set()) == {walker.name, observer.name}, changes
assert scene.frame_current_final == 3.375
assert_unchanged(scene, original)
assert changes[walker.name]['cast_hold'] == changes[observer.name]['cast_hold'] == [5, 6]
assert 'cast_hold' not in changes[root.name]
for tick in range(4*48, 8*48 + 1):
    f, sub = divmod(tick, 48)
    scene.frame_set(f, subframe=sub/48)
    if tick <= 6*48 or not sub:
        for a, p in joints.items():
            np.testing.assert_allclose(_pose(p), before[4 if f <= 6 else f][a], atol=1e-6, rtol=0)
    if 6*48 < tick < 7*48:
        gap = _low(_pose(body), geometry['mover'][0], 0.).min()
        assert -.00001 <= gap <= .001, gap
scene.frame_set(6, subframe=.5)
assert tuple(audience['upper_arm.R'].rotation_quaternion) == arc
saved = snapshot()
assert not sync_cast(*args, set()) and snapshot() == saved
''')

    def test_interpolated_collision_restores_every_actor_and_the_original_sparse_keys(self):
        self.run_blender(_SETUP + '''
# Clear integer poses. Skipping the turn through (3, 1) would carry the walker
# through the observer at the midpoint of the new diagonal.
for f, x, y in ((4, -3, 1), (5, 0, 1), (6, 3, 1), (7, 3, 5)):
    scene.frame_set(int(f), subframe=f%1)
    key(walker, f, (x, y, walker.location.z))
scene.frame_set(3, subframe=.375)
saved = snapshot()
baseline = deepcopy(changes)
import contact_cast
collisions = []
between = contact_cast._contacts
def record(cast):
    for hit in between(cast):
        collisions.append(scene.frame_current_final)
        yield hit
contact_cast._contacts = record
assert not sync_cast(*args, set())
assert collisions and 6 < collisions[0] < 7, collisions
assert changes == baseline and saved == snapshot()
assert scene.frame_current_final == 3.375
''')

    def test_locked_curves_contacts_unconfirmed_support_and_camera_protect_the_take(self):
        self.run_blender(_SETUP + '''
before = snapshot()
assert not sync_cast(*args, {walker.name})
planted[walker.name].add(5)
assert not sync_cast(*args, set())
planted[walker.name].clear()
curve = next(_curves(audience['forearm.R']))
curve.lock = True
assert not sync_cast(*args, set())
curve.lock = False
changes[root.name].pop('anchor_L')
assert not sync_cast(*args, set())
changes[root.name]['anchor_R'] = [4, 5, 6]
assert snapshot() == before
for f in (4, 5, 6):
    scene.camera.data.lens = 35 + f
    scene.camera.data.keyframe_insert(data_path='lens', frame=f)
assert not sync_cast(*args, set()) and snapshot() == before
''')
