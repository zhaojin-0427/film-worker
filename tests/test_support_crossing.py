"""Sample a foreground crossing on an independent Blender timeline."""
import os
import unittest

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class SupportCrossingTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_depth_ramps_preserve_support_planted_edges_and_bystanders(self):
        self.run_blender('''
import math
from types import SimpleNamespace
from bpy_extras.object_utils import world_to_camera_view
from contact_cast import between, repair_cast
from support_crossing import resolve_crossing

camera = scene.camera
camera.location = (0, -5, .9)
camera.rotation_euler = (math.pi / 2, 0, 0)
scene.frame_end = 13
frames = range(1, 14)
size = (1280, 720)
cast = {}
links = {}

def performer(name, positions):
    root = prop(name, dict(kind='group'), scene.collection)
    cast[name] = {'root': root}
    for tag, at in positions.items():
        cast[name][tag] = box(name + tag, at, (.16, .16, .16), root)
    links[name] = SimpleNamespace(root=root, ground={'z': 0.}, shoes={}, held={}, solids=[])
    return root

moving = performer('stride', {'head': (0, 0, 1.55), 'torso': (0, 0, 1.),
    'shin.L': (-.3, 0, .08), 'shin.R': (0, 0, .08)})
base = performer('stand', {'head': (.65, 0, .08), 'torso': (.65, 0, .55),
    'shin.L': (.65, 0, 1.4), 'shin.R': (.9, 0, 1.4),
    'forearm.R': (0, -.13, .08), 'forearm.L': (.45, 0, .08)})
other = performer('third', {'torso': (0, 0, .08)})
other.location = (3, 0, 0)
for f, x, y in ((1, -.75, .25), (5, -.25, -.10), (6, 0, -.16),
                (8, 0, -.16), (9, .24, -.32), (13, .5, -.36)):
    key(moving, f, (x, y, 0))

rows, before = [], {}
for f in frames:
    scene.frame_set(f)
    before[f] = moving.location.copy()
    people = []
    for identity, (name, tag, shift) in enumerate((('stride', 'left_knee', 230), ('stand', 'right_hip', -180))):
        head = cast[name]['head'].matrix_world.translation
        uv = world_to_camera_view(scene, camera, head)
        nose = dict(source='pose', confidence=.9, x=uv.x * size[0], y=(1 - uv.y) * size[1])
        joints = {'nose': nose, tag: dict(nose, y=nose['y'] + shift)}
        people.append(dict(id=identity, joints=joints))
    rows.append(dict(frame=f, shot=1, people=people))

motion = SimpleNamespace(links=links, size=size, shot_rows=rows)
hits = between(scene, cast, 1, 13)
assert [h['frame'] for h in hits] == [6, 7, 8], hits
assert not repair_cast(scene, cast, 1, 13, hits, camera=camera)
scene.frame_set(3, subframe=.25)

def attempt(fixed=(), locks=()):
    result = resolve_crossing(scene, cast, 1, 13, hits, camera=camera, fixed=fixed,
                              planted={'stride': set(locks)}, motion=motion)
    assert scene.frame_current == 3 and scene.frame_subframe == .25
    return result

assert not attempt(fixed={'stride'}) and not attempt(locks={4})
links['stride'].held[other] = 'R'
assert not attempt()
links['stride'].held.clear()
links['stride'].ground['z'] = .10
assert not attempt()
links['stride'].ground['z'] = 0.
cast['stand']['head'].location.z = 1.35
assert not attempt()
cast['stand']['head'].location.z = .08
key(moving, 1, (-.75, -.3, 0))
assert not attempt()
key(moving, 1, (-.75, .25, 0))
rows[6]['people'][0]['id'] = 5
assert not attempt()
rows[6]['people'][0]['id'] = 0
rows[6]['people'][0]['joints']['left_knee']['source'] = 'interpolated'
assert not attempt()
rows[6]['people'][0]['joints']['left_knee']['source'] = 'pose'
rows[3]['excluded'] = True
assert not attempt()
del rows[3]['excluded']
# Block only the entry ramp, without touching either original character.
other.location = (-.25, -.34, 0)
assert between(scene, cast, 1, 13) == hits
assert not attempt()
other.location = (3, 0, 0)
for f in frames:
    scene.frame_set(f)
    assert (moving.location - before[f]).length < 1e-6
scene.frame_set(3, subframe=.25)
changes = attempt(locks={6, 7})
assert set(changes) == {'stride'}, changes
assert .12 < changes['stride']['max_shift_m'] <= .18
assert changes['stride']['corrected_numbers'] == list(range(2, 13))
assert not between(scene, cast, 1, 13)
previous = Vector()
for f in frames:
    scene.frame_set(f)
    delta = moving.location - before[f]
    assert base.location.length == 0 and abs(delta.x) + abs(delta.z) < 1e-6
    assert delta.y <= 0 and (delta - previous).length <= .05
    if f in (7, 8):
        assert (delta - previous).length < 1e-6
    previous = delta
''')
