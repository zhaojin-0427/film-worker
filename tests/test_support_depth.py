"""Grounded close-up handoffs on the production L3 rig."""
import os
import unittest

if __package__:
    from . import test_motion_fit as fixture
else:
    import test_motion_fit as fixture


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class SupportDepthTests(unittest.TestCase):
    run_blender = fixture.SourceMotionTests.run_blender

    def test_grounded_step_stops_at_id_change_planted_edge_and_existing_grip(self):
        self.run_blender(fixture.L3 + '''
from unittest.mock import patch
from contact_support import _tip
from support_depth import align_depth

objects['partner'], joints['partner'] = actor('partner', dict(palette_role='lead'), scene.collection,
                                             here / 'assets/基础模型.blend')
shot['tracks']['partner'] = [dict(f=1, at=[0, 0, 0])]
shot['handoffs'] = [dict(actor=a, side='L', object='token', start=1, end=10) for a in joints]
motion.frame_cast(*args)
fore = limbs['forearm.L']
tip = fore.matrix_world @ Vector(_tip(fore))
token = box('token', list(tip), (.04, .04, .04))
free = limbs['upper_arm.L'].matrix_world.translation + Vector((0, .2, 0))
for f in frames:
    key(token, f, tip + Vector((0, 0, .02)) if f == 9 else free)
    motion.framed['actor'][f] = (1, 7 if f <= 3 else 8), (640, 360), -.05

# Clearing the overlap requires a small sideways step. Frames 5-6 are
# planted, and at 9 the fingertip is already touching the token.
def contacts(world, offsets=None):
    if scene.frame_current in (3, 5, 6, 9) and (offsets is None or offsets['actor'][0] < .008):
        yield 'actor', 'partner', 9, 9, .02, None

with patch('contact_cast._contacts', contacts):
    align_depth(motion, *args, {root.name: {5}})
assert motion.changes[root.name]['depth'] == [1, 2, 3], motion.changes
previous = Vector()
for f in frames:
    scene.frame_set(f)
    delta = root.location.copy()
    assert abs(delta.z) < 1e-6 and abs(delta.x) <= .050001, (f, delta)
    assert (delta - previous).length <= .080001, (f, previous, delta)
    assert (delta.y > 0 and delta.x > 0 if f <= 3 else delta.length < 1e-6), (f, delta)
    previous = delta
''')
