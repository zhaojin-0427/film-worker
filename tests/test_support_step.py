"""Check sparse repairs of a crossed-leg interpolation in the production hierarchy."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    from film_worker.support_step import _edges


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class StepTests(unittest.TestCase):
    def test_only_short_confirmed_runs_include_their_neighbours_inside_the_shot(self):
        hits = [dict(frame=f, a='shin.R', b='shin.L') for f in (9, 10, 13, 16, 17, 18, 19, 23)]
        hits.append(dict(frame=21, a='thigh.R', b='shin.L'))
        body = dict(corrected_numbers=[9, 10, *range(16, 24)], before=dict(contacts=hits))
        self.assertEqual(_edges(dict(start=9, end=23, body=body), 3), {9, 10, 22})


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class StepBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_swing_leg_clears_the_other_shin_without_moving_integer_samples(self):
        self.run_blender('''
import numpy as np
from contact_solver import _curves, _geometry, _pose
from contact_math import TAGS, _separation
from support_step import bridge_steps

shapes, scale = _geometry(parts)
for f, angles in enumerate([
        [(-17.1,4.1,-5.9), (22.9,.8,-2.1), (.6,1.2,-3.5), (4.3,.5,-9.9)],
        [(-17.1,6.5,1.8), (20.4,2.8,1.3), (-.1,-.7,-3.7), (6.9,-2.7,-.5)]], 3):
    key(root, f, (0,0,.01))
    for tag, angle in zip(TAGS[:4], angles):
        key_rotation(parts[tag], rotation(angle), f)
for tag in TAGS[:4]:
    for curve in _curves(parts[tag]):
        for p in curve.keyframe_points:
            p.interpolation = 'LINEAR'

def samples():
    result = []
    for i in range(101):
        scene.frame_set(3 + i//100, subframe=(i%100)/100)
        result.append(_pose(parts))
    return np.array(result)

def depth(values):
    return _separation(shapes, values, 1, 3)[0].min(1)

source = samples()
assert depth(source).max() > .008 and depth(source)[[0,-1]].max() < 0, depth(source)
hit = dict(frame=3, a='shin.L', b='shin.R')
links = dict(ground=dict(source='explicit', z=0.), shoes={}, held=[], solids=0)
body = dict(before=dict(contacts=[hit]), corrected_numbers=[3], after=dict(contacts=[]))
shot = dict(start=3, end=4)
group = [dict(shot, name='actor', body=body, support=dict(after=links))]
def run(edges=()):
    bridge_steps(scene, group, {'actor': parts}, shot, {'actor': set(edges)})

run([3])
assert np.array_equal(samples(), source)
links['shoes']['L'] = 'shoe'
run()
assert np.array_equal(samples(), source)
links['shoes'].clear()
run()
fixed = samples()
assert depth(fixed).max() < 0, depth(fixed)
assert np.array_equal(fixed[[0,-1]], source[[0,-1]])
assert np.array_equal(fixed[:,2:], source[:,2:])
run()
assert np.array_equal(fixed, samples())
''')
