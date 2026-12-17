"""Blender action slots, camera transaction and dense support interpolation."""
import os
import unittest

if __package__:
    from . import test_support_balance_bake as fixture
else:
    import test_support_balance_bake as fixture


_CAMERA = fixture._SETUP + '''
from compile_shots import camera_for
from motion_anchor import Anchors, _head
args = prepare(4, (175, 180, 185))
poses, axes = args[-2:]
shot = args[1]
shot.update(description='pan', camera=[dict(f=f, eye=[.01*f, -3., 1.], aim=[0., 1., .8], lens=35.)
                                       for f in (4, 6)])
cam = camera_for(shot, scene.collection, scene)
scene.camera = cam
for ob in (cam, cam.data):
    for curve in _curves(ob):
        for keyframe in curve.keyframe_points:
            keyframe.interpolation = 'LINEAR'
scene.frame_set(3, subframe=.375)
transforms = {f: (np.eye(3), np.array([.01*(f-4), 0., 0.]), .04*(f-4), 2.) for f in poses}
center = np.mean(limbs['head'].bound_box, axis=0)
head = _head(poses[4], center)
anchors = Anchors(4, np.zeros(3), center, np.zeros(2), head, 4, 3, transforms)
for pose in poses.values():
    pose[:, :2, 3] += head - _head(pose, center)

def all_keys():
    return snapshot() | {c: [(tuple(p.co), p.interpolation) for p in c.keyframe_points]
                        for ob in (cam, cam.data) for c in _curves(ob)}
'''


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class AnchorBakeTests(unittest.TestCase):
    run_blender = fixture.BalanceBakeTests.run_blender

    def test_interpolated_world_anchor_and_lens_are_committed_together(self):
        self.run_blender(_CAMERA + '''
trace = []
assert bake(*args, anchors=anchors, camera=cam, trace=trace), trace
assert scene.frame_current == 3 and scene.frame_subframe == .375
for tick in range(4*24, 6*24+1):
    f, sub = divmod(tick, 24)
    scene.frame_set(f, subframe=sub/24)
    assert np.linalg.norm(_head(_pose(limbs), center) - head) < .0004
    assert abs(cam.data.lens - 35.*(1+.04*(tick/24-4))) < .0001
    assert _low(_pose(limbs), shapes, floor).min() >= 0
''')

    def test_locked_optics_and_post_write_failure_restore_all_curves_and_playhead(self):
        self.run_blender(_CAMERA + '''
before = all_keys()
lens = next(_curves(cam.data))
lens.lock = True
trace = []
assert not bake(*args, anchors=anchors, camera=cam, trace=trace)
assert 'optics' in trace[0]['error'] and all_keys() == before, trace
lens.lock = False
poses[5][1, 0, 3] += .02
trace = []
assert not bake(*args, anchors=anchors, camera=cam, trace=trace)
assert trace[0]['kind'] == 'pose', trace
assert all_keys() == before
assert scene.frame_current == 3 and scene.frame_subframe == .375
''')
