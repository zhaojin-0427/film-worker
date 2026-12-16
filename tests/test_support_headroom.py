"""Source headroom is useful only with a reliable face and an airborne body."""
import os
import unittest
from importlib.util import find_spec

if __package__:
    from . import test_contact_support as fixture
else:
    import test_contact_support as fixture

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_headroom import _crown, _guide
    from film_worker.support_tension import _still


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class HeadroomTests(unittest.TestCase):
    def setUp(self):
        self.size = (960, 600)
        self.gray = np.full((100, 160), 190, dtype=np.uint8)
        self.gray[6:24, 69:91] = 35
        self.nose = (480, 108)
        self.eyes = [(459, 83), (501, 82)]
        self.head = np.array([[-.07, 0., 1.02], [.07, 0., .82]])
        self.camera = np.array([[600., 0., 0., 480.], [0., 0., -600., 600.], [0., 0., 0., 1.]])

    def test_crown_accepts_either_polarity_and_rejects_crop_or_thin_occluder(self):
        args = self.size, self.nose, self.eyes, 120
        for gray in (self.gray, 255 - self.gray):
            self.assertEqual(_crown(gray, *args), 36.)
        self.assertIsNone(_crown(self.gray, self.size, self.nose, [(4, 83), (8, 82)], 120))
        self.gray[:6, 69:91] = 35
        self.assertIsNone(_crown(self.gray, *args))
        self.gray.fill(190)
        self.gray[6, 69:91] = 35
        self.assertIsNone(_crown(self.gray, *args))

    def test_requires_direct_face_observations_on_an_unsupported_actor(self):
        points = dict(nose=self.nose, left_eye=self.eyes[0], right_eye=self.eyes[1])
        face = {tag: dict(source='pose', x=x, y=y, confidence=.9) for tag, (x, y) in points.items()}
        person = dict(id=4, detection_confidence=.92, joints=face)

        def guide(**changes):
            sample = dict(people=[dict(person, **changes)], luma=self.gray)
            return _guide(sample, 4, self.size, self.head, self.camera, 1.)

        np.testing.assert_allclose(guide(), [.08, -12., 36.])
        self.assertIsNone(guide(id=6))
        self.assertIsNone(guide(ambiguous=True))
        self.assertIsNone(guide(box_source='interpolated'))
        self.assertIsNone(guide(detection_confidence=.4))
        self.assertIsNone(guide(foot_state={'left_ankle': 'support_candidate'}))
        for name in face:
            self.assertIsNone(guide(joints={**face, name: dict(face[name], source='interpolated')}))
        self.head[:, 2] -= .08
        self.assertIsNone(guide())

    def test_handle_wrist_noise_only_when_camera_body_and_contact_side_hold(self):
        previous = np.tile(np.eye(4), (10, 1, 1))
        motion = previous.copy()
        motion[5, 0, 3] += .014
        frames = {7: (previous, previous), 8: (motion, previous)}
        cameras = {7: self.camera, 8: self.camera.copy()}
        signals = dict.fromkeys((7, 8), (None,) * 4)
        args = frames, cameras, signals
        self.assertFalse(_still(8, *args, set()))
        self.assertTrue(_still(8, *args, {8}))
        for i in (1, 4, 8, 9):
            motion[i, 0, 3] += .01
            self.assertFalse(_still(8, *args, {8}))
            motion[i, 0, 3] -= .01
        cameras[8][0, 3] += 2
        self.assertFalse(_still(8, *args, {8}))
        cameras[8] = cameras[7]
        signals[8] = (None, None, None, (13, 20))
        self.assertFalse(_still(8, *args, {8}))


@unittest.skipUnless(os.getenv('FILM_WORKER_TEST_MEDIA') == '1', 'requires local Blender')
class HeadroomBlenderTests(unittest.TestCase):
    run_blender = fixture.ContactSupportTests.run_blender

    def test_airborne_height_is_transactional_and_leg_clearance_includes_subframes(self):
        self.run_blender('''
from types import SimpleNamespace
from compile_shots import pose
from contact_solver import _geometry, _pose
from support_handoff import _curves
from support_tension import _apply
from support_pair_touch import _verify

peer, arms = actor('partner', dict(palette_role='second'), scene.collection, here / 'assets/基础模型.blend')
joints = {'actor': limbs, 'partner': arms}
motion = SimpleNamespace(geometry={c: _geometry(parts) for c, parts in joints.items()}, changes={'partner': {}},
                         links={c: SimpleNamespace(ground={'z': 0.}) for c in joints})
for f in (1, 7):
    key(root, f, (0,0,.18))
    key(peer, f, (2,0,.18))
    for parts in joints.values():
        pose(parts, dict(pose={'upper_arm.L': (0,-25,0), 'upper_arm.R': (0,25,0)}), f, True)

def snapshot():
    return [[tuple(p.co) for p in curve.keyframe_points] for ob in [peer,*arms.values(),*limbs.values()]
            for curve in _curves(ob)]

scene.frame_set(4)
path = tuple(dict.fromkeys(range(3,8), _pose(parts)) for parts in joints.values())
args = motion, scene, dict(start=1, end=7), peer, joints, 'actor', 'partner', 4, 6, path
before = snapshot()
assert not _apply(*args, dict.fromkeys((5,6,7), .22))
assert snapshot() == before and not motion.changes['partner']
assert _apply(*args, dict.fromkeys((5,6,7), .08))
assert motion.changes['partner']['headroom'] == [5,6,7]
scene.frame_set(5)
assert abs(peer.location.z - .10) < 1e-6
key(peer, 4.5, (2,0,-.01))
assert not _verify(motion, scene, joints, 3, 7, 7, 'actor', 'partner', lower_from=5)
''')
