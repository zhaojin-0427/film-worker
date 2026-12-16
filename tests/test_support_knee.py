"""A cropped lateral fold must have a matching camera, cadence and unclaimed arm."""
import unittest
from importlib.util import find_spec

if find_spec('numpy'):
    import numpy as np
    from film_worker.support_knee import _continuous, _raised, _rays, _strip, _windows


@unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
class KneeTests(unittest.TestCase):
    def setUp(self):
        self.luma = np.random.default_rng(15).integers(0, 255, (90, 160), dtype=np.uint8)
        self.rows = [dict(frame=i + 41, shot=shot, people=[], repeat_previous=i in (1, 2, 5),
                          luma=np.roll(self.luma, shift, axis=1))
                     for i, (shot, shift) in enumerate(((2, 0), (2, 0), (2, 0), (3, 5), (3, 7), (3, 7), (4, 11)))]

    def test_candidate_cut_on_a_pan_is_allowed_but_a_new_scene_or_gap_is_not(self):
        self.assertEqual(list(_windows(self.rows)), [(41, 44, 46)])
        self.assertEqual(list(_windows(self.rows[:-1])), [])
        for i, patch in [(2, dict(repeat_previous=False)), (3, dict(repeat_previous=True)),
                         (4, dict(shot=4)), (5, dict(frame=48)), (3, dict(excluded=True)),
                         (6, dict(luma=None)), (3, dict(luma=np.flipud(self.luma)))]:
            with self.subTest(i=i, key=next(iter(patch))):
                rows = [r.copy() for r in self.rows]
                rows[i].update(patch)
                self.assertEqual(list(_windows(rows)), [])
        self.assertFalse(_continuous(np.zeros_like(self.luma), np.zeros_like(self.luma)))

    def test_only_one_cropped_unclaimed_arm_with_direct_observations(self):
        joints = {f'right_{name}': dict(x=710, y=y, confidence=.7, source='pose')
                  for name, y in [('shoulder', 520), ('elbow', 429), ('wrist', 310)]}
        p = dict(id=5, detection_confidence=.79, box=[265, 220, 780, 710], joints=joints)
        row = dict(people=[p])
        size = (1280, 720)
        self.assertEqual(_raised(row, {}, size)[0], 6)
        self.assertIsNone(_raised(row, {'other': 5}, size))
        self.assertIsNone(_raised(dict(people=[p, dict(p, id=7)]), {}, size))
        self.assertIsNone(_raised(dict(people=[dict(p, ambiguous=True)]), {}, size))
        joints['right_elbow']['source'] = 'ik'
        self.assertIsNone(_raised(row, {}, size))
        joints['right_elbow']['source'] = 'pose'
        joints['right_knee'] = dict(x=330, y=410, confidence=.7, source='pose')
        self.assertIsNone(_raised(row, {}, size))

    def test_edges_require_motion_and_work_with_either_polarity(self):
        background = np.full((90, 160), 35, dtype=np.uint8)
        view = background.copy()
        view[40:50, 35:70] = 185
        for image, other in ((view, background), (255 - view, 255 - background)):
            args = (1280, 720), np.array([300, 360]), np.array([240, 0]), 40.
            strip = _strip(image, other, *args)
            np.testing.assert_allclose(strip, [[300, 360], [540, 360]])
            self.assertIsNone(_strip(image, image, *args))
            self.assertIsNone(_strip(other, other, *args))

    def test_both_depths_preserve_a_fixed_bone(self):
        camera = np.column_stack((np.eye(3), np.zeros(3)))
        origin = np.array([0., 0., 3.])
        points = _rays(camera, origin, .6, np.array([[0., 0.], [.1, .1]]))
        np.testing.assert_allclose(points[:2, 2], [2.4, 3.6])
        np.testing.assert_allclose(np.linalg.norm(points - origin, axis=1), .6)
