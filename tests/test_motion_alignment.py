import unittest
from unittest.mock import Mock

from film_worker.motion_alignment import compare


class AlignmentTests(unittest.TestCase):
    def test_measured_offsets_exclude_occlusion_and_synthetic_joints(self):
        joint = dict(x=50, y=70, confidence=.72, source="pose")
        measured = dict(id=1, joints=dict(left_knee=joint, left_hip=joint, left_wrist=joint,
                                          right_hip=dict(joint, confidence=.45), right_knee=dict(joint, source="flow")))
        hidden = dict(id=1, joints={"right_hip": dict(joint, source="unknown", confidence=0)})
        rows = [dict(frame=i, people=persons) for i, persons in enumerate(
            ([measured], [], [measured, measured], [hidden], [measured]), 1)]
        project = Mock(side_effect=[dict(left_knee=(53, 66), left_hip=(50, 70)), None])
        result = compare(rows, project, 320, 180)
        self.assertEqual(result["samples"][0]["offset_px"], dict(left_knee=[3, -4], left_hip=[0, 0]))
        self.assertEqual((result["assessed_frames"], result["joints"], result["median_px"], result["p90_px"]),
                         (1, 2, 2.5, 5))
        self.assertEqual(result["skipped"], dict(ambiguous_cast=1, no_detection=1,
                                                  insufficient_joints=1, ambiguous_scene=1))

    def test_no_detections_are_not_zero_error(self):
        self.assertIsNone(compare([dict(frame=1, people=[])], None, 320, 180)["median_px"])
        with self.assertRaisesRegex(ValueError, "帧号"):
            compare([dict(frame=2, people=[])], None, 320, 180)
