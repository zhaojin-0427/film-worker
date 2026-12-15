import unittest
from unittest.mock import Mock

from film_worker.motion_alignment import compare


def projected(x):
    return dict(left_shoulder=(x, 20), right_shoulder=(x + 18, 20), left_hip=(x, 60), left_knee=(x, 90))


def detection(track, x):
    return dict(id=track, joints={k: dict(x=u, y=v, confidence=.85, source="pose")
                                  for k, (u, v) in projected(x).items()})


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

    def test_crossing_is_measured_on_both_sides_but_not_at_the_tie(self):
        positions = [(20, 180), (60, 140), (100, 100), (140, 60), (180, 20)]
        rows = [dict(frame=n, people=[detection(2, b), detection(1, a)])
                for n, (a, b) in enumerate(positions, 1)]

        def project(n, points):
            a, b = positions[n - 1]
            return dict(A=projected(a + 3), B=projected(b - 4))

        result = compare(rows, project, 320, 180)
        self.assertEqual((result["assessed_frames"], result["assessed_people"], result["joints"]), (4, 8, 32))
        self.assertEqual((result["multi_assessed_frames"], result["multi_pair_frames"]), (4, 4))
        self.assertEqual(result["risk_frames"], [3])
        self.assertEqual(result["risk_reasons"], {"3": ["ambiguous_pair"]})
        self.assertEqual(result["skipped"], {"ambiguous_pair": 1})
        self.assertEqual(result["skipped_people"], {"ambiguous_pair": 2})
        for sample in result["samples"]:
            actor, delta = ("A", 3) if sample["track"] == 1 else ("B", -4)
            self.assertEqual(sample["actor"], actor)
            self.assertEqual(sample["offset_px"]["left_hip"], [delta, 0])

    def test_two_tracks_cannot_claim_one_actor_and_missing_cast_is_not_forced(self):
        rows = [dict(frame=n, people=[detection(1, 20), detection(2, 22), detection(3, 160), detection(4, 270)])
                for n in (1, 2)]
        result = compare(rows, lambda *_: dict(A=projected(20), B=projected(160)), 320, 180)
        self.assertEqual(result["partial_frames"], 2)
        self.assertEqual([p["track"] for p in result["samples"]], [3, 3])
        self.assertEqual(result["skipped_people"], {"ambiguous_pair": 4, "no_close_actor": 2})
        self.assertEqual(result["risk_frames"], [1, 2])

    def test_sustained_role_change_is_a_conflict_unless_there_is_a_cut(self):
        rows = [dict(frame=n, shot=1, people=[detection(1, 20), detection(2, 160)]) for n in range(1, 5)]

        def project(n, points):
            a, b = (20, 160) if n < 3 else (160, 20)
            return dict(A=projected(a), B=projected(b))

        result = compare(rows, project, 320, 180)
        self.assertEqual(result["skipped"], {"identity_conflict": 4})
        self.assertIsNone(result["p90_px"])
        for row in rows[2:]:
            row["shot"] = 2
        self.assertEqual(compare(rows, project, 320, 180)["assessed_frames"], 4)

    def test_singleton_ambiguous_and_excluded_observations_never_confirm_a_pair(self):
        rows = [dict(frame=1, people=[detection(1, 20)]),
                dict(frame=2, people=[dict(detection(1, 20), ambiguous=True)]),
                dict(frame=3, people=[detection(1, 20)], excluded=2)]
        result = compare(rows, lambda *_: dict(A=projected(20), B=projected(160)), 320, 180)
        self.assertEqual(result["skipped"], {"unconfirmed_pair": 1, "ambiguous_cast": 2})
        self.assertEqual(result["risk_frames"], [1, 2, 3])
        self.assertFalse(result["samples"])

    def test_actor_exiting_the_frame_does_not_allow_a_silent_identity_swap(self):
        rows = [dict(frame=n, shot=1, people=[detection(1, 20), detection(2, 160)] if n <= 2 else
                     [detection(2, 160)]) for n in range(1, 5)]

        def project(n, points):
            return dict(A=projected(20), B=projected(160)) if n <= 2 else dict(A=projected(160))

        result = compare(rows, project, 320, 180)
        self.assertEqual(result['risk_frames'], [1, 2, 3, 4])
        self.assertEqual(result['skipped_people'], {'identity_conflict': 4})
        self.assertEqual([sample['track'] for sample in result['samples']], [1, 1])
        for row in rows[2:]:
            row['shot'] = 2
        self.assertEqual(compare(rows, project, 320, 180)['risk_frames'], [])
