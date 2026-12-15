"""Deterministic tracking/QC tests, plus optional OpenCV and real model checks."""
import importlib.util
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from film_worker.motion import analyze_motion
from film_worker.motion_pose import JOINTS, MotionUnavailable, model_bytes, unknown
from film_worker.motion_qc import inspect_tracks, review_frames, solve_ik
from film_worker.motion_tracking import MAX_HISTORIES, GapRepair, IdTracker, flow_bridge
from film_worker.protocol import digest


def point(x, y, confidence=.9):
    return dict(x=x, y=y, confidence=confidence, source="pose")


def person(x=20, key=1):
    p = dict(box=[x, 0, x + 40, 100], detection_confidence=.9,
             joints={k: point(x + 15, 20) for k in JOINTS})
    if key is not None:
        p["id"] = key
    return p


def row(f, *people, shot=1):
    return dict(frame=f, time_s=(f - 1) / 30, shot=shot, camera_shift=[0, 0], people=list(people))


class MotionTests(unittest.TestCase):
    def test_no_models_writes_explicit_degraded_report_and_empty_tracks(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"FILM_WORKER_MOTION_MODELS": ""}):
            path = Path(tmp)
            source = path / "clip.mp4"
            source.write_bytes(b"no inference")
            result = analyze_motion(source, path / "motion")
            self.assertEqual(result["status"], "degraded")
            self.assertIn("FILM_WORKER_MOTION_MODELS", result["reason"])
            self.assertEqual(result, json.loads((path / "motion/report.json").read_bytes()))
            self.assertEqual((path / "motion/tracks.jsonl").read_bytes(), b"")

    def test_model_tamper_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "yolox-m.onnx").write_bytes(b"invalid")
            with self.assertRaisesRegex(MotionUnavailable, "SHA-256"):
                model_bytes(tmp, "yolox-m.onnx")

    def test_tracker_follows_crossing_people_and_discards_history_at_cuts(self):
        tracker = IdTracker()
        for f, (x, y) in enumerate(((0, 100), (20, 80), (40, 60), (60, 40), (80, 20))):
            a, b = person(x, None), person(y, None)
            tracker.assign([b, a] if f % 2 else [a, b], f / 30)
            self.assertEqual((a["id"], b["id"]), (1, 2))
        p = person(80, None)
        tracker.assign([p], .2, cut=True)
        self.assertEqual(p["id"], 3)
        q = person(80, None)
        tracker.assign([q], .8)
        self.assertEqual(q["id"], 4)

    def test_assignment_does_not_steal_another_detections_only_track(self):
        for reverse in (True, False):
            tracker = IdTracker()
            tracker.assign([person(20, None), person(48, None)], 0)
            a, b = person(8, None), person(30, None)
            # B is closest to track 1, but only B can continue track 2.
            tracker.assign([b, a] if reverse else [a, b], .03)
            self.assertEqual((a["id"], b["id"]), (1, 2))
            self.assertFalse(a.get("ambiguous") or b.get("ambiguous"))

    def test_merged_crossing_does_not_change_velocity_history(self):
        tracker = IdTracker()
        tracker.assign([person(0, None), person(40, None)], 0)
        tracker.assign([person(10, None), person(30, None)], .03)
        merged = person(20, None)
        tracker.assign([merged], .06)
        self.assertTrue(merged["ambiguous"])
        self.assertNotIn(merged["id"], tracker.histories)
        self.assertEqual([h[-1][0] for h in tracker.histories.values()], [.03, .03])
        a, b = person(30, None), person(10, None)
        tracker.assign([b, a], .09)
        self.assertEqual((a["id"], b["id"]), (1, 2))

    def test_competing_detections_are_all_uncertain_including_unmatched(self):
        tracker = IdTracker()
        tracker.assign([person(10, None)], 0)
        people = [person(10, None) for _ in range(3)]
        tracker.assign(people, .03)
        self.assertTrue(all(p.get("ambiguous") for p in people))
        self.assertEqual(len({p["id"] for p in people}), 3)
        self.assertEqual(set(tracker.histories), {1})

    def test_equal_global_assignments_are_uncertain_even_without_local_ties(self):
        tracker = IdTracker()
        tracker.assign([person(10, None), person(25, None)], 0)
        people = [person(15, None), person(20, None)]
        with patch("film_worker.motion_tracking._match_cost", side_effect=[.11, .21, .25, .35]):
            tracker.assign(people, .03)
        self.assertTrue(all(p.get("ambiguous") for p in people))
        self.assertEqual(set(tracker.histories), {1, 2})

    def test_weak_evidence_after_occlusion_cannot_claim_a_track(self):
        tracker = IdTracker()
        tracker.assign([person(20, None), person(50, None)], 0)
        tracker.assign([], .03)
        weak = person(15, None)
        weak["joints"].update({k: unknown() for k in JOINTS[7:]})
        tracker.assign([weak], .06)
        self.assertTrue(weak["ambiguous"])
        self.assertNotIn(weak["id"], tracker.histories)

    def test_rapidly_changing_crowd_has_bounded_history(self):
        tracker = IdTracker()
        for frame in range(10):
            people = [person(100 * (12 * frame + i), None) for i in range(12)]
            tracker.assign(people, frame / 120)
            self.assertLessEqual(len(tracker.histories), MAX_HISTORIES)
            self.assertTrue(all(p["id"] in tracker.histories for p in people))

    def test_track_ambiguity_and_occlusion_are_flagged(self):
        tracker = IdTracker()
        tracker.assign([person(0, None), person(10, None)], 0)
        p = person(5, None)
        tracker.assign([p], .03)
        p["joints"].update(left_ankle=unknown(.1), right_ankle=unknown(.15))
        rows = [row(1, p), row(2), row(3), row(4, shot=2)]
        issues = inspect_tracks(rows, 200, 100)
        self.assertEqual({i["kind"] for i in issues}, {"identity", "occlusion", "no_pose"})
        self.assertEqual([(i["start"], i["end"]) for i in issues if i["kind"] == "no_pose"], [(2, 3), (4, 4)])
        self.assertEqual(review_frames(rows, issues, [1, 4]), [1, 2, 3, 4])
        self.assertTrue(all(i["evidence"] for i in issues))

    def test_ik_respects_lengths_bend_and_unknown_or_unreachable_joints(self):
        self.assertIsNone(solve_ik((0, 0), (1, 1), (11, 0), 5, 5))
        self.assertIsNone(solve_ik((0, 0), (1, 0), (6, 0), 5, 5))
        self.assertEqual(solve_ik((0, 0), (3, -2), (6, 0), 5, 5), (3, -4))
        rows = [row(n, person()) for n in range(1, 8)]
        for r in rows:
            r["people"][0]["joints"].update(left_hip=point(20, 10), left_knee=point(36, 22), left_ankle=point(20, 34))
        middle = rows[3]["people"][0]["joints"]
        middle["left_knee"] = point(34, 21, .45)
        rows[4]["people"][0]["joints"]["left_knee"] = unknown()
        rows[5]["people"][0]["joints"]["left_knee"] = point(65, 22)
        issues = inspect_tracks(rows, 200, 100)
        self.assertEqual(middle["left_knee"]["source"], "ik")
        self.assertEqual(math.dist((20, 10), (middle["left_knee"]["x"], middle["left_knee"]["y"])), 20.)
        self.assertEqual(rows[4]["people"][0]["joints"]["left_knee"]["source"], "unknown")
        self.assertEqual(rows[5]["people"][0]["joints"]["left_knee"]["x"], 65)
        self.assertTrue({"repaired", "bone_length"}.issubset({i["kind"] for i in issues}))

    def test_jump_and_slide_checks_compensate_camera_translation(self):
        rows = [row(n, person(5 * n)) for n in range(1, 9)]
        for item in rows:
            item["camera_shift"] = [5, 0]
        self.assertFalse(inspect_tracks(rows, 200, 100))
        for item in rows:
            item["camera_shift"] = [0, 0]
        rows[4]["people"][0]["joints"]["right_wrist"] = point(120, 30)
        for name in ("left_hip", "right_hip", "left_ankle", "right_ankle"):
            rows[4]["people"][0]["joints"][name]["y"] -= 15
        issues = inspect_tracks(rows, 200, 100)
        self.assertTrue({"foot_slide", "joint_jump", "airborne"}.issubset({i["kind"] for i in issues}))
        self.assertEqual(rows[4]["people"][0]["foot_state"]["left_ankle"], "raised_candidate")

    @unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"), "optional OpenCV")
    def test_bidirectional_flow_requires_two_anchors_and_stays_in_shot(self):
        import numpy as np

        rng = np.random.default_rng(5)
        base = rng.integers(0, 256, (120, 160), dtype=np.uint8)
        frames = [np.roll(base, i * 2, axis=1) for i in range(3)]
        a, c = person(), person()
        a["joints"] = {k: unknown() for k in JOINTS}
        c["joints"] = {k: unknown() for k in JOINTS}
        a["joints"]["left_wrist"], c["joints"]["left_wrist"] = point(70, 60), point(74, 60)
        rows = [row(1, a), row(2), row(3, c)]
        repair = GapRepair()
        for r, image in zip(rows, frames):
            repair.add(r, image, (1., 1.))
        j = rows[1]["people"][0]["joints"]["left_wrist"]
        self.assertEqual(j["source"], "flow")
        self.assertEqual(j["anchors"], [1, 3])
        self.assertAlmostEqual(j["x"], 72., delta=.2)
        self.assertLess(j["confidence"], .42)
        self.assertIsNone(rows[1]["people"][0]["joints"]["nose"]["x"])
        for times, end in [([0, .03, .07], 110), ([0, .1, .2], 74)]:
            self.assertFalse(flow_bridge(frames, [(70, 60)], [(end, 60)], times, [1.5]))
        self.assertFalse(flow_bridge(frames * 2, [(70, 60)], [(74, 60)], list(range(6)), [1.5]))
        repair = GapRepair()
        middle = row(2)
        for r, image in zip([row(1, a), middle, row(3, c, shot=2)], frames):
            repair.add(r, image, (1., 1.))
        self.assertFalse(middle["people"])
        repair = GapRepair()
        middle = row(2, dict(person(key=5), ambiguous=True))
        for r, image in zip([row(1, a), middle, row(3, c)], frames):
            repair.add(r, image, (1., 1.))
        self.assertEqual([p["id"] for p in middle["people"]], [5])

    @unittest.skipUnless(os.environ.get("FILM_WORKER_TEST_MOTION_VIDEO"), "requires local test video and models")
    def test_actual_local_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            numbers = []
            result = analyze_motion(os.environ["FILM_WORKER_TEST_MOTION_VIDEO"], path, progress=numbers.append)
            self.assertIn(result["status"], ("ok", "review"))
            self.assertGreater(result["track_count"], 0)
            rows = [json.loads(line) for line in (path / "tracks.jsonl").read_bytes().splitlines()]
            self.assertEqual([r["frame"] for r in rows], list(range(1, result["frame_count"] + 1)))
            self.assertEqual(numbers, [r["frame"] for r in rows])
            self.assertTrue(all((path / name).is_file() for name in result["evidence"]))
            self.assertEqual(result["tracks_sha256"], digest(path / "tracks.jsonl"))


if __name__ == "__main__":
    unittest.main()
