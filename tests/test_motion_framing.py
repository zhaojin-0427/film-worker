import math
import unittest
from copy import deepcopy

from film_worker.motion_framing import framing_offsets


SIZE = (1280, 720)


def pose(x, y):
    return dict(nose=(x, y), left_shoulder=(x - 80, y + 125), right_shoulder=(x + 80, y + 125),
                left_hip=(x - 45, y + 400), right_hip=(x + 45, y + 400),
                left_ankle=(x - 45, y + 930), right_ankle=(x + 45, y + 930))


def detection(track, points):
    return dict(id=track, detection_confidence=.88,
                joints={k: dict(source='pose', confidence=.85, x=x, y=y) for k, (x, y) in points.items()
                        if not k.endswith('_ankle')})


def sequence(anchor=.92, count=6):
    frames = range(31, 31 + count)
    uv = [456 / 1280, 85 / 720] if anchor == .92 else [.29, .82]
    shot = dict(start=31, end=frames[-1], tracks={'A': [dict(f=31, uv=uv, anchor=anchor, depth=2)]})
    rows = [dict(frame=f, shot=7, people=[detection(40, pose(456, 85))]) for f in frames]
    projections = {f: {'A': pose(360, 150)} for f in frames}
    return shot, rows, projections


class FramingTests(unittest.TestCase):
    def test_face_anchors_recover_two_leaning_actors_with_crossed_head_projections(self):
        # Rounded points from a cropped handoff. In the original projection
        # both heads are nearer the left person's nose than the right one.
        a = dict(nose=(270, 518), left_shoulder=(368, 646), right_shoulder=(458, 605),
                 left_hip=(676, 887), right_hip=(687, 833), left_ankle=(1117, 1674), right_ankle=(402, 1487))
        b = dict(nose=(515, 404), left_shoulder=(579, 551), right_shoulder=(283, 570),
                 left_hip=(438, 815), right_hip=(305, 842), left_ankle=(335, 1139), right_ankle=(346, 1838))
        right = detection(3, dict(nose=(661, 299), left_shoulder=(851, 373), right_shoulder=(946, 316),
                                  left_hip=(1156, 698), right_hip=(1159, 678)))
        left = detection(8, dict(nose=(381, 294), left_shoulder=(389, 322), right_shoulder=(80, 260),
                                 left_hip=(276, 688), right_hip=(106, 682)))
        shot = dict(start=498, end=502, tracks={'A': [dict(f=498, uv=[.516, .415], screen_h=1.88, anchor=.92)],
                                                 'B': [dict(f=498, uv=[.298, .408], screen_h=1.81, anchor=.92)]})
        projections = {f: dict(A=a, B=b) for f in range(498, 503)}
        rows = [dict(frame=f, shot=12, people=[right, left] if f % 2 else [left, right]) for f in projections]
        before = deepcopy((shot, rows, projections))
        offsets = framing_offsets(shot, iter(rows), projections, *SIZE)
        self.assertEqual((shot, rows, projections), before)
        for f in projections:
            self.assertLess(math.dist(offsets[f]['A'], (391, -219)), 1)
            self.assertLess(math.dist(offsets[f]['B'], (-134, -110)), 1)

    def test_waist_needs_agreement_of_head_and_shoulders(self):
        shot, rows, projections = sequence(.52)
        offsets = framing_offsets(shot, rows, projections, *SIZE)
        for f in projections:
            delta = offsets[f]['A']
            self.assertLess(math.dist(delta, (96, -65)), 10)
            self.assertLessEqual(math.hypot(*delta), .15 * SIZE[1] + 1e-6)
        for row in rows:
            for side in ('left', 'right'):
                j = row['people'][0]['joints'][side + '_shoulder']
                j['x'] -= 180
                j['y'] += 110
        self.assertEqual(framing_offsets(shot, rows, projections, *SIZE), {})

    def test_uv_interpolation_pose_only_keys_and_calibration_resets(self):
        shot, rows, projections = sequence(count=12)
        track = shot['tracks']['A']
        track.extend([dict(f=32, pose={'torso': [28, 0, 0]}), dict(f=35, uv=[496 / 1280, 85 / 720]),
                      dict(f=36, uv=[.4, .5], depth=2), dict(f=37, uv=[.4, .5]),
                      dict(f=38, at=[1, 2, 3]), dict(f=39, uv=[.4, .5], screen_h=1.8),
                      dict(f=41, uv=[.4, .5], anchor=0)])
        offsets = framing_offsets(shot, rows, projections, *SIZE)
        self.assertEqual(set(offsets), set(range(31, 36)))
        self.assertAlmostEqual(offsets[32]['A'][0], 106)
        self.assertAlmostEqual(offsets[33]['A'][0], 108)  # fades to zero before the reset
        self.assertLess(math.hypot(*offsets[35]['A']), 52)

    def test_unreliable_source_or_visible_feet_veto_motion(self):
        shot, rows, projections = sequence()
        person = rows[0]['people'][0]
        joints = person['joints']
        cases = dict(ambiguous=dict(ambiguous=True), detector=dict(detection_confidence=.4),
                     floor=dict(foot_state={'left_ankle': 'support_candidate'}),
                     short_box=dict(box=[100, 0, 540, 550]),
                     ankle=dict(joints=dict(joints, right_ankle=dict(x=350, y=710, source='pose', confidence=.6))),
                     missing=dict(joints=dict(joints, nose=dict(joints['nose'], x=None))),
                     weak=dict(joints=dict(joints, nose=dict(joints['nose'], confidence=.41))),
                     flow=dict(joints=dict(joints, left_shoulder=dict(joints['left_shoulder'], source='flow'))))
        for case, changes in cases.items():
            with self.subTest(case=case):
                source = [dict(r, people=[dict(person, **changes)]) for r in rows]
                self.assertEqual(framing_offsets(shot, source, projections, *SIZE), {})

    def test_uv_may_not_replace_a_confirmed_or_ambiguous_track(self):
        shot, rows, projections = sequence()
        # Two indistinguishable detections, then two distinct ones where the
        # draft already matches a different person from the face UV.
        for other in (pose(456, 85), pose(360, 150)):
            source = [dict(r, people=[*r['people'], detection(3, other)]) for r in rows]
            self.assertEqual(framing_offsets(shot, source, projections, *SIZE), {})

    def test_only_corroborated_screen_anchors_and_cropped_roles_are_eligible(self):
        shot, rows, projections = sequence()
        key = shot['tracks']['A'][0]
        for entry in (dict(f=31, at=[0, 0, 0]), dict(key, anchor=0), dict(key, uv=[.44, .12]),
                      dict(key, uv=[-.1, .1]), dict(key, uv=[360 / 1280, 150 / 720])):
            with self.subTest(entry=entry):
                plan = dict(shot, tracks={'A': [entry]})
                self.assertEqual(framing_offsets(plan, rows, projections, *SIZE), {})
        base = projections[31]['A']
        cases = dict(visible=dict(base, left_ankle=(350, 690)), would_reveal=dict(base, left_ankle=(350, 775)),
                     missing={k: p for k, p in base.items() if k != 'right_ankle'},
                     nan=dict(base, left_ankle=(350, math.nan)),
                     small=dict(base, left_hip=(330, 280), right_hip=(390, 280)))
        for case, points in cases.items():
            with self.subTest(case=case):
                cast = {f: {'A': points} for f in projections}
                self.assertEqual(framing_offsets(shot, rows, cast, *SIZE), {})

    def test_cuts_occlusions_and_projection_gaps_cannot_confirm_short_runs(self):
        shot, rows, projections = sequence(count=11)
        for row in rows[2:]:
            row['shot'] = 8
        rows[4]['people'][0]['ambiguous'] = True
        del projections[38]
        rows[8]['people'] = []
        self.assertEqual(framing_offsets(shot, rows, projections, *SIZE), {})

    def test_motion_tapers_on_both_sides_of_gap_without_moving_the_gap(self):
        shot, rows, projections = sequence(count=15)
        rows[7]['excluded'] = True
        offsets = framing_offsets(shot, rows, projections, *SIZE)
        self.assertNotIn(38, offsets)
        self.assertEqual(len(offsets), 14)
        self.assertEqual(offsets[31], offsets[45])
        for f in range(31, 45):
            current, following = [offsets.get(i, {}).get('A', (0, 0)) for i in (f, f + 1)]
            self.assertLess(math.dist(current, following), .072 * SIZE[1])
