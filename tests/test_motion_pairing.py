import math
import unittest

from film_worker.motion_pairing import pair_tracks


def pose(x, angle=0, scale=1):
    points = dict(nose=(0, -40), left_shoulder=(-18, -15), right_shoulder=(18, -15),
                  left_hip=(-12, 30), right_hip=(12, 30), left_wrist=(-30, 35), right_wrist=(30, 35))
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    return {k: (x + c * u - s * v, 90 + s * u + c * v) for k, (u, v) in points.items()}


def detection(track, points, **flags):
    return dict(id=track, joints={k: dict(x=x, y=y, confidence=.86, source='pose')
                                  for k, (x, y) in points.items()}, **flags)


def sequence(samples, start=41):
    rows, projections = [], {}
    for f, (people, cast) in enumerate(samples, start):
        rows.append(dict(frame=f, people=people, shot=1))
        projections[f] = cast
    return rows, projections


class PairingTests(unittest.TestCase):
    def test_crossing_actor_order_and_wrist_positions_do_not_control_identity(self):
        samples = []
        for x in (60, 110, 160, 210, 260):
            a, b = pose(x), pose(320 - x)
            people = [detection(8, dict(b, left_wrist=a['left_wrist'], right_wrist=a['right_wrist'])),
                      detection(5, dict(a, left_wrist=b['left_wrist'], right_wrist=b['right_wrist']))]
            samples.append((people, dict(A=a, B=b)))
        rows, projections = sequence(samples)
        expected = {f: dict(A=5, B=8) if f != 43 else {} for f in range(41, 46)}
        self.assertEqual(pair_tracks(rows, projections, 320, 180), expected)
        for r in rows:
            r['people'].reverse()
        self.assertEqual(pair_tracks(rows, projections, 320, 180), expected)

    def test_cartwheel_and_reversed_shoulder_labels(self):
        samples = []
        for i in range(9):
            a = pose(160, i * math.pi / 4)
            b = pose(160, i * math.pi / 4 + math.pi)
            source = dict(a, left_shoulder=a['right_shoulder'], right_shoulder=a['left_shoulder'])
            samples.append(([detection(9, source), detection(6, b)], dict(A=a, B=b)))
        rows, projections = sequence(samples)
        self.assertEqual(pair_tracks(rows, projections, 320, 180), {n: dict(A=9, B=6) for n in projections})

    def test_close_up_with_no_hips_continues_to_edge_of_crop(self):
        # Head center on the draft and nose on the source can be well apart.
        measured = dict(nose=(837, 39), left_shoulder=(914, 206), right_shoulder=(1132, 151))
        close = dict(nose=(860, 70), left_shoulder=(950, 260), right_shoulder=(1080, 240))
        drift = dict(nose=(879, 206), left_shoulder=(966, 367), right_shoulder=(996, 389))
        person = detection(5, measured)
        person['joints']['right_shoulder']['confidence'] = .49
        rows, projections = sequence([([person], {'usher': p}) for p in (drift, close, close, drift)])
        self.assertEqual(pair_tracks(rows, projections, 1280, 720), {n: dict(usher=5) for n in projections})
        # Persistently poor agreement cannot establish an identity on its own.
        self.assertFalse(any(pair_tracks(rows, {n: dict(usher=drift) for n in projections}, 1280, 720).values()))

    def test_entering_at_the_edge_requires_two_visible_pivots_and_two_shared_anchors(self):
        source = dict(nose=(128, 149), left_shoulder=(98, 275), left_hip=(67, 648), right_hip=(76, 650))
        projected = dict(nose=(85, 126), left_shoulder=(141, 315), left_hip=(-15, 602))
        person = detection(2, source)
        rows, projections = sequence([([person], dict(guest=projected))] * 2)
        self.assertEqual(pair_tracks(rows, projections, 1280, 720), {41: dict(guest=2), 42: dict(guest=2)})
        projected['nose'] = (-1, 126)
        self.assertFalse(any(pair_tracks(rows, projections, 1280, 720).values()))
        projected['nose'] = (85, 126)
        for key in ('left_shoulder', 'left_hip'):
            person['joints'][key]['confidence'] = .47
        self.assertFalse(any(pair_tracks(rows, projections, 1280, 720).values()))

    def test_short_occlusion_never_supplies_source_ids_in_the_gap(self):
        person = detection(9, pose(80))
        samples = [([person], dict(A=pose(80)))] * 6
        rows, projections = sequence(samples)
        rows[2]['people'] = []
        rows[3]['people'] = [dict(person, ambiguous=True)]
        self.assertEqual(pair_tracks(rows, projections, 320, 180),
                         {41: dict(A=9), 42: dict(A=9), 43: {}, 44: {}, 45: dict(A=9), 46: dict(A=9)})

    def test_no_singleton_confirmation_through_missing_observation_or_cut(self):
        sample = [detection(4, pose(70))], {'A': pose(70)}
        rows, projections = sequence([sample] * 8)
        del projections[43]
        rows[4]['people'] = []
        rows[6]['shot'] = 2
        expected = {n: dict(A=4) if n in (41, 42) else {} for n in range(41, 49)}
        self.assertEqual(pair_tracks(rows, projections, 320, 180), expected)

    def test_two_sided_near_ties_veto_only_the_contested_roles(self):
        good = detection(7, pose(260))
        contested = detection(4, pose(60))
        for second, extra in ((detection(3, pose(63)), {}), (detection(3, pose(61), ambiguous=True), {}),
                              (detection(4, pose(10)), {}), (None, dict(duplicate=pose(63)))):
            people = [good, contested] + ([second] if second else [])
            rows, projections = sequence([(people, dict(A=pose(60), B=pose(260), **extra))] * 2)
            self.assertEqual(pair_tracks(rows, projections, 320, 180), {41: dict(B=7), 42: dict(B=7)})

    def test_sustained_role_conflict_is_local_to_the_cut(self):
        people = [detection(1, pose(70)), detection(2, pose(220))]
        samples = [(people, dict(A=pose(x), B=pose(290 - x))) for x in (70, 70, 220, 220)]
        rows, projections = sequence(samples)
        self.assertFalse(any(pair_tracks(rows, projections, 320, 180).values()))
        rows[2]['shot'] = rows[3]['shot'] = 2
        self.assertEqual(pair_tracks(rows, projections, 320, 180),
                         {41: dict(A=1, B=2), 42: dict(A=1, B=2), 43: dict(A=2, B=1), 44: dict(A=2, B=1)})

    def test_new_track_must_not_have_coexisted_with_its_predecessor(self):
        a, b = detection(1, pose(70)), detection(2, pose(220))
        rows, projections = sequence([([a, b], dict(A=pose(x))) for x in (70, 70, 220, 220)])
        self.assertFalse(any(pair_tracks(rows, projections, 320, 180).values()))
        for row in rows:
            row['people'] = [a] if row['frame'] < 43 else [b]
        self.assertEqual(pair_tracks(rows, projections, 320, 180),
                         {41: dict(A=1), 42: dict(A=1), 43: dict(A=2), 44: dict(A=2)})

    def test_no_inference_from_unobserved_or_unreliable_sources(self):
        point = pose(85)
        for case in ('flow', 'unknown', 'weak', 'ambiguous', 'interpolated', 'excluded', 'missing',
                     'far', 'large', 'small', 'behind', 'nan'):
            with self.subTest(case=case):
                person = detection(1, point)
                if case in ('flow', 'unknown'):
                    for joint in person['joints'].values():
                        joint.update(source=case)
                if case == 'weak':
                    for joint in person['joints'].values():
                        joint.update(confidence=.49)
                if case == 'ambiguous':
                    person['ambiguous'] = True
                if case == 'interpolated':
                    person['box_source'] = 'interpolated'
                actor = dict(far=pose(230), large=pose(85, scale=2), small=pose(85, scale=.15),
                             behind=pose(-100), missing={'nose': point['nose']}, nan=pose(math.nan)).get(case, point)
                rows, projections = sequence([([person], {'A': actor})] * 3)
                if case == 'excluded':
                    for row in rows:
                        row['excluded'] = 1
                self.assertEqual(pair_tracks(rows, projections, 320, 180), {41: {}, 42: {}, 43: {}})
