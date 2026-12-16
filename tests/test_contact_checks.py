"""Declared hand-to-person contacts use the existing, single visual review."""
import hashlib
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from film_worker import contact_checks as contacts


def empty():
    return dict(contacts=[], frames=6, severe_frames=0, max_penetration_m=0.)


def actor(name):
    return dict(name=name, start=1, end=6, objects={'A': 'A.001', 'B': 'B · 乙.001', 'prop': 'card'}, settings=None,
                **{kind: dict(corrected_numbers=[], before=empty(), after=empty()) for kind in contacts.KINDS})


def report():
    reach = dict(actor='A.001', target='B · 乙.001', side='L', target_side='R', part='forearm',
                 start=2, end=6, before_m=[.12, .14, .01, .06, 0], after_m=[0, .06, .05, .03, 0])
    return dict(version=contacts.VERSION, verified=True, source_sha256='s' * 64, frames=6,
                actors=[actor('A.001'), actor('B · 乙.001')], reaches=[reach])


class ContactChecksTest(unittest.TestCase):
    def test_only_the_free_reaching_hand_can_be_declared(self):
        objects = dict(A=dict(kind='actor'), B=dict(kind='actor'), prop=dict(kind='box', size=[.08, .06, .02]))
        entry = dict(actor='A', side='L', target='B', target_side='R', part='wrist', start=2, end=4)
        shot = dict(start=1, end=6, tracks=dict.fromkeys(objects), reaches=[entry])
        self.assertEqual(contacts.reach_ranges(shot, objects), [entry])
        for held in (['prop'], {'prop': 'both'}, {'prop': 'L'}, 'prop'):
            with self.subTest(held=held), self.assertRaises(ValueError):
                contacts.reach_ranges(dict(shot, support={'A': dict(held=held)}), objects)
        valid = dict(shot, support={'A': dict(held={'prop': 'R'})})
        self.assertEqual(contacts.reach_ranges(valid, objects), [entry])
        with self.assertRaisesRegex(ValueError, '挂接'):
            contacts.reach_ranges(shot, dict(objects, prop=dict(parent='A:forearm.L')))
        for parent in ('A:forearm.R', 'A:shin.L', 'B:forearm.L'):
            self.assertEqual(contacts.reach_ranges(shot, dict(objects, prop=dict(parent=parent))), [entry])
        # A prop outside this shot cannot reserve that hand.
        self.assertEqual(contacts.reach_ranges(shot, dict(objects, old=dict(parent='A:forearm.L'))), [entry])
        for change in (dict(part=[]), dict(actor='unlisted'), dict(target='prop'), dict(end=False),
                       dict(side='both'), dict(target_side='X'), dict(actor='B')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                contacts.reach_ranges(dict(shot, reaches=[dict(entry, **change)]), objects)

    def test_only_gaps_above_six_centimetres_share_the_same_summary_and_focus(self):
        data = contacts.summarize(report())
        self.assertEqual(contacts.check(data, 6, 's' * 64)['after_frames'], 0)
        self.assertEqual(data['focus_frames'], [2, 6])
        self.assertEqual(data['summary']['before_frames'], 2)
        data['reaches'][0]['after_m'] = [.060001, .09, .06, .071, .06]
        with self.assertRaisesRegex(ValueError, '汇总不符'):
            contacts.check(data, 6, 's' * 64)
        data['handoffs'] = [dict(actor='A.001', side='R', object='card', start=2, end=3,
                                 before_m=[.04, .07], after_m=[.03, .04])]
        contacts.summarize(data)
        self.assertEqual(data['summary'], dict(actors=2, corrected_frames=0, before_frames=2,
                                                after_frames=3, severe_ranges=3))
        self.assertEqual(data['focus_frames'], [2, 3, 5, 6])
        self.assertEqual([(row['start'], row['end']) for row in data['unresolved']], [(3, 3), (2, 3), (5, 5)])
        self.assertIn('A.001 L 手与 B · 乙.001 R 前臂', data['unresolved'][1]['issue'])
        self.assertIn('F3 最大间距 9.00 cm', data['unresolved'][1]['issue'])
        with self.assertRaisesRegex(ValueError, '全片自检记录'):
            contacts.check(data, 6, 's' * 64)

    def test_measurements_require_two_real_actors_in_one_shot_and_a_gap_per_frame(self):
        data = report()
        reach = data['reaches'][0]
        for invalid in (None, False, [None], [reach, reach], [dict(reach, target='B')],
                        [dict(reach, target=reach['actor'])], [dict(reach, actor=['A.001'])],
                        [dict(reach, side='X')], [dict(reach, target_side=0)], [dict(reach, part='hand')],
                        [dict(reach, end=7)], [dict(reach, start=True)]):
            with self.subTest(entries=invalid), self.assertRaisesRegex(ValueError, '人物接触报告'):
                contacts.summarize(dict(data, reaches=invalid))
        for field in ('before_m', 'after_m'):
            for values in (None, '00000', [0] * 4, [0] * 6, [-.01] * 5, [False] * 5, [float('nan')] * 5,
                           [float('inf')] * 5):
                with self.subTest(field=field, values=values), self.assertRaisesRegex(ValueError, '距离复检不完整'):
                    contacts.summarize(dict(data, reaches=[dict(reach, **{field: values})]))
        data['actors'][1]['start'] = 2
        with self.assertRaisesRegex(ValueError, '镜头不符'):
            contacts.summarize(data)

    def test_review_digest_preserves_historical_reports_and_binds_reach_measurements(self):
        data = report()
        reaches = data.pop('reaches')
        evidence = {'movie': 'z' * 64}
        original = [evidence, data['actors'], [], None]
        historical = hashlib.sha256(json.dumps(original, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(contacts._review_digest(data, evidence), historical)
        self.assertEqual(contacts._review_digest(dict(data, reaches=[]), evidence), historical)
        data['reaches'] = reaches
        data['reaches'][0]['after_m'][1] = .16
        contacts.summarize(data)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path, movie, record = folder / contacts.REPORT, folder / contacts.REVIEW_MOVIE, folder / '制作记录.md'
        data['compiled'] = 'c' * 64
        path.write_text(json.dumps(data), encoding='utf-8')
        movie.write_bytes(b'movie')
        record.write_bytes(b'compared')
        evidence = dict(review_version=contacts.REVIEW_VERSION, verdict='pass', frame_count=6,
                        source=data['source_sha256'], scene=data['compiled'], record=contacts.checksum(record),
                        movie=contacts.checksum(movie), contacts=contacts.checksum(path))
        (folder / '.author-review.json').write_text(json.dumps(evidence), encoding='utf-8')
        contacts.attach_review(data, path)
        self.assertEqual(contacts.check(data, 6, data['source_sha256'], record=record)['severe_ranges'], 1)
        # Same risk summary, different underlying measurement.
        changed = deepcopy(data)
        changed['reaches'][0]['before_m'][0] += .01
        with self.assertRaisesRegex(ValueError, '全片自检记录'):
            contacts.check(changed, 6, data['source_sha256'], record=record)

    def test_reopening_measures_the_target_actor_with_the_actual_root_name(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path, project = folder / contacts.REPORT, folder / 'scene.blend'
        project.write_bytes(b'scene')
        data = report()
        data.update(verified=False, compiled=contacts.checksum(project))
        path.write_text(json.dumps(data), encoding='utf-8')
        scene = SimpleNamespace(objects=dict.fromkeys(data['actors'][0]['objects'].values()))
        cast = {a['name']: {} for a in data['actors']}
        timeline = dict(source_sha256=data['source_sha256'], pts=list(range(6)))

        def measure(current, rows, actors, field):
            self.assertEqual((current, actors, field), (scene, cast, 'after_m'))
            self.assertEqual(rows[0]['target'], 'B · 乙.001')
            rows[0][field][-1] = .08

        modules = dict(contact_solver=SimpleNamespace(audit_actor=Mock(side_effect=lambda *_: empty())),
                       contact_support=SimpleNamespace(audit_support=Mock(side_effect=lambda *_, **kw: empty())),
                       contact_cast=SimpleNamespace(between=Mock(return_value=[])),
                       support_reach=SimpleNamespace(measure=measure), rig_delivery=SimpleNamespace(find_actors=lambda _: cast))
        with patch.dict(sys.modules, modules):
            result = contacts.recheck(scene, path, project, timeline)
        self.assertTrue(result['verified'])
        self.assertEqual(result['unresolved'][0]['start'], 6)
        self.assertEqual(result['visibility']['risk_frames'], [6])
        self.assertEqual(result['visibility']['unknown_frames'], [6])
