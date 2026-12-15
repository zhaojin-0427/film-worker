import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from film_worker import job_metrics, media, visual_plan
from film_worker.engineering_checks import EngineeringValidationError


PASS = dict(action='pass', notes='已逐帧核对')


def block(frame):
    return dict(action='block', notes='手臂穿墙', issues=[
        dict(start=frame, end=frame, source='手扶墙', difference='手臂穿入墙内', fix='移回手臂')])


class ReviewDispatchTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        timeline = dict(display_size=[160, 90], source_sha256='a' * 64, time_base='1/24', end=14,
                        fps='24', pts=list(range(14)), audio_index=None)
        self.worker = SimpleNamespace(root=self.root, stage=self.root, count=14, final_size=(160, 90),
                                      request=dict(local_batch=True, model_slots=1), timeline=timeline,
                                      profile={}, env={}, progress=Mock(), accept_evidence=Mock())
        self.plan = dict(objects={'A': dict(kind='actor')}, shots=[
            dict(start=a, end=b, description='演员', camera=[dict(f=a)], tracks={'A': [dict(f=a)]})
            for a, b in [(1, 2), (3, 5), (6, 9), (10, 14)]])
        media.encode_images(self.root / visual_plan.draft_review.MOVIE, timeline, (160, 180),
                            lambda n: Image.new('RGB', (160, 180), (n * 11, 0, 0)), preview=True)
        self.pairs = ['a' * 64] * 14
        self.enterContext(patch.object(visual_plan.draft_review, 'pair_signatures', return_value=self.pairs))
        self.invoke = self.enterContext(patch.object(visual_plan, 'invoke', return_value=PASS))

    def review(self, instruction='本轮只复核'):
        return visual_plan.refine(self.worker, 'codex-self-review', self.plan, instruction)

    def assert_coverage(self, checked):
        stats = job_metrics.snapshot(self.root)
        self.assertEqual((stats['self_review_checked_frames'], stats['self_review_total_frames']), (checked, 14))

    def test_serial_block_stops_dispatch_including_on_checkpoint_replay(self):
        self.invoke.side_effect = [PASS, block(4)]
        for _ in range(2):
            with self.assertRaisesRegex(visual_plan.SelfReviewBlocked, '已核对 5/14 帧，未送出 2 段') as exc:
                self.review()
            self.assertEqual(exc.exception.issues[0]['start'], 4)
            self.assertEqual(self.invoke.call_count, 2)
            self.assert_coverage(5)
            self.assertFalse((self.root / '.checked-pairs.json').exists())

    def parallel_block(self, other):
        # The first segment stays in flight until the second segment's block is reported.
        first_started, block_seen = Event(), Event()
        self.worker.request['model_slots'] = 4
        self.worker.progress.side_effect = lambda *args: block_seen.set()

        def reply(worker, tag, prompt, images):
            if tag.endswith('00001-00002'):
                first_started.set()
                self.assertTrue(block_seen.wait(5))
                if isinstance(other, Exception):
                    raise other
                return other
            self.assertTrue(tag.endswith('00003-00005'), tag)
            self.assertTrue(first_started.wait(5))
            return block(4)

        self.invoke.side_effect = reply
        with self.assertRaisesRegex(visual_plan.SelfReviewBlocked, '未送出 2 段') as exc:
            self.review()
        self.assertEqual(self.invoke.call_count, 2)
        self.assertFalse((self.root / '.checked-pairs.json').exists())
        return exc.exception.issues

    def test_parallel_block_drains_and_caches_in_flight_pass(self):
        self.parallel_block(PASS)
        self.assert_coverage(5)
        cached = [media.read_json(path)['answer'] for path in (self.root / 'visual-checkpoints').glob('*.json')]
        self.assertCountEqual(cached, [PASS, block(4)])

    def test_parallel_block_precedes_in_flight_timeout_without_counting_failed_frames(self):
        issues = self.parallel_block(RuntimeError('timeout'))
        self.assertEqual([row['start'] for row in issues], [4])
        self.assert_coverage(3)

    def test_parallel_blocks_keep_both_findings_in_timeline_order(self):
        issues = self.parallel_block(block(1))
        self.assertEqual([row['start'] for row in issues], [1, 4])
        self.assert_coverage(5)

    def test_validated_block_stops_refill_while_checkpoint_is_being_written(self):
        self.worker.request['model_slots'] = 2
        second_started, saving_block, pass_seen = Event(), Event(), Event()
        self.worker.progress.side_effect = lambda *args: pass_seen.set()
        write = visual_plan.atomic_json

        def save(path, data):
            if data['answer']['action'] == 'block':
                saving_block.set()
                self.assertTrue(pass_seen.wait(5))
            write(path, data)

        def reply(worker, tag, prompt, images):
            if tag.endswith('00001-00002'):
                self.assertTrue(second_started.wait(5))
                return block(1)
            second_started.set()
            self.assertTrue(saving_block.wait(5))
            return PASS

        self.invoke.side_effect = reply
        with (patch.object(visual_plan, 'atomic_json', side_effect=save),
              self.assertRaisesRegex(visual_plan.SelfReviewBlocked, '未送出 2 段')):
            self.review()
        self.assertEqual(self.invoke.call_count, 2)

    def test_all_pass_covers_timeline_and_reuses_snapshot(self):
        self.worker.request['model_slots'] = 2
        notes = self.review()
        self.assertEqual([note.split()[0] for note in notes], ['F1', 'F3', 'F6', 'F10'])
        self.assertEqual(self.invoke.call_count, 4)
        self.assert_coverage(14)
        self.worker.progress.assert_called_with('codex_self_review', 14, 14)
        self.assertEqual(visual_plan.checked_snapshot(self.worker)['pairs'], self.pairs)
        self.review()
        self.assertEqual(self.invoke.call_count, 4)
        self.assert_coverage(14)

    def test_partial_scope_counts_unchanged_frames_but_preserves_last_passed_snapshot(self):
        self.review()
        self.pairs[0] = 'b' * 64  # F1–3 need review again, in two segments.
        self.invoke.return_value = block(1)
        with self.assertRaisesRegex(visual_plan.SelfReviewBlocked, '已核对 13/14 帧，未送出 1 段'):
            self.review('复查改动')
        self.assert_coverage(13)
        self.assertEqual(visual_plan.checked_snapshot(self.worker)['pairs'][0], 'a' * 64)

    def test_out_of_range_block_is_an_error_but_other_segments_can_be_reused(self):
        self.invoke.side_effect = [block(3), PASS, PASS, PASS, PASS]
        with self.assertRaisesRegex(EngineeringValidationError, '越界'):
            self.review()
        self.assertEqual(self.invoke.call_count, 4)
        self.assert_coverage(12)
        self.assertFalse((self.root / '.checked-pairs.json').exists())
        self.review()
        self.assertEqual(self.invoke.call_count, 5)
        self.assertTrue(self.invoke.call_args.args[1].endswith('00001-00002'))
        self.assert_coverage(14)

    def test_nonlocal_final_review_still_collects_every_segment(self):
        self.worker.request['local_batch'] = False
        self.invoke.side_effect = [block(1), PASS, PASS, block(11)]
        with self.assertRaises(visual_plan.SelfReviewBlocked) as exc:
            self.review()
        self.assertEqual(self.invoke.call_count, 4)
        self.assertEqual([row['start'] for row in exc.exception.issues], [1, 11])
        self.assertNotIn('self_review_checked_frames', job_metrics.snapshot(self.root))
