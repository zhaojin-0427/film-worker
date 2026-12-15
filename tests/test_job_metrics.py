import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from film_worker import job_metrics


class MetricsTests(unittest.TestCase):
    def test_review_coverage_is_replaced_on_resume_and_reset_on_new_input(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            job_metrics.record(root, review_context='a')
            for checked in (202, 202, 904):
                job_metrics.record_review_coverage(root, checked, 904)
                job_metrics.record(root, review_context='a')
                stats = job_metrics.snapshot(root)
                self.assertEqual((stats['self_review_checked_frames'], stats['self_review_total_frames']),
                                 (checked, 904))
                self.assertEqual(stats['self_review_rounds'], 1)
            job_metrics.record(root, review_context='b')
            self.assertNotIn('self_review_checked_frames', job_metrics.snapshot(root))
            self.assertNotIn('self_review_total_frames', job_metrics.snapshot(root))

    def test_parallel_calls_include_reported_cost_only(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            log = folder / 'call.log'
            log.write_bytes(b'tokens used\r\n24,001\r\n' + b'x' * 32000)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda _: job_metrics.record_call(folder, 'codex-self-review-00001-00004', log), range(4)))
            log.write_text('missing usage')
            job_metrics.record_call(folder, 'codex-layout', log)
            job_metrics.record(folder, repairs=1, seconds={'render': 2})
            job_metrics.record(folder, seconds={'render': 1.5})
            saved = job_metrics.snapshot(folder)
            self.assertEqual(saved['known_tokens'], 96004)
            self.assertEqual(saved['calls'], 5)
            self.assertEqual(saved['self_review_calls'], 4)
            self.assertEqual(saved['calls_without_usage'], 1)
            self.assertEqual(saved['seconds']['render'], 3.5)
            self.assertEqual(saved['repairs'], 1)

    def test_one_round_survives_resume_and_format_retry_is_a_subset_of_calls(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for suffix in ('', '-format'):
                job_metrics.record(root, review_context='version-a')
                job_metrics.record_call(root, 'codex-self-review-00001-00004' + suffix, root / 'missing.log')
            results = job_metrics.snapshot(root)
            self.assertEqual((results['self_review_rounds'], results['self_review_calls'],
                              results['self_review_format_retries']), (1, 2, 1))
            job_metrics.record(root, review_context='version-b')
            self.assertEqual(job_metrics.snapshot(root)['self_review_rounds'], 2)
