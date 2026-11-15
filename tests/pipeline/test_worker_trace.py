"""Coverage/gaps must clip overlapping spans and preserve measurement windows."""
import test_paths
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_worker_traces import gap_intervals, summarize_window, contains


class WorkerTraceTests(unittest.TestCase):
    def test_union_clips_to_window_and_counts_only_real_gaps(self):
        spans = [(-5, 3), (2, 6), (8, 15)]
        self.assertEqual(gap_intervals(spans, 0, 10), [(6, 8)])
        result = summarize_window(spans, 0, 10)
        self.assertAlmostEqual(result['encoder_span_fraction'], .8)
        self.assertEqual(result['gap_count'], 1)
        self.assertAlmostEqual(result['encoder_span_seconds']+result['gap_seconds'], result['seconds'])

    def test_empty_and_full_windows(self):
        self.assertEqual(gap_intervals([], 4, 9), [(4, 9)])
        self.assertEqual(gap_intervals([(0, 20)], 4, 9), [])
        spans = [(4, 9), (12, 15)]
        self.assertTrue(contains(spans, [4, 12], 4))
        self.assertFalse(contains(spans, [4, 12], 9))
        self.assertFalse(contains(spans, [4, 12], 10))
        self.assertTrue(contains(spans, [4, 12], 14))


if __name__ == '__main__':unittest.main()
