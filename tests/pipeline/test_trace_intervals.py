"""Trace interval union must not double-count overlapping encoder intervals."""
import test_paths
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze_metal_trace import merged_intervals


class TraceIntervalTests(unittest.TestCase):
    def test_overlaps_and_adjacent_intervals_merge_but_gaps_remain(self):
        self.assertEqual(merged_intervals([(5,9),(0,3),(2,6),(10,12),(12,13)]),[(0,9),(10,13)])
        self.assertEqual(merged_intervals([]),[])


if __name__=='__main__':unittest.main()
