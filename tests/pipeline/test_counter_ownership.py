"""A submission ID with multiple process owners must remain unresolved."""
import test_paths
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze_counter_capture import owner_index,unique_owner


class CounterOwnershipTests(unittest.TestCase):
    def test_shared_ids_are_not_last_writer_wins(self):
        index=owner_index([(100,11),(100,12),(101,11),(101,11),(0,11),(102,0)])
        self.assertIsNone(unique_owner(index,100))
        self.assertEqual(unique_owner(index,101),11)
        self.assertIsNone(unique_owner(index,999))
        self.assertIsNone(unique_owner(index,0))
        self.assertIsNone(unique_owner(index,102))


if __name__=='__main__':unittest.main()
