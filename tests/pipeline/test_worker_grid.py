"""Three-/four-worker schedules preserve each source's whole serial batch."""
import test_paths
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_worker_grid import parse_mode, register_modes
from benchmark_workers import MODES, shards


class WorkerGridTests(unittest.TestCase):
    def test_uneven_multiworker_shards_preserve_batches_and_coverage(self):
        cases = [{'id': str(i)} for i in range(103)]
        for workers in [3, 4]:
            for batch in [1, 2, 4, 8, 16]:
                assigned = shards(cases, batch, workers)
                originals = [cases[start:start+batch] for start in range(0, len(cases), batch)]
                self.assertEqual(sorted(c['id'] for subset in assigned for c in subset), sorted(c['id'] for c in cases))
                for index, subset in enumerate(assigned):
                    self.assertEqual([subset[start:start+batch] for start in range(0, len(subset), batch)], originals[index::workers])

    def test_configuration_validation_and_registration(self):
        self.assertEqual(parse_mode('3x8'), (3, 8))
        register_modes(['3x8', '4x4'])
        self.assertEqual(MODES['3x8'], (3, 8, True))
        for invalid in ['0x8', '9x8', '3x3', '3x8x4', 'bad']:
            with self.assertRaises(ValueError):parse_mode(invalid)
        with self.assertRaises(ValueError):register_modes(['3x8', '3x8'])


if __name__ == '__main__':unittest.main()
