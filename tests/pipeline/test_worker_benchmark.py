"""Worker isolation and matched batch membership without loading model weights."""
import test_paths
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_workers import private_engine, shards, wired_bytes


class WorkerBenchmarkTests(unittest.TestCase):
    def test_shards_preserve_whole_serial_batches_and_exact_membership(self):
        cases = [{'id': str(i)} for i in range(35)]
        for batch in [4, 8, 16]:
            assigned = shards(cases, batch, 2)
            original = [cases[i:i+batch] for i in range(0, len(cases), batch)]
            for worker, subset in enumerate(assigned):
                self.assertEqual([subset[i:i+batch] for i in range(0, len(subset), batch)], original[worker::2])
            self.assertEqual(sorted(c['id'] for s in assigned for c in s), sorted(c['id'] for c in cases))
        with self.assertRaises(ValueError):shards([{'id': 'same'}, {'id': 'same'}], 4, 2)

    def test_private_engine_shares_weights_but_not_mutable_generation_state(self):
        base = SimpleNamespace(model=object(), tokenizer={'settings': {'normalizer': None}},
                               lexical={1: '['}, generate='old adapter', _baseline_generate='bound old engine')
        first, second = private_engine(base), private_engine(base)
        self.assertIs(first.model, base.model);self.assertIs(second.model, base.model)
        self.assertFalse(hasattr(first, 'generate'));self.assertFalse(hasattr(first, '_baseline_generate'))
        first.tokenizer['settings']['normalizer'] = 'changed'
        first.lexical[2] = ']'
        self.assertIsNone(second.tokenizer['settings']['normalizer'])
        self.assertNotIn(2, second.lexical)
        self.assertEqual(base.generate, 'old adapter')

    def test_system_wired_parser_uses_reported_page_size(self):
        self.assertEqual(wired_bytes('Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages wired down: 123.'), 123*16384)
        self.assertIsNone(wired_bytes('not a vm_stat report'))


if __name__ == '__main__':unittest.main()
