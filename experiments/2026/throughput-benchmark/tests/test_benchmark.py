import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))
import common
import compare
import benchmark
from llm_constraints import BoundaryJSON, reconstruct, ids_to_offsets, candidates


class AccountingTests(unittest.TestCase):
    def test_failed_attempts_consume_wall_without_counting_as_success(self):
        rows = [{'status': 'complete', 'items': 4, 'seconds': 2, 'input_tokens': 120},
                {'status': 'failed', 'items': 2, 'seconds': 6}]
        result = common.aggregate(rows, 10)
        self.assertEqual(result['successful_items'], 4)
        self.assertEqual(result['failed_items'], 2)
        self.assertEqual(result['successful_items_per_second_wall'], .4)
        self.assertEqual(result['mean_success_seconds_per_item'], .5)
        self.assertEqual(result['input_tokens_per_second_wall'], 12)

    def test_frozen_fixture_membership_and_reference_boundaries(self):
        reviews = common.load_rows('reviews')
        self.assertEqual(sum(r['role'] == 'primary' for r in reviews), 512)
        self.assertEqual(sum(r['role'] == 'stress' for r in reviews), 32)
        self.assertEqual(len({r['id'] for r in reviews}), 544)
        for row in reviews:
            self.assertEqual(common.sha(row['text'].encode()), row['text_sha256'])
            self.assertEqual(''.join(c['text'] for c in reconstruct(row['text'], row['reference_boundary_offsets'])), row['text'])
            allowed = {p['offset'] for p in candidates(row['text'], 'punctuation-lines')}
            self.assertTrue(set(row['reference_boundary_offsets']) <= allowed)
        pages = common.load_rows('pages')
        self.assertEqual(len(pages), 512)
        self.assertEqual(len({p['id'] for p in pages}), 512)

    def test_package_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'data').mkdir()
            (root / 'data/reviews.jsonl').write_text('')
            (root / 'asset').write_text('original')
            (root / 'manifest.json').write_text(json.dumps({'files': {'asset': common.sha(b'original')}}))
            with patch.object(common, 'ROOT', root):
                common.verify()
                (root / 'asset').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    common.verify()

    def test_comparison_rejects_mismatched_membership(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, ids in [('a', ['1']), ('b', ['2'])]:
                p = Path(d) / name / 'summary.json'
                p.parent.mkdir()
                p.write_text(json.dumps({'kind': 'segmentation', 'status': 'complete',
                    'successful_items_per_second_wall': 1, 'mean_success_seconds_per_item': 1,
                    'exact_reference_boundary_fraction': 1, 'failed_items': 0,
                    'manifest_sha256': 'same', 'selected_ids': ids, 'arguments': {'panel': 'primary', 'repeats': 1}}))
                paths.append(p)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                compare.compare(paths)
            self.assertIn('Unmatched workload', out.getvalue())
            self.assertNotIn('×', out.getvalue())

    def test_warmup_excluded_and_failures_preserved(self):
        import backends
        import llm_segment_reviews
        source = 'Good game.'
        row = {'id': 'test', 'role': 'primary', 'text': source, 'text_sha256': common.sha(source.encode()),
               'source_tokens': 3, 'reference_boundary_offsets': [],
               'reference_prompt_sha256': common.sha(b'prompt'),
               'reference_prompt_ids_sha256': common.sha(b'[1]')}
        engine = SimpleNamespace(json_tokens=lambda: {}, benchmark_identity={}, prompt=lambda *a: ('prompt', [1]))
        result = {'prompt_tokens': 1, 'generated_tokens': 2, 'boundary_offsets': [],
                  'chunks': [{'text': source}], 'raw_response': '{"boundary_ids":[]}', 'peak_mlx_bytes': 0}
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(output=Path(d) / 'run', panel='primary', limit=1, max_output_tokens=20,
                model=Path(d), backend='mlx', memory_gib=72, quantization='nf4', warmup=1, repeats=2, keep_going=True)
            with patch.object(benchmark, 'verify'), patch.object(benchmark, 'load_rows', return_value=[row]), \
                 patch.object(benchmark, 'local_model', return_value=Path(d)), patch.object(benchmark, 'model_identity', return_value={}), \
                 patch.object(backends, 'segmentation_engine', return_value=engine), \
                 patch.object(llm_segment_reviews, 'segment', side_effect=[result, result, RuntimeError('test failure')]), \
                 contextlib.redirect_stdout(io.StringIO()):
                benchmark.run_segmentation(args)
            summary = json.loads((args.output / 'summary.json').read_bytes())
            self.assertEqual(summary['status'], 'complete_with_failures')
            self.assertEqual(summary['successful_items'], 1)
            self.assertEqual(summary['failed_items'], 1)
            items = [json.loads(s) for s in (args.output / 'items.jsonl').read_text().splitlines()]
            self.assertEqual([r['phase'] for r in items], ['warmup', 'measured', 'measured'])


class TorchDecodeTests(unittest.TestCase):
    def test_cuda_control_flow_on_cpu_masks_tokens_and_reuses_cache(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed; run this test in the embedding environment')
        from backends import torch_generate
        text = '{"boundary_ids":[2]}'
        vocabulary = sorted(set(text) | {'x', '1', '3'})
        lexical = dict(enumerate(vocabulary))
        inv = {v: k for k, v in lexical.items()}
        seen = []
        def model(input_ids, past_key_values, **kwargs):
            n = len(seen)
            seen.append((input_ids.shape[1], past_key_values))
            logits = torch.zeros((1, 1, len(vocabulary)))
            logits[0, 0, inv['x']] = 100  # Higher but forbidden by the grammar.
            logits[0, 0, inv[text[n]]] = 50
            return SimpleNamespace(logits=logits, past_key_values=n + 1)
        state = BoundaryJSON(3)
        steps = torch_generate(model, torch, 'cpu', [1, 2, 3, 4], state,
            lambda: [t for t, fragment in lexical.items() if state.accepts(fragment)],
            lambda token: state.advance(lexical[token]), 100, lambda: None)
        self.assertEqual(state.text, text)
        self.assertEqual(len(steps), len(text))
        self.assertEqual(seen[0], (4, None))
        self.assertTrue(all(length == 1 and cache == i for i, (length, cache) in enumerate(seen[1:], 1)))
        seen.clear()
        state = BoundaryJSON(3)
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            torch_generate(model, torch, 'cpu', [1], state, lambda: [inv['{']],
                           lambda t: state.advance(lexical[t]), 1, lambda: None)


if __name__ == '__main__':
    unittest.main()
