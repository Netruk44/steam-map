import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_thinking_comparison import canonical_offsets, compare, summarize, validate_thinking_trace


class ThinkingComparisonTests(unittest.TestCase):
    def test_whitespace_equivalence_does_not_hide_content_boundary_change(self):
        text = '😀 Good.\r\nNext topic.'
        self.assertEqual(canonical_offsets(text, [7]), canonical_offsets(text, [9]))
        self.assertNotEqual(canonical_offsets(text, [7]), canonical_offsets(text, [14]))

    def test_failed_and_missing_outputs_never_count_as_matching_whole_reviews(self):
        whole = {'status': 'complete', 'boundary_offsets': [], 'chunks': [{'text': 'x'}]}
        left = {'a': whole, 'b': {'status': 'failed'}, 'c': whole}
        right = {'a': whole, 'b': whole}
        result = compare(left, right, {cid: {'text': 'x'} for cid in 'abc'})
        self.assertEqual(result['common_accepted'], 1)
        self.assertEqual(result['identical_exact'], 1)
        summary = summarize(left, 3)
        self.assertEqual((summary['accepted'], summary['failed'], summary['sections']), (2, 1, 2))

    def fixture(self):
        trace = {'status': 'complete', 'phase': 'complete', 'reasoning_token_ids': [97, 62],
                 'reasoning_close_token_id': 62, 'bridge_token_ids': [10], 'reasoning_tokens': 2,
                 'reasoning_text': 'a>', 'generated_steps': [{'token': 98}], 'final_tokens': 1,
                 'elapsed_seconds': 1}
        result = {'generated_steps': [{'token': 98}], 'generated_tokens': 1,
                  'thinking': {'reasoning_tokens': 2, 'trace_file': 'trace.json'}}
        config = {'max_reasoning_tokens': 4, 'timeout_seconds': 2}
        return result, trace, config, lambda ids: ''.join(chr(x) for x in ids), 62, [10]

    def test_natural_closure_and_same_final_trace_required(self):
        args = self.fixture()
        validate_thinking_trace(*args)
        for key, value, error in [('reasoning_token_ids', [62, 97, 62], 'closure'),
                                  ('bridge_token_ids', [11], 'protocol'),
                                  ('generated_steps', [{'token': 99}], 'Final trace'),
                                  ('reasoning_text', 'wrong', 'text/token'),
                                  ('reasoning_tokens', 3, 'count')]:
            changed = copy.deepcopy(args[1]); changed[key] = value
            with self.assertRaisesRegex(ValueError, error):
                validate_thinking_trace(args[0], changed, *args[2:])

    def test_empty_or_budget_exhausted_reasoning_is_rejected(self):
        args = self.fixture()
        for tokens in ([], [97], [97, 97, 97, 97, 62]):
            changed = copy.deepcopy(args[1]); changed['reasoning_token_ids'] = tokens
            with self.assertRaises(ValueError):
                validate_thinking_trace(args[0], changed, *args[2:])


if __name__ == '__main__':
    unittest.main()
