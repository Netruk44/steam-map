import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_id_validation import describe, render
from report_thinking_comparison import compare


class IDValidationReportTests(unittest.TestCase):
    def test_failed_attempt_costs_are_retained_without_counting_a_partition(self):
        rows = {'ok': {'status': 'complete', 'chunks': [{'text': 'One assessment.'}], 'boundary_offsets': [],
                       'candidate_count': 20, 'candidate_selection_fraction': 0, 'reasoning_tokens': 10, 'seconds': 1},
                'failed': {'status': 'failed', 'error': 'budget', 'reasoning_tokens': 100, 'seconds': 3}}
        summary = describe(rows, 2)
        self.assertEqual((summary['accepted'], summary['failed'], summary['sections']), (1, 1, 1))
        self.assertEqual(summary['reasoning_tokens_including_failures'], 110)
        self.assertEqual(summary['recorded_seconds'], 4)
        self.assertEqual(summary['nearly_all_candidate_reviews'], [])

    def test_standalone_html_embeds_untrusted_source_without_closing_script(self):
        text = '</script><script>untrusted review 😀\r\n'
        case = {'id': '1-1', 'title': 'Example', 'review_id': 1, 'text': text, 'selection_role': 'seeded_random_1'}
        rows = {'1-1': {'status': 'complete', 'chunks': [{'start': 0, 'end': len(text), 'text': text}],
                       'boundary_offsets': [], 'candidate_count': 0, 'candidate_selection_fraction': None, 'seconds': 1}}
        variants = {name: {'label': name, 'rows': rows, 'summary': describe(rows, 1)} for name in ('thinking', 'no-thinking')}
        agreement = compare(rows, rows, {'1-1': case})
        data = {'panel': {'cases': [case]}, 'variants': variants, 'agreement': agreement,
                'strata': {'core': {**{name: v['summary'] for name, v in variants.items()}, 'agreement': agreement}},
                'templates': {'system': {'text': text}, 'ids': {'text': 'Select IDs'}}, 'configuration': {}, 'notes': []}
        html = render(data, Path('/tmp/report'))
        self.assertEqual(html.count('<script'), 2)
        raw = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
        self.assertEqual(json.loads(raw)['panel']['cases'][0]['text'], text)


if __name__ == '__main__':
    unittest.main()
