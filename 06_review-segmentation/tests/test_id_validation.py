import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_id_validation import select_cases, stress_matches


class FreshPanelTests(unittest.TestCase):
    def snapshot(self):
        games = {}
        for app in (1, 2, 3):
            reviews = []
            for n in range(18):
                body = '■□' * 40 if n == 0 else '[list]\n- controls are good\n- music is good\n- camera is slow\n[/list]\n\nBut the camera causes motion sickness.'
                reviews.append({'review_id': app * 100 + n, 'text': f'{app}.{n} {body}', 'text_token_count': 1200, 'was_null': False})
            games[str(app)] = {'variables': {'app_name': str(app)}, 'reviews': reviews}
        return {'games': games}

    def test_selection_is_deterministic_and_disjoint_by_id_and_text(self):
        source = self.snapshot()
        excluded = [{'review_id': 101, 'text': source['games']['1']['reviews'][1]['text']}]
        # A different ID with equivalent outer whitespace must also be excluded.
        source['games']['2']['reviews'][1]['text'] = '  ' + excluded[0]['text'] + '\n'
        cases, draws = select_cases(source, excluded, 43)
        self.assertEqual((cases, draws), select_cases(source, excluded, 43))
        self.assertEqual(len(cases), 12)
        self.assertNotIn(101, {c['review_id'] for c in cases})
        self.assertNotIn(201, {c['review_id'] for c in cases})
        self.assertEqual(len(cases), len({c['text'].strip() for c in cases}))
        self.assertEqual(6, sum(c['selection_role'].startswith('stress_') for c in cases))
        for case in cases:
            if case['selection_role'].startswith('stress_'):
                review = next(r for r in source['games'][str(case['appid'])]['reviews'] if r['review_id'] == case['review_id'])
                self.assertTrue(stress_matches(case['selection_role'].removeprefix('stress_'), review))

    def test_no_fallback_to_old_sources_if_a_stratum_is_empty(self):
        source = self.snapshot()
        for game in source['games'].values():
            for review in game['reviews']:
                review['text'] = 'ordinary prose ' + str(review['review_id'])
        with self.assertRaisesRegex(ValueError, 'non_prose'):
            select_cases(source, [], 43)

    def test_selection_does_not_modify_original_sources(self):
        source = self.snapshot(); before = copy.deepcopy(source)
        select_cases(source, [], 43)
        self.assertEqual(source, before)


if __name__ == '__main__':
    unittest.main()
