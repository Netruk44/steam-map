from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_sampling import sampling_paths, select


class ProfileSamplingTests(unittest.TestCase):
    def snapshot(self, count=80):
        games = {}
        for app, special in ((427520, 211006656), (1472660, 209778886)):
            rows = [{'review_id': special if i == 0 else app * 1000 + i, 'text': 'Good game.', 'text_token_count': 20} for i in range(count)]
            games[str(app)] = {'variables': {'app_name': str(app)}, 'reviews': rows}
        return {'games': games}

    def test_uniform_sources_retain_duplicate_text_and_exclude_forced_diagnostics(self):
        source = self.snapshot(); a = select(source, [], 44); b = select(source, [], 44)
        self.assertEqual(a, b)
        self.assertEqual(len(a['primary']), 100)
        self.assertEqual(len({c['text'] for c in a['primary']}), 1)
        self.assertFalse({c['review_id'] for c in a['primary']} & {c['review_id'] for c in a['diagnostics']})
        self.assertTrue(all(c['case_id'] in {r['id'] for r in a['primary']} for c in a['thinking_subset']))

    def test_insufficient_games_are_explicit(self):
        data = select(self.snapshot(20), [], 44)
        self.assertTrue(all(g['insufficient_for_target'] for g in data['games']))
        self.assertTrue(all(g['selected_reviews'] == 19 for g in data['games']))

    def test_subsamples_are_nested_and_do_not_fabricate_50_of_50_variation(self):
        games = [{'appid': 1, 'nested_case_ids': ['1-' + str(i) for i in range(50)]}]
        paths = sampling_paths(games, repeats=3)
        for repeat in range(3):
            rows = {p['size']: p['case_ids'] for p in paths if p['family'] == 'subsample' and p['repeat'] == repeat}
            self.assertEqual(rows[10], rows[25][:10]); self.assertNotIn(50, rows)
        self.assertTrue(all(not p['replacement'] for p in paths if p['family'] != 'bootstrap'))

    def test_bootstrap_resamples_whole_case_ids_and_is_matched_across_sizes(self):
        games = [{'appid': 1, 'nested_case_ids': ['1-' + str(i) for i in range(50)]}]
        paths = sampling_paths(games, repeats=3)
        self.assertEqual(paths, sampling_paths(games, repeats=3))
        for repeat in range(3):
            rows = {p['size']: p['case_ids'] for p in paths if p['family'] == 'bootstrap' and p['repeat'] == repeat}
            self.assertEqual(rows[10], rows[50][:10]); self.assertEqual(rows[25], rows[50][:25])
            self.assertLess(len(set(rows[50])), 50)


if __name__ == '__main__': unittest.main()
