import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mixture_impact
import neighbors


class MixtureImpactTests(unittest.TestCase):
    def test_top_neighbors_matches_full_ranker_including_ties_and_short_cohort(self):
        ids = np.asarray([10, 20, 30, 40], dtype=np.int64)
        vectors = np.asarray([[1, 0], [1, 1], [2, 2], [0, 1.]])
        full = neighbors.exact_neighbors(ids, vectors, ids.tolist())
        actual = mixture_impact.top_neighbors(ids, vectors)
        self.assertEqual(actual.shape, (4, 3))
        self.assertEqual(actual.tolist(), [[row['appid'] for row in full[appid]] for appid in ids])
        with self.assertRaisesRegex(ValueError, 'sorted unique'):
            mixture_impact.top_neighbors(ids[::-1], vectors)

    def test_fallback_query_can_change_neighbors_when_candidates_move(self):
        ids = np.arange(1, 14, dtype=np.int64)
        angles = np.arange(13) * .05
        before = np.column_stack([np.cos(angles), np.sin(angles)])
        after = before.copy()
        after[1] = [-1, 0]
        cuts = {appid: {'cluster_count': 2 if appid == 2 else 1,
                        'fallback_reason': None if appid == 2 else 'sparse_reviews'} for appid in ids}
        groups = {appid: ['anchors'] if appid == 1 else ['main'] for appid in ids}
        rows = mixture_impact.compare_method(ids, before, after, mixture_impact.top_neighbors(ids, before),
                                              mixture_impact.top_neighbors(ids, after), cuts, groups)
        self.assertFalse(rows[0]['vector_changed'])
        self.assertEqual(rows[0]['neighborhoods']['10']['removed'], [2])
        self.assertEqual(rows[0]['neighborhoods']['10']['added'], [12])
        summary = mixture_impact.scope_summaries(rows, ['main', 'anchors', 'empty'])
        self.assertEqual(summary['all']['game_count'], 13)
        self.assertEqual(summary['retained_subdivisions']['game_count'], 1)
        self.assertEqual(summary['mean_fallback']['changed_vector_count'], 0)
        self.assertEqual(summary['group:anchors']['10']['membership_changed'], 1)
        self.assertIsNone(summary['group:empty']['10']['mean_overlap'])
        self.assertIsNone(summary['group:empty']['10']['max_added'])
        cuts[2]['cluster_count'] = 1
        with self.assertRaisesRegex(ValueError, 'fallback vector differs'):
            mixture_impact.compare_method(ids, before, after, mixture_impact.top_neighbors(ids, before),
                                           mixture_impact.top_neighbors(ids, after), cuts, groups)


if __name__ == '__main__':
    unittest.main()
