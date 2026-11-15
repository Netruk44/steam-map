from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_embedding_math import balanced_mixture, cosine, game_mean, maxsim, ranking, review_mean, transport, unit, weights


class SplitEmbeddingMathTests(unittest.TestCase):
    def test_single_section_is_identical_to_whole_control(self):
        value = unit(np.array([1., 2., 3.]))
        for kind in ('equal', 'tokens'):
            pooled, coherence = review_mean(value[None, :], [100], kind)
            np.testing.assert_allclose(pooled, value)
            self.assertAlmostEqual(coherence, 1)

    def test_hierarchical_pooling_keeps_one_vote_per_review(self):
        reviews = [np.tile([1., 0.], (100, 1)), np.array([[0., 1.]])]
        tokens = [np.ones(100), np.array([1.])]
        hierarchical, shares = game_mean(reviews, tokens, 'review_equal')
        flat, flat_shares = game_mean(reviews, tokens, 'flat_equal')
        np.testing.assert_allclose(hierarchical, unit([1., 1.]))
        np.testing.assert_allclose(shares, [.5, .5])
        self.assertGreater(flat[0], .99)
        np.testing.assert_allclose(flat_shares, [100/101, 1/101])

    def test_token_weights_only_change_declared_pooling_stage(self):
        reviews = [np.eye(2), np.array([[0., 1.]])]
        tokens = [np.array([9., 1.]), np.array([100.])]
        _, shares = game_mean(reviews, tokens, 'review_tokens')
        np.testing.assert_allclose(shares, [.5, .5])
        _, shares = game_mean(reviews, tokens, 'flat_tokens')
        np.testing.assert_allclose(shares, [10/110, 100/110])

    def test_mixture_preserves_each_sources_mass(self):
        _, mass = balanced_mixture([np.eye(2), np.array([[1., 0.]])], [[9., 1.], [500.]])
        np.testing.assert_allclose(mass, [.45, .05, .5])

    def test_alignment_cannot_reuse_popular_target_mass_like_maxsim(self):
        a = np.eye(2); wa = np.array([.9, .1]); wb = np.array([.1, .9])
        self.assertAlmostEqual(maxsim(a, wa, a, wb), 1)
        score, flow, error = transport(a, wa, a, wb)
        self.assertAlmostEqual(score, .2)
        np.testing.assert_allclose(flow.sum(axis=1), wa)
        np.testing.assert_allclose(flow.sum(axis=0), wb)
        self.assertLess(error, 1e-7)

    def test_splitting_identical_vectors_with_same_total_mass_is_invariant(self):
        a = np.eye(2); wa = np.array([.9, .1]); b = np.array([[1., 0.], [1., 0.], [0., 1.]])
        score, _, _ = transport(a, wa, b, np.array([.04, .06, .9]))
        self.assertAlmostEqual(score, .2)
        np.testing.assert_allclose(cosine(a, a), np.eye(2))

    def test_alignment_and_maxsim_are_symmetric(self):
        a = unit([[1., 1.], [1., 0.]]); b = np.eye(2); wa = np.array([.2, .8]); wb = np.array([.4, .6])
        self.assertAlmostEqual(maxsim(a, wa, b, wb), maxsim(b, wb, a, wa))
        self.assertAlmostEqual(transport(a, wa, b, wb)[0], transport(b, wb, a, wa)[0])

    def test_invalid_norms_and_weights_are_rejected(self):
        for values in ([], [0., 0.], [np.nan, 1.]):
            with self.assertRaises(ValueError):
                unit(values)
        for tokens in ([], [0., 0.], [-1., 2.], [np.inf]):
            with self.assertRaises(ValueError):
                weights(tokens, 'tokens')
        with self.assertRaises(ValueError):
            game_mean([np.eye(2)], [[1., 1.]], 'unknown')

    def test_rank_ties_break_by_appid_and_exclude_self(self):
        rows = ranking(np.ones((3, 3)), [10, 20, 30], 1)
        self.assertEqual([r['appid'] for r in rows], [10, 30])


if __name__ == '__main__':
    unittest.main()
