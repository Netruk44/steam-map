import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_target_math import fit_targets, prediction, target_retry


def result(cuts):
    return {'offsets': list(range(1, cuts + 1)), 'seconds': .5}


class TargetFallbackTests(unittest.TestCase):
    def test_fit_is_equal_review_mean_excluding_undefined_fractions(self):
        fit = fit_targets([{'id': 'a', 'tokens': 10, 'cuts': 1, 'candidates': 2},
                           {'id': 'b', 'tokens': 50, 'cuts': 0, 'candidates': 10},
                           {'id': 'c', 'tokens': 1000, 'cuts': 0, 'candidates': 0}])
        self.assertEqual(fit['global']['reviews'], 3)
        self.assertEqual(fit['global']['eligible_reviews'], 2)
        self.assertEqual(fit['global']['rate'], .25)
        self.assertEqual(fit['global']['pooled_rate_diagnostic'], 1 / 12)
        self.assertEqual(prediction(fit, 10, 20, 'length')['expected_cuts'], 10)
        self.assertEqual(prediction(fit, 2000, 20, 'length')['expected_cuts'], 5)
        self.assertTrue(prediction(fit, 2000, 20, 'length')['outside_training_length_range'])

    def test_retries_continue_after_agreement_and_select_observed_closest(self):
        values = {'greedy': result(9), 'a': result(9), 'b': result(3)}
        r = target_retry(values, {'expected_cuts': 3}, ['a', 'b'])
        self.assertEqual(r['extra_calls'], 2)
        self.assertEqual(r['selected_condition'], 'b')
        self.assertEqual(r['offsets'], values['b']['offsets'])
        self.assertFalse(r['still_flagged'])
        self.assertEqual(target_retry(values, {'expected_cuts': 3}, ['a'], budget=1)['selected_condition'], 'greedy')

    def test_band_and_stable_ties_avoid_unnecessary_changes(self):
        r = target_retry({'greedy': result(0)}, {'expected_cuts': 1.9}, ['missing', 'missing'])
        self.assertFalse(r['triggered'])
        self.assertEqual(r['extra_calls'], 0)
        values = {'greedy': result(9), 'a': result(1), 'b': result(5)}
        r = target_retry(values, {'expected_cuts': 5}, ['a', 'b'], budget=1, relative_tolerance=.5)
        self.assertEqual(r['selected_condition'], 'greedy')

    def test_outside_band_gate_preserves_baseline_and_reports_best_alternative(self):
        values = {'greedy': result(7), 'a': result(0), 'b': result(7)}
        target = {'expected_cuts': 3}
        raw = target_retry(values, target, ['a', 'b'])
        gated = target_retry(values, target, ['a', 'b'], require_within_band=True)
        self.assertEqual(raw['selected_condition'], 'a')
        self.assertTrue(raw['still_flagged'])
        self.assertEqual(gated['closest_condition'], 'a')
        self.assertEqual(gated['selected_condition'], 'greedy')
        self.assertTrue(gated['rejected_outside_band'])

    def test_short_review_whole_output_can_be_the_appropriate_target(self):
        values = {'greedy': result(3), 'a': result(0), 'b': result(1)}
        r = target_retry(values, {'expected_cuts': .3}, ['a', 'b'], require_within_band=True)
        self.assertEqual(r['selected_condition'], 'a')
        self.assertFalse(r['still_flagged'])


if __name__ == '__main__':
    unittest.main()
