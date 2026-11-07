import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_temperature_math import case_seed, select_partition, trigger_reasons
from analyze_moe_temperatures import retry
from run_moe_temperatures import temperature_conditions


class TemperaturePolicyTests(unittest.TestCase):
    def test_higher_temperature_conditions_and_invalid_values(self):
        conditions = temperature_conditions([.5, .7, 1.])
        self.assertEqual(len(conditions), 10)
        self.assertEqual(conditions[0], {'key': 'greedy-control', 'temperature': 0., 'seed': 0})
        self.assertEqual([c['key'] for c in conditions[1:]],
                         [f't{t}-s{s}' for t in [50, 70, 100] for s in [0, 1, 2]])
        self.assertEqual(conditions[-1]['temperature'], 1.)
        for values in [[], [0.], [-.1], [float('nan')], [float('inf')], [.125], [.7, .7]]:
            with self.assertRaises(ValueError):
                temperature_conditions(values)

    def test_short_whole_review_is_not_guarded_failure(self):
        self.assertEqual(trigger_reasons('Great game.', [], 0, [11]), [])
        self.assertEqual(trigger_reasons('x' * 239, [], 8, [239]), [])
        self.assertEqual(trigger_reasons('x' * 240, [], 8, [240]), ['whole_with_many_candidates'])

    def test_near_all_and_many_short_thresholds(self):
        self.assertEqual(trigger_reasons('x' * 100, list(range(1, 10)), 10, [10] * 10), ['near_all_candidates', 'many_short_sections'])
        self.assertNotIn('near_all_candidates', trigger_reasons('x' * 100, list(range(1, 9)), 9, [10] * 9))

    def test_observed_partition_selection_and_duplicate_votes(self):
        partitions = [[], [10], [10]]
        for method in ['medoid', 'median_count', 'exact_majority']:
            self.assertEqual(select_partition(partitions, method), 1)
        self.assertEqual(select_partition([[], [10], [20, 30]], 'medoid'), 0)
        self.assertEqual(select_partition([[], [10], [20, 30]], 'median_count'), 1)
        with self.assertRaises(ValueError):
            select_partition([[20, 10]], 'medoid')

    def test_agreement_stops_before_second_retry(self):
        values = {'greedy': {'offsets': [], 'reasons': ['whole_with_many_candidates'], 'seconds': 1},
                  'first': {'offsets': [], 'reasons': ['whole_with_many_candidates'], 'seconds': .4}}
        outcome = retry({}, values, ['first', 'not-generated'], 'medoid')
        self.assertEqual(outcome['extra_calls'], 1)
        self.assertEqual(outcome['selected_condition'], 'greedy')
        self.assertFalse(outcome['changed'])
        self.assertTrue(outcome['still_flagged'])

    def test_disagreement_runs_second_and_does_not_invent_boundaries(self):
        values = {'greedy': {'offsets': [], 'reasons': ['whole_with_many_candidates'], 'seconds': 1},
                  'first': {'offsets': [10], 'reasons': [], 'seconds': .4},
                  'second': {'offsets': [10], 'reasons': [], 'seconds': .5}}
        outcome = retry({}, values, ['first', 'second'], 'medoid')
        self.assertEqual(outcome['extra_calls'], 2)
        self.assertEqual(outcome['offsets'], [10])
        self.assertEqual(outcome['extra_seconds'], .9)
        self.assertTrue(outcome['changed'])

    def test_case_seed_independent_of_iteration_order(self):
        forward = {cid: case_seed(1, cid) for cid in ['one', 'two']}
        reverse = {cid: case_seed(1, cid) for cid in ['two', 'one']}
        self.assertEqual(forward, reverse)
        self.assertNotEqual(case_seed(0, 'one'), case_seed(1, 'one'))


if __name__ == '__main__':
    unittest.main()
