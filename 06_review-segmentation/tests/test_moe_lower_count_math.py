import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_lower_count_math import lower_count_retry, over_split_reasons


def result(offsets, candidates=19):
    return {'offsets': offsets, 'sections': len(offsets) + 1, 'candidate_count': candidates, 'seconds': .5}


class LowerCountTests(unittest.TestCase):
    def test_second_retry_is_used_after_first_agreement(self):
        values = {'greedy': result(list(range(1, 20))), 'first': result(list(range(1, 20))),
                  'second': result([5, 10])}
        selected = lower_count_retry({}, values, ['first', 'second'])
        self.assertEqual(selected['extra_calls'], 2)
        self.assertEqual(selected['selected_condition'], 'second')
        self.assertEqual(selected['offsets'], [5, 10])
        self.assertEqual(lower_count_retry({}, values, ['first', 'second'], selector='medoid')['selected_condition'], 'greedy')
        self.assertEqual(lower_count_retry({}, values, ['first', 'second'], budget=1)['selected_condition'], 'greedy')

    def test_minimum_can_choose_whole_but_ties_retain_greedy(self):
        values = {'greedy': result(list(range(1, 20))), 'first': result([]), 'second': result([5])}
        self.assertEqual(lower_count_retry({}, values, ['first', 'second'])['offsets'], [])
        values = {'greedy': result([1, 2, 3], candidates=3), 'first': result([4, 5, 6], candidates=3)}
        selected = lower_count_retry({}, values, ['first'], budget=1, absolute_sections=4)
        self.assertFalse(selected['changed'])
        self.assertEqual(selected['selected_condition'], 'greedy')

    def test_density_and_absolute_thresholds_are_separate(self):
        self.assertEqual(over_split_reasons(result(list(range(1, 10)), 10)), ['high_boundary_density'])
        self.assertEqual(over_split_reasons(result(list(range(1, 116)), 231)), ['high_section_count'])
        self.assertEqual(over_split_reasons(result([], 100)), [])
        self.assertEqual(over_split_reasons(result(list(range(1, 20)), 129)), ['high_section_count'])
        values = {'greedy': result([1, 2], 20)}
        self.assertEqual(lower_count_retry({}, values, ['not-loaded', 'not-loaded'])['extra_calls'], 0)


if __name__ == '__main__':
    unittest.main()
