import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_no_thinking_control import controls


class NoThinkingControlTests(unittest.TestCase):
    def fixture(self):
        record = {key: 'same' for key in ('panel_sha256', 'selected_case_ids', 'checkpoint', 'python', 'software',
                                        'templates', 'demonstrations', 'tokenizer_runtime_policy')}
        record.update(shots=1, demonstrations={'count': 1}, methods=['ids'], implementation_sha256={'llm_segment_reviews.py': 'same'},
                      cases=[{'id': 'one', 'results': {'ids': {'candidate_positions': [1, 4],
                              'candidate_policy': 'punctuation-lines', 'constraint': 'same'}}}],
                      configuration={'enable_thinking': True, 'max_context': 131072, 'max_id_tokens': 16384,
                              'memory_limit_gib': 48, 'seed': 0, 'prefill_step': 256, 'candidate_policy': 'punctuation-lines',
                              'final_temperature': 0, 'reasoning_temperature': 0})
        control = copy.deepcopy(record)
        del control['shots']
        control['configuration'] = {k: v for k, v in control['configuration'].items() if k not in ('final_temperature', 'reasoning_temperature')}
        control['configuration'].update(enable_thinking=False, temperature=0)
        return record, control

    def test_only_matched_prompts_and_final_decoders_can_be_claimed_as_control(self):
        thinking, control = self.fixture()
        controls(thinking, control)
        for key in ('checkpoint', 'templates', 'demonstrations'):
            changed = copy.deepcopy(control); changed[key] = 'different'
            with self.assertRaisesRegex(ValueError, key):
                controls(thinking, changed)
        changed = copy.deepcopy(control)
        changed['implementation_sha256']['llm_segment_reviews.py'] = 'different'
        with self.assertRaisesRegex(ValueError, 'implementation'):
            controls(thinking, changed)

    def test_changed_candidate_space_or_thinking_flag_rejects_control(self):
        thinking, control = self.fixture()
        changed = copy.deepcopy(control)
        changed['cases'][0]['results']['ids']['candidate_positions'] = [1, 3]
        with self.assertRaisesRegex(ValueError, 'boundary space'):
            controls(thinking, changed)
        changed = copy.deepcopy(control)
        changed['configuration']['enable_thinking'] = True
        with self.assertRaisesRegex(ValueError, 'flag'):
            controls(thinking, changed)


if __name__ == '__main__':
    unittest.main()
