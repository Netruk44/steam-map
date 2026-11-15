"""Saved-attempt batch-fill accounting, independent of GPU execution."""
import test_paths
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_batch_slots import audit,batch_fill


class BatchSlotTests(unittest.TestCase):
    def test_ragged_outputs_and_non_model_sources(self):
        value=batch_fill([2,4,0],4)
        self.assertEqual(value,{'batches':1,'model_jobs':2,'decode_token_steps':6,'configured_slot_steps':16,'initial_slot_steps':8})
        self.assertEqual(batch_fill([],4)['batches'],0)

    def test_deferred_retry_fill_keeps_total_work_but_combines_batches(self):
        rows=[]
        for i in range(8):
            attempts={'greedy':{'generated_tokens':2}}
            if i in [0,4]:attempts.update({'retry-0':{'generated_tokens':3},'retry-1':{'generated_tokens':3}})
            rows.append({'attempts':attempts})
        inline=audit(rows,4,'inline');deferred=audit(rows,4,'deferred')
        self.assertEqual(inline['retry']['decode_token_steps'],12)
        self.assertEqual(deferred['retry']['decode_token_steps'],12)
        self.assertEqual(inline['retry']['decoder_slot_fill'],.5)
        self.assertEqual(deferred['retry']['decoder_slot_fill'],1.)
        self.assertEqual(inline['greedy'],deferred['greedy'])

    def test_no_candidate_only_panel_has_no_decoder_work(self):
        result=audit([{'attempts':{'greedy':{'seconds':0}}}],8)
        self.assertIsNone(result['greedy']['decoder_slot_fill'])
        self.assertEqual(result['retry']['model_jobs'],0)


if __name__=='__main__':unittest.main()
