"""Repeated controls combine by measured work/time without mutating inputs."""
import test_paths
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from render_worker_grid import merge_summaries, control_normalized


class WorkerGridSummaryTests(unittest.TestCase):
    def test_same_pass_control_removes_uniform_stage_timing_drift(self):
        manifests=[]
        for factor in [1,2]:
            manifests.append({'panel_sha256':'same','trials':[
                {'mode':'2x8','repeat':0,'groups':{'uniform':{'reviews_per_second':10*factor}}},
                {'mode':'6x4','repeat':0,'groups':{'uniform':{'reviews_per_second':12*factor}}}]})
        result=control_normalized(manifests)
        self.assertAlmostEqual(result['6x4']['speedup_over_2x8'],1.2)
        self.assertEqual(result['6x4']['pass_ratios'],[1.2,1.2])
        self.assertEqual(result['2x8']['speedup_over_2x8'],1)

    def test_weighted_repeat_rates_and_memory_peaks(self):
        def summary(seconds, peak):
            return {'3x4': {'workers':3,'batch_size':4,'after_worker_cleanup_bytes':[100],
                            'groups':{'uniform':{'reviews':10,'seconds':seconds,'reviews_per_second':10/seconds,
                                                 'model_jobs':8,'generated_tokens':24,'unresolved':1,
                                                 'same_final_decisions':9,'self_differences':0,
                                                 'peak_active_mlx_bytes':peak,'pass_rates':[10/seconds]}}}}
        first, second = summary(1,200), summary(2,180)
        original=copy.deepcopy(first)
        result=merge_summaries([first,second])['3x4']['groups']['uniform']
        self.assertAlmostEqual(result['reviews_per_second'],20/3)
        self.assertEqual(result['pass_rates'],[10,5])
        self.assertEqual(result['peak_active_mlx_bytes'],200)
        self.assertEqual(result['model_jobs'],16)
        self.assertEqual(first,original)


if __name__=='__main__':unittest.main()
