"""Retry scheduling and batch-independent per-job sampler state contracts."""
import test_paths
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
from benchmark_batches import execute,compare
from batch_inference import sample_choice
from llm_constraints import candidates


class FakeBatch:
    def __init__(self,limit):self.limit,self.calls=limit,[]
    def generate_jobs(self,jobs):
        assert 0<len(jobs)<=self.limit
        self.calls.append(copy.deepcopy(jobs))
        rows=[]
        for job in jobs:
            positions=candidates(job['case']['text'],'punctuation-lines')
            if not positions:rows.append({'offsets':[],'seconds':0.});continue
            count=(len(positions) if job['case']['id'].startswith('retry') else 1) if job['temperature']==0 else job['seed']+1
            chosen=positions[:count]
            rows.append({'offsets':[p['offset'] for p in chosen],'seconds':.1,
                'raw_response':json.dumps({'boundary_ids':[p['id'] for p in chosen]})})
        return rows


class BatchBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cases=[{'id':f'{kind}-{i}','text':'A sentence. '*12,'sha':'test-only'} for i,kind in enumerate(['retry','plain','retry','plain','retry'])]
        self.cases.insert(2,{'id':'no-boundaries','text':'👍','sha':'test-only'})
        self.config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2.,'retry_budget':2}
        self.fit={'global':{'rate':.2,'eligible_reviews':100},'training_token_range':[0,100]}

    def test_inline_and_deferred_keep_same_retry_seeds_and_decisions(self):
        reference=None
        for batch_size in [1,2,4,8]:
            for schedule in ['inline','deferred']:
                active=FakeBatch(batch_size)
                result=execute(self.cases,active,self.config,self.fit,batch_size,schedule)
                rows=result['rows']
                if reference is None:reference=rows
                self.assertFalse(compare(reference,rows)['differences'])
                retry_jobs=[job for block in active.calls for job in block if job['temperature']]
                self.assertEqual(len(retry_jobs),6)
                for c in self.cases:
                    seeds=[j['seed'] for j in retry_jobs if j['case']['id']==c['id']]
                    self.assertEqual(seeds,[0,1] if c['id'].startswith('retry') else [])
                if schedule=='deferred':
                    phases=[bool(block[0]['temperature']) for block in active.calls]
                    self.assertEqual(phases,sorted(phases))

    def test_comparison_distinguishes_retry_changes_from_final_partition_changes(self):
        rows=execute(self.cases,FakeBatch(2),self.config,self.fit,2,'inline')['rows']
        changed=copy.deepcopy(rows)
        changed[0]['attempts']['retry-0']['raw_response']='changed'
        result=compare(rows,changed)
        self.assertEqual(result['greedy_exact_reviews'],len(rows))
        self.assertEqual(result['selected_decisions_exact_reviews'],len(rows))
        self.assertEqual(len(result['differences']),1)

    def test_zero_temperature_does_not_advance_random_key(self):
        class Random:
            @staticmethod
            def split(key):raise AssertionError('Greedy sampling must not advance PRNG')
        class MX:
            random=Random()
            argmax=staticmethod(np.argmax)
        selection,key=sample_choice(MX,np.array([1.,5.,2.]),0.,'original')
        self.assertEqual((selection,key),(1,'original'))

    def test_temperature_sampling_keeps_independent_key_per_job(self):
        class Random:
            @staticmethod
            def split(key):return key+1,key+100
            @staticmethod
            def categorical(values,key):return int(key)%len(values)
        class MX:random=Random()
        _,a=sample_choice(MX,np.array([1.,2.]),.7,31)
        _,b=sample_choice(MX,np.array([1.,2.]),.3,71)
        _,a=sample_choice(MX,np.array([1.,2.]),.7,a)
        self.assertEqual((a,b),(33,72))


if __name__=='__main__':unittest.main()
