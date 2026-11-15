"""Completion order, bounded queues, and policy equivalence without model weights."""
import test_paths
import copy
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
from continuous_inference import RetryScheduler
from benchmark_continuous import bounded_order
from benchmark_batches import compare
from llm_constraints import candidates


class ContinuousSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.cases=[{'id':str(i),'text':'A sentence. '*12} for i in range(35)]
        self.cases.append({'id':'zero','text':'👍'})
        self.config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2.,'retry_budget':2}
        self.fit={'global':{'rate':.2,'eligible_reviews':100},'training_token_range':[0,100]}

    def result(self,job):
        positions=candidates(job['case']['text'],'punctuation-lines')
        count=len(positions) if job['name']=='greedy' and int(job['case']['id'])%2==0 else 1
        if job['name']!='greedy':count=job['seed']+1
        return {'offsets':[p['offset'] for p in positions[:count]],'seconds':.1,'raw_response':json.dumps({'boundary_ids':list(range(1,count+1))})}

    def drive(self,concurrency,retry_min,reversed_completion):
        s=RetryScheduler(self.cases,self.config,self.fit,concurrency,retry_min)
        active=[];step=0
        while not s.done:
            active.extend(s.take(concurrency-len(active),concurrency,step))
            self.assertLessEqual(len(s.live),2*concurrency)
            self.assertLessEqual(len(active),concurrency)
            self.assertTrue(active)
            # Alternate fast/slow jobs, with retry seeds able to complete out of order.
            index=-1 if reversed_completion else 0
            job=active.pop(index);s.complete(job,self.result(job),step);step+=1
            self.assertLess(step,1000)
        self.assertFalse(s.pending);self.assertFalse(s.greedy);self.assertFalse(s.live)
        for case in self.cases:
            values=s.values[case['id']]
            if case['id']=='zero' or int(case['id'])%2:self.assertEqual(set(values),{'greedy'})
            else:self.assertEqual(set(values),{'greedy','retry-0','retry-1'})
        return [s.finished[c['id']] for c in self.cases]

    def test_completion_order_and_queue_coalescing_preserve_policy(self):
        ref=self.drive(1,1,False)
        for concurrency in [2,4,8]:
            for retry_min in [1,4,8]:
                for reverse in [False,True]:self.assertFalse(compare(ref,self.drive(concurrency,retry_min,reverse))['differences'])

    def test_duplicate_attempt_completion_is_rejected(self):
        s=RetryScheduler(self.cases[:1],self.config,self.fit,2)
        job=s.take(2,2,0)[0];result=self.result(job)
        s.complete(job,result,0)
        with self.assertRaisesRegex(ValueError,'Duplicate attempt'):s.complete(job,result,1)

    def test_pending_retry_age_and_full_queue_make_progress(self):
        s=RetryScheduler(self.cases,self.config,self.fit,2,retry_min=100,retry_age=2)
        jobs=s.take(2,2,0)
        for job in jobs:s.complete(job,self.result(job),0)
        chosen=s.take(2,2,2)
        self.assertTrue(chosen);self.assertTrue(all(j['name'].startswith('retry') for j in chosen))

    def test_changed_no_candidate_text_is_not_silently_accepted(self):
        with self.assertRaisesRegex(ValueError,'checksum'):
            RetryScheduler([{'id':'edited','text':'👍','sha':'old text hash'}],self.config,self.fit,8)

    def test_length_ordering_preserves_window_membership_and_tail(self):
        cases=[{'id':str(i)} for i in range(7)]
        lengths={'0':9,'1':7,'2':8,'3':3,'4':1,'5':2,'6':0}
        ordered=bounded_order(cases,lengths,3)
        self.assertEqual([c['id'] for c in ordered],['1','2','0','4','5','3','6'])
        with self.assertRaises(ValueError):bounded_order(cases,lengths,0)


if __name__=='__main__':unittest.main()
