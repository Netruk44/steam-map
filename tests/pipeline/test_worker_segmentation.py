"""Durable batching/resume/error contracts using real SQLite and fake GPU calls."""
import test_paths
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import sys
import threading
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_pipeline as fixtures
from common import connect, dumps, meta, put, stage
from segment import parser, process, run as run_segment
from worker_segmentation import process_workers


class WorkerSegmentationTests(unittest.TestCase):
    setUp = fixtures.PipelineTests.setUp
    tearDown = fixtures.PipelineTests.tearDown

    def options(self, **extra):
        return argparse.Namespace(**{**vars(self.args), 'workers': 3, 'batch_size': 4, **extra})

    def factory(self, calls, hook=None):
        owner = self
        @contextmanager
        def create(index):
            class Adapter:
                def generate_jobs(self, jobs):
                    calls.append((index, threading.get_ident(), [dict(j) for j in jobs]))
                    if hook is not None:
                        hook(jobs)
                    from llm_constraints import candidates
                    rows = []
                    for job in jobs:
                        positions = candidates(job['case']['text'], 'punctuation-lines')
                        chosen = positions if job['temperature'] == 0 else positions[1:3]
                        rows.append({'offsets': [p['offset'] for p in chosen], 'seconds': .1, 'status': 'complete',
                            'raw_response': json.dumps({'boundary_ids': [p['id'] for p in chosen]}),
                            'temperature': job['temperature'], 'seed': job['seed'],
                            'execution': {'worker': index, 'test_only': True}})
                    return rows
            yield Adapter()
        return create

    def start(self, db, args, factory, stop=None):
        with stage(db, self.run, 'segmentation'):
            return process_workers(db, self.run, None, args, factory=factory, stop_event=stop)

    def test_same_selections_as_serial_and_single_sqlite_owner(self):
        calls = []
        main = threading.get_ident()
        with connect(self.run) as db:
            with stage(db, self.run, 'segmentation'):
                process(db, self.run, lambda c,t,s,tr=False: self.fake_result(c,t,s), self.args)
            expected = [tuple(r) for r in db.execute('SELECT review_id,offsets,outcome,selected FROM segments ORDER BY review_id')]
            db.execute('DELETE FROM attempts');db.execute('DELETE FROM segments');db.commit()
            self.start(db, self.options(), self.factory(calls))
            self.assertEqual(expected, [tuple(r) for r in db.execute('SELECT review_id,offsets,outcome,selected FROM segments ORDER BY review_id')])
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0], 36)
            self.assertTrue(all(tid != main and len(jobs) <= 4 for _,tid,jobs in calls))
            owners = {}
            for worker,_,jobs in calls:
                for job in jobs:
                    owners.setdefault(job['case']['id'],set()).add(worker)
            self.assertTrue(all(len(value)==1 for value in owners.values()))
            count = len(calls)
            self.start(db, self.options(workers=2, batch_size=2), self.factory(calls))
            self.assertEqual(len(calls), count)

    def fake_result(self, case, temp, seed):
        from llm_constraints import candidates
        positions = candidates(case['text'], 'punctuation-lines')
        chosen = positions if temp == 0 else positions[1:3]
        return {'offsets': [p['offset'] for p in chosen], 'seconds': .1, 'status': 'complete',
                'raw_response': json.dumps({'boundary_ids': [p['id'] for p in chosen]})}

    def test_interrupt_commits_greedy_and_reuses_it_after_worker_count_changes(self):
        calls = []
        stopping = threading.Event()
        def stop_after_gpu(jobs):
            stopping.set()
        with connect(self.run) as db:
            with self.assertRaises(KeyboardInterrupt):
                self.start(db, self.options(workers=1), self.factory(calls, stop_after_gpu), stopping)
            self.assertEqual(meta(db, 'segmentation_status'), 'interrupted')
            before = [tuple(r) for r in db.execute('SELECT * FROM attempts ORDER BY review_id,pass,name')]
            self.assertEqual(len(before), 4)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0], 0)
            calls.clear()
            self.start(db, self.options(workers=2, batch_size=2), self.factory(calls))
            saved_ids = {r[0] for r in before}
            self.assertFalse(any(j['name']=='greedy' and j['case']['id'] in saved_ids for _,_,jobs in calls for j in jobs))
            self.assertEqual(before, [tuple(r) for r in db.execute('SELECT * FROM attempts WHERE name="greedy" AND review_id IN (?,?,?,?) ORDER BY review_id,pass,name', tuple(sorted(saved_ids)))])
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0], 12)

    def test_interrupt_between_retry_calls_preserves_completed_retry(self):
        stopping = threading.Event()
        def stop_after_first_retry(jobs):
            if jobs[0]['name'] == 'retry-0':
                stopping.set()
        with connect(self.run) as db:
            with self.assertRaises(KeyboardInterrupt):
                self.start(db, self.options(workers=1,batch_size=1), self.factory([], stop_after_first_retry), stopping)
            old = [tuple(r) for r in db.execute('SELECT * FROM attempts ORDER BY name')]
            self.assertEqual({r[2] for r in old}, {'greedy','retry-0'})
            calls = []
            self.start(db, self.options(workers=2,batch_size=4), self.factory(calls))
            self.assertFalse(any(j['case']['id']==old[0][0] and j['name'] in {'greedy','retry-0'} for _,_,jobs in calls for j in jobs))
            for r in old:
                self.assertEqual(tuple(db.execute('SELECT * FROM attempts WHERE review_id=? AND pass=? AND name=?', r[:3]).fetchone()),r)

    def test_real_sigint_drains_active_batch_and_restores_handler(self):
        import os
        original = signal.getsignal(signal.SIGINT)
        def interrupt(jobs):
            os.kill(os.getpid(), signal.SIGINT)
        with connect(self.run) as db:
            with self.assertRaises(KeyboardInterrupt):
                self.start(db, self.options(workers=1), self.factory([], interrupt))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],4)
            self.assertEqual(signal.getsignal(signal.SIGINT),original)

    def test_bad_review_isolated_and_runtime_failure_retains_greedy(self):
        calls = []
        with connect(self.run) as db:
            bad = db.execute('SELECT id FROM reviews ORDER BY id LIMIT 1').fetchone()[0]
            def reject(jobs):
                if any(j['case']['id']==bad for j in jobs):
                    raise ValueError('bad input')
            self.start(db, self.options(), self.factory(calls,reject))
            self.assertEqual(dict(db.execute('SELECT outcome,COUNT(*) FROM segments GROUP BY outcome')),{'accepted':11,'failed':1})
            calls.clear()
            self.start(db,self.options(retry_errors=True),self.factory(calls))
            self.assertEqual(dict(db.execute('SELECT outcome,COUNT(*) FROM segments GROUP BY outcome')),{'accepted':12})
            db.execute('DELETE FROM attempts');db.execute('DELETE FROM segments');db.commit()
            def oom(jobs):
                if jobs[0]['temperature']:
                    raise RuntimeError('synthetic allocator failure')
            with self.assertRaisesRegex(RuntimeError,'allocator'):
                self.start(db,self.options(workers=1),self.factory([],oom))
            self.assertEqual(meta(db,'segmentation_status'),'failed')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],4)
            self.assertEqual(dict(db.execute('SELECT outcome,COUNT(*) FROM segments GROUP BY outcome')),{'unresolved':2})

    def test_execution_counts_do_not_change_semantic_recipe(self):
        config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2,
                'sampler_sha256':'original-sampler-identity'}
        args=self.options(run=self.run,db=None,memory_gib=72,execution='prefix-retry')
        owner=self
        def worker_process(db,run,generator,args):
            return process_workers(db,run,None,args,factory=owner.factory([]))
        with patch('inference.configuration',return_value=({},config)),patch('inference.load_backend'),patch('inference.Generator'),patch('worker_segmentation.process_workers',side_effect=worker_process):
            run_segment(args)
            run_segment(args)
        with connect(self.run) as db:
            self.assertEqual(meta(db,'segmentation_config'),config)
            execution=meta(db,'segmentation_execution_history')[-1]['execution']
            self.assertEqual((execution['workers'],execution['batch_size']),(3,4))
            self.assertEqual(execution['mode'],'shared-weight-batch')
        parsed=parser().parse_args(['--run',str(self.run),'--workers','5','--batch-size','4'])
        self.assertEqual((parsed.workers,parsed.batch_size),(5,4))

    def test_multiple_input_windows_keep_exact_membership_and_no_candidate_reviews(self):
        from types import SimpleNamespace
        from common import digest
        calls=[]
        generator=SimpleNamespace(templates={'ids':'__MARKED_SOURCE__','system':'system'},demo={},
            engine=SimpleNamespace(prompt=lambda system,user,demo,method: ('prompt',list(user))))
        with connect(self.run) as db:
            for i in range(150):
                key=f'1-extra-{i:04d}'
                text=('One. Two. Three. '* (151-i)) if i % 3 else '👍'
                db.execute('INSERT INTO reviews(id,appid,recommendationid,text,sha) VALUES (?,?,?,?,?)',
                           (key,1,10000+i,text,digest(text)))
            db.commit()
            with stage(db,self.run,'segmentation'):
                process_workers(db,self.run,generator,self.options(workers=5),factory=self.factory(calls))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],162)
            ids=[j['case']['id'] for _,_,jobs in calls for j in jobs if j['name']=='greedy']
            self.assertEqual(len(ids),112)
            self.assertEqual(len(set(ids)),112)
            self.assertTrue(all(len(jobs)<=4 for _,_,jobs in calls))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts WHERE data LIKE "%No candidate%"').fetchone()[0],50)

    def test_failed_worker_initialization_stops_without_attempts(self):
        @contextmanager
        def broken(index):
            if index==1:
                raise ValueError('initialization failed')
            yield object()
        with connect(self.run) as db:
            with self.assertRaisesRegex(ValueError,'initialization failed'):
                self.start(db,self.options(),broken)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],0)
            self.assertEqual(meta(db,'segmentation_status'),'failed')

    def test_metal_recovery_keeps_discarded_greedy_jobs_pending(self):
        def recovered(jobs):
            raise RuntimeError('[METAL] Command buffer execution failed: Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim).')
        with connect(self.run) as db:
            with self.assertRaisesRegex(RuntimeError,'InnocentVictim'):
                self.start(db,self.options(workers=1),self.factory([],recovered))
            self.assertEqual(meta(db,'segmentation_status'),'failed')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],0)
            evidence=json.loads((self.run/'segmentation-device-errors.jsonl').read_text())
            self.assertEqual(len(evidence['attempts']),4)
            self.assertTrue(all(a['attempt']=='greedy' for a in evidence['attempts']))
            self.start(db,self.options(),self.factory([]))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],12)

    def test_metal_hang_keeps_saved_greedy_pending_and_reuses_on_resume(self):
        def hung(jobs):
            if jobs[0]['temperature']:
                raise RuntimeError('[METAL] Command buffer execution failed: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang).')
        with connect(self.run) as db:
            with self.assertRaisesRegex(RuntimeError,'GPU Hang'):
                self.start(db,self.options(workers=1),self.factory([],hung))
            prior=[tuple(r) for r in db.execute('SELECT * FROM attempts ORDER BY review_id,pass,name')]
            self.assertEqual(len(prior),4)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],0)
            calls=[]
            self.start(db,self.options(workers=2,batch_size=2),self.factory(calls))
            ids={r[0] for r in prior}
            self.assertFalse(any(j['name']=='greedy' and j['case']['id'] in ids for _,_,jobs in calls for j in jobs))
            for row in prior:
                self.assertEqual(tuple(db.execute('SELECT * FROM attempts WHERE review_id=? AND pass=? AND name=?',row[:3]).fetchone()),row)


if __name__=='__main__':unittest.main()
