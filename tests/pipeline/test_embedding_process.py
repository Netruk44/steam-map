"""CPU-only spawned worker lifecycle, bounded retries and vector durability."""
import test_paths
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import SCHEMA, digest, stage
from embed import embed_pages
from embedding_process import IsolatedPageEncoder, is_mps_oom
from embedding_fake_worker import worker


class EmbeddingProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.run=Path(self.temp.name)
        self.mode('normal')

    def tearDown(self):
        self.temp.cleanup()

    def mode(self,value):
        (self.run/'worker-mode.json').write_text(json.dumps(value))

    def encoder(self,**options):
        return IsolatedPageEncoder(self.run,'mps',8,recycle_gib=options.pop('recycle_gib',4),
            max_batches=options.pop('max_batches',1),timeout_seconds=10,
            event_path=self.run/'events.jsonl',worker_target=worker,**options)

    def test_batch_limit_recycles_without_changing_vectors(self):
        with self.encoder() as encoder:
            first=encoder(['a','b'],[5,7]);pid=encoder.process.pid
            second=encoder(['a','b'],[5,7])
            self.assertNotEqual(encoder.process.pid,pid)
            self.assertEqual(encoder.generation,2)
            np.testing.assert_array_equal(first,second)
        self.assertIsNone(encoder.process)
        self.assertIn('batch_limit',(self.run/'events.jsonl').read_text())

    def test_driver_memory_recycles_before_next_batch(self):
        self.mode('memory-growth')
        with self.encoder(recycle_gib=2,max_batches=100) as encoder:
            encoder(['a'],[5])
            self.assertEqual(encoder.generation,1)
            self.assertEqual(encoder.pending_recycle,'driver_memory')
            encoder(['b'],[5])
            self.assertEqual(encoder.generation,2)

    def test_one_oom_retry_in_fresh_process_and_then_bounded_failure(self):
        self.mode('oom-once')
        with self.encoder(max_batches=0) as encoder:
            self.assertEqual(encoder(['a'],[5]).shape,(1,8))
            self.assertEqual(encoder.generation,2)
        (self.run/'starts.txt').unlink()
        self.mode('oom-always')
        with self.encoder(max_batches=0) as encoder:
            with self.assertRaisesRegex(RuntimeError,'oom-always'):
                encoder(['a'],[5])
            self.assertEqual(encoder.generation,2)
            self.assertIsNone(encoder.process)

    def test_non_oom_error_and_worker_crash_are_not_retried(self):
        for mode in ['validation-error','crash']:
            self.mode(mode)
            with self.encoder() as encoder:
                with self.assertRaises(RuntimeError):
                    encoder(['a'],[5])
                self.assertEqual(encoder.generation,1)
                self.assertIsNone(encoder.process)

    def test_runtime_change_and_timeout_stop_worker(self):
        self.mode('changed-runtime')
        with self.encoder() as encoder:
            encoder(['a'],[5])
            with self.assertRaisesRegex(ValueError,'runtime changed'):
                encoder(['b'],[5])
            self.assertIsNone(encoder.process)
        self.mode('timeout')
        with self.encoder() as encoder:
            encoder.timeout=.02
            with self.assertRaisesRegex(RuntimeError,'timed out'):
                encoder(['a'],[5])
            self.assertIsNone(encoder.process)

    def test_coordinator_commits_across_worker_generations_and_cached_resume(self):
        (self.run/'assets/config').mkdir(parents=True)
        (self.run/'assets/config/embedding.json').write_text(json.dumps({'template_text':'{content}','model':{'max_length':8192}}))
        db=sqlite3.connect(self.run/'pipeline.sqlite3')
        db.row_factory=sqlite3.Row
        db.executescript(SCHEMA)
        db.execute('INSERT INTO games VALUES (1,"fixture",0,0,"{}")')
        for i in range(7):
            body=f'Input {i}'
            db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                       (f'1:{i}',1,i,body,5,5,0,'[]',digest(body)))
        db.commit()
        try:
            with self.encoder() as encoder,stage(db,self.run,'embedding'):
                embed_pages(db,self.run,encode_batch=encoder,batch_size=2)
                self.assertEqual(encoder.generation,4)
            before=[tuple(r) for r in db.execute('SELECT * FROM vectors ORDER BY document_sha')]
            self.assertEqual(len(before),7)
            embed_pages(db,self.run,None)
            self.assertEqual(before,[tuple(r) for r in db.execute('SELECT * FROM vectors ORDER BY document_sha')])
        finally:
            db.close()

    def test_oom_classifier_and_settings_validation(self):
        self.assertTrue(is_mps_oom(RuntimeError('MPS backend out of memory (details)')))
        self.assertFalse(is_mps_oom(ValueError('MPS backend out of memory')))
        self.assertFalse(is_mps_oom(RuntimeError('METAL GPU error')))
        for options in [{'recycle_gib':0},{'recycle_gib':8},{'max_batches':-1}]:
            with self.assertRaises(ValueError):
                self.encoder(**options)

    def test_fatal_worker_error_preserves_prior_batch_and_resume_skips_it(self):
        (self.run/'assets/config').mkdir(parents=True)
        (self.run/'assets/config/embedding.json').write_text(json.dumps({'template_text':'{content}','model':{'max_length':8192}}))
        db=sqlite3.connect(self.run/'pipeline.sqlite3')
        db.row_factory=sqlite3.Row
        db.executescript(SCHEMA)
        db.execute('INSERT INTO games VALUES (1,"fixture",0,0,"{}")')
        for i in range(5):
            body=f'Input {i}'
            db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                       (f'1:{i}',1,i,body,5,5,0,'[]',digest(body)))
        db.commit()
        self.mode('error-after-first')
        try:
            with self.encoder(max_batches=0) as encoder:
                with self.assertRaisesRegex(RuntimeError,'failure after committed batch'),stage(db,self.run,'embedding'):
                    embed_pages(db,self.run,encode_batch=encoder,batch_size=2)
            before=[tuple(r) for r in db.execute('SELECT * FROM vectors ORDER BY document_sha')]
            self.assertEqual(len(before),2)
            record=json.loads((self.run/'embedding-progress.json').read_text())
            self.assertEqual(record['status'],'failed')
            self.assertEqual(record['completed'],2)
            self.mode('normal')
            with self.encoder() as encoder,stage(db,self.run,'embedding'):
                embed_pages(db,self.run,encode_batch=encoder,batch_size=2)
                self.assertEqual(encoder.generation,2)  # Three missing inputs only.
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],5)
            for row in before:
                self.assertEqual(tuple(db.execute('SELECT * FROM vectors WHERE document_sha=?',(row[0],)).fetchone()),row)
        finally:
            db.close()


if __name__=='__main__':
    unittest.main()
