"""Status IO throttling and unconditional fresh terminal snapshots."""
import test_paths
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from common import Progress, ProgressFile, meta, stage


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name)
        self.db = sqlite3.connect(':memory:')
        self.db.execute('CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        self.clock = [0.]
        self.timer = patch('common.time.monotonic', side_effect=lambda:self.clock[0])
        self.timer.start()
        self.env = patch.dict('os.environ', {'REVIEW_PIPELINE_PROGRESS_SECONDS':'60'})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.timer.stop()
        self.db.close()
        self.temp.cleanup()

    def read(self, name='embedding'):
        return json.loads((self.run/f'{name}-progress.json').read_text())

    def test_batches_coalesce_and_completion_flushes_latest_counters(self):
        with patch('common.save', wraps=common.save) as save:
            with stage(self.db,self.run,'embedding'):
                progress=Progress(self.run,'embedding')
                bar=SimpleNamespace(n=0,total=3002)
                for i in range(1,3001):
                    self.clock[0]=i/100
                    bar.n=i
                    progress.update(bar,batch_size=2)
                self.assertEqual(save.call_count,1)  # Start only, not every batch.
                self.clock[0]=60.
                bar.n=3001
                progress.update(bar,batch_size=2)
                self.assertEqual(save.call_count,2)
                self.clock[0]=61.
                bar.n=3002
                progress.update(bar,batch_size=1)
                self.assertEqual(save.call_count,2)
            self.assertEqual(save.call_count,3)
        self.assertEqual(self.read()['completed'],3002)
        self.assertEqual(self.read()['batch_size'],1)
        self.assertEqual(self.read()['status'],'complete')
        self.assertEqual(meta(self.db,'embedding_status'),'complete')

    def test_errors_and_interrupts_flush_unwritten_progress(self):
        for error,status in [(RuntimeError('device error'),'failed'),(KeyboardInterrupt(),'interrupted')]:
            with self.subTest(status=status):
                self.clock[0]=0.
                with patch('common.save',wraps=common.save) as save:
                    with self.assertRaises(type(error)),stage(self.db,self.run,'embedding'):
                        progress=Progress(self.run,'embedding')
                        self.clock[0]=1.
                        progress.update(SimpleNamespace(n=14,total=100),document_sha='last-committed-input')
                        self.assertEqual(save.call_count,1)
                        raise error
                    self.assertEqual(save.call_count,2)
                record=self.read()
                self.assertEqual(record['status'],status)
                self.assertEqual(record['completed'],14)
                self.assertEqual(record['document_sha'],'last-committed-input')
                self.assertEqual(record['error'],f'{type(error).__name__}: {error}')
                self.assertEqual(meta(self.db,'embedding_status'),status)

    def test_failure_before_first_counter_still_writes_terminal_status(self):
        with self.assertRaises(ValueError),stage(self.db,self.run,'packing'):
            raise ValueError('preparation failed')
        self.assertEqual(self.read('packing')['status'],'failed')
        self.assertEqual(self.read('packing')['error'],'ValueError: preparation failed')

    def test_nested_stages_do_not_mix_counters(self):
        with stage(self.db,self.run,'outer'):
            outer=Progress(self.run,'outer')
            outer.update(SimpleNamespace(n=1,total=10))
            with stage(self.db,self.run,'inner'):
                Progress(self.run,'inner').update(SimpleNamespace(n=6,total=20))
            outer.update(SimpleNamespace(n=2,total=10))
        self.assertEqual(self.read('outer')['completed'],2)
        self.assertEqual(self.read('inner')['completed'],6)
        self.assertIsNone(common._stage_progress.get())

    def test_custom_interval_terminal_status_and_invalid_values(self):
        with patch.dict('os.environ',{'REVIEW_PIPELINE_PROGRESS_SECONDS':'300'}):
            progress=ProgressFile(self.run/'custom.json')
        with patch('common.save',wraps=common.save) as save:
            progress.update({'status':'running','completed':1})
            self.clock[0]=299.
            progress.update({'status':'running','completed':2})
            self.assertEqual(save.call_count,1)
            progress.update({'status':'interrupted','completed':2})
            self.assertEqual(save.call_count,2)
        self.assertEqual(json.loads((self.run/'custom.json').read_text())['completed'],2)
        for invalid in ['0','-1','nan','inf','invalid']:
            with patch.dict('os.environ',{'REVIEW_PIPELINE_PROGRESS_SECONDS':invalid}):
                with self.assertRaises(ValueError):
                    ProgressFile(self.run/'invalid.json')

    def test_standalone_progress_forces_final_counter(self):
        progress=Progress(self.run,'standalone')
        with patch('common.save',wraps=common.save) as save:
            progress.update(SimpleNamespace(n=1,total=2))
            progress.update(SimpleNamespace(n=2,total=2))
            self.assertEqual(save.call_count,2)
        self.assertEqual(self.read('standalone')['completed'],2)


if __name__=='__main__':
    unittest.main()
