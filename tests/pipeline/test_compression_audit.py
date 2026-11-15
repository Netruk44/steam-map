"""Report-only compression checks, exact-body reuse and durable interruption."""
import test_paths
import json
import random
import string
import unittest
from unittest.mock import patch
import zlib

import test_pipeline as fixtures
from common import connect,digest
from compression_audit import audit,flag,measure


class CompressionAuditTests(unittest.TestCase):
    setUp=fixtures.PipelineTests.setUp
    tearDown=fixtures.PipelineTests.tearDown

    def seed(self):
        rng=random.Random(51)
        random_text=''.join(rng.choices(string.ascii_letters+string.digits+string.punctuation,k=4096))
        bodies=['69'*4000,'69'*4000,random_text,'你好'*175]+['A short review.']*8
        with connect(self.run) as db:
            for rid,text in zip([r[0] for r in db.execute('SELECT id FROM reviews ORDER BY rowid')],bodies):
                db.execute('UPDATE reviews SET text=?,sha=? WHERE id=?',(text,digest(text),rid))
            db.commit()
        return self.run/'compression-tests'

    def state(self):
        with connect(self.run) as db:
            names=[r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            return {n:[tuple(r) for r in db.execute('SELECT * FROM '+n)] for n in names}

    def test_utf8_minimum_strict_cutoffs_full_scope_and_readonly_pipeline(self):
        out=self.seed();before=self.state()
        result=audit(self.run,out,batch_size=2,high=.7)
        self.assertEqual(result['scanned_reviews'],12)
        self.assertEqual(result['eligible_reviews'],4)
        self.assertEqual(result['new_unique_measurements'],3)
        self.assertEqual(result['reused_measurements'],1)
        self.assertEqual(result['reason_counts'],{'very_compressible':3,'poorly_compressible':1})
        self.assertEqual(self.state(),before)
        self.assertEqual(flag(1000,1),None)
        self.assertEqual(flag(2000,200),None)
        self.assertEqual(flag(2000,1400),None)
        self.assertEqual(flag(2000,1401,high=.7),'poorly_compressible')
        self.assertEqual(flag(2000,1401),None)
        self.assertEqual(measure('你好'*175)[0],1050)
        self.assertTrue((out/'index.html').exists())
        self.assertTrue((out/'upper-examples.html').exists())

    def test_unchanged_rerun_reuses_all_measurements_and_edits_are_rechecked(self):
        out=self.seed();audit(self.run,out)
        with patch('compression_audit.zlib.compress',side_effect=AssertionError('No recompression needed')):
            result=audit(self.run,out)
        self.assertEqual(result['new_unique_measurements'],0)
        with connect(self.run) as db:
            db.execute('UPDATE reviews SET text=?,sha=? WHERE id="1-10"',('new text '*1000,digest('new text '*1000)))
            db.commit()
        result=audit(self.run,out)
        self.assertEqual(result['new_unique_measurements'],1)
        rows=[json.loads(s) for s in (out/'candidates.jsonl').read_text().splitlines()]
        current=next(r for r in rows if r['id']=='1-10')
        self.assertEqual(current['text_sha256'],digest('new text '*1000))

    def test_interrupted_run_retains_cache_and_writes_terminal_progress(self):
        out=self.seed();compress=zlib.compress;calls=[]
        def interrupted(data,level):
            calls.append(1)
            if len(calls)==2:raise KeyboardInterrupt()
            return compress(data,level)
        with patch('compression_audit.zlib.compress',side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):audit(self.run,out,batch_size=1)
        progress=json.loads((out/'progress.json').read_text())
        self.assertEqual(progress['status'],'interrupted')
        self.assertEqual(progress['scanned_reviews'],2)
        self.assertTrue((out/'candidates.partial.jsonl').exists())
        result=audit(self.run,out,batch_size=1)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['new_unique_measurements'],2)

    def test_output_and_runtime_guards(self):
        out=self.seed()
        with self.assertRaisesRegex(ValueError,'dedicated report'):
            audit(self.run,self.run/'assets')
        foreign=self.root/'foreign';foreign.mkdir();(foreign/'keep.txt').write_text('keep')
        with self.assertRaisesRegex(ValueError,'empty'):
            audit(self.run,foreign)
        self.assertEqual((foreign/'keep.txt').read_text(),'keep')
        audit(self.run,out)
        with patch('compression_audit.ALGORITHM',{'different':True}):
            with self.assertRaisesRegex(ValueError,'algorithm/runtime'):
                audit(self.run,out)
        self.assertEqual(json.loads((out/'progress.json').read_text())['status'],'failed')

    def test_render_failure_is_reported_and_measurements_are_reusable(self):
        out=self.seed()
        with patch('compression_report.render',side_effect=RuntimeError('injected render failure')):
            with self.assertRaisesRegex(RuntimeError,'injected render failure'):
                audit(self.run,out)
        self.assertEqual(json.loads((out/'progress.json').read_text())['status'],'failed')
        with patch('compression_audit.zlib.compress',side_effect=AssertionError('Reuse committed cache')):
            result=audit(self.run,out)
        self.assertEqual(result['new_unique_measurements'],0)


if __name__=='__main__':unittest.main()
