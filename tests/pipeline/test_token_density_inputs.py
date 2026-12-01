"""Approved effective-text token density, exact-version checks and reversible exclusions."""
import test_paths
import argparse
import importlib.util
import json
import random
import runpy
import sys
import types
import unittest
from unittest.mock import patch
import test_incremental as fixtures
from common import connect,digest,meta,put
from token_density_inputs import reconcile
from token_density_rule import record,measure
from quarantine import apply_panel
from packing_workers import read_sources
from source_sync import synchronize


class Model(fixtures.Tokenizer):
    def tokenize_content(self,text):
        return [0]*(len(text) if text.startswith('BAD') else len(text)//4)
    def get_provenance(self):
        return {'model_name':'fixture','resolved_revision':'fixed','tokenizer_sha256':'fixed'}


def configuration(db,run):
    model=Model()
    return model,record(model.get_provenance(),(meta(db,'input_policy') or {}).get('sha'))


class DensityTests(unittest.TestCase):
    setUp=fixtures.IncrementalTests.setUp
    tearDown=fixtures.IncrementalTests.tearDown
    generate=fixtures.IncrementalTests.generate
    segment=fixtures.IncrementalTests.segment
    encode=fixtures.IncrementalTests.encode
    complete=fixtures.IncrementalTests.complete
    edit_source=fixtures.IncrementalTests.edit_source

    def run_check(self,activate=False):
        with patch('token_density_inputs.configuration',side_effect=configuration):
            return reconcile(self.run,activate)

    def prepare(self):
        self.bad='BAD '+('x'*1100);self.good='ordinary review '*100
        self.edit_source(lambda db:db.executemany('UPDATE appreviews SET review=? WHERE recommendationid=?',
            [(self.bad,10),(self.good,20)]))
        synchronize(self.source,self.run);self.complete()

    def test_strict_threshold_and_utf8_minimum(self):
        self.assertFalse(measure('x'*1023,None)['eligible'])
        self.assertFalse(measure('x'*1024,512)['quarantine'])
        self.assertTrue(measure('x'*1024,513)['quarantine'])
        self.assertFalse(measure('中文'*200,300)['quarantine'])
        self.assertTrue(measure('中文'*200,601)['quarantine'])

    def test_activation_invalidates_only_excluded_games_and_preserves_raw_vectors(self):
        self.prepare()
        with connect(self.run) as db:
            vectors=[tuple(r) for r in db.execute('SELECT * FROM vectors')]
            kept=[tuple(r) for r in db.execute('SELECT * FROM pages WHERE appid=2')]
        result=self.run_check(True)
        self.assertEqual(result['checked_reviews'],2);self.assertEqual(result['quarantined_reviews'],1)
        self.assertEqual(result['invalidated_games'],1)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-10"').fetchone()[0],self.bad)
            self.assertIsNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-10"').fetchone())
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM vectors')],vectors)
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM pages WHERE appid=2')],kept)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=1').fetchone()[0],0)
        with patch.object(Model,'tokenize_content',side_effect=AssertionError('Cached')):
            self.assertEqual(self.run_check()['checked_reviews'],0)

    def test_effective_sanitized_text_and_subminimum_are_measured(self):
        self.prepare()
        with connect(self.run) as db:
            put(db,'input_policy',{'sha':'sanitizer'})
            for rid,text in [('1-10',self.good),('2-20','short')]:
                sha=db.execute('SELECT sha FROM reviews WHERE id=?',(rid,)).fetchone()[0]
                db.execute('INSERT INTO review_input_transforms VALUES (?,?,?,?,?,?)',
                    (rid,sha,'sanitizer',text,digest(text),'{}'))
            db.commit()
        result=self.run_check(True)
        self.assertEqual(result['quarantined_reviews'],0)
        with connect(self.run) as db:
            row=db.execute('SELECT * FROM review_token_density_checks WHERE review_id="2-20"').fetchone()
            self.assertEqual(row['utf8_bytes'],5);self.assertIsNone(row['content_tokens'])
            self.assertEqual(db.execute('SELECT input_sha FROM review_token_density_checks WHERE review_id="1-10"').fetchone()[0],digest(self.good))
        self.assertEqual(self.run_check()['checked_reviews'],0)

    def test_retained_check_does_not_invalidate_already_packed_content(self):
        self.prepare();self.run_check(True)
        with connect(self.run) as db:
            pages=[tuple(r) for r in db.execute('SELECT * FROM pages WHERE appid=2')]
            profile=tuple(db.execute('SELECT * FROM profiles WHERE appid=2').fetchone())
            put(db,'packing_input',{'token_density_policy_sha256':meta(db,'token_density_policy')['sha']})
            db.execute('DELETE FROM review_token_density_checks WHERE review_id="2-20"');db.commit()
        result=self.run_check()
        self.assertEqual(result['checked_reviews'],1)
        self.assertEqual(result['quarantined_reviews'],0)
        self.assertEqual(result['invalidated_games'],0)
        with connect(self.run) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM pages WHERE appid=2')],pages)
            self.assertEqual(tuple(db.execute('SELECT * FROM profiles WHERE appid=2').fetchone()),profile)

    def test_pack_includes_unchecked_arrivals_and_explicit_checks_quarantine(self):
        self.prepare();self.run_check(True)
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,3,?)',(self.bad+' new',)))
        synchronize(self.source,self.run)
        with connect(self.run) as db:
            self.segment(db)
            self.assertIn('3-1001',{r['id'] for r in read_sources(db,3)})
        from pack import run
        with patch('review_inputs.reconcile',side_effect=AssertionError('Packing must not classify')),patch('pack.tokenizer_model',return_value=(Model(),{})):
            run(argparse.Namespace(run=self.run,target=16,seed=0,keep_unused_vectors=True))
        with connect(self.run) as db:
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-1001"').fetchone())
            members={m['case_id'] for r in db.execute('SELECT members FROM pages WHERE appid=3') for m in json.loads(r[0])}
            self.assertIn('3-1001',members)
            self.assertIsNone(db.execute('SELECT 1 FROM review_token_density_checks WHERE review_id="3-1001"').fetchone())
        self.assertEqual(self.run_check()['quarantined_reviews'],1)
        with connect(self.run) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=3').fetchone()[0],0)
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review=? WHERE recommendationid=10',(self.good+' edited',)))
        synchronize(self.source,self.run)
        self.assertEqual(self.run_check()['quarantined_reviews'],0)
        with connect(self.run) as db:self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-10"').fetchone())

    def test_embedding_consumes_existing_pages_without_classifying(self):
        self.prepare();self.run_check(True)
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,3,?)',(self.bad+' new',)))
        synchronize(self.source,self.run)
        from embed import run
        with patch('review_inputs.reconcile',side_effect=AssertionError('Embedding must not classify')),patch('embed.load_encoder',side_effect=AssertionError('No model load')):
            run(argparse.Namespace(run=self.run,device='cpu',memory_gib=72))
        with connect(self.run) as db:self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-1001"').fetchone())
        self.assertEqual(self.run_check()['quarantined_reviews'],1)

    @unittest.skipUnless(importlib.util.find_spec('regex'), 'Run preflight policy tests in the stage 03 environment')
    def test_preflight_applies_standing_checks_before_the_report(self):
        from review_inputs import reconcile as prepare_inputs
        self.prepare()
        with patch('token_density_inputs.configuration',side_effect=configuration):
            prepare_inputs(self.run,apply_defaults=True)
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,3,?)',(self.bad+' new',)))
        synchronize(self.source,self.run)
        reported=[]
        def audit(*args):
            with connect(self.run) as db:
                self.assertIsNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-1001"').fetchone())
            reported.append(True)
        script=test_paths.ROOT/'03_review-inputs/lib/preflight.py'
        with patch('token_density_inputs.configuration',side_effect=configuration),patch.dict(sys.modules,{'quality_audit':types.SimpleNamespace(audit=audit)}),patch.object(sys,'argv',[str(script),'--run',str(self.run),'--checks','quality']):
            runpy.run_path(str(script),run_name='__main__')
        self.assertEqual(reported,[True])

    def test_interrupt_rollback_resume_and_failed_progress(self):
        self.prepare()
        with patch('token_density_inputs.invalidate_game',side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):self.run_check(True)
        with connect(self.run) as db:
            self.assertEqual(meta(db,'token_density_inputs_status'),'interrupted')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_token_density_checks').fetchone()[0],0)
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-10"').fetchone())
        progress=json.loads((self.run/'token_density_inputs-progress.json').read_text())
        self.assertEqual(progress['status'],'interrupted')
        self.assertEqual(self.run_check()['quarantined_reviews'],1)

    def test_restore_fork_and_policy_change(self):
        self.prepare();self.run_check(True)
        panel=self.root/'restore.jsonl';panel.write_text(json.dumps({'id':'1-10','text_sha256':digest(self.bad)})+'\n')
        apply_panel(self.run,panel,'Explicit retention','restore')
        self.assertEqual(self.run_check()['quarantined_reviews'],0)
        from fork_dataset import fork
        child=self.root/'child';fork(self.run,child)
        with connect(self.run) as old,connect(child) as new:
            self.assertEqual(meta(old,'token_density_policy'),meta(new,'token_density_policy'))
            self.assertEqual([tuple(r) for r in old.execute('SELECT * FROM review_token_density_checks')],
                [tuple(r) for r in new.execute('SELECT * FROM review_token_density_checks')])
            put(old,'input_policy',{'sha':'changed'});old.commit()
        with self.assertRaisesRegex(ValueError,'sanitizer policy changed'):self.run_check()

    def test_concurrent_source_edit_is_not_checked_against_stale_text(self):
        self.prepare()
        original=Model.tokenize_content
        def changed(model,text):
            if text==self.bad:
                with connect(self.run) as db:
                    db.execute('UPDATE reviews SET text=?,sha=? WHERE id="1-10"',(self.good,digest(self.good)));db.commit()
            return original(model,text)
        with patch.object(Model,'tokenize_content',changed):result=self.run_check(True)
        self.assertEqual(result['stale_reviews'],1)
        self.assertEqual(result['quarantined_reviews'],0)
        self.assertEqual(self.run_check()['checked_reviews'],1)

    @unittest.skipUnless(importlib.util.find_spec('regex'),'Unicode coexistence uses the embedding environment')
    def test_all_three_policies_coexist_and_density_runs_after_unicode(self):
        rng=random.Random(13)
        bad='BAD '+''.join(rng.choices('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',k=1600))
        drawing=''.join(chr(0x2800+i%256) for i in range(512))
        self.edit_source(lambda db:db.executemany('UPDATE appreviews SET review=? WHERE recommendationid=?',
            [(bad,10),('69'*1000,20),(drawing,30)]))
        synchronize(self.source,self.run)
        from compression_audit import audit as compression_audit
        from approve_compression import approve
        from quality_audit import audit as quality_audit
        from activate_inputs import activate
        compression_audit(self.run,self.run/'compression-audit-v1');approve(self.run)
        quality_audit(self.run);activate(self.run,self.run/'input-quality-audit')
        with connect(self.run) as db:
            old={key:meta(db,key) for key in ['input_policy','compression_policy']}
            self.assertIsNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="2-20"').fetchone())
            self.assertIsNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-30"').fetchone())
        result=self.run_check(True)
        self.assertEqual(result['quarantined_reviews'],1)
        with connect(self.run) as db:
            self.assertEqual({key:meta(db,key) for key in old},old)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_token_density_checks').fetchone()[0],1)
        from review_inputs import reconcile as all_checks
        with patch('token_density_inputs.configuration',side_effect=configuration):all_checks(self.run)


if __name__=='__main__':unittest.main()
