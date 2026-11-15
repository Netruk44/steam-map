"""Approved lower-only quarantine, exact-version incrementality and cache preservation."""
import test_paths
import argparse
import importlib.util
import json
import random
import string
import unittest
from unittest.mock import patch

import test_incremental as fixtures
from common import connect,digest,meta
from compression_audit import audit
from compression_rule import measure
from compression_inputs import reconcile,process_pending
from approve_compression import approve
from packing_workers import read_sources
from quarantine import apply_panel
from source_sync import synchronize


class Model(fixtures.Tokenizer):
    def get_provenance(self):return {'fixture':'tokenizer'}


class CompressionInputTests(unittest.TestCase):
    setUp=fixtures.IncrementalTests.setUp
    tearDown=fixtures.IncrementalTests.tearDown
    generate=fixtures.IncrementalTests.generate
    segment=fixtures.IncrementalTests.segment
    encode=fixtures.IncrementalTests.encode
    complete=fixtures.IncrementalTests.complete
    edit_source=fixtures.IncrementalTests.edit_source

    def test_approved_rule_byte_minimum_and_strict_ten_percent_cutoff(self):
        self.assertFalse(measure('69'*511)['eligible'])
        self.assertTrue(measure('69'*512)['quarantine'])
        self.assertTrue(measure('你好'*175)['eligible'])
        with patch('compression_rule.zlib.compress',return_value=b'x'*200):
            self.assertFalse(measure('a'*2000)['quarantine'])
        with patch('compression_rule.zlib.compress',return_value=b'x'*199):
            self.assertTrue(measure('a'*2000)['quarantine'])

    def prepare(self):
        rng=random.Random(51)
        self.high=''.join(rng.choices(string.ascii_letters+string.digits+string.punctuation,k=1600))
        self.mixed='The controls are awkward but the story is great.'+' '*7000
        self.edit_source(lambda db:db.executemany('UPDATE appreviews SET review=? WHERE recommendationid=?',
            [('69'*4000,10),(self.high,11),(self.mixed,20),('ok '*100,30)]))
        synchronize(self.source,self.run);self.complete()
        self.report=self.run/'compression-audit-v1';audit(self.run,self.report)
        with connect(self.run) as db:
            self.vectors={r['document_sha']:r['vector'] for r in db.execute('SELECT * FROM vectors')}
            self.untouched=db.execute('SELECT vector FROM profiles WHERE appid=6').fetchone()[0]

    def test_approval_quarantines_low_only_and_preserves_raw_history_vectors(self):
        self.prepare();result=approve(self.run)
        self.assertEqual(result['selected_quarantine_reviews'],2)
        self.assertEqual(result['quarantine']['changed_reviews'],2)
        self.assertFalse(result['upper_ratio_quarantine_enabled'])
        with connect(self.run) as db:
            self.assertEqual({r[0] for r in db.execute('SELECT id FROM reviews EXCEPT SELECT id FROM primary_reviews')},{'1-10','2-20'})
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-11"').fetchone())
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-30"').fetchone())
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="2-20"').fetchone()[0],self.mixed)
            self.assertEqual({r['document_sha']:r['vector'] for r in db.execute('SELECT * FROM vectors')},self.vectors)
            self.assertEqual(db.execute('SELECT vector FROM profiles WHERE appid=6').fetchone()[0],self.untouched)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid IN (1,2)').fetchone()[0],0)
        with patch('compression_inputs.measure',side_effect=AssertionError('Reuse checks')):
            self.assertEqual(reconcile(self.run)['checked_reviews'],0)

    def test_pack_consumes_arrivals_without_classifying_and_preflight_handles_edits(self):
        self.prepare();approve(self.run)
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,3,?)',('best game ever '*300,)))
        synchronize(self.source,self.run)
        with connect(self.run) as db:self.segment(db)
        from pack import run
        with patch('review_inputs.reconcile',side_effect=AssertionError('Packing must not classify')),patch('pack.tokenizer_model',return_value=(Model(),{})):
            run(argparse.Namespace(run=self.run,target=16,seed=0))
        with connect(self.run) as db:
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-1001"').fetchone())
            members={m['case_id'] for r in db.execute('SELECT members FROM pages WHERE appid=3') for m in json.loads(r[0])}
            self.assertIn('3-1001',members)
            self.assertIsNone(db.execute('SELECT 1 FROM review_compression_checks WHERE review_id="3-1001"').fetchone())
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],1)
        with connect(self.run) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=3').fetchone()[0],0)
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review=? WHERE recommendationid=10',(self.high+' Useful new review.',)))
        synchronize(self.source,self.run);reconcile(self.run)
        with connect(self.run) as db:
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-10"').fetchone())
            self.assertEqual(db.execute('SELECT source_sha FROM review_compression_checks WHERE review_id="1-10"').fetchone()[0],digest(self.high+' Useful new review.'))

    def test_embedding_does_not_classify_arrivals_or_load_model_when_pages_cached(self):
        self.prepare();approve(self.run)
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,3,?)',('69'*1000,)))
        synchronize(self.source,self.run)
        from embed import run
        with patch('review_inputs.reconcile',side_effect=AssertionError('Embedding must not classify')),patch('embed.load_encoder',side_effect=AssertionError('No new page inference required')):
            run(argparse.Namespace(run=self.run,device='cpu',memory_gib=72))
        with connect(self.run) as db:self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-1001"').fetchone())
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],1)

    def test_restore_survives_reconciliation_and_reapproval(self):
        self.prepare();approve(self.run)
        panel=self.root/'restore.jsonl';panel.write_text(json.dumps({'id':'1-10','text_sha256':digest('69'*4000)})+'\n')
        apply_panel(self.run,panel,'Explicit retained source fixture','restore')
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],0)
        self.assertTrue(approve(self.run)['already_active'])
        with connect(self.run) as db:self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-10"').fetchone())

    def test_retained_check_preserves_current_pages_and_profile(self):
        self.prepare();approve(self.run);self.complete()
        with connect(self.run) as db:
            pages=[tuple(r) for r in db.execute('SELECT * FROM pages WHERE appid=1')]
            profile=tuple(db.execute('SELECT * FROM profiles WHERE appid=1').fetchone())
            db.execute('DELETE FROM review_compression_checks WHERE review_id="1-11"');db.commit()
        result=reconcile(self.run)
        self.assertEqual(result['checked_reviews'],1)
        self.assertEqual(result['invalidated_games'],0)
        with connect(self.run) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM pages WHERE appid=1')],pages)
            self.assertEqual(tuple(db.execute('SELECT * FROM profiles WHERE appid=1').fetchone()),profile)

    def test_concurrent_edit_defers_stale_check_without_gating_packing(self):
        self.prepare();approve(self.run)
        old=self.high+' changed'
        with connect(self.run) as db:
            db.execute('UPDATE reviews SET text=?,sha=? WHERE id="1-11"',(old,digest(old)));db.commit()
            self.assertIn('1-11',{r['id'] for r in read_sources(db,1)})
        def edit(text):
            if text==old:
                with connect(self.run) as db:
                    db.execute('UPDATE reviews SET text=?,sha=? WHERE id="1-11"',('69'*1000,digest('69'*1000)));db.commit()
            return measure(text)
        with patch('compression_inputs.measure',side_effect=edit):result=reconcile(self.run)
        self.assertEqual(result['stale_reviews'],1)
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],1)

    def test_interruption_rolls_back_batch_then_resumes(self):
        self.prepare();approve(self.run)
        with connect(self.run) as db:
            for rid in ['3-30','3-31']:
                db.execute('UPDATE reviews SET text=?,sha=? WHERE id=?',('69'*1000,digest('69'*1000),rid))
            db.commit()
        with patch('compression_inputs.invalidate_game',side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):reconcile(self.run)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM primary_reviews WHERE appid=3').fetchone()[0],2)
            self.assertEqual(meta(db,'compression_inputs_status'),'interrupted')
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],2)

    def test_fork_preserves_policy_checks_and_stale_audit_is_rejected(self):
        self.prepare()
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review="edited" WHERE recommendationid=10'))
        synchronize(self.source,self.run)
        with self.assertRaisesRegex(ValueError,'stale'):approve(self.run)
        with connect(self.run) as db:self.assertIsNone(meta(db,'compression_policy'))
        audit(self.run,self.report);approve(self.run)
        from fork_dataset import fork
        child=self.root/'child';fork(self.run,child)
        with connect(self.run) as old,connect(child) as new:
            self.assertEqual(meta(old,'compression_policy'),meta(new,'compression_policy'))
            self.assertEqual([tuple(r) for r in old.execute('SELECT * FROM review_compression_checks')],
                             [tuple(r) for r in new.execute('SELECT * FROM review_compression_checks')])
        self.assertEqual(reconcile(child)['checked_reviews'],0)

    @unittest.skipUnless(importlib.util.find_spec('regex'),'Use embedding environment for Unicode policy coexistence')
    def test_unicode_policy_and_sanitizer_identity_stay_unchanged(self):
        self.prepare()
        from quality_audit import audit as unicode_audit
        from activate_inputs import activate
        unicode_audit(self.run);activate(self.run,self.run/'input-quality-audit')
        with connect(self.run) as db:before=meta(db,'input_policy')
        # Report has the same source versions; Unicode activation added no exclusions here.
        approve(self.run)
        with connect(self.run) as db:self.assertEqual(meta(db,'input_policy'),before)


if __name__=='__main__':unittest.main()
