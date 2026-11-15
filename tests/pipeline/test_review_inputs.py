"""Accepted input policy: selective invalidation, cleaned packing and incremental reuse."""
import test_paths
import argparse
import importlib.util
import json
import sqlite3
import unittest
from unittest.mock import patch
from pathlib import Path
import test_incremental as fixtures
from common import connect,digest,meta,stage
from packing_workers import read_sources,prepare_game,TokenCounts,commit_game
from pack import run as run_pack
from embed import embed_pages
from pool import pool_games
HAS_REGEX=importlib.util.find_spec('regex') is not None
if HAS_REGEX:
    from activate_inputs import activate
    from quality_audit import audit
    from review_inputs import reconcile,configuration


class Model(fixtures.Tokenizer):
    def get_provenance(self):return {'fixture':'tokenizer'}


@unittest.skipUnless(HAS_REGEX,'Use the existing embedding environment for regex')
class ReviewInputTests(unittest.TestCase):
    setUp=fixtures.IncrementalTests.setUp
    tearDown=fixtures.IncrementalTests.tearDown
    generate=fixtures.IncrementalTests.generate
    segment=fixtures.IncrementalTests.segment
    encode=fixtures.IncrementalTests.encode
    complete=fixtures.IncrementalTests.complete
    edit_source=fixtures.IncrementalTests.edit_source

    def setup_policy(self):
        marked='Factory controls are good. I'+('\u0301'*120)+' love Cafe\u0301.'
        art=('⣿'*50+'\n')*5
        def edit(db):
            db.execute('UPDATE appreviews SET review=? WHERE recommendationid=10',(marked,))
            db.execute('UPDATE appreviews SET review=? WHERE recommendationid=20',(art,))
        self.edit_source(edit)
        from source_sync import synchronize
        synchronize(self.source,self.run)
        self.complete()
        with connect(self.run) as db:
            self.old_vectors={r['document_sha']:r['vector'] for r in db.execute('SELECT * FROM vectors')}
            self.untouched_profile=db.execute('SELECT vector FROM profiles WHERE appid=3').fetchone()[0]
            self.raw_marked=db.execute('SELECT text FROM reviews WHERE id="1-10"').fetchone()[0]
        audit(self.run)
        result=activate(self.run,self.run/'input-quality-audit')
        return result

    def test_activation_retains_marked_source_and_quarantines_art_selectively(self):
        result=self.setup_policy()
        self.assertEqual(result['selected_quarantine_reviews'],1)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM primary_reviews').fetchone()[0],11)
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-10"').fetchone())
            self.assertIsNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="2-20"').fetchone())
            t=db.execute('SELECT * FROM review_input_transforms WHERE review_id="1-10"').fetchone()
            self.assertEqual(t['text'],self.raw_marked.replace('\u0301'*120,''))
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-10"').fetchone()[0],self.raw_marked)
            self.assertEqual(db.execute('SELECT vector FROM profiles WHERE appid=3').fetchone()[0],self.untouched_profile)
            self.assertEqual({r['document_sha']:r['vector'] for r in db.execute('SELECT * FROM vectors')},self.old_vectors)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid IN (1,2)').fetchone()[0],0)

    def test_normal_pack_uses_projected_text_clean_weights_and_reuses_other_games(self):
        self.setup_policy()
        options=argparse.Namespace(run=self.run,target=16,seed=0,workers=2,token_batch_size=8)
        with patch('pack.tokenizer_model',return_value=(Model(),{})):run_pack(options)
        with connect(self.run) as db:
            t=db.execute('SELECT * FROM review_input_transforms WHERE review_id="1-10"').fetchone()
            mass=0
            for p in db.execute('SELECT * FROM pages WHERE appid=1'):
                members=json.loads(p['members']);texts=[]
                for m in members:
                    if m.get('text_kind')=='sanitized':
                        text=t['text'][m['derived_start']:m['derived_end']]
                        mass+=m['content_tokens']
                        self.assertEqual(m['source_text_sha256'],digest(self.raw_marked))
                    else:
                        raw=db.execute('SELECT text FROM reviews WHERE id=?',(m['case_id'],)).fetchone()[0]
                        text=raw[m['start']:m['end']]
                    texts.append(text)
                self.assertEqual('\n\n-----\n\n'.join(texts),p['body'])
                self.assertEqual(p['tokens'],sum(m['content_tokens'] for m in members))
            self.assertEqual(mass,len(t['text']))
            encoded=[]
            def encode(text):
                self.assertNotIn(digest(text),self.old_vectors);encoded.append(text);return self.encode(text)
            embed_pages(db,self.run,encode)
            self.assertTrue(encoded)
            pool_games(db,self.run)
            self.assertEqual(db.execute('SELECT vector FROM profiles WHERE appid=3').fetchone()[0],self.untouched_profile)
            before=[tuple(r) for r in db.execute('SELECT * FROM pages ORDER BY id')]
        with patch('pack.tokenizer_model',side_effect=AssertionError('No repacking on unchanged rerun')):run_pack(options)
        with connect(self.run) as db:self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM pages ORDER BY id')],before)

    def test_new_and_edited_versions_are_rechecked_and_explicit_restore_stays_restored(self):
        self.setup_policy()
        from source_sync import synchronize
        from quarantine import apply_panel
        newart='😀'*100
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,1,?)',(newart,)))
        synchronize(self.source,self.run)
        result=reconcile(self.run)
        self.assertEqual(result['quarantined_reviews'],1)
        panel=self.root/'restore.jsonl';panel.write_text(json.dumps({'id':'1-1001','text_sha256':digest(newart)})+'\n')
        apply_panel(self.run,panel,'Explicit restoration fixture','restore')
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],0)
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review="A useful new review. Clear controls." WHERE recommendationid=10'))
        synchronize(self.source,self.run);reconcile(self.run)
        with connect(self.run) as db:
            check=db.execute('SELECT source_sha FROM review_input_checks WHERE review_id="1-10"').fetchone()[0]
            self.assertEqual(check,digest('A useful new review. Clear controls.'))
            # Historical transform remains; it cannot join to this new source hash.
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_input_transforms WHERE review_id="1-10"').fetchone()[0],1)

    def test_stale_pending_source_is_deferred_without_attaching_old_transform(self):
        self.setup_policy()
        old='Changed '+('A'+('\u0301'*120))+' review.'
        with connect(self.run) as db:
            db.execute('UPDATE reviews SET text=?,sha=? WHERE id="3-30"',(old,digest(old)));db.commit()
        from input_quality import metrics
        def edit_during_check(text):
            if text==old:
                with connect(self.run) as db:
                    db.execute('UPDATE reviews SET text=?,sha=? WHERE id="3-30"',('New body',digest('New body')));db.commit()
            return metrics(text)
        with patch('input_quality.metrics',side_effect=edit_during_check):result=reconcile(self.run)
        self.assertEqual(result['stale_reviews'],1)
        with connect(self.run) as db:
            self.assertIsNone(db.execute('SELECT 1 FROM review_input_transforms WHERE review_id="3-30"').fetchone())
            self.assertIn('3-30',{r['id'] for r in read_sources(db,3)})
        self.assertEqual(reconcile(self.run)['checked_reviews'],1)

    def test_reactivation_is_idempotent_and_preserves_explicit_restore(self):
        self.setup_policy()
        from quarantine import apply_panel
        with connect(self.run) as db:sha=db.execute('SELECT sha FROM reviews WHERE id="2-20"').fetchone()[0]
        panel=self.root/'restore.jsonl';panel.write_text(json.dumps({'id':'2-20','text_sha256':sha})+'\n')
        apply_panel(self.run,panel,'Explicit override fixture','restore')
        with patch('activate_inputs.seed_audited_negatives',side_effect=AssertionError('No reseed')):
            result=activate(self.run,self.run/'input-quality-audit')
        self.assertTrue(result['already_active'])
        with connect(self.run) as db:self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="2-20"').fetchone())

    def test_embed_entry_leaves_new_inputs_for_explicit_preflight(self):
        self.setup_policy()
        from source_sync import synchronize
        from embed import run as run_embed
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES (1001,3,?)',('😀'*100,)))
        synchronize(self.source,self.run)
        args=argparse.Namespace(run=self.run,device='cpu',memory_gib=72)
        with patch('review_inputs.reconcile',side_effect=AssertionError('Embedding must not classify')),patch('embed.load_encoder',side_effect=AssertionError('All remaining current pages are cached')):run_embed(args)
        with connect(self.run) as db:self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="3-1001"').fetchone())
        self.assertEqual(reconcile(self.run)['quarantined_reviews'],1)

    def test_pack_accepts_unchecked_edits_without_using_historical_sanitization(self):
        self.setup_policy()
        from source_sync import synchronize
        changed='New controls are clear. I'+('\u0301'*30)+' enjoy the story.'
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review=? WHERE recommendationid=10',(changed,)))
        synchronize(self.source,self.run)
        with connect(self.run) as db:
            self.segment(db)
            source=next(r for r in read_sources(db,1) if r['id']=='1-10')
            self.assertEqual(source['text'],changed)
            self.assertIsNone(source['derived_text'])
        args=argparse.Namespace(run=self.run,target=16,seed=0,workers=2,token_batch_size=8,keep_unused_vectors=True)
        with patch('review_inputs.reconcile',side_effect=AssertionError('Packing must not classify')),patch('pack.tokenizer_model',return_value=(Model(),{})):
            run_pack(args)
        with connect(self.run) as db:
            pages=db.execute('SELECT body,members FROM pages WHERE appid=1').fetchall()
            self.assertTrue(any('\u0301'*30 in r['body'] for r in pages))
            members=[m for r in pages for m in json.loads(r['members']) if m['case_id']=='1-10']
            self.assertTrue(members)
            self.assertTrue(all('text_kind' not in m for m in members))
        result=reconcile(self.run)
        self.assertEqual(result['sanitized_reviews'],1)
        with connect(self.run) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=1').fetchone()[0],0)

    def test_empty_sanitized_game_is_drained_and_can_refill(self):
        self.setup_policy()
        from source_sync import synchronize
        def change(db):
            db.execute('UPDATE appreviews SET review=? WHERE recommendationid=60',('\u0301'*20,))
            db.execute('UPDATE appreviews SET review=" " WHERE recommendationid=61')
        self.edit_source(change);synchronize(self.source,self.run)
        with connect(self.run) as db:
            db.execute('INSERT INTO segments VALUES (?,?,?,?,?)',('6-60','[]','accepted','fixture','{}'));db.commit()
        reconcile(self.run)
        args=argparse.Namespace(run=self.run,target=16,seed=0,workers=1,token_batch_size=1)
        with patch('pack.tokenizer_model',return_value=(Model(),{})):run_pack(args)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT pages FROM packed_games WHERE appid=6').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=6').fetchone()[0],0)
        with patch('pack.tokenizer_model',side_effect=AssertionError('Empty game should be cached')):run_pack(args)

    def test_fork_keeps_approved_policy_checks_and_source_mappings(self):
        self.setup_policy()
        from fork_dataset import fork
        child=self.root/'child';fork(self.run,child)
        with connect(self.run) as old,connect(child) as new:
            self.assertEqual(meta(old,'input_policy'),meta(new,'input_policy'))
            self.assertEqual([tuple(r) for r in old.execute('SELECT * FROM review_input_transforms')],
                             [tuple(r) for r in new.execute('SELECT * FROM review_input_transforms')])
        self.assertEqual(reconcile(child)['checked_reviews'],0)


if __name__=='__main__':unittest.main()
