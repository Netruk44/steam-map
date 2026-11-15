"""Explicit exclusions preserve raw data, existing work and source-version safety."""
import test_paths
import argparse
import json
import types
import unittest
from unittest.mock import patch
import numpy as np
import test_incremental as fixtures
from common import connect,dumps,meta,population,stage
from quarantine import apply_panel
from source_sync import synchronize
from segment import process
from fork_dataset import fork
from export_map import export
from preflight import preflight


class QuarantineTests(unittest.TestCase):
    setUp=fixtures.IncrementalTests.setUp
    tearDown=fixtures.IncrementalTests.tearDown
    generate=fixtures.IncrementalTests.generate
    segment=fixtures.IncrementalTests.segment
    encode=fixtures.IncrementalTests.encode
    complete=fixtures.IncrementalTests.complete
    edit_source=fixtures.IncrementalTests.edit_source

    def panel(self,ids):
        path=self.run/'context-risks.jsonl'
        with connect(self.run) as db:
            rows=[{'id':key,'text_sha256':db.execute('SELECT sha FROM reviews WHERE id=?',(key,)).fetchone()[0]} for key in ids]
        path.write_text(''.join(dumps(r)+'\n' for r in rows))
        return path

    def test_only_explicit_ids_are_skipped_in_primary_segmentation_and_packing(self):
        panel=self.panel(['1-10'])
        r=apply_panel(self.run,panel,'Explicit fixture panel')
        self.assertEqual((r['stored_reviews'],r['primary_reviews'],r['changed_reviews']),(12,11,1))
        with connect(self.run) as db:
            db.execute('INSERT INTO segments VALUES (?,?,?,?,?)',('1-10','[]','failed',None,'{}'));db.commit()
            seen=[]
            def generate(c,temp,seed,trace=False):
                seen.append(c['id']);return self.generate(c,temp,seed,trace)
            with stage(db,self.run,'segmentation'):process(db,self.run,generate,self.args)
            self.assertNotIn('1-10',seen)
            self.assertEqual(len(set(seen)),11)  # Identical text at other IDs is not blanket-excluded.
            process(db,self.run,lambda *a:self.fail('Quarantined failure must not enter 27B'),self.args,second_pass=True)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],12)
        self.complete()
        with connect(self.run) as db:
            seen={m['case_id'] for p in db.execute('SELECT members FROM pages') for m in json.loads(p[0])}
            self.assertEqual(len(seen),11);self.assertNotIn('1-10',seen)
            self.assertEqual(db.execute('SELECT outcome FROM segments WHERE review_id="1-10"').fetchone()[0],'failed')
        evidence=[json.loads(s) for s in (__import__('pathlib').Path(r['evidence_directory'])/'reviews.jsonl').read_text().splitlines()]
        self.assertTrue(evidence[0]['text'].startswith('😀'))
        self.assertEqual(apply_panel(self.run,panel,'Explicit fixture panel')['changed_reviews'],0)

    def test_restore_reuses_attempts_vectors_and_restores_same_game_profile(self):
        self.complete()
        with connect(self.run) as db:
            original=db.execute('SELECT vector FROM profiles WHERE appid=1').fetchone()[0]
            attempts=[tuple(r) for r in db.execute('SELECT * FROM attempts ORDER BY review_id,name')]
        panel=self.panel(['1-10','1-11']);apply_panel(self.run,panel,'Remove one game in fixture')
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],5)
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM attempts ORDER BY review_id,name')],attempts)
        self.complete()
        class Projector:
            def __init__(self,**kwargs):pass
            def fit_transform(self,x):return np.zeros((len(x),2))
        out=self.root/'plotly'
        with patch.dict('sys.modules',{'umap':types.SimpleNamespace(UMAP=Projector,umap_=types.SimpleNamespace(nearest_neighbors=fixtures.fake_neighbors))}):
            export(argparse.Namespace(run=self.run,output=out,seeds=[0],neighbors=10,min_dist=.01,epochs=10))
        excluded=json.loads((out/'excluded-games.json').read_text())
        self.assertEqual(next(r for r in excluded if r['appid']==1)['reason'],'all stored reviews quarantined')
        self.assertEqual(json.loads((out/'export.json').read_text())['source_population']['quarantined_reviews'],2)
        apply_panel(self.run,panel,'Restore fixture sources','restore')
        self.complete(lambda text:self.fail('Restored page inputs should reuse their vectors'))
        with connect(self.run) as db:
            self.assertEqual(population(db)['primary_reviews'],12)
            self.assertEqual(db.execute('SELECT vector FROM profiles WHERE appid=1').fetchone()[0],original)

    def test_source_edit_reactivates_new_text_and_stale_panels_are_rejected(self):
        self.complete()
        panel=self.panel(['1-10']);apply_panel(self.run,panel,'Old version only')
        synchronize(self.source,self.run)
        with connect(self.run) as db:self.assertEqual(population(db)['quarantined_reviews'],1)
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review="A clean new opinion. Great controls." WHERE recommendationid=10'))
        synchronize(self.source,self.run)
        with connect(self.run) as db:
            self.assertEqual(population(db)['quarantined_reviews'],0)
            self.assertIsNone(db.execute('SELECT 1 FROM segments WHERE review_id="1-10"').fetchone())
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_quarantine').fetchone()[0],1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_history WHERE review_id="1-10"').fetchone()[0],1)
        with self.assertRaisesRegex(ValueError,'stale'):apply_panel(self.run,panel,'Must not exclude new text')

    def test_bad_batch_is_atomic(self):
        panel=self.panel(['1-10','2-20'])
        rows=[json.loads(line) for line in panel.read_text().splitlines()];rows[1]['text_sha256']='wrong'
        panel.write_text(''.join(dumps(r)+'\n' for r in rows))
        with self.assertRaisesRegex(ValueError,'stale'):apply_panel(self.run,panel,'Reject invalid batch')
        with connect(self.run) as db:
            self.assertEqual(population(db)['quarantined_reviews'],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM quarantine_batches').fetchone()[0],0)

    def test_count_refresh_releases_writer_lock_before_global_read(self):
        self.complete();panel=self.panel(['1-10'])
        from quarantine import refresh_segment_counts
        def refresh(db):
            self.assertFalse(db.in_transaction)
            with connect(self.run) as other:
                other.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('concurrent_writer','true'))
                other.commit()
            refresh_segment_counts(db)
        with patch('quarantine.refresh_segment_counts',side_effect=refresh):
            apply_panel(self.run,panel,'Counts must not monopolize writer')

    def test_bounded_transactions_preserve_committed_batches_on_interrupt(self):
        panel=self.panel(['1-10','2-20'])
        from quarantine import invalidate_game
        def interrupt(db,app):
            if app==2:raise KeyboardInterrupt()
            invalidate_game(db,app)
        with patch('quarantine.invalidate_game',side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                apply_panel(self.run,panel,'Bounded commits fixture',batch_size=1)
        with connect(self.run) as db:
            self.assertEqual({r[0] for r in db.execute('SELECT review_id FROM review_quarantine')},{'1-10'})
        self.assertEqual(apply_panel(self.run,panel,'Bounded commits fixture',batch_size=1)['changed_reviews'],1)

    def test_fork_preserves_exclusions_and_raw_sources(self):
        panel=self.panel(['1-10']);apply_panel(self.run,panel,'Fork keeps explicit membership')
        child=self.root/'fork';fork(self.run,child,through='snapshot')
        with connect(child) as db:
            self.assertEqual(population(db),{'stored_reviews':12,'primary_reviews':11,'quarantined_reviews':1})
            self.assertIsNotNone(db.execute('SELECT 1 FROM quarantine_batches').fetchone())

    def test_preflight_primary_scope_preserves_original_report_in_batch_evidence(self):
        panel=self.panel(['1-10']);original=panel.read_bytes()
        result=apply_panel(self.run,panel,'Preserve old diagnostic panel')
        model=fixtures.Tokenizer();model.max_length=50
        with patch('preflight.tokenizer_model',return_value=(model,{'template_text':'\nGame Review:\n\n{content}'})):
            preflight(self.run)
            primary=[json.loads(s) for s in panel.read_text().splitlines()]
            self.assertEqual(len(primary),11);self.assertNotIn('1-10',{r['id'] for r in primary})
            preflight(self.run,include_quarantined=True)
        all_rows=(self.run/'context-risks-all.jsonl').read_text().splitlines();self.assertEqual(len(all_rows),12)
        saved=__import__('pathlib').Path(result['evidence_directory'])/'input.jsonl'
        self.assertEqual(saved.read_bytes(),original)


if __name__=='__main__':unittest.main()
