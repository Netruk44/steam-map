"""Growing-source and cache invalidation integration tests; no inference weights."""
import test_paths
import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import types
import unittest
from unittest.mock import patch

import numpy as np
import test_pipeline as fixtures
Tokenizer = fixtures.Tokenizer
fake_neighbors = fixtures.fake_neighbors
from common import connect, digest, dumps, meta, pin, put, stage
from source_sync import synchronize
from snapshot import snapshot
from segment import process, run as run_segment
from pack import pack_games
from embed import embed_pages
from pool import pool_games
from apply_overrides import apply
from export_map import export


class IncrementalTests(unittest.TestCase):
    setUp = fixtures.PipelineTests.setUp
    tearDown = fixtures.PipelineTests.tearDown
    generate = fixtures.PipelineTests.generate
    segment = fixtures.PipelineTests.segment

    def edit_source(self, callback):
        with sqlite3.connect(self.source) as db:
            callback(db)
        self.source_sha = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def encode(self, text):
        return np.random.default_rng(int(digest(text)[:8], 16)).normal(size=8)

    def complete(self, encode=None):
        with connect(self.run) as db:
            if meta(db, 'segmentation_status') != 'complete':
                self.segment(db)
            pin(db, 'packing_config', {'version': 1, 'ordering': 'shuffle', 'seed': 0, 'target_tokens': 16})
            with stage(db,self.run,'packing'):
                pack_games(db,self.run,Tokenizer(),16,0)
            with stage(db,self.run,'embedding'):
                embed_pages(db,self.run,encode or self.encode)
            with stage(db,self.run,'pooling'):
                pool_games(db,self.run)

    def test_added_and_edited_reviews_reset_only_dependent_work(self):
        self.complete()
        with connect(self.run) as db:
            old_attempts = [tuple(r) for r in db.execute('SELECT * FROM attempts WHERE review_id="2-21"')]
            old_profiles = {r['appid']: r['vector'] for r in db.execute('SELECT * FROM profiles')}
            old_vectors = {r[0] for r in db.execute('SELECT document_sha FROM vectors')}
        def change(db):
            db.execute('INSERT INTO appreviews VALUES (1001,1,"A different review. The inventory is limited. Travel is pleasant.")')
            db.execute('UPDATE appreviews SET review="Edited controls opinion. Performance is much improved. Music is lovely." WHERE recommendationid=20')
            db.execute('UPDATE gamelist SET name="Refreshed title" WHERE appid=3')
        self.edit_source(change)
        counts = synchronize(self.source,self.run)
        self.assertEqual((counts['added_reviews'],counts['edited_reviews'],counts['invalidated_games']), (1,1,2))
        with connect(self.run) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM attempts WHERE review_id="2-21"')],old_attempts)
            self.assertIsNone(db.execute('SELECT 1 FROM attempts WHERE review_id="2-20"').fetchone())
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],4)
            for app in [3,4,5,6]:
                self.assertEqual(db.execute('SELECT vector FROM profiles WHERE appid=?',(app,)).fetchone()[0],old_profiles[app])
            history=json.loads(db.execute('SELECT data FROM review_history WHERE review_id="2-20"').fetchone()[0])
            self.assertIn('😀',history['review']['text'])
            self.assertIsNotNone(history['segment'])
            self.assertEqual(len(history['attempts']),3)
            self.assertEqual(db.execute('SELECT label FROM games WHERE appid=3').fetchone()[0],'Refreshed title')
            called=[]
            def generate(case,temp,seed,trace=False):
                called.append(case['id']);return self.generate(case,temp,seed,trace)
            with stage(db,self.run,'segmentation'):
                process(db,self.run,generate,self.args)
            self.assertEqual(set(called),{'1-1001','2-20'})
        encoded=[]
        def encode(text):
            self.assertNotIn(digest(text),old_vectors)
            encoded.append(text);return self.encode(text)
        self.complete(encode)
        with connect(self.run) as db:
            pages = [tuple(r) for r in db.execute('SELECT * FROM pages ORDER BY id')]
            profiles = [tuple(r) for r in db.execute('SELECT * FROM profiles ORDER BY appid')]
            states = [meta(db,k+'_status') for k in ['segmentation','packing','embedding','pooling']]
        again=synchronize(self.source,self.run)
        self.assertEqual((again['added_reviews'],again['edited_reviews'],again['invalidated_games'],again['metadata_changed_games']),(0,0,0,0))
        with connect(self.run) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM pages ORDER BY id')],pages)
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM profiles ORDER BY appid')],profiles)
            self.assertEqual([meta(db,k+'_status') for k in ['segmentation','packing','embedding','pooling']],states)

    def test_metadata_only_and_missing_source_rows_keep_geometry(self):
        self.complete()
        with connect(self.run) as db:
            profiles=[tuple(r) for r in db.execute('SELECT * FROM profiles ORDER BY appid')]
        def change(db):
            db.execute('DELETE FROM appreviews WHERE recommendationid=11')
            db.execute('UPDATE gamelist SET name="New display name" WHERE appid=4')
        self.edit_source(change)
        counts=synchronize(self.source,self.run)
        self.assertEqual(counts['invalidated_games'],0)
        with connect(self.run) as db:
            self.assertIsNotNone(db.execute('SELECT 1 FROM reviews WHERE id="1-11"').fetchone())
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM profiles ORDER BY appid')],profiles)
            self.assertEqual(meta(db,'pooling_status'),'complete')
            self.assertEqual(db.execute('SELECT label FROM games WHERE appid=4').fetchone()[0],'New display name')

    def test_explicit_blank_archives_source_and_can_reuse_all_vectors(self):
        self.complete()
        self.edit_source(lambda db:db.execute('UPDATE appreviews SET review="  " WHERE recommendationid=10'))
        counts=synchronize(self.source,self.run)
        self.assertEqual(counts['blanked_reviews'],1)
        with connect(self.run) as db:
            self.assertIsNone(db.execute('SELECT 1 FROM reviews WHERE id="1-10"').fetchone())
            self.assertIsNotNone(db.execute('SELECT 1 FROM review_history WHERE review_id="1-10"').fetchone())
            self.assertEqual(meta(db,'segmentation_status'),'complete')
        def no_inference(text):
            self.fail('All surviving singleton page inputs should already be cached')
        self.complete(no_inference)

    def test_interrupted_sync_preserves_committed_games_and_resumes(self):
        self.complete()
        def change(db):
            db.execute('INSERT INTO appreviews VALUES (1001,1,"New source for the first game.")')
            db.execute('INSERT INTO appreviews VALUES (1002,2,"New source for the second game.")')
        self.edit_source(change)
        from source_sync import invalidate_game
        def interrupt(db,appid):
            invalidate_game(db,appid)
            if appid==2:raise KeyboardInterrupt()
        with patch('source_sync.invalidate_game',side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            synchronize(self.source,self.run)
        with connect(self.run) as current:
            self.assertEqual(meta(current,'source_sync_status'),'interrupted')
        with connect(self.run,readonly=True,allow_source_sync=True) as db:
            self.assertIsNotNone(db.execute('SELECT 1 FROM reviews WHERE id="1-1001"').fetchone())
            self.assertIsNone(db.execute('SELECT 1 FROM reviews WHERE id="2-1002"').fetchone())
            self.assertIsNotNone(db.execute('SELECT 1 FROM profiles WHERE appid=2').fetchone())
        counts=synchronize(None,self.run)
        self.assertEqual(counts['added_reviews'],1)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],14)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM source_imports WHERE status="interrupted"').fetchone()[0],1)

    def test_initial_capture_also_resumes_in_same_directory(self):
        output=self.root/'initial-interrupted'
        from source_sync import invalidate_game
        def interrupt(db,app):
            invalidate_game(db,app)
            if app==2:raise KeyboardInterrupt()
        with patch('source_sync.invalidate_game',side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            snapshot(self.source,output)
        synchronize(None,output)
        with connect(output) as new, connect(self.run) as old:
            self.assertEqual(meta(new,'snapshot')['review_content_sha256'],meta(old,'snapshot')['review_content_sha256'])

    def test_legacy_schema_and_nested_recipe_pins_upgrade_without_reprocessing(self):
        self.complete()
        with connect(self.run) as db:
            old={'version':1,'ordering':'shuffle','seed':0,'target_tokens':16,'selection_sha256':'legacy','unresolved_reviews':0}
            put(db,'packing_config',old);put(db,'embedding_config',{'packing':old,'model':'test'})
            put(db,'pooling_config',{'embedding':{'packing':old,'model':'test'}})
            put(db,'schema_version',1)
            db.execute('ALTER TABLE reviews DROP COLUMN source_import')
            db.commit()
            before=db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0]
        with connect(self.run) as db:
            self.assertEqual(meta(db,'schema_version'),7)
            self.assertEqual(meta(db,'packing_input')['selection_sha256'],'legacy')
            self.assertNotIn('selection_sha256',meta(db,'embedding_config')['packing'])
            self.assertNotIn('unresolved_reviews',meta(db,'pooling_config')['embedding']['packing'])
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],before)

    def test_override_after_packing_invalidates_only_changed_game(self):
        self.complete()
        path=self.root/'override.jsonl';path.write_text(dumps({'id':'1-10','offsets':[],'reason':'Reviewed coherent passage'})+'\n')
        apply(self.run,path)
        with connect(self.run) as db:
            self.assertIsNone(db.execute('SELECT 1 FROM profiles WHERE appid=1').fetchone())
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],5)
            self.assertGreater(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],0)

    def test_segment_command_can_sync_source_and_load_only_for_new_work(self):
        self.complete()
        config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2}
        with connect(self.run) as db:
            put(db,'segmentation_config',config);db.commit()
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES(1001,1,"New controls review. I enjoyed the game.")'))
        args=argparse.Namespace(**vars(self.args),run=self.run,db=self.source.parent,memory_gib=72,execution='baseline')
        seen=[]
        def generate(c,temp,seed,trace=False):
            seen.append(c['id']);return self.generate(c,temp,seed,trace)
        with patch('inference.configuration',return_value=({},config)),patch('inference.load_backend') as backend,patch('inference.Generator',return_value=generate):
            run_segment(args);self.assertEqual(set(seen),{'1-1001'});self.assertEqual(backend.call_count,1)
            run_segment(args);self.assertEqual(backend.call_count,1)

    def test_catalogue_only_resume_explains_source_refresh_without_loading_model(self):
        self.complete()
        config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2}
        with connect(self.run) as db:
            put(db,'segmentation_config',config);db.commit()
        self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES(1001,1,"New controls review. I enjoyed the game.")'))
        args=argparse.Namespace(**vars(self.args),run=self.run,db=None,memory_gib=72)
        output=io.StringIO()
        with patch('inference.configuration',return_value=({},config)),patch('inference.load_backend') as backend,patch('sys.stdout',output):
            run_segment(args)
        backend.assert_not_called()
        message=output.getvalue()
        self.assertIn('No pending segmentation in the working catalogue',message)
        self.assertIn('Source changes are not imported by --run alone',message)
        self.assertIn(str(self.source),message)
        self.assertIn('sync.py',message)
        self.assertIn('--run',message)
        with connect(self.run,readonly=True) as db:
            self.assertIsNone(db.execute('SELECT 1 FROM reviews WHERE id="1-1001"').fetchone())

    def test_map_reuses_coordinates_for_metadata_but_refits_changed_profiles(self):
        self.complete()
        out=self.root/'map'
        args=argparse.Namespace(run=self.run,output=out,seeds=[0,1],neighbors=10,min_dist=.01,epochs=10,map_workers=1)
        calls=[]
        class Projector:
            def __init__(self,**kwargs):calls.append(kwargs['random_state'])
            def fit_transform(self,x):return np.stack([np.arange(len(x)),np.asarray(x)[:,0]],axis=1)
        with patch.dict('sys.modules',{'umap':types.SimpleNamespace(UMAP=Projector,umap_=types.SimpleNamespace(nearest_neighbors=fixtures.fake_neighbors))}):
            export(args);self.assertEqual(len(calls),2)
            old=json.loads((out/'export.json').read_text())['identity']['profiles_sha256']
            self.edit_source(lambda db:db.execute('UPDATE gamelist SET name="New map title" WHERE appid=3'))
            synchronize(self.source,self.run);export(args);self.assertEqual(len(calls),2)
            self.assertEqual(json.loads((out/'data/shared.json').read_text())['3']['label'],'New map title')
            self.edit_source(lambda db:db.execute('INSERT INTO appreviews VALUES(1001,1,"An utterly different story. New systems. Excellent sound.")'))
            synchronize(self.source,self.run);self.complete();export(args)
            self.assertEqual(len(calls),4)
            self.assertTrue((out/'history'/old/'map-seed-0.json').exists())
            export(args);self.assertEqual(len(calls),4)
            args.neighbors=3
            with self.assertRaisesRegex(ValueError,'Projection settings differ'):export(args)


if __name__=='__main__':unittest.main()
