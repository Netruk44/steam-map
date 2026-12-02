"""Use the production stage implementations with synthetic direct-file inputs."""
from contextlib import closing
import argparse
import importlib.util
import random
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests/pipeline'))
import test_paths
from shared.storage import database
from shared.storage.resources import register
from shared.storage.runtime import bind
from shared.storage.refresh import refresh
from common import connect,meta,stage,digest,StaleReview,review_transaction
from segment import process
from pack import pack_games
from embed import embed_pages
from pool import pool_games
from packing_workers import prepare_from_database
from export_map import export
from shared.storage.migration import migrate,backup_catalogue,validate
from source_sync import synchronize


class Tokenizer:
    max_length=10000
    def tokenize_content(self,text):return list(text)
    def count_document_tokens(self,text):return len(text)+1


class DirectPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path=self.root/'chosen.db';database.initialize(self.path);register(self.path)
        with sqlite3.connect(self.path) as db:
            for app in [1,2]:
                db.execute('INSERT INTO gamelist(appid,name) VALUES(?,?)',(app,f'Game {app}'))
                db.execute('INSERT INTO appdetails(appid,datajson) VALUES(?,?)',(app,'{"type":"game"}'))
                for n in [0,1]:db.execute('INSERT INTO appreviews(recommendationid,appid,review) VALUES(?,?,?)',(app*10+n,app,'Great controls. Lovely soundtrack.'))
        database.reconcile(self.path)
        self.binding=bind(self.path,self.root/'work');self.work=self.binding.__enter__()

    def tearDown(self):
        self.binding.__exit__(None,None,None);self.temp.cleanup()

    @unittest.skipUnless(importlib.util.find_spec('umap'),'Projection integration requires the map environment')
    def test_complete_pipeline_noop_and_parallel_source_reader(self):
        args=argparse.Namespace(target_mode='global',retries=2,relative_tolerance=.75,absolute_tolerance=2,save_traces=False,retry_errors=False)
        def generate(case,temperature,seed,trace=False):return {'offsets':[],'seconds':0,'status':'complete'}
        with closing(connect(self.work)) as db:
            process(db,self.work,generate,args)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],4)
            pack_games(db,self.work,Tokenizer(),128,0,workers=2)
            pages=[tuple(r) for r in db.execute('SELECT * FROM pages')]
            calls=[]
            def encode(text):calls.append(text);return np.array([1.,2.,3.,4.],dtype='<f4')
            embed_pages(db,self.work,encode,pad_multiple=0)
            db.commit();pool_games(db,self.work)
            vectors=[tuple(r) for r in db.execute('SELECT * FROM vectors')]
            profiles=[tuple(r) for r in db.execute('SELECT * FROM profiles')]
            pack_games(db,self.work,Tokenizer(),128,0);embed_pages(db,self.work,encode,pad_multiple=0);pool_games(db,self.work)
            self.assertEqual(len(calls),len(vectors))
            self.assertEqual(pages,[tuple(r) for r in db.execute('SELECT * FROM pages')])
            self.assertEqual(profiles,[tuple(r) for r in db.execute('SELECT * FROM profiles')])
            self.assertEqual(len(profiles),2)
            with sqlite3.connect(self.path) as raw:
                raw.execute('UPDATE appdetails SET datajson=? WHERE appid=1',('{"type":"game","release_date":{"date":"2030","coming_soon":true}}',))
            raw.close()
            output=self.root/'map'
            bundle=self.root/'deployment.tar.gz'
            export_args=argparse.Namespace(run=self.work,output=output,seeds=[0],neighbors=2,min_dist=.01,epochs=10,
                deployment_bundle=bundle)
            export(export_args)
            with tarfile.open(bundle,'r:gz') as archive:
                self.assertEqual(archive.extractfile('data/map-seed-0.json').read(),(output/'data/map-seed-0.json').read_bytes())
                self.assertEqual(archive.extractfile('modules/config.js').read(),(output/'modules/config.js').read_bytes())
                self.assertIn('data/filters/manifest.json',archive.getnames())
                self.assertNotIn('profiles.npy',archive.getnames())
                self.assertNotIn('export.json',archive.getnames())
            first=(output/'data/map-seed-0.json').read_bytes()
            manifest=json.loads((output/'data/filters/manifest.json').read_text())
            years=json.loads((output/'data/filters'/manifest['categories']['years']['url']).read_text())
            self.assertEqual(years['values']['1'],[2030,'upcoming'])
            renamed=self.root/'renamed.db'
            # Close this connection before rename; do not rename an open WAL DB.
            db.close()
            self.path.rename(renamed)
            self.path=renamed
            bundle.unlink()
            with bind(renamed,self.root/'other-work') as another:
                export_args.run=another
                export(export_args)
                self.assertTrue(bundle.is_file())
                self.assertEqual((output/'data/map-seed-0.json').read_bytes(),first)
                # The CPU helper opens the physical file independently, as
                # actual packing threads do, without inheriting a connection.
                from packing_workers import TokenCounts
                prepared,stats=prepare_from_database(renamed,1,TokenCounts(Tokenizer(),1),128,0,'{content}')
                self.assertGreater(len(prepared),0)
                with closing(connect(another)) as moved:
                    case=dict(moved.execute('SELECT * FROM reviews LIMIT 1').fetchone())
                    with sqlite3.connect(renamed) as raw:raw.execute('UPDATE appreviews SET review="Changed" WHERE recommendationid=?',(case['recommendationid'],))
                    raw.close()
                    with self.assertRaises(StaleReview):
                        with review_transaction(moved,case):pass

    def test_refresh_readonly_remembered_source_and_missing_ids(self):
        source=self.root/'upstream.db'
        with sqlite3.connect(source) as db:
            db.executescript('CREATE TABLE gamelist(appid INTEGER PRIMARY KEY,name TEXT);CREATE TABLE appdetails(appid INTEGER PRIMARY KEY,datajson TEXT);CREATE TABLE appreviews(recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT);')
            db.execute('INSERT INTO gamelist VALUES(1,"Updated name")')
            db.execute('INSERT INTO appdetails VALUES(1,?)',('{"type":"game","release_date":{"coming_soon":true}}',))
            db.execute('INSERT INTO appreviews VALUES(10,1,"New source text")')
            db.execute('INSERT INTO appreviews VALUES(100,1,"Added source text")')
            db.execute('ALTER TABLE appreviews ADD COLUMN datajson TEXT')
            db.execute('INSERT INTO appreviews VALUES(11,1,"Great controls. Lovely soundtrack.",?)', ('{"votes_up":2}',))
            db.execute('INSERT INTO appreviews VALUES(300,3,NULL,NULL)')
        before=source.read_bytes()
        result=refresh(self.path,source)
        self.assertEqual(result['added_reviews'],1);self.assertEqual(result['edited_reviews'],1)
        self.assertEqual(result['unchanged_reviews'], 1)
        self.assertEqual(result['review_metadata_only_rows'], 1)
        self.assertEqual(result['added_reviews_without_text'], 1)
        self.assertEqual(result['gamelist_placeholders_added'], 1)
        self.assertEqual(result['metadata_rows_by_table'], {
            'gamelist': 1, 'appdetails': 1, 'appdetails_reviewsummary': 0, 'tags': 0,
        })
        self.assertEqual(source.read_bytes(),before)
        with closing(database.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],5)
            self.assertEqual(db.execute('SELECT label FROM games WHERE appid=1').fetchone()[0],'Updated name')
            self.assertEqual(database.value(db,'upstream_source'),str(source.resolve()))
        again=refresh(self.path)
        self.assertEqual(again['edited_reviews'],0);self.assertEqual(again['added_reviews'],0)
        self.assertEqual(again['review_metadata_only_rows'], 0)
        self.assertEqual(again['added_reviews_without_text'], 0)
        self.assertEqual(again['gamelist_placeholders_added'], 0)
        self.assertEqual(source.read_bytes(),before)
        source.unlink()
        with closing(database.connect(self.path)) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],5)
        with self.assertRaises(sqlite3.OperationalError):refresh(self.path)
        self.assertFalse(source.exists())

    def test_refresh_rejects_a_working_database_as_its_source(self):
        other = self.root / 'other.db'
        database.initialize(other)
        source_before = other.read_bytes()
        working_before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'Expected a source database, found working'):
            refresh(self.path, other)
        self.assertEqual(other.read_bytes(), source_before)
        self.assertEqual(self.path.read_bytes(), working_before)

    def test_refresh_scope_blank_backfill_and_metadata_only_changes(self):
        source=self.root/'scoped-steam.db'
        with sqlite3.connect(source) as db:
            db.executescript('CREATE TABLE gamelist(appid INTEGER PRIMARY KEY,name TEXT); CREATE TABLE appreviews(recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT);')
            db.executemany('INSERT INTO gamelist VALUES(?,?)',[(1,'New title'),(99,'Outside scope')])
            db.executemany('INSERT INTO appreviews VALUES(?,?,?)',[(10,1,'  '),(9,1,'Backfilled earlier review'),(100,1,'Beyond recorded limit'),(999,99,'Outside scope')])
        with closing(database.connect(self.path)) as db:
            database.put(db,'source_scope',{'appids':[1],'reviews_per_game':1});db.commit()
        before=source.read_bytes();counts=refresh(self.path,source,batch_size=1)
        self.assertEqual(counts['blanked_reviews'],1)
        self.assertEqual(counts['added_reviews'],1)
        self.assertEqual(counts['omitted_by_explicit_limit'],1)
        self.assertEqual(source.read_bytes(),before)
        with closing(database.connect(self.path,readonly=True)) as db:
            keys={r[0] for r in db.execute('SELECT id FROM reviews')}
            self.assertIn('1-9',keys);self.assertNotIn('1-10',keys)
            self.assertNotIn('1-100',keys);self.assertNotIn('99-999',keys)
            self.assertIn('2-20',keys)
            self.assertEqual(db.execute('SELECT label FROM games WHERE appid=1').fetchone()[0],'New title')
        again=refresh(self.path,batch_size=1)
        self.assertEqual(again['added_reviews']+again['edited_reviews']+again['blanked_reviews'],0)

    def test_interrupted_refresh_commits_bounded_work_and_preserves_upstream_default(self):
        import shared.storage.refresh as importer
        source=self.root/'incoming.db'
        with sqlite3.connect(source) as db:
            db.execute('CREATE TABLE appreviews(recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT)')
            db.executemany('INSERT INTO appreviews VALUES(?,?,?)',[(10,1,'Edited from Steam'),(100,1,'Added from Steam')])
        with closing(database.connect(self.path)) as db:
            database.put(db,'upstream_source',str(self.root/'old-upstream.db'));db.commit()
        before=source.read_bytes();original=importer.upsert;calls=[]
        def interrupt(db,table,record,key):
            if table=='appreviews':
                calls.append(record)
                if len(calls)==2:raise KeyboardInterrupt()
            return original(db,table,record,key)
        with patch.object(importer,'upsert',side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):refresh(self.path,source,batch_size=1)
        with closing(database.connect(self.path,readonly=True)) as db:
            self.assertEqual(database.value(db,'upstream_source'),str(self.root/'old-upstream.db'))
            self.assertEqual(db.execute('SELECT status FROM source_imports ORDER BY id DESC LIMIT 1').fetchone()[0],'interrupted')
            self.assertIsNone(db.execute('SELECT 1 FROM reviews WHERE id="1-10"').fetchone())
        refresh(self.path,source,batch_size=1)
        self.assertEqual(source.read_bytes(),before)
        with closing(database.connect(self.path,readonly=True)) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-10"').fetchone()[0],'Edited from Steam')
            self.assertEqual(database.value(db,'upstream_source'),str(source.resolve()))

    def test_refresh_reads_one_committed_snapshot_during_concurrent_source_edit(self):
        import shared.storage.refresh as importer
        source=self.root/'live-fixture.db'
        writer=sqlite3.connect(source)
        try:
            writer.execute('PRAGMA journal_mode=WAL')
            writer.execute('CREATE TABLE appreviews(recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT)')
            writer.executemany('INSERT INTO appreviews VALUES(?,?,?)',[(10,1,'First source value'),(100,1,'Snapshot source value')]);writer.commit()
            original=importer.upsert;changed=[]
            def edit_during_import(db,table,record,key):
                if table=='appreviews' and not changed:
                    writer.execute('UPDATE appreviews SET review="Later committed Steam value" WHERE recommendationid=100');writer.commit();changed.append(True)
                return original(db,table,record,key)
            with patch.object(importer,'upsert',side_effect=edit_during_import):refresh(self.path,source,batch_size=1)
            with closing(database.connect(self.path,readonly=True)) as db:
                self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-100"').fetchone()[0],'Snapshot source value')
            refresh(self.path,source,batch_size=1)
            with closing(database.connect(self.path,readonly=True)) as db:
                self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-100"').fetchone()[0],'Later committed Steam value')
            self.assertEqual(writer.execute('SELECT review FROM appreviews WHERE recommendationid=100').fetchone()[0],'Later committed Steam value')
        finally:writer.close()

    def test_report_cannot_overwrite_the_selected_database(self):
        from tools.process_dataset import main
        before=self.path.read_bytes()
        with self.assertRaises(ValueError):main(['status','--db',str(self.path),'--unresolved-jsonl',str(self.path)])
        self.assertEqual(self.path.read_bytes(),before)

    def test_work_cache_does_not_bind_or_clobber_another_dataset(self):
        other=self.root/'other.db';database.initialize(other);register(other)
        with self.assertRaises(ValueError):
            with bind(other,self.work):pass
        unrelated=self.root/'unrelated';unrelated.mkdir();(unrelated/'notes.txt').write_text('retain')
        with self.assertRaises(ValueError):
            with bind(other,unrelated):pass
        self.assertEqual((unrelated/'notes.txt').read_text(),'retain')

    def test_catalogue_migration_interrupt_resume_and_idempotency(self):
        old=self.root/'catalogue';synchronize(self.path,old)
        with closing(connect(old)) as db:
            key=db.execute('SELECT id FROM reviews ORDER BY id LIMIT 1').fetchone()[0]
            db.execute('INSERT INTO attempts VALUES(?,?,?,?)',(key,'moe','first','{"raw_response":"unchanged evidence"}'))
            db.execute('INSERT INTO segments VALUES(?,?,?,?,?)',(key,'[]','accepted','first','{}'))
            blob=np.array([1.,2.],dtype='<f4').tobytes()
            db.execute('INSERT INTO vectors VALUES(?,?,?,?)',('unreferenced',2,blob,digest(blob)))
            db.execute('INSERT INTO reviews(id,appid,recommendationid,text,sha,source_import) VALUES(?,?,?,?,?,?)',
                ('2-10',2,10,'Great controls. Lovely soundtrack.',digest('Great controls. Lovely soundtrack.'),1))
            db.commit()
        backup=self.root/'recovery.sqlite3';backup_catalogue(old/'pipeline.sqlite3',backup)
        target=self.root/'migrated.db'
        with self.assertRaises(InterruptedError):
            migrate(backup,target,asset_directory=old/'assets',batch_size=1,stop_after_chunks=2)
        report=migrate(backup,target,asset_directory=old/'assets',batch_size=1)
        self.assertEqual(report['status'],'complete')
        migrate(backup,target,asset_directory=old/'assets',batch_size=2)
        with closing(database.connect(target)) as db:
            self.assertEqual(db.execute('SELECT vector FROM vectors').fetchone()[0],blob)
            self.assertEqual(db.execute('SELECT data FROM attempts').fetchone()[0],'{"raw_response":"unchanged evidence"}')
            self.assertEqual(database.value(db,'legacy_catalogue_path'),str(old.resolve()))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],5)
        self.assertEqual(validate(backup,target)['status'],'complete')

    @unittest.skipUnless(importlib.util.find_spec('regex'),'Policy integration requires the Unicode environment')
    def test_direct_policy_order_sanitization_and_reversible_restore(self):
        import review_inputs,token_density_rule
        from quarantine import apply_panel
        rng=random.Random(0)
        art='\n'.join(''.join(chr(0x2800+rng.randrange(256)) for _ in range(100)) for _ in range(4))
        density=''.join(rng.choice('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ') for _ in range(1600))
        marked='This is a useful review with good controls and lovely music. a'+'\u0301'*120+'b'
        with sqlite3.connect(self.path) as raw:
            raw.executemany('INSERT INTO appreviews(recommendationid,appid,review) VALUES(?,?,?)',
                [(12,1,'abcd '*400),(13,1,marked),(22,2,art),(23,2,density)])
        raw.close();database.reconcile(self.path)
        provenance={'model_name':'fixture','resolved_revision':'fixed','tokenizer_sha256':'fixed'}
        def density_config(db, run):
            return Tokenizer(), token_density_rule.record(provenance, (meta(db,'input_policy') or {}).get('sha'))

        with patch('token_density_inputs.configuration',side_effect=density_config), \
             patch('review_inputs.unicodedata.unidata_version','13.0.0'), \
             patch('review_inputs.zlib.ZLIB_RUNTIME_VERSION','1.2.12'):
            review_inputs.reconcile(self.work,apply_defaults=True)
            with closing(connect(self.work,readonly=True)) as db:
                policies={key:meta(db,key) for key in ('compression_policy','input_policy','token_density_policy')}
                self.assertTrue(all(policies.values()))
                self.assertEqual(policies['token_density_policy']['config']['sanitizer_policy_sha256'],policies['input_policy']['sha'])
            self.assertEqual(review_inputs.reconcile(self.work,apply_defaults=True)['checked_reviews'],0)
            with closing(connect(self.work,readonly=True)) as db:
                self.assertEqual(policies,{key:meta(db,key) for key in policies})
        with closing(connect(self.work)) as db:
            excluded={r[0] for r in db.execute('SELECT review_id FROM review_quarantine')}
            self.assertEqual(excluded,{'1-12','2-22','2-23'})
            transform=db.execute('SELECT text FROM review_input_transforms WHERE review_id="1-13"').fetchone()[0]
            self.assertEqual(transform,marked.replace('\u0301'*120,''))
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-13"').fetchone()[0],marked)
            checksum=db.execute('SELECT sha FROM reviews WHERE id="1-12"').fetchone()[0]
        panel=self.root/'restore.jsonl';panel.write_text(json.dumps({'id':'1-12','text_sha256':checksum})+'\n')
        apply_panel(self.work,panel,'Fixture explicit restore','restore')
        with patch('token_density_inputs.configuration',side_effect=density_config), \
             patch('review_inputs.unicodedata.unidata_version','13.0.0'), \
             patch('review_inputs.zlib.ZLIB_RUNTIME_VERSION','1.2.12'):
            review_inputs.reconcile(self.work,apply_defaults=True)
        with closing(connect(self.work)) as db:
            self.assertIsNotNone(db.execute('SELECT 1 FROM primary_reviews WHERE id="1-12"').fetchone())
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_input_allow WHERE review_id="1-12"').fetchone()[0],3)


if __name__=='__main__':unittest.main()
