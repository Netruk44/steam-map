"""Normal stage commands consume partial data and safely refresh on reruns."""
import test_paths
import argparse
import json
from pathlib import Path
import sqlite3
import types
import unittest
from unittest.mock import patch
import numpy as np
import test_pipeline as fixtures
from common import connect, digest, dumps, invalidate_selection, meta, put, stage, writer
from pack import run as run_pack
from embed import run as run_embed
from pool import run as run_pool, pool_games, available_inputs
from export_map import export
from segment import process


class Tokenizer(fixtures.Tokenizer):
    def get_provenance(self):
        return {'fixture':'tokenizer'}


class Encoder:
    multiple=0
    def __call__(self,texts,counts):
        return np.stack([vector(t) for t in texts])


def vector(text):
    return np.random.default_rng(int(digest(text)[:8],16)).normal(size=8).astype('<f4')


class AvailablePipelineTests(unittest.TestCase):
    setUp=fixtures.PipelineTests.setUp
    tearDown=fixtures.PipelineTests.tearDown
    generate=fixtures.PipelineTests.generate

    def partial_pack(self):
        with connect(self.run) as db:
            for row in db.execute('SELECT * FROM reviews').fetchall():
                text=f'Game {row["appid"]}, source {row["id"]}. '+row['text'].replace('. ',f'. [game {row["appid"]} source {row["id"]}] ')
                db.execute('UPDATE reviews SET text=?,sha=? WHERE id=?',(text,digest(text),row['id']))
                if row['recommendationid']%10==0:
                    cuts=[text.index('controls'),text.index('Performance'),text.index('Inventory')]
                    db.execute('INSERT INTO segments VALUES (?,?,?,?,?)',(row['id'],dumps(cuts),'accepted','fixture','{}'))
            for key in ['snapshot','source_sync','segmentation','resolve','embedding','pooling']:
                put(db,key+'_status','running')
            db.commit()
        options=argparse.Namespace(run=self.run,target=64,seed=0,workers=2,token_batch_size=8)
        with patch('pack.tokenizer_model',return_value=(Tokenizer(),{})):
            run_pack(options)
        with connect(self.run) as db:
            recipe=json.loads((self.run/'assets/config/embedding.json').read_text())
            put(db,'embedding_config',{'version':1,'device':'cpu','packing':meta(db,'packing_config'),'recipe':recipe})
            put(db,'vector_dimension',8)
            db.commit()

    def seed_page(self,app,index=0):
        with connect(self.run) as db:
            row=db.execute('SELECT * FROM pages WHERE appid=? ORDER BY number LIMIT 1 OFFSET ?',(app,index)).fetchone()
            template=json.loads((self.run/'assets/config/embedding.json').read_text())['template_text']
            value=vector(template.replace('{content}',row['body']))
            blob=value.astype('<f4').tobytes()
            db.execute('INSERT OR IGNORE INTO vectors VALUES (?,?,?,?)',(row['document_sha'],8,blob,digest(blob)))
            db.commit()
            return row['document_sha']

    def map_options(self):
        return argparse.Namespace(run=self.run,output=self.root/'map',seeds=[0],neighbors=10,min_dist=.01,epochs=10)

    @staticmethod
    def projector(calls,callback=None):
        class Projector:
            def __init__(self,**kwargs):calls.append(kwargs)
            def fit_transform(self,values):
                if callback is not None:callback()
                return np.stack([np.arange(len(values)),np.asarray(values)[:,0]],axis=1)
        return types.SimpleNamespace(UMAP=Projector,umap_=types.SimpleNamespace(nearest_neighbors=fixtures.fake_neighbors))

    def test_partial_pool_and_normal_map_refresh_while_embedding_holds_legacy_lock(self):
        self.partial_pack()
        for app in range(1,7):self.seed_page(app)
        calls=[]
        args=self.map_options()
        with writer(self.run),patch.dict('sys.modules',{'umap':self.projector(calls)}):
            run_pool(argparse.Namespace(run=self.run))
            export(args)
            with self.assertRaisesRegex(RuntimeError,'legacy'):
                with writer(self.run,'embedding'):pass
        with connect(self.run) as db:
            before={r['appid']:r['vector'] for r in db.execute('SELECT * FROM profiles')}
            self.assertEqual(len(before),6)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profile_inputs WHERE embedded_pages<total_pages').fetchone()[0],6)
            self.assertEqual(meta(db,'embedding_status'),'running')
        first=json.loads((args.output/'export.json').read_text())['identity']['profiles_sha256']
        self.seed_page(1,1)
        with patch.dict('sys.modules',{'umap':self.projector(calls)}):
            run_pool(argparse.Namespace(run=self.run))
            export(args)
            run_pool(argparse.Namespace(run=self.run))
            export(args)
        self.assertEqual(len(calls),2)  # One changed map; unchanged rerun reuses it.
        with connect(self.run) as db:
            after={r['appid']:r['vector'] for r in db.execute('SELECT * FROM profiles')}
            self.assertNotEqual(before[1],after[1])
            for app in range(2,7):self.assertEqual(before[app],after[app])
            self.assertEqual(db.execute('SELECT embedded_pages FROM profile_inputs WHERE appid=1').fetchone()[0],2)
        self.assertTrue((args.output/'history'/first/'map-seed-0.json').exists())
        data=json.loads((args.output/'data/map-seed-0.json').read_text())
        self.assertEqual(data['appids'],list(range(1,7)))

    def test_new_segmentations_repack_and_reuse_only_current_vector_cache(self):
        self.partial_pack()
        for app in range(1,7):self.seed_page(app)
        with connect(self.run) as db:
            old={r['document_sha']:r['vector'] for r in db.execute('SELECT * FROM vectors')}
            self.assertEqual(db.execute('SELECT SUM(snippets) FROM packed_games').fetchone()[0],24)
            process(db,self.run,self.generate,self.args)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM packed_games').fetchone()[0],0)
        with patch('pack.tokenizer_model',return_value=(Tokenizer(),{})):
            run_pack(argparse.Namespace(run=self.run,target=64,seed=0,workers=2,token_batch_size=8))
        with connect(self.run) as db:
            referenced={r[0] for r in db.execute('SELECT document_sha FROM pages')}
            self.assertEqual({r[0] for r in db.execute('SELECT document_sha FROM vectors')},set(old)&referenced)
        runtime=types.SimpleNamespace(get_provenance=lambda:{'fixture':'encoder'})
        options=argparse.Namespace(run=self.run,device='cpu',memory_gib=24,batch_size=2,max_batch_tokens=4096,lookahead=128)
        with patch('embed.load_encoder',return_value=(runtime,Encoder())):
            run_embed(options)
        run_pool(argparse.Namespace(run=self.run))
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],6)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profile_inputs WHERE embedded_pages!=total_pages').fetchone()[0],0)
            for key,blob in old.items():
                row=db.execute('SELECT vector FROM vectors WHERE document_sha=?',(key,)).fetchone()
                if key in referenced:
                    self.assertEqual(row[0],blob)
                else:
                    self.assertIsNone(row)

    def test_empty_upstream_data_is_a_noop_without_loading_models_or_pinning_none(self):
        options=argparse.Namespace(run=self.run,device='cpu',memory_gib=24)
        with patch('embed.load_encoder',side_effect=AssertionError('No weights needed')):
            run_embed(options)
        run_pool(argparse.Namespace(run=self.run))
        with patch('pack.tokenizer_model',side_effect=AssertionError('No tokenizer needed')):
            run_pack(argparse.Namespace(run=self.run,target=64,seed=0,workers=1,token_batch_size=128))
        with patch.dict('sys.modules',{'umap':None}):
            export(self.map_options())
        with connect(self.run) as db:
            self.assertIsNone(meta(db,'embedding_config'))
            self.assertIsNone(meta(db,'pooling_config'))

    def test_export_ends_source_snapshot_before_projection_and_refits_on_next_run(self):
        self.partial_pack()
        for app in range(1,7):self.seed_page(app)
        run_pool(argparse.Namespace(run=self.run))
        calls=[]
        def concurrent_update():
            self.seed_page(1,1)
            run_pool(argparse.Namespace(run=self.run))
            with sqlite3.connect(self.run/'pipeline.sqlite3') as db:
                self.assertEqual(db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0],0)
        args=self.map_options()
        with patch.dict('sys.modules',{'umap':self.projector(calls,concurrent_update)}):
            export(args)
        first=json.loads((args.output/'export.json').read_text())['identity']['profiles_sha256']
        with patch.dict('sys.modules',{'umap':self.projector(calls)}):export(args)
        second=json.loads((args.output/'export.json').read_text())['identity']['profiles_sha256']
        self.assertNotEqual(first,second)

    def test_one_and_two_current_games_export_without_umap(self):
        self.partial_pack()
        args=self.map_options()
        for app in [1,2]:
            self.seed_page(app)
            run_pool(argparse.Namespace(run=self.run))
            with patch.dict('sys.modules',{'umap':None}):export(args)
            result=json.loads((args.output/'data/map-seed-0.json').read_text())
            self.assertEqual(result['appids'],list(range(1,app+1)))
            self.assertEqual(result['xs'],list(range(app)))

    def test_packing_discards_a_game_prepared_before_its_segmentation_changed(self):
        self.partial_pack()
        from packing_workers import prepare_game, TokenCounts, read_sources, commit_game
        with connect(self.run) as db:
            db.execute('DELETE FROM pages WHERE appid=1');db.execute('DELETE FROM packed_games WHERE appid=1');db.commit()
            sources=read_sources(db,1)
            template=json.loads((self.run/'assets/config/embedding.json').read_text())['template_text']
            records,stats=prepare_game(1,sources,TokenCounts(Tokenizer(),8),64,0,template)
            other=sqlite3.connect(self.run/'pipeline.sqlite3')
            other.execute('INSERT INTO segments VALUES (?,?,?,?,?)',('1-11','[]','accepted','fixture','{}'))
            other.commit();other.close()
            self.assertFalse(commit_game(db,1,records,stats))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=1').fetchone()[0],0)
        with patch('pack.tokenizer_model',return_value=(Tokenizer(),{})):
            run_pack(argparse.Namespace(run=self.run,target=64,seed=0,workers=1,token_batch_size=8))
        with connect(self.run) as db:
            ids={m['case_id'] for p in db.execute('SELECT members FROM pages WHERE appid=1') for m in json.loads(p[0])}
            self.assertEqual(ids,{'1-10','1-11'})

    def test_segmentation_does_not_commit_old_text_after_a_concurrent_edit(self):
        changed=[]
        def generate(case,temp,seed,trace=False):
            if not changed:
                with sqlite3.connect(self.run/'pipeline.sqlite3') as other:
                    text='A newly fetched review. Different controls.'
                    other.execute('UPDATE reviews SET text=?,sha=? WHERE id=?',(text,digest(text),case['id']))
                changed.append(case['id'])
            return self.generate(case,temp,seed,trace)
        with connect(self.run) as db:
            process(db,self.run,generate,self.args)
            self.assertIsNone(db.execute('SELECT 1 FROM segments WHERE review_id=?',(changed[0],)).fetchone())
            self.assertIsNone(db.execute('SELECT 1 FROM attempts WHERE review_id=?',(changed[0],)).fetchone())
            process(db,self.run,self.generate,self.args)
            self.assertIsNotNone(db.execute('SELECT 1 FROM segments WHERE review_id=?',(changed[0],)).fetchone())

    def test_stage_locks_allow_different_steps_but_reject_duplicate_invocations(self):
        with writer(self.run,'embedding'),writer(self.run,'pooling'):
            with self.assertRaisesRegex(RuntimeError,'pooling'):
                with writer(self.run,'pooling'):pass
            with self.assertRaisesRegex(RuntimeError,'embedding'):
                with writer(self.run,'embedding'):pass

    def test_resolver_processes_available_flags_before_first_pass_finishes(self):
        self.partial_pack()
        config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2}
        with connect(self.run) as db:
            put(db,'segmentation_config',config)
            db.execute('UPDATE segments SET outcome="unresolved",data=? WHERE review_id="1-10"',
                       (dumps({'selected_attempt':'moe:greedy'}),))
            db.commit()
        args=argparse.Namespace(**vars(self.args),run=self.run,memory_gib=24,execution='baseline')
        from segment import run as run_segment
        with patch('inference.configuration',return_value=({},config)),patch('inference.load_backend'),patch('inference.Generator',return_value=self.generate):
            run_segment(args,second_pass=True)
        with connect(self.run) as db:
            self.assertEqual(meta(db,'segmentation_status'),'running')
            self.assertIsNotNone(db.execute('SELECT 1 FROM resolved WHERE review_id="1-10"').fetchone())
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],6)

    def test_batched_segmentation_defers_concurrently_edited_reviews(self):
        from test_worker_segmentation import WorkerSegmentationTests
        from worker_segmentation import process_workers
        changed=[]
        def edit(jobs):
            if not changed:
                rid=jobs[0]['case']['id']
                with sqlite3.connect(self.run/'pipeline.sqlite3') as other:
                    text='A newly fetched review. The controls are different.'
                    other.execute('UPDATE reviews SET text=?,sha=? WHERE id=?',(text,digest(text),rid))
                changed.append(rid)
        options=argparse.Namespace(**vars(self.args),workers=1,batch_size=2)
        with connect(self.run) as db:
            process_workers(db,self.run,None,options,factory=WorkerSegmentationTests.factory(self,[],edit))
            self.assertIsNone(db.execute('SELECT 1 FROM segments WHERE review_id=?',(changed[0],)).fetchone())
            self.assertIsNone(db.execute('SELECT 1 FROM attempts WHERE review_id=?',(changed[0],)).fetchone())
            process_workers(db,self.run,None,options,factory=WorkerSegmentationTests.factory(self,[]))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],12)

    def test_export_filters_app_types_before_projection_and_rechecks_metadata(self):
        self.partial_pack()
        for app in range(1,7):self.seed_page(app)
        run_pool(argparse.Namespace(run=self.run))
        args=self.map_options();calls=[]
        with patch.dict('sys.modules',{'umap':self.projector(calls)}):export(args)
        original=json.loads((args.output/'export.json').read_text())['identity']['profiles_sha256']
        with connect(self.run) as db:
            for app,kind in [(2,'dlc'),(3,'music'),(4,'demo'),(5,None),(6,'advertising')]:
                db.execute('UPDATE games SET details=? WHERE appid=?',(dumps({'type':kind} if kind else {}),app))
            db.execute('UPDATE games SET label="DLC Quest: Soundtrack Adventure" WHERE appid=1')
            db.commit()
        with patch.dict('sys.modules',{'umap':self.projector(calls)}):export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[1])
        self.assertEqual(set(json.loads((args.output/'data/shared.json').read_text())),{'1'})
        self.assertEqual(np.load(args.output/'profiles.npy').shape,(1,8))
        self.assertTrue((args.output/'history'/original/'map-seed-0.json').exists())
        excluded={r['appid']:r['reason'] for r in json.loads((args.output/'excluded-games.json').read_text())}
        self.assertEqual(excluded[2],'excluded app type: dlc')
        self.assertEqual(excluded[5],'app type not yet available')
        from neighbors import neighbors
        self.assertEqual(neighbors(self.run,1,10),[])
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],6)
            db.execute('UPDATE games SET details=? WHERE appid=5',(dumps({'type':'game'}),));db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[1,5])
        self.assertEqual([r['appid'] for r in neighbors(self.run,1,10)],[5])

    def test_export_removes_last_game_when_type_changes_and_later_reuses_same_output(self):
        self.partial_pack();self.seed_page(1)
        run_pool(argparse.Namespace(run=self.run))
        args=self.map_options();export(args)
        with connect(self.run) as db:
            db.execute('UPDATE games SET details=? WHERE appid=1',(dumps({'type':'music'}),));db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[])
        self.assertEqual(json.loads((args.output/'data/shared.json').read_text()),{})
        self.assertEqual(np.load(args.output/'profiles.npy').shape,(0,8))
        with connect(self.run) as db:
            db.execute('UPDATE games SET details=? WHERE appid=1',(dumps({'type':'game'}),));db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[1])

    def test_explicit_content_ban_matches_legacy_ids_without_banning_other_mature_descriptors(self):
        self.partial_pack()
        for app in range(1,7):self.seed_page(app)
        run_pool(argparse.Namespace(run=self.run))
        args=self.map_options();calls=[]
        with patch.dict('sys.modules',{'umap':self.projector(calls)}):export(args)
        with connect(self.run) as db:
            for app,ids in [(1,[1]),(2,[3]),(3,[4]),(4,[1,3,4,5]),(5,[2,5]),(6,['4'])]:
                db.execute('UPDATE games SET details=? WHERE appid=?',
                    (dumps({'type':'game','content_descriptors':{'ids':ids}}),app))
            db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[1,5])
        self.assertEqual(np.load(args.output/'profiles.npy').shape,(2,8))
        excluded={r['appid']:r['reason'] for r in json.loads((args.output/'excluded-games.json').read_text())}
        for app in [2,3,4,6]:self.assertEqual(excluded[app],'excluded content descriptors: 3/4')
        from neighbors import neighbors
        self.assertEqual([r['appid'] for r in neighbors(self.run,1,10)],[5])
        with self.assertRaisesRegex(ValueError,'exclusions'):
            neighbors(self.run,2,10)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],6)
            db.execute('UPDATE games SET details=? WHERE appid=2',(dumps({'type':'game','content_descriptors':{'ids':[]}}),))
            db.execute('UPDATE games SET details=? WHERE appid=1',(dumps({'type':'game','content_descriptors':{'ids':[3]}}),))
            db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[2,5])

    def test_content_filter_clears_last_eligible_game_and_can_refill_after_metadata_refresh(self):
        self.partial_pack();self.seed_page(1)
        run_pool(argparse.Namespace(run=self.run))
        args=self.map_options();export(args)
        with connect(self.run) as db:
            db.execute('UPDATE games SET details=? WHERE appid=1',
                (dumps({'type':'game','content_descriptors':{'ids':[3,4]}}),));db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[])
        self.assertEqual(json.loads((args.output/'data/shared.json').read_text()),{})
        with connect(self.run) as db:
            db.execute('UPDATE games SET details=? WHERE appid=1',
                (dumps({'type':'game','content_descriptors':{'ids':[1,5]}}),));db.commit()
        export(args)
        self.assertEqual(json.loads((args.output/'data/map-seed-0.json').read_text())['appids'],[1])


class LegacyContentPolicyTests(unittest.TestCase):
    def test_blocked_descriptor_ids_match_original_embedding_policy(self):
        import ast
        from common import BANNED_CONTENT_DESCRIPTORS
        path=Path(__file__).resolve().parents[2]/'experiments/2026/embedding-controls/sqlite_helpers.py'
        tree=ast.parse(path.read_text())
        assignment=next(node for node in tree.body if isinstance(node,ast.Assign)
            and any(isinstance(target,ast.Name) and target.id=='banned_descriptors' for target in node.targets))
        original=set(ast.literal_eval(assignment.value.args[0]))
        self.assertEqual(set(BANNED_CONTENT_DESCRIPTORS),original)


if __name__=='__main__':unittest.main()
