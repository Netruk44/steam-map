import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cluster
import cluster_stability
import clustering
import compare_cluster_panel
import compare_embedding_variants
import import_experiment as importer
import pool
import run
import subset_extraction

spec = importlib.util.spec_from_file_location('generation_provenance_for_test',ROOT.parent/'02_embeddingdataset/embedding_provenance.py')
generation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generation)


class ExperimentImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root/'source.db'
        self.source = {'variables':{'app_name':'Test Game'},'reviews':[{'review_id':rid,'text':f'review {rid}','was_null':False,'text_token_count':10} for rid in range(101,107)]}
        self.template = types.SimpleNamespace(name='review.txt',text='Game Title: {app_name}\nReview:\n{content}')
        self.template.sha256 = hashlib.sha256(self.template.text.encode()).hexdigest()
        self.record = generation.make_record(self.template,types.SimpleNamespace(get_provenance=lambda:{'max_length':1000,'model_name':'fake'}),
            {'mode':'individual_review_control','target_review_text_tokens':None},10,'batch',{})
        self.pages,self.vectors = self.prepare(self.source)
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.executescript('''CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY,embedding BLOB,appid INTEGER);
                CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT,datajson TEXT);
                CREATE TABLE appdetails (appid INTEGER PRIMARY KEY,datajson TEXT);''')
            for index,item in enumerate(self.source['reviews']):
                angle = index*.25
                conn.execute('INSERT INTO review_embeddings VALUES (?,?,10)',(item['review_id'],pickle.dumps([[np.cos(angle),np.sin(angle)]])))
                conn.execute('INSERT INTO appreviews VALUES (?,10,?,?)',(item['review_id'],item['text'],json.dumps({'voted_up':True,'language':'english'})))
            conn.execute('INSERT INTO appdetails VALUES (10,?)',(json.dumps({'name':'Test Game'}),))
            conn.commit()
            generation.create_schema(conn)
            self.batch = generation.store_batch(conn,self.record,self.source,self.pages,self.vectors)
            self.recipe = conn.execute('SELECT recipe_id FROM embedding_batches').fetchone()[0]
        self.historical = self.root/'historical'
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(run.parse_args(['--db',str(self.db),'--appid','10','--output',str(self.historical)]))

    def prepare(self,source):
        pages,vectors = [],[]
        for index,item in enumerate(source['reviews']):
            text = item['text']
            spans = [(0,4),(4,len(text))] if item['review_id']==101 else [(0,len(text))]
            for start,end in spans:
                body = text[start:end]
                pages.append({'page_index':len(pages),'body':body,'text':self.template.text.format_map({**source['variables'],'content':body}),
                    'input_token_count':40,'review_count':1,'review_text_token_count':len(body),'body_token_count':len(body),
                    'prefix_token_count':30,'spans':[{'review_id':item['review_id'],'source_start':start,'source_end':end,
                        'source_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'text_token_count':len(body)}]})
                angle = index*.3+(0.2 if start else 0)
                vectors.append([float(np.cos(angle)),float(np.sin(angle))])
        return pages,vectors

    def export(self,name='imported',batch_ids=None):
        args = argparse.Namespace(db=self.db,recipe_id=self.recipe,cohort=self.historical/'cohort.json',
            output=self.root/name,immutable=False,batch_id=batch_ids)
        with contextlib.redirect_stdout(io.StringIO()):
            output = importer.export_experiment(args)
        return output

    def test_export_preserves_membership_split_chunks_and_provenance_without_db_writes(self):
        before = self.db.read_bytes()
        cohort_hash = run.sha256_file(self.historical/'cohort.json')
        output = self.export()
        source,frozen = pool.load_inputs(output)
        old = json.loads((self.historical/'cohort.json').read_text())
        self.assertEqual(source['summary']['review_count'],6)
        self.assertEqual(source['summary']['document_count'],7)
        self.assertEqual(source['summary']['split_reviews'],[{'appid':10,'review_id':101,'documents':2}])
        self.assertEqual(frozen['selection'],old['selection'])
        self.assertEqual(frozen['games'][0]['review_ids'],old['games'][0]['review_ids'])
        self.assertNotEqual(frozen['games'][0]['input_embeddings_sha256'],old['games'][0]['input_embeddings_sha256'])
        chunks,offsets = pool.load_cache(output,source['games'][0],frozen['games'][0])
        self.assertEqual(offsets.tolist(),[0,2,3,4,5,6,7])
        reviews = clustering.review_vectors(chunks,offsets)
        expected = chunks[:2].mean(axis=0)
        np.testing.assert_allclose(reviews[0],expected/np.linalg.norm(expected),atol=1e-7)
        self.assertEqual(self.db.read_bytes(),before)
        self.assertEqual(run.sha256_file(self.historical/'cohort.json'),cohort_hash)
        self.assertEqual(source['generation_sources']['file_sha256'],run.sha256_file(output/'generation-sources.json'))
        with self.assertRaises(FileExistsError):
            self.export()

    def test_incomplete_vectors_and_rendered_input_corruption_fail(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn,conn:
            row = conn.execute('SELECT input_id,embedding FROM embedding_inputs LIMIT 1').fetchone()
            conn.execute('UPDATE embedding_inputs SET embedding=? WHERE input_id=?',(row[1]+b'corrupt',row[0]))
        with self.assertRaisesRegex(ValueError,'vector checksum'):
            self.export()
        self.assertEqual(json.loads((self.root/'imported/manifest.json').read_text())['status'],'failed')

    def test_evidence_text_drift_is_rejected(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn,conn:
            conn.execute("UPDATE appreviews SET review='changed' WHERE recommendationid=101")
        with self.assertRaisesRegex(ValueError,'evidence text differs'):
            self.export()

    def test_multiple_completed_versions_require_explicit_selection(self):
        other = json.loads(json.dumps(self.source))
        other['variables']['app_name'] = 'Changed metadata'
        pages,vectors = self.prepare(other)
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            generation.store_batch(conn,self.record,other,pages,vectors)
        with self.assertRaisesRegex(ValueError,'exactly one completed batch'):
            self.export()
        self.export('selected',[self.batch])

    def test_grouped_page_recipes_are_not_misrepresented_as_review_vectors(self):
        record = {**self.record,'configuration':{'mode':'review_pages','target_review_text_tokens':512}}
        with contextlib.closing(sqlite3.connect(self.db)) as conn,conn:
            recipe = generation.register_recipe(conn,record)
            with self.assertRaisesRegex(ValueError,'grouped pages'):
                importer.load_recipe(conn,recipe)

    def test_review_subset_removes_all_chunks_and_keeps_generation_sources_aligned(self):
        imported = self.export()
        before = run.sha256_file(imported/'cohort.json')
        args = subset_extraction.parse_args(['--input',str(imported),'--output',str(self.root/'subset'),
            '--appid','10','--exclude-review-id','101'])
        output = subset_extraction.build_subset(args)
        source,frozen = pool.load_inputs(output)
        self.assertEqual(source['summary']['review_count'],5)
        self.assertEqual(source['summary']['document_count'],5)
        self.assertEqual(frozen['games'][0]['review_ids'],[102,103,104,105,106])
        chunks,offsets = pool.load_cache(output,source['games'][0],frozen['games'][0])
        self.assertEqual(offsets.tolist(),list(range(6)))
        self.assertEqual(len(chunks),5)
        snapshots = json.loads((output/'generation-sources.json').read_text())
        self.assertEqual([r['review_id'] for r in snapshots['games']['10']['reviews']],[102,103,104,105,106])
        self.assertEqual(run.sha256_file(imported/'cohort.json'),before)
        with self.assertRaises(FileExistsError):
            subset_extraction.build_subset(args)
        args.output = self.root/'invalid-subset'
        args.exclude_review_id = [999]
        with self.assertRaisesRegex(ValueError,'must belong'):
            subset_extraction.build_subset(args)

    def test_generation_matching_rejects_source_or_model_drift(self):
        imported = self.export()
        other = self.root/'other-import'
        shutil.copytree(imported,other)
        reference = {'input':{'run_directory':str(imported)}}
        candidate = {'input':{'run_directory':str(other)}}
        result = compare_embedding_variants.generation_comparison(reference,candidate)
        self.assertTrue(result['matched'])
        snapshots = json.loads((other/'generation-sources.json').read_text())
        snapshots['games']['10']['variables']['app_name'] = 'Changed metadata'
        run.write_json(other/'generation-sources.json',snapshots)
        manifest = json.loads((other/'manifest.json').read_text())
        manifest['generation_sources']['file_sha256'] = run.sha256_file(other/'generation-sources.json')
        run.write_json(other/'manifest.json',manifest)
        result = compare_embedding_variants.generation_comparison(reference,candidate)
        self.assertFalse(result['matched'])
        self.assertFalse(result['source_snapshots_identical'])
        snapshots['games']['10']['variables']['app_name'] = 'Test Game'
        snapshots['recipe']['model']['model_name'] = 'different model'
        run.write_json(other/'generation-sources.json',snapshots)
        manifest['generation_sources']['file_sha256'] = run.sha256_file(other/'generation-sources.json')
        run.write_json(other/'manifest.json',manifest)
        result = compare_embedding_variants.generation_comparison(reference,candidate)
        self.assertFalse(result['matched'])
        self.assertFalse(result['model_identical'])

    def test_same_ids_different_embeddings_need_explicit_variant_comparison(self):
        imported = self.export()
        runs = []
        with contextlib.redirect_stdout(io.StringIO()):
            for name,extraction in (('old',self.historical),('new',imported)):
                output = self.root/(name+'-clusters')
                cluster.build_clusters(cluster.parse_args(['--input',str(extraction),'--output',str(output),'--backend','spherical-kmeans',
                    '--clusters','2','4','--proposal-only','--min-reviews','2','--min-cluster-size','1','--min-silhouette','-1']))
                runs.append(output)
            args = argparse.Namespace(input=runs,output=self.root/'comparison',initial_backend='New',stability=None,pairs=None,db=None,excerpt_chars=100,
                                      embedding_variants=False,label=None)
            with self.assertRaisesRegex(ValueError,'exactly the same frozen panel'):
                compare_cluster_panel.build_comparison(args)
            args.embedding_variants,args.label = True,['Old','New']
            args.variant_stability = []
            for label,root in zip(args.label,runs):
                stable = cluster_stability.build_stability(argparse.Namespace(input=root,extraction=None,
                    output=self.root/(label+'-stability'),refits=1,subsamples=1,fraction=.8,restarts=2,max_iterations=200,seed=1000))
                args.variant_stability.append(label+'='+str(stable))
            compare_cluster_panel.build_comparison(args)
        payload = json.loads((args.output/'clusters.json').read_text())
        self.assertEqual([item['name'] for item in payload['variants']],['Old','New'])
        self.assertEqual(payload['variant_label'],'Embedding variant')
        self.assertIn('Historical model/prompt provenance',payload['comparison_note'])
        self.assertTrue((args.output/'variant-1/index.html').is_file())
        self.assertTrue((args.output/'variant-2/index.html').is_file())
        self.assertIn('stability',payload['variants'][0]['games'][0]['cuts']['2'])
        self.assertIn('stability',payload['variants'][1]['games'][0]['cuts']['2'])
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = compare_embedding_variants.build_comparison(compare_embedding_variants.parse_args([
                '--reference',str(runs[0]),'--candidate',str(runs[1]),'--cluster-report',str(args.output/'index.html'),
                '--output',str(self.root/'geometry')]))
        result = json.loads((metrics/'metrics.json').read_text())
        self.assertEqual(result['review_count'],6)
        self.assertEqual(result['document_count'],7)
        self.assertEqual(result['summary']['k4_length']['games'],0) # Constant review lengths.

    def test_three_fresh_variants_show_recorded_matching_instead_of_historical_warning(self):
        imported = self.export()
        with contextlib.redirect_stdout(io.StringIO()):
            clustered=cluster.build_clusters(cluster.parse_args(['--input',str(imported),'--output',str(self.root/'clusters'),
                '--backend','spherical-kmeans','--clusters','2','4','--proposal-only','--min-reviews','2',
                '--min-cluster-size','1','--min-silhouette','-1']))
            args=argparse.Namespace(input=[clustered]*3,
                output=self.root/'three-variants',initial_backend='Review only',stability=None,pairs=None,db=None,
                excerpt_chars=100,embedding_variants=True,label=['Full context','Metadata only','Review only'],variant_stability=[])
            compare_cluster_panel.build_comparison(args)
        payload=json.loads((args.output/'clusters.json').read_text())
        self.assertIn('All variants use matched fresh generation',payload['comparison_note'])
        self.assertNotIn('Historical',payload['comparison_note'])
        self.assertEqual(len(payload['generation_comparisons']),2)
        self.assertTrue(all(item['matched'] for item in payload['generation_comparisons']))
        self.assertEqual([item['candidate'] for item in payload['generation_comparisons']],['Metadata only','Review only'])


class GeometryTests(unittest.TestCase):
    def test_nearest_review_ties_use_ids_and_exclude_self(self):
        distances = np.asarray([[0,.5,.5],[.5,0,.1],[.5,.1,0]])
        actual = compare_embedding_variants.nearest(distances,np.asarray([10,30,20]),1)
        self.assertEqual(actual.tolist(),[[2],[2],[1]])


if __name__ == '__main__':
    unittest.main()
