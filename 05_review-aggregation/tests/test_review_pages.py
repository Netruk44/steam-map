import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import analyze_review_pages as analysis
import compare_review_page_targets as target_comparison
import import_experiment
import pool
import review_pages
import run

spec = importlib.util.spec_from_file_location('page_test_provenance',ROOT.parent/'02_embeddingdataset/embedding_provenance.py')
generation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generation)


class PageExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name);self.db = self.root/'source.db'
        self.source = {'variables':{'app_name':'Test <Game>'},'reviews':[
            {'review_id':rid,'text':f'Review {rid}: <script>example</script> '+('x'*rid),'was_null':False,
             'text_token_count':len(f'Review {rid}: <script>example</script> '+('x'*rid))} for rid in range(1,13)]}
        self.originals = {item['review_id']:item['text'] for item in self.source['reviews']}
        self.template = types.SimpleNamespace(name='review.txt',text='Game Review:\n\n{content}')
        self.template.sha256 = hashlib.sha256(self.template.text.encode()).hexdigest()
        self.configuration = {'mode':'individual_review_control','target_review_text_tokens':None,'order_seed':None,
            'algorithm':'whole-review-greedy; sentence-first-oversize; character-fallback; v1',
            'review_framing':'Raw source spans; separator '+repr(review_pages.SEPARATOR)+'; review IDs are provenance only',
            'weight':'Source-span tokens','implementation_sha256':{'preparation':'fixture'}}
        model = types.SimpleNamespace(get_provenance=lambda:{'model_name':'test','max_length':4096})
        self.record = generation.make_record(self.template,model,self.configuration,10,'batch',{})
        self.baseline_recipe = {**{key:self.record[key] for key in ('model','configuration')},'template_text':self.template.text}
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.executescript('''CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY,embedding BLOB,appid INTEGER);
                CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT,datajson TEXT);
                CREATE TABLE appdetails (appid INTEGER PRIMARY KEY,datajson TEXT);''')
            for rid,text in self.originals.items():
                conn.execute('INSERT INTO review_embeddings VALUES (?,?,10)',(rid,pickle.dumps([self.vector(rid)])))
                conn.execute('INSERT INTO appreviews VALUES (?,10,?,?)',(rid,text,json.dumps({'voted_up':True})))
            conn.execute('INSERT INTO appdetails VALUES (10,?)',(json.dumps({'name':'Test <Game>'}),));conn.commit()
            generation.create_schema(conn)
            individual = [self.page([(rid,0,len(text))],index) for index,(rid,text) in enumerate(self.originals.items())]
            batch = generation.store_batch(conn,self.record,self.source,individual,[self.vector(index) for index in range(12)])
            recipe_id = conn.execute('SELECT recipe_id FROM embedding_batches WHERE batch_id=?',(batch,)).fetchone()[0]
            self.page_record = {**self.record,'configuration':{**self.configuration,'mode':'review_pages','target_review_text_tokens':512,'order_seed':0}}
            parts = [[(1,0,10),(2,0,len(self.originals[2]))],[(1,10,len(self.originals[1])),(3,0,len(self.originals[3]))]]
            parts.extend([[(rid,0,len(self.originals[rid])) for rid in group] for group in [(4,5),(6,7),(8,9),(10,11,12)]])
            self.pages = [self.page(group,index) for index,group in enumerate(parts)]
            page_batch = generation.store_batch(conn,self.page_record,self.source,self.pages,[self.vector(index) for index in range(6)])
            self.page_recipe_id = conn.execute('SELECT recipe_id FROM embedding_batches WHERE batch_id=?',(page_batch,)).fetchone()[0]
        with contextlib.redirect_stdout(io.StringIO()):
            historical = run.extract(run.parse_args(['--db',str(self.db),'--appid','10','--output',str(self.root/'historical')]))
            self.baseline = import_experiment.export_experiment(import_experiment.parse_args(['--db',str(self.db),
                '--recipe-id',recipe_id,'--cohort',str(historical/'cohort.json'),'--output',str(self.root/'baseline')]))
        self.frozen = json.loads((self.baseline/'cohort.json').read_text())['games'][0]

    @staticmethod
    def vector(index):return [float(np.cos(index*.4)),float(np.sin(index*.4)),.5]

    def page(self,parts,index):
        spans = [{'review_id':rid,'source_start':start,'source_end':end,
            'source_text_sha256':hashlib.sha256(self.originals[rid].encode()).hexdigest(),'text_token_count':end-start} for rid,start,end in parts]
        body = review_pages.SEPARATOR.join(self.originals[rid][start:end] for rid,start,end in parts)
        text = self.template.text.format(content=body)
        return {'page_index':index,'text':text,'body':body,'input_token_count':len(text),'body_token_count':len(body),
            'prefix_token_count':len(self.template.text.format(content='')),'review_text_token_count':sum(span['text_token_count'] for span in spans),
            'review_count':len({rid for rid,_,_ in parts}),'spans':spans}

    def load(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            recipe = review_pages.recipe_for_pages(conn,self.page_recipe_id,self.baseline_recipe)
            return review_pages.load_page_batch(conn,recipe,self.frozen,self.source,3)

    def replace_pages(self,pages):
        with contextlib.closing(sqlite3.connect(self.db)) as conn,conn:
            conn.execute('DELETE FROM embedding_inputs WHERE batch_id IN (SELECT batch_id FROM embedding_batches WHERE recipe_id=?)',(self.page_recipe_id,))
            conn.execute('DELETE FROM embedding_batches WHERE recipe_id=?',(self.page_recipe_id,))
            generation.store_batch(conn,self.page_record,self.source,pages,[self.vector(index) for index in range(len(pages))])

    def test_grouped_pages_preserve_split_review_coverage_and_one_vector_per_page(self):
        before = self.db.read_bytes();data = self.load()
        self.assertEqual(data['vectors'].shape,(6,3))
        self.assertEqual(len(data['pages']),6)
        self.assertEqual(data['split_review_count'],1)
        self.assertEqual(sum(page['review_text_token_count'] for page in data['pages']),sum(map(len,self.originals.values())))
        self.assertEqual(self.db.read_bytes(),before)

    def test_page_recipe_rejects_unmatched_model_template_or_preparation(self):
        for field,replacement in [('model',{'model_name':'other'}),('template_text','{content}'),('configuration',{})]:
            baseline = {**self.baseline_recipe,field:replacement}
            with self.subTest(field=field),contextlib.closing(sqlite3.connect(self.db)) as conn:
                with self.assertRaises(ValueError):review_pages.recipe_for_pages(conn,self.page_recipe_id,baseline)

    def test_checksum_corruption_and_dimension_mismatch_fail(self):
        with self.assertRaisesRegex(ValueError,'width|dimension|dimensions'):
            with contextlib.closing(sqlite3.connect(self.db)) as conn:
                recipe = review_pages.recipe_for_pages(conn,self.page_recipe_id,self.baseline_recipe)
                review_pages.load_page_batch(conn,recipe,self.frozen,self.source,2)
        with contextlib.closing(sqlite3.connect(self.db)) as conn,conn:
            row = conn.execute('SELECT input_id,embedding FROM embedding_inputs WHERE recipe_id=? LIMIT 1',(self.page_recipe_id,)).fetchone()
            conn.execute('UPDATE embedding_inputs SET embedding=? WHERE input_id=?',(row[1]+b'broken',row[0]))
        with self.assertRaisesRegex(ValueError,'checksum'):self.load()

    def test_self_consistent_identity_cannot_hide_missing_source_characters(self):
        pages = copy.deepcopy(self.pages)
        pages[1] = self.page([(1,11,len(self.originals[1])),(3,0,len(self.originals[3]))],1)
        self.replace_pages(pages)
        with self.assertRaisesRegex(ValueError,'coverage'):self.load()

    def test_self_consistent_identity_cannot_hide_repeated_source_characters(self):
        pages = copy.deepcopy(self.pages)
        pages[1] = self.page([(1,9,len(self.originals[1])),(3,0,len(self.originals[3]))],1)
        self.replace_pages(pages)
        with self.assertRaisesRegex(ValueError,'coverage'):self.load()

    def test_token_weight_and_rendered_text_corruption_fail_even_with_valid_identities(self):
        for field,value,message in [('review_text_token_count',999,'token-weight'),('body','different','Rendered page')]:
            with self.subTest(field=field):
                pages = copy.deepcopy(self.pages);pages[0][field] = value;self.replace_pages(pages)
                with self.assertRaisesRegex(ValueError,message):self.load()

    def test_snapshot_drift_is_rejected(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn,conn:
            conn.execute("UPDATE appreviews SET review='changed' WHERE recommendationid=1")
        with self.assertRaisesRegex(ValueError,'evidence text differs'):self.load()

    def test_multiple_completed_versions_are_not_silently_selected(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            pages = copy.deepcopy(self.pages);pages[0]['prefix_token_count'] += 1
            generation.store_batch(conn,self.page_record,self.source,pages,[self.vector(index) for index in range(6)])
        with self.assertRaisesRegex(ValueError,'exactly one completed'):self.load()

    def memory_variant(self, **model_changes):
        record={**self.page_record,'model':{**self.page_record['model'],
            'implementation_sha256':'memory-fix-fixture','inference_policy':review_pages.MPS_MEMORY_POLICY,**model_changes}}
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            batch=generation.store_batch(conn,record,self.source,self.pages,[self.vector(index) for index in range(6)])
            return conn.execute('SELECT recipe_id FROM embedding_batches WHERE batch_id=?',(batch,)).fetchone()[0]

    def test_memory_variant_requires_explicit_reference_and_rejects_other_model_changes(self):
        candidate=self.memory_variant()
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            with self.assertRaisesRegex(ValueError,'template/model'):
                review_pages.recipe_for_pages(conn,candidate,self.baseline_recipe)
            recipe=review_pages.recipe_for_pages(conn,candidate,self.baseline_recipe,self.page_recipe_id)
            self.assertEqual(recipe['execution_reference']['recipe_id'],self.page_recipe_id)
        for changes in ({'max_length':2048},{'model_name':'another model'},
                        {'inference_policy':{**review_pages.MPS_MEMORY_POLICY,'mps_padding_multiple':256}}):
            candidate=self.memory_variant(**changes)
            with contextlib.closing(sqlite3.connect(self.db)) as conn:
                with self.assertRaisesRegex(ValueError,'Execution reference'):
                    review_pages.recipe_for_pages(conn,candidate,self.baseline_recipe,self.page_recipe_id)

    def test_execution_audit_checks_identical_inputs_and_vector_parity(self):
        original=self.load();candidate=copy.deepcopy(original)
        audit=review_pages.audit_execution_vectors(candidate,original)
        self.assertEqual(audit['page_count'],6)
        self.assertAlmostEqual(audit['minimum_cosine'],1)
        candidate['vectors'][0,0]+=.1
        with self.assertRaisesRegex(ValueError,'parity threshold'):review_pages.audit_execution_vectors(candidate,original)
        candidate=copy.deepcopy(original);candidate['pages'][0]['body']='different'
        with self.assertRaisesRegex(ValueError,'identical saved page inputs'):review_pages.audit_execution_vectors(candidate,original)

    def test_audited_memory_variant_exports_caveat_without_database_writes(self):
        candidate=self.memory_variant();before=self.db.read_bytes()
        args=analysis.parse_args(['--baseline',str(self.baseline),'--recipe-id',candidate,
            '--execution-reference-recipe',self.page_recipe_id,'--output',str(self.root/'audited'),
            '--clusters','2','--restarts','2','--refits','1','--subsamples','1'])
        with contextlib.redirect_stdout(io.StringIO()):output=analysis.analyze(args)
        manifest=json.loads((output/'manifest.json').read_text())
        audit=json.loads((output/'execution-audit.json').read_text())
        self.assertEqual(manifest['generation_comparison']['status'],'audited_execution_variant')
        self.assertEqual(audit['cases'][0]['page_count'],6)
        self.assertEqual(audit['cases'][0]['proposed_partition_ari'],{'2':1})
        self.assertIn('not identical generation provenance',(output/'index.html').read_text())
        self.assertEqual(before,self.db.read_bytes())

    def test_end_to_end_page_analysis_is_read_only_and_keeps_page_units_explicit(self):
        before = self.db.read_bytes();baseline_hash = run.sha256_file(self.baseline/'manifest.json')
        args = analysis.parse_args(['--baseline',str(self.baseline),'--recipe-id',self.page_recipe_id,
            '--output',str(self.root/'analysis'),'--clusters','2','--restarts','2','--refits','1','--subsamples','1'])
        with contextlib.redirect_stdout(io.StringIO()):output = analysis.analyze(args)
        data = json.loads((output/'metrics.json').read_text());manifest = json.loads((output/'manifest.json').read_text())
        self.assertEqual(manifest['status'],'complete')
        self.assertEqual(data['review_count'],12)
        self.assertEqual(data['summary']['variants'][analysis.BASELINE]['unit_count'],12)
        self.assertEqual(data['summary']['variants']['Pages seed 0']['unit_count'],6)
        with np.load(output/'game-vectors.npz',allow_pickle=False) as cache:self.assertEqual(cache['vectors'].shape,(3,1,3))
        self.assertIn('span_token_total',data['page_sizes']['0'])
        self.assertEqual(self.db.read_bytes(),before)
        self.assertEqual(run.sha256_file(self.baseline/'manifest.json'),baseline_hash)
        for name,digest in manifest['files'].items():self.assertEqual(run.sha256_file(output/name),digest)
        exported = (output/'evidence.html').read_text()
        self.assertNotIn('<script>example</script>',exported)
        self.assertIn('\\u003cscript>',exported)
        with self.assertRaisesRegex(ValueError,'Grouped pages'):pool.load_inputs(output)
        with self.assertRaises(FileExistsError):analysis.analyze(args)

    def test_target_comparison_checks_shared_control_and_freezes_both_targets(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            record={**self.page_record,'configuration':{**self.page_record['configuration'],'target_review_text_tokens':2048}}
            batch=generation.store_batch(conn,record,self.source,self.pages,[self.vector(index) for index in range(6)])
            second_id=conn.execute('SELECT recipe_id FROM embedding_batches WHERE batch_id=?',(batch,)).fetchone()[0]
        outputs=[]
        with contextlib.redirect_stdout(io.StringIO()):
            for rid,target in [(self.page_recipe_id,512),(second_id,2048)]:
                outputs.append(analysis.analyze(analysis.parse_args(['--baseline',str(self.baseline),'--recipe-id',rid,
                    '--output',str(self.root/str(target)),'--clusters','2','--restarts','2','--refits','1','--subsamples','1'])))
            args=target_comparison.parse_args(['--input',str(outputs[0]),'--input',str(outputs[1]),'--output',str(self.root/'targets')])
            result=target_comparison.compare(args)
        data=json.loads((result/'metrics.json').read_text())
        self.assertEqual(data['variants'],['Individual reviews','512 · seed 0','2048 · seed 0'])
        self.assertEqual(data['games'][0]['unit_counts'],{'512':[6],'2048':[6]})
        self.assertEqual(data['games'][0]['tail_checks']['2048 · seed 0']['page_index'],5)
        self.assertEqual(data['games'][0]['tail_checks']['2048 · seed 0']['source_review_ids'],[10,11,12])
        self.assertEqual(data['summary']['matched_diagnostics']['2']['log_tokens']['appids'],[10])
        source_path=outputs[1]/'source-cohort.json';source=json.loads(source_path.read_text())
        source['games'][0]['review_ids']=[99]+source['games'][0]['review_ids'][1:]
        run.write_json(source_path,source)
        manifest=json.loads((outputs[1]/'manifest.json').read_text())
        manifest['files']['source-cohort.json']=run.sha256_file(source_path);run.write_json(outputs[1]/'manifest.json',manifest)
        args.output=self.root/'invalid-targets'
        with self.assertRaisesRegex(ValueError,'identical frozen sources'):target_comparison.compare(args)


class PageMathTests(unittest.TestCase):
    def test_insufficient_pages_still_export_text_and_nearest_page_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            args=types.SimpleNamespace(clusters=[4],restarts=2,refits=1,subsamples=1,seed=1000)
            units=[{'body':f'page {index}','characters':6,'review_text_token_count':2,'review_count':1} for index in range(3)]
            metrics,evidence,assignments=analysis.unit_analysis(np.eye(3),units,10,'pages',args,Path(folder))
            self.assertFalse(metrics['cuts']['4']['available'])
            self.assertEqual(assignments,{})
            self.assertEqual(len(evidence['units']),3)
            self.assertEqual(len(evidence['nearest_units']),3)
            self.assertNotIn(0,evidence['nearest_units'][0])

    def test_many_pages_from_one_source_are_reported_as_one_source(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder);(output/'assignments').mkdir()
            args = types.SimpleNamespace(clusters=[2],restarts=10,refits=1,subsamples=1,seed=1000)
            units = [{'unit_index':index,'review_ids':[1 if index<3 else 2],'review_count':1,'body':'text',
                'characters':4,'review_text_token_count':4,
                'spans':[{'review_id':1 if index<3 else 2,'text_token_count':4}]} for index in range(6)]
            _,evidence,_ = analysis.unit_analysis([[1,0]]*3+[[0,1]]*3,units,10,'pages',args,output)
            for group in evidence['cuts']['2']['clusters']:
                self.assertEqual(group['count'],3)
                self.assertEqual(group['unique_source_reviews'],1)
                self.assertEqual(group['largest_source_token_share'],1)

    def test_final_short_page_has_actual_text_weight_and_no_extra_vote(self):
        actual = review_pages.weighted_mean([[1,0],[0,1]],[100,10])
        np.testing.assert_allclose(actual,np.asarray([100,10])/np.linalg.norm([100,10]))
        np.testing.assert_allclose(review_pages.weighted_mean([[1,0],[0,1]],[0,10]),[0,1])
        for weights in ([0,0],[-1,10],[float('nan'),10]):
            with self.assertRaises(ValueError):review_pages.weighted_mean([[1,0],[0,1]],weights)

    def test_source_allocation_is_fractional_and_label_invariant(self):
        pages = [{'spans':[{'review_id':1,'text_token_count':10},{'review_id':2,'text_token_count':30}]},
                 {'spans':[{'review_id':1,'text_token_count':30},{'review_id':3,'text_token_count':0}]}]
        values,valid = review_pages.review_allocations(pages,[0,1],[1,2,3],2)
        np.testing.assert_allclose(values,[[.25,.75],[1,0],[0,0]])
        self.assertEqual(valid.tolist(),[True,True,False])
        self.assertAlmostEqual(review_pages.allocation_overlap(values,values[:,::-1],valid)['matched_source_mass'],1)
        self.assertIsNone(review_pages.allocation_overlap(values,values,np.zeros(3,dtype=bool)))

    def test_matching_different_games_or_units_is_rejected(self):
        with self.assertRaises(ValueError):review_pages.allocation_overlap(np.ones((3,2)),np.ones((4,2)),np.ones(3,dtype=bool))


if __name__=='__main__':unittest.main()
