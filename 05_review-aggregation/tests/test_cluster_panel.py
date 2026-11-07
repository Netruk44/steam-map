import argparse
import contextlib
import io
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cluster
import cluster_stability as stability
import compare_cluster_panel as comparison
import run


class StabilityMathTests(unittest.TestCase):
    def test_adjusted_rand_is_label_invariant_and_adjusted_for_chance(self):
        self.assertEqual(stability.adjusted_rand([0,0,1,1],[9,9,5,5]),1)
        self.assertAlmostEqual(stability.adjusted_rand([0,0,1,1],[0,1,0,1]),-.5)
        self.assertEqual(stability.adjusted_rand([0,0],[1,1]),1)
        self.assertEqual(stability.adjusted_rand([0,1],[5,9]),1)

    def test_cluster_recovery_exposes_absent_and_unstable_small_groups(self):
        reference=np.asarray([0,0,0,1,1])
        result=stability.recovery(reference,np.asarray([8,8,8]),np.asarray([0,1,2]))
        self.assertEqual(result[0]['best_jaccard'],1)
        self.assertFalse(result[1]['represented'])
        self.assertIsNone(result[1]['best_jaccard'])
        merged=stability.recovery(reference,np.zeros(5,dtype=np.int64),np.arange(5))
        self.assertEqual(merged[1]['best_jaccard'],.4)


class PanelIntegrationTests(unittest.TestCase):
    def test_subset_backends_reliability_pairs_and_combined_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); db=root/'input.db'
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.executescript('''
                    CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER);
                    CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY, appid INTEGER, review TEXT, datajson TEXT);
                    CREATE TABLE appdetails (appid INTEGER PRIMARY KEY,datajson TEXT);
                ''')
                for index,vector in enumerate([[1.,0]]*6+[[0.,1]]*6):
                    rid=index+1
                    conn.execute('INSERT INTO review_embeddings VALUES (?,?,?)',(rid,pickle.dumps([vector]),10))
                    conn.execute('INSERT INTO appreviews VALUES (?,?,?,?)',(rid,10,'same text A' if index<6 else 'different text B',json.dumps({'voted_up':index<6})))
                conn.execute('INSERT INTO review_embeddings VALUES (100,?,20)',(pickle.dumps([[1.,0]]),))
                conn.execute('INSERT INTO appdetails VALUES (10,?)',(json.dumps({'name':'Panel Game'}),))
                conn.commit()
            panel=root/'panel.json';panel.write_text('{"appids":[10]}')
            pairs=root/'pairs.json';pairs.write_text(json.dumps({'pairs':[{'id':'duplicate','appid':10,'review_ids':[1,2],'relationship_to_check':'Exact text duplicate','status':'verify_exact_duplicate'}]}))
            extraction=root/'extraction';runs=[]
            with contextlib.redirect_stdout(io.StringIO()):
                run.extract(run.parse_args(['--db',str(db),'--output',str(extraction),'--appid','10','--appid','20']))
                for backend in ('average-linkage','spherical-kmeans','ward'):
                    output=root/backend
                    cluster.build_clusters(cluster.parse_args(['--input',str(extraction),'--panel',str(panel),'--backend',backend,'--clusters','2','--proposal-only','--min-reviews','2','--min-cluster-size','1','--min-silhouette','-1','--restarts','4','--output',str(output)]))
                    runs.append(output)
                    frozen=json.loads((output/'cohort.json').read_text())
                    self.assertEqual([game['appid'] for game in frozen['games']],[10])
                    manifest=json.loads((output/'manifest.json').read_text())
                    self.assertEqual(len(manifest['methods']),1)
                    self.assertEqual(next(iter(manifest['methods'].values()))['alpha'],1)
                    self.assertEqual(manifest['games'][0]['cuts']['2']['proposed_alpha1_max_abs_error'],0)
                stable=stability.build_stability(argparse.Namespace(input=runs[1],extraction=None,output=root/'stability',refits=1,subsamples=2,fraction=.8,restarts=4,max_iterations=200,seed=1000))
                result=comparison.build_comparison(argparse.Namespace(input=runs,output=root/'comparison',initial_backend='spherical-kmeans',stability=stable,pairs=pairs,db=None,excerpt_chars=1200))
            manifest=json.loads((result/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'complete')
            payload=json.loads((result/'clusters.json').read_text())
            self.assertEqual(len(payload['variants']),3)
            self.assertEqual(payload['initial_status'],'all')
            self.assertTrue(payload['pairs'][0]['exact_duplicate_verified'])
            self.assertTrue(all(item['same_cluster'] for item in payload['pairs'][0]['observations']))
            sphere=next(variant for variant in payload['variants'] if variant['name']=='spherical-kmeans')
            cut=sphere['games'][0]['cuts']['2']
            self.assertIn('stability',cut)
            self.assertEqual(cut['stability']['summary']['subsample']['completed']+cut['stability']['summary']['subsample']['failed'],2)
            stable_data=json.loads((stable/'stability.json').read_text())
            for trial in stable_data['games'][0]['trials']:
                if trial['status']=='complete':
                    self.assertEqual(trial['ari'],1)
                    if trial['kind']=='subsample':self.assertEqual(trial['shared_review_count'],9)
            for filename,digest in manifest['files'].items():self.assertEqual(run.sha256_file(result/filename),digest)
            html=(result/'index.html').read_text()
            self.assertIn('id="backend"',html)
            self.assertIn('Exact text ×',html)


if __name__=='__main__':unittest.main()
