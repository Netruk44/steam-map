"""Temporary synthetic vectors exercise profile reuse and the general map viewer."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np

from paging_math import unit
from suppressed_pages import fit_from_archive
from suppressed_maps import analyze
from verify_suppressed_pages import VIEWER_AUDIT
from run import save,sha


class SuppressedMapTests(unittest.TestCase):
    def test_stored_fit_reconstructs_the_expected_operator(self):
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/'fits.npz';np.savez(file,leace_bins__mean=np.zeros(3),leace_bins__left=np.eye(3)[:,:1],leace_bins__right=np.eye(3)[:,:1])
            fit=fit_from_archive(np.load(file), 'leace_bins')
            self.assertEqual(fit['kind'],'projection');self.assertEqual(fit['alpha'],1.)
            with self.assertRaises(ValueError):fit_from_archive(np.load(file),'missing')

    def test_end_to_end_profiles_maps_and_controls(self):
        with tempfile.TemporaryDirectory(prefix='suppressed-map-fixture-') as folder:
            root=Path(folder);old=root/'old';source=root/'source';correction=root/'correction';output=root/'new'
            for p in [old/'analysis',source/'analysis',correction,output/'embeddings'] :p.mkdir(parents=True)
            methods=['whole_equal','sections_equal','snippet_token_mean','snippet_review_mass']+[f'{a}/{w}' for a in ['pca1','shuffle-0','shuffle-1','shuffle-2'] for w in ['tokens','review_mass_approx']]
            apps=list(range(1,24))+[1366540];rng=np.random.default_rng(45);prior=unit(rng.normal(size=(12,24,8)));games=[];newgames=[];snippets=[];keys=[];vectors=[]
            for app in apps:
                ids=[f'{app}-1',f'{app}-2'];rows=[]
                for i,cid in enumerate(ids):
                    s={'id':cid+':0','case_id':cid,'text':f'Synthetic source {cid}','start':0,'end':20,'content_tokens':20};rows.append(s);snippets.append(s)
                pages=[{'snippet_ids':[r['id'] for r in rows],'body':'\n'.join(r['text'] for r in rows),'source_tokens':40,'oversize':False,'review_mass_approx':2.,'distinct_reviews':2}]
                arms={a:{'pages':pages,'coherence':{'page_mean':.5},'ordering':{'spearman_score_vs_token_length':.1}} for a in ['pca1','shuffle-0','shuffle-1','shuffle-2']}
                base={'appid':app,'title':f'Synthetic {app}','families':['synthetic_fixture'],'selected_reviews':2,'anchor':app==1366540,'ordered_case_ids':ids,'snippets':2}
                games.append({**base,'arms':arms});newarms={}
                for m in ['length_full','length_regression','leace_bins']:
                    key=f'{app}-{m}';newpage={**pages[0],'document_id':key};keys.append(key);vectors.append(unit(rng.normal(size=8)))
                    newarms[m]={'pages':[newpage],'coherence_original':{'page_mean':.4},'ordering':{'spearman_score_vs_token_length':.2}}
                newgames.append({**base,'arms':newarms})
            np.savez(old/'analysis/profiles.npz',appids=np.asarray(apps),methods=np.asarray(methods),vectors=prior)
            save(old/'plan.json',{'games':games});save(correction/'plan.json',{'splits':{'evaluation':apps}})
            settings={'n_neighbors':5,'min_dist':.01,'n_components':2,'metric':'precomputed','n_epochs':30,'init':'spectral','n_jobs':1}
            save(source/'analysis/metrics.json',{'games':games,'umap_settings':settings,'umap_seeds':[0,1]})
            np.savez(output/'embeddings/embeddings.npz',document_ids=np.asarray(keys),embeddings=np.stack(vectors))
            save(output/'embeddings/plan.json',{'status':'complete','upstream_pins':{},'embeddings':{'sha256':sha(output/'embeddings/embeddings.npz')}})
            save(output/'plan.json',{'games':newgames,'source_base':str(source),'previous_paging':str(old),'correction_base':str(correction),'snippets':snippets,'upstream_pins':{},'scope':'Synthetic isolated fixture','source_reviews':48,'source_snippets':48,'implementation_sha256':{}})
            result=analyze(output);self.assertEqual(len(result['frames']),36)
            np.testing.assert_array_equal(np.load(output/'analysis/profiles.npz')['vectors'][:12],prior)
            node='/Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node'
            run=subprocess.run([node,'-e',VIEWER_AUDIT,str(output/'report/index.html')],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr);self.assertEqual(json.loads(run.stdout)['profile_choices'],18)
