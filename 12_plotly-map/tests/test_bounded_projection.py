import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from analyze_bounded_map import analyze
from bounded_map_math import unit,neighbors,euclidean_distance,overlap
from prepare_bounded_map import save,sha
from render_bounded_map import build
from verify_bounded_map import VIEWER_AUDIT

class ProjectionIntegrationTest(unittest.TestCase):
 def test_original_map_controls_and_offline_viewer(self):
  with tempfile.TemporaryDirectory(prefix='bounded-map-fixture-') as folder:
   b=Path(folder);(b/'embeddings').mkdir();rng=np.random.default_rng(45);apps=list(range(1,24))+[1366540];games=[];cases=[];mapping={'whole':{},'sections':{}};docs=[];vectors=[];draws=[]
   for gi,app in enumerate(apps):
    cids=[];center=rng.normal(size=12)
    for ri in range(4):
     cid=f'{app}-{ri}';text=f'Synthetic review {cid}.';cids.append(cid);cases.append({'id':cid,'appid':app,'text':text})
     rows=[]
     for si,(start,end) in enumerate([(0,10),(10,len(text))]):
      key=f'{cid}-section-{si}';rows.append({'document_id':key,'start':start,'end':end,'text':text[start:end],'content_tokens':5,'section_index':si});docs.append({'id':key});vectors.append(unit(center+rng.normal(size=12)*.25))
     mapping['sections'][cid]=rows;key=f'{cid}-whole';mapping['whole'][cid]=[{'document_id':key,'text':text,'content_tokens':10,'section_index':0,'start':0,'end':len(text)}];docs.append({'id':key});vectors.append(unit(center+rng.normal(size=12)*.2))
    games.append({'appid':app,'title':f'Synthetic game {app}','ordered_case_ids':cids,'families':['synthetic_fixture'],'selected_reviews':4,'eligible_reviews':4,'nonempty_reviews':4,'insufficient_for_target':False,'anchor':app==1366540})
    for repeat in range(3):draws.append({'appid':app,'repeat':repeat,'case_ids':rng.choice(cids,size=4,replace=True).tolist()})
   np.savez(b/'embeddings/embeddings.npz',document_ids=np.asarray([d['id'] for d in docs]),embeddings=np.stack(vectors))
   plan={'repeats':3,'neighborhood_sizes':[5,10],'umap_seeds':[0,1],'map_bootstraps':[0],'umap':{'n_neighbors':10,'n_components':2,'min_dist':.01,'metric':'precomputed','n_epochs':20,'n_jobs':1,'init':'spectral'},'projection_policy':'Synthetic fixture only'}
   save(b/'plan.json',plan);save(b/'cohort.json',{'games':games});save(b/'panel.json',{'cases':cases});save(b/'sampling-paths.json',draws)
   save(b/'embeddings/plan.json',{'status':'complete','panel':{'cases':cases},'mappings':mapping,'documents':docs,'upstream_pins':{},'embeddings':{'sha256':sha(b/'embeddings/embeddings.npz')}})
   result=analyze(b);self.assertEqual(len(result['frames']),8)
   for f in result['frames']:
    for k in [5,10]:
     n=neighbors(euclidean_distance(f['coordinates']),apps,k);self.assertEqual(n,f['neighbors'][str(k)]);expected=overlap(result['original'][f['source_group_index']]['modes'][f['mode']]['neighbors'][str(k)],n);self.assertEqual(expected,f['metrics'][str(k)]['per_game_preservation'])
   save(b/'analysis/timing-estimate.json',{'pilot_reviews':96,'full_eligible_reviews':192,'review_count_multiplier':2,'stage_wall_seconds':{'segmentation':12},'segmentation':{'fresh_reviews':96,'fresh_recorded_seconds':10,'reused_reviews':0,'estimated_additional_seconds_by_band':10,'token_bands':[{'tokens':[0,32],'fresh_pilot_reviews':96,'additional_reviews_after_pilot':96,'measured_mean_seconds':.1}]},'embedding':{'fresh_inputs':288,'fresh_recorded_seconds':12,'reused_inputs':0},'caveats':'Synthetic test fixture only'})
   out=build(b);node=Path('/Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')
   r=subprocess.run([str(node),'-e',VIEWER_AUDIT,str(out/'index.html')],capture_output=True,text=True)
   self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(json.loads(r.stdout)['view_states'],24*2*2*2)
