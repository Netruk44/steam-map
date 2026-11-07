#!/usr/bin/env python3
"""Replay matched source profiles, map neighborhood metrics, native prompts and offline controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(__file__).resolve().parent/'.numba-cache'));os.environ.setdefault('NUMBA_NUM_THREADS','1')
import numpy as np
from bounded_map_math import unit,cosine_distance,euclidean_distance,neighbors,overlap,bootstrap,review_vector,profile
from prepare_bounded_map import ROOT,sha,save

SEGMENT_AUDIT=r'''
import json,sys
from pathlib import Path
b=Path(sys.argv[1]);sys.path.insert(0,str(b/'frozen-inputs'));sys.path.insert(1,sys.argv[2])
from report_thinking_comparison import Audit
from report_id_validation import load_run
p=json.loads((b/'panel.json').read_bytes());a=Audit(b);r,rows=load_run(a,b/'segmentation/results.json',p,False)
for row in r['cases']:
 assert a.read(b/'segmentation/cases'/row['id']/'ids/result.json')==row['results']['ids']
assert not r['configuration']['enable_thinking']
print(json.dumps({'reviews':len(rows),'native_prompt_and_output_token_replay':True,'source_coverage':True,'inputs':a.inputs}))
'''
TOKEN_AUDIT=r'''
import json,sys
from pathlib import Path
b=Path(sys.argv[1]);sys.path.insert(0,str(b/'frozen-inputs'))
from embed_split_reviews import load_model_class
p=json.loads((b/'embeddings/plan.json').read_bytes());i=p['model'];m=load_model_class(b/'embeddings/implementation/qwen3_model.py')(model_name=i['model_name'],revision=i['resolved_revision'],max_length=8192,local_files_only=True,load_weights=False)
assert m.get_provenance()==i
for d in p['documents']:
 assert len(m.tokenize_content(d['content_text']))==d['content_tokens']
 assert m.count_document_tokens(d['text'])==d['input_tokens']<=8192
print(json.dumps({'inputs':len(p['documents']),'embedding_token_replay':True,'weights_loaded':False}))
'''
VIEWER_AUDIT=r'''
const fs=require('node:fs'),vm=require('node:vm'),html=fs.readFileSync(process.argv[1],'utf8'),payload=html.match(/<script type="application\/json" id="bounded-data">([\s\S]*?)<\/script>/)[1],data=JSON.parse(payload),script=html.match(/<script id="bounded-viewer">([\s\S]*?)<\/script>/)[1];
if(payload.includes('<')||payload.includes('&'))throw Error('unsafe data');
class Element{constructor(){this.children=[];this.listeners={};this.style={};this.value='';this.textContent='';}add(o){this.children.push(o);if(!this.value)this.value=o.value;}append(...v){this.children.push(...v);}replaceChildren(...v){this.children=v;this.textContent='';}addEventListener(n,f){this.listeners[n]=f;}on(n,f){this.listeners[n]=f;}}
const elements={},events={},plots={},document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),createTextNode:t=>({textContent:t})};elements['bounded-data']=new Element();elements['bounded-data'].textContent=JSON.stringify(data);
const context={document,location:{hash:''},history:{replaceState(a,b,h){context.location.hash=h;}},Option:function(t,v){this.value=String(v);this.text=t;},addEventListener:(n,f)=>events[n]=f,Plotly:{react(id,traces,layout,config){plots[id]={traces,layout,config};return Promise.resolve();}}};vm.createContext(context);vm.runInContext(script,context);
function check(v,m){if(!v)throw Error(m);}
(async()=>{let states=0;await context.refresh();for(const game of data.games)for(const sample of [...new Set(data.frames.map(f=>f.group))])for(const seed of data.umap_seeds)for(const k of [5,10]){elements.anchor.value=String(game.appid);elements.sample.value=sample;elements.seed.value=String(seed);elements.k.value=String(k);await context.refresh();check(elements.neighbors.children.length===2,'original columns');for(const mode of ['whole','sections']){const p=plots['map-'+mode],f=data.frames.find(f=>f.group===sample&&f.seed===seed&&f.mode===mode);check(p.traces[0].x.length===data.games.length,'point count');check(p.traces[0].customdata.every((a,i)=>a===data.games[i].appid),'point identities');check(p.traces[0].x.every((x,i)=>x===f.coordinates[i][0]),'coordinates');check(p.layout.uirevision.includes(mode),'independent map views');}for(const col of elements.neighbors.children)check(col.children[1].children.length===k+1,'neighbor rows');states++;}
for(const game of data.games){context.location.hash='#game-'+game.appid;events.hashchange();await context.refresh();check(Number(elements.anchor.value)===game.appid,'hash game');}
const last=data.games.at(-1).appid;elements['map-whole'].listeners.plotly_click({points:[{customdata:last}]});await context.refresh();check(Number(elements.anchor.value)===last,'map click');
console.log(JSON.stringify({view_states:states,source_games:data.games.length,projection_frames:data.frames.length,neighbor_tables:true,click_and_hash:true,scope:'offline mocked DOM and Plotly calls, not browser visual QA'}));})().catch(e=>{console.error(e);process.exitCode=1;});
'''


def verify(base,node,llm_python,embedding_python,replay_umap=True):
 manifest=json.loads((base/'report/manifest.json').read_bytes());plan=json.loads((base/'plan.json').read_bytes());ep=json.loads((base/'embeddings/plan.json').read_bytes());data=json.loads((base/'analysis/metrics.json').read_bytes());cohort=json.loads((base/'cohort.json').read_bytes());panel=json.loads((base/'panel.json').read_bytes())
 for p,h in manifest['inputs'].items():assert sha(p)==h,p
 for n,h in manifest['implementation'].items():assert sha(ROOT/n)==h,n
 for n,h in manifest['files'].items():assert sha(base/'report'/n)==h,n
 for n,h in plan['files'].items():assert sha(base/n)==h,n
 for n,h in plan['frozen_files'].items():assert sha(base/'frozen-inputs'/n)==h,n
 for n,h in ep['implementation_sha256'].items():assert sha(base/'embeddings/implementation'/n)==h,n
 assert not plan['thinking'];assert len(panel['cases'])==sum(g['selected_reviews'] for g in cohort['games'])
 cases={c['id']:c for c in panel['cases']};assert len(cases)==len(panel['cases'])
 population=json.loads((base/'population.json').read_bytes());tokens=json.loads((base/'token-preflight.json').read_bytes())['rows']
 import random
 for g in cohort['games']:
  eligible=[c for c in population['cases'] if c['appid']==g['appid'] and 0<tokens[c['id']]['content_tokens'] and tokens[c['id']]['input_tokens']<=8192]
  state=int.from_bytes(hashlib.sha256(f'{plan["seed"]}:primary:{g["appid"]}'.encode()).digest(),'big');random.Random(state).shuffle(eligible)
  chosen=eligible if plan['reviews_per_game']==0 else eligible[:plan['reviews_per_game']]
  assert [c['id'] for c in chosen]==g['ordered_case_ids']
  for c in chosen:assert cases[c['id']]['text']==c['text'] and hashlib.sha256(c['text'].encode()).hexdigest()==c['text_sha256']
 draws=json.loads((base/'sampling-paths.json').read_bytes());drawlookup={(d['appid'],d['repeat']):d['case_ids'] for d in draws}
 for g in data['games']:
  for r in range(plan['repeats']):assert drawlookup[(g['appid'],r)]==bootstrap(g['ordered_case_ids'],plan['seed'],g['appid'],r)
 raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False);assert list(raw['document_ids'])==[d['id'] for d in ep['documents']];lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
 for d,v in zip(ep['documents'],raw['embeddings']):
  assert hashlib.sha256(d['text'].encode()).hexdigest()==d['id'];assert d['text']==ep['template_text'].replace('{content}',d['content_text'])
  file=base/'embeddings/vectors'/(d['id']+'.npy');meta=json.loads(file.with_suffix('.json').read_bytes());assert sha(file)==meta['vector_sha256'];np.testing.assert_array_equal(np.load(file,allow_pickle=False),v)
 for mode,mapping in ep['mappings'].items():
  assert set(mapping)==set(cases)
  for cid,rows in mapping.items():
   pos=0
   for part in rows:assert part['start']==pos and part['text']==cases[cid]['text'][part['start']:part['end']];pos=part['end']
   assert pos==len(cases[cid]['text'])
 z=np.load(base/'analysis/original-space.npz',allow_pickle=False);apps=[g['appid'] for g in data['games']];assert list(z['appids'])==apps
 mode_vectors={}
 for mode in ['whole','sections']:
  for g in data['games']:
   mode_vectors[(mode,g['appid'])]=np.stack([review_vector(np.stack([lookup[r['document_id']] for r in ep['mappings'][mode][cid]]),[r['content_tokens'] for r in ep['mappings'][mode][cid]]) for cid in g['ordered_case_ids']])
 for di,o in enumerate(data['original']):
  for mi,mode in enumerate(['whole','sections']):
   for ai,g in enumerate(data['games']):
    draw=g['ordered_case_ids'] if o['repeat'] is None else drawlookup[(g['appid'],o['repeat'])];v=profile(mode_vectors[(mode,g['appid'])],g['ordered_case_ids'],draw);np.testing.assert_allclose(v,z['vectors'][di,mi,ai],atol=1e-12,rtol=0)
   distances=cosine_distance(z['vectors'][di,mi]);np.testing.assert_allclose(distances,z['cosine_distances'][di,mi],atol=1e-12,rtol=0)
   for k in plan['neighborhood_sizes']:assert neighbors(distances,apps,k)==o['modes'][mode]['neighbors'][str(k)]
 coverage=None
 if (base/'analysis/coverage-comparison.json').exists():
  from compare_review_coverage import verify_samples
  coverage=verify_samples(base,data,mode_vectors)
 evidence=None
 if (base/'analysis/relationship-evidence.json').exists():
  from verify_relationship_evidence import verify as verify_evidence
  evidence=verify_evidence(base,data,ep,lookup,mode_vectors)
 if (base/'publication.json').exists():
  publication=json.loads((base/'publication.json').read_bytes())
  assert publication['implementation_sha256']==sha(ROOT/'publish_bounded_map_v2.py')
  assert sha(publication['source_verification_file'])==publication['source_verification_sha256']
  for name,target in publication['linked_frozen_artifacts'].items():assert (base/name).is_symlink() and os.readlink(base/name)==target
  for name,digest in publication['copied_analysis'].items():assert sha(base/'analysis'/name)==digest,name
  for name,digest in publication['copied_maps'].items():assert sha(base/'maps'/name)==digest,name
 print('All matched profiles and source draws replayed',flush=True)
 from sklearn.manifold import trustworthiness
 import warnings
 import umap
 for f in data['frames']:
  coords=np.asarray(f['coordinates']);mi=['whole','sections'].index(f['mode']);d=z['cosine_distances'][f['source_group_index'],mi]
  for k in plan['neighborhood_sizes']:
   key=str(k);nk=neighbors(euclidean_distance(coords),apps,k);assert nk==f['neighbors'][key];values=overlap(data['original'][f['source_group_index']]['modes'][f['mode']]['neighbors'][key],nk)
   np.testing.assert_array_equal(values,f['metrics'][key]['per_game_preservation']);assert abs(trustworthiness(d,coords,n_neighbors=k,metric='precomputed')-f['metrics'][key]['trustworthiness'])<1e-12
  if replay_umap:
   with warnings.catch_warnings():warnings.simplefilter('ignore');again=umap.UMAP(**plan['umap'],random_state=f['seed'],transform_seed=f['seed']).fit_transform(d.copy())
   np.testing.assert_array_equal(again,coords)
  exported=json.loads((base/'maps'/(f['id']+'.json')).read_bytes());assert exported['appids']==apps;np.testing.assert_array_equal(exported['xs'],coords[:,0]);np.testing.assert_array_equal(exported['ys'],coords[:,1])
 def command(args):
  p=subprocess.run([str(a) for a in args],cwd=ROOT,text=True,capture_output=True)
  if p.returncode:raise ValueError(p.stderr[-6000:])
  return json.loads(p.stdout)
 print('Map metrics and coordinates replayed; auditing tokenizers and controls',flush=True)
 audit_path=base/'analysis/segmentation-audit.json';audit=None
 if audit_path.exists():
  try:
   candidate=json.loads(audit_path.read_bytes())
   if candidate['code_sha256']==hashlib.sha256(SEGMENT_AUDIT.encode()).hexdigest() and all(sha(p)==h for p,h in candidate['result']['inputs'].items()):audit=candidate
  except (ValueError,KeyError,OSError):pass
 if audit is None:
  segment=command([llm_python,'-c',SEGMENT_AUDIT,base,ROOT.parent/'06_review-segmentation']);save(audit_path,{'code_sha256':hashlib.sha256(SEGMENT_AUDIT.encode()).hexdigest(),'result':segment})
 else:segment=audit['result']
 token=command([embedding_python,'-c',TOKEN_AUDIT,base]);viewer=command([node,'-e',VIEWER_AUDIT,base/'report/index.html'])
 for path in [base/'embeddings/runtime.json',base/'frozen-inputs/llm-checkpoint-qwen38-27b.json']:
  r=json.loads(path.read_bytes());directory=Path(r.get('cached_checkpoint',r.get('directory','')))
  for n,item in r.get('assets',r.get('files')).items():assert sha(directory/n)==item['sha256']
 result={'status':'verified','manifest_sha256':sha(base/'report/manifest.json'),'games':len(apps),'review_sources':len(cases),'embedding_inputs':len(ep['documents']),'profile_draws':len(data['original']),
  'umap_fits_replayed':len(data['frames']) if replay_umap else 0,'map_neighbor_metrics':True,'matched_review_sampling':True,'original_space_profiles':True,'segmentation':segment,'embedding_tokens':token,'viewer':viewer}
 if coverage is not None:result['coverage_comparison']=coverage
 if evidence is not None:result['relationship_evidence']=evidence
 save(base/'report/verification.json',result);return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--node',type=Path,required=True);p.add_argument('--llm-python',type=Path,required=True);p.add_argument('--embedding-python',type=Path,required=True);p.add_argument('--skip-umap-replay',action='store_true');a=p.parse_args();r=verify(a.base.resolve(),a.node.absolute(),a.llm_python.absolute(),a.embedding_python.absolute(),not a.skip_umap_replay);print(json.dumps({k:v for k,v in r.items() if k!='segmentation'},indent=2))
