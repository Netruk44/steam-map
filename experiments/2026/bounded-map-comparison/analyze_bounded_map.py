#!/usr/bin/env python3
"""Original-space controls first, then matched UMAP fits and neighborhood preservation."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'));os.environ.setdefault('NUMBA_NUM_THREADS','1')
import numpy as np
from bounded_map_math import unit,cosine_distance,euclidean_distance,neighbors,overlap,review_vector,profile
from prepare_bounded_map import save,sha

MODES=['whole','sections'];LABELS={'whole':'Whole reviews · equal review mean','sections':'Token-weighted sections → equal review mean'}

def summarize(a):
 a=np.asarray(a,float)
 return {'mean':float(a.mean()),'median':float(np.median(a)),'q10':float(np.quantile(a,.1)),'q90':float(np.quantile(a,.9)),'min':float(a.min()),'max':float(a.max())}

def analyze(base):
 plan=json.loads((base/'plan.json').read_bytes());ep=json.loads((base/'embeddings/plan.json').read_bytes());cohort=json.loads((base/'cohort.json').read_bytes())
 if ep['status']!='complete':raise ValueError('Embedding generation incomplete')
 for path,h in ep['upstream_pins'].items():
  if sha(path)!=h:raise ValueError('Source changed')
 if sha(base/'embeddings/embeddings.npz')!=ep['embeddings']['sha256']:raise ValueError('Vector cache changed')
 raw=np.load(base/'embeddings/embeddings.npz',allow_pickle=False);lookup={str(k):unit(v) for k,v in zip(raw['document_ids'],raw['embeddings'])}
 games=cohort['games'];apps=[g['appid'] for g in games];cases={c['id']:c for c in ep['panel']['cases']};review_vectors={};counts=[]
 for g in games:
  cids=g['ordered_case_ids'];mode_vectors={}
  for mode in MODES:
   mode_vectors[mode]=np.stack([review_vector(np.stack([lookup[r['document_id']] for r in ep['mappings'][mode][cid]]),[r['content_tokens'] for r in ep['mappings'][mode][cid]]) for cid in cids])
  review_vectors[g['appid']]=mode_vectors
  lengths=[len(ep['mappings']['sections'][cid]) for cid in cids]
  counts.append({'appid':g['appid'],'reviews':len(cids),'sections':sum(lengths),'split_reviews':sum(n>1 for n in lengths)})
 draws=json.loads((base/'sampling-paths.json').read_bytes());drawlookup={(d['appid'],d['repeat']):d['case_ids'] for d in draws}
 groups=[{'id':'full','repeat':None}]+[{'id':f'bootstrap-{r}','repeat':r} for r in range(plan['repeats'])]
 vectors=np.empty((len(groups),2,len(games),next(iter(lookup.values())).shape[0]));distances=[];original=[]
 for di,group in enumerate(groups):
  by_mode={};dm=[]
  for mi,mode in enumerate(MODES):
   for ai,g in enumerate(games):
    draw=g['ordered_case_ids'] if group['repeat'] is None else drawlookup[(g['appid'],group['repeat'])]
    vectors[di,mi,ai]=profile(review_vectors[g['appid']][mode],g['ordered_case_ids'],draw)
   d=cosine_distance(vectors[di,mi]);dm.append(d);by_mode[mode]={'neighbors':{str(k):neighbors(d,apps,k) for k in plan['neighborhood_sizes']}}
  distances.append(dm);original.append({'id':group['id'],'repeat':group['repeat'],'modes':by_mode})
 out=base/'analysis';out.mkdir(exist_ok=True);distances=np.asarray(distances)
 np.savez_compressed(out/'original-space.npz',appids=np.asarray(apps),modes=np.asarray(MODES),group_ids=np.asarray([g['id'] for g in groups]),vectors=vectors,cosine_distances=distances)
 frequency={};stability=[];effects=[]
 for k in plan['neighborhood_sizes']:
  key=str(k);frequency[key]={}
  for mode in MODES:
   frequency[key][mode]=[{str(other):sum(other in o['modes'][mode]['neighbors'][key][ai] for o in original[1:])/plan['repeats'] for other in apps if other!=app} for ai,app in enumerate(apps)]
   overlaps=[overlap(o['modes'][mode]['neighbors'][key],original[0]['modes'][mode]['neighbors'][key]) for o in original[1:]]
   top1changes=[]
   for o in original[1:]:
    top1changes.extend(a[0]!=b[0] for a,b in zip(o['modes'][mode]['neighbors'][key],original[0]['modes'][mode]['neighbors'][key]))
   stability.append({'k':k,'mode':mode,'bootstrap_overlap_vs_full':summarize(overlaps),'top1_changed_fraction':float(np.mean(top1changes)),
     'per_game_overlap':[summarize([row[i] for row in overlaps]) for i in range(len(apps))]})
  method=[];source=[];section_source=[]
  for i,o in enumerate(original[1:]):
   method.extend(1-v for v in overlap(o['modes']['whole']['neighbors'][key],o['modes']['sections']['neighbors'][key]))
   nexto=original[1+(i+1)%plan['repeats']];source.extend(1-v for v in overlap(o['modes']['whole']['neighbors'][key],nexto['modes']['whole']['neighbors'][key]));section_source.extend(1-v for v in overlap(o['modes']['sections']['neighbors'][key],nexto['modes']['sections']['neighbors'][key]))
  effects.append({'k':k,'paired_representation_replacement':summarize(method),'between_draw_whole_replacement':summarize(source),'between_draw_section_replacement':summarize(section_source),
   'full_representation_overlap':summarize(overlap(original[0]['modes']['whole']['neighbors'][key],original[0]['modes']['sections']['neighbors'][key]))})
 pair_changes=[]
 for ai,a in enumerate(apps):
  for bi,b in enumerate(apps):
   if ai>=bi:continue
   delta=distances[1:,0,ai,bi]-distances[1:,1,ai,bi]
   pair_changes.append({'a':a,'b':b,'full_cosine_delta_sections_minus_whole':float(distances[0,0,ai,bi]-distances[0,1,ai,bi]),'bootstrap_delta':summarize(delta),
     'positive_fraction':float(np.mean(delta>0)),'whole_source_cosine_std':float(np.std(distances[1:,0,ai,bi],ddof=1))})
 # Save the original-space comparison before fitting any UMAP.
 original_data={'games':games,'modes':LABELS,'original':original,'neighbor_frequency':frequency,'source_stability':stability,'representation_effects':effects,'pair_changes':pair_changes,'review_coverage':counts,
  'scope':'All methods use identical frozen source IDs and matched whole-review bootstrap draws. Repeated reviews carry their complete section bundles. Bootstrap variation is conditional on the selected bank; original cosine rankings precede all UMAP fits. Family labels are selection aids, not relevance truth.'}
 save(out/'original-space.json',original_data);print('Original-space neighbor and resampling comparison saved',flush=True)
 import umap
 from sklearn.manifold import trustworthiness
 version={n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','umap-learn','numba','pynndescent','llvmlite']};frames=[];maps=base/'maps';maps.mkdir(exist_ok=True);projection=out/'projection-cache';projection.mkdir(exist_ok=True)
 version['python']=sys.version
 source_fp=hashlib.sha256(distances.tobytes()+json.dumps(plan['umap'],sort_keys=True).encode()+json.dumps(version,sort_keys=True).encode()+Path(__file__).read_bytes()).hexdigest()
 framegroups=[0]+[1+r for r in plan['map_bootstraps']]
 for di in framegroups:
  for seed in plan['umap_seeds']:
   for mi,mode in enumerate(MODES):
    key=f'{groups[di]["id"]}-{mode}-seed-{seed}';path=projection/(key+'.json');d=distances[di,mi].copy()
    if path.exists():
     saved=json.loads(path.read_bytes())
     if saved['source_fingerprint']!=source_fp:raise ValueError('Projection cache identity changed; use a new output/cache')
     coords=np.asarray(saved['coordinates'],float)
    else:
     start=time.perf_counter()
     with warnings.catch_warnings(record=True) as notices:
      coords=umap.UMAP(**plan['umap'],random_state=seed,transform_seed=seed).fit_transform(d)
     if coords.shape!=(len(apps),2) or not np.isfinite(coords).all():raise ValueError('Invalid UMAP projection')
     save(path,{'source_fingerprint':source_fp,'coordinates':coords.tolist(),'seconds':time.perf_counter()-start,'warnings':[str(w.message) for w in notices]})
    md=euclidean_distance(coords);metrics={};mapneighbors={}
    for k in plan['neighborhood_sizes']:
     nk=neighbors(md,apps,k);orig=original[di]['modes'][mode]['neighbors'][str(k)];retained=overlap(orig,nk)
     mapneighbors[str(k)]=nk;metrics[str(k)]={'preservation':summarize(retained),'per_game_preservation':retained,'trustworthiness':float(trustworthiness(d,coords,n_neighbors=k,metric='precomputed'))}
    frames.append({'id':key,'group':groups[di]['id'],'source_group_index':di,'seed':seed,'mode':mode,'coordinates':coords.tolist(),'neighbors':mapneighbors,'metrics':metrics})
    save(maps/(key+'.json'),{'xs':coords[:,0].tolist(),'ys':coords[:,1].tolist(),'appids':apps})
    print('Projection',len(frames),'/',len(framegroups)*len(plan['umap_seeds'])*2,key,flush=True)
 seed_stability=[];map_frequency={}
 for di in framegroups:
  group=groups[di]['id'];map_frequency[group]={}
  for mode in MODES:
   selected=[f for f in frames if f['group']==group and f['mode']==mode];map_frequency[group][mode]={}
   for k in plan['neighborhood_sizes']:
    key=str(k);overlaps=[overlap(a['neighbors'][key],b['neighbors'][key]) for i,a in enumerate(selected) for b in selected[i+1:]]
    seed_stability.append({'group':group,'mode':mode,'k':k,'between_seed_neighbor_overlap':summarize(overlaps),
      'per_game_mean_overlap':np.asarray(overlaps).mean(0).tolist(),'preservation_across_seeds':summarize([f['metrics'][key]['preservation']['mean'] for f in selected])})
    map_frequency[group][mode][key]=[{str(other):sum(other in f['neighbors'][key][ai] for f in selected)/len(selected) for other in apps if other!=app} for ai,app in enumerate(apps)]
 result={**original_data,'frames':frames,'seed_stability':seed_stability,'map_neighbor_frequency':map_frequency,
  'umap_settings':plan['umap'],'umap_seeds':plan['umap_seeds'],'projection_policy':plan['projection_policy'],'runtime':version,
  'original_scores':(1-distances).tolist(),'source_fingerprint':source_fp,
  'review_samples':{str(g['appid']):[{'id':cid,'text':cases[cid]['text'],'sections':[r['text'] for r in ep['mappings']['sections'][cid]]} for cid in g['ordered_case_ids'][:3]] for g in games}}
 save(out/'metrics.json',result);return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();analyze(a.base.resolve())
