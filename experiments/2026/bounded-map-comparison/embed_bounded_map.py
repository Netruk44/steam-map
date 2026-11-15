#!/usr/bin/env python3
"""Matched whole/section embeddings with strict compatible-cache reuse, no source DB writes."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'06_review-segmentation'))
from embed_split_reviews import load_model_class,run,save,digest


def prepare(base):
 experiment=json.loads((base/'plan.json').read_bytes());output=base/'embeddings';frozen=base/'frozen-inputs'
 for n,h in experiment['files'].items():
  if digest(base/n)!=h:raise ValueError('Source changed')
 for n,h in experiment['frozen_files'].items():
  if digest(frozen/n)!=h:raise ValueError('Frozen generation files changed')
 record_path=base/'segmentation/results.json';record=json.loads(record_path.read_bytes());panel=json.loads((base/'panel.json').read_bytes())
 if record['status']!='complete' or record['panel_sha256']!=digest(base/'panel.json') or record['selected_case_ids']!=[c['id'] for c in panel['cases']]:raise ValueError('Requires complete matched segmentation; no membership shrinkage')
 token_plan=json.loads((base/'token-preflight.json').read_bytes());expected=token_plan['model'];template=token_plan['template_text']
 if not output.exists():
  (output/'implementation').mkdir(parents=True);(output/'vectors').mkdir()
  for n,p in [('qwen3_model.py',frozen/'qwen3_model.py'),('embed_split_reviews.py',frozen/'embed_split_reviews.py'),('embed_bounded_map.py',Path(__file__))]:(output/'implementation'/n).write_bytes(p.read_bytes())
 else:
  old=json.loads((output/'plan.json').read_bytes())
  if digest(Path(__file__))!=old['implementation_sha256']['embed_bounded_map.py']:raise ValueError('Embedding collector changed')
 model=load_model_class(output/'implementation/qwen3_model.py')(model_name=expected['model_name'],revision=expected['resolved_revision'],max_length=8192,local_files_only=True,load_weights=False)
 if model.get_provenance()!=expected:raise ValueError('Matched model recipe differs')
 rows={c['id']:c['results']['ids'] for c in record['cases']};documents={};mappings={'whole':{},'sections':{}}
 for case in panel['cases']:
  for mode in mappings:
   chunks=[{'start':0,'end':len(case['text']),'text':case['text']}] if mode=='whole' else rows[case['id']]['chunks'];position=0;parts=[]
   for index,chunk in enumerate(chunks):
    if chunk['start']!=position or chunk['text']!=case['text'][chunk['start']:chunk['end']]:raise ValueError('Source partition changed')
    position=chunk['end'];text=template.replace('{content}',chunk['text']);key=hashlib.sha256(text.encode()).hexdigest();tokens=len(model.tokenize_content(chunk['text']));count=model.count_document_tokens(text)
    if count>8192:raise ValueError('No truncation allowed')
    d={'id':key,'text':text,'content_text':chunk['text'],'content_tokens':tokens,'input_tokens':count}
    if key in documents and documents[key]!=d:raise ValueError('Input identity collision')
    documents[key]=d;parts.append({'document_id':key,'section_index':index,'start':chunk['start'],'end':position,'text':chunk['text'],'content_tokens':tokens})
   if position!=len(case['text']) or sum(p['content_tokens'] for p in parts)<=0:raise ValueError('Missing source mass')
   mappings[mode][case['id']]=parts
 impl={n:digest(output/'implementation'/n) for n in ['qwen3_model.py','embed_split_reviews.py','embed_bounded_map.py']};pins={str(base/n):h for n,h in experiment['files'].items()};pins[str(record_path)]=digest(record_path)
 oldbase=Path(experiment['reuse_embeddings']);oldpath=oldbase/'plan.json'
 if digest(oldpath)!=experiment['upstream_pins'][str(oldpath)]:raise ValueError('Saved embedding cache plan changed')
 oldplan=json.loads(oldpath.read_bytes())
 if oldplan['model']!=expected or oldplan['template_text']!=template:raise ValueError('Embedding cache recipe differs')
 olddocs={d['id']:d for d in oldplan['documents']};reused=[]
 for key,d in documents.items():
  path=output/'vectors'/(key+'.npy')
  if path.exists():continue
  if key not in olddocs:continue
  if any(olddocs[key][k]!=d[k] for k in d):raise ValueError('Old input contents differ')
  source=oldbase/'vectors'/(key+'.npy');meta=json.loads(source.with_suffix('.json').read_bytes())
  if digest(source)!=meta['vector_sha256']:raise ValueError('Old cached vector differs')
  shutil.copyfile(source,path);save(path.with_suffix('.json'),{**meta,'reuse_origin':{'file':str(source),'sha256':digest(source),'recipe_plan':str(oldpath),'recipe_plan_sha256':digest(oldpath)}});reused.append(key)
 result={'kind':'bounded_map_matched_embeddings','status':'prepared','model':expected,'template_text':template,'panel':panel,'documents':sorted(documents.values(),key=lambda d:d['id']),
  'mappings':mappings,'implementation_sha256':impl,'upstream_pins':pins,'source_recipe':{'model':expected,'template_text':template},
  'scope':'Only original review text with the fixed Game Review heading; no title/description/tags. Whole and section occurrences retain every source ID. All inference runs on MPS; CPU/GPU share unified memory.'}
 if (output/'plan.json').exists():
  previous=json.loads((output/'plan.json').read_bytes())
  for k in ['model','template_text','panel','documents','mappings','implementation_sha256','upstream_pins']:
   if previous[k]!=result[k]:raise ValueError('Resume identity changed: '+k)
 save(output/'plan.json',result);print('Prepared',len(documents),'unique inputs;',len(reused),'additional cache reuses',flush=True)
 return output

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();output=prepare(a.base.resolve());spec=importlib.util.spec_from_file_location('bounded_frozen_embedding_driver',output/'implementation/embed_split_reviews.py');driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver);print(driver.run(output,72)['status'])
