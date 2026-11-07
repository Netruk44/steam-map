#!/usr/bin/env python3
"""Freeze a broader game cohort and matched review IDs before new inference or projection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys

ROOT=Path(__file__).resolve().parent; REPO=ROOT.parent; SEG=REPO/'06_review-segmentation'
sys.path.insert(0,str(ROOT/'experiments'))
from bounded_map_cohort import FAMILIES,ANCHORS,APPIDS,UMAP_SETTINGS,UMAP_SEEDS,MAP_BOOTSTRAPS,REPEATS,SAMPLING_SEED

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)

TOKEN_PREFLIGHT=r'''
import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from embed_split_reviews import load_model_class,save
b=Path(sys.argv[1]);old=json.loads((Path(sys.argv[2])/'outputs/profile-stability-v1/embeddings/plan.json').read_bytes());i=old['model']
m=load_model_class(b/'frozen-inputs/qwen3_model.py')(model_name=i['model_name'],revision=i['resolved_revision'],max_length=8192,local_files_only=True,load_weights=False)
assert m.get_provenance()==i
population=json.loads((b/'population.json').read_bytes());rows={}
for c in population['cases']:
 rows[c['id']]={'content_tokens':len(m.tokenize_content(c['text'])),'input_tokens':m.count_document_tokens(old['template_text'].replace('{content}',c['text']))}
save(b/'token-preflight.json',{'model':i,'template_text':old['template_text'],'rows':rows})
'''

def prepare(output,db,limit,population_from=None,reuse_from=None):
 if output.exists():raise FileExistsError(output)
 output.mkdir(parents=True);frozen=output/'frozen-inputs';frozen.mkdir()
 old=SEG/'outputs/profile-stability-v1';oldplan=json.loads((old/'plan.json').read_bytes())
 names=['llm_segment_reviews.py','llm_constraints.py','llm_demonstrations.py','llm-checkpoint-qwen38-27b.json','templates/llm-section-system.txt','templates/llm-section-copy.txt','templates/llm-section-ids.txt','examples/llm-sections-v1.json']
 for n in names:
  source=old/'frozen-inputs'/n
  if sha(source)!=oldplan['frozen_files'][n]:raise ValueError('Historical prompt/segmenter changed')
  dest=frozen/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
 for n,source in [('qwen3_model.py',old/'embeddings/implementation/qwen3_model.py'),('embed_split_reviews.py',old/'embeddings/implementation/embed_split_reviews.py'),('run_bounded_segments.py',ROOT/'run_bounded_segments.py'),('prepare_bounded_map.py',Path(__file__)),('bounded_map_cohort.py',ROOT/'experiments/bounded_map_cohort.py')]:
  (frozen/n).write_bytes(source.read_bytes())
 if population_from is not None:
  population=json.loads(population_from.read_bytes())
  if {g['appid'] for g in population['games']}!=set(APPIDS):raise ValueError('Replay population must have the same game membership')
  games=population['games'];cases=population['cases'];db=Path(population['database'])
  save(output/'population.json',{**population,'replayed_from':str(population_from),'replayed_sha256':sha(population_from)})
 else:
  conn=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True);conn.execute('PRAGMA query_only=ON');conn.execute('BEGIN')
  before={'bytes':db.stat().st_size,'mtime_ns':db.stat().st_mtime_ns};titles=dict(conn.execute('SELECT appid,name FROM gamelist'))
  cases=[];games=[]
  for app in APPIDS:
   raw=list(conn.execute('SELECT recommendationid,review FROM appreviews WHERE appid=? ORDER BY recommendationid',(app,)))
   reviews={}
   for rid,text in raw:
    rid=int(rid);text=text or ''
    if rid in reviews and reviews[rid]!=text:raise ValueError('Ambiguous source versions for review '+str(rid))
    reviews[rid]=text
   families=[k for k,v in FAMILIES.items() if app in v['games']]
   game={'appid':app,'title':titles[app],'anchor':app in ANCHORS,'families':families,'raw_rows':len(raw),'unique_review_ids':len(reviews)}
   games.append(game)
   for rid,text in sorted(reviews.items()):
    if not text.strip():continue
    cases.append({'id':f'{app}-{rid}','appid':app,'review_id':rid,'title':titles[app],'text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest()})
  conn.rollback();conn.close();save(output/'population.json',{'games':games,'cases':cases,'database':str(db),'identity_before':before,'scope':'Read-only SQLite snapshot; uniform eligible IDs within stored population, not all Steam reviews'})
 env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
 subprocess.run([str(REPO/'02_embeddingdataset/.venv/bin/python'),'-c',TOKEN_PREFLIGHT,str(output),str(SEG)],env=env,check=True)
 counts=json.loads((output/'token-preflight.json').read_bytes());selected=[];excluded=[]
 for g in games:
  population=[c for c in cases if c['appid']==g['appid']];eligible=[]
  for c in population:
   t=counts['rows'][c['id']]
   if t['input_tokens']>8192 or t['content_tokens']<=0:
    excluded.append({'case_id':c['id'],'reason':'whole_review_exceeds_embedding_context' if t['input_tokens']>8192 else 'zero_content_tokens',**t});continue
   eligible.append(dict(c,source_text_tokens=t['content_tokens'],selection_role='uniform_map_primary'))
  state=int.from_bytes(hashlib.sha256(f'{SAMPLING_SEED}:primary:{g["appid"]}'.encode()).digest(),'big');random.Random(state).shuffle(eligible)
  chosen=eligible if limit==0 else eligible[:limit]
  if len(chosen)<2:raise ValueError('Insufficient eligible sources for '+g['title'])
  g.update(nonempty_reviews=len(population),eligible_reviews=len(eligible),selected_reviews=len(chosen),insufficient_for_target=(limit>0 and len(eligible)<limit),ordered_case_ids=[c['id'] for c in chosen])
  selected.extend(chosen)
 selected.sort(key=lambda c:(c['appid'],c['review_id']))
 panel={'kind':'bounded_map_matched_reviews','seed':SAMPLING_SEED,'source_snapshot':str(output/'population.json'),'source_snapshot_sha256':sha(output/'population.json'),'cases':selected}
 save(output/'cohort.json',{'games':games,'families':FAMILIES,'anchors':ANCHORS,'excluded_reviews':excluded,'scope':'Families are predeclared selection aids, not relevance labels. All review IDs, including repeated text from distinct reviews, have equal sampling probability.'})
 save(output/'panel.json',panel)
 # Preflight the exact native segmentation prompt, without loading weights.
 sys.path.insert(0,str(frozen))
 from transformers import AutoTokenizer
 from llm_constraints import candidates,marked_source
 from llm_demonstrations import load_demonstrations,messages
 ck=json.loads((frozen/'llm-checkpoint-qwen38-27b.json').read_bytes());tok=AutoTokenizer.from_pretrained(ck['directory'],local_files_only=True);tok.backend_tokenizer.normalizer=None
 templates={n:(frozen/f'templates/llm-section-{n}.txt').read_text() for n in ['system','copy','ids']};demo=load_demonstrations(frozen/'examples/llm-sections-v1.json',1,'punctuation-lines',templates,panel)
 maximum=0
 for c in selected:
  encoded=tok.encode(c['text'],add_special_tokens=False)
  if tok.decode(encoded,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=c['text']:raise ValueError('Source tokenizer is not lossless')
  user=templates['ids'].replace('__MARKED_SOURCE__',marked_source(c['text'],candidates(c['text'],'punctuation-lines')))
  prompt=tok.apply_chat_template(messages(templates['system'],user,demo,'ids'),tokenize=False,add_generation_prompt=True,enable_thinking=False)
  reserved=len(tok.encode(prompt,add_special_tokens=False))+16384;maximum=max(maximum,reserved)
  if reserved>131072:raise ValueError('Native segmentation context exceeded')
 paths=[]
 for g in games:
  ids=g['ordered_case_ids']
  for repeat in range(REPEATS):
   state=int.from_bytes(hashlib.sha256(f'{SAMPLING_SEED}:bootstrap:{g["appid"]}:{repeat}'.encode()).digest(),'big')
   paths.append({'appid':g['appid'],'repeat':repeat,'case_ids':random.Random(state).choices(ids,k=len(ids))})
 save(output/'sampling-paths.json',paths)
 cache_seg=(reuse_from/'segmentation/results.json') if reuse_from else old/'cheap/results.json'
 cache_emb=(reuse_from/'embeddings') if reuse_from else old/'embeddings'
 if json.loads(cache_seg.read_bytes())['status']!='complete' or json.loads((cache_emb/'plan.json').read_bytes())['status']!='complete':raise ValueError('Cache reuse requires a completed run')
 plan={'kind':'bounded_map_comparison','status':'prepared','database':str(db),'reviews_per_game':limit,'seed':SAMPLING_SEED,'repeats':REPEATS,
  'umap':UMAP_SETTINGS,'umap_seeds':UMAP_SEEDS,'map_bootstraps':MAP_BOOTSTRAPS,'neighborhood_sizes':[5,10],
  'representations':['whole_review_equal_mean','token_sections_equal_review_mean'],'thinking':False,
  'memory_policy':'CPU and GPU share the same 96 GiB unified pool. Embedding/segmentation use Metal; UMAP and numerical analysis use their native CPU implementations. No CPU fallback for memory pressure.',
  'preflight_max_segmentation_reserved_tokens':maximum,'reuse_segmentation':str(cache_seg),'reuse_embeddings':str(cache_emb),
  'files':{n:sha(output/n) for n in ['population.json','cohort.json','panel.json','token-preflight.json','sampling-paths.json']},
  'frozen_files':{str(p.relative_to(frozen)):sha(p) for p in frozen.rglob('*') if p.is_file()},
  'upstream_pins':{str(cache_seg):sha(cache_seg),str(cache_emb/'plan.json'):sha(cache_emb/'plan.json'),**({str(population_from):sha(population_from)} if population_from else {})},
  'projection_policy':'Exact original cosine distances, no PCA. Each representation fitted separately with matched settings and all predeclared seeds. Coordinates and axes are not directly compared; Euclidean map neighbors evaluated against each representation original cosine neighbors.'}
 save(output/'plan.json',plan)
 print(json.dumps({'games':len(games),'reviews':len(selected),'excluded':len(excluded),'insufficient':[g['title'] for g in games if g['insufficient_for_target']]},indent=2))
 return plan

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--db',type=Path,default=REPO/'datasets/qwen3-4b/embedded.db');p.add_argument('--reuse-from',type=Path,help='Completed bounded-map run providing compatible segmentation/vector caches');p.add_argument('--population-from',type=Path,help='Replay the initial stored population instead of reading a refreshed database');p.add_argument('--reviews-per-game',type=int,default=50,help='0 means all eligible stored reviews');a=p.parse_args()
 if a.reviews_per_game<0:p.error('Use a nonnegative source count')
 prepare(a.output.resolve(),a.db.resolve(),a.reviews_per_game,a.population_from.resolve() if a.population_from else None,a.reuse_from.resolve() if a.reuse_from else None)
