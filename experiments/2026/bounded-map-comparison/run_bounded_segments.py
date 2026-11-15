#!/usr/bin/env python3
"""Resumable non-thinking segmentation; exact compatible saved partitions may be reused."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace


def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(base):
 plan=json.loads((base/'plan.json').read_bytes());frozen=base/'frozen-inputs'
 for n,h in plan['files'].items():
  if sha(base/n)!=h:raise ValueError('Frozen source changed')
 for n,h in plan['frozen_files'].items():
  if sha(frozen/n)!=h:raise ValueError('Frozen implementation changed')
 sys.path.insert(0,str(frozen));sys.path.insert(1,str(base.parent.parent.parent/'06_review-segmentation'))
 from llm_segment_reviews import Engine,segment
 from llm_constraints import candidates,marked_source,safe_token_offsets
 from llm_demonstrations import load_demonstrations,validate_tokenization
 from report_llm_reviews import validate_result
 panel=json.loads((base/'panel.json').read_bytes());checkpoint=json.loads((frozen/'llm-checkpoint-qwen38-27b.json').read_bytes())
 templates={n:(frozen/f'templates/llm-section-{n}.txt').read_text() for n in ['system','copy','ids']};demo=load_demonstrations(frozen/'examples/llm-sections-v1.json',1,'punctuation-lines',templates,panel)
 config={'enable_thinking':False,'max_context':131072,'max_id_tokens':16384,'memory_limit_gib':72,'candidate_policy':'punctuation-lines','seed':0,'temperature':0,'prefill_step':256}
 output=base/'segmentation';names=['run_bounded_segments.py','llm_segment_reviews.py','llm_constraints.py','llm_demonstrations.py'];impl={n:sha(frozen/n) for n in names};impl['llm-examples.json']=sha(frozen/'examples/llm-sections-v1.json')
 identity={'panel_path':str(base/'panel.json'),'panel_sha256':sha(base/'panel.json'),'selected_case_ids':[c['id'] for c in panel['cases']],
  'checkpoint':checkpoint,'configuration':config,'methods':['ids'],'shots':1,'demonstrations':demo,'templates':{n:{'text':t,'sha256':hashlib.sha256(t.encode()).hexdigest()} for n,t in templates.items()},
  'python':platform.python_version(),'software':{n:importlib.metadata.version(n) for n in ['mlx','mlx-lm','transformers','tokenizers']},'implementation_sha256':impl}
 if output.exists():
  record=json.loads((output/'results.json').read_bytes())
  for k,v in identity.items():
   if record[k]!=v:raise ValueError('Resume identity changed: '+k)
 else:
  (output/'implementation').mkdir(parents=True)
  for n in names:(output/'implementation'/n).write_bytes((frozen/n).read_bytes())
  (output/'implementation/llm-examples.json').write_bytes((frozen/'examples/llm-sections-v1.json').read_bytes())
  record={'kind':'bounded_map_non_thinking_segmentation','status':'running',**identity,'cases':[]};save(output/'results.json',record)
 oldpath=Path(plan['reuse_segmentation'])
 if sha(oldpath)!=plan['upstream_pins'][str(oldpath)]:raise ValueError('Reuse source changed')
 old=json.loads(oldpath.read_bytes());oldrows={c['id']:c for c in old['cases']}
 for n in ['llm_segment_reviews.py','llm_constraints.py','llm_demonstrations.py']:
  if old['implementation_sha256'][n]!=impl[n]:raise ValueError('Old segmenter differs')
 if old['templates']!=identity['templates'] or old['checkpoint']!=checkpoint or old['shots']!=1 or old['configuration']['enable_thinking']:raise ValueError('Incompatible segmentation cache')
 for n,item in checkpoint['files'].items():
  if sha(Path(checkpoint['directory'])/n)!=item['sha256']:raise ValueError('Checkpoint differs')
 engine=Engine(checkpoint,72);record['device']=engine.mx.device_info();record['tokenizer_runtime_policy']=engine.tokenizer_policy
 validate_tokenization(demo,engine.tokenizer,engine.decode,safe_token_offsets);settings=SimpleNamespace(**config);existing={r['id'] for r in record['cases']}
 try:
  for i,case in enumerate(panel['cases']):
   if case['id'] in existing:continue
   row={k:case[k] for k in ['id','appid','review_id','text_sha256']};previous=oldrows.get(case['id']);result=None
   if previous and previous['text_sha256']==case['text_sha256'] and previous['results']['ids']['status']=='complete':
    cached=previous['results']['ids'];user=templates['ids'].replace('__MARKED_SOURCE__',marked_source(case['text'],candidates(case['text'],'punctuation-lines')));prompt,tokens=engine.prompt(templates['system'],user,demo,'ids')
    if cached['prompt_text']==prompt and cached['prompt_token_ids']==tokens:
     validate_result(cached,case,'ids',engine.decode);result=cached;row['reuse_origin']={'file':str(oldpath),'sha256':sha(oldpath),'case_id':case['id']}
   if result is None:
    try:result=segment(engine,case['text'],'ids',settings,templates,demo)
    except Exception as exc:result={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
   row['results']={'ids':result};record['cases'].append(row);existing.add(case['id']);directory=output/'cases'/case['id']/'ids'
   save(directory/'result.json',result);save(output/'results.json',record);save(output/'progress.json',{'completed':len(existing),'total':len(panel['cases']),'case_id':case['id'],'status':result['status']})
   print(i+1,'/',len(panel['cases']),case['id'],result['status'],len(result.get('chunks',[])),'sections','reused' if 'reuse_origin' in row else 'generated',flush=True)
  record['status']='complete' if all(r['results']['ids']['status']=='complete' for r in record['cases']) else 'complete_with_failures'
 except BaseException as exc:record['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';record['error']=str(exc);raise
 finally:save(output/'results.json',record)
 return record

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();print(run(a.base.resolve())['status'])
