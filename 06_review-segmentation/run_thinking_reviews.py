#!/usr/bin/env python3
"""Resumable generous-budget thinking experiment, with unmodified historical baselines."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from llm_demonstrations import DEFAULT_EXAMPLES,load_demonstrations,validate_tokenization
from llm_constraints import safe_token_offsets
from llm_segment_reviews import digest,segment
from llm_thinking import ThinkingEngine

ROOT=Path(__file__).resolve().parent


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def run(args):
    panel_path=args.panel.resolve(strict=True);panel=json.loads(panel_path.read_text());checkpoint=json.loads(args.checkpoint_record.resolve(strict=True).read_text())
    args.checkpoint_name=checkpoint['repository']
    templates={n:(ROOT/'templates'/f'llm-section-{n}.txt').read_text() for n in ('system','copy','ids')}
    demo=load_demonstrations(DEFAULT_EXAMPLES,args.shots,'punctuation-lines',templates,panel)
    cases=panel['cases']
    if args.case_id:
        cases=[c for c in cases if c['id'] in args.case_id]
        if len(args.case_id)!=len(set(args.case_id)) or {c['id'] for c in cases}!=set(args.case_id):raise ValueError('Invalid selected cases')
    output=args.output.resolve()
    configuration={'max_context':args.max_context,'max_reasoning_tokens':args.max_reasoning_tokens,'max_id_tokens':args.max_id_tokens,
        'timeout_seconds':args.timeout_seconds,'memory_limit_gib':args.memory_gib,'enable_thinking':True,'reasoning_effort':args.reasoning_effort,
        'reasoning_temperature':0,'final_temperature':0,'seed':0,'prefill_step':256,'candidate_policy':'punctuation-lines',
        'protocol':'Free native thinking until </think>, native blank-line bridge, then existing hard final mask with the same cache'}
    sources={n:ROOT/n for n in ('run_thinking_reviews.py','llm_thinking.py','llm_segment_reviews.py','llm_constraints.py','llm_demonstrations.py')}
    if demo:sources['llm-examples.json']=DEFAULT_EXAMPLES
    identity={'panel_path':str(panel_path),'panel_sha256':digest(panel_path),'selected_case_ids':[c['id'] for c in cases],
        'checkpoint':checkpoint,'configuration':configuration,'shots':args.shots,'demonstrations':demo,
        'templates':{n:{'text':t,'sha256':hashlib.sha256(t.encode()).hexdigest()} for n,t in templates.items()},
        'software':{n:importlib.metadata.version(n) for n in ('mlx','mlx-lm','transformers','tokenizers')},'python':platform.python_version(),
        'methods':args.methods,'implementation_sha256':{n:digest(p) for n,p in sources.items()}}
    if output.exists():
        if not args.resume:raise FileExistsError(output)
        record=json.loads((output/'results.json').read_text())
        for key,value in identity.items():
            if record[key]!=value:raise ValueError('Resume identity differs: '+key)
    else:
        output.mkdir(parents=True);(output/'implementation').mkdir()
        for n,p in sources.items():(output/'implementation'/n).write_bytes(p.read_bytes())
        record={'kind':'thinking_review_segmentation','status':'running',**identity,'cases':[]}
        save(output/'results.json',record)
    for n,metadata in checkpoint['files'].items():
        if digest(Path(checkpoint['directory'])/n)!=metadata['sha256']:raise ValueError('Checkpoint identity differs')
    current={}
    def progress(trace):
        save(current['path']/'trace.json',trace)
        save(output/'progress.json',{'status':trace['status'],'case_id':current['case_id'],'method':current['method'],'phase':trace['phase'],
            'reasoning_tokens':len(trace['reasoning_token_ids']),'final_tokens':len(trace['generated_steps']),'elapsed_seconds':trace['elapsed_seconds']})
    engine=ThinkingEngine(checkpoint,args.memory_gib,args,progress)
    record['device']=engine.mx.device_info();record['tokenizer_runtime_policy']=engine.tokenizer_policy
    validate_tokenization(demo,engine.tokenizer,engine.decode,safe_token_offsets)
    rows={c['id']:c for c in record['cases']};record['status']='running';save(output/'results.json',record)
    try:
        for case in cases:
            if hashlib.sha256(case['text'].encode()).hexdigest()!=case['text_sha256']:raise ValueError('Source text differs')
            if case['id'] not in rows:
                row={k:case[k] for k in ('id','appid','review_id','text_sha256')};row['results']={};record['cases'].append(row);rows[case['id']]=row
            row=rows[case['id']]
            for method in args.methods:
                if method in row['results']:continue
                directory=output/'cases'/case['id']/method;directory.mkdir(parents=True,exist_ok=True)
                if (directory/'trace.json').exists():
                    previous=json.loads((directory/'trace.json').read_text())
                    if previous['status']=='complete':raise ValueError('Completed trace missing from aggregate; inspect before resuming')
                    index=0
                    while (directory/f'interrupted-{index}.json').exists():index+=1
                    (directory/'trace.json').rename(directory/f'interrupted-{index}.json')
                current.update(path=directory,case_id=case['id'],method=method);engine.last_trace=None
                print('Starting thinking',case['id'],method,flush=True)
                try:
                    result=segment(engine,case['text'],method,args,templates,demo)
                    result['thinking']={k:v for k,v in engine.last_trace.items() if k not in ('generated_steps','reasoning_text','reasoning_token_ids')}
                    result['thinking']['trace_file']=str((directory/'trace.json').relative_to(output))
                except Exception as exc:
                    result={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
                    if engine.last_trace:result['thinking']={k:v for k,v in engine.last_trace.items() if k not in ('generated_steps','reasoning_text','reasoning_token_ids')}
                row['results'][method]=result;save(directory/'result.json',result);save(output/'results.json',record)
                print('Finished thinking',case['id'],method,result['status'],len(result.get('chunks',[])),'sections',
                    result.get('thinking',{}).get('reasoning_tokens',0),'reasoning tokens',flush=True)
        record['status']='complete' if all(v['status']=='complete' for r in record['cases'] for v in r['results'].values()) else 'complete_with_failures'
    finally:save(output/'results.json',record)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,default=ROOT/'cohorts/real-reviews-30.json');parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint-record',type=Path,default=ROOT/'llm-checkpoint.json');parser.add_argument('--shots',type=int,default=1)
    parser.add_argument('--methods',nargs='+',choices=('copy','ids'),default=['copy','ids']);parser.add_argument('--case-id',action='append')
    parser.add_argument('--max-reasoning-tokens',type=int,default=65536);parser.add_argument('--max-id-tokens',type=int,default=16384)
    parser.add_argument('--max-context',type=int,default=131072);parser.add_argument('--timeout-seconds',type=float,default=3600)
    parser.add_argument('--memory-gib',type=float,default=48);parser.add_argument('--reasoning-effort',choices=('default','low','medium','xhigh'),default='default')
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    args.candidate_policy='punctuation-lines'
    if min(args.max_reasoning_tokens,args.max_id_tokens,args.max_context,args.timeout_seconds,args.memory_gib)<=0 or args.shots<0 or len(args.methods)!=len(set(args.methods)):parser.error('Positive budgets, nonnegative shots and unique methods required')
    print(run(args))
