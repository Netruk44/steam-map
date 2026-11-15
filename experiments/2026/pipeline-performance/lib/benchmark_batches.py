#!/usr/bin/env python3
"""Compare experimental MLX batches without modifying production results."""
import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
from tqdm import tqdm
from common import connect,digest,dumps,file_sha,meta,save,writer


def execute(cases,active,config,fit,batch_size,schedule):
    from llm_constraints import candidates
    from moe_target_math import prediction,target_retry
    if config['target_mode']!='global':
        raise ValueError('This bounded benchmark currently requires the global target')
    targets={c['id']:prediction(fit,0,len(candidates(c['text'],'punctuation-lines')),'global') for c in cases}
    values={c['id']:{} for c in cases}; timing={'greedy_seconds':0.,'retry_seconds':0.,'model_jobs':0}
    def call(jobs,phase):
        start=time.perf_counter()
        if hasattr(active,'generate_jobs'):
            rows=active.generate_jobs(jobs)
        else:
            rows=[]
            for j in jobs:
                if candidates(j['case']['text'],'punctuation-lines'):
                    rows.append(active(j['case'],j['temperature'],j['seed']))
                else:
                    rows.append({'offsets':[],'seconds':0.,'derivation':'No candidates'})
        timing[phase+'_seconds']+=time.perf_counter()-start
        timing['model_jobs']+=sum('raw_response' in r for r in rows)
        for job,row in zip(jobs,rows):values[job['case']['id']][job['name']]=row
    def flush(jobs,phase):
        for offset in range(0,len(jobs),batch_size):call(jobs[offset:offset+batch_size],phase)
    def retries(group):
        jobs=[]
        for case in group:
            expected=targets[case['id']]['expected_cuts']
            if abs(len(values[case['id']]['greedy']['offsets'])-expected)>max(config['absolute_tolerance'],config['relative_tolerance']*expected):
                jobs.extend({'case':case,'name':f'retry-{seed}','temperature':.7,'seed':seed} for seed in range(config['retry_budget']))
        return jobs
    start=time.perf_counter();pending=[]
    with tqdm(total=len(cases),desc=f'{schedule} B={batch_size}',smoothing=0) as bar:
        for offset in range(0,len(cases),batch_size):
            group=cases[offset:offset+batch_size]
            flush([{'case':c,'name':'greedy','temperature':0.,'seed':0} for c in group],'greedy')
            jobs=retries(group)
            if schedule=='inline':flush(jobs,'retry')
            else:pending.extend(jobs)
            bar.update(len(group))
        if pending:
            for offset in tqdm(range(0,len(pending),batch_size),desc='Deferred retries',smoothing=0):
                call(pending[offset:offset+batch_size],'retry')
    rows=[]
    for c in cases:
        decision=target_retry(values[c['id']],targets[c['id']],[f'retry-{s}' for s in range(config['retry_budget'])],
            budget=config['retry_budget'],relative_tolerance=config['relative_tolerance'],
            absolute_tolerance=config['absolute_tolerance'],require_within_band=True)
        rows.append({'id':c['id'],'attempts':values[c['id']],'decision':decision})
    elapsed=time.perf_counter()-start
    return {'rows':rows,'seconds':elapsed,'reviews_per_second':len(cases)/elapsed,**timing}


def compare(ref,rows):
    byid={r['id']:r for r in ref};differences=[];greedy=attempts=selected=0;total_attempts=0
    for row in rows:
        before=byid[row['id']]
        greedy_same=row['attempts']['greedy']['offsets']==before['attempts']['greedy']['offsets']
        decision_same=all(row['decision'][k]==before['decision'][k] for k in ['offsets','selected_condition','still_flagged','triggered'])
        same_attempts=set(row['attempts'])==set(before['attempts']) and all(
            value.get('raw_response')==before['attempts'].get(name,{}).get('raw_response') for name,value in row['attempts'].items())
        greedy+=greedy_same;selected+=decision_same;attempts+=same_attempts;total_attempts+=len(row['attempts'])
        if not same_attempts or not decision_same:
            differences.append({'id':row['id'],'greedy_exact':greedy_same,'selected_decision_exact':decision_same,
                'baseline_offsets':before['decision']['offsets'],'batch_offsets':row['decision']['offsets'],
                'baseline_selected':before['decision']['selected_condition'],'batch_selected':row['decision']['selected_condition'],
                'baseline_still_flagged':before['decision']['still_flagged'],'batch_still_flagged':row['decision']['still_flagged']})
    return {'reviews':len(rows),'greedy_exact_reviews':greedy,'all_attempts_exact_reviews':attempts,
        'selected_decisions_exact_reviews':selected,'attempts':total_attempts,'differences':differences}


def benchmark(args):
    from inference import Generator,load_backend
    from fast_inference import ExecutionGenerator
    from batch_inference import BatchGenerator
    run,panel_path,output=args.run.resolve(),args.panel.resolve(),args.output.resolve()
    if output.exists():raise ValueError('Use a new output directory')
    panel=json.loads(panel_path.read_text());cases=panel['cases']
    with writer(run),connect(run,readonly=True) as db:
        for case in cases:
            row=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(case['id'],)).fetchone()
            if row is None or row['sha']!=case['sha'] or digest(case['text'])!=case['sha']:raise ValueError('Stale source: '+case['id'])
        config=meta(db,'segmentation_config')
        output.mkdir(parents=True);(output/'implementation').mkdir()
        for name in ['benchmark_batches.py','batch_inference.py','inference.py','fast_inference.py']:
            shutil.copyfile(Path(__file__).with_name(name),output/'implementation'/name)
        before={'attempts':db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],
                'segments':db.execute('SELECT COUNT(*) FROM segments').fetchone()[0]}
        engine=load_backend(run,json.loads((run/'assets/config/moe-checkpoint.json').read_text()),config['memory_gib'])
        generator=Generator(run,engine)
        sys.path.insert(0,str(run/'assets/vendor'))
        fit=json.loads((run/'assets/config/calibration.json').read_text())['fit']
        from llm_constraints import candidates,marked_source
        lengths={}
        if args.order=='length':
            for c in cases:
                user=generator.templates['ids'].replace('__MARKED_SOURCE__',marked_source(c['text'],candidates(c['text'],'punctuation-lines')))
                lengths[c['id']]=len(engine.prompt(generator.templates['system'],user,generator.demo,'ids')[1])
        variants=[('cached',1,'inline')]+[(f'batch-{b}-{schedule}',b,schedule) for schedule in args.schedules for b in args.batch_sizes]
        manifest={'status':'running','panel_sha256':file_sha(panel_path),'pipeline_rows_written':0,
            'source_counts_before':before,'recipe':config,'trials':[],
            'software':{n:importlib.metadata.version(n) for n in ['mlx','mlx-lm','transformers']},
            'comparison_control':'Current prefix-retry decoder; batches may change floating-point results',
            'order':args.order,'prefill_mode':args.prefill,'batch_sizes':args.batch_sizes,
            'implementation_sha256':{n:file_sha(output/'implementation'/n) for n in ['benchmark_batches.py','batch_inference.py','inference.py','fast_inference.py']}}
        reference={};warm=[c for c in cases if len(c['text'])>250][:max(args.batch_sizes)]
        for repeat in range(args.repeats):
            for name,batch_size,schedule in (variants if repeat%2==0 else list(reversed(variants))):
                active=(ExecutionGenerator(generator,'prefix-retry') if name=='cached' else BatchGenerator(generator,run,batch_size,args.prefill))
                if name=='cached':active(warm[0],0.,0)
                else:active.generate_jobs([{'case':c,'temperature':0.,'seed':0} for c in warm[:batch_size]])
                engine.mx.synchronize()
                trial={'mode':name,'repeat':repeat,'groups':{},'comparisons':{}}
                for group in ['uniform','long','retry']:
                    subset=[c for c in cases if group in c['groups']]
                    if name!='cached' and args.order=='length':subset.sort(key=lambda c:(lengths[c['id']],c['id']))
                    result=execute(subset,active,config,fit,batch_size,schedule)
                    save(output/f'{name}-{repeat+1}-{group}.json',result)
                    if name=='cached' and group not in reference:reference[group]=result['rows']
                    trial['groups'][group]={k:v for k,v in result.items() if k!='rows'}
                    trial['groups'][group]['reviews']=len(subset)
                    if group in reference:trial['comparisons'][group]=compare(reference[group],result['rows'])
                engine.mx.synchronize();gc.collect();engine.mx.clear_cache()
                trial['active_mlx_bytes']=engine.mx.get_active_memory()
                if hasattr(active,'cache_bytes'):trial['retained_prompt_bytes']=active.cache_bytes()
                manifest['trials'].append(trial);save(output/'manifest.json',manifest)
                print(dumps({'mode':name,'repeat':repeat,'groups':trial['groups'],'agreement':{g:c['selected_decisions_exact_reviews'] for g,c in trial['comparisons'].items()}}),flush=True)
                del active;engine.generate=engine._baseline_generate;gc.collect();engine.mx.clear_cache()
        manifest['soak']=[]
        if args.soak_passes:
            active=BatchGenerator(generator,run,max(args.batch_sizes),args.prefill);soak_ref=None
            for index in range(args.soak_passes):
                result=execute(cases,active,config,fit,active.batch_size,'deferred')
                engine.mx.synchronize();gc.collect();engine.mx.clear_cache()
                if soak_ref is None:soak_ref=result['rows']
                manifest['soak'].append({'pass':index,'seconds':result['seconds'],'active_mlx_bytes':engine.mx.get_active_memory(),
                    'retained_prompt_bytes':active.cache_bytes(),'prompt_entries':len(active.prompts),
                    'self_agreement':compare(soak_ref,result['rows'])})
                save(output/'manifest.json',manifest)
        after={'attempts':db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],
               'segments':db.execute('SELECT COUNT(*) FROM segments').fetchone()[0]}
        assert before==after
        manifest.update(status='complete',source_counts_after=after)
        save(output/'manifest.json',manifest)
        print(dumps({'status':'complete','source_counts_unchanged':before==after}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-sizes',nargs='+',type=int,choices=[1,2,4,8,16],default=[1,2,4,8])
    p.add_argument('--schedules',nargs='+',choices=['inline','deferred'],default=['inline','deferred'])
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--soak-passes',type=int,default=3)
    p.add_argument('--order',choices=['source','length'],default='source',help='Length ordering is bounded within each panel group')
    p.add_argument('--prefill',choices=['batched','sequential'],default='batched')
    a=p.parse_args()
    if a.repeats<1 or a.soak_passes<0:p.error('Use positive repeats and nonnegative soak passes')
    benchmark(a)
