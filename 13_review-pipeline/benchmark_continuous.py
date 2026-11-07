#!/usr/bin/env python3
"""Matched static/continuous tests, with phase and decoder-fill measurements."""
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
from benchmark_batches import execute,compare


VARIANTS={
    'static8':{'static':8},'static16':{'static':16},
    'refill8':{'concurrency':8,'refill_min':4,'retry_min':4},
    'eager8':{'concurrency':8,'refill_min':1,'retry_min':1},
    'refill16':{'concurrency':16,'prefill_size':8,'refill_min':4,'retry_min':8},
    'async8':{'concurrency':8,'refill_min':4,'retry_min':4,'async_forward':True},
    'individual8':{'concurrency':8,'refill_min':4,'retry_min':4,'snapshot_eval':'individual'},
    'prefill512':{'concurrency':16,'prefill_size':8,'refill_min':4,'retry_min':8,'prefill_step':512},
    'prefill1024':{'concurrency':16,'prefill_size':8,'refill_min':4,'retry_min':8,'prefill_step':1024},
    'async1024':{'concurrency':16,'prefill_size':8,'refill_min':4,'retry_min':8,'prefill_step':1024,'async_forward':True},
    'static8_1024':{'static':8,'options':{'prefill_step':1024}},
    'static8_async1024':{'static':8,'options':{'prefill_step':1024,'async_forward':True,'snapshot_eval':'group'}},
}


def bounded_order(cases,lengths,lookahead):
    if lookahead<1:raise ValueError('Positive lookahead required')
    return [c for start in range(0,len(cases),lookahead) for c in sorted(cases[start:start+lookahead],key=lambda c:(lengths[c['id']],c['id']))]


def benchmark(args):
    from inference import Generator,load_backend
    from batch_inference import BatchGenerator
    from continuous_inference import ContinuousGenerator
    run,panel_path,output=args.run.resolve(),args.panel.resolve(),args.output.resolve()
    if output.exists():raise ValueError('Use a new output directory')
    panel=json.loads(panel_path.read_text());cases=panel['cases']
    with writer(run),connect(run,readonly=True) as db:
        for case in cases:
            r=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(case['id'],)).fetchone()
            if r is None or r['sha']!=case['sha'] or digest(case['text'])!=case['sha']:raise ValueError('Stale source '+case['id'])
        counts=lambda:{'attempts':db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],'segments':db.execute('SELECT COUNT(*) FROM segments').fetchone()[0]}
        before=counts();config=meta(db,'segmentation_config')
        output.mkdir(parents=True);(output/'implementation').mkdir()
        files=['benchmark_continuous.py','continuous_inference.py','benchmark_batches.py','batch_inference.py','inference.py','fast_inference.py']
        for name in files:shutil.copyfile(Path(__file__).with_name(name),output/'implementation'/name)
        engine=load_backend(run,json.loads((run/'assets/config/moe-checkpoint.json').read_text()),config['memory_gib'])
        generator=Generator(run,engine);sys.path.insert(0,str(run/'assets/vendor'))
        from llm_constraints import candidates,marked_source
        fit=json.loads((run/'assets/config/calibration.json').read_text())['fit']
        lengths={}
        for case in cases:
            user=generator.templates['ids'].replace('__MARKED_SOURCE__',marked_source(case['text'],candidates(case['text'],'punctuation-lines')))
            lengths[case['id']]=len(engine.prompt(generator.templates['system'],user,generator.demo,'ids')[1])
        groups={g:bounded_order([c for c in cases if g in c['groups']],lengths,args.lookahead) for g in ['uniform','long','retry']}
        groups={g:s for g,s in groups.items() if s}
        manifest={'status':'running','panel_sha256':file_sha(panel_path),'source_counts_before':before,
            'pipeline_rows_written':0,'config':config,'variants':{v:VARIANTS[v] for v in args.variants},'trials':[],
            'lookahead':args.lookahead,
            'software':{n:importlib.metadata.version(n) for n in ['mlx','mlx-lm','transformers']},
            'implementation_sha256':{n:file_sha(output/'implementation'/n) for n in files},
            'timing_note':'Phase wall timers include waits for queued GPU work and are not exclusive kernel time'}
        save(output/'manifest.json',manifest);reference={}
        def make(name):
            options=VARIANTS[name]
            return BatchGenerator(generator,run,options['static'],**options.get('options',{})) if 'static' in options else ContinuousGenerator(generator,run,**options)
        def perform(name,active,subset):
            if name.startswith('static'):return execute(subset,active,config,fit,active.batch_size,'inline')
            with tqdm(total=len(subset),desc=name,smoothing=0) as bar:
                def update(n):
                    if n>bar.n:bar.update(n-bar.n)
                result=active.execute(subset,config,fit,update)
                bar.update(len(subset)-bar.n)
                return result
        warm=[c for c in cases if len(c['text'])>250 and candidates(c['text'],'punctuation-lines')][:16]
        for repeat in range(args.repeats):
            for name in (args.variants if repeat%2==0 else list(reversed(args.variants))):
                active=make(name);tick=time.perf_counter()
                if name.startswith('static'):active.generate_jobs([{'case':c,'temperature':0.,'seed':0} for c in warm[:active.batch_size]])
                else:active.execute(warm[:active.concurrency],config,fit)
                engine.mx.synchronize();startup=time.perf_counter()-tick
                trial={'mode':name,'repeat':repeat,'warmup_seconds':startup,'groups':{},'comparisons':{}}
                for group,subset in groups.items():
                    result=perform(name,active,subset)
                    save(output/f'{name}-{repeat+1}-{group}.json',result)
                    if name=='static8' and group not in reference:reference[group]=result['rows']
                    trial['groups'][group]={k:v for k,v in result.items() if k not in ['rows','execution']};trial['groups'][group]['reviews']=len(subset)
                    trial['comparisons'][group]=compare(reference[group],result['rows'])
                engine.mx.synchronize();gc.collect();engine.mx.clear_cache()
                trial['active_mlx_bytes']=engine.mx.get_active_memory()
                manifest['trials'].append(trial);save(output/'manifest.json',manifest)
                print(dumps({'mode':name,'repeat':repeat,'groups':{g:round(r['reviews_per_second'],3) for g,r in trial['groups'].items()},
                             'active_mlx_bytes':trial['active_mlx_bytes']}),flush=True)
                del active;engine.generate=engine._baseline_generate;gc.collect();engine.mx.clear_cache()
        manifest['soak']=[]
        if args.soak_passes:
            active=make(args.soak_variant);soak_ref=None
            subset=bounded_order(cases,lengths,args.lookahead)
            for index in range(args.soak_passes):
                result=perform(args.soak_variant,active,subset)
                if soak_ref is None:soak_ref=result['rows']
                engine.mx.synchronize();gc.collect();engine.mx.clear_cache()
                manifest['soak'].append({'pass':index,'mode':args.soak_variant,'seconds':result['seconds'],
                    'stats':result.get('stats'),'active_mlx_bytes':engine.mx.get_active_memory(),'self_agreement':compare(soak_ref,result['rows'])})
                save(output/'manifest.json',manifest)
        after=counts();assert after==before
        manifest.update(status='complete',source_counts_after=after)
        save(output/'manifest.json',manifest)
        print(dumps({'status':'complete','production_counts_unchanged':True}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=['static8','static16','refill8','eager8','refill16','async8'])
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--soak-passes',type=int,default=3)
    p.add_argument('--soak-variant',choices=list(VARIANTS),default='refill16')
    p.add_argument('--lookahead',type=int,default=128)
    a=p.parse_args()
    if a.variants[0]!='static8' or a.repeats<1 or a.soak_passes<0 or a.lookahead<1:p.error('Start with static8; use positive repeats/lookahead and nonnegative soak passes')
    benchmark(a)
