#!/usr/bin/env python3
"""Read-only bounded decoder benchmark; never writes pipeline attempts/selections."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from tqdm import tqdm
from common import connect, digest, dumps, file_sha, meta, save, writer


def prepare(run, output, seed=0, uniform=64, stress=24):
    output.mkdir(parents=True, exist_ok=False)
    with connect(run, readonly=True) as db:
        rows = [dict(r) for r in db.execute('SELECT s.review_id AS id,length(r.text) AS chars,s.outcome,s.selected FROM segments s JOIN primary_reviews r ON r.id=s.review_id WHERE s.outcome!="failed" ORDER BY s.review_id')]
        if not rows:
            raise ValueError('No completed reviews to sample')
        rng = random.Random(seed)
        ordinary = rng.sample(rows, min(uniform, len(rows)))
        selected = {r['id']: {'uniform'} for r in ordinary}
        pools = {'long': [r for r in rows if 2000 <= r['chars'] <= 8000],
                 'retry': [r for r in rows if r['outcome']=='unresolved' or r['selected']!='moe:greedy']}
        for tag, pool in pools.items():
            for r in rng.sample(pool, min(stress // 2, len(pool))):
                selected.setdefault(r['id'], set()).add(tag)
        cases = []
        for review_id, tags in selected.items():
            case = dict(db.execute('SELECT * FROM primary_reviews WHERE id=?', (review_id,)).fetchone())
            case['groups'] = sorted(tags)
            cases.append(case)
        panel = {'kind': 'bounded_segmentation_throughput', 'source_run': str(run.resolve()),
                 'source_revision': meta(db,'source_revision'), 'seed': seed, 'cases': cases,
                 'selection': 'Uniform completed primary review IDs plus separately tagged long/retry diagnostics; not a corpus-wide rate forecast'}
        save(output / 'panel.json', panel)
        print(dumps({'reviews': len(cases), 'uniform':len(ordinary), 'panel':str(output/'panel.json')}))


def run_benchmark(args):
    from inference import Generator, load_backend
    from fast_inference import ExecutionGenerator
    run, panel_path, output = args.run.resolve(), args.panel.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError('Use a new benchmark output directory')
    panel = json.loads(panel_path.read_text())
    with writer(run), connect(run, readonly=True) as db:
        for case in panel['cases']:
            row = db.execute('SELECT sha FROM primary_reviews WHERE id=?',(case['id'],)).fetchone()
            if row is None or row['sha'] != case['sha'] or digest(case['text']) != case['sha']:
                raise ValueError('Stale/unknown benchmark source: ' + case['id'])
        config = meta(db,'segmentation_config')
        output.mkdir(parents=True)
        (output/'implementation').mkdir()
        import shutil
        for name in ['benchmark_segmentation.py', 'inference.py', 'fast_inference.py']:
            shutil.copyfile(Path(__file__).with_name(name),output/'implementation'/name)
        record=json.loads((run/'assets/config/moe-checkpoint.json').read_text())
        engine=load_backend(run, record, config['memory_gib'])
        generator=Generator(run,engine)
        sys.path.insert(0,str(run/'assets/vendor'))
        from llm_constraints import candidates
        from moe_target_math import prediction,target_retry
        fit=json.loads((run/'assets/config/calibration.json').read_text())['fit']
        tokenizer=None
        if config['target_mode']=='length':
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(run/'assets/config/embedding-tokenizer',local_files_only=True)
        manifest={'status':'running','panel_sha256':file_sha(panel_path),'source_run':str(run),
                  'modes':args.modes,'repeats':args.repeats,'recipe':config,
                  'benchmark_sha256':file_sha(__file__), 'inference_sha256':file_sha(Path(__file__).with_name('inference.py')),
                  'software':{n:importlib.metadata.version(n) for n in ['mlx','mlx-lm','transformers']},
                  'pipeline_rows_written':0,'trials':[]}
        save(output/'manifest.json',manifest)
        reference={}
        warm=next(c for c in panel['cases'] if candidates(c['text'],'punctuation-lines'))
        for repeat in range(args.repeats):
            modes=args.modes if repeat%2==0 else list(reversed(args.modes))
            for mode in modes:
                start=time.perf_counter()
                active=ExecutionGenerator(generator,mode)
                active(warm,0.,0)
                engine.mx.synchronize()
                startup=time.perf_counter()-start
                rows=[]; start=time.perf_counter()
                for case in tqdm(panel['cases'],desc=f'{mode} #{repeat+1}',smoothing=0):
                    before=time.perf_counter()
                    possible=len(candidates(case['text'],'punctuation-lines'))
                    tokens=len(tokenizer.encode(case['text'],add_special_tokens=False)) if tokenizer else 0
                    target=prediction(fit,tokens,possible,config['target_mode'])
                    values={'greedy':active(case,0.,0) if possible else {'offsets':[],'seconds':0.,'derivation':'No candidates'}}
                    if abs(len(values['greedy']['offsets'])-target['expected_cuts'])>max(config['absolute_tolerance'],config['relative_tolerance']*target['expected_cuts']):
                        for seed in range(config['retry_budget']):
                            values[f'retry-{seed}']=active(case,.7,seed)
                    decision=target_retry(values,target,[f'retry-{s}' for s in range(config['retry_budget'])],
                        budget=config['retry_budget'],relative_tolerance=config['relative_tolerance'],
                        absolute_tolerance=config['absolute_tolerance'],require_within_band=True)
                    rows.append({'id':case['id'],'groups':case['groups'],'seconds':time.perf_counter()-before,
                                 'attempts':values,'decision':decision})
                engine.mx.synchronize()
                elapsed=time.perf_counter()-start
                name=f'{mode}-{repeat+1}'
                save(output/(name+'.json'),{'mode':mode,'repeat':repeat,'seconds':elapsed,'rows':rows})
                if mode=='baseline' and not reference:
                    reference={r['id']:r for r in rows}
                trial={'mode':mode,'repeat':repeat,'seconds':elapsed,'reviews_per_second':len(rows)/elapsed,
                       'startup_and_warmup_seconds':startup,'execution':active.record,
                       'groups':{tag:{'reviews':len(group),'reviews_per_second':len(group)/sum(r['seconds'] for r in group)}
                           for tag in ['uniform','long','retry'] if (group:=[r for r in rows if tag in r['groups']])},
                       'active_mlx_bytes':engine.mx.get_active_memory()}
                manifest['trials'].append(trial)
                save(output/'manifest.json',manifest)
                print(dumps(trial),flush=True)
        comparisons=[]
        for trial in manifest['trials']:
            rows=json.loads((output/f"{trial['mode']}-{trial['repeat']+1}.json").read_text())['rows']
            differences=[]
            for row in rows:
                ref=reference[row['id']]
                fields=['offsets','selected_condition','still_flagged','triggered']
                if ({k:row['decision'][k] for k in fields}!={k:ref['decision'][k] for k in fields}
                    or {k:v['raw_response'] for k,v in row['attempts'].items() if 'raw_response' in v}
                    !={k:v['raw_response'] for k,v in ref['attempts'].items() if 'raw_response' in v}):
                    differences.append(row['id'])
            comparisons.append({'mode':trial['mode'],'repeat':trial['repeat'],'differing_review_ids':differences,'exact_agreement':not differences})
        manifest.update(status='complete',comparisons=comparisons)
        save(output/'manifest.json',manifest)
        print(dumps({'comparisons':comparisons}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare'); prep.add_argument('--run',type=Path,required=True); prep.add_argument('--output',type=Path,required=True)
    prep.add_argument('--seed',type=int,default=0);prep.add_argument('--uniform',type=int,default=64);prep.add_argument('--stress',type=int,default=24)
    bench=sub.add_parser('run');bench.add_argument('--run',type=Path,required=True);bench.add_argument('--panel',type=Path,required=True)
    bench.add_argument('--output',type=Path,required=True);bench.add_argument('--modes',nargs='+',choices=['baseline','prefix','prefix-retry'],default=['baseline','prefix','prefix-retry'])
    bench.add_argument('--repeats',type=int,default=2)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.run,a.output,a.seed,a.uniform,a.stress)
    else:
        if a.modes[0]!='baseline' or a.repeats<1: p.error('Start with baseline and use positive repeats')
        run_benchmark(a)
