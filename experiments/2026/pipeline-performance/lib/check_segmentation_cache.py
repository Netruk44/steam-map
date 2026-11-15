#!/usr/bin/env python3
"""Replay measured baseline attempts repeatedly against one persistent cache."""
import argparse
import gc
import json
from pathlib import Path
import time
from tqdm import tqdm
from common import connect, digest, dumps, file_sha, meta, save, writer


def check(args):
    from inference import Generator, load_backend
    from fast_inference import ExecutionGenerator
    run,panel_path=args.run.resolve(),args.panel.resolve()
    panel=json.loads(panel_path.read_text())
    baseline=json.loads((args.benchmark/'baseline-1.json').read_text())
    manifest=json.loads((args.benchmark/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['panel_sha256']!=file_sha(panel_path):
        raise ValueError('Use a completed matching benchmark')
    if args.output.exists() or args.passes<2:
        raise ValueError('Use a new output and at least two passes')
    expected={r['id']:r for r in baseline['rows']}
    with writer(run),connect(run,readonly=True) as db:
        for case in panel['cases']:
            r=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(case['id'],)).fetchone()
            if r is None or r['sha']!=case['sha'] or digest(case['text'])!=case['sha']:
                raise ValueError('Stale source: '+case['id'])
        engine=load_backend(run,json.loads((run/'assets/config/moe-checkpoint.json').read_text()),meta(db,'segmentation_config')['memory_gib'])
        active=ExecutionGenerator(Generator(run,engine),args.mode)
        result={'status':'running','passes':[],'differences':[], 'pipeline_rows_written':0,
                'panel_sha256':file_sha(panel_path),'execution':active.record,'check_sha256':file_sha(__file__)}
        for pass_index in range(args.passes):
            start=time.perf_counter();attempts=0
            for case in tqdm(panel['cases'],desc=f'Cache reuse #{pass_index+1}',smoothing=0):
                for name,ref in expected[case['id']]['attempts'].items():
                    if 'raw_response' not in ref:
                        continue
                    temp,seed=(0.,0) if name=='greedy' else (.7,int(name.split('-')[1]))
                    row=active(case,temp,seed)
                    attempts+=1
                    if row['raw_response']!=ref['raw_response'] or row['offsets']!=ref['offsets']:
                        result['differences'].append({'pass':pass_index,'id':case['id'],'attempt':name,
                                                      'expected':ref['raw_response'],'actual':row['raw_response']})
            engine.mx.synchronize();gc.collect();engine.mx.clear_cache()
            result['passes'].append({'pass':pass_index,'seconds':time.perf_counter()-start,'model_attempts':attempts,
                'active_mlx_bytes':engine.mx.get_active_memory(),
                'prefix_cache_bytes':sum(c.nbytes for c in active.decoder.prefix_cache),
                'review_cache_bytes':sum(c.nbytes for c in (active.decoder.review_cache or []))})
            save(args.output,result)
            print(dumps(result['passes'][-1]),flush=True)
        delta=result['passes'][-1]['active_mlx_bytes']-result['passes'][0]['active_mlx_bytes']
        result.update(status='complete',exact_agreement=not result['differences'],
                      active_bytes_change_after_first_pass=delta,
                      active_memory_growth_below_64_mib=delta<64*1024**2)
        save(args.output,result)
        print(dumps(result),flush=True)
        if result['differences'] or delta>=64*1024**2:
            raise SystemExit('Cache validation failed; see report')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--passes',type=int,default=4);p.add_argument('--mode',choices=['prefix','prefix-retry'],default='prefix-retry')
    check(p.parse_args())
