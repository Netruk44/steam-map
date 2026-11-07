#!/usr/bin/env python3
"""Small launched-process workload for Instruments; no pipeline result writes."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time
from common import connect,digest,file_sha,meta,save,writer


def profile(args):
    from inference import Generator,load_backend
    from batch_inference import BatchGenerator
    from continuous_inference import ContinuousGenerator
    from benchmark_continuous import VARIANTS
    from benchmark_batches import execute
    run=args.run.resolve();args.output.mkdir(parents=True,exist_ok=False)
    panel=json.loads(args.panel.read_text())
    with writer(run),connect(run,readonly=True) as db:
        sys.path.insert(0,str(run/'assets/vendor'))
        from llm_constraints import candidates,marked_source
        pool=[c for c in panel['cases'] if 'uniform' in c['groups'] and candidates(c['text'],'punctuation-lines') and len(c['text'])<4000]
        selected=random.Random(5).sample(pool,min(args.limit,len(pool)))
        for c in selected:
            r=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(c['id'],)).fetchone()
            if not r or r['sha']!=c['sha'] or digest(c['text'])!=c['sha']:raise ValueError('Stale profiling source')
        config=meta(db,'segmentation_config');before=db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
        engine=load_backend(run,json.loads((run/'assets/config/moe-checkpoint.json').read_text()),config['memory_gib'])
        generator=Generator(run,engine);fit=json.loads((run/'assets/config/calibration.json').read_text())['fit']
        def length(c):
            user=generator.templates['ids'].replace('__MARKED_SOURCE__',marked_source(c['text'],candidates(c['text'],'punctuation-lines')))
            return len(engine.prompt(generator.templates['system'],user,generator.demo,'ids')[1])
        selected.sort(key=lambda c:(length(c),c['id']))
        options=VARIANTS[args.variant]
        active=BatchGenerator(generator,run,options['static'],**options.get('options',{})) if 'static' in options else ContinuousGenerator(generator,run,**options)
        report={'variant':args.variant,'cases':[c['id'] for c in selected],'purpose':'GPU profiling, eligible sources only; not a corpus-rate benchmark',
                'execution':active.record,'panel_sha256':file_sha(args.panel),'started_unix':time.time(),'runs':[],'pipeline_rows_written':0}
        save(args.output/'workload.json',report)
        def work():
            return execute(selected,active,config,fit,active.batch_size,'inline') if 'static' in options else active.execute(selected,config,fit)
        work();engine.mx.synchronize();report['measurement_start_unix']=time.time()
        for index in range(args.repeats):
            result=work();engine.mx.synchronize()
            report['runs'].append({'repeat':index,'seconds':result['seconds'],'model_jobs':sum(len(r['attempts']) for r in result['rows'])})
            save(args.output/'workload.json',report)
        report['measurement_end_unix']=time.time();report['status']='complete'
        assert before==db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
        save(args.output/'workload.json',report)
        for n in ['profile_segmentation.py','benchmark_continuous.py','batch_inference.py','continuous_inference.py','inference.py','fast_inference.py']:
            shutil.copyfile(Path(__file__).with_name(n),args.output/n)
        print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',default='static8_async1024');p.add_argument('--limit',type=int,default=32);p.add_argument('--repeats',type=int,default=4)
    profile(p.parse_args())
