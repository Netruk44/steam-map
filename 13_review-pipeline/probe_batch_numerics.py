#!/usr/bin/env python3
"""Separate prefill and decode arithmetic changes using matched teacher forcing."""
import argparse
import copy
import json
from pathlib import Path
import time
from common import connect,dumps,file_sha,meta,save,writer


def probe(args):
    from inference import Generator,load_backend
    from fast_inference import ExecutionGenerator
    from batch_inference import BatchGenerator
    from mlx_lm.generate import PromptProcessingBatch,_merge_caches
    panel=json.loads(args.panel.read_text())
    byid={c['id']:c for c in panel['cases']}
    ref=json.loads((args.benchmark/'cached-1-uniform.json').read_text())['rows']
    rows=json.loads((args.benchmark/'batch-2-inline-1-uniform.json').read_text())['rows']
    different={r['id'] for r,b in zip(rows,ref) if r['attempts']['greedy']['offsets']!=b['attempts']['greedy']['offsets']}
    index=next(i for i,r in enumerate(rows) if r['id'] in different)
    selected=[byid[r['id']] for r in rows[index//2*2:index//2*2+2]]
    if args.output.exists():raise ValueError('Use a new report path')
    with writer(args.run),connect(args.run,readonly=True) as db:
        engine=load_backend(args.run,json.loads((args.run/'assets/config/moe-checkpoint.json').read_text()),meta(db,'segmentation_config')['memory_gib'])
        generator=Generator(args.run,engine);single=ExecutionGenerator(generator,'prefix-retry')
        forced=[]
        for c in selected:forced.append([s['token'] for s in single(c,0.,0,True)['trace']['generated_steps']])
        batch=BatchGenerator(generator,args.run,2);mx=engine.mx
        specs=[batch.prepare({'case':c,'temperature':0.,'seed':0}) for c in selected]
        if any(p is None for p in specs):raise ValueError('Probe requires two model inputs')
        def prefill(batched):
            caches=[copy.deepcopy(p['cache']) for p in specs]
            if batched:
                ppc=PromptProcessingBatch(engine.model,uids=list(range(2)),caches=caches,prefill_step_size=256)
                ppc.prompt([p['remainder'][:-1] for p in specs])
                caches=[copy.deepcopy(ppc.extract_cache(i)) for i in range(2)]
            else:
                for p,cache in zip(specs,caches):
                    tokens=p['remainder'][:-1]
                    for start in range(0,len(tokens),256):
                        engine.model(mx.array([tokens[start:start+256]]),cache=cache)
                        mx.eval([c.state for c in cache]);mx.clear_cache()
            mx.eval([[c.state for c in cache] for cache in caches])
            return caches
        caches={'sequential':prefill(False),'batched':prefill(True)}
        prefix_checks=[]
        for i in range(2):
            for layer,(a,b) in enumerate(zip(caches['sequential'][i],caches['batched'][i])):
                if hasattr(a,'keys'):
                    assert a.offset==b.offset
                    keydiff=float(mx.max(mx.abs(a.keys[...,:512,:]-b.keys[...,:512,:])).item())
                    valdiff=float(mx.max(mx.abs(a.values[...,:512,:]-b.values[...,:512,:])).item())
                    prefix_checks.append({'id':selected[i]['id'],'layer':layer,'prefix_key_max_delta':keydiff,'prefix_value_max_delta':valdiff,'offset':a.offset})
                    assert keydiff==valdiff==0
        BoundaryJSON=batch.constraints[0]
        def decode(caches,batched):
            states=[BoundaryJSON(len(p['positions'])) for p in specs]
            if batched:cache=_merge_caches(copy.deepcopy(caches))
            else:cache=copy.deepcopy(caches)
            active=list(range(2));current=[p['prompt_ids'][-1] for p in specs];records={i:[] for i in active}
            for step in range(max(map(len,forced))):
                if batched:logits=engine.model(mx.array(current)[:,None],cache=cache)[:,-1,:]
                else:logits=[engine.model(mx.array([[token]]),cache=cache[i])[0,-1] for i,token in zip(active,current)]
                values=[];allowed_lists=[]
                for row,i in enumerate(active):
                    allowed=[t for t,fragment in engine.lexical.items() if states[i].accepts(fragment)]
                    allowed_lists.append(allowed);values.append(logits[row][mx.array(allowed)])
                mx.eval(values,[c.state for c in cache] if batched else [[c.state for c in cs] for cs in cache])
                keep=[];next_active=[];next_tokens=[]
                for row,i in enumerate(active):
                    v=values[row].tolist();allowed=allowed_lists[row];best=max(range(len(v)),key=v.__getitem__)
                    order=sorted(v,reverse=True)
                    records[i].append({'chosen':allowed[best],'margin':order[0]-order[1] if len(order)>1 else None,'values':v})
                    token=forced[i][step];states[i].advance(engine.lexical[token])
                    if step+1<len(forced[i]):keep.append(row);next_active.append(i);next_tokens.append(token)
                if not keep:break
                if batched and len(keep)!=len(active):
                    for c in cache:c.filter(keep)
                active,current=next_active,next_tokens
            return records
        variants={}
        for prefill_name,cache in caches.items():
            for batch_decode in [False,True]:
                name=prefill_name+'_prefill_'+('batched' if batch_decode else 'sequential')+'_decode'
                variants[name]=decode(cache,batch_decode)
        baseline=variants['sequential_prefill_sequential_decode'];summary={}
        for name,records in variants.items():
            summary[name]=[]
            for i,steps in records.items():
                changes=[];largest=0.
                for step,(a,b) in enumerate(zip(baseline[i],steps)):
                    delta=max(abs(x-y) for x,y in zip(a['values'],b['values']));largest=max(largest,delta)
                    if a['chosen']!=b['chosen']:
                        changes.append({'step':step,'baseline_token':a['chosen'],'variant_token':b['chosen'],
                            'baseline_top_margin':a['margin'],'variant_top_margin':b['margin'],'max_allowed_logit_delta':delta})
                summary[name].append({'id':selected[i]['id'],'max_allowed_logit_delta':largest,'changed_argmax_steps':changes})
        result={'source_ids':[c['id'] for c in selected],'prefix_and_offsets_verified':True,'prefix_checks':prefix_checks,'variants':summary,
                'pipeline_rows_written':0,'implementation_sha256':file_sha(__file__)}
        save(args.output,result);print(dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    probe(p.parse_args())
