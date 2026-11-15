"""Bounded continuous decoding and retained-state retries; benchmark adapter."""
from collections import deque
import copy
import time
from common import digest,dumps,file_sha
from batch_inference import BatchGenerator,sample_choice


class RetryScheduler:
    """CPU-only scheduling/selection, independent of cache layout and completion order."""
    def __init__(self,cases,config,fit,concurrency,retry_min=4,retry_age=16):
        from llm_constraints import candidates
        from moe_target_math import prediction
        if config['target_mode']!='global':raise ValueError('Bounded test requires global target')
        if len({c['id'] for c in cases})!=len(cases):raise ValueError('Duplicate source IDs')
        self.cases,self.config,self.limit=cases,config,2*concurrency
        self.retry_min,self.retry_age=retry_min,retry_age
        self.greedy,self.pending=deque(),deque()
        self.live=set();self.values={c['id']:{} for c in cases};self.finished={};self.targets={}
        self.peak_pending=self.peak_live=0
        for case in cases:
            if 'sha' in case and digest(case['text'])!=case['sha']:raise ValueError('Source checksum mismatch')
            n=len(candidates(case['text'],'punctuation-lines'))
            self.targets[case['id']]=prediction(fit,0,n,'global')
            if n:self.greedy.append(case)
            else:
                self.values[case['id']]['greedy']={'offsets':[],'seconds':0.,'status':'complete',
                    'derivation':'No candidate boundaries; the whole review is the only allowed partition'}
                self.finish(case['id'])

    def job(self,case,name,step):
        seed=0 if name=='greedy' else int(name.split('-')[1])
        return {'case':case,'name':name,'temperature':0. if name=='greedy' else .7,'seed':seed,'queued_step':step}

    def take(self,free,prefill_size,step):
        n=min(free,prefill_size)
        if n<1:return []
        retry_ready=self.pending and (not self.greedy or len(self.pending)>=self.retry_min
            or step-self.pending[0]['queued_step']>=self.retry_age or len(self.live)>=self.limit)
        if retry_ready:return [self.pending.popleft() for _ in range(min(n,len(self.pending)))]
        n=min(n,len(self.greedy),self.limit-len(self.live))
        jobs=[]
        for _ in range(n):
            case=self.greedy.popleft();self.live.add(case['id']);jobs.append(self.job(case,'greedy',step))
        self.peak_live=max(self.peak_live,len(self.live))
        if not jobs and self.pending:return [self.pending.popleft() for _ in range(min(free,prefill_size,len(self.pending)))]
        return jobs

    def complete(self,job,result,step):
        key=job['case']['id'];name=job['name']
        if name in self.values[key]:raise ValueError('Duplicate attempt completion')
        self.values[key][name]=result
        if name=='greedy':
            expected=self.targets[key]['expected_cuts']
            if abs(len(result['offsets'])-expected)>max(self.config['absolute_tolerance'],self.config['relative_tolerance']*expected):
                self.pending.extend(self.job(job['case'],f'retry-{s}',step) for s in range(self.config['retry_budget']))
                self.peak_pending=max(self.peak_pending,len(self.pending));return
        required=1+self.config['retry_budget'] if any(k.startswith('retry-') for k in self.values[key]) else 1
        if name=='greedy' or len(self.values[key])==required:self.finish(key)

    def finish(self,key):
        from moe_target_math import target_retry
        c=self.config
        decision=target_retry(self.values[key],self.targets[key],[f'retry-{s}' for s in range(c['retry_budget'])],
            budget=c['retry_budget'],relative_tolerance=c['relative_tolerance'],absolute_tolerance=c['absolute_tolerance'],require_within_band=True)
        self.finished[key]={'id':key,'attempts':self.values[key],'decision':decision};self.live.discard(key)

    @property
    def done(self):return len(self.finished)==len(self.cases)


class ContinuousGenerator(BatchGenerator):
    def __init__(self,generator,run,concurrency=8,prefill_size=8,refill_min=2,retry_min=4,
                 snapshot_eval='group',cleanup_interval=128,async_forward=False,prefill_step=256):
        super().__init__(generator,run,concurrency)
        self.concurrency,self.prefill_size,self.refill_min=concurrency,prefill_size,refill_min
        self.retry_min,self.snapshot_eval,self.cleanup_interval=retry_min,snapshot_eval,cleanup_interval
        self.async_forward=async_forward
        self.prefill_step=prefill_step
        self.snapshots={}
        self.record.update(mode='continuous',implementation_sha256=file_sha(__file__),
            batch_implementation_sha256=file_sha(__import__('pathlib').Path(__file__).with_name('batch_inference.py')),
            prefill_size=prefill_size,refill_min=refill_min,retry_min=retry_min,
            snapshot_eval=snapshot_eval,cleanup_interval=cleanup_interval,async_forward=async_forward,
            review_cache_capacity=2*concurrency,prefill_step=prefill_step)

    def prepare(self,job):
        # Retain each source's own prefill state, including duplicate source text.
        saved=self.snapshots.get(job['case']['id'])
        if saved:self.prompts[saved[0]]=saved[1]
        try:return super().prepare(job)
        finally:self.prompts.clear()

    def execute(self,cases,config,fit,progress=None):
        from mlx_lm.generate import PromptProcessingBatch
        engine,mx=self.engine,self.engine.mx
        _,_,_,ids_to_offsets,reconstruct,_=self.constraints
        self.snapshots.clear()
        scheduler=RetryScheduler(cases,config,fit,self.concurrency,self.retry_min)
        stats={k:0. for k in ['prepare_wall','prefill_wall','snapshot_wall','merge_wall','model_graph_wall','async_submit_wall',
            'grammar_wall','sampling_graph_wall','eval_wall','finish_filter_wall','cleanup_wall']}
        stats.update(decode_steps=0,active_token_slots=0,prefill_events=0,useful_prefill_tokens=0,padded_prefill_tokens=0,
                     review_cache_hits=0,prefix_cache_hits=0,peak_snapshots=0,greedy_token_slots=0,retry_token_slots=0)
        cache=[];active=[];current=[];step=0;start=time.perf_counter()
        try:
            while not scheduler.done:
                while True:
                    free=self.concurrency-len(active)
                    if free<1 or active and free<self.refill_min and scheduler.greedy:break
                    jobs=scheduler.take(free,self.prefill_size,step)
                    if not jobs:break
                    tick=time.perf_counter();new=[self.prepare(j) for j in jobs]
                    if any(p is None for p in new):raise ValueError('No-candidate source entered model queue')
                    stats['prepare_wall']+=time.perf_counter()-tick
                    for p in new:
                        p['charged_seconds']=0.
                        stats['review_cache_hits']+=p['cache_hit']=='review';stats['prefix_cache_hits']+=p['cache_hit']=='prefix'
                    tick=time.perf_counter()
                    ppc=PromptProcessingBatch(engine.model,uids=list(range(len(new))),caches=[p['cache'] for p in new],prefill_step_size=self.prefill_step)
                    lengths=[len(p['remainder'])-1 for p in new]
                    stats['useful_prefill_tokens']+=sum(lengths);stats['padded_prefill_tokens']+=max(lengths)*len(lengths)
                    ppc.prompt([p['remainder'][:-1] for p in new]);stats['prefill_events']+=1
                    cost=time.perf_counter()-tick;stats['prefill_wall']+=cost
                    for p in new:p['charged_seconds']+=cost/len(new)
                    tick=time.perf_counter();snapshots=[]
                    for row,p in enumerate(new):
                        if p['job']['name']=='greedy':
                            snapshot=copy.deepcopy(ppc.extract_cache(row))
                            snapshots.append(snapshot);self.snapshots[p['job']['case']['id']]=(p['identity'],snapshot)
                            if self.snapshot_eval=='individual':mx.eval([c.state for c in snapshot])
                    if snapshots and self.snapshot_eval=='group':mx.eval([[c.state for c in state] for state in snapshots])
                    stats['snapshot_wall']+=time.perf_counter()-tick
                    stats['peak_snapshots']=max(stats['peak_snapshots'],len(self.snapshots))
                    if len(self.snapshots)>2*self.concurrency:raise ValueError('Retained review states exceeded bound')
                    tick=time.perf_counter()
                    if cache:
                        for old,extra in zip(cache,ppc.prompt_cache):old.extend(extra)
                    else:cache=ppc.prompt_cache
                    stats['merge_wall']+=time.perf_counter()-tick
                    for p in new:p.pop('cache',None)
                    current.extend(p['prompt_ids'][-1] for p in new);active.extend(new)
                    del ppc,new,snapshots
                if not active:
                    if scheduler.done:break
                    raise ValueError('Scheduler deadlock')
                tick=time.perf_counter();logits=engine.model(mx.array(current)[:,None],cache=cache)[:,-1,:]
                stats['model_graph_wall']+=time.perf_counter()-tick
                if self.async_forward:
                    tick=time.perf_counter();mx.async_eval(logits,[c.state for c in cache]);stats['async_submit_wall']+=time.perf_counter()-tick
                tick=time.perf_counter();allowed_lists=[]
                for p in active:allowed_lists.append([t for t,f in engine.lexical.items() if p['state'].accepts(f)])
                stats['grammar_wall']+=time.perf_counter()-tick
                tick=time.perf_counter();choices=[];finite=[]
                for row,(p,allowed) in enumerate(zip(active,allowed_lists)):
                    if not allowed:raise ValueError('No valid grammar continuation')
                    if len(allowed)==1:choice=mx.array(allowed[0]);valid=mx.array(True)
                    else:
                        values=logits[row,mx.array(allowed)]
                        selection,p['key']=sample_choice(mx,values,p['job']['temperature'],p['key'])
                        choice=mx.array(allowed)[selection];valid=mx.all(mx.isfinite(values))
                    choices.append(choice);finite.append(valid)
                choices=mx.stack(choices);finite=mx.stack(finite)
                stats['sampling_graph_wall']+=time.perf_counter()-tick
                tick=time.perf_counter();mx.eval(choices,finite,[c.state for c in cache])
                if not all(finite.tolist()):raise ValueError('Non-finite allowed logits')
                chosen=choices.tolist();cost=time.perf_counter()-tick;stats['eval_wall']+=cost
                stats['decode_steps']+=1;stats['active_token_slots']+=len(active)
                stats['greedy_token_slots']+=sum(p['job']['name']=='greedy' for p in active)
                stats['retry_token_slots']+=sum(p['job']['name']!='greedy' for p in active)
                tick=time.perf_counter();keep=[];next_active=[];next_tokens=[]
                for row,(p,token) in enumerate(zip(active,chosen)):
                    p['charged_seconds']+=cost/len(active);p['state'].advance(engine.lexical[token]);p['steps'].append(token)
                    if p['state'].complete:
                        raw=p['state'].text;offsets=ids_to_offsets(raw,p['positions']);case=p['job']['case']
                        if ''.join(c['text'] for c in reconstruct(case['text'],offsets)).encode()!=case['text'].encode():raise ValueError('Source bytes differ')
                        result={'offsets':offsets,'raw_response':raw,'status':'complete','seconds':p['charged_seconds'],
                            'seconds_accounting':'Amortized prefill plus decode-evaluation wall share; not exclusive kernel time',
                            'temperature':p['job']['temperature'],'seed':p['job']['seed'],'effective_case_seed':p['effective_seed'],
                            'prompt_tokens':len(p['prompt_ids']),'generated_tokens':len(p['steps']),
                            'prompt_sha256':digest(p['prompt_text']),'prompt_ids_sha256':digest(dumps(p['prompt_ids'])),
                            'execution':{**self.record,'cache_hit':p['cache_hit'],'reused_prompt_tokens':p['reused_tokens']}}
                        scheduler.complete(p['job'],result,step)
                        if case['id'] not in scheduler.live:self.snapshots.pop(case['id'],None)
                    else:
                        if len(p['steps'])>=self.generator.settings.max_id_tokens:raise ValueError('Output budget exhausted')
                        keep.append(row);next_active.append(p);next_tokens.append(token)
                if len(keep)!=len(active):
                    if keep:
                        for c in cache:c.filter(keep)
                    else:cache=[]
                active,current=next_active,next_tokens
                stats['finish_filter_wall']+=time.perf_counter()-tick;step+=1
                if self.cleanup_interval and step%self.cleanup_interval==0:
                    tick=time.perf_counter();mx.clear_cache();stats['cleanup_wall']+=time.perf_counter()-tick
                if progress:progress(len(scheduler.finished))
            elapsed=time.perf_counter()-start
            stats.update(mean_active_decoder_jobs=stats['active_token_slots']/stats['decode_steps'] if stats['decode_steps'] else 0,
                decoder_slot_fill=stats['active_token_slots']/(stats['decode_steps']*self.concurrency) if stats['decode_steps'] else 0,
                peak_pending_retry_jobs=scheduler.peak_pending,peak_live_sources=scheduler.peak_live,
                prefill_padding_fraction=1-stats['useful_prefill_tokens']/stats['padded_prefill_tokens'] if stats['padded_prefill_tokens'] else 0)
            return {'rows':[scheduler.finished[c['id']] for c in cases],'seconds':elapsed,
                    'reviews_per_second':len(cases)/elapsed,'stats':stats,'execution':self.record}
        finally:
            self.snapshots.clear();self.prompts.clear();del cache,active;mx.clear_cache()
