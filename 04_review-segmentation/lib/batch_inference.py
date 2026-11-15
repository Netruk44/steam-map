"""Bounded MLX batches with independent review grammars and PRNGs.

Uses the installed MLX-LM hybrid-cache merge/padding machinery. This adapter is
used by the production worker coordinator and bounded benchmark tools.
"""
from collections import OrderedDict
import copy
import sys
import time
from common import digest, dumps, file_sha
from fast_inference import ExecutionGenerator


def sample_choice(mx, values, temperature, key):
    """Mirror MLX's implicit PRNG sequence explicitly, separately for each job."""
    if temperature == 0:
        return mx.argmax(values), key
    next_key, draw_key = mx.random.split(key)
    return mx.random.categorical(values / temperature, key=draw_key), next_key


class BatchGenerator:
    def __init__(self, generator, run, batch_size, prefill_mode='batched',prefill_step=256,
                 async_forward=False,snapshot_eval='individual'):
        if batch_size not in [1,2,4,8,16]:
            raise ValueError('Unsupported bounded batch size')
        self.generator, self.engine = generator, generator.engine
        if prefill_mode not in ['batched','sequential']:
            raise ValueError('Unknown prefill mode')
        self.run, self.batch_size, self.prefill_mode = run, batch_size, prefill_mode
        self.prefill_step,self.async_forward,self.snapshot_eval=prefill_step,async_forward,snapshot_eval
        sys.path.insert(0,str(run/'assets/vendor'))
        from llm_constraints import BoundaryJSON, candidates, marked_source, ids_to_offsets, reconstruct
        from moe_temperature_math import case_seed
        self.constraints = (BoundaryJSON,candidates,marked_source,ids_to_offsets,reconstruct,case_seed)
        self.cached = ExecutionGenerator(generator,'prefix-retry')
        self.prefix = self.cached.decoder.prefix
        self.prefix_cache = self.cached.decoder.prefix_cache
        self.prompts = OrderedDict()
        self.record = {'mode':'experimental-batch','batch_size':batch_size,'prefill_step':prefill_step,
            'shared_prefix_tokens':len(self.prefix),'review_cache_capacity':batch_size,'prefill_mode':prefill_mode,
            'async_forward':async_forward,'snapshot_eval':snapshot_eval,
            'implementation_sha256':file_sha(__file__),
            'prefix_implementation_sha256':self.cached.record['implementation_sha256'],
            'sampling':'Per-job PRNG; retain split key[0], draw with key[1]; allowed logits only'}

    def prepare(self, job):
        BoundaryJSON,candidates,marked_source,_,_,case_seed=self.constraints
        case,temperature,seed=job['case'],job['temperature'],job['seed']
        if digest(case['text'])!=case['sha']:
            raise ValueError('Source checksum mismatch: '+case['id'])
        if any(e['text']==case['text'] for e in self.generator.demo['examples']):
            raise ValueError('Review duplicates a synthetic demonstration')
        positions=candidates(case['text'],'punctuation-lines')
        if not positions:
            return None
        user=self.generator.templates['ids'].replace('__MARKED_SOURCE__',marked_source(case['text'],positions))
        text,ids=self.engine.prompt(self.generator.templates['system'],user,self.generator.demo,'ids')
        if len(ids)+self.generator.settings.max_id_tokens>self.generator.settings.max_context:
            raise ValueError('Marked review exceeds declared context budget')
        identity=digest(dumps(ids[:-1]))
        if identity in self.prompts:
            self.prompts.move_to_end(identity)
            cache=copy.deepcopy(self.prompts[identity]); used=len(ids)-1;hit='review'
        elif len(ids)>len(self.prefix) and tuple(ids[:len(self.prefix)])==self.prefix:
            cache=copy.deepcopy(self.prefix_cache);used=len(self.prefix);hit='prefix'
        else:
            cache=self.engine.make_cache(self.engine.model);used=0;hit='none'
        effective=case_seed(seed,case['id'])
        return {'job':job,'positions':positions,'state':BoundaryJSON(len(positions)),
            'prompt_text':text,'prompt_ids':ids,'cache':cache,'remainder':ids[used:],
            'identity':identity,'cache_hit':hit,'reused_tokens':used,'steps':[],
            'trace_steps':[] if job.get('trace') else None,
            'key':self.engine.mx.random.key(effective),'effective_seed':effective}

    def generate_jobs(self,jobs):
        from mlx_lm.generate import PromptProcessingBatch
        if not jobs or len(jobs)>self.batch_size:
            raise ValueError('Expected one nonempty bounded job batch')
        engine,mx=self.engine,self.engine.mx
        _,_,_,ids_to_offsets,reconstruct,_=self.constraints
        start=time.perf_counter()
        prepared=[self.prepare(job) for job in jobs]
        active=[(i,p) for i,p in enumerate(prepared) if p is not None]
        results=[None]*len(jobs)
        for i,p in enumerate(prepared):
            if p is None:
                results[i]={'offsets':[],'seconds':0.,'status':'complete',
                    'derivation':'No candidate boundaries; the whole review is the only allowed partition'}
        if not active:
            return results
        if self.prefill_mode=='sequential':
            # Isolate batching of generation from changes in prompt arithmetic.
            for _,p in active:
                tokens=p['remainder'][:-1]
                for start_offset in range(0,len(tokens),256):
                    engine.model(mx.array([tokens[start_offset:start_offset+256]]),cache=p['cache'])
                    mx.eval([c.state for c in p['cache']]);mx.clear_cache()
                p['remainder']=p['remainder'][-1:]
        ppc=PromptProcessingBatch(engine.model,uids=[i for i,_ in active],
            caches=[p['cache'] for _,p in active],prefill_step_size=self.prefill_step)
        cache=ppc.prompt_cache
        try:
            # MLX-LM masks right-padding for both attention and recurrent states.
            ppc.prompt([p['remainder'][:-1] for _,p in active])
            model_jobs=len(active)
            snapshots=[]
            for row,(i,p) in enumerate(active):
                snapshot=copy.deepcopy(ppc.extract_cache(row))
                snapshots.append(snapshot)
                if self.snapshot_eval=='individual':mx.eval([c.state for c in snapshot])
                self.prompts[p['identity']]=snapshot
                self.prompts.move_to_end(p['identity'])
                while len(self.prompts)>self.batch_size:
                    self.prompts.popitem(last=False)
            if self.snapshot_eval=='group':mx.eval([[c.state for c in snapshot] for snapshot in snapshots])
            current=[p['prompt_ids'][-1] for _,p in active]
            for index in range(self.generator.settings.max_id_tokens):
                logits=engine.model(mx.array(current)[:,None],cache=cache)[:,-1,:]
                if self.async_forward:mx.async_eval(logits,[c.state for c in cache])
                choices=[];finite=[];trace_metadata=[]
                for row,(_,p) in enumerate(active):
                    allowed=[token for token,fragment in engine.lexical.items() if p['state'].accepts(fragment)]
                    if not allowed:
                        raise ValueError('Constraint has no valid continuation')
                    if len(allowed)==1:
                        choice=mx.array(allowed[0]);valid=mx.array(True);values=None
                    else:
                        values=logits[row,mx.array(allowed)]
                        selection,p['key']=sample_choice(mx,values,p['job']['temperature'],p['key'])
                        choice=mx.array(allowed)[selection]
                        valid=mx.all(mx.isfinite(values))
                    choices.append(choice);finite.append(valid)
                    trace_metadata.append((len(allowed),values if len(allowed)<=2 else None)
                                          if p['trace_steps'] is not None else None)
                choices=mx.stack(choices);finite=mx.stack(finite)
                mx.eval(choices,finite,[c.state for c in cache])
                if not all(finite.tolist()):
                    raise ValueError('Non-finite allowed logits')
                chosen=choices.tolist()
                keep=[];next_active=[];next_tokens=[]
                for row,((i,p),token) in enumerate(zip(active,chosen)):
                    if p['trace_steps'] is not None:
                        count,values=trace_metadata[row]
                        p['trace_steps'].append({'token':token,'allowed_token_count':count,
                            'allowed_logits':values.tolist() if values is not None else None})
                    p['state'].advance(engine.lexical[token]);p['steps'].append(token)
                    if p['state'].complete:
                        raw=p['state'].text
                        offsets=ids_to_offsets(raw,p['positions'])
                        chunks=reconstruct(p['job']['case']['text'],offsets)
                        if ''.join(c['text'] for c in chunks).encode()!=p['job']['case']['text'].encode():
                            raise ValueError('Source bytes not conserved')
                        results[i]={'offsets':offsets,'raw_response':raw,'status':'complete',
                            'temperature':p['job']['temperature'],'seed':p['job']['seed'],
                            'effective_case_seed':p['effective_seed'],
                            'prompt_sha256':digest(p['prompt_text']),'prompt_ids_sha256':digest(dumps(p['prompt_ids'])),
                            'prompt_tokens':len(p['prompt_ids']),'generated_tokens':len(p['steps']),
                            'completion_latency_seconds':time.perf_counter()-start,
                            'execution':{**self.record,'actual_batch_jobs':len(jobs),'actual_model_jobs':model_jobs,
                                'cache_hit':p['cache_hit'],'reused_prompt_tokens':p['reused_tokens']}}
                        if p['trace_steps'] is not None:
                            results[i]['trace']={'method':'ids','prompt_text':p['prompt_text'],
                                'prompt_token_ids':p['prompt_ids'],'steps':p['trace_steps'],
                                'raw_response':raw,'boundary_offsets':offsets,'chunks':chunks}
                    else:
                        keep.append(row);next_active.append((i,p));next_tokens.append(token)
                if not keep:
                    break
                if len(keep)!=len(active):
                    for c in cache:c.filter(keep)
                active,current=next_active,next_tokens
                if index%128==0:mx.clear_cache()
            if any(r is None for r in results):
                raise ValueError('Output budget exhausted; no truncated result accepted')
            elapsed=time.perf_counter()-start
            n=sum(p is not None for p in prepared)
            for row in results:
                if 'raw_response' in row:
                    row.update(seconds=elapsed/n,batch_seconds=elapsed,
                               seconds_accounting='Batch wall time divided equally among model jobs')
            return results
        finally:
            del cache,ppc
            mx.clear_cache()

    def cache_bytes(self):
        return sum(c.nbytes for c in self.prefix_cache)+sum(c.nbytes for cache in self.prompts.values() for c in cache)
