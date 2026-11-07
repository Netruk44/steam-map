"""Free model reasoning followed by the existing source-preserving final-output constraints."""
import time

from llm_segment_reviews import Engine
from llm_demonstrations import messages


class GenerationFailure(RuntimeError):
    def __init__(self,reason,trace):
        super().__init__(reason);self.trace=trace


class ReasoningState:
    def __init__(self,close_token,eos_tokens,budget):
        if type(budget) is not int or budget<=0:raise ValueError('Positive reasoning budget required')
        self.close_token=close_token;self.eos=set(eos_tokens);self.budget=budget;self.tokens=[];self.complete=False

    def advance(self,token):
        if self.complete:raise ValueError('Reasoning already closed')
        if token in self.eos:raise ValueError('EOS before natural reasoning close')
        if len(self.tokens)>=self.budget:raise ValueError('Reasoning token budget exhausted')
        self.tokens.append(token);self.complete=token==self.close_token


class ThinkingEngine(Engine):
    def __init__(self,checkpoint,memory_gib,settings,progress):
        super().__init__(checkpoint,memory_gib)
        self.settings=settings;self.progress=progress;self.last_trace=None
        close=self.tokenizer.encode('</think>',add_special_tokens=False)
        if len(close)!=1 or self.decode(close)!='</think>':raise ValueError('Thinking close must be an atomic native token')
        self.close_token=close[0]
        eos=self.tokenizer.eos_token_ids
        self.eos_tokens=list(eos if isinstance(eos,(list,set,tuple)) else [eos])
        self.bridge=self.tokenizer.encode('\n\n',add_special_tokens=False)
        if self.decode(self.bridge)!='\n\n':raise ValueError('Native final-output bridge is not lossless')

    def prompt(self,system,user,demonstrations=None,method=None):
        kwargs={'enable_thinking':True}
        if self.settings.reasoning_effort!='default':
            if self.model.model_type!='qwen3_5' or 'Qwen3.8' not in self.settings.checkpoint_name:
                raise ValueError('An explicit reasoning-effort level is supported only for the Qwen3.8 checkpoint')
            kwargs['reasoning_effort']=self.settings.reasoning_effort
        rendered=self.tokenizer.apply_chat_template(messages(system,user,demonstrations,method),tokenize=False,add_generation_prompt=True,**kwargs)
        if not rendered.endswith('<think>\n'):raise ValueError('Native thinking prompt did not open the reasoning channel')
        ids=self.tokenizer.encode(rendered,add_special_tokens=False)
        if self.decode(ids)!=rendered:raise ValueError('Thinking prompt does not round-trip')
        return rendered,ids

    def generate(self,prompt_ids,state,allowed_tokens,advance,max_tokens):
        mx=self.mx;settings=self.settings;start=time.perf_counter();deadline=start+settings.timeout_seconds
        cache=self.make_cache(self.model);position=0;steps=[]
        reasoning=ReasoningState(self.close_token,self.eos_tokens,settings.max_reasoning_tokens)
        trace={'status':'running','reasoning_token_ids':reasoning.tokens,'reasoning_close_token_id':self.close_token,
            'bridge_token_ids':self.bridge,'reasoning_seconds':None,'final_seconds':None,'generated_steps':steps,
            'stopping_policy':'Natural </think> required; no forced closure, EOS fallback, context truncation or accepted partial output'}
        self.last_trace=trace
        def check_time():
            if time.perf_counter()>deadline:raise TimeoutError('Per-review/method wall-time limit exceeded')
        def persist(phase):
            trace.update(phase=phase,elapsed_seconds=time.perf_counter()-start,peak_mlx_bytes=mx.get_peak_memory())
            self.progress(trace)
        try:
            if len(prompt_ids)+settings.max_reasoning_tokens+len(self.bridge)+max_tokens>settings.max_context:
                raise ValueError('Full prompt, reasoning and final reservations exceed context budget')
            while len(prompt_ids)-position>1:
                check_time();size=min(256,len(prompt_ids)-position-1)
                self.model(mx.array([prompt_ids[position:position+size]]),cache=cache)
                mx.eval([entry.state for entry in cache]);position+=size;mx.clear_cache()
            current=prompt_ids[-1];last_progress=start
            while not reasoning.complete:
                check_time()
                if len(reasoning.tokens)>=settings.max_reasoning_tokens:raise ValueError('Reasoning token budget exhausted without natural close')
                logits=self.model(mx.array([[current]]),cache=cache)[0,-1]
                choice=mx.argmax(logits);mx.eval(choice)
                current=int(choice.item())
                if not bool(mx.isfinite(logits[current]).item()):raise ValueError('Non-finite reasoning logit')
                trace['last_attempted_reasoning_token_id']=current
                reasoning.advance(current);mx.eval([entry.state for entry in cache])
                if len(reasoning.tokens)%128==0:mx.clear_cache()
                if time.perf_counter()-last_progress>=30:
                    persist('reasoning');print('Reasoning progress:',len(reasoning.tokens),'tokens',round(time.perf_counter()-start,1),'seconds',flush=True);last_progress=time.perf_counter()
            trace['reasoning_seconds']=time.perf_counter()-start
            persist('reasoning_closed')
            # The closing token and native blank line enter the SAME cache before final decoding.
            for bridge_token in self.bridge:
                check_time();self.model(mx.array([[current]]),cache=cache)
                mx.eval([entry.state for entry in cache]);current=bridge_token
            final_start=time.perf_counter()
            for index in range(max_tokens):
                check_time()
                if state.complete:break
                logits=self.model(mx.array([[current]]),cache=cache)[0,-1];allowed=list(allowed_tokens())
                if not allowed:raise ValueError('Final constraint has no valid continuation')
                if len(allowed)==1:current=allowed[0];scores=None
                else:
                    values=logits[mx.array(allowed)];choice=mx.argmax(values);mx.eval(choice,values)
                    if not bool(mx.all(mx.isfinite(values)).item()):raise ValueError('Non-finite final logits')
                    current=allowed[int(choice.item())];scores=values.tolist() if len(allowed)<=2 else None
                advance(current);mx.eval([entry.state for entry in cache])
                steps.append({'token':current,'allowed_token_count':len(allowed),'allowed_logits':scores})
                if index%128==0:mx.clear_cache()
                if time.perf_counter()-last_progress>=30:persist('final');last_progress=time.perf_counter()
            if not state.complete:raise ValueError('Final token budget exhausted; incomplete partition rejected')
            trace.update(status='complete',final_seconds=time.perf_counter()-final_start,reasoning_tokens=len(reasoning.tokens),
                reasoning_text=self.decode(reasoning.tokens),final_tokens=len(steps))
            persist('complete');return steps
        except Exception as exc:
            trace.update(status='failed',error=f'{type(exc).__name__}: {exc}',reasoning_tokens=len(reasoning.tokens),
                reasoning_text=self.decode(reasoning.tokens),final_tokens=len(steps))
            persist('failed');raise GenerationFailure(trace['error'],trace) from exc
        finally:del cache;mx.clear_cache()
