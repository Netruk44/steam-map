#!/usr/bin/env python3
"""Two local MLX LLM segmentation arms with source-preserving decoding constraints."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

from llm_constraints import CopyConstraint,BoundaryJSON,candidates,marked_source,ids_to_offsets,reconstruct,safe_token_offsets
from llm_demonstrations import DEFAULT_EXAMPLES,load_demonstrations,messages,validate_tokenization

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'.hf-cache/llm'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(8*1024*1024):value.update(chunk)
    return value.hexdigest()


class Engine:
    def __init__(self,checkpoint,memory_gib):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx=mx;self.make_cache=make_prompt_cache
        if not mx.metal.is_available():raise RuntimeError('MLX Metal device unavailable; run outside the sandbox if needed')
        mx.set_memory_limit(int(memory_gib*2**30));mx.set_cache_limit(1024**3);mx.random.seed(0)
        self.model,self.tokenizer=load(checkpoint['directory'],trust_remote_code=False)
        backend=self.tokenizer.backend_tokenizer
        self.tokenizer_policy={'original_normalizer':str(backend.normalizer),'effective_normalizer':None,
            'scope':'Disable tokenizer input normalization for both prompt and source encoding; original UTF-8 source must round-trip'}
        backend.normalizer=None
        self.lexical=None

    def decode(self,ids):
        return self.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)

    def prompt(self,system,user,demonstrations=None,method=None):
        rendered=self.tokenizer.apply_chat_template(messages(system,user,demonstrations,method),
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return rendered,self.tokenizer.encode(rendered,add_special_tokens=False)

    def json_tokens(self):
        if self.lexical is None:
            alphabet=set('{"boundary_ids":[],0123456789}')
            self.lexical={}
            for value in sorted(set(self.tokenizer.get_vocab().values())):
                text=self.decode([value])
                if text and set(text)<=alphabet:self.lexical[value]=text
            if not self.lexical:raise ValueError('No JSON tokens found in tokenizer')
        return self.lexical

    def generate(self,prompt_ids,state,allowed_tokens,advance,max_tokens):
        mx=self.mx;cache=self.make_cache(self.model);position=0;steps=[]
        while len(prompt_ids)-position>1:
            size=min(256,len(prompt_ids)-position-1)
            self.model(mx.array([prompt_ids[position:position+size]]),cache=cache)
            mx.eval([entry.state for entry in cache]);position+=size;mx.clear_cache()
        current=prompt_ids[-1]
        try:
            for index in range(max_tokens):
                if state.complete:break
                logits=self.model(mx.array([[current]]),cache=cache)[0,-1]
                allowed=list(allowed_tokens())
                if not allowed:raise ValueError('Constraint has no valid continuation')
                if len(allowed)==1:
                    current=allowed[0];scores=None
                else:
                    values=logits[mx.array(allowed)]
                    choice=mx.argmax(values);mx.eval(choice,values)
                    if not bool(mx.all(mx.isfinite(values)).item()):raise ValueError('Non-finite allowed logits')
                    current=allowed[int(choice.item())]
                    scores=values.tolist() if len(allowed)<=2 else None
                advance(current);mx.eval([entry.state for entry in cache])
                steps.append({'token':current,'allowed_token_count':len(allowed),'allowed_logits':scores})
                if index%128==0:mx.clear_cache()
            if not state.complete:raise ValueError('Output token budget exhausted; no truncated segmentation accepted')
            return steps
        finally:
            del cache;mx.clear_cache()


def segment(engine,text,method,settings,templates,demonstrations=None):
    start=time.perf_counter();engine.mx.reset_peak_memory()
    if method=='copy':
        source_ids=engine.tokenizer.encode(text,add_special_tokens=False)
        separator=engine.tokenizer.encode('§',add_special_tokens=False)
        if len(separator)!=1:raise ValueError('The selected separator must be exactly one vocabulary token')
        safe=safe_token_offsets(text,source_ids,engine.decode)
        state=CopyConstraint(source_ids,separator[0],safe,source_text=text)
        user=templates['copy'].replace('__SOURCE__',text)
        prompt_text,prompt_ids=engine.prompt(templates['system'],user,demonstrations,method)
        maximum=2*len(source_ids)+1
        if len(prompt_ids)+maximum>settings.max_context:raise ValueError('Full review copy exceeds declared context budget')
        steps=engine.generate(prompt_ids,state,state.allowed,state.advance,maximum) if source_ids else []
        state.verify();offsets=state.boundaries
        copied=[a['token'] for a in state.actions if a['action']=='copy']
        if engine.decode(copied)!=text:raise ValueError('Copied token stream differs from original source')
        details={'source_token_ids':source_ids,'separator_token_id':separator[0],'separator_text':'§',
            'safe_internal_token_boundaries':len(safe),'actions':state.actions,
            'generated_text':engine.decode([s['token'] for s in steps]),
            'source_separator_token_occurrences':source_ids.count(separator[0]),
            'constraint':'Only next source token or one separator; source-marker collisions are forced copies; no leading/trailing/repeated insertions or whitespace-only chunks; Unicode-safe offsets only'}
    else:
        positions=candidates(text,settings.candidate_policy);state=BoundaryJSON(len(positions));lexical=engine.json_tokens()
        user=templates['ids'].replace('__MARKED_SOURCE__',marked_source(text,positions))
        prompt_text,prompt_ids=engine.prompt(templates['system'],user,demonstrations,method)
        if len(prompt_ids)+settings.max_id_tokens>settings.max_context:raise ValueError('Full marked review exceeds declared context budget')
        allowed=lambda:[token for token,fragment in lexical.items() if state.accepts(fragment)]
        steps=engine.generate(prompt_ids,state,allowed,lambda token:state.advance(lexical[token]),settings.max_id_tokens)
        offsets=ids_to_offsets(state.text,positions)
        details={'candidate_positions':positions,'candidate_policy':settings.candidate_policy,'raw_response':state.text,
            'constraint':'Canonical JSON grammar; unique strictly increasing known IDs; only word-start candidates; original source sliced by code'}
    chunks=reconstruct(text,offsets)
    for c in chunks:c.update(start_utf8_byte=len(text[:c['start']].encode()),end_utf8_byte=len(text[:c['end']].encode()))
    if ''.join(c['text'] for c in chunks).encode()!=text.encode():raise ValueError('Original UTF-8 source bytes not conserved')
    return {'status':'complete','chunks':chunks,'boundary_offsets':offsets,'offset_unit':'Python Unicode code points; UTF-8 byte offsets also exported',
        'prompt_text':prompt_text,'prompt_token_ids':prompt_ids,'generated_steps':steps,
        'prompt_tokens':len(prompt_ids),'generated_tokens':len(steps),'seconds':time.perf_counter()-start,
        'peak_mlx_bytes':engine.mx.get_peak_memory(),'coverage':'All original source bytes in order exactly once; no rewritten text used',**details}


def run(args):
    panel_path=args.panel.resolve(strict=True);panel=json.loads(panel_path.read_text())
    cases=panel['cases']
    if args.case_id:
        if len(set(args.case_id))!=len(args.case_id):raise ValueError('Duplicate selected case IDs')
        cases=[c for c in cases if c['id'] in args.case_id]
        if {c['id'] for c in cases}!=set(args.case_id):raise ValueError('Unknown selected case ID')
    checkpoint=json.loads(args.checkpoint_record.resolve(strict=True).read_text())
    templates={name:(ROOT/'templates'/f'llm-section-{name}.txt').read_text() for name in ('system','copy','ids')}
    demonstrations=load_demonstrations(args.examples_file,args.shots,args.candidate_policy,templates,panel)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    files=('llm_segment_reviews.py','llm_constraints.py','llm_demonstrations.py')
    sources={name:ROOT/name for name in files}
    if demonstrations:sources['llm-examples.json']=args.examples_file.resolve(strict=True)
    (output/'implementation').mkdir()
    for name,path in sources.items():(output/'implementation'/name).write_bytes(path.read_bytes())
    record={'kind':'llm_source_preserving_segmentation','status':'running','panel_path':str(panel_path),'panel_sha256':digest(panel_path),
        'selected_case_ids':[c['id'] for c in cases],'methods':args.methods,'checkpoint':checkpoint,
        'python':platform.python_version(),'software':{name:importlib.metadata.version(name) for name in ('mlx','mlx-lm','transformers','tokenizers')},
        'implementation_sha256':{name:digest(output/'implementation'/name) for name in sources},
        'templates':{name:{'text':text,'sha256':hashlib.sha256(text.encode()).hexdigest()} for name,text in templates.items()},
        'configuration':{'max_context':args.max_context,'max_id_tokens':args.max_id_tokens,'memory_limit_gib':args.memory_gib,
            'temperature':0,'seed':0,'enable_thinking':False,'backend':'MLX Metal; local checkpoint only','prefill_step':256,
            'candidate_policy':args.candidate_policy},'demonstrations':demonstrations,'cases':[]}
    try:
        for name,item in checkpoint['files'].items():
            if digest(Path(checkpoint['directory'])/name)!=item['sha256']:raise ValueError('Local checkpoint file identity differs')
        engine=Engine(checkpoint,args.memory_gib);record['device']=engine.mx.device_info();record['tokenizer_runtime_policy']=engine.tokenizer_policy
        validate_tokenization(demonstrations,engine.tokenizer,engine.decode,safe_token_offsets)
        for case in cases:
            if hashlib.sha256(case['text'].encode()).hexdigest()!=case['text_sha256']:raise ValueError('Frozen source text identity differs')
            row={'id':case['id'],'appid':case['appid'],'review_id':case['review_id'],'text_sha256':case['text_sha256'],'results':{}}
            record['cases'].append(row)
            for method in args.methods:
                print('Starting',case['id'],method,flush=True)
                result=segment(engine,case['text'],method,args,templates,demonstrations);row['results'][method]=result
                (output/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
                print('Completed',case['id'],method,len(result['chunks']),'chunks',round(result['seconds'],2),'seconds',flush=True)
        record['status']='complete'
    except BaseException as exc:
        record['status']='failed';record['error']=f'{type(exc).__name__}: {exc}';raise
    finally:
        (output/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case-id',action='append');parser.add_argument('--methods',nargs='+',choices=('copy','ids'),default=['copy','ids'])
    parser.add_argument('--max-context',type=int,default=32768);parser.add_argument('--max-id-tokens',type=int,default=2048)
    parser.add_argument('--memory-gib',type=float,default=32)
    parser.add_argument('--checkpoint-record',type=Path,default=ROOT/'llm-checkpoint.json')
    parser.add_argument('--candidate-policy',choices=('words','punctuation-lines'),default='words')
    parser.add_argument('--shots',type=int,default=0,help='Number of frozen synthetic user/assistant demonstrations; zero preserves the original prompt')
    parser.add_argument('--examples-file',type=Path,default=DEFAULT_EXAMPLES)
    args=parser.parse_args()
    if len(args.methods)!=len(set(args.methods)) or min(args.max_context,args.max_id_tokens,args.memory_gib)<=0 or args.shots<0:parser.error('Use unique methods, positive budgets and a nonnegative shot count')
    print(run(args))
