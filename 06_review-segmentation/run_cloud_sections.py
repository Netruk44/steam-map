#!/usr/bin/env python3
"""Bounded cloud boundary-ID comparison via the explicitly selected opencode CLI model."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from llm_constraints import candidates,ids_to_offsets,marked_source,reconstruct
from llm_demonstrations import DEFAULT_EXAMPLES,load_demonstrations

ROOT=Path(__file__).resolve().parent
MODEL='opencode-go/deepseek-v4.1-flash'


def sha(text):return hashlib.sha256(text.encode()).hexdigest()


def prompt_text(user,demonstrations,method='ids'):
    if not demonstrations:return user
    parts=['Follow the demonstrated section grouping and exact output format. The examples are separate from the actual review.\n\n<examples>']
    for index in range(0,len(demonstrations['messages'][method]),2):
        messages=demonstrations['messages'][method];parts.append('<example>\n<user>\n'+messages[index]['content']+'\n</user>\n<assistant>\n'+messages[index+1]['content']+'\n</assistant>\n</example>')
    parts.append('</examples>\n\n<actual_request>\n'+user+'\n</actual_request>')
    return '\n'.join(parts)


def parse_events(stdout):
    events=[json.loads(line) for line in stdout.splitlines() if line.strip()]
    if any(e.get('type') in ('tool_use','tool_call','error') or e.get('part',{}).get('type')=='tool' for e in events):raise ValueError('Cloud stream contains a tool call or error')
    pieces=[e['part']['text'] for e in events if e.get('type')=='text' and e.get('part',{}).get('type')=='text']
    if not pieces:raise ValueError('Cloud stream has no final text')
    sessions={e['sessionID'] for e in events if e.get('sessionID')}
    if len(sessions)!=1:raise ValueError('Unexpected cloud session count')
    return ''.join(pieces),next(iter(sessions))


def strict_ids(raw,positions):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    json.loads(raw,object_pairs_hook=unique)
    return ids_to_offsets(raw,positions)


def check_copy(text,raw):
    """Replay exact source characters; permit only added § characters, with no whitespace repair."""
    position=0;cuts=[];previous_insert=False;format_errors=[]
    for output_offset,char in enumerate(raw):
        if position<len(text) and char==text[position]:position+=1;previous_insert=False
        elif char=='§':
            if position==0:format_errors.append('leading_separator')
            if position==len(text):format_errors.append('trailing_separator')
            if previous_insert:format_errors.append('repeated_separator')
            cuts.append(position);previous_insert=True
        else:
            return {'source_preserved':False,'modification_kind':'whitespace_only' if ''.join(text.split())==''.join(raw.replace('§','').split()) else 'content_change',
                'format_errors':format_errors,'first_mismatch':{'source_offset':position,'output_offset':output_offset,
                'expected':text[position:position+30],'actual':raw[output_offset:output_offset+30]},'source_characters_consumed':position}
    if position!=len(text):return {'source_preserved':False,'modification_kind':'whitespace_only' if ''.join(text.split())==''.join(raw.replace('§','').split()) else 'content_change',
        'format_errors':format_errors,'first_mismatch':{'source_offset':position,'output_offset':len(raw),'expected':text[position:position+30],'actual':''},'source_characters_consumed':position}
    if not format_errors:
        chunks=reconstruct(text,cuts)
        if any(not c['text'].strip() for c in chunks):format_errors.append('whitespace_only_section')
    if any(0<cut<len(text) and text[cut-1].isalnum() and text[cut].isalnum() for cut in cuts):format_errors.append('within_word_separator')
    return {'source_preserved':True,'format_errors':sorted(set(format_errors)),'boundary_offsets':cuts,'source_characters_consumed':position}


def call(case,shots,method,demo,templates,config,output,cli):
    directory=output/f'{shots}-shot'/case['id']/method;directory.mkdir(parents=True,exist_ok=False)
    positions=candidates(case['text'],'punctuation-lines')
    user=templates[method].replace('__SOURCE__',case['text']) if method=='copy' else templates[method].replace('__MARKED_SOURCE__',marked_source(case['text'],positions))
    prompt=prompt_text(user,demo,method)
    (directory/'prompt.txt').write_text(prompt,encoding='utf-8')
    command=[cli,'run','--standalone','--model',MODEL,'--agent','review-sections','--format','json']
    result={'id':case['id'],'appid':case['appid'],'review_id':case['review_id'],'shots':shots,'method':method,'text_sha256':case['text_sha256'],
        'candidate_policy':'punctuation-lines','candidate_positions':positions,'prompt_sha256':sha(prompt),'prompt_text':prompt,
        'status':'running','constraint':'Prompt-only generation; strict post-validation; no token-level logit mask or repair'}
    start=time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix='review-cloud-') as temporary:
            environment={**os.environ,'PWD':temporary,'OPENCODE_CONFIG_CONTENT':json.dumps(config)}
            response=subprocess.run(command,cwd=temporary,env=environment,input=prompt,capture_output=True,text=True,timeout=180)
            (directory/'events.jsonl').write_text(response.stdout);(directory/'stderr.txt').write_text(response.stderr)
            result['returncode']=response.returncode
            if response.returncode:raise ValueError('opencode returned nonzero exit status')
            raw,session=parse_events(response.stdout);result.update(raw_response=raw,session_id=session)
            exported=subprocess.run([cli,'session','export','--standalone',session],cwd=temporary,env=environment,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=30)
            if exported.returncode:raise ValueError('Could not export cloud session metadata')
            (directory/'session.json').write_text(exported.stdout)
            transcript=json.loads(exported.stdout)
            assistant=[m for m in transcript.get('messages',[]) if m.get('type')=='assistant']
            if not assistant:raise ValueError('Missing exported assistant metadata')
            if any(m.get('model',{}).get('providerID')!='opencode-go' or m.get('model',{}).get('id')!='deepseek-v4.1-flash' for m in assistant):
                raise ValueError('Cloud provider/model differs from requested model')
            if any(p.get('type') in ('tool','tool-call') for m in transcript.get('messages',[]) for p in m.get('content',[])):raise ValueError('Exported cloud transcript contains a tool call')
            users=[m for m in transcript.get('messages',[]) if m.get('type')=='user']
            if len(users)!=1 or users[0].get('files'):raise ValueError('Unexpected cloud user context')
            if users[0]['text']!=prompt:raise ValueError('CLI altered or appended to submitted prompt')
            if any(m.get('finish')!='stop' for m in assistant):raise ValueError('Cloud response did not finish normally')
            transcript_text=''.join(part['text'] for m in assistant for part in m.get('content',[]) if part.get('type')=='text')
            if transcript_text!=raw:raise ValueError('CLI event text differs from exported assistant answer')
            result['actual_user_text']=users[0]['text']
            result['assistant_metadata']=[{k:m.get(k) for k in ('model','finish','tokens','cost','time')} for m in assistant]
            if method=='copy':
                result['copy_check']=check_copy(case['text'],raw)
                if not result['copy_check']['source_preserved']:raise ValueError('Model modified or truncated the original review')
                if result['copy_check']['format_errors']:raise ValueError('Model violated section marker rules')
                offsets=result['copy_check']['boundary_offsets']
            else:offsets=strict_ids(raw,positions)
            chunks=reconstruct(case['text'],offsets)
            if ''.join(c['text'] for c in chunks).encode()!=case['text'].encode():raise ValueError('Original source bytes differ')
            for chunk in chunks:chunk.update(start_utf8_byte=len(case['text'][:chunk['start']].encode()),end_utf8_byte=len(case['text'][:chunk['end']].encode()))
            result.update(boundary_offsets=offsets,chunks=chunks,status='complete')
    except Exception as exc:
        result['status']='failed';result['error']=f'{type(exc).__name__}: {exc}'
    result['seconds']=time.perf_counter()-start
    (directory/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result


def run(output):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    panel_path=ROOT/'cohorts/real-reviews-30.json';panel=json.loads(panel_path.read_text())
    templates={n:(ROOT/'templates'/f'llm-section-{n}.txt').read_text() for n in ('system','copy','ids')}
    demos={shots:load_demonstrations(DEFAULT_EXAMPLES,shots,'punctuation-lines',templates,panel) for shots in (0,1,4)}
    config={'$schema':'https://opencode.ai/config.json','autoupdate':False,'share':'disabled','permission':{'*':'deny'},
        'agent':{'review-sections':{'description':'Pure text review segmentation; no tools','mode':'primary','temperature':0,
            'prompt':templates['system'],'permission':{'*':'deny'},'tools':{'*':False}}}}
    (output/'opencode-config.json').write_text(json.dumps(config,indent=2)+'\n')
    implementation=output/'implementation';implementation.mkdir()
    files={n:ROOT/n for n in ('run_cloud_sections.py','llm_demonstrations.py','llm_constraints.py')};files['llm-examples.json']=DEFAULT_EXAMPLES
    for name,path in files.items():(implementation/name).write_bytes(path.read_bytes())
    cli=shutil.which('opencode')
    if not cli:raise ValueError('opencode CLI unavailable')
    record={'kind':'cloud_review_segmentation','status':'running','model':MODEL,'panel_path':str(panel_path),'panel_sha256':hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        'cli':cli,'cli_version':subprocess.run([cli,'--version'],capture_output=True,text=True,check=True).stdout.strip(),
        'shots':[0,1,4],'methods':['copy','ids'],'demonstrations':{str(k):v for k,v in demos.items()},'templates':templates,'config':config,'workers':2,
        'scope':'Fresh opencode sessions; prompt-only copy and IDs with strict post-validation; failures retained, never repaired. Few-shot messages are serialized as labelled examples in one CLI user prompt. This is not logit-constrained decoding.',
        'implementation_sha256':{name:hashlib.sha256((implementation/name).read_bytes()).hexdigest() for name in files},'results':[]}
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures={executor.submit(call,case,shots,method,demos[shots],templates,config,output,cli):(shots,case['id'],method) for shots in (0,1,4) for case in panel['cases'] for method in ('copy','ids')}
            for future in as_completed(futures):
                result=future.result();record['results'].append(result)
                (output/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
                print('Cloud',result['shots'],result['id'],result['method'],result['status'],len(result.get('chunks',[])),'sections',round(result['seconds'],2),'seconds',result.get('error',''),flush=True)
        record['results'].sort(key=lambda r:((0,1,4).index(r['shots']),next(i for i,c in enumerate(panel['cases']) if c['id']==r['id']),r['method']))
        record['status']='complete' if all(r['status']=='complete' for r in record['results']) else 'complete_with_failures'
    finally:(output/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.output)
