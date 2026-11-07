#!/usr/bin/env python3
"""Audit zero/one/four-shot controls and compare both local models on the frozen review panel."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import tempfile

from llm_constraints import candidates,marked_source,safe_token_offsets
from llm_demonstrations import load_demonstrations,messages,validate_tokenization
from report_llm_reviews import export

ROOT=Path(__file__).resolve().parent
MODELS=('qwen35-9b','qwen38-27b')
SHOTS=(0,1,4)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_audit(path,data):
    from transformers import AutoTokenizer
    record=data['experiment'];panel=data['panel'];demo=record.get('demonstrations');templates={k:v['text'] for k,v in record['templates'].items()}
    for item in record['templates'].values():
        if hashlib.sha256(item['text'].encode()).hexdigest()!=item['sha256']:raise ValueError('Prompt template identity differs')
    if demo:
        rebuilt=load_demonstrations(path.parent/'implementation/llm-examples.json',demo['count'],record['configuration']['candidate_policy'],templates,panel)
        rebuilt['file']=demo['file']
        if rebuilt!=demo:raise ValueError('Demonstration content differs from frozen example file')
    tokenizer=AutoTokenizer.from_pretrained(record['checkpoint']['directory'],local_files_only=True)
    tokenizer.backend_tokenizer.normalizer=None
    decode=lambda ids:tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    validate_tokenization(demo,tokenizer,decode,safe_token_offsets)
    cases={case['id']:case for case in panel['cases']}
    for row in record['cases']:
        text=cases[row['id']]['text']
        for method,result in row['results'].items():
            user=templates[method]
            if method=='copy':user=user.replace('__SOURCE__',text)
            else:user=user.replace('__MARKED_SOURCE__',marked_source(text,candidates(text,record['configuration']['candidate_policy'])))
            prompt=tokenizer.apply_chat_template(messages(templates['system'],user,demo,method),tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if prompt!=result['prompt_text'] or tokenizer.encode(prompt,add_special_tokens=False)!=result['prompt_token_ids']:
                raise ValueError('Saved prompt does not match declared demonstrations and unchanged evaluation request')


def controls(baseline,candidate):
    for key in ('panel_sha256','selected_case_ids','methods','templates','configuration','software','tokenizer_runtime_policy','checkpoint'):
        if baseline[key]!=candidate[key]:raise ValueError('Few-shot control differs: '+key)
    if baseline['status']!='complete' or candidate['status']!='complete':raise ValueError('Incomplete experiment')
    if [r['id'] for r in baseline['cases']]!=[r['id'] for r in candidate['cases']]:raise ValueError('Review membership differs')
    for old,new in zip(baseline['cases'],candidate['cases']):
        for key in ('appid','review_id','text_sha256'):
            if old[key]!=new[key]:raise ValueError('Source identity differs')
        for method in baseline['methods']:
            keys=('constraint','source_token_ids','separator_token_id','separator_text','safe_internal_token_boundaries') if method=='copy' else ('constraint','candidate_policy','candidate_positions')
            for key in keys:
                if old['results'][method][key]!=new['results'][method][key]:raise ValueError('Boundary space or decoding constraint differs: '+key)


def changes(baseline,candidate,method):
    pairs=[(a['results'][method],b['results'][method]) for a,b in zip(baseline['cases'],candidate['cases'])]
    result={'changed_reviews':sum(a['boundary_offsets']!=b['boundary_offsets'] for a,b in pairs),
        'more_sections':sum(len(b['chunks'])>len(a['chunks']) for a,b in pairs),
        'fewer_sections':sum(len(b['chunks'])<len(a['chunks']) for a,b in pairs)}
    if method=='ids':
        result['selects_all_nonempty_candidates']=sum(bool(b['candidate_positions']) and len(b['boundary_offsets'])==len(b['candidate_positions']) for _,b in pairs)
    return result


def render(data):
    e=html.escape
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review segmentation: zero, one and four shots</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1600px;margin:32px auto;padding:0 20px;background:#f4f7f6;color:#203c3c}a{color:#087e73}table{width:100%;border-collapse:collapse;background:white}th,td{padding:9px;text-align:left;border-bottom:1px solid #d6e0dd;vertical-align:top}details{background:white;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:650}.triple{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.chunks{max-height:38rem;overflow:auto}.chunk,.source{white-space:pre-wrap;overflow-wrap:anywhere}.chunk{padding:10px;border-left:3px solid #218d80;background:#edf7f4;margin:8px 0}.source{max-height:30rem;overflow:auto}.offset{font-size:11px;color:#647}.notice{padding:12px;background:#fff1df}pre{white-space:pre-wrap;overflow-wrap:anywhere}details:target>summary{background:#dff3ec}@media(max-width:1000px){.triple{display:block}}</style>',
        '<h1>Review sections: zero-shot, one-shot and four-shot prompts</h1><p>Qwen3.5-9B and Qwen3.8-27B · 30 frozen original reviews · copy and boundary-ID arms.</p>',
        '<p><a href="metrics.json">All original sources, prompts, examples and token traces</a> · <a href="manifest.json">Audit checksums</a></p>',
        '<div class="notice">Only the demonstrated chat examples change within each model. System instructions, final review request, source/candidate boundaries, checkpoints and decoding settings match the zero-shot baseline. All source bytes are preserved. Counts and boundary changes are not semantic accuracy scores. Model-native chat templates serialize the same demonstrations differently; Qwen3.8 includes empty closed thinking blocks in historical assistant turns.</div>',
        '<h2>Summary</h2><table><tr><th>Model</th><th>Arm</th><th>Shots</th><th>Sections</th><th>Reviews whole</th><th>Median chars, pooled / equal review</th><th>Changed reviews vs zero-shot</th><th>All IDs selected</th><th>Case seconds</th><th>Peak MLX GiB</th></tr>']
    for model in MODELS:
        for method in ('copy','ids'):
            for shots in SHOTS:
                row=data['runs'][model][str(shots)]['summary'][method];change=data['changes'][model][str(shots)][method]
                parts.append(f'<tr><td>{e(model)}</td><td>{method}</td><td>{shots}</td><td>{row["chunks"]}</td><td>{row["unchanged_whole_reviews"]}</td><td>{row["pooled_median_chunk_characters"]} / {row["equal_review_median_chunk_characters"]}</td><td>{change["changed_reviews"]}</td><td>{change.get("selects_all_nonempty_candidates","—")}</td><td>{row["seconds"]:.2f}</td><td>{row["peak_mlx_bytes"]/2**30:.2f}</td></tr>')
    parts.append('</table><p>Character summaries trim outer whitespace; saved sections retain it. Timings exclude model loading and come from sequential historical/new runs, not a controlled throughput benchmark. MLX allocation is not total process/system memory.</p><h2>The demonstrations</h2><p>One-shot uses the first example. Four-shot uses all four in this frozen order. No examples were taken from the review panel or revised after inspecting these outputs. Effects of count, example content and order are not isolated.</p>')
    demo=data['runs'][MODELS[0]]['4']['experiment']['demonstrations']
    for example in demo['examples']:
        parts.append('<details><summary>'+e(example['id'])+'</summary><p>'+e(example['purpose'])+'</p>')
        for index,section in enumerate(example['sections'],1):parts.append('<div class="chunk"><span class="offset">Expected section '+str(index)+'</span> '+e(section)+'</div>')
        parts.append('<p>ID answer: <code>'+e(example['raw_ids'])+'</code></p></details>')
    selected={'1366540-172016042':'Dyson Sphere Program: qualifications and pro/con points','1644940-150471579':'Loddlenaut: several inventory/travel complaints',
        '1644940-150560089':'Loddlenaut: long markup review','1472660-92821404':'No Place Like Home: long mixed assessment',
        '3240220-189414007':'GTA: migration complaint','427520-186258911':'Factorio: short praise and price complaint',
        '526870-153423546':'Satisfactory: Unicode stress case'}
    parts.append('<h2>Cases for discussion</h2><ul>')
    for cid,label in selected.items():parts.append('<li><a href="#case-'+cid+'">'+e(label)+'</a></li>')
    parts.append('</ul>')
    rows={model:{str(shots):{row['id']:row for row in data['runs'][model][str(shots)]['experiment']['cases']} for shots in SHOTS} for model in MODELS}
    for case in data['panel']['cases']:
        cid=case['id'];parts.append('<details id="case-'+cid+'"><summary>'+e(case['title'])+' — review '+str(case['review_id'])+'</summary><details><summary>Full original review</summary><div class="source">'+e(case['text'])+'</div></details>')
        for model in MODELS:
            for method in ('copy','ids'):
                counts=' → '.join(str(len(rows[model][str(shots)][cid]['results'][method]['chunks'])) for shots in SHOTS)
                parts.append('<details><summary>'+e(model)+' / '+method+' · sections 0 → 1 → 4 shots: '+counts+'</summary><div class="triple">')
                for shots in SHOTS:
                    result=rows[model][str(shots)][cid]['results'][method]
                    parts.append('<section><h3>'+str(shots)+'-shot</h3><p>'+str(len(result['chunks']))+' sections</p><div class="chunks">')
                    for chunk in result['chunks']:parts.append('<div class="chunk"><span class="offset">'+str(chunk['start'])+':'+str(chunk['end'])+'</span> '+e(chunk['text'])+'</div>')
                    parts.append('</div>')
                    if method=='ids':parts.append('<details><summary>Selected IDs</summary><pre>'+e(result['raw_response'])+'</pre></details>')
                    parts.append('</section>')
                parts.append('</div></details>')
        parts.append('</details>')
    parts.append('<script>function reveal(){const node=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(node&&node.tagName==="DETAILS")node.open=true;}addEventListener("hashchange",reveal);reveal();</script></html>')
    return ''.join(parts)


def build(base,output):
    base=base.resolve(strict=True);output=output.resolve()
    if output.exists():raise FileExistsError(output)
    plan=json.loads((base/'plan.json').read_text())
    if plan['status']!='complete':raise ValueError('Requires all four complete shot runs')
    paths={model:{'0':ROOT/('outputs/llm-qwen35-9b/real-reviews-30-v2/results.json' if model==MODELS[0] else 'outputs/llm-qwen38-27b/real-reviews-30/results.json'),
        **{str(shots):base/model/f'{shots}-shot/results.json' for shots in (1,4)}} for model in MODELS}
    data={'scope':'Within-model demonstration comparison; no semantic ground truth','runs':{},'changes':{}}
    with tempfile.TemporaryDirectory() as temporary:
        for model in MODELS:
            data['runs'][model]={};data['changes'][model]={}
            for shots in SHOTS:
                path=paths[model][str(shots)];report=export(path,Path(temporary)/model/str(shots))
                current=json.loads((report/'metrics.json').read_text());prompt_audit(path,current)
                if 'panel' not in data:data['panel']=current['panel']
                if current['panel']!=data['panel']:raise ValueError('Frozen source panel differs')
                demo=current['experiment'].get('demonstrations')
                if (demo['count'] if demo else 0)!=shots:raise ValueError('Incorrect declared shot count')
                if demo and demo['sha256']!=plan['examples_sha256']:raise ValueError('Example file changed across experiment')
                data['runs'][model][str(shots)]={k:current[k] for k in ('summary','experiment')}
                zero=data['runs'][model]['0']['experiment'];controls(zero,current['experiment'])
                data['changes'][model][str(shots)]={method:changes(zero,current['experiment'],method) for method in ('copy','ids')}
    for shots in (1,4):
        a=data['runs'][MODELS[0]][str(shots)]['experiment']['demonstrations'];b=data['runs'][MODELS[1]][str(shots)]['experiment']['demonstrations']
        if a!=b:raise ValueError('Models saw different demonstration messages')
    output.mkdir(parents=True,exist_ok=False)
    (output/'metrics.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (output/'index.html').write_text(render(data),encoding='utf-8')
    manifest={'kind':'llm_shot_comparison','status':'complete','base':str(base),'plan_sha256':digest(base/'plan.json'),
        'inputs':{model:{shots:{'file':str(path),'sha256':digest(path)} for shots,path in values.items()} for model,values in paths.items()},
        'implementation_sha256':{name:digest(ROOT/name) for name in ('report_llm_shots.py','report_llm_reviews.py','llm_demonstrations.py','llm_constraints.py')},
        'checks':['All six runs complete and source/token replays valid','All 360 prompts rebuilt from declared messages',
            'Frozen synthetic examples and executable demonstration copy answers','Identical within-model checkpoints, templates, source/candidate spaces and settings',
            'Identical semantic demonstration messages across models; native chat formatting retained'],
        'files':{name:digest(output/name) for name in ('metrics.json','index.html')}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'report':str(output),'summary':{m:{s:r['summary'] for s,r in v.items()} for m,v in data['runs'].items()},'changes':data['changes']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--base',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.base,args.output)
