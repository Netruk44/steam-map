#!/usr/bin/env python3
"""Audit two matched LLM experiments and export their original-source sections side by side."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import tempfile

from report_llm_reviews import export

ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def matched(baseline,candidate):
    for key in ('panel_sha256','selected_case_ids','methods','templates','configuration','software','tokenizer_runtime_policy'):
        if baseline[key]!=candidate[key]:raise ValueError('Experiment control differs: '+key)
    if baseline['status']!='complete' or candidate['status']!='complete':raise ValueError('Comparison requires complete runs')
    if [c['id'] for c in baseline['cases']]!=[c['id'] for c in candidate['cases']]:raise ValueError('Case membership differs')
    for old,new in zip(baseline['cases'],candidate['cases']):
        for key in ('appid','review_id','text_sha256'):
            if old[key]!=new[key]:raise ValueError('Source identity differs')
        for method in baseline['methods']:
            left=old['results'][method];right=new['results'][method]
            for key in ('prompt_text','prompt_token_ids','constraint'):
                if left[key]!=right[key]:raise ValueError('Rendered prompt or constraint differs: '+key)
            if method=='copy':
                for key in ('source_token_ids','separator_token_id','separator_text','safe_internal_token_boundaries'):
                    if left[key]!=right[key]:raise ValueError('Copy boundary space differs: '+key)
            else:
                for key in ('candidate_positions','candidate_policy'):
                    if left[key]!=right[key]:raise ValueError('Candidate space differs: '+key)


def comparison_data(old,new):
    baseline=old['experiment'];candidate=new['experiment'];matched(baseline,candidate)
    changes={}
    for method in baseline['methods']:
        pairs=[(a['results'][method],b['results'][method]) for a,b in zip(baseline['cases'],candidate['cases'])]
        changes[method]={
            'reviews_with_changed_boundaries':sum(a['boundary_offsets']!=b['boundary_offsets'] for a,b in pairs),
            'reviews_with_more_sections':sum(len(b['chunks'])>len(a['chunks']) for a,b in pairs),
            'reviews_with_fewer_sections':sum(len(b['chunks'])<len(a['chunks']) for a,b in pairs),
            'newly_split_reviews':sum(len(a['chunks'])==1 and len(b['chunks'])>1 for a,b in pairs),
            'newly_whole_reviews':sum(len(a['chunks'])>1 and len(b['chunks'])==1 for a,b in pairs)}
        if method=='ids':
            for label,index in (('baseline',0),('candidate',1)):
                values=[pair[index] for pair in pairs]
                changes[method][label+'_selecting_all_nonempty_candidates']=sum(bool(v['candidate_positions']) and len(v['boundary_offsets'])==len(v['candidate_positions']) for v in values)
    return {'scope':'Matched original sources, prompts, source token IDs, candidate positions, constraints and runtime settings. Model version and size both change; boundary changes are not semantic accuracy scores.',
        'summary':{'baseline':old['summary'],'candidate':new['summary']},'changes':changes,
        'baseline':baseline,'candidate':candidate,'panel':old['panel']}


def render(data):
    e=html.escape;old=data['baseline'];new=data['candidate']
    labels={'baseline':old['checkpoint']['repository'],'candidate':new['checkpoint']['repository']}
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Qwen review segmentation comparison</title><style>body{font:16px/1.6 system-ui;max-width:1500px;margin:32px auto;padding:0 20px;background:#f4f7f6;color:#203c3c}a{color:#087e73}table{width:100%;border-collapse:collapse;background:white}th,td{padding:10px;text-align:left;border-bottom:1px solid #d6e0dd;vertical-align:top}details{background:white;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:650}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}.chunks{max-height:42rem;overflow:auto}.chunk,.source{white-space:pre-wrap;overflow-wrap:anywhere}.chunk{padding:10px;border-left:3px solid #218d80;background:#edf7f4;margin:8px 0}.source{max-height:32rem;overflow:auto}.offset{font-size:11px;color:#647}.notice{padding:12px;background:#fff1df}pre{white-space:pre-wrap;overflow-wrap:anywhere}details:target>summary{background:#dff3ec}@media(max-width:900px){.pair{display:block}}</style>',
        '<h1>Qwen3.5-9B vs Qwen3.8-27B: review sections</h1><p>'+e(data['scope'])+'</p>',
        '<p>30 complete original reviews · both arms · MLX Metal · greedy decoding · thinking disabled · punctuation/line candidates for IDs.</p>',
        '<p><a href="metrics.json">Full source, prompts, traces and comparison metrics</a> · <a href="manifest.json">Audit checksums</a></p>',
        '<div class="notice">Every section below is an exact original-source slice. Source conservation is verified for both models. Fewer or more sections alone does not establish quality. Peak MLX allocation excludes other process/system memory; case times exclude checkpoint loading.</div>',
        '<table><tr><th>Model / arm</th><th>Sections</th><th>Reviews left whole</th><th>Median chars, pooled / equal review</th><th>Case seconds</th><th>Peak MLX GiB</th></tr>']
    for label in ('baseline','candidate'):
        for method,row in data['summary'][label].items():
            parts.append(f'<tr><td>{e(labels[label])} / {e(method)}</td><td>{row["chunks"]}</td><td>{row["unchanged_whole_reviews"]}</td><td>{row["pooled_median_chunk_characters"]} / {row["equal_review_median_chunk_characters"]}</td><td>{row["seconds"]:.2f}</td><td>{row["peak_mlx_bytes"]/2**30:.2f}</td></tr>')
    parts.append('</table><h2>Boundary changes</h2><pre>'+e(json.dumps(data['changes'],indent=2))+'</pre><h2>Cases for discussion</h2><ul>')
    selected={'1366540-172016042':'Dyson Sphere Program: praise, negation and caveats','1644940-150471579':'Loddlenaut: mixed inventory/travel assessment',
        '1644940-150560089':'Loddlenaut: long review with markup','3240220-189414007':'GTA: long migration review',
        '526870-153423546':'Satisfactory: Unicode stress case','427520-186258911':'Factorio: short praise and price complaint'}
    for case_id,label in selected.items():
        if case_id in old['selected_case_ids']:parts.append('<li><a href="#case-'+case_id+'">'+e(label)+'</a></li>')
    parts.append('</ul>');cases={c['id']:c for c in data['panel']['cases']}
    for left,right in zip(old['cases'],new['cases']):
        case=cases[left['id']]
        counts=' · '.join(method+': '+str(len(left['results'][method]['chunks']))+' → '+str(len(right['results'][method]['chunks'])) for method in old['methods'])
        parts.append('<details id="case-'+left['id']+'"><summary>'+e(case['title'])+' — review '+str(case['review_id'])+' · '+e(counts)+'</summary><details><summary>Full original review</summary><div class="source">'+e(case['text'])+'</div></details>')
        for method in old['methods']:
            same=left['results'][method]['boundary_offsets']==right['results'][method]['boundary_offsets']
            parts.append('<h3>'+e(method)+' — '+('identical boundaries' if same else 'changed boundaries')+'</h3><div class="pair">')
            for label,row in (('baseline',left),('candidate',right)):
                result=row['results'][method]
                parts.append('<section><h4>'+e(labels[label])+'</h4><p>'+str(len(result['chunks']))+' sections</p><div class="chunks">')
                for c in result['chunks']:
                    parts.append('<div class="chunk"><span class="offset">'+str(c['start'])+':'+str(c['end'])+'</span> '+e(c['text'])+'</div>')
                parts.append('</div>')
                if method=='ids':parts.append('<details><summary>Selected boundary IDs</summary><pre>'+e(result['raw_response'])+'</pre></details>')
                parts.append('</section>')
            parts.append('</div>')
        parts.append('</details>')
    parts.append('<script>function reveal(){const node=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(node&&node.tagName==="DETAILS")node.open=true;}addEventListener("hashchange",reveal);reveal();</script></html>')
    return ''.join(parts)


def compare(baseline,candidate,output):
    paths=[baseline.resolve(strict=True),candidate.resolve(strict=True)]
    if output.exists():raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as directory:
        datasets=[]
        for index,path in enumerate(paths):
            report=export(path,Path(directory)/str(index))
            datasets.append(json.loads((report/'metrics.json').read_text()))
    data=comparison_data(*datasets)
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'metrics.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (output/'index.html').write_text(render(data),encoding='utf-8')
    manifest={'kind':'matched_llm_segmentation_comparison','status':'complete',
        'inputs':{key:{'file':str(path),'sha256':digest(path)} for key,path in zip(('baseline','candidate'),paths)},
        'implementation_sha256':{name:digest(ROOT/name) for name in ('compare_llm_runs.py','report_llm_reviews.py','llm_constraints.py')},
        'checks':['Both runs independently passed report source/token replay','Identical panel, prompts, source tokens and candidate spaces',
            'Identical methods, templates, software and runtime settings','Model version and size are not isolated factors'],
        'files':{name:digest(output/name) for name in ('metrics.json','index.html')}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'report':str(output),'summary':data['summary'],'changes':data['changes']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();compare(args.baseline,args.candidate,args.output)
