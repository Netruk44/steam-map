#!/usr/bin/env python3
"""Audit hosted prompt-only segmentation, retaining rejected copies and measuring modification rates."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import statistics

from llm_constraints import candidates,marked_source,reconstruct
from llm_demonstrations import load_demonstrations
from run_cloud_sections import MODEL,check_copy,parse_events,prompt_text,strict_ids

ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(path):
    path=path.resolve(strict=True);record=json.loads(path.read_text());base=path.parent
    if record['status'] not in ('complete','complete_with_failures'):raise ValueError('Cloud run still incomplete')
    if record['model']!=MODEL or record['shots']!=[0,1,4] or record['methods']!=['copy','ids']:raise ValueError('Cloud experiment identity differs')
    panel_path=Path(record['panel_path']);panel=json.loads(panel_path.read_text())
    if digest(panel_path)!=record['panel_sha256']:raise ValueError('Frozen panel changed')
    expected={(case['id'],shots,method) for case in panel['cases'] for shots in (0,1,4) for method in ('copy','ids')}
    actual=[(r['id'],r['shots'],r['method']) for r in record['results']]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:raise ValueError('Cloud request membership differs')
    for name,checksum in record['implementation_sha256'].items():
        if digest(base/'implementation'/name)!=checksum:raise ValueError('Cloud implementation snapshot differs')
    for shots in (1,4):
        demo=load_demonstrations(base/'implementation/llm-examples.json',shots,'punctuation-lines',record['templates'],panel)
        demo['file']=record['demonstrations'][str(shots)]['file']
        if demo!=record['demonstrations'][str(shots)]:raise ValueError('Cloud demonstrations differ')
    if record['demonstrations']['0'] is not None:raise ValueError('Zero-shot cloud run contains examples')
    if record['config']['agent']['review-sections']['prompt']!=record['templates']['system']:raise ValueError('Cloud system prompt differs')
    if record['config']['agent']['review-sections']['permission']!={'*':'deny'}:raise ValueError('Cloud tools not denied')
    files={};cases={case['id']:case for case in panel['cases']}
    for row in record['results']:
        case=cases[row['id']];directory=base/f'{row["shots"]}-shot'/row['id']/row['method']
        if json.loads((directory/'result.json').read_text())!=row:raise ValueError('Per-request result differs from aggregate')
        for asset in directory.iterdir():
            if asset.is_file():files[str(asset.relative_to(base))]=digest(asset)
        if hashlib.sha256(case['text'].encode()).hexdigest()!=row['text_sha256']:raise ValueError('Cloud source identity differs')
        positions=candidates(case['text'],'punctuation-lines')
        if positions!=row['candidate_positions']:raise ValueError('Cloud candidate positions differ')
        user=(record['templates']['copy'].replace('__SOURCE__',case['text']) if row['method']=='copy' else
            record['templates']['ids'].replace('__MARKED_SOURCE__',marked_source(case['text'],positions)))
        intended=prompt_text(user,record['demonstrations'][str(row['shots'])],row['method'])
        if intended!=row['prompt_text'] or hashlib.sha256(intended.encode()).hexdigest()!=row['prompt_sha256'] or (directory/'prompt.txt').read_bytes().decode('utf-8')!=intended:
            raise ValueError('Cloud prompt differs from frozen condition')
        if 'assistant_metadata' in row:
            raw,session=parse_events((directory/'events.jsonl').read_text())
            if raw!=row['raw_response'] or session!=row['session_id']:raise ValueError('Cloud final response differs from event stream')
            transcript=json.loads((directory/'session.json').read_text())
            users=[m for m in transcript['messages'] if m.get('type')=='user'];assistants=[m for m in transcript['messages'] if m.get('type')=='assistant']
            if len(users)!=1 or users[0]['text']!=intended or users[0].get('files'):raise ValueError('CLI submitted extra or altered input')
            if any(m.get('model',{}).get('providerID')!='opencode-go' or m.get('model',{}).get('id')!='deepseek-v4.1-flash' or m.get('finish')!='stop' for m in assistants):
                raise ValueError('Cloud transcript model or completion identity differs')
            if any(part.get('type') in ('tool','tool-call') for m in transcript['messages'] for part in m.get('content',[])):raise ValueError('Cloud transcript contains tools')
            if ''.join(part['text'] for m in assistants for part in m.get('content',[]) if part.get('type')=='text')!=raw:raise ValueError('Exported answer differs')
        if row['method']=='copy' and 'copy_check' in row:
            check=check_copy(case['text'],row['raw_response'])
            if check!=row['copy_check']:raise ValueError('Copy modification flag differs from replay')
            valid=check['source_preserved'] and not check['format_errors']
            if valid!=(row['status']=='complete'):raise ValueError('Invalid copy accepted or valid copy rejected')
        if row['status']=='complete':
            if 'assistant_metadata' not in row:raise ValueError('Accepted output lacks model/CLI verification')
            offsets=(row['copy_check']['boundary_offsets'] if row['method']=='copy' else strict_ids(row['raw_response'],positions))
            if offsets!=row['boundary_offsets']:raise ValueError('Cloud boundaries differ')
            expected_chunks=reconstruct(case['text'],offsets)
            if [{k:c[k] for k in ('start','end','text')} for c in row['chunks']]!=expected_chunks:raise ValueError('Cloud original-source slices differ')
            for c in row['chunks']:
                if c['start_utf8_byte']!=len(case['text'][:c['start']].encode()) or c['end_utf8_byte']!=len(case['text'][:c['end']].encode()):raise ValueError('Cloud UTF-8 offsets differ')
        elif row['status']!='failed' or 'error' not in row:raise ValueError('Unknown cloud output status')
    return record,panel,files


def summary(record):
    result={}
    for method in ('copy','ids'):
        result[method]={}
        for shots in (0,1,4):
            rows=[r for r in record['results'] if r['method']==method and r['shots']==shots];valid=[r for r in rows if r['status']=='complete']
            lengths=[len(c['text'].strip()) for r in valid for c in r['chunks']]
            modified=[r for r in rows if r.get('copy_check',{}).get('source_preserved') is False]
            observed=[r for r in rows if 'copy_check' in r]
            marker=[r for r in rows if r.get('copy_check',{}).get('source_preserved') is True and r['copy_check']['format_errors']]
            result[method][str(shots)]={'attempts':len(rows),'accepted':len(valid),'failed':len(rows)-len(valid),
                'sections_accepted_only':len(lengths),'whole_accepted_only':sum(len(r['chunks'])==1 for r in valid),
                'median_characters_accepted_only':statistics.median(lengths) if lengths else None,
                'copy_outputs_checked':len(observed),'modified_copies':len(modified),
                'whitespace_only_changes':sum(r['copy_check']['modification_kind']=='whitespace_only' for r in modified),
                'content_changes':sum(r['copy_check']['modification_kind']=='content_change' for r in modified),
                'marker_rule_failures':len(marker),'other_failures':len(rows)-len(valid)-len(modified)-len(marker),
                'modification_rate_of_checked_copies':len(modified)/len(observed) if observed else None,
                'reported_cost':sum(m['cost'] for r in rows for m in r.get('assistant_metadata',[]) if isinstance(m.get('cost'),(int,float))),
                'requests_with_cost_metadata':sum(any(isinstance(m.get('cost'),(int,float)) for m in r.get('assistant_metadata',[])) for r in rows),
                'request_seconds_sum':sum(r['seconds'] for r in rows)}
    return result


def render(data,local_link):
    e=html.escape;record=data['experiment'];panel=data['panel']
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepSeek review sections and verbatim-copy failures</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1600px;margin:32px auto;padding:0 20px;background:#f4f7f6;color:#203c3c}a{color:#087e73}table{width:100%;border-collapse:collapse;background:white}th,td{padding:9px;text-align:left;border-bottom:1px solid #d6e0dd;vertical-align:top}details{background:white;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:650}.triple{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.chunks{max-height:38rem;overflow:auto}.chunk,.source{white-space:pre-wrap;overflow-wrap:anywhere}.chunk{padding:10px;border-left:3px solid #218d80;background:#edf7f4;margin:8px 0}.source{max-height:30rem;overflow:auto}.offset{font-size:11px;color:#647}.notice{padding:12px;background:#fff1df}.failed{background:#ffeded;border-left:3px solid #be3030;padding:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere}details:target>summary{background:#dff3ec}@media(max-width:1000px){.triple{display:block}}</style>',
        '<h1>DeepSeek V4.1 Flash: zero, one and four shots</h1><p>'+e(record['model'])+' through opencode '+e(record['cli_version'])+' · 30 frozen original reviews · prompt-only copy and boundary IDs.</p>',
        '<p><a href="metrics.json">All prompts, raw answers, source slices and flags</a> · <a href="manifest.json">Audit checksums</a> · <a href="'+e(local_link)+'">Local Qwen zero/one/four-shot comparison</a></p>',
        '<div class="notice">Cloud generation has no token-level mask. Exact source reconstruction and marker/ID rules are checked after generation; rejected answers are retained without repair. Whitespace changes count as modifications. Local Qwen copying is constrained during generation. Cloud reasoning, CLI wrapping and provider settings differ, so this is a practical comparison rather than an isolated model-size test.</div>',
        '<h2>Validation and failure rates</h2><table><tr><th>Arm</th><th>Shots</th><th>Accepted / attempted</th><th>Modified copies / checked</th><th>Whitespace / content changes</th><th>Marker errors</th><th>Other failures</th><th>Sections / whole reviews, accepted only</th><th>Reported cost</th></tr>']
    for method in ('copy','ids'):
        for shots in (0,1,4):
            r=data['summary'][method][str(shots)]
            parts.append(f'<tr><td>{method}</td><td>{shots}</td><td>{r["accepted"]} / {r["attempts"]}</td><td>{str(r["modified_copies"])+" / "+str(r["copy_outputs_checked"]) if method=="copy" else "—"}</td><td>{r["whitespace_only_changes"]} / {r["content_changes"]}</td><td>{r["marker_rule_failures"]}</td><td>{r["other_failures"]}</td><td>{r["sections_accepted_only"]} / {r["whole_accepted_only"]}</td><td>${r["reported_cost"]:.4f} ({r["requests_with_cost_metadata"]}/{r["attempts"]} requests)</td></tr>')
    parts.append('</table><p>Section statistics exclude failed outputs; lower counts can reflect fewer accepted reviews. Reported cost comes from exported CLI metadata and may differ from billing. The cloud provider uses its default reasoning mode; local runs disable thinking.</p><h2>Flagged copies</h2><ul>')
    cases={c['id']:c for c in panel['cases']}
    for row in record['results']:
        if row['method']=='copy' and row['status']=='failed':
            kind=row.get('copy_check',{}).get('modification_kind','marker rule or request failure')
            parts.append('<li><a href="#case-'+row['id']+'">'+e(cases[row['id']]['title'])+' / '+str(row['review_id'])+' / '+str(row['shots'])+'-shot</a>: '+e(kind)+'</li>')
    parts.append('</ul><h2>All review cases</h2>');lookup={(r['id'],r['shots'],r['method']):r for r in record['results']}
    for case in panel['cases']:
        parts.append('<details id="case-'+case['id']+'"><summary>'+e(case['title'])+' — review '+str(case['review_id'])+'</summary><p><a href="'+e(local_link)+'#case-'+case['id']+'">Compare local Qwen outputs for this review</a></p><details><summary>Full original review</summary><div class="source">'+e(case['text'])+'</div></details>')
        for method in ('copy','ids'):
            parts.append('<h3>'+method+'</h3><div class="triple">')
            for shots in (0,1,4):
                row=lookup[case['id'],shots,method];parts.append('<section><h4>'+str(shots)+'-shot</h4>')
                if row['status']=='complete':
                    parts.append('<p>'+str(len(row['chunks']))+' sections · accepted</p><div class="chunks">')
                    for c in row['chunks']:parts.append('<div class="chunk"><span class="offset">'+str(c['start'])+':'+str(c['end'])+'</span> '+e(c['text'])+'</div>')
                    parts.append('</div>')
                else:
                    parts.append('<div class="failed">Rejected: '+e(row['error'])+'<pre>'+e(json.dumps(row.get('copy_check',{}),indent=2,ensure_ascii=False))+'</pre></div>')
                parts.append('<details><summary>Raw model answer'+(' (rejected)' if row['status']=='failed' else '')+'</summary><div class="source">'+e(row.get('raw_response','No final answer available'))+'</div></details></section>')
            parts.append('</div>')
        parts.append('</details>')
    parts.append('<script>function reveal(){const node=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(node&&node.tagName==="DETAILS")node.open=true;}addEventListener("hashchange",reveal);reveal();</script></html>')
    return ''.join(parts)


def build(input_path,output):
    input_path=input_path.resolve(strict=True);output=output.resolve()
    if output.exists():raise FileExistsError(output)
    record,panel,files=audit(input_path);data={'summary':summary(record),'experiment':record,'panel':panel}
    local=ROOT/'outputs/llm-shot-experiment-v1/report/index.html'
    if not local.is_file():raise ValueError('Local few-shot comparison report missing')
    output.mkdir(parents=True,exist_ok=False)
    (output/'metrics.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    (output/'index.html').write_text(render(data,os.path.relpath(local,output)),encoding='utf-8')
    manifest={'kind':'cloud_segmentation_with_copy_failure_audit','status':'complete','input':{'file':str(input_path),'sha256':digest(input_path)},
        'request_files':files,'local_report':{'file':str(local),'sha256':digest(local)},
        'implementation_sha256':{n:digest(ROOT/n) for n in ('report_cloud_sections.py','run_cloud_sections.py','llm_constraints.py','llm_demonstrations.py')},
        'checks':['All 180 expected requests, including failures','Exact intended/actual CLI prompts without stdin/argument contamination',
            'Requested model and normal completions verified from exported sessions','No tool calls in accepted transcripts',
            'All accepted source slices exact','Rejected copy flags independently replayed; no repair','Frozen examples and implementation snapshots'],
        'files':{n:digest(output/n) for n in ('metrics.json','index.html')}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'report':str(output),'summary':data['summary']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.input,args.output)
