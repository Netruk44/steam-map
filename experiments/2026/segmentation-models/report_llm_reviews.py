#!/usr/bin/env python3
"""Audit local constrained LLM output and export an inspectable source-preserving report."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import statistics

from llm_constraints import candidates,ids_to_offsets,reconstruct
ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_result(result,case,method,decode):
    text=case['text']
    if result['status']!='complete':raise ValueError('Incomplete segmentation cannot be reported')
    offsets=result['boundary_offsets']
    expected=reconstruct(text,offsets)
    if [{key:c[key] for key in ('start','end','text')} for c in result['chunks']]!=expected:raise ValueError('Source slice mismatch')
    for c in result['chunks']:
        if c['start_utf8_byte']!=len(text[:c['start']].encode()) or c['end_utf8_byte']!=len(text[:c['end']].encode()):raise ValueError('UTF-8 offset mismatch')
    generated=[step['token'] for step in result['generated_steps']]
    if len(generated)!=result['generated_tokens']:raise ValueError('Generated token count mismatch')
    if decode(result['prompt_token_ids'])!=result['prompt_text']:raise ValueError('Prompt tokenization changed recorded text')
    if method=='copy':
        source=result['source_token_ids'];position=0;cuts=[];last_insert=False
        if decode(source)!=text:raise ValueError('Source tokenizer is not lossless')
        if generated!=[a['token'] for a in result['actions']]:raise ValueError('Generated trace differs from action trace')
        for action in result['actions']:
            if action['source_token_index']!=position:raise ValueError('Source token order differs')
            if action['action']=='copy':
                if position>=len(source) or action['token']!=source[position]:raise ValueError('Source copied incorrectly')
                position+=1;last_insert=False
            elif action['action']=='insert_separator':
                if last_insert or not 0<position<len(source) or action['token']!=result['separator_token_id']:raise ValueError('Invalid separator transition')
                offset=action['offset']
                if decode(source[:position])!=text[:offset] or decode(source[position:])!=text[offset:]:raise ValueError('Separator splits a source character')
                cuts.append(offset);last_insert=True
            else:raise ValueError('Unknown constrained action')
        if position!=len(source) or cuts!=offsets:raise ValueError('Source truncated or boundaries changed')
        if decode(generated)!=result['generated_text'] or result['generated_text']!=result['separator_text'].join(c['text'] for c in expected):raise ValueError('Rendered output differs from exact constrained copy')
    else:
        positions=candidates(text,result['candidate_policy'])
        if positions!=result['candidate_positions']:raise ValueError('Candidate mapping differs')
        if ids_to_offsets(result['raw_response'],positions)!=offsets or decode(generated)!=result['raw_response']:raise ValueError('Boundary IDs do not match original source offsets')


def export(input_path,output):
    input_path=input_path.resolve(strict=True);record=json.loads(input_path.read_text())
    if record['status']!='complete':raise ValueError('Requires a complete LLM experiment; no partial-case fallback')
    panel_path=Path(record['panel_path']);panel=json.loads(panel_path.read_text())
    if digest(panel_path)!=record['panel_sha256']:raise ValueError('Frozen panel differs')
    cases=[c for c in panel['cases'] if c['id'] in record['selected_case_ids']]
    if [c['id'] for c in cases]!=[c['id'] for c in record['cases']]:raise ValueError('Result/source membership differs')
    for name,checksum in record['implementation_sha256'].items():
        if digest(input_path.parent/'implementation'/name)!=checksum:raise ValueError('Implementation snapshot differs')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(record['checkpoint']['directory'],local_files_only=True)
    tokenizer.backend_tokenizer.normalizer=None
    decode=lambda ids:tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    for case,row in zip(cases,record['cases']):
        if hashlib.sha256(case['text'].encode()).hexdigest()!=row['text_sha256']:raise ValueError('Source text differs')
        if set(row['results'])!=set(record['methods']):raise ValueError('Missing experiment arm')
        for method,result in row['results'].items():validate_result(result,case,method,decode)
    summaries={}
    for method in record['methods']:
        values=[row['results'][method] for row in record['cases']];lengths=[len(c['text'].strip()) for v in values for c in v['chunks']]
        summaries[method]={'reviews':len(values),'chunks':len(lengths),'unchanged_whole_reviews':sum(len(v['chunks'])==1 for v in values),
            'pooled_median_chunk_characters':statistics.median(lengths),
            'equal_review_median_chunk_characters':statistics.median(statistics.median(len(c['text'].strip()) for c in v['chunks']) for v in values),
            'seconds':sum(v['seconds'] for v in values),'generated_tokens':sum(v['generated_tokens'] for v in values),
            'peak_mlx_bytes':max(v['peak_mlx_bytes'] for v in values)}
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    data={'scope':'Mechanical source conservation is verified; semantic quality is unlabelled. Candidate policies give different allowed boundary sets.',
        'summary':summaries,'panel':panel,'experiment':record}
    (output/'metrics.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (output/'index.html').write_text(render(data),encoding='utf-8')
    manifest={'kind':'llm_segmentation_report','status':'complete','input':{'file':str(input_path),'sha256':digest(input_path)},
        'implementation_sha256':digest(Path(__file__)),'panel_sha256':digest(panel_path),
        'checks':['All selected sources and both complete arms','Byte-exact original source reconstruction','Source token replay in order exactly once',
            'No illegal insertion transitions or partial Unicode cuts','Generated output matches source plus inserted markers',
            'Canonical boundary-ID response maps to known ascending source offsets','Original prompt/token round-trip','Recorded implementation snapshots'],
        'files':{name:digest(output/name) for name in ('metrics.json','index.html')}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output


def render(data):
    e=html.escape;record=data['experiment'];cases={c['id']:c for c in data['panel']['cases']}
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Local LLM review sections</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1450px;margin:32px auto;padding:0 20px;background:#f4f7f6;color:#203c3c}table{width:100%;border-collapse:collapse;background:white}th,td{padding:12px;text-align:left;border-bottom:1px solid #d6e0dd;vertical-align:top}details{background:white;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:650}.models{display:grid;grid-template-columns:1fr 1fr;gap:16px}.chunk{white-space:pre-wrap;overflow-wrap:anywhere;padding:10px;border-left:3px solid #218d80;background:#edf7f4;margin:8px 0}.source{white-space:pre-wrap;overflow-wrap:anywhere;max-height:32rem;overflow:auto}.offset{font-size:11px;color:#647}.result{max-height:42rem;overflow:auto}.notice{padding:12px;background:#fff1df}a{color:#087e73}pre{white-space:pre-wrap;overflow-wrap:anywhere}details:target>summary{background:#dff3ec}@media(max-width:900px){.models{display:block}}</style>',
        '<h1>Local LLM: source-preserving review sections</h1><p>'+e(record['checkpoint']['repository'])+' · '+str(len(record['cases']))+' complete original reviews · MLX Metal · greedy decoding · thinking disabled.</p>',
        '<p>'+e(data['scope'])+'</p><p><a href="metrics.json">All prompts, constraints, token traces and source slices</a> · <a href="manifest.json">Audit checksums</a></p>',
        '<table><tr><th>Arm</th><th>Reviews</th><th>Chunks</th><th>Median chars, pooled / equal review</th><th>Case seconds</th><th>Peak MLX GiB</th></tr>']
    for method,row in data['summary'].items():
        parts.append(f'<tr><td>{e(method)}</td><td>{row["reviews"]}</td><td>{row["chunks"]}</td><td>{row["pooled_median_chunk_characters"]} / {row["equal_review_median_chunk_characters"]}</td><td>{row["seconds"]:.2f}</td><td>{row["peak_mlx_bytes"]/2**30:.2f}</td></tr>')
    parts.append('</table><p>Peak MLX allocation is not total system/process memory. Case times include prompt prefill and constraint work, exclude model loading, and are not a quality score.</p>')
    parts.append('<div class="notice">Copy: only the next source token or § is legal; no whitespace-only sections are allowed. IDs: only valid ascending candidate IDs are legal. This run uses <strong>'+e(record['configuration'].get('candidate_policy','words'))+'</strong> candidates. The denser all-word pilot remains separate. Candidate restrictions differ from token-level copying, so the two arms are not identical searches. The tokenizer’s NFC normalization was disabled to retain original Unicode exactly.</div>')
    parts.append('<h2>Review cases for discussion</h2><ul>')
    selected={'1366540-172016042':'Praise, negation and caveats','1644940-150471579':'Mixed inventory/travel assessment',
        '1644940-150560089':'Long review with markup','526870-153423546':'Unicode stress case','427520-186258911':'Short praise and price complaint'}
    for case_id,label in selected.items():
        if case_id in record['selected_case_ids']:parts.append('<li><a href="#case-'+case_id+'">'+e(label)+'</a></li>')
    parts.append('</ul>')
    for row in record['cases']:
        case=cases[row['id']]
        parts.append('<details id="case-'+row['id']+'"><summary>'+e(case['title'])+' — review '+str(case['review_id'])+'</summary><details><summary>Full original review</summary><div class="source">'+e(case['text'])+'</div></details><div class="models">')
        for method,result in row['results'].items():
            parts.append('<section><h3>'+e(method)+'</h3><p>'+f'{len(result["chunks"])} sections · {result["prompt_tokens"]} prompt tokens · {result["generated_tokens"]} output tokens · {result["seconds"]:.2f} seconds'+'</p><div class="result">')
            for c in result['chunks']:parts.append('<div class="chunk"><span class="offset">'+f'{c["start"]}:{c["end"]}'+'</span> '+e(c['text'])+'</div>')
            parts.append('</div>')
            if method=='ids':parts.append('<details><summary>Selected IDs and candidate offsets</summary><pre>'+e(result['raw_response'])+'</pre><pre>'+e(json.dumps(result['candidate_positions']))+'</pre></details>')
            parts.append('</section>')
        parts.append('</div></details>')
    parts.append('<script>function reveal(){const node=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(node&&node.tagName==="DETAILS")node.open=true;}addEventListener("hashchange",reveal);reveal();</script></html>')
    return ''.join(parts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(export(args.input,args.output))
