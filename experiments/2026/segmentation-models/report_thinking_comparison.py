#!/usr/bin/env python3
"""Audit saved thinking runs and compare all bounded segmentation conditions offline."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import statistics

from llm_constraints import candidates, marked_source, reconstruct
from llm_demonstrations import load_demonstrations, messages
from report_llm_reviews import validate_result
from report_llm_shots import prompt_audit
from report_cloud_sections import audit as audit_cloud
from report_bounded_reviews import validate_result as validate_bounded

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_offsets(text, offsets):
    """Compare cuts across whitespace runs without changing the saved partitions."""
    return sorted({len(text[:offset].rstrip()) for offset in offsets})


def compare(left, right, cases):
    common = [cid for cid in cases if left.get(cid, {}).get('status') == 'complete'
              and right.get(cid, {}).get('status') == 'complete']
    exact = canonical = more = fewer = 0
    changed = []
    for cid in common:
        a, b = left[cid], right[cid]
        exact += a['boundary_offsets'] == b['boundary_offsets']
        same = canonical_offsets(cases[cid]['text'], a['boundary_offsets']) == canonical_offsets(cases[cid]['text'], b['boundary_offsets'])
        canonical += same
        if not same:
            changed.append(cid)
        more += len(b['chunks']) > len(a['chunks'])
        fewer += len(b['chunks']) < len(a['chunks'])
    return {'common_accepted': len(common), 'identical_exact': exact,
            'identical_ignoring_boundary_whitespace': canonical, 'changed_case_ids': changed,
            'right_more_sections': more, 'right_fewer_sections': fewer}


def summarize(rows, panel_size):
    good = [r for r in rows.values() if r['status'] == 'complete']
    lengths = [len(c['text'].strip()) for r in good for c in r['chunks']]
    reason = [r['reasoning_tokens'] for r in good if 'reasoning_tokens' in r]
    return {'panel_reviews': panel_size, 'recorded': len(rows), 'accepted': len(good),
            'failed': sum(r['status'] == 'failed' for r in rows.values()),
            'sections': len(lengths), 'whole_reviews': sum(len(r['chunks']) == 1 for r in good),
            'median_section_characters': statistics.median(lengths) if lengths else None,
            'sections_under_40_characters': sum(n < 40 for n in lengths),
            'sections_over_1000_characters': sum(n > 1000 for n in lengths),
            'recorded_seconds': sum(r.get('seconds', 0) for r in rows.values()),
            'reasoning_tokens': sum(reason) if reason else None,
            'median_reasoning_tokens': statistics.median(reason) if reason else None,
            'max_reasoning_tokens': max(reason) if reason else None}


def validate_thinking_trace(result, trace, config, decode, close, bridge):
    require(trace['status'] == 'complete' and trace['phase'] == 'complete', 'Thinking trace incomplete')
    tokens = trace['reasoning_token_ids']
    require(bool(tokens) and tokens[-1] == close and close not in tokens[:-1], 'Natural reasoning closure differs')
    require(trace['reasoning_close_token_id'] == close and trace['bridge_token_ids'] == bridge, 'Native thinking protocol differs')
    require(len(tokens) == trace['reasoning_tokens'] <= config['max_reasoning_tokens'], 'Reasoning token count differs')
    require(decode(tokens) == trace['reasoning_text'], 'Reasoning text/token replay differs')
    require(trace['generated_steps'] == result['generated_steps'] and trace['final_tokens'] == result['generated_tokens'], 'Final trace differs')
    require(trace['elapsed_seconds'] <= config['timeout_seconds'], 'Completed trace exceeded deadline')
    for key, value in result['thinking'].items():
        if key != 'trace_file':
            require(trace[key] == value, 'Aggregate thinking metadata differs: ' + key)


class Audit:
    def __init__(self, output):
        self.output = output
        self.inputs = {}
        self.tokenizers = {}

    def read(self, path):
        path = path.resolve(strict=True)
        self.inputs[str(path)] = digest(path)
        return json.loads(path.read_bytes())

    def tokenizer(self, record):
        from transformers import AutoTokenizer
        directory = record['checkpoint']['directory']
        if directory not in self.tokenizers:
            tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            tokenizer.backend_tokenizer.normalizer = None
            self.tokenizers[directory] = tokenizer
        return self.tokenizers[directory]

    def snapshots(self, path, record):
        for name, checksum in record['implementation_sha256'].items():
            asset = path.parent / 'implementation' / name
            require(digest(asset) == checksum, 'Implementation snapshot changed: ' + str(asset))
            self.inputs[str(asset.resolve())] = checksum

    def saved_report(self, directory):
        manifest = self.read(directory / 'manifest.json')
        for name, checksum in manifest['files'].items():
            asset = directory / name
            require(digest(asset) == checksum, 'Historical report changed: ' + str(asset))
            self.inputs[str(asset.resolve())] = checksum
        return self.read(directory / 'metrics.json'), manifest

    def local(self, path, panel, partial=False):
        record = self.read(path)
        require(partial or record['status'] == 'complete', 'Incomplete run cannot be presented as complete')
        require(record['panel_sha256'] == digest(Path(record['panel_path'])), 'Frozen panel changed')
        require(self.read(Path(record['panel_path'])) == panel, 'Panel differs')
        self.snapshots(path, record)
        cases = {c['id']: c for c in panel['cases']}
        ids = [r['id'] for r in record['cases']]
        require(len(ids) == len(set(ids)) and all(cid in record['selected_case_ids'] for cid in ids), 'Result membership differs')
        if not partial:
            require(ids == record['selected_case_ids'] == list(cases), 'Full panel membership differs')
        tokenizer = self.tokenizer(record)
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        thinking = record['configuration'].get('enable_thinking', False)
        if thinking:
            templates = {k: v['text'] for k, v in record['templates'].items()}
            for item in record['templates'].values():
                require(hashlib.sha256(item['text'].encode()).hexdigest() == item['sha256'], 'Saved template hash differs')
            demo = load_demonstrations(path.parent / 'implementation/llm-examples.json', record['shots'], 'punctuation-lines', templates, panel)
            demo['file'] = record['demonstrations']['file']
            require(demo == record['demonstrations'], 'Saved demonstrations differ')
            close = tokenizer.encode('</think>', add_special_tokens=False)
            require(len(close) == 1, 'Non-atomic reasoning close')
        else:
            prompt_audit(path, {'experiment': record, 'panel': panel})
        for row in record['cases']:
            case = cases[row['id']]
            require(all(row[k] == case[k] for k in ('appid', 'review_id', 'text_sha256')), 'Source identity differs')
            require(partial or set(row['results']) == set(record['methods']), 'Missing arm')
            for method, result in row['results'].items():
                validate_result(result, case, method, decode)
                if thinking:
                    directory = path.parent / 'cases' / row['id'] / method
                    require(self.read(directory / 'result.json') == result, 'Per-arm result differs')
                    trace_path = path.parent / result['thinking']['trace_file']
                    require(trace_path.resolve() == (directory / 'trace.json').resolve(), 'Unexpected trace path')
                    trace = self.read(trace_path)
                    validate_thinking_trace(result, trace, record['configuration'], decode, close[0], tokenizer.encode('\n\n', add_special_tokens=False))
                    user = templates[method].replace('__SOURCE__', case['text']).replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
                    kwargs = {'enable_thinking': True}
                    if record['configuration']['reasoning_effort'] != 'default':
                        kwargs['reasoning_effort'] = record['configuration']['reasoning_effort']
                    prompt = tokenizer.apply_chat_template(messages(templates['system'], user, demo, method), tokenize=False, add_generation_prompt=True, **kwargs)
                    require(prompt == result['prompt_text'] and tokenizer.encode(prompt, add_special_tokens=False) == result['prompt_token_ids'], 'Thinking prompt replay differs')
        return record


def compact(result, path=None):
    row = {k: result[k] for k in ('status', 'boundary_offsets', 'chunks', 'seconds', 'error', 'raw_response') if k in result}
    if path:
        row['artifact'] = str(path.resolve())
    if 'thinking' in result:
        row['reasoning_tokens'] = result['thinking']['reasoning_tokens']
    return row


def build(output):
    output = output.resolve()
    require(not output.exists(), 'Use a new output directory')
    audit = Audit(output)
    panel = audit.read(ROOT / 'cohorts/real-reviews-30.json')
    source_path = Path(panel['source_snapshot'])
    require(digest(source_path) == panel['source_snapshot_sha256'], 'Original source snapshot changed')
    snapshot = audit.read(source_path)
    for case in panel['cases']:
        original = next(r for r in snapshot['games'][str(case['appid'])]['reviews'] if r['review_id'] == case['review_id'])
        require(original['text'] == case['text'] and hashlib.sha256(case['text'].encode()).hexdigest() == case['text_sha256'], 'Original review changed')
    variants = {}
    def add(key, label, rows, **extra):
        variants[key] = {'label': label, 'rows': rows, 'summary': summarize(rows, len(panel['cases'])), **extra}
    new_records = {}
    for name in ('1-shot-revised', '1-shot-revised2', '1-shot'):
        path = ROOT / 'outputs/llm-thinking-v1/qwen38-27b' / name / 'results.json'
        record = audit.local(path, panel, partial=name == '1-shot')
        new_records[name] = record
        for method in ('copy', 'ids'):
            key = name + '-' + method
            add(key, '27B thinking ' + name + ' / ' + method,
                {r['id']: compact(r['results'][method], path.parent / 'cases' / r['id'] / method / 'trace.json') for r in record['cases'] if method in r['results']},
                partial=name == '1-shot', input=str(path), method=method)
    base = new_records['1-shot']
    for name, record in new_records.items():
        for key in ('checkpoint', 'configuration', 'software', 'python', 'methods', 'selected_case_ids', 'implementation_sha256', 'tokenizer_runtime_policy'):
            require(base[key] == record[key], 'Thinking controls differ: ' + key)
        require(record['shots'] == 1 and record['demonstrations']['examples'] == base['demonstrations']['examples'], 'Example sections differ')
        require(record['templates']['ids'] == base['templates']['ids'], 'ID instructions changed')
    historical, manifest = audit.saved_report(ROOT / 'outputs/llm-shot-experiment-v1/report')
    require(historical['panel'] == panel, 'Historical local panel differs')
    for model, runs in manifest['inputs'].items():
        for shots, item in runs.items():
            path = Path(item['file'])
            require(digest(path) == item['sha256'], 'Historical local input changed')
            record = audit.local(path, panel)
            require(record == historical['runs'][model][shots]['experiment'], 'Historical local report/input differs')
            for method in ('copy', 'ids'):
                add(f'{model}-{shots}-{method}', f'{model} no thinking {shots}-shot / {method}',
                    {r['id']: compact(r['results'][method]) for r in record['cases']}, input=str(path), method=method)
    cloud_data, cloud_manifest = audit.saved_report(ROOT / 'outputs/cloud-deepseek-v41/real-reviews-30/report')
    cloud_path = Path(cloud_manifest['input']['file'])
    require(digest(cloud_path) == cloud_manifest['input']['sha256'], 'Cloud input changed')
    cloud, cloud_panel, request_files = audit_cloud(cloud_path)
    require(cloud_panel == panel and cloud_data['experiment'] == cloud, 'Cloud report/input differs')
    audit.read(cloud_path)
    for name, checksum in request_files.items():
        audit.inputs[str((cloud_path.parent / name).resolve())] = checksum
    for shots in (0, 1, 4):
        for method in ('copy', 'ids'):
            add(f'deepseek-{shots}-{method}', f'DeepSeek reasoning {shots}-shot / {method}',
                {r['id']: compact(r) for r in cloud['results'] if r['shots'] == shots and r['method'] == method}, input=str(cloud_path), method=method)
    bounded, bounded_manifest = audit.saved_report(ROOT / 'outputs/real-reviews-30/report')
    require(bounded['panel'] == panel, 'Bounded panel differs')
    for model, item in bounded_manifest['inputs'].items():
        path = Path(item['file'])
        require(digest(path) == item['sha256'], 'Bounded input changed')
        record = audit.read(path)
        require(record == bounded['models'][model], 'Bounded report/input differs')
        validate_bounded(record, panel, digest(ROOT / 'cohorts/real-reviews-30.json'))
        audit.snapshots(path, record)
        if model != 'span-aste':
            rows = {r['id']: {'status': 'complete', 'chunks': r['segments'], 'boundary_offsets': [s['end'] for s in r['segments'][:-1]], 'seconds': r['seconds']} for r in record['cases']}
            add(model, model + ' discourse units', rows, input=str(path), method='edu')
    cases = {c['id']: c for c in panel['cases']}
    comparisons = {a: {b: compare(va['rows'], vb['rows'], cases) for b, vb in variants.items()} for a, va in variants.items()}
    data = {'scope': 'Saved artifacts only; no inference. Boundary agreement and counts are not semantic accuracy.',
            'panel': panel, 'variants': variants, 'comparisons': comparisons,
            'thinking_conditions': {n: {k: r[k] for k in ('configuration', 'templates', 'demonstrations', 'checkpoint', 'status')} for n, r in new_records.items()},
            'notes': ['Original thinking run is partial; its running status is a stale checkpoint after the user stopped it.',
                      '9B thinking has no completed arm and is excluded from partition comparisons.',
                      'Span-ASTE extracts aspect/opinion spans rather than a partition; see the earlier bounded report. SegBot only has the earlier smoke set.',
                      'Thinking uses greedy decoding in all three local conditions. Revised system and copy text also change the copy demonstration requests.',
                      'Revised templates were developed after inspecting this panel. These results are exploratory, not held-out quality estimates.',
                      'Cloud copy failures remain failures and are excluded from section/agreement statistics. Every agreement reports common accepted reviews.',
                      'Boundary whitespace comparison moves cuts to the start of the adjacent whitespace run for comparison only; exact source slices remain unchanged.']}
    output.mkdir(parents=True)
    (output / 'metrics.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (output / 'index.html').write_text(render(data, output), encoding='utf-8')
    manifest = {'status': 'complete', 'kind': 'thinking_and_historical_segmentation_comparison', 'inputs': audit.inputs,
                'implementation_sha256': {name: digest(ROOT / name) for name in ('report_thinking_comparison.py', 'report_llm_reviews.py', 'report_llm_shots.py', 'report_cloud_sections.py', 'report_bounded_reviews.py', 'llm_constraints.py', 'llm_demonstrations.py', 'run_cloud_sections.py')},
                'checks': ['120 revised and 9 original completed thinking arms: exact final source/token replay, native reasoning closure, trace identity and prompt reconstruction',
                           '360 historical local arms: source/token and prompt replay', '180 cloud attempts: original audit including rejected copies, CLI sessions and prompts',
                           'Bounded BERT/BART partitions and Span-ASTE source coverage', 'Frozen original source snapshot and all saved implementation snapshots',
                           'Thinking checkpoint, generation configuration, runtime and implementation controls unchanged; saved template differences retained'],
                'files': {name: digest(output / name) for name in ('metrics.json', 'index.html')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return data


def render(data, output):
    e = html.escape
    variants = data['variants']
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thinking prompts and review sections</title>',
             '<style>body{font:16px/1.5 system-ui;margin:28px auto;max-width:1700px;padding:0 22px;color:#233c3a;background:#f4f7f6}a{color:#06796e}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}details{background:white;margin:12px 0;padding:12px}summary{cursor:pointer;font-weight:650}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.chunk,pre{white-space:pre-wrap;overflow-wrap:anywhere}.chunk{border-left:3px solid #168575;padding:10px;margin:8px 0;background:#eaf4f0}.offset{font-size:11px;color:#536}.chunks{max-height:65vh;overflow:auto}.notice{background:#fff0da;padding:14px}select{max-width:100%;padding:7px;font-size:15px}.case-select{width:100%;margin:10px 0}#compare{position:relative}.failed{color:#973b30}@media(max-width:1100px){.grid{grid-template-columns:1fr 1fr}}@media(max-width:650px){.grid{grid-template-columns:1fr}}</style>',
             '<h1>Thinking prompts: revisions and earlier methods</h1><p>30 frozen reviews · two complete revised 27B runs · local/cloud baselines and BERT/BART EDU.</p>',
             '<p><a href="metrics.json">Comparison data</a> · <a href="manifest.json">Audit checksums</a></p><div class="notice">Both revisions pass all 60 final-output and reasoning-protocol checks. Section counts and agreement do not score semantic quality. The original thinking run is partial. Timing is recorded case time, excludes loading, and is not a controlled throughput benchmark. Local thinking and prompt changes are confounded when compared with historical no-thinking runs.</div>',
             '<h2>Accepted results</h2><div class="scroll"><table><tr><th>Condition</th><th>Accepted / 30</th><th>Failed / unrecorded</th><th>Sections / whole reviews</th><th>Median chars</th><th>Sections &lt;40 / &gt;1000 chars</th><th>Reason tokens total / median / max</th><th>Case minutes</th></tr>']
    for key, variant in variants.items():
        s = variant['summary']
        reason = '—' if s['reasoning_tokens'] is None else f'{s["reasoning_tokens"]:,} / {s["median_reasoning_tokens"]:g} / {s["max_reasoning_tokens"]:,}'
        parts.append(f'<tr><td>{e(variant["label"])}</td><td>{s["accepted"]}/30</td><td>{s["failed"]} / {30-s["recorded"]}</td><td>{s["sections"]} / {s["whole_reviews"]}</td><td>{s["median_section_characters"]}</td><td>{s["sections_under_40_characters"]} / {s["sections_over_1000_characters"]}</td><td>{reason}</td><td>{s["recorded_seconds"]/60:.1f}</td></tr>')
    parts.append('</table></div><p>Sections, length summaries and whole-review counts use accepted outputs only. Failures are retained. Original partial-run time omits its uncompleted arm. EDU models target smaller discourse units.</p><h2>Agreement with revision 2</h2><p>Identical partitions / common accepted reviews, ignoring only which side owns boundary whitespace. The data file also retains exact-offset agreement and changed review IDs. Whole reviews count as identical if both methods keep them whole.</p><div class="scroll"><table><tr><th>Condition</th><th>Revision 2 copy</th><th>Revision 2 IDs</th></tr>')
    for key, variant in variants.items():
        cells = []
        for target in ('1-shot-revised2-copy', '1-shot-revised2-ids'):
            c = data['comparisons'][key][target]
            cells.append(f'{c["identical_ignoring_boundary_whitespace"]} / {c["common_accepted"]}')
        parts.append('<tr><td>' + e(variant['label']) + '</td><td>' + '</td><td>'.join(cells) + '</td></tr>')
    parts.append('</table></div><h2 id="compare">Compare a review</h2><p>Choose up to four methods. Every section is an exact original source slice; offsets are Python character positions. No annotation is required.</p><p>Cases for discussion: <a href="#case-413150-151079559">Stardew art</a> · <a href="#case-1366540-172016042">Dyson Sphere Program</a> · <a href="#case-1644940-150560089">Long Loddlenaut</a> · <a href="#case-2727660-209178336">GlitchSPANKR</a> · <a href="#case-1472660-92821404">No Place Like Home</a></p><select class="case-select" id="case" aria-label="Review"></select><details><summary>Complete original source</summary><pre id="source"></pre></details><p id="agreement"></p><div class="grid">')
    for i in range(4):
        parts.append(f'<section><select id="variant-{i}" aria-label="Comparison method {i+1}"></select><p id="stats-{i}"></p><div class="chunks" id="chunks-{i}"></div></section>')
    parts.append('</div><h2>Saved thinking instructions</h2><p>The run records below are the authority; current template files may have been edited since generation. Each one-shot copy demonstration uses that condition’s copy request too. IDs share the unchanged ID request.</p>')
    for name, condition in data['thinking_conditions'].items():
        parts.append('<details><summary>' + e(name) + '</summary>')
        for method, template in condition['templates'].items():
            parts.append('<h3>' + e(method) + '</h3><pre>' + e(template['text']) + '</pre>')
        parts.append('</details>')
    parts.append('<h2>Scope and provenance</h2><ul>')
    for note in data['notes']:
        parts.append('<li>' + e(note) + '</li>')
    parts.append('</ul><p><a href="' + e(os.path.relpath(ROOT / 'outputs/real-reviews-30/report/index.html', output)) + '">Earlier pretrained models and Span-ASTE extractions</a> · <a href="' + e(os.path.relpath(ROOT / 'outputs/cloud-deepseek-v41/real-reviews-30/report/index.html', output)) + '">Cloud raw answers and rejected copies</a></p>')
    display = {'panel': data['panel'], 'variants': {k: {'label': v['label'], 'rows': v['rows']} for k, v in variants.items()}}
    for variant in display['variants'].values():
        variant['rows'] = {cid: {**r, **({'artifact': os.path.relpath(r['artifact'], output)} if 'artifact' in r else {})} for cid, r in variant['rows'].items()}
    payload = json.dumps(display, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    parts.append('<script type="application/json" id="data">' + payload + '</script><script>\n' + SCRIPT + '\n</script></html>')
    return ''.join(parts)


SCRIPT = r"""
const data=JSON.parse(document.getElementById('data').textContent);
const review=document.getElementById('case');
for(const c of data.panel.cases)review.add(new Option(c.title+' — '+c.review_id,c.id));
const defaults=['1-shot-revised-copy','1-shot-revised2-copy','1-shot-revised2-ids','deepseek-1-ids'];
for(let i=0;i<4;i++){const select=document.getElementById('variant-'+i);for(const [key,v] of Object.entries(data.variants))select.add(new Option(v.label,key));select.value=defaults[i];select.addEventListener('change',render);}
function render(){
 const c=data.panel.cases.find(c=>c.id===review.value);document.getElementById('source').textContent=c.text;
 const groups=[];
 for(let i=0;i<4;i++){
  const key=document.getElementById('variant-'+i).value,v=data.variants[key],r=v.rows[c.id],box=document.getElementById('chunks-'+i),stats=document.getElementById('stats-'+i);box.replaceChildren();stats.textContent='';
  if(!r){stats.textContent='No completed result recorded (run stopped).';continue;}
  if(r.status!=='complete'){stats.textContent='Rejected: '+(r.error||r.status);stats.className='failed';continue;}
  stats.className='';stats.textContent=r.chunks.length+' sections'+('reasoning_tokens' in r?' · '+r.reasoning_tokens.toLocaleString()+' reasoning tokens':'');
  if(r.artifact){const a=document.createElement('a');a.href=r.artifact;a.textContent=' saved trace';stats.append(a);}
  for(const chunk of r.chunks){const div=document.createElement('div');div.className='chunk';const offset=document.createElement('div');offset.className='offset';offset.textContent=chunk.start+':'+chunk.end;div.append(offset,document.createTextNode(chunk.text));box.append(div);}
  const characters=Array.from(c.text);
  groups.push({label:v.label,cuts:r.boundary_offsets.map(o=>Array.from(characters.slice(0,o).join('').trimEnd()).length).join(',')});
 }
 const equal=groups.length===4&&groups.every(g=>g.cuts===groups[0].cuts);document.getElementById('agreement').textContent=equal?'All four selected methods give the same partition, ignoring boundary whitespace.':'Selected methods differ, or an output is unavailable/rejected.';
}
function fromHash(){const id=decodeURIComponent(location.hash.slice(1)).replace(/^case-/,'');if(data.panel.cases.some(c=>c.id===id))review.value=id;render();}
review.addEventListener('change',()=>{history.replaceState(null,'','#case-'+review.value);render();});addEventListener('hashchange',fromHash);fromHash();
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = build(args.output)
    print(json.dumps({k: v['summary'] for k, v in data['variants'].items()}, indent=2))
