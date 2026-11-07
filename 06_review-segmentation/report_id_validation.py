#!/usr/bin/env python3
"""Audit and inspect the fresh-panel ID-only quality-candidate/cheap-baseline experiment."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import tempfile

from llm_constraints import candidates, marked_source
from llm_demonstrations import load_demonstrations, messages
from report_llm_reviews import validate_result
from report_no_thinking_control import controls
from report_thinking_comparison import Audit, ROOT, compact, compare, digest, require, summarize, validate_thinking_trace
from run_id_validation import select_cases


def load_run(audit, path, panel, thinking):
    record = audit.read(path)
    require(record['status'] in ('complete', 'complete_with_failures'), 'Condition still incomplete')
    require(record['configuration']['enable_thinking'] is thinking and record['methods'] == ['ids'], 'Wrong experiment condition')
    require(record['panel_sha256'] == digest(Path(record['panel_path'])) and audit.read(Path(record['panel_path'])) == panel, 'Frozen panel differs')
    require(record['selected_case_ids'] == [c['id'] for c in panel['cases']] == [r['id'] for r in record['cases']], 'Result membership differs')
    audit.snapshots(path, record)
    templates = {key: item['text'] for key, item in record['templates'].items()}
    for item in record['templates'].values():
        require(hashlib.sha256(item['text'].encode()).hexdigest() == item['sha256'], 'Template hash differs')
    demo = load_demonstrations(path.parent / 'implementation/llm-examples.json', 1, 'punctuation-lines', templates, panel)
    demo['file'] = record['demonstrations']['file']
    require(demo == record['demonstrations'], 'Demonstrations differ')
    tokenizer = audit.tokenizer(record)
    decode = lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    rows = {}
    for case, row in zip(panel['cases'], record['cases']):
        require(all(row[k] == case[k] for k in ('id', 'appid', 'review_id', 'text_sha256')) and set(row['results']) == {'ids'}, 'Source identity/arm differs')
        result = row['results']['ids']
        user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
        kwargs = {'enable_thinking': thinking}
        if thinking and record['configuration']['reasoning_effort'] != 'default':
            kwargs['reasoning_effort'] = record['configuration']['reasoning_effort']
        prompt = tokenizer.apply_chat_template(messages(templates['system'], user, demo, 'ids'), tokenize=False, add_generation_prompt=True, **kwargs)
        trace = None
        if thinking:
            directory = path.parent / 'cases' / case['id'] / 'ids'
            require(audit.read(directory / 'result.json') == result, 'Per-arm result differs')
            trace = audit.read(directory / 'trace.json')
        if result['status'] == 'complete':
            validate_result(result, case, 'ids', decode)
            require(prompt == result['prompt_text'] and tokenizer.encode(prompt, add_special_tokens=False) == result['prompt_token_ids'], 'Rendered native prompt differs')
            if thinking:
                require(result['thinking']['trace_file'] == f'cases/{case["id"]}/ids/trace.json', 'Trace link differs')
                close = tokenizer.encode('</think>', add_special_tokens=False)
                require(len(close) == 1, 'Non-atomic native close')
                validate_thinking_trace(result, trace, record['configuration'], decode, close[0], tokenizer.encode('\n\n', add_special_tokens=False))
        else:
            require(thinking and result['status'] == trace['status'] == 'failed' and 'error' in result, 'Unknown failed result')
            require(trace['reasoning_tokens'] == len(trace['reasoning_token_ids']) and decode(trace['reasoning_token_ids']) == trace['reasoning_text'], 'Failed reasoning trace differs')
            for key, value in result.get('thinking', {}).items():
                require(trace[key] == value, 'Failed aggregate trace differs')
            require(not result.get('chunks'), 'Failed partition must not be accepted')
        current = compact(result, path.parent / 'cases' / case['id'] / 'ids' / 'trace.json' if thinking else None)
        if trace and result['status'] == 'failed':
            current['seconds'] = trace['elapsed_seconds']
        positions = candidates(case['text'], 'punctuation-lines')
        current['candidate_count'] = len(positions)
        if result['status'] == 'complete':
            current['candidate_selection_fraction'] = len(result['boundary_offsets']) / len(positions) if positions else None
        rows[case['id']] = current
    expected = 'complete' if all(r['status'] == 'complete' for r in rows.values()) else 'complete_with_failures'
    require(record['status'] == expected, 'Run status hides failed results')
    return record, rows


def describe(rows, count):
    result = summarize(rows, count)
    result['nearly_all_candidate_reviews'] = [cid for cid, r in rows.items() if r['status'] == 'complete' and r['candidate_count'] >= 10 and r['candidate_selection_fraction'] >= .9]
    reason = [r.get('reasoning_tokens', 0) for r in rows.values()]
    result['reasoning_tokens_including_failures'] = sum(reason)
    return result


def build(base, output):
    require(not output.exists(), 'Use a new output directory')
    audit = Audit(output)
    plan = audit.read(base / 'plan.json')
    require(plan['status'] in ('complete', 'complete_with_failures'), 'Experiment not finished')
    for name, checksum in plan['frozen_files_sha256'].items():
        path = base / 'frozen-inputs' / name
        require(digest(path) == checksum, 'Frozen experiment input changed: ' + name)
        audit.inputs[str(path.resolve())] = checksum
    require(digest(ROOT / 'run_id_validation.py') == plan['frozen_files_sha256']['run_id_validation.py'] and digest(ROOT / 'freeze_real_reviews.py') == plan['frozen_files_sha256']['freeze_real_reviews.py'], 'Selection implementation changed; use the frozen implementation for replay')
    panel = audit.read(base / 'cohort.json')
    require(digest(base / 'cohort.json') == plan['panel_sha256'], 'Frozen cohort changed')
    old = audit.read(Path(panel['exclusion_panel']))
    require(digest(Path(panel['exclusion_panel'])) == panel['exclusion_panel_sha256'], 'Exclusion panel changed')
    source_path = Path(panel['source_snapshot'])
    require(digest(source_path) == panel['source_snapshot_sha256'] == old['source_snapshot_sha256'], 'Original source changed')
    source = audit.read(source_path)
    examples = audit.read(base / 'frozen-inputs/examples/llm-sections-v1.json')
    expected_cases, expected_draws = select_cases(source, old['cases'], panel['seed'], [''.join(e['sections']) for e in examples['examples']])
    # Feature counts include tuples in memory, represented as arrays in frozen JSON.
    expected_cases = json.loads(json.dumps(expected_cases, ensure_ascii=False))
    require(expected_cases == panel['cases'] and expected_draws == panel['selection_draws'], 'Frozen selection does not replay')
    require(len(panel['cases']) == 30 and len({c['text'].strip() for c in panel['cases']}) == 30, 'Panel duplicates or membership differs')
    require(not {c['review_id'] for c in panel['cases']} & {c['review_id'] for c in old['cases']} and not {c['text'].strip() for c in panel['cases']} & {c['text'].strip() for c in old['cases']}, 'Prior review/text leaked into validation')
    records, variants = {}, {}
    checkpoint = audit.read(base / 'frozen-inputs/llm-checkpoint-qwen38-27b.json')
    for condition, thinking in (('thinking', True), ('no-thinking', False)):
        record, rows = load_run(audit, base / condition / 'results.json', panel, thinking)
        require(record['checkpoint'] == checkpoint, 'Run checkpoint differs from the prepared model')
        records[condition] = record
        label = 'Thinking IDs · local quality candidate' if thinking else 'No-thinking IDs · cheap baseline'
        variants[condition] = {'label': label, 'rows': rows, 'summary': describe(rows, 30)}
        for name in ('system', 'copy', 'ids'):
            require(record['templates'][name]['sha256'] == plan['frozen_files_sha256'][f'templates/llm-section-{name}.txt'], 'Run used different frozen template')
        for name, checksum in record['implementation_sha256'].items():
            original = 'examples/llm-sections-v1.json' if name == 'llm-examples.json' else name
            require(checksum == plan['frozen_files_sha256'][original], 'Run implementation differs from prepared inputs')
    common = {cid for cid, row in variants['thinking']['rows'].items() if row['status'] == 'complete' and variants['no-thinking']['rows'][cid]['status'] == 'complete'}
    # Check decoder controls on accepted pairs; failures remain in summaries and the viewer.
    filtered = {name: {**r, 'cases': [c for c in r['cases'] if c['id'] in common]} for name, r in records.items()}
    controls(filtered['thinking'], filtered['no-thinking'])
    cases = {c['id']: c for c in panel['cases']}
    agreement = compare(variants['thinking']['rows'], variants['no-thinking']['rows'], cases)
    strata = {}
    for stratum, predicate in (('core', lambda c: not c['selection_role'].startswith('stress_')), ('stress', lambda c: c['selection_role'].startswith('stress_'))):
        selected = {c['id']: c for c in panel['cases'] if predicate(c)}
        strata[stratum] = {name: describe({cid: r for cid, r in v['rows'].items() if cid in selected}, len(selected)) for name, v in variants.items()}
        strata[stratum]['agreement'] = compare(variants['thinking']['rows'], variants['no-thinking']['rows'], selected)
    data = {'scope': 'Fresh reviews from existing games; diagnostic generalization check, not semantic accuracy or downstream validation',
            'panel': panel, 'variants': variants, 'agreement': agreement, 'strata': strata,
            'templates': records['thinking']['templates'], 'configuration': {name: r['configuration'] for name, r in records.items()},
            'notes': ['30 previously unseen review IDs and texts, including outer-whitespace duplicate exclusion; synthetic examples also excluded.',
                      '24 per-game random/long draws and six feature-stratum draws are reported separately. Feature strata are not quality annotations.',
                      'Both conditions use the same frozen current system prompt, native one-shot examples, checkpoint, final constraints and greedy final decoding.',
                      'Thinking uses native default reasoning effort and greedy reasoning, with 65,536 reasoning tokens and 3,600 seconds per review. No sampler change was made.',
                      'Failures are retained and excluded from accepted section/agreement statistics. Reported durations include failed attempts when present.',
                      'Nearly-all-candidate flag means >=90% selected among >=10 candidates; this is a diagnostic, not a quality label.',
                      'Agreement and section counts are not correctness scores. The comparison does not isolate the prompt change from the panel change relative to older experiments.']}
    output.mkdir(parents=True)
    (output / 'metrics.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (output / 'index.html').write_text(render(data, output), encoding='utf-8')
    manifest = {'status': 'complete', 'kind': 'fresh_panel_id_validation_report', 'base': str(base.resolve()), 'inputs': audit.inputs,
                'implementation_sha256': {name: digest(ROOT / name) for name in ('report_id_validation.py', 'run_id_validation.py', 'freeze_real_reviews.py', 'report_no_thinking_control.py', 'report_thinking_comparison.py', 'report_llm_reviews.py', 'llm_constraints.py', 'llm_demonstrations.py')},
                'checks': ['Deterministic cohort replay and exact prior ID/text exclusion', 'Frozen generation implementation, prompt and example identities',
                           'All completed native prompts and source/ID/token traces replayed', 'Natural thinking closure and final bridge verified for accepted thinking outputs',
                           'Matched final generation settings and candidate spaces', 'Failed attempts retained if any; common accepted denominator for agreement'],
                'files': {name: digest(output / name) for name in ('metrics.json', 'index.html')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return data


def render(data, output):
    e = html.escape
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fresh reviews: thinking versus cheap IDs</title>',
             '<style>body{font:16px/1.55 system-ui;max-width:1500px;margin:28px auto;padding:0 20px;background:#f4f7f6;color:#233c3a}a{color:#06796e}table{width:100%;border-collapse:collapse;background:white}th,td{padding:10px;text-align:left;border-bottom:1px solid #ddd}details{padding:12px;background:white;margin:12px 0}summary{cursor:pointer;font-weight:650}.notice{background:#fff0da;padding:14px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.chunks{max-height:70vh;overflow:auto}.chunk,pre{white-space:pre-wrap;overflow-wrap:anywhere}.chunk{background:#eaf4f0;border-left:3px solid #168575;padding:12px;margin:8px 0}.offset{font-size:11px;color:#536}.scroll{overflow:auto}select{width:100%;padding:9px;font-size:16px}.failed{color:#973b30}@media(max-width:800px){.grid{display:block}}</style>',
             '<h1>Fresh reviews: thinking IDs versus cheap IDs</h1><p>Qwen3.8-27B · 30 unseen reviews from the same 12 games · current frozen system prompt · one-shot.</p><p><a href="metrics.json">Sources and diagnostics</a> · <a href="manifest.json">Audit identities</a></p><div class="notice">Thinking IDs are the local quality candidate; no-thinking IDs are the cheap comparison. Counts and agreement do not measure semantic accuracy. This tests new reviews within existing games. There are no annotation forms.</div>',
             '<h2>Results</h2><div class="scroll"><table><tr><th>Condition</th><th>Accepted / attempted</th><th>Sections / whole</th><th>Median section chars</th><th>Sections &lt;40 chars</th><th>Nearly all candidate reviews</th><th>Reason tokens (all attempts)</th><th>Case minutes (all attempts)</th></tr>']
    for condition, variant in data['variants'].items():
        s = variant['summary']
        parts.append(f'<tr><td>{e(variant["label"])}</td><td>{s["accepted"]}/{s["panel_reviews"]}</td><td>{s["sections"]} / {s["whole_reviews"]}</td><td>{s["median_section_characters"]}</td><td>{s["sections_under_40_characters"]}</td><td>{len(s["nearly_all_candidate_reviews"])}</td><td>{s["reasoning_tokens_including_failures"]:,}</td><td>{s["recorded_seconds"]/60:.2f}</td></tr>')
    a = data['agreement']
    parts.append(f'</table></div><p>Identical partitions: {a["identical_exact"]}/{a["common_accepted"]} exact, {a["identical_ignoring_boundary_whitespace"]}/{a["common_accepted"]} ignoring boundary whitespace. No-thinking has more sections on {a["right_more_sections"]} and fewer on {a["right_fewer_sections"]} common accepted reviews. Timings exclude loading and are not controlled throughput benchmarks.</p><details><summary>Core draws versus feature cases</summary><table><tr><th>Stratum</th><th>Condition</th><th>Accepted</th><th>Sections / whole</th><th>Nearly all candidates</th></tr>')
    for group, values in data['strata'].items():
        for condition in data['variants']:
            s = values[condition]
            parts.append(f'<tr><td>{group}</td><td>{condition}</td><td>{s["accepted"]}/{s["panel_reviews"]}</td><td>{s["sections"]} / {s["whole_reviews"]}</td><td>{len(s["nearly_all_candidate_reviews"])}</td></tr>')
    parts.append('</table></details><h2>Inspect a review</h2><p>Frozen feature cases: ')
    links = ['<a href="#case-' + c['id'] + '">' + e(c['title'] + ' / ' + c['selection_role'].removeprefix('stress_')) + '</a>' for c in data['panel']['cases'] if c['selection_role'].startswith('stress_')]
    parts.append(' · '.join(links) + '</p><select id="case" aria-label="Review"></select><p id="case-meta"></p><details><summary>Complete original source</summary><pre id="source"></pre></details><p id="agreement"></p><div class="grid">')
    for condition, variant in data['variants'].items():
        parts.append('<section><h3>' + e(variant['label']) + f'</h3><p id="stats-{condition}"></p><div class="chunks" id="chunks-{condition}"></div></section>')
    parts.append('</div><details><summary>Frozen instructions and generation settings</summary>')
    for name in ('system', 'ids'):
        parts.append('<h3>' + name + '</h3><pre>' + e(data['templates'][name]['text']) + '</pre>')
    parts.append('<pre>' + e(json.dumps(data['configuration'], indent=2)) + '</pre></details><h2>Scope</h2><ul>')
    for note in data['notes']:
        parts.append('<li>' + e(note) + '</li>')
    parts.append('</ul><p><a href="' + e(os.path.relpath(ROOT / 'outputs/llm-thinking-v1/no-thinking-control/index.html', output)) + '">Previous review panel and matched revision-2 control</a></p>')
    display = {'panel': data['panel'], 'variants': {name: {**variant, 'rows': {cid: {**r, **({'artifact': os.path.relpath(r['artifact'], output)} if r.get('artifact') else {})} for cid, r in variant['rows'].items()}} for name, variant in data['variants'].items()}}
    payload = json.dumps(display, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    parts.append('<script type="application/json" id="data">' + payload + '</script><script>\n' + SCRIPT + '\n</script></html>')
    return ''.join(parts)


SCRIPT = r"""
const data=JSON.parse(document.getElementById('data').textContent),review=document.getElementById('case');
for(const c of data.panel.cases)review.add(new Option(c.title+' — '+c.review_id+' · '+c.selection_role,c.id));
function render(){
 const c=data.panel.cases.find(c=>c.id===review.value);document.getElementById('source').textContent=c.text;document.getElementById('case-meta').textContent=c.selection_role+' · '+Array.from(c.text).length+' characters · original text retained';
 for(const [name,v] of Object.entries(data.variants)){
  const r=v.rows[c.id],stats=document.getElementById('stats-'+name),box=document.getElementById('chunks-'+name);stats.textContent='';stats.className='';box.replaceChildren();
  if(r.status!=='complete'){stats.className='failed';stats.textContent='Failed: '+r.error;continue;}
  stats.textContent=r.chunks.length+' sections · '+r.boundary_offsets.length+'/'+r.candidate_count+' candidate boundaries'+(r.reasoning_tokens?' · '+r.reasoning_tokens.toLocaleString()+' reasoning tokens':'')+' · '+r.seconds.toFixed(1)+' seconds';
  if(r.artifact){const a=document.createElement('a');a.href=r.artifact;a.textContent=' saved trace';stats.append(a);}
  for(const chunk of r.chunks){const div=document.createElement('div'),offset=document.createElement('div');div.className='chunk';offset.className='offset';offset.textContent=chunk.start+':'+chunk.end;div.append(offset,document.createTextNode(chunk.text));box.append(div);}
 }
 const a=data.variants.thinking.rows[c.id],b=data.variants['no-thinking'].rows[c.id];const chars=Array.from(c.text),canonical=r=>r.boundary_offsets.map(o=>Array.from(chars.slice(0,o).join('').trimEnd()).length).join(',');
 document.getElementById('agreement').textContent=a.status==='complete'&&b.status==='complete'?(canonical(a)===canonical(b)?'Same partition, ignoring boundary whitespace.':'The partitions differ.'):'Agreement unavailable: a condition failed.';
}
function fromHash(){const id=decodeURIComponent(location.hash.slice(1)).replace(/^case-/,'');if(data.panel.cases.some(c=>c.id===id))review.value=id;render();}
review.addEventListener('change',()=>{history.replaceState(null,'','#case-'+review.value);render();});addEventListener('hashchange',fromHash);fromHash();
"""


def verify(report, node=None):
    manifest = json.loads((report / 'manifest.json').read_bytes())
    for path, checksum in manifest['inputs'].items():
        require(digest(Path(path)) == checksum, 'Report input changed')
    for name, checksum in manifest['implementation_sha256'].items():
        require(digest(ROOT / name) == checksum, 'Reporter implementation changed')
    for name, checksum in manifest['files'].items():
        require(digest(report / name) == checksum, 'Report file changed')
    with tempfile.TemporaryDirectory() as temp:
        replay = Path(temp) / 'report'
        data = build(Path(manifest['base']), replay)
        require(digest(replay / 'metrics.json') == digest(report / 'metrics.json'), 'Metrics replay differs')
        require(render(data, report) == (report / 'index.html').read_bytes().decode(), 'HTML replay differs')
    viewer = None
    if node:
        program = r"""
const fs=require('node:fs'),vm=require('node:vm'),text=fs.readFileSync(process.argv[1],'utf8');
const data=JSON.parse(text.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/)[1]),script=text.match(/<script>\n([\s\S]*?)\n<\/script>/)[1];
class Element{constructor(){this.children=[];this.listeners={};this.value='';this.textContent='';}add(o){this.children.push(o);if(!this.value)this.value=o.value;}append(...v){this.children.push(...v);}replaceChildren(){this.children=[];}addEventListener(n,f){this.listeners[n]=f;}}
const elements={},events={},document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),createTextNode:t=>({textContent:t})};elements.data=new Element();elements.data.textContent=JSON.stringify(data);
const context={document,location:{hash:''},history:{replaceState(a,b,url){context.location.hash=url;}},Option:function(t,v){this.value=v;this.text=t;},addEventListener:(n,f)=>events[n]=f};vm.createContext(context);vm.runInContext(script,context);
function check(v,m){if(!v)throw Error(m);}
for(const c of data.panel.cases){context.location.hash='#case-'+c.id;events.hashchange();check(elements.case.value===c.id,'fragment failed');check(elements.source.textContent===c.text,'source changed');for(const [name,v] of Object.entries(data.variants)){const row=v.rows[c.id],box=elements['chunks-'+name];if(row.status==='complete'){check(box.children.length===row.chunks.length,'missing sections');check(box.children.map(d=>d.children[1].textContent).join('')===c.text,'section source changed');}else check(box.children.length===0,'failed result displayed');}elements.case.value=c.id;elements.case.listeners.change();check(context.location.hash==='#case-'+c.id,'selector fragment failed');}
console.log(JSON.stringify({reviews:data.panel.cases.length,conditions:Object.keys(data.variants).length,checked_displays:data.panel.cases.length*Object.keys(data.variants).length}));
"""
        result = subprocess.run([str(node), '-e', program, str(report / 'index.html')], capture_output=True, text=True, check=True)
        viewer = json.loads(result.stdout)
    result = {'status': 'verified', 'manifest_sha256': digest(report / 'manifest.json'), 'full_report_and_artifact_replay': True,
              'viewer_checks': viewer, 'ui_scope': 'Offline mocked DOM and source reconstruction; no visual browser QA'}
    (report / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT / 'outputs/id-validation-v1')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--node', type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify.resolve(), args.node), indent=2))
    else:
        if not args.output:
            parser.error('--output or --verify required')
        data = build(args.base.resolve(), args.output.resolve())
        print(json.dumps({'summary': {n: v['summary'] for n, v in data['variants'].items()}, 'agreement': data['agreement'], 'strata': data['strata']}, indent=2))
