#!/usr/bin/env python3
"""Compare the revision-2 no-thinking control with the saved thinking comparison."""
import argparse
import json
from pathlib import Path
import tempfile

from report_thinking_comparison import Audit, ROOT, compact, compare, digest, render, require, summarize

CONTROL_KEY = '1-shot-revised2-no-thinking'


def controls(thinking, control):
    for key in ('panel_sha256', 'selected_case_ids', 'methods', 'checkpoint', 'python', 'software',
                'templates', 'demonstrations', 'tokenizer_runtime_policy'):
        require(thinking[key] == control[key], 'Thinking control differs: ' + key)
    # The historical no-thinking runner stores the shot count in demonstrations.
    require(thinking['shots'] == thinking['demonstrations']['count'] == control['demonstrations']['count'] == 1, 'One-shot control required')
    a, b = thinking['configuration'], control['configuration']
    require(a['enable_thinking'] is True and b['enable_thinking'] is False, 'Thinking flag must be the intervention')
    for key in ('max_context', 'max_id_tokens', 'memory_limit_gib', 'seed', 'prefill_step', 'candidate_policy'):
        require(a[key] == b[key], 'Generation control differs: ' + key)
    require(a['final_temperature'] == a['reasoning_temperature'] == b['temperature'] == 0, 'Greedy decoding control differs')
    for name, checksum in control['implementation_sha256'].items():
        require(thinking['implementation_sha256'][name] == checksum, 'Final generation implementation differs: ' + name)
    require([c['id'] for c in thinking['cases']] == [c['id'] for c in control['cases']], 'Case ordering differs')
    for old, new in zip(thinking['cases'], control['cases']):
        for method in control['methods']:
            keys = ('source_token_ids', 'separator_token_id', 'safe_internal_token_boundaries', 'constraint') if method == 'copy' else ('candidate_positions', 'candidate_policy', 'constraint')
            for key in keys:
                require(old['results'][method][key] == new['results'][method][key], 'Final boundary space differs: ' + key)


def control_html(data, output):
    rendered = render(data, output)
    rendered = rendered.replace('<title>Thinking prompts and review sections</title>', '<title>Revision 2: thinking enabled versus disabled</title>')
    rendered = rendered.replace('<h1>Thinking prompts: revisions and earlier methods</h1>', '<h1>Revision 2: thinking enabled versus disabled</h1>')
    rendered = rendered.replace('<h2>Agreement with revision 2</h2>', '<h2>Agreement with revision 2 thinking</h2>')
    old = "const defaults=['1-shot-revised-copy','1-shot-revised2-copy','1-shot-revised2-ids','deepseek-1-ids'];"
    new = "const defaults=['1-shot-revised2-no-thinking-copy','1-shot-revised2-copy','1-shot-revised2-no-thinking-ids','1-shot-revised2-ids'];"
    require(old in rendered, 'Viewer defaults changed; update the control renderer')
    rendered = rendered.replace(old, new)
    rows = []
    for method, result in data['thinking_control']['changes'].items():
        timing = data['thinking_control']['timing'][method]
        rows.append(f'<tr><td>{method}</td><td>{result["identical_ignoring_boundary_whitespace"]}/30</td><td>{len(result["changed_case_ids"])}/30</td><td>{result["right_more_sections"]} / {result["right_fewer_sections"]}</td><td>{timing["thinking_seconds"]/60:.1f} / {timing["no_thinking_seconds"]/60:.1f}</td></tr>')
    notice = '<div class="notice"><strong>Matched revision-2 control:</strong> both arms use the same 27B checkpoint, review panel, one-shot examples, templates, final constraints and greedy final decoding. The native thinking flag and reasoning phase change. Historical no-thinking runs further down use older prompts. Counts and agreement remain diagnostics, not semantic accuracy.</div>'
    summary = '<h2>Thinking → no thinking</h2><table><tr><th>Arm</th><th>Identical partitions</th><th>Changed reviews</th><th>More / fewer sections without thinking</th><th>Thinking / no-thinking case minutes</th></tr>' + ''.join(rows) + '</table>'
    return rendered.replace('<h2>Accepted results</h2>', notice + summary + '<h2>All accepted results</h2>')


def build(input_path, previous, output):
    require(not output.exists(), 'Use a new report directory')
    audit = Audit(output)
    data, previous_manifest = audit.saved_report(previous)
    for path, checksum in previous_manifest['inputs'].items():
        require(digest(Path(path)) == checksum, 'Previous comparison input changed: ' + path)
        audit.inputs[path] = checksum
    for name, checksum in previous_manifest['implementation_sha256'].items():
        require(digest(ROOT / name) == checksum, 'Previous reporter changed: ' + name)
    control = audit.local(input_path, data['panel'])
    thinking_path = Path(data['variants']['1-shot-revised2-copy']['input'])
    thinking = audit.local(thinking_path, data['panel'])
    controls(thinking, control)
    for method in ('copy', 'ids'):
        rows = {r['id']: compact(r['results'][method]) for r in control['cases']}
        data['variants'][CONTROL_KEY + '-' + method] = {'label': '27B revision 2 NO thinking / ' + method,
            'rows': rows, 'summary': summarize(rows, 30), 'input': str(input_path.resolve()), 'method': method}
    cases = {c['id']: c for c in data['panel']['cases']}
    data['comparisons'] = {a: {b: compare(va['rows'], vb['rows'], cases) for b, vb in data['variants'].items()} for a, va in data['variants'].items()}
    changes, timing = {}, {}
    for method in ('copy', 'ids'):
        before, after = '1-shot-revised2-' + method, CONTROL_KEY + '-' + method
        changes[method] = data['comparisons'][before][after]
        timing[method] = {'thinking_seconds': data['variants'][before]['summary']['recorded_seconds'],
                          'no_thinking_seconds': data['variants'][after]['summary']['recorded_seconds']}
    data['thinking_control'] = {'changes': changes, 'timing': timing, 'input': str(input_path.resolve()),
        'matched': ['checkpoint', 'review membership', 'templates including demonstrations', 'runtime', 'final constraint implementation and boundary space', 'greedy final decoding', 'memory/context/final-token budgets'],
        'intervention': 'Native enable_thinking flag and associated reasoning phase; thinking uses the separate native reasoning/bridge wrapper'}
    data['notes'].append('The new revision-2 no-thinking control matches the revised thinking prompts. Earlier no-thinking conditions still use the original prompts. Recorded timings are observational and exclude loading.')
    data['thinking_conditions'][CONTROL_KEY] = {k: control[k] for k in ('configuration', 'templates', 'demonstrations', 'checkpoint', 'status')}
    output.mkdir(parents=True)
    (output / 'metrics.json').write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    (output / 'index.html').write_text(control_html(data, output), encoding='utf-8')
    manifest = {'status': 'complete', 'kind': 'matched_no_thinking_control', 'inputs': audit.inputs,
        'control_input': str(input_path.resolve()), 'previous_report': str(previous.resolve()),
        'implementation_sha256': {**previous_manifest['implementation_sha256'], 'report_no_thinking_control.py': digest(Path(__file__))},
        'checks': ['Previous audited comparison assets and all pinned inputs unchanged', 'All 60 new final source/token traces and prompts replayed',
                   'All 60 reference thinking traces and prompts replayed', 'Same revision-2 prompts, examples, checkpoint, final decoder and allowed boundaries'],
        'files': {name: digest(output / name) for name in ('metrics.json', 'index.html')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return data


def verify(report):
    manifest = json.loads((report / 'manifest.json').read_bytes())
    for path, checksum in manifest['inputs'].items():
        require(digest(Path(path)) == checksum, 'Input changed: ' + path)
    for name, checksum in manifest['implementation_sha256'].items():
        require(digest(ROOT / name) == checksum, 'Report code changed: ' + name)
    for name, checksum in manifest['files'].items():
        require(digest(report / name) == checksum, 'Report changed: ' + name)
    with tempfile.TemporaryDirectory() as temporary:
        replay = Path(temporary) / 'report'
        data = build(Path(manifest['control_input']), Path(manifest['previous_report']), replay)
        require(digest(replay / 'metrics.json') == digest(report / 'metrics.json'), 'Re-export changed metrics')
        require(control_html(data, report) == (report / 'index.html').read_bytes().decode('utf-8'), 'Re-export changed HTML')
    result = {'status': 'verified', 'manifest_sha256': digest(report / 'manifest.json'), 'new_accepted_arms': 60,
              'matched_control_and_source_prompt_trace_replay': True, 'report_reexport_identical': True}
    (report / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'outputs/llm-thinking-v1/qwen38-27b/1-shot-revised2-no-thinking/results.json')
    parser.add_argument('--previous', type=Path, default=ROOT / 'outputs/llm-thinking-v1/comparison')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify.resolve()), indent=2))
    else:
        if not args.output:
            parser.error('--output or --verify required')
        data = build(args.input.resolve(), args.previous.resolve(), args.output.resolve())
        print(json.dumps(data['thinking_control'], indent=2))
