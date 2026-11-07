#!/usr/bin/env python3
"""Replay all model traces/prompts and export three-way split-location diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys

from compare_current_models import DEFAULT, check, fingerprint, read, save, sha

ROOT = Path(__file__).resolve().parent
ORDER = ['qwen35-9b', 'qwen38-27b', 'qwen36-35b-a3b']
NAMES = {'qwen35-9b': 'Qwen3.5-9B', 'qwen38-27b': 'Qwen3.8-27B reference', 'qwen36-35b-a3b': 'Qwen3.6-35B-A3B MoE'}


def diagnostics(text, result, reference_sections, thresholds):
    from llm_constraints import candidates
    chunks = result['chunks']
    lengths = [len(c['text'].strip()) for c in chunks]
    count = len(chunks)
    possible = len(candidates(text, 'punctuation-lines'))
    selected = len(result['boundary_offsets'])
    fraction = selected / possible if possible else None
    short = sum(n < thresholds['short_section_characters'] for n in lengths)
    flags = []
    if possible >= thresholds['near_all_candidate_minimum'] and fraction >= thresholds['near_all_candidate_fraction']:
        flags.append('near_all_candidates')
    if short >= thresholds['short_section_minimum_count'] and short / count >= thresholds['short_section_fraction']:
        flags.append('many_short_sections')
    if count >= thresholds['relative_oversegmentation_minimum_sections'] and count >= thresholds['relative_oversegmentation_ratio'] * reference_sections:
        flags.append('many_more_sections_than_27b')
    if count == 1 and reference_sections >= thresholds['whole_vs_reference_minimum_sections']:
        flags.append('whole_vs_split_27b')
    return {'sections': count, 'candidate_count': possible, 'candidate_fraction': fraction,
            'short_sections': short, 'trimmed_lengths': lengths, 'flags': flags}


def pairwise(cases, a, b):
    exact = overlap = ca = cb = 0
    jaccard = []
    for case in cases:
        aa = set(case['models'][a]['offsets'])
        bb = set(case['models'][b]['offsets'])
        exact += aa == bb
        overlap += len(aa & bb)
        ca += len(aa)
        cb += len(bb)
        jaccard.append(len(aa & bb) / len(aa | bb) if aa | bb else 1.)
    return {'reviews': len(cases), 'exact_reviews': exact, 'exact_fraction': exact / len(cases),
            'micro_boundary_f1': 2 * overlap / (ca + cb) if ca + cb else 1.,
            'mean_review_boundary_jaccard': statistics.mean(jaccard)}


def summarize(cases, key):
    values = [c['models'][key] for c in cases]
    lengths = [n for r in values for n in r['diagnostics']['trimmed_lengths']]
    return {'reviews': len(values), 'sections': sum(r['diagnostics']['sections'] for r in values),
            'whole_reviews': sum(r['diagnostics']['sections'] == 1 for r in values),
            'median_trimmed_section_characters': statistics.median(lengths),
            'short_sections': sum(r['diagnostics']['short_sections'] for r in values),
            'short_section_fraction': sum(r['diagnostics']['short_sections'] for r in values) / len(lengths),
            'flag_counts': {flag: sum(flag in r['diagnostics']['flags'] for r in values) for flag in
                ['near_all_candidates', 'many_short_sections', 'many_more_sections_than_27b', 'whole_vs_split_27b']},
            'flagged_review_ids': [c['id'] for c in cases if c['models'][key]['diagnostics']['flags']],
            'recorded_case_seconds': sum(r['seconds'] for r in values),
            'mean_recorded_seconds_per_review': statistics.mean(r['seconds'] for r in values)}


def build(base):
    plan = check(base)
    frozen = base / 'frozen-inputs'
    sys.path.insert(0, str(frozen))
    from llm_constraints import candidates, ids_to_offsets, marked_source
    from llm_demonstrations import load_demonstrations, messages
    from report_llm_reviews import validate_result
    from transformers import AutoTokenizer
    cohort = read(base / 'cohort.json')
    references = read(base / 'qwen38-27b-reference.json')
    templates = {n: (frozen / f'templates/llm-section-{n}.txt').read_text() for n in ['system', 'copy', 'ids']}
    demo = load_demonstrations(frozen / 'examples/llm-sections-v1.json', 1, 'punctuation-lines', templates, cohort)
    sources = cohort['cases']
    rows = {key: {} for key in ORDER}
    identities = {}
    reference_times = {r['id']: r['seconds'] for r in references['primary_benchmark_rows']}
    for key in ORDER:
        state = references if key == 'qwen38-27b' else read(base / key / 'run.json')
        if key == 'qwen38-27b':
            checkpoint = state['checkpoint']
        else:
            assert state['status'] == 'complete', f'{key} is not complete: {state["status"]}'
            assert set(state['cases']) == {c['id'] for c in sources}
            assert state['identity']['panel_sha256'] == sha(base / 'cohort.json')
            assert state['identity']['settings'] == plan['settings'] and state['identity']['shots'] == 1
            checkpoint = state['identity']['checkpoint']
            assert checkpoint['revision'] == plan['models'][key]['revision']
        tokenizer = AutoTokenizer.from_pretrained(checkpoint['directory'], local_files_only=True, trust_remote_code=False)
        tokenizer.backend_tokenizer.normalizer = None
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        primary_start = []
        for case in sources:
            cid = case['id']
            user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
            semantic = messages(templates['system'], user, demo, 'ids')
            if key == 'qwen38-27b':
                result = references['cases'][cid]
            else:
                path = base / key / 'cases' / f'{cid}.json'
                assert sha(path) == state['cases'][cid]['sha256']
                row = read(path)
                assert row['text_sha256'] == case['text_sha256'] and row['role'] == case['role']
                assert row['semantic_messages_sha256'] == fingerprint(semantic)
                result = row['result']
            validate_result(result, case, 'ids', decode)
            prompt = tokenizer.apply_chat_template(semantic, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert prompt == result['prompt_text'], (key, cid, 'prompt changed')
            assert tokenizer.encode(prompt, add_special_tokens=False) == result['prompt_token_ids']
            assert ids_to_offsets(result['raw_response'], candidates(case['text'], 'punctuation-lines')) == result['boundary_offsets']
            seconds = reference_times[cid] if key == 'qwen38-27b' and case['role'] == 'primary' else result['seconds']
            rows[key][cid] = {'offsets': result['boundary_offsets'], 'seconds': seconds,
                'input_tokens': result['prompt_tokens'], 'generated_tokens': result['generated_tokens'],
                'diagnostics': diagnostics(case['text'], result, len(references['cases'][cid]['chunks']), plan['diagnostic_thresholds'])}
        identities[key] = {'name': NAMES[key], 'checkpoint': checkpoint,
            'timing': {'primary_loop_wall_seconds': references['primary_benchmark_summary']['loop_wall_seconds'] if key == 'qwen38-27b' else state.get('primary_loop_wall_seconds'),
                       'primary_fresh_this_process': 512 if key == 'qwen38-27b' else state.get('primary_fresh_this_process'),
                       'source': 'Saved matched 512-review benchmark' if key == 'qwen38-27b' else 'Fresh sequential model comparison; full trace audit/checkpoint overhead differs from benchmark'},
            'native_chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()}
        print('Audited', key, len(sources), 'source slices, JSON traces and native prompts', flush=True)
    cases = [{**{k: c[k] for k in ['id', 'title', 'appid', 'review_id', 'text', 'role', 'source_tokens']},
              'source_characters': len(c['text']),
              'models': {key: rows[key][c['id']] for key in ORDER}} for c in sources]
    roles = {}
    for role in ['primary', 'stress']:
        selected = [c for c in cases if c['role'] == role]
        roles[role] = {'models': {key: summarize(selected, key) for key in ORDER},
            'pairs': {a + '_vs_' + b: pairwise(selected, a, b) for a, b in
                [('qwen35-9b', 'qwen38-27b'), ('qwen36-35b-a3b', 'qwen38-27b'), ('qwen35-9b', 'qwen36-35b-a3b')]}}
    payload = {'kind': 'current-prompt-three-model-comparison', 'model_order': ORDER, 'models': identities,
               'roles': roles, 'thresholds': plan['diagnostic_thresholds'], 'cases': cases,
               'notes': ['All models use current semantic instructions, the same one-shot example and candidate grammar, with thinking disabled. Native chat formatting/tokenization can differ.',
                         '27B is a comparison reference, not annotated semantic ground truth. More/fewer sections and diagnostic flags are not correctness scores.',
                         'Primary and deliberate stress sources remain separate. No per-review annotation is requested.',
                         'Primary timing reuses the matched 27B benchmark. New-model checkpointing/audit overhead differs; timing is observational, not a controlled backend benchmark.',
                         'Reference stress timing comes from the earlier full-bank run, not a contemporaneous stress benchmark.']}
    output = base / 'report'
    output.mkdir(exist_ok=True)
    save(output / 'data.json', payload)
    save(output / 'metrics.json', {key: value for key, value in payload.items() if key != 'cases'})
    shutil.copyfile(ROOT / 'current_models_viewer.js', output / 'viewer.js')
    serialized = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('&', '\\u0026')
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Current-prompt Qwen model comparison</title><style>
:root{color-scheme:dark}body{margin:24px;background:#0b141b;color:#e0e9ef;font:16px/1.5 system-ui,sans-serif}h1{font-size:27px}h2{font-size:21px}a{color:#86cede}button,input,select{font:inherit;background:#14232d;color:inherit;border:1px solid #385161;padding:7px;border-radius:4px}input[type=search]{min-width:240px}select#cases{max-width:100%;width:100%}.controls{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}.muted{color:#b0bec9}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.card{background:#101e28;padding:14px;border:1px solid #324a59;overflow-wrap:anywhere}.chunk{white-space:pre-wrap;padding:9px 0;border-top:1px solid #3d5869}.offset{display:block;color:#95b4c6;font:12px monospace}.flags{color:#ffcf8b}.source{white-space:pre-wrap;overflow-wrap:anywhere;max-height:500px;overflow:auto;background:#101e28;padding:12px}.cut{color:#ffca7d;font:12px monospace;border-left:2px solid #ffca7d}table{border-collapse:collapse;width:100%;margin:12px 0}td,th{border-bottom:1px solid #354a57;text-align:left;padding:8px}small{color:#a6becb}.summary{overflow-x:auto}@media(max-width:1000px){.grid{grid-template-columns:1fr}}
</style><h1>Three Qwen models · current prompts · thinking disabled</h1>
<p>Same source reviews, one-shot example and boundary-ID constraints. Native chat serialization is model-specific. <strong>27B is a reference, not ground truth.</strong> Flags identify cases for discussion; they are not automatic error labels.</p>
<div id="summaries" class="summary"></div><details><summary>Protocol, timing and model provenance</summary><div id="provenance"></div></details>
<h2>Inspect split locations</h2><div class="controls"><select id="role"><option value="primary">Primary · 512 ordinary reviews</option><option value="stress">Diagnostic · 32 long/Unicode reviews</option></select><input id="search" type="search" placeholder="Search title, review ID or text"><label><input id="flagged" type="checkbox"> Flagged cases only</label><select id="sort"><option value="source">Frozen source order</option><option value="difference">Largest section-count difference</option><option value="length">Longest source</option></select></div>
<select id="cases" aria-label="Review"></select><div class="controls"><button id="previous">Previous</button><button id="next">Next</button><span id="position"></span></div><h2 id="title"></h2><p id="case-info" class="muted"></p>
<details><summary>Original review with shared split-position markers</summary><div id="source" class="source"></div></details><div id="comparison" class="grid"></div>
<script id="data" type="application/json">__DATA__</script><script src="viewer.js"></script></html>'''.replace('__DATA__', serialized)
    (output / 'index.html').write_text(html)
    # Round-trip the exact inline JSON, including source strings resembling HTML.
    inline = html.split('<script id="data" type="application/json">', 1)[1].split('</script>', 1)[0]
    assert json.loads(inline) == payload
    audit = {'status': 'passed', 'cases_per_model': len(cases), 'models': len(ORDER),
        'source_and_native_prompt_replays': len(cases) * len(ORDER),
        'all_source_bytes_preserved': True, 'all_native_prompt_and_token_streams_match': True,
        'inline_json_roundtrip': True, 'plan_sha256': sha(base / 'plan.json'),
        'report_implementation_sha256': sha(__file__), 'viewer_sha256': sha(output / 'viewer.js')}
    save(output / 'verification.json', audit)
    print(json.dumps(roles, indent=2), flush=True)
    print('Report:', output / 'index.html', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=DEFAULT)
    build(parser.parse_args().base.resolve())
