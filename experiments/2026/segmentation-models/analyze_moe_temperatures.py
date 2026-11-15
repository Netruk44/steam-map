#!/usr/bin/env python3
"""Audit a frozen MoE temperature sweep and replay bounded retry policies."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import statistics
import sys

from compare_current_models import ROOT, read, save, sha
from moe_temperature_math import case_seed, distance, select_partition, trigger_reasons
from moe_lower_count_math import lower_count_retry, over_split_reasons

DEFAULT = ROOT / 'outputs/moe-temperature-v1'


def compact(case, result, key):
    from llm_constraints import reconstruct, candidates
    offsets = result['boundary_offsets']
    chunks = reconstruct(case['text'], offsets)
    lengths = [len(c['text'].strip()) for c in chunks]
    possible = len(candidates(case['text'], 'punctuation-lines'))
    return {'key': key, 'offsets': offsets, 'sections': len(chunks), 'seconds': result.get('seconds', 0),
            'candidate_count': possible, 'near_all': possible >= 10 and len(offsets) / possible >= .9,
            'reasons': trigger_reasons(case['text'], offsets, possible, lengths),
            'short_sections': sum(n < 40 for n in lengths), 'median_chars': statistics.median(lengths)}


def retry(case, results, attempts, method):
    baseline = results['greedy']
    if not baseline['reasons']:
        return {'selected_condition': 'greedy', 'extra_calls': 0, 'extra_seconds': 0., 'triggered': False,
                'changed': False, 'still_flagged': False, 'offsets': baseline['offsets'], 'disagreement': False}
    first = results[attempts[0]]
    used = ['greedy', attempts[0]]
    if first['offsets'] != baseline['offsets']:
        used.append(attempts[1])
    selected = used[select_partition([results[key]['offsets'] for key in used], method)]
    chosen = results[selected]
    return {'selected_condition': selected, 'extra_calls': len(used) - 1,
            'extra_seconds': sum(results[key]['seconds'] for key in used[1:]),
            'triggered': True, 'changed': chosen['offsets'] != baseline['offsets'],
            'still_flagged': bool(chosen['reasons']), 'offsets': chosen['offsets'],
            'disagreement': len(used) == 3, 'attempts_used': used[1:]}


def describe_group(cases, key):
    values = [c['results'][key] for c in cases]
    return {'reviews': len(cases), 'changed_from_greedy': sum(r['offsets'] != c['results']['greedy']['offsets'] for c, r in zip(cases, values)),
            'sections': sum(r['sections'] for r in values), 'whole_reviews': sum(not r['offsets'] for r in values),
            'near_all_reviews': sum(r['near_all'] for r in values), 'guarded_flagged_reviews': sum(bool(r['reasons']) for r in values),
            'mean_boundary_jaccard_vs_greedy': statistics.mean(1 - distance(r['offsets'], c['results']['greedy']['offsets']) for c, r in zip(cases, values)),
            'recorded_case_seconds': sum(r['seconds'] for r in values)}


def policy_summary(full_cases, sampled, attempts, method):
    changes, details = [], []
    extra_calls = 0
    extra_seconds = 0.
    baseline_seconds = 0.
    flagged_before = flagged_after = disagree = 0
    for case in full_cases:
        row = case['models']['qwen36-35b-a3b']
        baseline = compact(case, {'boundary_offsets': row['offsets'], 'seconds': row['seconds']}, 'greedy')
        baseline_seconds += baseline['seconds']
        flagged_before += bool(baseline['reasons'])
        if baseline['reasons']:
            assert case['id'] in sampled, 'A retry trigger was not sampled'
            result = retry(case, sampled[case['id']]['results'], attempts, method)
            extra_calls += result['extra_calls']
            extra_seconds += result['extra_seconds']
            flagged_after += result['still_flagged']
            disagree += result['disagreement']
            details.append({'id': case['id'], 'title': case['title'], **result})
            if result['changed']:
                changes.append(case['id'])
    return {'reviews': len(full_cases), 'triggered_reviews': flagged_before,
            'extra_calls': extra_calls, 'call_overhead_fraction': extra_calls / len(full_cases),
            'extra_recorded_seconds': extra_seconds, 'baseline_recorded_seconds': baseline_seconds,
            'recorded_time_overhead_fraction': extra_seconds / baseline_seconds,
            'first_retry_disagreed_reviews': disagree, 'changed_reviews': len(changes), 'changed_ids': changes,
            'flagged_after': flagged_after, 'flags_cleared': flagged_before - flagged_after,
            'details': details, 'note': 'Clearing a heuristic flag is not proof of semantic repair. Replay uses saved inference times, excluding production orchestration.'}


def lower_summary(full_cases, sampled, attempts, **settings):
    details, missing = [], []
    baseline_seconds = 0.
    triggers = 0
    for case in full_cases:
        row = case['models']['qwen36-35b-a3b']
        baseline = compact(case, {'boundary_offsets': row['offsets'], 'seconds': row['seconds']}, 'greedy')
        baseline_seconds += baseline['seconds']
        if not over_split_reasons(baseline, settings.get('density', .9), settings.get('absolute_sections', 20)):
            continue
        triggers += 1
        if case['id'] not in sampled:
            missing.append(case['id'])
            continue
        result = lower_count_retry(case, sampled[case['id']]['results'], attempts, **settings)
        details.append({'id': case['id'], 'title': case['title'], 'before_sections': baseline['sections'],
                        'after_sections': len(result['offsets']) + 1, **result})
    return {'reviews': len(full_cases), 'triggered_reviews': triggers, 'covered_triggered_reviews': len(details),
            'unsampled_trigger_ids': missing, 'exact_full_replay': not missing,
            'extra_calls': sum(r['extra_calls'] for r in details),
            'extra_recorded_seconds': sum(r['extra_seconds'] for r in details),
            'baseline_recorded_seconds': baseline_seconds,
            'changed_reviews': sum(r['changed'] for r in details),
            'selected_whole_reviews': sum(r['changed'] and r['after_sections'] == 1 for r in details),
            'flagged_after': sum(r['still_flagged'] for r in details), 'details': details, 'settings': settings,
            'attempts': attempts, 'note': 'Exploratory after seeing results. Missing triggers have no replayed outcomes. Lower count is not semantic accuracy.'}


def build(base):
    plan = read(base / 'plan.json')
    for name, expected in plan['files'].items():
        assert sha(base / name) == expected, name
    frozen = base / 'frozen-inputs'
    for name, expected in plan['frozen_files'].items():
        assert sha(frozen / name) == expected, name
    assert sha(ROOT / 'moe_temperature_math.py') == plan['frozen_files']['moe_temperature_math.py']
    sys.path.insert(0, str(frozen))
    from llm_constraints import candidates, marked_source
    from llm_demonstrations import load_demonstrations, messages
    from report_llm_reviews import validate_result
    from transformers import AutoTokenizer
    state = read(base / 'generation.json')
    assert state['status'] == 'complete'
    assert state['identity']['plan_sha256'] == sha(base / 'plan.json')
    assert read(base / 'reproducibility.json')['same_token_stream_and_response']
    checkpoint = read(base / 'checkpoint.json')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint['directory'], local_files_only=True, trust_remote_code=False)
    tokenizer.backend_tokenizer.normalizer = None
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    source = read(base / 'cohort.json')['cases']
    old = read(base / 'baseline.json')['cases']
    full = read(base / 'full-greedy-panel.json')['cases']
    lookup = {c['id']: c for c in full}
    templates = {n: (frozen / f'templates/llm-section-{n}.txt').read_text() for n in ['system', 'copy', 'ids']}
    demo = load_demonstrations(frozen / 'examples/llm-sections-v1.json', 1, 'punctuation-lines', templates, {'cases': source})
    runs = [(base, plan, state)]
    if 'parent' in plan:
        parent = Path(plan['parent']['directory'])
        assert sha(parent / 'plan.json') == plan['parent']['plan_sha256']
        assert sha(parent / 'generation.json') == plan['parent']['generation_sha256']
        parent_plan, parent_state = read(parent / 'plan.json'), read(parent / 'generation.json')
        assert parent_state['status'] == 'complete'
        assert parent_state['identity']['plan_sha256'] == sha(parent / 'plan.json')
        assert parent_plan['settings'] == plan['settings'] and parent_plan['sampling'] == plan['sampling']
        for name, expected in parent_plan['files'].items():
            assert expected == plan['files'][name] and sha(parent / name) == expected
        for name, expected in parent_plan['frozen_files'].items():
            assert sha(parent / 'frozen-inputs' / name) == expected
            if name != 'run_moe_temperatures.py':
                assert expected == plan['frozen_files'][name]
        runs.insert(0, (parent, parent_plan, parent_state))
    conditions_by_key = {c['key']: c for _, rp, _ in runs for c in rp['conditions']}
    conditions = sorted(conditions_by_key.values(), key=lambda c: (c['temperature'], c['seed']))
    temperatures = [str(round(c['temperature'] * 100)) for c in conditions if c['temperature'] > 0 and c['seed'] == 0]
    over_specs = {}
    if 'parent' in plan:
        for protocol, attempts in plan['policy_runs'].items():
            for budget in [1, 2]:
                over_specs[f'lower:{protocol}:{budget}-retry'] = (attempts, {'budget': budget})
            for selector in ['medoid', 'median_count', 'exact_majority']:
                over_specs[f'over:{protocol}:{selector}'] = (attempts, {'budget': 2, 'selector': selector})
    cases = []
    for case in source:
        assert hashlib.sha256(case['text'].encode()).hexdigest() == case['text_sha256']
        baseline = old[case['id']]['result']
        validate_result(baseline, case, 'ids', decode)
        user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
        prompt = tokenizer.apply_chat_template(messages(templates['system'], user, demo, 'ids'), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert prompt == baseline['prompt_text'] and prompt_ids == baseline['prompt_token_ids']
        results = {'greedy': compact(case, baseline, 'greedy')}
        for run_base, run_plan, run_state in runs:
            for condition in run_plan['conditions']:
                key = condition['key']
                path = run_base / key / 'cases' / f'{case["id"]}.json'
                assert sha(path) == run_state['conditions'][key]['cases'][case['id']]['sha256']
                row = read(path)
                assert row['id'] == case['id'] and row['text_sha256'] == case['text_sha256'] and row['selection_group'] == case['selection_group']
                result = row['result']
                validate_result(result, case, 'ids', decode)
                assert result['prompt_text'] == prompt and result['prompt_token_ids'] == prompt_ids
                assert result['sampling'] == {**condition, 'effective_case_seed': case_seed(condition['seed'], case['id'])}
                if key == 'greedy-control':
                    assert result['boundary_offsets'] == baseline['boundary_offsets']
                    assert [s['token'] for s in result['generated_steps']] == [s['token'] for s in baseline['generated_steps']]
                results[key] = compact(case, result, key)
        entry = {**case, 'source_characters': len(case['text']), 'results': results,
                 'reference_27b': lookup[case['id']]['models']['qwen38-27b']['offsets'], 'policies': {}}
        for protocol, attempts in plan['policy_runs'].items():
            for method in plan['policies']:
                entry['policies'][protocol + ':' + method] = retry(case, results, attempts, method)
        for key, (attempts, settings) in over_specs.items():
            entry['policies'][key] = lower_count_retry(case, results, attempts, **settings)
        cases.append(entry)
    groups = {}
    for group in ['targeted_primary', 'ordinary_control', 'stress']:
        selected = [c for c in cases if c['selection_group'] == group]
        summary = {'reviews': len(selected), 'baseline': describe_group(selected, 'greedy'), 'conditions': {}, 'temperatures': {}}
        for condition in conditions:
            summary['conditions'][condition['key']] = describe_group(selected, condition['key'])
        for t in temperatures:
            keys = [f't{t}-s{seed}' for seed in [0, 1, 2]]
            summary['temperatures'][t] = {
                'any_changed_from_greedy': sum(any(c['results'][k]['offsets'] != c['results']['greedy']['offsets'] for k in keys) for c in selected),
                'three_seeds_unanimous': sum(all(c['results'][keys[0]]['offsets'] == c['results'][k]['offsets'] for k in keys[1:]) for c in selected),
                'changed_per_seed': [summary['conditions'][k]['changed_from_greedy'] for k in keys],
                'sections_per_seed': [summary['conditions'][k]['sections'] for k in keys],
                'near_all_per_seed': [summary['conditions'][k]['near_all_reviews'] for k in keys],
                'whole_per_seed': [summary['conditions'][k]['whole_reviews'] for k in keys]}
        groups[group] = summary
    sampled = {c['id']: c for c in cases}
    policies = {}
    for role in ['primary', 'stress']:
        selected = [c for c in full if c['role'] == role]
        policies[role] = {protocol + ':' + method: policy_summary(selected, sampled, attempts, method)
                          for protocol, attempts in plan['policy_runs'].items() for method in plan['policies']}
    assert set(plan['full_primary_guarded_trigger_ids']) == {r['id'] for r in policies['primary']['same_temperature:medoid']['details']}
    lower_policies, threshold_sensitivity = {}, []
    for role in ['primary', 'stress']:
        selected = [c for c in full if c['role'] == role]
        lower_policies[role] = {key: lower_summary(selected, sampled, attempts, **settings)
                               for key, (attempts, settings) in over_specs.items()}
        if over_specs:
            for density in [.5, .7, .9]:
                for absolute in [None, 20, 50]:
                    threshold_sensitivity.append({'role': role, **lower_summary(selected, sampled,
                        plan['policy_runs']['same_temperature'], density=density, absolute_sections=absolute)})
    sensitivity = []
    for t in temperatures:
        for a, b in itertools.combinations([0, 1, 2], 2):
            attempts = [f't{t}-s{a}', f't{t}-s{b}']
            for method in plan['policies']:
                value = policy_summary([c for c in full if c['role'] == 'primary'], sampled, attempts, method)
                sensitivity.append({'temperature': int(t) / 100, 'seeds': [a, b], 'method': method,
                                    **{k: v for k, v in value.items() if k not in ['details', 'note']}})
    payload = {'kind': 'moe-temperature-analysis', 'conditions': conditions, 'groups': groups,
        'policies': policies, 'seed_pair_sensitivity': sensitivity,
        'lower_count_policies': lower_policies, 'threshold_sensitivity': threshold_sensitivity,
        'literal_trigger_full_primary': {'triggered': plan['full_primary_literal_empty_or_near_all_count'], 'reviews': 512,
            'one_extra_call_overhead_fraction': plan['full_primary_literal_empty_or_near_all_count'] / 512,
            'two_extra_call_overhead_fraction': 2 * plan['full_primary_literal_empty_or_near_all_count'] / 512,
            'note': 'Retry outcomes are not simulated for all literal-trigger cases: the bounded panel does not cover all 281. Call-count bounds are exact for this frozen full primary baseline.'},
        'cases': cases,
        'notes': ['128-review panel is targeted, not a random prevalence estimate: 18 targeted primary + 78 stratified controls + all 32 stress.',
                  'Zero boundaries means one intact review. An empty boundary list can be correct; no result has zero source sections.',
                  '27B is context, not semantic ground truth. Stability and heuristic flag removal are not accuracy.',
                  'Seeds are independent within a temperature; the same seeds are paired across temperatures, so conditions across temperatures are not independent draws.',
                  'Retry policies use only source and greedy-output features, never the 27B result. They preserve an actual sampled partition and stop after first agreement.',
                  'Full 512-primary guarded-policy replay is valid because all eleven triggers were sampled. Untriggered reviews retain their existing greedy partitions.',
                  'Seed-pair and lower-count/threshold sensitivity are exploratory, not a selected best-seed recommendation. Production defaults are unchanged.']}
    output = base / 'report'
    output.mkdir(exist_ok=True)
    save(output / 'data.json', payload)
    save(output / 'metrics.json', {k: v for k, v in payload.items() if k != 'cases'})
    shutil.copyfile(ROOT / 'moe_temperature_viewer.js', output / 'viewer.js')
    body = (ROOT / 'moe_temperature_report.html').read_text()
    serialized = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('&', '\\u0026')
    intro = ('This report includes the earlier low temperatures and the higher-temperature extension. '
             'Lower-count selection uses an exploratory trigger: at least 90% of candidates selected (at least ten candidates), '
             'or at least 20 sections. One or two retries are always taken when triggered, including after first agreement. '
             'Compare the selected passages: fewer sections and cleared flags do not establish quality.') if over_specs else (
             'The planned T=0.2 retry policy changes two of 512 primary reviews with 15 extra calls; '
             'exact-majority selection changes none. Stable over- and under-splits remain.')
    html = body.replace('__DATA__', serialized).replace('__FINDING__', intro)
    assert json.loads(html.split('<script id="data" type="application/json">', 1)[1].split('</script>', 1)[0]) == payload
    (output / 'index.html').write_text(html)
    save(output / 'verification.json', {'status': 'passed', 'new_outputs_audited': len(cases) * len(plan['conditions']),
        'reused_outputs_audited': len(cases) * sum(len(rp['conditions']) for rb, rp, _ in runs if rb != base),
        'baseline_outputs_audited': len(cases), 'greedy_control_exact_token_streams': len(cases) * len(runs),
        'all_source_bytes_and_native_prompts_preserved': True, 'recorded_seeds_verified': True,
        'inline_json_roundtrip': True, 'repeated_seed_probe': read(base / 'reproducibility.json'),
        'plan_sha256': sha(base / 'plan.json'), 'implementation_sha256': sha(__file__),
        'math_sha256': sha(ROOT / 'moe_temperature_math.py'), 'lower_count_math_sha256': sha(ROOT / 'moe_lower_count_math.py'),
        'viewer_sha256': sha(output / 'viewer.js')})
    print('Audited', len(cases) * len(plan['conditions']), 'outputs; report', output / 'index.html', flush=True)
    for name, value in policies['primary'].items():
        print(name, 'extra calls', value['extra_calls'], 'changed', value['changed_reviews'], 'remaining flags', value['flagged_after'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=DEFAULT)
    build(parser.parse_args().base.resolve())
