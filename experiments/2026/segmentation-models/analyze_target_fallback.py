#!/usr/bin/env python3
"""Replay target-rate fallbacks on audited temperature outputs; no inference."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

from compare_current_models import ROOT, read, save, sha
from moe_target_math import fit_targets, prediction, target_retry

DEFAULT_INPUT = ROOT / 'outputs/moe-temperature-v2'
DEFAULT_OUTPUT = ROOT / 'outputs/moe-target-fallback-v1'


def summary(full, sampled, fit, mode, attempts, budget=2, relative_tolerance=.75, absolute_tolerance=2, require_within_band=False):
    details, missing = [], []
    triggers = 0
    for c in full:
        baseline = c['models']['qwen36-35b-a3b']
        target = prediction(fit, c['source_tokens'], baseline['diagnostics']['candidate_count'], mode)
        settings = dict(budget=budget, relative_tolerance=relative_tolerance, absolute_tolerance=absolute_tolerance,
                        require_within_band=require_within_band)
        # Determine the trigger without attempting unavailable calls.
        error = abs(len(baseline['offsets']) - target['expected_cuts'])
        tolerance = max(absolute_tolerance, relative_tolerance * target['expected_cuts'])
        if error <= tolerance:
            continue
        triggers += 1
        if c['id'] not in sampled:
            missing.append({'id': c['id'], 'title': c['title'], 'target': target,
                            'before_sections': len(baseline['offsets']) + 1})
            continue
        r = target_retry(sampled[c['id']]['results'], target, attempts, **settings)
        details.append({'id': c['id'], 'title': c['title'], 'before_sections': len(baseline['offsets']) + 1,
                        'after_sections': len(r['offsets']) + 1, **r})
    return {'reviews': len(full), 'triggered_reviews': triggers, 'covered_triggered_reviews': len(details),
            'exact_full_replay': not missing, 'missing_triggers': missing,
            'required_extra_calls_full_bank': triggers * budget,
            'observed_extra_calls': sum(r['extra_calls'] for r in details),
            'observed_extra_seconds': sum(r['extra_seconds'] for r in details),
            'observed_changed_reviews': sum(r['changed'] for r in details),
            'observed_changed_to_whole': sum(r['changed'] and r['after_sections'] == 1 for r in details),
            'observed_still_outside_band': sum(r['still_flagged'] for r in details),
            'settings': dict(mode=mode, attempts=attempts, **settings), 'details': details}


def build(base, output):
    plan = read(base / 'plan.json')
    for name, expected in plan['files'].items():
        assert sha(base / name) == expected
    for name, expected in plan['frozen_files'].items():
        assert sha(base / 'frozen-inputs' / name) == expected
    audit = read(base / 'report/verification.json')
    ui_audit = read(base / 'report/viewer-verification.json')
    assert audit['status'] == ui_audit['status'] == 'passed'
    assert audit['plan_sha256'] == sha(base / 'plan.json')
    assert ui_audit['data_sha256'] == sha(base / 'report/data.json')
    source = read(base / 'report/data.json')
    full = read(base / 'full-greedy-panel.json')['cases']
    cases = copy.deepcopy(source['cases'])
    sampled = {c['id']: c for c in cases}
    lookup = {c['id']: c for c in full}
    for c in cases:
        original = lookup[c['id']]
        assert c['text'] == original['text'] and c['source_tokens'] == original['source_tokens']
        assert c['text_sha256'] == hashlib.sha256(c['text'].encode()).hexdigest()
        assert c['results']['greedy']['offsets'] == original['models']['qwen36-35b-a3b']['offsets']
        for r in c['results'].values():
            assert r['offsets'] == sorted(set(r['offsets']))
            assert all(0 < n < len(c['text']) for n in r['offsets'])
            assert r['sections'] == len(r['offsets']) + 1
            assert r['candidate_count'] == original['models']['qwen38-27b']['diagnostics']['candidate_count']
    train = [c for c in full if c['role'] == 'primary' and c['id'] not in sampled]
    rows = [{'id': c['id'], 'tokens': c['source_tokens'], 'candidates': c['models']['qwen38-27b']['diagnostics']['candidate_count'],
             'cuts': len(c['models']['qwen38-27b']['offsets'])} for c in train]
    fit = fit_targets(rows)
    assert not set(fit['training_ids']) & set(sampled)
    specifications = {f'target:{mode}:{budget}-retry': (mode, budget, ['t70-s0', 't70-s1'], False)
                      for mode in ['global', 'length'] for budget in [1, 2]}
    specifications.update({f'target:{mode}:2-retry-gated': (mode, 2, ['t70-s0', 't70-s1'], True)
                           for mode in ['global', 'length']})
    for c in cases:
        c['targets'] = {mode: prediction(fit, c['source_tokens'], c['results']['greedy']['candidate_count'], mode)
                        for mode in ['global', 'length']}
        for key, (mode, budget, attempts, gated) in specifications.items():
            c['policies'][key] = target_retry(c['results'], c['targets'][mode], attempts, budget=budget, require_within_band=gated)
    summaries = {}
    for role in ['primary', 'stress']:
        selected = [c for c in full if c['role'] == role and (role != 'primary' or c['id'] in sampled)]
        # Evaluation remains disjoint from fitting; full-bank trigger counts are deployment estimates.
        summaries[role] = {key: summary(selected, sampled, fit, mode, attempts, budget, require_within_band=gated)
                           for key, (mode, budget, attempts, gated) in specifications.items()}
    groups = {group: {key: summary([lookup[c['id']] for c in cases if c['selection_group'] == group], sampled,
                                   fit, mode, attempts, budget, require_within_band=gated)
                      for key, (mode, budget, attempts, gated) in specifications.items()}
              for group in ['targeted_primary', 'ordinary_control', 'stress']}
    deployment = {key: summary([c for c in full if c['role'] == 'primary'], sampled, fit, mode, attempts, budget, require_within_band=gated)
                  for key, (mode, budget, attempts, gated) in specifications.items()}
    sensitivity = []
    for mode in ['global', 'length']:
        for relative in [.5, .75, .9]:
            for role in ['primary', 'stress']:
                selected = [c for c in full if c['role'] == role and (role != 'primary' or c['id'] in sampled)]
                sensitivity.append({'role': role, **summary(selected, sampled, fit, mode, ['t70-s0', 't70-s1'], relative_tolerance=relative)})
    payload = {**source, 'kind': 'moe-target-rate-fallback', 'cases': cases, 'calibration': fit,
               'target_policies': summaries, 'target_groups': groups, 'target_deployment_coverage': deployment, 'target_sensitivity': sensitivity}
    payload['notes'] = source['notes'] + [
        'Target rates are equal-review mean fractions from 416 disjoint primary 27B reviews; no per-case 27B answer is used at replay time.',
        'Length targets use frozen source-token bins [0,32), [32,128), [128,512), [512,infinity). Long-bin calibration is sparse.',
        'Default trigger: absolute cut-count error > max(2, 0.75 * expected cuts). Keep greedy inside the band; otherwise one or two T=0.7 retries.',
        'Select the actual observed partition nearest the target; ties retain greedy. Two retries continue even after first agreement.',
        'Target proximity is not semantic accuracy. This is a post-hoc replay using previously inspected cases.',
        'Primary evaluation is 96 held-out reviews, not the fitting set. Full-512 trigger estimates include fitting reviews and are not held-out quality results.']
    output.mkdir(parents=True, exist_ok=True)
    save(output / 'calibration.json', {'fit': fit, 'rows': rows})
    report = output / 'report'
    report.mkdir(exist_ok=True)
    save(report / 'data.json', payload)
    save(report / 'metrics.json', {k: v for k, v in payload.items() if k != 'cases'})
    shutil.copyfile(ROOT / 'moe_temperature_viewer.js', report / 'viewer.js')
    template = (ROOT / 'moe_temperature_report.html').read_text()
    template = template.replace('MoE low-temperature segmentation', 'MoE target-rate fallback')
    template = template.replace('MoE segmentation · low temperatures and bounded retries', 'MoE segmentation · target-rate fallback')
    template = template.replace('42_higher-temperature-and-lower-count-findings.md', '43_target-rate-fallback-findings.md').replace('Higher-temperature findings', 'Target-rate findings')
    intro = ('Temperature zero remains the baseline. Expected split rates are fitted from 416 separate 27B reviews. '
             'Compare a global target with token-length-bin targets; only outlying greedy outputs receive up to two T=0.7 retries. '
             'Select the actual partition closest to its expected split rate. These target-fit and trigger choices are exploratory.')
    encoded = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('&', '\\u0026')
    html = template.replace('__FINDING__', intro).replace('__DATA__', encoded)
    assert json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0]) == payload
    (report / 'index.html').write_text(html)
    save(report / 'verification.json', {'status': 'passed', 'calibration_reviews': len(train), 'evaluation_reviews': len(cases),
        'calibration_evaluation_ids_disjoint': True, 'input_data_sha256': sha(base / 'report/data.json'),
        'upstream_verification_sha256': sha(base / 'report/verification.json'), 'upstream_viewer_verification_sha256': sha(base / 'report/viewer-verification.json'),
        'input_plan_sha256': sha(base / 'plan.json'), 'calibration_sha256': sha(output / 'calibration.json'),
        'implementation_sha256': sha(__file__), 'math_sha256': sha(ROOT / 'moe_target_math.py'),
        'viewer_sha256': sha(report / 'viewer.js'), 'inline_json_roundtrip': True, 'no_inference': True})
    print('Report:', report / 'index.html')
    for role, values in summaries.items():
        for key, r in values.items():
            print(role, key, 'triggers', r['triggered_reviews'], 'changed', r['observed_changed_reviews'],
                  'unresolved', r['observed_still_outside_band'], 'extra calls', r['observed_extra_calls'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.base.resolve(), args.output.resolve())
