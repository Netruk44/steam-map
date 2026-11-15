#!/usr/bin/env python3
"""Frozen MoE temperature sweeps; no production segmentation defaults change."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

from compare_current_models import ROOT, fingerprint, read, save, sha
from moe_temperature_math import case_seed, trigger_reasons

DEFAULT = ROOT / 'outputs/moe-temperature-v1'
UPSTREAM = ROOT / 'outputs/current-prompt-models-v1'


def temperature_conditions(temperatures):
    """Unambiguous condition names, with a fresh greedy control in every sweep."""
    values = list(temperatures)
    if not values or any(not math.isfinite(t) or t <= 0 or abs(t * 100 - round(t * 100)) > 1e-8 for t in values):
        raise ValueError('Temperatures must be finite, positive values with at most two decimal places')
    if len(values) != len(set(values)):
        raise ValueError('Temperatures must be distinct')
    return [{'key': 'greedy-control', 'temperature': 0., 'seed': 0}] + [
        {'key': f't{round(t * 100):02d}-s{seed}', 'temperature': t, 'seed': seed}
        for t in values for seed in [0, 1, 2]]


def prepare_extension(base, source_base, temperatures):
    """Copy exact frozen membership/inputs from a completed sweep into a new run."""
    conditions = temperature_conditions(temperatures)
    source = read(source_base / 'plan.json')
    generation = read(source_base / 'generation.json')
    assert generation['status'] == 'complete', 'Source sweep must be complete'
    assert generation['identity']['plan_sha256'] == sha(source_base / 'plan.json')
    for name, expected in source['files'].items():
        assert sha(source_base / name) == expected, name
    for name, expected in source['frozen_files'].items():
        assert sha(source_base / 'frozen-inputs' / name) == expected, name
    base.mkdir(parents=True, exist_ok=False)
    for name in source['files']:
        shutil.copyfile(source_base / name, base / name)
    frozen = base / 'frozen-inputs'
    shutil.copytree(source_base / 'frozen-inputs', frozen)
    # The sampler itself is unchanged; freeze the updated preparation/CLI driver.
    shutil.copyfile(Path(__file__), frozen / Path(__file__).name)
    plan = dict(source)
    middle = len(temperatures) // 2
    key = lambda t, seed: f't{round(t * 100):02d}-s{seed}'
    plan.update(kind='moe_temperature_extension', conditions=conditions,
        parent={'directory': str(source_base), 'plan_sha256': sha(source_base / 'plan.json'),
                'generation_sha256': sha(source_base / 'generation.json'),
                'note': 'Exact same source membership, baseline, checkpoint, prompts, grammar and seed derivation. Parent outputs are unchanged.'},
        model_card={'url': 'https://huggingface.co/Qwen/Qwen3.6-35B-A3B',
                    'checked_date': '2026-10-30', 'recommended_non_thinking_temperature': .7,
                    'scope': 'Temperature-only extension. Does not test the full model-card sampling prescription.'},
        policy_runs={'same_temperature': [key(temperatures[middle], 0), key(temperatures[middle], 1)],
                     'mixed_temperature': [key(temperatures[0], 0), key(temperatures[-1], 1)]},
        frozen_files={name: sha(frozen / name) for name in source['frozen_files']})
    save(base / 'plan.json', plan)
    print('Prepared matched extension:', len(read(base / 'cohort.json')['cases']), 'reviews;',
          len(conditions), 'conditions;', list(temperatures), flush=True)


def prepare(base):
    payload = read(UPSTREAM / 'report/data.json')
    primary = [c for c in payload['cases'] if c['role'] == 'primary']
    targets = set()
    trigger_ids = []
    for c in primary:
        row = c['models']['qwen36-35b-a3b']
        reasons = trigger_reasons(c['text'], row['offsets'], row['diagnostics']['candidate_count'], row['diagnostics']['trimmed_lengths'])
        if reasons:
            trigger_ids.append(c['id'])
        if reasons or row['diagnostics']['flags']:
            targets.add(c['id'])
    needed = 96 - len(targets)
    assert needed >= 0
    controls = []
    for whole, count in [(True, needed // 2), (False, needed - needed // 2)]:
        eligible = [c for c in primary if c['id'] not in targets and (not c['models']['qwen36-35b-a3b']['offsets']) == whole]
        eligible.sort(key=lambda c: hashlib.sha256(('moe-temperature-controls:' + c['id']).encode()).hexdigest())
        assert len(eligible) >= count
        controls.extend(c['id'] for c in eligible[:count])
    chosen = targets | set(controls) | {c['id'] for c in payload['cases'] if c['role'] == 'stress'}
    cases = []
    baseline = {}
    for c in payload['cases']:
        if c['id'] not in chosen:
            continue
        path = UPSTREAM / 'qwen36-35b-a3b/cases' / f'{c["id"]}.json'
        row = read(path)
        assert row['result']['status'] == 'complete'
        case = {k: c[k] for k in ['id', 'appid', 'review_id', 'title', 'text', 'role', 'source_tokens']}
        case['text_sha256'] = hashlib.sha256(c['text'].encode()).hexdigest()
        case['selection_group'] = 'stress' if c['role'] == 'stress' else 'targeted_primary' if c['id'] in targets else 'ordinary_control'
        cases.append(case)
        baseline[c['id']] = row
    assert len(cases) == 128 and set(trigger_ids) <= chosen
    base.mkdir(parents=True, exist_ok=False)
    frozen = base / 'frozen-inputs'
    names = ['llm_segment_reviews.py', 'llm_constraints.py', 'llm_demonstrations.py', 'report_llm_reviews.py',
             'templates/llm-section-system.txt', 'templates/llm-section-ids.txt', 'templates/llm-section-copy.txt',
             'examples/llm-sections-v1.json']
    for name in names:
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(UPSTREAM / 'frozen-inputs' / name, target)
    for name in [Path(__file__).name, 'moe_temperature_math.py']:
        shutil.copyfile(ROOT / name, frozen / name)
        names.append(name)
    save(base / 'cohort.json', {'kind': 'targeted_moe_temperature_panel', 'cases': cases,
        'selection': 'All guarded-trigger and previously flagged primary cases, deterministic equal whole/split controls filling 96 primary, all 32 stress cases. Not a population prevalence sample.'})
    save(base / 'baseline.json', {'cases': baseline, 'upstream': str(UPSTREAM), 'source_data_sha256': sha(UPSTREAM / 'report/data.json')})
    save(base / 'full-greedy-panel.json', payload)
    checkpoint = read(UPSTREAM / 'qwen36-35b-a3b/run.json')['identity']['checkpoint']
    save(base / 'checkpoint.json', checkpoint)
    conditions = temperature_conditions([.1, .2, .3])
    plan = {'kind': 'moe_low_temperature_experiment', 'conditions': conditions,
        'settings': {'max_context': 131072, 'max_id_tokens': 16384, 'candidate_policy': 'punctuation-lines',
                     'memory_limit_gib': 72, 'enable_thinking': False, 'prefill_step': 256},
        'sampling': 'Categorical softmax over allowed token logits / temperature; greedy argmax at zero; no top-p/top-k/repetition penalties. Forced tokens consume no RNG. Per-review seed is hash(seed, case ID), shared across temperatures for matched comparisons.',
        'retry_trigger': {'whole': 'No boundaries AND >=8 candidates AND >=240 source characters',
            'near_all': '>=10 candidates AND >=90% selected', 'short': '>=3 sections shorter than 40 trimmed characters AND >=50% of sections'},
        'full_primary_guarded_trigger_ids': trigger_ids,
        'full_primary_literal_empty_or_near_all_count': sum(not c['models']['qwen36-35b-a3b']['offsets'] or 'near_all_candidates' in c['models']['qwen36-35b-a3b']['diagnostics']['flags'] for c in primary),
        'policies': ['medoid', 'median_count', 'exact_majority'],
        'policy_runs': {'same_temperature': ['t20-s0', 't20-s1'], 'mixed_temperature': ['t10-s0', 't30-s1']},
        'policy_notes': 'Trigger based on greedy source/output only. Retry once; stop if first agrees with greedy; otherwise retry a second time. Choose an actual observed partition, never average source offsets. Baseline wins unresolved ties. Reference agreement is diagnostic, not correctness.',
        'files': {name: sha(base / name) for name in ['cohort.json', 'baseline.json', 'full-greedy-panel.json', 'checkpoint.json']},
        'frozen_files': {name: sha(frozen / name) for name in names}}
    save(base / 'plan.json', plan)
    print('Prepared', len(cases), 'reviews;', len(targets), 'targeted primary;', len(controls), 'ordinary controls; 32 stress;', len(trigger_ids), 'full-bank guarded triggers.', flush=True)


def run(base):
    plan = read(base / 'plan.json')
    for name, expected in plan['files'].items():
        assert sha(base / name) == expected, name
    frozen = base / 'frozen-inputs'
    for name, expected in plan['frozen_files'].items():
        assert sha(frozen / name) == expected, name
    sys.path.insert(0, str(frozen))
    from llm_segment_reviews import Engine, segment
    from report_llm_reviews import validate_result
    from llm_demonstrations import load_demonstrations
    checkpoint = read(base / 'checkpoint.json')
    for name, identity in checkpoint['files'].items():
        assert sha(Path(checkpoint['directory']) / name) == identity['sha256'], name
    cases = read(base / 'cohort.json')['cases']
    old = read(base / 'baseline.json')['cases']
    templates = {n: (frozen / f'templates/llm-section-{n}.txt').read_text() for n in ['system', 'copy', 'ids']}
    demo = load_demonstrations(frozen / 'examples/llm-sections-v1.json', 1, 'punctuation-lines', templates, {'cases': cases})

    class SamplingEngine(Engine):
        temperature = 0.
        def generate(self, prompt_ids, state, allowed_tokens, advance, max_tokens):
            mx = self.mx
            cache = self.make_cache(self.model)
            position = 0
            steps = []
            while len(prompt_ids) - position > 1:
                size = min(256, len(prompt_ids) - position - 1)
                self.model(mx.array([prompt_ids[position:position + size]]), cache=cache)
                mx.eval([entry.state for entry in cache])
                position += size
                mx.clear_cache()
            current = prompt_ids[-1]
            try:
                for index in range(max_tokens):
                    if state.complete:
                        break
                    logits = self.model(mx.array([[current]]), cache=cache)[0, -1]
                    allowed = list(allowed_tokens())
                    if not allowed:
                        raise ValueError('Constraint has no valid continuation')
                    if len(allowed) == 1:
                        current, scores = allowed[0], None
                    else:
                        values = logits[mx.array(allowed)]
                        choice = mx.argmax(values) if self.temperature == 0 else mx.random.categorical(values / self.temperature)
                        mx.eval(choice, values)
                        if not bool(mx.all(mx.isfinite(values)).item()):
                            raise ValueError('Non-finite allowed logits')
                        current = allowed[int(choice.item())]
                        scores = values.tolist() if len(allowed) <= 2 else None
                    advance(current)
                    mx.eval([entry.state for entry in cache])
                    steps.append({'token': current, 'allowed_token_count': len(allowed), 'allowed_logits': scores})
                    if index % 128 == 0:
                        mx.clear_cache()
                if not state.complete:
                    raise ValueError('Output token budget exhausted; no truncated segmentation accepted')
                return steps
            finally:
                del cache
                mx.clear_cache()

    engine = SamplingEngine(checkpoint, 72)
    engine.json_tokens()
    settings = SimpleNamespace(**plan['settings'])
    identity = {'plan_sha256': sha(base / 'plan.json'), 'checkpoint': checkpoint,
        'software': {n: importlib.metadata.version(n) for n in ['mlx', 'mlx-lm', 'transformers', 'tokenizers']},
        'device': engine.mx.device_info()}
    path = base / 'generation.json'
    state = read(path) if path.exists() else {'status': 'prepared', 'identity': identity, 'conditions': {}}
    assert state['identity'] == identity

    def one(case, condition):
        engine.temperature = condition['temperature']
        effective = case_seed(condition['seed'], case['id'])
        engine.mx.random.seed(effective)
        result = segment(engine, case['text'], 'ids', settings, templates, demo)
        validate_result(result, case, 'ids', engine.decode)
        result['sampling'] = {**condition, 'effective_case_seed': effective}
        assert result['prompt_text'] == old[case['id']]['result']['prompt_text']
        assert result['prompt_token_ids'] == old[case['id']]['result']['prompt_token_ids']
        return result

    # A repeated positive-temperature case verifies seeding before the sweep.
    probe = next(c for c in cases if c['id'] == '620980-188155109')
    condition = {'key': 'reproducibility-probe', 'temperature': .2, 'seed': 0}
    a, b = one(probe, condition), one(probe, condition)
    assert a['raw_response'] == b['raw_response'] and [s['token'] for s in a['generated_steps']] == [s['token'] for s in b['generated_steps']]
    save(base / 'reproducibility.json', {'status': 'passed', 'case_id': probe['id'], 'condition': condition,
        'same_token_stream_and_response': True, 'response': a['raw_response'], 'seconds': [a['seconds'], b['seconds']]})
    state['status'] = 'running'
    save(path, state)
    try:
        for condition in plan['conditions']:
            key = condition['key']
            entry = state['conditions'].setdefault(key, {'status': 'running', 'cases': {}})
            start = time.perf_counter()
            for index, case in enumerate(cases):
                target = base / key / 'cases' / f'{case["id"]}.json'
                if case['id'] in entry['cases']:
                    assert sha(target) == entry['cases'][case['id']]['sha256']
                    continue
                try:
                    result = one(case, condition)
                    if condition['temperature'] == 0:
                        assert result['boundary_offsets'] == old[case['id']]['result']['boundary_offsets'], 'Greedy partitions changed'
                        assert [s['token'] for s in result['generated_steps']] == [s['token'] for s in old[case['id']]['result']['generated_steps']], 'Greedy token stream changed'
                except Exception as exc:
                    result = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
                save(target, {'id': case['id'], 'text_sha256': case['text_sha256'], 'selection_group': case['selection_group'], 'result': result})
                entry['cases'][case['id']] = {'sha256': sha(target), 'status': result['status'], 'seconds': result.get('seconds')}
                save(path, state)
                print(key, f'{index + 1}/{len(cases)}', case['id'], result['status'], len(result.get('chunks', [])), round(result.get('seconds', 0), 3), flush=True)
                if condition['temperature'] == 0 and result['status'] != 'complete':
                    raise RuntimeError(result['error'])
            entry['last_process_wall_seconds'] = time.perf_counter() - start
            entry['status'] = 'complete' if all(r['status'] == 'complete' for r in entry['cases'].values()) else 'complete_with_failures'
            save(path, state)
        state['status'] = 'complete' if all(e['status'] == 'complete' for e in state['conditions'].values()) else 'complete_with_failures'
    except BaseException as exc:
        state['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        state['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        save(path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'prepare-extension', 'run'])
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--source-base', type=Path, default=DEFAULT)
    parser.add_argument('--temperatures', type=float, nargs='+', default=[.5, .7, 1.])
    args = parser.parse_args()
    if args.command == 'prepare-extension':
        prepare_extension(args.base.resolve(), args.source_base.resolve(), args.temperatures)
    else:
        (prepare if args.command == 'prepare' else run)(args.base.resolve())
