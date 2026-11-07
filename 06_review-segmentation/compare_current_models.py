#!/usr/bin/env python3
"""Matched current-prompt IDs experiment: 9B, 27B reference, and 35B-A3B MoE."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT = ROOT / 'outputs/current-prompt-models-v1'
MODELS = {
    'qwen35-9b': ('llm-checkpoint.json', 'mlx-community/Qwen3.5-9B-4bit'),
    'qwen36-35b-a3b': ('llm-checkpoint-qwen36-35b-a3b.json', 'mlx-community/Qwen3.6-35B-A3B-4bit'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while data := stream.read(8 * 1024**2):
            h.update(data)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def prepare(base):
    fixture = REPO / '09_throughput-benchmark/data/reviews.jsonl'
    cases = [json.loads(line) for line in fixture.read_text().splitlines()]
    assert len(cases) == 544 and len({c['id'] for c in cases}) == 544
    assert sum(c['role'] == 'primary' for c in cases) == 512
    bank = REPO / '12_plotly-map/outputs/bounded-map-all'
    reference_path = bank / 'segmentation/results.json'
    reference = read(reference_path)
    old = {r['id']: r for r in reference['cases']}
    files = ['llm_segment_reviews.py', 'llm_constraints.py', 'llm_demonstrations.py', 'report_llm_reviews.py', Path(__file__).name,
             'examples/llm-sections-v1.json'] + [f'templates/llm-section-{name}.txt' for name in ['system', 'copy', 'ids']]
    for name in ['system', 'copy', 'ids']:
        assert (ROOT / f'templates/llm-section-{name}.txt').read_text() == reference['templates'][name]['text']
    assert not reference['configuration']['enable_thinking'] and reference['shots'] == 1
    references = {}
    for case in cases:
        assert hashlib.sha256(case['text'].encode()).hexdigest() == case['text_sha256']
        row = old[case['id']]
        assert row['text_sha256'] == case['text_sha256']
        result = row['results']['ids']
        assert result['status'] == 'complete' and result['boundary_offsets'] == case['reference_boundary_offsets']
        references[case['id']] = result
    # The completed benchmark supplies matched primary timing without a 27B rerun.
    timing_base = REPO / '09_throughput-benchmark/dist/review-throughput-v1/outputs/mac-baseline-fixed/segmentation'
    timing = read(timing_base / 'summary.json')
    timed = [json.loads(s) for s in (timing_base / 'items.jsonl').read_text().splitlines()]
    timed = [r for r in timed if r['phase'] == 'measured']
    assert timing['status'] == 'complete' and timing['successful_items'] == 512 and timing['failed_items'] == 0
    assert timing['selected_ids'] == [c['id'] for c in cases if c['role'] == 'primary']
    for row in timed:
        assert row['boundary_offsets'] == references[row['id']]['boundary_offsets']
    base.mkdir(parents=True, exist_ok=False)
    frozen = base / 'frozen-inputs'
    for name in files:
        path = frozen / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    save(base / 'cohort.json', {'kind': 'current-prompt-model-comparison', 'cases': cases,
                              'primary': 512, 'stress': 32, 'source': str(fixture), 'source_sha256': sha(fixture)})
    save(base / 'qwen38-27b-reference.json', {'kind': 'reused_frozen_27b_reference',
        'checkpoint': reference['checkpoint'], 'configuration': reference['configuration'],
        'templates': reference['templates'], 'cases': references,
        'source': str(reference_path), 'source_sha256': sha(reference_path),
        'primary_benchmark_summary': timing, 'primary_benchmark_rows': timed,
        'timing_source': str(timing_base), 'timing_source_sha256': sha(timing_base / 'summary.json')})
    research = read(ROOT / 'llm-model-research.json')
    plan = {'kind': 'current-prompt-model-comparison', 'status': 'prepared',
        'models': {key: {'record_path': str(ROOT / record), 'repository': repo, 'revision': research[repo]['revision']} for key, (record, repo) in MODELS.items()},
        'settings': {'max_context': 131072, 'max_id_tokens': 16384, 'candidate_policy': 'punctuation-lines',
                     'enable_thinking': False, 'temperature': 0, 'seed': 0, 'prefill_step': 256, 'memory_limit_gib': 72},
        'shots': 1, 'warmup_reviews': 3,
        'diagnostic_thresholds': {'near_all_candidate_minimum': 10, 'near_all_candidate_fraction': .9,
            'short_section_characters': 40, 'short_section_minimum_count': 3, 'short_section_fraction': .5,
            'relative_oversegmentation_ratio': 3, 'relative_oversegmentation_minimum_sections': 6,
            'whole_vs_reference_minimum_sections': 4},
        'diagnostic_note': 'Heuristic inspection flags, not semantic accuracy. Primary and deliberate stress sets reported separately.',
        'files': {name: sha(base / name) for name in ['cohort.json', 'qwen38-27b-reference.json']},
        'frozen_files': {name: sha(frozen / name) for name in files}}
    save(base / 'plan.json', plan)
    print('Prepared', base, '512 primary + 32 stress sources; current one-shot prompt; 27B reference reused.', flush=True)


def check(base):
    plan = read(base / 'plan.json')
    for name, expected in plan['files'].items():
        if sha(base / name) != expected:
            raise ValueError('Frozen source changed: ' + name)
    for name, expected in plan['frozen_files'].items():
        if sha(base / 'frozen-inputs' / name) != expected:
            raise ValueError('Frozen implementation changed: ' + name)
    return plan


def run(base, model_key):
    plan = check(base)
    frozen = base / 'frozen-inputs'
    sys.path.insert(0, str(frozen))
    from llm_segment_reviews import Engine, segment
    from llm_demonstrations import load_demonstrations, messages
    from llm_constraints import candidates, marked_source
    from report_llm_reviews import validate_result
    cases = read(base / 'cohort.json')['cases']
    specification = plan['models'][model_key]
    checkpoint = read(specification['record_path'])
    assert checkpoint['repository'] == specification['repository'] and checkpoint['revision'] == specification['revision']
    for name, identity in checkpoint['files'].items():
        if sha(Path(checkpoint['directory']) / name) != identity['sha256']:
            raise ValueError('Checkpoint asset changed: ' + name)
    templates = {name: (frozen / f'templates/llm-section-{name}.txt').read_text() for name in ['system', 'copy', 'ids']}
    demonstrations = load_demonstrations(frozen / 'examples/llm-sections-v1.json', 1, 'punctuation-lines', templates, {'cases': cases})
    directory = base / model_key
    directory.mkdir(exist_ok=True)
    identity = {'checkpoint': checkpoint, 'settings': plan['settings'], 'panel_sha256': sha(base / 'cohort.json'),
        'frozen_files': plan['frozen_files'], 'shots': 1, 'python': platform.python_version(),
        'software': {n: importlib.metadata.version(n) for n in ['mlx', 'mlx-lm', 'transformers', 'tokenizers']}}
    state_path = directory / 'run.json'
    if state_path.exists():
        state = read(state_path)
        if state['identity'] != identity:
            raise ValueError('Resume identity changed')
    else:
        state = {'status': 'prepared', 'identity': identity, 'cases': {}, 'model_key': model_key}
    start = time.perf_counter()
    engine = Engine(checkpoint, 72)
    engine.json_tokens()
    state['load_and_lexical_seconds'] = time.perf_counter() - start
    state['device'] = engine.mx.device_info()
    state['tokenizer_policy'] = engine.tokenizer_policy
    settings = SimpleNamespace(**plan['settings'])
    state['warmups'] = []
    for case in cases[:plan['warmup_reviews']]:
        result = segment(engine, case['text'], 'ids', settings, templates, demonstrations)
        validate_result(result, case, 'ids', engine.decode)
        state['warmups'].append({'id': case['id'], 'seconds': result['seconds']})
    state['status'] = 'running'
    save(state_path, state)
    primary_start = time.perf_counter()
    primary_fresh = 0
    try:
        for index, case in enumerate(cases):
            if case['role'] == 'stress' and 'primary_loop_wall_seconds' not in state:
                state['primary_loop_wall_seconds'] = time.perf_counter() - primary_start
                state['primary_fresh_this_process'] = primary_fresh
            target = directory / 'cases' / f'{case["id"]}.json'
            if case['id'] in state['cases']:
                assert sha(target) == state['cases'][case['id']]['sha256']
                continue
            row = {key: case[key] for key in ['id', 'appid', 'review_id', 'text_sha256', 'role']}
            user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
            semantic_messages = messages(templates['system'], user, demonstrations, 'ids')
            row['semantic_messages_sha256'] = fingerprint(semantic_messages)
            try:
                result = segment(engine, case['text'], 'ids', settings, templates, demonstrations)
                validate_result(result, case, 'ids', engine.decode)
                row['result'] = result
            except Exception as exc:
                row['result'] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            save(target, row)
            state['cases'][case['id']] = {'sha256': sha(target), 'status': row['result']['status'],
                                         'seconds': row['result'].get('seconds')}
            if case['role'] == 'primary':
                primary_fresh += 1
            save(state_path, state)
            print(model_key, f'{index + 1}/{len(cases)}', case['role'], case['id'], row['result']['status'],
                  len(row['result'].get('chunks', [])), 'sections', round(row['result'].get('seconds', 0), 3), 'seconds', flush=True)
        state['status'] = 'complete' if all(r['status'] == 'complete' for r in state['cases'].values()) else 'complete_with_failures'
    except BaseException as exc:
        state['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        state['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        save(state_path, state)
    print(model_key, state['status'], 'primary wall seconds', state.get('primary_loop_wall_seconds'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', 'execute'])
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--model', choices=list(MODELS))
    args = parser.parse_args()
    base = args.base.resolve()
    if args.command == 'prepare':
        prepare(base)
    elif args.command == 'run':
        if not args.model:
            parser.error('run requires --model')
        run(base, args.model)
    else:
        for key in MODELS:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), 'run', '--base', str(base), '--model', key], check=True)


if __name__ == '__main__':
    main()
