#!/usr/bin/env python3
"""Resumable ID-only segmentation over a frozen profile or thinking-subset panel."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from llm_constraints import candidates, marked_source, safe_token_offsets
from llm_demonstrations import DEFAULT_EXAMPLES, load_demonstrations, validate_tokenization
from llm_segment_reviews import Engine, digest, segment
from llm_thinking import ThinkingEngine

ROOT = Path(__file__).resolve().parent


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp'); tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def run(args):
    panel = json.loads(args.panel.read_bytes()); checkpoint = json.loads(args.checkpoint_record.read_bytes())
    args.checkpoint_name = checkpoint['repository']; args.candidate_policy = 'punctuation-lines'
    templates = {name: (ROOT / 'templates' / ('llm-section-' + name + '.txt')).read_text() for name in ('system', 'copy', 'ids')}
    demo = load_demonstrations(DEFAULT_EXAMPLES, 1, args.candidate_policy, templates, panel)
    names = ('run_profile_segments.py', 'llm_segment_reviews.py', 'llm_thinking.py', 'llm_constraints.py', 'llm_demonstrations.py')
    configuration = {'enable_thinking': args.thinking, 'max_context': 131072, 'max_id_tokens': 16384, 'memory_limit_gib': 48,
                     'seed': 0, 'prefill_step': 256, 'candidate_policy': args.candidate_policy, 'temperature': 0,
                     'reasoning_temperature': 0, 'final_temperature': 0, 'max_reasoning_tokens': 65536,
                     'timeout_seconds': 3600, 'reasoning_effort': 'default'}
    identity = {'panel_path': str(args.panel), 'panel_sha256': digest(args.panel), 'selected_case_ids': [c['id'] for c in panel['cases']],
                'checkpoint': checkpoint, 'configuration': configuration, 'methods': ['ids'], 'shots': 1, 'demonstrations': demo,
                'templates': {k: {'text': v, 'sha256': hashlib.sha256(v.encode()).hexdigest()} for k, v in templates.items()},
                'software': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers', 'tokenizers')},
                'python': platform.python_version(), 'implementation_sha256': {name: digest(ROOT / name) for name in names}}
    identity['implementation_sha256']['llm-examples.json'] = digest(DEFAULT_EXAMPLES)
    output = args.output
    if output.exists():
        record = json.loads((output / 'results.json').read_bytes())
        for key, value in identity.items():
            if record[key] != value: raise ValueError('Resume identity changed: ' + key)
    else:
        (output / 'implementation').mkdir(parents=True)
        for name in names: (output / 'implementation' / name).write_bytes((ROOT / name).read_bytes())
        (output / 'implementation/llm-examples.json').write_bytes(DEFAULT_EXAMPLES.read_bytes())
        record = {'kind': 'expanded_profile_segmentation', 'status': 'running', **identity, 'cases': []}
        save(output / 'results.json', record)
    for name, item in checkpoint['files'].items():
        if digest(Path(checkpoint['directory']) / name) != item['sha256']: raise ValueError('Checkpoint changed')
    current = {}
    def progress(trace):
        save(current['directory'] / 'trace.json', trace)
        save(output / 'progress.json', {'status': trace['status'], 'case_id': current['id'], 'phase': trace['phase'],
                                       'reasoning_tokens': len(trace['reasoning_token_ids']), 'elapsed_seconds': trace['elapsed_seconds']})
    engine = ThinkingEngine(checkpoint, 48, args, progress) if args.thinking else Engine(checkpoint, 48)
    record['device'] = engine.mx.device_info(); record['tokenizer_runtime_policy'] = engine.tokenizer_policy
    validate_tokenization(demo, engine.tokenizer, engine.decode, safe_token_offsets)
    rows = {c['id']: c for c in record['cases']}
    record['status'] = 'running'
    try:
        for index, case in enumerate(panel['cases']):
            if case['id'] in rows: continue
            if hashlib.sha256(case['text'].encode()).hexdigest() != case['text_sha256']: raise ValueError('Source changed')
            directory = output / 'cases' / case['id'] / 'ids'; directory.mkdir(parents=True, exist_ok=True)
            if (directory / 'trace.json').exists():
                count = 0
                while (directory / ('interrupted-' + str(count) + '.json')).exists(): count += 1
                (directory / 'trace.json').rename(directory / ('interrupted-' + str(count) + '.json'))
            current.update(directory=directory, id=case['id']); engine.last_trace = None
            print('Starting', index + 1, '/', len(panel['cases']), case['id'], 'thinking' if args.thinking else 'cheap', flush=True)
            try:
                result = segment(engine, case['text'], 'ids', args, templates, demo)
                if args.thinking:
                    result['thinking'] = {k: v for k, v in engine.last_trace.items() if k not in ('generated_steps', 'reasoning_text', 'reasoning_token_ids')}
                    result['thinking']['trace_file'] = str((directory / 'trace.json').relative_to(output))
            except Exception as exc:
                result = {'status': 'failed', 'error': '{}: {}'.format(type(exc).__name__, exc)}
                if engine.last_trace:
                    result['thinking'] = {k: v for k, v in engine.last_trace.items() if k not in ('generated_steps', 'reasoning_text', 'reasoning_token_ids')}
            row = {key: case[key] for key in ('id', 'appid', 'review_id', 'text_sha256')}; row['results'] = {'ids': result}
            record['cases'].append(row); rows[case['id']] = row
            save(directory / 'result.json', result); save(output / 'results.json', record)
            save(output / 'progress.json', {'status': 'running', 'completed': len(rows), 'total': len(panel['cases']), 'case_id': case['id']})
            print('Finished', case['id'], result['status'], len(result.get('chunks', [])), 'sections', flush=True)
        record['status'] = 'complete' if all(r['results']['ids']['status'] == 'complete' for r in record['cases']) else 'complete_with_failures'
    except BaseException as exc:
        record['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'; record['error'] = str(exc); raise
    finally:
        save(output / 'results.json', record)
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint-record', type=Path, required=True); p.add_argument('--thinking', action='store_true')
    args = p.parse_args(); args.panel = args.panel.resolve(); args.output = args.output.resolve()
    args.max_context = 131072; args.max_id_tokens = 16384; args.max_reasoning_tokens = 65536; args.timeout_seconds = 3600; args.reasoning_effort = 'default'
    print(run(args)['status'])
