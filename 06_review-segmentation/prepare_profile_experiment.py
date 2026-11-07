#!/usr/bin/env python3
"""Freeze the 50/game primary bank, diagnostic bank, bounded thinking and resampling plan."""
import argparse
import json
from pathlib import Path
import sys

from freeze_real_reviews import SOURCE
from embed_split_reviews import digest, save
from profile_sampling import QUERY_INSTRUCTION, SUBJECT_QUERIES, sampling_paths, select

ROOT = Path(__file__).resolve().parent


def prepare(output, seed=44, repeats=12):
    if output.exists(): raise FileExistsError(output)
    previous_paths = [ROOT / 'cohorts/real-reviews-30.json', ROOT / 'outputs/id-validation-v1/cohort.json']
    previous = [json.loads(p.read_bytes()) for p in previous_paths]
    if any(p['source_snapshot_sha256'] != digest(SOURCE) for p in previous): raise ValueError('Snapshot identity changed')
    snapshot = json.loads(SOURCE.read_bytes()); selection = select(snapshot, previous, seed, 50)
    output.mkdir(parents=True)
    selected = selection['primary'] + selection['diagnostics']
    cases = {c['id']: c for c in selected}
    common = {'kind': 'frozen_real_segmentation_panel', 'seed': seed, 'source_snapshot': str(SOURCE), 'source_snapshot_sha256': digest(SOURCE),
              'scope': 'Uniform within available frozen review population after explicit diagnostic-ID and empty-text exclusions; duplicate review texts retain distinct source IDs.'}
    save(output / 'primary.json', {**common, 'cases': selection['primary']})
    save(output / 'diagnostics.json', {**common, 'cases': selection['diagnostics']})
    save(output / 'all-cheap.json', {**common, 'cases': sorted(selected, key=lambda c: (c['appid'], c['review_id']))})
    save(output / 'thinking-subset.json', {**common, 'cases': [cases[item['case_id']] for item in selection['thinking_subset']]})
    save(output / 'sampling-paths.json', sampling_paths(selection['games'], seed, repeats))
    queries = [{'id': subject + '-' + str(i), 'subject': subject, 'text': text} for subject, texts in SUBJECT_QUERIES.items() for i, text in enumerate(texts)]
    save(output / 'queries.json', {'instruction': QUERY_INSTRUCTION, 'queries': queries, 'scope': 'Fixed before inference; subject probes, not relevance labels'})
    frozen = output / 'frozen-inputs'; (frozen / 'templates').mkdir(parents=True); (frozen / 'examples').mkdir()
    files = ('run_profile_segments.py', 'llm_segment_reviews.py', 'llm_thinking.py', 'llm_constraints.py', 'llm_demonstrations.py',
             'llm-checkpoint-qwen38-27b.json', 'templates/llm-section-system.txt', 'templates/llm-section-copy.txt', 'templates/llm-section-ids.txt', 'examples/llm-sections-v1.json')
    for name in files: (frozen / name).write_bytes((ROOT / name).read_bytes())
    commands = {}
    for mode in ('cheap', 'thinking'):
        panel = 'all-cheap.json' if mode == 'cheap' else 'thinking-subset.json'
        command = [sys.executable, '-u', str(frozen / 'run_profile_segments.py'), '--panel', str(output / panel), '--output', str(output / mode),
                   '--checkpoint-record', str(frozen / 'llm-checkpoint-qwen38-27b.json')]
        if mode == 'thinking': command += ['--thinking']
        commands[mode] = command
    # Preflight every source and both native prompt modes without loading weights.
    from transformers import AutoTokenizer
    from llm_constraints import candidates, marked_source
    from llm_demonstrations import load_demonstrations, messages
    checkpoint = json.loads((frozen / 'llm-checkpoint-qwen38-27b.json').read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint['directory'], local_files_only=True); tokenizer.backend_tokenizer.normalizer = None
    templates = {n: (frozen / ('templates/llm-section-' + n + '.txt')).read_text() for n in ('system', 'copy', 'ids')}
    demo = load_demonstrations(frozen / 'examples/llm-sections-v1.json', 1, 'punctuation-lines', templates, {'cases': selected})
    thinking_ids = {item['case_id'] for item in selection['thinking_subset']}; maximum = 0
    for c in selected:
        encoded = tokenizer.encode(c['text'], add_special_tokens=False)
        if tokenizer.decode(encoded, skip_special_tokens=False, clean_up_tokenization_spaces=False) != c['text']: raise ValueError('Source tokenization not lossless')
        user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(c['text'], candidates(c['text'], 'punctuation-lines')))
        for think in ([False, True] if c['id'] in thinking_ids else [False]):
            prompt = tokenizer.apply_chat_template(messages(templates['system'], user, demo, 'ids'), tokenize=False, add_generation_prompt=True, enable_thinking=think)
            reserved = len(tokenizer.encode(prompt, add_special_tokens=False)) + 16384 + (65537 if think else 0)
            maximum = max(maximum, reserved)
            if reserved > 131072: raise ValueError('Full native context reservation does not fit')
    plan = {'kind': 'expanded_review_profile_experiment', 'status': 'prepared', 'seed': seed, 'repeats': repeats,
            'selection': selection, 'source_sha256': digest(SOURCE), 'source_path': str(SOURCE),
            'previous_panels': {str(p): digest(p) for p in previous_paths}, 'commands': commands,
            'files': {name: digest(output / name) for name in ('primary.json', 'diagnostics.json', 'all-cheap.json', 'thinking-subset.json', 'sampling-paths.json', 'queries.json')},
            'frozen_files': {name: digest(frozen / name) for name in files},
            'selection_implementation': {name: digest(ROOT / name) for name in ('profile_sampling.py', 'prepare_profile_experiment.py', 'freeze_real_reviews.py', 'run_id_validation.py')},
            'preflight_max_reserved_tokens': maximum,
            'analysis': {'primary_constructions': ['unsplit_equal_review', 'token_sections_equal_review', 'balanced_alignment', 'unsplit_alignment_control'],
                         'nested_sizes': [10, 25, 50], 'subsamples': '12 matched nested without-replacement paths at 10 and 25; full 50 is one fixed reference',
                         'bootstrap': '12 matched whole-review bootstrap paths at sizes 10/25/50; conditional on the fixed 50-review bank',
                         'diagnostics': 'Flat pooling and MaxSim on the full bank only; diagnostics never enter primary game profiles',
                         'thinking': 'At most 18 fixed reviews: 12 ordinary primary sources plus six fresh difficult sources. Never presented as all-600 thinking profiles.',
                         'embedding': 'Cached Qwen3-Embedding-4B; fixed historical review-only heading; max context 8192 for all sources including long diagnostic controls'}}
    save(output / 'plan.json', plan)
    return plan


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True); p.add_argument('--seed', type=int, default=44)
    args = p.parse_args(); plan = prepare(args.output.resolve(), args.seed)
    print(json.dumps({'primary_reviews': len(plan['selection']['primary']), 'diagnostic_reviews': len(plan['selection']['diagnostics']),
                      'thinking_reviews': len(plan['selection']['thinking_subset']), 'insufficient_games': [g for g in plan['selection']['games'] if g['insufficient_for_target']],
                      'unavailable_difficult_strata': plan['selection']['unavailable_difficult_strata']}, indent=2))
