#!/usr/bin/env python3
"""Freeze unseen reviews and matched prompts, then run the two local ID-only conditions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import signal
import subprocess
import sys

from freeze_real_reviews import SOURCE, features

ROOT = Path(__file__).resolve().parent
STRESS = ('non_prose', 'bbcode_list', 'line_list', 'linked_assessment', 'multiple_paragraphs', 'very_long')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def stress_matches(role, review):
    text = review['text'] or ''
    flags = features(text)
    return {'non_prose': len(text) >= 20 and sum(c.isalpha() for c in text) / max(1, len(text)) < .2,
            'bbcode_list': '[list]' in text.lower(),
            'line_list': len(re.findall(r'(?m)^\s*(?:[-+*•✔❌]|\d+[.)])', text)) >= 3,
            'linked_assessment': review['text_token_count'] >= 100 and bool(flags['literal_contrast_terms']),
            'multiple_paragraphs': review['text_token_count'] >= 300 and flags['multiple_paragraphs'],
            'very_long': review['text_token_count'] >= 1000}[role]


def select_cases(snapshot, excluded, seed, extra_excluded_texts=()):
    excluded_ids = {c['review_id'] for c in excluded}
    # Only selection uses stripped text; inference always receives the full untouched source.
    used_text = {c['text'].strip() for c in excluded} | {s.strip() for s in extra_excluded_texts}
    used_ids = set(excluded_ids)
    cases, draws, stress_games = [], [], set()
    games = snapshot['games']
    pool = sorted([(int(app), r) for app, game in games.items() for r in game['reviews']], key=lambda x: (x[0], x[1]['review_id']))

    def draw(role, predicate, prefer_new_game=False):
        eligible = [(app, r) for app, r in pool if r['review_id'] not in used_ids and (r['text'] or '').strip() not in used_text and predicate(app, r)]
        if prefer_new_game:
            new_games = [(app, r) for app, r in eligible if app not in stress_games]
            if new_games:
                eligible = new_games
        if not eligible:
            raise ValueError('No unseen source remains for stratum: ' + role)
        derived = int.from_bytes(hashlib.sha256(f'{seed}:{role}'.encode()).digest(), 'big')
        app, review = random.Random(derived).choice(eligible)
        text = review['text'] or ''
        used_ids.add(review['review_id']); used_text.add(text.strip())
        if prefer_new_game:
            stress_games.add(app)
        cases.append({'id': f'{app}-{review["review_id"]}', 'appid': app, 'review_id': review['review_id'],
                      'title': games[str(app)]['variables']['app_name'], 'text': text, 'was_null': review.get('was_null', review['text'] is None),
                      'text_sha256': hashlib.sha256(text.encode()).hexdigest(), 'source_text_tokens': review['text_token_count'],
                      'selection_role': role, 'flags': features(text)})
        draws.append({'role': role, 'eligible_reviews': len(eligible), 'selected_id': cases[-1]['id'],
                      'eligible_ids_sha256': hashlib.sha256(json.dumps([[a, r['review_id']] for a, r in eligible], separators=(',', ':')).encode()).hexdigest()})

    # Reserve scarce feature strata first; no new outputs are inspected during selection.
    for role in STRESS:
        draw('stress_' + role, lambda app, r, role=role: stress_matches(role, r), True)
    for app in sorted(map(int, games)):
        draw(f'seeded_random_{app}', lambda a, r, app=app: a == app)
        draw(f'seeded_long_{app}', lambda a, r, app=app: a == app and r['text_token_count'] >= 300)
    cases.sort(key=lambda c: (c['appid'], c['review_id']))
    return cases, draws


def prepare(output, exclusion_panel, seed):
    if output.exists():
        raise FileExistsError(output)
    snapshot = json.loads(SOURCE.read_bytes())
    old = json.loads(exclusion_panel.read_bytes())
    if digest(SOURCE) != old['source_snapshot_sha256']:
        raise ValueError('Original source snapshot changed')
    examples = json.loads((ROOT / 'examples/llm-sections-v1.json').read_bytes())
    cases, draws = select_cases(snapshot, old['cases'], seed, [''.join(e['sections']) for e in examples['examples']])
    if len(cases) != 30 or len(snapshot['games']) != 12:
        raise ValueError('This experiment requires 30 reviews across the existing 12 games')
    panel = {'format_version': 1, 'kind': 'frozen_real_segmentation_panel', 'seed': seed,
             'source_snapshot': str(SOURCE), 'source_snapshot_sha256': digest(SOURCE), 'recipe_id': snapshot['recipe']['recipe_id'],
             'exclusion_panel': str(exclusion_panel.resolve()), 'exclusion_panel_sha256': digest(exclusion_panel),
             'selection': 'Six seeded feature-stratum draws (prefer distinct games), then one uniform and one >=300-content-token draw per game; exclude prior IDs, duplicate stripped texts and all synthetic examples before every draw',
             'scope': 'Fresh reviews within the same games, selected before inference; no quality labels or semantic accuracy scores',
             'counts': {'games': 12, 'reviews': 30, 'seeded_random': 12, 'seeded_long': 12, 'stress': 6},
             'selection_draws': draws, 'cases': cases}
    output.mkdir(parents=True)
    save(output / 'cohort.json', panel)
    implementation = output / 'frozen-inputs'
    for directory in ('templates', 'examples'):
        (implementation / directory).mkdir(parents=True)
    names = ('run_id_validation.py', 'freeze_real_reviews.py', 'run_thinking_reviews.py', 'llm_thinking.py',
             'llm_segment_reviews.py', 'llm_constraints.py', 'llm_demonstrations.py', 'llm-checkpoint-qwen38-27b.json',
             'examples/llm-sections-v1.json', 'templates/llm-section-system.txt', 'templates/llm-section-copy.txt', 'templates/llm-section-ids.txt')
    for name in names:
        (implementation / name).write_bytes((ROOT / name).read_bytes())
    # CPU-only preflight: the actual tokenizer and native templates, without loading weights.
    from transformers import AutoTokenizer
    from llm_constraints import candidates, marked_source
    from llm_demonstrations import load_demonstrations, messages
    checkpoint = json.loads((implementation / 'llm-checkpoint-qwen38-27b.json').read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint['directory'], local_files_only=True)
    tokenizer.backend_tokenizer.normalizer = None
    templates = {name: (implementation / f'templates/llm-section-{name}.txt').read_text() for name in ('system', 'copy', 'ids')}
    demo = load_demonstrations(implementation / 'examples/llm-sections-v1.json', 1, 'punctuation-lines', templates, panel)
    preflight = []
    for case in cases:
        source_ids = tokenizer.encode(case['text'], add_special_tokens=False)
        if tokenizer.decode(source_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != case['text']:
            raise ValueError('New source does not round-trip exactly: ' + case['id'])
        user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
        for thinking in (False, True):
            prompt = tokenizer.apply_chat_template(messages(templates['system'], user, demo, 'ids'), tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
            count = len(tokenizer.encode(prompt, add_special_tokens=False))
            reserved = count + 16384 + (65536 + 1 if thinking else 0)
            if reserved > 131072:
                raise ValueError('Generous full context reservation exceeds capacity: ' + case['id'])
            preflight.append({'id': case['id'], 'thinking': thinking, 'prompt_tokens': count, 'reserved_context_tokens': reserved})
    commands = []
    for name, script in (('no-thinking', 'llm_segment_reviews.py'), ('thinking', 'run_thinking_reviews.py')):
        command = [sys.executable, str(implementation / script), '--panel', str(output / 'cohort.json'), '--output', str(output / name),
                   '--checkpoint-record', str(implementation / 'llm-checkpoint-qwen38-27b.json'), '--shots', '1', '--methods', 'ids',
                   '--max-context', '131072', '--max-id-tokens', '16384', '--memory-gib', '48']
        command += ['--max-reasoning-tokens', '65536', '--timeout-seconds', '3600', '--reasoning-effort', 'default', '--resume'] if name == 'thinking' else ['--candidate-policy', 'punctuation-lines']
        commands.append({'condition': name, 'status': 'prepared', 'command': command})
    plan = {'kind': 'fresh_review_id_validation', 'status': 'prepared', 'seed': seed, 'panel_sha256': digest(output / 'cohort.json'),
            'frozen_files_sha256': {name: digest(implementation / name) for name in names}, 'tokenizer_preflight': preflight,
            'conditions': commands, 'interpretation': 'Thinking IDs are the local quality candidate; no-thinking IDs are the cheap baseline. Greedy decoding, native default reasoning effort and generous budgets retained. No prompt changes or retries based on these results.'}
    save(output / 'plan.json', plan)
    return plan


def run(output):
    plan = json.loads((output / 'plan.json').read_bytes())
    if digest(output / 'cohort.json') != plan['panel_sha256']:
        raise ValueError('Frozen panel changed')
    for name, checksum in plan['frozen_files_sha256'].items():
        if digest(output / 'frozen-inputs' / name) != checksum:
            raise ValueError('Frozen generation input changed: ' + name)
    plan['status'] = 'running'; save(output / 'plan.json', plan)
    try:
        for condition in plan['conditions']:
            if condition['status'] in ('complete', 'complete_with_failures'):
                continue
            condition['status'] = 'running'; save(output / 'plan.json', plan)
            with (output / (condition['condition'] + '.log')).open('a') as log:
                process = subprocess.Popen(condition['command'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                try:
                    for line in process.stdout:
                        log.write(line); log.flush(); print(line, end='', flush=True)
                    if process.wait():
                        raise RuntimeError('Condition process failed: ' + condition['condition'])
                except BaseException:
                    if process.poll() is None:
                        process.send_signal(signal.SIGINT)
                        process.wait(timeout=60)
                    raise
            result = json.loads((output / condition['condition'] / 'results.json').read_bytes())
            condition['status'] = result['status']; save(output / 'plan.json', plan)
        plan['status'] = 'complete' if all(c['status'] == 'complete' for c in plan['conditions']) else 'complete_with_failures'
    except BaseException as exc:
        plan['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        plan['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        save(output / 'plan.json', plan)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclude-panel', type=Path, default=ROOT / 'cohorts/real-reviews-30.json')
    parser.add_argument('--seed', type=int, default=43)
    args = parser.parse_args()
    output = args.output.resolve()
    result = prepare(output, args.exclude_panel.resolve(strict=True), args.seed) if args.action == 'prepare' else run(output)
    print(json.dumps({'status': result['status'], 'output': str(output)}, indent=2))
