#!/usr/bin/env python3
"""Summarize natural-output throughput and fixed-work readback controls."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import sys
from common import connect, digest, file_sha, meta, save


def analyze(directory, run):
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Incomplete ablation')
    panel = json.loads((directory/'panel.json').read_text())
    cases = {c['id']: c for c in panel['cases']}
    sys.path.insert(0, str(run/'assets/vendor'))
    from llm_constraints import candidates, ids_to_offsets, reconstruct
    by_mode = {}
    source_hashes = {}
    all_rows = {}
    with connect(run, readonly=True) as db:
        config = meta(db, 'segmentation_config')
        before = {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                  for t in ['attempts', 'segments']}
        if before != manifest['source_counts_before'] or before != manifest['source_counts_after']:
            raise ValueError('Production counts changed')
        if meta(db, 'segmentation_status') != 'interrupted':
            raise ValueError('Production unexpectedly resumed')
        for c in cases.values():
            row = db.execute('SELECT sha FROM primary_reviews WHERE id=?', (c['id'],)).fetchone()
            if row is None or row['sha'] != c['sha'] or digest(c['text']) != c['sha']:
                raise ValueError('Stale source')
    from moe_target_math import prediction
    fit = json.loads((run/'assets/config/calibration.json').read_text())['fit']
    for trial in manifest['trials']:
        mode, repeat = trial['mode'], trial['repeat']
        value = json.loads((directory/f'{mode}-{repeat}.json').read_text())
        rows = value['rows']
        if len(rows) != len(cases) or {r['id'] for r in rows} != set(cases):
            raise ValueError('Unmatched review membership')
        if sum(r['generated_tokens'] for r in rows) != trial['generated_tokens']:
            raise ValueError('Generated-token accounting differs from saved rows')
        physical = sum(len(r['token_ids']) if 'token_ids' in r else r['generated_tokens'] for r in rows)
        if physical != trial['model_token_positions']:
            raise ValueError('Physical-token accounting differs from saved rows')
        if mode.startswith('fixed') and any(len(r['token_ids']) != manifest['configuration']['fixed_tokens'] for r in rows):
            raise ValueError('Fixed output length differs from requested budget')
        valid = flagged = cuts = 0
        statuses = Counter()
        for row in rows:
            key = row['id']
            signature = row['prompt_ids_sha256']
            if key in source_hashes and source_hashes[key] != signature:
                raise ValueError('Prompt token IDs differ across variants')
            source_hashes[key] = signature
            statuses[row['status']] += 1
            positions = candidates(cases[key]['text'], 'punctuation-lines')
            try:
                offsets = ids_to_offsets(row['raw_response'], positions)
                assert ''.join(c['text'] for c in reconstruct(cases[key]['text'], offsets)) == cases[key]['text']
                valid += 1
                cuts += len(offsets)
                target = prediction(fit, 0, len(positions), 'global')['expected_cuts']
                flagged += abs(len(offsets)-target) > max(config['absolute_tolerance'], config['relative_tolerance']*target)
            except (ValueError, TypeError, KeyError, AssertionError):
                flagged += 1
        totals = by_mode.setdefault(mode, {'reviews': 0, 'seconds': 0., 'process_cpu_seconds': 0.,
            'generated_tokens': 0, 'model_token_positions': 0, 'decode_steps': 0, 'host_checks': 0,
            'valid_json_reviews': 0, 'flagged_or_invalid': 0, 'cuts': 0, 'statuses': Counter(), 'pass_rates': []})
        for name in ['reviews', 'seconds', 'process_cpu_seconds', 'generated_tokens',
                     'model_token_positions', 'decode_steps', 'host_checks']:
            totals[name] += trial[name]
        totals['valid_json_reviews'] += valid
        totals['flagged_or_invalid'] += flagged
        totals['cuts'] += cuts
        totals['statuses'].update(statuses)
        totals['pass_rates'].append(trial['reviews_per_second'])
        all_rows[(mode, repeat)] = {r['id']: r for r in rows}
    for mode, totals in by_mode.items():
        totals['reviews_per_second'] = totals['reviews']/totals['seconds']
        totals['model_token_positions_per_second'] = totals['model_token_positions']/totals['seconds']
        totals['mean_generated_tokens_per_review'] = totals['generated_tokens']/totals['reviews']
        totals['average_cpu_cores'] = totals['process_cpu_seconds']/totals['seconds']
    comparisons = []
    for repeat in range(1, manifest['configuration']['repeats']+1):
        for a, b in [('constrained', 'free-sync'), ('constrained', 'free-8'),
                     ('free-sync', 'free-8'), ('fixed-sync', 'fixed-8')]:
            if (a, repeat) not in all_rows or (b, repeat) not in all_rows:
                continue
            left, right = all_rows[(a, repeat)], all_rows[(b, repeat)]
            differences = [key for key in cases if
                (left[key]['token_ids'] != right[key]['token_ids'] if a.startswith('fixed')
                 else left[key]['raw_response'] != right[key]['raw_response'])]
            comparisons.append({'repeat': repeat, 'modes': [a, b], 'reviews': len(cases),
                                'exact_reviews': len(cases)-len(differences), 'different_ids': differences})
    baseline = by_mode.get('constrained')
    if baseline:
        for totals in by_mode.values():
            totals['throughput_vs_constrained'] = totals['reviews_per_second']/baseline['reviews_per_second']
    result = {'configuration': manifest['configuration'], 'modes': by_mode, 'comparisons': comparisons,
        'production_counts_unchanged': before, 'production_status': 'interrupted',
        'matched_prompt_token_ids': True, 'unique_review_sources': len(cases),
        'interpretation': 'Greedy first attempts only; no retries. Fixed variants generate all requested tokens even beyond EOS. Natural free-8 checks EOS once per chunk and counts excess model work. Flagged/invalid diagnostics are not production decisions or human quality scores.',
        'implementation_sha256': file_sha(__file__)}
    if 'fixed-sync' in by_mode and 'fixed-8' in by_mode:
        left, right = by_mode['fixed-sync'], by_mode['fixed-8']
        expected = left['reviews']*manifest['configuration']['fixed_tokens']
        if left['model_token_positions'] != expected or right['model_token_positions'] != expected:
            raise ValueError('Fixed-work model token counts differ')
        result['fixed_work_control'] = {
            'token_positions_each': expected,
            'throughput_multiplier': right['reviews_per_second']/left['reviews_per_second'],
            'runtime_reduction_fraction': 1-right['seconds']/left['seconds'],
            'host_check_reduction_fraction': 1-right['host_checks']/left['host_checks'],
            'fixed_token_sequences_exact': all(c['exact_reviews']==c['reviews'] for c in comparisons
                if c['modes']==['fixed-sync','fixed-8'])}
    save(directory/'summary.json', result)
    lines = ['<!doctype html><meta charset="utf-8"><title>Decoding ablation</title>',
        '<style>body{font:16px system-ui;max-width:1150px;margin:32px auto;padding:16px;color:#172331}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ccd4dc;text-align:right}th:first-child,td:first-child{text-align:left}code{overflow-wrap:anywhere}</style>',
        '<h1>Constrained decoding and host-readback ablation</h1>',
        '<p>Same sources, prompt tokens, shared model, worker assignment, batch size and prefill settings. Thinking disabled, temperature zero; no retries. Warmup excluded. Order reverses on pass two.</p>',
        '<table><tr><th>Variant</th><th>Reviews/s</th><th>Pass rates</th><th>Mean output tokens</th><th>Model token positions/s</th><th>Host checks</th><th>CPU cores</th><th>Valid JSON</th><th>Token limits</th></tr>']
    for mode, t in by_mode.items():
        lines.append(f'<tr><td>{html.escape(mode)}</td><td>{t["reviews_per_second"]:.2f}</td><td>'+', '.join(f'{r:.2f}' for r in t['pass_rates'])+f'</td><td>{t["mean_generated_tokens_per_review"]:.2f}</td><td>{t["model_token_positions_per_second"]:.1f}</td><td>{t["host_checks"]:,}</td><td>{t["average_cpu_cores"]:.2f}</td><td>{t["valid_json_reviews"]}/{t["reviews"]}</td><td>{t["statuses"].get("token_limit",0)}</td></tr>')
    lines.extend(['</table>', '<p>'+html.escape(result['interpretation'])+'</p>',
        '<p>Host checks count decode-loop iterations requiring host decisions, not every runtime synchronization. Rates include preparation, prefill, decode and result construction; model token positions include wasted tokens after EOS in chunked variants. Fixed-token rates are synthetic controls, not completed segmentation throughput.</p>',
        '<h2>Matched-output checks</h2><pre>'+html.escape(json.dumps(comparisons, indent=2))+'</pre>',
        '<p>Production remains paused; no attempts or selections written. <a href="summary.json">Summary JSON</a> · <a href="manifest.json">Manifest</a> · <a href="panel.json">Sources</a></p>'])
    (directory/'index.html').write_text('\n'.join(lines))
    shutil_path = directory/'implementation'/Path(__file__).name
    shutil_path.write_text(Path(__file__).read_text())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    analyze(a.capture, a.run)
