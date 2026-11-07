#!/usr/bin/env python3
"""Untraced worker/batch search using the existing shared-weight benchmark adapter."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import sys
from benchmark_batches import compare
from benchmark_continuous import bounded_order
from benchmark_workers import MODES, trial
from common import connect, digest, dumps, file_sha, meta, save, writer


def parse_mode(value):
    try:
        workers, batch = map(int, value.split('x'))
    except (ValueError, AttributeError):
        raise ValueError('Expected workers x batch, for example 3x8') from None
    if not 1 <= workers <= 8 or batch not in [1, 2, 4, 8, 16]:
        raise ValueError('Use 1–8 workers and batch size 1/2/4/8/16')
    return workers, batch


def register_modes(names):
    if len(set(names)) != len(names):raise ValueError('Duplicate configurations')
    for name in names:
        workers, batch = parse_mode(name)
        # All controls use a background submitting thread, matching multi-worker ownership.
        MODES[name] = (workers, batch, True)


def prepare(args):
    if args.output.exists():raise ValueError('Use a new output directory')
    excluded = set()
    for path in args.exclude_panel:
        excluded.update(c['id'] for c in json.loads(path.read_text())['cases'])
    rng = random.Random(args.seed)
    with writer(args.run), connect(args.run, readonly=True) as db:
        pool = [dict(r) for r in db.execute('SELECT r.id,length(r.text) AS chars,s.outcome,s.selected FROM primary_reviews r JOIN segments s ON s.review_id=r.id WHERE s.outcome!="failed" ORDER BY r.id') if r['id'] not in excluded]
        if len(pool) < args.uniform:raise ValueError('Not enough eligible completed sources')
        primary = rng.sample(pool, args.uniform)
        ids = {r['id']: 'uniform' for r in primary}
        for group in ['long', 'retry']:
            eligible = [r for r in pool if r['id'] not in ids and
                        (2000 <= r['chars'] <= 8000 if group == 'long' else r['outcome'] == 'unresolved' or r['selected'] != 'moe:greedy')]
            if len(eligible) < args.diagnostics:raise ValueError('Insufficient diagnostic sources')
            for row in rng.sample(eligible, args.diagnostics):ids[row['id']] = group
        cases = []
        for key, group in ids.items():
            row = dict(db.execute('SELECT * FROM primary_reviews WHERE id=?', (key,)).fetchone())
            row['groups'] = [group];cases.append(row)
        args.output.mkdir(parents=True)
        record = {'kind': 'held_out_worker_search_panel', 'source_run': str(args.run.resolve()),
                  'seed': args.seed, 'excluded_panel_sha256': {str(p): file_sha(p) for p in args.exclude_panel},
                  'excluded_source_ids': len(excluded), 'cases': cases,
                  'selection': 'Uniform completed primary review IDs after exclusions; disjoint long/retry diagnostics'}
        save(args.output/'panel.json', record)
        print(dumps({'cases': len(cases), 'uniform': args.uniform, 'diagnostics_per_group': args.diagnostics}))


def summarize(manifest):
    result = {}
    for mode in dict.fromkeys(t['mode'] for t in manifest['trials']):
        trials = [t for t in manifest['trials'] if t['mode'] == mode]
        groups = {}
        for group in manifest['groups']:
            relevant = [t['groups'][group] for t in trials]
            count = sum(g['reviews'] for g in relevant);seconds = sum(g['seconds'] for g in relevant)
            groups[group] = {'reviews': count, 'seconds': seconds, 'reviews_per_second': count/seconds,
                             'pass_rates': [g['reviews_per_second'] for g in relevant],
                             'peak_active_mlx_bytes': max(g['memory']['peak_active_mlx_bytes'] for g in relevant),
                             'model_jobs': sum(g['model_jobs'] for g in relevant),
                             'generated_tokens': sum(g['generated_tokens'] for g in relevant),
                             'unresolved': sum(g['unresolved'] for g in relevant),
                             'same_final_decisions': sum(t['comparisons'][group]['selected_decisions_exact_reviews'] for t in trials),
                             'self_differences': sum(len(t['self_comparisons'][group]['differences']) for t in trials)}
        result[mode] = {'workers': parse_mode(mode)[0], 'batch_size': parse_mode(mode)[1], 'groups': groups,
                        'after_worker_cleanup_bytes': [t['active_mlx_bytes'] for t in trials]}
    return result


def benchmark(args):
    from inference import Generator, load_backend
    run, output = args.run.resolve(), args.output.resolve()
    if output.exists():raise ValueError('Use a new output directory')
    modes = args.modes
    if not modes:
        modes = [f'{w}x{b}' for w in [1, 2, 3, 4] for b in [1, 2, 4, 8, 16]]
        modes.remove('1x8');modes.remove('2x8');random.Random(17).shuffle(modes)
        modes = ['1x8', '2x8', *modes]
    register_modes(modes)
    cases = json.loads(args.panel.read_text())['cases']
    with writer(run), connect(run, readonly=True) as db:
        for case in cases:
            row = db.execute('SELECT sha FROM primary_reviews WHERE id=?', (case['id'],)).fetchone()
            if row is None or row['sha'] != case['sha'] or digest(case['text']) != case['sha']:
                raise ValueError('Stale source '+case['id'])
        counts = lambda: {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts', 'segments']}
        config = meta(db, 'segmentation_config');before = counts()
        output.mkdir(parents=True);(output/'implementation').mkdir()
        files = ['benchmark_worker_grid.py', 'benchmark_workers.py', 'benchmark_batches.py', 'benchmark_continuous.py',
                 'batch_inference.py', 'fast_inference.py', 'inference.py']
        for name in files:shutil.copyfile(Path(__file__).with_name(name), output/'implementation'/name)
        record = {'status': 'loading', 'panel_sha256': file_sha(args.panel), 'config': config,
                  'modes': modes, 'repeats': args.repeats, 'trials': [], 'groups': {},
                  'source_counts_before': before, 'pipeline_rows_written': 0,
                  'software': {n: importlib.metadata.version(n) for n in ['mlx', 'mlx-lm', 'transformers']},
                  'implementation_sha256': {n: file_sha(output/'implementation'/n) for n in files}}
        save(output/'manifest.json', record)
        try:
            engine = load_backend(run, json.loads((run/'assets/config/moe-checkpoint.json').read_text()), config['memory_gib'])
            engine.mx.eval(engine.model.parameters());engine.mx.synchronize()
            from mlx.utils import tree_flatten
            record['model_parameter_bytes'] = sum(v.nbytes for _, v in tree_flatten(engine.model.parameters()))
            generator = Generator(run, engine)
            from llm_constraints import candidates, marked_source
            lengths = {}
            for case in cases:
                user = generator.templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
                lengths[case['id']] = len(engine.prompt(generator.templates['system'], user, generator.demo, 'ids')[1])
            groups = {g: bounded_order([c for c in cases if g in c['groups']], lengths, 128) for g in args.groups}
            if any(not v for v in groups.values()):raise ValueError('Empty source group')
            record['groups'] = {g: [c['id'] for c in group] for g, group in groups.items()}
            record['status'] = 'running';save(output/'manifest.json', record)
            warm = [c for c in cases if 250 < len(c['text']) < 2000 and candidates(c['text'], 'punctuation-lines')][:16]
            if not warm:raise ValueError('No warmup sources')
            fit = json.loads((run/'assets/config/calibration.json').read_text())['fit']
            reference = {};self_reference = {}
            for repeat in range(args.repeats):
                for mode in (modes if repeat % 2 == 0 else list(reversed(modes))):
                    print(dumps({'starting': mode, 'repeat': repeat}), flush=True)
                    values, retained = trial(engine, run, groups, warm, config, fit, mode)
                    t = {'mode': mode, 'repeat': repeat, 'groups': {}, 'comparisons': {},
                         'self_comparisons': {}, 'active_mlx_bytes': retained}
                    for group, result in values.items():
                        save(output/f'{mode}-{repeat+1}-{group}.json', result)
                        if group not in reference:reference[group] = result['rows']
                        key = (mode, group)
                        if key not in self_reference:self_reference[key] = result['rows']
                        t['comparisons'][group] = compare(reference[group], result['rows'])
                        t['self_comparisons'][group] = compare(self_reference[key], result['rows'])
                        t['groups'][group] = {k: v for k, v in result.items() if k != 'rows'}
                        t['groups'][group]['generated_tokens'] = sum(a.get('generated_tokens', 0) for row in result['rows'] for a in row['attempts'].values())
                        t['groups'][group]['unresolved'] = sum(row['decision']['still_flagged'] for row in result['rows'])
                    record['trials'].append(t)
                    save(output/'manifest.json', record);save(output/'summary.json', summarize(record))
                    print(dumps({'finished': mode, 'repeat': repeat,
                                 'rates': {g: round(v['reviews_per_second'], 3) for g, v in values.items()},
                                 'peak_gib': max(v['memory']['peak_active_mlx_bytes'] for v in values.values())/2**30}), flush=True)
            if counts() != before:raise ValueError('Production results changed')
            record.update(status='complete', source_counts_after=counts())
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:save(output/'manifest.json', record)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare');prep.add_argument('--run', type=Path, required=True);prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--exclude-panel', type=Path, action='append', default=[])
    prep.add_argument('--uniform', type=int, default=512);prep.add_argument('--diagnostics', type=int, default=12);prep.add_argument('--seed', type=int, default=2)
    bench = sub.add_parser('run');bench.add_argument('--run', type=Path, required=True);bench.add_argument('--output', type=Path, required=True)
    bench.add_argument('--panel', type=Path, required=True);bench.add_argument('--modes', nargs='+')
    bench.add_argument('--groups', nargs='+', choices=['uniform', 'long', 'retry'], default=['uniform'])
    bench.add_argument('--repeats', type=int, default=1)
    a = p.parse_args()
    if a.command == 'prepare':
        if min(a.uniform, a.diagnostics) < 1:p.error('Positive panel counts required')
        prepare(a)
    else:
        if a.repeats < 1:p.error('Positive repeats required')
        benchmark(a)
