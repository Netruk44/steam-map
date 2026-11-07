#!/usr/bin/env python3
"""Repeated traversals with the same worker caches; read-only production inputs."""
import argparse
import json
from pathlib import Path
import shutil
from benchmark_batches import compare
from benchmark_workers import MODES, trial
from common import connect, digest, file_sha, meta, save, writer


def check(args):
    from inference import Generator, load_backend
    from benchmark_continuous import bounded_order
    run, output = args.run.resolve(), args.output.resolve()
    cases = json.loads(args.panel.read_text())['cases']
    if output.exists():raise ValueError('Use a new output directory')
    with writer(run), connect(run, readonly=True) as db:
        for case in cases:
            stored = db.execute('SELECT sha FROM primary_reviews WHERE id=?', (case['id'],)).fetchone()
            if stored is None or stored['sha'] != case['sha'] or digest(case['text']) != case['sha']:
                raise ValueError('Stale source ' + case['id'])
        counts = lambda: {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts', 'segments']}
        before = counts();config = meta(db, 'segmentation_config')
        output.mkdir(parents=True);(output/'implementation').mkdir()
        files = ['check_worker_cache.py', 'benchmark_workers.py', 'batch_inference.py', 'benchmark_batches.py',
                 'benchmark_continuous.py', 'fast_inference.py', 'inference.py']
        for name in files:shutil.copyfile(Path(__file__).with_name(name), output/'implementation'/name)
        record = {'status': 'running', 'mode': args.mode, 'passes': args.passes,
                  'panel_sha256': file_sha(args.panel), 'source_counts_before': before, 'pipeline_rows_written': 0,
                  'implementation_sha256': {n: file_sha(output/'implementation'/n) for n in files}}
        save(output/'manifest.json', record)
        try:
            engine = load_backend(run, json.loads((run/'assets/config/moe-checkpoint.json').read_text()), config['memory_gib'])
            engine.mx.eval(engine.model.parameters());engine.mx.synchronize()
            generator = Generator(run, engine)
            from llm_constraints import candidates, marked_source
            lengths = {}
            for case in cases:
                user = generator.templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
                lengths[case['id']] = len(engine.prompt(generator.templates['system'], user, generator.demo, 'ids')[1])
            ordered = bounded_order(cases, lengths, 128)
            warm = [c for c in cases if candidates(c['text'], 'punctuation-lines') and len(c['text']) > 250][:16]
            fit = json.loads((run/'assets/config/calibration.json').read_text())['fit']
            groups = {f'pass-{n+1}': ordered for n in range(args.passes)}
            values, after_cleanup = trial(engine, run, groups, warm, config, fit, args.mode)
            record['results'] = {}
            first = next(iter(values.values()))['rows']
            for name, result in values.items():
                save(output/f'{name}.json', result)
                record['results'][name] = {k: v for k, v in result.items() if k != 'rows'}
                record['results'][name]['self_agreement'] = compare(first, result['rows'])
            if counts() != before:raise ValueError('Production results changed')
            record.update(status='complete', source_counts_after=counts(), after_worker_cleanup_mlx_bytes=after_cleanup)
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:save(output/'manifest.json', record)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True);p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=list(MODES), default='dual4');p.add_argument('--passes', type=int, default=3)
    a = p.parse_args()
    if a.passes < 2:p.error('At least two traversals required')
    check(a)
