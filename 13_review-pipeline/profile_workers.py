#!/usr/bin/env python3
"""Named, persistent shared-weight workers for a matched Instruments capture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import os
from pathlib import Path
import random
import resource
import shutil
import threading
import time
from benchmark_batches import compare, execute
from benchmark_workers import private_engine, shards, validate_rows
from common import connect, digest, file_sha, meta, save, writer


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def profile(args):
    from inference import Generator, load_backend
    from batch_inference import BatchGenerator
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with writer(run), connect(run, readonly=True) as db:
        config = meta(db, 'segmentation_config')
        counts = lambda: {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts', 'segments']}
        before = counts()
        engine = load_backend(run, json.loads((run/'assets/config/moe-checkpoint.json').read_text()), config['memory_gib'])
        engine.mx.eval(engine.model.parameters());engine.mx.synchronize()
        from llm_constraints import candidates, marked_source
        panel = json.loads(args.panel.read_text())
        pool = [c for c in panel['cases'] if 'uniform' in c['groups'] and len(c['text']) < 4000 and candidates(c['text'], 'punctuation-lines')]
        selected = random.Random(5).sample(pool, min(args.limit, len(pool)))
        if len(selected) < args.workers * args.batch_size:
            raise ValueError('Use enough eligible sources for at least one full batch per worker')
        generator = Generator(run, engine)
        lengths = {}
        for case in selected:
            row = db.execute('SELECT sha FROM primary_reviews WHERE id=?', (case['id'],)).fetchone()
            if row is None or row['sha'] != case['sha'] or digest(case['text']) != case['sha']:
                raise ValueError('Stale profiling source')
            user = generator.templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
            lengths[case['id']] = len(engine.prompt(generator.templates['system'], user, generator.demo, 'ids')[1])
        selected.sort(key=lambda c: (lengths[c['id']], c['id']))
        fit = json.loads((run/'assets/config/calibration.json').read_text())['fit']
        assigned = shards(selected, args.batch_size, args.workers)
        barriers = [threading.Barrier(args.workers + 1, timeout=600) for _ in range(4)]
        ready, start, finish, release = barriers
        initialize = threading.Lock()
        results = [{} for _ in range(args.workers)]
        worker_info = [{} for _ in range(args.workers)]
        record = {'status': 'warming', 'workers': args.workers, 'batch_size_per_worker': args.batch_size,
                  'prefill_step': 1024, 'async_forward': True, 'snapshot_eval': 'group',
                  'cases': [c['id'] for c in selected], 'panel_sha256': file_sha(args.panel),
                  'runs': [], 'purpose': 'Matched eligible-source GPU/CPU profile; not a corpus-rate benchmark',
                  'logical_cpus': os.cpu_count(), 'pipeline_rows_written': 0, 'source_counts_before': before}
        save(output/'workload.json', record)
        def abort():
            for barrier in barriers:barrier.abort()
        def worker(index):
            mx = engine.mx
            stream = mx.new_thread_local_stream(mx.gpu)
            name = f'seg-{args.workers}w-{index}'
            libc = ctypes.CDLL(None)
            libc.pthread_setname_np.argtypes = [ctypes.c_char_p]
            libc.pthread_setname_np.restype = ctypes.c_int
            if libc.pthread_setname_np(name.encode()):
                abort();raise RuntimeError('Could not name profiling thread')
            try:
                with mx.stream(stream):
                    with initialize:
                        local = private_engine(engine)
                        assert local.model is engine.model
                        active = BatchGenerator(Generator(run, local), run, args.batch_size, prefill_step=1024,
                                                async_forward=True, snapshot_eval='group')
                        # Full traversal warmup; all measured shapes and retry paths visited.
                        execute(assigned[index], active, config, fit, args.batch_size, 'inline')
                        mx.synchronize(stream)
                    worker_info[index] = {'index': index, 'name': name, 'native_id': threading.get_native_id(),
                                          'cases': [c['id'] for c in assigned[index]], 'execution': active.record}
                    ready.wait()
                    for repeat in range(args.repeats):
                        start.wait()
                        tick, unix = time.perf_counter(), time.time()
                        result = execute(assigned[index], active, config, fit, args.batch_size, 'inline')
                        mx.synchronize(stream)
                        result.update(worker=index, start_unix=unix, end_unix=time.time(),
                                      elapsed_seconds=time.perf_counter()-tick)
                        results[index][repeat] = result
                        finish.wait();release.wait()
                    active.prompts.clear()
                    local.generate = local._baseline_generate
                    del active, local
                    mx.synchronize(stream)
            except BaseException:
                abort();raise
        try:
            with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix='profile') as pool:
                futures = [pool.submit(worker, i) for i in range(args.workers)]
                try:
                    ready.wait()
                    record['worker_info'] = worker_info
                    record['status'] = 'measuring'
                    record['measurement_start_unix'] = time.time()
                    for repeat in range(args.repeats):
                        tick, unix, cpu = time.perf_counter(), time.time(), cpu_seconds()
                        start.wait();finish.wait()
                        end, elapsed, used_cpu = time.time(), time.perf_counter()-tick, cpu_seconds()-cpu
                        record['runs'].append({'repeat': repeat, 'start_unix': unix, 'end_unix': end,
                                               'seconds': elapsed, 'process_cpu_seconds': used_cpu,
                                               'process_cpu_percent_one_core_100': 100*used_cpu/elapsed})
                        release.wait()
                    record['measurement_end_unix'] = time.time()
                except BaseException:
                    abort()
                    for future in futures:future.result()
                    raise
                for future in futures:future.result()
            reference = None
            for repeat in range(args.repeats):
                parts = [r[repeat] for r in results]
                rows = {r['id']: r for part in parts for r in part['rows']}
                if sum(len(part['rows']) for part in parts) != len(selected):
                    raise ValueError('Incomplete or duplicate worker results')
                ordered = [rows[c['id']] for c in selected]
                validation = validate_rows(selected, ordered, config, fit)
                if reference is None:reference = ordered
                record['runs'][repeat].update(validation=validation, self_agreement=compare(reference, ordered),
                                             worker_windows=[{k: p[k] for k in ['worker', 'start_unix', 'end_unix']} for p in parts])
                save(output/f'pass-{repeat+1}.json', {'rows': ordered})
            if counts() != before:raise ValueError('Production results changed')
            gc.collect();engine.mx.clear_cache()
            record.update(status='complete', source_counts_after=counts())
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            files = ['profile_workers.py', 'benchmark_workers.py', 'benchmark_batches.py',
                     'batch_inference.py', 'fast_inference.py', 'inference.py']
            record['implementation_sha256'] = {}
            for name in files:
                shutil.copyfile(Path(__file__).with_name(name), output/name)
                record['implementation_sha256'][name] = file_sha(output/name)
            save(output/'workload.json', record)
        print(json.dumps({'status': record['status'], 'workers': args.workers, 'cases': len(selected),
                          'pass_seconds': [r['seconds'] for r in record['runs']]}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True);p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=range(1,9), default=2)
    p.add_argument('--batch-size', type=int, choices=[1,2,4,8,16], default=8)
    p.add_argument('--limit', type=int, default=64);p.add_argument('--repeats', type=int, default=4)
    a = p.parse_args()
    if min(a.limit, a.repeats) < 1:p.error('Positive limits and repeats required')
    profile(a)
