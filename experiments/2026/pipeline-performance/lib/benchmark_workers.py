#!/usr/bin/env python3
"""Bounded shared-weight, private-state Metal worker experiment; no DB writes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

from benchmark_batches import compare, execute
from benchmark_continuous import bounded_order
from common import connect, digest, dumps, file_sha, meta, save, writer


MODES = {'main8': (1, 8, False), 'thread8': (1, 8, True),
         'main4': (1, 4, False), 'dual4': (2, 4, True),
         'main16': (1, 16, False), 'dual8': (2, 8, True)}


def shards(cases, batch_size, workers):
    """Round-robin whole batches, keeping batch membership equal to serial B."""
    if min(batch_size, workers) < 1:
        raise ValueError('Positive batch size and worker count required')
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate source IDs')
    result = [[] for _ in range(workers)]
    for index, start in enumerate(range(0, len(cases), batch_size)):
        result[index % workers].extend(cases[start:start + batch_size])
    return result


def private_engine(base):
    """Share evaluated weights, not adapters, bound generation methods or tokenizers."""
    engine = copy.copy(base)
    for name in ('generate', '_baseline_generate'):
        engine.__dict__.pop(name, None)
    engine.tokenizer = copy.deepcopy(base.tokenizer)
    engine.lexical = dict(base.lexical)
    return engine


def wired_bytes(text):
    page = re.search(r'page size of (\d+) bytes', text)
    wired = re.search(r'Pages wired down:\s*(\d+)', text)
    return int(page[1]) * int(wired[1]) if page and wired else None


class TaskInfo(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in
                ['virtual', 'resident', 'total_user', 'total_system', 'threads_user', 'threads_system']] + [
                    (n, ctypes.c_int32) for n in ['policy', 'faults', 'pageins', 'cow_faults',
                                                  'messages_sent', 'messages_received', 'syscalls_mach',
                                                  'syscalls_unix', 'csw', 'threadnum', 'numrunning', 'priority']]


class MemorySampler:
    """Sample process RSS and system-wide wired RAM; neither is MLX allocation."""
    def __init__(self):
        self.samples = []
        self.stop_event = threading.Event()
        self.lib = ctypes.CDLL('/usr/lib/libproc.dylib')
        self.lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                         ctypes.c_void_p, ctypes.c_int]
        self.lib.proc_pidinfo.restype = ctypes.c_int
        self.thread = threading.Thread(target=self.run, name='memory-sampler', daemon=True)

    def run(self):
        while not self.stop_event.is_set():
            info = TaskInfo()
            got = self.lib.proc_pidinfo(os.getpid(), 4, 0, ctypes.byref(info), ctypes.sizeof(info))
            try:
                vm = subprocess.run(['/usr/bin/vm_stat'], capture_output=True, text=True,
                                    timeout=5, check=True).stdout
                wired = wired_bytes(vm)
            except (OSError, subprocess.SubprocessError):
                wired = None
            self.samples.append({'time': time.time(),
                                 'rss_bytes': info.resident if got == ctypes.sizeof(info) else None,
                                 'system_wired_bytes': wired})
            self.stop_event.wait(.5)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        return {**{f'sampled_peak_{key}': max((s[key] for s in self.samples if s[key] is not None), default=None)
                   for key in ['rss_bytes', 'system_wired_bytes']}, 'samples': self.samples,
                'note': 'RSS/process and wired/system sampled every 0.5s; MLX peak is allocator high-water mark'}


def validate_rows(cases, rows, config, fit):
    """Independently replay grammar, source coverage, seeds and selection policy."""
    from llm_constraints import candidates, ids_to_offsets, reconstruct
    from moe_target_math import prediction, target_retry
    from moe_temperature_math import case_seed
    sources = {c['id']: c for c in cases}
    if len(rows) != len(sources) or {r['id'] for r in rows} != set(sources):
        raise ValueError('Incomplete/duplicate worker result membership')
    attempts = 0
    for row in rows:
        case = sources[row['id']]
        if digest(case['text']) != case['sha']:
            raise ValueError('Source checksum mismatch')
        positions = candidates(case['text'], 'punctuation-lines')
        expected = prediction(fit, 0, len(positions), 'global')
        for name, result in row['attempts'].items():
            offsets = result['offsets']
            if positions:
                if ids_to_offsets(result['raw_response'], positions) != offsets:
                    raise ValueError('Invalid candidate IDs')
                seed = 0 if name == 'greedy' else int(name.split('-')[1])
                temperature = 0. if name == 'greedy' else .7
                if result['seed'] != seed or result['effective_case_seed'] != case_seed(seed, case['id']) or result['temperature'] != temperature:
                    raise ValueError('Incorrect per-review seed/temperature')
                attempts += 1
            elif offsets:
                raise ValueError('No-candidate source was split')
            if ''.join(c['text'] for c in reconstruct(case['text'], offsets)).encode() != case['text'].encode():
                raise ValueError('Source bytes not conserved')
        decision = target_retry(row['attempts'], expected, [f'retry-{s}' for s in range(config['retry_budget'])],
                                budget=config['retry_budget'], relative_tolerance=config['relative_tolerance'],
                                absolute_tolerance=config['absolute_tolerance'], require_within_band=True)
        if decision != row['decision'] or set(row['attempts']) != {'greedy', *decision['attempts_used']}:
            raise ValueError('Retry/selection policy changed')
    return {'decisions': len(rows), 'model_attempts': attempts}


def trial(base, run, groups, warm, config, fit, mode):
    from inference import Generator
    from batch_inference import BatchGenerator
    workers, batch_size, background = MODES[mode]
    mx = base.mx
    initialize = threading.Lock()
    barriers = [threading.Barrier(workers + 1, timeout=600) for _ in range(4)] if background else None
    ready, start, finish, release = barriers or (None,) * 4
    worker_results = [{} for _ in range(workers)]
    results = {}

    def abort():
        for barrier in barriers or []:
            barrier.abort()

    def worker(index):
        stream = mx.new_thread_local_stream(mx.gpu)
        try:
            with mx.stream(stream):
                # Serialize setup/JIT warmup; measured work below is concurrent.
                with initialize:
                    engine = private_engine(base)
                    if engine.model is not base.model:
                        raise ValueError('Weights were duplicated')
                    active = BatchGenerator(Generator(run, engine), run, batch_size,
                                            prefill_step=1024, async_forward=True, snapshot_eval='group')
                    active.generate_jobs([{'case': c, 'temperature': 0., 'seed': 0} for c in warm[:batch_size]])
                    mx.synchronize(stream)
                if background:
                    ready.wait()
                for group, cases in groups.items():
                    subset = shards(cases, batch_size, workers)[index]
                    if background:
                        start.wait()
                    else:
                        mx.reset_peak_memory()
                        sampler = MemorySampler();sampler.start()
                        tick = time.perf_counter()
                    begin = time.perf_counter()
                    result = execute(subset, active, config, fit, batch_size, 'inline')
                    mx.synchronize(stream)
                    end = time.perf_counter()
                    result.update(worker=index, start=begin, end=end,
                                  retained_prompt_bytes=active.cache_bytes(), thread_id=threading.get_native_id())
                    worker_results[index][group] = result
                    if background:
                        finish.wait()
                        release.wait()
                    else:
                        elapsed = time.perf_counter() - tick
                        results[group] = combine(group, cases, elapsed, sampler.stop(), mx.get_peak_memory())
                # Drop each stream's private graphs/caches in its owning thread.
                active.prompts.clear()
                engine.generate = engine._baseline_generate
                del active, engine
                mx.synchronize(stream)
        except BaseException:
            abort()
            raise

    def combine(group, cases, elapsed, memory, peak):
        parts = [r[group] for r in worker_results]
        byid = {r['id']: r for p in parts for r in p['rows']}
        if sum(len(p['rows']) for p in parts) != len(cases) or set(byid) != {c['id'] for c in cases}:
            raise ValueError('Worker membership mismatch')
        rows = [byid[c['id']] for c in cases]
        validated = validate_rows(cases, rows, config, fit)
        return {'rows': rows, 'seconds': elapsed, 'reviews_per_second': len(cases) / elapsed,
                'reviews': len(cases), 'model_jobs': sum(p['model_jobs'] for p in parts),
                'workers': [{k: v for k, v in p.items() if k != 'rows'} for p in parts],
                'memory': {**memory, 'peak_active_mlx_bytes': peak,
                           'end_active_mlx_bytes': mx.get_active_memory(), 'end_cache_mlx_bytes': mx.get_cache_memory()},
                'validation': validated}

    if not background:
        worker(0)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=mode) as pool:
            futures = [pool.submit(worker, index) for index in range(workers)]
            try:
                ready.wait()
                for group, cases in groups.items():
                    mx.clear_cache();mx.reset_peak_memory()
                    sampler = MemorySampler();sampler.start()
                    tick = time.perf_counter()
                    start.wait();finish.wait()
                    elapsed = time.perf_counter() - tick
                    peak = mx.get_peak_memory()
                    memory = sampler.stop()
                    results[group] = combine(group, cases, elapsed, memory, peak)
                    release.wait()
            except BaseException:
                abort()
                if 'sampler' in locals():sampler.stop()
                # Preserve the worker error rather than a consequent BrokenBarrierError.
                for future in futures:
                    future.result()
                raise
            for future in futures:
                future.result()
    gc.collect();mx.clear_cache()
    return results, mx.get_active_memory()


def benchmark(args):
    from inference import Generator, load_backend
    run, output = args.run.resolve(), args.output.resolve()
    panel = json.loads(args.panel.read_text())
    cases = panel['cases']
    if output.exists():raise ValueError('Use a new output directory')
    with writer(run), connect(run, readonly=True) as db:
        for case in cases:
            r = db.execute('SELECT sha FROM primary_reviews WHERE id=?', (case['id'],)).fetchone()
            if r is None or r['sha'] != case['sha'] or digest(case['text']) != case['sha']:
                raise ValueError('Stale source ' + case['id'])
        counts = lambda: {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts', 'segments']}
        before = counts();config = meta(db, 'segmentation_config')
        output.mkdir(parents=True);(output/'implementation').mkdir()
        files = ['benchmark_workers.py', 'benchmark_continuous.py', 'benchmark_batches.py',
                 'batch_inference.py', 'fast_inference.py', 'inference.py']
        for name in files:shutil.copyfile(Path(__file__).with_name(name), output/'implementation'/name)
        manifest = {'status': 'loading', 'panel_sha256': file_sha(args.panel), 'trials': [],
                    'source_counts_before': before, 'pipeline_rows_written': 0, 'config': config,
                    'modes': {n: MODES[n] for n in args.modes}, 'weight_policy': 'One evaluated immutable model shared by all threads',
                    'software': {n: importlib.metadata.version(n) for n in ['mlx', 'mlx-lm', 'transformers']},
                    'implementation_sha256': {n: file_sha(output/'implementation'/n) for n in files}}
        save(output/'manifest.json', manifest)
        try:
            engine = load_backend(run, json.loads((run/'assets/config/moe-checkpoint.json').read_text()), config['memory_gib'])
            from mlx.utils import tree_flatten
            parameters = tree_flatten(engine.model.parameters())
            engine.mx.eval([p for _, p in parameters]);engine.mx.synchronize()
            manifest['model_parameter_bytes'] = sum(p.nbytes for _, p in parameters)
            manifest['model_parameter_arrays'] = len(parameters)
            generator = Generator(run, engine)
            from llm_constraints import candidates, marked_source
            lengths = {}
            for case in cases:
                user = generator.templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], candidates(case['text'], 'punctuation-lines')))
                lengths[case['id']] = len(engine.prompt(generator.templates['system'], user, generator.demo, 'ids')[1])
            groups = {}
            for group in ['uniform', 'long', 'retry']:
                selected = [c for c in cases if group in c['groups']]
                limit = args.limit_uniform if group == 'uniform' else args.limit_diagnostic
                if limit:selected = selected[:limit]
                if selected:groups[group] = bounded_order(selected, lengths, 128)
            manifest['groups'] = {g: [c['id'] for c in group] for g, group in groups.items()}
            manifest['status'] = 'running';save(output/'manifest.json', manifest)
            fit = json.loads((run/'assets/config/calibration.json').read_text())['fit']
            warm = [c for c in cases if candidates(c['text'], 'punctuation-lines') and len(c['text']) > 250][:16]
            reference = {};own_reference = {}
            for repeat in range(args.repeats):
                for mode in (args.modes if repeat % 2 == 0 else list(reversed(args.modes))):
                    print(dumps({'starting': mode, 'repeat': repeat}), flush=True)
                    values, retained = trial(engine, run, groups, warm, config, fit, mode)
                    record = {'mode': mode, 'repeat': repeat, 'groups': {}, 'comparisons': {},
                              'self_comparisons': {}, 'active_mlx_bytes': retained}
                    for group, value in values.items():
                        save(output/f'{mode}-{repeat+1}-{group}.json', value)
                        if group not in reference:reference[group] = value['rows']
                        record['comparisons'][group] = compare(reference[group], value['rows'])
                        key = (mode, group)
                        if key not in own_reference:own_reference[key] = value['rows']
                        record['self_comparisons'][group] = compare(own_reference[key], value['rows'])
                        record['groups'][group] = {k: v for k, v in value.items() if k != 'rows'}
                    manifest['trials'].append(record);save(output/'manifest.json', manifest)
                    print(dumps({'finished': mode, 'repeat': repeat,
                                 'rates': {g: round(v['reviews_per_second'], 3) for g, v in values.items()},
                                 'peak_mlx_gib': max(v['memory']['peak_active_mlx_bytes'] for v in values.values())/2**30,
                                 'retained_mlx_gib': retained/2**30}), flush=True)
            after = counts()
            if after != before:raise ValueError('Production rows changed')
            manifest.update(status='complete', source_counts_after=after)
        except BaseException as error:
            manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            save(output/'manifest.json', manifest)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True);p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--modes', nargs='+', choices=list(MODES), default=list(MODES))
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--limit-uniform', type=int, default=0);p.add_argument('--limit-diagnostic', type=int, default=0)
    a = p.parse_args()
    if a.modes[0] != 'main8' or a.repeats < 1 or min(a.limit_uniform, a.limit_diagnostic) < 0:
        p.error('Start with main8 and use positive repeats/nonnegative limits')
    benchmark(a)
