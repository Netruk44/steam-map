#!/usr/bin/env python3
"""Bounded decoding ablation; never writes production segmentation results.

Natural-output variants compare constrained decoding with unconstrained EOS
decoding. Fixed-length variants hold model steps and batch membership constant
to isolate host-readback cadence without interpreting the text as segmentation.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.metadata
import json
from pathlib import Path
import random
import resource
import shutil
import threading
import time
from tqdm import tqdm
from batch_inference import BatchGenerator
from benchmark_workers import private_engine, shards
from common import connect, digest, file_sha, meta, save, writer

MODES = ['constrained', 'free-sync', 'free-8', 'fixed-sync', 'fixed-8']


def trim_eos(tokens, eos):
    for i, token in enumerate(tokens):
        if token in eos:
            return tokens[:i], i + 1, True
    return tokens, len(tokens), False


class AblationGenerator(BatchGenerator):
    def __init__(self, generator, run, batch_size, mode, max_tokens, fixed_tokens):
        super().__init__(generator, run, batch_size, prefill_step=1024,
                         async_forward=True, snapshot_eval='group')
        self.mode, self.max_tokens, self.fixed_tokens = mode, max_tokens, fixed_tokens
        self.stats = []
        eos = self.engine.tokenizer.eos_token_ids
        self.eos = set(eos if isinstance(eos, (list, tuple, set)) else [eos])
        if not self.eos or None in self.eos:
            raise ValueError('Expected explicit EOS token IDs')

    def generate_jobs(self, jobs):
        if self.mode == 'constrained':
            start = time.perf_counter()
            rows = super().generate_jobs(jobs)
            tokens = [r.get('generated_tokens', 0) for r in rows]
            self.stats.append({'seconds': time.perf_counter()-start,
                               'decode_steps': max(tokens, default=0),
                               'model_token_positions': sum(tokens),
                               'host_checks': max(tokens, default=0),
                               'generated_tokens': sum(tokens)})
            return rows
        from mlx_lm.generate import PromptProcessingBatch
        mx, engine = self.engine.mx, self.engine
        if not jobs or len(jobs) > self.batch_size:
            raise ValueError('Expected one bounded batch')
        start = time.perf_counter()
        prepared = [self.prepare(job) for job in jobs]
        if any(p is None for p in prepared):
            raise ValueError('Ablation panel must contain eligible boundary candidates')
        ppc = PromptProcessingBatch(engine.model, uids=list(range(len(jobs))),
            caches=[p['cache'] for p in prepared], prefill_step_size=self.prefill_step)
        cache = ppc.prompt_cache
        steps = positions = checks = 0
        generated = [[] for _ in jobs]
        fixed = self.mode.startswith('fixed')
        chunk = 8 if self.mode.endswith('8') else 1
        limit = self.fixed_tokens if fixed else self.max_tokens
        active = list(range(len(jobs)))
        try:
            ppc.prompt([p['remainder'][:-1] for p in prepared])
            snapshots = []
            for row, p in enumerate(prepared):
                snapshot = copy.deepcopy(ppc.extract_cache(row))
                snapshots.append(snapshot)
                self.prompts[p['identity']] = snapshot
                self.prompts.move_to_end(p['identity'])
                while len(self.prompts) > self.batch_size:
                    self.prompts.popitem(last=False)
            mx.eval([[c.state for c in snapshot] for snapshot in snapshots])
            current = mx.array([p['prompt_ids'][-1] for p in prepared])
            decode_start = time.perf_counter()
            while steps < limit and active:
                block = []
                for _ in range(min(chunk, limit-steps)):
                    logits = engine.model(current[:, None], cache=cache)[:, -1, :]
                    # Keep tokens on device until the entire chunk is submitted.
                    current = mx.argmax(logits, axis=-1).astype(mx.int32)
                    mx.async_eval(current, [c.state for c in cache])
                    block.append(current)
                    positions += len(active)
                    steps += 1
                packed = mx.stack(block, axis=1)
                mx.eval(packed, [c.state for c in cache])
                values = packed.tolist()
                checks += 1
                keep = []
                for row, i in enumerate(active):
                    generated[i].extend(values[row])
                    if fixed or not any(t in self.eos for t in values[row]):
                        keep.append(row)
                if not fixed and len(keep) != len(active):
                    if not keep:
                        active = []
                        break
                    for c in cache:
                        c.filter(keep)
                    current = current[mx.array(keep)]
                    active = [active[row] for row in keep]
                if (steps-1)//128 != (steps-len(block)-1)//128:
                    mx.clear_cache()
            decode_seconds = time.perf_counter()-decode_start
            rows = []
            for p, tokens in zip(prepared, generated):
                body, consumed, stopped = trim_eos(tokens, self.eos)
                raw = engine.decode(tokens if fixed else body)
                rows.append({'raw_response': raw, 'token_ids': tokens,
                    'generated_tokens': len(tokens) if fixed else consumed,
                    'physical_generated_tokens': len(tokens), 'eos_seen': stopped,
                    'status': 'fixed_budget' if fixed else 'eos' if stopped else 'token_limit',
                    'prompt_sha256': digest(p['prompt_text']),
                    'prompt_ids_sha256': digest(json.dumps(p['prompt_ids'], sort_keys=True, separators=(',', ':'))),
                    'prompt_tokens': len(p['prompt_ids']), 'cache_hit': p['cache_hit'],
                    'reused_prompt_tokens': p['reused_tokens']})
            self.stats.append({'seconds': time.perf_counter()-start, 'decode_seconds': decode_seconds,
                'decode_steps': steps, 'model_token_positions': positions, 'host_checks': checks,
                'generated_tokens': sum(r['generated_tokens'] for r in rows)})
            return rows
        finally:
            del cache, ppc
            mx.clear_cache()


def measure(engine, run, cases, args, mode):
    from inference import Generator
    mx = engine.mx
    assigned = shards(cases, args.batch_size, args.workers)
    initialize = threading.Lock()
    barriers = [threading.Barrier(args.workers+1, timeout=1200) for _ in range(4)]
    ready, start, finish, release = barriers
    parts = [None]*args.workers

    def abort():
        for barrier in barriers:
            barrier.abort()

    def worker(index):
        stream = mx.new_thread_local_stream(mx.gpu)
        try:
            with mx.stream(stream):
                with initialize:
                    local = private_engine(engine)
                    generator = Generator(run, local)
                    generator.settings.max_id_tokens = args.max_tokens
                    active = AblationGenerator(generator, run, args.batch_size, mode,
                                                args.max_tokens, args.fixed_tokens)
                    # Prime one full batch per worker; measured data remains cold
                    # except this same warmup batch in every variant.
                    active.generate_jobs([{'case': c, 'temperature': 0., 'seed': 0}
                                          for c in assigned[index][:args.batch_size]])
                    mx.synchronize(stream)
                    active.prompts.clear()
                    active.stats.clear()
                ready.wait()
                start.wait()
                tick = time.perf_counter()
                rows = []
                for offset in range(0, len(assigned[index]), args.batch_size):
                    subset = assigned[index][offset:offset+args.batch_size]
                    out = active.generate_jobs([{'case': c, 'temperature': 0., 'seed': 0} for c in subset])
                    rows.extend({'id': c['id'], **r} for c, r in zip(subset, out))
                    progress.update(len(subset))
                mx.synchronize(stream)
                parts[index] = {'rows': rows, 'batches': active.stats, 'worker': index,
                                'seconds': time.perf_counter()-tick}
                finish.wait()
                release.wait()
                active.prompts.clear()
                del active, generator, local
                mx.synchronize(stream)
        except BaseException:
            abort()
            raise

    with tqdm(total=len(cases), desc=mode, smoothing=0) as progress:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, i) for i in range(args.workers)]
            try:
                ready.wait()
                progress.reset()
                mx.clear_cache()
                mx.reset_peak_memory()
                usage = resource.getrusage(resource.RUSAGE_SELF)
                cpu = usage.ru_utime+usage.ru_stime
                tick = time.perf_counter()
                start.wait()
                finish.wait()
                seconds = time.perf_counter()-tick
                usage = resource.getrusage(resource.RUSAGE_SELF)
                used = usage.ru_utime+usage.ru_stime-cpu
                peak = mx.get_peak_memory()
                release.wait()
            except BaseException:
                abort()
                for future in futures:
                    future.result()
                raise
            for future in futures:
                future.result()
    byid = {r['id']: r for part in parts for r in part['rows']}
    if len(byid) != len(cases) or sum(len(p['rows']) for p in parts) != len(cases):
        raise ValueError('Incomplete/duplicate review coverage')
    rows = [byid[c['id']] for c in cases]
    batches = [b for p in parts for b in p['batches']]
    totals = {k: sum(b[k] for b in batches) for k in
              ['decode_steps', 'model_token_positions', 'host_checks', 'generated_tokens']}
    result = {'mode': mode, 'reviews': len(cases), 'seconds': seconds,
        'reviews_per_second': len(cases)/seconds, 'process_cpu_seconds': used,
        'average_cpu_cores': used/seconds, 'peak_active_mlx_bytes': peak,
        'rows': rows, 'workers': parts, **totals,
        'model_token_positions_per_second': totals['model_token_positions']/seconds,
        'decode_steps_per_second': totals['decode_steps']/seconds}
    gc.collect()
    mx.clear_cache()
    return result


def run(args):
    from inference import Generator, load_backend
    if args.output.exists():
        raise ValueError('Use a new output directory')
    if args.limit < args.workers*args.batch_size or args.fixed_tokens > args.max_tokens:
        raise ValueError('Insufficient reviews per worker, or fixed budget exceeds max budget')
    with writer(args.run), connect(args.run, readonly=True) as db:
        if meta(db, 'segmentation_status') != 'interrupted':
            raise ValueError('Production must remain paused')
        counts = lambda: {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                          for t in ['attempts', 'segments']}
        before = counts()
        config = meta(db, 'segmentation_config')
        args.output.mkdir(parents=True)
        impl = args.output/'implementation'
        impl.mkdir()
        files = ['benchmark_decode_ablation.py', 'batch_inference.py', 'benchmark_workers.py',
                 'fast_inference.py', 'inference.py']
        for name in files:
            shutil.copyfile(Path(__file__).with_name(name), impl/name)
        record = {'status': 'loading', 'configuration': vars(args).copy(),
                  'source_counts_before': before, 'pipeline_rows_written': 0,
                  'implementation_sha256': {name: file_sha(impl/name) for name in files},
                  'panel_sha256': file_sha(args.panel), 'trials': [], 'temperature': 0.,
                  'retries': 0, 'production_config': config,
                  'software': {n: importlib.metadata.version(n)
                      for n in ['mlx', 'mlx-lm', 'transformers']}}
        record['configuration'] = {k: str(v) if isinstance(v, Path) else v
                                   for k, v in record['configuration'].items()}
        save(args.output/'manifest.json', record)
        try:
            engine = load_backend(args.run, json.loads((args.run/'assets/config/moe-checkpoint.json').read_text()), config['memory_gib'])
            engine.mx.eval(engine.model.parameters())
            engine.mx.synchronize()
            from llm_constraints import candidates, marked_source
            source = json.loads(args.panel.read_text())['cases']
            eligible = [c for c in source if 'uniform' in c['groups'] and candidates(c['text'], 'punctuation-lines')]
            if len(eligible) < args.limit:
                raise ValueError('Insufficient eligible uniform reviews')
            cases = random.Random(args.seed).sample(eligible, args.limit)
            generator = Generator(args.run, engine)
            lengths = {}
            for c in cases:
                row = db.execute('SELECT sha FROM primary_reviews WHERE id=?', (c['id'],)).fetchone()
                if row is None or row['sha'] != c['sha'] or digest(c['text']) != c['sha']:
                    raise ValueError('Stale primary source: '+c['id'])
                user = generator.templates['ids'].replace('__MARKED_SOURCE__', marked_source(c['text'], candidates(c['text'], 'punctuation-lines')))
                lengths[c['id']] = len(engine.prompt(generator.templates['system'], user, generator.demo, 'ids')[1])
            cases.sort(key=lambda c: (lengths[c['id']], c['id']))
            save(args.output/'panel.json', {'cases': cases, 'prompt_lengths': lengths,
                'eligible_uniform_sources': len(eligible), 'excluded_no_candidate_sources': len(source)-len(eligible)})
            record.update(status='running', cases=[c['id'] for c in cases],
                          prompt_policy='Frozen production one-shot ID prompts, thinking disabled')
            save(args.output/'manifest.json', record)
            for repeat in range(args.repeats):
                order = args.modes if repeat % 2 == 0 else list(reversed(args.modes))
                for mode in order:
                    print(json.dumps({'starting': mode, 'repeat': repeat+1}), flush=True)
                    result = measure(engine, args.run, cases, args, mode)
                    result['repeat'] = repeat+1
                    save(args.output/f'{mode}-{repeat+1}.json', result)
                    record['trials'].append({k: v for k, v in result.items() if k not in ['rows', 'workers']})
                    if counts() != before or meta(db, 'segmentation_status') != 'interrupted':
                        raise ValueError('Production changed')
                    save(args.output/'manifest.json', record)
                    print(json.dumps(record['trials'][-1]), flush=True)
            record.update(status='complete', source_counts_after=counts(),
                          production_segmentation_status=meta(db, 'segmentation_status'))
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            save(args.output/'manifest.json', record)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=range(1, 9), default=5)
    p.add_argument('--batch-size', type=int, choices=[1, 2, 4, 8, 16], default=4)
    p.add_argument('--limit', type=int, default=128)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--fixed-tokens', type=int, default=32)
    p.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    a = p.parse_args()
    if min(a.limit, a.repeats, a.max_tokens, a.fixed_tokens) < 1 or len(set(a.modes)) != len(a.modes):
        p.error('Positive sizes and distinct modes required')
    run(a)
