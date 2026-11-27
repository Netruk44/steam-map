#!/usr/bin/env python3
"""Prepare review and store pages for embedding; tokenizer only."""
import argparse
import json
from pathlib import Path
import sys
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from tqdm import tqdm
from common import connect, meta, pin, put, selection_digest, stage, writer, Progress, file_sha
from packing_workers import TokenCounts, read_sources, prepare_game, prepare_from_database, commit_game
from prune_vectors import cleanup as cleanup_vectors


from shared.embedding_contract import review_template, tokenizer_model
from page_template import select_template


def pack_games(db, run, model, target, seed, *, workers=1, token_batch_size=128):
    if not 1 <= workers <= 8 or token_batch_size < 1:
        raise ValueError('Workers must be 1–8 and tokenizer batch size positive')
    sys.path.insert(0, str(run / 'assets/vendor'))
    recipe = json.loads((run / 'assets/config/embedding.json').read_text())
    template = review_template(db, recipe)
    apps = [r[0] for r in db.execute("SELECT DISTINCT r.appid FROM primary_reviews r JOIN segments s ON s.review_id=r.id WHERE s.outcome IN ('accepted','unresolved') ORDER BY r.appid")]
    packed = {r[0] for r in db.execute('SELECT appid FROM packed_games')}
    pending = iter(app for app in apps if app not in packed)
    progress = Progress(run, 'packing')
    totals = {'games': 0, 'reviews': 0, 'snippets': 0, 'pages': 0,
              'prepare_seconds': 0., 'tokenize_seconds': 0., 'read_seconds': 0., 'write_seconds': 0.,
              'sanitized_reviews':0,'empty_sanitized_reviews':0}
    active=meta(db,'input_policy')
    policy_sha=active['sha'] if active else None
    counter = TokenCounts(model, token_batch_size)
    with tqdm(total=len(apps), initial=len(set(apps) & packed), desc=f'Pack pages {workers}w', smoothing=0) as bar:
        def accept(app, result):
            records, stats = result
            committed = commit_game(db, app, records, stats)
            if committed:
                totals['games'] += 1
                for key in totals:
                    if key != 'games':
                        totals[key] += stats.get(key,0)
            bar.update()
            progress.update(bar, appid=app, workers=workers, token_batch_size=token_batch_size)
        if workers == 1:
            for app in pending:
                started = time.monotonic()
                sources = read_sources(db, app)
                read_seconds = time.monotonic() - started
                records, stats = prepare_game(app, sources, counter, target, seed, template,policy_sha=policy_sha)
                stats['read_seconds'] = read_seconds
                accept(app, (records, stats))
        else:
            # Clone tokenizers sequentially before starting workers. Neither
            # workers nor their SQLite connections ever touch the writer.
            counters = queue.Queue()
            for _ in range(workers):
                counters.put(counter.clone())
            local = threading.local()
            def initialize():
                local.counter = counters.get_nowait()
            path = next(r[2] for r in db.execute('PRAGMA database_list') if r[1] == 'main')
            if not path:
                raise ValueError('Parallel packing requires a file-backed database')
            def prepare(app):
                return prepare_from_database(path, app, local.counter, target, seed, template)
            pool = ThreadPoolExecutor(max_workers=workers, initializer=initialize, thread_name_prefix='pack')
            active = {}
            try:
                for _ in range(workers):
                    app = next(pending, None)
                    if app is not None:
                        active[pool.submit(prepare, app)] = app
                while active:
                    ready, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in ready:
                        app = active.pop(future)
                        accept(app, future.result())
                        app = next(pending, None)
                        if app is not None:
                            active[pool.submit(prepare, app)] = app
            finally:
                for future in active:
                    future.cancel()
                # Running CPU tasks finish, but no additional game is committed
                # after an exception/interrupt. Resume skips committed games.
                pool.shutdown(wait=True)
    return totals


def run(args):
    run = args.run.resolve()
    workers = getattr(args, "workers", 1)
    token_batch_size = getattr(args, "token_batch_size", 128)
    if not 1 <= workers <= 8 or token_batch_size < 1:
        raise ValueError("Workers must be 1–8 and tokenizer batch size positive")
    with writer(run, 'packing'), connect(run) as db:
        source = getattr(args, 'source', 'reviews')
        recipe = json.loads((run / 'assets/config/embedding.json').read_text())
        model_and_recipe = None
        def model_factory():
            nonlocal model_and_recipe
            if model_and_recipe is None:
                model_and_recipe = tokenizer_model(run)
            return model_and_recipe[0]

        if source in ('both', 'store'):
            from store_paging import pack_store
            with stage(db, run, 'store_packing'):
                counts = pack_store(db, run, recipe, model_factory)
                put(db, 'store_packing_counts', counts)
        if source == 'store':
            if not getattr(args, 'keep_unused_vectors', False):
                cleanup_vectors(run, db, sources=('store',))
            return
        config = {'version': 1, 'ordering': 'shuffle', 'seed': args.seed, 'target_tokens': args.target}
        pin(db, 'packing_config', config)
        select_template(db, run, recipe, tokenizer_factory=model_factory)
        put(db, 'packing_input', {'source_revision': meta(db, 'source_revision'), 'quarantine_revision': meta(db, 'quarantine_revision', 0),
            'compression_policy_sha256':(meta(db,'compression_policy') or {}).get('sha'),
            'token_density_policy_sha256':(meta(db,'token_density_policy') or {}).get('sha'),
            'input_policy_sha256':(meta(db,'input_policy') or {}).get('sha'),'selection_sha256': selection_digest(db), 'unresolved_reviews': db.execute('SELECT COUNT(*) FROM primary_segments WHERE outcome="unresolved"').fetchone()[0]})
        db.commit()
        pending = db.execute("SELECT 1 FROM primary_reviews r JOIN segments s ON s.review_id=r.id LEFT JOIN packed_games g ON g.appid=r.appid WHERE g.appid IS NULL AND s.outcome IN ('accepted','unresolved') LIMIT 1").fetchone()
        if not pending:
            with stage(db, run, 'packing'):
                print('No new segmented reviews to pack in this invocation')
                if not getattr(args, 'keep_unused_vectors', False):
                    cleanup_vectors(run, db, sources=('reviews', 'store') if source == 'both' else ('reviews',))
            return
        with stage(db, run, 'packing'):
            model = model_factory()
            pin(db, 'embedding_tokenizer', model.get_provenance())
            execution = {'workers': workers, 'token_batch_size': token_batch_size,
                'runner_sha256': file_sha(Path(__file__)),
                'worker_sha256': file_sha(Path(__file__).with_name('packing_workers.py'))}
            history = meta(db, 'packing_execution_history', [])
            if not history or {k: history[-1].get(k) for k in execution} != execution:
                history.append({**execution, 'started_unix': time.time()})
                put(db, 'packing_execution_history', history)
                db.commit()
            totals = pack_games(db, run, model, args.target, args.seed,
                               workers=workers, token_batch_size=token_batch_size)
            put(db, 'packing_execution_totals', totals)
            db.commit()
            if not getattr(args, 'keep_unused_vectors', False):
                cleanup_vectors(run, db, sources=('reviews', 'store') if source == 'both' else ('reviews',))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--source', choices=['both', 'reviews', 'store'], default='both', help='Inputs to page (default: both)')
    p.add_argument('--target', type=int, choices=[512, 1024, 2048, 4096, 8192], default=512)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, choices=range(1, 9), default=1, help='CPU game preparation workers; one SQLite writer')
    p.add_argument('--token-batch-size', type=int, default=128, help='Texts per tokenizer call; 1 retains scalar calls')
    p.add_argument('--keep-unused-vectors', action='store_true', help='Retain unreferenced vector cache instead of cleaning it after successful packing')
    a = p.parse_args()
    if a.token_batch_size < 1:
        p.error('Tokenizer batch size must be positive')
    run(a)
