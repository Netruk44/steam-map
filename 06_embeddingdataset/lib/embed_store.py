#!/usr/bin/env python3
"""Embed current store descriptions, independently of review-page completion."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm
from common import (GAME_PREDICATE, Progress, check_vectors, connect, digest,
                    meta, pin, put, stage, writer)
from shared.embedding_contract import tokenizer_model
from shared.store_embeddings import (TEMPLATE, current_store, description_text,
                                     ensure_store_schema, recipe_sha)


def embed_descriptions(db, run, config, *, tokenizer_factory, encoder_factory,
                       batch_size=2, max_batch_tokens=8192, lookahead=128):
    """Bounded keyset scan; commit only outputs whose raw inputs still match."""
    if batch_size < 1 or lookahead < batch_size or max_batch_tokens < 1:
        raise ValueError('Positive batch/token limits and lookahead >= batch size required')
    total = db.execute(f'SELECT COUNT(*) FROM games g WHERE {GAME_PREDICATE}').fetchone()[0]
    template = config['recipe']['template_text']
    context = config['recipe']['model']['max_length']
    fingerprint = recipe_sha(config)
    tokenizer = encoder = None
    dimension = meta(db, 'store_vector_dimension')
    counts = dict(reused=0, embedded=0, no_description=0, over_context=0, changed_during_inference=0)
    progress = Progress(run, 'store-embedding')
    with ExitStack() as stack, tqdm(total=total, desc='Embed store descriptions', smoothing=0) as bar:
        last = -1
        while True:
            rows = db.execute(f'''SELECT g.appid,g.details FROM games g
                WHERE g.appid>? AND {GAME_PREDICATE} ORDER BY g.appid LIMIT ?''', (last, lookahead)).fetchall()
            if not rows:
                break
            last = rows[-1]['appid']
            pending = []
            for row in rows:
                text = description_text(row['details'])
                prior = db.execute('SELECT * FROM store_vectors WHERE appid=?', (row['appid'],)).fetchone()
                if not text:
                    counts['no_description'] += 1
                elif current_store(prior, row['details'], config):
                    check_vectors(prior['vector'], prior['dimension'], prior['sha'])
                    if dimension is not None and prior['dimension'] != dimension:
                        raise ValueError('Cached store embedding dimension changed')
                    dimension = prior['dimension']
                    if prior['text'] != text or prior['document_sha'] != digest(template.replace('{content}', text)):
                        raise ValueError('Cached store input checksum mismatch')
                    counts['reused'] += 1
                else:
                    if tokenizer is None:
                        tokenizer = tokenizer_factory()
                    document = template.replace('{content}', text)
                    tokens = tokenizer.count_document_tokens(document)
                    if tokens <= 0:
                        raise ValueError('Store input has no tokens')
                    if tokens > context:
                        counts['over_context'] += 1
                    else:
                        pending.append(dict(appid=row['appid'], text=text, document=document,
                                            tokens=tokens, source_sha=digest(text)))
            pending.sort(key=lambda p: (p['tokens'], p['appid']))
            batches = []
            for item in pending:
                # Use a conservative 128-token padded budget, including on CPU.
                width = min(context, ((item['tokens'] + 127) // 128) * 128)
                if not batches or len(batches[-1]) >= batch_size or width * (len(batches[-1]) + 1) > max_batch_tokens:
                    batches.append([])
                batches[-1].append(item)
            bar.update(len(rows) - len(pending))
            for batch in batches:
                if encoder is None:
                    encoder = stack.enter_context(encoder_factory())
                matrix = np.asarray(encoder([p['document'] for p in batch], [p['tokens'] for p in batch]), dtype='<f4')
                if matrix.ndim != 2 or matrix.shape[0] != len(batch) or not matrix.shape[1] or not np.isfinite(matrix).all():
                    raise ValueError('Invalid store embedding batch')
                if np.any(np.linalg.norm(matrix, axis=1) <= 0):
                    raise ValueError('Invalid store embedding norm')
                if dimension is not None and matrix.shape[1] != dimension:
                    raise ValueError('Store embedding dimension changed')
                committed = 0
                try:
                    db.execute('BEGIN IMMEDIATE')
                    for item, vector in zip(batch, matrix):
                        now = db.execute(f'SELECT g.details FROM games g WHERE g.appid=? AND {GAME_PREDICATE}', (item['appid'],)).fetchone()
                        if now is None or digest(description_text(now['details'])) != item['source_sha']:
                            counts['changed_during_inference'] += 1
                            continue
                        blob = vector.tobytes()
                        db.execute('''INSERT OR REPLACE INTO store_vectors
                            (appid,source_sha,document_sha,text,input_tokens,recipe_sha,dimension,vector,sha)
                            VALUES (?,?,?,?,?,?,?,?,?)''', (item['appid'], item['source_sha'], digest(item['document']),
                                item['text'], item['tokens'], fingerprint, len(vector), blob, digest(blob)))
                        committed += 1
                    if committed:
                        put(db, 'store_vector_dimension', matrix.shape[1])
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
                if committed:
                    dimension = matrix.shape[1]
                counts['embedded'] += committed
                bar.update(len(batch))
                progress.update(bar, **counts)
            progress.update(bar, **counts)
    return counts


def run(args):
    from embed import load_encoder
    from embedding_process import IsolatedPageEncoder
    from contextlib import contextmanager
    run = args.run.resolve()
    with writer(run, 'store-embedding'), connect(run) as db:
        ensure_store_schema(db)
        recipe = json.loads((run / 'assets/config/embedding.json').read_text())
        recipe['template_text'] = TEMPLATE
        config = {'version': 1, 'device': args.device,
                  'source': 'detailed_description, then about_the_game, then short_description; HTML text; whitespace normalized',
                  'recipe': recipe}
        with stage(db, run, 'store-embedding'):
            pin(db, 'store_embedding_config', config)
            @contextmanager
            def encoder_factory():
                isolated = args.inference_process == 'isolated' or (args.inference_process == 'auto' and args.device == 'mps')
                if isolated:
                    recycle = args.worker_recycle_gib or min(32., args.memory_gib * .75)
                    with IsolatedPageEncoder(run, args.device, args.memory_gib, recycle,
                            args.worker_max_batches, args.worker_timeout_seconds,
                            event_path=run/'store-embedding-worker-events.jsonl') as encoder:
                        pin(db, 'store_embedding_runtime', encoder.runtime)
                        yield encoder
                else:
                    model, encoder = load_encoder(run, args.device, args.memory_gib)
                    pin(db, 'store_embedding_runtime', model.get_provenance())
                    yield encoder
            counts = embed_descriptions(db, run, config,
                tokenizer_factory=lambda: tokenizer_model(run)[0], encoder_factory=encoder_factory,
                batch_size=args.batch_size, max_batch_tokens=args.max_batch_tokens, lookahead=args.lookahead)
            put(db, 'store_embedding_counts', counts)
            print(json.dumps(counts, sort_keys=True))


if __name__ == '__main__':
    import math
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--device', choices=['mps', 'cuda', 'cpu'], default='mps')
    p.add_argument('--memory-gib', type=float, default=24)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--max-batch-tokens', type=int, default=8192)
    p.add_argument('--lookahead', type=int, default=128)
    p.add_argument('--inference-process', choices=['auto', 'isolated', 'in-process'], default='auto')
    p.add_argument('--worker-recycle-gib', type=float)
    p.add_argument('--worker-max-batches', type=int, default=2000)
    p.add_argument('--worker-timeout-seconds', type=float, default=600)
    a = p.parse_args()
    if (not math.isfinite(a.memory_gib) or a.memory_gib <= 0 or a.batch_size < 1
            or a.lookahead < a.batch_size or a.max_batch_tokens < 1 or a.worker_max_batches < 0
            or not math.isfinite(a.worker_timeout_seconds) or a.worker_timeout_seconds <= 0
            or (a.worker_recycle_gib is not None and (not math.isfinite(a.worker_recycle_gib)
                or not 0 < a.worker_recycle_gib < a.memory_gib))):
        p.error('Invalid batch, memory, timeout or recycling limits')
    run(a)
