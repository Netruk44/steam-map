#!/usr/bin/env python3
"""Embed prepared store pages; retain the legacy whole-description API for replay."""
from contextlib import ExitStack

import numpy as np
from tqdm import tqdm
from common import GAME_PREDICATE, Progress, check_vectors, digest, meta, put
from shared.store_embeddings import current_store, description_text, recipe_sha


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


if __name__ == '__main__':
    from embed import main
    main('store')
