#!/usr/bin/env python3
"""Embed the frozen pages using the tested Qwen3-Embedding-4B recipe."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from tqdm import tqdm
from common import connect, digest, meta, pin, put, stage, writer, Progress, check_vectors, file_sha, table_exists
from shared.embedding_contract import PAGE_BANKS, page_recipe, tokenizer_model
from page_embedding import padded_length, PageBatchEncoder, execution_record
from embedding_process import IsolatedPageEncoder


def load_encoder(run, device, memory_gib):
    import torch
    from transformers import AutoModel
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; no automatic CPU fallback')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU fallback')
    model, recipe = tokenizer_model(run)
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(min(memory_gib * 2**30 / torch.mps.recommended_max_memory(), 1.))
    i = recipe['model']
    model.model = AutoModel.from_pretrained(i['model_name'], revision=i['resolved_revision'], config=model.config,
        device_map={'': device}, torch_dtype=torch.float32, local_files_only=True).eval()
    if next(model.model.parameters()).dtype != torch.float32:
        raise ValueError('Production page embedding requires float32 weights')
    return model, PageBatchEncoder(model)


def embed_pages(db, run, encode=None, *, encode_batch=None, batch_size=1,
                max_batch_tokens=8192, lookahead=128, pad_multiple=128, source='reviews'):
    if batch_size < 1 or max_batch_tokens < 1 or lookahead < batch_size:
        raise ValueError('Positive batch/token limits and lookahead >= batch size required')
    if encode_batch is None and batch_size != 1:
        raise ValueError('Batched embedding requires an explicit batch encoder')
    pages, vectors, _, _, prefix = PAGE_BANKS[source]
    phase = 'embedding' if source == 'reviews' else 'store-embedding'
    recipe = page_recipe(db, json.loads((run / 'assets/config/embedding.json').read_text()), source)
    template, context = recipe['template_text'], recipe['model']['max_length']
    total = db.execute(f'SELECT COUNT(DISTINCT document_sha) FROM {pages}').fetchone()[0]
    done = db.execute(f'SELECT COUNT(*) FROM {vectors} v WHERE EXISTS(SELECT 1 FROM {pages} p WHERE p.document_sha=v.document_sha)').fetchone()[0]
    progress = Progress(run, phase)
    dimension = meta(db, prefix + 'vector_dimension')
    # One streaming audit preserves checksum checks for reused vectors, without
    # a Python SELECT/vector lookup for every page occurrence on every resume.
    if done:
        cached = db.execute(f'SELECT v.* FROM {vectors} v WHERE EXISTS(SELECT 1 FROM {pages} p WHERE p.document_sha=v.document_sha)')
        for prior in tqdm(cached, total=done, desc=f'Verify cached {source} vectors', smoothing=0):
            check_vectors(prior['vector'], prior['dimension'], prior['sha'])
            if dimension is None:
                dimension = prior['dimension']
            elif prior['dimension'] != dimension:
                raise ValueError('Cached embedding dimension changed')
        if meta(db, prefix + 'vector_dimension') is None:
            put(db, prefix + 'vector_dimension', dimension)
            db.commit()

    def windows():
        last = ''
        while True:
            # The document index supplies unique inputs and bounded keyset
            # lookahead. Already committed vectors are excluded in SQL.
            rows = db.execute(f'''SELECT q.document_sha,p.body,p.input_tokens FROM
                (SELECT p.document_sha,MIN(p.id) AS page_id FROM {pages} p
                 WHERE p.document_sha>? AND NOT EXISTS
                   (SELECT 1 FROM {vectors} v WHERE v.document_sha=p.document_sha)
                 GROUP BY p.document_sha ORDER BY p.document_sha LIMIT ?) q
                JOIN {pages} p ON p.id=q.page_id ORDER BY q.document_sha''', (last, lookahead)).fetchall()
            if not rows:
                return
            last = rows[-1]['document_sha']
            prepared = []
            for page in rows:
                text = template.replace('{content}', page['body'])
                if digest(text) != page['document_sha']:
                    raise ValueError('Page content identity changed')
                padded_length(page['input_tokens'], pad_multiple, context)
                prepared.append({'key': page['document_sha'], 'text': text, 'tokens': page['input_tokens']})
            yield sorted(prepared, key=lambda p: (p['tokens'], p['key']))

    def batches():
        for window in windows():
            current = []
            for page in window:
                width = padded_length(page['tokens'], pad_multiple, context)
                if current and (len(current) == batch_size or width*(len(current)+1) > max_batch_tokens):
                    yield current
                    current = []
                # A context-valid page above the soft batch budget goes alone.
                current.append(page)
            if current:
                yield current

    with tqdm(total=total, initial=done, desc=f'Embed unique {source} pages', smoothing=0) as bar:
        for batch in batches():
            if encode_batch is None:
                if encode is None:
                    raise ValueError('Missing inputs require an encoder')
                matrix = np.asarray([encode(batch[0]['text'])], dtype='<f4')
            else:
                matrix = np.asarray(encode_batch([p['text'] for p in batch], [p['tokens'] for p in batch]), dtype='<f4')
            if matrix.ndim != 2 or matrix.shape[0] != len(batch) or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
                raise ValueError('Invalid generated vector batch')
            norms = np.linalg.norm(matrix, axis=1)
            if not np.isfinite(norms).all() or np.any(norms <= 0):
                raise ValueError('Invalid generated vector norm')
            if dimension is not None and matrix.shape[1] != dimension:
                raise ValueError('Embedding dimension changed')
            records = []
            for page, vector in zip(batch, matrix):
                blob = vector.tobytes()
                records.append((page['key'], len(vector), blob, digest(blob)))
            try:
                # Dimension metadata and every vector in the batch commit
                # together. An exception or interruption rolls back all of it.
                if dimension is None:
                    put(db, prefix + 'vector_dimension', matrix.shape[1])
                db.executemany(f'''INSERT INTO {vectors} VALUES (?,?,?,?)
                    ON CONFLICT(document_sha) DO NOTHING''', records)
                db.commit()
            except BaseException:
                db.rollback()
                raise
            dimension = matrix.shape[1]
            bar.update(len(batch))
            progress.update(bar, document_sha=batch[-1]['key'], batch_size=len(batch),
                padded_tokens=padded_length(batch[-1]['tokens'], pad_multiple, context)*len(batch),
                **({'memory': encode_batch.last_memory} if getattr(encode_batch, 'last_memory', None) else {}))


def run(args, *, source='reviews'):
    run = args.run.resolve()
    batch_size, budget, lookahead = getattr(args, 'batch_size', 1), getattr(args, 'max_batch_tokens', 8192), getattr(args, 'lookahead', 128)
    if batch_size < 1 or budget < 1 or lookahead < batch_size:
        raise ValueError('Positive batch/token limits and lookahead >= batch size required')
    pages, vectors, _, _, prefix = PAGE_BANKS[source]
    phase = 'embedding' if source == 'reviews' else 'store-embedding'
    with writer(run, phase), connect(run) as db:
        device = args.device
        if not table_exists(db, pages) or not db.execute(f'SELECT 1 FROM {pages} LIMIT 1').fetchone():
            with stage(db, run, phase):
                print(f'No packed {source} page inputs currently available; run stage 05 first')
            return
        recipe = page_recipe(db, json.loads((run / 'assets/config/embedding.json').read_text()), source)
        config = {'version': 1, 'device': device, 'recipe': recipe}
        if source == 'reviews':
            config['packing'] = meta(db, 'packing_config')
        db.execute('BEGIN IMMEDIATE')
        with db:
            pin(db, prefix + 'embedding_config', config)
        if not db.execute(f'SELECT 1 FROM {pages} p LEFT JOIN {vectors} v USING(document_sha) WHERE v.document_sha IS NULL LIMIT 1').fetchone():
            with stage(db, run, phase):
                embed_pages(db, run, None, source=source)
            return
        with stage(db, run, phase):
            settings = SimpleNamespace(batch_size=batch_size, max_batch_tokens=budget, lookahead=lookahead)
            def process(encoder, runtime, process_settings):
                pin(db, prefix + 'embedding_runtime', runtime)
                execution = {**execution_record(settings, encoder.multiple), **process_settings,
                             'runner_sha256': file_sha(__file__),
                             'compression_policy_sha256': (meta(db,'compression_policy') or {}).get('sha'),
                             'input_policy_sha256': (meta(db,'input_policy') or {}).get('sha')}
                history = meta(db, prefix + 'embedding_execution_history', [])
                if not history or history[-1]['execution'] != execution:
                    history.append({'started_unix': time.time(), 'execution': execution})
                    put(db, prefix + 'embedding_execution_history', history)
                    db.commit()
                embed_pages(db, run, encode_batch=encoder, batch_size=batch_size,
                    max_batch_tokens=budget, lookahead=lookahead, pad_multiple=encoder.multiple, source=source)
            # Programmatic callers without this new option keep the established
            # in-process path; the CLI defaults to isolation on MPS.
            mode = getattr(args, 'inference_process', 'in-process')
            isolated = mode == 'isolated' or (mode == 'auto' and device == 'mps')
            if isolated:
                recycle_gib = getattr(args, 'worker_recycle_gib', None)
                if recycle_gib is None:
                    recycle_gib = min(32., args.memory_gib * .75)
                max_batches = getattr(args, 'worker_max_batches', 2000)
                timeout = getattr(args, 'worker_timeout_seconds', 600.)
                with IsolatedPageEncoder(run, device, args.memory_gib, recycle_gib, max_batches, timeout,
                        event_path=run/(phase+'-worker-events.jsonl')) as encoder:
                    process(encoder, encoder.runtime, {'inference_process': 'isolated',
                        'worker_recycle_gib': recycle_gib, 'worker_max_batches': max_batches,
                        'worker_timeout_seconds': timeout,
                        'worker_implementation_sha256': file_sha(Path(__file__).with_name('embedding_process.py'))})
            else:
                model, encoder = load_encoder(run, device, args.memory_gib)
                process(encoder, model.get_provenance(), {'inference_process': 'in-process'})


def main(source='reviews'):
    p = argparse.ArgumentParser(description=f'Embed prepared {source} pages using the pinned encoder.')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--device', choices=['mps', 'cuda', 'cpu'], default='mps')
    p.add_argument('--memory-gib', type=float, default=72)
    p.add_argument('--batch-size', type=int, choices=[1, 2, 4, 8, 16, 32] if source == 'reviews' else None, default=1)
    p.add_argument('--max-batch-tokens', type=int, default=8192,
                   help='Soft padded-token budget per forward; a larger context-valid page runs alone')
    p.add_argument('--lookahead', type=int, default=128, help='Unique pending inputs per length-sorted window')
    p.add_argument('--inference-process', choices=['auto', 'isolated', 'in-process'], default='auto',
                   help='auto uses a restartable inference process on MPS')
    p.add_argument('--worker-recycle-gib', type=float, help='Soft driver-memory recycle threshold; default min(32, 75%% of cap)')
    p.add_argument('--worker-max-batches', type=int, default=2000, help='Recycle after this many forwards; 0 disables count limit')
    p.add_argument('--worker-timeout-seconds', type=float, default=600, help='Initialization/forward IPC timeout')
    a = p.parse_args()
    import math
    if not math.isfinite(a.memory_gib) or a.memory_gib <= 0 or a.max_batch_tokens <= 0 or not 1 <= a.batch_size <= a.lookahead:
        p.error('Memory/token limits must be positive and lookahead >= batch size')
    if (a.worker_max_batches < 0 or not math.isfinite(a.worker_timeout_seconds) or a.worker_timeout_seconds <= 0
            or (a.worker_recycle_gib is not None and (not math.isfinite(a.worker_recycle_gib)
                or not 0 < a.worker_recycle_gib < a.memory_gib))):
        p.error('Use a nonnegative worker batch limit, positive timeout and 0 < recycle threshold < memory cap')
    run(a, source=source)


if __name__ == '__main__':
    main()
