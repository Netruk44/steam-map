#!/usr/bin/env python3
"""Pool unit page vectors by source-token mass into unit game profiles."""
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
from common import GAME_PREDICATE, connect, digest, dumps, meta, pin, stage, writer, Progress, check_vectors, table_exists
from shared.embedding_contract import PAGE_BANKS
from shared.store_embeddings import description_text


def available_inputs(db, app, source='reviews'):
    pages, vectors, _, _, _ = PAGE_BANKS[source]
    rows = db.execute(f'''SELECT p.id,p.document_sha,p.tokens,v.dimension,v.sha FROM {pages} p
        JOIN {vectors} v ON v.document_sha=p.document_sha WHERE p.appid=? ORDER BY p.number''', (app,)).fetchall()
    total = db.execute(f'SELECT COUNT(*) FROM {pages} WHERE appid=?', (app,)).fetchone()[0]
    if source == 'store':
        current = db.execute(f'SELECT g.details,s.source_sha FROM games g JOIN store_page_sources s USING(appid) WHERE g.appid=? AND {GAME_PREDICATE}', (app,)).fetchone()
        if current is None or digest(description_text(current['details'])) != current['source_sha']:
            rows = []
    signature = digest(dumps([total, [list(r) for r in rows]]))
    return rows, total, signature


def pool_games(db, run, source='reviews'):
    pages, vectors, profiles, inputs, _ = PAGE_BANKS[source]
    apps = [r[0] for r in db.execute(f'SELECT DISTINCT p.appid FROM {vectors} v JOIN {pages} p ON p.document_sha=v.document_sha ORDER BY p.appid')]
    progress = Progress(run, 'pooling' if source == 'reviews' else 'store_pooling')
    counts = {'updated_games': 0, 'unchanged_games': 0}
    # Invalidations normally remove these transactionally; this also handles
    # legacy datasets and games with no remaining embedded current pages.
    db.execute(f'DELETE FROM {profiles} WHERE NOT EXISTS(SELECT 1 FROM {pages} p JOIN {vectors} v ON v.document_sha=p.document_sha WHERE p.appid={profiles}.appid)')
    db.execute(f'DELETE FROM {inputs} WHERE appid NOT IN (SELECT appid FROM {profiles})')
    db.commit()
    with tqdm(total=len(apps), desc=f'Pool available {source} profiles', smoothing=0) as bar:
        for app in apps:
            rows, total_pages, signature = available_inputs(db, app, source)
            prior = db.execute(f'SELECT i.signature FROM {profiles} p JOIN {inputs} i USING(appid) WHERE p.appid=?', (app,)).fetchone()
            if prior is not None and prior[0] == signature:
                counts['unchanged_games'] += 1
            else:
                try:
                    # Reread after obtaining the SQLite write lock, so concurrent
                    # imports/repacking cannot resurrect an outdated profile.
                    db.execute('BEGIN IMMEDIATE')
                    rows, total_pages, signature = available_inputs(db, app, source)
                    if rows:
                        dimension = rows[0]['dimension']
                        summed = np.zeros(dimension, dtype=np.float64)
                        total = 0
                        for p in rows:
                            if p['dimension'] != dimension:
                                raise ValueError('Embedding dimensions differ')
                            saved = db.execute(f'SELECT vector FROM {vectors} WHERE document_sha=?', (p['document_sha'],)).fetchone()
                            v = check_vectors(saved[0], dimension, p['sha']).astype(np.float64)
                            summed += p['tokens'] * v / np.linalg.norm(v)
                            total += p['tokens']
                        if total <= 0 or not np.isfinite(summed).all() or np.linalg.norm(summed) <= 0:
                            raise ValueError('Invalid game profile')
                        # Preserve exact legacy one-page bytes for map export.
                        blob = saved[0] if source == 'store' and len(rows) == 1 else (summed / np.linalg.norm(summed)).astype('<f4').tobytes()
                        db.execute(f'INSERT INTO {profiles} VALUES (?,?,?,?) ON CONFLICT(appid) DO UPDATE SET dimension=excluded.dimension,vector=excluded.vector,sha=excluded.sha',
                                   (app, dimension, blob, digest(blob)))
                        db.execute(f'INSERT OR REPLACE INTO {inputs} VALUES (?,?,?,?,?)',
                                   (app, signature, len(rows), total_pages, total))
                        counts['updated_games'] += 1
                    else:
                        db.execute(f'DELETE FROM {inputs} WHERE appid=?', (app,))
                        db.execute(f'DELETE FROM {profiles} WHERE appid=?', (app,))
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
            bar.update()
            progress.update(bar, appid=app, **counts)
    return counts


def run(args):
    run = args.run.resolve()
    with writer(run, 'pooling'), connect(run) as db:
        selected = getattr(args, 'source', 'both')
        for source, (pages, vectors, _, _, prefix) in PAGE_BANKS.items():
            if selected not in ('both', source) or not table_exists(db, pages):
                continue
            phase = 'pooling' if source == 'reviews' else 'store_pooling'
            if db.execute(f'SELECT 1 FROM {pages} p JOIN {vectors} v ON v.document_sha=p.document_sha LIMIT 1').fetchone():
                pin(db, phase + '_config', {'version': 1, 'weight': 'source tokens per page',
                    'normalization': 'unit pages, weighted sum, unit game', 'embedding': meta(db, prefix + 'embedding_config')})
            with stage(db, run, phase):
                print(source, pool_games(db, run, source))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--source', choices=['both', 'reviews', 'store'], default='both')
    run(p.parse_args())
