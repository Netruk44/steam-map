#!/usr/bin/env python3
"""Pool unit page vectors by source-token mass into unit game profiles."""
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
from common import connect, digest, dumps, meta, pin, stage, writer, Progress, check_vectors


def available_inputs(db, app):
    rows = db.execute('''SELECT p.id,p.document_sha,p.tokens,v.dimension,v.sha FROM pages p
        JOIN vectors v ON v.document_sha=p.document_sha WHERE p.appid=? ORDER BY p.number''', (app,)).fetchall()
    total = db.execute('SELECT COUNT(*) FROM pages WHERE appid=?', (app,)).fetchone()[0]
    signature = digest(dumps([total, [list(r) for r in rows]]))
    return rows, total, signature


def pool_games(db, run):
    apps = [r[0] for r in db.execute('SELECT DISTINCT p.appid FROM vectors v JOIN pages p ON p.document_sha=v.document_sha ORDER BY p.appid')]
    progress = Progress(run, 'pooling')
    counts = {'updated_games': 0, 'unchanged_games': 0}
    # Invalidations normally remove these transactionally; this also handles
    # legacy datasets and games with no remaining embedded current pages.
    db.execute('DELETE FROM profiles WHERE NOT EXISTS(SELECT 1 FROM pages p JOIN vectors v ON v.document_sha=p.document_sha WHERE p.appid=profiles.appid)')
    db.execute('DELETE FROM profile_inputs WHERE appid NOT IN (SELECT appid FROM profiles)')
    db.commit()
    with tqdm(total=len(apps), desc='Pool available game profiles', smoothing=0) as bar:
        for app in apps:
            rows, total_pages, signature = available_inputs(db, app)
            prior = db.execute('SELECT i.signature FROM profiles p JOIN profile_inputs i USING(appid) WHERE p.appid=?', (app,)).fetchone()
            if prior is not None and prior[0] == signature:
                counts['unchanged_games'] += 1
            else:
                try:
                    # Reread after obtaining the SQLite write lock, so concurrent
                    # imports/repacking cannot resurrect an outdated profile.
                    db.execute('BEGIN IMMEDIATE')
                    rows, total_pages, signature = available_inputs(db, app)
                    if rows:
                        dimension = rows[0]['dimension']
                        summed = np.zeros(dimension, dtype=np.float64)
                        total = 0
                        for p in rows:
                            if p['dimension'] != dimension:
                                raise ValueError('Embedding dimensions differ')
                            saved = db.execute('SELECT vector FROM vectors WHERE document_sha=?', (p['document_sha'],)).fetchone()
                            v = check_vectors(saved[0], dimension, p['sha']).astype(np.float64)
                            summed += p['tokens'] * v / np.linalg.norm(v)
                            total += p['tokens']
                        if total <= 0 or not np.isfinite(summed).all() or np.linalg.norm(summed) <= 0:
                            raise ValueError('Invalid game profile')
                        vector = (summed / np.linalg.norm(summed)).astype('<f4')
                        blob = vector.tobytes()
                        db.execute('INSERT INTO profiles VALUES (?,?,?,?) ON CONFLICT(appid) DO UPDATE SET dimension=excluded.dimension,vector=excluded.vector,sha=excluded.sha',
                                   (app, len(vector), blob, digest(blob)))
                        db.execute('INSERT OR REPLACE INTO profile_inputs VALUES (?,?,?,?,?)',
                                   (app, signature, len(rows), total_pages, total))
                        counts['updated_games'] += 1
                    else:
                        db.execute('DELETE FROM profile_inputs WHERE appid=?', (app,))
                        db.execute('DELETE FROM profiles WHERE appid=?', (app,))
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
        if not db.execute('SELECT 1 FROM pages p JOIN vectors v ON v.document_sha=p.document_sha LIMIT 1').fetchone():
            with stage(db, run, 'pooling'):
                pool_games(db, run)
                print('No embedded page inputs currently available')
            return
        pin(db, 'pooling_config', {'version': 1, 'weight': 'source tokens per page',
            'normalization': 'unit pages, weighted sum, unit game', 'embedding': meta(db, 'embedding_config')})
        with stage(db, run, 'pooling'):
            print(pool_games(db, run))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    run(p.parse_args())
