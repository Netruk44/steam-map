#!/usr/bin/env python3
"""Remove cached vectors with no current page references; keep SQLite space reusable."""
import argparse
from contextlib import closing
from pathlib import Path

from tqdm import tqdm
from common import connect, dumps, put, stage, writer, Progress, table_exists
from shared.embedding_contract import PAGE_BANKS


def candidates(db, after, limit, source='reviews'):
    # Find keys using the covering index before reading BLOB lengths. No vector
    # bytes are transferred to Python, and no read snapshot survives this batch.
    pages, vectors, _, _, _ = PAGE_BANKS[source]
    return db.execute(f'''SELECT q.document_sha,length(v.vector) FROM
      (SELECT v.document_sha FROM {vectors} v WHERE v.document_sha>?
       AND NOT EXISTS(SELECT 1 FROM {pages} p WHERE p.document_sha=v.document_sha)
       ORDER BY v.document_sha LIMIT ?) q
      JOIN {vectors} v ON v.document_sha=q.document_sha ORDER BY q.document_sha''',
      (after, limit)).fetchall()


def delete_candidates(db, rows, counts, source='reviews'):
    """Page references can change after selection; check again under the writer lock."""
    updated = dict(counts)
    try:
        db.execute('BEGIN IMMEDIATE')
        pages, vectors, _, _, _ = PAGE_BANKS[source]
        for key, size in rows:
            deleted = db.execute(f'''DELETE FROM {vectors} WHERE document_sha=?
              AND NOT EXISTS(SELECT 1 FROM {pages} p WHERE p.document_sha={vectors}.document_sha)''',
              (key,)).rowcount
            updated['deleted_vectors'] += deleted
            updated['deleted_payload_bytes'] += deleted * size
        updated['batches'] += 1
        put(db, 'vector_cleanup_counts', updated)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return updated


def prune_unused_vectors(db, run, batch_size=500, source='reviews'):
    if batch_size < 1:
        raise ValueError('Cleanup batch size must be positive')
    if db.in_transaction:
        raise ValueError('Commit pending work before vector cleanup')
    counts = {'deleted_vectors': 0, 'deleted_payload_bytes': 0, 'batches': 0}
    after = ''
    progress = Progress(run, 'vector_cleanup')
    with tqdm(desc=f'Remove unused {source} vectors', unit='vectors', smoothing=0) as bar:
        while True:
            rows = candidates(db, after, batch_size, source)
            if not rows:
                break
            after = rows[-1][0]
            updated = delete_candidates(db, rows, counts, source)
            bar.update(updated['deleted_vectors'] - counts['deleted_vectors'])
            counts = updated
            progress.update(bar, **counts)
        put(db, 'vector_cleanup_counts', counts)
        db.commit()
        progress.update(bar, **counts)
    return counts


def cleanup(run, db=None, batch_size=500, sources=('reviews', 'store')):
    """Normal packing hook and standalone maintenance entry point; no model loads."""
    with writer(run, 'vector-cleanup'):
        if db is None:
            with closing(connect(run)) as connection:
                return _cleanup(connection, run, batch_size, sources)
        return _cleanup(db, run, batch_size, sources)


def _cleanup(db, run, batch_size, sources):
    with stage(db, run, 'vector_cleanup'):
        result = {'deleted_vectors': 0, 'deleted_payload_bytes': 0, 'batches': 0}
        for source in sources:
            if table_exists(db, PAGE_BANKS[source][1]):
                counts = prune_unused_vectors(db, run, batch_size, source)
                for key in result:
                    result[key] += counts[key]
        put(db, 'vector_cleanup_counts', result)
    print('Unused-vector cleanup: ' + dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=500)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Cleanup batch size must be positive')
    cleanup(args.run.resolve(), batch_size=args.batch_size)
