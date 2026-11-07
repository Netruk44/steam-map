#!/usr/bin/env python3
"""Apply human decisions and invalidate changed game pages: JSONL {id,offsets,reason}."""
import argparse
import json
from pathlib import Path
import sys
from tqdm import tqdm
from common import connect, dumps, invalidate_selection, file_sha, put, writer


def apply(run, path):
    run = run.resolve()
    with writer(run, 'overrides'), connect(run) as db:
        sys.path.insert(0, str(run / 'assets/vendor'))
        from llm_constraints import candidates, reconstruct
        checksum = file_sha(path)
        seen = set()
        try:
            db.execute('BEGIN IMMEDIATE')
            for line in tqdm(path.open(), desc='Apply reviewed boundaries', smoothing=0):
                row = json.loads(line)
                if row['id'] in seen or not row.get('reason', '').strip():
                    raise ValueError('Duplicate review or missing reason')
                seen.add(row['id'])
                source = db.execute('SELECT text FROM reviews WHERE id=?', (row['id'],)).fetchone()
                if source is None:
                    raise ValueError('Unknown review ID')
                offsets = row['offsets']
                allowed = {c['offset'] for c in candidates(source[0], 'punctuation-lines')}
                if offsets != sorted(set(offsets)) or any(type(n) is not int or n not in allowed for n in offsets):
                    raise ValueError('Invalid candidate offsets')
                reconstruct(source[0], offsets)
                prior = db.execute('SELECT data FROM segments WHERE review_id=?', (row['id'],)).fetchone()
                data = {'reason': row['reason'], 'override_file_sha256': checksum, 'previous': json.loads(prior[0]) if prior else None}
                invalidate_selection(db, row['id'], offsets)
                db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)', (row['id'], dumps(offsets), 'accepted', 'manual:' + checksum, dumps(data)))
            put(db, 'segmentation_counts', dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome')))
            db.commit()
        except BaseException:
            db.rollback()
            raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--jsonl', type=Path, required=True)
    a = p.parse_args()
    apply(a.run, a.jsonl)
