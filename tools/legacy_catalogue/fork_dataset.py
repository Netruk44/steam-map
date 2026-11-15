#!/usr/bin/env python3
"""Fork frozen sources/segmentations without copying or reusing derived pages."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shared.entrypoints import bootstrap
bootstrap(__file__)
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
from tqdm import tqdm
from common import SCHEMA, SOURCE_SCHEMA, QUARANTINE_SCHEMA, connect, dumps, file_sha, meta, put, writer


def fork(source, output, through='segmentation'):
    source, output = source.resolve(), output.resolve()
    if source == output or (output / 'pipeline.sqlite3').exists():
        raise ValueError('Use a new output directory')
    with writer(output, 'fork'), connect(source, readonly=True) as old:
        shutil.copytree(source / 'assets', output / 'assets', ignore=shutil.ignore_patterns('__pycache__', '.hf-cache'))
        db = sqlite3.connect(output / 'pipeline.sqlite3', uri=True)
        db.executescript(SCHEMA + SOURCE_SCHEMA + QUARANTINE_SCHEMA)
        db.execute('ATTACH DATABASE ? AS prior', ((source / 'pipeline.sqlite3').as_uri() + '?mode=ro',))
        db.execute('BEGIN')
        existing = {r[0] for r in db.execute("SELECT name FROM prior.sqlite_master WHERE type='table'")}
        tables = [t for t in ['source_imports', 'quarantine_batches', 'review_quarantine', 'games', 'reviews', 'review_history', 'input_policies', 'review_input_checks', 'review_input_transforms','review_input_allow','review_compression_checks','review_token_density_checks'] if t in existing] + (['attempts', 'segments', 'resolved'] if through == 'segmentation' else [])
        for name in tqdm(tables, desc='Fork source tables', smoothing=0):
            columns = [r[1] for r in db.execute(f'PRAGMA prior.table_info({name})')]
            joined = ','.join(columns)
            db.execute(f'INSERT INTO {name}({joined}) SELECT {joined} FROM prior.{name}')
        keys = ['assets', 'snapshot', 'original_snapshot', 'snapshot_status', 'schema_version', 'source_scope', 'source_revision',
                'source_sync_status', 'source_sync_summary', 'latest_source_path','quarantine_revision','quarantine_last_batch','input_policy','inputs_status','inputs_counts',
                'compression_policy','compression_inputs_status','compression_inputs_counts',
                'token_density_policy','token_density_inputs_status','token_density_inputs_counts']
        if through == 'segmentation':
            keys += ['segmentation_config', 'segmentation_status', 'segmentation_counts', 'resolve_config', 'resolve_status',
                     'segmentation_execution_history', 'resolve_execution_history']
        for name in keys:
            row = db.execute('SELECT value FROM prior.meta WHERE key=?', (name,)).fetchone()
            value = json.loads(row[0]) if row else None
            if value is not None:
                put(db, name, value)
        put(db, 'fork', {'source': str(source), 'through': through})
        db.commit()
        db.close()
    print('Fork ready:', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--through', choices=['snapshot', 'segmentation'], default='segmentation')
    a = p.parse_args()
    fork(a.from_run, a.output, a.through)
