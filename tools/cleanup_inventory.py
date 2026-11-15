#!/usr/bin/env python3
"""Explicit, read-only cleanup baseline; never discovers or opens upstream DBs."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.storage.paths import connect_readonly, validate_destination


def inventory(path, *, count_rows=False):
    path = validate_destination(path)  # Even read-only inventories exclude __source.
    result = {'path': str(path), 'bytes': path.stat().st_size, 'schema': [], 'rows': {}, 'metadata': {}}
    with closing(connect_readonly(path)) as db:
        db.execute('BEGIN')
        result['schema'] = [dict(r) for r in db.execute(
            "SELECT name,type,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name")]
        tables = [r['name'] for r in result['schema'] if r['type'] == 'table']
        if count_rows:
            for table in tables:
                quoted = '"' + table.replace('"', '""') + '"'
                result['rows'][table] = db.execute('SELECT COUNT(*) FROM ' + quoted).fetchone()[0]
                print(f'{path.name}: {table}: {result["rows"][table]} rows', file=sys.stderr, flush=True)
        if 'meta' in tables:
            result['metadata'] = {r[0]: json.loads(r[1]) for r in db.execute('SELECT key,value FROM meta')}
        db.rollback()
    assets = result['metadata'].get('assets', {})
    result['assets'] = {}
    for name, expected in assets.items():
        asset = path.parent / 'assets' / name
        h = hashlib.sha256()
        with asset.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024**2), b''):
                h.update(block)
        result['assets'][name] = {'expected': expected, 'actual': h.hexdigest(), 'bytes': asset.stat().st_size}
        if h.hexdigest() != expected:
            raise ValueError('Frozen asset mismatch: ' + name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count-rows', action='store_true')
    args = parser.parse_args()
    output = validate_destination(args.output)
    # Validate all inputs before doing any potentially lengthy work.
    for path in args.db:
        validate_destination(path)
        validate_destination(output,upstream=path)
    report = {'generated_unix': time.time(), 'read_only': True, 'datasets': [
        inventory(path, count_rows=args.count_rows) for path in args.db]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
