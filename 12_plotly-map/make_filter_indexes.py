#!/usr/bin/env python3
"""Build lazy category indexes from exported game details (or the source SQLite DB)."""
import argparse
import gzip
import hashlib
import json
import re
import sqlite3
from pathlib import Path


def release_fields(data):
    raw = data.get('release_date')
    date = raw.get('date', '') if isinstance(raw, dict) else raw
    upcoming = raw.get('coming_soon') if isinstance(raw, dict) else data.get('coming_soon')
    match = re.search(r'\b(19\d{2}|20\d{2}|21\d{2})\b', str(date or ''))
    year = int(match.group(1)) if match else None
    status = 'upcoming' if upcoming is True or re.search(r'coming soon|to be announced|\btba\b', str(date), re.I) else 'released' if upcoming is False else 'unknown'
    return [year, status]


def build_indexes(records):
    years, platforms, tags = {}, {}, {}
    for appid, data in records:
        appid = str(appid)
        years[appid] = release_fields(data)
        raw = data.get('platforms')
        if isinstance(raw, dict):
            platforms[appid] = sum(bit for name, bit in [('windows', 1), ('mac', 2), ('linux', 4)] if raw.get(name)) if raw else None
        elif isinstance(raw, list):
            platforms[appid] = sum(bit for name, bit in [('windows', 1), ('mac', 2), ('linux', 4)] if name in raw) if raw and 'unknown' not in raw else None
        else:
            platforms[appid] = None
        for tag in set(data.get('tags') or []):
            if isinstance(tag, str) and tag.strip():
                tags.setdefault(tag.strip(), set()).add(int(appid))
    return {
        'years': {'version': 1, 'kind': 'years', 'values': years},
        'platforms': {'version': 1, 'kind': 'platforms', 'values': platforms},
        'tags': {'version': 1, 'kind': 'tags', 'tags': [[str(i), name, sorted(apps)] for i, (name, apps) in enumerate(sorted(tags.items(), key=lambda pair: pair[0].casefold()))]}
    }


def exported_records(directory):
    shared = json.loads((directory / 'shared.json').read_text())
    for appid in sorted(shared, key=int):
        path = directory / appid[0] / appid[:2] / (appid + '.json')
        if path.exists():
            yield appid, json.loads(path.read_text())
        else:
            yield appid, {}


def database_records(path):
    with sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True) as conn:
        tags = {}
        for appid, name in conn.execute('SELECT at.appid, t.name FROM app_tags at JOIN tags t ON t.tagid=at.tagid'):
            tags.setdefault(appid, []).append(name)
        for appid, raw in conn.execute('SELECT appid, datajson FROM appdetails ORDER BY appid'):
            data = json.loads(raw or '{}')
            data['tags'] = tags.get(appid, [])
            yield appid, data


def write_indexes(indexes, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'version': 1, 'categories': {}}
    try:
        import brotli
    except ImportError:
        brotli = None
    for kind, payload in indexes.items():
        raw = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode()
        filename = f'filter-{kind}.{hashlib.sha256(raw).hexdigest()[:12]}.json'
        (output / filename).write_bytes(raw)
        compressed = gzip.compress(raw, compresslevel=9, mtime=0)
        (output / (filename + '.gz')).write_bytes(compressed)
        sizes = {'raw': len(raw), 'gzip': len(compressed)}
        if brotli:
            br = brotli.compress(raw, quality=9)
            (output / (filename + '.br')).write_bytes(br)
            sizes['brotli'] = len(br)
        manifest['categories'][kind] = {'url': filename, 'bytes': sizes}
        print(f'{kind}: {sizes}')
    # Write last so the manifest only points to completed files.
    (output / 'manifest.json').write_text(json.dumps(manifest, separators=(',', ':')))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--db', type=Path, help='Optional canonical source DB; preserves coming_soon metadata')
    parser.add_argument('--output', type=Path, help='Defaults to DATA_DIR/filters')
    args = parser.parse_args()
    records = database_records(args.db) if args.db else exported_records(args.data_dir)
    write_indexes(build_indexes(records), args.output or args.data_dir / 'filters')


if __name__ == '__main__':
    main()
