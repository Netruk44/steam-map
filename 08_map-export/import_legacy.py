#!/usr/bin/env python3
"""Import the saved Qwen3 4B maps without changing their coordinates."""
import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

sys.path[:0] = [str(Path(__file__).resolve().parent / 'lib'), str(Path(__file__).resolve().parents[1])]
from assemble_map import coordinates, read, shard, write
from shared.storage.paths import connect_readonly, validate_destination

MAPS = {
    'tags': 'Description + separate review embeddings',
    'reviewdoc': 'Description + combined review document',
    'desconly': 'Store description only',
    'combined_reviews': 'Combined review document only',
    'separate_reviews': 'Separate review embeddings only',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--db', required=True, type=Path, help='Legacy DB for eligibility and missing metadata')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = validate_destination(args.output, upstream=args.db)
    source = args.data.resolve()
    if output.exists() or output in source.parents or source in output.parents:
        parser.error('Use a new output directory separate from the source data')
    output.parent.mkdir(parents=True, exist_ok=True)

    shared = read(source / 'shared.json')
    entries, ids = [], set()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.legacy-map-') as directory:
        bundle = Path(directory) / 'bundle'
        data = bundle / 'data'
        data.mkdir(parents=True)
        for name, label in MAPS.items():
            filename = f'data_4b_{name}.json'
            appids = coordinates(source / filename)
            ids.update(appids)
            shutil.copyfile(source / filename, data / filename)
            entries.append({'id': name, 'label': f'{label} [{len(appids):,} games]',
                'file': f'data/{filename}', 'notes': 'Original saved Qwen3 4B coordinates.'})
        with closing(connect_readonly(args.db)) as db:
            eligible = {str(row[0]) for row in db.execute("""
                SELECT appid FROM appdetails WHERE type='game'
                AND json_valid(content_descriptors) AND NOT EXISTS(
                    SELECT 1 FROM json_each(content_descriptors) WHERE value IN (3,4,'3','4'))
            """)}
            if ids - eligible:
                raise ValueError(f'{len(ids - eligible)} legacy points fail the game/content eligibility check')
            missing = ids - shared.keys()
            for appid in sorted(missing):
                row = db.execute('SELECT name,total_reviews,review_score FROM gamelist LEFT JOIN appdetails_reviewsummary USING(appid) WHERE appid=?', (appid,)).fetchone()
                if row is None:
                    raise ValueError(f'Cannot recover legacy metadata for {appid}')
                shared[appid] = dict(label=row[0], total_reviews=row[1], review_score=row[2])
        fingerprint = hashlib.sha256()
        for appid in sorted(ids, key=int):
            path = shard(appid)
            dest = data / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            payload = (source / path).read_bytes()
            fingerprint.update(f'{appid}:'.encode() + hashlib.sha256(payload).digest())
            dest.write_bytes(payload)
        shutil.copytree(source / 'filters', data / 'filters')
        write(data / 'shared.json', {appid: shared[appid] for appid in sorted(ids)})
        write(data / 'game-details-fingerprint.json', {'version': 1, 'sha256': fingerprint.hexdigest()})
        write(bundle / 'coordinate-bundle.json', {'version': 1, 'maps': entries})
        bundle.rename(output)
    print(f'Imported {len(entries)} maps and recovered {len(missing)} missing metadata rows in {output}')


if __name__ == '__main__':
    main()
