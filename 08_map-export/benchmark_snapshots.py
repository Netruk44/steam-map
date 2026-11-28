#!/usr/bin/env python3
"""Compare snapshot preparation methods on a version 2 projection batch, without UMAP."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parent / 'lib'),
                str(Path(__file__).resolve().parents[1] / 'shared/pipeline'),
                str(Path(__file__).resolve().parents[1])]
from export_map import prepare_batch_snapshots, projection_definition
from shared.storage.paths import validate_destination
from shared.storage.runtime import bind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--snapshot-workers', type=int, default=2)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--methods', nargs='+', choices=['threaded', 'single-pass'],
                        default=['threaded', 'single-pass'])
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    if settings.get('version') != 2 or not settings.get('runs') or args.snapshot_workers < 1:
        parser.error('A nonempty version 2 batch and a positive worker count are required')
    scratch = validate_destination(args.scratch, upstream=args.db) if args.scratch else None
    results, reference = [], None
    with bind(args.db, prepare=False) as work:
        for method in args.methods:
            with TemporaryDirectory(prefix='map-snapshot-benchmark-', dir=scratch) as directory:
                leaders = {}
                for run in settings['runs']:
                    child = SimpleNamespace(**{**settings.get('defaults', {}), **run})
                    definition = projection_definition(child)
                    if 'id' not in run:
                        parser.error('All benchmark runs must have an id')
                    key = (definition['review_weight'], definition['store_weight'])
                    if key in leaders:
                        continue
                    child.output = Path(directory) / definition['id']
                    child.output.mkdir(exist_ok=False)
                    child.run = work
                    leaders[key] = child
                start = perf_counter()
                snapshots = prepare_batch_snapshots(leaders, args.snapshot_workers, method)
                elapsed = perf_counter() - start
                fingerprints = {}
                for key, (_, _, (snapshot, provenance, _, _)) in snapshots.items():
                    fingerprints[str(key)] = {'games': len(snapshot['appids']), 'sha256': snapshot['profiles_sha256'],
                                              'coverage': snapshot['coverage'], 'source_revision': provenance['source_revision']}
                result = {'method': method, 'seconds': round(elapsed, 3), 'weights': fingerprints}
                if reference is not None:
                    result['matches_first_method'] = fingerprints == reference
                else:
                    reference = fingerprints
                results.append(result)
                print(json.dumps(result), flush=True)
                del snapshots
    if len(results) > 1:
        print(json.dumps({'speedup_first_over_last': results[0]['seconds'] / results[-1]['seconds']}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
