#!/usr/bin/env python3
"""Read portable result directories without importing any model libraries."""
import argparse
import json
from pathlib import Path


def compare(paths):
    summaries = []
    for path in paths:
        files = [path] if path.is_file() else sorted(path.rglob('summary.json'))
        for file in files:
            row = json.loads(file.read_bytes())
            if row.get('kind') in ['segmentation', 'embedding']:
                summaries.append((file, row))
    print('| Result | Stage | Status | Items/s | Mean s/item | Failures | Reference agreement |')
    print('|---|---|---|---:|---:|---:|---|')
    baselines = {}
    for path, row in summaries:
        rate = row.get('successful_items_per_second_wall')
        mean = row.get('mean_success_seconds_per_item')
        quality = row.get('exact_reference_boundary_fraction') if row['kind'] == 'segmentation' else row.get('minimum_reference_cosine')
        print(f'| {path.parent} | {row["kind"]} | {row["status"]} | {rate:.4f} | {mean:.4f} | {row["failed_items"]} | {quality:.5f} |'
              if rate is not None and mean is not None and quality is not None else
              f'| {path.parent} | {row["kind"]} | {row["status"]} | — | — | — | — |')
        key = row['kind']
        if key in baselines:
            reference_path, reference = baselines[key]
            matched = (row['manifest_sha256'] == reference['manifest_sha256'] and
                       row.get('selected_ids') == reference.get('selected_ids') and
                       row['arguments'].get('panel') == reference['arguments'].get('panel') and
                       row['arguments'].get('repeats') == reference['arguments'].get('repeats'))
            if not matched:
                print(f'\nUnmatched workload: {path} versus {reference_path}; do not treat their rate ratio as a matched comparison.\n')
            elif rate and reference.get('successful_items_per_second_wall') and row.get('failed_items') == reference.get('failed_items') == 0:
                ratio = rate / reference['successful_items_per_second_wall']
                print(f'\nMatched {key} workload: {path.parent} is {ratio:.2f}× the throughput of {reference_path.parent}. Backend/quantization/dtype/batch differences remain part of this comparison.\n')
        else:
            baselines[key] = (path, row)
    print('\nReference agreement: segmentation = fraction of reviews with exactly matching boundaries; embedding = minimum page-vector cosine. Neither is a human relevance/accuracy score.')
    return summaries


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='+', type=Path)
    args = p.parse_args()
    if not compare(args.paths):
        p.error('No benchmark summary files found')
