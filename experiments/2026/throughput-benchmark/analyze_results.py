#!/usr/bin/env python3
"""Audit three completed runs and compare timings, boundaries and page vectors."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))
from llm_constraints import candidates, ids_to_offsets, reconstruct


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_packages(packages):
    return {re.sub(r'[-_.]+', '-', name).lower(): version for name, version in packages.items()}


def load(base):
    result = {}
    for stage in ['segmentation', 'embedding']:
        summary = read(base / stage / 'summary.json')
        measured = [r for r in rows(base / stage / 'items.jsonl') if r['phase'] == 'measured']
        assert summary['status'] == 'complete' and summary['failed_items'] == 0
        assert summary['arguments']['repeats'] == 1
        assert summary['successful_items'] == 512
        assert len(measured) == 512
        result[stage] = {'summary': summary, 'rows': measured}
    with np.load(base / 'embedding/vectors.npz', allow_pickle=False) as archive:
        result['vectors'] = {str(k): v for k, v in zip(archive['ids'], archive['vectors'])}
    return result


def boundaries(a, b, ids):
    changed, overlap, count_a, count_b, jaccards = [], 0, 0, 0, []
    for key in ids:
        aa, bb = set(a[key]['boundary_offsets']), set(b[key]['boundary_offsets'])
        if aa != bb:
            changed.append(key)
        overlap += len(aa & bb)
        count_a += len(aa)
        count_b += len(bb)
        jaccards.append(len(aa & bb) / len(aa | bb) if aa | bb else 1.)
    return {'changed_reviews': len(changed), 'changed_ids': changed,
            'exact_reviews': len(ids) - len(changed),
            'exact_fraction': 1 - len(changed) / len(ids),
            'boundaries_a': count_a, 'boundaries_b': count_b,
            'mean_review_boundary_jaccard': statistics.mean(jaccards),
            'micro_boundary_f1': 2 * overlap / (count_a + count_b) if count_a + count_b else 1.}


def analyze(bases, output):
    runs = {name: load(base) for name, base in bases.items()}
    sources = {r['id']: r for r in rows(ROOT / 'data/reviews.jsonl')}
    pages = {r['id']: r for r in rows(ROOT / 'data/pages.jsonl')}
    segment_rows = {name: {r['id']: r for r in run['segmentation']['rows']} for name, run in runs.items()}
    ids = runs['mac']['segmentation']['summary']['selected_ids']
    page_ids = runs['mac']['embedding']['summary']['selected_ids']
    assert len(ids) == len(set(ids)) == len(page_ids) == len(set(page_ids)) == 512
    for name, run in runs.items():
        assert run['segmentation']['summary']['selected_ids'] == ids
        assert list(segment_rows[name]) == ids
        assert run['embedding']['summary']['selected_ids'] == page_ids
        assert set(run['vectors']) == set(page_ids)
        for key in ids:
            row, source = segment_rows[name][key], sources[key]
            assert row['status'] == 'complete' and source['role'] == 'primary'
            assert row['source_text_sha256'] == source['text_sha256']
            assert row['input_tokens'] == segment_rows['mac'][key]['input_tokens']
            assert row['source_bytes_preserved']
            assert ids_to_offsets(row['raw_response'], candidates(source['text'], 'punctuation-lines')) == row['boundary_offsets']
            assert ''.join(c['text'] for c in reconstruct(source['text'], row['boundary_offsets'])) == source['text']
        for index, row in enumerate(run['embedding']['rows']):
            assert row['ids'] == [page_ids[index]] and row['items'] == 1
            assert row['input_tokens'] == pages[page_ids[index]]['input_tokens']
        for key in ['max_output_tokens', 'limit', 'warmup', 'repeats', 'panel']:
            assert run['segmentation']['summary']['arguments'][key] == runs['mac']['segmentation']['summary']['arguments'][key]
        for key in ['dtype', 'batch_size', 'limit', 'warmup', 'repeats']:
            assert run['embedding']['summary']['arguments'][key] == runs['mac']['embedding']['summary']['arguments'][key]
        assert run['embedding']['summary']['model']['asset_sha256'] == runs['mac']['embedding']['summary']['model']['asset_sha256']
        if name != 'mac':
            assert run['segmentation']['summary']['model']['asset_sha256'] == runs['unoptimized']['segmentation']['summary']['model']['asset_sha256']
        assert all(np.isfinite(v).all() and v.shape == (2560,) for v in run['vectors'].values())
    assert all(segment_rows['mac'][key]['boundary_offsets'] == sources[key]['reference_boundary_offsets'] for key in ids)
    assert runs['optimized']['segmentation']['summary']['backend']['linear_attention_kernels']['all_optimized']
    for package in ['torch', 'transformers', 'tokenizers', 'bitsandbytes', 'accelerate', 'numpy']:
        assert runs['unoptimized']['segmentation']['summary']['environment']['packages'][package] == runs['optimized']['segmentation']['summary']['environment']['packages'][package]

    rates = {name: {stage: run[stage]['summary']['successful_items_per_second_wall'] for stage in ['segmentation', 'embedding']}
             for name, run in runs.items()}
    boundary_pairs = {a + '_vs_' + b: boundaries(segment_rows[a], segment_rows[b], ids)
                      for a, b in [('mac', 'unoptimized'), ('mac', 'optimized'), ('unoptimized', 'optimized')]}
    vector_pairs = {}
    for a, b in [('mac', 'unoptimized'), ('mac', 'optimized'), ('unoptimized', 'optimized')]:
        x = np.stack([runs[a]['vectors'][key] for key in page_ids]).astype(np.float64)
        y = np.stack([runs[b]['vectors'][key] for key in page_ids]).astype(np.float64)
        cosine = (x * y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        vector_pairs[a + '_vs_' + b] = {'minimum_cosine': float(cosine.min()), 'mean_cosine': float(cosine.mean()),
                                       'maximum_component_difference': float(np.abs(x - y).max()),
                                       'exact_values_equal': bool(np.array_equal(x, y))}
    bands = {}
    for band in ['32', '128', '512', '2048']:
        group = [key for key in ids if segment_rows['mac'][key]['source_token_band_upper'] == band]
        bands[band] = {'reviews': len(group), **{name: {'mean_seconds': statistics.mean(segment_rows[name][k]['seconds'] for k in group),
                         'median_seconds': statistics.median(segment_rows[name][k]['seconds'] for k in group)} for name in runs}}
    changed = boundary_pairs['unoptimized_vs_optimized']['changed_ids']
    spikes = sorted(ids, key=lambda key: segment_rows['optimized'][key]['seconds'] - segment_rows['unoptimized'][key]['seconds'], reverse=True)[:2]
    software_drift = {}
    for stage in ['segmentation', 'embedding']:
        a = normalized_packages(runs['unoptimized'][stage]['summary']['environment']['installed_packages'])
        b = normalized_packages(runs['optimized'][stage]['summary']['environment']['installed_packages'])
        software_drift[stage] = {k: {'unoptimized': a.get(k), 'optimized': b.get(k)} for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}
    reviews, projected_pages = 4_896_384, 1_210_999
    projection = {name: {'segmentation_days': reviews / rate['segmentation'] / 86400,
                         'embedding_days': projected_pages / rate['embedding'] / 86400,
                         'total_days': (reviews / rate['segmentation'] + projected_pages / rate['embedding']) / 86400}
                  for name, rate in rates.items()}
    metrics = {
        'scope': 'One measured pass, 512 primary reviews from the fixed 63-game bank and 512 fixed snippet pages; no GPU inference launched by this analysis.',
        'audit': {'matched_review_membership_order_text_hashes_and_input_token_counts': True,
                  'matched_page_membership_order_input_token_counts_and_embedding_model_assets': True,
                  'source_reconstruction_and_candidate_boundaries_replayed': True,
                  'optimized_dispatch_recorded_and_successful_inference': True,
                  'manifest_hashes': {name: run['segmentation']['summary']['manifest_sha256'] for name, run in runs.items()},
                  'manifest_note': 'Package manifests differ after compatibility/metadata fixes. This analysis audits saved row identities/settings directly; it does not assert identical package code or embedding dependency environments.'},
        'rates_items_per_second_wall': rates,
        'speedup_vs_mac': {name: {stage: rate / rates['mac'][stage] for stage, rate in value.items()} for name, value in rates.items()},
        'optimized_vs_unoptimized': {stage: rates['optimized'][stage] / rates['unoptimized'][stage] for stage in rates['mac']},
        'boundary_pairs': boundary_pairs, 'vector_pairs': vector_pairs,
        'total_sections': {name: sum(r['sections'] for r in group.values()) for name, group in segment_rows.items()},
        'unsplit_reviews': {name: sum(r['sections'] == 1 for r in group.values()) for name, group in segment_rows.items()},
        'reference_transition_counts': {f'{a}_to_{b}': sum((segment_rows['unoptimized'][key]['boundary_offsets'] == segment_rows['mac'][key]['boundary_offsets']) == a and
                  (segment_rows['optimized'][key]['boundary_offsets'] == segment_rows['mac'][key]['boundary_offsets']) == b for key in ids) for a in [False, True] for b in [False, True]},
        'source_token_bands': bands,
        'largest_timing_increases': [{'id': key, 'title': sources[key]['title'], 'source_tokens': segment_rows['mac'][key]['source_tokens'],
            'unoptimized_seconds': segment_rows['unoptimized'][key]['seconds'], 'optimized_seconds': segment_rows['optimized'][key]['seconds'],
            'same_boundaries': segment_rows['unoptimized'][key]['boundary_offsets'] == segment_rows['optimized'][key]['boundary_offsets']} for key in spikes],
        'software_changes_between_cuda_runs': software_drift,
        'projection': {'reviews_from_scratch': reviews, 'estimated_pages': projected_pages, 'days': projection,
            'caveats': 'Arithmetic extrapolation, not a wall-time guarantee. No cache credits. Source game/language/length distribution differs from full catalog; page count still projected from characters. Excludes extraction, paging, transfer, startup, storage, map fitting and export. CUDA quantization differs from MLX and must be treated as its own segmentation recipe.'},
        'source_artifact_sha256': {str(base / stage / filename): digest(base / stage / filename) for base in bases.values()
                                  for stage in ['segmentation', 'embedding'] for filename in ['summary.json', 'items.jsonl']}}
    # These two derived files can be regenerated without touching source runs.
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + '\n')
    with (output / 'kernel-boundary-changes.jsonl').open('w') as out:
        for key in changed:
            out.write(json.dumps({'id': key, 'title': sources[key]['title'], 'text': sources[key]['text'],
                'boundaries': {name: segment_rows[name][key]['boundary_offsets'] for name in runs}}, ensure_ascii=False) + '\n')
    print(json.dumps({'rates': rates, 'speedups_vs_mac': metrics['speedup_vs_mac'],
                      'optimized_vs_unoptimized': metrics['optimized_vs_unoptimized'], 'projection_days': projection}, indent=2))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mac', type=Path, required=True)
    parser.add_argument('--unoptimized', type=Path, required=True)
    parser.add_argument('--optimized', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze({name: getattr(args, name).resolve() for name in ['mac', 'unoptimized', 'optimized']}, args.output.resolve())
