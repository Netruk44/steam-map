#!/usr/bin/env python3
"""Uniform catalogue-wide source sample, including pending reviews; no inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from tqdm import tqdm
from common import connect, digest, file_sha, meta, save, writer


def prepare(args):
    if args.output.exists():raise ValueError('Use a new output directory')
    excluded = set()
    for path in args.exclude_panel:
        excluded.update(c['id'] for c in json.loads(path.read_text())['cases'])
    with writer(args.run), connect(args.run, readonly=True) as db:
        for key in excluded:
            if db.execute('SELECT 1 FROM primary_reviews WHERE id=?', (key,)).fetchone() is None:
                raise ValueError('An excluded source is no longer primary: '+key)
        count = db.execute('SELECT COUNT(*) FROM primary_reviews').fetchone()[0]
        available = count-len(excluded)
        if available < args.reviews:raise ValueError('Not enough primary reviews')
        draws = random.Random(args.seed).sample(range(available), args.reviews)
        wanted = set(draws);chosen = {};eligible = 0
        with tqdm(total=count, desc='Sample catalogue IDs', smoothing=0) as bar:
            for scanned, row in enumerate(db.execute('SELECT id FROM primary_reviews ORDER BY id'), 1):
                key = row['id']
                if key not in excluded:
                    if eligible in wanted:
                        case = dict(db.execute('SELECT * FROM primary_reviews WHERE id=?', (key,)).fetchone())
                        if digest(case['text']) != case['sha']:raise ValueError('Source checksum mismatch')
                        case['groups'] = ['uniform'];chosen[eligible] = case
                    eligible += 1
                if scanned % 4096 == 0:bar.update(scanned-bar.n)
            bar.update(count-bar.n)
        if eligible != available or len(chosen) != args.reviews:raise ValueError('Catalogue membership changed during sampling')
        outcomes = Counter()
        for case in chosen.values():
            row=db.execute('SELECT outcome FROM segments WHERE review_id=?',(case['id'],)).fetchone()
            outcomes[row['outcome'] if row else 'pending'] += 1
        args.output.mkdir(parents=True)
        record = {'kind': 'catalogue_wide_worker_confirmation', 'seed': args.seed,
                  'primary_population': count, 'sampling_population_after_exclusion': available,
                  'completed_reviews_only': False, 'source_revision': meta(db, 'source_revision'),
                  'prior_segmentation_outcomes': dict(outcomes),
                  'excluded_sources': len(excluded), 'sample_positions': draws,
                  'excluded_panel_sha256': {str(p): file_sha(p) for p in args.exclude_panel},
                  'implementation_sha256': file_sha(__file__), 'model_weights_loaded': False,
                  'cases': [chosen[position] for position in draws]}
        save(args.output/'panel.json', record)
        print(json.dumps({'population': count, 'reviews': len(chosen), 'excluded': len(excluded)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    p.add_argument('--exclude-panel', type=Path, action='append', default=[])
    p.add_argument('--reviews', type=int, default=512);p.add_argument('--seed', type=int, default=3)
    a=p.parse_args()
    if a.reviews < 1:p.error('Positive sample size required')
    prepare(a)
