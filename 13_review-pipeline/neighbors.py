#!/usr/bin/env python3
"""Inspect original-space cosine neighbors before interpreting a projected map."""
import argparse
import heapq
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from common import GAME_PREDICATE, connect, check_vectors


def neighbors(run, appid, count):
    with connect(run, readonly=True) as db:
        db.execute('BEGIN')
        row = db.execute(f'SELECT p.* FROM profiles p JOIN games g USING(appid) WHERE p.appid=? AND {GAME_PREDICATE}', (appid,)).fetchone()
        if row is None:
            raise ValueError('This app has no eligible pooled game profile (type/content exclusions apply)')
        anchor = check_vectors(row['vector'], row['dimension'], row['sha']).astype(np.float64)
        anchor /= np.linalg.norm(anchor)
        n = db.execute(f'SELECT COUNT(*) FROM profiles p JOIN games g USING(appid) WHERE p.appid!=? AND {GAME_PREDICATE}', (appid,)).fetchone()[0]
        best = []
        for r in tqdm(db.execute(f'SELECT p.*,g.label FROM profiles p JOIN games g USING(appid) WHERE p.appid!=? AND {GAME_PREDICATE} ORDER BY appid', (appid,)), total=n, desc='Original-space neighbors', smoothing=0):
            v = check_vectors(r['vector'], r['dimension'], r['sha']).astype(np.float64)
            score = float(np.dot(anchor, v) / np.linalg.norm(v))
            entry = (score, -r['appid'], r['label'])
            if len(best) < count:
                heapq.heappush(best, entry)
            elif entry > best[0]:
                heapq.heapreplace(best, entry)
        result = [{'appid': -app, 'label': label, 'cosine': score} for score, app, label in sorted(best, reverse=True)]
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--appid', type=int, required=True)
    p.add_argument('--top', type=int, default=10)
    a = p.parse_args()
    if a.top < 1:
        p.error('top must be positive')
    neighbors(a.run, a.appid, a.top)
