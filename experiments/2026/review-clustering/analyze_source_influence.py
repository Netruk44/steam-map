#!/usr/bin/env python3
"""Compare cached per-review weighting and source-deletion sensitivity; no inference."""

import argparse
import csv
import html
import itertools
import json
from pathlib import Path
import platform

import numpy as np

import clustering
import neighbors
import pool
import pooling
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


METHODS = ('Equal review', 'Text tokens', 'Capped text tokens')


def weights_for(tokens, cap):
    tokens = np.asarray(tokens, dtype=float)
    if (tokens.ndim != 1 or not len(tokens) or not np.isfinite(tokens).all()
            or np.any(tokens < 0) or np.any(tokens != np.floor(tokens))):
        raise ValueError('Expected finite nonnegative integer source-token counts')
    if type(cap) is not int or cap <= 0:
        raise ValueError('Token cap must be a positive integer')
    return dict(zip(METHODS, (np.ones(len(tokens)), tokens, np.minimum(tokens, cap))))


def weighted_analysis(vectors, weights):
    """Use unit review directions; deletion changes no other review or candidate."""
    vectors = neighbors.unit_vectors(vectors)
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (len(vectors),) or not np.isfinite(weights).all()
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError('Pooling requires nonnegative weights and positive total mass')
    shares = weights / weights.sum()
    total = np.einsum('i,ij->j', shares, vectors, optimize=False)
    direction = pooling.normalize(total, 'Weighted review sum')
    remaining = total - shares[:, None] * vectors
    norms = np.linalg.norm(remaining, axis=1)
    valid = (1 - shares > 1e-12) & (norms > 1e-12)
    deleted = np.zeros_like(remaining)
    deleted[valid] = remaining[valid] / norms[valid, None]
    cosines = np.clip(np.einsum('ij,j->i', deleted, direction, optimize=False), -1, 1)
    # atan2 is stable near zero and does not magnify arccos rounding noise.
    perpendicular = np.linalg.norm(deleted - cosines[:, None] * direction, axis=1)
    angles = np.degrees(np.arctan2(perpendicular, cosines))
    return {'vector': direction, 'shares': shares, 'deleted_vectors': deleted,
            'valid': valid, 'cosines': cosines, 'angles': angles,
            'concentration': {'largest_share': float(shares.max()),
                'top5_share': float(np.sort(shares)[-5:].sum()),
                'effective_weight_count': float(1 / np.sum(shares ** 2)),
                'positive_weight_sources': int(np.count_nonzero(weights))}}


def deletion_record(result, index, review_ids):
    valid = bool(result['valid'][index])
    return {'review_id': review_ids[index], 'weight_share': float(result['shares'][index]),
            'status': 'complete' if valid else 'undefined_remaining_vector',
            'cosine': float(result['cosines'][index]) if valid else None,
            'angle_degrees': float(result['angles'][index]) if valid else None}


def ranked(appids, matrix, query, appid):
    scores = neighbors.cosine_scores(matrix, query)
    order = np.lexsort((appids, -scores))
    return [{'appid': int(appids[i]), 'rank': rank + 1, 'cosine': float(scores[i])}
            for rank, i in enumerate(j for j in order if appids[j] != appid)]


def analyze(args):
    baseline = args.input.expanduser().resolve(strict=True)
    source, frozen = pool.load_inputs(baseline)
    provenance = source.get('generation_sources')
    if not provenance:
        raise ValueError('Requires saved generation sources, including whole-review token counts')
    snapshot_file = pool.input_path(baseline, provenance['file'])
    if sha256_file(snapshot_file) != provenance['file_sha256']:
        raise ValueError('Generation-source checksum mismatch')
    snapshots = json.loads(snapshot_file.read_text())
    if snapshots['recipe']['configuration']['mode'] != 'individual_review_control':
        raise ValueError('Requires individual-review embeddings, not jointly encoded pages')
    if set(snapshots['games']) != {str(game['appid']) for game in frozen['games']}:
        raise ValueError('Generation sources and frozen game membership differ')
    weights_for([1], args.token_cap)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'format_version': 1, 'kind': 'source_influence_analysis', 'status': 'running',
        'started_at': utc_now(), 'input': {'directory': str(baseline),
            'manifest_sha256': sha256_file(baseline/'manifest.json'),
            'cohort_sha256': sha256_file(baseline/'cohort.json'),
            'generation_sources_sha256': sha256_file(snapshot_file)},
        'recipe': snapshots['recipe'], 'configuration': {'token_cap': args.token_cap,
            'formulas': dict(zip(METHODS, ['w_i = 1', 'w_i = T_i', f'w_i = min(T_i, {args.token_cap})'])),
            'review_vector': 'Normalize mean of cached chunks within each original review',
            'game_vector': 'Normalize sum of review unit vectors multiplied by declared weights',
            'tokens': 'Saved whole-source text token counts; excludes template and separators; tokenizer not rerun',
            'deletion': 'Remove exactly one source, renormalize weights; all other review vectors fixed',
            'neighbors': 'Only query vector changes on deletion; full original candidate vectors fixed per method',
            'ties': 'Token count descending, then review ID ascending; neighbor score descending, then app ID ascending',
            'precision': 'Float64 arithmetic from validated float32 cached chunks',
            'access': 'Cached files only; no database access, inference, cleaning or filtering'},
        'software': {'python': platform.python_version(), 'numpy': np.__version__},
        'implementation_sha256': {name: sha256_file(ROOT/name) for name in
            ('analyze_source_influence.py', 'pool.py', 'pooling.py', 'clustering.py', 'neighbors.py')},
        'input_caches': []}
    write_manifest(output, manifest)
    try:
        games, review_rows, computed = [], [], []
        for record, game in zip(source['games'], frozen['games']):
            appid = game['appid']; saved = snapshots['games'][str(appid)]
            reviews = saved['reviews']; ids = game['review_ids']
            if [review['review_id'] for review in reviews] != ids:
                raise ValueError('Saved source review order differs from frozen membership')
            if any(review['text'] is not None and not isinstance(review['text'], str) for review in reviews):
                raise ValueError('Source texts must be strings or null')
            tokens = [review['text_token_count'] for review in reviews]
            weights = weights_for(tokens, args.token_cap)
            chunks, offsets = pool.load_cache(baseline, record, game)
            vectors = clustering.review_vectors(chunks, offsets)
            results = {name: weighted_analysis(vectors, weight) for name, weight in weights.items()}
            largest = min(range(len(ids)), key=lambda i: (-tokens[i], ids[i]))
            shown = {'appid': appid, 'title': saved['variables'].get('app_name', str(appid)),
                'review_count': len(ids), 'whole_review_tokens': int(sum(tokens)),
                'most_token_heavy_review_id': ids[largest], 'methods': {}}
            evidence_indices = set(sorted(range(len(ids)), key=lambda i: (-tokens[i], ids[i]))[:5])
            for name, result in results.items():
                valid_indices = np.flatnonzero(result['valid'])
                influential = min(valid_indices, key=lambda i: (-result['angles'][i], ids[i])) if len(valid_indices) else None
                entry = {'concentration': result['concentration'],
                    'remove_most_token_heavy': deletion_record(result, largest, ids),
                    'most_directionally_influential': deletion_record(result, influential, ids) if influential is not None else None}
                shown['methods'][name] = entry
                if influential is not None: evidence_indices.add(int(influential))
            shown['source_evidence'] = [{'review_id': ids[i], 'text_token_count': tokens[i],
                'text': reviews[i]['text'], 'is_most_token_heavy': i == largest,
                'methods': {name: deletion_record(result, i, ids) for name, result in results.items()}}
                for i in sorted(evidence_indices, key=lambda i: (-tokens[i], ids[i]))]
            for i, rid in enumerate(ids):
                review_rows.append({'appid': appid, 'review_id': rid, 'text_tokens': tokens[i],
                    'methods': {name: deletion_record(result, i, ids) for name, result in results.items()}})
            games.append(shown); computed.append((largest, results))
            manifest['input_caches'].append({'appid': appid, 'file': record['file'], 'sha256': record['file_sha256']})
            print(f'Analyzed {appid}: {len(ids)} reviews', flush=True)
        appids = np.asarray([game['appid'] for game in games], dtype=np.int64)
        matrices = {name: np.asarray([results[name]['vector'] for _, results in computed]) for name in METHODS}
        deletion_vectors = np.zeros((len(METHODS), len(games), source['dimensions']))
        deletion_valid = np.zeros((len(METHODS), len(games)), dtype=bool)
        for g, (game, (largest, results)) in enumerate(zip(games, computed)):
            for m, name in enumerate(METHODS):
                entry = game['methods'][name]; result = results[name]
                original = ranked(appids, matrices[name], result['vector'], game['appid'])
                entry['neighbors'] = original
                if result['valid'][largest]:
                    changed = ranked(appids, matrices[name], result['deleted_vectors'][largest], game['appid'])
                    entry['remove_most_token_heavy']['neighbors'] = changed
                    entry['remove_most_token_heavy']['top3'] = neighbors.compare_rankings(original, changed, min(3, len(games)-1)) if len(games)>1 else None
                    deletion_vectors[m, g] = result['deleted_vectors'][largest]; deletion_valid[m, g] = True
        comparisons = []
        for left, right in itertools.combinations(METHODS, 2):
            rows = [{'appid': game['appid'], 'cosine': float(np.clip(np.sum(matrices[left][i]*matrices[right][i]), -1, 1)),
                'top3': neighbors.compare_rankings(game['methods'][left]['neighbors'], game['methods'][right]['neighbors'], min(3,len(games)-1)) if len(games)>1 else None}
                for i, game in enumerate(games)]
            comparisons.append({'reference': left, 'candidate': right, 'games': rows,
                'median_cosine': float(np.median([row['cosine'] for row in rows]))})
        summary = {name: {'median_largest_weight_share': float(np.median([game['methods'][name]['concentration']['largest_share'] for game in games])),
            'median_effective_weight_count': float(np.median([game['methods'][name]['concentration']['effective_weight_count'] for game in games])),
            'median_remove_heaviest_angle_degrees': float(np.median([game['methods'][name]['remove_most_token_heavy']['angle_degrees'] for game in games if game['methods'][name]['remove_most_token_heavy']['status']=='complete'])) if any(result[name]['valid'][largest] for largest,result in computed) else None}
            for name in METHODS}
        metrics = {'configuration': manifest['configuration'], 'games': games, 'comparisons': comparisons,
            'game_count': len(games), 'review_count': len(review_rows), 'summary': summary,
            'scope': 'Frozen panel only; source weights are not exact vector influence or independent reviewer counts. Direction/neighbor changes are sensitivity, not semantic accuracy. Cap is experimental; deletion is not a filtering recommendation.'}
        write_json(output/'metrics.json', metrics)
        write_json(output/'review-influence.json', review_rows)
        write_json(output/'source-cohort.json', frozen)
        with (output/'review-influence.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['appid','review_id','text_tokens','method','weight_share','deletion_status','deletion_cosine','deletion_angle_degrees'])
            for row in review_rows:
                for name, values in row['methods'].items():
                    writer.writerow([row['appid'],row['review_id'],row['text_tokens'],name,values['weight_share'],values['status'],values['cosine'],values['angle_degrees']])
        np.savez(output/'game-vectors.npz', appids=appids, method_names=np.asarray(METHODS),
            vectors=np.asarray([matrices[name] for name in METHODS]), deleted_vectors=deletion_vectors,
            deletion_valid=deletion_valid, removed_review_ids=np.asarray([game['most_token_heavy_review_id'] for game in games], dtype=np.int64))
        plot(output, metrics)
        (output/'index.html').write_text(render(metrics), encoding='utf-8')
        manifest['summary'] = {'game_count': len(games), 'review_count': len(review_rows)}
        manifest['files'] = {path.name: sha256_file(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != 'manifest.json'}
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'] = 'failed'; manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['finished_at'] = utc_now(); write_manifest(output, manifest)
    return output


def plot(output, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
    colors = ('#66738a', '#b96330', '#087e79')
    for m, (name, color) in enumerate(zip(METHODS, colors)):
        y = np.arange(len(metrics['games'])) + (m-1)*.19
        axes[0].scatter([game['methods'][name]['concentration']['largest_share']*100 for game in metrics['games']], y, color=color, s=32, label=name)
        points = [(game['methods'][name]['remove_most_token_heavy']['angle_degrees'], y[i]) for i,game in enumerate(metrics['games'])]
        points = [(x,y) for x,y in points if x is not None]
        if points: axes[1].scatter([p[0] for p in points], [p[1] for p in points], color=color, s=32)
    axes[0].set_yticks(np.arange(len(metrics['games'])), [game['title'] if len(game['title'])<26 else game['title'][:23]+'…' for game in metrics['games']])
    axes[0].invert_yaxis()
    axes[0].set_title('Source-weight concentration', loc='left', fontweight='bold')
    axes[0].set_xlabel('Largest review share of total weight (%)')
    axes[1].set_title('Delete the most token-heavy source', loc='left', fontweight='bold')
    axes[1].set_xlabel('Change in normalized game direction (degrees)')
    for ax in axes: ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True); ax.set_xlim(left=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Cached individual embeddings: three weighting policies', x=.02, ha='left', fontsize=15)
    fig.tight_layout(rect=(0,.065,1,.96))
    fig.savefig(output/'source-influence.png', dpi=160); plt.close(fig)


def render(metrics):
    e = html.escape
    number = lambda value: 'undefined' if value is None else f'{value:.3f}'
    titles = {game['appid']: game['title'] for game in metrics['games']}
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review source influence</title>',
        '<style>body{font:15px/1.6 system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#183636;background:#f3f6f5}table{border-collapse:collapse;width:100%;background:white}td,th{padding:8px;text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}details{padding:14px;background:white;margin:14px 0}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.5 monospace}.scroll{overflow:auto}a{color:#08796e}img{max-width:100%}</style>',
        '<h1>Cached review weighting and source influence</h1>',
        f'<p>{metrics["game_count"]} games / {metrics["review_count"]:,} original reviews. Same review vectors across every method. '+e(metrics['scope'])+'</p>',
        '<p><a href="metrics.json">Full metrics and rankings</a> · <a href="review-influence.csv">Every source deletion (CSV)</a> · <a href="review-influence.json">JSON</a> · <a href="manifest.json">Provenance</a></p>',
        '<p>'+e(' · '.join(f'{name}: {formula}' for name,formula in metrics['configuration']['formulas'].items()))+'.</p>',
        '<p>Effective weight count = 1 / sum(normalized weight²); it describes concentration, not independent authors or statistical sample size. Deletion angles measure actual changes to the normalized game direction. Only the query changes when computing deletion neighbors; candidate vectors stay fixed. All original sources remain in the complete-data methods.</p>',
        '<img src="source-influence.png" alt="Source-weight concentration and direction change after deleting the most token-heavy review"><h2>Weight concentration and heaviest-source deletion</h2><div class="scroll"><table><tr><th>Game</th><th>Method</th><th>Largest share</th><th>Top 5 share</th><th>Effective count</th><th>Deletion angle °</th></tr>']
    for game in metrics['games']:
        for name, row in game['methods'].items():
            c = row['concentration']
            parts.append(f'<tr><td>{e(game["title"])}</td><td>{e(name)}</td><td>{c["largest_share"]:.1%}</td><td>{c["top5_share"]:.1%}</td><td>{c["effective_weight_count"]:.1f}</td><td>{number(row["remove_most_token_heavy"]["angle_degrees"])}</td></tr>')
    parts.append('</table></div><h2>Changes between weighting methods</h2><table><tr><th>Comparison</th><th>Median same-game cosine</th></tr>')
    for row in metrics['comparisons']:
        parts.append('<tr><td>'+e(row['reference']+' → '+row['candidate'])+f'</td><td>{row["median_cosine"]:.6f}</td></tr>')
    parts.append(f'</table><p>Only {metrics["game_count"]-1} possible neighbors per game in this panel; rankings are descriptive.</p><h2>Source texts and game neighbors</h2>')
    for game in metrics['games']:
        parts.append('<details><summary>'+e(game['title'])+f' — {game["review_count"]} reviews; heaviest source {game["most_token_heavy_review_id"]}</summary>')
        parts.append('<table><tr><th>Method</th><th>Full-data top 3</th><th>After heaviest-source deletion</th></tr>')
        for name, row in game['methods'].items():
            display = lambda rows: e(' → '.join(titles[item['appid']] for item in rows[:3]))
            changed = row['remove_most_token_heavy'].get('neighbors')
            parts.append('<tr><td>'+e(name)+'</td><td>'+display(row['neighbors'])+'</td><td>'+(display(changed) if changed is not None else 'undefined')+'</td></tr>')
        parts.append('</table><p>Evidence includes the five longest-token sources and the most directionally influential source under each method. These are deliberately selected diagnostics, not a random semantic sample.</p>')
        for review in game['source_evidence']:
            parts.append(f'<details><summary>Review {review["review_id"]} — {review["text_token_count"]} tokens'+(' — most token-heavy' if review['is_most_token_heavy'] else '')+'</summary><pre>'+e(review['text'] or '')+'</pre><table><tr><th>Method</th><th>Weight share</th><th>Deletion angle °</th></tr>')
            for name, values in review['methods'].items():
                parts.append('<tr><td>'+e(name)+f'</td><td>{values["weight_share"]:.2%}</td><td>{number(values["angle_degrees"])}</td></tr>')
            parts.append('</table></details>')
        parts.append('</details>')
    return ''.join(parts)+'</html>'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Verified individual-review extraction with saved generation sources')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--token-cap', type=int, default=256, help='Declared sensitivity control, not a tuned optimum (default: 256)')
    args = parser.parse_args(argv)
    if args.token_cap <= 0: parser.error('--token-cap must be positive')
    return args


if __name__ == '__main__':
    print(analyze(parse_args()))
