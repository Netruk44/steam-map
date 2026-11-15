#!/usr/bin/env python3
"""Compare a frozen pilot with its full stored population using matched nested samples."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import random

import numpy as np

from analyze_bounded_map import MODES, summarize
from bounded_map_math import cosine_distance, neighbors, overlap, review_vector, unit
from prepare_bounded_map import ROOT, save, sha


def permutations(size, seed, appid, repeats):
    """One independent permutation per game/draw; every budget uses its prefix."""
    rows = []
    for repeat in range(repeats):
        state = int.from_bytes(hashlib.sha256(f'{seed}:coverage:{appid}:{repeat}'.encode()).digest(), 'big')
        indices = list(range(size))
        random.Random(state).shuffle(indices)
        rows.append(indices)
    return np.asarray(rows, dtype=np.int32)


def compare(base, pilot, repeats=100, budgets=(50, 100, 200), seed=45):
    if repeats < 2 or not budgets or any(n <= 0 for n in budgets):
        raise ValueError('Need at least two draws and positive budgets')
    budgets = sorted(set(budgets))
    load = lambda p: json.loads(p.read_bytes())
    full = load(base/'analysis/metrics.json')
    old = load(pilot/'analysis/metrics.json')
    ep = load(base/'embeddings/plan.json')
    pp = load(pilot/'embeddings/plan.json')
    assert ep['status'] == pp['status'] == 'complete'
    assert load(base/'plan.json')['reviews_per_game'] == 0
    # Replay adds provenance metadata; compare the frozen population records themselves.
    assert load(base/'population.json')['cases'] == load(pilot/'population.json')['cases']
    for key in ['source_recipe', 'model', 'template_text']:
        assert ep[key] == pp[key], key
    games = full['games']
    apps = [g['appid'] for g in games]
    assert apps == [g['appid'] for g in old['games']]
    assert full['umap_settings'] == old['umap_settings']
    assert full['umap_seeds'] == old['umap_seeds']
    raw = np.load(base/'embeddings/embeddings.npz', allow_pickle=False)
    prior = np.load(pilot/'embeddings/embeddings.npz', allow_pickle=False)
    assert sha(base/'embeddings/embeddings.npz') == ep['embeddings']['sha256']
    assert sha(pilot/'embeddings/embeddings.npz') == pp['embeddings']['sha256']
    index = {str(key): i for i, key in enumerate(raw['document_ids'])}
    vectors = raw['embeddings']
    for key, v in zip(prior['document_ids'], prior['embeddings']):
        np.testing.assert_array_equal(v, vectors[index[str(key)]])
    pilot_cases = {c['id']: c for c in pp['panel']['cases']}
    full_cases = {c['id']: c for c in ep['panel']['cases']}
    for cid, case in pilot_cases.items():
        assert full_cases[cid] == case
        for mode in MODES:
            assert pp['mappings'][mode][cid] == ep['mappings'][mode][cid]
    pooled = {}
    paths = {}
    for game in games:
        app = game['appid']
        cids = game['ordered_case_ids']
        for mode in MODES:
            pooled[app, mode] = np.stack([
                review_vector(np.stack([vectors[index[r['document_id']]] for r in ep['mappings'][mode][cid]]),
                              [r['content_tokens'] for r in ep['mappings'][mode][cid]]) for cid in cids])
        paths[str(app)] = permutations(len(cids), seed, app, repeats)
    out = base/'analysis'
    np.savez_compressed(out/'coverage-samples.npz', **paths)
    z = np.load(base/'analysis/original-space.npz', allow_pickle=False)
    # Independent replay of the full-bank reference used for all sample comparisons.
    for mi, mode in enumerate(MODES):
        for ai, app in enumerate(apps):
            np.testing.assert_allclose(unit(pooled[app, mode].mean(0)), z['vectors'][0, mi, ai], atol=1e-12, rtol=0)
    kvalues = [5, 10]
    summaries = []
    draws = []
    for budget in budgets:
        results = []
        for repeat in range(repeats):
            row = {}
            for mode in MODES:
                profiles = np.stack([unit(pooled[app, mode][paths[str(app)][repeat, :budget]].mean(0)) for app in apps])
                d = cosine_distance(profiles)
                row[mode] = {'neighbors': {str(k): neighbors(d, apps, k) for k in kvalues},
                             'profile_cosine_to_full': np.einsum('id,id->i', profiles, z['vectors'][0, MODES.index(mode)], optimize=False).tolist()}
            results.append(row)
            draws.append({'budget': budget, 'repeat': repeat, 'modes': row})
        for k in kvalues:
            key = str(k)
            data = {'budget': budget, 'k': k, 'modes': {}}
            data['paired_representation_replacement'] = summarize([
                1-v for r in results for v in overlap(r['whole']['neighbors'][key], r['sections']['neighbors'][key])])
            for mode in MODES:
                reference = full['original'][0]['modes'][mode]['neighbors'][key]
                against = [overlap(r[mode]['neighbors'][key], reference) for r in results]
                source = [overlap(results[i][mode]['neighbors'][key], results[(i+1) % repeats][mode]['neighbors'][key]) for i in range(repeats)]
                data['modes'][mode] = {
                    'overlap_with_full': summarize(against),
                    'per_draw_mean_overlap': summarize(np.mean(against, axis=1)),
                    'between_draw_replacement': summarize(1-np.asarray(source)),
                    'top1_changed_vs_full': float(np.mean([a[0] != b[0] for r in results for a, b in zip(r[mode]['neighbors'][key], reference)])),
                    'per_game_overlap_with_full': np.mean(against, axis=0).tolist(),
                    'profile_cosine_to_full': summarize([r[mode]['profile_cosine_to_full'] for r in results]),
                }
            summaries.append(data)
    pilot_changes = []
    per_game = []
    for k in kvalues:
        key = str(k)
        for mode in MODES:
            a = old['original'][0]['modes'][mode]['neighbors'][key]
            b = full['original'][0]['modes'][mode]['neighbors'][key]
            pilot_changes.append({'k': k, 'mode': mode, 'overlap': summarize(overlap(a, b)),
                                  'top1_changed_fraction': float(np.mean([x[0] != y[0] for x, y in zip(a, b)]))})
    for ai, game in enumerate(games):
        row = {'appid': game['appid'], 'title': game['title'], 'anchor': game['anchor'],
               'pilot_reviews': old['review_coverage'][ai]['reviews'], 'full_reviews': game['selected_reviews'], 'modes': {}}
        for mode in MODES:
            row['modes'][mode] = {
                'pilot_top10': old['original'][0]['modes'][mode]['neighbors']['10'][ai],
                'full_top10': full['original'][0]['modes'][mode]['neighbors']['10'][ai],
                'full_bootstrap_frequency_top5': full['neighbor_frequency']['5'][mode][ai],
                'map_top5_retention_pilot': float(np.mean([f['metrics']['5']['per_game_preservation'][ai] for f in old['frames'] if f['group']=='full' and f['mode']==mode])),
                'map_top5_retention_full': float(np.mean([f['metrics']['5']['per_game_preservation'][ai] for f in full['frames'] if f['group']=='full' and f['mode']==mode])),
            }
        per_game.append(row)
    timing = load(base/'generation.json')
    result = {'kind': 'pilot_vs_full_stored_review_coverage', 'pilot': str(pilot), 'base': str(base),
              'pilot_reviews': len(pilot_cases), 'full_reviews': len(full_cases), 'games': len(games),
              'seed': seed, 'repeats': repeats, 'budgets': budgets, 'sampling': summaries, 'draws': draws,
              'pilot_to_full': pilot_changes, 'per_game': per_game, 'generation': timing,
              'identity_checks': {'pilot_sources_exact_subset': True, 'pilot_partitions_exactly_equal': True,
                                  'pilot_vectors_exactly_equal': True, 'same_embedding_recipe': True,
                                  'same_frozen_population': True, 'same_umap_settings_and_seeds': True},
              'scope': 'Uniform draws without replacement from each frozen stored game population, capped at the available count. Prefixes of one permutation give nested budgets; both representations use exactly the same whole reviews with all sections attached. Draws are independent across repeats; adjacent cyclic contrasts are dependent descriptive summaries. Quantiles summarize empirical variation, not confidence intervals. Full-population means are finite-population references, not semantic relevance truth or all Steam reviews. Full-bank bootstraps in metrics.json use replacement and answer a different question.',
              'inputs': {str(p): sha(p) for p in [base/'analysis/metrics.json', pilot/'analysis/metrics.json', base/'analysis/original-space.npz', base/'embeddings/plan.json', pilot/'embeddings/plan.json', base/'embeddings/embeddings.npz', pilot/'embeddings/embeddings.npz', base/'population.json', pilot/'population.json', base/'generation.json', out/'coverage-samples.npz']},
              'implementation_sha256': sha(Path(__file__))}
    save(out/'coverage-comparison.json', result)
    render(base, old, full, result)
    return result


def render(base, old, full, data):
    esc = lambda value: html.escape(str(value), quote=True)
    pct = lambda value: f'{100*value:.1f}%'
    names = {g['appid']: g['title'] for g in full['games']}
    def table(headers, rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</table></div>'
    def metric_rows():
        for label, data in [('50-review pilot', old), ('All stored reviews', full)]:
            effect = next(r for r in data['representation_effects'] if r['k']==5)
            yield [label, pct(effect['full_representation_overlap']['mean']), pct(effect['paired_representation_replacement']['mean']), pct(effect['between_draw_whole_replacement']['mean']), pct(effect['between_draw_section_replacement']['mean'])]
    body = '<h1>What changed with all stored reviews?</h1><p>'+esc(f"{data['games']} games; {data['pilot_reviews']:,} → {data['full_reviews']:,} matched review sources. Thinking disabled. The pilot source texts, sections and vectors are preserved exactly.")+'</p>'
    body += '<p><a href="index.html">Full-review interactive maps</a> · <a href="../../bounded-map-v1/report/index.html">50-review pilot maps</a> · <a href="../analysis/coverage-comparison.json">Machine-readable comparison</a> · <a href="../analysis/coverage-samples.npz">Nested sample permutations</a></p>'
    body += '<h2>Original-space stability</h2><p>Twelve matched whole-review bootstrap draws within each bank. Replacements are fractions of top-five neighbor sets; smaller means more agreement. More stable rankings do not by themselves establish more relevant rankings.</p>'
    body += table(['Bank', 'Whole/sections overlap', 'Paired method replacement', 'Whole source replacement', 'Sections source replacement'], metric_rows())
    body += '<h2>How close do smaller samples get to the full bank?</h2><p>100 independently seeded matched draws without replacement per budget. Budgets are nested within each draw and capped at each game’s available count. All candidate game profiles are resampled together. These compare to the finite stored population, while the bootstraps above measure conditional resampling sensitivity.</p>'
    body += table(['Up to reviews/game', 'Method', 'Top-five overlap with full', 'Draw mean overlap: 10th–90th percentile', 'Top-one changes', 'Between-draw replacement'], [
        [r['budget'], esc(mode), pct(v['overlap_with_full']['mean']), pct(v['per_draw_mean_overlap']['q10'])+'–'+pct(v['per_draw_mean_overlap']['q90']), pct(v['top1_changed_vs_full']), pct(v['between_draw_replacement']['mean'])]
        for r in data['sampling'] if r['k']==5 for mode,v in r['modes'].items()])
    body += '<h2>How much do the maps retain?</h2><p>Five independent seeds per representation, assessed against their own original-space rankings. Shared seed numbers do not align axes. Neighborhood preservation is not semantic quality.</p>'
    body += table(['Bank','Method','Top five retained','Top ten retained','Between-seed top-five overlap'], [
        [label, esc(mode), pct(next(r for r in d['seed_stability'] if r['group']=='full' and r['mode']==mode and r['k']==5)['preservation_across_seeds']['mean']),
         pct(next(r for r in d['seed_stability'] if r['group']=='full' and r['mode']==mode and r['k']==10)['preservation_across_seeds']['mean']),
         pct(next(r for r in d['seed_stability'] if r['group']=='full' and r['mode']==mode and r['k']==5)['between_seed_neighbor_overlap']['mean'])]
        for label,d in [('Pilot',old),('Full',full)] for mode in MODES])
    body += '<h2>Game-by-game original neighbors</h2><p>Anchor games appear first. Each row shows the old and new ordered top five, full-bank bootstrap frequency, and average map retention across five seeds. No annotations are requested. Top-ten lists are retained in the JSON.</p>'
    for g in sorted(data['per_game'], key=lambda g:(not g['anchor'], g['title'].lower())):
        body += '<details><summary>'+esc(g['title'])+f" · {g['pilot_reviews']} → {g['full_reviews']} reviews"+'</summary><p><a href="index.html#game-'+str(g['appid'])+'">Open full map for this game</a></p>'
        body += table(['Method','Pilot top five','Full top five (bootstrap frequency)','Map retention: pilot → full'], [
            [esc(mode), '<ol>'+''.join('<li>'+esc(names[a])+'</li>' for a in r['pilot_top10'][:5])+'</ol>',
             '<ol>'+''.join('<li>'+esc(names[a])+' ('+pct(r['full_bootstrap_frequency_top5'][str(a)])+')</li>' for a in r['full_top10'][:5])+'</ol>',
             pct(r['map_top5_retention_pilot'])+' → '+pct(r['map_top5_retention_full'])] for mode,r in g['modes'].items()])+'</details>'
    body += '<p>'+esc(data['scope'])+'</p>'
    css = (ROOT/'bounded_map.css').read_text()
    report = base/'report';report.mkdir(exist_ok=True)
    (report/'comparison.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pilot versus full review coverage</title><style>'+css+'</style><main>'+body+'</main></html>')


def verify_samples(base, data, mode_vectors):
    """Replay seeded membership and nine panels with a separate weighted-sum calculation."""
    comparison = json.loads((base/'analysis/coverage-comparison.json').read_bytes())
    assert comparison['implementation_sha256'] == sha(Path(__file__))
    for path, digest in comparison['inputs'].items():
        assert sha(path) == digest, path
    saved = np.load(base/'analysis/coverage-samples.npz', allow_pickle=False)
    games = data['games']; apps = [g['appid'] for g in games]
    assert set(saved.files) == set(map(str, apps))
    for g in games:
        app = g['appid']; count = len(g['ordered_case_ids'])
        np.testing.assert_array_equal(saved[str(app)], permutations(count, comparison['seed'], app, comparison['repeats']))
        np.testing.assert_array_equal(np.sort(saved[str(app)], axis=1), np.broadcast_to(np.arange(count), saved[str(app)].shape))
    draws = {(r['budget'], r['repeat']): r for r in comparison['draws']}
    assert len(draws) == len(comparison['budgets'])*comparison['repeats']
    for budget in comparison['budgets']:
        for repeat in [0, 1, 2]:
            if repeat >= comparison['repeats']:continue
            for mode in MODES:
                profiles = []
                for g in games:
                    app = g['appid']; count = len(g['ordered_case_ids'])
                    chosen = saved[str(app)][repeat, :budget]
                    weights = np.bincount(chosen, minlength=count)/len(chosen)
                    profiles.append(unit(np.einsum('i,id->d', weights, mode_vectors[mode,app], optimize=False)))
                distance = cosine_distance(np.stack(profiles))
                for k in [5, 10]:
                    assert neighbors(distance, apps, k) == draws[budget,repeat]['modes'][mode]['neighbors'][str(k)]
    # Recompute every reported overlap and first-place statistic from all saved rankings.
    for summary in comparison['sampling']:
        budget = summary['budget']; key = str(summary['k'])
        rows = [draws[budget,r]['modes'] for r in range(comparison['repeats'])]
        method = [1-len(set(a)&set(b))/len(a) for r in rows for a,b in zip(r['whole']['neighbors'][key],r['sections']['neighbors'][key])]
        np.testing.assert_allclose(summary['paired_representation_replacement']['mean'], np.mean(method), atol=1e-12, rtol=0)
        for mode in MODES:
            reference = data['original'][0]['modes'][mode]['neighbors'][key]
            overlaps = [[len(set(a)&set(b))/len(a) for a,b in zip(r[mode]['neighbors'][key],reference)] for r in rows]
            adjacent = [1-len(set(a)&set(b))/len(a) for i,r in enumerate(rows) for a,b in zip(r[mode]['neighbors'][key],rows[(i+1)%len(rows)][mode]['neighbors'][key])]
            v = summary['modes'][mode]
            np.testing.assert_allclose(v['overlap_with_full']['mean'],np.mean(overlaps),atol=1e-12,rtol=0)
            np.testing.assert_allclose(v['per_game_overlap_with_full'],np.mean(overlaps,axis=0),atol=1e-12,rtol=0)
            np.testing.assert_allclose(v['between_draw_replacement']['mean'],np.mean(adjacent),atol=1e-12,rtol=0)
            np.testing.assert_allclose(v['top1_changed_vs_full'],np.mean([a[0]!=b[0] for r in rows for a,b in zip(r[mode]['neighbors'][key],reference)]),atol=1e-12,rtol=0)
    return {'seeded_permutations_replayed': len(apps)*comparison['repeats'],
            'sampled_panels_replayed': len(comparison['budgets'])*min(3,comparison['repeats']),
            'all_saved_ranking_overlap_summaries_replayed': True,
            'scope': 'All sample memberships and ranking overlap means audited; profiles/rankings independently replayed for draws 0–2 at every budget.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=100)
    a = p.parse_args()
    r = compare(a.base.resolve(), a.pilot.resolve(), a.repeats)
    print(json.dumps({'pilot_reviews': r['pilot_reviews'], 'full_reviews': r['full_reviews'], 'nested_draws': r['repeats'], 'budgets': r['budgets']}))
