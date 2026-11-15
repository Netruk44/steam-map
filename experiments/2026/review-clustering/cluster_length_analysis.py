#!/usr/bin/env python3
"""Audit length association in frozen clusters, with text evidence and no new fits."""

import argparse
from collections import Counter
import contextlib
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import re

import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr

import cohort
from cluster_diagnostics import load_partition, load_reviews
import pool
from report import title_for_app
import sqlite_helpers
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


# Literal English phrases are evidence-finding aids, never sentiment gold labels.
POSITIVE = {'good', 'good game', 'great game', 'love it', 'loved it', 'i love it',
            'i loved it', 'i love this game', 'love this game', 'very good', 'awesome game',
            'amazing game', 'fun', 'fun game', 'it s fun'}
NEGATIVE = {'bad', 'bad game', 'terrible game', 'awful game', 'boring', 'boring game',
            'hate it', 'i hate it', 'i hate this game', 'very bad', 'trash', 'garbage'}


def phrase_kind(text):
    normalized = re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', text.casefold())).strip()
    return 'positive' if normalized in POSITIVE else 'negative' if normalized in NEGATIVE else None


def association(values, labels):
    """One-way eta squared, plus finite-sample adjustment for differing k/n.

    Under uniformly permuted labels with fixed group sizes, E[eta2]=(k-1)/(n-1).
    The adjustment is (eta2 - E[eta2]) / (1 - E[eta2]); negative values are kept.
    It describes variance in the scalar input, not variance in embeddings.
    """
    values, labels = np.asarray(values, dtype=float), np.asarray(labels)
    valid = np.isfinite(values)
    values, labels = values[valid], labels[valid]
    _, labels = np.unique(labels, return_inverse=True)
    n, k = len(values), len(np.unique(labels))
    result = {'observations': n, 'groups': k, 'eta2': None, 'adjusted_eta2': None}
    if k < 2 or n <= k:
        return result
    total = float(np.square(values - values.mean()).sum())
    if total <= 1e-14:
        return result
    counts = np.bincount(labels)
    means = np.bincount(labels, weights=values) / counts
    eta = float(np.clip(np.sum(counts * np.square(means - values.mean())) / total, 0, 1))
    expected = (k - 1) / (n - 1)
    return {**result, 'eta2': eta, 'permuted_label_expectation': expected,
            'adjusted_eta2': float((eta - expected) / (1 - expected))}


def length_classifier(lengths, labels, seed):
    """Three stratified folds; predict nearest training-cluster median log length.

    Each review is predicted without fitting on that review. Balanced accuracy
    gives each cluster equal weight; its independent-label chance level is 1/k.
    No embeddings, votes, text words or app IDs enter the predictor.
    """
    valid = np.isfinite(lengths)
    x = np.log1p(np.asarray(lengths)[valid])
    _, y = np.unique(np.asarray(labels)[valid], return_inverse=True)
    counts = np.bincount(y)
    if len(counts) < 2 or counts.min() < 3:
        return {'available': False, 'reason': 'Need at least three text-available members per cluster'}
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=int)
    for label in range(len(counts)):
        indices = rng.permutation(np.flatnonzero(y == label))
        folds[indices] = np.arange(len(indices)) % 3
    predictions = np.empty(len(y), dtype=int)
    for fold in range(3):
        training = folds != fold
        medians = np.asarray([np.median(x[training & (y == label)]) for label in range(len(counts))])
        predictions[~training] = np.argmin(np.abs(x[~training, None] - medians[None, :]), axis=1)
    recalls = [float(np.mean(predictions[y == label] == label)) for label in range(len(counts))]
    accuracy, chance = float(np.mean(recalls)), 1 / len(counts)
    return {'available': True, 'observations': len(y), 'folds': 3, 'balanced_accuracy': accuracy,
            'chance': chance, 'above_chance_fraction': (accuracy - chance) / (1 - chance), 'per_cluster_recall': recalls}


def quantiles(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {key: float(value) for key, value in zip(('min', 'p25', 'median', 'p75', 'max'), np.quantile(values, [0, .25, .5, .75, 1]))}


def partition_metrics(labels, lengths, votes, english, phrase_kinds, seed):
    valid = np.isfinite(lengths)
    log_lengths = np.log1p(lengths)
    positive = valid & (votes == 1)
    ranks = np.full(len(lengths), np.nan)
    ranks[valid] = rankdata(lengths[valid])
    metrics = {'log_chars': association(log_lengths, labels), 'rank_chars': association(ranks, labels),
               'recommended_only_log_chars': association(log_lengths[positive], labels[positive]),
               'english_only_log_chars': association(log_lengths[valid & english], labels[valid & english]),
               'above_30_chars_log_chars': association(log_lengths[valid & (lengths > 30)], labels[valid & (lengths > 30)]),
               'recommendation': association(votes, labels), 'length_only_cv': length_classifier(lengths, labels, seed),
               'clusters': []}
    same_pairs = 0
    for label in np.unique(labels):
        mask = labels == label
        known_votes = mask & np.isfinite(votes)
        pos = int(np.count_nonzero(mask & (phrase_kinds == 'positive')))
        neg = int(np.count_nonzero(mask & (phrase_kinds == 'negative')))
        same_pairs += pos * neg
        metrics['clusters'].append({'cluster': int(label), 'count': int(mask.sum()),
            'characters': quantiles(lengths[mask]), 'length_available': int(np.count_nonzero(mask & valid)),
            'known_recommendations': int(known_votes.sum()), 'recommended_fraction': float(votes[known_votes].mean()) if known_votes.any() else None,
            'short_at_most_60': int(np.count_nonzero(mask & valid & (lengths <= 60))),
            'literal_positive_phrases': pos, 'literal_negative_phrases': neg})
    pair_count = int(np.count_nonzero(phrase_kinds == 'positive') * np.count_nonzero(phrase_kinds == 'negative'))
    metrics['opposing_literal_pairs'] = {'total_pairs': pair_count, 'same_cluster_pairs': same_pairs,
                                        'coassignment_fraction': same_pairs / pair_count if pair_count else None}
    return metrics


def scalar_summary(values):
    numbers = [value for value in values if value is not None]
    return {'games': len(numbers), 'mean': float(np.mean(numbers)) if numbers else None,
            'quantiles': quantiles(numbers), 'above_025': sum(value > .25 for value in numbers),
            'above_050': sum(value > .5 for value in numbers)}


def aggregate(games):
    result = {}
    for k in ('2', '4'):
        attempted = [game for game in games if k in game['cuts'] and game['cuts'][k]['attempted']]
        scopes = {'all_proposals': attempted, 'retained': [game for game in attempted if game['cuts'][k]['retained']],
                  'main': [game for game in attempted if 'main' in game['groups']],
                  'anchors': [game for game in attempted if 'anchors' in game['groups']]}
        result[k] = {}
        for scope, members in scopes.items():
            summary = {'game_count': len(members)}
            for metric in ('log_chars', 'rank_chars', 'recommended_only_log_chars', 'english_only_log_chars', 'above_30_chars_log_chars', 'recommendation'):
                summary[metric] = scalar_summary([game['cuts'][k][metric]['adjusted_eta2'] for game in members])
            cv = [game['cuts'][k]['length_only_cv'] for game in members if game['cuts'][k]['length_only_cv']['available']]
            summary['length_only_cv_balanced_accuracy'] = scalar_summary([item['balanced_accuracy'] for item in cv])
            summary['length_only_cv_above_chance_fraction'] = scalar_summary([item['above_chance_fraction'] for item in cv])
            pairs = [game['cuts'][k]['opposing_literal_pairs'] for game in members if game['cuts'][k]['opposing_literal_pairs']['total_pairs']]
            summary['opposing_literal_pairs'] = {'games_with_both_phrase_types': len(pairs),
                'games_with_coassignment': sum(item['same_cluster_pairs'] > 0 for item in pairs),
                'pairs': sum(item['total_pairs'] for item in pairs), 'coassigned': sum(item['same_cluster_pairs'] for item in pairs)}
            result[k][scope] = summary
    matched = [game for game in games if all(k in game['cuts'] and game['cuts'][k]['attempted'] for k in ('2', '4'))]
    matched_retained = [game for game in matched if all(game['cuts'][k]['retained'] for k in ('2', '4'))]
    result['paired'] = {}
    for scope, members in (('all_proposals', matched), ('both_retained', matched_retained)):
        diffs = [game['cuts']['4']['log_chars']['adjusted_eta2'] - game['cuts']['2']['log_chars']['adjusted_eta2'] for game in members
                 if all(game['cuts'][k]['log_chars']['adjusted_eta2'] is not None for k in ('2', '4'))]
        result['paired'][scope] = {'game_count': len(diffs), 'k4_stronger': sum(value > 0 for value in diffs), 'k4_minus_k2': scalar_summary(diffs)}
    return result


def select_examples(ids, labels, lengths, votes, kinds, texts, cut, seed, limit=1200):
    result = {}
    rng = np.random.default_rng(seed)
    for label in np.unique(labels):
        indices = np.flatnonzero((labels == label) & np.isfinite(lengths))
        if not len(indices):
            continue
        chosen = {}
        def add(index, role):
            chosen.setdefault(int(index), []).append(role)
        for kind in ('positive', 'negative'):
            candidates = indices[kinds[indices] == kind]
            if len(candidates):
                add(candidates[np.argmin(lengths[candidates])], 'literal ' + kind + ' phrase (heuristic)')
        for value, name in ((1, 'recommended'), (0, 'not recommended')):
            candidates = indices[votes[indices] == value]
            if len(candidates):
                add(candidates[np.argmin(lengths[candidates])], 'shortest ' + name)
        add(indices[np.argmin(np.abs(lengths[indices] - np.median(lengths[indices])))], 'near median length')
        add(indices[np.argmax(lengths[indices])], 'longest')
        add(rng.choice(indices), 'seeded random')
        central_id = cut['proposed_clusters'][int(label)]['representative_review_ids'][0]
        central = np.flatnonzero(ids == central_id)
        if len(central) and np.isfinite(lengths[central[0]]):
            add(central[0], 'centroid-nearest')
        result[str(int(label))] = [{'review_id': int(ids[index]), 'characters': int(lengths[index]),
            'recommended': bool(votes[index]) if np.isfinite(votes[index]) else None,
            'roles': roles, 'excerpt': texts[int(ids[index])][:limit], 'truncated': bool(lengths[index] > limit)}
            for index, roles in chosen.items()]
    return result


def embedding_length_metrics(vectors, lengths):
    valid = np.isfinite(lengths)
    if valid.sum() < 3 or len(np.unique(lengths[valid])) < 2:
        return None
    gram = 1 - squareform(pdist(vectors, 'cosine'))
    centered = gram - gram.mean(axis=0)[None, :] - gram.mean(axis=1)[:, None] + gram.mean()
    if np.trace(centered) <= 1e-14:
        return None
    eigenvalues, basis = eigh(centered, subset_by_index=[len(vectors)-1, len(vectors)-1])
    pc1 = basis[:, 0] * np.sqrt(max(float(eigenvalues[0]), 0))
    return {'absolute_spearman_pc1_vs_chars': float(abs(spearmanr(pc1[valid], lengths[valid]).statistic)),
            'pc1_centered_variance_fraction': float(eigenvalues[0] / np.trace(centered)) if np.trace(centered) > 1e-14 else None}


def plots(output, games, case_points):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/steam-review-analysis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    matched = [game for game in games if all(k in game['cuts'] and game['cuts'][k]['attempted'] and game['cuts'][k]['log_chars']['adjusted_eta2'] is not None for k in ('2','4'))]
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    ax.scatter([game['cuts']['2']['log_chars']['adjusted_eta2'] for game in matched],
               [game['cuts']['4']['log_chars']['adjusted_eta2'] for game in matched], s=13, alpha=.35, color='#167d8d')
    ax.plot([0,1], [0,1], '--', color='#6a7278', linewidth=1)
    ax.set(xlabel='k=2 · adjusted fraction of log-length variance separated by clusters',
           ylabel='k=4 · adjusted fraction of log-length variance separated by clusters',
           title=f'Cluster / length association · {len(matched):,} matched games', xlim=(-.06,1), ylim=(-.06,1))
    for game in matched:
        if game['appid'] in (3240220, 413150, 1472660):
            ax.annotate(game['title'], (game['cuts']['2']['log_chars']['adjusted_eta2'], game['cuts']['4']['log_chars']['adjusted_eta2']), fontsize=8, xytext=(5,7), textcoords='offset points')
    fig.savefig(output/'cohort-length-association.png', dpi=150)
    plt.close(fig)
    cases = [game for game in games if game['appid'] in case_points]
    rows = max(1, (len(cases) + 1) // 2)
    fig, axes = plt.subplots(rows, 2, figsize=(13, rows*3.05), constrained_layout=True, squeeze=False)
    for ax, game in zip(axes.flat, cases):
        lengths, votes, labels = case_points[game['appid']]
        rng = np.random.default_rng(game['appid'])
        groups = np.unique(labels)
        ax.boxplot([np.maximum(lengths[(labels == label) & np.isfinite(lengths)], 1) for label in groups], positions=np.arange(len(groups))+1, showfliers=False, widths=.55)
        for vote, color, legend in ((1,'#167d8d','Recommended'),(0,'#ca6b3e','Not recommended'),(None,'#92999d','Unknown recommendation')):
            mask = np.isfinite(lengths) & ((votes == vote) if vote is not None else ~np.isfinite(votes))
            if not mask.any():
                continue
            ax.scatter(labels[mask]+1+rng.uniform(-.18,.18,mask.sum()), np.maximum(lengths[mask],1), c=color, s=8, alpha=.45, label=legend)
        ax.set_yscale('log')
        ax.set(xticks=np.arange(len(groups))+1, xticklabels=[f'C{label+1}' for label in groups], ylabel='Characters (log scale)', title=game['title'][:58])
        if game['appid'] == cases[0]['appid']:
            ax.legend(fontsize=8, loc='upper left')
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    fig.suptitle('k=4 proposals · review length and whole-review recommendations', fontsize=15)
    fig.savefig(output/'case-length-distributions.png', dpi=150)
    plt.close(fig)


def render_html(data):
    e = html.escape
    def fmt(value):
        return 'undefined' if value is None else f'{value:.3f}'
    pieces = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review clusters and length</title>',
        '<style>body{max-width:1200px;margin:30px auto;padding:0 20px;background:#f4f7f6;color:#19383b;font:15px/1.5 system-ui,sans-serif}table{width:100%;border-collapse:collapse;background:white}th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #d5dfdc}th{font-size:12px}img{max-width:100%;height:auto}details{background:white;border:1px solid #d5dfdc;padding:14px;margin:12px 0}summary{cursor:pointer;font-weight:600}blockquote{white-space:pre-wrap;font-size:13px;border-left:3px solid #87aaa3;padding:10px 15px;background:#f5f8f7}.meta{font-size:12px;color:#536a6d}a{color:#087b7c}h1{font-size:29px}</style>',
        '<h1>Do review clusters follow review length?</h1>',
        '<p>Frozen spherical k-means memberships, compared with character counts from the historical review database. No embeddings or partitions were changed.</p>',
        '<p>The association score is the fraction of <strong>log review-length variance</strong> separated by cluster groups, adjusted for the number of groups and reviews. It is not embedding variance, semantic accuracy, or evidence of causality. Recommended-only and English-only checks help identify some confounding; they do not control review subjects.</p>',
        '<h2>Across the pilot</h2><table><tr><th>Queries / partitions</th><th>Games</th><th>Median adjusted length association</th><th>Recommended only</th><th>English only</th><th>Median length-only held-out balanced accuracy</th></tr>']
    for k in ('2','4'):
        for scope in ('all_proposals','retained'):
            s = data['summary'][k][scope]
            med = lambda name: s[name]['quantiles']['median'] if s[name]['quantiles'] else None
            pieces.append(f'<tr><td>k={k} · {e(scope.replace("_"," "))}</td><td>{s["game_count"]}</td><td>{fmt(med("log_chars"))}</td><td>{fmt(med("recommended_only_log_chars"))}</td><td>{fmt(med("english_only_log_chars"))}</td><td>{fmt(med("length_only_cv_balanced_accuracy"))} (chance {1/int(k):.2f})</td></tr>')
    pieces.append('</table><p>The length-only predictor uses three stratified folds and nearest training-cluster median log length. It sees no words, recommendations or embeddings. Cases with fewer than three text-available members in a cluster are excluded from this predictor; their counts remain in other measurements.</p><img src="cohort-length-association.png" alt="Adjusted cluster-length association for k=2 and k=4 across matched games">')
    pieces.append('<h2>Preselected evidence cases</h2><p>The original 12-game panel plus Cities: Skylines and XCOM 2. The plot shows all text-available reviews, not just centroid-nearest examples. Colors are whole-review recommendations; jokes and mixed-aspect reviews can make those imperfect sentiment labels. One-character plotting floors preserve empty texts in the analysis.</p><img src="case-length-distributions.png" alt="Review lengths by cluster, colored by recommendation, for the evidence cases">')
    for game in data['games']:
        if 'evidence' not in game:
            continue
        pieces.append(f'<details><summary>{e(game["title"])} · app {game["appid"]}</summary>')
        if game.get('embedding_length'):
            b = game['embedding_length']
            pieces.append(f'<p>First centered embedding PC: absolute Spearman correlation with length {fmt(b["absolute_spearman_pc1_vs_chars"])}; centered embedding-variance share {fmt(b["pc1_centered_variance_fraction"])}. Computed from cached unit review vectors; PC sign is arbitrary.</p>')
        for k in ('2','4'):
            cut = game['cuts'][k]
            pieces.append(f'<h3>k={k} · adjusted log-length association {fmt(cut["log_chars"]["adjusted_eta2"])}</h3><p>{"Retained" if cut["retained"] else "Fallback: "+e(str(cut["fallback_reason"]))}. Proposed clusters shown.</p><table><tr><th>Cluster</th><th>Reviews</th><th>Characters: Q1 / median / Q3</th><th>Recommended</th><th>≤60 characters</th></tr>')
            for cluster in cut['clusters']:
                q = cluster['characters']
                quartiles = 'missing' if q is None else ' / '.join(f'{q[key]:g}' for key in ('p25','median','p75'))
                vote = 'unknown' if cluster['recommended_fraction'] is None else f'{cluster["recommended_fraction"]:.1%}'
                pieces.append(f'<tr><td>C{cluster["cluster"]+1}</td><td>{cluster["count"]}</td><td>{quartiles}</td><td>{vote}</td><td>{cluster["short_at_most_60"]}</td></tr>')
            pieces.append('</table>')
        pieces.append('<h3>k=4 review evidence</h3><p>Literal phrase matches are heuristic evidence-finding aids. Excerpts are selected by the displayed roles; opposite phrases sharing a cluster do not by themselves establish length as the cause.</p>')
        for label, examples in game['evidence'].items():
            pieces.append(f'<details><summary>Cluster C{int(label)+1}</summary>')
            for review in examples:
                vote = 'Recommended' if review['recommended'] is True else 'Not recommended' if review['recommended'] is False else 'Unknown recommendation'
                pieces.append(f'<p class="meta">Review {review["review_id"]} · {review["characters"]} characters · {vote} · {e(", ".join(review["roles"]))}</p><blockquote>{e(review["excerpt"])}{"…" if review["truncated"] else ""}</blockquote>')
            pieces.append('</details>')
        pieces.append('</details>')
    pieces.append('<p>Downloads: <a href="metrics.json">full metrics and selected evidence</a> · <a href="game-length-summary.csv">game/cut summary CSV</a> · <a href="manifest.json">provenance manifest</a>. Review text was read at analysis time; identity at original embedding time remains unverified.</p></html>')
    return ''.join(pieces)


def build_analysis(args):
    root = args.input.expanduser().resolve(strict=True)
    source = json.loads((root/'manifest.json').read_text())
    if source.get('format_version') != 1 or source.get('status') != 'complete' or source.get('configuration',{}).get('backend') != 'spherical-kmeans':
        raise ValueError('Expected a completed spherical-kmeans cluster run')
    cohort_path = pool.input_path(root, source['cohort']['file'])
    if sha256_file(cohort_path) != source['cohort']['file_sha256']:
        raise ValueError('Cohort checksum mismatch')
    raw = json.loads(cohort_path.read_text())
    frozen = cohort.read_frozen(cohort_path, raw['include_descriptions'])
    if [game['appid'] for game in source['games']] != [game['appid'] for game in frozen['games']]:
        raise ValueError('Cluster and frozen game membership differ')
    selected = set(json.loads(args.panel.read_text())['appids']) | {255710, 268500}
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    db = (args.db or Path(frozen['source']['path'])).expanduser().resolve(strict=True)
    manifest = {'format_version':1, 'kind':'cluster_length_audit', 'status':'running', 'started_at':utc_now(),
        'input':{'directory':str(root),'manifest_sha256':sha256_file(root/'manifest.json'),'cohort_sha256':sha256_file(cohort_path)},
        'configuration':{'panel':str(args.panel.resolve()), 'panel_sha256':sha256_file(args.panel), 'case_appids':sorted(selected),
            'seed':args.seed,'length':'Unicode characters after strip(); missing text excluded, blank text length zero',
            'partitions':'Proposed memberships; retention status recorded separately',
            'classifier':'3 stratified folds; nearest training-cluster median log1p characters; balanced accuracy',
            'positive_phrases':sorted(POSITIVE),'negative_phrases':sorted(NEGATIVE), 'excerpt_characters':1200},
        'software':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
            'implementation_sha256':{name:sha256_file(ROOT/name) for name in ('cluster_length_analysis.py','cluster_diagnostics.py','sqlite_helpers.py')}}}
    write_manifest(output, manifest)
    try:
        memberships = cohort.group_memberships(frozen['selection'])
        games, case_points, languages = [], {}, Counter()
        missing_total = empty_total = 0
        with contextlib.closing(sqlite_helpers.create_connection(db, args.immutable)) as conn:
            manifest['evidence_database'] = sqlite_helpers.snapshot_metadata(conn,db,args.immutable)
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for index, (record, game) in enumerate(zip(source['games'],frozen['games'])):
                appid = game['appid']
                ids = np.asarray(game['review_ids'],dtype=np.int64)
                wanted = set(ids.tolist())
                texts, metadata = {}, {}
                for rid, text, meta in conn.execute('SELECT recommendationid,review,datajson FROM appreviews WHERE appid=?',(appid,)):
                    if rid not in wanted:
                        continue
                    if isinstance(text,str):
                        texts[rid] = text.strip()
                    try:
                        value = json.loads(meta or '{}')
                        metadata[rid] = value if isinstance(value,dict) else {}
                    except (ValueError,TypeError):
                        metadata[rid] = {}
                lengths = np.asarray([len(texts[rid]) if rid in texts else np.nan for rid in ids])
                votes = np.asarray([float(metadata.get(rid,{}).get('voted_up')) if type(metadata.get(rid,{}).get('voted_up')) is bool else np.nan for rid in ids])
                english = np.asarray([metadata.get(rid,{}).get('language') == 'english' for rid in ids])
                kinds = np.asarray([phrase_kind(texts.get(rid,'')) or '' for rid in ids])
                languages.update(str(metadata.get(rid,{}).get('language','unknown')) for rid in ids)
                missing_total += int(np.count_nonzero(~np.isfinite(lengths)))
                empty_total += int(np.count_nonzero(lengths == 0))
                item = {'appid':appid, 'title':title_for_app(conn,appid,tables),'groups':memberships[appid],
                    'review_count':len(ids),'missing_text':int(np.count_nonzero(~np.isfinite(lengths))),'cuts':{}}
                for k in ('2','4'):
                    if k not in record['cuts']:
                        continue
                    cut = record['cuts'][k]
                    _, labels, attempted = load_partition(root,cut,ids,int(k))
                    seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{appid}:{k}'.encode()).digest()[:8],'big')
                    item['cuts'][k] = {**partition_metrics(labels,lengths,votes,english,kinds,seed),
                        'attempted':attempted,'retained':cut['fallback_reason'] is None,'fallback_reason':cut['fallback_reason']}
                    if k == '4' and appid in selected and attempted:
                        item['evidence'] = select_examples(ids,labels,lengths,votes,kinds,texts,cut,seed)
                        case_points[appid] = (lengths,votes,labels)
                if appid in selected:
                    _, vectors = load_reviews(root,record,game)
                    item['embedding_length'] = embedding_length_metrics(vectors,lengths)
                games.append(item)
                if (index+1)%100 == 0 or index+1 == len(source['games']):
                    print(f'Checked lengths and saved memberships: {index+1}/{len(source["games"])} games',flush=True)
            database = manifest['evidence_database']
            database['files_after'] = sqlite_helpers.source_files(db)
            database['files_changed_during_run'] = database['files_after'] != database['files_before']
            if args.immutable and database['files_changed_during_run']:
                raise ValueError('Immutable evidence database changed during analysis')
        payload = {'format_version':1,'game_count':len(games),'review_count':sum(game['review_count'] for game in games),
            'missing_text':missing_total,'empty_text':empty_total,'languages':dict(languages),'summary':aggregate(games),'games':games}
        write_json(output/'metrics.json',payload)
        with (output/'game-length-summary.csv').open('w',encoding='utf-8',newline='') as file:
            fields = ['appid','title','groups','k','attempted','retained','review_count','length_eta2','adjusted_length_eta2',
                'adjusted_rank_length_eta2','recommended_only_adjusted_length_eta2','english_only_adjusted_length_eta2',
                'above_30_chars_adjusted_length_eta2','length_cv_balanced_accuracy','length_cv_chance','cluster_counts','cluster_median_characters']
            writer = csv.DictWriter(file,fieldnames=fields)
            writer.writeheader()
            for game in games:
                for k,cut in game['cuts'].items():
                    title = game['title']
                    if title.lstrip().startswith(('=','+','-','@')):
                        title = "'"+title
                    writer.writerow({'appid':game['appid'],'title':title,'groups':json.dumps(game['groups']),'k':k,
                        'attempted':cut['attempted'],'retained':cut['retained'],'review_count':game['review_count'],
                        'length_eta2':cut['log_chars']['eta2'],'adjusted_length_eta2':cut['log_chars']['adjusted_eta2'],
                        'adjusted_rank_length_eta2':cut['rank_chars']['adjusted_eta2'],
                        'recommended_only_adjusted_length_eta2':cut['recommended_only_log_chars']['adjusted_eta2'],
                        'english_only_adjusted_length_eta2':cut['english_only_log_chars']['adjusted_eta2'],
                        'above_30_chars_adjusted_length_eta2':cut['above_30_chars_log_chars']['adjusted_eta2'],
                        'length_cv_balanced_accuracy':cut['length_only_cv'].get('balanced_accuracy'),
                        'length_cv_chance':cut['length_only_cv'].get('chance'),
                        'cluster_counts':json.dumps([cluster['count'] for cluster in cut['clusters']]),
                        'cluster_median_characters':json.dumps([cluster['characters']['median'] if cluster['characters'] else None for cluster in cut['clusters']])})
        plots(output,games,case_points)
        (output/'index.html').write_text(render_html(payload),encoding='utf-8')
        manifest['summary'] = {key:payload[key] for key in ('game_count','review_count','missing_text','empty_text','languages','summary')}
        manifest['files'] = {path.name:sha256_file(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != 'manifest.json'}
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'],manifest['error'] = 'failed',f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['finished_at'] = utc_now()
        write_manifest(output,manifest)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='New analysis directory; existing output is preserved')
    parser.add_argument('--panel',type=Path,default=ROOT/'cohorts/local-clustering-panel.json')
    parser.add_argument('--db',type=Path)
    parser.add_argument('--immutable',action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    return parser.parse_args(argv)


if __name__ == '__main__':
    print(build_analysis(parse_args()))
