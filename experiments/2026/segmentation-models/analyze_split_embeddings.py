#!/usr/bin/env python3
"""Compare matched review embeddings, source-aware game centroids and mixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
import tempfile

import numpy as np
import scipy
from scipy.stats import spearmanr

from embed_split_reviews import ROOT, digest, save
from split_embedding_math import balanced_mixture, cosine, game_mean, maxsim, ranking, review_mean, transport, unit

LABELS = {'unsplit': 'Unsplit', 'thinking': 'Thinking', 'no-thinking': 'No thinking'}


def compute(base):
    plan = json.loads((base / 'plan.json').read_bytes())
    if plan['status'] != 'complete' or digest(base / 'embeddings.npz') != plan['embeddings']['sha256']:
        raise ValueError('Require a complete verified embedding cache')
    for name, checksum in plan['implementation_sha256'].items():
        if digest(base / 'implementation' / name) != checksum:
            raise ValueError('Embedding implementation snapshot changed')
    for path, checksum in plan['upstream_pins'].items():
        if digest(Path(path)) != checksum:
            raise ValueError('Upstream segmentation changed')
    with np.load(base / 'embeddings.npz', allow_pickle=False) as cache:
        ids = cache['document_ids'].tolist(); raw = cache['embeddings'].copy()
    if ids != [d['id'] for d in plan['documents']] or raw.dtype != np.float32 or raw.shape != tuple(plan['embeddings']['shape']):
        raise ValueError('Embedding cache membership/shape differs')
    vectors = unit(raw)
    if not np.allclose(raw, vectors, atol=1e-5, rtol=0):
        raise ValueError('Model outputs are not unit vectors')
    for index, identifier in enumerate(ids):
        path = base / 'vectors' / (identifier + '.npy')
        metadata = json.loads(path.with_suffix('.json').read_bytes())
        if digest(path) != metadata['vector_sha256'] or not np.array_equal(np.load(path, allow_pickle=False), raw[index]):
            raise ValueError('Per-input vector checksum or aggregate differs')
    lookup = {identifier: index for index, identifier in enumerate(ids)}
    panel = plan['panel']; cases = panel['cases']; by_case = {c['id']: i for i, c in enumerate(cases)}
    documents = {d['id']: d for d in plan['documents']}
    inputs, tokens = {}, {}
    for condition, mapping in plan['mappings'].items():
        inputs[condition], tokens[condition] = {}, {}
        for case in cases:
            rows = mapping[case['id']]; end = 0
            for row in rows:
                d = documents[row['document_id']]
                if row['start'] != end or case['text'][row['start']:row['end']] != row['text'] or d['content_text'] != row['text'] or d['content_tokens'] != row['content_tokens'] or d['text'] != plan['template_text'].replace('{content}', row['text']) or hashlib.sha256(d['text'].encode()).hexdigest() != d['id']:
                    raise ValueError('Embedding source/input association differs')
                end = row['end']
            if end != len(case['text']):
                raise ValueError('Missing source coverage')
            inputs[condition][case['id']] = vectors[[lookup[row['document_id']] for row in rows]]
            tokens[condition][case['id']] = np.asarray([row['content_tokens'] for row in rows], dtype=float)
    review_methods, review_meta = {}, {}
    for condition in LABELS:
        for kind in (('equal',) if condition == 'unsplit' else ('equal', 'tokens')):
            key = condition if condition == 'unsplit' else condition + '/' + kind
            means = [review_mean(inputs[condition][c['id']], tokens[condition][c['id']], kind) for c in cases]
            review_methods[key] = np.stack([m[0] for m in means])
            review_meta[key] = {'label': LABELS[condition] + (' · ' + kind + ' sections' if condition != 'unsplit' else ''),
                                'resultant_lengths': [m[1] for m in means]}
    review_evidence = {}
    review_keys = list(review_methods)
    for i, case in enumerate(cases):
        matrix = cosine(np.stack([review_methods[k][i] for k in review_keys]), np.stack([review_methods[k][i] for k in review_keys]))
        evidence = {'cosines': matrix.tolist(), 'sections': {}}
        for condition in ('thinking', 'no-thinking'):
            opposite = 'no-thinking' if condition == 'thinking' else 'thinking'
            a, b = inputs[condition][case['id']], inputs[opposite][case['id']]
            cross = cosine(a, b)
            evidence['sections'][condition] = [{**row, 'cosine_to_unsplit': float(cosine(a[[j]], inputs['unsplit'][case['id']])[0, 0]),
                                               'best_opposite_section': int(cross[j].argmax()), 'best_opposite_cosine': float(cross[j].max())}
                                              for j, row in enumerate(plan['mappings'][condition][case['id']])]
            if len(a) == 1 and not np.allclose(review_methods[condition + '/equal'][i], review_methods['unsplit'][i], atol=1e-12):
                raise ValueError('Unsplit review did not reuse the identical embedding')
        review_evidence[case['id']] = evidence
    review_neighbors = {}
    for key, values in review_methods.items():
        scores = cosine(values, values)
        review_neighbors[key] = {case['id']: [{'case_id': cases[j]['id'], 'cosine': float(scores[i, j])}
                                   for j in sorted((j for j in range(len(cases)) if j != i), key=lambda j: (-scores[i, j], cases[j]['id']))[:5]] for i, case in enumerate(cases)}
    appids = sorted({c['appid'] for c in cases})
    games = [{'appid': app, 'title': next(c['title'] for c in cases if c['appid'] == app),
              'case_ids': [c['id'] for c in cases if c['appid'] == app]} for app in appids]
    methods, game_vectors, mixtures = {}, {}, {}
    for condition in LABELS:
        specs = [('review_equal', False), ('review_equal', True)] if condition == 'unsplit' else [('review_equal', False), ('review_tokens', False), ('flat_equal', False), ('flat_tokens', False)]
        for mode, whole_weight in specs:
            suffix = 'review_tokens' if condition == 'unsplit' and whole_weight else mode
            key = condition + '/' + suffix
            weighted = whole_weight or mode == 'flat_tokens'
            reference = 'unsplit/review_tokens' if weighted else 'unsplit/review_equal'
            description = ({'review_equal': 'Equal sections → normalized review → equal reviews',
                            'review_tokens': 'Token-weighted sections → normalized review → equal reviews',
                            'flat_equal': 'Flat equal sections (extra source votes)',
                            'flat_tokens': 'Flat token-weighted sections (length influence)'}[mode])
            if condition == 'unsplit':
                description = 'Whole review vectors → ' + ('token-weighted' if whole_weight else 'equal') + ' reviews'
            rows, mass, influence = [], {}, {}
            for game in games:
                source = game['case_ids']; arrays = [inputs[condition][cid] for cid in source]; counts = [tokens[condition][cid] for cid in source]
                whole = [tokens['unsplit'][cid].sum() for cid in source] if whole_weight else None
                value, shares = game_mean(arrays, counts, mode, whole)
                rows.append(value); mass[str(game['appid'])] = dict(zip(source, shares.tolist()))
                removal = {}
                for j, cid in enumerate(source):
                    keep = [i for i in range(len(source)) if i != j]
                    without, _ = game_mean([arrays[i] for i in keep], [counts[i] for i in keep], mode, [whole[i] for i in keep] if whole is not None else None)
                    removal[cid] = float(1 - cosine(value[None, :], without[None, :])[0, 0])
                influence[str(game['appid'])] = removal
            game_vectors[key] = np.stack(rows)
            methods[key] = {'label': LABELS[condition] + ' · ' + description, 'condition': condition, 'family': 'centroid',
                            'reference': reference, 'score_name': 'Cosine of normalized game vectors',
                            'source_mass': mass, 'leave_one_review_out_drift': influence,
                            'scores': cosine(game_vectors[key], game_vectors[key]).tolist()}
        mixtures[condition] = {}
        for game in games:
            source = game['case_ids']
            v, w = balanced_mixture([inputs[condition][cid] for cid in source], [tokens[condition][cid] for cid in source])
            owners = []
            for cid in source:
                for j, row in enumerate(plan['mappings'][condition][cid]):
                    owners.append({'case_id': cid, 'section_index': j, 'mass': float(w[len(owners)])})
            if len(owners) != len(v):
                raise ValueError('Mixture ownership differs')
            mixtures[condition][game['appid']] = (v, w, owners)
        for family in ('maxsim', 'transport'):
            key = condition + '/' + family
            scores = np.eye(len(games)); evidence = {}; max_error = 0.
            for i in range(len(games)):
                for j in range(i + 1, len(games)):
                    a, wa, oa = mixtures[condition][appids[i]]; b, wb, ob = mixtures[condition][appids[j]]
                    if family == 'maxsim':
                        value = maxsim(a, wa, b, wb)
                        raw_scores = cosine(a, b)
                        pairs = [(float(wa[x] / 2), x, int(raw_scores[x].argmax())) for x in range(len(a))] + [(float(wb[y] / 2), int(raw_scores[:, y].argmax()), y) for y in range(len(b))]
                    else:
                        value, flow, error = transport(a, wa, b, wb); max_error = max(max_error, error)
                        raw_scores = cosine(a, b)
                        pairs = [(float(flow[x, y]), int(x), int(y)) for x, y in zip(*np.where(flow > 1e-9))]
                    scores[i, j] = scores[j, i] = value
                    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
                    evidence[str(appids[i]) + ':' + str(appids[j])] = [{'mass': mass, 'cosine': float(raw_scores[x, y]), 'left': oa[x], 'right': ob[y]} for mass, x, y in pairs[:8]]
            methods[key] = {'label': LABELS[condition] + ' · ' + ('Source-balanced best-section matching' if family == 'maxsim' else 'Source-balanced optimal alignment'),
                            'condition': condition, 'family': family, 'reference': 'unsplit/' + family,
                            'score_name': 'Symmetric weighted MaxSim' if family == 'maxsim' else 'Mass-constrained aligned cosine',
                            'scores': scores.tolist(), 'evidence': evidence, 'max_marginal_error': max_error}
    upper = np.triu_indices(len(games), 1)
    for key, method in methods.items():
        scores = np.asarray(method['scores']); ref = np.asarray(methods[method['reference']]['scores'])
        method['neighbors'] = {str(app): ranking(scores, appids, i) for i, app in enumerate(appids)}
        ref_ranks = [ranking(ref, appids, i) for i in range(len(games))]
        overlaps = [len({r['appid'] for r in method['neighbors'][str(app)][:5]} & {r['appid'] for r in ref_ranks[i][:5]}) / 5 for i, app in enumerate(appids)]
        method['summary'] = {'pair_score_spearman_to_own_control': float(spearmanr(scores[upper], ref[upper]).statistic),
                             'mean_pair_score': float(np.mean(scores[upper])), 'control_mean_pair_score': float(np.mean(ref[upper])),
                             'mean_top5_overlap_to_own_control': float(np.mean(overlaps)),
                             'changed_top1_games': sum(method['neighbors'][str(app)][0]['appid'] != ref_ranks[i][0]['appid'] for i, app in enumerate(appids)),
                             'mean_absolute_score_change_to_own_control': float(np.mean(np.abs(scores[upper] - ref[upper])))}
        if method['family'] == 'centroid':
            reference_vectors = game_vectors[method['reference']]
            drifts = np.clip(1 - np.einsum('id,id->i', game_vectors[key], reference_vectors, optimize=False), 0, 2)
            method['summary']['game_vector_drift'] = {'median': float(np.median(drifts)), 'max': float(drifts.max())}
    summary = {}
    for key, values in review_methods.items():
        scores = np.clip(np.einsum('id,id->i', values, review_methods['unsplit'], optimize=False), -1, 1)
        summary[key] = {'median_cosine_to_unsplit': float(np.median(scores)), 'min_cosine_to_unsplit': float(scores.min()),
                        'largest_movement_case': cases[int(scores.argmin())]['id']}
    paired_reviews = {}
    changed_indices = [i for i, c in enumerate(cases) if [(r['start'], r['end']) for r in plan['mappings']['thinking'][c['id']]] != [(r['start'], r['end']) for r in plan['mappings']['no-thinking'][c['id']]]]
    for kind in ('equal', 'tokens'):
        scores = np.clip(np.einsum('id,id->i', review_methods['thinking/' + kind], review_methods['no-thinking/' + kind], optimize=False), -1, 1)
        paired_reviews[kind] = {'median_cosine': float(np.median(scores)), 'min_cosine': float(scores.min()),
                                'changed_reviews': len(changed_indices), 'changed_only_median_cosine': float(np.median(scores[changed_indices])) if changed_indices else None,
                                'largest_disagreement_case': cases[int(scores.argmin())]['id']}
    paired_games = {}
    for mode in ('review_equal', 'review_tokens', 'flat_equal', 'flat_tokens', 'maxsim', 'transport'):
        a, b = methods['thinking/' + mode], methods['no-thinking/' + mode]
        av, bv = np.asarray(a['scores']), np.asarray(b['scores'])
        result = {'pair_score_spearman': float(spearmanr(av[upper], bv[upper]).statistic),
                  'changed_top1_games': sum(a['neighbors'][str(app)][0]['appid'] != b['neighbors'][str(app)][0]['appid'] for app in appids)}
        if a['family'] == 'centroid':
            dots = np.clip(np.einsum('id,id->i', game_vectors['thinking/' + mode], game_vectors['no-thinking/' + mode], optimize=False), -1, 1)
            result['median_game_vector_cosine'] = float(np.median(dots))
        paired_games[mode] = result
    data = {'panel': panel, 'embedding_base': str(base), 'model': plan['model'], 'template_text': plan['template_text'],
            'games': games, 'review_methods': review_meta, 'review_method_order': review_keys, 'review_summary': summary,
            'review_evidence': review_evidence, 'review_neighbors': review_neighbors,
            'review_similarities': {key: cosine(values, values).tolist() for key, values in review_methods.items()}, 'methods': methods,
            'paired_review_comparisons': paired_reviews, 'paired_game_comparisons': paired_games,
            'scope': 'Matched sampled reviews only: 2–3 per game, 12 games, 11 possible neighbors. Original-space comparisons, not catalog retrieval quality or human relevance scores.',
            'notes': ['All 30 whole reviews and both segmentations freshly embedded with the same cached Qwen4B revision and current MPS policy. The historical review-only template is retained.',
                      'Identical rendered inputs share one embedding, but each source occurrence retains its own review membership and mass.',
                      'Hierarchical means normalize each review before equal-review game pooling. Flat controls deliberately expose section-count or token-length source weighting.',
                      'Both mixture methods give every source review mass 1/N, distributed over its sections by source text tokens. Balanced alignment enforces both marginal masses.',
                      'Best-section matching can benefit from more target sections; its source weights do not remove this target-count bias. Optimal alignments may be nonunique.',
                      'Every method is compared with its own unsplit scoring control. Cosine centroids, MaxSim and transport scores have different meanings; raw score changes across families are not interchangeable.',
                      'No game metadata, provenance IDs or new separator markers are added to embedding inputs. Only the existing review-only heading and exact source text enter the model. Token weights exclude headings, special tokens and padding.',
                      'Review-neighbor lists exclude the entire query review. No semantic ground truth, clustering, fitted weights, UMAP or dataset-database updates are introduced.']}
    return data, plan, raw, review_methods, game_vectors


def export_database(path, plan, raw):
    """Local experiment provenance database; vectors are raw little-endian float32."""
    template_id = hashlib.sha256(plan['template_text'].encode()).hexdigest()
    recipe = {'model': plan['model'], 'template_id': template_id, 'configuration': 'One exact document per whole review or section; common matched recipe'}
    recipe_json = json.dumps(recipe, sort_keys=True)
    recipe_id = hashlib.sha256(recipe_json.encode()).hexdigest()
    with sqlite3.connect(path) as conn:
        conn.execute('PRAGMA foreign_keys=ON')
        conn.executescript('''CREATE TABLE embedding_templates(template_id TEXT PRIMARY KEY,text TEXT NOT NULL);
        CREATE TABLE embedding_recipes(recipe_id TEXT PRIMARY KEY,template_id TEXT REFERENCES embedding_templates,configuration_json TEXT NOT NULL);
        CREATE TABLE documents(document_id TEXT PRIMARY KEY,recipe_id TEXT REFERENCES embedding_recipes,text TEXT NOT NULL,content_text TEXT NOT NULL,content_tokens INTEGER,input_tokens INTEGER,dimensions INTEGER,dtype TEXT,embedding BLOB NOT NULL,embedding_sha256 TEXT NOT NULL);
        CREATE TABLE source_reviews(case_id TEXT PRIMARY KEY,appid INTEGER,review_id INTEGER,title TEXT,text TEXT NOT NULL,text_sha256 TEXT);
        CREATE TABLE occurrences(condition TEXT,case_id TEXT REFERENCES source_reviews,section_index INTEGER,source_start INTEGER,source_end INTEGER,document_id TEXT REFERENCES documents,PRIMARY KEY(condition,case_id,section_index));''')
        conn.execute('INSERT INTO embedding_templates VALUES (?,?)', (template_id, plan['template_text']))
        conn.execute('INSERT INTO embedding_recipes VALUES (?,?,?)', (recipe_id, template_id, recipe_json))
        for doc, vector in zip(plan['documents'], raw):
            blob = np.asarray(vector, dtype='<f4').tobytes()
            conn.execute('INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)', (doc['id'], recipe_id, doc['text'], doc['content_text'], doc['content_tokens'], doc['input_tokens'], len(vector), '<f4', blob, hashlib.sha256(blob).hexdigest()))
        for case in plan['panel']['cases']:
            conn.execute('INSERT INTO source_reviews VALUES (?,?,?,?,?,?)', (case['id'], case['appid'], case['review_id'], case['title'], case['text'], case['text_sha256']))
        for condition, mapping in plan['mappings'].items():
            for cid, rows in mapping.items():
                conn.executemany('INSERT INTO occurrences VALUES (?,?,?,?,?,?)', [(condition, cid, row['section_index'], row['start'], row['end'], row['document_id']) for row in rows])


def figures(data, output):
    os.environ.setdefault('XDG_CACHE_HOME', tempfile.mkdtemp(prefix='split-embedding-xdg-'))
    os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='split-embedding-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = [g['title'] if len(g['title']) <= 25 else g['title'][:23] + '…' for g in data['games']]
    keys = ['unsplit/review_equal', 'thinking/review_equal', 'thinking/review_tokens', 'no-thinking/review_tokens']
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), layout='constrained')
    for ax, key in zip(axes.flat, keys):
        values = np.asarray(data['methods'][key]['scores']); values[np.diag_indices(len(values))] = np.nan
        image = ax.imshow(values, vmin=0, vmax=1, cmap='viridis')
        ax.set_title(key); ax.set_xticks(range(len(labels)), labels, rotation=65, ha='right', fontsize=7); ax.set_yticks(range(len(labels)), labels, fontsize=7)
    fig.colorbar(image, ax=axes.ravel().tolist(), label='Original-space game cosine (self omitted)', shrink=.65)
    fig.savefig(output / 'game-cosines.png', dpi=160); plt.close(fig)


def build(base, output):
    if output.exists():
        raise FileExistsError(output)
    data, plan, raw, review_vectors, game_vectors = compute(base)
    output.mkdir(parents=True)
    save(output / 'metrics.json', data)
    np.savez(output / 'pooled-vectors.npz', review_methods=np.asarray(list(review_vectors)), review_vectors=np.stack(list(review_vectors.values())),
             case_ids=np.asarray([c['id'] for c in plan['panel']['cases']]), game_methods=np.asarray(list(game_vectors)),
             game_vectors=np.stack(list(game_vectors.values())), appids=np.asarray([g['appid'] for g in data['games']]))
    export_database(output / 'embeddings.sqlite', plan, raw)
    figures(data, output)
    from render_split_embeddings import render
    (output / 'index.html').write_text(render(data), encoding='utf-8')
    files = ('metrics.json', 'pooled-vectors.npz', 'embeddings.sqlite', 'game-cosines.png', 'index.html')
    manifest = {'status': 'complete', 'kind': 'split_embedding_geometry_comparison', 'base': str(base),
                'software': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'transport_solver': 'scipy.optimize.linprog / HiGHS'},
                'inputs': {str(base / name): digest(base / name) for name in ('plan.json', 'embeddings.npz', 'runtime.json')},
                'implementation_sha256': {name: digest(ROOT / name) for name in ('analyze_split_embeddings.py', 'split_embedding_math.py', 'render_split_embeddings.py', 'embed_split_reviews.py')},
                'files': {name: digest(output / name) for name in files},
                'checks': ['All source/input/cache checksums and matched recipe', 'Whole-review and section memberships preserved', 'Source-balanced mixture mass and optimal transport marginals', 'Unsplit sections reuse the identical control vector']}
    save(output / 'manifest.json', manifest)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT / 'outputs/id-validation-v1/embedding-comparison')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = build(args.base.resolve(), args.output.resolve())
    print(json.dumps({'reviews': data['review_summary'], 'games': {k: v['summary'] for k, v in data['methods'].items()}}, indent=2))
