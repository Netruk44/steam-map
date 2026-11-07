#!/usr/bin/env python3
"""Project pooled profiles and bundle a copy of the existing Plotly application."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import numpy as np
from tqdm import tqdm
from common import (REPO, GAME_PREDICATE, GAME_TYPE_PREDICATE, BANNED_CONTENT_PREDICATE,
    BANNED_CONTENT_DESCRIPTORS, connect, digest, dumps, file_sha, meta, population, primary_tables, save, writer, check_vectors)


def export_state(previous, identity, config, output):
    """Recipe settings stay pinned; a different profile bank refits the maps."""
    if previous is None:
        return {'identity': identity, 'projection_config': config, 'maps': {}, 'status': 'running'}
    old = previous['identity']
    pinned = previous.get('projection_config')
    if pinned is None:
        # Version-one exports recorded capped neighbor counts, not requested ones.
        compatible = (old['seeds'] == identity['seeds'] and old['min_dist'] == identity['min_dist']
            and old['n_epochs'] == identity['n_epochs'] and old['software'] == identity['software']
            and old['metric'] == 'cosine' and old['pca'] is None
            and old['dimension'] == identity['dimension']
            and old['n_neighbors'] == min(config['neighbors'], old['games'] - 1))
        if not compatible:
            raise ValueError('Projection settings differ; use a new --output directory')
    elif pinned != config:
        raise ValueError('Projection settings differ; use a new --output directory')
    if old['profiles_sha256'] == identity['profiles_sha256']:
        return {**previous, 'identity': identity, 'projection_config': config}
    archive = output / 'history' / old['profiles_sha256']
    archive.mkdir(parents=True, exist_ok=True)
    for seed, record in previous['maps'].items():
        name = f'map-seed-{int(seed)}.json'
        src = output / 'data' / name
        if file_sha(src) != record['sha256']:
            raise ValueError('Prior projection changed; refusing to archive or replace it')
        shutil.copyfile(src, archive / name)
    save(archive / 'export.json', previous)
    if (output / 'data/shared.json').exists():
        shutil.copyfile(output / 'data/shared.json', archive / 'shared.json')
    return {'identity': identity, 'projection_config': config, 'maps': {}, 'status': 'running',
            'previous_profiles_sha256': old['profiles_sha256']}


def app_detail(app, raw):
    return {'appid': app, 'price': (raw.get('price_overview') or {}).get('final_formatted', 'unknown'),
            'platforms': [k for k, v in (raw.get('platforms') or {}).items() if v] or ['unknown'],
            'screenshots': [raw.get('header_image') or f'https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{app}/header.jpg'] +
                           [s['path_thumbnail'] for s in (raw.get('screenshots') or []) if isinstance(s, dict) and s.get('path_thumbnail')],
            'categories': [r['description'] for r in (raw.get('genres') or []) + (raw.get('categories') or []) if isinstance(r, dict) and r.get('description')] or ['unknown'],
            'release_date': (raw.get('release_date') or {}).get('date', '-'),
            'review_description': raw.get('_review_description') or 'unknown', 'tags': raw.get('_tags') or []}


def _export(args):
    output = args.output.resolve()
    marker = output / '.review-map-export.json'
    if output.exists() and any(p.name != '.export.writer.lock' for p in output.iterdir()) and not marker.exists() and not (output / 'export.json').exists():
        raise ValueError('Output is not an empty directory or an existing pipeline export; refusing to replace unrelated files')
    if marker.exists() and json.loads(marker.read_text())['run'] != str(args.run.resolve()):
        raise ValueError('Export output belongs to another source dataset')
    output.mkdir(parents=True, exist_ok=True)
    save(marker, {'run': str(args.run.resolve())})
    with connect(args.run, readonly=True) as db:
        db.execute('BEGIN')
        n = db.execute(f'SELECT COUNT(*) FROM profiles p JOIN games g USING(appid) WHERE {GAME_PREDICATE}').fetchone()[0]
        manifest_path = output / 'export.json'
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        if n == 0 and previous is None:
            print('No pooled apps confirmed as games currently available; nothing to export in this invocation')
            return
        import hashlib
        h = hashlib.sha256()
        appids = []
        dimension = db.execute(f'SELECT p.dimension FROM profiles p JOIN games g USING(appid) WHERE {GAME_PREDICATE} LIMIT 1').fetchone()
        dim = dimension[0] if dimension else previous['identity']['dimension']
        profile_path = output / 'profiles.npy'
        # Bounded storage: N x D file, never an N x N distance matrix.
        if n:
            values = np.lib.format.open_memmap(output / 'profiles.tmp.npy', mode='w+', dtype='float32', shape=(n, dim))
        else:
            values = np.empty((0, dim), dtype='float32')
            np.save(output / 'profiles.tmp.npy', values)
        shared = {}
        for i, r in enumerate(tqdm(db.execute(f'SELECT p.*,g.label,g.total_reviews,g.review_score FROM profiles p JOIN games g USING(appid) WHERE {GAME_PREDICATE} ORDER BY appid'), total=n, desc='Export game profiles', smoothing=0)):
            values[i] = check_vectors(r['vector'], r['dimension'], r['sha'])
            appids.append(r['appid'])
            h.update(dumps([r['appid'], r['sha']]).encode())
            shared[str(r['appid'])] = {'label': r['label'], 'total_reviews': r['total_reviews'], 'review_score': r['review_score']}
        if n:
            values.flush()
        del values
        identity = {'version': 1, 'profiles_sha256': h.hexdigest(), 'games': n, 'dimension': dim,
                    'seeds': args.seeds, 'n_neighbors': max(0, min(args.neighbors, n - 1)), 'min_dist': args.min_dist,
                    'n_epochs': args.epochs, 'metric': 'cosine', 'init': 'fixed' if n <= 2 else ('random' if n <= 4 else 'spectral'),
                    'pca': None, 'app_eligibility': {'field': 'Steam app type', 'equals': 'game',
                        'banned_content_descriptors': list(BANNED_CONTENT_DESCRIPTORS)},
                    'implementation_sha256': file_sha(Path(__file__)),
                    'software': {n: importlib.metadata.version(n) for n in ['numpy', 'scikit-learn', 'umap-learn']}}
        config = {'version': 1, 'dimension': dim, 'seeds': args.seeds, 'neighbors': args.neighbors,
                  'min_dist': args.min_dist, 'epochs': args.epochs, 'metric': 'cosine', 'pca': None,
                  'init_policy': 'random for <=4 games, otherwise spectral', 'software': identity['software']}
        try:
            previous = export_state(previous, identity, config, output)
        except BaseException:
            (output / 'profiles.tmp.npy').unlink()
            raise
        previous['source_revision'] = meta(db, 'source_revision')
        previous['quarantine_revision'] = meta(db,'quarantine_revision',0)
        previous['source_population'] = population(db)
        previous['pipeline_status_at_export'] = {name: meta(db, name + '_status', 'not started')
            for name in ['source_sync', 'segmentation', 'resolve', 'packing', 'embedding', 'pooling']}
        save(manifest_path, previous)
        (output / 'profiles.tmp.npy').replace(profile_path)
        values = np.load(profile_path, mmap_mode='r' if n else None)
        data = output / 'data'
        data.mkdir(exist_ok=True)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='profile_inputs'").fetchone():
            for row in db.execute('SELECT appid,embedded_pages,total_pages,source_tokens FROM profile_inputs'):
                if str(row[0]) in shared:
                    shared[str(row[0])].update(embedded_pages=row[1], total_pages=row[2], embedded_source_tokens=row[3])
        save(data / 'shared.json', shared)
        entries = []
        packing = meta(db, 'packing_config', {'target_tokens': 512})
        for r in tqdm(db.execute(f'SELECT g.* FROM games g JOIN profiles p USING(appid) WHERE {GAME_PREDICATE} ORDER BY appid'), total=n, desc='Export game metadata', smoothing=0):
            app = str(r['appid'])
            dest = data / app[0] / app[:2]
            dest.mkdir(parents=True, exist_ok=True)
            save(dest / (app + '.json'), app_detail(r['appid'], json.loads(r['details'])))
        primary, _ = primary_tables(db)
        exclusion_query = f"""SELECT g.appid,g.label,CASE
            WHEN COALESCE(json_extract(g.details,'$.type'),'')='' THEN 'app type not yet available'
            WHEN NOT ({GAME_TYPE_PREDICATE}) THEN 'excluded app type: ' || json_extract(g.details,'$.type')
            WHEN ({BANNED_CONTENT_PREDICATE}) THEN 'excluded content descriptors: 3/4'
            WHEN NOT EXISTS(SELECT 1 FROM reviews r WHERE r.appid=g.appid) THEN 'no nonblank stored reviews'
            WHEN NOT EXISTS(SELECT 1 FROM {primary} r WHERE r.appid=g.appid) THEN 'all stored reviews quarantined'
            WHEN NOT EXISTS(SELECT 1 FROM pages p WHERE p.appid=g.appid) THEN 'no packed pages currently available'
            WHEN NOT EXISTS(SELECT 1 FROM pages p JOIN vectors v ON v.document_sha=p.document_sha WHERE p.appid=g.appid)
                THEN 'no embedded pages currently available'
            ELSE 'not yet pooled' END
            FROM games g WHERE COALESCE(json_extract(g.details,'$.type'),'')!='game'
                OR ({BANNED_CONTENT_PREDICATE}) OR appid NOT IN (SELECT appid FROM profiles)
            ORDER BY appid"""
        excluded = [{'appid': r[0], 'label': r[1], 'reason': r[2]} for r in db.execute(exclusion_query)]
        save(output / 'excluded-games.json', excluded)
        # End the source read transaction before UMAP; a long projection must
        # not pin the embedding/import WAL while other stages keep committing.
    db.close()
    for seed in tqdm(args.seeds, desc='Projection seeds', smoothing=0):
        filename = f'map-seed-{seed}.json'
        path = data / filename
        old = previous['maps'].get(str(seed))
        if old:
            if file_sha(path) != old['sha256']:
                raise ValueError('Completed projection changed')
        else:
            if n <= 2:
                xy = np.zeros((n, 2), dtype=np.float32)
                xy[:, 0] = np.arange(n)
            else:
                import umap
                projector = umap.UMAP(n_neighbors=identity['n_neighbors'], min_dist=args.min_dist,
                    n_components=2, metric='cosine', random_state=seed, init=identity['init'], n_epochs=args.epochs,
                    n_jobs=1, verbose=True, tqdm_kwds={'smoothing': 0, 'desc': f'UMAP seed {seed}'})
                xy = projector.fit_transform(values)
            if xy.shape != (n, 2) or not np.isfinite(xy).all():
                raise ValueError('Invalid UMAP output')
            save(path, {'xs': xy[:, 0].tolist(), 'ys': xy[:, 1].tolist(), 'appids': appids})
            previous['maps'][str(seed)] = {'sha256': file_sha(path)}
            save(manifest_path, previous)
        entries.append({'id': f'snippet-pages-{seed}', 'label': f'Snippet pages · seed {seed} [{n:,} games]',
                        'file': './data/' + filename, 'notes': f'Qwen3-Embedding-4B; review-only snippets in shuffled {packing["target_tokens"]}-token pages; page source-token-weighted game means. UMAP coordinates are a projection, not original cosine distance.'})
    # Bundle, do not alter the original Plotly dataset manifest or shared metadata.
    viewer = REPO / '12_plotly-map'
    for filename in ['index.html', 'index.js', 'index.css']:
        shutil.copyfile(viewer / filename, output / filename)
    for name in ['modules', 'icons']:
        shutil.copytree(viewer / name, output / name, dirs_exist_ok=True)
    config = (output / 'modules/config.js').read_text()
    config, count = re.subn(r'export const datasetManifest = \[.*?\n\];', lambda _: 'export const datasetManifest = ' + json.dumps(entries, ensure_ascii=True, indent=2) + ';', config, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Plotly manifest format changed')
    (output / 'modules/config.js').write_text(config)
    html = (output / 'index.html').read_text()
    html = re.sub(r'<p>This is an embedding-based map.*?</p>', '<p>This map uses review-only snippet pages from the captured source revision. The dataset selector describes the representation and projection seed.</p>', html, count=1, flags=re.S)
    html = re.sub(r'<p>The full dataset contains.*?</p>', f'<p>This export contains {n:,} games with currently available pooled review data.</p>', html, count=1, flags=re.S)
    (output / 'index.html').write_text(html)
    save(output / 'manifest-entries.json', entries)
    previous.update(status='complete', profiles_file_sha256=file_sha(profile_path),
                    excluded_games=len(excluded), manifest_entries=entries,
                    note='Uses the existing Plotly app contract. Serve this directory over HTTP; the inherited Plotly CDN and images require network access.')
    save(manifest_path, previous)
    print(f'Serve with: python3 -m http.server 8000 --directory {output}')


def export(args):
    with writer(args.output.resolve(), 'export'):
        _export(args)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--neighbors', type=int, default=10)
    p.add_argument('--min-dist', type=float, default=.01)
    p.add_argument('--epochs', type=int, default=500)
    a = p.parse_args()
    if a.neighbors < 2 or not 0 <= a.min_dist <= 1 or a.epochs < 1 or any(s < 0 for s in a.seeds) or len(set(a.seeds)) != len(a.seeds):
        p.error('Invalid UMAP settings or duplicate seeds')
    export(a)
