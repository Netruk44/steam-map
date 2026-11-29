#!/usr/bin/env python3
"""Project pooled profiles and bundle a copy of the existing Plotly application."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from contextlib import closing
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import numpy as np
from tqdm import tqdm
from common import (REPO, GAME_PREDICATE, GAME_TYPE_PREDICATE, BANNED_CONTENT_PREDICATE,
    BANNED_CONTENT_DESCRIPTORS, connect, digest, dumps, file_sha, meta, population, primary_tables, save, writer, check_vectors, ProgressFile, table_exists)
from map_projection import execution_options, perspectives
from map_embeddings import REVIEW_ONLY, load_settings, membership_policy, snapshot_profiles, snapshot_profiles_many


VIEWER_FILES = ('index.html', 'index.js', 'index.css')
VIEWER_DIRECTORIES = ('modules', 'icons')
DEPLOYMENT_PATHS = (*VIEWER_FILES, *VIEWER_DIRECTORIES, 'data')
BATCH_MARKER = '.projection-batch.json'


def deployment_destination(output, destination):
    from shared.storage.paths import validate_destination
    destination = validate_destination(destination)
    output = output.resolve()
    if destination == output or output in destination.parents:
        raise ValueError('Deployment bundle must be outside the export directory')
    if not destination.parent.is_dir():
        raise ValueError('Deployment bundle parent directory must exist')
    if destination.is_dir():
        raise ValueError('Deployment bundle destination must be a file')
    return destination


def write_deployment_bundle(output, destination):
    """Publish only serving assets, with paths relative to the web root."""
    destination = deployment_destination(output, destination)
    with tempfile.NamedTemporaryFile(dir=destination.parent,
            prefix=destination.name + '.', suffix='.tmp', delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with tarfile.open(path, 'w:gz', compresslevel=6) as archive:
            for name in DEPLOYMENT_PATHS:
                archive.add(output / name, arcname=name)
        path.chmod(0o644)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return destination


def export_state(previous, identity, config, output, coordinate_data=None):
    """Recipe settings stay pinned; a different profile bank refits the maps."""
    if previous is None:
        return {'identity': identity, 'projection_config': config, 'maps': {}, 'status': 'running'}
    old = previous['identity']
    pinned = previous.get('projection_config')
    upgrade=False
    if pinned is None:
        # Version-one exports recorded capped neighbor counts, not requested ones.
        compatible = (old['seeds'] == identity['seeds'] and old['min_dist'] == identity['min_dist']
            and old['n_epochs'] == identity['n_epochs']
            and old['metric'] == 'cosine' and old['pca'] is None
            and old['dimension'] == identity['dimension']
            and old['n_neighbors'] == min(config['neighbors'], old['games'] - 1))
        if not compatible:
            raise ValueError('Projection settings differ; use a new --output directory')
        upgrade=config.get('version')==2
        if not upgrade and old['software']!=identity['software']:
            raise ValueError('Projection settings differ; use a new --output directory')
    elif pinned != config:
        # One-time migration of the explicitly requested 0.5 -> 0.6 layout.
        # Keep the normal output URL, but archive all old perspectives first.
        upgrade=(pinned.get('version',1)==1 and config.get('version')==2 and
            all(pinned.get(k)==config.get(k) for k in
                ['dimension','seeds','neighbors','min_dist','epochs','metric','pca']))
        if not upgrade:raise ValueError('Projection settings differ; use a new --output directory')
    if old['profiles_sha256'] == identity['profiles_sha256'] and not upgrade:
        return {**previous, 'identity': identity, 'projection_config': config}
    archive = output / 'history' / old['profiles_sha256']
    if upgrade:archive=archive/('projection-'+digest(dumps(pinned or old))[:12])
    archive.mkdir(parents=True, exist_ok=True)
    for seed, record in previous['maps'].items():
        name = f'map-seed-{int(seed)}.json'
        src = (coordinate_data or output / 'data') / name
        if file_sha(src) != record['sha256']:
            raise ValueError('Prior projection changed; refusing to archive or replace it')
        shutil.copyfile(src, archive / name)
    save(archive / 'export.json', previous)
    if (output / 'data/shared.json').exists():
        shutil.copyfile(output / 'data/shared.json', archive / 'shared.json')
    return {'identity': identity, 'projection_config': config, 'maps': {}, 'status': 'running',
            'previous_profiles_sha256': old['profiles_sha256'],
            **({'previous_projection_config':pinned,'projection_migration':'UMAP 0.6 parallel Adam'} if upgrade else {})}


def app_detail(app, raw):
    return {'appid': app, 'price': (raw.get('price_overview') or {}).get('final_formatted', 'unknown'),
            'platforms': [k for k, v in (raw.get('platforms') or {}).items() if v] or ['unknown'],
            'screenshots': [raw.get('header_image') or f'https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{app}/header.jpg'] +
                           [s['path_thumbnail'] for s in (raw.get('screenshots') or []) if isinstance(s, dict) and s.get('path_thumbnail')],
            'categories': [r['description'] for r in (raw.get('genres') or []) + (raw.get('categories') or []) if isinstance(r, dict) and r.get('description')] or ['unknown'],
            'release_date': (raw.get('release_date') or {}).get('date', '-'),
            'coming_soon': (raw.get('release_date') or {}).get('coming_soon'),
            'review_description': raw.get('_review_description') or 'unknown', 'tags': raw.get('_tags') or []}


def save_metadata(path,value, fingerprint=None):
    """Preserve identical files/HTTP timestamps instead of rewriting 100k files."""
    payload=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    if fingerprint is not None:
        fingerprint.update(f'{path.stem}:'.encode() + hashlib.sha256(payload).digest())
    try:
        if path.read_bytes()==payload:return False
    except FileNotFoundError:pass
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(payload);tmp.replace(path)
    return True


def bundle_viewer(output, entries, index_html=None):
    """Copy the selected HTML verbatim; only generate the dataset manifest."""
    viewer = REPO / '12_plotly-map'
    for filename in VIEWER_FILES:
        source = Path(index_html) if filename == 'index.html' and index_html else viewer / filename
        if source.resolve() != (output / filename).resolve():
            shutil.copyfile(source, output / filename)
    for name in VIEWER_DIRECTORIES:
        shutil.copytree(viewer / name, output / name, dirs_exist_ok=True)
    config = (output / 'modules/config.js').read_text()
    config, count = re.subn(r'export const datasetManifest = \[.*?\n\];', lambda _: 'export const datasetManifest = ' + json.dumps(entries, ensure_ascii=True, indent=2) + ';', config, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Plotly manifest format changed')
    (output / 'modules/config.js').write_text(config)


def build_filters(data, *, shared_path=None, check_cancel=lambda: None):
    from importlib import util as import_util
    builder_path=Path(__file__).with_name('make_filter_indexes.py')
    spec=import_util.spec_from_file_location('map_filter_builder',builder_path)
    builder=import_util.module_from_spec(spec);spec.loader.exec_module(builder)
    def records():
        for record in builder.exported_records(data, shared_path=shared_path):
            check_cancel()
            yield record
    builder.write_indexes(builder.build_indexes(records()), data/'filters', check_cancel=check_cancel)


def claim_output(args, output):
    marker = output / '.review-map-export.json'
    if output.exists() and any(p.name not in ['.export.writer.lock','export-progress.json'] for p in output.iterdir()) and not marker.exists() and not (output / 'export.json').exists():
        raise ValueError('Output is not an empty directory or an existing pipeline export; refusing to replace unrelated files')
    from shared.storage.runtime import ACTIVE
    active=ACTIVE.get()
    owner={'dataset_identity':active['identity']} if active else {'run':str(args.run.resolve())}
    if marker.exists():
        prior_owner=json.loads(marker.read_text())
        if prior_owner != owner:
            legacy=None
            if active:
                with connect(args.run,readonly=True) as check:legacy=meta(check,'legacy_catalogue_path')
            if not active or prior_owner != {'run':legacy}:
                raise ValueError('Export output belongs to another source dataset')
            archive=output/'history';archive.mkdir(exist_ok=True)
            save(archive/'original-source-owner.json',prior_owner)
    output.mkdir(parents=True, exist_ok=True)
    save(marker, owner)


def capture_projection_inputs(args, definition, output, metadata_data, metadata_output, fallback_dimension):
    return capture_snapshot_group(args.run, [(definition, output, metadata_data, fallback_dimension)],
                                  metadata_output=metadata_output)[0]


def capture_snapshot_group(run, jobs, *, metadata_output=None, stop=None, single_pass=False,
                           shared_data=None):
    def check_cancel():
        if stop is not None and stop.is_set():
            raise InterruptedError('Snapshot cancelled')

    def metadata_writer(directory, timings, fingerprint):
        directories = set()
        def write(app, details):
            check_cancel()
            app = str(app)
            dest = directory / app[0] / app[:2]
            if dest not in directories:
                dest.mkdir(parents=True, exist_ok=True)
                directories.add(dest)
            changed = save_metadata(dest / (app + '.json'), app_detail(int(app), json.loads(details)), fingerprint)
            timings['metadata_files_written' if changed else 'metadata_files_reused'] += 1
        return write

    with closing(connect(run, readonly=True)) as db:
        if stop is not None:
            db.set_progress_handler(stop.is_set, 10000)
        db.execute('BEGIN')
        timings = [dict(metadata_files_written=0, metadata_files_reused=0) for _ in jobs]
        owners = {}
        fingerprints = {}
        targets = []
        if shared_data is not None:
            shared_stats = dict(metadata_files_written=0, metadata_files_reused=0)
            shared_fingerprint = hashlib.sha256()
            write_detail = metadata_writer(shared_data, shared_stats, shared_fingerprint)
            written = set()

            def write_once(app, details):
                if app not in written:
                    write_detail(app, details)
                    written.add(app)

        for (definition, output, directory, fallback), stats in zip(jobs, timings):
            policy = membership_policy(definition)
            callback = None
            if shared_data is not None:
                callback = write_once
            elif policy not in owners:
                owners[policy] = output
                fingerprints[policy] = hashlib.sha256()
                callback = metadata_writer(directory, stats, fingerprints[policy])
            targets.append((definition, output, fallback, callback))
        if single_pass or stop is not None or shared_data is not None:
            snapshots = snapshot_profiles_many(db, targets, check_cancel)
        else:
            snapshots = [snapshot_profiles(db, *targets[0])]

        population_stats = population(db)
        if shared_data is not None:
            shared = {}
            for snapshot in snapshots:
                shared.update(snapshot['shared'])
            shared = dict(sorted(shared.items(), key=lambda item: int(item[0])))
            add_profile_coverage(db, shared)
            save(shared_data / 'shared.json', shared)
            build_filters(shared_data, check_cancel=check_cancel)
            save(shared_data / 'game-details-fingerprint.json', {
                'version': 1, 'sha256': shared_fingerprint.hexdigest()})
            timings[0].update(shared_stats)
        metadata_sources = {}
        exclusions = {}
        results = []
        for (definition, output, _, _), snapshot, stats in zip(jobs, snapshots, timings):
            policy = membership_policy(definition)
            source = None
            if shared_data is None:
                snapshot['game_details_sha256'] = fingerprints[policy].hexdigest()
                members = tuple(snapshot['appids'])
                if members in metadata_sources:
                    source, shared = metadata_sources[members]
                    snapshot['shared'] = shared
                else:
                    metadata_sources[members] = (output, snapshot['shared'])
                if owners[policy] != output:
                    copy_snapshot_metadata(owners[policy], output, snapshot['appids'],
                                           filters=False, check_cancel=check_cancel)
                if source is not None and metadata_output is None:
                    copy_snapshot_filters(source, output, check_cancel)
                if owners[policy] != output or source is not None:
                    stats['metadata_snapshot_reused'] = True
            results.append(finish_snapshot(db, definition, output, metadata_output, snapshot, stats,
                                           check_cancel, population_stats, reuse_shared=source is not None,
                                           excluded=exclusions.get(policy), shared_batch=shared_data is not None))
            exclusions[policy] = results[-1][-1][1]
        return results


def add_profile_coverage(db, shared):
    if table_exists(db, 'profile_inputs'):
        for row in db.execute('SELECT appid,embedded_pages,total_pages,source_tokens FROM profile_inputs'):
            if (summary := shared.get(str(row[0]))) is not None:
                summary.update(embedded_pages=row[1], total_pages=row[2], embedded_source_tokens=row[3])


def finish_snapshot(db, definition, output, metadata_output, snapshot, timings, check_cancel,
                    population_stats, *, reuse_shared=False, excluded=None, shared_batch=False):
    check_cancel()
    shared = snapshot['shared']
    provenance = {}
    provenance['source_revision'] = meta(db, 'source_revision')
    provenance['quarantine_revision'] = meta(db,'quarantine_revision',0)
    provenance['embedding_recipes'] = snapshot['recipes']
    provenance['embedding_coverage'] = snapshot['coverage']
    provenance['source_population'] = population_stats
    provenance['pipeline_status_at_export'] = {name: meta(db, name + '_status', 'not started')
        for name in ['source_sync', 'segmentation', 'resolve', 'packing', 'embedding', 'pooling']}
    if not shared_batch:
        if not reuse_shared:
            add_profile_coverage(db, shared)
        shared_path = output / 'data/shared.snapshot.json'
        save(shared_path, shared)
        if metadata_output is None and not reuse_shared:
            build_filters(output / 'data', shared_path=shared_path, check_cancel=check_cancel)
    if excluded is None:
        excluded = projection_exclusions(db, definition, shared)
    packing = meta(db, 'packing_config', {'target_tokens': 512})
    return snapshot, provenance, timings, (packing, excluded)


def projection_exclusions(db, definition, shared):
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
    if not definition['store_weight']:
        excluded = [{'appid': r[0], 'label': r[1], 'reason': r[2]} for r in db.execute(exclusion_query)]
    else:
        excluded = [{'appid': r['appid'], 'label': r['label'], 'reason':
            'excluded app type or content descriptors' if not r['eligible'] else
            ('requires current review and store embeddings' if membership_policy(definition) == 'both'
             else 'no current embedding for selected representation')}
            for r in db.execute(f'SELECT g.appid,g.label,({GAME_PREDICATE}) AS eligible FROM games g ORDER BY g.appid')
            if str(r['appid']) not in shared]

    return excluded


def _clonefile():
    if sys.platform != 'darwin':
        return None
    clone = getattr(ctypes.CDLL(None), 'clonefile', None)
    if clone is not None:
        clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
        clone.restype = ctypes.c_int
    return clone


CLONE_FILE = _clonefile()


def copy_snapshot_file(source, target):
    temporary = target.with_suffix(target.suffix + '.snapshot.tmp')
    try:
        temporary.unlink(missing_ok=True)
        if CLONE_FILE is None or CLONE_FILE(os.fsencode(source), os.fsencode(temporary), 0) != 0:
            shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def snapshot_file_copier(source, output, check_cancel):
    def copy(relative):
        check_cancel()
        copy_snapshot_file(source / relative, output / relative)
    return copy


def copy_snapshot_metadata(source, output, appids, *, filters=True, check_cancel=lambda: None):
    copy = snapshot_file_copier(source, output, check_cancel)
    # A later rerun replaces these files independently in each bundle.
    for app in appids:
        app = str(app)
        relative = Path('data', app[0], app[:2], app + '.json')
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        copy(relative)
    if filters:
        copy_snapshot_filters(source, output, check_cancel)


def copy_snapshot_filters(source, output, check_cancel):
    copy = snapshot_file_copier(source, output, check_cancel)
    filters = Path('data/filters')
    (output / filters).mkdir(exist_ok=True)
    index = json.loads((source / filters / 'manifest.json').read_text())
    for record in index['categories'].values():
        for suffix in ('', '.gz', '.br'):
            relative = filters / (record['url'] + suffix)
            if (source / relative).is_file():
                copy(relative)
    copy(filters / 'manifest.json')


def copy_projection_inputs(source, output, appids):
    copy_snapshot_metadata(source, output, appids)
    copy_snapshot_file(source / 'profiles.npy', output / 'profiles.tmp.npy')


def _export(args, progress=None, *, definition=REVIEW_ONLY, metadata_output=None, prepared=None,
            coordinate_data=None):
    started=time.perf_counter();timings={'maps':[]}
    output = args.output.resolve()
    claim_output(args, output)
    data = output / 'data'
    shared_batch = coordinate_data is not None
    coordinates = coordinate_data if shared_batch else data
    coordinates.mkdir(parents=True, exist_ok=True)
    if not shared_batch:
        metadata_data = (metadata_output or output) / 'data'
        metadata_data.mkdir(exist_ok=True)
    repulsion=getattr(args,'repulsion',4.)
    if not np.isfinite(repulsion) or repulsion<=0:raise ValueError('Repulsion must be finite and positive')
    options=execution_options(args,len(args.seeds))
    if progress:
        phase = 'snapshotting profiles' if prepared is None else (
            'publishing prepared snapshot' if prepared[0] == output else 'copying prepared profile bank')
        progress.update({**progress.latest, 'phase': phase, **options}, force=True)
    manifest_path = output / 'export.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous is not None and 'identity' not in previous:
        raise ValueError('This is a settings collection; rerun with --settings or use a new output')
    fallback = previous['identity']['dimension'] if previous else 0
    source = output
    if prepared is None:
        snapshot, provenance, snapshot_timings, metadata = capture_projection_inputs(
            args, definition, output, metadata_data, metadata_output, fallback)
    else:
        source, elapsed, (snapshot, provenance, snapshot_timings, metadata) = prepared
        timings['batch_snapshot_capture_seconds'] = elapsed
    reused = source != output
    if not reused:
        timings.update(snapshot_timings)
    timings['snapshot_reused'] = reused
    appids, shared, dim = snapshot['appids'], snapshot['shared'], snapshot['dimension']
    if not appids:
        dim = fallback
    n = len(appids)
    if not n and previous is None:
        (output / 'profiles.tmp.npy').unlink(missing_ok=True)
        (data / 'shared.snapshot.json').unlink(missing_ok=True)
        print(f'No current embeddings available for {definition["id"]}; nothing to project in this invocation')
        return {'shared': {}, 'entries': [], 'state': None}
    profile_path = output / 'profiles.npy'
    identity = {'version': 2, 'profiles_sha256': snapshot['profiles_sha256'], 'games': n, 'dimension': dim,
                'seeds': args.seeds, 'n_neighbors': max(0, min(args.neighbors, n - 1)), 'min_dist': args.min_dist,
                'n_epochs': args.epochs, 'metric': 'cosine', 'init': 'fixed' if n <= 2 else ('random' if n <= 4 else 'recursive'),
                'compatibility_layout':False,'optimizer':'adam','neighbor_seed':42,
                'repulsion_strength':repulsion,
                'nearest_neighbors':'shared per invocation; PyNNDescent',
                'pca': None, 'app_eligibility': {'field': 'Steam app type', 'equals': 'game',
                    'banned_content_descriptors': list(BANNED_CONTENT_DESCRIPTORS)},
                'implementation_sha256': file_sha(Path(__file__)),
                'software': {n: importlib.metadata.version(n) for n in ['numpy', 'scikit-learn', 'umap-learn']}}
    config = {'version': 2, 'dimension': dim, 'seeds': args.seeds, 'neighbors': args.neighbors,
              'min_dist': args.min_dist, 'epochs': args.epochs, 'metric': 'cosine', 'pca': None,
              'init_policy': 'random for <=4 games, otherwise recursive', 'software': identity['software'],
              'compatibility_layout':False,'optimizer':'adam','neighbor_seed':42,
              'repulsion_strength':repulsion,
              'nearest_neighbors':'shared per invocation; PyNNDescent'}
    try:
        previous = export_state(previous, identity, config, output, coordinates)
    except BaseException:
        (output / 'profiles.tmp.npy').unlink(missing_ok=True)
        (data / 'shared.snapshot.json').unlink(missing_ok=True)
        raise
    if reused and appids:
        if shared_batch:
            copy_snapshot_file(source / 'profiles.npy', output / 'profiles.tmp.npy')
        else:
            copy_projection_inputs(source, output, appids)
    elif not appids:
        with (output / 'profiles.tmp.npy').open('wb') as stream:
            np.save(stream, np.empty((0, dim), dtype='<f4'))
        if reused and not shared_batch:
            save(data / 'shared.snapshot.json', {})
            build_filters(data, shared_path=data / 'shared.snapshot.json')
    packing, excluded = metadata
    previous.update(provenance, representation=definition)
    save(manifest_path, previous)
    (output / 'profiles.tmp.npy').replace(profile_path)
    if shared_batch:
        save(output / 'excluded-games.json', excluded)
    elif reused and appids:
        copy_snapshot_file(source / 'data/shared.json', data / 'shared.json')
        copy_snapshot_file(source / 'excluded-games.json', output / 'excluded-games.json')
    else:
        (data / 'shared.snapshot.json').replace(data / 'shared.json')
        save(output / 'excluded-games.json', excluded)
    if metadata_output is None and not shared_batch:
        save(data / 'game-details-fingerprint.json', {
            'version': 1, 'sha256': snapshot['game_details_sha256']})
    entries = []
    timings['snapshot_metadata_seconds']=time.perf_counter()-started
    for seed in args.seeds:
        filename = f'map-seed-{seed}.json'
        path = coordinates / filename
        old = previous['maps'].get(str(seed))
        if old:
            if file_sha(path) != old['sha256']:
                raise ValueError('Completed projection changed')
        entries.append({'id': f'{definition["id"]}-{seed}', 'label': definition.get('title') or f'{definition["label"]} · seed {seed} [{n:,} games]',
                        'file': './data/' + filename, 'notes': f'Review weight {definition["review_weight"]:g}; store-description weight {definition["store_weight"]:g}. Components are unit-normalized before mixing. Games with only one requested component use that component. Review snippets use shuffled {packing["target_tokens"]}-token pages and source-token-weighted pooling. UMAP 0.6 parallel Adam; {identity["n_neighbors"]} neighbors; repulsion {repulsion:g}. Coordinates are a projection, not original cosine distance.'})
        if 'description' in definition:
            entries[-1]['description'] = definition['description']
        if definition.get('require_both'):
            entries[-1]['notes'] = entries[-1]['notes'].replace(
                'Games with only one requested component use that component.',
                'Only games with both current embeddings are included.')
    pending=[seed for seed in args.seeds if str(seed) not in previous['maps']]
    options=execution_options(args,len(pending))
    if progress:progress.update({**progress.latest,'completed':len(args.seeds)-len(pending),'total':len(args.seeds),**options})
    projection_start=time.perf_counter()
    def report(info):
        timings.update(info)
        if progress:progress.update({**progress.latest,**info})
    with tqdm(total=len(args.seeds),initial=len(args.seeds)-len(pending),desc='Projection perspectives',smoothing=0) as bar:
        for seed,xy,stats in perspectives(profile_path,pending,neighbors=identity['n_neighbors'],
                min_dist=args.min_dist,epochs=args.epochs,init=identity['init'],options=options,
                repulsion=repulsion,
                temporary_parent=output,report=report):
            if seed not in pending or xy.shape!=(n,2) or not np.isfinite(xy).all():
                raise ValueError('Invalid projection result or seed identity')
            path=coordinates/f'map-seed-{seed}.json'
            save(path,{'xs':xy[:,0].tolist(),'ys':xy[:,1].tolist(),'appids':appids})
            previous['maps'][str(seed)]={'sha256':file_sha(path)}
            save(manifest_path,previous);timings['maps'].append(stats)
            bar.update()
            if progress:progress.update({**progress.latest,'phase':'layouts','completed':bar.n,'total':len(args.seeds),'last_map':stats})
    timings['projection_wall_seconds']=time.perf_counter()-projection_start
    execution={**options,**timings,'started_unix':time.time()-time.perf_counter()+started,
        'projection_worker_sha256':file_sha(Path(__file__).with_name('map_projection.py'))}
    if pending:previous['last_projection_execution']=execution
    previous['last_export_execution']=execution
    if progress:progress.update({**progress.latest,'phase':
        'recording coordinates' if getattr(args, 'project_only', False) else 'bundling viewer'})
    if metadata_output is None and not getattr(args, 'project_only', False):
        bundle_viewer(output, entries, getattr(args, 'index_html', None))
    if not shared_batch:
        save(output / 'manifest-entries.json', entries)
        previous['manifest_entries'] = entries
    if 'profiles_file_sha256' not in snapshot or not appids:
        profile_sha = file_sha(profile_path)
        if appids:
            snapshot['profiles_file_sha256'] = profile_sha
    else:
        profile_sha = snapshot['profiles_file_sha256']
    previous.update(status='complete', profiles_file_sha256=profile_sha,
                    excluded_games=len(excluded),
                    note='Uses the existing Plotly app contract. Serve this directory over HTTP; the inherited Plotly CDN and images require network access.')
    save(manifest_path, previous)
    timings['total_export_seconds']=time.perf_counter()-started
    save(output/'export-timings.json',timings)
    if getattr(args, 'deployment_bundle', None) is not None:
        if progress:progress.update({**progress.latest, 'phase': 'compressing deployment bundle'})
        bundle = write_deployment_bundle(output, args.deployment_bundle)
        print(f'Deployment bundle: {bundle}')
    if metadata_output is None and not getattr(args, 'project_only', False):
        print(f'Serve with: python3 -m http.server 8000 --directory {output}')
    return {'shared': shared, 'entries': entries, 'state': previous}


def export_collection(args, settings, progress):
    """Independent resumable profile banks; one serving tree and selector."""
    output = args.output.resolve()
    claim_output(args, output)
    manifest_path = output / 'export.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get('version') != 3:
        raise ValueError('Use a new output directory for a --settings collection; the existing single representation remains usable')
    state = {'version': 3, 'status': 'running', 'settings': settings, 'datasets': {}}
    save(manifest_path, state)
    shared, entries = {}, []
    project_only = getattr(args, 'project_only', False)
    for number, definition in enumerate(settings['datasets'], 1):
        progress.update({**progress.latest, 'dataset': definition['id'],
            'dataset_number': number, 'dataset_count': len(settings['datasets'])})
        child = output / 'representations' / definition['id']
        child_args = SimpleNamespace(**{**vars(args), 'output': child, 'deployment_bundle': None})
        with writer(child, 'export'):
            result = _export(child_args, progress, definition=definition, metadata_output=None if project_only else output)
        shared.update(result['shared'])
        for entry in result['entries']:
            if project_only:
                root = f'representations/{definition["id"]}/data'
                entries.append({**entry, 'file': f'{root}/{Path(entry["file"]).name}', 'data_root': root})
                continue
            filename = Path(entry['file']).name
            source = child / 'data' / filename
            target = output / 'data' / definition['id'] / filename
            target.parent.mkdir(exist_ok=True)
            if not target.exists() or file_sha(target) != file_sha(source):
                temporary = target.with_suffix('.json.tmp')
                shutil.copyfile(source, temporary)
                temporary.replace(target)
            entries.append({**entry, 'file': f'./data/{definition["id"]}/{filename}'})
        state['datasets'][definition['id']] = {'checkpoint': str(child.relative_to(output) / 'export.json'),
            'definition': definition, 'export': result['state']}
        save(manifest_path, state)
    if not project_only:
        save(output / 'data/shared.json', shared)
        build_filters(output / 'data')
        bundle_viewer(output, entries, getattr(args, 'index_html', None))
    save(output / 'manifest-entries.json', entries)
    state.update(status='complete', games=len(shared), manifest_entries=entries)
    save(manifest_path, state)
    if getattr(args, 'deployment_bundle', None) is not None:
        bundle = write_deployment_bundle(output, args.deployment_bundle)
        print(f'Deployment bundle: {bundle}')
    if not project_only:
        print(f'Serve with: python3 -m http.server 8000 --directory {output}')
    return entries


PROJECTION_OPTIONS = {
    'id', 'label', 'title', 'description', 'review_weight', 'store_weight', 'seeds', 'neighbors', 'repulsion',
    'min_dist', 'epochs', 'map_workers', 'threads_per_map', 'neighbor_threads', 'require_both',
}


def projection_definition(args):
    definition = {key: getattr(args, key, value) for key, value in REVIEW_ONLY.items()}
    weights = [definition['review_weight'], definition['store_weight']]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in weights) or not any(weights):
        raise ValueError('Projection weights must be finite and nonnegative, with at least one positive')
    defaults = (('reviews', 'Review pages') if not weights[1] else
                ('store', 'Store descriptions') if not weights[0] else
                ('combined', 'Store + reviews'))
    for key, fallback in zip(('id', 'label'), defaults):
        if getattr(args, key, None) is None:
            definition[key] = fallback
    title = getattr(args, 'title', None)
    if title is not None:
        definition['label'] = title
        definition['title'] = title
    description = getattr(args, 'description', None)
    if description is not None:
        if not isinstance(description, str) or not description.strip():
            raise ValueError('Projection description must be a nonempty string')
        definition['description'] = description
    require_both = getattr(args, 'require_both', False)
    if type(require_both) is not bool:
        raise ValueError('require_both must be a boolean')
    if require_both and all(weights):
        definition['require_both'] = True
    name, label = definition['id'], definition['label']
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', name):
        raise ValueError('Projection IDs must use lowercase letters, digits and hyphens')
    if not isinstance(label, str) or not label.strip():
        raise ValueError('Projection label must be a nonempty string')
    return definition


def validate_projection(args):
    projection_definition(args)
    seeds = args.seeds
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be a nonempty list of unique nonnegative integers')
    for key, minimum in [('neighbors', 2), ('epochs', 1), ('map_workers', 1),
                         ('threads_per_map', 1), ('neighbor_threads', 1)]:
        value = getattr(args, key)
        if value is None and key in {'threads_per_map', 'neighbor_threads'}:
            continue
        if type(value) is not int or value < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in ('min_dist', 'repulsion'):
        value = getattr(args, key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'Invalid {key}')
        if (key == 'min_dist' and not 0 <= value <= 1) or (key == 'repulsion' and value <= 0):
            raise ValueError(f'Invalid {key}')


def snapshot_key(definition):
    return definition['review_weight'], definition['store_weight'], membership_policy(definition)


def prepare_batch_snapshots(leaders, workers, method, *, shared_data=None):
    stop = Event()

    def prepare(group):
        if stop.is_set():
            raise InterruptedError('Snapshot cancelled')
        started = time.perf_counter()
        jobs = []
        for child in group:
            data = child.output / 'data'
            if shared_data is None:
                data.mkdir(exist_ok=True)
            jobs.append((projection_definition(child), child.output, data, 0))
        results = capture_snapshot_group(group[0].run, jobs, stop=stop, single_pass=method == 'single-pass',
                                         shared_data=shared_data)
        elapsed = time.perf_counter() - started
        return [(child.output, elapsed, result) for child, result in zip(group, results)]

    try:
        if method == 'single-pass' or shared_data is not None:
            return dict(zip(leaders, prepare(list(leaders.values()))))
        pool = ThreadPoolExecutor(max_workers=min(workers, len(leaders)))
        try:
            futures = {}
            for key, child in leaders.items():
                futures[pool.submit(copy_context().run, prepare, [child])] = key
            return {futures[future]: future.result()[0] for future in as_completed(futures)}
        except BaseException:
            stop.set()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    except BaseException:
        discard_pending_snapshots(leaders.values())
        raise


def discard_pending_snapshots(children):
    for child in children:
        for filename in ('profiles.tmp.npy', 'data/shared.snapshot.json'):
            (child.output / filename).unlink(missing_ok=True)


def projection_batch(args, settings):
    from shared.storage.paths import validate_destination
    from shared.storage.runtime import ACTIVE

    if set(settings) - {'version', 'defaults', 'runs', 'snapshot_workers', 'snapshot_method'}:
        raise ValueError('Unknown projection batch setting')
    defaults = settings.get('defaults', {})
    runs = settings.get('runs')
    if not isinstance(defaults, dict) or defaults.keys() - (PROJECTION_OPTIONS - {'id', 'label', 'title'}):
        raise ValueError('Invalid shared projection defaults')
    if not isinstance(runs, list) or not runs:
        raise ValueError('Projection settings require a nonempty runs list')
    if not getattr(args, 'project_only', False):
        raise ValueError('Use project.py for projection batches and assemble.py to build the viewer')
    output = args.output.resolve()
    active = ACTIVE.get()
    data = output / 'data'
    work = output / 'work'

    def batch_path(target):
        relative = target.relative_to(output)
        if any((output / part).is_symlink() for part in (relative, *relative.parents[:-1])):
            raise ValueError(f'Projection output cannot be a symlink: {target}')
        target = validate_destination(target, upstream=active['db'] if active else None)
        if active:
            validate_destination(target, upstream=active['upstream'])
        return target

    batch_path(work)
    batch_path(data)
    children = {}
    for run in runs:
        if not isinstance(run, dict) or 'id' not in run or run.keys() - PROJECTION_OPTIONS:
            raise ValueError('Each run must have an id and contain only supported projection options')
        child = SimpleNamespace(**{**vars(args), **defaults, **run, 'settings': None, 'datasets': None})
        validate_projection(child)
        if child.id in children:
            raise ValueError(f'Duplicate projection ID: {child.id}')
        child.output = batch_path(work / child.id)
        batch_path(data / 'maps' / child.id)
        children[child.id] = child
    selected = getattr(args, 'datasets', None)
    if selected is not None and (len(set(selected)) != len(selected) or not set(selected) <= children.keys()):
        raise ValueError('Selected projection IDs must be unique and present in the settings')
    chosen = [child for name, child in children.items() if selected is None or name in selected]
    if not chosen:
        raise ValueError('Select at least one projection run')
    keys = [snapshot_key(projection_definition(child)) for child in chosen]
    workers = settings.get('snapshot_workers', getattr(args, 'snapshot_workers', 2))
    if type(workers) is not int or workers < 1:
        raise ValueError('snapshot_workers must be a positive integer')
    leaders = {}
    for key, child in zip(keys, chosen):
        leaders.setdefault(key, child)

    method = settings.get('snapshot_method', getattr(args, 'snapshot_method', 'single-pass'))
    if method not in ('threaded', 'single-pass'):
        raise ValueError('snapshot_method must be threaded or single-pass')

    remaining = Counter(keys)
    with writer(output, 'export'):
        marker = output / BATCH_MARKER
        if not marker.exists() and any(p.name not in {'.export.writer.lock', 'export-progress.json',
                '.review-map-export.json'} for p in output.iterdir()):
            raise ValueError('Use a new output directory for a shared projection batch; existing bundles are still readable by assemble.py')
        claim_output(args, output)
        if not marker.exists():
            save(marker, {'version': 1})
        progress = ProgressFile(output / 'export-progress.json')
        manifest = output / 'coordinate-bundle.json'
        try:
            progress.update({'status': 'running', 'phase': 'preparing batch snapshots'}, force=True)
            manifest.unlink(missing_ok=True)
            data.mkdir(exist_ok=True)
            for child in chosen:
                claim_output(child, child.output)
            if method == 'threaded':
                print('Shared batches use single-pass snapshot preparation.', flush=True)
            print(f'Preparing {len(leaders)} unique input snapshot(s) for {len(chosen)} projection run(s)',
                  flush=True)
            prepared = prepare_batch_snapshots(leaders, workers, method, shared_data=data)
            entries = []
            for number, (child, key) in enumerate(zip(chosen, keys), 1):
                progress.update({**progress.latest, 'dataset': child.id, 'dataset_number': number,
                                 'dataset_count': len(chosen)}, force=True)
                print(f'Projecting {child.id} → {child.output}', flush=True)
                coordinates = data / 'maps' / child.id
                result = _export(child, progress, definition=projection_definition(child),
                                 prepared=prepared[key], coordinate_data=coordinates)
                for entry in result['entries']:
                    path = coordinates / Path(entry['file']).name
                    entries.append({**entry, 'file': './' + path.relative_to(output).as_posix(),
                                    'data_root': 'data'})
                remaining[key] -= 1
                if not remaining[key]:
                    del prepared[key]
            save(manifest, {'version': 1, 'maps': entries})
            progress.update({**progress.latest, 'status': 'complete', 'phase': 'projection batch'}, force=True)
        except BaseException as error:
            discard_pending_snapshots(leaders.values())
            status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            progress.update({**progress.latest, 'status': status, 'phase': 'projection batch',
                             'error': f'{type(error).__name__}: {error}'}, force=True)
            raise


def export(args):
    project_only = getattr(args, 'project_only', False)
    if project_only and (getattr(args, 'deployment_bundle', None) or getattr(args, 'index_html', None)):
        raise ValueError('Use assemble.py for HTML or deployment archives')
    settings = None
    definition = projection_definition(args)
    if getattr(args, 'settings', None):
        raw = json.loads(args.settings.read_text())
        if isinstance(raw, dict) and type(raw.get('version')) is int and raw['version'] == 2:
            projection_batch(args, raw)
            return
        if definition != REVIEW_ONLY:
            raise ValueError('Version 1 settings define their own representation weights and labels')
        settings = load_settings(args.settings, getattr(args, 'datasets', None))
    if getattr(args, 'datasets', None) and settings is None:
        raise ValueError('--datasets requires --settings')
    if getattr(args, 'index_html', None) is not None and not args.index_html.is_file():
        raise ValueError('--index-html must name an existing HTML file')
    if getattr(args, 'deployment_bundle', None) is not None:
        destination = deployment_destination(args.output, args.deployment_bundle)
        from shared.storage.runtime import ACTIVE
        from shared.storage.paths import validate_destination
        active = ACTIVE.get()
        if active:
            validate_destination(destination, upstream=active['db'])
            validate_destination(destination, upstream=active['upstream'])
    with writer(args.output.resolve(), 'export'):
        if (args.output / BATCH_MARKER).exists():
            raise ValueError('Use version 2 --settings to update a shared projection batch, or choose a separate output')
        progress=ProgressFile(args.output.resolve()/'export-progress.json')
        progress.update({'status':'running','phase':'starting'},force=True)
        try:
            if project_only:
                claim_output(args, args.output.resolve())
            elif (args.output / 'coordinate-bundle.json').exists():
                raise ValueError('Use project.py to update a coordinate bundle, or choose a separate viewer output')
            if project_only:
                (args.output / 'coordinate-bundle.json').unlink(missing_ok=True)
            if settings is None:
                entries = _export(args, progress, definition=definition)['entries']
            else:
                entries = export_collection(args, settings, progress)
            if project_only:
                save(args.output / 'coordinate-bundle.json', {'version': 1, 'maps': entries})
        except BaseException as error:
            progress.update({**progress.latest,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                'error':f'{type(error).__name__}: {error}'},force=True)
            raise
        progress.update({**progress.latest,'status':'complete'},force=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--snapshot-method', choices=['threaded', 'single-pass'], default='single-pass',
                   help='Legacy option; shared batches always prepare snapshots in one pass')
    p.add_argument('--snapshot-workers', type=int, default=2, help='Legacy option for independent snapshot builders')
    p.add_argument('--project-only', action='store_true', help='Write coordinates and metadata without a viewer')
    p.add_argument('--settings', type=Path, help='Projection batch JSON (version 2) or legacy collection settings (version 1)')
    p.add_argument('--id', help='Map ID prefix for a single run (default based on weights)')
    p.add_argument('--title', '--label', dest='title', help='Map display title for a single run (default based on weights)')
    p.add_argument('--description', help='Text shown in the viewer dataset settings')
    p.add_argument('--require-both', action=argparse.BooleanOptionalAction, default=False,
                   help='For mixed weights, include only games with both current embeddings')
    p.add_argument('--review-weight', type=float, default=0.5, help='Relative weight of pooled review embeddings')
    p.add_argument('--store-weight', type=float, default=0.5, help='Relative weight of pooled store embeddings')
    p.add_argument('--datasets', nargs='+', help='Only export these IDs from --settings')
    p.add_argument('--index-html', type=Path, help='Copy this HTML as index.html verbatim; default: 12_plotly-map/index.html')
    p.add_argument('--deployment-bundle', type=Path, metavar='FILE.tar.gz',
                   help='Also create a gzip deployment archive outside --output (viewer assets and data only)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--neighbors', type=int, default=10)
    p.add_argument('--min-dist', type=float, default=.01)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--map-workers',type=int,default=3,help='Simultaneous UMAP perspectives (default 3)')
    p.add_argument('--threads-per-map',type=int,help='Numba threads per layout; default divides logical CPU cores between active workers')
    p.add_argument('--neighbor-threads',type=int,help='Threads for the invocation-local shared neighbor search; default up to 24')
    p.add_argument('--repulsion',type=float,default=4.,help='UMAP repulsion strength; default 4 from the bounded layout-quality comparison')
    a = p.parse_args()
    try:
        validate_projection(a)
        export(a)
    except ValueError as error:
        p.error(str(error))
