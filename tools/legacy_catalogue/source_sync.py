"""Incremental read-only import of a growing Steam source database."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shared.entrypoints import bootstrap
bootstrap(__file__)
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
from tqdm import tqdm
from common import (ROOT, SCHEMA, SOURCE_SCHEMA, connect, digest, dumps, file_sha,
                    invalidate_game, meta, put, save, writer, ProgressFile)


def source_path(path):
    path = Path(path).resolve(strict=True)
    return (path / 'source.db').resolve(strict=True) if path.is_dir() else path


def archive_review(db, review_id, import_id):
    prior = dict(db.execute('SELECT * FROM reviews WHERE id=?', (review_id,)).fetchone())
    segment = db.execute('SELECT * FROM segments WHERE review_id=?', (review_id,)).fetchone()
    payload = {'review': prior, 'segment': dict(segment) if segment else None,
               'attempts': [dict(r) for r in db.execute('SELECT * FROM attempts WHERE review_id=? ORDER BY pass,name', (review_id,))],
               'resolved': bool(db.execute('SELECT 1 FROM resolved WHERE review_id=?', (review_id,)).fetchone())}
    db.execute('INSERT INTO review_history(import_id,review_id,old_sha,data) VALUES (?,?,?,?)',
               (import_id, review_id, prior['sha'], dumps(payload)))
    for table in ['attempts', 'segments', 'resolved']:
        db.execute(f'DELETE FROM {table} WHERE review_id=?', (review_id,))


def synchronize(source, output, appids=None, reviews_per_game=None):
    output = Path(output).resolve()
    progress = ProgressFile(output / 'source-sync-progress.json')
    with writer(output, 'source-sync'):
        fresh = not (output / 'pipeline.sqlite3').exists()
        if fresh:
            if source is None:
                raise ValueError('A source --db is required for the initial import')
            source = source_path(source)
            for name in ['config', 'vendor']:
                shutil.copytree(ROOT / name, output / 'assets' / name,
                                ignore=shutil.ignore_patterns('__pycache__', '.hf-cache'))
            db = sqlite3.connect(output / 'pipeline.sqlite3')
            db.executescript(SCHEMA + SOURCE_SCHEMA)
            put(db, 'assets', {str(p.relative_to(output / 'assets')): file_sha(p)
                for p in (output / 'assets').rglob('*') if p.is_file()})
            put(db, 'schema_version', 2)
            put(db, 'snapshot_status', 'running')
            put(db, 'source_scope', {'appids': sorted(set(appids)) if appids else None,
                                    'reviews_per_game': reviews_per_game or 0})
            db.commit()
            db.close()
        db = connect(output, allow_source_sync=True)
        if meta(db, 'original_snapshot') is None and meta(db, 'snapshot') is not None:
            put(db, 'original_snapshot', meta(db, 'snapshot'))
        scope = meta(db, 'source_scope')
        if scope is None:
            prior = meta(db, 'snapshot', {})
            scope = {'appids': prior.get('selected_appids'), 'reviews_per_game': prior.get('reviews_per_game', 0)}
        if appids is not None and sorted(set(appids)) != scope['appids']:
            db.close()
            raise ValueError('The app scope differs; use a new dataset for a different explicit scope')
        if reviews_per_game is not None and reviews_per_game != scope['reviews_per_game']:
            db.close()
            raise ValueError('The explicit per-game limit differs from this dataset')
        fallback = meta(db, 'latest_source_path') or meta(db, 'snapshot', {}).get('source_path')
        source = source_path(source if source is not None else fallback)
        put(db, 'latest_source_path', str(source))
        put(db, 'source_scope', scope)
        db.execute("UPDATE source_imports SET status='interrupted' WHERE status='running'")
        counts = dict(added_reviews=0, edited_reviews=0, blanked_reviews=0, unchanged_reviews=0,
                      added_games=0, metadata_changed_games=0, invalidated_games=0,
                      blank_input_reviews=0, omitted_by_explicit_limit=0)
        import_id = db.execute('INSERT INTO source_imports(source_path,started,status,summary) VALUES (?,?,?,?)',
            (str(source), time.time(), 'running', dumps(counts))).lastrowid
        put(db, 'source_sync_status', 'running')
        db.commit()
        progress.update({'status': 'running', 'import_id': import_id, **counts}, force=True)
        src = None
        try:
            src = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)
            src.execute('PRAGMA query_only=ON')
            src.execute('BEGIN')
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'appreviews' not in tables:
                raise ValueError('Source requires appreviews(appid,recommendationid,review)')
            titles = dict(src.execute('SELECT appid,name FROM gamelist')) if 'gamelist' in tables else {}
            summaries = {r[0]: r[1:] for r in src.execute('SELECT appid,total_reviews,review_score,review_score_desc FROM appdetails_reviewsummary')} if 'appdetails_reviewsummary' in tables else {}
            apps = sorted(set(titles) | {r[0] for r in src.execute('SELECT DISTINCT appid FROM appreviews')})
            if scope['appids'] is not None:
                # An incomplete incoming copy need not contain every previously selected app.
                apps = [a for a in apps if a in set(scope['appids'])]
            raw_total = src.execute('SELECT COUNT(*) FROM appreviews').fetchone()[0] if scope['appids'] is None else sum(src.execute('SELECT COUNT(*) FROM appreviews WHERE appid=?', (a,)).fetchone()[0] for a in apps)
            with tqdm(total=raw_total, desc='Sync source reviews', smoothing=0) as bar:
                for app in apps:
                    before = dict(counts)
                    prior_game = db.execute('SELECT * FROM games WHERE appid=?', (app,)).fetchone()
                    prior_detail = json.loads(prior_game['details']) if prior_game else {}
                    row = src.execute('SELECT datajson FROM appdetails WHERE appid=?', (app,)).fetchone() if 'appdetails' in tables else None
                    try:
                        detail = json.loads(row[0]) if row else dict(prior_detail)
                    except (TypeError, json.JSONDecodeError):
                        detail = dict(prior_detail)
                    if not isinstance(detail, dict):
                        detail = dict(prior_detail)
                    fallback_summary = (prior_game['total_reviews'], prior_game['review_score'], prior_detail.get('_review_description', 'unknown')) if prior_game else (-1, -1, 'unknown')
                    total, score, desc = summaries.get(app, fallback_summary)
                    detail['_review_description'] = desc
                    detail['_tags'] = [r[0] for r in src.execute('SELECT t.name FROM app_tags a JOIN tags t ON t.tagid=a.tagid WHERE a.appid=? ORDER BY t.name', (app,))] if {'app_tags', 'tags'} <= tables else prior_detail.get('_tags', [])
                    game = (app, detail.get('name') or titles.get(app) or (prior_game['label'] if prior_game else f'App {app}'), total, score, dumps(detail))
                    if prior_game is None:
                        db.execute('INSERT INTO games VALUES (?,?,?,?,?)', game)
                        counts['added_games'] += 1
                    elif tuple(prior_game) != game:
                        db.execute('UPDATE games SET label=?,total_reviews=?,review_score=?,details=? WHERE appid=?', (*game[1:], app))
                        counts['metadata_changed_games'] += 1
                    existing = {r['id']: r['sha'] for r in db.execute('SELECT id,sha FROM reviews WHERE appid=?', (app,))}
                    eligible = 0
                    changed = False
                    for rid, text in src.execute('SELECT recommendationid,review FROM appreviews WHERE appid=? ORDER BY recommendationid', (app,)):
                        bar.update()
                        key = f'{app}-{int(rid)}'
                        if text is None or not text.strip():
                            counts['blank_input_reviews'] += 1
                            if key in existing:
                                archive_review(db, key, import_id)
                                db.execute('DELETE FROM reviews WHERE id=?', (key,))
                                counts['blanked_reviews'] += 1
                                changed = True
                            continue
                        if scope['reviews_per_game'] and eligible >= scope['reviews_per_game']:
                            counts['omitted_by_explicit_limit'] += 1
                            continue
                        eligible += 1
                        checksum = digest(text)
                        if existing.get(key) == checksum:
                            counts['unchanged_reviews'] += 1
                            continue
                        if key in existing:
                            archive_review(db, key, import_id)
                            db.execute('UPDATE reviews SET text=?,sha=?,source_import=? WHERE id=?', (text, checksum, import_id, key))
                            counts['edited_reviews'] += 1
                        else:
                            db.execute('INSERT INTO reviews(id,appid,recommendationid,text,sha,source_import) VALUES (?,?,?,?,?,?)',
                                       (key, app, int(rid), text, checksum, import_id))
                            counts['added_reviews'] += 1
                        changed = True
                    if changed:
                        invalidate_game(db, app)
                        counts['invalidated_games'] += 1
                        put(db, 'preflight_status', 'pending')
                        if meta(db,'input_policy'):
                            put(db,'inputs_status','pending')
                        if meta(db,'compression_policy'):
                            put(db,'compression_inputs_status','pending')
                        put(db, 'resolve_status', 'pending')
                        if counts['added_reviews'] > before['added_reviews'] or counts['edited_reviews'] > before['edited_reviews']:
                            put(db, 'segmentation_status', 'pending')
                    db.execute('UPDATE source_imports SET summary=? WHERE id=?', (dumps(counts), import_id))
                    db.commit()  # Metadata, review revisions and invalidations commit together per game.
                    progress.update({'status': 'running', 'import_id': import_id,
                        'completed_input_rows': bar.n, 'total_input_rows': raw_total, **counts})
                    if bar.n == bar.total or bar.n % 1000 == 0:
                        bar.set_postfix(added=counts['added_reviews'], edited=counts['edited_reviews'], refresh=False)
            src.rollback()
            src.close()
            src = None
            active = db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0]
            h = hashlib.sha256()
            for r in tqdm(db.execute('SELECT id,appid,recommendationid,text,sha FROM reviews ORDER BY appid,recommendationid'), total=active, desc='Hash current source version', smoothing=0):
                h.update((dumps(tuple(r)) + '\n').encode())
            record = {'source_path': str(source), 'games': db.execute('SELECT COUNT(*) FROM games').fetchone()[0],
                'reviews': active, 'blank_reviews': counts['blank_input_reviews'],
                'omitted_by_explicit_limit': counts['omitted_by_explicit_limit'],
                'selected_appids': scope['appids'], 'reviews_per_game': scope['reviews_per_game'],
                'review_content_sha256': h.hexdigest(), 'source_import': import_id,
                'scope': 'Incremental working copy of nonblank stored reviews. IDs absent from incoming source are retained; explicit blank edits deactivate a review.'}
            put(db, 'snapshot', record)
            if meta(db, 'original_snapshot') is None:
                put(db, 'original_snapshot', record)
            put(db, 'snapshot_status', 'complete')
            put(db, 'source_sync_status', 'complete')
            put(db, 'source_revision', import_id)
            put(db, 'source_sync_summary', counts)
            put(db, 'segmentation_counts', dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome')))
            db.execute('UPDATE source_imports SET status=?,summary=? WHERE id=?', ('complete', dumps({**counts, 'source_version': record}), import_id))
            db.commit()
            save(output / 'snapshot.json', record)
            progress.update({**progress.latest, 'status': 'complete', 'import_id': import_id, **counts})
            print(dumps({'import_id': import_id, 'active_reviews': active, **counts}))
            return counts
        except BaseException as e:
            db.rollback()
            status = 'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'
            put(db, 'source_sync_status', status)
            db.execute('UPDATE source_imports SET status=? WHERE id=?', (status, import_id))
            db.commit()
            progress.update({**progress.latest, 'status': status, 'import_id': import_id,
                             'error': f'{type(e).__name__}: {e}'})
            raise
        finally:
            if src is not None:
                src.close()
            db.close()
