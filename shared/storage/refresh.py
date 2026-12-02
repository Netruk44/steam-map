"""Explicit read-only upstream import into canonical processing raw tables."""
from contextlib import ExitStack, closing, nullcontext
import json
import time

from .database import connect,value,put,reconcile
from .paths import connect_readonly,validate_destination,resolved
from .roles import require_role
from .runtime import bind,stage_lock


METADATA_TABLES = (
    ('gamelist', 'appid'),
    ('appdetails', 'appid'),
    ('appdetails_reviewsummary', 'appid'),
    ('tags', 'tagid'),
)


def columns(db,table):
    return [r['name'] for r in db.execute('PRAGMA table_info('+table+')')]


def upsert(db,table,record,key):
    """Skip identical rows; preserve destination columns absent from upstream."""
    fields=list(record)
    keys=[key] if isinstance(key,str) else list(key)
    old=db.execute('SELECT '+','.join(fields)+' FROM '+table+' WHERE '+' AND '.join(k+'=?' for k in keys),tuple(record[k] for k in keys)).fetchone()
    values=tuple(record[n] for n in fields)
    if old is not None and tuple(old)==values:return False
    setters=','.join(n+'=excluded.'+n for n in fields if n not in keys)
    conflict='DO UPDATE SET '+setters if setters else 'DO NOTHING'
    db.execute('INSERT INTO '+table+'('+','.join(fields)+') VALUES('+','.join('?' for _ in fields)+') '
        'ON CONFLICT('+','.join(keys)+') '+conflict,values)
    return True


def _no_progress(label, *, unit, total=None):
    return nullcontext(lambda count: None)


def refresh(path,source=None,*,batch_size=100,progress=None):
    """Import raw changes and summarize committed writes.

    Review metadata-only updates also count as unchanged review text.
    Placeholder game rows are counted separately from imported metadata.
    """
    if batch_size<1:raise ValueError('Refresh batch size must be positive')
    track=progress or _no_progress
    path=validate_destination(path,upstream=source)
    with closing(connect(path,readonly=True)) as check:
        source=source or value(check,'upstream_source')
        scope=value(check,'source_scope',{}) or {}
    if source is None:raise ValueError('Supply --source-db; this destination has no remembered upstream')
    source=resolved(source)
    validate_destination(path,upstream=source)
    selected=set(scope['appids']) if scope.get('appids') is not None else None
    limit=scope.get('reviews_per_game',0) or 0
    if limit<0:raise ValueError('Recorded review limit must be nonnegative')
    counts = dict(
        added_reviews=0,
        edited_reviews=0,
        blanked_reviews=0,
        unchanged_reviews=0,
        added_reviews_without_text=0,
        review_metadata_only_rows=0,
        metadata_rows=0,
        metadata_rows_by_table=dict.fromkeys((table for table, _ in METADATA_TABLES), 0),
        gamelist_placeholders_added=0,
        apps_with_changed_tags=0,
        added_tag_memberships=0,
        removed_tag_memberships=0,
        omitted_by_explicit_limit=0,
    )
    # No directory/resource creation is needed for refresh coordination.
    with bind(path,prepare=False),stage_lock('source-refresh'),closing(connect_readonly(source)) as src,ExitStack() as stack:
        src.execute('BEGIN')
        require_role(src, 'source')
        tables={r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        db=stack.enter_context(closing(connect(path)))
        import_id=db.execute('INSERT INTO source_imports(source_path,started,status,summary) VALUES(?,?,?,?)',
            (str(source),time.time(),'running',json.dumps(counts))).lastrowid
        put(db,'source_revision',import_id);put(db,'source_sync_status','running');db.commit()
        try:
            for table,key in METADATA_TABLES:
                if table not in tables:continue
                fields=[n for n in columns(src,table) if n in columns(db,table)]
                with track(f'Import metadata ({table})',unit='row') as advance:
                    cursor=src.execute('SELECT '+','.join(fields)+' FROM '+table+' ORDER BY '+key)
                    while True:
                        rows=cursor.fetchmany(batch_size)
                        if not rows:break
                        changed_rows = placeholders = 0
                        try:
                            db.execute('BEGIN IMMEDIATE')
                            for row in rows:
                                record=dict(row)
                                if selected is not None and 'appid' in record and record['appid'] not in selected:continue
                                if table!='gamelist' and 'appid' in record:
                                    placeholders += db.execute(
                                        'INSERT OR IGNORE INTO gamelist(appid,name) VALUES(?,?)',
                                        (record['appid'], f'App {record["appid"]}'),
                                    ).rowcount
                                changed_rows += upsert(db,table,record,key)
                            db.commit()
                        except BaseException:db.rollback();raise
                        counts['metadata_rows'] += changed_rows
                        counts['metadata_rows_by_table'][table] += changed_rows
                        counts['gamelist_placeholders_added'] += placeholders
                        advance(len(rows))
            if 'app_tags' in tables:
                with track('Import tag memberships',unit='game') as advance:
                    if 'lastupdate_apptags' in tables:
                        apps=src.execute('SELECT appid FROM app_tags UNION SELECT appid FROM lastupdate_apptags WHERE lastupdate IS NOT NULL')
                    else:
                        apps=src.execute('SELECT DISTINCT appid FROM app_tags')
                    for row in apps:
                        app=row[0]
                        if selected is None or app in selected:
                            incoming = [r[0] for r in src.execute(
                                'SELECT tagid FROM app_tags WHERE appid=? ORDER BY tagid', (app,))]
                            prior = [r[0] for r in db.execute(
                                'SELECT tagid FROM app_tags WHERE appid=? ORDER BY tagid', (app,))]
                            if incoming != prior:
                                incoming_ids, prior_ids = set(incoming), set(prior)
                                db.execute('DELETE FROM app_tags WHERE appid=?',(app,))
                                db.executemany('INSERT INTO app_tags VALUES(?,?)', [(app, tag) for tag in incoming])
                                db.commit()
                                counts['apps_with_changed_tags'] += 1
                                counts['added_tag_memberships'] += len(incoming_ids - prior_ids)
                                counts['removed_tag_memberships'] += len(prior_ids - incoming_ids)
                        advance(1)
            fields=[n for n in columns(src,'appreviews') if n in columns(db,'appreviews')]
            key_columns=[r['name'] for r in sorted(db.execute('PRAGMA table_info(appreviews)').fetchall(),key=lambda r:r['pk']) if r['pk']]
            occurrence_key=set(key_columns)=={'appid','recommendationid'}
            with track('Scan upstream reviews',unit='review',
                       total=lambda: src.execute('SELECT count(*) FROM appreviews').fetchone()[0]) as advance:
                cursor=src.execute('SELECT '+','.join(fields)+' FROM appreviews ORDER BY appid,recommendationid')
                previous_app=None;eligible=0
                while True:
                    rows=cursor.fetchmany(batch_size)
                    if not rows:break
                    batch_counts = counts.copy()
                    try:
                        db.execute('BEGIN IMMEDIATE')
                        for row in rows:
                            record=dict(row);rid=record['recommendationid'];text=record['review']
                            if selected is not None and record['appid'] not in selected:continue
                            if record['appid']!=previous_app:previous_app=record['appid'];eligible=0
                            if text and text.strip():
                                if limit and eligible>=limit:batch_counts['omitted_by_explicit_limit']+=1;continue
                                eligible+=1
                            prior=db.execute('SELECT appid,review FROM appreviews WHERE recommendationid=?'+(' AND appid=?' if occurrence_key else ''),
                                (rid,record['appid']) if occurrence_key else (rid,)).fetchone()
                            if prior is not None and prior['appid']!=record['appid']:
                                raise ValueError('Legacy raw table cannot retain shared app/review occurrences; use a migrated composite-key processing DB')
                            batch_counts['gamelist_placeholders_added'] += db.execute(
                                'INSERT OR IGNORE INTO gamelist(appid,name) VALUES(?,?)',
                                (record['appid'], f'App {record["appid"]}'),
                            ).rowcount
                            changed = upsert(db,'appreviews',record,('appid','recommendationid') if occurrence_key else 'recommendationid')
                            if prior is None:
                                category = 'added_reviews' if text and text.strip() else 'added_reviews_without_text'
                            elif prior['review'] == text:
                                category = 'unchanged_reviews'
                                batch_counts['review_metadata_only_rows'] += changed
                            elif not text or not text.strip():
                                category = 'blanked_reviews'
                            else:
                                category = 'edited_reviews'
                            batch_counts[category] += 1
                        db.execute('UPDATE source_imports SET summary=? WHERE id=?',
                                   (json.dumps(batch_counts), import_id))
                        db.commit()
                    except BaseException:db.rollback();raise
                    counts = batch_counts
                    advance(len(rows))
            # Source cursor is released before destination reconciliation.
            src.rollback()
            with track('Reconcile changed reviews',unit='review') as advance:
                reconcile(path,source_import=import_id,progress=advance if progress else None)
            put(db,'upstream_source',str(source));put(db,'latest_source_path',str(source))
            put(db,'source_sync_summary',counts);put(db,'source_sync_status','complete')
            db.execute('UPDATE source_imports SET status="complete",summary=? WHERE id=?',(json.dumps(counts),import_id));db.commit()
        except BaseException as error:
            db.rollback()
            status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'
            db.execute('UPDATE source_imports SET status=?,summary=? WHERE id=?',(status,json.dumps({**counts,'error':str(error)}),import_id))
            put(db,'source_sync_status',status);db.commit()
            raise
    return counts
