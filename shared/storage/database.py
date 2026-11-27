"""Namespaced SQLite adapter used during behavior-preserving stage extraction.

Only known SQL identifiers are translated; bound data and SQL string literals
are never rewritten. Physical raw tables remain canonical and directly writable
by supported fetchers. The old catalogue connection is retained separately.
"""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import uuid

from .paths import validate_destination
from .schema import RAW_SCHEMA, SCHEMA, triggers

TABLES = ('meta games reviews attempts segments resolved packed_games pages vectors profiles profile_inputs '
          'source_imports review_history input_policies review_input_checks review_input_transforms '
          'review_input_allow review_compression_checks review_token_density_checks quarantine_batches '
          'review_quarantine primary_reviews primary_segments store_vectors store_pages store_page_sources '
          'store_page_vectors store_profiles store_profile_inputs').split()
# These two are compatibility views, not separately refreshed source copies.
NAMES = {name: 'rp_' + name for name in TABLES}
NAMES.update({name:'rp_'+name for name in ['pages_app','pages_doc','segment_outcome','history_review']})
# The legacy source-version index hint cannot apply to a view. A durable-key
# index has the same lookup columns, but SQL planner choice belongs to SQLite.
TOKEN = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`[^`]*`|\[[^]]*\]|[A-Za-z_][A-Za-z_0-9]*|\s+|.")


def translate(sql):
    parts = TOKEN.findall(sql)
    significant = [i for i,w in enumerate(parts) if not w.isspace() and not w.startswith(('--','/*'))]
    for pos, index in enumerate(significant):
        word = parts[index]
        prior = parts[significant[pos-1]].upper() if pos else ''
        following = parts[significant[pos+1]] if pos+1<len(significant) else ''
        if word.upper()=='INDEXED' and [parts[i].lower() for i in significant[pos:pos+3]]==['indexed','by','reviews_source_versions']:
            for i in significant[pos:pos+3]:parts[i]=''
            continue
        if word.startswith("'"):
            continue
        quoted = word.startswith(('"','`','['))
        name = word[1:-1] if quoted else word
        # Never rewrite a column named "pages", string data or bound values.
        if name.lower() in NAMES and (prior in ['FROM','JOIN','UPDATE','INTO','REFERENCES','TABLE'] or following=='.'):
            mapped = NAMES[name.lower()]
            parts[index] = word[0]+mapped+word[-1] if quoted else mapped
    return ''.join(parts)


class Cursor(sqlite3.Cursor):
    def execute(self, sql, parameters=()):
        return super().execute(translate(sql), parameters)

    def executemany(self, sql, parameters):
        return super().executemany(translate(sql), parameters)


class Connection(sqlite3.Connection):
    def cursor(self, factory=Cursor):
        return super().cursor(factory)

    def execute(self, sql, parameters=()):
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql, parameters):
        return self.cursor().executemany(sql, parameters)

    def executescript(self, sql):
        return super().executescript(translate(sql))


def value(db, key, default=None):
    row = db.execute('SELECT value FROM rp_meta WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, key, data):
    db.execute('INSERT OR REPLACE INTO rp_meta VALUES(?,?)', (key,json.dumps(data,ensure_ascii=False,sort_keys=True)))


def is_processing(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='rp_dataset' AND type='table'").fetchone())


def _open(path, *, mode, query_only, factory):
    db = sqlite3.connect(path.as_uri()+'?mode='+mode, uri=True, timeout=30, factory=factory)
    try:
        db.row_factory = sqlite3.Row
        if query_only:
            db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA foreign_keys=ON')
        return db
    except BaseException:
        db.close()
        raise


def _open_processing_reader(path, *, factory=sqlite3.Connection):
    """Probe an already validated destination, allowing SQLite to set up its WAL if needed."""
    def open_and_probe(mode):
        db = _open(path, mode=mode, query_only=True, factory=factory)
        try:
            db.execute('PRAGMA main.schema_version').fetchone()
            return db
        except BaseException:
            db.close()
            raise

    try:
        return open_and_probe('ro')
    except sqlite3.OperationalError as error:
        code = getattr(error, 'sqlite_errorcode', None)
        cant_open = (str(error) == 'unable to open database file' if code is None
                     else code & 0xff == sqlite3.SQLITE_CANTOPEN)
        if (not cant_open or not path.is_file()
                or all(path.with_name(path.name+suffix).exists() for suffix in ('-wal', '-shm'))):
            raise
        return open_and_probe('rw')


def connect(path, *, readonly=False, adapt=True):
    path = validate_destination(path)
    factory = Connection if adapt else sqlite3.Connection
    db = _open_processing_reader(path, factory=factory if readonly else sqlite3.Connection)
    try:
        if not is_processing(db):
            raise ValueError('Not an initialized processing DB; initialize explicitly: '+str(path))
        record = db.execute('SELECT identity,storage_version FROM rp_dataset WHERE singleton=1').fetchone()
        if record is None or record['storage_version'] != 1:
            raise ValueError('Unsupported processing storage schema')
        upstream = value(db,'upstream_source')
        if readonly:
            return db
    except BaseException:
        db.close()
        raise
    db.close()
    validate_destination(path,upstream=upstream)
    db = _open(path, mode='rw', query_only=False, factory=factory)
    try:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        return db
    except BaseException:
        db.close()
        raise


def initialize(path, *, for_migration=False):
    path = validate_destination(path)
    initialized=False
    if path.exists():
        with closing(_open_processing_reader(path)) as check:
            if is_processing(check):
                record=check.execute('SELECT storage_version FROM rp_dataset WHERE singleton=1').fetchone()
                if record is None or record[0]!=1:raise ValueError('Unsupported processing storage schema')
                if for_migration and not check.execute('SELECT 1 FROM rp_migration WHERE key="status"').fetchone():
                    raise ValueError('Use a fresh migration candidate, not an initialized legacy/processing dataset')
                initialized=True
            elif check.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name GLOB 'rp_*'").fetchone():
                raise ValueError('Existing rp_ namespace is not a recognized processing dataset')
            elif for_migration:
                raise ValueError('Catalogue migration requires a fresh candidate, not an existing raw/legacy DB')
    if initialized:
        upgrade_occurrence_keys(path,composite_raw=for_migration)
        return path
    if not path.parent.is_dir():
        raise ValueError('Create the explicit destination parent first')
    with closing(sqlite3.connect(path)) as db:
        # executescript commits first, so wrap the complete initialization in
        # one explicit transaction and roll it back even after DDL failure.
        try:
            db.executescript('BEGIN IMMEDIATE;\n'+RAW_SCHEMA+SCHEMA+triggers())
            db.execute('INSERT INTO rp_dataset VALUES(1,?,1)',(str(uuid.uuid4()),))
            put(db,'schema_version',7)
            put(db,'source_registration_complete',False)
            if for_migration:
                db.execute('INSERT INTO rp_migration VALUES(?,?)',('status',json.dumps('initializing')))
            db.commit()
        except BaseException:
            db.rollback()
            raise
    return path


def ddl_statements(script):
    pending=''
    for line in script.splitlines(keepends=True):
        pending+=line
        if sqlite3.complete_statement(pending):yield pending.strip();pending=''
    if pending.strip():raise ValueError('Incomplete schema upgrade statement')


def execute_ddl(db,script):
    """Execute DDL without executescript's implicit commit during an upgrade."""
    for statement in ddl_statements(script):db.execute(statement)


def upgrade_occurrence_keys(path,*,composite_raw=False):
    """Upgrade this development schema without changing raw legacy fixtures.

    An owned migration candidate can rebuild its raw key to preserve shared
    Steam review occurrences. Existing legacy raw tables retain their schema;
    only their namespaced queue/index/trigger machinery changes.
    """
    with closing(connect(path,adapt=False)) as db:
        raw_pk=[r['name'] for r in sorted(db.execute('PRAGMA table_info(appreviews)').fetchall(),key=lambda r:r['pk']) if r['pk']]
        rebuild=composite_raw and set(raw_pk)!={'appid','recommendationid'}
        queue=[r['name'] for r in db.execute('PRAGMA table_info(rp_dirty_reviews)')]
        view_script=SCHEMA[SCHEMA.index('CREATE VIEW rp_reviews'):]
        changed_views=False
        for definition in ddl_statements(view_script):
            name=definition.split()[2]
            old=db.execute('SELECT sql FROM sqlite_master WHERE type="view" AND name=?',(name,)).fetchone()
            if old is None or old[0].strip().rstrip(';')!=definition.rstrip(';'):changed_views=True
        changed_triggers=False
        for definition in ddl_statements(triggers()):
            name=definition.split()[2]
            old=db.execute('SELECT sql FROM sqlite_master WHERE type="trigger" AND name=?',(name,)).fetchone()
            if old is None or old[0].strip().rstrip(';')!=definition.rstrip(';'):changed_triggers=True
        if not rebuild and not changed_views and not changed_triggers and queue==['appid','recommendationid']:
            db.execute('CREATE INDEX IF NOT EXISTS rp_keys_recommendation ON rp_review_keys(recommendationid,active)')
            db.execute('CREATE INDEX IF NOT EXISTS rp_raw_recommendation ON appreviews(recommendationid)');db.commit();return
        try:
            db.execute('BEGIN IMMEDIATE')
            for name in ['rp_before_review_insert','rp_after_review_insert','rp_after_review_update','rp_after_review_delete']:
                db.execute('DROP TRIGGER IF EXISTS '+name)
            if rebuild or changed_views:
                for name in ['rp_primary_segments','rp_primary_reviews','rp_reviews','rp_games']:db.execute('DROP VIEW IF EXISTS '+name)
            if rebuild:
                db.execute('CREATE TABLE rp_rebuild_reviews(datajson TEXT,recommendationid INTEGER NOT NULL,appid INTEGER NOT NULL,review TEXT,PRIMARY KEY(appid,recommendationid))')
                db.execute('INSERT INTO rp_rebuild_reviews SELECT datajson,recommendationid,appid,review FROM appreviews')
                db.execute('DROP TABLE appreviews')
                db.execute('ALTER TABLE rp_rebuild_reviews RENAME TO appreviews')
                db.execute('CREATE INDEX appreviews_appid_index ON appreviews(appid)')
            if rebuild or changed_views:execute_ddl(db,view_script)
            if queue!=['appid','recommendationid']:
                db.execute('ALTER TABLE rp_dirty_reviews RENAME TO rp_old_dirty_reviews')
                db.execute('CREATE TABLE rp_dirty_reviews(appid INTEGER NOT NULL,recommendationid INTEGER NOT NULL,PRIMARY KEY(appid,recommendationid)) WITHOUT ROWID')
                db.execute('INSERT OR IGNORE INTO rp_dirty_reviews SELECT r.appid,r.recommendationid FROM appreviews r JOIN rp_old_dirty_reviews q USING(recommendationid)')
                db.execute('INSERT OR IGNORE INTO rp_dirty_reviews SELECT k.appid,k.recommendationid FROM rp_review_keys k JOIN rp_old_dirty_reviews q USING(recommendationid)')
                db.execute('DROP TABLE rp_old_dirty_reviews')
            db.execute('CREATE INDEX IF NOT EXISTS rp_keys_recommendation ON rp_review_keys(recommendationid,active)')
            db.execute('CREATE INDEX IF NOT EXISTS rp_raw_recommendation ON appreviews(recommendationid)')
            execute_ddl(db,triggers());db.commit()
        except BaseException:db.rollback();raise


def reconcile(path, *, batch_size=500, full=False, progress=None, source_import=None):
    """Discover raw edits, archive prior selections, and register exact versions.

    Raw-table triggers invalidate pages atomically, even during inference and
    before this pass. The views reject stale source hashes immediately. No
    classifier, tokenizer or model is called here. If supplied, progress receives
    the number of queued keys processed in each committed batch.
    """
    counts = dict(added_reviews=0,edited_reviews=0,blanked_reviews=0,unchanged_reviews=0)
    with closing(connect(path)) as db:
        initial = not value(db,'source_registration_complete',False)
        if initial or full:
            db.execute('INSERT OR IGNORE INTO rp_dirty_reviews SELECT appid,recommendationid FROM appreviews')
            db.execute('INSERT OR IGNORE INTO rp_dirty_reviews SELECT appid,recommendationid FROM rp_review_keys')
            db.commit()
        while True:
            ids = [tuple(r) for r in db.execute('SELECT appid,recommendationid FROM rp_dirty_reviews ORDER BY appid,recommendationid LIMIT ?', (batch_size,))]
            if not ids:
                break
            try:
                db.execute('BEGIN IMMEDIATE')
                for app,rid in ids:
                    raw = db.execute('SELECT appid,review FROM appreviews WHERE appid=? AND recommendationid=?',(app,rid)).fetchone()
                    old = db.execute('SELECT * FROM rp_review_keys WHERE appid=? AND recommendationid=? AND active=1',(app,rid)).fetchone()
                    text = raw['review'] if raw else None
                    checksum = hashlib.sha256(text.encode()).hexdigest() if text is not None and text.strip() else None
                    key = f'{raw["appid"]}-{rid}' if raw else None
                    if old and old['sha']==checksum and old['id']==key:
                        counts['unchanged_reviews']+=1
                    else:
                        if old:
                            prior = dict(old)
                            prior['text'] = db.execute('SELECT text FROM rp_review_versions WHERE review_id=? AND sha=?',(old['id'],old['sha'])).fetchone()[0]
                            segment = db.execute('SELECT * FROM segments WHERE review_id=?',(old['id'],)).fetchone()
                            evidence = {'review':prior,'segment':dict(segment) if segment else None,
                                'attempts':[dict(r) for r in db.execute('SELECT * FROM attempts WHERE review_id=?',(old['id'],))],
                                'resolved':bool(db.execute('SELECT 1 FROM resolved WHERE review_id=?',(old['id'],)).fetchone()),
                                'change_context':{'kind':'raw-table-reconciliation','source_import':source_import}}
                            db.execute('INSERT INTO review_history(import_id,review_id,old_sha,data) VALUES(?,?,?,?)',
                                (source_import or 0,old['id'],old['sha'],json.dumps(evidence,ensure_ascii=False)))
                            for table in ['attempts','segments','resolved','review_input_checks','review_compression_checks','review_token_density_checks']:
                                db.execute(f'DELETE FROM {table} WHERE review_id=?',(old['id'],))
                            db.execute('UPDATE rp_review_keys SET active=0 WHERE id=?',(old['id'],))
                            counts['edited_reviews' if checksum else 'blanked_reviews']+=1
                        elif checksum:
                            counts['added_reviews']+=1
                        if checksum:
                            db.execute('INSERT OR IGNORE INTO rp_review_versions VALUES(?,?,?)',(key,checksum,text))
                            db.execute('INSERT INTO rp_review_keys(id,appid,recommendationid,sha,source_import,active) VALUES(?,?,?,?,?,1) '
                                'ON CONFLICT(id) DO UPDATE SET sha=excluded.sha,source_import=excluded.source_import,active=1',
                                (key,raw['appid'],rid,checksum,source_import))
                    db.execute('DELETE FROM rp_dirty_reviews WHERE appid=? AND recommendationid=?',(app,rid))
                db.commit()
            except BaseException:
                db.rollback()
                raise
            if progress:
                progress(len(ids))
        put(db,'source_registration_complete',True)
        db.commit()
    return counts
