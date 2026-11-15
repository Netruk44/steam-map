"""Shared durable storage, source-version history and per-game invalidation."""
import contextlib
import contextvars
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

_source=Path(__file__).resolve()
sys.path.insert(0,str(_source.parents[2] if _source.parent.name=='pipeline' and _source.parent.parent.name=='shared' else _source.parents[1]))
from shared.storage.paths import validate_destination,REPOSITORY
from shared.storage.runtime import ACTIVE, stage_lock

# All production weights/tokenizers must already be cached. Some Transformers
# helpers probe optional Hub files even with local_files_only on the main load.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

_stage_progress = contextvars.ContextVar('pipeline_stage_progress', default=None)

REPO = REPOSITORY
ROOT = REPO/'shared/resources/pipeline-v1'
GAME_TYPE_PREDICATE = "json_extract(g.details, '$.type') = 'game'"
# Preserve the legacy 02_embeddingdataset exclusion, including mixed lists.
BANNED_CONTENT_DESCRIPTORS = (3, 4)
BANNED_CONTENT_PREDICATE = """EXISTS(SELECT 1 FROM json_each(g.details, '$.content_descriptors.ids') descriptor
 WHERE descriptor.value IN (3,4,'3','4'))"""
GAME_PREDICATE = f'({GAME_TYPE_PREDICATE}) AND NOT ({BANNED_CONTENT_PREDICATE})'
SCHEMA = '''
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE games (appid INTEGER PRIMARY KEY, label TEXT, total_reviews INTEGER, review_score INTEGER, details TEXT NOT NULL);
CREATE TABLE reviews (id TEXT PRIMARY KEY, appid INTEGER NOT NULL REFERENCES games(appid), recommendationid INTEGER, text TEXT NOT NULL, sha TEXT NOT NULL, source_import INTEGER);
CREATE INDEX reviews_app ON reviews(appid, recommendationid);
CREATE TABLE attempts (review_id TEXT NOT NULL REFERENCES reviews(id), pass TEXT NOT NULL, name TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(review_id,pass,name));
CREATE TABLE segments (review_id TEXT PRIMARY KEY REFERENCES reviews(id), offsets TEXT NOT NULL, outcome TEXT NOT NULL, selected TEXT, data TEXT NOT NULL);
CREATE INDEX segment_outcome ON segments(outcome);
CREATE TABLE resolved (review_id TEXT PRIMARY KEY REFERENCES reviews(id));
CREATE TABLE packed_games (appid INTEGER PRIMARY KEY REFERENCES games(appid), snippets INTEGER, pages INTEGER);
CREATE TABLE pages (id TEXT PRIMARY KEY, appid INTEGER NOT NULL REFERENCES games(appid), number INTEGER, body TEXT NOT NULL,
 tokens INTEGER NOT NULL, input_tokens INTEGER NOT NULL, oversize INTEGER NOT NULL, members TEXT NOT NULL, document_sha TEXT NOT NULL);
CREATE INDEX pages_app ON pages(appid,number);
CREATE INDEX pages_doc ON pages(document_sha);
CREATE TABLE vectors (document_sha TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL, sha TEXT NOT NULL);
CREATE TABLE profiles (appid INTEGER PRIMARY KEY REFERENCES games(appid), dimension INTEGER NOT NULL, vector BLOB NOT NULL, sha TEXT NOT NULL);
CREATE TABLE profile_inputs (appid INTEGER PRIMARY KEY REFERENCES profiles(appid) ON DELETE CASCADE,
 signature TEXT NOT NULL, embedded_pages INTEGER NOT NULL, total_pages INTEGER NOT NULL, source_tokens INTEGER NOT NULL);
'''
INPUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS input_policies (id INTEGER PRIMARY KEY, sha TEXT UNIQUE NOT NULL, config TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS review_input_checks (review_id TEXT PRIMARY KEY REFERENCES reviews(id) ON DELETE CASCADE,
 source_sha TEXT NOT NULL, policy_id INTEGER NOT NULL REFERENCES input_policies(id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS review_input_transforms (review_id TEXT NOT NULL, source_sha TEXT NOT NULL,
 policy_sha TEXT NOT NULL, text TEXT NOT NULL, sha TEXT NOT NULL, data TEXT NOT NULL,
 PRIMARY KEY(review_id,source_sha,policy_sha)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS review_input_allow (review_id TEXT NOT NULL, source_sha TEXT NOT NULL, policy_sha TEXT NOT NULL, reason TEXT NOT NULL, PRIMARY KEY(review_id,source_sha,policy_sha)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS reviews_source_versions ON reviews(id,sha);
"""
SCHEMA += INPUT_SCHEMA
COMPRESSION_SCHEMA = '''
CREATE TABLE IF NOT EXISTS review_compression_checks (
 review_id TEXT PRIMARY KEY REFERENCES reviews(id) ON DELETE CASCADE,
 source_sha TEXT NOT NULL, policy_sha TEXT NOT NULL) WITHOUT ROWID;
'''
SCHEMA += COMPRESSION_SCHEMA
TOKEN_DENSITY_SCHEMA = '''
CREATE TABLE IF NOT EXISTS review_token_density_checks (
 review_id TEXT PRIMARY KEY REFERENCES reviews(id) ON DELETE CASCADE,
 source_sha TEXT NOT NULL, input_sha TEXT NOT NULL, policy_sha TEXT NOT NULL,
 utf8_bytes INTEGER NOT NULL, content_tokens INTEGER) WITHOUT ROWID;
'''
SCHEMA += TOKEN_DENSITY_SCHEMA
PROFILE_SCHEMA = '''CREATE TABLE IF NOT EXISTS profile_inputs (
 appid INTEGER PRIMARY KEY REFERENCES profiles(appid) ON DELETE CASCADE,
 signature TEXT NOT NULL, embedded_pages INTEGER NOT NULL, total_pages INTEGER NOT NULL, source_tokens INTEGER NOT NULL);
'''
SOURCE_SCHEMA = '''
CREATE TABLE IF NOT EXISTS source_imports (id INTEGER PRIMARY KEY, source_path TEXT NOT NULL, started REAL NOT NULL, status TEXT NOT NULL, summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS review_history (version INTEGER PRIMARY KEY, import_id INTEGER NOT NULL, review_id TEXT NOT NULL, old_sha TEXT NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS history_review ON review_history(review_id,version);
'''
QUARANTINE_SCHEMA = '''
CREATE TABLE IF NOT EXISTS quarantine_batches (id TEXT PRIMARY KEY, created REAL NOT NULL, manifest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS review_quarantine (review_id TEXT NOT NULL, text_sha256 TEXT NOT NULL, reason TEXT NOT NULL, batch TEXT NOT NULL REFERENCES quarantine_batches(id), PRIMARY KEY(review_id,text_sha256));
CREATE VIEW IF NOT EXISTS primary_reviews AS SELECT r.* FROM reviews r
 WHERE NOT EXISTS(SELECT 1 FROM review_quarantine q WHERE q.review_id=r.id AND q.text_sha256=r.sha);
CREATE VIEW IF NOT EXISTS primary_segments AS SELECT s.* FROM segments s JOIN primary_reviews r ON r.id=s.review_id;
'''


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = validate_destination(path)
    tmp = validate_destination(path.with_suffix(path.suffix + '.tmp'))
    active=ACTIVE.get()
    if active:
        for target in [path,tmp]:
            validate_destination(target,upstream=active['db'])
            validate_destination(target,upstream=active['upstream'])
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def meta(db, key, default=None):
    r = db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
    return json.loads(r[0]) if r else default


def put(db, key, value):
    db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, dumps(value)))


def pin(db, key, value):
    prior = meta(db, key)
    if prior is not None and prior != value:
        raise ValueError(f'{key} differs from this dataset; use a new dataset or fork before deriving pages')
    put(db, key, value)
    db.commit()


def migrate(db):
    version = meta(db, 'schema_version', 1)
    if version >= 7:
        return
    if version < 2:
        db.executescript(SOURCE_SCHEMA)
        if 'source_import' not in {r[1] for r in db.execute('PRAGMA table_info(reviews)')}:
            db.execute('ALTER TABLE reviews ADD COLUMN source_import INTEGER')
        # Move mutable corpus identities out of otherwise unchanged recipe pins.
        def clean_packing(value):
            if isinstance(value, dict):
                return {k: clean_packing(v) for k, v in value.items() if k not in ['selection_sha256', 'unresolved_reviews']}
            return value
        for key in ['packing_config', 'embedding_config', 'pooling_config']:
            old = meta(db, key)
            if old is not None:
                if key == 'packing_config':
                    put(db, 'packing_input', {k: old[k] for k in ['selection_sha256', 'unresolved_reviews'] if k in old})
                put(db, key, clean_packing(old))
    db.executescript(QUARANTINE_SCHEMA)
    db.executescript(PROFILE_SCHEMA + INPUT_SCHEMA + COMPRESSION_SCHEMA + TOKEN_DENSITY_SCHEMA)
    put(db, 'schema_version', 7)
    db.commit()


def primary_tables(db):
    from shared.storage.database import Connection
    if isinstance(db, Connection):
        return 'primary_reviews', 'primary_segments'
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='primary_reviews'").fetchone()
    return ('primary_reviews', 'primary_segments') if exists else ('reviews', 'segments')


def table_exists(db, name):
    from shared.storage.database import Connection, NAMES
    physical = NAMES.get(name,name) if isinstance(db,Connection) else name
    return bool(db.execute('SELECT 1 FROM sqlite_master WHERE name=?',(physical,)).fetchone())


def population(db):
    reviews, _ = primary_tables(db)
    stored = db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0]
    primary = db.execute(f'SELECT COUNT(*) FROM {reviews}').fetchone()[0]
    return {'stored_reviews': stored, 'primary_reviews': primary, 'quarantined_reviews': stored - primary}


def connect(run, readonly=False, allow_source_sync=False):
    run = Path(run).resolve()
    active = ACTIVE.get()
    if active and run == active['work']:
        from shared.storage.database import connect as direct_connect
        return direct_connect(active['db'],readonly=readonly)
    path = run / 'pipeline.sqlite3'
    if not readonly:
        validate_destination(path)
    db = sqlite3.connect(path.as_uri() + ('?mode=ro' if readonly else '?mode=rw'), uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    if not readonly:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        migrate(db)
    # Committed rows are usable while any upstream invocation is incomplete.
    # allow_source_sync remains an accepted argument for older callers.
    assets = meta(db, 'assets')
    if assets is None:
        db.close()
        raise ValueError('Dataset assets have not been initialized')
    for name, expected in assets.items():
        if file_sha(run / 'assets' / name) != expected:
            raise ValueError('Frozen asset changed: ' + name)
    return db


@contextlib.contextmanager
def writer(run, phase=None):
    run = validate_destination(run)
    active = ACTIVE.get()
    if active and run == active['work']:
        if phase is not None and (not phase or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in phase)):
            raise ValueError('Invalid stage lock name')
        with stage_lock(phase):
            yield
        return
    run.mkdir(parents=True, exist_ok=True)
    if phase is not None and (not phase or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in phase)):
        raise ValueError('Invalid stage lock name')
    # A legacy embedding process may still hold the old dataset-wide lock.
    # Downstream stages can coexist with it, but a second embedding must not.
    if phase == 'embedding':
        with (run / '.writer.lock').open('a') as legacy:
            try:
                fcntl.flock(legacy.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another stage is running with the legacy dataset lock; do not start a second embedding process') from None
            fcntl.flock(legacy.fileno(), fcntl.LOCK_UN)
    filename = '.writer.lock' if phase is None else f'.{phase}.writer.lock'
    with (run / filename).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another stage is writing this dataset' if phase is None else f'Another {phase} invocation is already running') from None
        yield


@contextlib.contextmanager
def stage(db, run, name):
    start = time.monotonic()
    progress = ProgressFile(Path(run) / (name + '-progress.json'))
    token = _stage_progress.set(progress)
    status, error = 'failed', None
    try:
        put(db, name + '_status', 'running')
        db.commit()
        progress.update({'stage': name, 'status': 'running'}, force=True)
        yield
        put(db, name + '_status', 'complete')
        put(db, name + '_last_seconds', time.monotonic() - start)
        db.commit()
        status = 'complete'
    except BaseException as e:
        status = 'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'
        error = f'{type(e).__name__}: {e}'
        db.rollback()
        put(db, name + '_status', status)
        put(db, name + '_error', error)
        db.commit()
        raise
    finally:
        try:
            # Read the latest in-memory counters, including updates suppressed
            # by the timer. Final status never depends on a database read.
            progress.update({**progress.latest, 'stage': name, 'status': status,
                'last_process_seconds': time.monotonic() - start,
                **({'error': error} if error is not None else {})}, force=True)
        finally:
            _stage_progress.reset(token)


class ProgressFile:
    """Coalesce status snapshots; terminal states always bypass the timer."""
    def __init__(self, path, interval_seconds=None):
        self.path = Path(path).resolve()
        self.interval = float(os.environ.get('REVIEW_PIPELINE_PROGRESS_SECONDS', '60')
                              if interval_seconds is None else interval_seconds)
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError('Progress interval must be finite and positive')
        self.last = None
        self.latest = {}

    def update(self, value, force=False):
        self.latest = dict(value)
        now = time.monotonic()
        if (force or value.get('status') in ('complete', 'failed', 'interrupted')
                or self.last is None or now - self.last >= self.interval):
            save(self.path, {**self.latest, 'updated_unix': time.time()})
            self.last = now


class Progress:
    """Keep current counters in memory and throttle routine status writes."""
    def __init__(self, run, stage_name):
        self.path = (Path(run) / (stage_name + '-progress.json')).resolve()
        self.stage_name = stage_name
        active = _stage_progress.get()
        self.reporter = active if active is not None and active.path == self.path else ProgressFile(self.path)

    def update(self, bar, **extra):
        self.reporter.update({'stage': self.stage_name, 'status': 'running',
            'completed': bar.n, 'total': bar.total, **extra},
            force=bar.n == bar.total and self.reporter is not _stage_progress.get())


def require(db, key):
    if meta(db, key + '_status') != 'complete':
        raise ValueError('Complete stage first: ' + key)


def selection_digest(db):
    h = hashlib.sha256()
    _, table = primary_tables(db)
    for r in db.execute(f'SELECT review_id,offsets,outcome,selected FROM {table} ORDER BY review_id'):
        h.update((dumps(list(r)) + '\n').encode())
    return h.hexdigest()


def invalidate_game(db, appid):
    """Caller commits this atomically with the source/selection change.

    Vectors remain available during repacking. Successful pack commands then
    prune unreferenced ones unless explicitly retained. Recipe pins stay fixed.
    """
    db.execute('DELETE FROM profile_inputs WHERE appid=?', (appid,))
    db.execute('DELETE FROM profiles WHERE appid=?', (appid,))
    db.execute('DELETE FROM pages WHERE appid=?', (appid,))
    db.execute('DELETE FROM packed_games WHERE appid=?', (appid,))
    for name in ['packing', 'embedding', 'pooling']:
        put(db, name + '_status', 'pending')


def invalidate_selection(db, review_id, offsets):
    old = db.execute('SELECT offsets,outcome FROM segments WHERE review_id=?', (review_id,)).fetchone()
    if old is None or old[1] == 'failed' or json.loads(old[0]) != offsets:
        table, _ = primary_tables(db)
        source = db.execute(f'SELECT appid FROM {table} WHERE id=?', (review_id,)).fetchone()
        if source is None:
            return
        appid = source[0]
        if db.execute('SELECT 1 FROM packed_games WHERE appid=?', (appid,)).fetchone():
            invalidate_game(db, appid)


class StaleReview(Exception):
    """An input changed while inference was running; its new version is pending."""


def assert_current_review(db, case):
    table, _ = primary_tables(db)
    row = db.execute(f'SELECT sha FROM {table} WHERE id=?', (case['id'],)).fetchone()
    if row is None or row[0] != case['sha']:
        raise StaleReview('Source review changed during processing: ' + case['id'])


def assert_pending_review(db, case):
    row = db.execute('SELECT outcome FROM segments WHERE review_id=?', (case['id'],)).fetchone()
    if row is not None and row[0] in ('accepted', 'unresolved'):
        raise StaleReview('Another selection was saved during processing: ' + case['id'])


@contextlib.contextmanager
def review_transaction(db, case):
    """Only commit generated evidence for the still-current source version."""
    db.execute('BEGIN IMMEDIATE')
    try:
        assert_current_review(db, case)
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def check_vectors(blob, dimension, expected_sha):
    import numpy as np
    if digest(blob) != expected_sha:
        raise ValueError('Vector checksum mismatch')
    v = np.frombuffer(blob, dtype='<f4')
    if v.shape != (dimension,) or not np.isfinite(v).all() or np.linalg.norm(v) <= 0:
        raise ValueError('Invalid vector')
    return v
