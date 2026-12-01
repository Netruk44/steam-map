"""Validate destination paths before any write, mkdir or lock creation."""
from contextlib import closing
from pathlib import Path
import os
import sqlite3

from .roles import database_role, require_role

REPOSITORY = Path(__file__).resolve().parents[2]


def resolved(path):
    return Path(path).expanduser().resolve()


def same_file(left, right):
    left, right = resolved(left), resolved(right)
    if left == right:
        return True
    try:
        return os.path.samefile(left, right)
    except FileNotFoundError:
        return False


def validate_destination(path, *, upstream=None, protected_roots=None):
    """Return a canonical destination, rejecting source DBs and protected directories.

    Local protection also covers files with no SQLite schema, including sidecars.
    Existing SQLite destinations are inspected read-only.
    """
    path = resolved(path)
    if upstream is not None and same_file(path, upstream):
        raise ValueError('Source and processing destination must be different files')
    roots = protected_roots
    if roots is None:
        roots = filter(None, os.environ.get('STEAM_PROTECTED_SOURCE_DIRS', '').split(os.pathsep))
    for root in roots:
        root = resolved(root)
        if path == root or root in path.parents:
            raise ValueError('Processing destination is a protected raw archive: ' + str(path))
        if path.exists() and root.is_dir():
            for candidate in root.rglob('*'):
                if candidate.is_file() and same_file(path, candidate):
                    raise ValueError('Processing destination aliases a protected raw archive: ' + str(path))
    reject_source_database(path)
    for suffix in ('-wal', '-shm', '-journal'):
        if path.name.endswith(suffix):
            reject_source_database(path.with_name(path.name[:-len(suffix)]))
            break
    return path


def reject_source_database(path):
    if not path.is_file():
        return
    with path.open('rb') as stream:
        if stream.read(16) != b'SQLite format 3\0':
            return
    with closing(connect_readonly(path)) as db:
        if database_role(db) == 'source':
            raise ValueError('Processing destination is a source database: ' + str(path))


def connect_readonly(path, *, timeout=30):
    """No filename guessing, journal changes, schema migration or write fallback."""
    path = resolved(path)
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=timeout)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    return db


def connect_source(path, *, timeout=5):
    """Open an existing source for collector writes after validating its role."""
    path = resolved(path)
    db = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=timeout)
    try:
        db.execute('PRAGMA query_only=ON')
        require_role(db, 'source')
        db.execute('PRAGMA query_only=OFF')
        return db
    except BaseException:
        db.close()
        raise
