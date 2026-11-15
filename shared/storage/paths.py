"""Validate processing destinations before SQLite, mkdir or lock creation."""
from pathlib import Path
import os
import sqlite3

REPOSITORY = Path(__file__).resolve().parents[2]
RAW_ARCHIVES = (REPOSITORY / 'datasets' / '__source',)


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
    """Return a canonical destination, rejecting raw roots and file aliases.

    Explicit roots can be supplied by tests or an embedding application. Existing
    files inside raw roots are checked by inode as well, including hard links.
    This function never creates paths or opens a database.
    """
    path = resolved(path)
    roots = RAW_ARCHIVES if protected_roots is None else tuple(map(resolved, protected_roots))
    for root in roots:
        root = resolved(root)
        if path == root or root in path.parents:
            raise ValueError('Processing destination is a protected raw archive: ' + str(path))
        if path.exists() and root.is_dir():
            for candidate in root.rglob('*'):
                if candidate.is_file() and same_file(path, candidate):
                    raise ValueError('Processing destination aliases a protected raw archive: ' + str(path))
    if upstream is not None and same_file(path, upstream):
        raise ValueError('Source and processing destination must be different files')
    return path


def connect_readonly(path, *, timeout=30):
    """No filename guessing, journal changes, schema migration or write fallback."""
    path = resolved(path)
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=timeout)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    return db
