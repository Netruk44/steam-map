"""Identify dataset roles from the SQLite schema, independent of the path."""


def database_role(db):
    """Recognize working metadata and the review schema of existing Steam sources."""
    tables = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('rp_dataset', 'appreviews')")}
    if 'rp_dataset' in tables:
        return 'working'
    if 'appreviews' in tables:
        columns = {row[1] for row in db.execute('PRAGMA table_info(appreviews)')}
        if {'appid', 'recommendationid', 'review'} <= columns:
            return 'source'
    return None


def require_role(db, expected):
    actual = database_role(db)
    if actual != expected:
        raise ValueError(f'Expected a {expected} database, found {actual or "an unrecognized database"}')
