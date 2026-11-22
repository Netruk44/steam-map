import json
import logging
import sqlite3
from typing import Iterable, List


def create_connection(db_file: str) -> sqlite3.Connection:
    """Open an existing dataset for explicit Steam tag ingestion."""
    logging.debug("Creating connection to SQLite database %s", db_file)
    from shared.storage import paths
    from shared.storage.database import is_processing, value

    path = paths.resolved(db_file)
    archive = any(path == root.resolve() / 'source.db' for root in paths.RAW_ARCHIVES)
    if not archive:
        paths.validate_destination(path)
    connection = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=5)
    try:
        connection.execute('PRAGMA query_only=ON')
        if is_processing(connection):
            if archive:
                raise ValueError('The Steam archive must contain raw data only')
            paths.validate_destination(path, upstream=value(connection, 'upstream_source'))
        if not gamelist_exists(connection):
            raise ValueError('gamelist table missing. Run 01_gamedataset/run.py first')
        connection.execute('PRAGMA query_only=OFF')
        connection.execute('PRAGMA journal_mode=WAL')
        return connection
    except BaseException:
        connection.close()
        raise


def gamelist_exists(conn: sqlite3.Connection) -> bool:
    """Check whether the gamelist table exists (populated by 01_gamedataset)."""
    c = conn.cursor()
    c.execute(
        """
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='gamelist'
        """
    )
    exists = c.fetchone()[0] == 1
    c.close()
    return exists


def check_tables(conn: sqlite3.Connection) -> bool:
    """Check whether the tag-related tables already exist."""
    c = conn.cursor()
    c.execute(
        """
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='tags'
        """
    )
    tags_exists = c.fetchone()[0] == 1

    c.execute(
        """
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='app_tags'
        """
    )
    app_tags_exists = c.fetchone()[0] == 1

    c.execute(
        """
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='lastupdate_apptags'
        """
    )
    lastupdate_exists = c.fetchone()[0] == 1

    c.close()
    return tags_exists and app_tags_exists and lastupdate_exists


def create_tables(conn: sqlite3.Connection) -> None:
    """Create tag-related tables if they do not already exist."""
    logging.debug("Creating tag tables in SQLite database")
    c = conn.cursor()

    c.execute(
        """
        CREATE TABLE IF NOT EXISTS tags (
            datajson TEXT,
            tagid INTEGER PRIMARY KEY,
            name TEXT
        )
        """
    )

    c.execute(
        """
        CREATE TABLE IF NOT EXISTS app_tags (
            appid INTEGER,
            tagid INTEGER,
            PRIMARY KEY (appid, tagid),
            FOREIGN KEY(appid) REFERENCES gamelist(appid),
            FOREIGN KEY(tagid) REFERENCES tags(tagid)
        )
        """
    )
    c.execute(
        """
        CREATE INDEX IF NOT EXISTS app_tags_appid_index ON app_tags(appid)
        """
    )
    c.execute(
        """
        CREATE INDEX IF NOT EXISTS app_tags_tagid_index ON app_tags(tagid)
        """
    )

    c.execute(
        """
        CREATE TABLE IF NOT EXISTS lastupdate_apptags (
            appid INTEGER PRIMARY KEY,
            lastupdate INTEGER
        )
        """
    )

    conn.commit()
    c.close()


def insert_taglist(conn: sqlite3.Connection, tags: List[dict]) -> None:
    """Insert or update the master tag list."""
    logging.debug("Inserting %d tags into SQLite database", len(tags))
    c = conn.cursor()
    for tag in tags:
        c.execute(
            """
            INSERT OR REPLACE INTO tags (datajson, tagid, name)
            VALUES (?, ?, ?)
            """,
            (json.dumps(tag), tag["tagid"], tag.get("name")),
        )
    conn.commit()
    c.close()


def replace_app_tags(conn: sqlite3.Connection, appid: int, tag_ids: Iterable[int]) -> None:
    """Commit the fetched tags and success timestamp together, even for an empty list."""
    tag_list = list(tag_ids)
    logging.debug("Replacing tags for appid %s with %d tags", appid, len(tag_list))
    with conn:
        conn.execute("DELETE FROM app_tags WHERE appid = ?", (appid,))
        conn.executemany(
            """
            INSERT OR IGNORE INTO app_tags (appid, tagid)
            VALUES (?, ?)
            """,
            ((appid, int(tag_id)) for tag_id in tag_list),
        )
        conn.execute(
            """
            INSERT INTO lastupdate_apptags (appid, lastupdate)
            VALUES (?, CAST(strftime('%s', 'now') AS INTEGER))
            ON CONFLICT(appid) DO UPDATE SET lastupdate=excluded.lastupdate
            """,
            (appid,),
        )


def get_appids_without_tags(conn: sqlite3.Connection, limit: int = 100) -> List[int]:
    """
    Return appids whose tag list has not been stored yet.

    Ordered by least recently updated so repeated runs continue where they left off.
    """
    c = conn.cursor()
    c.execute(
        """
        SELECT gamelist.appid
        FROM gamelist
        LEFT JOIN (
            SELECT DISTINCT appid FROM app_tags
        ) AS existing ON gamelist.appid = existing.appid
        LEFT JOIN lastupdate_apptags ON gamelist.appid = lastupdate_apptags.appid
        WHERE existing.appid IS NULL
        ORDER BY IFNULL(lastupdate, 0) ASC,
                 random() ASC
        LIMIT ?
        """,
        (limit,),
    )
    appids = [appid[0] for appid in c.fetchall()]
    c.close()
    return appids


def get_appids_ordered(conn: sqlite3.Connection, limit: int = 100) -> List[int]:
    """Return appids ordered by least recently updated (or random) regardless of existing tags."""
    c = conn.cursor()
    c.execute(
        """
        SELECT gamelist.appid
        FROM gamelist
        LEFT JOIN lastupdate_apptags ON gamelist.appid = lastupdate_apptags.appid
        ORDER BY IFNULL(lastupdate, 0) ASC,
                 random() ASC
        LIMIT ?
        """,
        (limit,),
    )
    appids = [appid[0] for appid in c.fetchall()]
    c.close()
    return appids


def get_count_appids_without_tags(conn: sqlite3.Connection) -> int:
    """Return the number of games missing tag information."""
    c = conn.cursor()
    c.execute(
        """
        SELECT COUNT(gamelist.appid)
        FROM gamelist
        LEFT JOIN (
            SELECT DISTINCT appid FROM app_tags
        ) AS existing ON gamelist.appid = existing.appid
        WHERE existing.appid IS NULL
        """
    )
    count = c.fetchone()[0]
    c.close()
    return count
