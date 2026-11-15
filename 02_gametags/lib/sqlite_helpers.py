import json
import logging
import sqlite3
from typing import Iterable, List


def create_connection(db_file: str) -> sqlite3.Connection:
    """Create a connection to the SQLite database with sensible defaults."""
    logging.debug("Creating connection to SQLite database %s", db_file)
    from shared.storage.paths import validate_destination,connect_readonly
    from shared.storage.database import is_processing,value
    from contextlib import closing
    path=validate_destination(db_file)
    with closing(connect_readonly(path)) as check:
        if is_processing(check):validate_destination(path,upstream=value(check,'upstream_source'))
    connection = sqlite3.connect(path.as_uri()+'?mode=rw',uri=True)
    connection.execute("PRAGMA busy_timeout = 5000")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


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
    """Replace the tag set for an appid with the provided tag ids."""
    tag_list = list(tag_ids)
    logging.debug("Replacing tags for appid %s with %d tags", appid, len(tag_list))
    c = conn.cursor()
    c.execute("DELETE FROM app_tags WHERE appid = ?", (appid,))
    for tag_id in tag_list:
        c.execute(
            """
            INSERT OR IGNORE INTO app_tags (appid, tagid)
            VALUES (?, ?)
            """,
            (appid, int(tag_id)),
        )
    conn.commit()
    c.close()


def mark_apptags_updated(conn: sqlite3.Connection, appid: int) -> None:
    """Mark an appid as recently updated."""
    logging.debug("Marking tags for appid %s as updated", appid)
    c = conn.cursor()
    c.execute(
        """
        INSERT OR IGNORE INTO lastupdate_apptags (appid, lastupdate)
        VALUES (?, NULL)
        """,
        (appid,),
    )
    c.execute(
        """
        UPDATE lastupdate_apptags
        SET lastupdate = CAST(strftime('%s', 'now') AS INTEGER)
        WHERE appid = ?
        """,
        (appid,),
    )
    conn.commit()
    c.close()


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
