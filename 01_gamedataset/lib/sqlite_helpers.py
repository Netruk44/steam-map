import sqlite3
import json
import logging
import tqdm

from shared.storage.paths import connect_source, resolved
from shared.storage.roles import database_role

## SQLite functions

def create_connection(db_file, *, new=False):
    """Create a new source or open an existing source for Steam collection."""
    logging.debug("Creating connection to SQLite database")
    path = resolved(db_file)
    if not new:
        connection = connect_source(path)
    else:
        # Reserve the path without overwriting an existing database.
        with path.open('xb'):
            pass
        connection = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=5)
    try:
        if new:
            connection.execute('BEGIN IMMEDIATE')
            if database_role(connection) is not None:
                raise ValueError('Another command already initialized the database')
            create_tables(connection)
        connection.execute('PRAGMA journal_mode = WAL')
        return connection
    except BaseException:
        connection.close()
        raise

def check_tables(conn):
    '''
    Checks if the tables exist in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        bool: True if the tables exist, False otherwise.
    '''
    logging.debug("Checking if tables exist in SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='gamelist'
    ''')
    gamelist_exists = c.fetchone()[0] == 1

    c.execute('''
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='appdetails'
    ''')
    appdetails_exists = c.fetchone()[0] == 1

    c.execute('''
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='appreviews'
    ''')
    appreviews_exists = c.fetchone()[0] == 1

    c.close()

    return gamelist_exists and appdetails_exists and appreviews_exists

def create_tables(conn):
    '''
    Creates the tables in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
    '''
    logging.debug("Creating tables in SQLite database")

    c = conn.cursor()

    # Create table 'gamelist'
    c.execute('''
        CREATE TABLE IF NOT EXISTS gamelist (
            datajson TEXT,
            appid INTEGER PRIMARY KEY,
            name TEXT
        )
    ''')

    # Create table 'appdetails'
    c.execute('''
        CREATE TABLE IF NOT EXISTS appdetails (
            datajson TEXT,
            appid INTEGER PRIMARY KEY,
            storedescription TEXT,
            type TEXT,
            content_descriptors TEXT
        )
    ''')

    # Add index to 'appdetails' for type
    c.execute('''
        CREATE INDEX IF NOT EXISTS appdetails_type_index ON appdetails(type)
    ''')

    # Create table 'lastupdate_appdetails'
    c.execute('''
        CREATE TABLE IF NOT EXISTS lastupdate_appdetails (
            appid INTEGER PRIMARY KEY,
            lastupdate INTEGER
        )
    ''')

    # Create table 'appreviews'
    c.execute('''
        CREATE TABLE IF NOT EXISTS appreviews (
            datajson TEXT,
            recommendationid INTEGER PRIMARY KEY,
            appid INTEGER,
            review TEXT,
            FOREIGN KEY(appid) REFERENCES gamelist(appid)
        )
    ''')

    # Add index to 'appreviews' for appid
    c.execute('''
        CREATE INDEX IF NOT EXISTS appreviews_appid_index ON appreviews(appid)
    ''')

    # Create table 'appdetails_reviewsumamry'
    c.execute('''
        CREATE TABLE IF NOT EXISTS appdetails_reviewsummary (
            appid INTEGER PRIMARY KEY,
            review_score INTEGER,
            review_score_desc TEXT,
            total_positive INTEGER,
            total_negative INTEGER,
            total_reviews INTEGER
        )
    ''')

    # Create table 'lastupdate_appreviews'
    c.execute('''
        CREATE TABLE IF NOT EXISTS lastupdate_appreviews (
            appid INTEGER PRIMARY KEY,
            lastupdate INTEGER
        )
    ''')

    conn.commit()
    c.close()

def insert_gamelist(conn, gamelist):
    '''
    Inserts a list of games into the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        gamelist (list): A list of dictionaries containing the appid and name of each game.
    '''
    logging.debug("Inserting gamelist into SQLite database")

    c = conn.cursor()

    for game in gamelist:
        c.execute('''
            INSERT OR IGNORE INTO gamelist (datajson, appid, name)
            VALUES (?, ?, ?)
        ''', (json.dumps(game), game["appid"], game.get("name") or f'App {game["appid"]}'))

    conn.commit()
    c.close()

def get_known_appids(conn):
    '''
    Returns a list of all appids in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        list: A list of all appids in the SQLite database.
    '''
    logging.debug("Getting all appids from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT appid FROM gamelist
    ''')
    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return appids

def insert_appdetails(conn, appid, appdetails):
    '''
    Inserts a list of games into the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appdetails (list): A list of dictionaries containing the details of each game.
    '''
    logging.debug("Inserting appdetails into SQLite database")

    c = conn.cursor()

    c.execute('''
        INSERT OR REPLACE INTO appdetails (datajson, appid, storedescription, type, content_descriptors)
        VALUES (?, ?, ?, ?, ?)
    ''', (json.dumps(appdetails), appid, appdetails["detailed_description"], appdetails["type"], str(appdetails["content_descriptors"]["ids"])))

    conn.commit()
    c.close()

def mark_appdetails_updated(conn, appid):
    '''
    Marks the appdetails for a game as updated in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid of the game.
    '''
    logging.debug("Marking appdetails for appid " + str(appid) + " as updated in SQLite database")

    c = conn.cursor()

    c.execute('''
        INSERT OR IGNORE INTO lastupdate_appdetails (appid, lastupdate)
        VALUES (?, NULL)
    ''', (appid,))

    c.execute('''
        UPDATE lastupdate_appdetails
        SET lastupdate = CAST(strftime('%s', 'now') AS INTEGER)
        WHERE appid = ?
    ''', (appid,))

    conn.commit()
    c.close()

def insert_appreviews(conn, appid, appreviews):
    '''
    Inserts a list of reviews for a game into the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid of the game.
        appreviews (list): A list of dictionaries containing the reviews of the game.
    '''
    logging.debug("Inserting appreviews for appid " + str(appid) + " into SQLite database")

    c = conn.cursor()

    for review in appreviews:
        c.execute('''
            INSERT OR REPLACE INTO appreviews (datajson, recommendationid, appid, review)
            VALUES (?, ?, ?, ?)
        ''', (json.dumps(review), review["recommendationid"], appid, review["review"]))           

    conn.commit()
    c.close()

def mark_appreviews_updated(conn, appid):
    '''
    Marks the appreviews for a game as updated in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid of the game.
    '''
    logging.debug("Marking appreviews for appid " + str(appid) + " as updated in SQLite database")

    c = conn.cursor()

    c.execute('''
        INSERT OR IGNORE INTO lastupdate_appreviews (appid, lastupdate)
        VALUES (?, NULL)
    ''', (appid,))

    c.execute('''
        UPDATE lastupdate_appreviews
        SET lastupdate = CAST(strftime('%s', 'now') AS INTEGER)
        WHERE appid = ?
    ''', (appid,))

    conn.commit()
    c.close()

def insert_appdetails_reviewsummary(conn, appid, reviewsummary):
    '''
    Inserts or updates the review summary for an app.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid of the game.
        reviewsummary (dict): A dict containing review_score, review_score_desc,
                              total_positive, total_negative, total_reviews.
                              (num_reviews is ignored if present)
    '''
    logging.debug("Inserting appdetails_reviewsummary for appid " + str(appid) + " into SQLite database")

    c = conn.cursor()

    if reviewsummary is None:
        c.execute('''
            INSERT OR REPLACE INTO appdetails_reviewsummary
            (appid, review_score, review_score_desc, total_positive, total_negative, total_reviews)
            VALUES (?, NULL, NULL, NULL, NULL, NULL)
        ''', (appid,))
    else:
        review_score = reviewsummary.get('review_score')
        review_score_desc = reviewsummary.get('review_score_desc')
        total_positive = reviewsummary.get('total_positive')
        total_negative = reviewsummary.get('total_negative')
        total_reviews = reviewsummary.get('total_reviews')

        c.execute('''
            INSERT OR REPLACE INTO appdetails_reviewsummary
            (appid, review_score, review_score_desc, total_positive, total_negative, total_reviews)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (appid, review_score, review_score_desc, total_positive, total_negative, total_reviews))

    conn.commit()
    c.close()

def get_appreview_recommendationids(conn, appid):
    '''
    Returns a list of all recommendationids for a game in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid of the game.

    Returns:
        list: A list of all recommendationids for a game in the SQLite database.
    '''
    logging.debug("Getting all recommendationids for appid " + str(appid) + " from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT recommendationid FROM appreviews WHERE appid = ?
    ''', (appid,))
    recommendationids = [recommendationid[0] for recommendationid in c.fetchall()]

    c.close()

    return recommendationids

def get_appdetails_to_update(conn, count=100):
    '''
    Returns a list of appids that need updating in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        count (int): The number of appids to return.

    Returns:
        list: A list of appids that do not exist in appdetails, ordered by least recently updated.
    '''
    logging.debug("Getting " + str(count) + " appids to update from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT gamelist.appid 
        FROM gamelist
        LEFT JOIN lastupdate_appdetails ON gamelist.appid = lastupdate_appdetails.appid
        LEFT JOIN appdetails ON gamelist.appid = appdetails.appid
        ORDER BY IFNULL(lastupdate, 0) ASC,         -- order by least recently updated
                random() ASC                        -- randomize order of appids that have not been updated
        LIMIT ?
    ''', (count,))
    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return appids

def get_appreviews_to_update(conn, minimum_review_count = 100, output_count=100):
    '''
    Returns a list of appids that need updating in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        count (int): The number of appids to return.

    Returns:
        list: A list of appids that do not exist in appreviews, ordered by least recently updated.
    '''
    logging.debug("Getting " + str(output_count) + " appids to update from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT gamelist.appid 
        FROM gamelist
        LEFT JOIN lastupdate_appreviews ON gamelist.appid = lastupdate_appreviews.appid
        LEFT JOIN (
            SELECT appid, count(appid) as review_count
            FROM appreviews
            GROUP BY appid
        ) AS review_count ON gamelist.appid = review_count.appid
        WHERE IFNULL(review_count.review_count, 0) < ?      -- app has less than minimum_review_count reviews
        ORDER BY IFNULL(lastupdate, 0) ASC,                 -- order by least recently updated
              random() ASC                                  -- randomize order of appids that have not been updated
        LIMIT ?
    ''', (minimum_review_count, output_count))
    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return appids

def get_appsummaries_to_update(conn, output_count=100):
    '''
    Returns a list of appids that need a review summary in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        count (int): The number of appids to return.

    Returns:
        list: A list of appids that do not have review summaries, ordered by least recently updated.
    '''
    logging.debug("Getting " + str(output_count) + " appids to update from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT appdetails.appid -- Use appdetails so we don't fetch review summaries for non-existent apps
        FROM appdetails
        LEFT JOIN appdetails_reviewsummary ON appdetails.appid = appdetails_reviewsummary.appid
        WHERE appdetails_reviewsummary.appid IS NULL
        ORDER BY random() ASC                              -- randomize order
        LIMIT ?
    ''', (output_count,))
    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return appids

def get_count_appids_without_details(conn):
    '''
    Returns the count of appids that do not have details in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
    Returns:
        int: The count of appids that do not have details in the SQLite database.
    '''
    logging.debug("Getting count of appids without details from SQLite database")
    c = conn.cursor()
    c.execute('''
        SELECT COUNT(gamelist.appid)
        FROM gamelist
        LEFT JOIN appdetails ON gamelist.appid = appdetails.appid
        WHERE appdetails.appid IS NULL
    ''')
    count = c.fetchone()[0]
    c.close()
    return count

def get_count_appids_without_reviews(conn):
    '''
    Returns the count of appids that do not have reviews in the SQLite database.
    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
    Returns:
        int: The count of appids that do not have reviews in the SQLite database.
    '''
    logging.debug("Getting count of appids without reviews from SQLite database")
    c = conn.cursor()
    c.execute('''
        SELECT COUNT(gamelist.appid)
        FROM gamelist
        LEFT JOIN appreviews ON gamelist.appid = appreviews.appid
        WHERE appreviews.appid IS NULL
    ''')
    count = c.fetchone()[0]
    c.close()
    return count

def get_count_appids_with_less_than_n_reviews(conn, n):
    '''
    Returns the count of appids that have less than n reviews in the SQLite database.
    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        n (int): The number of reviews.
    Returns:
        int: The count of appids that have less than n reviews in the SQLite database.
    '''
    logging.debug("Getting count of appids with less than " + str(n) + " reviews from SQLite database")
    c = conn.cursor()
    c.execute('''
        SELECT COUNT(gamelist.appid)
        FROM gamelist
        LEFT JOIN (
            SELECT appid, count(appid) as review_count
            FROM appreviews
            GROUP BY appid
        ) AS review_count ON gamelist.appid = review_count.appid
        WHERE IFNULL(review_count.review_count, 0) < ?
    ''', (n,))
    count = c.fetchone()[0]
    c.close()
    return count

def get_count_appids_missing_review_summaries(conn):
    '''
    Returns the count of appids that do not have review summaries in the SQLite database.
    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
    Returns:
        int: The count of appids that do not have review summaries in the SQLite database.
    '''
    logging.debug("Getting count of appids without review summaries from SQLite database")
    c = conn.cursor()
    c.execute('''
        SELECT COUNT(gamelist.appid)
        FROM gamelist
        LEFT JOIN appdetails_reviewsummary ON gamelist.appid = appdetails_reviewsummary.appid
        WHERE appdetails_reviewsummary.appid IS NULL
    ''')
    count = c.fetchone()[0]
    c.close()
    return count
