import sqlite3
import logging
from typing import List, Optional, Set, Dict, Any
import pickle
import json
import embedding_provenance


'''
Steam Content Descriptors:

1 - Some Nudity or Sexual Content
    Includes: Baldur's Gate 3, Cyberpunk 2077, Skyrim, etc.

2 - Frequent Violence or Gore
    Includes: Elden Ring, Counter-Strike 2, Call of Duty

3 - Adult Only Sexual Content
    Includes: Pornographic games

4 - Frequent Nudity or Sexual Content
    Includes: Hentai games

5 - General Mature Content
    Includes: GTA 5, RDR 2, Disco Elysium, etc.

'''
banned_descriptors = set([3, 4]) # Will not generate embeddings for these games

def create_connection(db_file: str = "steam.db") -> sqlite3.Connection:
    """
    Creates a connection to the SQLite database.

    Args:
        db_file (str): The path to the SQLite database.

    Returns:
        sqlite3.Connection: A connection to the SQLite database.
    """
    logging.debug("Creating connection to SQLite database")
    connection = sqlite3.connect(db_file)
    connection.execute('PRAGMA busy_timeout = 30000')  # 30 seconds
    connection.execute('PRAGMA foreign_keys = ON')
    connection.execute('PRAGMA journal_mode = WAL')  # Use Write-Ahead Logging mode
    return connection

def check_table(conn: sqlite3.Connection, table_name: str) -> bool:
    """
    Checks if the table exists in the SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        table_name (str): The name of the table to check for.

    Returns:
        bool: True if the table exists, False otherwise.
    """
    c = conn.cursor()

    c.execute(f'''
        SELECT count(name) FROM sqlite_master WHERE type='table' AND name='{table_name}'
    ''')
    table_exists = c.fetchone()[0] == 1

    c.close()

    logging.debug(f"Table {table_name} exists: {table_exists}")

    return table_exists

def check_input_db_tables(conn: sqlite3.Connection) -> bool:
    """
    Checks if the required tables exist in the input SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        bool: True if the tables exist, False otherwise.
    """
    logging.debug(f"Checking if required tables exist in input SQLite database.")
    required_tables = ["appdetails", "appreviews", "gamelist"]
    
    tables_exist = [check_table(conn, table_name) for table_name in required_tables]
    
    return all(tables_exist)

def check_output_db_tables(conn: sqlite3.Connection) -> bool:
    """
    Checks if the required tables exist in the output SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        bool: True if the tables exist, False otherwise.
    """
    logging.debug(f"Checking if required tables exist in output SQLite database.")
    required_tables = ["description_embeddings", "review_embeddings", "review_singledocument_embeddings"]
    
    tables_exist = [check_table(conn, table_name) for table_name in required_tables]
    
    return all(tables_exist)

def create_output_db_tables(conn: sqlite3.Connection):
    """
    Creates the tables in the output SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
    """
    logging.debug("Creating tables in output SQLite database")

    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS description_embeddings (
            appid INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS review_embeddings (
            recommendationid INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL,
            appid INTEGER NOT NULL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS review_singledocument_embeddings (
            appid INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL,
            review_count INTEGER NOT NULL
        )
    ''')

    # Add index to appid column in review_embeddings table
    c.execute('''
        CREATE INDEX IF NOT EXISTS review_embeddings_appid_index ON review_embeddings (appid)
    ''')

    # Handy for joins by appid (mirrors review_embeddings)
    c.execute('''
        CREATE INDEX IF NOT EXISTS review_singledocument_embeddings_appid_index ON review_singledocument_embeddings (appid)
    ''')

    c.close()

    # Only additive tables. Existing embedding rows are deliberately not linked
    # to a template, since their historical input recipe is unknown.
    embedding_provenance.create_schema(conn)

def get_input_appids_with_description(conn: sqlite3.Connection, only_games:bool) -> Set[int]:
    """
    Gets all appids from the input SQLite database that have a description.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        only_games (bool): If True, only return appids for games. If False, return appids for all apps.

    Returns:
        Set[int]: A set of all appids in the input SQLite database that have a description.
    """
    logging.debug("Getting all appids from input SQLite database that have a description")

    c = conn.cursor()

    if only_games:
        c.execute('''
            SELECT appid FROM appdetails WHERE type = 'game'
        ''')
    else:
        c.execute('''
            SELECT appid FROM appdetails
        ''')

    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return set(appids)

def get_output_description_appids(conn: sqlite3.Connection) -> Set[int]:
    """
    Gets all appids from the output SQLite description embedding table.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        Set[int]: A set of all appids from the output SQLite description embedding table.
    """
    logging.debug("Getting all appids from output SQLite description embedding table")

    c = conn.cursor()

    c.execute('''
        SELECT appid FROM description_embeddings
    ''')

    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return set(appids)

def get_input_description_for_appid(conn: sqlite3.Connection, appid: int) -> str:
    """
    Gets the description for the given appid from the input SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid to get the description for.

    Returns:
        str: The description for the given appid from the input SQLite database.
    """
    logging.debug(f"Getting description for appid {appid} from input SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT storedescription FROM appdetails WHERE appid = ?
    ''', (appid,))
    description = c.fetchone()[0]

    c.close()

    return description

def get_json_for_appid(conn: sqlite3.Connection, appid: int) -> Dict[str, Any]:
    """
    Gets the json data for a specific app id.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid to retrieve json data for
    
    Returns:
        Dict[str, Any]: The json dict for the given app id. Empty if appid doesn't exist in the db.
    """
    logging.debug("Getting input josn from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT datajson FROM appdetails WHERE appid = ?
    ''', (appid,))

    result = c.fetchone()

    if result is None:
        return {}
    
    datajson = result[0]

    c.close()

    return json.loads(datajson)

def get_tags_for_appid(conn: sqlite3.Connection, appid: int) -> List[str]:
    """
    Gets the tags for an app id.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid to retrieve tag data for
    
    Returns:
        List[str]: The list of tags for the game. Empty if none exist in the db.
    """
    logging.debug("Getting tags from SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT tags.name
        FROM app_tags
        JOIN tags USING (tagid)
        WHERE appid = ?
    ''', (appid,))

    result = c.fetchall()

    if result is None:
        return []

    tags = [row[0] for row in result]
    c.close()

    return tags

def get_input_appids_for_reviews(conn: sqlite3.Connection) -> Set[int]:
    """
    Gets all appids from the input SQLite database that have reviews.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        Set[int]: A set of all appids in the input SQLite database that have reviews.
    """
    logging.debug("Getting all appids from input SQLite database that have reviews")

    c = conn.cursor()

    c.execute('''
        SELECT DISTINCT appid FROM appreviews
    ''')

    appids = [appid[0] for appid in c.fetchall()]

    c.close()

    return set(appids)

def get_input_reviews_for_appid(conn: sqlite3.Connection, appid: int) -> Dict[int,str]:
    """
    Gets all reviews for the given appid from the input SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid to get reviews for.

    Returns:
        Dict[int,str]: A dictionary of all reviews for the given appid from the input SQLite database.
    """
    logging.debug(f"Getting all reviews for appid {appid} from input SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT recommendationid, review FROM appreviews WHERE appid = ? ORDER BY recommendationid ASC
    ''', (appid,))
    reviews = {recommendationid: review for recommendationid, review in c.fetchall()}

    c.close()

    return reviews

def get_output_review_recommendationids(conn: sqlite3.Connection) -> Set[int]:
    """
    Gets all recommendationids from the output SQLite review embedding table.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        List[int]: A list of all recommendationids from the output SQLite review embedding table.
    """
    logging.debug("Getting all recommendationids from output SQLite review embedding table")

    c = conn.cursor()

    c.execute('''
        SELECT recommendationid FROM review_embeddings
    ''')

    recommendationids = [recommendationid[0] for recommendationid in c.fetchall()]

    c.close()

    return set(recommendationids)

def insert_description_embeddings(conn: sqlite3.Connection, appid: int, embeddings: List[List[float]], provenance=None):
    """
    Inserts the description embeddings for the given appid into the output SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid to insert the description embeddings for.
        embeddings (List[List[float]]): A list of description embeddings for the given appid.
    """
    logging.debug(f"Inserting description embeddings for appid {appid} into output SQLite database")

    with conn:
        conn.execute('INSERT INTO description_embeddings (appid, embedding) VALUES (?, ?)', (appid, pickle.dumps(embeddings)))
        if provenance is not None:
            embedding_provenance.record_legacy(conn, 'description_embeddings', appid, embeddings, provenance)

def insert_review_embeddings(conn: sqlite3.Connection, recommendationid: int, embeddings: List[List[float]], appid: int, provenance=None):
    """
    Inserts the review embeddings for the given recommendationid into the output SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        recommendationid (int): The recommendationid to insert the review embeddings for.
        embeddings (List[List[float]]): A list of review embeddings for the given recommendationid.
    """
    logging.debug(f"Inserting review embeddings for recommendationid {recommendationid} into output SQLite database")

    with conn:
        conn.execute('INSERT INTO review_embeddings (recommendationid, embedding, appid) VALUES (?, ?, ?)',
                     (recommendationid, pickle.dumps(embeddings), appid))
        if provenance is not None:
            embedding_provenance.record_legacy(conn, 'review_embeddings', recommendationid, embeddings, provenance)

def insert_review_singledocument_embeddings(conn: sqlite3.Connection, appid: int, embeddings: List[List[float]], review_count: int, provenance=None):
    """
    Inserts the review-document embeddings for the given appid into the output SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        appid (int): The appid to insert the review-document embeddings for.
        embeddings (List[List[float]]): A list of embeddings for the full review document.
        review_count (int): How many reviews were included in the document.
    """
    logging.debug(f"Inserting review-document embeddings for appid {appid} into output SQLite database")

    with conn:
        conn.execute('INSERT INTO review_singledocument_embeddings (appid, embedding, review_count) VALUES (?, ?, ?)',
                     (appid, pickle.dumps(embeddings), review_count))
        if provenance is not None:
            embedding_provenance.record_legacy(conn, 'review_singledocument_embeddings', appid, embeddings, provenance)

def get_game_appids_without_description_embeddings(conn: sqlite3.Connection, require_tags: bool = False) -> Set[int]:
    """
    Gets all appids from the input SQLite database that do not have description embeddings.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        Set[int]: A set of all appids in the input SQLite database that do not have description embeddings.
    """
    logging.debug("Getting all appids from input SQLite database that do not have description embeddings")

    c = conn.cursor()

    if require_tags:        
        c.execute('''
            SELECT appid, content_descriptors FROM appdetails 
            WHERE appid NOT IN (SELECT appid FROM description_embeddings)
                AND type = 'game'
                AND EXISTS (SELECT 1 FROM app_tags WHERE app_tags.appid = appdetails.appid) 
        ''')
    else:
        c.execute('''
            SELECT appid, content_descriptors FROM appdetails 
            WHERE appid NOT IN (
                SELECT appid FROM description_embeddings
            )
            AND type = 'game'
        ''')

    # Only return appids for games whose content descriptors does not contain any banned descriptors
    appids = [appid[0] for appid in c.fetchall() if not any(descriptor in banned_descriptors for descriptor in json.loads(appid[1]))]

    c.close()

    return set(appids)

def get_recommendationids_without_embeddings(conn, require_tags: bool = False):
    """
    Gets all recommendationids from the input SQLite database that do not have embeddings.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.

    Returns:
        List[int]: A list of all recommendationids in the input SQLite database that do not have embeddings.
    """
    logging.debug("Getting all recommendationids from input SQLite database that do not have embeddings")

    c = conn.cursor()

    if require_tags:
        c.execute('''
            SELECT recommendationid, content_descriptors FROM appreviews
            JOIN appdetails USING (appid)
            WHERE recommendationid NOT IN (SELECT recommendationid FROM review_embeddings) 
                AND type = 'game'
                AND EXISTS (SELECT 1 FROM app_tags WHERE app_tags.appid = appreviews.appid)
            ORDER BY random() ASC 
        ''')
    else:
        c.execute('''
            SELECT recommendationid, content_descriptors FROM appreviews
            JOIN appdetails USING (appid)
            WHERE recommendationid NOT IN (
                SELECT recommendationid FROM review_embeddings
            ) AND type = 'game'
            ORDER BY random() ASC 
        ''')

    ## Only return recommendationids for games whose content descriptors does not contain any banned descriptors
    recommendationids = [recommendationid[0] for recommendationid in c.fetchall() if not any(descriptor in banned_descriptors for descriptor in json.loads(recommendationid[1]))]

    c.close()

    return recommendationids

def get_appids_without_review_singledocument_embeddings(conn: sqlite3.Connection, require_tags: bool = False) -> List[int]:
    """
    Gets all appids from the input SQLite database that do not have review-document embeddings.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        require_tags (bool): If True, only include apps that have tags.

    Returns:
        List[int]: A list of appids that have reviews but no aggregated review-document embeddings.
    """
    logging.debug("Getting all appids from input SQLite database that do not have review-document embeddings")

    c = conn.cursor()

    if require_tags:
        c.execute('''
            SELECT DISTINCT appreviews.appid, content_descriptors
            FROM appreviews
            JOIN appdetails USING (appid)
            WHERE appreviews.appid NOT IN (SELECT appid FROM review_singledocument_embeddings)
                AND type = 'game'
                AND EXISTS (SELECT 1 FROM app_tags WHERE app_tags.appid = appreviews.appid)
            ORDER BY random() ASC
        ''')
    else:
        c.execute('''
            SELECT DISTINCT appreviews.appid, content_descriptors
            FROM appreviews
            JOIN appdetails USING (appid)
            WHERE appreviews.appid NOT IN (SELECT appid FROM review_singledocument_embeddings)
                AND type = 'game'
            ORDER BY random() ASC
        ''')

    appids = [
        row[0]
        for row in c.fetchall()
        if not any(descriptor in banned_descriptors for descriptor in json.loads(row[1]))
    ]

    c.close()
    return appids

def get_review_for_recommendationid(conn: sqlite3.Connection, recommendationid: int, include_appid: bool = False) -> str:
    """
    Gets the review for the given recommendationid from the input SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        recommendationid (int): The recommendationid to get the review for.

    Returns:
        str: The review for the given recommendationid from the input SQLite database.
    """
    logging.debug(f"Getting review for recommendationid {recommendationid} from input SQLite database")

    c = conn.cursor()

    c.execute('''
        SELECT review, appid FROM appreviews WHERE recommendationid = ?
    ''', (recommendationid,))
    (review, appid) = c.fetchone()

    c.close()

    if include_appid:
        return review, appid
    else:
        return review

def get_appid_for_recommendationid(conn: sqlite3.Connection, recommendationid: int) -> int:
    """
    Gets the appid for the given recommendationid from the input SQLite database.

    Args:
        conn (sqlite3.Connection): A connection to the SQLite database.
        recommendationid (int): The recommendationid to get the appid for.

    Returns:
        int: The appid for the given recommendationid.
    """
    logging.debug(f"Getting appid for recommendationid {recommendationid} from input SQLite database.")

    c = conn.cursor()

    c.execute(f'''
        SELECT appid FROM appreviews WHERE recommendationid = ?
    ''', (recommendationid,))
    results = c.fetchone()[0]

    c.close()

    return results
