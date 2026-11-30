import logging
import sqlite3
import time
from contextlib import closing
from typing import List, Optional

import click
import requests
import tqdm
from steam.client import SteamClient
from steam.enums.common import EResult
import gevent

import sqlite_helpers

COLOR_DARK_GREY = "\x1b[38;5;240m"
COLOR_BOLD = "\x1b[1m"
COLOR_RESET = "\x1b[0m"
LOGGING_FORMAT = (
    COLOR_DARK_GREY
    + "[%(asctime)s - %(name)s]"
    + COLOR_RESET
    + COLOR_BOLD
    + " %(levelname)s:"
    + COLOR_RESET
    + " %(message)s"
)
MAX_APP_ATTEMPTS = 3
STEAM_LOGIN_TIMEOUT = 45


def login_to_steam() -> Optional[SteamClient]:
    client = SteamClient()
    login_result = None
    try:
        with gevent.Timeout(STEAM_LOGIN_TIMEOUT):
            login_result = client.anonymous_login()
        if login_result == EResult.OK:
            return client
        logging.warning("Failed to log in anonymously to Steam: %s", login_result)
    except gevent.Timeout:
        logging.warning("Steam anonymous login timed out after %s seconds", STEAM_LOGIN_TIMEOUT)
    except Exception as error:
        logging.warning("Failed to log in anonymously to Steam: %s", error)
    finally:
        if login_result != EResult.OK:
            client.disconnect()
    return None


def fetch_tag_ids_for_app(client: SteamClient, appid: int) -> List[int]:
    """Get tag ids for a single appid using the Steam client API."""
    time.sleep(2)  # Avoid hammering CM servers
    resp = client.get_product_info(apps=[appid]) # Dumped in get_product_info-response.py
    app_info = resp.get("apps", {}).get(appid)
    if not app_info:
        raise ValueError(f"No app info returned for appid {appid}")

    common = app_info.get("common") or {}

    tag_ids: List[int] = []
    # Primary source: dict of {index: tagid} or {tagid: tagid}
    store_tags = common.get("store_tags") or {}
    for tag_id in store_tags.values():
        try:
            tag_ids.append(int(tag_id))
        except (TypeError, ValueError):
            continue

    # Some apps expose richer objects under store_tags_data
    store_tags_data = common.get("store_tags_data") or []
    for tag in store_tags_data:
        tag_id = tag.get("tagid")
        try:
            tag_ids.append(int(tag_id))
        except (TypeError, ValueError):
            continue

    if not tag_ids:
        logging.debug(
            "No tags found for appid %s. common keys: %s",
            appid,
            list(common.keys()),
        )

    # Deduplicate
    return sorted(set(tag_ids))


def fetch_tag_list(language: str = "english") -> List[dict]:
    """Download the master list of tags with human-readable names."""
    response = requests.get(
        "https://api.steampowered.com/IStoreService/GetTagList/v1",
        params={"language": language},
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    tags = payload.get("response", {}).get("tags", [])
    return tags


@click.command()
@click.option("--db", required=True, help="Explicit existing Steam archive or working dataset")
@click.option("--limit", default=5000, help="Limit the number of appids to update")
@click.option("--update-all", is_flag=True, help="Update tags for all appids rather than only missing")
@click.option("--language", default="english", show_default=True, help="Language to use for tag names")
@click.option("--verbose", is_flag=True, help="Print verbose output")
def main(db, limit, update_all, language, verbose):
    logging.basicConfig(format=LOGGING_FORMAT, level=logging.INFO if not verbose else logging.DEBUG)

    try:
        conn = sqlite_helpers.create_connection(db)
    except (ValueError, sqlite3.Error) as error:
        raise click.ClickException(f'Cannot open {db}: {error}') from None
    with closing(conn):
        refresh_tags(conn, limit, update_all, language)


def refresh_tags(conn, limit, update_all, language):
    if not sqlite_helpers.check_tables(conn):
        sqlite_helpers.create_tables(conn)

    try:
        tag_list = fetch_tag_list(language)
        logging.info("Fetched %d tags from Steam. Updating tag list...", len(tag_list))
        sqlite_helpers.insert_taglist(conn, tag_list)
    except Exception as e:
        logging.warning("Failed to refresh tag list from Steam. Continuing with cached tags if present.")
        logging.debug(e)

    missing_count = sqlite_helpers.get_count_appids_without_tags(conn)
    logging.info("Games missing tags: %s", missing_count)

    if update_all:
        appids_to_update = sqlite_helpers.get_appids_ordered(conn, limit=limit)
    else:
        appids_to_update = sqlite_helpers.get_appids_without_tags(conn, limit=limit)

    logging.info("Updating tags for %d games.", len(appids_to_update))
    if len(appids_to_update) == 0:
        logging.info("No appids to update. Exiting.")
        return

    update_app_tags(conn, appids_to_update)


def update_app_tags(conn, appids):
    client = login_to_steam()
    if client is None:
        raise click.ClickException("Could not log in anonymously to Steam")

    last_appid = None
    last_tagcount = None
    consecutive_connection_failures = 0

    try:
        with tqdm.tqdm(appids, desc="Updating app tags", smoothing=0.0) as bar:
            for appid in bar:
                if last_appid is not None and last_tagcount is not None:
                    bar.set_postfix(prev_appid=str(last_appid), prev_tagcount=str(last_tagcount))
                else:
                    bar.set_postfix(curr_appid=str(appid))

                for attempt in range(1, MAX_APP_ATTEMPTS + 1):
                    if client is None:
                        logging.info("Opening a new Steam session for appid %s (attempt %d/%d)",
                                     appid, attempt, MAX_APP_ATTEMPTS)
                        client = login_to_steam()
                        if client is None:
                            continue

                    try:
                        tag_ids = fetch_tag_ids_for_app(client, appid)
                        logging.debug("appid %s has %d tags", appid, len(tag_ids))
                        sqlite_helpers.replace_app_tags(conn, appid, tag_ids)
                        last_appid = appid
                        last_tagcount = len(tag_ids)
                    except gevent.Timeout:
                        logging.warning("Timed out fetching tags for appid %s (attempt %d/%d). Disconnecting from Steam.",
                                        appid, attempt, MAX_APP_ATTEMPTS)
                        client.disconnect()
                        client = None
                        continue
                    except Exception as error:
                        logging.warning("Failed to get tags for appid %s. Skipping...", appid)
                        last_tagcount = None
                        logging.debug(error)

                    consecutive_connection_failures = 0
                    break
                else:
                    logging.warning("Exhausted Steam connection attempts for appid %s. Skipping...", appid)
                    last_tagcount = None
                    consecutive_connection_failures += 1
                    if consecutive_connection_failures == 3:
                        logging.error("Failed to fetch 3 apps in a row. Backing off for 5 minutes...")
                        time.sleep(5 * 60)
                    elif consecutive_connection_failures == 4:
                        logging.error("Failed to fetch 4 apps in a row. Backing off for 30 minutes...")
                        time.sleep(30 * 60)
                    elif consecutive_connection_failures == 5:
                        logging.error("Failed to fetch 5 apps in a row. Stopping.")
                        return
    finally:
        if client is not None:
            client.disconnect()


if __name__ == "__main__":
    main()
