import logging
import os
import time
from typing import List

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


def fetch_tag_ids_for_app(client: SteamClient, appid: int) -> List[int]:
    """Get tag ids for a single appid using the Steam client API."""
    time.sleep(1.5)  # Avoid hammering CM servers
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
@click.option("--db", required=True, help="Path to an existing SQLite database created by 01_gamedataset/run.py")
@click.option("--limit", default=5000, help="Limit the number of appids to update")
@click.option("--update-all", is_flag=True, help="Update tags for all appids rather than only missing")
@click.option("--language", default="english", show_default=True, help="Language to use for tag names")
@click.option("--verbose", is_flag=True, help="Print verbose output")
def main(db, limit, update_all, language, verbose):
    logging.basicConfig(format=LOGGING_FORMAT, level=logging.INFO if not verbose else logging.DEBUG)

    if not os.path.exists(db):
        logging.error(f"SQLite database {db} does not exist. Run 01_gamedataset/run.py first.")
        exit(1)

    conn = sqlite_helpers.create_connection(db)
    if not sqlite_helpers.check_tables(conn):
        sqlite_helpers.create_tables(conn)

    if not sqlite_helpers.gamelist_exists(conn):
        logging.error("gamelist table missing. Run 01_gamedataset/run.py first to populate game metadata.")
        conn.close()
        exit(1)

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
        conn.close()
        return

    client = SteamClient()
    login_result = client.anonymous_login()
    if login_result != EResult.OK:
        logging.error("Failed to login anonymously to Steam: %s", login_result)
        conn.close()
        exit(1)

    bar = tqdm.tqdm(appids_to_update, desc="Updating app tags", smoothing=0.0)
    last_appid = None
    last_tagcount = None
    retries_needed = 0 # Successive failed attempt count

    for appid in bar:
        if last_appid is not None and last_tagcount is not None:
            bar.set_postfix(prev_appid=str(last_appid), prev_tagcount=str(last_tagcount))
        else:
            bar.set_postfix(curr_appid=str(appid))

        should_mark_as_updated = True
        retry_count = 3
        
        while retry_count > 0:
            try:
                tag_ids = fetch_tag_ids_for_app(client, appid)
                logging.debug("appid %s has %d tags", appid, len(tag_ids))
                sqlite_helpers.replace_app_tags(conn, appid, tag_ids)
                last_appid = appid
                last_tagcount = len(tag_ids)
                retry_count = 0
                retries_needed = 0
            except KeyboardInterrupt:
                should_mark_as_updated = False
                raise
            except gevent.timeout.Timeout:
                logging.warning("Timed out while fetching tags for appid %s, retrying in 10 seconds...", appid)
                time.sleep(10)
                retry_count -= 1
                should_mark_as_updated = False

                if retry_count <= 0:
                    # We're giving up on this app, increase the successive failed counter
                    retries_needed += 1

                    if retries_needed > 3:
                        logging.error("Failed to fetch 3 apps in a row. Backing off for an additional 5 minutes...")
                        time.sleep(5 * 60)
                    elif retries_needed > 4:
                        logging.error("Failed to fetch 4 apps in a row. Backing off for an additional 30 minutes...")
                        time.sleep(30 * 60)
                    elif retries_needed > 5:
                        logging.error("Failed to fetch 5 apps in a row. Stopping.")
                        return

            except Exception as e:
                logging.warning("Failed to get tags for appid %s. Skipping...", appid)
                last_tagcount = None
                logging.debug(e)
                retry_count = 0
            finally:
                if should_mark_as_updated:
                    sqlite_helpers.mark_apptags_updated(conn, appid)

    client.logout()
    conn.close()


if __name__ == "__main__":
    main()
