"""Collect Steam app metadata and reviews into an explicitly selected database."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import steamapi
import sqlite_helpers
import tqdm
import logging
import click
import os

COLOR_DARK_GREY = "\x1b[38;5;240m"
COLOR_BOLD = "\x1b[1m"
COLOR_RESET = "\x1b[0m"
LOGGING_FORMAT = COLOR_DARK_GREY + '[%(asctime)s - %(name)s]' + COLOR_RESET + COLOR_BOLD + ' %(levelname)s:' + COLOR_RESET + ' %(message)s'


def compare_app_list(conn, api_key):
    known = set(sqlite_helpers.get_known_appids(conn))
    logging.info('Fetching the full Steam Store app list...')
    try:
        listed = {app['appid']: app for app in steamapi.get_game_list(api_key)}
    except steamapi.AppListError as error:
        raise click.ClickException(str(error)) from None
    missing = [listed[appid] for appid in sorted(listed.keys() - known)]
    archive_only = sorted(known - listed.keys())
    logging.info('Steam lists %s apps: %s missing locally, %s stored but absent from this list.',
                 f'{len(listed):,}', f'{len(missing):,}', f'{len(archive_only):,}')
    return missing, archive_only, len(known), len(listed)


@click.command()
@click.option('--db', required=True, help='Path to SQLite database to open (or create with --new)')
@click.option('--new', is_flag=True, help='Create a new database instead of updating an existing one')
@click.option('--limit', default=5000, help='Limit the number of appids to update')
@click.option('--update-all', is_flag=True, help='Ignore limit, update all appids')
@click.option('--update-all-start-at', default=0, help='Resume updating all from a specific appid')
@click.option('--update-type', default='all', type=click.Choice(['all', 'app_list', 'details', 'reviews', 'review_summaries']),
              help='Use app_list to backfill AppIDs without fetching details or reviews')
@click.option('--audit-app-list', is_flag=True, help='Compare with Steam and print missing AppIDs as JSON without changing the DB')
@click.option('--api-key', envvar='STEAM_API_KEY', required=True, help='Steam API key (or set STEAM_API_KEY)')
@click.option('--fast-skip', is_flag=True, help='Don\'t retry failed requests')
@click.option('--review-count', default=500, type=click.IntRange(min=1), help='Target reviews per appid: Helpful first, then Recent')
@click.option('--verbose', is_flag=True, help='Print verbose output')
def main(db, new, limit, update_all, update_all_start_at, update_type, audit_app_list, api_key, fast_skip, review_count, verbose):
    logging.basicConfig(format = LOGGING_FORMAT, level = logging.INFO if not verbose else logging.DEBUG)
    logging.getLogger('urllib3.connectionpool').setLevel(logging.WARNING)

    if audit_app_list:
        if new:
            raise click.UsageError('--audit-app-list requires an existing database; omit --new')
        try:
            with closing(sqlite3.connect(Path(db).expanduser().resolve().as_uri()+'?mode=ro', uri=True)) as conn:
                missing, archive_only, known_count, listed_count = compare_app_list(conn, api_key)
        except sqlite3.Error as error:
            raise click.ClickException(f'Cannot read app list from {db}: {error}') from None
        click.echo(json.dumps({'known_apps': known_count, 'steam_listed_apps': listed_count,
            'missing_count': len(missing), 'missing_apps': missing,
            'not_in_steam_list_count': len(archive_only), 'not_in_steam_list_appids': archive_only}, indent=2))
        return

    # Create SQLite database
    if new:
        if os.path.exists(db):
            logging.error(f"Output SQLite database {db} already exists")
            exit(1)
        conn = sqlite_helpers.create_connection(db)
        sqlite_helpers.create_tables(conn)
    else:
        if not os.path.exists(db):
            logging.error(f"Input SQLite database {db} does not exist")
            exit(1)

        conn = sqlite_helpers.create_connection(db)
        if not sqlite_helpers.check_tables(conn):
            sqlite_helpers.create_tables(conn)

    get_app_details = steamapi.get_app_details_with_retries
    get_n_reviews = steamapi.get_n_reviews

    if fast_skip:
        get_app_details = steamapi.get_app_details

    # Update game list
    try:
        new_gamelist, _, known_count, _ = compare_app_list(conn, api_key)
        sqlite_helpers.insert_gamelist(conn, new_gamelist)
    except BaseException:
        conn.close()
        raise
    if update_type == 'app_list':
        conn.close()
        return

    logging.info("Missing app details for " + str(sqlite_helpers.get_count_appids_without_details(conn)) + " games.")
    logging.info("Missing app reviews for " + str(sqlite_helpers.get_count_appids_without_reviews(conn)) + " games.")
    logging.info("Apps with not enough (< " + str(review_count) + ") reviews: " + str(sqlite_helpers.get_count_appids_with_less_than_n_reviews(conn, n=review_count)))
    logging.info("Missing review summaries for " + str(sqlite_helpers.get_count_appids_missing_review_summaries(conn)) + " games.")
    logging.info("Game list contains %s games total.", f'{known_count + len(new_gamelist):,}')

    if update_all:
        appids_to_update_details = sqlite_helpers.get_known_appids(conn)
        # Filter for update_all_start_at
        appids_to_update_details = [appid for appid in appids_to_update_details if appid >= update_all_start_at]
    else:
        appids_to_update_details = sqlite_helpers.get_appdetails_to_update(conn, count = limit)

    # Update app details
    if update_type == "all" or update_type == "details":
        bar = tqdm.tqdm(appids_to_update_details, desc = "Updating app details", smoothing = 0.0)
        for appid in bar:
            bar.set_postfix(appid=str(appid))
            try:
                appdetails = get_app_details(appid)
                sqlite_helpers.insert_appdetails(conn, appid, appdetails)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logging.warning("Failed to get app details for appid " + str(appid) + ". Skipping...")
                logging.debug(e)
                continue
            finally:
                sqlite_helpers.mark_appdetails_updated(conn, appid)


    # Update app reviews
    if update_type == "all" or update_type == "reviews":
        if update_all:
            appids_to_update_reviews = sqlite_helpers.get_known_appids(conn)
        else:
            appids_to_update_reviews = sqlite_helpers.get_appreviews_to_update(conn, minimum_review_count=review_count, output_count=limit)

        bar = tqdm.tqdm(appids_to_update_reviews, desc = "Getting app reviews", smoothing = 0.0)
        last_appid = None
        last_appreviews_count = None

        for appid in bar:
            if last_appid is not None and last_appreviews_count is not None:
                bar.set_postfix(prev_appid=str(last_appid), prev_reviews=str(last_appreviews_count))
            else:
                bar.set_postfix(curr_appid=str(appid))

            last_appid = appid
            last_appreviews_count = None

            try:
                appreviews, review_summary = get_n_reviews(appid, n = review_count, retries = not fast_skip, include_summary=True)

                sqlite_helpers.insert_appdetails_reviewsummary(conn, appid, review_summary)

                logging.debug("Found " + str(len(appreviews)) + " reviews for appid " + str(appid) + ".")
                sqlite_helpers.insert_appreviews(conn, appid, appreviews)
                last_appreviews_count = len(appreviews)
            except KeyboardInterrupt:
                raise
            except Exception:
                logging.warning("Failed to update reviews for appid %s. Skipping...", appid, exc_info=verbose)
                last_appreviews_count = 'Failed'
            else:
                sqlite_helpers.mark_appreviews_updated(conn, appid)


    # Update app review summaries
    if update_type == "all" or update_type == "review_summaries":
        if update_all:
            appids_to_update_reviews = sqlite_helpers.get_known_appids(conn)
        else:
            appids_to_update_reviews = sqlite_helpers.get_appsummaries_to_update(conn, output_count = limit)

        bar = tqdm.tqdm(appids_to_update_reviews, desc = "Getting app reviews", smoothing = 0.0)

        for appid in bar:
            bar.set_postfix(appid=str(appid))

            try:
                review_summary = steamapi.get_app_review_summary(appid, retries=not fast_skip)
                sqlite_helpers.insert_appdetails_reviewsummary(conn, appid, review_summary)
            except KeyboardInterrupt:
                raise
            except Exception:
                logging.warning("Failed to update review summary for appid %s. Skipping...", appid, exc_info=verbose)
            else:
                sqlite_helpers.mark_appreviews_updated(conn, appid)


    conn.close()

if __name__ == "__main__":
    main()
