import json
import logging
from typing import Set, Tuple

import click

import sqlite_helpers

LOGGING_FORMAT = "[%(asctime)s] %(levelname)s: %(message)s"


def parse_content_descriptors(raw_descriptors: str) -> Set[int]:
    """
    Parse the JSON-encoded content descriptor list for an app.
    Falls back to an empty set if the value cannot be decoded.
    """
    try:
        parsed = json.loads(raw_descriptors) if raw_descriptors else []
    except (TypeError, json.JSONDecodeError) as exc:
        logging.debug("Could not parse content descriptors %r: %s", raw_descriptors, exc)
        return set()

    try:
        return {int(descriptor) for descriptor in parsed}
    except Exception as exc:  # noqa: BLE001
        logging.debug("Unexpected descriptor format %r: %s", parsed, exc)
        return set()


def get_allowed_game_appids(conn) -> Set[int]:
    """
    Return appids for games that are eligible for embeddings
    (type=game and not in the banned descriptor list).
    """
    allowed_appids: Set[int] = set()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT appid, content_descriptors
        FROM appdetails
        WHERE type = 'game'
        """
    )

    for appid, content_descriptors in cursor.fetchall():
        descriptor_set = parse_content_descriptors(content_descriptors)
        if descriptor_set & sqlite_helpers.banned_descriptors:
            continue
        allowed_appids.add(appid)

    cursor.close()
    return allowed_appids


def description_progress(conn, allowed_appids: Set[int]) -> Tuple[int, int]:
    cursor = conn.cursor()
    embedded_descriptions = 0
    for (appid,) in cursor.execute("SELECT appid FROM description_embeddings"):
        if appid in allowed_appids:
            embedded_descriptions += 1

    cursor.close()
    total_descriptions = len(allowed_appids)
    return embedded_descriptions, total_descriptions


def review_progress(conn, allowed_appids: Set[int]) -> Tuple[int, int]:
    """
    Compute review embedding progress for the allowed game set.
    """
    cursor = conn.cursor()
    embedded_review_ids: Set[int] = set()
    for recommendationid, appid in cursor.execute(
        "SELECT recommendationid, appid FROM review_embeddings"
    ):
        if appid in allowed_appids:
            embedded_review_ids.add(recommendationid)
    cursor.close()

    total_reviews = 0
    embedded_reviews = 0
    cursor = conn.cursor()
    for recommendationid, appid in cursor.execute(
        """
        SELECT appreviews.recommendationid, appreviews.appid
        FROM appreviews
        JOIN appdetails USING(appid)
        WHERE appdetails.type = 'game'
        """
    ):
        if appid not in allowed_appids:
            continue
        total_reviews += 1
        if recommendationid in embedded_review_ids:
            embedded_reviews += 1

    cursor.close()
    return embedded_reviews, total_reviews


def review_singledocument_progress(conn, allowed_appids: Set[int]) -> Tuple[int, int]:
    """
    Compute single-document review embedding progress.

    In this mode, each eligible app with reviews contributes a single embedding row.
    """
    cursor = conn.cursor()
    embedded_appids: Set[int] = set()
    for (appid,) in cursor.execute("SELECT appid FROM review_singledocument_embeddings"):
        if appid in allowed_appids:
            embedded_appids.add(appid)
    cursor.close()

    cursor = conn.cursor()
    total_appids: Set[int] = set()
    for (appid,) in cursor.execute(
        """
        SELECT DISTINCT appreviews.appid
        FROM appreviews
        JOIN appdetails USING(appid)
        WHERE appdetails.type = 'game'
        """
    ):
        if appid in allowed_appids:
            total_appids.add(appid)
    cursor.close()

    return len(embedded_appids), len(total_appids)


def pct(part: int, whole: int) -> float:
    if whole == 0:
        return 0.0
    return (part / whole) * 100


@click.command()
@click.option("--db", required=True, help="Path to SQLite database")
@click.option("--verbose", is_flag=True, help="Enable debug logging")
def main(db: str, verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=LOGGING_FORMAT,
    )

    with sqlite_helpers.create_connection(db) as conn:
        if not sqlite_helpers.check_input_db_tables(conn):
            raise SystemExit("Input database is missing required tables.")
        if not sqlite_helpers.check_output_db_tables(conn):
            logging.info("Output embedding tables are missing. Creating them now.")
            sqlite_helpers.create_output_db_tables(conn)

        allowed_appids = get_allowed_game_appids(conn)
        desc_done, desc_total = description_progress(conn, allowed_appids)
        review_done, review_total = review_progress(conn, allowed_appids)
        singledoc_done, singledoc_total = review_singledocument_progress(conn, allowed_appids)

        overall_done = desc_done + review_done
        overall_total = desc_total + review_total

        click.echo(f"Description embeddings: {desc_done}/{desc_total} ({pct(desc_done, desc_total):.2f}%)")
        click.echo(f"Review embeddings:      {review_done}/{review_total} ({pct(review_done, review_total):.2f}%)")
        click.echo(f"Review singledoc:       {singledoc_done}/{singledoc_total} ({pct(singledoc_done, singledoc_total):.2f}%)")
        click.echo(f"Overall (per-review):   {overall_done}/{overall_total} ({pct(overall_done, overall_total):.2f}%)")

        overall_singledoc_done = desc_done + singledoc_done
        overall_singledoc_total = desc_total + singledoc_total
        click.echo(
            f"Overall (singledoc):    {overall_singledoc_done}/{overall_singledoc_total} "
            f"({pct(overall_singledoc_done, overall_singledoc_total):.2f}%)"
        )


if __name__ == "__main__":
    main()
