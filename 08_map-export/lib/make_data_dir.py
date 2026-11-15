
"""
Generates a sharded data directory containing steam store information about each app.
Requires:
- appdetails table populated
- appdetails_reviewsummary populated (technically optional, but basically required)
- app_tags table populated (technically optional, but basically required)
"""

import json
import logging
import os
import sqlite3
import sys
from typing import Dict, Any, Iterable, List
from pathlib import Path

_here=Path(__file__).resolve()
sys.path.insert(0,str(_here.parents[2] if _here.parent.name=='lib' else _here.parents[1]))
from shared.storage.paths import validate_destination

import click
import tqdm

# Keep logging style consistent with other scripts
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


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA query_only = ON")
    return conn


def _load_review_descriptions(conn: sqlite3.Connection) -> Dict[int, str]:
    """Returns a mapping of appid -> review description-ish string."""
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT appid, review_score_desc
            FROM appdetails_reviewsummary
            """
        )
        rows = cur.fetchall()
    except sqlite3.Error:
        # Table may not exist; fall back to empty mapping
        return {}
    finally:
        cur.close()

    review_map: Dict[int, str] = {}
    for appid, review_desc in rows:
        review_map[appid] = review_desc if review_desc else "unknown"
    return review_map


def _safe_load_json(raw_json: str) -> Dict[str, Any]:
    try:
        return json.loads(raw_json)
    except Exception:
        return {}


def _sharded_relpath(appid: int) -> str:
    """
    Build a sharded relative path like "4/46/463150.json" to avoid huge single directories.
    """
    s = str(appid)
    first = s[0] if s else "0"
    first_two = s[:2] if len(s) >= 2 else s or "0"
    return os.path.join(first, first_two, f"{appid}.json")


def _extract_fields(app_data: Dict[str, Any], appid: int) -> Dict[str, Any]:
    price = (
        app_data.get("price_overview", {}) or {}
    ).get("final_formatted", "unknown")

    platforms = [
        key for key, value in (app_data.get("platforms") or {}).items() if value
    ] or ["unknown"]

    header_image_raw = app_data.get("header_image")
    header_image = (
        header_image_raw.strip()
        if isinstance(header_image_raw, str)
        else ""
    )
    if not header_image:
        header_image = (
            "https://shared.akamai.steamstatic.com/store_item_assets/"
            f"steam/apps/{appid}/header.jpg"
        )

    screenshots = [header_image]
    screenshots.extend(
        [
            shot.get("path_thumbnail")
            for shot in app_data.get("screenshots", [])
            if isinstance(shot, dict) and shot.get("path_thumbnail")
        ]
    )

    categories_source: Iterable[Dict[str, Any]] = (
        (app_data.get("genres") or [])
        + (app_data.get("categories") or [])
    )
    categories = [
        c.get("description")
        for c in categories_source
        if isinstance(c, dict) and c.get("description")
    ] or ["unknown"]

    release_date = (
        (app_data.get("release_date") or {}).get("date") or "-"
    )

    return {
        "price": price,
        "platforms": platforms,
        "screenshots": screenshots,
        "categories": categories,
        "release_date": release_date,
        "coming_soon": (app_data.get("release_date") or {}).get("coming_soon"),
    }


def _load_app_tags(conn: sqlite3.Connection) -> Dict[int, List[str]]:
    """Returns mapping of appid -> list of tag names."""
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT at.appid, t.name
            FROM app_tags AS at
            JOIN tags AS t ON t.tagid = at.tagid
            """
        )
        rows = cur.fetchall()
    except sqlite3.Error:
        # Tables may not exist; fall back to empty mapping
        return {}
    finally:
        cur.close()

    tag_map: Dict[int, List[str]] = {}
    for appid, tag_name in rows:
        if not tag_name:
            continue
        tag_map.setdefault(appid, []).append(tag_name)
    return tag_map


@click.command()
@click.option("--db", "db_path", required=True, help="Path to SQLite database file")
@click.option(
    "--out-dir",
    default="./data",
    show_default=True,
    help="Directory to write per-app JSON files",
)
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def main(db_path: str, out_dir: str, verbose: bool):
    out_dir=str(validate_destination(out_dir,upstream=db_path))
    logging.basicConfig(
        format=LOGGING_FORMAT,
        level=logging.INFO if not verbose else logging.DEBUG,
    )

    if not os.path.exists(db_path):
        logging.error("Database file does not exist: %s", db_path)
        raise SystemExit(1)

    os.makedirs(out_dir, exist_ok=True)

    with _connect(db_path) as conn:
        review_map = _load_review_descriptions(conn)
        logging.info("Loaded %d review summaries", len(review_map))
        tags_map = _load_app_tags(conn)
        logging.info("Loaded tags for %d apps", len(tags_map))

        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM appdetails")
        total_rows = cur.fetchone()[0]
        cur.close()

        cur = conn.cursor()
        cur.execute(
            """
            SELECT appid, datajson
            FROM appdetails
            """
        )

        bar = tqdm.tqdm(desc="Writing JSON files", total=total_rows, smoothing=0.1)
        while True:
            rows = cur.fetchmany(500)
            if not rows:
                break
            bar.update(len(rows))
            for appid, raw_json in rows:
                app_data = _safe_load_json(raw_json)
                extracted = _extract_fields(app_data, appid)

                review_description = review_map.get(appid, "unknown")
                if not review_description:
                    review_description = "unknown"

                output_payload = {
                    "appid": appid,
                    **extracted,
                    "review_description": review_description,
                    "tags": tags_map.get(appid, []),
                }

                out_path = str(validate_destination(Path(out_dir)/_sharded_relpath(appid),upstream=db_path))
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(output_payload, f, ensure_ascii=True, indent=2)

        bar.close()
        cur.close()


if __name__ == "__main__":
    main()
