#!/usr/bin/env python3
"""
Generate shared.json mapping appid -> {label, total_reviews, review_score}
for use by the Plotly front-end.
Requirements:
- appdetails populated with json
"""
import argparse
import json
import sqlite3
from typing import Dict, Tuple
from pathlib import Path

DEFAULT_DB_PATH = "../steam_qwen3.db"
DEFAULT_OUTPUT = "data/shared.json"


def load_review_summary_map(conn: sqlite3.Connection) -> Dict[int, Tuple[int, int]]:
    cur = conn.cursor()
    cur.execute("""
        SELECT appid, review_score, total_reviews
        FROM appdetails_reviewsummary
    """)
    results = cur.fetchall()
    cur.close()
    return {appid: (review_score, total_reviews) for appid, review_score, total_reviews in results}


def build_shared(conn: sqlite3.Connection) -> Dict[str, dict]:
    review_map = load_review_summary_map(conn)
    cur = conn.cursor()
    cur.execute("SELECT appid, datajson FROM appdetails")
    results = cur.fetchall()
    cur.close()

    shared = {}
    for appid, datajson in results:
        try:
            data = json.loads(datajson)
        except json.JSONDecodeError:
            data = {}
        label = data.get("name") or data.get("title") or f"App {appid}"
        review_score, total_reviews = review_map.get(appid, (-1, -1))
        shared[str(appid)] = {
            "label": label,
            "total_reviews": total_reviews if total_reviews is not None else -1,
            "review_score": review_score if review_score is not None else -1
        }
    return shared


def main():
    parser = argparse.ArgumentParser(description="Generate shared.json for Plotly graph")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to SQLite database")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    shared = build_shared(conn)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(shared, f)
    print(f"Wrote shared data for {len(shared)} apps to {args.output}")


if __name__ == "__main__":
    main()
