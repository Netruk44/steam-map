#!/usr/bin/env python3
"""Extract a bounded set of existing embeddings for aggregation experiments."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import sys
import uuid

import numpy as np

import cohort
import sqlite_helpers


ROOT = Path(__file__).resolve().parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Trusted local embeddings SQLite DB")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=positive_int, help="First N app IDs in sorted order (default: 5 without other selection)")
    selection.add_argument("--sample", type=positive_int, help="Sample N distinct games meeting the review-count filters")
    selection.add_argument("--cohort-config", type=Path, help="JSON config containing named sample/explicit groups")
    selection.add_argument("--cohort", type=Path, help="Replay a saved cohort.json, checking exact review IDs and embedding hashes")
    parser.add_argument("--appid", type=positive_int, action="append", help="Explicit app ID; repeat to add anchors to sampled groups")
    parser.add_argument("--appid-file", type=Path, help="Add anchor app IDs from a JSON list or text file")
    parser.add_argument("--min-reviews", type=positive_int, help="Inclusive minimum embedded-review count for --sample")
    parser.add_argument("--max-reviews", type=positive_int, help="Inclusive maximum embedded-review count for --sample")
    parser.add_argument("--seed", type=int, default=42, help="Nonnegative random seed for samples (default: 42)")
    parser.add_argument("--output", type=Path, help="New run directory (default: outputs/<UTC timestamp>-<id>)")
    parser.add_argument("--dimensions", type=positive_int, help="Expected vector width; otherwise inferred across the run")
    parser.add_argument("--include-descriptions", action="store_true", help="Also require and extract each game's description chunks")
    parser.add_argument("--immutable", action="store_true", help="Only for an idle historical DB copy with no WAL/SHM sidecars")
    parser.add_argument("--embedding-model", help="User-supplied model provenance; cannot be verified from the legacy schema")
    parser.add_argument("--embedding-recipe", help="User-supplied input recipe; leave unset if unknown")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if (args.min_reviews is not None or args.max_reviews is not None) and args.sample is None:
        parser.error("--min-reviews/--max-reviews require --sample; configure bounds per group with --cohort-config")
    if args.min_reviews is not None and args.max_reviews is not None and args.max_reviews < args.min_reviews:
        parser.error("--max-reviews must be >= --min-reviews")
    if (args.cohort or args.limit) and (args.appid or args.appid_file):
        parser.error("--cohort/--limit cannot be combined with --appid/--appid-file")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_manifest(output: Path, manifest: dict) -> None:
    write_json(output / "manifest.json", manifest)


def extract(args) -> Path:
    db_path = args.db.expanduser().resolve(strict=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else ROOT / "outputs" / run_id
    conn = sqlite_helpers.create_connection(db_path, args.immutable)
    try:
        sqlite_helpers.validate_schema(conn, args.include_descriptions)
        snapshot = sqlite_helpers.snapshot_metadata(conn, db_path, args.immutable)
        selection, frozen_games = cohort.select(conn, args)
        memberships = cohort.group_memberships(selection)
        appids = sorted(memberships)
        if not appids:
            raise ValueError("No review embeddings found")
        for group in selection["groups"]:
            print(f"Group {group['name']}: {len(group['appids'])} games", flush=True)
        print(f"Extracting {len(appids)} unique games", flush=True)
        # Never overwrite another run or modify a source embedding table.
        output.mkdir(parents=True, exist_ok=False)
        (output / "embeddings").mkdir()
        manifest = {
            "format_version": 1,
            "status": "running",
            "started_at": utc_now(),
            "source": snapshot,
            "configuration": {
                "selection": selection,
                "selected_appids": appids,
                "include_descriptions": args.include_descriptions,
                "expected_dimensions": args.dimensions,
                "dtype": "float32",
                "normalization": "none; preserve stored chunks after dtype conversion",
                "ordering": "appid ascending; recommendationid ascending within each game",
                "seed": selection["seed"],
            },
            "embedding_provenance": {
                "model": args.embedding_model,
                "input_recipe": args.embedding_recipe,
                "source": "User-supplied when set; legacy tables contain no verified provenance",
            },
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sqlite": sqlite3.sqlite_version,
                "platform": platform.platform(),
                "implementation_sha256": {
                    name: sha256_file(ROOT / name) for name in ("run.py", "sqlite_helpers.py", "cohort.py", "requirements.txt")
                },
            },
            "games": [],
        }
        write_manifest(output, manifest)
        try:
            dimensions = args.dimensions
            cohort_games = []
            for appid in appids:
                game = sqlite_helpers.load_game(
                    conn, appid, dimensions, args.include_descriptions
                )
                if frozen_games:
                    frozen = frozen_games[appid]
                    if game.review_ids.tolist() != frozen["review_ids"] or game.input_sha256 != frozen["input_embeddings_sha256"]:
                        raise ValueError(f"App {appid}: reviews or embedding contents differ from frozen cohort")
                dimensions = game.dimensions
                relative_path = f"embeddings/{appid}.npz"
                arrays = {
                    "appid": np.asarray(appid, dtype=np.int64),
                    "review_ids": game.review_ids,
                    "review_chunks": game.review_chunks,
                    "review_chunk_offsets": game.review_chunk_offsets,
                }
                if game.description_chunks is not None:
                    arrays["description_chunks"] = game.description_chunks
                np.savez(output / relative_path, **arrays)
                manifest["games"].append({
                    "appid": appid,
                    "groups": memberships[appid],
                    "review_count": len(game.review_ids),
                    "review_chunk_count": len(game.review_chunks),
                    "description_chunk_count": 0 if game.description_chunks is None else len(game.description_chunks),
                    "dimensions": dimensions,
                    "input_embeddings_sha256": game.input_sha256,
                    "file": relative_path,
                    "file_sha256": sha256_file(output / relative_path),
                })
                cohort_games.append({
                    "appid": appid,
                    "review_ids": game.review_ids.tolist(),
                    "input_embeddings_sha256": game.input_sha256,
                })
                # Drop arrays before loading the next game (including dict references).
                del arrays, game
                manifest["dimensions"] = dimensions
                write_manifest(output, manifest)
                print(f"Extracted app {appid} ({len(manifest['games'])}/{len(appids)})", flush=True)
            snapshot["files_after"] = sqlite_helpers.source_files(db_path)
            snapshot["files_changed_during_run"] = snapshot["files_before"] != snapshot["files_after"]
            if args.immutable and snapshot["files_changed_during_run"]:
                raise ValueError("Immutable source changed during extraction; discard this run")
            write_json(output / "cohort.json", {
                "format_version": 1, "status": "complete", "source": snapshot,
                "include_descriptions": args.include_descriptions,
                "selection": selection, "games": cohort_games,
            })
            manifest["cohort"] = {"file": "cohort.json", "file_sha256": sha256_file(output / "cohort.json")}
            manifest["status"] = "complete"
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            manifest["finished_at"] = utc_now()
            write_manifest(output, manifest)
    finally:
        conn.close()
    return output


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        output = extract(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Extraction failed: {exc}", file=sys.stderr)
        return 1
    print(f"Run saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
