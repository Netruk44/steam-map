#!/usr/bin/env python3
"""Build an offline neighbor-and-review comparison report for frozen game vectors."""

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import sqlite3
import sys
import uuid

import numpy as np

import cohort
import neighbors
import pool
import pooling
import sqlite_helpers
from run import ROOT, positive_int, sha256_file, utc_now, write_json, write_manifest


def load_methods(directories: list) -> tuple:
    methods, inputs = {}, []
    first_cohort = None
    for directory in directories:
        directory = directory.expanduser().resolve(strict=True)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or manifest.get("status") != "complete":
            raise ValueError(f"{directory}: expected a complete version-1 vector run")
        cohort_path = pool.input_path(directory, manifest["cohort"]["file"])
        if sha256_file(cohort_path) != manifest["cohort"]["file_sha256"]:
            raise ValueError("Vector run cohort checksum mismatch")
        raw = json.loads(cohort_path.read_text(encoding="utf-8"))
        frozen = cohort.read_frozen(cohort_path, raw["include_descriptions"])
        if first_cohort is not None and (frozen["games"] != first_cohort["games"] or frozen["selection"] != first_cohort["selection"]):
            raise ValueError("Methods must use the same frozen games, reviews, and groups; no intersection is taken")
        if first_cohort is None:
            first_cohort = frozen
        expected_ids = np.asarray([game["appid"] for game in frozen["games"]], dtype=np.int64)
        expected_counts = np.asarray([len(game["review_ids"]) for game in frozen["games"]], dtype=np.int64)
        for name, record in manifest["methods"].items():
            if name in methods:
                raise ValueError(f"Duplicate method name: {name}")
            path = pool.input_path(directory, record["file"])
            if sha256_file(path) != record["file_sha256"]:
                raise ValueError(f"{name}: vector checksum mismatch")
            with np.load(path, allow_pickle=False) as cache:
                appids, vectors, counts = cache["appids"], cache["vectors"], cache["review_counts"]
            if appids.dtype != np.int64 or not np.array_equal(appids, expected_ids) or not np.array_equal(counts, expected_counts):
                raise ValueError(f"{name}: vector app IDs or review counts differ from frozen cohort")
            if len(vectors) != len(appids):
                raise ValueError(f"{name}: vector row count differs from candidate cohort")
            methods[name] = {"vectors": neighbors.unit_vectors(vectors), "appids": appids,
                             "file": str(path), "file_sha256": record["file_sha256"]}
            if record.get("cluster_evidence"):
                methods[name]["cluster_evidence"] = {
                    "directory": directory, "k": str(record["cluster_evidence"]["requested_clusters"]),
                    "games": {game["appid"]: game for game in manifest["games"]},
                }
        inputs.append({"directory": str(directory), "manifest_sha256": sha256_file(directory / "manifest.json")})
    if len(methods) < 2:
        raise ValueError("At least two uniquely named methods are required for comparison")
    return methods, first_cohort, inputs


def cluster_evidence(method, appid, review_ids, checked):
    context = method.get("cluster_evidence")
    if context is None:
        return None
    key = (str(context["directory"]), appid, context["k"])
    if key in checked:
        return checked[key]
    cut = context["games"][appid]["cuts"][context["k"]]
    path = pool.input_path(context["directory"], cut["file"])
    if sha256_file(path) != cut["file_sha256"]:
        raise ValueError(f"App {appid}: cluster evidence checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        ids, labels, counts = cache["review_ids"], cache["labels"], cache["counts"]
    if (ids.tolist() != review_ids or labels.dtype != np.int64 or labels.shape != ids.shape
            or np.any(labels < 0) or np.any(labels >= len(counts))
            or not np.array_equal(np.bincount(labels, minlength=len(counts)), counts)
            or counts.tolist() != [item["count"] for item in cut["clusters"]]):
        raise ValueError(f"App {appid}: cluster evidence membership or counts differ")
    for item in cut["clusters"]:
        if not set(item["representative_review_ids"]).issubset(ids[labels == item["cluster"]].tolist()):
            raise ValueError(f"App {appid}: representative review is outside its cluster")
    checked[key] = {"requested_clusters": int(context["k"]), "cluster_count": cut["cluster_count"],
                    "fallback_reason": cut["fallback_reason"], "silhouette": cut["silhouette"],
                    "proposed_counts": cut.get("proposed_counts", counts.tolist()),
                    "clusters": cut["clusters"]}
    return checked[key]


def representatives(chunks: np.ndarray, offsets: np.ndarray, review_ids: list, vector: np.ndarray, count: int) -> list:
    """Nearest normalized review means, not chunk-weighted samples or theme coverage."""
    if chunks.shape[1] != len(vector):
        raise ValueError("Review evidence requires game vectors in the original embedding space")
    reviews = []
    ids = []
    for review_id, start, end in zip(review_ids, offsets[:-1], offsets[1:]):
        mean = chunks[start:end].mean(axis=0, dtype=np.float64)
        norm = np.linalg.norm(mean)
        if norm > 0 and np.isfinite(norm):
            reviews.append(mean / norm)
            ids.append(review_id)
    if not reviews:
        return []
    scores = neighbors.cosine_scores(np.asarray(reviews), vector)
    order = np.lexsort((np.asarray(ids, dtype=np.int64), -scores))[:count]
    return [{"review_id": ids[index], "representativeness_cosine": float(scores[index])} for index in order]


def read_text(conn, appid: int, review_id: int, excerpt_chars: int) -> dict:
    row = conn.execute("SELECT review, datajson FROM appreviews WHERE appid = ? AND recommendationid = ?",
                       (appid, review_id)).fetchone()
    if row is None:
        return {"review_id": review_id, "available": False, "excerpt": "", "reason": "Review missing from evidence database"}
    text = row[0] or ""
    try:
        metadata = json.loads(row[1] or "{}")
    except (ValueError, TypeError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    excerpt = text[:excerpt_chars]
    voted_up = metadata.get("voted_up")
    return {"review_id": review_id, "available": True, "excerpt": excerpt,
            "truncated": len(text) > excerpt_chars, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "voted_up": voted_up if isinstance(voted_up, bool) else None}


def title_for_app(conn, appid: int, tables: set) -> str:
    if "appdetails" in tables:
        row = conn.execute("SELECT datajson FROM appdetails WHERE appid = ?", (appid,)).fetchone()
        if row:
            try:
                data = json.loads(row[0])
                if isinstance(data, dict) and isinstance(data.get("name"), str) and data["name"]:
                    return data["name"]
            except (ValueError, TypeError):
                pass
    if "gamelist" in tables:
        row = conn.execute("SELECT name FROM gamelist WHERE appid = ?", (appid,)).fetchone()
        if row and row[0]:
            return str(row[0])
    return f"App {appid}"


def build_report(args) -> Path:
    methods, frozen, inputs = load_methods(args.input)
    first_directory = Path(inputs[0]["directory"])
    names = sorted(methods)
    reference = args.reference or ("equal_review_mean" if "equal_review_mean" in methods else "chunk_mean" if "chunk_mean" in methods else names[0])
    if reference not in methods:
        raise ValueError(f"Unknown reference method: {reference}")
    initial = args.initial_method or next(name for name in names if name != reference)
    if initial not in methods or initial == reference:
        raise ValueError("Initial comparison method must exist and differ from the reference")
    shuffled = names[:]
    random.Random(args.blind_seed).shuffle(shuffled)
    labels = {name: f"Method {index + 1}" for index, name in enumerate(shuffled)}
    memberships = cohort.group_memberships(frozen["selection"])
    anchors = sorted(set(args.appid or [appid for appid, groups in memberships.items() if args.anchor_group in groups]))
    if not anchors:
        raise ValueError(f"No anchors selected; supply --appid or use an existing --anchor-group ({args.anchor_group})")
    if not set(anchors).issubset(memberships):
        raise ValueError("Every anchor must already be in the frozen candidate cohort")
    if len(memberships) < 2:
        raise ValueError("Neighbor comparisons require at least two candidate games")
    # Extraction provides original review chunks for evidence; vectors stay cached.
    baseline_manifest = json.loads((first_directory / "manifest.json").read_text(encoding="utf-8"))
    extraction = (args.extraction or Path(baseline_manifest["input"]["run_directory"])).expanduser().resolve(strict=True)
    source, extracted_cohort = pool.load_inputs(extraction)
    if extracted_cohort["games"] != frozen["games"] or extracted_cohort["selection"] != frozen["selection"]:
        raise ValueError("Evidence extraction must match the vector run's frozen cohort")
    db = (args.db or Path(frozen["source"]["path"])).expanduser().resolve(strict=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else first_directory / "reports" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format_version": 1, "kind": "neighbor_comparison", "status": "running", "started_at": utc_now(),
        "inputs": inputs, "extraction": str(extraction), "extraction_manifest_sha256": sha256_file(extraction / "manifest.json"),
        "configuration": {"anchors": anchors, "anchor_group": args.anchor_group, "ks": [10, 20],
                          "reference": reference, "initial_method": initial, "blind_seed": args.blind_seed, "representatives": args.representatives,
                          "excerpt_chars": args.excerpt_chars, "ranking": "Exact cosine in float64; self excluded; ties by ascending appid",
                          "evidence": "Normalized review mean nearest game vector in original embedding space; shared chunk mean for other widths. Zero review means omitted from evidence only."},
        "methods": {name: {"label": labels[name], "file": methods[name]["file"],
                           "file_sha256": methods[name]["file_sha256"]} for name in names},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "implementation_sha256": {name: sha256_file(ROOT / name) for name in ("report.py", "neighbors.py", "report.html")}},
    }
    write_manifest(output, manifest)
    try:
        rankings = {name: neighbors.exact_neighbors(method["appids"], method["vectors"], anchors) for name, method in methods.items()}
        rank_maps = {name: {anchor: {row["appid"]: row for row in rows} for anchor, rows in ranking.items()}
                     for name, ranking in rankings.items()}
        needed = set(anchors)
        comparisons = {}
        csv_rows = []
        for anchor in anchors:
            comparisons[str(anchor)] = {}
            union = set()
            for name in names:
                union.update(row["appid"] for row in rankings[name][anchor][:20])
                comparisons[str(anchor)][labels[name]] = {
                    str(k): neighbors.compare_rankings(rankings[reference][anchor], rankings[name][anchor], k) for k in (10, 20)
                }
            needed.update(union)
            for appid in sorted(union):
                for name in names:
                    row, before = rank_maps[name][anchor][appid], rank_maps[reference][anchor][appid]
                    item = {"anchor_appid": anchor, "neighbor_appid": appid, "method": labels[name],
                            "rank": row["rank"], "cosine": row["cosine"], "reference_rank": before["rank"],
                            "rank_change": before["rank"] - row["rank"]}
                    for k in (10, 20):
                        now, was = row["rank"] <= k, before["rank"] <= k
                        item[f"status_top_{k}"] = "retained" if now and was else "added" if now else "removed" if was else "outside"
                    csv_rows.append(item)
        print(f"Ranked {len(anchors)} anchors against {len(memberships)} candidates; collecting evidence for {len(needed)} games", flush=True)
        game_data = {}
        checked_clusters = {}
        source_records = {game["appid"]: game for game in source["games"]}
        frozen_records = {game["appid"]: game for game in frozen["games"]}
        indices = {appid: index for index, appid in enumerate(sorted(memberships))}
        with contextlib.closing(sqlite_helpers.create_connection(db, args.immutable)) as conn:
            if not {"appid", "recommendationid", "review", "datajson"}.issubset({row[1] for row in conn.execute("PRAGMA table_info(appreviews)")}):
                raise ValueError("Evidence database requires appreviews with appid, recommendationid, review, datajson")
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            manifest["evidence_database"] = sqlite_helpers.snapshot_metadata(conn, db, args.immutable)
            for index, appid in enumerate(sorted(needed)):
                record = source_records[appid]
                chunks, offsets = pool.load_cache(extraction, record, frozen_records[appid])
                evidence = {}
                clusters = {}
                texts = {}
                for name in names:
                    vector = methods[name]["vectors"][indices[appid]]
                    basis = "method_game_vector"
                    if len(vector) != chunks.shape[1]:
                        vector = pooling.chunk_mean(chunks).astype(np.float64)
                        vector /= np.linalg.norm(vector)
                        basis = "shared_chunk_mean_embedding"
                    selected = representatives(chunks, offsets, frozen_records[appid]["review_ids"], vector, args.representatives)
                    evidence[labels[name]] = {"basis": basis, "reviews": selected}
                    cluster_info = cluster_evidence(methods[name], appid, frozen_records[appid]["review_ids"], checked_clusters)
                    review_ids = [review["review_id"] for review in selected]
                    if cluster_info is not None:
                        clusters[labels[name]] = cluster_info
                        review_ids += [review_id for item in cluster_info["clusters"] for review_id in item["representative_review_ids"]]
                    for review_id in review_ids:
                        if review_id not in texts:
                            texts[review_id] = read_text(conn, appid, review_id, args.excerpt_chars)
                game_data[str(appid)] = {"appid": appid, "title": title_for_app(conn, appid, tables),
                                        "groups": memberships[appid], "embedded_review_count": record["review_count"],
                                        "evidence": evidence, "clusters": clusters, "reviews": texts}
                del chunks, offsets
                if (index + 1) % 100 == 0 or index + 1 == len(needed):
                    print(f"Collected evidence for {index + 1}/{len(needed)} games", flush=True)
            database = manifest["evidence_database"]
            database["files_after"] = sqlite_helpers.source_files(db)
            database["files_changed_during_run"] = database["files_before"] != database["files_after"]
            if args.immutable and database["files_changed_during_run"]:
                raise ValueError("Immutable evidence database changed during report generation")
        report_id = hashlib.sha256(json.dumps({"cohort": frozen, "methods": manifest["methods"],
                                               "reference": reference, "blind_seed": args.blind_seed}, sort_keys=True).encode("utf-8")).hexdigest()
        payload = {"format_version": 1, "report_id": report_id, "candidate_count": len(memberships), "anchors": anchors, "games": game_data,
                   "methods": [{"label": labels[name], "name": name} for name in shuffled],
                   "reference": labels[reference], "initial_method": labels[initial], "comparisons": comparisons,
                   "review_text_provenance": "Excerpts read from the embedding snapshot database at report generation. Text at embedding time was not recorded or verified."}
        write_json(output / "neighbors.json", payload)
        with (output / "neighbors.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        write_json(output / "method-key.json", {labels[name]: name for name in names})
        encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
        template = (ROOT / "report.html").read_text(encoding="utf-8")
        (output / "index.html").write_text(template.replace("__REPORT_DATA__", encoded), encoding="utf-8")
        manifest["summary"] = {"candidate_count": len(memberships), "anchor_count": len(anchors), "evidence_game_count": len(needed),
                               "missing_review_texts": sum(not review["available"] for game in game_data.values() for review in game["reviews"].values()),
                               "mean_overlap": {labels[name]: {str(k): float(np.mean([comparisons[str(anchor)][labels[name]][str(k)]["overlap_fraction"] for anchor in anchors])) for k in (10, 20)} for name in names}}
        manifest["summary"]["changed_anchor_counts"] = {labels[name]: {str(k): {
            "membership": sum(bool(comparisons[str(anchor)][labels[name]][str(k)]["added"]) for anchor in anchors),
            "membership_or_rank": sum(bool(comparisons[str(anchor)][labels[name]][str(k)]["added"]) or any(row["rank_change"] for row in comparisons[str(anchor)][labels[name]][str(k)]["rows"]) for anchor in anchors)
        } for k in (10, 20)} for name in names}
        manifest["files"] = {name: sha256_file(output / name) for name in ("index.html", "neighbors.json", "neighbors.csv", "method-key.json")}
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_manifest(output, manifest)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="Completed vector run; repeat to combine methods with identical frozen inputs")
    parser.add_argument("--output", type=Path, help="New directory (default: <first input>/reports/<timestamp>-<id>)")
    parser.add_argument("--db", type=Path, help="Evidence database (default: embedded snapshot path recorded in cohort)")
    parser.add_argument("--extraction", type=Path, help="Extraction directory override if caches moved")
    parser.add_argument("--anchor-group", default="anchors", help="Frozen group to inspect (default: anchors)")
    parser.add_argument("--appid", type=positive_int, action="append", help="Inspect explicit cohort app ID instead; repeat as needed")
    parser.add_argument("--reference", help="Reference for changes (default: equal_review_mean, then chunk_mean, then first name)")
    parser.add_argument("--initial-method", help="Method initially selected in the comparison menu")
    parser.add_argument("--representatives", type=positive_int, default=3, help="Nearest reviews per game/method (default: 3)")
    parser.add_argument("--excerpt-chars", type=positive_int, default=600, help="Maximum characters per excerpt (default: 600)")
    parser.add_argument("--blind-seed", type=int, default=42, help="Seed for stable shuffled method labels (default: 42)")
    parser.add_argument("--immutable", action="store_true", help="Only for an idle evidence DB copy without WAL/SHM sidecars")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        output = build_report(parse_args(argv))
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"Report failed: {exc}", file=sys.stderr)
        return 1
    print(f"Report saved to {output / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
