#!/usr/bin/env python3
"""Export saved proposed/retained review clusters with evidence; never recluster."""

import argparse
from collections import Counter
import contextlib
import csv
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
import neighbors
import pool
from report import read_text, title_for_app
import sqlite_helpers
from run import ROOT, positive_int, sha256_file, utc_now, write_json, write_manifest


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def validate_labels(labels, n, label):
    if (labels.dtype != np.int64 or labels.shape != (n,) or np.any(labels < 0)
            or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels))))):
        raise ValueError(f"{label}: expected one contiguous nonnegative int64 cluster label per review")


def load_reviews(root, record, frozen):
    path = pool.input_path(root, record["review_file"])
    if sha256_file(path) != record["review_file_sha256"]:
        raise ValueError("Review-vector checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        ids, vectors = cache["review_ids"], cache["vectors"]
    if (ids.dtype != np.int64 or ids.tolist() != frozen["review_ids"]
            or vectors.dtype != np.float32 or vectors.ndim != 2 or len(vectors) != len(ids)):
        raise ValueError("Review cache differs from frozen review membership or float32 vector schema")
    return ids, neighbors.unit_vectors(vectors)


def load_partition(root, cut, review_ids, k):
    path = pool.input_path(root, cut["file"])
    if sha256_file(path) != cut["file_sha256"]:
        raise ValueError("Cluster-cache checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        ids, retained, proposed = cache["review_ids"], cache["labels"], cache["proposed_labels"]
        counts = cache["counts"]
    if not np.array_equal(ids, review_ids):
        raise ValueError("Cluster review IDs differ from frozen review IDs")
    validate_labels(retained, len(ids), "Retained partition")
    validate_labels(proposed, len(ids), "Proposed partition")
    if (not np.array_equal(np.bincount(retained), counts)
            or counts.tolist() != [item["count"] for item in cut["clusters"]]
            or len(counts) != cut["cluster_count"]
            or np.bincount(proposed).tolist() != cut["proposed_counts"]):
        raise ValueError("Cluster counts differ from saved memberships")
    attempted = cut.get("proposal_available", cut["fallback_reason"] not in {
        "sparse_reviews", "insufficient_reviews_for_cut", "coincident_reviews", "no_converged_restart"})
    if attempted and len(np.unique(proposed)) != k:
        raise ValueError("Attempted cut does not contain the requested number of proposed clusters")
    if cut["fallback_reason"] is None:
        if not np.array_equal(retained, proposed):
            raise ValueError("Accepted proposed and retained partitions differ")
    elif len(counts) != 1:
        raise ValueError("Fallback must retain exactly one cluster")
    return retained, proposed, attempted


def describe_partition(vectors, review_ids, labels, args, identity):
    """Recompute diagnostics from saved float32 review vectors, not new assignments."""
    clusters = []
    means = np.asarray([vectors[labels == label].mean(axis=0) for label in range(int(labels.max()) + 1)])
    margins = None
    if len(means) > 1 and np.all(np.linalg.norm(means, axis=1) > 1e-12):
        direction_scores = np.einsum("ij,kj->ik", vectors, neighbors.unit_vectors(means), optimize=False)
        assigned = direction_scores[np.arange(len(labels)), labels].copy()
        direction_scores[np.arange(len(labels)), labels] = -np.inf
        margins = assigned - direction_scores.max(axis=1)
    for label in range(int(labels.max()) + 1):
        indices = np.flatnonzero(labels == label)
        members = vectors[indices]
        ids = review_ids[indices]
        mean = means[label]
        norm = np.linalg.norm(mean)
        scores = neighbors.cosine_scores(members, mean / norm) if norm > 0 else np.zeros(len(indices))
        order = np.lexsort((ids, -scores))
        roles = {}

        def add(selected, role):
            for index in selected:
                roles.setdefault(int(index), []).append(role)

        if len(indices) <= args.all_small:
            add(order, "all_members")
        else:
            add(order[:args.representatives], "central")
            add(np.lexsort((ids, scores))[:args.boundary_reviews], "boundary")
            if margins is not None:
                add(np.lexsort((ids, margins[indices]))[:getattr(args, "margin_reviews", 1)], "low_margin")
            seed = hashlib.sha256(json.dumps([args.seed, *identity, label]).encode("utf-8")).digest()
            rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "big")))
            # Sample from all members independently; overlap gets multiple roles.
            add(rng.choice(len(indices), size=min(args.random_reviews, len(indices)), replace=False), "random")
        selected = [{"review_id": int(ids[index]), "roles": roles[index], "centroid_cosine": float(scores[index]),
                     "assignment_margin": float(margins[indices[index]]) if margins is not None else None}
                    for index in roles]
        clusters.append({"cluster": label, "count": len(indices), "share": float(len(indices) / len(labels)),
                         "dispersion": float(np.square(members - mean).sum(axis=1).mean()), "mean_norm": float(norm),
                         "below_minimum": len(indices) < args.min_cluster_size,
                         "review_ids": ids.tolist(), "examples": selected,
                         "assignment_margin_quantiles": np.quantile(margins[indices], [0, .1, .5, .9, 1]).tolist() if margins is not None else None,
                         "negative_margin_count": int(np.count_nonzero(margins[indices] < -1e-9)) if margins is not None else 0})
    return clusters


def annotate_evidence(clusters, metadata):
    """Describe all members, and group exact duplicate text only for display."""
    for item in clusters:
        available = [metadata[review_id] for review_id in item["review_ids"] if review_id in metadata]
        lengths = [entry["characters"] for entry in available]
        votes = [entry["voted_up"] for entry in available if isinstance(entry["voted_up"], bool)]
        item["length_quantiles"] = np.quantile(lengths, [0, .25, .5, .75, 1]).tolist() if lengths else None
        item["available_text_count"] = len(available)
        item["recommendation_count"] = len(votes)
        item["recommended_fraction"] = float(np.mean(votes)) if votes else None
        duplicate_ids = {}
        for review_id in item["review_ids"]:
            key = metadata.get(review_id, {}).get("text_sha256", f"missing:{review_id}")
            duplicate_ids.setdefault(key, []).append(review_id)
        item["unique_text_count"] = len(duplicate_ids)
        item["duplicate_extra_reviews"] = sum(len(ids)-1 for ids in duplicate_ids.values())
        display = {}
        for example in item["examples"]:
            review_id = example["review_id"]
            key = metadata.get(review_id, {}).get("text_sha256", f"missing:{review_id}")
            if key not in display:
                display[key] = {**example, "roles": list(example["roles"]),
                                "multiplicity": len(duplicate_ids[key]), "duplicate_review_ids": duplicate_ids[key],
                                "selected_review_ids": [review_id]}
            else:
                display[key]["selected_review_ids"].append(review_id)
                display[key]["roles"] = list(dict.fromkeys(display[key]["roles"] + example["roles"]))
        item["display_examples"] = list(display.values())


def safe_csv(value):
    # Preserve plain text when opening these exports in spreadsheet applications.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: safe_csv(value) for key, value in row.items()} for row in rows)


def build_diagnostics(args):
    root = args.input.expanduser().resolve(strict=True)
    source_path = root / "manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if (source.get("status") != "complete" or source.get("format_version") != 1
            or source.get("kind") != "local_cluster_mixtures"):
        raise ValueError("Expected a complete version-1 local cluster run")
    cohort_path = pool.input_path(root, source["cohort"]["file"])
    if sha256_file(cohort_path) != source["cohort"]["file_sha256"]:
        raise ValueError("Frozen cohort checksum mismatch")
    raw = json.loads(cohort_path.read_text())
    frozen = cohort.read_frozen(cohort_path, raw["include_descriptions"])
    if [game["appid"] for game in source["games"]] != [game["appid"] for game in frozen["games"]]:
        raise ValueError("Cluster-run game IDs differ from frozen cohort")
    memberships = cohort.group_memberships(frozen["selection"])
    if args.group and not any(args.group in groups for groups in memberships.values()):
        raise ValueError(f"Unknown cohort group: {args.group}")
    requested = set(args.appid or memberships)
    if not requested.issubset(memberships):
        raise ValueError("Requested app IDs must already be in the frozen cohort")
    selected = sorted(appid for appid in requested if not args.group or args.group in memberships[appid])
    if not selected:
        raise ValueError("No games match the requested scope")
    ks = sorted(set(args.clusters or source["configuration"]["clusters"]))
    if not set(ks).issubset(source["configuration"]["clusters"]):
        raise ValueError("Requested cluster counts must exist in the saved run")
    args.min_cluster_size = source["configuration"]["min_cluster_size"]
    db = (args.db or Path(frozen["source"]["path"])).expanduser().resolve(strict=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else root / "diagnostics" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format_version": 1, "kind": "cluster_diagnostics", "status": "running", "started_at": utc_now(),
        "input": {"directory": str(root), "manifest_sha256": sha256_file(source_path), "cohort_sha256": sha256_file(cohort_path)},
        "configuration": {"appids": selected, "clusters": ks, "seed": args.seed, "representatives": args.representatives,
                          "boundary_reviews": args.boundary_reviews, "random_reviews": args.random_reviews,
                          "all_small": args.all_small, "excerpt_chars": args.excerpt_chars,
                          "margin_reviews": args.margin_reviews,
                          "original_thresholds": source["configuration"],
                          "statistics": "Recomputed from unit-normalized saved float32 review vectors; assignments unchanged",
                          "sampling": "SHA256 [seed, appid, requested k, partition, cluster]; PCG64; duplicates retain original IDs"},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "implementation_sha256": {name: sha256_file(ROOT / name) for name in
                                                ("cluster_diagnostics.py", "cluster_diagnostics.template.html", "neighbors.py", "report.py")}},
    }
    write_manifest(output, manifest)
    try:
        records = {game["appid"]: game for game in source["games"]}
        frozen_records = {game["appid"]: game for game in frozen["games"]}
        games, summary_rows, cluster_rows, evidence_rows = [], [], [], []
        with contextlib.closing(sqlite_helpers.create_connection(db, args.immutable)) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(appreviews)")}
            if not {"appid", "recommendationid", "review", "datajson"}.issubset(columns):
                raise ValueError("Evidence database requires appreviews with IDs, review text and datajson")
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            manifest["evidence_database"] = sqlite_helpers.snapshot_metadata(conn, db, args.immutable)
            for index, appid in enumerate(selected):
                record, reference = records[appid], frozen_records[appid]
                if record["review_count"] != len(reference["review_ids"]) or record["input_embeddings_sha256"] != reference["input_embeddings_sha256"]:
                    raise ValueError(f"App {appid}: cluster metadata differs from frozen cohort")
                ids, vectors = load_reviews(root, record, reference)
                text_metadata = {}
                frozen_ids = set(reference["review_ids"])
                for review_id, text, raw in conn.execute("SELECT recommendationid,review,datajson FROM appreviews WHERE appid=?", (appid,)):
                    if review_id not in frozen_ids:
                        continue
                    text = text or ""
                    try:
                        value = json.loads(raw or "{}").get("voted_up")
                    except (ValueError, AttributeError):
                        value = None
                    text_metadata[review_id] = {"characters": len(text), "voted_up": value if isinstance(value, bool) else None,
                                                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                game = {"appid": appid, "title": title_for_app(conn, appid, tables), "groups": memberships[appid],
                        "review_count": len(ids), "cuts": {}, "reviews": {}}
                for k in ks:
                    saved = record["cuts"][str(k)]
                    retained, proposed, attempted = load_partition(root, saved, ids, k)
                    retained_clusters = describe_partition(vectors, ids, retained, args, [appid, k, "retained"])
                    same = np.array_equal(retained, proposed)
                    proposed_clusters = (retained_clusters if same else describe_partition(vectors, ids, proposed, args, [appid, k, "proposed"])) if attempted else []
                    annotate_evidence(retained_clusters, text_metadata)
                    if not same:
                        annotate_evidence(proposed_clusters, text_metadata)
                    cut = {"requested_clusters": k, "attempted": attempted, "fallback_reason": saved["fallback_reason"],
                           "optimization": saved.get("optimization"),
                           "silhouette": saved["silhouette"], "same_partition": same, "retained": retained_clusters,
                           "proposed": proposed_clusters, "input_file": saved["file"], "input_file_sha256": saved["file_sha256"]}
                    game["cuts"][str(k)] = cut
                    summary_rows.append({"appid": appid, "title": game["title"], "groups": " | ".join(game["groups"]),
                        "requested_clusters": k, "review_count": len(ids), "attempted": attempted,
                        "status": "retained_split" if attempted and saved["fallback_reason"] is None else "rejected_split" if attempted else "not_attempted",
                        "fallback_reason": saved["fallback_reason"] or "", "silhouette": saved["silhouette"],
                        "retained_sizes": " | ".join(str(item["count"]) for item in retained_clusters),
                        "proposed_sizes": " | ".join(str(item["count"]) for item in proposed_clusters),
                        "proposed_tiny_clusters": sum(item["below_minimum"] for item in proposed_clusters),
                        "proposed_largest_share": max((item["share"] for item in proposed_clusters), default=None)})
                    for partition, clusters in (("proposed", proposed_clusters), ("retained", retained_clusters)):
                        for item in clusters:
                            base = {"appid": appid, "title": game["title"], "requested_clusters": k,
                                    "partition": partition, "cluster": item["cluster"], "count": item["count"],
                                    "share": item["share"], "fallback_reason": saved["fallback_reason"] or ""}
                            cluster_rows.append({**base, "dispersion": item["dispersion"], "mean_norm": item["mean_norm"],
                                                 "median_chars": item["length_quantiles"][2] if item["length_quantiles"] else None,
                                                 "p25_chars": item["length_quantiles"][1] if item["length_quantiles"] else None,
                                                 "p75_chars": item["length_quantiles"][3] if item["length_quantiles"] else None,
                                                 "recommended_fraction": item["recommended_fraction"],
                                                 "unique_text_count": item["unique_text_count"],
                                                 "median_assignment_margin": item["assignment_margin_quantiles"][2] if item["assignment_margin_quantiles"] else None,
                                                 "below_minimum": item["below_minimum"], "example_review_ids": " | ".join(str(r["review_id"]) for r in item["examples"])})
                            for example in item["examples"]:
                                review_id = example["review_id"]
                                if review_id not in game["reviews"]:
                                    game["reviews"][review_id] = read_text(conn, appid, review_id, args.excerpt_chars)
                                text = game["reviews"][review_id]
                                evidence_rows.append({**base, "review_id": review_id, "selection_roles": " | ".join(example["roles"]),
                                                      "centroid_cosine": example["centroid_cosine"], "available": text["available"],
                                                      "assignment_margin": example["assignment_margin"],
                                                      "voted_up": text.get("voted_up"), "excerpt": text["excerpt"], "truncated": text.get("truncated", False)})
                games.append(game)
                del ids, vectors
                if (index + 1) % 100 == 0 or index + 1 == len(selected):
                    print(f"Collected cluster diagnostics for {index + 1}/{len(selected)} games", flush=True)
            snapshot = manifest["evidence_database"]
            snapshot["files_after"] = sqlite_helpers.source_files(db)
            snapshot["files_changed_during_run"] = snapshot["files_before"] != snapshot["files_after"]
            if args.immutable and snapshot["files_changed_during_run"]:
                raise ValueError("Immutable evidence database changed during export")
        summary = {str(k): {"game_count": len(games), "attempted": sum(game["cuts"][str(k)]["attempted"] for game in games),
                          "retained_splits": sum(len(game["cuts"][str(k)]["retained"]) > 1 for game in games),
                          "fallback_counts": dict(Counter(game["cuts"][str(k)]["fallback_reason"] for game in games if game["cuts"][str(k)]["fallback_reason"]))}
                   for k in ks}
        payload = {"format_version": 1, "games": games, "cluster_counts": ks, "summary": summary,
                   "thresholds": source["configuration"], "selection": manifest["configuration"],
                   "text_provenance": "Excerpts read from the embedded snapshot at diagnostic export time; embedding-time text was not recorded or verified."}
        write_json(output / "clusters.json", payload)
        write_csv(output / "game-summary.csv", summary_rows)
        write_csv(output / "clusters.csv", cluster_rows)
        write_csv(output / "review-evidence.csv", evidence_rows)
        # Full member IDs are in JSON and original caches; omit them from browser data.
        for game in games:
            for cut in game["cuts"].values():
                for partition in ("proposed", "retained"):
                    for item in cut[partition]:
                        item.pop("review_ids", None)
        encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
        template = (ROOT / "cluster_diagnostics.template.html").read_text(encoding="utf-8")
        (output / "index.html").write_text(template.replace("__DIAGNOSTIC_DATA__", encoded), encoding="utf-8")
        manifest["summary"] = {"game_count": len(games), "by_requested_clusters": summary,
                               "unique_example_reviews": sum(len(game["reviews"]) for game in games),
                               "missing_review_texts": sum(not review["available"] for game in games for review in game["reviews"].values())}
        manifest["files"] = {name: sha256_file(output / name) for name in ("index.html", "clusters.json", "game-summary.csv", "clusters.csv", "review-evidence.csv")}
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
    parser.add_argument("--input", type=Path, required=True, help="Completed local cluster run")
    parser.add_argument("--output", type=Path, help="New directory (default: <input>/diagnostics/<timestamp>-<id>)")
    parser.add_argument("--db", type=Path, help="Embedded snapshot database (default: frozen cohort source path)")
    parser.add_argument("--group", help="Restrict to a frozen group, such as anchors")
    parser.add_argument("--appid", type=positive_int, action="append", help="Restrict to these frozen app IDs; repeat")
    parser.add_argument("--clusters", type=positive_int, nargs="+", help="Restrict to saved requested cluster counts")
    parser.add_argument("--representatives", type=positive_int, default=3, help="Central examples per large cluster (default: 3)")
    parser.add_argument("--boundary-reviews", type=nonnegative_int, default=1)
    parser.add_argument("--random-reviews", type=nonnegative_int, default=2)
    parser.add_argument("--margin-reviews", type=nonnegative_int, default=1, help="Lowest assignment-margin examples per large cluster")
    parser.add_argument("--all-small", type=positive_int, default=8, help="Show every member when cluster has at most this many reviews")
    parser.add_argument("--seed", type=nonnegative_int, default=42)
    parser.add_argument("--excerpt-chars", type=positive_int, default=1200)
    parser.add_argument("--immutable", action="store_true", help="Only for an idle embedded DB copy without WAL/SHM sidecars")
    return parser.parse_args(argv)


def main(argv=None):
    try:
        output = build_diagnostics(parse_args(argv))
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"Cluster diagnostics failed: {exc}", file=sys.stderr)
        return 1
    print(f"Cluster diagnostics saved to {output / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
