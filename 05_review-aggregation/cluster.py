#!/usr/bin/env python3
"""Cache local agglomerative clusters and alpha-tempered game vectors."""

import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import uuid

import numpy as np
import scipy

import clustering
import pool
import pooling
from run import ROOT, positive_int, sha256_file, utc_now, write_manifest, write_json


def load_baseline(directory, frozen):
    if directory is None:
        return None
    directory = directory.expanduser().resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Reference baseline run must be complete")
    path = pool.input_path(directory, manifest["cohort"]["file"])
    if sha256_file(path) != manifest["cohort"]["file_sha256"] or json.loads(path.read_text()) != frozen:
        raise ValueError("Reference baseline must use exactly the same frozen cohort")
    record = manifest["methods"]["equal_review_mean"]
    path = pool.input_path(directory, record["file"])
    if sha256_file(path) != record["file_sha256"]:
        raise ValueError("Reference baseline checksum mismatch")
    with np.load(path, allow_pickle=False) as cache:
        if not np.array_equal(cache["appids"], [game["appid"] for game in frozen["games"]]):
            raise ValueError("Reference baseline app-ID order differs")
        values = cache["vectors"]
    if values.ndim != 2 or len(values) != len(frozen["games"]) or not np.isfinite(values).all():
        raise ValueError("Invalid reference baseline vectors")
    return values


def build_clusters(args):
    root = args.input.expanduser().resolve(strict=True)
    source, frozen = pool.load_inputs(root)
    baseline = load_baseline(args.baseline, frozen)
    if baseline is not None and baseline.shape != (len(source["games"]), source["dimensions"]):
        raise ValueError("Reference baseline dimensions differ")
    baseline_by_id = {game["appid"]: baseline[index] for index, game in enumerate(source["games"])} if baseline is not None else {}
    source_records = source["games"]
    if args.panel:
        panel = json.loads(args.panel.read_text())
        ids = panel["appids"] if isinstance(panel, dict) else panel
        if not isinstance(ids, list) or not ids or any(type(appid) is not int for appid in ids):
            raise ValueError("Panel must provide a nonempty list of integer app IDs")
        selected = set(ids)
        if not selected.issubset({game["appid"] for game in source_records}):
            raise ValueError("Panel contains games outside the frozen cohort")
        source_records = [game for game in source_records if game["appid"] in selected]
        frozen = copy.deepcopy(frozen)
        frozen["games"] = [game for game in frozen["games"] if game["appid"] in selected]
        frozen["selection"]["groups"] = [{**group, "appids": [appid for appid in group["appids"] if appid in selected]}
                                           for group in frozen["selection"]["groups"] if any(appid in selected for appid in group["appids"])]
        frozen["selection"]["panel"] = {"file": str(args.panel.resolve()), "file_sha256": sha256_file(args.panel)}
    ks = sorted(set(args.clusters))
    alphas = [1.] if args.proposal_only else sorted(set(args.alphas) | {1.0}, reverse=True)
    name_for = lambda k, alpha: clustering.method_name(k, alpha, args.backend)
    seeds = list(range(args.seed, args.seed + args.restarts))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else root / "clusters" / run_id
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("reviews", "clusters", "vectors"):
        (output / folder).mkdir()
    manifest = {
        "format_version": 1, "kind": "local_cluster_mixtures", "status": "running", "started_at": utc_now(),
        "input": {"run_directory": str(root), "manifest_sha256": sha256_file(root / "manifest.json"),
                  "cohort_sha256": sha256_file(root / "cohort.json")},
        "configuration": {"clusters": ks, "alphas": alphas, "min_reviews": args.min_reviews,
                          "min_cluster_size": args.min_cluster_size, "min_silhouette": args.min_silhouette,
                          "representatives": args.representatives, "backend": args.backend,
                          "algorithm": args.backend, "proposal_only": args.proposal_only,
                          "restarts": args.restarts, "max_iterations": args.max_iterations,
                          "seeds": seeds if args.backend == "spherical-kmeans" else [],
                          "fallback": "One cluster; heuristics are not validated semantic quality criteria",
                          "review_normalization": "Average chunks within each review, then unit normalize",
                          "centroids": "Raw arithmetic means, NOT unit-normalized",
                          "dispersion": "Mean squared Euclidean distance of unit reviews to raw centroid",
                          "formula": "normalize(sum(count**alpha * raw_mean))",
                          "precision": "float64 arithmetic/centroids; float32 saved review and game vectors",
                          "seed": args.seed if args.backend == "spherical-kmeans" else None, "ordering": "Frozen app IDs/review IDs",
                          "alpha1_atol": 1e-7, "baseline_directory": str(args.baseline.resolve()) if args.baseline else None},
        "embedding_provenance": source.get("embedding_provenance"),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "implementation_sha256": {name: sha256_file(ROOT / name) for name in ("cluster.py", "clustering.py", "pooling.py")}},
        "methods": {name_for(k, alpha): {"backend": args.backend, "requested_clusters": k, "alpha": alpha,
                    "diagnostic": alpha == 0, "cluster_evidence": {"requested_clusters": k}}
                    for k in ks for alpha in alphas}, "games": [],
    }
    write_manifest(output, manifest)
    try:
        matrices = {name: np.empty((len(source_records), source["dimensions"]), dtype=np.float32) for name in manifest["methods"]}
        for index, (record, game) in enumerate(zip(source_records, frozen["games"])):
            appid = record["appid"]
            try:
                chunks, offsets = pool.load_cache(root, record, game)
                reviews = clustering.review_vectors(chunks, offsets)
                expected = pooling.equal_review_mean(chunks, offsets)
                if baseline is not None and not np.allclose(expected, baseline_by_id[appid], atol=1e-7, rtol=0):
                    raise ValueError("Equal-review pooling differs from cached reference baseline")
                grid, tree = clustering.cluster_grid(reviews, ks, args.min_reviews, args.min_cluster_size, args.min_silhouette,
                                                     args.backend, seeds, args.max_iterations)
                review_file = f"reviews/{appid}.npz"
                review_arrays = {"review_ids": np.asarray(game["review_ids"], dtype=np.int64), "vectors": reviews.astype(np.float32)}
                if tree is not None:
                    review_arrays["linkage"] = tree
                np.savez(output / review_file, **review_arrays)
                cuts = {}
                for k, cut in grid.items():
                    means, counts, dispersion, summaries = clustering.cluster_statistics(reviews, cut["labels"], game["review_ids"], args.representatives)
                    reconstructed = clustering.mixture(means, counts, 1)
                    error = float(np.max(np.abs(reconstructed.astype(np.float64) - expected)))
                    if error > 1e-7:
                        raise ValueError(f"k={k}: alpha=1 reconstruction error {error} exceeds tolerance")
                    for alpha in alphas:
                        matrices[name_for(k, alpha)][index] = reconstructed if alpha == 1 else clustering.mixture(means, counts, alpha)
                    proposed_means, proposed_counts, proposed_dispersion, proposed_summaries = clustering.cluster_statistics(reviews, cut["proposed_labels"], game["review_ids"], args.representatives)
                    proposed_error = float(np.max(np.abs(clustering.mixture(proposed_means, proposed_counts, 1).astype(np.float64)-expected)))
                    if proposed_error > 1e-7:
                        raise ValueError(f"k={k}: proposed raw-centroid alpha=1 reconstruction failed")
                    margins = clustering.assignment_margins(reviews, cut["proposed_labels"])
                    relative = f"clusters/{appid}-k{k}.npz"
                    np.savez(output / relative, review_ids=np.asarray(game["review_ids"], dtype=np.int64),
                             labels=cut["labels"], proposed_labels=cut["proposed_labels"], means=means,
                             counts=counts, dispersion=dispersion, proposed_means=proposed_means,
                             proposed_counts=proposed_counts, proposed_dispersion=proposed_dispersion,
                             proposed_assignment_margins=margins if margins is not None else np.empty(0),
                             restart_labels=cut["restart_labels"],
                             restart_seeds=np.asarray([trial["seed"] for trial in cut["optimization"]["restarts"] if trial["converged"]], dtype=np.int64) if cut["optimization"] else np.empty(0, dtype=np.int64))
                    cuts[str(k)] = {"file": relative, "file_sha256": sha256_file(output / relative),
                                    "cluster_count": len(counts), "fallback_reason": cut["fallback_reason"],
                                    "proposal_available": cut["proposal_available"], "optimization": cut["optimization"],
                                    "proposed_counts": np.bincount(cut["proposed_labels"]).tolist(),
                                    "silhouette": cut["silhouette"], "alpha1_max_abs_error": error, "clusters": summaries,
                                    "proposed_alpha1_max_abs_error": proposed_error,
                                    "proposed_clusters": proposed_summaries}
                manifest["games"].append({"appid": appid, "review_count": record["review_count"],
                    "review_chunk_count": record["review_chunk_count"], "input_cache_sha256": record["file_sha256"],
                    "input_embeddings_sha256": record["input_embeddings_sha256"], "review_file": review_file,
                    "review_file_sha256": sha256_file(output / review_file), "cuts": cuts})
                del chunks, offsets, reviews, grid, tree
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"App {appid}: {exc}") from exc
            if (index + 1) % 10 == 0 or index + 1 == len(source_records):
                write_manifest(output, manifest)
                print(f"Clustered {index + 1}/{len(source_records)} games ({args.backend})", flush=True)
        write_json(output / "cohort.json", frozen)
        manifest["cohort"] = {"file": "cohort.json", "file_sha256": sha256_file(output / "cohort.json")}
        appids = np.asarray([game["appid"] for game in source_records], dtype=np.int64)
        counts = np.asarray([game["review_count"] for game in source_records], dtype=np.int64)
        chunk_counts = np.asarray([game["review_chunk_count"] for game in source_records], dtype=np.int64)
        for name, values in matrices.items():
            relative = f"vectors/{name}.npz"
            np.savez(output / relative, appids=appids, vectors=values, review_counts=counts, review_chunk_counts=chunk_counts)
            manifest["methods"][name].update({"file": relative, "file_sha256": sha256_file(output / relative)})
        manifest["summary"] = {"game_count": len(appids), "review_count": int(counts.sum()), "by_requested_clusters": {
            str(k): {"subdivided_games": sum(game["cuts"][str(k)]["cluster_count"] > 1 for game in manifest["games"]),
                     "fallback_counts": dict(Counter(game["cuts"][str(k)]["fallback_reason"] for game in manifest["games"] if game["cuts"][str(k)]["fallback_reason"])),
                     "alpha1_max_abs_error": max(game["cuts"][str(k)]["alpha1_max_abs_error"] for game in manifest["games"])} for k in ks}}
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
    parser.add_argument("--input", type=Path, required=True, help="Completed frozen extraction directory")
    parser.add_argument("--baseline", type=Path, help="Optional cached pooling run to verify equal-review reconstruction")
    parser.add_argument("--output", type=Path, help="New directory (default: <input>/clusters/<timestamp>-<id>)")
    parser.add_argument("--backend", choices=clustering.BACKENDS, default="average-linkage")
    parser.add_argument("--panel", type=Path, help="Preselected subset JSON; output freezes exactly that subset")
    parser.add_argument("--proposal-only", action="store_true", help="Save proposals and alpha=1 arithmetic controls; defer tempering")
    parser.add_argument("--seed", type=int, default=0, help="First spherical restart seed")
    parser.add_argument("--restarts", type=positive_int, default=10)
    parser.add_argument("--max-iterations", type=positive_int, default=200)
    parser.add_argument("--clusters", type=positive_int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--alphas", type=float, nargs="+", default=[1, 0.75, 0.5, 0], help="Alpha=1 is always included as a control")
    parser.add_argument("--min-reviews", type=positive_int, default=50)
    parser.add_argument("--min-cluster-size", type=positive_int, default=3)
    parser.add_argument("--min-silhouette", type=float, default=0.05)
    parser.add_argument("--representatives", type=positive_int, default=3)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if any(k < 2 for k in args.clusters):
        parser.error("--clusters values must be at least 2; fallback supplies the one-cluster case")
    if any(not np.isfinite(alpha) or not 0 <= alpha <= 1 for alpha in args.alphas):
        parser.error("--alphas must be finite values between 0 and 1")
    if not np.isfinite(args.min_silhouette) or not -1 <= args.min_silhouette <= 1:
        parser.error("--min-silhouette must be between -1 and 1")
    return args


def main(argv=None):
    try:
        output = build_clusters(parse_args(argv))
    except (OSError, ValueError, KeyError) as exc:
        print(f"Clustering failed: {exc}", file=sys.stderr)
        return 1
    print(f"Cluster run saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
