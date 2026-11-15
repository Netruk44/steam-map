#!/usr/bin/env python3
"""Measure cached within-game review geometry before choosing another clusterer."""

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import html
import hashlib
import json
from pathlib import Path
import platform
import sys
import uuid

import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr

from cluster_diagnostics import load_partition, load_reviews
import neighbors
import pool
from report import title_for_app
import sqlite_helpers
from run import ROOT, positive_int, sha256_file, utc_now, write_json, write_manifest


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return {"count": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
            **{key: float(value) for key, value in zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                                                       np.quantile(values, [0, .05, .25, .5, .75, .95, 1]))}}


def correlation(left, right):
    left, right = np.asarray(left), np.asarray(right)
    finite = np.isfinite(left) & np.isfinite(right)
    left, right = left[finite], right[finite]
    if len(left) < 3 or len(np.unique(left)) < 2 or len(np.unique(right)) < 2:
        return None
    return float(spearmanr(left, right).statistic)


def format_number(value, decimals=3):
    return "undefined" if value is None else f"{value:.{decimals}f}"


def geometry(vectors):
    x = neighbors.unit_vectors(vectors)
    if len(x) < 3:
        raise ValueError("Geometry analysis requires at least three reviews")
    distances = np.clip(squareform(pdist(x, metric="cosine")), 0, 2)
    cosine = 1 - distances
    mean = x.mean(axis=0)
    resultant = float(np.linalg.norm(mean))
    center_scores = neighbors.cosine_scores(x, mean / resultant) if resultant > 1e-12 else np.full(len(x), np.nan)
    centered_gram = cosine - cosine.mean(axis=0)[None, :] - cosine.mean(axis=1)[:, None] + cosine.mean()
    eigenvalues, basis = eigh(centered_gram, driver="evr")
    eigenvalues, basis = np.maximum(eigenvalues[::-1], 0), basis[:, ::-1]
    total = float(eigenvalues.sum())
    if total <= 1e-14:
        proportions = np.zeros_like(eigenvalues)
        rank, participation, entropy_rank = 0, 0., 0.
    else:
        proportions = eigenvalues / total
        # A centered Gram matrix inherits rounding from the much larger common
        # direction. Use that scale, rather than only the residual eigenvalues.
        tolerance = max(x.shape) * np.finfo(float).eps * max(len(x), eigenvalues[0])
        rank = int(np.count_nonzero(eigenvalues > tolerance))
        participation = float(1 / np.square(proportions).sum())
        positive = proportions[proportions > 0]
        entropy_rank = float(np.exp(-np.sum(positive * np.log(positive))))
    coords = basis[:, :2] * np.sqrt(eigenvalues[:2])[None, :]
    sorted_distances = np.sort(distances + np.eye(len(x)) * 3, axis=1)
    off = distances[np.triu_indices(len(x), 1)]
    components = {str(int(level*100)): int(np.searchsorted(np.cumsum(proportions), level)+1) if total > 1e-14 else 0
                  for level in (.5, .8, .9, .95)}
    leading_uncentered = float(eigh(cosine, subset_by_index=[len(x)-1, len(x)-1], eigvals_only=True)[0] / len(x))
    metrics = {
        "review_count": len(x), "embedding_dimensions": x.shape[1], "maximum_sample_centered_rank": min(len(x)-1, x.shape[1]),
        "unique_vectors": len(np.unique(x, axis=0)), "mean_resultant_length": resultant,
        "shared_mean_energy_fraction": resultant**2, "leading_uncentered_pc_energy_fraction": leading_uncentered,
        "pairwise_cosine": distribution(1-off), "pairwise_cosine_distance": distribution(off),
        "centroid_cosine": distribution(center_scores), "nearest_neighbor_cosine": distribution(1-sorted_distances[:, 0]),
        "tenth_neighbor_cosine": distribution(1-sorted_distances[:, min(9, len(x)-2)]),
        "centered_pca": {"numerical_rank": rank, "participation_ratio": participation, "entropy_effective_rank": entropy_rank,
                         "components_for_variance": components, "explained_variance_first_10": proportions[:10].tolist()},
        "pairs_above_0999": int(np.count_nonzero(1-off > .999)),
    }
    return metrics, {"vectors": x, "distances": distances, "centroid_cosine": center_scores,
                     "pca_coordinates": coords, "explained_variance": proportions}


def silhouette_samples(distances, labels):
    labels = np.asarray(labels)
    counts = np.bincount(labels)
    if len(counts) < 2:
        return np.zeros(len(labels))
    within, between = np.zeros(len(labels)), np.full(len(labels), np.inf)
    for group in range(len(counts)):
        mask = labels == group
        averages = distances[:, mask].mean(axis=1)
        within[mask] = averages[mask] * counts[group] / max(counts[group]-1, 1)
        between[~mask] = np.minimum(between[~mask], averages[~mask])
    denominator = np.maximum(within, between)
    values = np.divide(between-within, denominator, out=np.zeros(len(labels)), where=denominator > 0)
    values[counts[labels] == 1] = 0
    return values


def separation(distances, labels):
    labels = np.asarray(labels)
    groups = np.unique(labels)
    if len(groups) < 2:
        return None
    row, col = np.triu_indices(len(labels), 1)
    scores = silhouette_samples(distances, labels)
    within = {}
    for group in groups:
        mask = (labels[row] == group) & (labels[col] == group)
        within[str(group)] = {"review_count": int(np.count_nonzero(labels == group)),
                              "pairwise_cosine": distribution(1-distances[row[mask], col[mask]]),
                              "silhouette": distribution(scores[labels == group])}
    mask = labels[row] != labels[col]
    return {"mean_silhouette": float(scores.mean()), "groups": within,
            "between_group_cosine": distribution(1-distances[row[mask], col[mask]])}


def residual_diagnostic(vectors, labels, original_distances):
    centered = vectors - vectors.mean(axis=0)
    if np.any(np.linalg.norm(centered, axis=1) <= 1e-12):
        return {"available": False, "reason": "At least one review equals the mean"}
    residual = neighbors.unit_vectors(centered)
    distances = np.clip(squareform(pdist(residual, metric="cosine")), 0, 2)
    k = min(10, len(vectors)-1)
    def order(matrix):
        return np.argsort(matrix + np.eye(len(matrix))*3, axis=1, kind="stable")[:, :k]
    original, changed = order(original_distances), order(distances)
    overlap = np.asarray([len(set(left) & set(right))/k for left, right in zip(original, changed)])
    return {"available": True, "warning": "Mean centering plus per-review renormalization changes cosine geometry and can amplify noise; diagnostic only.",
            "pairwise_cosine": distribution(1-distances[np.triu_indices(len(vectors), 1)]),
            "mean_top10_neighbor_retention": float(overlap.mean()),
            "original_labels_silhouette": separation(distances, labels)["mean_silhouette"] if len(np.unique(labels)) > 1 else None}


def make_plots(output, target, metrics, arrays, metadata, labels, references, comparisons):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    lengths = metadata["lengths"]
    distances = arrays["distances"]
    pair_cos = 1-distances[np.triu_indices(len(labels), 1)]
    counts = np.bincount(labels)
    minor = int(np.argmin(counts)) if len(counts) > 1 else -1
    minority = labels == minor
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    ax = axes[0, 0]
    ax.hist(pair_cos, bins=50, density=True, alpha=.75, color="#217b70", label="Within target game")
    if references is not None:
        ax.hist(comparisons.ravel(), bins=50, density=True, alpha=.5, color="#8796b8", label="Target vs sampled other games")
    ax.set(xlabel="Cosine similarity", ylabel="Density", title="Same-game similarity in context"); ax.legend(fontsize=8)
    ax = axes[0, 1]
    points = ax.scatter(lengths[~minority], 1-arrays["centroid_cosine"][~minority], s=15, alpha=.5, color="#217b70", label=f"Larger group (n={(~minority).sum()})")
    if minority.any():
        ax.scatter(lengths[minority], 1-arrays["centroid_cosine"][minority], s=70, facecolors="none", edgecolors="#bd4e39", linewidths=1.7, label=f"Smaller group (n={minority.sum()})")
        for index in np.flatnonzero(minority):
            ax.annotate(str(metadata["review_ids"][index]), (lengths[index], 1-arrays["centroid_cosine"][index]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=10)
    ax.set(xlabel="Review characters (log scale above 10)", ylabel="Cosine distance from game centroid", title=f"Length versus departure from game center · ρ={format_number(metrics['length']['spearman_chars_vs_centroid_distance'])}"); ax.legend(fontsize=8)
    ax = axes[1, 0]
    pca = arrays["pca_coordinates"]
    points = ax.scatter(pca[:, 0], pca[:, 1], c=np.log10(1+lengths), s=17, alpha=.7, cmap="viridis")
    if minority.any(): ax.scatter(pca[minority, 0], pca[minority, 1], s=100, facecolors="none", edgecolors="#bd4e39", linewidths=1.5)
    explained = arrays["explained_variance"]
    ax.set(xlabel=f"PC1 ({100*explained[0]:.1f}% of centered variance)", ylabel=f"PC2 ({100*explained[1]:.1f}%)", title="Centered PCA · diagnostic view, not cluster validation")
    fig.colorbar(points, ax=ax, label="log10(1 + review characters)")
    ax = axes[1, 1]
    ax.plot(np.arange(1, len(explained)+1), np.cumsum(explained), color="#217b70", linewidth=2)
    for level in (.5, .9):
        dim = metrics["full"]["centered_pca"]["components_for_variance"][str(int(level*100))]
        ax.axhline(level, color="#a6b1ac", linestyle=":", linewidth=1)
        ax.scatter([dim], [np.cumsum(explained)[dim-1]], color="#bd4e39")
        ax.annotate(f"{dim} PCs → {int(level*100)}%", (dim, np.cumsum(explained)[dim-1]), xytext=(7, -14), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Centered principal components", ylabel="Cumulative explained variance", ylim=(0, 1.02), title="How much variation remains after the mean?")
    fig.suptitle(f"{target} · cached review embedding geometry", fontsize=16)
    fig.savefig(output / "target-geometry.png", dpi=170); fig.savefig(output / "target-geometry.svg"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    names = [item["title"].replace("Grand Theft Auto V Enhanced", "GTA V Enhanced").replace("Counter-Strike: Source", "Counter-Strike:\nSource").replace("Dyson Sphere Program", "Dyson Sphere\nProgram") for item in metadata["comparison_games"]]
    values = [item["matched_pair_cosines"] for item in metadata["comparison_games"]]
    parts = axes[0].violinplot(values, positions=np.arange(len(names)), showmedians=True, showextrema=False)
    for body in parts["bodies"]: body.set_facecolor("#217b70"); body.set_alpha(.65)
    axes[0].set(xticks=np.arange(len(names)), xticklabels=names, ylabel="Within-game pairwise cosine", title=f"Matched review counts (n={metadata['matched_count']} per game)")
    axes[0].tick_params(axis="x", labelrotation=25)
    dims = [item["matched"]["centered_pca"]["participation_ratio"] for item in metadata["comparison_games"]]
    axes[1].bar(np.arange(len(names)), dims, color=["#bd4e39"]+["#217b70"]*(len(names)-1))
    axes[1].set(xticks=np.arange(len(names)), xticklabels=names, ylabel="Centered participation-ratio dimension", title="Effective dimension after removing the mean")
    axes[1].tick_params(axis="x", labelrotation=25)
    fig.savefig(output / "comparison-games.png", dpi=170); fig.savefig(output / "comparison-games.svg"); plt.close(fig)
    return matplotlib.__version__


def build_analysis(args):
    root = args.input.expanduser().resolve(strict=True)
    source = json.loads((root / "manifest.json").read_text())
    if source.get("status") != "complete" or source.get("kind") != "local_cluster_mixtures":
        raise ValueError("Expected a complete local cluster run")
    cohort_path = pool.input_path(root, source["cohort"]["file"])
    if sha256_file(cohort_path) != source["cohort"]["file_sha256"]: raise ValueError("Cohort checksum mismatch")
    frozen = json.loads(cohort_path.read_text())
    records = {game["appid"]: game for game in source["games"]}
    references = {game["appid"]: game for game in frozen["games"]}
    appids = [args.target_appid] + sorted(set(args.compare_appid or []) - {args.target_appid})
    if not set(appids) <= records.keys(): raise ValueError("All selected app IDs must belong to the cached cohort")
    matched_count = min(args.matched_reviews, min(records[appid]["review_count"] for appid in appids))
    if matched_count < 3: raise ValueError("At least three reviews per game are needed")
    db = (args.db or Path(frozen["source"]["path"])).expanduser().resolve(strict=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else root / "geometry" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"format_version": 1, "kind": "embedding_geometry", "status": "running", "started_at": utc_now(),
                "input": {"directory": str(root), "manifest_sha256": sha256_file(root/"manifest.json"), "cohort_sha256": sha256_file(cohort_path)},
                "configuration": {"target_appid": args.target_appid, "appids": appids, "seed": args.seed,
                                  "matched_reviews_per_game": matched_count, "null_repeats": args.null_repeats,
                                  "precision": "Unit-normalized cached float32 reviews; float64 diagnostics"},
                "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                             "implementation_sha256": {name: sha256_file(ROOT/name) for name in ("geometry_analysis.py", "cluster_diagnostics.py", "neighbors.py")}}}
    write_manifest(output, manifest)
    try:
        rng = np.random.default_rng(args.seed)
        games, target_arrays, target_metadata, target_labels, other_vectors = [], None, None, None, []
        with contextlib.closing(sqlite_helpers.create_connection(db, args.immutable)) as conn:
            manifest["evidence_database"] = sqlite_helpers.snapshot_metadata(conn, db, args.immutable)
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for appid in appids:
                record = records[appid]
                ids, vectors = load_reviews(root, record, references[appid])
                _, proposed, _ = load_partition(root, record["cuts"]["2"], ids, 2)
                text_rows = {review_id: (text or "", raw) for review_id, text, raw in conn.execute("SELECT recommendationid,review,datajson FROM appreviews WHERE appid=?", (appid,))}
                if not set(map(int, ids)) <= text_rows.keys(): raise ValueError(f"App {appid}: frozen review text missing")
                lengths = np.asarray([len(text_rows[int(review_id)][0]) for review_id in ids], dtype=np.int64)
                voted_up = []
                for review_id in ids:
                    try: value = json.loads(text_rows[int(review_id)][1] or "{}").get("voted_up")
                    except (ValueError, AttributeError): value = None
                    voted_up.append(value if isinstance(value, bool) else None)
                full, arrays = geometry(vectors)
                chosen = np.sort(rng.choice(len(ids), size=matched_count, replace=False))
                matched, matched_arrays = geometry(vectors[chosen])
                by_length = []
                for lower, upper in ((0, 100), (101, 300), (301, 1200), (1201, None)):
                    mask = (lengths >= lower) & (True if upper is None else lengths <= upper)
                    by_length.append({"min_chars": lower, "max_chars": upper, "review_count": int(mask.sum()),
                                      "centroid_cosine": distribution(arrays["centroid_cosine"][mask])})
                item = {"appid": appid, "title": title_for_app(conn, appid, tables), "full": full, "matched": matched,
                        "matched_review_ids": ids[chosen].tolist(), "proposed_two_cluster_sizes": np.bincount(proposed).tolist(),
                        "length": {"characters": distribution(lengths),
                                   "spearman_chars_vs_centroid_distance": correlation(lengths, 1-arrays["centroid_cosine"]),
                                   "absolute_spearman_chars_vs_pc1": None,
                                   "bins": by_length}, "two_cluster_separation": separation(arrays["distances"], proposed)}
                pc1_correlation = correlation(lengths, arrays["pca_coordinates"][:, 0])
                item["length"]["absolute_spearman_chars_vs_pc1"] = abs(pc1_correlation) if pc1_correlation is not None else None
                item["length"]["within_recommendation"] = {}
                for vote in (True, False):
                    mask = np.asarray([value is vote for value in voted_up])
                    item["length"]["within_recommendation"][str(vote)] = {
                        "review_count": int(mask.sum()),
                        "spearman_chars_vs_centroid_distance": correlation(lengths[mask], 1-arrays["centroid_cosine"][mask]),
                    }
                games.append(item)
                pair_values = 1-matched_arrays["distances"][np.triu_indices(matched_count, 1)]
                item["matched_pair_cosines"] = pair_values
                if appid == args.target_appid:
                    target_arrays, target_labels = arrays, proposed
                    target_metadata = {"review_ids": ids.tolist(), "lengths": lengths, "voted_up": voted_up,
                                       "texts": [text_rows[int(review_id)][0] for review_id in ids]}
                else: other_vectors.append(vectors[chosen])
                print(f"Measured geometry for {item['title']} ({len(ids)} reviews)", flush=True)
            snapshot=manifest["evidence_database"]; snapshot["files_after"]=sqlite_helpers.source_files(db)
            snapshot["files_changed_during_run"]=snapshot["files_before"]!=snapshot["files_after"]
            if args.immutable and snapshot["files_changed_during_run"]: raise ValueError("Immutable evidence database changed")
        target = games[0]
        between = np.clip(1-cdist(target_arrays["vectors"], np.vstack(other_vectors), metric="cosine"), -1, 1) if other_vectors else None
        target["different_game_reference_cosine"] = distribution(between.ravel()) if between is not None else None
        target["center_and_renormalize_diagnostic"] = residual_diagnostic(target_arrays["vectors"], target_labels, target_arrays["distances"])
        null_values = [float(silhouette_samples(target_arrays["distances"], rng.permutation(target_labels)).mean()) for _ in range(args.null_repeats)]
        target["size_matched_random_partition_reference"] = {"silhouette": distribution(null_values), "warning": "Reference only, not a significance test: actual labels were selected from the same distances."}
        target["minority_reviews"] = []
        counts = np.bincount(target_labels)
        if len(counts) > 1:
            for index in np.flatnonzero(target_labels == np.argmin(counts)):
                target["minority_reviews"].append({"review_id": target_metadata["review_ids"][index], "characters": int(target_metadata["lengths"][index]),
                                                   "voted_up": target_metadata["voted_up"][index], "text": target_metadata["texts"][index]})
        target["length_matched_minority_checks"] = []
        if len(counts) > 1:
            minority = int(np.argmin(counts))
            for index in np.flatnonzero(target_labels == minority):
                candidates = [other for other in range(len(target_labels)) if target_labels[other] != minority
                              and target_metadata["voted_up"][other] is target_metadata["voted_up"][index]]
                candidates.sort(key=lambda other: (abs(np.log1p(target_metadata["lengths"][other])-np.log1p(target_metadata["lengths"][index])), target_metadata["review_ids"][other]))
                candidates = candidates[:10]
                target["length_matched_minority_checks"].append({
                    "review_id": target_metadata["review_ids"][index], "characters": int(target_metadata["lengths"][index]),
                    "centroid_cosine": float(target_arrays["centroid_cosine"][index]),
                    "comparison": "Up to 10 nearest log-character-length reviews outside the minority with the same recommendation label; descriptive only",
                    "comparison_review_ids": [target_metadata["review_ids"][other] for other in candidates],
                    "comparison_centroid_cosine": distribution(target_arrays["centroid_cosine"][candidates]),
                })
        plot_metadata = {**target_metadata, "comparison_games": games, "matched_count": matched_count}
        manifest["software"]["matplotlib"] = make_plots(output, target["title"], target, target_arrays, plot_metadata, target_labels, other_vectors or None, between)
        for item in games: item.pop("matched_pair_cosines")
        write_json(output/"metrics.json", {"games": games, "limitations": [
            "The selected comparison games are not a random catalog sample; this is not a catalog-wide clusterability assessment.",
            "Pairwise observations share reviews; quantiles are descriptive, not independent-sample confidence intervals.",
            "High cosine or a dominant mean alone does not establish loss of useful within-game variation.",
            "Centered PCA coordinates are a diagnostic projection, not validation of semantic clusters.",
            "Metadata-prefix dominance and review-length causality cannot be identified without input ablations.",
            "The historical embedding recipe is unverified; model provenance is user-declared."]})
        with (output/"target-reviews.csv").open("w", encoding="utf-8", newline="") as file:
            writer=csv.writer(file); writer.writerow(["review_id","characters","voted_up","proposed_cluster","centroid_cosine","pc1","pc2","text_sha256"])
            for index, review_id in enumerate(target_metadata["review_ids"]):
                writer.writerow([review_id,int(target_metadata["lengths"][index]),target_metadata["voted_up"][index],int(target_labels[index]),
                                 float(target_arrays["centroid_cosine"][index]),*target_arrays["pca_coordinates"][index],hashlib.sha256(target_metadata["texts"][index].encode()).hexdigest()])
        np.savez(output/"target-geometry.npz", review_ids=np.asarray(target_metadata["review_ids"], dtype=np.int64), labels=target_labels,
                 cosine_distances=target_arrays["distances"], pca_coordinates=target_arrays["pca_coordinates"],
                 centered_explained_variance=target_arrays["explained_variance"])
        rows="".join(f"<tr><td>{html.escape(g['title'])}</td><td>{g['full']['review_count']}</td><td>{g['full']['pairwise_cosine']['median']:.3f}</td><td>{g['full']['centered_pca']['participation_ratio']:.1f}</td><td>{g['matched']['centered_pca']['participation_ratio']:.1f}</td><td>{format_number(g['length']['spearman_chars_vs_centroid_distance'])}</td></tr>" for g in games)
        highlights=f"<ul><li>Median pairwise cosine: {target['full']['pairwise_cosine']['median']:.3f}; median nearest-neighbor cosine: {target['full']['nearest_neighbor_cosine']['median']:.3f}.</li><li>Shared mean energy: {100*target['full']['shared_mean_energy_fraction']:.1f}%; centered participation-ratio dimension: {target['full']['centered_pca']['participation_ratio']:.1f}. This is an effective dimension, not a topic count.</li><li>{target['full']['centered_pca']['components_for_variance']['90']} centered PCs explain 90% of remaining variance. All {target['full']['review_count']} reviews yield {target['full']['unique_vectors']} distinct cached vectors.</li><li>Review length / distance-from-centroid Spearman correlation: {format_number(target['length']['spearman_chars_vs_centroid_distance'])}. Association does not establish causality.</li></ul>"
        page=f'''<!doctype html><meta charset="utf-8"><title>Review embedding geometry</title><style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1200px;margin:30px auto;padding:0 20px;color:#20383b}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}a{{color:#176b58}}</style><h1>{html.escape(target['title'])}: review embedding geometry</h1><p>Cached vectors and memberships; original cosine geometry and centered variation measured separately. See <a href="metrics.json">complete metrics</a> and <a href="target-reviews.csv">per-review measurements</a>.</p>{highlights}<img src="target-geometry.png" alt="Within/between-game similarities, length association, centered PCA and variance spectrum"><table><tr><th>Game</th><th>Reviews</th><th>Median within cosine</th><th>Full centered effective dimension</th><th>Matched-{matched_count} dimension</th><th>Length/distance Spearman ρ</th></tr>{rows}</table><img src="comparison-games.png" alt="Matched-size comparisons with other games"><p>Effective dimension is the participation ratio of the centered covariance spectrum. Its sample maximum is min(number of reviews − 1, embedding width). Matched counts help separate sample size from geometry. Neither high cosine nor high silhouette proves useful semantic clusters. Removing a mean and re-normalizing changes cosine geometry; that ablation is diagnostic only. Original embedding-time text and the exact input recipe remain unverified.</p>'''
        (output/"index.html").write_text(page, encoding="utf-8")
        filenames=("metrics.json","target-reviews.csv","target-geometry.npz","target-geometry.png","target-geometry.svg","comparison-games.png","comparison-games.svg","index.html")
        manifest["files"]={name:sha256_file(output/name) for name in filenames}
        manifest["status"]="complete"
    except BaseException as exc:
        manifest["status"]="failed"; manifest["error"]=f"{type(exc).__name__}: {exc}"; raise
    finally:
        manifest["finished_at"]=utc_now(); write_manifest(output,manifest)
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--target-appid",type=positive_int,required=True)
    parser.add_argument("--compare-appid",type=positive_int,action="append")
    parser.add_argument("--matched-reviews",type=positive_int,default=100)
    parser.add_argument("--null-repeats",type=positive_int,default=100)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--db",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--immutable",action="store_true")
    try: output=build_analysis(parser.parse_args(argv))
    except (OSError,ValueError,KeyError,sqlite3.Error) as exc:
        print(f"Geometry analysis failed: {exc}",file=sys.stderr); return 1
    print(f"Geometry analysis saved to {output/'index.html'}"); return 0


if __name__=="__main__":
    sys.exit(main())
