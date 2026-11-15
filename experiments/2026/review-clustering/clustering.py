"""Deterministic local review clusters and frequency-tempered raw-mean mixtures."""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

import neighbors
import pooling


def review_vectors(chunks, offsets):
    pooling.validate_chunks(chunks, offsets)
    return np.asarray([pooling.normalize(chunks[start:end].mean(axis=0, dtype=np.float64),
                                        f"Review index {index}")
                       for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:]))])


def silhouette(distances, labels):
    """Mean cosine silhouette; singletons and coincident samples score zero."""
    groups = np.unique(labels)
    if len(groups) < 2 or len(groups) >= len(labels):
        return 0.0
    within, outside = np.zeros(len(labels)), np.full(len(labels), np.inf)
    sizes = np.bincount(labels)
    for group in groups:
        member = labels == group
        mean_dist = distances[:, member].mean(axis=1)
        within[member] = mean_dist[member] * sizes[group] / max(sizes[group] - 1, 1)
        outside[~member] = np.minimum(outside[~member], mean_dist[~member])
    denominator = np.maximum(within, outside)
    scores = np.divide(outside - within, denominator, out=np.zeros_like(within), where=denominator > 0)
    scores[sizes[labels] == 1] = 0
    return float(scores.mean())


BACKENDS = ("average-linkage", "spherical-kmeans", "ward")


def canonical_labels(labels):
    remap = {label: index for index, label in enumerate(dict.fromkeys(labels.tolist()))}
    return np.asarray([remap[label] for label in labels], dtype=np.int64)


def spherical_kmeans(reviews, k, seeds=range(10), max_iterations=200, gram=None):
    """Exact spherical Lloyd updates; invalid starts are recorded, never balanced."""
    x = neighbors.unit_vectors(reviews)
    if k < 1 or k > len(x):
        raise ValueError("Spherical k must be between 1 and the number of reviews")
    if gram is None:
        gram = 1 - np.clip(squareform(pdist(x, metric="cosine")), 0, 2)
    if gram.shape != (len(x), len(x)) or not np.isfinite(gram).all():
        raise ValueError("Invalid spherical Gram matrix")
    trials, valid = [], []
    for seed in seeds:
        chosen = np.random.default_rng(int(seed)).choice(len(x), k, replace=False)
        labels = np.argmax(gram[:, chosen], axis=1).astype(np.int64)
        trial = {"seed": int(seed), "initial_review_indices": chosen.tolist(), "objective_history": [],
                 "converged": False, "status": "iteration_limit", "iterations": 0}
        prior = -np.inf
        for iteration in range(max_iterations):
            trial["iterations"] = iteration + 1
            if len(np.unique(labels)) != k:
                trial["status"] = "empty_cluster"
                break
            cross = np.column_stack([gram[:, labels == group].sum(axis=1) for group in range(k)])
            norms = np.sqrt(np.maximum([cross[labels == group, group].sum() for group in range(k)], 0))
            if np.any(norms <= 1e-12):
                trial["status"] = "zero_cluster_direction"
                break
            objective = float(norms.sum())
            if objective < prior - 1e-8:
                raise ValueError("Spherical objective decreased beyond numerical tolerance")
            trial["objective_history"].append(objective)
            next_labels = np.argmax(cross / norms[None, :], axis=1).astype(np.int64)
            if np.array_equal(next_labels, labels):
                trial.update({"converged": True, "status": "converged", "objective": objective,
                              "counts": np.bincount(labels, minlength=k).tolist()})
                valid.append((objective, len(trials), canonical_labels(labels)))
                break
            prior, labels = objective, next_labels
        trials.append(trial)
    metadata = {"algorithm": "spherical-kmeans", "initialization": "Uniform distinct review indices",
                "empty_cluster_policy": "Discard restart; never force balance or drop reviews",
                "max_iterations": max_iterations, "restarts": trials, "converged_starts": len(valid)}
    if not valid:
        metadata["selected_seed"] = None
        return None, metadata, np.empty((0, len(x)), dtype=np.int64)
    objective, selected, labels = max(valid, key=lambda item: item[0])
    means = np.asarray([x[labels == group].mean(axis=0) for group in range(k)])
    directions = neighbors.unit_vectors(means)
    scores = np.einsum("ij,kj->ik", x, directions, optimize=False)
    assigned = scores[np.arange(len(x)), labels]
    if np.any(scores.max(axis=1) - assigned > 1e-9) or abs(assigned.sum() - objective) > 1e-7:
        raise ValueError("Selected spherical result differs from direct original-space assignments/objective")
    metadata.update({"selected_seed": trials[selected]["seed"], "selected_restart": selected,
                     "objective": objective, "direct_objective": float(assigned.sum()), "direct_assignment_verified": True})
    return labels, metadata, np.asarray([item[2] for item in valid], dtype=np.int64)


def assignment_margins(reviews, labels):
    means = np.asarray([reviews[labels == group].mean(axis=0) for group in range(int(labels.max()) + 1)])
    if len(means) < 2 or np.any(np.linalg.norm(means, axis=1) <= 1e-12):
        return None
    scores = np.einsum("ij,kj->ik", reviews, neighbors.unit_vectors(means), optimize=False)
    assigned = scores[np.arange(len(labels)), labels].copy()
    scores[np.arange(len(labels)), labels] = -np.inf
    return assigned - scores.max(axis=1)


def cluster_grid(reviews, ks, min_reviews=50, min_cluster_size=3, min_silhouette=0.05,
                 backend="average-linkage", seeds=range(10), max_iterations=200):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown clustering backend: {backend}")
    n = len(reviews)
    tree, distances = None, None
    if n >= min_reviews and any(n >= k * min_cluster_size for k in ks):
        condensed = np.clip(pdist(reviews, metric="cosine"), 0, 2)
        if not np.isfinite(condensed).all():
            raise ValueError("Non-finite pairwise review distances")
        if condensed.size and condensed.max() > 1e-12:
            distances = squareform(condensed)
            if backend != "spherical-kmeans":
                tree = linkage(pdist(reviews, metric="euclidean") if backend == "ward" else condensed,
                               method="ward" if backend == "ward" else "average", optimal_ordering=False)
    results = {}
    for k in ks:
        proposed = np.zeros(n, dtype=np.int64)
        score = None
        optimization, restart_labels, available = None, np.empty((0, n), dtype=np.int64), False
        if n < min_reviews:
            reason = "sparse_reviews"
        elif n < k * min_cluster_size:
            reason = "insufficient_reviews_for_cut"
        elif distances is None:
            reason = "coincident_reviews"
        else:
            if backend == "spherical-kmeans":
                labels, optimization, restart_labels = spherical_kmeans(reviews, k, seeds, max_iterations, 1-distances)
                available = labels is not None
                if available:
                    proposed = labels
            else:
                proposed = canonical_labels(cut_tree(tree, n_clusters=[k]).reshape(-1).astype(np.int64))
                available = True
            if not available:
                reason = "no_converged_restart"
            else:
                score = silhouette(distances, proposed)
                reason = "small_cluster" if np.bincount(proposed).min() < min_cluster_size else (
                    "weak_separation" if score < min_silhouette else None)
        results[k] = {"labels": proposed if reason is None else np.zeros(n, dtype=np.int64),
                      "proposed_labels": proposed, "silhouette": score, "fallback_reason": reason,
                      "proposal_available": available, "optimization": optimization, "restart_labels": restart_labels}
    return results, tree


def cluster_statistics(reviews, labels, review_ids, representative_count=3):
    counts = np.bincount(labels).astype(np.int64)
    if np.any(counts == 0):
        raise ValueError("Cluster labels must be contiguous with no empty clusters")
    means = np.asarray([reviews[labels == label].mean(axis=0) for label in range(len(counts))])
    # Mean squared Euclidean distance from unit review vectors to their RAW mean.
    dispersion = np.asarray([np.square(reviews[labels == label] - means[label]).sum(axis=1).mean()
                             for label in range(len(counts))])
    clusters = []
    for label, count in enumerate(counts):
        indices = np.flatnonzero(labels == label)
        norm = np.linalg.norm(means[label])
        scores = neighbors.cosine_scores(reviews[indices], means[label] / norm) if norm > 0 else np.zeros(len(indices))
        order = np.lexsort((np.asarray(review_ids)[indices], -scores))[:representative_count]
        clusters.append({"cluster": label, "count": int(count), "share": float(count / len(labels)),
                         "dispersion": float(dispersion[label]), "mean_norm": float(norm),
                         "representative_review_ids": [int(review_ids[indices[index]]) for index in order]})
    return means, counts, dispersion, clusters


def mixture(means, counts, alpha):
    # Centroids deliberately remain unnormalized: alpha=1 reconstructs review pooling.
    weighted = np.einsum("i,ij->j", np.power(counts.astype(np.float64), alpha), means, optimize=False)
    return pooling.normalize(weighted, f"Cluster mixture alpha={alpha}").astype(np.float32)


def method_name(k, alpha, backend=None):
    prefix = "local" if backend is None else "local_" + backend.replace("-", "_")
    return f"{prefix}_k{k}_a{format(alpha, 'g').replace('.', 'p')}"
