"""Exact cosine rankings and rank comparisons for a fixed candidate cohort."""

import numpy as np


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError("Vectors must be a finite nonempty (games, dimensions) array")
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Cosine neighbors require nonzero vectors")
    return values / norms[:, None]


def exact_neighbors(appids: np.ndarray, vectors: np.ndarray, anchors: list) -> dict:
    """Return full ranks, excluding self; ties break by ascending app ID."""
    if (appids.ndim != 1 or appids.dtype != np.int64 or len(appids) != len(vectors)
            or np.any(appids <= 0) or np.any(np.diff(appids) <= 0)):
        raise ValueError("Candidate app IDs must be sorted unique positive int64 IDs matching vector rows")
    values = unit_vectors(vectors)
    result = {}
    for anchor in anchors:
        index = int(np.searchsorted(appids, anchor))
        if index == len(appids) or int(appids[index]) != anchor:
            raise ValueError(f"Anchor {anchor} is outside the candidate cohort")
        scores = cosine_scores(values, values[index])
        order = np.lexsort((appids, -scores))
        result[anchor] = [
            {"appid": int(appids[row]), "rank": rank, "cosine": float(scores[row])}
            for rank, row in enumerate((row for row in order if row != index), 1)
        ]
    return result


def cosine_scores(unit_rows: np.ndarray, unit_query: np.ndarray) -> np.ndarray:
    # Direct row dot products avoid platform BLAS floating-point flag warnings.
    scores = np.einsum("ij,j->i", unit_rows, unit_query, optimize=False)
    if not np.isfinite(scores).all():
        raise ValueError("Cosine computation produced non-finite scores")
    return np.clip(scores, -1, 1)


def compare_rankings(reference: list, current: list, k: int) -> dict:
    before = {row["appid"]: row["rank"] for row in reference}
    after = {row["appid"]: row["rank"] for row in current}
    if before.keys() != after.keys():
        raise ValueError("Neighbor comparisons require identical candidate games")
    left = {row["appid"] for row in reference[:k]}
    right = {row["appid"] for row in current[:k]}
    size = len(left)
    by_id = {row["appid"]: row for row in current}
    return {
        "k": k, "effective_k": size, "overlap_count": len(left & right),
        "overlap_fraction": len(left & right) / size if size else 1.0,
        "added": [row["appid"] for row in current[:k] if row["appid"] not in left],
        "removed": [row["appid"] for row in reference[:k] if row["appid"] not in right],
        "removed_rows": [{**by_id[row["appid"]], "reference_rank": row["rank"],
                          "rank_change": row["rank"] - after[row["appid"]]}
                         for row in reference[:k] if row["appid"] not in right],
        # Positive means a game moved closer to the top of the current method.
        "rows": [{**row, "reference_rank": before[row["appid"]],
                  "rank_change": before[row["appid"]] - row["rank"]}
                 for row in current[:k]],
    }
