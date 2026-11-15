"""Matched whole-review resampling and transport over precomputed cosines."""
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from split_embedding_math import unit, cosine


@lru_cache(maxsize=64)
def constraints(n, m):
    variables = np.arange(n * m)
    return coo_matrix((np.ones(2*n*m),
        (np.r_[np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)], np.tile(variables, 2))),
        shape=(n+m, n*m)).tocsr()


def alignment(scores, wa, wb):
    scores = np.asarray(scores, dtype=float); wa = np.asarray(wa, dtype=float); wb = np.asarray(wb, dtype=float)
    if scores.shape != (len(wa), len(wb)) or not np.isfinite(scores).all(): raise ValueError('Invalid scores')
    if any(not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1, atol=1e-10, rtol=0) for w in (wa, wb)):
        raise ValueError('Unit positive marginals required')
    ia = np.flatnonzero(wa); ib = np.flatnonzero(wb); small = scores[np.ix_(ia, ib)]
    n, m = small.shape
    result = linprog(-small.ravel(), A_eq=constraints(n, m), b_eq=np.r_[wa[ia], wb[ib]], bounds=(0, None),
        method='highs', options={'primal_feasibility_tolerance': 1e-8, 'dual_feasibility_tolerance': 1e-8})
    if not result.success: raise ValueError(result.message)
    flow = np.zeros_like(scores); flow[np.ix_(ia, ib)] = result.x.reshape(n, m)
    error = max(np.max(np.abs(flow.sum(1)-wa)), np.max(np.abs(flow.sum(0)-wb)))
    if error > 1e-7 or flow.min() < -1e-9: raise ValueError('Transport lost source mass')
    return float(np.einsum('ij,ij->', flow, scores, optimize=False)), flow, float(error)


def source_mass(owners, tokens, draw):
    """Multiplicity applies to a whole review and all its sections together."""
    if not draw: raise ValueError('Empty draw')
    counts = Counter(draw); totals = {}
    for owner, t in zip(owners, tokens): totals[owner] = totals.get(owner, 0) + t
    if not set(draw) <= set(totals) or any(t <= 0 for t in totals.values()): raise ValueError('Unknown or empty source')
    return np.asarray([counts[o] / len(draw) * t / totals[o] for o, t in zip(owners, tokens)])


def centroid(review_vectors, ids, draw):
    counts = Counter(draw)
    w = np.asarray([counts[c] / len(draw) for c in ids])
    if not np.isclose(w.sum(), 1): raise ValueError('Unknown sampled review')
    return unit(np.einsum('i,id->d', w, review_vectors, optimize=False))


def summary(values):
    a = np.asarray(values, dtype=float)
    return {'median': float(np.median(a)), 'mean': float(np.mean(a)),
            'q10': float(np.quantile(a, .1)), 'q90': float(np.quantile(a, .9)), 'min': float(a.min()), 'max': float(a.max())}


def top_indices(matrix, i, k=5):
    return sorted((j for j in range(len(matrix)) if j != i), key=lambda j: (-matrix[i,j], j))[:k]
