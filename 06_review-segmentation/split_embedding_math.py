"""Source-aware pooling and exact bounded multi-vector game comparisons."""
import numpy as np


def unit(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim not in (1, 2) or not values.size:
        raise ValueError('Nonempty vector or row matrix required')
    norms = np.sqrt(np.einsum('...d,...d->...', values, values, optimize=False))
    if not np.isfinite(values).all() or np.any(norms <= 0):
        raise ValueError('Cannot normalize zero or non-finite vectors')
    return values / np.expand_dims(norms, -1)


def cosine(a, b):
    return np.clip(np.einsum('id,jd->ij', unit(a), unit(b), optimize=False), -1, 1)


def weights(tokens, kind):
    if kind not in ('equal', 'tokens'):
        raise ValueError('Unknown weight policy')
    values = np.ones(len(tokens), dtype=float) if kind == 'equal' else np.asarray(tokens, dtype=float)
    if not len(values) or not np.isfinite(values).all() or np.any(values < 0) or values.sum() <= 0:
        raise ValueError('Positive finite source weight required')
    return values / values.sum()


def review_mean(vectors, tokens, kind):
    vectors = unit(vectors)
    mean = np.einsum('i,id->d', weights(tokens, kind), vectors, optimize=False)
    return unit(mean), float(np.sqrt(np.einsum('d,d->', mean, mean)))


def game_mean(reviews, token_counts, mode, whole_tokens=None):
    """Return normalized vector and nominal source shares at the pooling stage."""
    if not reviews or len(reviews) != len(token_counts):
        raise ValueError('Matched nonempty source reviews required')
    if mode in ('review_equal', 'review_tokens'):
        kind = 'tokens' if mode == 'review_tokens' else 'equal'
        vectors = np.stack([review_mean(v, t, kind)[0] for v, t in zip(reviews, token_counts)])
        shares = weights(whole_tokens if whole_tokens is not None else np.ones(len(reviews)), 'tokens')
        return unit(np.einsum('i,id->d', shares, vectors, optimize=False)), shares
    if mode not in ('flat_equal', 'flat_tokens'):
        raise ValueError('Unknown pooling mode')
    kind = 'tokens' if mode == 'flat_tokens' else 'equal'
    vectors = unit(np.concatenate(reviews))
    flat_weights = weights(np.concatenate(token_counts), kind)
    offsets = np.r_[0, np.cumsum([len(v) for v in reviews])]
    shares = np.asarray([flat_weights[a:b].sum() for a, b in zip(offsets[:-1], offsets[1:])])
    return unit(np.einsum('i,id->d', flat_weights, vectors, optimize=False)), shares


def balanced_mixture(reviews, token_counts):
    """Every source review has mass 1/N; divide its mass by section text tokens."""
    if not reviews:
        raise ValueError('No source reviews')
    values = unit(np.concatenate(reviews))
    mass = np.concatenate([weights(t, 'tokens') / len(reviews) for t in token_counts])
    if len(values) != len(mass) or not np.isclose(mass.sum(), 1):
        raise ValueError('Source-balanced mixture mass differs')
    return values, mass


def maxsim(a, wa, b, wb):
    scores = cosine(a, b)
    return float((np.einsum('i,i->', wa, scores.max(axis=1)) + np.einsum('i,i->', wb, scores.max(axis=0))) / 2)


def transport(a, wa, b, wb):
    """Maximum cosine alignment with both source-balanced marginals enforced."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    scores = cosine(a, b)
    n, m = scores.shape
    variables = np.arange(n * m)
    row_constraints = np.repeat(np.arange(n), m)
    column_constraints = n + np.tile(np.arange(m), n)
    matrix = coo_matrix((np.ones(2 * n * m), (np.r_[row_constraints, column_constraints], np.r_[variables, variables])), shape=(n + m, n * m)).tocsr()
    result = linprog(-scores.ravel(), A_eq=matrix, b_eq=np.r_[wa, wb], bounds=(0, None), method='highs',
                     options={'primal_feasibility_tolerance': 1e-8, 'dual_feasibility_tolerance': 1e-8})
    if not result.success:
        raise ValueError('Balanced alignment failed: ' + result.message)
    flow = result.x.reshape(n, m)
    error = max(float(np.max(np.abs(flow.sum(axis=1) - wa))), float(np.max(np.abs(flow.sum(axis=0) - wb))))
    if error > 1e-7 or flow.min() < -1e-9:
        raise ValueError('Alignment lost source mass')
    return float(np.einsum('ij,ij->', flow, scores, optimize=False)), flow, error


def ranking(matrix, ids, index):
    order = sorted((j for j in range(len(ids)) if j != index), key=lambda j: (-matrix[index, j], ids[j]))
    return [{'appid': int(ids[j]), 'rank': rank, 'score': float(matrix[index, j])} for rank, j in enumerate(order, 1)]
