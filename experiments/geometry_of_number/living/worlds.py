"""Anonymous product tables and static information controls for R-H1."""
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment


def _shuffle(train, rng):
    """Move the fewest labels needed to repair a random output permutation."""
    y = rng.permutation(train[:, 2])
    # Each original slot supplies exactly one label, including repeated labels.
    forbidden = (train[:, None, :] == y[None, :, None]).any(axis=2)
    cost = (y[:, None] != y[None, :]).astype(np.float64)
    cost[forbidden] = np.inf
    _, assignment = linear_sum_assignment(cost)  # raises if no legal assignment
    control = train.copy()
    control[:, 2] = y[assignment]
    if np.any(control[:, 2, None] == train) or not np.array_equal(
        np.sort(control[:, 2]), np.sort(train[:, 2])
    ):
        raise ValueError("Invalid role-matched output shuffle")
    return control


def make_world(caps, seed, n_train, n_test):
    """Audit key indexed by ID, visible facts, held-out facts and shuffled facts.

    Each cap is inclusive. Only the visible training rows and symbol count are
    input to a fit. Copy the partitions to keep their backing storage separate.
    """
    if not caps or min(caps) < 0 or n_train < 1 or n_test < 1:
        raise ValueError("Expected nonnegative caps and nonempty partitions")
    rng = np.random.default_rng(seed)
    box = list(product(*(range(k + 1) for k in caps)))
    key = rng.permutation(np.asarray(box, dtype=np.int64)[1:])  # exclude the unit
    index = {tuple(v): j for j, v in enumerate(key)}
    a, b = np.triu_indices(len(key))
    sums = key[a] + key[b]
    legal = np.all(sums <= caps, axis=1)
    if n_train + n_test > np.count_nonzero(legal):
        raise ValueError("Too few distinct unordered products for this split")
    c = [index[tuple(v)] for v in sums[legal]]
    facts = rng.permutation(np.column_stack((a[legal], b[legal], c)).astype(np.int64))
    used = facts[:n_test + n_train]
    if len(np.unique(np.sort(used[:, :2], axis=1), axis=0)) != len(used):
        raise ValueError("Repeated or reversed operand pair in selected rows")
    test = used[:n_test].copy()
    train = used[n_test:].copy()
    shuffled = _shuffle(train, np.random.default_rng([seed, n_train, n_test, 1]))
    return dict(key=key, train=train, test=test, shuffled=shuffled)


def incidence(n, rows):
    """Signed rows e_a + e_b − e_c. Repeated sites contribute in every role."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 3 or np.any((rows < 0) | (rows >= n)):
        raise ValueError("Expected triples of site IDs in range")
    matrix = np.zeros((len(rows), n), dtype=np.float64)
    np.add.at(matrix, (np.arange(len(rows))[:, None], rows), [1., 1., -1.])
    return matrix


def projector(B):
    """Orthogonal projection onto ker B, nullity, smallest positive eig(BᵀB).

    R-A rank convention, including the missing right vectors for wide tables.
    The zero matrix has no positive eigenvalue and returns a gap of zero.
    """
    B = np.asarray(B, dtype=np.float64)
    if not np.isfinite(B).all():
        raise ValueError("Nonfinite incidence")
    _, s, vh = np.linalg.svd(B, full_matrices=B.shape[0] < B.shape[1])
    if not np.isfinite(s).all() or np.any((s > 1e-10) & (s < 1e-7)):
        raise ValueError("Unresolved singular value")
    rank = int(np.count_nonzero(s >= 1e-7))
    basis = vh[rank:]
    gap = float(s[rank - 1] ** 2) if rank else 0.0
    return basis.T @ basis, len(basis), gap


def role_distances(n, train, pairs):
    """Rank all result IDs by proximity to the local mean role counts.

    For each query sum the operand features and take the five nearest training
    sums (all boundary ties included). Each neighbor votes with its result's
    features. Return Euclidean distances to their mean, smaller is better.
    """
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(train) == 0:
        raise ValueError("Supply training rows and only the query operands")
    slots = np.bincount(train[:, :2].ravel(), minlength=n)
    outputs = np.bincount(train[:, 2], minlength=n)
    features = np.log1p(np.column_stack((slots, outputs)))
    seen = features[train[:, :2]].sum(axis=1)
    queries = features[pairs].sum(axis=1)
    distances = np.linalg.norm(queries[:, None, :] - seen[None, :, :], axis=-1)
    k = min(5, len(train)) - 1
    radius = np.partition(distances, k, axis=1)[:, k]
    votes = distances <= radius[:, None] + 1e-12
    estimate = (votes @ features[train[:, 2]]) / votes.sum(axis=1, keepdims=True)
    return np.linalg.norm(estimate[:, None, :] - features[None, :, :], axis=-1)
