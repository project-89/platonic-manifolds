"""The 600-cell and an independent, exact readout for its golden subspace."""
from itertools import permutations, product

import numpy as np


def vertices():
    """Return integer coefficient matrices X,Y for the radius-two vertices X + φY."""
    rows = []
    signs = (-1, 1)
    for i, sign in product(range(4), signs):
        rows.append(tuple((2 * sign * (i == j), 0) for j in range(4)))
    for row in product(signs, repeat=4):
        rows.append(tuple((s, 0) for s in row))
    for p in permutations(range(4)):
        if sum(a > b for i, a in enumerate(p) for b in p[i + 1:]) % 2:
            continue
        for s, t, u in product(signs, repeat=3):
            v = ((0, s), (t, 0), (-u, u), (0, 0))
            rows.append(tuple(v[j] for j in p))
    x, y = np.asarray(rows, dtype=np.int64).transpose(2, 0, 1)
    return x, y


def _gram():
    x, y = vertices()
    # φ² = 1 + φ
    return x @ x.T + y @ y.T, x @ y.T + y @ x.T + y @ y.T


def adjacency():
    """Binary graph. An edge has dot product 2φ on the radius-two sphere."""
    g, h = _gram()
    return ((g == 0) & (h == 2)).astype(np.int64)


def projector():
    """Integer numerator and denominator of the orthogonal projector onto W."""
    g, h = _gram()
    return 2 * g + h, 120
