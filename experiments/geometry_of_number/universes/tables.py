"""Full ordered product tables for R-U1. The shared ID map is an audit key."""

import numpy as np

from ..living.worlds import incidence as _incidence


NAMES = ("xor", "trade", "cyclic", "broken")


def make(n, seed):
    """Return four tables indexed by anonymous ID and the standard-label → ID map."""
    if n not in (8, 16):
        raise ValueError("R-U1 uses orders 8 and 16")
    labels = np.arange(n, dtype=np.int64)
    xor = labels[:, None] ^ labels
    cyclic = (labels[:, None] + labels) % n

    # Swap both values of a 2 by 2 Latin subsquare and its transpose.
    trade = xor.copy()
    a, b, d = 1, 2, 4
    rows, cols = [a, a ^ d], [b, b ^ d]
    trade[np.ix_(rows, cols)] ^= d
    trade[np.ix_(cols, rows)] ^= d

    # Exchange two products and their reversals. Only rows/columns 2 and 4
    # lose the permutation property. Neither output equals either operand.
    broken = xor.copy()
    broken[1, 2] = broken[2, 1] = xor[1, 4]
    broken[1, 4] = broken[4, 1] = xor[1, 2]

    ids = np.random.default_rng(seed).permutation(labels)
    world = {"ids": ids}
    for name, table in zip(NAMES, (xor, trade, cyclic, broken)):
        anonymous = np.empty_like(table)
        anonymous[np.ix_(ids, ids)] = ids[table]
        world[name] = anonymous
    return world


def incidence(table):
    """Return e_i + e_j − e_table[i,j] in row i*n+j, retaining both orders."""
    n = len(table)
    if table.shape != (n, n):
        raise ValueError("Expected a square product table")
    i, j = np.indices((n, n))
    return _incidence(n, np.column_stack((i.ravel(), j.ravel(), table.ravel())))


def summarize(world):
    """Report exhaustive diagnostics on the anonymous tables, indexed by name."""
    n = len(world["ids"])
    neutral = int(world["ids"][0])
    labels = np.arange(n)
    i, j, k = np.ogrid[:n, :n, :n]
    target = 3 * n * np.eye(n) - 2
    result = {}
    for name in sorted(world.keys() - {"ids"}):
        t = world[name]
        rows = int(np.any(np.sort(t, axis=1) != labels, axis=1).sum())
        cols = int(np.any(np.sort(t, axis=0) != labels[:, None], axis=0).sum())
        identity = np.array_equal(t[neutral], labels) and np.array_equal(t[:, neutral], labels)
        failures = t[t[i, j], k] != t[i, t[j, k]]
        matches = (t == labels[:, None]) | (t == labels)
        nonunit = (labels[:, None] != neutral) & (labels != neutral)
        B = incidence(t)
        result[name] = dict(
            n=n,
            ordered_pairs=n**2,
            output_counts=np.bincount(t.ravel(), minlength=n).tolist(),
            identity=neutral if identity else None,
            diagonal=t.diagonal().tolist(),
            diagonal_identity_count=int(np.count_nonzero(t.diagonal() == neutral)),
            latin=rows == cols == 0,
            nonlatin_rows=rows,
            nonlatin_columns=cols,
            commutative=np.array_equal(t, t.T),
            associativity_failures=int(np.count_nonzero(failures)),
            undo_failures=int(np.count_nonzero(t[labels[:, None],t] != labels)),
            nonidentity_operand_matches=int(np.count_nonzero(nonunit & matches)),
            changes_from_xor=int(np.count_nonzero(t != world["xor"])),
            gram_max_abs=float(np.max(np.abs(B.T @ B - target))),
        )
    return result


# Held out of development dynamics. Add exchanges that were not simulated on the fixtures.
EXTENDED = NAMES + ("two", "closed")


def assessment(n, seed):
    world = make(n, seed)
    ids = world["ids"]
    base = world["trade"].copy()
    # A×B is already exchanged. Add A×C, then B×C, with transposes.
    for label, left in (("two", 1), ("closed", 2)):
        ii, jj = ids[[left, left^4]], ids[[3, 7]]
        base[np.ix_(ii,jj)] = base[np.ix_(ii,jj[::-1])]
        base[np.ix_(jj,ii)] = base[np.ix_(ii,jj)].T
        world[label] = base.copy()
    return world
