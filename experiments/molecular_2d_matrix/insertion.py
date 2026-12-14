"""Exact local quadratic solve on the anchor span and eight live CLR updates."""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.special import i0e, i1e

from .graph import K, SIZES, TASKS, operators


def indices(bounds, n, name):
    if name == "iupac_train":
        return np.arange(n)
    return np.arange(*bounds[name]) - SIZES[-1] + n


def diagonalize(z, gamma):
    n = len(z)
    # Accumulate the small covariance in double precision before eigendecomposition.
    b = np.zeros((z.shape[1], z.shape[1]))
    for i in range(0,n,4096):
        a = z[i:i+4096].astype(float)
        b += a.T @ a
    vals, u = eigh(b, driver="evd")
    keep = vals > vals[-1]*1e-12
    eigen = gamma/n * vals[keep]
    return np.ascontiguousarray(z @ u[:,keep].astype("f")), eigen


def embed(z, j, w, eigen, ops):
    k = csr_matrix((w.ravel(), j.ravel(), np.arange(len(j)+1)*K), shape=(len(j), len(z)))
    return ops.insert(eigen, ops.apply(k,z))


def settle(z, j, weights, eigen, ops, steps=8):
    base = embed(z, j, weights, eigen, ops)
    current = base
    w = weights.copy()
    for _ in range(steps):
        c = np.empty(w.shape)
        for i in range(0,len(w),256):
            rows = slice(i,i+256)
            c[rows] = np.einsum("id,ikd->ik", current[rows], z[j[rows]])
        w += (c*i1e(w)/i0e(w)-2*w/K)/steps
        current = embed(z, j, w, eigen, ops)
    motion = np.linalg.norm(weights-w)/np.linalg.norm(weights)
    if not np.isfinite(w).all() or np.min(w)<=0 or not motion>0:
        raise ValueError("Invalid CLR trajectory")
    return current, base, float(motion)


def representations(z, gamma, j, weights, bounds, ops):
    n = len(z)
    anchors, eigen = diagonalize(z, gamma)
    _, cross = operators(j,weights,n)
    rows = {}
    for t in TASKS:
        tr = indices(bounds, n, t+"_train")
        te = indices(bounds, n, t+"_test")
        refs = embed(anchors, j[tr], cross[tr], eigen, ops)
        live, frozen, motion = settle(anchors, j[te], cross[te], eigen, ops)
        rows[t] = (refs, live, frozen, motion)
    return rows, len(eigen)
