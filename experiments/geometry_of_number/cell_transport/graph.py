"""Inputs for the transport assay. Only a scrambled binary graph is supplied."""
import numpy as np
from scipy.sparse.csgraph import shortest_path
from ..cell_reference.cell import adjacency
from ..cell_selection.flow import require,unit

SEEDS = tuple(range(714210,714226))
# All signs are central quaternion transports. Strengths are always nonnegative.
CASES = ("plain","positive","flat","scramble","mirror")
DENSE = ("complete","complement","permuted")
ARMS = ("shared","local","frozen")


def antipodes(a):
    distances = shortest_path(a, directed=False, unweighted=True)
    require(np.isfinite(distances).all(), "connected")
    far = distances==distances.max(axis=1,keepdims=True)
    require(np.all(far.sum(axis=1)==1), "unique antipode")
    p = far.argmax(axis=1)
    require(np.array_equal(p[p],np.arange(len(p))) and
            np.array_equal(a[np.ix_(p,p)],a), "involutive automorphism")
    return p


def build(a):
    p = antipodes(a)
    n = len(a)
    cross = a[:,p]
    full = a+cross
    require(not (a*cross).any() and not full.diagonal().any(), "distinct orbits")
    rep = np.minimum(np.arange(n),p)
    h = np.where(rep==np.arange(n), 1, -1)
    flat = full*np.outer(h,h)
    rng = np.random.default_rng(714202)
    raw = np.triu(rng.choice([-1,1],size=(n,n)),1)
    scramble = flat*(raw+raw.T)[np.ix_(rep,rep)]
    mirror = a-cross
    for s in (flat,scramble,mirror):
        require(np.array_equal(abs(s),full) and np.array_equal(s.T,s)
                and np.all(s.sum(1)==0) and np.array_equal(s[:,p],-s),"matched signed degree")
    return dict(plain=a,positive=full,flat=flat,scramble=scramble,mirror=mirror,p=p)


def inputs():
    order = np.random.default_rng(714200).permutation(120)
    net = build(adjacency()[np.ix_(order,order)])
    off = np.ones((120,120),dtype=np.int64)-np.eye(120,dtype=np.int64)
    perm = np.random.default_rng(714205).permutation(120)
    net.update(complete=-off,complement=net["plain"]-off,
               permuted=net["plain"][np.ix_(perm,perm)]-off,perm=perm)
    q0 = np.stack([unit(np.random.default_rng(s).normal(size=(120,4))) for s in SEEDS])
    return dict(**net,order=order,q0=q0)


def cases():
    for graph in CASES+DENSE:
        for arm in ARMS:
            if graph in DENSE and arm=="local":
                continue
            yield graph,arm
