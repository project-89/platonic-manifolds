"""Unfitted residual geometry and orthonormal cross-covariance projections."""
import re

import numpy as np
from scipy import sparse
from scipy.linalg import svd, eigh

from experiments.molecular_2d_matrix.views import unit

RANKS = (8,16,32,64,128,256)
PRIMARY = 32


def ucenter(g):
    a = np.array(g,dtype=float,copy=True)
    np.fill_diagonal(a,0.)
    n = len(a)
    b = a.sum(1)/(n-2)
    a -= b[:,None] + b[None,:] - b.sum()/(n-1)
    np.fill_diagonal(a,0.)
    return a


def half(g):
    return g[np.triu_indices(len(g),1)]


def normalized(g):
    # Each unordered pair enters once. Inner products equal full-Gram CKA.
    v = half(ucenter(g))
    n = np.linalg.norm(v)
    if n<1e-12:
        raise ValueError("Degenerate Gram")
    return v/n


def cosine_gram(seqs):
    vocab, rows, cols = {}, [], []
    for i,seq in enumerate(seqs):
        for key in seq:
            rows.append(i)
            cols.append(vocab.setdefault(key,len(vocab)))
    x = sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(i+1,len(vocab)))
    g = (x@x.T).toarray()
    scale = np.sqrt(np.maximum(np.diag(g),1))
    return g/scale[:,None]/scale[None,:]


def nuisances(counts, texts, lengths):
    texts = [s.lower() for s in texts]
    grams = [(counts@counts.T).toarray(),
             cosine_gram([[s[j:j+3] for j in range(len(s)-2)] for s in texts]),
             cosine_gram([[w[:5] for w in re.findall('[a-z]+',s)] for s in texts])]
    for x in (lengths, [len(re.findall(r'[.!?](?:\s|$)',s)) for s in texts]):
        z = np.log1p(x)
        grams.append(np.exp(-abs(z[:,None]-z[None,:])))
    first = [" ".join(s.removeprefix("the molecule ").split()[:3]) for s in texts]
    grams.append(np.equal.outer(first,first))
    return np.column_stack([half(ucenter(g)) for g in grams])


def span(matrix):
    scales = np.linalg.norm(matrix,axis=0)
    ok = scales>1e-10
    basis,s,_ = svd(matrix[:,ok]/scales[ok],full_matrices=False)
    return basis[:,s>s[0]*1e-11]


def residual(v,basis):
    return v - basis@(basis.T@v)


def fit(x,y,live,fixed,test,k,shuffle=None):
    """SVD of centered XᵀY. Y can be sparse explicit counts. Return held-out projections."""
    n = len(x)
    if n!=y.shape[0]:
        raise ValueError("Unpaired reference rows")
    mu = x.mean(0,dtype=float)
    nu = np.asarray(y.mean(axis=0,dtype=float)).ravel()
    if shuffle is not None:
        x = x[shuffle]
    # The training product is independent of every query.
    if sparse.issparse(y):
        cross = (y.T @ (x-mu)).T
    else:
        cross = np.zeros((x.shape[1],y.shape[1]))
        for i in range(0,n,4096):
            cross += (x[i:i+4096]-mu).T @ (y[i:i+4096]-nu)
    if cross.shape[1]>2048:
        vals,left = eigh(cross@cross.T, driver="evd")
        s = np.sqrt(np.maximum(0,vals[::-1][:k]))
        left = left[:,::-1][:,:k]
        right = (cross.T@left)/s
    else:
        left,s,vt = svd(cross,full_matrices=False,lapack_driver="gesdd")
        left,s,right = left[:,:k],s[:k],vt[:k].T
    if len(s)<k or s[-1]<=s[0]*1e-10:
        raise ValueError("Insufficient paired rank")
    for basis in (left,right):
        np.testing.assert_allclose(basis.T@basis,np.eye(k),atol=1e-7,rtol=0.)
    a,b = live-mu,fixed-mu
    if sparse.issparse(test):
        total = np.asarray(test.multiply(test).sum(1)).ravel()-2*(test@nu)+nu@nu
    else:
        total = ((test-nu)**2).sum(1)
    return dict(x=a@left, static=b@left, y=test@right-nu@right,
                ex=(a*a).sum(1), ef=(b*b).sum(1), ey=total, singular=s/n)


def paired(x,y,ex,ey):
    u,v = unit(x),unit(y)
    gx,gy = u@u.T,v@v.T
    a,b = half(ucenter(gx)),half(ucenter(gy))
    gap = half(gx-gy)
    rms = np.sqrt(np.mean(gap**2))
    return dict(cosine=float(np.mean(np.sum(u*v,axis=1))),
                row_rms=float(np.sqrt(np.sum((u-v)**2)/len(x))),
                cka=float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                distortion=float(np.sqrt((a-b)@(a-b)/(a@a+b@b))),
                gap_max=float(abs(gap).max()),gap_rms=float(rms),rms_floor=float(rms/2),
                pr_x=float(len(x)**2/np.sum(gx**2)),pr_y=float(len(y)**2/np.sum(gy**2)),
                energy_x=float(np.sum(x*x)/ex.sum()),energy_y=float(np.sum(y*y)/ey.sum()))


def draws(x,contrasts,strata,seed,reps=1999):
    # Permute intact molecular identities in the unprojected Gram.
    n = len(strata)
    a,b = np.triu_indices(n,1)
    g = np.zeros((n,n))
    g[a,b] = g[b,a] = x
    groups = [np.flatnonzero(strata==s) for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    out = np.empty((reps,contrasts.shape[1]))
    for j in range(reps):
        for group in groups:
            order[group] = rng.permutation(group)
        out[j] = g[order[a],order[b]]@contrasts
    return out


def holm(ps):
    order = np.argsort(ps)
    q = np.empty(len(ps))
    q[order] = np.minimum(1,np.maximum.accumulate(np.asarray(ps)[order]*np.arange(len(ps),0,-1)))
    return q


def isometry_gate(stats):
    return bool(stats["cosine"]>=.9 and stats["distortion"]<=.35 and
                min(stats["pr_x"],stats["pr_y"])>=8 and
                min(stats["energy_x"],stats["energy_y"])>=.05)
