"""Reference-only optimization of molecular difference directions, before language fits."""
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_anchors.bundle import TIER, clean, original
from experiments.molecular_2d_contrasts.prepare import reference_sets
from experiments.molecular_2d_coverage.selection import squared
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_matrix.views import unit

BUDGET = 96
EPS = 1e-10
POLICIES = ("local5","individual","local1","local25","raw5","centered")


def neighbors(x, k):
    d2 = squared(x)[:,None]+squared(x)[None,:]-2*(x @ x.T)
    d2[d2<=EPS] = np.inf
    ix = np.argsort(d2,axis=1,kind="stable")[:,:k]
    if ix.shape[1]!=k or not np.isfinite(np.take_along_axis(d2,ix,axis=1)).all():
        raise ValueError("Insufficient nonzero neighbors")
    return ix


def targets(x, index):
    centered = x-x.mean(0)
    values = {"individual":x,"centered":centered}
    for k in (1,5,25):
        delta = (x[:,None,:]-x[index[:,:k]]).reshape(-1,x.shape[1])
        if k==5:
            values["raw5"] = delta
        values["local"+str(k)] = unit(delta)
    return values


def greedy(x, cov, n):
    residual = x.copy()
    chosen = []
    basis = np.empty((n,x.shape[1]))
    for i in range(n):
        den = squared(residual)
        num = np.einsum("ij,ij->i",residual @ cov,residual)
        gain = np.divide(num,den,out=np.full(len(x),-np.inf),where=den>EPS)
        j = int(gain.argmax())
        if not np.isfinite(gain[j]):
            raise ValueError("Rank exhausted")
        v = residual[j].copy()
        v -= (v @ basis[:i].T) @ basis[:i]
        basis[i] = v/np.linalg.norm(v)
        residual -= np.outer(residual @ basis[i],basis[i])
        chosen.append(j)
    return np.array(chosen)


def gains(x, cov, ix):
    """Delete one row and restore one direction. Compare all row/slot replacements."""
    q, r = np.linalg.qr(x[ix].T)
    u = unit(np.linalg.solve(r,q.T))  # unit direction lost per slot
    v = x-(x@q)@q.T                 # remainder outside all selected rows
    d = x @ u.T                     # new direction before normalization is v_i + d_ij u_j
    loss = np.einsum("ij,ij->i",u@cov,u)
    mv = v@cov
    vv = squared(v)[:,None]
    num = np.einsum("ij,ij->i",mv,v)[:,None] - vv*loss + 2*d*(mv@u.T)
    den = vv+d*d
    score = np.divide(num,den,out=np.full_like(num,-np.inf),where=den>EPS)
    score[ix] = -np.inf
    return score


def objective(x,cov,ix):
    q = np.linalg.qr(x[ix].T)[0]
    return float(np.trace(q.T @ cov @ q))


def optimize(x,cov,n=BUDGET):
    ix = greedy(x,cov,n)
    start = objective(x,cov,ix)
    steps = []
    for j in range(65):
        gain = gains(x,cov,ix)
        row,slot = np.unravel_index(gain.argmax(),gain.shape)
        best = float(gain[row,slot])
        if best<=EPS or j==64:
            break
        steps.append([int(ix[slot]),int(row),best])
        ix[slot] = row
    end = objective(x,cov,ix)
    np.testing.assert_allclose(start+sum(s[2] for s in steps),end,rtol=0,atol=1e-10)
    return ix,dict(start=start,end=end,swaps=steps,remaining=best)


def select(x):
    # The candidate rows are molecules. Only the objective uses pair differences.
    index = neighbors(x,25)
    views = targets(x,index)
    covs = {k:v.T @ v / squared(v).sum() for k,v in views.items()}
    fits,history = {},{}
    for name in POLICIES:
        fits[name],history[name] = optimize(x,covs[name])
    scores = {method:{k:objective(x,cov,ix) for k,cov in covs.items()} for method,ix in fits.items()}
    return fits,dict(traces=history,pool=scores,neighbors=index.tolist())


if __name__=="__main__":
    commit = clean()
    dest = Path(sys.argv[1])
    with np.load(BytesIO(original()["inputs.npz"])) as data:
        x = data["live_x"]
    fits,log = select(x)
    prior = reference_sets()
    # I5B uses n as the unit-pool denominator. Check that the same set is recovered.
    np.testing.assert_array_equal(fits["individual"],prior[0])
    sets = np.vstack([*(fits[k] for k in POLICIES),prior[1:]])
    save(dest,dict(tier=TIER,commit=commit,policies=POLICIES,indices=sets.tolist(),**log))
    print(digest(dest),len(set(sets[0])&set(sets[1])),"shared anchors")
    for k,d in log["pool"].items():
        print(k,d["individual"],d["local5"],len(log["traces"][k]["swaps"]))
