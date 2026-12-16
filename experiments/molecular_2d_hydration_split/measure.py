"""I5N. Refit only the partial polar factors of the archived I5M comparison."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_hydration_balance import measure as previous
from experiments.molecular_2d_hydration_balance.measure import (
    ARMS, EXTRA, TASKS, TIER, clean, digest, save, old)

HERE = previous.HERE.with_name("molecular_2d_hydration_split")
BASE = previous.HERE/"scores"
PIN = "6a6066f0b8db4f30c4bdf8b57946e47730919da45501a3a51c939c53fc9c2e40"
NAMES = [*ARMS,*EXTRA]
DIAGNOSTICS = ("atlas","legacy","qwen","ordinal")
SEED = 891749


def verify():
    receipts = previous.HERE/"receipts.sha256"
    if digest(receipts)!=PIN:
        raise ValueError("I5M input lock")
    for line in receipts.read_text().splitlines():
        key,path = line.split(maxsplit=1)
        if digest(previous.HERE/path)!=key:
            raise ValueError(path)


def which_property(cells):
    """Return the varying axis from the two supplied candidates, regardless of order."""
    h = cells[:,0]//3!=cells[:,1]//3
    m = cells[:,0]%3!=cells[:,1]%3
    if not (h^m).all():
        raise ValueError("Each pair must differ along exactly one axis")
    return np.where(m,"melting","hydration")


def inputs():
    verify()
    body,rows,count,_,words = previous.inputs()
    panels = list(previous.panel_indices(body))
    with np.load(BASE/"setup.npz") as z:
        charts = {k:z[k] for k in (*old.SOURCES,"mass")}
        swaps,cells,pairs,signs = (z[k] for k in ("swaps","cells","pairs","signs"))
    n = swaps.shape[1]
    if count!=2*n or swaps.shape!=(1000,60) or not np.all(swaps[0]==1):
        raise ValueError("Reference setup")
    expected = [np.arange(count).reshape(-1,2),*(ix+count for _,_,ix in panels)]
    np.testing.assert_array_equal(pairs,np.vstack(expected))
    np.testing.assert_array_equal(cells,np.array([r["bands"] for r in rows])[pairs]@[3,1])
    tasks = which_property(cells)
    np.testing.assert_array_equal(tasks[n:],np.concatenate([np.repeat(t,len(p)) for _,t,p in panels]))
    if [int((tasks[:n]==t).sum()) for t in TASKS]!=[28,32]:
        raise ValueError("Unexpected reference assignment")
    return charts,words,swaps,cells,tasks,signs,pairs


def separate(x,y,cells,swaps,tasks):
    """Reuse the I5M solver. PCA, row normalization and candidate vectors are frozen."""
    draws,n = swaps.shape
    margins = np.empty((draws,len(cells)-n))
    routes = np.empty((3,3,len(cells)-n))
    ranks = []
    for task in TASKS:
        ref = np.flatnonzero(tasks[:n]==task)
        test = np.flatnonzero(tasks[n:]==task)
        ix = np.r_[ref,n+test]
        out = old.transfer(x[None,ix],y,cells[ix],swaps[:,ref])
        margins[:,test] = out["margins"][0]
        routes[:,:,test] = out["routes"][0]
        ranks.append(out["ranks"][:,0])
    return dict(margins=margins,routes=routes,ranks=np.stack(ranks))


def diagnostics(x,y,cells,n,tasks):
    """Independently reconstruct the two observed fits in ambient coordinates."""
    values = [old.contrast(table,cells) for table in y]
    train = np.empty((2,3,n))
    lengths = np.empty((2,3,3,len(cells)-n))
    routes = np.empty_like(lengths)
    for mode in (0,1):
        for source,v in enumerate(values[:3]):
            for prop in (TASKS if mode else ("all",)):
                ref = np.flatnonzero(tasks[:n]==prop) if mode else np.arange(n)
                test = np.flatnonzero(tasks[n:]==prop) if mode else np.arange(len(cells)-n)
                u,s,vt = svd(x[ref].T@v[ref],full_matrices=False,lapack_driver="gesvd")
                keep = s>max(s[0]*1e-10,1e-12)
                right = vt[keep].T
                left = x@u[:,keep]
                train[mode,source,ref] = np.einsum("ij,ij->i",left[ref],v[ref]@right)
                for target,phrases in enumerate(values[3:]):
                    proj = phrases[n+test]@right
                    lengths[mode,source,target,test] = np.linalg.norm(proj,axis=1)
                    routes[mode,source,target,test] = np.einsum("ij,ij->i",left[n+test],proj)
    for task in TASKS:
        delta = (train[1]-train[0])[:,tasks[:n]==task].sum(1)
        if np.min(delta)<-1e-9:
            raise ValueError("Specialist training objective")
    return dict(train=train,lengths=lengths,reconstructed=routes)


def interference(x,y,cells,swaps,tasks):
    """Condition on a correct target-property fit, or split into arbitrary sets of equal size."""
    draws,n = swaps.shape
    rng = np.random.default_rng(SEED)
    first = tasks[:n]==TASKS[0]
    masks = np.vstack([first,rng.permuted(np.tile(first,(draws-1,1)),axis=1)])
    results = dict(partitions=masks)
    for control in ("other_swaps","random_split"):
        margins = np.empty((draws,len(cells)-n))
        ranks = []
        for t,task in enumerate(TASKS):
            own = tasks[:n]==task
            test = np.flatnonzero(tasks[n:]==task)
            ix = np.r_[np.arange(n),n+test]
            if control=="other_swaps":
                weights = np.where(own,1.,swaps)
            else:
                # Zero weights omit the other subset. The joint basis is just a change
                # of coordinates. The polar fit is zero on every unsupported direction.
                weights = (masks if t==0 else ~masks).astype(float)
            out = old.transfer(x[None,ix],y,cells[ix],weights)
            margins[:,test] = out["margins"][0]
            ranks.append(out["ranks"][:,0])
        results[control] = margins
        results[control+"_ranks"] = np.stack(ranks)
    return results


def measure(dest):
    stamp = clean()
    charts,words,swaps,cells,tasks,signs,pairs = inputs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
         baseline_receipts=PIN,setup=digest(BASE/"setup.npz"),seed=SEED))
    n = swaps.shape[1]
    np.savez_compressed(dest/"setup.npz",tasks=tasks,signs=signs,pairs=pairs,cells=cells,swaps=swaps)
    for name in NAMES:
        src,key = EXTRA.get(name,("live",name))
        x,y = charts[src],words[key]
        result = separate(x,y,cells,swaps,tasks)
        if name in DIAGNOSTICS:
            diag = diagnostics(x,y,cells,n,tasks)
            with np.load(BASE/(name+".npz")) as z:
                np.testing.assert_allclose(diag["reconstructed"][0],z["routes"],atol=1e-9,rtol=0)
            np.testing.assert_allclose(diag["reconstructed"][1],result["routes"],atol=1e-9,rtol=0)
            result.update(diag)
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError(name)
        np.savez_compressed(dest/(name+".npz"),**result)
    aux = interference(charts["live"],words["atlas"],cells,swaps,tasks)
    for mode,folder in (("other_swaps",BASE),("random_split",dest)):
        with np.load(folder/"atlas.npz") as z:
            np.testing.assert_allclose(aux[mode][0],z["margins"][0],atol=1e-9,rtol=0)
    np.savez_compressed(dest/"interference.npz",**aux)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
        files={p.name:digest(p) for p in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))
