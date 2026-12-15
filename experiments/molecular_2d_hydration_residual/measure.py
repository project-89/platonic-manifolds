"""I5J. Strip affine descriptor predictions from raw 512D coordinates before PCA."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_families import measure as i
from .panel import HERE, TIER, clean, digest, save, panel, flatten, GROUPS

N = i.N
M = 2*N
TARGETS = ("qwen","atlas")
ARMS = ("descriptor","residual","fixed_residual","joint","fixed_joint",
        "raw","fixed","descriptor12","joint12","fitted","quadratic","paired",
        "perp","fixed_perp","perp_joint","fixed_perp_joint")


def affine(descriptors,values,m):
    """One intercept and all standardized descriptors. L is the reference pseudoinverse."""
    d = descriptors.astype(float)
    d = (d-d[:m].mean(0))/np.maximum(d[:m].std(0),1e-12)
    x = np.column_stack((np.ones(len(d)),d))
    left = np.linalg.pinv(x[:m],rcond=1e-10)
    fit = x@(left@values[:m])
    res = values-fit
    orth = np.max(np.abs(x[:m].T@res[:m]))
    np.testing.assert_allclose(x[:m].T@res[:m],0,rtol=0,atol=1e-9)
    defect = x@left@x[:m]-x
    variance = {}
    for key,sl in (("reference",slice(m)),("fresh",slice(m,None))):
        denom = np.sum((values[sl]-values[:m].mean(0))**2)
        if denom:
            variance[key] = float(1-np.sum(res[sl]**2)/denom)
    info = dict(rank=int(np.linalg.matrix_rank(x[:m],rtol=1e-10)),orthogonality=float(orth),
                design_error=float(np.max(np.abs(defect))),explained=variance)
    return res,fit,x,left,info


def perpendicular(values,coef,m):
    """Drop the entire span of the fitted slope vectors in ambient space."""
    centered = values-values[:m].mean(0)
    _,s,vh = np.linalg.svd(coef[1:],full_matrices=False)
    basis = vh[s>1e-10*s[0]]
    remaining = centered-(centered@basis.T)@basis
    if (np.linalg.norm(remaining,axis=1)>np.linalg.norm(centered,axis=1)+1e-10).any():
        raise ValueError("Expansive projection")
    return remaining,basis


def quadratic(res,x,left,m):
    """Extra sensitivity. Ridge on the descriptor products left after affine subtraction."""
    d = x[:,1:]
    a,b = np.triu_indices(d.shape[1])
    q = d[:,a]*d[:,b]
    q -= x@(left@q[:m])
    k = q@q[:m].T
    penalty = float(np.trace(k[:m])/m)
    return res-k@np.linalg.solve(k[:m]+penalty*np.eye(m),res[:m]),penalty


def pairs(values,width,standardize=False):
    chart = i.old.chart(values,width,standardize,n=M)
    return i.old.normalized(chart[::2]-chart[1::2])


def charts(data,fresh):
    d = data["descriptors"]
    out = {"descriptor":pairs(d,14,True),"descriptor12":pairs(d,12,True)}
    stats,archive = {},{}
    for name,label in (("live",""),("fixed","fixed_")):
        # The older panel also uses the same 96 references. Report its variance separately.
        raw = data[name]
        res,fit,x,left,meta = affine(d,raw,M)
        if meta["rank"]!=15 or meta["design_error"]>1e-9:
            raise ValueError("Reference descriptor span changed")
        for key,sl in (("fresh",slice(M,M+fresh)),("previous",slice(M+fresh,None))):
            meta["explained"][key] = float(1-np.sum(res[sl]**2)/np.sum((raw[sl]-raw[:M].mean(0))**2))
        archive[name+"_fit"] = left@raw[:M]
        drop,basis = perpendicular(raw,archive[name+"_fit"],M)
        np.testing.assert_allclose(x[:M].T@drop[:M],0,rtol=0,atol=1e-9)
        meta["dropped_rank"] = len(basis)
        centered = raw-raw[:M].mean(0)
        meta["fraction_removed"] = {key:float(1-np.sum(drop[sl]**2)/np.sum(centered[sl]**2))
             for key,sl in (("reference",slice(M)),("fresh",slice(M,M+fresh)),("previous",slice(M+fresh,None)))}
        archive[name+"_basis"] = basis
        out[label+"perp"] = pairs(drop,32)
        out[label+"perp_joint"] = np.hstack([out["descriptor"],out[label+"perp"]])/np.sqrt(2)
        stats[name] = meta
        out[label+"residual"] = pairs(res,32)
        out[label+"joint"] = np.hstack([out["descriptor"],out[label+"residual"]])/np.sqrt(2)
        out["raw" if name=="live" else "fixed"] = pairs(raw,32)
        if name=="live":
            out["joint12"] = np.hstack([out["descriptor12"],out["residual"]])/np.sqrt(2)
            out["fitted"] = pairs(fit,14)
            extra,penalty = quadratic(res,x,left,M)
            meta["quadratic_penalty"] = penalty
            out["quadratic"] = pairs(extra,32)
            # Second removal after nonlinear normalizations. Pair reversal changes sign.
            b = out["descriptor"]
            stripped = out["residual"]-b@(np.linalg.pinv(b[:N],rcond=1e-10)@out["residual"][:N])
            np.testing.assert_allclose(b[:N].T@stripped[:N],0,rtol=0,atol=1e-10)
            out["paired"] = stripped  # leave lengths intact to preserve orthogonality
            archive["design"] = x
            archive["left"] = left
    if set(out)!=set(ARMS) or not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Missing chart or nonfinite coordinates")
    return out,stats,archive


def inputs():
    groups = panel()
    previous,data,langs,bands = i.inputs()
    meta = json.loads((HERE/"features.json").read_bytes())
    pre = json.loads((HERE/"pre.json").read_bytes())
    if (digest(HERE/"features.npz")!=meta["features"] or digest(HERE/"pre.json")!=meta["pre_run_bundle_sha256"]
            or digest(HERE/"panel/lock.json")!=pre["panel"]):
        raise ValueError("Input seals")
    rows = flatten(groups)
    with np.load(HERE/"features.npz") as z:
        v = {k:np.vstack((data[k][:M],z[k],data[k][M:])) for k in ("descriptors","live","fixed")}
    test = np.array([r["band"] for r in rows]).reshape(-1,2)
    np.testing.assert_allclose(v["descriptors"][M:,1],
                               [r["logp"] for r in rows+flatten(previous)],rtol=0,atol=1e-9)
    return groups,previous,v,langs,np.vstack((bands[:N],test,bands[N:]))


def measure(dest):
    stamp = clean()
    groups,previous,data,langs,bands = inputs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
         source={d.name:{k:digest(d/k) for k in ("features.json","panel/lock.json")}
                 for d in (HERE,i.HERE,i.old.HERE,i.prev.HERE)},
         language={d.name:digest(d/"qwen.json") for d in (i.old.HERE,i.prev.HERE)}))
    views,stats,fit = charts(data,len(flatten(groups)))
    save(dest/"projection.json",dict(tier=TIER,diagnostics=stats))
    swaps = i.old.signs()
    rows = flatten(groups)+flatten(previous)
    np.savez_compressed(dest/"setup.npz",bands=bands,swaps=swaps,order=i.prev.strata(rows),
                        routes=i.ROUTES,**fit)
    np.savez_compressed(dest/"charts.npz",**views)
    for target in TARGETS:
        words = i.wording(langs,target)
        for arm in ARMS:
            raw = i.crossed(views[arm],words,bands,swaps)["scores"]
            # The experimental unit is a pair after averaging 12 changes of wording.
            # Retain every trial, and route means for the four omission contrasts.
            np.savez_compressed(dest/(target+"_"+arm+".npz"),margins=raw.mean(0),
                                actual=raw[:,0],swapped=raw[:,1:].mean(1))
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={f.name:digest(f) for f in sorted(dest.iterdir()) if f.name!="pre.json"}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))
