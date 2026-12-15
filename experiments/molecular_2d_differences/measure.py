"""I5D. Measure geometric retention and signed name margins with fixed reference identities."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_anchors.bundle import I5, TIER, clean, original
from experiments.molecular_2d_anchors.measure import MANIFEST, panel, qwen_data
from experiments.molecular_2d_anchors.projection import polar as original_polar
from experiments.molecular_2d_contrasts import measure as i5c
from experiments.molecular_2d_contrasts.measure import directed, targets
from experiments.molecular_2d_coverage.run import PRIOR, pins, shuffles
from experiments.molecular_2d_coverage.selection import squared
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_matrix.views import unit
from .prepare import PANEL, SELECTION, design
from .selection import EPS, neighbors


def polar(x, y, q):
    """Retain the I5A map and rank cutoff if divide-and-conquer SVD fails."""
    try:
        return original_polar(x, y, q)
    except np.linalg.LinAlgError:
        print("Retrying the same partial polar factor with gesvd")
        u, s, vt = svd(x.T @ y, full_matrices=False, lapack_driver="gesvd")
        rank = int((s > 1e-10*s[0]).sum())
        a = q @ u[:, :rank]
        length = np.linalg.norm(a, axis=1)
        z = (a @ vt[:rank]) if rank < x.shape[1] else q @ (u @ vt)
        pred = np.divide(z, length[:, None], out=np.zeros_like(z), where=length[:, None] > 1e-12)
        return pred, length, rank


def edges(n,m):
    primary = [(i,j) for t in np.arange(3*n).reshape(n,3) for i in t for j in t if i!=j]
    secondary = [(i,i+1 if k%2==0 else i-1) for k,i in enumerate(range(3*n,3*n+2*m))]
    return np.asarray(primary+secondary)


def geometry(data,sets,ij):
    x,q = data["live_x"],data["live_q"]
    knn = neighbors(q,5)
    delta = (q[:,None]-q[knn]).reshape(-1,q.shape[1])
    pair = q[ij[:,0]]-q[ij[:,1]]
    valid = squared(pair)>EPS
    probes = dict(individual=q,local=unit(delta),contest=unit(pair[valid]))
    out = dict(knn=knn,valid=valid)
    for k,v in probes.items():
        out[k] = []
    for ix in sets:
        _,s,vt = np.linalg.svd(x[ix],full_matrices=False)
        b = vt[s>s[0]*1e-10].T
        for k,v in probes.items():
            out[k].append(squared(v@b))
    return {k:np.asarray(v) for k,v in out.items()}


def measure_maps(data,sets,ij,y,t,residual,spell):
    x,q = data["live_x"],data["live_q"]
    scores = {}
    for name,train,truth in (("state",y,t),("atlas",data["zeronn_x"],data["zeronn_q"])):
        def keep(arm,rows):
            scores[name+"_"+arm] = np.asarray(rows)
        def compare(z):
            return directed(z,truth,ij)
        live = [polar(x[ix],train[ix],q)[0] for ix in sets]
        keep("live",[compare(z) for z in live])
        keep("full",compare(polar(x,train,q)[0]))
        for k in ("fixed","fp"):
            keep(k,[compare(polar(data[k+"_x"][ix],train[ix],data[k+"_q"])[0]) for ix in sets])
        # Derange within each selected set using the same four position permutations.
        keep("shuffle",[[compare(polar(x[ix],train[ix[p]],q)[0]) for p in shuffles(len(ix))]
                        for ix in sets[:2]])
        if name=="state":
            keep("residual",[directed(z,residual,ij) for z in live])
            keep("spelling",compare(spell))
        else:
            keep("gaussian",[[directed(polar(x[ix],data[k+"_x"][ix],q)[0],data[k+"_q"],ij)
                              for k in (f"gaussian{i}" for i in range(8))] for ix in sets[:2]])
    return scores


def historical(sets):
    """Earlier, inspected panels. Compare the same fits on previously archived targets."""
    data = dict(np.load(BytesIO(original()["inputs.npz"])))
    y,t,_,_ = qwen_data(PRIOR,data,pins(I5,MANIFEST))
    p = panel()
    triples = np.arange(len(p["rows"])).reshape(-1,3)
    with np.load(i5c.HERE/"charts.npz") as archive:
        other = dict(archive)
    y2,t2,_,_,_ = targets(i5c.HERE,other)
    out = {}
    for tag in ("stem","atc","i5c"):
        if tag=="i5c":
            d,refs,truth = other,y2,t2
            groups = i5c.load_panel()["triples"]
        else:
            d,refs,truth = data,y,t
            groups = [a for a,b in zip(triples,p["triples"]) if b["kind"]==tag]
        ij = np.array([(i,j) for group in groups for i in group for j in group if i!=j])
        atlas_truth = d["zeronn_q"] if tag=="i5c" else d["name_q"]
        for name,b,c in (("state",refs,truth),("atlas",d["zeronn_x"],atlas_truth)):
            out[tag+"_"+name] = np.array([directed(polar(d["live_x"][ix],b[ix],d["live_q"])[0],c,ij)
                                            for ix in sets])
    return out


def measure(work,dest):
    commit = clean()
    p,sets = design()
    meta = json.loads((work/"inputs.json").read_bytes())
    for k,h in meta["files"].items():
        if digest(work/k)!=h:
            raise ValueError(k)
    lock = json.loads((work/"pre.json").read_bytes())
    if lock["panel"]!=PANEL or lock["selection"]!=SELECTION:
        raise ValueError("Panel changed")
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=commit,selection=SELECTION,panel=PANEL,
                               inputs=digest(work/"inputs.json"),qwen=digest(work/"qwen.json")))
    data = dict(np.load(work/"charts.npz"))
    y,t,residual,spell,parity = targets(work,data)
    ij = edges(p["primary"],p["near"])
    features = geometry(data,sets,ij)
    scores = measure_maps(data,sets,ij,y,t,residual,spell)
    history = historical(sets)
    if not all(np.isfinite(a).all() for block in (features,scores,history,parity) for a in block.values()):
        raise ValueError("Nonfinite value")
    np.savez_compressed(dest/"geometry.npz",**features)
    np.savez_compressed(dest/"margins.npz",edges=ij,index=sets,**scores,**parity)
    np.savez_compressed(dest/"previous.npz",**history)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
                                files={k.name:digest(k) for k in sorted(dest.glob("*.npz"))}))
    print("Completed",len(ij),"directed comparisons per fit",digest(dest/"lock.json"))


if __name__=="__main__":
    measure(*map(Path,sys.argv[1:]))
