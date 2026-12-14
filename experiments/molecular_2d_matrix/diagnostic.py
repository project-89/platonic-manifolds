"""Largest-cell sensitivity to one penalty eigendirection or more settling."""
import argparse
import json
from pathlib import Path
import numpy as np

from .analyze import credit, TIER
from .extend import NAME
from .graph import operators, verify
from .insertion import embed, settle, diagonalize
from .prepare import clean, digest, save, SOURCES
from .solver import compile_ops, Ops
from .views import chart, geometry, rotate, score, text_views, unit


def check(z, eigen, j, w, ops, targets, atlas_chart):
    n = len(z)
    test = slice(n,n+512)
    refs = embed(z,j[:n],w[:n],eigen,ops)
    live, frozen, motion = settle(z,j[test],w[test],eigen,ops)
    x, q, _, rank = chart(refs,np.vstack([live,frozen]),512)
    a,y,qty,_ = atlas_chart
    rotation, ratio = rotate(unit(x),unit(a))
    stats = dict(first_eigenvalues=eigen[:5].tolist(), rank=rank, motion=motion,
                 ratio=ratio, refs_first=float(np.mean(refs[:,0]**2)))
    raw = {}
    for key, src, pred in zip(("live","fixed"),(live,frozen),np.vsplit(unit(q),2)):
        above,tied,cos = score(pred@rotation,y/qty)
        raw[key] = np.stack((above,tied,cos,src[:,0]))
        stats[key] = dict(top1=float(credit(above,tied,1).mean()),
                          top10=float(credit(above,tied).mean()),cosine=float(cos.mean()),
                          first=float(np.mean(src[:,0]**2)),
                          geometry=geometry(src,targets["real"][1],targets["nuisance"]))
    return stats,raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--more",action="store_true")
    a = p.parse_args()
    base,out = a.base,a.out
    commit = clean()
    for part in ("input","graphs","baths","main"):
        verify(base/part)
    atlas = base/"spectral_prefix.npz"
    if digest(atlas) != SOURCES[atlas.name]:
        raise ValueError("Atlas changed")
    path = (base/"check24"/"extended") if a.more else (base/"baths"/NAME)
    diag = json.loads(path.with_suffix(".json").read_bytes())
    if digest(path.with_suffix(".npy")) != diag["sha256"]:
        raise ValueError("Wrong state")
    if a.more and not diag["matches_12"]:
        raise ValueError("The two numerical trajectories diverged")
    out.mkdir(exist_ok=False)
    save(out/"lock.json",dict(post_hoc=True, tier=TIER, commit=commit, bath=diag["sha256"],
                              main=digest(base/"main/manifest.json"),more=a.more))
    compile_ops(out/"local.so")
    ops = Ops(out/"local.so")
    with np.load(base/"graphs/g100000.npz") as f:
        j,w = f["j"],f["w"]
    _,cross = operators(j,w,100000)
    bounds = json.loads((base/"input/bounds.json").read_bytes())
    views = text_views(base/"input",atlas,bounds)["iupac"]
    text = chart(*views["real"],512)
    z = np.load(path.with_suffix(".npy"))
    anchors,eigen = diagonalize(z,diag["trace"][-1]["gamma"])
    del z
    cuts = {"full":None} if a.more else {"full":None,"drop_min":0,"drop_middle":len(eigen)//2}
    for arm, cut in cuts.items():
        if cut is not None:
            basis = np.delete(anchors,cut,axis=1)
            spec = np.delete(eigen,cut)
        else:
            basis,spec = anchors,eigen
        stats, raw = check(basis,spec,j,cross,ops,views,text)
        del basis
        with (out/(arm+".npz")).open("xb") as f:
            np.savez_compressed(f,**raw)
        if not a.more and cut is None:
            with np.load(base/"main"/(NAME+".npz")) as f:
                for label in raw:
                    np.testing.assert_array_equal(raw[label][:2],f["iupac/100000/512/"+label][:2])
        save(out/(arm+".json"), stats)
        print(arm, stats["live"]["top10"], stats["fixed"]["top10"],stats["live"]["first"],flush=True)
    save(out/"manifest.json",{f.name:digest(f) for f in sorted(out.iterdir()) if f.suffix!=".so"})


if __name__ == "__main__":
    main()
