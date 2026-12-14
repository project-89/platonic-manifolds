"""Post hoc baseline. Direct E7c similarity votes on the same real name/text targets."""
import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import credit, TIER
from .graph import build, nearest, SIZES, TASKS, verify
from .prepare import clean, digest, save, SOURCES
from .views import text_views, unit, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    commit = clean()
    inp, graphs = a.base/"input", a.base/"graphs"
    verify(inp)
    verify(graphs)
    atlas = a.base/"spectral_prefix.npz"
    if digest(atlas) != SOURCES[atlas.name]:
        raise ValueError("Wrong target")
    a.out.mkdir(exist_ok=False)
    save(a.out/"lock.json", dict(commit=commit, post_hoc=True, tier=TIER,
         inputs=digest(inp/"manifest.json"),graphs=digest(graphs/"manifest.json")))
    lib = a.out/"neighbors.so"
    build(lib)
    bits,descs = [np.load(inp/(k+".npy")) for k in ("bits","descriptors")]
    bounds = json.loads((inp/"bounds.json").read_bytes())
    targets = text_views(inp,atlas,bounds)
    stats, raw = {}, {}
    for task in TASKS:
        train,test = targets[task]["real"]
        tr,te = [np.arange(*bounds[task+"_"+k]) for k in ("train","test")]
        counts = [128,768,1280,4096,5000,10000,16384,50000,100000]
        for m in counts:
            if m > len(train):
                continue
            if task == "iupac" and m in SIZES:
                with np.load(graphs/f"g{m}.npz") as graph:
                    j,w = [graph[k][m:m+len(te)] for k in ("j","w")]
            else:
                ix = np.r_[tr[:m],te]
                j,w,mx = nearest(lib,bits[ix],descs[ix],m,4)
                if mx[m:].max() >= .4:
                    raise ValueError("Reference leakage")
                j,w = j[m:],w[m:]
            center = train[:m].mean(0,dtype=float)
            prediction = unit(np.einsum("ij,ijk->ik",w/w.sum(1)[:,None],train[j])-center)
            above,tied,cos = score(prediction,unit(test-center))
            k = f"{task}/{m}"
            raw[k] = np.stack([above,tied,cos])
            stats[k] = dict(top1=float(credit(above,tied,1).mean()),
                            top10=float(credit(above,tied).mean()),cosine=float(cos.mean()))
    with (a.out/"raw.npz").open("xb") as stream:
        np.savez_compressed(stream,**raw)
    save(a.out/"summary.json",stats)
    save(a.out/"manifest.json",{f.name:digest(f) for f in sorted(a.out.iterdir()) if f.suffix!=".so"})


if __name__ == "__main__":
    main()
