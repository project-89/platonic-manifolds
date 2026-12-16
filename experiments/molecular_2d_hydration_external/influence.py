"""Post hoc strict sample check. Remove one or two molecules and test local ordering."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from .measure import HERE, GEOM, TIER, clean, digest, distance, inputs, kernels, save
from .report import describe, summarize


def neighbors(gram,values,groups,orders):
    """Each molecule votes equally after averaging its non-tied comparisons."""
    d = np.diag(gram)
    dist = d[:,None]+d[None,:]-2*gram
    votes = []
    for g in groups:
        for i in g:
            rest = g[g!=i]
            a,b = rest[np.array(np.triu_indices(len(rest),1))]
            diff = abs(values[i]-values[a])-abs(values[i]-values[b])
            use = abs(diff)>1e-10
            if not use.any():
                continue
            x = orders[:,i,None]
            margin = np.sign(diff[use])*(dist[x,orders[:,a[use]]]-dist[x,orders[:,b[use]]])
            votes.append(.5+.5*((margin>1e-10)*1.-(margin< -1e-10)).mean(1))
    result = np.array(votes)
    np.testing.assert_allclose(result[:,0].mean(),distance.triplets(values,gram,groups).mean(),atol=1e-12)
    return result


def influence():
    primary = summarize(HERE/"scores")["samples"]["strict"]
    data,_,_ = inputs()
    with np.load(HERE/"scores/strict.npz") as z:
        ix,cells,values,orders = (z[k] for k in ("indices","cells","values","orders"))
    groups = distance.blocks(cells)
    indices = np.concatenate(groups)
    grams = kernels(data,ix)
    target = distance.scalar(values)

    def omitted(drop):
        remaining = [g[~np.isin(g,drop)] for g in groups]
        keep = [g for g in remaining if len(g)>=4]
        return distance.center(grams[0],keep)@distance.center(target,keep)

    np.testing.assert_allclose(omitted([]),primary["geometry"]["live"]["actual"],atol=1e-12)
    pairs = np.array(list(combinations(indices,2)))
    choices = np.stack([neighbors(g,values,groups,orders) for g in grams])
    if choices.shape[1]!=len(indices):
        raise ValueError("Anchor with no measurable choice")
    return dict(indices=ix[indices],pairs=ix[pairs],one=np.array([omitted([i]) for i in indices]),
                two=np.array([omitted(p) for p in pairs]),choices=choices)


def report(folder):
    src = folder/"influence.npz"
    with np.load(src) as z:
        summary = dict(tier=TIER,post_hoc=True,pre_run_bundle_sha256=digest(folder/"pre.json"),
            raw=digest(src),neighbors={k:describe(v.mean(0)) for k,v in zip(GEOM,z["choices"])})
        for name,field in (("one","indices"),("two","pairs")):
            values = z[name]
            summary[name] = dict(n=len(values),nonpositive=int((values<=0).sum()),minimum=float(values.min()),
                maximum=float(values.max()),lowest_when_omitting=z[field][np.argmin(values)].tolist())
    return summary


if __name__=="__main__":
    if len(sys.argv)>1:
        stamp = clean()
        folder = Path(sys.argv[1])
        folder.mkdir()
        save(folder/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,source=digest(HERE/"scores/lock.json"),
             scope="Strict only. Recenter, drop cells below four members. Reuse within-cell draws for choices."))
        np.savez_compressed(folder/"influence.npz",**influence())
        save(folder/"report.json",report(folder))
    else:
        folder = HERE/"influence"
        if json.loads((folder/"report.json").read_bytes())!=report(folder):
            raise ValueError("Summary changed")
    print(digest(folder/"report.json"))
