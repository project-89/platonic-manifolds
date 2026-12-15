"""Post hoc attribution of the paired name change to two host-relative terms."""
import argparse
import json
import numpy as np

from experiments.molecular_2d_intervention.measure import interval
from .analysis import ORDER, SEED, extract, load_panel, subset
from .panel import RESULTS, TIER, digest, save


def decompose():
    raw = RESULTS/"raw"
    panel = load_panel()
    ix = subset(panel,"name")
    boot = np.random.default_rng(SEED).integers(len(ix),size=(10000,len(ix)))
    blocks = extract(raw,"name",ix)
    by_arm = {}
    for tag in ORDER:
        with np.load(raw/(tag+"_name.npz")) as d:
            s = d["token_logp"].sum(-1,dtype=float)/d["lengths"][None,:,None,:]
            arms = list(map(str,d["arms"]))
            h = s[arms.index("unpatched")]
            for k,a in zip(arms,s,strict=True):
                # R_F(F)-R_F(D) minus R_C(C)-R_C(D), restoring the host offset.
                b = a-h
                rival = (b[:,2,2]-b[:,2,0])-(b[:,1,1]-b[:,1,0])
                by_arm.setdefault(k,[]).append(rival)
    results = {}
    for k,rows in by_arm.items():
        f,p = blocks[k]
        focal,paired = [x[...,1]-x[...,0] for x in (f,p)]
        np.testing.assert_allclose(focal+rows,paired,atol=1e-12,rtol=0)
        results[k] = {key:interval(np.mean(x,axis=0),boot) for key,x in
                      (("focal",focal),("rivals",rows),("paired",paired))}
    return dict(tier=TIER,scope="Post hoc name decomposition",arms=results,source=digest(raw/"manifest.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    result = decompose()
    dest = RESULTS/"decomposition.json"
    if cli.parse_args().write:
        save(dest,result)
    elif result!=json.loads(dest.read_text()):
        raise ValueError("Changed attribution")
    print(result["arms"]["live"])
