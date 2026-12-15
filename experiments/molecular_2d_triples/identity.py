"""Post hoc diagnostic, kept separate from the four predeclared change tests."""
import argparse
import json
import numpy as np
from experiments.molecular_2d_intervention.measure import interval
from experiments.molecular_2d_names.maps import SOURCES
from .analysis import ORDER, SEED, load_panel
from .panel import RESULTS, TIER, digest, save


def hits(scores, tol):
    # Scores are [arm, triple, predicted patch, candidate]. Split tied first places.
    top = scores >= scores.max(axis=-1,keepdims=True)-tol
    return np.diagonal(top/top.sum(-1,keepdims=True),axis1=-2,axis2=-1)


def tables(raw,endpoint):
    values = []
    for tag in ORDER:
        with np.load(raw/(tag+"_"+("state" if endpoint=="state" else "name")+".npz")) as d:
            arms = list(map(str,d["arms"]))
            if endpoint=="state":
                s = d["scores"]
            else:
                s = d["token_logp"].sum(-1,dtype=float)/d["lengths"][None,:,None,:]
                if endpoint=="gain":
                    s -= s[arms.index("unpatched")].copy()
            values.append(hits(s,1e-10 if endpoint=="state" else 1e-6))
    return dict(zip(arms,np.stack(values,axis=1),strict=True))


def summarize():
    p = load_panel()
    raw = RESULTS/"raw"
    n = len(p["triples"])
    boot = np.random.default_rng(SEED).integers(n,size=(10000,n))
    result = dict(tier=TIER,scope="Post hoc only, no decision",triples=n,source=digest(raw/"manifest.json"))
    for endpoint in ("state","gain","raw_name"):
        values = tables(raw,endpoint)
        result[endpoint] = {}
        for key,idx in (("focal",slice(0,1)),("all_roles",slice(None))):
            models = {k:x[:,:,idx].mean(2) for k,x in values.items()}
            by_set = {k:x.mean(0) for k,x in models.items()}
            rows = {k:dict(**interval(v,boot),models=dict(zip(ORDER,models[k].mean(1).tolist())))
                    for k,v in by_set.items()}
            for k in SOURCES:
                rows[k]["vs_control"] = {kind:interval(by_set[k]-by_set[k+"_"+kind],boot)
                                         for kind in ("shuffle","donor")}
            result[endpoint][key] = dict(arms=rows,
                live_fixed=interval(by_set["live"]-by_set["fixed"],boot),
                live_fp=interval(by_set["live"]-by_set["fp"],boot),
                bridge=interval(by_set["zeronn"]-by_set["random"],boot))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    dest = RESULTS/"identity.json"
    result = summarize()
    if cli.parse_args().write:
        save(dest,result)
    elif json.loads(dest.read_text())!=result:
        raise ValueError("Changed diagnostic")
    print("Three-way diagnostic reproduced")
