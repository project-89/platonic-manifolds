"""Post hoc stratification of archived assignments. No new fits or search."""
import argparse
import json

import numpy as np

from .measure import N, ROUTES
from .panel import HERE, TIER, digest, save
from .report import credit


def describe():
    root = HERE/"scores"
    with np.load(root/"setup.npz") as z:
        bands = z["bands"][N:]
        logp = z["logp"][0]
    masks = dict(proxy_right=logp>0,proxy_wrong=logp<0,proxy_tie=logp==0,
                 sign_change=(bands==4).any(1),both_negative=(bands<4).all(1))
    out = dict(tier=TIER,post_hoc=True,report=digest(root/"report.json"),groups={})
    for group,mask in masks.items():
        data = dict(pairs=np.flatnonzero(mask).tolist(),n=int(mask.sum()))
        if mask.any():
            for name in ("qwen","atlas","fp_qwen","descriptors_qwen","fixed_qwen","ordinal"):
                with np.load(root/(name+".npz")) as arch:
                    scores = arch["scores"][:,0,:][:,mask]
                data[name] = {k:dict(correct_credit=float(credit(v).sum()),margin=float(v.mean()))
                              for k,v in zip(ROUTES,scores)}
        out["groups"][group] = data
    # Inspect overlap of the two token dictionaries, including the common punctuation.
    with np.load(HERE/"features.npz") as z:
        counts = z["counts"]
        shared = np.all([np.any(t!=0,axis=0) for t in np.split(counts,2)],axis=0)
        out["shared_counts_tokens"] = z["vocabulary"][shared].tolist()
        out["shared_counts_weights"] = counts[:,shared].tolist()
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    path = HERE/"diagnostics.json"
    data = describe()
    if args.write:
        save(path,data)
    if path.read_text()!=json.dumps(data,allow_nan=False,sort_keys=True,indent=1)+"\n":
        raise ValueError("Diagnostics mismatch")
    print("Reproduced",digest(path))
