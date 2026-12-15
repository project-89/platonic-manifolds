"""Quantify MLX versus PyTorch drift on the same locked Qwen2.5-1.5B IDs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/"results/molecular_2d_triples/raw"


def comparison(folder):
    meta = json.loads((folder/"run.json").read_text())
    if meta["revision"]!=json.loads((HERE/"models.json").read_text())["1.5"]["revision"] or meta["cut"]!=7:
        raise ValueError("Need the original 1.5B checkpoint and site")
    if sha256((folder/"scores.npz").read_bytes()).hexdigest()!=meta["scores_sha256"]:
        raise ValueError("Changed score bytes")
    one = dict(np.load(OLD/"qwen_state.npz"))
    old = dict(np.load(OLD/"qwen_name.npz"))
    new = dict(np.load(folder/"scores.npz"))
    for key in ("ids","lengths","arms"):
        np.testing.assert_array_equal(new[key],old[key])
    np.testing.assert_array_equal(one["arms"],old["arms"][:-2])

    def describe(a,b):
        x,y = a.astype(float).ravel(), b.astype(float).ravel()
        return dict(n=len(x),pearson=float(np.corrcoef(x,y)[0,1]),
                    mean_abs=float(np.mean(abs(x-y))),max_abs=float(np.max(abs(x-y))))

    def raw(a):
        return a["token_logp"].sum(-1,dtype=float)/a["lengths"][None,:,None,:]

    def gain(a):
        q = raw(a)
        return q-q[list(a["arms"]).index("unpatched")]

    mask = np.broadcast_to(old["ids"][None,:,None,:,:]>=0,old["token_logp"].shape)
    out = dict(tier="PRELIMINARY / EXPLORATORY",backend=meta["device"],
               states=describe(one["states"],new["states"]),
               token_logp=describe(old["token_logp"][mask],new["token_logp"][mask]))
    for key,a,b in (("state",one["scores"],new["scores"][:-2]),("raw_name",raw(old),raw(new)),
                    ("gain",gain(old),gain(new))):
        out[key] = {}
        for arm,x,y in zip(old["arms"][:len(a)],a,b,strict=True):
            def credit(v):
                win = v >= v.max(-1,keepdims=True)-(1e-10 if key=="state" else 1e-6)
                return float(np.diagonal(win/win.sum(-1,keepdims=True),axis1=-2,axis2=-1).sum())
            out[key][str(arm)] = dict(**describe(x,y) if np.std(x)>0 and np.std(y)>0 else {},
                                      mlx=credit(x),torch=credit(y),
                                      first_index_agreement=int((x.argmax(-1)==y.argmax(-1)).sum()))
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--output",type=Path)
    args = cli.parse_args()
    result = comparison(args.folder)
    if args.output:
        with args.output.open("x") as out:
            json.dump(result,out,indent=1,sort_keys=True,allow_nan=False)
            out.write("\n")
    for key in ("state","raw_name","gain"):
        print(key,result[key]["live"])
