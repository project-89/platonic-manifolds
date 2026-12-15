"""Descriptive post hoc partition of the original pairs by the exact physical-form words."""
import argparse
import json
from pathlib import Path

import numpy as np

from .measure import PEER, directed
from .panel import LIQUID, SOLID, BUDGET, TIER, HERE, digest
from .report import credit


def signatures(rows):
    return [sorted(set(r["text"].rstrip(".").split()) & (LIQUID | SOLID)) for r in rows]


def partition(rows):
    words = signatures(rows)
    equal = np.array([a==b for a,b in zip(words[::2],words[1::2])])
    liquid = np.array([r["state"]=="liquid" for r in rows[::2]])
    return dict(all=np.ones_like(equal), liquid=liquid, solid=~liquid,
                same_words=equal, different_words=~equal,
                same_liquid=equal & liquid,same_solid=equal & ~liquid)


def summary(root):
    rows = json.loads((root/"panel/panel.json").read_bytes())["rows"][BUDGET:]
    sets = partition(rows)
    out = dict(tier=TIER,analysis="post hoc",parent=digest(root/"scores/report.json"),
               pairs={k:np.flatnonzero(v).tolist() for k,v in sets.items()},readouts={})
    for k in ("qwen","atlas","fixed_qwen","fp_qwen","descriptors_qwen","counts"):
        with np.load(root/"scores"/(k+".npz")) as data:
            raw = directed(data["scores"])[...,np.arange(4),PEER]
        m = raw.reshape(len(raw),-1,2)
        table = out["readouts"][k] = {}
        for name,mask in sets.items():
            select = m[:,mask,:]
            if not mask.any():
                continue
            hit = credit(select)
            start = (len(m)+1)//2
            table[name] = dict(pairs=int(mask.sum()), real=float(hit[0].mean()),
                 restricted=float(hit[start:].mean()), margin=float(select[0].mean()),
                 shuffled_margin=float(select[start:].mean()), both_correct=int((hit[0]==1).all(1).sum()),
                 both_wrong=int((hit[0]==0).all(1).sum()),ties=int((hit[0]==.5).sum()))
    return json.dumps(out,indent=1,allow_nan=False)+"\n"


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    path = HERE/"forms.json"
    body = summary(HERE)
    if args.write:
        with path.open("x") as f:
            f.write(body)
    if path.read_text()!=body:
        raise ValueError("Form partition mismatch")
    print("Reproduced",digest(path))
