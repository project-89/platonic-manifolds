"""Exploratory diagnostic only. Do different patches change the chosen name?"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .colab import ORDER


def switches(winners,baseline):
    """Strict changes only. A tie in either answer excludes that transition."""
    eligible = (winners>=0) & (baseline>=0)
    target = np.arange(3)
    changed = (winners!=baseline) & eligible
    complete = (winners>=0).all(1)
    return dict(changed=int(changed.sum()),
                improved=int((changed & (winners==target)).sum()),
                harmed=int((changed & (baseline==target)).sum()),
                wrong_to_wrong=int((changed & (baseline!=target) & (winners!=target)).sum()),
                transition_ties=int((~eligible).sum()),
                constant_triples=int((complete & (winners==winners[:,:1]).all(1)).sum()),
                fully_correct_triples=int((winners==target).all(1).sum()),
                triples_with_ties=int((~complete).sum()))


def analyze(folder):
    models = {}
    for size in ORDER:
        file = folder/("qwen-"+size+".zip")
        if not file.exists():
            continue
        with ZipFile(file) as z, np.load(BytesIO(z.read("scores.npz"))) as d:
            scores = d["token_logp"].sum(-1,dtype=float)/d["lengths"][None,:,None,:]
            winners = scores.argmax(-1)
            ties = (scores>=scores.max(-1,keepdims=True)-1e-6).sum(-1)>1
            winners[ties] = -1
            arms = dict(zip(d["arms"].tolist(),winners,strict=True))
        host = arms["unpatched"]
        if np.any(host!=host[:,:1]):
            raise ValueError("Host differs across donors")
        models[size] = {key:switches(result,host) for key,result in arms.items()}
    return dict(tier="PRELIMINARY / EXPLORATORY",scope="Post hoc raw name switches vs unpatched host",
                triples=21,rows=63,models=models)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    summary = analyze(args.folder)
    path = args.folder/"winners.json"
    if args.write:
        with path.open("x") as out:
            json.dump(summary,out,sort_keys=True,indent=1)
            out.write("\n")
    elif json.loads(path.read_text())!=summary:
        raise ValueError("Switch diagnostic changed")
    for k,row in summary["models"].items():
        print(k,row["live"])
