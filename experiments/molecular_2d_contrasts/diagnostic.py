"""Post-hoc. Count reversals at fixed full-map orientation and after refitting."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_anchors.bundle import I5, TIER, clean, original
from experiments.molecular_2d_anchors.measure import MANIFEST, panel, qwen_data
from experiments.molecular_2d_coverage.run import PRIOR, pins
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_matrix.views import rotate
from .measure import HERE, directed, load_panel, reference_sets, spans
from .prepare import COVERAGE
from .report import TOL, credit


def directed_triples(triples):
    return np.array([(i,j) for t in triples for i in t for j in t if i!=j])


def contrast(scores):
    i,j = np.where(~np.eye(3,dtype=bool))
    return (scores[...,i,i]-scores[...,i,j]).reshape(-1)


def old_data():
    data = dict(np.load(BytesIO(original()["inputs.npz"])))
    y,t,_,_ = qwen_data(PRIOR,data,pins(I5,MANIFEST))
    energy,projected = spans(data["live_x"],data["live_q"],reference_sets())
    edges = directed_triples(np.arange(903).reshape(-1,3))
    values = dict(energy=energy)
    with np.load(COVERAGE/"exchange_96.npz") as sel:
        for kind,train,truth in (("state",y,t),("atlas",data["zeronn_x"],data["name_q"])):
            rot = rotate(data["live_x"],train)[0]
            values[kind+"_projected"] = np.stack([directed(z @ rot,truth,edges) for z in projected])
            with np.load(PRIOR/kind/"n96.npz") as random:
                values[kind+"_live"] = np.stack([contrast(sel[kind]),*map(contrast,random["live"])])
    return values


def count(s,energy):
    gain = np.repeat(energy[0]-energy[1:],2,axis=1)>1e-12
    delta = s[0]-s[1:]
    won = gain & (s[0]>TOL) & (s[1:] < -TOL)
    lost = gain & (s[0] < -TOL) & (s[1:] > TOL)
    acc = credit(s.reshape(25,-1,2))
    return dict(selected=float(acc[0].mean()),random=float(acc[1:].mean()),
                increased=int(gain.sum()),compared=gain.size,losses=int(lost.sum()),wins=int(won.sum()),
                donors_with_loss=int(lost.reshape(24,-1,2).any((0,2)).sum()),
                donors_with_win=int(won.reshape(24,-1,2).any((0,2)).sum()),
                mean_abs_change=float(np.abs(delta).mean()))


def analyze(old, current):
    result = dict(tier=TIER,post_hoc=True)
    tags = np.array([v["kind"] for v in panel()["triples"]])
    fresh = np.ravel(load_panel()["triples"])
    for key,raw,ids,donors in (
            ("fresh",current,np.arange(len(fresh)),fresh),
            ("i5_stem",old,np.flatnonzero(tags.repeat(3)=="stem"),None),
            ("i5_atc",old,np.flatnonzero(tags.repeat(3)=="atc"),None)):
        ix = (2*ids[:,None]+np.arange(2)).ravel()
        en = raw["energy"][:,ids if donors is None else donors]
        result[key] = {arm:count(raw[arm][:,ix],en) for arm in
                       ("state_projected","atlas_projected","state_live","atlas_live")}
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--create":
        commit = clean()
        dest = Path(sys.argv[2])
        dest.mkdir()
        save(dest/"pre.json",dict(tier=TIER,commit=commit,panel=digest(HERE/"panel/panel.json"),
                                    raw=digest(HERE/"scores/margins.npz")))
        np.savez_compressed(dest/"previous.npz",**old_data())
    else:
        dest = HERE/"diagnostic"
    with np.load(dest/"previous.npz") as old, np.load(HERE/"scores/margins.npz") as current:
        summary = analyze(old,current)
    if len(sys.argv)==3:
        save(dest/"summary.json",summary)
    elif summary != json.loads((dest/"summary.json").read_bytes()):
        raise ValueError("Diagnostic changed")
    print(digest(dest/"summary.json"))
