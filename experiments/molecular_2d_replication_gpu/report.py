"""Read only the frozen bundle and raw Colab downloads. Recompute every decision."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from experiments.molecular_2d_gpu.report import credit
from experiments.molecular_2d_gpu.winners import switches
from .stats import summarize, CONTRASTS

SIZES = ("7","14")


def accuracy(arms, scores, tol):
    v = dict(zip(arms,credit(scores,tol),strict=True))
    for k in ("live","zeronn"):
        s = scores[arms.index(k)]
        v[k+"_wrong"] = (credit(np.roll(s,1,axis=1),tol)+credit(np.roll(s,-1,axis=1),tol))/2
        np.testing.assert_allclose(v[k+"_wrong"],(1-v[k])/2,atol=1e-14)
        v[k+"_shuffle"] = np.mean([v[k+"_shuffle"+str(i)] for i in range(4)],axis=0)
    v["gaussian"] = np.mean([v["gaussian"+str(i)] for i in range(8)],axis=0)
    return v


def score(d,panel):
    arms = d["arms"].tolist()
    state, res, lp, lengths = d["scores"],d["residual"],d["token_logp"],d["lengths"]
    n = len(panel["triples"])
    if (len(set(arms))!=28 or len(arms)!=28 or arms[-2:]!=["unpatched","named"]
        or state.shape!=(28,n,3,3) or res.shape!=(26,n,3,3) or lp.shape!=(28,n,3,3,lengths.max())
        or not all(np.isfinite(x).all() for x in (state,res,lp,d["states"]))):
        raise ValueError("Unexpected score table")
    if np.any(lp*(np.arange(lp.shape[-1])>=lengths[None,:,None,:,None])):
        raise ValueError("Nonzero padding")
    raw = lp.sum(-1,dtype=float)/lengths[None,:,None,:]
    gain = raw-raw[-2]
    results = dict(state=accuracy(arms[:-2],state[:-2],1e-10),
                   residual=accuracy(arms[:-2],res,1e-10),
                   raw_name=accuracy(arms,raw,1e-6),gain=accuracy(arms,gain,1e-6))
    np.testing.assert_allclose(results["state"]["native"],1)
    np.testing.assert_allclose(results["raw_name"]["unpatched"],1/3)
    winners = raw.argmax(-1)
    winners[(raw>=raw.max(-1,keepdims=True)-1e-6).sum(-1)>1] = -1
    changes = {}
    for kind in ("atc","stem"):
        ix = np.array([t["kind"]==kind for t in panel["triples"]])
        changes[kind] = {arm:switches(winners[i,ix],winners[-2,ix]) for i,arm in enumerate(arms)}
    return results,changes


def evaluate(root, sizes=SIZES):
    path = root/"panel/panel.json"
    panel = json.loads(path.read_bytes())
    with ZipFile(root/"i5.zip") as z:
        lock = json.loads(z.read("bundle.json"))
        pin = sha256(z.read("bundle.json")).hexdigest()
        if sha256(path.read_bytes()).hexdigest()!=lock["panel"]:
            raise ValueError("Cohort mismatch")
        for name,expected in lock["files"].items():
            if sha256(z.read(name)).hexdigest()!=expected:
                raise ValueError(name)
        specs = json.loads(z.read("models.json"))
        with np.load(BytesIO(z.read("inputs.npz"))) as data:
            ids,lengths = data["ids"],data["lengths"]
    models,changes,rows = {},{},{}
    for size in sizes:
        spec = specs[size]
        with ZipFile(root/f"qwen-{size}.zip") as z:
            meta = json.loads(z.read("run.json"))
            payload = z.read("scores.npz")
        checks = meta["checks"]
        if (sha256(payload).hexdigest()!=meta["scores_sha256"] or meta["bundle_sha256"]!=pin
            or meta["commit"]!=lock["commit"] or meta["size"]!=size or meta["revision"]!=spec["revision"]
            or meta["device"]!="cuda" or meta["precision"]!="BF16" or meta["cut"]!=(spec["layers"]+2)//4
            or any(checks[k]!=0 for k in ("before","prefix","head","noop")) or checks["zero_change"]<=0):
            raise ValueError("Checkpoint, receipt or causality mismatch")
        with np.load(BytesIO(payload)) as d:
            np.testing.assert_array_equal(d["ids"],ids)
            np.testing.assert_array_equal(d["lengths"],lengths)
            if d["states"].shape!=(len(panel["rows"]),6,spec["hidden"]):
                raise ValueError("Wrong state shape")
            models[size],changes[size] = score(d,panel)
        for task,arms in models[size].items():
            for arm,v in arms.items():
                rows[f"{size}_{task}_{arm}"] = v
    for size,task,arm,ctl in CONTRASTS:
        if size not in sizes:
            continue
        rows[f"delta_{size}_{task}_{arm}_{ctl}"] = models[size][task][arm]-models[size][task][ctl]
    report = summarize(panel,models)
    report.update(switches=changes,bundle_sha256=pin)
    if sizes==("7",):
        report.update(available=["7"],unmeasured=["14"],holm_family=12,
                      correction="Conservative Holm upper bounds for six 7B tests. Six missing 14B tests retained as p=1 solely for adjustment.")
    return report,rows


if __name__=="__main__":
    root = Path(sys.argv[1])
    if "--seven" in sys.argv:
        result,rows = evaluate(root,("7",))
        root = root/"seven"
        if "--write" in sys.argv:
            root.mkdir()
    else:
        result,rows = evaluate(root)
    if "--write" in sys.argv:
        with (root/"triples.npz").open("xb") as f:
            np.savez_compressed(f,**rows)
        with (root/"report.json").open("x") as f:
            json.dump(result,f,indent=1,sort_keys=True,allow_nan=False)
            f.write("\n")
    else:
        if json.loads((root/"report.json").read_bytes())!=result:
            raise ValueError("Report changed")
        with np.load(root/"triples.npz") as raw:
            if set(raw.files)!=set(rows):
                raise ValueError("Arm mismatch")
            for k,v in rows.items():
                np.testing.assert_array_equal(v,raw[k])
    print(result["decisions"])
