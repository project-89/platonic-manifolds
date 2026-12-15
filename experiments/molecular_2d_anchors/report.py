"""Replay anchor curves from saved cosine matrices and per-token scores."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.molecular_2d_gpu.report import credit
from .bundle import I5, TIER, digest
from .measure import MANIFEST, checked, panel
from .projection import PATHS, SIZES, arm, decoder_jobs, select


def interval(weights, value):
    low, high = np.quantile(weights @ value, [.025, .975])
    return dict(mean=float(value.mean()), low=float(low), high=float(high))


def cluster_weights(labels):
    labels, codes = np.unique(labels, return_inverse=True)
    k = len(labels)
    counts = np.random.default_rng(891716).multinomial(k, np.full(k, 1/k), size=10000)
    w = counts[:,codes.ravel()]
    return w / w.sum(axis=1, keepdims=True)


def evaluate(arms, weights, k, full):
    # Average complete donor rotations within triples first. Paths reuse every triple.
    data = {name:v[:,k] for name,v in arms.items()}
    means = {name:v.mean(0) for name,v in data.items()}
    record = {name:float(v.mean()) for name,v in means.items()}
    live = data["live"].mean(1)
    record.update(path_scores=live.tolist(), paths=len(live),
                  path_sd=float(live.std(ddof=1)) if len(live)>1 else None)
    record["above_chance"] = interval(weights, means["live"] - 1/3)
    record["vs_full"] = interval(weights, means["live"] - full[k])
    for c in ("shuffle", "gaussian", "fixed", "fp", "unpatched", "refit"):
        if c in means:
            # The decoder has a shuffle for the first path only. Pair it to that same draw.
            matched = means.get("first_path", means["live"]) if c=="shuffle" else means["live"]
            record["vs_"+c] = interval(weights, matched - means[c])
    for c in ("residual","refit"):
        if c in means:
            record[c+"_vs_chance"] = interval(weights, means[c] - 1/3)
            if c+"_shuffle" in means:
                record[c+"_vs_shuffle"] = interval(weights, means[c] - means[c+"_shuffle"])
    return record


def credited(values, tol=1e-10):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score")
    return credit(values, tol)


def ties(scores, tol):
    return ((scores >= scores.max(-1, keepdims=True)-tol).sum(-1) > 1).mean(-1)


def rows(root, kind):
    raw = root/kind
    pin = json.loads((raw/"lock.json").read_bytes())
    if pin["i5"] != MANIFEST:
        raise ValueError("Unpinned inputs")
    for n in SIZES:
        name = f"n{n}.npz"
        with np.load(BytesIO(checked(raw/name, dict(pin["data"])[name]))) as z:
            m = 1 if n==768 else PATHS
            if z["live"].shape != (m,301,3,3):
                raise ValueError("Incomplete panel")
            for j in range(m):
                ix, perm = select(j,n)
                np.testing.assert_array_equal(z["index"][j], ix)
                if n>1:
                    np.testing.assert_array_equal(z["swap"][j], perm)
            if np.any(z["live_rank"] > min(n,256)) or np.any(z["live_length"] > 1+1e-9):
                raise ValueError("Unexpected rank or norm")
            cols = {key:credited(z[key]) for key in z.files if key not in (
                "index", "swap", "live_length", "live_rank", "refit_length", "refit_rank", "widths")}
            if kind=="atlas":
                cols["gaussian"] = np.mean([cols.pop(f"gaussian{i}") for i in range(8)],0)
            cols["ties"] = ties(z["live"],1e-10)
            if n>1:
                cols["refit_ties"] = ties(z["refit"],1e-10)
            cols["retained"] = (z["live_length"]**2).reshape(m,-1,3).mean(-1)
            details = dict(rank_range=[int(z["live_rank"].min()),int(z["live_rank"].max())])
            if n>1:
                details["refit_rank_range"] = [int(z["refit_rank"].min()),int(z["refit_rank"].max())]
            yield n, cols, details


def decoder(root):
    pin = json.loads((root/"state/lock.json").read_bytes())
    with ZipFile(BytesIO(checked(root/"qwen-7.zip", pin["gpu"]))) as z:
        meta = json.loads(z.read("run.json"))
        a = dict(np.load(BytesIO(z.read("scores.npz"))))
    jobs = list(decoder_jobs())
    labels = a["arms"].tolist()
    if labels != [arm(*item) for item in jobs] + ["native","shared","unpatched","named"]:
        raise ValueError("Decoder arms")
    check = "f7cfeb9aafe8c951e01c11cb666793587f4f446cd57c4890adcf69bfdd33bd47"
    with ZipFile(BytesIO(checked(I5/"qwen-7.zip",check))) as z, np.load(BytesIO(z.read("scores.npz"))) as original:
        for new, old in [(arm(768,0,False),"live"),("unpatched","unpatched"),("named","named"),
                         ("native","native"),("shared","shared")]:
            i, j = labels.index(new), original["arms"].tolist().index(old)
            np.testing.assert_array_equal(a["token_logp"][i],original["token_logp"][j])
    names = a["token_logp"].sum(-1,dtype=float)/a["lengths"][None,:,None,:]
    choice = credited(names,1e-6)
    for n in SIZES:
        with np.load(root/"state"/f"n{n}.npz") as z:
            for k, (size,j,shuffled) in enumerate(jobs):
                if size!=n:
                    continue
                local = z["shuffle" if shuffled else "live"][j]
                np.testing.assert_allclose(a["scores"][k],local,atol=2e-7)
                np.testing.assert_array_equal(credited(a["scores"][k]),credited(local))
        indices = [k for k,(size,j,shuf) in enumerate(jobs) if size==n and not shuf]
        cols = {"live":choice[indices], "ties":ties(names[indices],1e-6)}
        for key in ("unpatched","native","shared","named"):
            cols[key] = choice[[labels.index(key)]]
        if n>1:
            cols["shuffle"] = choice[[labels.index(arm(n,0,True))]]
        if n>1:
            cols["first_path"] = choice[[indices[0]]]
        yield n, cols, {"device":meta["gpu"]}


def summarize(root, kinds):
    triples = panel()["triples"]
    ans = dict(tier=TIER, sizes=SIZES, strata={})
    for group in ("stem", "atc"):
        ids = np.array([i for i,t in enumerate(triples) if t["kind"] == group])
        keys = [triples[i]["label"] for i in ids]
        weights = cluster_weights(keys)
        out = dict(triples=len(ids), clusters=len(set(keys)))
        for kind in kinds:
            out[kind] = {}
            for n, cols, details in decoder(root) if kind=="decoder" else rows(root, kind):
                if n == 768:
                    full = cols["live"].mean(0)
                result = evaluate(cols,weights,ids,full)
                out[kind][str(n)] = {**details, **result}
                if group=="stem":
                    print(f"{kind:7} {n:3} {100*result['live']:5.2f}  "
                          + " ".join(f"{100*result.get(k,float('nan')):5.2f}" for k in
                                     ("shuffle","refit","retained","fixed","fp","gaussian","residual")))
        ans["strata"][group] = out
    return ans


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--atlas-only",action="store_true")
    parser.add_argument("--write",type=Path)
    opts = parser.parse_args()
    result = summarize(opts.root, ["atlas"] if opts.atlas_only else ["atlas","state","decoder"])
    encoded = json.dumps(result,indent=1,allow_nan=False)+"\n"
    if opts.write:
        with opts.write.open("x") as f:
            f.write(encoded)
    elif encoded != (opts.root/"report.json").read_text():
        raise SystemExit("Summary mismatch")
    else:
        print("Summary reproduced")
