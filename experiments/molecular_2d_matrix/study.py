"""Direct structure to ZeroNN matrix. Every prediction is scored in full language space."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from .graph import SIZES, TASKS, WIDTHS, verify, operators
from .insertion import representations
from .prepare import SEED, SOURCES, clean, digest, save
from .solver import Ops, compile_ops, solve
from .views import WIDTHS as MAPS, PAIRS, chart, geometry, rotate, score, text_views, unit

LONG = [(1280,256), (1280,1024), (10000,256), (10000,1024)]
LONG_STEPS = 64


def budgets(m):
    return sorted(set([p for p in PAIRS if p <= m]+[m]))


def target_chart(views, task, kind, m, cache):
    key = (task,kind,m)
    if key not in cache:
        train, queries = views[task][kind]
        cache[key] = chart(train[:m],queries,min(1024,m-1))
    return cache[key]


def evaluate(task, rows, texts, n, d, cache):
    refs, live, frozen, motion = rows
    text = texts[task]
    count = len(live)
    metrics = {kind:geometry(live,text[kind][1],text["nuisance"]) for kind in ("real","tokens")}
    metrics["fixed"] = geometry(frozen,text["real"][1],text["nuisance"])
    status = dict(motion=motion, test=count, geometry=metrics, grids={})
    scores = {}

    def record(key, pred, candidates):
        ahead,tied,cos = score(pred,candidates)
        scores[key] = np.stack([ahead,tied,cos])

    for m in budgets(len(refs)):
        width = min(1024,d,m-1)
        x,queries,_,rank = chart(refs[:m],np.vstack((live,frozen)),width)
        a,y,norm,trank = target_chart(texts,task,"real",m,cache)
        b,ty,tnorm,rrank = target_chart(texts,task,"tokens",m,cache)
        ranks = [q for q in MAPS if q<=min(width,rank,trank,rrank)]
        if not ranks:
            raise RuntimeError(f"Insufficient chart rank at {task}/{n}/{d}/{m}")
        grid = dict(rank=rank, text_rank=trank, token_rank=rrank, rotations={})
        status["grids"][str(m)] = grid
        perm = np.random.default_rng(SEED+3+m).permutation(m)
        for r in ranks:
            tag = f"{m}/{r}/"
            train = unit(x[:,:r])
            q, fixed = np.vsplit(unit(queries[:,:r]),2)
            paired = unit(a[:,:r])
            target = y[:,:r]/norm
            rotation, ratio = rotate(train,paired)
            record(tag+"live",q@rotation,target)
            record(tag+"fixed",fixed@rotation,target)
            info = dict(condition_ratio=ratio)
            grid["rotations"][str(r)] = info
            if r not in {128, ranks[-1]}:
                continue
            # Controls change only the stated leg. The via-token path returns
            # to the same genuine atlas candidates through a second fitted map.
            wrong, _ = rotate(train,paired[perm])
            record(tag+"shuffle",q@wrong,target)
            random_text = unit(b[:,:r])
            bridge,_ = rotate(train,random_text)
            path = q@bridge
            record(tag+"tokens",path,ty[:,:r]/tnorm)
            bridge_key = ("bridge",task,m,r)
            if bridge_key not in cache:
                cache[bridge_key] = rotate(random_text,paired)[0]
            record(tag+"via_tokens",path@cache[bridge_key],target)
            # Independent unit Gaussian rows in the same retained chart.
            noise_key = ("noise",task,m,r)
            if noise_key not in cache:
                gen = np.random.default_rng(SEED+4+m+r)
                train_noise = unit(gen.standard_normal((m,r),dtype="f"))
                noise_q = unit(gen.standard_normal((count,r),dtype="f"))
                null_fit,_ = rotate(train_noise,paired)
                cache[noise_key] = noise_q@null_fit
            record(tag+"noise",cache[noise_key],target)
    return status,scores


def run_cell(n,d,base,ops,bounds,views,out,cache,extended):
    stamp = time.monotonic()
    tag = f"n{n}d{d}"
    with np.load(base/"graphs"/f"g{n}.npz") as g:
        j,w = g["j"],g["w"]
    root = base/"baths"
    if extended:
        k = operators(j,w,n)[0].astype("f")
        z,diag = solve(k,d,ops,LONG_STEPS)
        with (out/(tag+".npy")).open("xb") as f:
            np.save(f,z)
        diag["sha256"] = digest(out/(tag+".npy"))
    else:
        diag = json.loads((root/(tag+".json")).read_bytes())
        path = root/(tag+".npy")
        if diag["sha256"] != digest(path) or diag["pre_run_bundle_sha256"] != digest(root/"lock.json"):
            raise ValueError("Bath digest mismatch")
        z = np.load(path)
    if z.shape != (n,d):
        raise ValueError("Bath dimension mismatch")
    data, active = representations(z,diag["trace"][-1]["gamma"],j,w,bounds,ops)
    del z
    stats = dict(n=n,d=d,span=active,solver=diag,tasks={},
                 pre_run_bundle_sha256=digest(out/"lock.json"))
    arrays = {}
    for task in TASKS:
        stats["tasks"][task],result = evaluate(task,data.pop(task),views,n,d,cache)
        for key,r in result.items():
            arrays[task+"/"+key] = r
    raw = out/(tag+".npz")
    with raw.open("xb") as f:
        np.savez_compressed(f,**arrays)
    stats["raw_sha256"] = digest(raw)
    save(out/(tag+".json"),stats)
    print(tag, active, len(arrays), round(time.monotonic()-stamp,2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--extended",action="store_true")
    a = p.parse_args()
    base, out = a.base, a.out
    commit = clean()
    inp = base/"input"
    atlas = base/"spectral_prefix.npz"
    if digest(atlas) != SOURCES[atlas.name]:
        raise ValueError("Atlas mismatch")
    sources = ("input","graphs") if a.extended else ("input","graphs","baths")
    for sub in sources:
        verify(base/sub)
    bounds = json.loads((inp/"bounds.json").read_bytes())
    out.mkdir(exist_ok=False)
    tasks = LONG if a.extended else [(n,d) for n in SIZES for d in WIDTHS]
    save(out/"lock.json", dict(commit=commit, extended=a.extended, tasks=tasks,
         atlas=digest(atlas), manifests={k:digest(base/k/"manifest.json")
                                        for k in sources}))
    compile_ops(out/"local.so")
    ops = Ops(out/"local.so")
    views = text_views(inp,atlas,bounds)
    cache = {}
    for n,d in tasks:
        run_cell(n,d,base,ops,bounds,views,out,cache,a.extended)
    save(out/"manifest.json", {p.name:digest(p) for p in sorted(out.iterdir())
                               if p.suffix in (".json",".npz")})


if __name__ == "__main__":
    main()
