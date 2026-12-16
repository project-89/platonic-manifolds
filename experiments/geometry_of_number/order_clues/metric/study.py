"""Finite metric controls for R-E. Static constructed charts, no substrate."""
from itertools import product
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from ...anonymous.study import TIER, require, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BOXES = ((3,4),(4,2),(4,3),(5,2))
SEEDS = tuple(range(892601,892609))
TARGETS = ("rotated","scaled","sheared")
FITS = ("orthogonal","similarity","linear")
SWEEP = ((8,4),(16,4),(32,4),(64,4),(128,4),
         (128,2),(128,8),(128,16),(128,32),(128,64),(128,127))
TOL = 1e-10


def basis(a):
    q,r = np.linalg.qr(a,mode="reduced")
    return q*np.sign(np.diag(r))


def fit(x,y):
    """Origin fixed. Row-vector maps, with a positive common scale for similarity."""
    require(np.linalg.matrix_rank(x)==x.shape[1],"Deficient source anchors")
    u,s,vh = np.linalg.svd(x.T@y)
    orthogonal = u@vh
    scale = s.sum()/np.sum(x*x)
    linear = np.linalg.lstsq(x,y,rcond=None)[0]
    require(scale>0 and np.linalg.matrix_rank(linear)==x.shape[1],"Singular fit")
    return np.stack([orthogonal,scale*orthogonal,linear])


def box(axes,cap,seed):
    rng = np.random.default_rng([seed,axes,cap])
    x = rng.permutation(np.array(list(product(range(cap+1),repeat=axes))[1:]))
    ix = rng.permutation(len(x))
    anchors,held = ix[:3*axes],ix[3*axes:]
    q = basis(rng.normal(size=(axes,axes)))
    stretch = np.eye(axes)
    stretch[0,1] = 1.
    targets = np.stack([q,2*q,stretch@q])
    fits = np.stack([fit(x[anchors],x[anchors]@a) for a in targets])
    return dict(x=x,anchors=anchors,held=held,targets=targets,fits=fits)


def distances(x):
    i,j = np.triu_indices(len(x),1)
    return np.linalg.norm(x[i]-x[j],axis=1)


def error(d):
    return dict(mean=float(np.abs(d-1).mean()),worst=float(np.abs(d-1).max()))


def report_box(x,anchors,held,targets,fits):
    n,k = x.shape
    require(np.array_equal(np.sort(np.r_[anchors,held]),np.arange(n)),"Identity split")
    require(np.unique(x,axis=0).shape==(n,k),"Duplicate chart point")
    require(np.linalg.matrix_rank(x[anchors])==k and
            np.linalg.matrix_rank(x[held]-x[held[0]])==k,"Degenerate split")
    a,b = np.triu_indices(n)
    sums = x[a]+x[b]
    ok = (sums<=x.max()).all(axis=1)
    lookup = {tuple(row):i for i,row in enumerate(x)}
    c = [lookup[tuple(row)] for row in sums[ok]]
    result = {}
    for label,m,maps in zip(TARGETS,targets,fits):
        y = x@m
        closure = float(np.abs(y[a[ok]]+y[b[ok]]-y[c]).max())
        d = distances(y[held])
        scores = {}
        for name,mapping in zip(FITS,maps):
            require(np.linalg.matrix_rank(mapping)==k,"Rank loss")
            z = x[held]@mapping
            scores[name] = dict(**error(distances(z)/d),
                relative_position=float(np.linalg.norm(z-y[held])/np.linalg.norm(y[held])))
        result[label] = dict(closure=closure,fits=scores)
    return result


def simplex(draw,n,d):
    """A Haar frame in the centered hyperplane. Use the analytic RMS normalization."""
    require(1<=d<n,"Simplex dimension")
    x = draw[:n,:d]
    return basis(x-x.mean(0))*np.sqrt((n-1)/(2*d))


def report_simplex(points):
    n,d = points.shape
    dist = distances(points)
    require(abs(np.mean(dist**2)-1)<TOL,"Normalization")
    return dict(**error(dist),minimum=float(dist.min()),maximum=float(dist.max()),
        rms_squared_error=float(np.sqrt(np.mean((dist**2-1)**2))),
        lower_bound=float(np.sqrt((n-1-d)/(n*d))))


def trial(seed):
    arrays = {}
    for j,(axes,cap) in enumerate(BOXES):
        for key,v in box(axes,cap,seed).items():
            arrays[f"box{j}_{key}"] = v
    draw = np.random.default_rng([seed,0]).normal(size=(128,127))
    for j,(n,d) in enumerate(SWEEP):
        arrays[f"simplex{j}"] = simplex(draw,n,d)
    require(all(np.isfinite(a).all() for a in arrays.values()),"Nonfinite observation")
    return arrays


def summarize(folder):
    seal = json.loads((folder/"lock.json").read_bytes())
    require(sha(folder/"pre.json")==seal["pre_run_bundle_sha256"],"Pre-run digest")
    boxes,simplices = [],[]
    for seed in SEEDS:
        file = folder/f"{seed}.npz"
        require(sha(file)==seal["files"][file.name],"Changed input")
        with np.load(file) as archive:
            for j,(axes,cap) in enumerate(BOXES):
                row = report_box(*(archive[f"box{j}_{key}"]
                         for key in ("x","anchors","held","targets","fits")))
                boxes.append(dict(seed=seed,axes=axes,cap=cap,targets=row))
            for j,(n,d) in enumerate(SWEEP):
                row = report_simplex(archive[f"simplex{j}"])
                simplices.append(dict(seed=seed,n=n,d=d,**row))

    chart = {}
    for target in TARGETS:
        chart[target] = {}
        for fit_name in FITS:
            cells = [b["targets"][target]["fits"][fit_name] for b in boxes]
            chart[target][fit_name] = dict(
                mean=float(np.mean([c["mean"] for c in cells])),
                worst=max(c["worst"] for c in cells),
                smallest_worst=min(c["worst"] for c in cells),
                largest_position_error=max(c["relative_position"] for c in cells))
    stress = []
    for n,d in SWEEP:
        cells = [c for c in simplices if (c["n"],c["d"])==(n,d)]
        stress.append(dict(n=n,d=d,mean=float(np.mean([c["mean"] for c in cells])),
            worst=max(c["worst"] for c in cells),lower_bound=cells[0]["lower_bound"],
            smallest_rms_squared_error=min(c["rms_squared_error"] for c in cells)))
    passed = (
        all(t["closure"]<TOL for b in boxes for t in b["targets"].values())
        and all(chart[t][f]["worst"]<TOL and chart[t][f]["largest_position_error"]<TOL
                for j,t in enumerate(TARGETS) for f in FITS[j:])
        and all(chart[t][f]["smallest_worst"]>1e-3
                for j,t in enumerate(TARGETS) for f in FITS[:j])
        and all(c["rms_squared_error"]+TOL>=c["lower_bound"] for c in simplices)
        and stress[-1]["worst"]<TOL)
    return dict(tier=TIER,seal=sha(folder/"lock.json"),passed=passed,
                chart=chart,stress=stress,boxes=boxes,simplices=simplices)


def run(folder):
    start = perf_counter()
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    require(not git("status","--porcelain"),"Clean checkout required")
    folder.mkdir()
    write(folder/"pre.json",dict(tier=TIER,commit=git("rev-parse","HEAD"),
        protocol=sha(HERE/"PROTOCOL.md"),source=sha(Path(__file__)),numpy=np.__version__,
        boxes=BOXES,sweep=SWEEP,seeds=SEEDS,targets=TARGETS,fits=FITS))
    for seed in SEEDS:
        np.savez_compressed(folder/f"{seed}.npz",**trial(seed))
    write(folder/"lock.json",dict(pre_run_bundle_sha256=sha(folder/"pre.json"),
        files={p.name:sha(p) for p in sorted(folder.glob("*.npz"))}))
    write(folder/"report.json",summarize(folder))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(peak_rss_bytes=rss if sys.platform=="darwin" else 1024*rss,
        seconds=perf_counter()-start,digest=sha(folder/"report.json"))))


if __name__=="__main__":
    if len(sys.argv)==2:
        run(Path(sys.argv[1]))
    elif len(sys.argv)==3 and sys.argv[1]=="--check":
        dest = Path(sys.argv[2])
        require(summarize(dest)==json.loads((dest/"report.json").read_bytes()),"Summary changed")
        print(sha(dest/"report.json"))
    else:
        raise SystemExit("study [--check] DEST")
