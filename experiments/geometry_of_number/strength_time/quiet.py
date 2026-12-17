"""Post hoc transport diagnostic on the locked archives. No new trajectories or reader fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e

DATA = Path(__file__).resolve().parents[3]/"results/geometry_of_number/strength_time"
RAW = "c46e08083aa2761de6166a86f93248c57db05a93382d0c769602641c59b92030"
NAMES = ("low","unit","high")


def flow(k):
    return i1e(k)/i0e(k)-k/4


def winding(k,sites,order):
    """Integrate 1/f directly over each opposed edge pair, avoiding a large common reference."""
    a,b = sites,np.roll(sites,-1,axis=1)
    u,v = (np.take_along_axis(k,i,axis=1) for i in (16*a+b,16*b+a))
    x,w = np.polynomial.legendre.leggauss(order)
    pts = ((u+v)[...,None]+(u-v)[...,None]*x)/2
    speed = flow(pts)
    if not np.all(speed>0):
        raise ValueError("quiet quadrature outside positive branch")
    return ((u-v)/2*((1/speed)@w)).sum(axis=1)


def raw(k,sites):
    a,b = sites,np.roll(sites,-1,axis=1)
    return (np.take_along_axis(k,16*a+b,axis=1)-np.take_along_axis(k,16*b+a,axis=1)).sum(axis=1)


def check(folder):
    manifest = (folder/"receipts.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest()!=RAW:
        raise ValueError("wrong run")
    for line in manifest.decode().splitlines():
        digest,name = line.split()
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)


def analyze(folder):
    check(folder)
    report = json.loads((folder/"report.json").read_text())
    with np.load(folder/"design.npz",allow_pickle=False) as data:
        sites,waits,offsets,knots = (data[k] for k in ("sites","waits","offsets","knots"))
    rows = []
    for mode in ("live","fine"):
        for name,offset in zip(NAMES,offsets):
            with np.load(folder/f"prefix_{mode}_{name}.npz",allow_pickle=False) as pre:
                k0 = pre["K"][-1,0::3]
                y0 = raw(k0,sites)
                a0 = winding(k0,sites,32)
                for w in waits:
                    with np.load(folder/f"{mode}_{name}_{w}.npz",allow_pickle=False) as end:
                        k = end["K"][-1]
                    # First turn alone, then silent. The late-only history is the converse.
                    early = k[4::9]
                    late = k[6::9]
                    y1 = raw(early,sites)
                    rest = winding(pre[f"wait_{w}"][0::3],sites,32)
                    a1 = winding(early,sites,32)
                    quadrature = np.abs(a1-winding(early,sites,16))
                    y2 = raw(late,sites)
                    mu = early.mean(axis=1)
                    # First order around the common mean at each endpoint, not an exact invariant.
                    est = y0*flow(mu)/flow(k0.mean(axis=1))
                    for i in range(len(sites)):
                        rows.append(dict(mode=mode,start=name,w=int(w),offset=int(w+offset),cue=i,
                                         y0=y0[i],a0=a0[i],early=y1[i],late=y2[i],mean=mu[i],
                                         after_wait=rest[i],after_silence=a1[i],quad_gap=quadrature[i],
                                         estimate=est[i],relative_error=abs(est[i]/y1[i]-1)))
    triples = []
    for mode in ("live","fine"):
        for w in waits[1:-1]:
            for cue in range(len(sites)):
                group = [r for r in rows if (r["mode"],r["offset"],r["cue"])==(mode,w,cue)]
                if [r["start"] for r in group]!=list(NAMES):
                    raise ValueError("matched set")
                triples.append(dict(mode=mode,offset=int(w),cue=cue,
                                    ratio=group[0]["early"]/group[-1]["early"],
                                    late_span=float(np.ptp([r["late"] for r in group]))))
    slope = float(np.max(np.abs(np.diff(knots[:,1])/np.diff(knots[:,0]))))
    transfer = []
    for a,z,far in (("local","z","remote_z"),("matched","matched_z","far_z")):
        for changed in (True,False):
            eligible = [r for r in report["rows"] if (not changed or r["start"]!="unit")
                        and r["pred"][a]["guess"]==r["truth"] and r["pred"][a]["robust"]]
            margin = [r["pred"][a]["slack"]-slope*abs(r[z]-r[far]) for r in eligible]
            transfer.append(dict(arm=a,changed_only=changed,n=len(eligible),
                                 sufficient=sum(x>1e-12 for x in margin),min_margin=min(margin)))
    return dict(tier="PRELIMINARY / EXPLORATORY",post_hoc=True,raw_manifest_sha256=RAW,rows=rows,
                triples=triples,transfer=transfer,max_slope=slope,
                max_change=max(max(abs(r[k]-r["a0"]) for k in ("after_wait","after_silence")) for r in rows),
                max_relative=max(r["relative_error"] for r in rows),
                max_quad_gap=max(r["quad_gap"] for r in rows))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args = ap.parse_args()
    results = analyze(DATA/"run")
    text = json.dumps(results,allow_nan=False,indent=2,sort_keys=True)+"\n"
    path = DATA/"quiet.json"
    if args.write:
        with path.open("x") as out:
            out.write(text)
    if path.read_text()!=text:
        raise ValueError("quiet rescore mismatch")
    print({k:v for k,v in results.items() if k not in ("rows","triples")})
