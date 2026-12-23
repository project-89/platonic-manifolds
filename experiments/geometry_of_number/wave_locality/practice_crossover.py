"""Post-run factorial attribution on the original practice split only."""
import argparse
from dataclasses import replace
from itertools import product
import json
import resource
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run
from run import d, p, s
from sensor_exchange import spatial, exchange

OUT = run.OUT/"practice_crossover"
LOCK = ("practice_crossover.py","CROSSOVER.md","sensor_exchange.py","lock.sha256")
LAWS = ("live","rational","tangent")
SCALES, TIMES, STRENGTHS = (1.,.45), (192.,6.), (.9,1.)
CELLS = tuple(product(range(2),repeat=3))


def endpoints():
    # These were already selected in the completed study. Never choose anew.
    dev = json.loads((run.OUT/"development.json").read_bytes())["grids"]
    for name,expected in (("live",p.C("live",.9,.12,192.)),("scaled",p.C("scaled",.45,.12,6.))):
        g = dev[name]
        if p.C(**g["candidates"][g["index"]]["params"]) != expected:
            raise ValueError("Unexpected development endpoint")


def predict(e,law,i,j,k):
    a = SCALES[i]
    c = p.C(law,STRENGTHS[k],.12,TIMES[j])
    x = replace(e,torque=a*e.torque,observed=a*e.observed)
    y,_ = p.assimilate(x,c)
    snap,_ = p.gaps(y,c)
    result = p.predict_probe(snap,c,d.PRACTICE_SITE,scale=a)[0]/a
    if law=="live" and i==j==k:
        original = c if i==0 else p.C("scaled",a,c.drag,c.knob)
        np.testing.assert_array_equal(result,p.predict(e,original,d.PRACTICE_SITE))
    return d.layout(result)


def summarize(y,truth):
    a,b = spatial(truth),spatial(y)
    values = {"local":s.loss(b[:,0],a[:,0])}
    for j,key in ((1,"shared"),(2,"instant")):
        r = exchange(a[:,0],a[:,j],b[:,0],b[:,j])
        values[key] = r["gain"]
        values["difference_"+key] = r["difference"]
    values["gain"] = (values["shared"]+values["instant"])/2
    return dict(means={k:float(v.mean()) for k,v in values.items()},
                rows={k:v.tolist() for k,v in values.items()})


def changes(cells):
    def gain(i,j,k):
        return np.array(cells[f"{i}{j}{k}"]["rows"]["gain"])
    g = np.stack([gain(*idx) for idx in CELLS]).reshape(2,2,2,-1)
    effects = dict(scale=g[1]-g[0],clock=g[:,1]-g[:,0],strength=g[:,:,1]-g[:,:,0],
                   scale_by_clock=g[1,1]-g[0,1]-g[1,0]+g[0,0])
    return {k:float(v.mean()) for k,v in effects.items()}


def execute(replay):
    started = perf_counter()
    run.source_check()
    endpoints()
    digest = run.hashes(HERE,LOCK)
    if digest!=(HERE/"crossover.sha256").read_bytes():
        raise ValueError("Crossover source changed")
    if replay:
        pin = json.loads((OUT/"manifest.json").read_bytes())["pin"]
    else:
        if run.git("status","--porcelain","--untracked-files=all"):
            raise ValueError("Clean repository required")
        pin = run.git("rev-parse","HEAD")
        OUT.mkdir(exist_ok=False)
    names = []
    def seal(name,data):
        if replay:
            if (OUT/name).read_bytes()!=data:
                raise ValueError("Mismatch "+name)
        else:
            with (OUT/name).open("xb") as f:
                f.write(data)
        names.append(name)

    seal("manifest.json",run.encode(dict(tier="PRELIMINARY / EXPLORATORY",pin=pin,
        seeds=d.PRACTICE,site=d.PRACTICE_SITE,pre_run_bundle_sha256=run.sha(digest),
        scales=SCALES,times=TIMES,stiffness=STRENGTHS,drag=.12,abstentions=0)))
    e,private = d.listen(d.PRACTICE,d.PRACTICE_SITE)
    if private.rows!=json.loads((HERE/"practice.json").read_bytes())["rows"]:
        raise ValueError("Practice inputs differ")
    seal("input.npz",run.arrays(vars(e)))
    seal("rows.json",run.encode(private.rows))
    forecasts = {}
    for law in (reversed(LAWS) if replay else LAWS):
        cells = {}
        for i,j,k in (reversed(CELLS) if replay else CELLS):
            cells[f"{i}{j}{k}"] = predict(e,law,i,j,k)
        seal(law+".npz",run.arrays(cells))
        forecasts[law] = cells
        print("matched" if replay else "stored",law,len(cells))
    truth,_,account = d.measure(private,d.PRACTICE_SITE)
    run.verify_source(account)
    seal("targets.npz",run.arrays(truth))
    summary = {}
    for law,results in forecasts.items():
        cells = {key:summarize(y,truth["free"]) for key,y in results.items()}
        summary[law] = dict(cells=cells,effects=changes(cells))
    seal("scores.json",run.encode(summary))
    if not replay:
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        seal("runtime.json",run.encode(dict(seconds=perf_counter()-started,
            peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024)))
        seal("receipts.sha256",run.hashes(OUT,names))
    if replay and run.hashes(OUT,names+["runtime.json"])!=(OUT/"receipts.sha256").read_bytes():
        raise ValueError("Crossover receipt mismatch")
    print("Practice only. Matched" if replay else "Practice only. Wrote",len(names),"files")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("write","replay"))
    execute(parser.parse_args().mode=="replay")
