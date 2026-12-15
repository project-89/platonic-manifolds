"""Post hoc fixed-map decomposition of the pair subtraction sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np

from .measure import i,N,TARGETS,inputs
from .panel import HERE,TIER,clean,digest,save
from .report import describe,load_arm,samples


def run(dest):
    stamp = clean()
    src = HERE/"scores"
    _,_,_,langs,bands = inputs()
    lock = json.loads((src/"lock.json").read_bytes())
    if digest(src/"charts.npz")!=lock["files"]["charts.npz"]:
        raise ValueError("Chart seal")
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,prior=digest(src/"lock.json"),
        plan=digest(Path(__file__).with_name("DIAGNOSTIC.md"))))
    with np.load(src/"charts.npz") as z:
        d,r,paired = z["descriptor"],z["residual"],z["paired"]
    correction = -d@(np.linalg.pinv(d[:N],rcond=1e-10)@r[:N])
    np.testing.assert_allclose(r+correction,paired,rtol=0,atol=1e-12)
    data = {}
    for target in TARGETS:
        for key,test in (("residual",r[N:]),("correction",correction[N:])):
            x = np.vstack((paired[:N],test))
            scores = i.crossed(x,i.wording(langs,target),bands,i.old.signs())["scores"]
            data[target+"_"+key] = scores.mean(0)
    np.savez_compressed(dest/"terms.npz",**data)


def report(dest):
    groups,prior,_,_,_ = inputs()
    body = dict(tier=TIER,post_hoc=True,pre_run_bundle_sha256=digest(dest/"pre.json"),
                raw=digest(dest/"terms.npz"))
    with np.load(dest/"terms.npz") as z:
        for target in TARGETS:
            residual = z[target+"_residual"]
            correction = z[target+"_correction"]
            total,_ = load_arm(HERE/"scores"/(target+"_paired.npz"),residual.shape[1])
            np.testing.assert_allclose(residual+correction,total,rtol=0,atol=1e-11)
            body[target] = {}
            for k,ix,w in samples(groups,prior):
                if k in ("fresh","previous","distant"):
                    body[target][k] = {key:describe(x[:,ix],w) for key,x in (
                        ("residual",residual),("correction",correction),("total",total))}
    return body


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run",type=Path)
    dest = cli.parse_args().run
    if dest is None:
        dest = HERE/"diagnostic"
    else:
        run(dest)
        save(dest/"report.json",report(dest))
    body = report(dest)
    if (dest/"report.json").read_text()!=json.dumps(body,sort_keys=True,indent=1,allow_nan=False)+"\n":
        raise ValueError("Recomputation changed")
    for k,detail in body["qwen"].items():
        print(k,{a:tuple(round(b[q],5) for q in ("accuracy","gain","tail")) for a,b in detail.items()})
