"""Compute raw directed name margins on a fixed graph and fixed test identities."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from experiments.molecular_2d_anchors.bundle import ROOT, TIER, clean
from experiments.molecular_2d_anchors.measure import checked
from experiments.molecular_2d_anchors.projection import polar
from experiments.molecular_2d_coverage.run import shuffles, PRIOR, ANCHORS, pins
from experiments.molecular_2d_intervention.maps import _chart
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_matrix.views import rotate, unit
from .prepare import PANEL, reference_sets

HERE = ROOT/"results/molecular_2d_contrasts"


def load_panel():
    return json.loads(checked(HERE/"panel/panel.json", PANEL))


def edges(p):
    """First primary triples, then crossed comparisons, then strict pairs."""
    trip = [(i,j) for a in p["triples"] for i in a for j in a if i!=j]
    cross = [(i,j) for c in p["crossed"] for k in c["indices"][1:]
             for i,j in ((c["indices"][0],k),(k,c["indices"][0]))]
    strict = [(i,j) for a,b in p["strict_pairs"] for i,j in ((a,b),(b,a))]
    return np.asarray(trip + cross + strict)


def dot(x,y):
    return np.einsum("ij,ij->i",x,y)


def directed(z,t,ij):
    i,j = ij.T
    return dot(z[i],t[i]-t[j])


def reference_check(refs):
    pin = pins(PRIOR,ANCHORS)["qwen-7.zip"]
    with ZipFile(BytesIO(checked(PRIOR/"qwen-7.zip",pin))) as z:
        old = np.load(BytesIO(z.read("scores.npz")))["refs"].astype(float).reshape(768,-1)
    raw = dot(unit(refs),unit(old))
    centered = dot(unit(refs-refs.mean(0)),unit(old-old.mean(0)))
    if raw.min() <= .95 or raw.mean() <= .99:
        raise ValueError("Reference parity")
    return dict(raw=raw,centered=centered)


def targets(work, data):
    rec = json.loads((work/"qwen.json").read_bytes())
    if (rec["input_sha256"] != digest(work/"prompts.npz")
            or rec["output_sha256"] != digest(work/"qwen.npz") or rec["cut"] != 7):
        raise ValueError("Qwen state pin")
    states = np.load(work/"qwen.npz")["states"].astype(float)
    ref = states[:768].reshape(768,-1)
    test = states[768:].reshape(len(states)-768,-1)
    parity = reference_check(ref)
    y, mu, basis = _chart(ref)
    t = unit(test-mu) @ basis
    spell = data["spelling_q"] @ rotate(data["spelling_x"],y)[0]
    center = (mu + np.linalg.norm(ref-mu,axis=1).mean() * (spell @ basis.T)).astype(np.float32)
    return y,t,unit(test-center) @ basis,spell,parity


def spans(x,q,sets):
    energy, normalized = [], []
    for ix in sets:
        _,s,vt = np.linalg.svd(x[ix],full_matrices=False)
        b = vt[s > s[0]*1e-10].T
        z = (q @ b) @ b.T
        energy.append(dot(z,z))
        normalized.append(unit(z))
    return np.stack(energy),normalized


def measure(work, dest):
    commit = clean()
    dest.mkdir()
    panel = load_panel()
    ij = edges(panel)
    sets = reference_sets()
    meta = json.loads((work/"inputs.json").read_bytes())
    for k,v in meta["files"].items():
        if digest(work/k)!=v:
            raise ValueError(k)
    lock = json.loads((work/"lock.json").read_bytes())
    if lock["panel"] != PANEL or lock["indices"] != sets.tolist():
        raise ValueError("Unexpected fits")
    save(dest/"pre.json", dict(tier=TIER,commit=commit,inputs=digest(work/"inputs.json"),
                               qwen=digest(work/"qwen.json"),panel=PANEL))
    data = dict(np.load(work/"charts.npz"))
    y,t,residual,spell,parity = targets(work,data)
    x,q = data["live_x"],data["live_q"]
    energy, projected = spans(x,q,sets)
    out = dict(edges=ij,index=sets,energy=energy,**parity)
    i,j = ij.T
    for key,train,truth in (("state",y,t),("atlas",data["zeronn_x"],data["zeronn_q"])):
        def keep(arm,values):
            out[key+"_"+arm] = np.asarray(values)
        # Factor the full map once to freeze orientation for the diagnostic.
        rotation = rotate(x,train)[0]
        full,_,rank = polar(x,train,q)
        if rank != x.shape[1]:
            raise ValueError("Incomplete reference orientation")
        np.testing.assert_allclose(q @ rotation,full,atol=1e-10,rtol=0)
        keep("full",directed(full,truth,ij))
        keep("projected",[directed(z @ rotation,truth,ij) for z in projected])
        keep("contrast",np.linalg.norm(truth[i]-truth[j],axis=1))
        live = [polar(x[ix],train[ix],q)[0] for ix in sets]
        margins = np.stack([directed(z,truth,ij) for z in live])
        keep("live",margins)
        # Evaluate the Lean identity with independent score differences.
        for k,z in enumerate(live[1:],1):
            change = live[0][i]-z[i]
            np.testing.assert_allclose(margins[0]-margins[k],
                dot(change,truth[i])-dot(change,truth[j]),atol=1e-12,rtol=0)
        for arm in ("fixed","fp"):
            keep(arm,[directed(polar(data[arm+"_x"][ix],train[ix],data[arm+"_q"])[0],
                               truth,ij) for ix in sets])
        ix = sets[0]
        wrong = [polar(x[ix],train[ix[p]],q)[0] for p in shuffles(len(ix))]
        keep("shuffle",[directed(z,truth,ij) for z in wrong])
        if key == "state":
            keep("spelling",directed(spell,truth,ij))
            keep("residual",[directed(z,residual,ij) for z in live])
            keep("residual_shuffle",[directed(z,residual,ij) for z in wrong])
        else:
            keep("gaussian",[directed(polar(x[ix],data[k+"_x"][ix],q)[0],data[k+"_q"],ij)
                             for k in (f"gaussian{a}" for a in range(8))])
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite raw output")
    np.savez_compressed(dest/"margins.npz",**out)
    save(dest/"lock.json",dict(tier=TIER, pre_run_bundle_sha256=digest(dest/"pre.json"),
                                margins=digest(dest/"margins.npz")))
    print("Raw margins",len(ij),digest(dest/"lock.json"))


if __name__ == "__main__":
    measure(*map(Path,sys.argv[1:]))
