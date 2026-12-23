"""Exploratory probe-boundary forks on the archived local devices, no fitting."""
import argparse
from pathlib import Path
import sys
import json

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (HERE, OUT, SITE_T, Config, arrays, code, git, hashes, old_scores as s,
                    p, d, sha)
from profiles import inner

ARCHIVE = "8088220571ddcfda9fd19df44a4227f064a384d0"
DEST = OUT/"cancellation"
NOMINAL = .9


def raw(name):
    with np.load(OUT/(name+".npz"),allow_pickle=False) as f:
        return dict(f)


def local(snap):
    # device x material x side x gap is flattened in the original archive
    return snap.reshape(3,-1,3,2,3,d.N)[:,:,0].reshape(3,-1,d.N)


def window(a):
    return a.reshape(-1,2,3,3,d.WINDOW)


def material(rows):
    def column(name):
        return np.asarray([r[name] for r in rows]).reshape(len(rows),-1).repeat(6,axis=0)
    return d.Material(*(column(k) for k in ("k","alpha","drag","cost","tau")),
                      np.zeros((len(rows)*6,1)))


def transplant(snap,motion):
    y = snap.copy()
    y[:2] = motion
    return y


def source_fork(y,m,steps):
    torque = np.tile(d.probe(SITE_T),(1,y.shape[1],1))
    _,values,work = d.evolve(d.fork(y),torque,m.repeat(3),steps,SITE_T)
    return window(d.readout(values)),work


def forced_rhs(y,u,c,a):
    # Old CLR plus a signed external torque that replaces only the force law.
    angle = y[0]@p.B.T
    extra = (y[2]*(np.sin(angle)-angle/np.sqrt(1.+NOMINAL*(angle/a)**2)))@p.B
    slope,work = p.old.derivative(y,u+extra,c,account=True)
    return slope,np.vstack((work,np.sum(y[1]*extra,axis=1)))


def writer_fork(snap,cfg,steps,replace_force):
    c = p.C("live",cfg.k,cfg.drag,cfg.tau)
    if not replace_force:
        values,work = p.predict_probe(snap,c,SITE_T,steps,True,scale=cfg.scale)
        return window(values/cfg.scale),work
    y = d.fork(snap)
    initial = p.score(y,c)
    torque = np.tile(cfg.scale*d.probe(SITE_T),(1,snap.shape[1],1))
    totals = np.zeros((4,y.shape[1]))
    samples = []
    h = d.DT/steps
    for u in torque:
        for _ in range(steps):
            a,w = forced_rhs(y,u,c,cfg.scale)
            b,r = forced_rhs(y+.5*h*a,u,c,cfg.scale)
            f,z = forced_rhs(y+.5*h*b,u,c,cfg.scale)
            g,v = forced_rhs(y+h*f,u,c,cfg.scale)
            y = y+(h/6)*(a+2*b+2*f+g)
            if not np.isfinite(y).all() or y[2].min()<=0:
                raise ValueError("Invalid probe state")
            totals += (h/6)*(w+2*r+2*z+v)
        samples.append(y[0,:,SITE_T])
    change = p.score(y,c)-initial
    residual = change+totals[0]-totals[1]-totals[2]
    return window(d.readout(np.stack(samples))/cfg.scale),np.vstack((totals,change,residual))


def simulate(tag,cfg):
    scale = 1 if tag=="base" else 2
    rows = json.loads((OUT/(tag+"_rows.json")).read_bytes())
    m = material(rows)
    material_state = local(raw(tag+"_source")["true_gap"])
    guided_state = local(raw(tag+"_writer")["snapshots"])
    c = p.C("live",cfg.k,cfg.drag,cfg.tau)
    waves,balances = {},{}
    for name,motion in [("intact",material_state[:2]),("rest",0.),
                        ("estimated",guided_state[:2]/cfg.scale)]:
        y = transplant(material_state,motion)
        key = "target_"+name
        balances[key+"_jump"] = d.potential(y,m)-d.potential(material_state,m)
        waves[key],balances[key] = source_fork(y,m,scale*d.STEPS)
    for label in ("native","changed"):
        for name,motion in [("intact",guided_state[:2]),("rest",0.),
                            ("exact",material_state[:2]*cfg.scale)]:
            y = transplant(guided_state,motion)
            key = label+"_"+name
            balances[key+"_jump"] = p.score(y,c)-p.score(guided_state,c)
            waves[key],balances[key] = writer_fork(y,cfg,scale*p.STEPS,label=="changed")
    return waves,balances

def cos(a,b):
    z = s.rms(a)*s.rms(b)
    return np.divide(inner(a,b),z,out=np.zeros_like(z),where=z>0.)


def analyze(tag,waves,balances):
    truth = raw(tag+"_targets")
    pred = raw(tag+"_forecast_guided")["y"][:,0]
    diff = max(float(np.max(abs(waves[k]-y))) for k,y in
               (("target_intact",truth["free"][:,0]),("target_rest",truth["rest"][:,0]),
                ("native_intact",pred)))
    ledger = max(float(abs(v[-1]).max()) for k,v in balances.items() if not k.endswith("_jump"))
    if (diff>2.e-12 or ledger>1.e-5 or
        not all(np.isfinite(v).all() for v in (*waves.values(),*balances.values()))):
        raise ValueError("Reconstruction, accounting or finiteness")
    y = {k:s.side(v) for k,v in waves.items()}
    true,rest = y["target_intact"],y["target_rest"]
    motion = true-rest
    den = s.energy(true)+s.FLOOR**2
    ranked = np.argsort(-s.loss(y["native_intact"],true))
    tail = ranked[:10]
    groups = {"all":np.arange(len(true)),"tail":tail,"other":ranked[10:]}
    def stats(x):
        return dict(values=x.tolist(),**{g:dict(mean=float(x[i].mean()),
                   median=float(np.median(x[i])),total=float(x[i].sum())) for g,i in groups.items()})
    ref = dict(true_rms=stats(s.rms(true)),reset_rms=stats(s.rms(rest)),
               residual_rms=stats(s.rms(motion)),alignment=stats(cos(motion,rest)))
    scores = {}
    for name,answer in y.items():
        if name in ("target_intact","target_rest"):
            continue
        reference = y[name.split("_")[0]+"_rest"]
        delta = answer-reference
        memory_error = reference-rest
        movement_error = delta-motion
        memorized = s.energy(memory_error)/den
        moving = s.energy(movement_error)/den
        cross = 2.*inner(memory_error,movement_error)/den
        loss = s.loss(answer,true)
        np.testing.assert_allclose(loss,memorized+moving+cross,atol=1.e-12,rtol=1.e-12)
        scores[name] = dict(loss=stats(loss),mse=stats(s.energy(answer-true)),
                late=stats(s.loss(answer[:,-1],true[:,-1])),rms=stats(s.rms(answer)),
                reset_loss=stats(s.loss(reference,rest)),alignment=stats(cos(delta,motion)),
                projected_motion=stats(inner(delta,motion)/s.energy(motion)),
                motion_norm_ratio=stats(s.rms(delta)/s.rms(motion)),
                memory_term=stats(memorized),motion_term=stats(moving),cross_term=stats(cross))
    return dict(top_ten_indices=tail.tolist(),max_reconstruction_error=diff,
                max_ledger_residual=ledger,source=ref,arms=scores)


def main(replay):
    # This is deliberately downstream of every test forecast and both resolutions.
    pin = git("rev-parse","HEAD")
    if not replay:
        if git("status","--porcelain","--untracked-files=all"):
            raise ValueError("Clean checkout required for the diagnostic")
        DEST.mkdir(exist_ok=False)
    else:
        pin = json.loads((DEST/"manifest.json").read_bytes())["pin"]
    names = []
    def record(name,data):
        if replay:
            if (DEST/name).read_bytes()!=data:
                raise ValueError("Replay mismatch "+name)
        else:
            with (DEST/name).open("xb") as f:
                f.write(data)
        names.append(name)
    dev = json.loads((OUT/"development.json").read_bytes())["grids"]["guided"]
    cfg = Config(*dev["candidates"][dev["index"]]["params"])
    if cfg!=Config(.55,6.):
        raise ValueError("Unexpected guided settings")
    lock = (HERE/"diagnostic.sha256").read_bytes()
    entries = [v.split("  ",1)[1] for v in lock.decode().splitlines()]
    if hashes(HERE,entries)!=lock:
        raise ValueError("Diagnostic source changed")
    record("manifest.json",code(dict(tier="PRELIMINARY / EXPLORATORY",pin=pin,parent=ARCHIVE,
              pre_run_bundle_sha256=sha(lock),coeff=NOMINAL,settings=vars(cfg),
              primary_digests=sha((OUT/"receipts.sha256").read_bytes()))))
    for tag in ("base","fine"):
        waves,balances = simulate(tag,cfg)
        record(tag+"_traces.npz",arrays(waves))
        record(tag+"_balances.npz",arrays(balances))
        report = analyze(tag,waves,balances)
        record(tag+"_scores.json",code(report))
        print(tag,"reconstruction",report["max_reconstruction_error"],
              "ledger",report["max_ledger_residual"],flush=True)
    record("receipts.sha256",hashes(DEST,names))
    print("matched" if replay else "wrote",len(names),"files")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("run","replay"))
    main(parser.parse_args().mode=="replay")
