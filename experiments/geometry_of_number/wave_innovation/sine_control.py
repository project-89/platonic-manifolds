"""Practice-only post-hoc test of an observer without the source material law."""
import json
from pathlib import Path
import sys
import argparse
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (Config, HERE, PRACTICE, SITE_P, OUT, code, d, p, arrays, hashes,
                    git, sha, verify_source, SIDES)
import writer as w
import judge
import estimator as x

DEST = OUT/"sine_control"
CFG = Config(.55,6.)
H = p.old.H
I = np.eye(2*d.N)


def innovations():
    """Use the existing linear tracking observer and its own innovation variance."""
    turn,_,gain = p.old.observer(CFG.k,CFG.drag)
    noise = .008**2*(I[:,d.N:]@I[:,d.N:].T)
    measurement = d.SIGMA**2*np.eye(4)
    cov = np.zeros_like(I)
    inv = []
    for update in gain:
        cov = turn@cov@turn.T+noise
        s = H@cov@H.T+measurement
        inverse = np.linalg.inv(s)
        np.testing.assert_allclose(cov@H.T@inverse,update,rtol=1.e-11,atol=1.e-14)
        inv.append(inverse)
        left = I-update@H
        cov = left@cov@left.T+update@measurement@update.T
    return gain,inv


def mechanics(y,u):
    disp,velocity = np.split(y,2,axis=1)
    tension = np.sin(CFG.scale*(disp@p.B.T))/CFG.scale
    return np.hstack((velocity,u-CFG.drag*velocity-tension@p.B))


def sine_reference(e,steps):
    """Physical positions, unit-strength sine reference and conditional edge shifts."""
    n = e.observed.shape[1]
    gain,inverses = innovations()
    angle = CFG.scale
    eta,_ = p.old.rates(p.C("live",1.,CFG.drag,CFG.tau))
    coefficient = CFG.tau*eta*p.old.ratio(1.)
    f = np.exp(-.5*d.DT/CFG.tau)
    h = d.DT/steps
    y = np.zeros((n,2*d.N))
    latent = np.zeros((n,d.N))
    tangent = np.zeros((n,2*d.N,d.N))
    records = dict(alignment=[],power=[],innovation=[])
    for u,z,g,inverse in zip(e.torque,e.observed,gain,inverses,strict=True):
        mid = y+.5*d.DT*mechanics(y,u)
        diff = angle*(mid[:,:d.N]@p.B.T)
        cosine = np.cos(diff)
        midpoint = f*latent+(1.-f)*coefficient*(1.-cosine)
        latent = f*midpoint+(1.-f)*coefficient*(1.-cosine)
        rate = np.zeros((n,2*d.N,2*d.N))
        rate[:,:d.N,d.N:] = np.eye(d.N)
        rate[:,d.N:,d.N:] = -CFG.drag*np.eye(d.N)
        rate[:,d.N:,:d.N] = -p.B.T@(cosine[:,:,None]*p.B)
        a = d.DT*rate
        turn = I+a+.5*(a@a)
        src = np.zeros_like(tangent)
        src[:,d.N:] = p.B.T*(midpoint*np.sin(diff)/angle)[:,None,:]
        tangent = turn@tangent+d.DT*(src+.5*(a@src))
        shift = H@tangent
        for _ in range(steps):
            b = mechanics(y,u)
            c = mechanics(y+.5*h*b,u)
            r = mechanics(y+.5*h*c,u)
            v = mechanics(y+h*r,u)
            y = y+(h/6)*(b+2*c+2*r+v)
        residual = z-y[:,d.VISIBLE]
        records["innovation"].append(residual)
        records["alignment"].append(np.sum(shift*(inverse@residual[:,:,None]),axis=1))
        records["power"].append(np.sum(shift*(inverse@shift),axis=1))
        y += residual@g.T
        tangent = (I-g@H)@tangent
    return y,{k:np.stack(v) for k,v in records.items()}


def generate(steps):
    e,private = d.listen(PRACTICE,SITE_P,d.STEPS*steps)
    sub = p.STEPS*steps
    y,raw = sine_reference(e,sub)
    # The new reference trajectory must be the matched frozen control.
    from dataclasses import replace
    scaled = replace(e,torque=CFG.scale*e.torque,observed=CFG.scale*e.observed)
    old,_ = p.old.assimilate(scaled,p.C("frozen",1.,CFG.drag),sub)
    np.testing.assert_allclose(y,np.hstack(old[:2])/CFG.scale,atol=1.e-12,rtol=1.e-12)
    q = x.gate(raw)
    # No simultaneous observation or future data can affect this gate.
    altered = e.observed.copy()
    altered[60:] += .1
    _,changed = sine_reference(replace(e,observed=altered),sub)
    np.testing.assert_array_equal(x.gate(changed)[:61],q[:61])
    ref = x.gate(x.fit(e,steps=sub,trace=True)[2])
    inputs = dict(sine=q,reference=ref)
    arms = dict(strain=w.predict(e,CFG,np.ones_like(q),SITE_P,sub))
    for name,gate in inputs.items():
        arms[name] = w.predict(e,CFG,gate,SITE_P,sub)
        for j,side in enumerate(SIDES,1):
            arms[name+"_"+side] = w.predict(e,CFG,w.pair_gate(gate,j),SITE_P,sub)
    truth,_,work = d.measure(private,SITE_P,d.STEPS*steps)
    verify_source(work)
    return ({k:d.layout(v) for k,v in arms.items()},truth,dict(**inputs,**raw))


def score(arms,truth,trace):
    source,rows = judge.metrics(truth,arms)
    results = {}
    for name in ("reference","sine","strain"):
        r = rows[name]
        metrics = {k:float(v.mean()) for k,v in r.items()}
        if name!="strain":
            gate = trace[name][-1]
            ind = np.arange(len(gate))
            driven = gate[ind,(SITE_P+1+4*(ind%2))%d.N].reshape(-1,3,2)
            metrics["last_driven"] = driven.mean((0,2)).tolist()
            for side in SIDES:
                own = r["own_"+side]
                other = rows[name+"_"+side]["own_"+side]
                metrics["wins_"+side] = int((own<.98*other).sum())
        for side in SIDES:
            metrics["false_ratio_"+side] = float(r["excess_"+side].mean()/source["local"].mean())
        results[name] = metrics
    return dict(means=results,rows=judge.table(source,rows))


def main(replay):
    lock = (HERE/"sine.sha256").read_bytes()
    if hashes(HERE,[l.split("  ",1)[1] for l in lock.decode().splitlines()])!=lock:
        raise ValueError("Observer source changed")
    if not replay:
        if git("status","--porcelain","--untracked-files=all"):
            raise ValueError("Clean checkout required")
        pin = git("rev-parse","HEAD")
        DEST.mkdir(exist_ok=False)
    else:
        pin = json.loads((DEST/"manifest.json").read_bytes())["pin"]
    names = []
    def save(name,value):
        if replay:
            if (DEST/name).read_bytes()!=value:
                raise ValueError(name)
        else:
            with (DEST/name).open("xb") as f:
                f.write(value)
        names.append(name)
    save("manifest.json",code(dict(tier="PRELIMINARY / EXPLORATORY",pin=pin,
            pre_run_bundle_sha256=sha(lock),seeds=PRACTICE,settings=vars(CFG),site=SITE_P)))
    for tag,scale in (("base",1),("fine",2)):
        arms,truth,trace = generate(scale)
        save(tag+"_traces.npz",arrays(arms))
        save(tag+"_targets.npz",arrays(truth))
        save(tag+"_observer.npz",arrays(trace))
        save(tag+"_scores.json",code(score(arms,truth,trace)))
    save("receipts.sha256",hashes(DEST,names))
    print("matched" if replay else "wrote",len(names),"practice files")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("run","replay"))
    main(parser.parse_args().mode=="replay")
