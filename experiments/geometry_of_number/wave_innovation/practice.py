"""Practice only. Reproduce the pre-lock design explorations. Writes stdout only."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import Config, PRACTICE, SITE_P, code, d, p, verify_source
import checks
import competition as c
import estimator as x
import writer as w
import judge


def main():
    e,private = d.listen(PRACTICE,SITE_P)
    ref = x.reference(e,SITE_P)
    q = x.gate(ref[2])
    truth,_,work = d.measure(private,SITE_P)
    settings = dict.fromkeys(c.FAMILIES,(.45,6.))
    settings.update(bank=(.435,5.),simple=(.75,6.),relax=(.75,6.))
    arms,logs,meta = c.forecast(e,settings,SITE_P,p.STEPS,False,{})
    if not np.array_equal(arms["matched_strain"],d.layout(
            p.predict(e,p.C("scaled",.45,.12,6.),SITE_P))):
        raise ValueError("Prior implementation mismatch")

    def inspect(value):
        record = judge.metrics(truth,{"trial":d.layout(value)})[1]["trial"]
        return {k:float(v.mean()) for k,v in record.items()}

    scans = []
    for drag,tau,scale in product((.12,.15),(4.,6.,9.),(.35,.45,.55,.65)):
        cfg = Config(scale,tau,drag)
        scans.append(dict(config=vars(cfg),scores=inspect(w.predict(e,cfg,q,SITE_P))))
    probes = []
    for bias,amp in product((-3.,-1.,0.),(.6,1.)):
        alt = x.gate(ref[2],amp,bias)
        probes.append(dict(bias=bias,amplitude=amp,scale=.55,tau=6.,drag=.12,
                           scores=inspect(w.predict(e,Config(.55,6.),alt,SITE_P))))
    changes = []
    for amp,temp in [(1.,1.),(.5,1.),(1.,2.)]:
        a = x.gate(ref[2],amp,temperature=temp).reshape(d.PULSE,-1,3,2,d.N)
        b = a[:,:,:,0,(SITE_P+1)%d.N].mean(1)
        changes.append(dict(amplitude=amp,temperature=temp,near_by_tick=b.tolist()))
    return dict(tier="PRELIMINARY / EXPLORATORY",rows=private.rows,
                physics={**verify_source(work),**checks.physical(arms,logs,meta)},
                timing=checks.timing(logs,meta,SITE_P),settings=settings,
                anchors=judge.table(*judge.metrics(truth,arms)),guided_scans=scans,
                gate_probes=probes,gate_profiles=changes)


if __name__=="__main__":
    sys.stdout.buffer.write(code(main()))
