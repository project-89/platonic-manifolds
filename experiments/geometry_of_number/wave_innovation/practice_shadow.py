"""Practice only. Perturb the driven spring, freezing reference gains and shadow path."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import d, p, PRACTICE, SITE_P, code
import estimator as x


def check(steps):
    # Use one side of each practice twin. The other side is a rotation.
    both,_ = d.listen(PRACTICE,SITE_P)
    e = d.Evidence(both.torque[:,::2],both.observed[:,::2])
    baseline,_,log = x.fit(e,steps=steps,trace=True)
    n = len(baseline)
    y = x.init(n)
    cov = np.broadcast_to(x.INITIAL,(n,x.WIDTH,x.WIDTH))
    latent = np.zeros((n,d.N))
    step = .0001
    offsets = np.array([-step,step])
    edge = (SITE_P+1)%d.N
    perturbed = np.repeat(y[None],2,axis=0)
    pushes,sizes = [],[]
    for u,obs in zip(e.torque,e.observed,strict=True):
        mid = y+.5*d.DT*x.rhs(y,u,x.REFERENCE)
        jac = d.DT*x.jacobian(mid,x.REFERENCE)
        turn = x.EYE+jac+.5*(jac@jac)
        cov = turn@cov@turn.swapaxes(1,2)+x.Q
        weight = np.exp(-.5*d.DT/x.REFERENCE.tau)
        eq = x.fields(mid)[-1]/x.REFERENCE.cost
        shadow = weight*latent+(1-weight)*eq
        latent = weight*shadow+(1-weight)*eq
        y = x.rk(y,u,x.REFERENCE,steps)
        cross = x.H@cov
        inverse = np.linalg.inv(cross@x.H.T+x.R)
        gain = (inverse@cross).swapaxes(1,2)
        left = x.EYE-gain@x.H
        residual = obs-y[:,d.VISIBLE]
        y += (gain@residual[:,:,None])[:,:,0]
        cov = left@cov@left.swapaxes(1,2)+gain@x.R@gain.swapaxes(1,2)
        cov = .5*(cov+cov.swapaxes(1,2))
        # Here z is a temporary known decrement of log stiffness, distinct from
        # fitted base k. No correction or other parameter depends on its sign.
        perturbed[:,:,16+edge] = offsets[:,None]*shadow[:,edge]
        perturbed = x.rk(perturbed.reshape(2*n,-1),np.tile(u,(2,1)),x.REFERENCE,steps).reshape(2,n,-1)
        predicted = perturbed[:,:,d.VISIBLE]
        shift = (predicted[1]-predicted[0])/(2*step)
        pushes.append(np.einsum("bi,bij,bj->b",shift,inverse,residual))
        sizes.append(np.einsum("bi,bij,bj->b",shift,inverse,shift))
        perturbed += (gain[None]@(obs-predicted)[:,:,:,None])[:,:,:,0]
    np.testing.assert_array_equal(y,baseline)
    def diagnostics(a,b):
        return dict(relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                    cosine=float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))))
    ref = {k:v[:,:,edge] for k,v in log.items() if k in ("alignment","power")}
    alt = dict(alignment=np.stack(pushes),power=np.stack(sizes))
    r = {k:diagnostics(ref[k],alt[k]) for k in ref}
    q,z = x.gate(ref),x.gate(alt)
    r.update(mean_abs_gate=float(np.abs(q-z).mean()),max_abs_gate=float(np.abs(q-z).max()))
    return r


if __name__=="__main__":
    sys.stdout.buffer.write(code(dict(tier="PRELIMINARY / EXPLORATORY",devices=len(PRACTICE),
        observation_ticks=d.PULSE,increment=.0001,base=check(p.STEPS),fine=check(p.STEPS*2))))
