"""A balanced write, then identical positive pulses on both clamps."""
import numpy as np

from ..living import flow
from ..living.study import require

MODES = dict(live=(1, 8, False), fine=(1, 16, False),
             frozen=(0, 8, False), reverse=(1, 8, True))


def advance(k, eta, steps, cosine=None):
    # When the clamps are opposite, x=0 is invariant by cancellation.
    def rhs(x, k):
        c = cosine if cosine is not None else np.cos(.9-x)
        dx = 0. if cosine is not None else 2*k*np.sin(.9-x)
        dk = flow._ratio(k)*c-k*.25 if eta else 0.
        return dx, dk
    x = np.zeros_like(k)
    h = .25/steps
    for _ in range(steps):
        a, p = rhs(x, k)
        b, q = rhs(x+h*a/2, k+h*p/2)
        c, r = rhs(x+h*b/2, k+h*q/2)
        d, s = rhs(x+h*c, k+h*r)
        x = x + (h/6)*(a+2*b+2*c+d)
        k = k + (h/6)*(p+2*q+2*r+s)
    return x, k


def simulate(q, eta, steps, reverse):
    c = 1-2*(q[:, ::-1] if reverse else q)
    states = [np.ones_like(c[:, 0])]
    for clamp in c.transpose(1, 0, 2):
        _, k = advance(states[-1], eta, steps, clamp)
        states.append(k)
    pulse, end = advance(states[-1], eta, steps)
    mean, mean_end = advance(states[-1].mean(axis=1, keepdims=True), eta, steps)
    return dict(write=np.stack(states, axis=1), probe=pulse, end=end,
                common=mean, common_end=mean_end)


def cost(k):
    # One zero-angle link in the shared integrator has capital k-U(k).
    flat = k.reshape(-1, 1)
    return k-flow.capital(np.ones((1, 1)), np.zeros_like(flat), flat, 8.).reshape(k.shape)


def balance(q, state, eta, steps, reverse):
    c = 1-2*(q[:, ::-1] if reverse else q)
    shape = q[:, :1].shape
    before = np.concatenate((np.ones(shape), c), axis=1)
    after = np.concatenate((c, np.full(shape, np.cos(.9))), axis=1)
    k, end = state["write"], state["end"]
    potential = cost(k)
    work = 2*k*(after-before)
    pre = 2*(k*before-potential)
    post = 2*(end*np.cos(.9-state["probe"])-cost(end))
    finish = np.concatenate((pre[:, 1:], post[:, None]), axis=1)
    gain = finish-pre-work
    require((gain >= -1e-9).all() and (k[:, 0] == 1).all(), "capital balance")
    if eta:
        require(np.max(abs(k-1)) > 1e-6, "no write")
    else:
        require((k == 1).all() and (end == 1).all(), "frozen drift")
    return dict(capital=finish, work=work, gain=gain)


def check(runs, accounts):
    err = {k: float(np.max(abs(v-runs["fine"][k]))) for k, v in runs["live"].items()}
    require(max(err.values()) < 1e-6, "state refinement")
    return dict(errors=err, min_gain={m: float(s["gain"].min()) for m, s in accounts.items()},
                max_write=float(np.max(abs(runs["live"]["write"]-1))))
