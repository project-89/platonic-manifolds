"""R-U5. A single scalar strength per ordered row with unit quaternion states."""
from itertools import permutations

import numpy as np

from ..living import flow
from ..living.study import require, R
from ..universes import tables


SEED = 96508
GAPS = (.125, .5, 2.)
ANGLE = .9
PROBE = .2
FLOOR = 1e-7
CONJ = np.array([1., -1., -1., -1.])
WRITERS = ("live", "fine", "rotated", "symmetric_product", "frozen", "double", "interrupted")
READS = WRITERS + ("mean", "symmetric_k", "shuffle", "donor")


def dot(a, b):
    return np.sum(a*b, axis=-1, keepdims=True)


def unit(a):
    return a/np.sqrt(dot(a, a))


def product(a, b, cross=1):
    """Hamilton product. cross=0 takes the symmetric part."""
    w, x, y, z = np.moveaxis(a, -1, 0)
    t, i, j, h = np.moveaxis(b, -1, 0)
    return np.stack([w*t-x*i-y*j-z*h,
                     w*i+x*t+cross*(y*h-z*j),
                     w*j+y*t+cross*(z*i-x*h),
                     w*h+z*t+cross*(x*j-y*i)], axis=-1)


def layout(T):
    # Full Latin square. Permuting rows by output gives n terms per site.
    n = len(T)
    return T.ravel(), np.argsort(T.ravel(), kind="stable"), tables.incidence(T)


def rhs(L, q, k, eta=1., cross=1):
    """Spherical gradient of <q_c,q_a q_b>, summing each occurrence."""
    outputs, order, _ = L
    b, n, _ = q.shape
    a, d = q[:, :, None], q[:, None, :]
    c = q[:, outputs].reshape(b, n, n, 4)
    ad = product(a, d, cross)
    corr = dot(c, ad).reshape(b, n*n)
    w = k.reshape(b, n, n, 1)
    g = (w*product(c, d*CONJ, cross)).sum(axis=2)
    g += (w*product(a*CONJ, c, cross)).sum(axis=1)
    g += (w*ad).reshape(b, n*n, 4)[:, order].reshape(b, n, n, 4).sum(axis=2)
    require((k > 0).all(), "strength domain")
    return g-q*dot(g, q), eta*(flow._ratio(k)*corr-2*k/R), corr


def capital(L, q, k, cross=1):
    c = rhs(L, q, k, cross=cross)[2]
    # Reuse the same maintenance integral with a zero-phase reference.
    base = flow.capital(L[2], np.zeros(q.shape[:2]), k, R)
    return base + ((c-1)*k).sum(axis=1)


def evolve(L, q, k, duration, eta=1., cross=1, refine=1):
    """RK4 on the smooth normalized extension, retract every full step."""
    steps = int(np.ceil(duration*24*q.shape[1]))*refine
    h = duration/steps
    for _ in range(steps):
        a, u, _ = rhs(L, q, k, eta, cross)
        b, v, _ = rhs(L, unit(q+h/2*a), k+h/2*u, eta, cross)
        c, w, _ = rhs(L, unit(q+h/2*b), k+h/2*v, eta, cross)
        d, z, _ = rhs(L, unit(q+h*c), k+h*w, eta, cross)
        q = unit(q+(h/6)*(a+2*b+2*c+d))
        k = k+(h/6)*(u+2*v+2*w+z)
    return q, k


def pulse(q, sites, axis, angle):
    i = np.arange(len(q))
    out = q.copy()
    base = q[i, sites]
    axis_vec = np.eye(4)[axis]
    tangent = unit(axis_vec - dot(axis_vec,base)*base)
    angle = np.asarray(angle)[...,None]
    out[i, sites] = np.cos(angle)*base + np.sin(angle)*tangent
    return out


def initial(batch, n):
    return np.broadcast_to([1., 0., 0., 0.], (batch, n, 4)).copy()


def write(L, sites, signs, gap, mode, refine=1):
    n = L[2].shape[1]
    q = initial(len(signs), n)
    k = np.full((len(q), n*n), 2. if mode == "double" else 1.)
    cross = int(mode != "symmetric_product")
    eta = float(mode not in ("frozen", "double"))
    axes = (2, 3, 1) if mode == "rotated" else (1, 2, 3)
    states = []
    def record():
        states.append((q, k, capital(L, q, k, cross)))
    record()
    for s, axis in enumerate(axes):
        if s == 2:
            if mode == "interrupted":
                q = initial(len(q), n)
            record()
        q = pulse(q, sites[:, s], axis, ANGLE*(signs if s == 2 else 1))
        record()
        q, k = evolve(L, q, k, (gap if s < 2 else 16.)/n, eta, cross, refine)
        record()
    q = initial(len(q), n)
    record()
    return dict(zip(("q", "k", "F"), map(np.stack, zip(*states))))


def measure(L, cues, k):
    """Identical Hamiltonian reader for every arm. Neither sign nor third site supplied."""
    q0 = initial(len(k), L[2].shape[1])
    q = pulse(pulse(q0, cues[:, 0], 1, PROBE), cues[:, 1], 2, PROBE)
    v = rhs(L, q, k)[0][:, :, 3]
    return v, capital(L, q0, k), capital(L, q, k)


def design():
    world = tables.make(8, SEED)
    sites = np.repeat(list(permutations(world["ids"][[1, 2, 3]])), 2, axis=0)
    signs = np.tile([1, -1], len(sites)//2)
    rng = np.random.default_rng(SEED+1)
    perm = np.repeat([rng.permutation(64) for _ in range(len(sites)//2)], 2, axis=0)
    return dict(table=world["xor"], sites=sites, signs=signs, perm=perm,
                gaps=np.asarray(GAPS))


def read_weights(data):
    k = data["live_k"][-1]
    n = len(data["table"])
    rev = k.reshape(-1, n, n).transpose(0, 2, 1).reshape(k.shape)
    return dict(**{m:data[m+"_k"][-1] for m in WRITERS},
                mean=np.broadcast_to(k.mean(axis=1, keepdims=True), k.shape),
                symmetric_k=(k+rev)/2, shuffle=np.take_along_axis(k, data["perm"], 1),
                donor=k[np.arange(len(k))^1])


def trial(inputs, gap):
    L = layout(inputs["table"])
    data = {}
    for mode in WRITERS:
        saved = write(L, inputs["sites"], inputs["signs"], gap, mode, refine=2 if mode == "fine" else 1)
        data.update({mode+"_"+name: a for name, a in saved.items()})
    for mode, k in read_weights({**inputs, **data}).items():
        result = measure(L, inputs["sites"][:, :2], k)
        for key, a in zip(("v", "before", "after"), result):
            data[mode+"_"+key] = a
    return data


def run():
    inputs = design()
    rows = [trial(inputs, gap) for gap in GAPS]
    return {**inputs, **{key:np.stack([row[key] for row in rows]) for key in rows[0]}}


def peak(x):
    return float(np.max(np.abs(x)))


def decode(v, cues):
    y = v/np.sin(PROBE)**2
    i = np.arange(len(y))
    mag = np.abs(y)
    mag[i, cues[:, 0]] = mag[i, cues[:, 1]] = -1.
    best = mag.argmax(axis=1)
    top = mag[i, best]
    mag[i, best] = -1.
    margin = top-mag.max(axis=1)
    valid = (margin > FLOOR) & (top > FLOOR)
    return (np.where(valid, np.sign(y[i, best]), 0),
            np.where(valid, best, -1), margin)


def score(inputs, data):
    sites, signs, T = (inputs[k] for k in ("sites", "signs", "table"))
    n = len(T)
    metrics, checks = {}, {}
    for mode in WRITERS:
        q, k, f = (data[mode+"_"+name] for name in ("q", "k", "F"))
        require((k > 0).all() and peak(dot(q,q)-1.) < 1e-12, "domain")
        require(np.min(np.diff(f, axis=0)[[1,3,6]]) >= -1e-9, "autonomous loss")
        require(np.array_equal(q[-1], initial(len(signs),n)), "reset")
        if mode in ("frozen","double"):
            require((k == (2. if mode == "double" else 1.)).all(), "frozen")
        jump = np.diff(f, axis=0)[[0,2,4,5,7]]
        checks[mode] = dict(max_work_mismatch=peak(jump[:,::2]-jump[:,1::2]),
                            mean_external_jumps=jump.mean(axis=1).tolist(),
                            max_before_reset=peak(q[-2]-q[-1]))
        require(checks[mode]["max_work_mismatch"]<1e-9, "mirror work")
    k = data["live_k"][-1]
    trans = k.reshape(-1,n,n).transpose(0,2,1).reshape(k.shape)
    B = tables.incidence(T)
    lin = -(B.T*k[:,None,:]) @ B
    a,b,c = sites.T
    i = np.arange(len(signs))
    def asym(x,y):
        return k[i,n*x+y]-k[i,n*y+x]
    direct = asym(a,b)+asym(b,c)+asym(c,a)
    checks.update(transpose=peak(trans[::2]-k[1::2]), linear=peak(lin[::2]-lin[1::2]),
                  rotated_k=peak(k-data["rotated_k"][-1]),
                  formula=peak(direct-data["live_v"][i,c]/np.sin(PROBE)**2))
    require(max(checks[t] for t in ("transpose","linear","rotated_k","formula"))<1e-9,
            "orientation checks")
    for mode in READS:
        v = data[mode+"_v"]
        pred, site, margin = decode(v, sites[:,:2])
        both = (site==c) & (pred==signs)
        metrics[mode] = dict(correct=int(both.sum()), sign_only=int((pred==signs).sum()),
                             located=int((site==c).sum()), ties=int((site<0).sum()),
                             min_margin=float(margin.min()),
                             min_signed_response=float((signs*v[i,c]).min()/np.sin(PROBE)**2),
                             max_response=peak(v/np.sin(PROBE)**2),
                             mean_transfer_jump=float((data[mode+"_before"]-data["live_F"][-1]).mean())
                             if mode not in WRITERS else 0.,
                             mean_read_jump=float((data[mode+"_after"]-data[mode+"_before"]).mean()))
    checks["fine_k"] = peak(k-data["fine_k"][-1])
    checks["fine_response"] = peak((data["live_v"]-data["fine_v"])/np.sin(PROBE)**2)
    require(checks["fine_k"]<1e-6 and checks["fine_response"]<1e-6, "step sensitivity")
    checks["decision_stable"] = all(np.array_equal(x,y) for x,y in zip(
        decode(data["live_v"],sites[:,:2])[:2], decode(data["fine_v"],sites[:,:2])[:2]))
    count = len(signs)
    controls = all(metrics[m]["ties"]==count for m in
                   ("symmetric_product","frozen","double","interrupted","mean","symmetric_k"))
    donor = decode(data["donor_v"],sites[:,:2])
    swapped = bool(np.all((donor[0]==-signs)&(donor[1]==c)))
    success = (controls and swapped and checks["decision_stable"] and
               metrics["live"]["correct"]==count and
               metrics["rotated"]["correct"]==count and 2*metrics["shuffle"]["correct"]<=count)
    return dict(trials=count, checks=checks, metrics=metrics, controls=controls,
                follows_donor=swapped, passes=success)


def summarize(raw):
    inputs = design()
    require(all(np.array_equal(raw[k], v) for k,v in inputs.items()), "design")
    require(all(np.isfinite(v).all() for v in raw.values()), "nonfinite")
    results = {str(gap): score(inputs, {k:v[i] for k,v in raw.items() if k not in inputs})
               for i,gap in enumerate(GAPS)}
    return dict(tier="PRELIMINARY / EXPLORATORY", gaps=results, primary=results[str(GAPS[0])]["passes"])
