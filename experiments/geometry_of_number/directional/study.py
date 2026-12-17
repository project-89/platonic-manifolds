"""R-U6. Write turns into a shared set of ordered bonds. Read only reset clones."""
from itertools import product

import numpy as np

from ..dimensions import study as rot
from ..living.study import require
from ..universes import tables

SEED = 96616
WAITS = (0, 32)
SCALE = np.sin(rot.PROBE)**2
NOISE = (0., .0001, .001, .002, .003, .004, .005, .01)
PRIMARY = .001
DRAWS = 32
NAMES = ("apart", "share_first", "share_middle", "share_last", "repeat")
MODES = ("live", "fine", "frozen", "double")


def design():
    world = tables.make(16, SEED)
    # A first. Three other arrangements align the shared site at the same kick.
    triangles = world["ids"][[[1, 2, 3], [4, 8, 12], [1, 4, 5], [4, 2, 6], [4, 7, 3]]]
    require(np.array_equal(world["xor"][tuple(triangles[:, :2].T)], triangles[:, 2]), "closure")
    rows = []
    for g in range(len(NAMES)):
        a, b = 0, (0 if g == 4 else g + 1)
        for x, y in ([(a, b)] if a == b else [(a, b), (b, a)]):
            for s, t in product([1, -1], repeat=2):
                rows.append((g, x, y, s, t))
    group, a, b, s, t = np.array(rows).T
    # Index the solitary histories by slot, triangle and sign. Share identical trajectories.
    jobs = [(x,y,i,j) for _,x,y,i,j in rows]
    solo = np.empty((len(jobs), 2), int)
    for slot in (0, 1):
        for i, (_,x,y,u,v) in enumerate(rows):
            key = (x,0,u,0) if slot == 0 else (0,y,0,v)
            if key not in jobs:
                jobs.append(key)
            solo[i,slot] = jobs.index(key)
    jobs.append((0,0,0,0))
    mirror = [jobs.index((x,y,-u,-v)) for x,y,u,v in jobs]
    require(len(set(jobs)) == len(jobs), "distinct histories")
    noise = np.random.default_rng(SEED+1).uniform(-1, 1, (len(triangles), DRAWS, 16))
    return dict(table=world["xor"], triangles=triangles, jobs=np.array(jobs),
                group=group, solo=solo, mirror=np.array(mirror), noise=noise)


def write(L, triangles, jobs, wait, mode):
    n = L[2].shape[1]
    q = rot.initial(len(jobs), n)
    k = np.full((len(q), n*n), 2. if mode == "double" else 1.)
    eta = float(mode in ("live", "fine"))
    refine = 2 if mode == "fine" else 1
    states = []

    def record():
        states.append((q, k, rot.capital(L, q, k)))

    record()
    for slot in (0, 1):
        if slot == 1:
            if wait and eta:
                # Between slots all rotors are exactly at identity. Only K changes.
                steps = int(24*wait)*refine
                h = (wait/n)/steps
                def speed(w):
                    return rot.flow._ratio(w) - 2*w/rot.R
                for _ in range(steps):
                    a = speed(k)
                    b = speed(k + h*a/2)
                    c = speed(k + h*b/2)
                    d = speed(k + h*c)
                    k = k + h/6*(a + 2*b + 2*c + d)
            record()
        signs = jobs[:, slot+2]
        sites = triangles[jobs[:, slot]]
        for index, duration in enumerate((.125, .125, 16.)):
            amplitude = np.sign(np.abs(signs)) if index < 2 else signs
            q = rot.pulse(q, sites[:, index], index+1, rot.ANGLE * amplitude)
            record()
            q, k = rot.evolve(L, q, k, duration/n, eta=eta, refine=refine)
            record()
        q = rot.initial(len(q), n)
        record()
    return dict(zip(("q", "K", "F"), map(np.stack, zip(*states))))


def observe(L, sites, strengths):
    """One clone per query, with no access to signs, slot, target or competing write."""
    n = L[2].shape[1]
    k = strengths.reshape(-1, n*n)
    before = k.copy()
    v, pre, post = rot.measure(L, sites[..., :2].reshape(-1, 2), k)
    require(np.array_equal(k, before), "probe mutation")
    return dict(v=v.reshape(*sites.shape[:2], n), pre=pre.reshape(sites.shape[:2]),
                post=post.reshape(sites.shape[:2]))


def circulation(sites, strengths):
    """Information-rich control. This reads the six final bonds at a known address."""
    n = int(np.sqrt(strengths.shape[-1]))
    a, b = sites, np.roll(sites, -1, axis=-1)
    read = lambda ix: np.take_along_axis(strengths, ix, axis=-1)
    return (read(n*a+b) - read(n*b+a)).sum(axis=-1)


def readings(data, saved, mode):
    L = rot.layout(data["table"])
    n, m = len(data["table"]), len(data["group"])
    jobs, K = data["jobs"][:m], saved["K"][-1]
    sites = data["triangles"][jobs[:, :2]]
    pairs = lambda k: np.repeat(k[:,None,:], 2, axis=1)
    main = pairs(K[:m])
    arms = {mode: main}
    if mode == "fine":
        arms["fine_isolated"] = K[data["solo"]]
    if mode == "live":
        rev = main.reshape(m,2,n,n).swapaxes(-1,-2).reshape(main.shape)
        # Selective interventions on the older triangle in the final snapshot.
        first = sites[:,0]
        x, y = first, np.roll(first, -1, axis=1)
        mask = np.zeros((m, n*n), bool)
        ix = np.arange(m)[:,None]
        mask[ix, n*x+y] = mask[ix, n*y+x] = True
        arms.update(mean=np.broadcast_to(main.mean(axis=-1,keepdims=True), main.shape),
                    averaged=(main+rev)/2, transpose=rev,
                    flip_first=np.where(mask[:,None], rev, main),
                    donor=pairs(K[data["mirror"][:m]]), quiet=pairs(K[[-1]*m]),
                    early=pairs(K[data["solo"][:,0]]), late=pairs(K[data["solo"][:,1]]))
    records = {}
    for label, arm in arms.items():
        values = observe(L, sites, arm)
        values["direct"] = circulation(sites, arm)
        records.update({label+"_"+key: val for key,val in values.items()})
    return records


def simulate(wait, mode):
    data = design()
    history = write(rot.layout(data["table"]), data["triangles"], data["jobs"], wait, mode)
    return {**history, **readings(data, history, mode)}
