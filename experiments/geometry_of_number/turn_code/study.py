"""R-U7. A fixed amplitude reader, previously unseen cue sites, hidden write times."""
from itertools import product
from pathlib import Path

import numpy as np

from ..dimensions import study as rot
from ..directional.study import SCALE, SEED, circulation
from ..living.run import digest, read
from ..living.study import require
from ..universes import tables

PREV = Path("results/geometry_of_number/directional/run")
INPUTS = {"design.npz":"60280cd26bfb31cd31ce9009bd686259ade7964ebe3542adaeecff974de2d12d",
          "live_0.npz":"47b394f67e9ae287dc7e961860b5bc16a870cb5b931793cb3bc48a5ccffc61a4"}
WAITS = (4, 12, 24, 48, 96, 192)
PRIMARY = (4, 12, 24)
CROSS = (4, 24, 96)
MEANS = {"low":.8, "high":1.6}
MODES = ("live", "fine", "frozen","double")
PAIRS = tuple(product((1,-1),repeat=2))
PATTERNS = PAIRS+((1,0),(-1,0),(0,1),(0,-1),(0,0))
EPS = .001


def design():
    root = Path(__file__).resolve().parents[3]/PREV
    for name,h in INPUTS.items():
        require(digest((root/name).read_bytes()) == h, "development file "+name)
    old = read(root,"design")
    world = tables.make(16,SEED)
    sites = world["ids"][[[9,10,3],[11,13,6],[14,15,1]]]
    require(np.array_equal(world["xor"],old["table"]), "wiring")
    require(np.array_equal(world["xor"][tuple(sites[:,:2].T)],sites[:,2]), "closure")
    require(np.intersect1d(sites[:,:2],old["triangles"]).size == 0, "used cue site")
    require(not set(WAITS).intersection((0,32)), "old schedule")
    # Two positive, solitary jobs only. No paired traces or second spacing.
    require(old["jobs"][[36,48]].tolist()==[[0,0,1,0],[0,0,0,1]], "calibration")
    k = read(root,"live_0")["K"][-1,[36,48]]
    cal = circulation(np.tile(old["triangles"][0],(2,1)),k)
    require(cal[0] > cal[1] > 0, "distinct reference amplitudes")
    return dict(table=world["xor"], sites=sites, calibration=cal,
                patterns=np.asarray(PATTERNS), waits=np.array(WAITS))


def configurations(mode):
    # Both frozen writers remain exactly stationary at identity during extra waits.
    if mode in ("frozen","double"):
        return [(WAITS[0],"natural")]
    return [(w,"natural") for w in WAITS]+[(w,key) for w in CROSS for key in MEANS]


def slot(L, sites, signs, k, eta, refine):
    """R-U6 single slot with arbitrary incoming K at exact position reset."""
    n = L[2].shape[1]
    q = rot.initial(len(signs), n)
    checkpoints = []

    def record():
        checkpoints.append((q,k,rot.capital(L,q,k)))
    record()
    for ix,gap in enumerate((.125,.125,16.)):
        angle = rot.ANGLE*(np.abs(signs) if ix<2 else signs)
        q = rot.pulse(q,sites[:,ix],ix+1,angle)
        record()
        q,k = rot.evolve(L,q,k,gap/n,eta=eta,refine=refine)
        record()
    q = rot.initial(len(signs),n)
    record()
    return dict(zip(("q","K","F"),map(np.stack,zip(*checkpoints))))


def idle(k, ticks, n, refine):
    """At identity, autonomous motion is scalar per bond. Integrate each unique start."""
    values,index = np.unique(k.ravel(),return_inverse=True)
    def rate(v):
        return rot.flow._ratio(v)-2*v/rot.R
    dt = 1/(24*n*refine)
    for _ in range(24*ticks*refine):
        a = rate(values)
        b = rate(values+dt*a/2)
        c = rate(values+dt*b/2)
        d = rate(values+dt*c)
        values = values+dt/6*(a+2*b+2*c+d)
    return values[index].reshape(k.shape)


def prefix(data,mode):
    """Fork each pair from the same first-slot ending. One trajectory per distinct prefix."""
    sites = data["sites"]
    n = len(data["table"])
    live = mode in ("live","fine")
    refine = 2 if mode=="fine" else 1
    L = rot.layout(data["table"])
    k = np.full((len(sites)*3,n*n),2. if mode=="double" else 1.)
    saved = slot(L,np.repeat(sites,3,axis=0),np.tile([1,-1,0],len(sites)),k,float(live),refine)
    weights = saved["K"][-1]
    prev = 0
    for w in (WAITS if live else WAITS[:1]):
        if live:
            weights = idle(weights,w-prev,n,refine)
        saved[f"wait_{w}"] = weights
        saved[f"F_{w}"] = rot.capital(L,saved["q"][-1],weights)
        prev = w
    return saved


def fork(nsites):
    return np.array([i*3+(1,-1,0).index(s) for i in range(nsites) for s,_ in PATTERNS])


def shift(k,background):
    if background == "natural":
        return k.copy()
    return k + (MEANS[background]-k.mean(axis=1,keepdims=True))


def probe(L,sites,k):
    snapshot = k.copy()
    v,before,after = rot.measure(L,sites[:,:2],k)
    require(np.array_equal(k,snapshot),"read changed weights")
    return dict(v=v, pre=before, post=after)


def finish(data, mode, incoming, background, wait):
    n = len(data["table"])
    L = rot.layout(data["table"])
    sites = np.repeat(data["sites"],len(PATTERNS),axis=0)
    k = shift(incoming[fork(len(data["sites"]))],background)
    signs = np.tile(data["patterns"][:,1],len(data["sites"]))
    # Amendment after the initial refinement stop. The additional factor applies
    # to both resolutions for every second slot after the longest idle interval.
    steps = (2 if mode=="fine" else 1) * (2 if wait==192 else 1)
    saved = slot(L,sites,signs,k,float(mode in ("live","fine")),steps)
    end = saved["K"][-1]
    saved.update(probe(L,sites,end))
    if mode == "live":
        reverse = end.reshape(-1,n,n).swapaxes(1,2).reshape(end.shape)
        for label, arm in {"transpose":reverse,"average":(reverse+end)/2,
                           "mean":np.broadcast_to(end.mean(axis=1,keepdims=True),end.shape)}.items():
            saved.update({label+"_"+key:v for key,v in probe(L,sites,arm).items()})
    return saved
