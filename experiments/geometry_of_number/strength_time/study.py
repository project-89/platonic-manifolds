"""R-U9. Cross strength at birth with elapsed time, keeping the R-U8 reader frozen."""
from pathlib import Path

import numpy as np

from ..living.run import digest, read
from ..living.study import require
from ..second_probe import study as base
from ..turn_code import study as u

PREV = Path("results/geometry_of_number/second_probe/run")
INPUTS = ["design.npz"]
PRIOR_SHA = "8b13405991014fc5c7b42c7915581af13b6e3f31f73d6c787e8e3db10d509d79"
WAITS = tuple(range(6,135,16))
BIRTH = {"low":.8147911027445008, "unit":1., "high":1.2054167671886933}
SHIFTS = {"low":-16, "unit":0, "high":16}
TARGET = 2.
SEED = 96909


def design():
    folder = Path(__file__).resolve().parents[3]/PREV
    require(digest((folder/"design.npz").read_bytes())==PRIOR_SHA,"R-U8 input")
    old = read(folder,"design")
    require(old["patterns"].tolist()==[list(p) for p in u.PATTERNS] and
            old["waits"].tolist()==list(base.WAITS),"design order")
    require(set(WAITS).isdisjoint([0,32,*u.WAITS,*base.WAITS]),"used delay")
    step = u.idle(np.array([BIRTH["low"],BIRTH["unit"]]),16,16,1)
    require(u.rot.peak(step-[BIRTH["unit"],BIRTH["high"]])<1e-12,"quiet alignment")
    world = u.tables.make(16,SEED)
    sites = world["ids"][[[1,8,9],[2,4,6],[5,11,14]]]
    remote = world["ids"][[15,15,15]]
    require(np.array_equal(world["xor"][tuple(sites[:,:2].T)],sites[:,2]),"closure")
    require(not np.isin(remote,sites).any() and world["ids"][0] not in remote,"unused site")
    return dict(table=world["xor"],sites=sites,remote=remote,patterns=old["patterns"],
                waits=np.array(WAITS),birth=np.array(list(BIRTH.values())),
                offsets=np.array(list(SHIFTS.values())),knots=old["knots"],fixed=old["fixed"])


def arms():
    for mode in ("fine","live"):
        for name,initial in BIRTH.items():
            yield mode,name,initial,WAITS
    for mode,initial in [("frozen",1.),("double",2.)]:
        yield mode,"control",initial,WAITS[:1]


def prefix(data,mode,initial,waits):
    sites = data["sites"]
    n = len(data["table"])
    refine = 2 if mode=="fine" else 1
    live = mode in ("live","fine")
    L = u.rot.layout(data["table"])
    k = np.full((len(sites)*3,n*n),initial)
    out = u.slot(L,np.repeat(sites,3,axis=0),np.tile([1,-1,0],len(sites)),k,float(live),refine)
    k = out["K"][-1]
    prev = 0
    for w in waits:
        if live:
            k = u.idle(k,w-prev,n,refine)
        out[f"wait_{w}"] = k
        out[f"F_{w}"] = u.rot.capital(L,out["q"][-1],k)
        prev = w
    return out


def equalize(k):
    return k+(TARGET-k.mean(axis=1,keepdims=True))


def remote_measure(L,sites,remote,k):
    other = k.copy()
    first = base.restore(L,remote,other)
    y1 = u.probe(L,sites,other)
    y2 = u.probe(L,sites,other)
    second = base.restore(L,remote,other)
    require(np.array_equal(k,other) and
            all(np.array_equal(first[t],second[t]) for t in first) and
            np.array_equal(y1["v"],y2["v"]),"remote read order")
    return dict(**first,v=y1["v"])


def finish(data,mode,incoming):
    out = base.finish(data,mode,incoming)
    k = out["K"][-1]
    sites = np.repeat(data["sites"],len(u.PATTERNS),axis=0)
    remote = np.repeat(data["remote"],len(u.PATTERNS))
    L = u.rot.layout(data["table"])
    matched = equalize(k)
    for name,obs in (("remote",remote_measure(L,sites,remote,k)),
                     ("matched",base.measure(L,sites,matched)),
                     ("far",remote_measure(L,sites,remote,matched))):
        out.update({name+"_"+key:v for key,v in obs.items()})
    out["matched_K"] = matched
    return out
