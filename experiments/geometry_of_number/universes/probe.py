"""Finite pair interaction and separated operands on complete product tables."""
import numpy as np

from ..living import flow
from ..living.study import R, evolve, put, require
from . import tables

CASES = [(8, 96308), (16, 96316)]
AMPLITUDES = (.1, .2, .4, .8)
WRITE = .9
EPS = .02
FLOOR = 1e-7
WAITS = np.array([0., .25, 2., 16.])
MODES = ("live", "frozen", "double")


def pairs(n):
    return np.column_stack(np.triu_indices(n, 1))


def push(B, x, k):
    return flow.rhs(B, x, k, 1., R)[0]


def joint(B, refine=1):
    """Include every single pulse and unordered double, even the neutral."""
    n = B.shape[1]
    p = pairs(n)
    eye = np.eye(n)
    bank = np.vstack([eye, eye[p[:,0]]+eye[p[:,1]]])
    unit = np.ones((len(bank), len(B)))
    result = dict(kicks=bank, initial_velocity=np.stack([push(B,a*bank,unit) for a in AMPLITUDES]))
    for mode, k0, eta in (("live",unit,1.),("frozen",unit,0.),("double",2*unit,0.)):
        put(result, mode, evolve(B, AMPLITUDES[-1]*bank,k0, [0., .25/n], eta, 4*refine))
    return result


def slopes(B, x, k):
    """Kick every site on a separate clone. Saved velocities have axes
    amplitude, write site, probe site, output site. No memory index is scored here.
    """
    n = B.shape[1]
    state = np.repeat(x,n,axis=0)
    weights = np.repeat(k,n,axis=0)
    impulses = np.tile(np.eye(n), (len(x),1))
    return np.stack([push(B,state+e*impulses,weights).reshape(len(x),n,n)
                     for e in [EPS,-EPS,EPS/2,-EPS/2]])


def slope(v):
    return (4*(v[2]-v[3])/EPS-(v[0]-v[1])/(2*EPS))/3


def memory(B, seed, refine=1):
    n = B.shape[1]
    x0, k0 = WRITE*np.eye(n), np.ones((n,len(B)))
    result = {}
    for mode, k, eta in (("live",k0,1.),("frozen",k0,0.),("double",2*k0,0.)):
        put(result, mode, evolve(B,x0,k,WAITS/n,eta,2*refine))
    rng = np.random.default_rng([seed, 9])
    perm = rng.permutation(len(B))
    result["perm"] = perm
    zero = np.zeros_like(x0)
    k = result["live_k"][-1]
    x = result["live_x"][-1]
    equal = np.broadcast_to(k.mean(axis=1,keepdims=True),k.shape)
    # A transplant uses the strengths of the next anonymous write, same probe.
    arms = {"reset":(zero,k), "natural":(x,k), "erase":(zero,equal),
            "residue":(x,equal), "shuffle":(zero,k[:,perm]),
            "swap":(zero,np.roll(k,-1,axis=0)), "restore":(zero,np.roll(np.roll(k,-1,axis=0),1,axis=0)),
            "frozen":(zero,result["frozen_k"][-1]), "double":(zero,result["double_k"][-1])}
    for arm,(base,weights) in arms.items():
        result[arm+"_velocity"] = slopes(B,base,weights)
        result[arm+"_read_F"] = flow.capital(B,base,weights,R)
    return result


def simulate(n,seed,kind,*,dev=False,refine=1):
    require((dev and seed in (31,32)) or (not dev and (n,seed) in CASES),"case")
    world = (tables.make if dev else tables.assessment)(n,seed)
    raw = dict(n=np.array(n), seed=np.array(seed), **world)
    for name in (tables.NAMES if dev else tables.EXTENDED):
        B = tables.incidence(world[name])
        if kind == "joint":
            obs = joint(B,refine)
        elif kind == "memory":
            obs = memory(B,seed,refine)
        else:
            raise ValueError(kind)
        put(raw,name,obs)
    return raw


def pick(response, probes, first=None):
    """Minimum outside the probed site. Exclude first ONLY on simultaneous pulses."""
    scores = response.copy()
    i = np.arange(len(scores))
    scores[i,probes] = np.inf
    if first is not None:
        scores[i,first] = np.inf
    best = scores.argmin(axis=1)
    low = scores[i,best].copy()
    scores[i,best] = np.inf
    margin = scores.min(axis=1)-low
    return np.where(margin>FLOOR,best,-1), margin


def grade(pred, truth, mask):
    return dict(questions=int(mask.sum()),correct=int((mask & (pred==truth)).sum()),
                ties=int((mask & (pred<0)).sum()))


def interaction(array,n):
    a,b = pairs(n).T
    return array[n:] - array[a] - array[b]


def absmax(v):
    return float(np.max(np.abs(v)))


def joint_score(obs,T,neutral,changed):
    n = len(T)
    a,b = pairs(n).T
    mask = (a!=neutral)&(b!=neutral)
    target = T[a,b]
    outside = (np.arange(n)!=a[:,None])&(np.arange(n)!=b[:,None])
    out = {}
    for amp,v in zip(AMPLITUDES,obs["initial_velocity"]):
        mixed = interaction(v,n)
        predicted, gap = pick(mixed,b,a)
        expected = 2*(np.sin(2*amp)-2*np.sin(amp))*np.eye(n)[target]
        out[str(amp)] = dict(**grade(predicted,target,mask),min_gap=float(gap[mask].min()),
                             formula_error=absmax((mixed-expected)[outside & mask[:,None]]))
    for mode in MODES:
        q, gap = pick(interaction(obs[mode+"_x"][-1],n),b,a)
        out[mode] = dict(**grade(q,target,mask),min_gap=float(gap[mask].min()),
                         changed=grade(q,target,mask & changed[a,b]))
    return out


def memory_score(obs,T,neutral,changed):
    n = len(T)
    a,b = np.indices((n,n)).reshape(2,-1)
    mask = (a!=neutral)&(b!=neutral)&(a!=b)
    response = {}
    out = {}
    for key,v in obs.items():
        if not key.endswith("_velocity"):
            continue
        arm = key[:-9]
        y = slope(v)
        q,gap = pick(y.reshape(-1,n),b)
        response[arm] = y
        out[arm] = dict(**grade(q,T[a,b],mask),min_gap=float(gap[mask].min()),
                        changed=grade(q,T[a,b],mask & changed[a,b]))
        if arm=="swap":
            donor = (a+1)%n
            valid = (donor!=neutral)&(b!=neutral)&(donor!=b)
            out["donor"] = grade(q,T[donor,b],valid)
    B = tables.incidence(T)
    k = obs["live_k"][-1]
    exact = -(B.T*k[:,None,:]) @ B
    pred,_ = pick(exact.reshape(-1,n),b)
    out["direct"] = grade(pred,T[a,b],mask)
    out["checks"] = dict(tangent=absmax(exact-response["reset"]),
                         transplant=absmax(np.roll(response["reset"],-1,axis=0)-response["swap"]),
                         restore=absmax(response["restore"]-response["reset"]),
                         phase=absmax(obs["live_x"][-1]),
                         reset_jump=absmax(obs["reset_read_F"]-obs["live_F"][-1]),
                         k_span=absmax(k-k.mean(axis=1,keepdims=True)))
    return out


def summary(raw, kind, *, dev=False):
    n, seed = int(raw["n"]), int(raw["seed"])
    world = (tables.make if dev else tables.assessment)(n,seed)
    expected = tables.NAMES if dev else tables.EXTENDED
    require(all(np.array_equal(t, raw[k]) for k,t in world.items()),"construction")
    require(all(np.isfinite(v).all() for v in raw.values()),"nonfinite")
    info = tables.summarize(world)
    neutral = int(world["ids"][0])
    scores = {}
    for name in expected:
        T = world[name]
        meta = info[name]
        require(meta["commutative"] and meta["identity"]==neutral
                and meta["output_counts"]==[n]*n and meta["nonidentity_operand_matches"]==0,
                "comparison conditions")
        require(meta["latin"] == (name!="broken") and
                meta["gram_max_abs"] == (2. if name=="broken" else 0.),"Gram")
        obs = {k[len(name)+1:]:v for k,v in raw.items() if k.startswith(name+"_")}
        for arm in MODES:
            x,k,f = (obs[arm+"_"+key] for key in ("x","k","F"))
            require(np.all(k>0) and np.all(np.diff(f,axis=0)>=-1e-9),"autonomous checks")
            require(np.array_equal(x[0],obs["kicks"]*AMPLITUDES[-1] if kind=="joint"
                                   else WRITE*np.eye(n)),"starting activity")
            if arm != "live":
                require(np.all(k==(1. if arm=="frozen" else 2.)),"frozen drift")
        # For XOR use the same set of edited cells as in the single trade.
        changed = (world["trade"] if name=="xor" else T) != world["xor"]
        if kind=="joint":
            s = joint_score(obs,T,neutral,changed)
            require(max(s[str(v)]["formula_error"] for v in AMPLITUDES)<1e-10,"interaction")
        else:
            s = memory_score(obs,T,neutral,changed)
            c = s["checks"]
            require(c["tangent"] < 1e-6 and c["transplant"] < 1e-10 and
                    c["restore"] < 1e-10,"read instrument")
        scores[name] = s
    if not dev:
        require(info["closed"]["undo_failures"]==0 and info["two"]["undo_failures"]>0 and
                (info["closed"]["associativity_failures"]>0)==(n==16),"closure")
    holdout = {}
    for name in (("xor","trade") if dev else ("two","closed")):
        s = scores[name]
        if kind=="joint":
            holdout[name] = {a:s[a]["correct"]==s[a]["questions"] for a in MODES}
        else:
            count = s["reset"]["questions"]
            holdout[name] = dict(
                retained=bool(s["reset"]["correct"]>=.8*count and
                              s["reset"]["correct"]-s["shuffle"]["correct"]>=.2*count and
                              all(s[a]["ties"]==count for a in ("erase","frozen","double")) and
                              s["donor"]["correct"]==s["reset"]["correct"]),
                natural=bool(s["checks"]["phase"]<1e-8 and s["natural"]["correct"]>=.8*count
                             and s["residue"]["ties"]==count),
                exact_table=s["reset"]["correct"]==count)
    return dict(tier="PRELIMINARY / EXPLORATORY", n=n,seed=seed,experiment=kind,
                tables=info,scores=scores,decisions=holdout)
