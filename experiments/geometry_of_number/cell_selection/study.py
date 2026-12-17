"""Blind inputs, held-out spectral diagnostics and decision rules for the fixed pilot."""
import numpy as np
from ..cell_reference.cell import adjacency, vertices
from .flow import ARMS, MODES, TIMES, require, unit

SEEDS = tuple(range(621700,621716))
GRAPHS = ("cell","swaps")


def inputs():
    order = np.random.default_rng(621600).permutation(120)
    a = adjacency()[np.ix_(order,order)]
    rng = np.random.default_rng(621601)
    rewired = a.copy()
    edges = np.stack(np.where(np.triu(a,1)),1)
    for _ in range(10*len(edges)):
        while True:
            m,n = rng.integers(len(edges), size=2)
            i,j = edges[m]
            u,v = edges[n,::rng.choice([-1,1])]
            if len({i,j,u,v}) == 4 and not (rewired[i,u] or rewired[j,v]):
                break
        rewired[i,j] = rewired[j,i] = rewired[u,v] = rewired[v,u] = 0
        rewired[i,u] = rewired[u,i] = rewired[j,v] = rewired[v,j] = 1
        edges[m],edges[n] = (i,u),(j,v)
    q = np.stack([unit(np.random.default_rng(seed).normal(size=(120,4))) for seed in SEEDS])
    return dict(order=order,cell=a,swaps=rewired,q=q)


def frame(order):
    x,y = vertices()
    roots = [(1+s*np.sqrt(5))/2 for s in (1,-1)]
    return np.column_stack([x+r*y for r in roots])[order]/np.sqrt(120)


def energy(x):
    return np.sum(x*x,axis=(-1,-2))


def returns(t,x):
    a,b = x,t@x
    for _ in range(9):
        a,b = b,t@b-a
    return b


def scores(t,w,x):
    norm = energy(x)
    coeff = w.T@x
    smooth = energy(coeff[...,:4,:])/norm
    opposite = energy(coeff[...,4:,:])/norm
    uniform = energy(x.mean(-2,keepdims=True))*x.shape[-2]/norm
    return dict(smooth=smooth, opposite=opposite, target=smooth+opposite, uniform=uniform,
                residual=np.sqrt(energy(t@(t@x)-t@x-x)/norm),
                clock_error=np.sqrt(energy(returns(t,x)-x)/norm))


def cases():
    for graph in GRAPHS:
        for mode in MODES:
            for arm in ARMS:
                yield graph,mode,arm


def name(graph,mode,arm):
    return f"{graph}_{mode}_{arm}"


def stack(x):
    return x.transpose(1,0,2).reshape(x.shape[1],-1)


def readout(t,w,x):
    # One fixed training split. No centering and no dependence on the target in the fit.
    fit,test = np.split(x,2)
    basis,sv,_ = np.linalg.svd(stack(fit),full_matrices=False)
    rank = int((sv > 1.e-8*sv[0]).sum())
    u = basis[:,:8]
    supported = rank>=8 and sv[7]-sv[8]>1.e-8*sv[0]
    pooled = stack(x)
    eig = np.linalg.eigvalsh((w.T@pooled)@(pooled.T@w))/energy(pooled)
    return dict(min_fraction=float(eig[0]), fractions=eig.tolist(),
                fit_rank=rank, fit_singular_values=sv.tolist(),
                fitted_overlap=float(energy(w.T@u)/8) if supported else None,
                fitted_clock_error=float(np.sqrt(energy(returns(t,u)-u)/8)) if supported else None,
                held_retention=float(energy(u.T@stack(test))/energy(stack(test))) if supported else None)


def decision(summary):
    def full(s):
        return bool(s['qualified']>=14 and s['readout']['min_fraction']>=.01)
    def turn(row):
        return ((row['target']>=.90) & (row['clock_error']<=.10)
                & (row['smooth']>=.10) & (row['opposite']>=.10))
    for s in summary.values():
        r = {k:np.array(v) for k,v in s["end"].items()}
        s["qualified"] = int(turn(r).sum())
        s["full"] = full(s)
        good = (r['target']>=.90) & (r['clock_error']<=.10)
        s["wave_hits"] = int(good.sum())
        s["smooth_hits"] = int((good & (r["smooth"]>=.90)).sum())
        s["opposite_hits"] = int((good & (r["opposite"]>=.90)).sum())
        s["ensemble_coverage"] = bool(s["wave_hits"]>=14 and s["smooth_hits"]>=2
                                      and s["opposite_hits"]>=2 and s['readout']['min_fraction']>=.01)
    free = summary["cell_free_live"]
    gap = free["curve"]["target"][-1]-summary["swaps_free_live"]["curve"]["target"][-1]
    gain = min(free["curve"]["target"][-1]-summary["cell_free_"+arm]["curve"]["target"][-1]
               for arm in ("frozen","shared"))
    return dict(primary=bool(free['full'] and gap>=.25),
                local_advantage=bool(free['full'] and gap>=.25 and gain>=.05),
                geometry_margin=gap, local_margin=gain)


def summarize(data, get):
    initial = inputs()
    for key in initial:
        require(np.array_equal(initial[key],data[key]),"start, graph or order")
    w = frame(data["order"])
    t = data["cell"]/6
    require(np.max(np.abs(w.T@w-np.eye(8)))<1e-12 and np.max(np.abs(t@(t@w)-t@w-w))<1e-12,
            "reference and positive control")
    result = {}
    final = {}
    for graph,mode,arm in cases():
        tag = name(graph,mode,arm)
        arrays = get(tag)
        x,k,f = [arrays[item] for item in ('x','k','capital')]
        require(x.shape==(len(TIMES),len(SEEDS),120,4) and
                k.shape==(len(TIMES),len(SEEDS),720 if arm=='live' else 1) and
                f.shape==(len(TIMES),len(SEEDS)),tag)
        require(np.array_equal(x[0],data['q']) and np.all(k[0]==1),"paired start")
        drift = np.abs(k-1).max(axis=(0,2))
        require(k.min()>0 and (drift.max()==0 if arm=="frozen" else drift.min()>1e-4),tag+" gain")
        require(np.max(np.abs(np.linalg.norm(x,axis=-1)-1))<1e-10,tag+" norm")
        delta = float(np.diff(f,axis=0).min())
        require(delta>=-1e-7,tag+" capital")
        sc = scores(t,w,x)
        final[tag] = x[-1]
        result[tag] = dict(curve={key:a.mean(axis=1).tolist() for key,a in sc.items()},
                           end={key:a[-1].tolist() for key,a in sc.items()},
                           gain=k.mean(axis=(1,2)).tolist(),minimum_increment=delta,
                           capital=f.mean(axis=1).tolist(),readout=readout(t,w,x[-1]))
    refinement = {}
    for mode in MODES:
        tag = name("cell",mode,"live")
        fine = get(tag+"_fine")
        ref = get(tag)
        early = [np.max(np.abs(fine[key][:5]-ref[key][:5,:2])) for key in ('x','k')]
        last = scores(t,w,fine["x"][-1])
        check = max(np.max(np.abs(last[key]-np.array(result[tag]["end"][key][:2])))
                    for key in ("smooth","opposite","uniform","target"))
        require(max(early)<1e-3 and check<.01,tag+" refinement")
        refinement[mode] = dict(early_state_max=float(max(early)),late_share_max=float(check))
    pair = {}
    for graph in GRAPHS:
        for arm in ARMS:
            # Concatenate matching starts before the fixed split.
            x = np.concatenate([final[name(graph,m,arm)] for m in ("balanced","opposed")],axis=2)
            pair[graph+'_'+arm] = readout(t,w,x)
    return dict(tier="PRELIMINARY / EXPLORATORY",times=TIMES, seeds=SEEDS,
                cases=result,tests=decision(result),paired_diagnostic=pair,refinement=refinement)
