"""Predict product, inverse or abstention from the table before simulating it."""
from itertools import combinations

import numpy as np

from ..living.study import put, require
from ..universes import probe, tables

CASES = {"left": (16, 96716), "right": (16, 96716), "circle": (22, 96722),
         "mixed": (32, 96732)}
KINDS = ("both", "forward", "inverse", "tie")


def structure(name):
    n, seed = CASES[name]
    ids = np.random.default_rng(seed).permutation(n)
    x, y = np.indices((n, n))
    if name == "circle":
        # Nonzero symbols are residues shifted by one. Take midpoint off diagonal.
        t = 1 + ((x + y - 2) * (n//2)) % (n-1)
        np.fill_diagonal(t, 0)
        t[:, 0] = t[0, :] = np.arange(n)
    else:
        # A symmetric offset on each pair of high parts acts on the two low bits.
        h = n//4
        offset = np.zeros((h, h), dtype=int)
        lines = sorted({tuple(sorted((i,j,i^j))) for i,j in combinations(range(1,h),2)})
        for index, line in enumerate(lines):
            pattern = {"left": (0,1,2), "right": (1,0,2),
                       "mixed": ((0,0,0), (1,1,1), (0,1,1), (1,0,1),
                                 (1,1,0), (1,2,3), (2,0,1))[index]}[name]
            for (i,j), s in zip(combinations(line,2), pattern):
                offset[i,j] = offset[j,i] = s
        t = x ^ y ^ offset[x//4,y//4]
    table = np.empty_like(t)
    table[np.ix_(ids,ids)] = ids[t]
    return table, ids


def forecast(table, unit):
    """Grader only, with no response data. Output columns a,b,F,L,R,type,predicted."""
    n = len(table)
    a,b = np.where((~np.eye(n,dtype=bool)) & (np.arange(n)[:,None]!=unit)
                   & (np.arange(n)!=unit))
    inv = np.argsort(table,axis=1)
    f, l, r = table[a,b], inv[a,b], inv[b,a]
    kind = np.select([f==l, l==r, f==r], [0,1,2], default=3)
    choice = np.choose(kind, (f, f, l, -1))
    return np.column_stack((a,b,f,l,r,kind,choice))


def strengths(table, unit, k):
    """One weight per symmetry class (excluding neutral rows and repeated roles)."""
    n = len(table)
    x, y = np.indices(table.shape)
    distinct = (x != unit) & (y != unit) & (x != y)
    roles, spread = np.zeros((n,4)), 0.
    for a in range(n):
        if a == unit:
            continue
        operand = (x==a) | (y==a)
        for g,mask in enumerate([distinct & ~operand & (table!=a), distinct & operand,
                                 distinct & (table==a), (x==y) & (x!=a) & (x!=unit)]):
            values = k[a,mask.ravel()]
            roles[a,g] = values.mean()
            spread = max(spread,float(np.ptp(values)))
    return roles, spread


def predicted_slopes(table, unit, queries, roles):
    a,b,f,l,r = queries[:,:5].T
    j = np.arange(len(table))
    k0,ki,ko,ks = roles[a].T
    trial = k0[:,None] - (k0-ki)[:,None]*((j==f[:,None]).astype(int)+(j==l[:,None]))
    trial += (k0-ko)[:,None]*(j==r[:,None])
    trial[:,unit] = ks
    trial[np.arange(len(a)),a] = ko
    return 2*trial


def intervention(table, unit, k):
    """Grader-assisted causal control. Replace only output-a off-diagonal weights."""
    n = len(table)
    levels, _ = strengths(table,unit,k)
    edited = k.copy()
    x,y = np.indices(table.shape)
    for a in range(n):
        if a != unit:
            rows = (table==a) & (x!=unit) & (y!=unit) & (x!=y)
            edited[a,rows.ravel()] = levels[a,0]
    return edited


def assay(table, ids, seed):
    B = tables.incidence(table)
    record = dict(table=table, ids=ids, forecast=forecast(table,ids[0]))
    record.update(probe.memory(B,seed))
    k = intervention(table, ids[0], record["live_k"][-1])
    record["edited_k"] = k
    record["edited_velocity"] = probe.slopes(B,np.zeros_like(table,dtype=float),k)
    # Extra-information positive control. Announce both sites on a fresh uniform bank.
    eye = np.eye(len(table))
    pair = probe.pairs(len(table))
    bank = np.vstack([eye, eye[pair[:,0]]+eye[pair[:,1]]])
    record["paired_flow"] = probe.push(B,.8*bank,np.ones((len(bank),len(B))))
    return record


def run():
    raw = {}
    for name,(_,seed) in CASES.items():
        table, ids = structure(name)
        put(raw,name,assay(table,ids,seed))
    return raw


def score(obs):
    table, ids = obs["table"], obs["ids"]
    n, unit = len(table), ids[0]
    info = tables.summarize({"ids":ids,"xor":table})["xor"]
    require(info["identity"]==unit and info["commutative"] and info["latin"] and
            info["diagonal_identity_count"]==n and info["gram_max_abs"]==0,"table")
    queries = forecast(table,unit)
    require(np.array_equal(queries,obs["forecast"]),"forecast")
    a,b,f,l,r,kind,answer = queries.T
    for mode in probe.MODES:
        k = obs[mode+"_k"]
        require(np.all(k>0) and np.min(np.diff(obs[mode+"_F"],axis=0))>=-1e-9,"flow")
        if mode != "live":
            require(np.all(k==(2 if mode=="double" else 1)),"control")
    direct = probe.memory_score(obs,table,unit,np.zeros_like(table,dtype=bool))
    checks = direct["checks"]
    require(checks["tangent"]<1e-6 and checks["restore"]<1e-10 and
            checks["transplant"]<1e-10,"instrument")
    roles,spread = strengths(table,unit,obs["live_k"][-1])
    k0,ki,ko,ks = roles[a].T
    # When F=L the smallest deduction is 2*d_in - d_out. Otherwise it is d_in.
    low = np.minimum(ko,ks)-ki
    model = predicted_slopes(table,unit,queries,roles)
    outside = b[:,None]!=np.arange(n)
    slope = probe.slope(obs["reset_velocity"])[a,b]
    formula = probe.absmax((model-slope)[outside])
    predicted = np.where(f==l,f,-1)
    results = {}
    for arm in ("reset","natural","edited","shuffle","erase","frozen","double","residue"):
        scores = probe.slope(obs[arm+"_velocity"])[a,b]
        choice,_ = probe.pick(scores,b)
        target = predicted if arm=="edited" else answer
        results[arm] = dict(queries=len(a),products=int(sum(choice==f)),
                            selected_inverse_only=int(sum((choice==l)&(l!=f))),
                            ties=int(sum(choice<0)),unpredicted=int(sum(choice!=target)))
    u,v = probe.pairs(n).T
    m = (u!=unit)&(v!=unit)
    selected,_ = probe.pick(probe.interaction(obs["paired_flow"],n),v,u)
    results["simultaneous"] = probe.grade(selected,table[u,v],m)
    checks.update(class_spread=spread,formula_error=formula,
                  min_ki_advantage=float(low.min()),min_output_shift=float((k0-ko).min()))
    gate = dict(
        roles=bool(spread<1e-10 and formula<1e-6 and low.min()>1e-6 and (k0-ko).min()>1e-6),
        prediction=results["reset"]["unpredicted"]==0,
        natural=results["natural"]["unpredicted"]==0 and checks["phase"]<1e-8,
        edit=results["edited"]["unpredicted"]==0,
        fixed=all(results[x]["ties"]==len(a) for x in ("erase","frozen","double","residue")),
        positive=results["simultaneous"]["correct"]==int(m.sum()))
    return dict(n=n,undo_failures=info["undo_failures"],associativity_failures=info["associativity_failures"],
                forecast={key:int(sum(kind==i)) for i,key in enumerate(KINDS)},
                observed=results,checks=checks,criteria=gate)


def summarize(raw):
    panels,obs = {},{}
    for name in CASES:
        view = {k[len(name)+1:]:v for k,v in raw.items() if k.startswith(name+"_")}
        t, ids = structure(name)
        require(np.array_equal(t,view["table"]) and np.array_equal(ids,view["ids"]),"case")
        obs[name], panels[name] = view, score(view)
    p,q = obs["left"],obs["right"]
    writers = p["ids"][4:8]
    cues = p["ids"][8:]
    section = np.ix_(writers,cues)
    changes = int(np.sum(p["table"][section]!=q["table"][section]))
    gap = probe.absmax(probe.slope(p["reset_velocity"])[writers] -
                       probe.slope(q["reset_velocity"])[writers])
    x = probe.absmax(p["live_x"][:,writers]-q["live_x"][:,writers])
    k = probe.absmax(p["live_k"][:,writers]-q["live_k"][:,writers])
    return dict(tier="PRELIMINARY / EXPLORATORY",panels=panels,
                twins=dict(changed_products=changes, max_response_gap=gap, phase_gap=x,
                           strength_gap=k, criteria=changes==32 and max(gap,x,k)<1e-10))
