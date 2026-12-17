"""Form a public law graph and a menu using the observed cut code only."""
import numpy as np

from ..living.study import require

TYPES = np.array([117,126,135,144,225,234,333,1116,1125,1134,1224,1233,2223])
LAWS = 4
TIE = 1e-9
KINDS = len(TYPES)


def lines(marks):
    # Use the recovered coordinates. The reference column is identically zero.
    n = len(marks)
    words = marks[:, 1:] @ (1 << np.arange(marks.shape[1]-1))
    if (marks < 0).any() or not np.array_equal(np.sort(words), np.arange(1, n+1)):
        return None
    ids = np.r_[-1, np.argsort(words)]
    a, b = np.triu_indices(n, 1)
    c = ids[words[a] ^ words[b]]
    return np.stack([a,b,c], axis=1)[b < c]


def prepare(view, laws, goals, clues):
    # No hidden row list, actual law, or announced profile IDs.
    incidence = view["lookup"]
    triples = lines(view["marks"])
    if triples is None:
        return {"ready": np.array(0)}
    a,b,c = triples.T
    partner = np.full_like(incidence, -1)
    partner[a,b] = c
    free = incidence[a,b] < 0
    triples = triples[free]
    counts = view["degree"][triples].sum(axis=1)
    kind = np.searchsorted(TYPES, view["profile"][tuple(triples[:,:2].T)])
    require((TYPES[kind] == view["profile"][tuple(triples[:,:2].T)]).all(), "profile")
    rows = []
    for goal, clue in zip(goals, clues):
        fixed = [goal] if clue[0] < 0 else [goal,clue]
        if any(partner[x,y] != z for x,y,z in fixed):
            return {"ready": np.array(0)}
        blocked = [np.searchsorted(TYPES,view["profile"][x,y]) for x,y,z in fixed]
        target = blocked[0]
        surviving = np.ones(LAWS, dtype=bool) if len(fixed)==1 else laws[blocked[1]]
        graph = laws & surviving[None,:]
        if graph[target].sum()*2 != surviving.sum():
            return {"ready": np.array(0)}
        eligible = (~np.isin(triples,np.concatenate(fixed)).any(axis=1)
                    & ~np.isin(kind,blocked) & graph.any(axis=1)[kind])
        reps = np.full((KINDS,3),-1,dtype=int)
        popularity = np.full(KINDS,-1,dtype=int)
        for k in range(KINDS):
            options = np.flatnonzero(eligible & (kind == k))
            if len(options):
                best = options[counts[options].argmax()]
                reps[k], popularity[k] = triples[best], counts[best]
        if not (popularity >= 0).any():
            return {"ready": np.array(0)}
        rows.append(dict(graph=graph,target=target,menu=reps,popularity=popularity))
    return dict(ready=np.array(1), **{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def preferences(plan, live, frozen, fine):
    """All policy decisions are computed before any answer is consulted."""
    graph, target = plan["graph"], plan["target"]
    allowed = plan["popularity"] >= 0
    relevant = graph.any(axis=1)
    forecast = graph[np.arange(len(graph)),target]
    common = (graph & forecast[:,None,:]).sum(axis=2)
    splits = np.abs(2*graph.sum(axis=2)-relevant.sum(axis=1)[:,None])
    # Count cross-forecast pairs on which this question sounds identical.
    same = graph[:,:,:,None] == graph[:,:,None,:]
    rivals = forecast[:,:,None] & (relevant & ~forecast)[:,None,:]
    unresolved = (same & rivals[:,None,:,:]).sum(axis=(2,3))

    def minimize(cost, use=allowed):
        best = np.where(use,cost,np.inf).min(axis=1)
        return use & (cost <= best[:,None]+TIE)

    amplitude = np.abs(live["profiles"][2])
    quiet = minimize(amplitude)
    require(np.array_equal(quiet,minimize(np.abs(fine["profiles"][2]))), "choice refinement")
    trials = dict(live=quiet, frozen=minimize(np.abs(frozen["profiles"][2])),
                  loud=minimize(-amplitude), random=allowed, popular=minimize(-plan["popularity"]),
                  balanced=minimize(splits), shared=minimize(common), exact=minimize(unresolved),
                  removed=minimize(amplitude,allowed & (common > 0)))
    require(all(v.any(axis=1).all() for v in trials.values()), "empty policy")
    return dict(**trials, common=common, unresolved=unresolved)


def decode(plan):
    """Precommit both branches of the reply. -1 denotes an unresolved forecast."""
    possible = plan["graph"].any(axis=1)
    goal = plan["graph"][np.arange(len(possible)), plan["target"]]
    graph = plan["graph"]
    keep = (graph[:,:,None,:] == np.array([0,1])[None,None,:,None]) & possible[:,None,None,:]
    yes = (keep & goal[:,None,None,:]).any(axis=-1)
    no = (keep & ~goal[:,None,None,:]).any(axis=-1)
    return dict(remaining=keep.sum(axis=-1), predictions=np.where(yes ^ no, yes.astype(int),-1))
