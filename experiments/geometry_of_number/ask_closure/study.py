"""Positive-row propagation and one-at-a-time inversions. No hidden key access."""
import numpy as np

from ..ask_once import observer as o
from ..compatibility import reader
from ..living.study import require


def closure(view):
    link = view["lookup"]
    start = view["marks"]
    history = [start.copy()]
    a,b = np.where(np.triu(link >= 0,1))
    c = link[a,b]
    conflict = bool(view["conflicts"].sum())
    while not conflict:
        m = history[-1]
        # Each row supplies all three choices of the unknown site via its three pairs.
        i,j = np.where((m[a] >= 0) & (m[b] >= 0))
        proposed = m[a[i],j] ^ m[b[i],j]
        lo = np.full_like(m,2)
        hi = np.full_like(m,-1)
        np.minimum.at(lo,(c[i],j),proposed)
        np.maximum.at(hi,(c[i],j),proposed)
        conflict = bool(((hi >= 0) & ((lo != hi) | ((m >= 0) & (hi != m)))).any())
        add = (hi >= 0) & (m < 0)
        if conflict or not add.any():
            break
        history.append(np.where(add,hi,m))
    return dict(history=np.stack(history),conflict=np.array(conflict))


def apply(view, passes):
    marks = passes["history"][-1]
    return dict(view, marks=marks, profile=reader.profiles(marks))


def reverse(plan):
    sources, changes = np.where((plan["popularity"] >= 0) &
                              (plan["graph"].sum(axis=2) == 2) &
                              (plan["graph"].any(axis=1).sum(axis=1) == 4)[:,None])
    require(len(sources)==30 and np.all(np.unique(sources,return_counts=True)[1] == 5),
            "balanced menu")
    out = {k:plan[k][sources] for k in ("target","graph","popularity","menu")}
    out["graph"][np.arange(len(sources)),changes] ^= True
    return dict(**out, sources=sources, flip=changes)


def flip_reply(original, plan):
    out = {k:v[plan["sources"]] for k,v in original.items()}
    out["replies"][np.arange(len(plan["flip"])),plan["flip"]] ^= 1
    return out


def tails(plan, trace, quiet=False):
    which = (plan["graph"].any(axis=1).sum(axis=1)==4)[:,None]
    allowed = which & (plan["graph"].sum(axis=2)==2) & (plan["popularity"] >= 0)
    amplitude = np.abs(trace["profiles"][2])
    med = np.median(amplitude[allowed].reshape(-1,5),axis=1)
    distance = np.abs(amplitude[allowed].reshape(-1,5)-med[:,None])
    if quiet:
        distance = -amplitude[allowed].reshape(-1,5)
    out = np.zeros_like(allowed)
    out[allowed] = (distance >= distance.max(axis=1)[:,None]-o.TIE).ravel()
    return out


def decisions(plan, live, frozen, fine):
    result = o.preferences(plan, live, frozen, fine)
    tail = tails(plan,live)
    require(np.array_equal(tail,tails(plan,fine)), "tail refinement")
    return dict(**result,**o.decode(plan),tail=tail,tail_frozen=tails(plan,frozen),
                balanced_quiet=tails(plan,live,quiet=True))


def wording(plan, choices, flipped, altered, answers):
    take, change = flipped["sources"], flipped["flip"]
    row = np.arange(len(take))
    for name in ("predictions","remaining"):
        predicted = altered[name].copy()
        predicted[row,change] = predicted[row,change,::-1]
        require(np.array_equal(predicted,choices[name][take]),"reply inversion")
    require(np.array_equal(altered["exact"],choices["exact"][take]), "exact selection")
    def counts(k, decision, reply):
        kept = decision[k]
        weights = kept/kept.sum(axis=1)[:,None]
        predictions = np.take_along_axis(decision["predictions"],
                                         reply["replies"].clip(min=0), axis=2)
        ok = predictions == reply["goal_truth"][:,None,:]
        wrong = (predictions >= 0) & ~ok
        return {metric:float((weights[:,:,None]*vals).sum()) for metric,vals in
                (("correct",ok),("wrong",wrong),("abstain",predictions<0))}
    orig = np.unique(take)
    base = {k:v[orig] for k,v in choices.items()}
    raw = {k:v[orig] for k,v in answers.items()}
    inverted = flip_reply(answers,flipped)
    keys = ("live","frozen","popular","balanced","random","shared","exact","tail","tail_frozen","balanced_quiet")
    return dict(before={k:counts(k,base,raw) for k in keys},
                after={k:counts(k,altered,inverted) for k in keys},
                changed={k:int(np.any(choices[k][take] != altered[k],axis=1).sum()) for k in keys},
                cases=int(len(take)), total=4*int(len(take)))


def results(rows):
    strict, invariant, tails_pass = True, True, True
    first, second, path = 0., 0., 0.
    for row in rows:
        if not row["ready"]:
            strict = tails_pass = False
            if invariant:
                invariant = None
            continue
        w = row["wording"]
        first += w["after"]["live"]["correct"]
        second += w["after"]["tail"]["correct"]
        if w["changed"]["live"] or w["after"]["live"]["correct"] != 5*w["before"]["live"]["correct"]:
            invariant = False
        tails_pass &= w["before"]["tail"]["correct"] == 24 and w["after"]["tail"]["correct"] == 120
        path += sum(row[a]["scores"]["live"]["correct"] for a in ("four","two")) if row["paths"] else 0
    from ..ask_once.score import report
    base = report(rows)
    hits = sum(base[a]["scores"]["live"]["correct"] for a in ("four","two"))
    strict &= hits > path and all(base[a]["passed"] for a in ("four","two"))
    return dict(by_prior=base, direct_hits=path, closure_hits=hits,
                quiet_reworded=first, tail_reworded=second,
                passed=dict(closure=strict, invariant=invariant, tails=tails_pass and second>first))
