"""Evaluate each one-bit branch separately, averaging exact ties within question menus."""
import numpy as np

from ..living.study import require
from . import observer, pulse

POLICIES = ("live","frozen","loud","random","popular","balanced","shared","exact","removed")


def numerical(job, live, frozen, fine):
    graph = job["graph"]
    for data, moving in [(live,True),(frozen,False),(fine,True)]:
        bonds = data["bonds"]
        require(np.array_equal(data["times"],pulse.TIMES) and
                (bonds[:,graph] > 0).all() and (bonds[:,~graph] == 0).all() and
                (np.diff(data["capital"],axis=0) >= -1e-9).all(), "flow")
        require((np.abs(bonds[-1][graph]-1) > 1e-6).all() if moving else
                (bonds == graph[None]).all(), "mobility")
    error = max(float(np.max(np.abs(live[k]-fine[k]))) for k in ("profiles","worlds","bonds"))
    require(error < 1e-6, "refinement")
    return error


def evaluate(data, plan, choices, replies, live, frozen):
    possible = replies["compatible"]
    answers = replies["replies"]
    use = plan["popularity"] >= 0
    require(np.array_equal(plan["graph"].any(axis=1),possible), "prior")
    require(np.all(answers[use[:, :, None] & possible[:, None, :]] >= 0), "missing bit")
    idx = answers.clip(min=0)
    forecast, remaining = [np.take_along_axis(choices[k],idx,axis=2)
                           for k in ("predictions","remaining")]
    hit = forecast == replies["goal_truth"][:,None,:]
    miss = (forecast >= 0) & ~hit
    rows = {}
    for name,prior in [("four",4),("two",2)]:
        trials = possible.sum(axis=1) == prior
        total = int(possible[trials].sum())
        require(total == (24 if prior==4 else 48), "trial count")
        scores = {"passive":dict(correct=0.,wrong=0.,abstain=float(total),unique=0.)}
        for key in POLICIES:
            if key == "removed" and prior == 2:
                continue
            action = choices[key]
            require(not np.any(action & ~use), "invalid choice")
            weight = action/action.sum(axis=1,keepdims=True)
            mask = trials[:,None,None] & possible[:,None,:]
            def count(test):
                return float((weight[:,:,None]*(mask & test)).sum())
            scores[key] = dict(correct=count(hit), wrong=count(miss),
                               abstain=count(forecast < 0), unique=count(remaining == 1))
        helpful = use & (choices["unresolved"] == 0)
        radii = {}
        for arm,record in [("live", live), ("frozen",frozen)]:
            mag = np.abs(record["profiles"])
            best = np.where(helpful,mag,np.inf).min(axis=2)
            worst = np.where(use & ~helpful,mag,np.inf).min(axis=2)
            radii[arm] = (np.maximum(worst-best-observer.TIE,0)[:,trials].min(axis=1)/2).tolist()
        rows[name] = dict(total=total, scores=scores, radius=radii)
    return rows


def report(rows):
    out = {}
    for regime,total in [("four",24),("two",48)]:
        policies = [k for k in (*POLICIES,"passive") if regime=="four" or k!="removed"]
        tally = {k:dict(correct=0., wrong=0., abstain=0., unique=0.) for k in policies}
        passed, gain = True, True
        for row in rows:
            if not row["ready"]:
                passed = gain = False
                for k in policies:
                    tally[k]["abstain"] += total
                continue
            scores = row[regime]["scores"]
            for k,v in scores.items():
                for metric,val in v.items():
                    tally[k][metric] += val
            hits = scores["live"]["correct"]
            passed &= (hits >= .95*total and scores["live"]["wrong"] == 0 and
                       hits >= max(scores[b]["correct"] for b in ("random","popular"))+.2*total)
            gain &= hits > scores["frozen"]["correct"] + 1e-9
        out[regime] = dict(total=total*len(rows), scores=tally, passed=passed, gain=gain)
    return out
