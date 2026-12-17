"""Finite census. Labels enter here, after full-grid prediction."""
import numpy as np

from ..living.study import require
from ..role_blind.study import incidence
from . import reader as r, world as w


def count(x):
    return int(np.count_nonzero(x))


def matched(score, correct, false, keep):
    """Expected false commitments at exactly keep genuine hits, randomized ties."""
    if not keep:
        return 0.
    hits, errors = score[correct], score[false]
    threshold = np.sort(hits)[-keep]
    fraction = (keep-count(hits > threshold))/count(hits == threshold)
    return count(errors > threshold) + fraction*count(errors == threshold)


def diagnostics(ids, data):
    # Eliminate the arbitrary choice of reference before comparing recovered rows.
    atom_ids = ids[[2**i-1 for i in range(w.DIM)] + [len(ids)-1]]
    hubs = data["hubs"]
    found = count(np.isin(hubs, atom_ids))
    complete = (data["marks"] >= 0).all(axis=1)
    exact = None
    if found == len(atom_ids):
        order = np.array([list(atom_ids).index(k) for k in hubs])
        bits = ((np.argsort(ids)[:, None]+1) >> order) & 1
        exact = count(complete & ((bits ^ bits[:, :1]) == data["marks"]).all(axis=1))
    return dict(landmarks=found, complete=count(complete), exact=exact,
                conflicts=int(data["conflicts"].sum()), profiles=len(data["catalogue"]))


def summary(key, case, data):
    visible, held = w.split(key, case)
    n = len(key["ids"])
    seen = incidence(n, visible)
    test = incidence(n, held)
    require(np.all(seen[test >= 0] < 0), "seen test pair")
    require(np.array_equal(data["lookup"], seen), "measurement")
    offered = data["offer"]
    proposed = offered >= 0
    require(not np.any((seen >= 0) & proposed), "already seen")
    good = np.triu(test >= 0, 1)
    bad = np.triu((test < 0) & (seen < 0), 1)
    hit = good & (offered == test)
    false = bad & proposed
    status = data["status"]
    kept = data["gated"] >= 0
    keep = count(hit & kept)
    deg = data["degree"]
    strength = deg[:, None] + deg[None, :] + deg[offered.clip(min=0)]
    controls = dict(votes=matched(data["votes"], hit, false, keep),
                    degree=matched(strength, hit, false, keep),
                    random=count(false)*keep/count(hit) if keep else 0.)
    wrong = count(false & kept)
    require(not count(good & proposed & ~hit), "wrong parity completion")
    return dict(visible=len(visible), genuine=count(good), invalid=count(bad),
                offered_true=count(hit), correct=keep, missed=count(good)-keep,
                lost=count(hit)-keep, offered_false=count(false), false=wrong,
                invalid_veto=count(bad & (status == r.REJECT)),
                valid_veto=count(good & (status == r.REJECT)),
                valid_unknown=count(good & (status == r.UNKNOWN)),
                invalid_unknown=count(bad & (status == r.UNKNOWN)),
                fixed_correct=count(hit & (data["fixed"] != r.REJECT)),
                fixed_false=count(false & (data["fixed"] != r.REJECT)),
                controls=controls, recovery=diagnostics(key["ids"], data),
                superposition=float(data["checks"].max()))


def switched(key, jobs):
    result = {}
    for x, y in (("A", "B"), ("B", "A")):
        # Only hidden extension pairs. The remaining extension rows never enter this score.
        events = key[x]
        target = incidence(len(key["ids"]), events[len(events)*3//4:])
        use = np.triu(target >= 0, 1)
        legal, illegal, same = jobs[x], jobs[y], jobs["ordinary3"]
        require(all(np.all(t["lookup"][use] < 0) for t in (legal, illegal, same)), "switch leak")

        def both(a, b):
            return count(use & (a == r.ACCEPT) & (b == r.REJECT))

        swapped = [r.classify(a["profile"], b["catalogue"])
                   for a,b in [(legal, illegal), (illegal, legal)]]
        result[x] = dict(total=count(use), supported=count(use & (legal["status"] == r.ACCEPT)),
                         rejected=count(use & (illegal["status"] == r.REJECT)),
                         both=both(legal["status"], illegal["status"]),
                         fixed=both(legal["fixed"], illegal["fixed"]),
                         swapped=both(*swapped), identical=both(same["status"], same["status"]),
                         completed=count(use & (legal["gated"] == target)),
                         false=count(use & (illegal["gated"] >= 0)),
                         action=count(use & (legal["gated"] == target) &
                                      (illegal["status"] == r.REJECT)))
    return result


def pass_main(row):
    return (row["correct"] == row["offered_true"] and
            100*row["correct"] >= 95*row["genuine"] and
            20*row["false"] <= row["offered_false"] and
            row["false"] < min(row["controls"].values()))


def pass_change(change):
    return all(100*t["both"] >= 95*t["total"] and t["both"] > max(t["fixed"], t["swapped"])
               and t["identical"] == 0 for t in change.values())
