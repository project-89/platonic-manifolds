"""A targeted address exchange. Tie resolution reads only the observed lookup."""
import numpy as np

from ..compatibility import reader as r, world
from ..living.study import require
from ..role_blind.study import incidence

OLD = 98204
LIMIT = 6


def top(deg):
    order = np.lexsort((np.arange(len(deg)), -deg))
    return np.r_[deg[order[7:11]], order[8:10]]


def scan():
    """Same visible order as world.make. Compute degrees before canonical sorting."""
    parts = world.strata(world.DIM)
    rows = []
    n = (1 << world.DIM)-1
    for seed in range(98300, 100300):
        streams = [np.random.default_rng(g) for g in np.random.SeedSequence(seed).spawn(4)]
        ids = streams[0].permutation(n)
        common, a, b = [2*np.bincount(ids[gen.permutation(x)[:len(x)*3//4]-1].ravel(), minlength=n)
                        for gen, x in zip(streams[1:], parts.values())]
        left, right = top(common+a), top(common+b)
        qualifies = bool(left[0] > left[1] == left[2] > left[3] and right[1] > right[2])
        rows.append(np.r_[seed, left, right, int(qualifies)])
        if qualifies and sum(row[-1] for row in rows) == LIMIT:
            break
    return {"scan":np.stack(rows)}


def rename(grid, perm):
    """Change names on values as well as axes for a third-member grid."""
    swapped = grid[np.ix_(perm, perm)]
    return np.where(swapped < 0, -1, perm[swapped]).astype(grid.dtype)


def select(totals):
    clear = np.flatnonzero(np.asarray(totals) == 0)
    return int(clear[0]) if len(clear) == 1 else -1


def alternate(link):
    deg = (link >= 0).sum(axis=1)
    d8, d9, d10, d11, u, v = top(deg)
    require(d8 > d9 == d10 > d11, "boundary tie")
    perm = np.arange(len(deg))
    perm[[u,v]] = [v,u]
    renamed = r.predict(rename(link, perm))
    # Map these raw decisions back to the original addresses.
    result = {k:renamed[k][np.ix_(perm, perm)] for k in ("status","profile")}
    result.update(hubs=perm[renamed["hubs"]], marks=renamed["marks"][perm],
                  conflicts=renamed["conflicts"], catalogue=renamed["catalogue"],
                  gated=rename(renamed["gated"], perm))
    return result


def verify(original, other):
    # Direct path computation with only the last selected landmark changed.
    link, hubs = original["lookup"], original["hubs"].copy()
    hubs[-1] = top(original["degree"])[-1]
    marks, conflicts = r.cuts(link, hubs)
    profile = r.profiles(marks)
    catalogue = np.unique(profile[(link >= 0) & (profile >= 0)])
    status = r.classify(profile,catalogue)
    gated = np.where(status == r.REJECT, -1, original["offer"])
    for name, arr in dict(hubs=hubs, marks=marks, conflicts=conflicts, profile=profile,
                          catalogue=catalogue, status=status, gated=gated).items():
        require(np.array_equal(other[name], arr), name)


def compare(key, left, other, right):
    verify(left, other)
    choices = (left, other)
    conflicts = [int(a["conflicts"].sum()) for a in choices]
    choice = select(conflicts)
    chosen = choices[choice] if choice >= 0 else dict(
        status=np.full_like(left["status"], r.UNKNOWN), gated=np.full_like(left["gated"], -1))
    result = {}
    for direction in ("A","B"):
        extra = key[direction]
        targets = incidence(len(key["ids"]), extra[len(extra)*3//4:])
        use = np.triu(targets >= 0, 1)
        require(all((o["lookup"][use] < 0).all() for o in (left,right)), "pair leak")
        item = dict(total=int(use.sum()))
        for tag, candidate in zip(("first","second","selected"),(*choices,chosen)):
            allow, deny = (candidate,right) if direction == "A" else (right,candidate)
            rejected = use & (deny["status"] == r.REJECT)
            item[tag] = dict(both=int((rejected & (allow["status"] == r.ACCEPT)).sum()),
                             action=int((rejected & (allow["gated"] == targets)).sum()))
        result[direction] = item
    truth = set(key["ids"][[2**i-1 for i in range(world.DIM)]+[len(key["ids"])-1]])
    return dict(change=result, choice=choice, conflicts=conflicts,
                boundary=top(left["degree"]).tolist(),
                landmarks=[len(truth.intersection(a["hubs"])) for a in choices],
                other_world_landmarks=len(truth.intersection(right["hubs"])))


def aggregate(rows):
    cells = [row["change"][k] for row in rows for k in ("A","B")]
    def hits(x, tag):
        return x[tag]["both"]
    total = sum(c["total"] for c in cells)
    selected = sum(hits(c,"selected") for c in cells)
    mean = sum(hits(c,"first")+hits(c,"second") for c in cells)/2
    ok = (len(rows) == LIMIT and all(r["choice"] >= 0 for r in rows) and selected > mean
          and all(100*hits(c,"selected") >= 95*c["total"]
                  and hits(c,"selected") >= max(hits(c,"first"),hits(c,"second")) for c in cells))
    return dict(total=total, selected=selected, arbitrary=mean,
                action=sum(c["selected"]["action"] for c in cells),
                first=sum(hits(c,"first") for c in cells), second=sum(hits(c,"second") for c in cells),
                passed=ok if len(rows) == LIMIT else None)
