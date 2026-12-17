"""Build alternatives and questions using only recovered cuts and disclosed rows."""
from itertools import product
import numpy as np

from ..ask_once.observer import lines
from ..living.study import require

FAMILIES = ("tags", "nonempty", "free")
TOL = 1e-7


def alternatives(profiles):
    # tags first, truth tables second. We do not assume a cycle or list its edges.
    tags = np.asarray(list(product([0, 1], repeat=6)), dtype=np.int8)
    sizes = (profiles[:, None] // np.array([1000, 100, 10, 1])) % 10
    require(sizes.shape == (6, 4) and np.all((sizes > 0) & (sizes <= 6)), "special profiles")
    tagged = np.unique(tags[:, sizes - 1].sum(axis=2) % 2, axis=0)
    universes = np.full((3, 64, 6), -1, np.int8)
    for f, laws in enumerate([tagged, tagged[tagged.any(axis=1)], tags]):
        universes[f, :len(laws)] = laws
    return universes


def prepare(view, conflict, goals, clues, labels):
    unavailable = dict(ready=np.array(False))
    triples = lines(view["marks"])
    if conflict or triples is None:
        return unavailable
    a, b, c = triples.T
    codes = view["profile"][a, b]
    if (view["profile"][view["lookup"] >= 0] >= 1000).any():
        return unavailable
    profiles = np.unique(codes[codes >= 1000])
    if len(profiles) != 6:
        return unavailable
    laws = alternatives(profiles)
    known = np.full_like(view["lookup"], -1)
    known[a, b] = c
    pools = []
    popularity = view["degree"][triples].sum(axis=1)
    for code in profiles:
        valid = np.flatnonzero((codes == code) & (view["lookup"][a, b] < 0))
        order = np.argsort(-popularity[valid], kind="stable")
        pools.append(valid[order])

    def classify(group):
        x, y, z = group
        if known[x, y] != z:
            return -1
        match = np.flatnonzero(profiles == view["profile"][x, y])
        return int(match[0]) if len(match) else -1

    # The menu never sees the actual world's answers. A history may be repeated
    # with different prior answers. Cache only the geometry of those addresses.
    cache = {}
    rows = []
    for goal, examples, bits in zip(goals, clues, labels):
        fixed = np.vstack((goal, examples[bits >= 0]))
        key = fixed.tobytes()
        if key not in cache:
            blocked = [classify(g) for g in fixed]
            if -1 in blocked or len(set(blocked)) != len(fixed):
                return unavailable
            forbidden = np.zeros(len(view["marks"]), bool)
            forbidden[fixed] = True
            menu = np.full((6, 3), -1, int)
            degree = np.full(6, -1, int)
            for j, pool in enumerate(pools):
                if j not in blocked:
                    eligible = pool[~forbidden[triples[pool]].any(axis=1)]
                    if not len(eligible):
                        return unavailable
                    menu[j] = triples[eligible[0]]
                    degree[j] = popularity[eligible[0]]
            cache[key] = blocked, menu, degree
        blocked, menu, degree = cache[key]
        survive = laws[:, :, 0] >= 0
        for j, bit in zip(blocked[1:], bits):
            survive &= laws[:, :, j] == bit
        if not survive.any(axis=1).all():
            return unavailable
        rows.append(dict(target=blocked[0], menu=menu, degree=degree, active=survive))
    return dict(ready=np.array(True), profiles=profiles, laws=laws,
                **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


def probes(plans):
    """Identical target and graph imply identical traces. Retain every lookup."""
    identities, groups = {}, {}
    addresses = {}
    for seed, plan in plans.items():
        if not plan["ready"]:
            continue
        index = np.empty((*plan["active"].shape[:2], 2), int)
        for i, target in enumerate(plan["target"]):
            for f, mask in enumerate(plan["active"][i]):
                laws = plan["laws"][f, mask].astype(bool)
                identity = (target, laws.tobytes())
                n = len(laws)
                if identity not in identities:
                    group = groups.setdefault(n, [])
                    identities[identity] = (n, len(group))
                    group.append((laws, target))
                index[i, f] = identities[identity]
        addresses[seed] = index
    return addresses, {n: dict(laws=np.stack([r[0] for r in g]),
                               targets=np.asarray([r[1] for r in g])) for n, g in groups.items()}


def response(phases, targets, eligible):
    # Axes are history, family, profile and bit. No law table is accessible.
    ref = phases[np.arange(len(targets)), :, targets, :][:, :, None, :]
    same = np.abs(phases - ref).max(axis=-1)
    exchanged = np.abs(phases - ref[..., ::-1]).max(axis=-1)
    distance = np.minimum(same, exchanged)
    gap = np.abs(phases[..., 1] - phases[..., 0])
    peak = np.where(eligible, gap, -1.).max(axis=-1, keepdims=True)
    return dict(match=eligible & (distance <= TOL),
                contrast=eligible & (gap >= peak-1e-9) & (peak > TOL),
                distance=distance, gap=gap)


def decide(plan, index, traces):
    use = np.broadcast_to((plan["degree"][:, None, :] >= 0), (*index.shape[:2], 6))
    out = dict(uniform=use, popular=np.broadcast_to(
        (plan["degree"] == plan["degree"].max(axis=1, keepdims=True))[:, None, :], use.shape))
    for mode in ("live", "frozen", "fine"):
        phases = np.empty((*use.shape, 2))
        for n in np.unique(index[..., 0]):
            mask = index[..., 0] == n
            phases[mask] = traces[n][mode]["profiles"][-1, index[mask, 1]]
        selected = response(phases, plan["target"], use)
        out.update({mode+"_"+k: v for k, v in selected.items()})
    for policy in ("match", "contrast"):
        require(np.array_equal(out["live_"+policy], out["fine_"+policy]), "choice refinement")

    # Precommit both reply branches, including any abstention. Only the exact
    # control may select its question using these branch forecasts.
    laws = plan["laws"]
    goal = np.moveaxis(laws[:, :, plan["target"]], -1, 0)
    possible = plan["active"]
    yes, no = possible & (goal == 1), possible & (goal == 0)
    ambiguous = yes.any(axis=-1) & no.any(axis=-1)
    predictions = np.full((*use.shape, 2), -1, np.int8)
    for bit in (0, 1):
        keep = laws[None] == bit
        y = (keep & yes[..., None]).any(axis=2)
        n = (keep & no[..., None]).any(axis=2)
        predictions[..., bit] = np.where(y ^ n, y.astype(int), -1)
    exact = use & ambiguous[..., None] & (predictions >= 0).all(axis=-1)
    return dict(**out, predictions=predictions, ambiguous=ambiguous, exact=exact)
