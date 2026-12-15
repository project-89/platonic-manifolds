"""M3D-03. Chemistry first, with held-out energies unavailable to the atlas."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import i0e, i1e

from zero_nn.coherence_capital import insert_online_coherence_capital as insert
from zero_nn.coherence_capital import solve_coherence_capital_lohe as settle

from .adapter import require
from .native_paths import integrate

ARMS = ("live", "tau20", "tau100", "snapshot", "reset", "frozen", "uniform",
        "mean", "swap", "shuffle", "previous")
FAMILIES = ("R1", "R2", "substitution", "R4", "R5")
SEED = 20261215


def shuffled_prefix(s, c, initial, rid, direction):
    """Permute paired channel observations in the observed prefix only."""
    rng = np.random.default_rng([SEED, int(rid[1:]), direction, len(s)])
    shuffled = c.copy()
    shuffled[1:-1] = c[1:-1][rng.permutation(len(s) - 2)]
    return integrate(s, shuffled, initial, 500)[-1]


def states(path):
    """[interior image, direction, unordered pair channel, field]. No target access."""
    x, s = np.array(path["static"]), np.array(path["s"])
    c, star = x[:, :, 1], x[:, :, 3]
    k = {clock: np.array(v).transpose(1, 0, 2)[1:-1] for clock, v in path["couplings"].items()}
    live = k["500"]
    shuffle = np.empty_like(live)
    for j, i in enumerate(range(1, len(s) - 1)):
        for direction, prefix in enumerate((slice(None, i + 1), slice(None, i - 1, -1))):
            shuffle[j, direction] = shuffled_prefix(s[prefix], c[prefix], star[prefix][0],
                                                    path["id"], direction)
    swap = live[:, :, ::-1].copy()
    require(np.array_equal(swap[:, :, ::-1], live), "Channel restoration failed")
    traces = dict(live=live, tau20=k["20"], tau100=k["100"], snapshot=0., reset=star[1:-1, None],
                  frozen=star[[0, -1]], uniform=3., mean=live.mean(2, keepdims=True),
                  swap=swap, shuffle=shuffle, previous=np.stack((c[:-2], c[2:]), axis=1))
    static = np.broadcast_to(x[1:-1, None], (*live.shape, 4))
    return {arm: np.concatenate((static, np.broadcast_to(traces[arm], live.shape)[..., None]), axis=-1)
            for arm in ARMS}


def affinity(ref, query):
    """Unordered pairs. Channel exchange preserves the whole local record."""
    scale = ref.std(axis=(0, 1))
    scale[scale < 1e-12] = 1.

    def flat(x):
        return (x / scale).reshape(len(x), -1)

    a = flat(ref)
    b = flat(np.concatenate((ref, query)))
    distance = np.minimum(cdist(b, a, "sqeuclidean"),
                          cdist(b, flat(ref[:, ::-1]), "sqeuclidean")) / a.shape[1]
    affinity = 1 / (1 + distance)
    n = len(ref)
    w = affinity[:n]
    np.fill_diagonal(w, 0.)
    w = (w + w.T) / 2
    inv = 1 / np.sqrt(w.sum(axis=1))
    norm = w * inv[:, None] * inv[None, :]
    raw = affinity[n:]
    cross = raw * inv[None, :] / np.sqrt(raw.sum(axis=1, keepdims=True))
    return (norm + norm.T) / 2, cross, raw, scale


def neighbors(similarity, labels):
    """Average exactly ten reference weights, sharing boundary ties equally."""
    require(similarity.shape[1] == len(labels) >= 10 and np.isfinite(similarity).all(),
            "Bad similarity input")
    cutoff = np.partition(similarity, -10, axis=1)[:, -10, None]
    above = similarity - cutoff > 1e-12
    tied = np.abs(similarity - cutoff) <= 1e-12
    share = (10 - above.sum(1)) / tied.sum(1)
    weights = above + tied * share[:, None]
    return (weights @ labels) / 10


def solve(ref, query, y_train, seed, keep_coordinates=False):
    kernel, cross, raw, scale = affinity(ref, query)
    z, bath = settle(kernel, dim=16, p=.5, steps=200, seed=seed, tol=1e-6)
    # Freeze the reference solution. Every query updates only its own incident edges.
    fixed = insert(cross, bath)
    edges = cross.copy()
    for i in range(8):
        state = fixed if i == 0 else insert(edges, bath)
        cosine = state @ z.T
        edges += (cosine * i1e(edges) / i0e(edges) - 2 * edges / 25) / 8
    live = insert(edges, bath)
    motion = np.linalg.norm(edges - cross, axis=1) / np.linalg.norm(cross, axis=1)
    require(bath.monotone_legal and np.isfinite(motion).all() and motion.min() > 0
            and np.min(edges) > 0, "Invalid trajectory or stationary query")
    diag = dict(scale=scale.tolist(), motion=motion.tolist(), pr=float(bath.pr),
                steps=int(bath.n_accepted_steps), converged=bool(bath.converged),
                stop=bath.stop_reason, gradient=float(bath.final_rel_grad),
                monotone=bool(bath.monotone_legal), capital=list(bath.capital_history))
    if keep_coordinates:
        diag.update(anchors=z.tolist(), queries=live.tolist())
    return dict(atlas=neighbors(live @ z.T, y_train), fixed=neighbors(fixed @ z.T, y_train),
                direct=neighbors(raw, y_train)), diag


def labels(path):
    increments = np.diff(path["energy"]) / np.diff(path["s"])
    return np.stack((increments[1:], -increments[:-1]), axis=1)


def holdout(paths, features, family, reverse=False):
    train = [p for p in paths if p["family"] != family]
    test = [p for p in paths if p["family"] == family]
    require(train and test and {p["id"] for p in train}.isdisjoint(p["id"] for p in test),
            "Reaction overlap or empty fold")
    seed = SEED + FAMILIES.index(family)
    y_train = np.concatenate([labels(p).ravel() for p in train])
    predictions, fits = {}, {}
    for arm in (reversed(ARMS) if reverse else ARMS):
        def stack(rows, variant):
            return np.concatenate([features[p["id"]][variant].reshape(-1, 2, 5) for p in rows])

        # Amendment 1. The simultaneous exchange is an isometry. Perturb queries alone.
        train_arm = "live" if arm == "swap" else arm
        out, fits[arm] = solve(stack(train, train_arm), stack(test, arm), y_train, seed,
                               train_arm == "live")
        for name, values in out.items():
            offset = 0
            cell = {}
            for p in test:
                stop = offset + 2 * (len(p["s"]) - 2)
                cell[p["id"]] = values[offset:stop].reshape(-1, 2).tolist()
                offset = stop
            require(offset == len(values), "Incomplete fold")
            predictions[arm + "/" + name] = cell
    require(fits["swap"]["anchors"] == fits["live"]["anchors"]
            and fits["swap"]["scale"] == fits["live"]["scale"], "Swap moved the bath")
    for name in out:
        require(predictions["uniform/" + name] == predictions["snapshot/" + name],
                "Constant-coordinate control changed the prediction")
    return dict(family=family, seed=seed, train=[p["id"] for p in train],
                test=[p["id"] for p in test], predictions=predictions, diagnostics=fits)
