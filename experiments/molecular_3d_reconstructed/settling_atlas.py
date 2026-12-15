"""M3D-06. The M3D-05 reference solve at a declared upper step limit."""

import numpy as np
from scipy.special import i0e, i1e

from . import native_atlas as native
from .adapter import require
from .native_run import encode
from .native_summary import FAMILIES
from .readout import continuous_weights
from .transition_atlas import train_targets
from .transition_summary import ARMS, READOUTS, TARGETS


def solve(ref, query, seed, budget, save):
    """Mirror transition_atlas.similarities, varying only the reference budget.

    Start from the seed every time. Continuing from Z alone would restart
    the optimizer's line search. Warmup and query iterations remain separate.
    """
    kernel, cross, direct, scale = native.affinity(ref, query)
    z, bath = native.settle(kernel, dim=16, p=.5, steps=budget, seed=seed, tol=1e-6)
    fixed = native.insert(cross, bath)
    edges = cross.copy()
    for i in range(8):
        state = fixed if i == 0 else native.insert(edges, bath)
        edges += ((state @ z.T) * i1e(edges) / i0e(edges) - 2 * edges / 25) / 8
    q = native.insert(edges, bath)
    motion = np.linalg.norm(edges - cross, axis=1) / np.linalg.norm(cross, axis=1)
    require(bath.monotone_legal and np.isfinite(motion).all() and motion.min() > 0
            and edges.min() > 0, "Bad solve or stationary query")
    diag = dict(scale=scale.tolist(), motion=motion.tolist(), pr=float(bath.pr),
                steps=int(bath.n_accepted_steps), converged=bool(bath.converged),
                stop=bath.stop_reason, gradient=float(bath.final_rel_grad),
                monotone=bool(bath.monotone_legal), capital=list(bath.capital_history))
    if save:
        diag.update(anchors=z.tolist(), queries=q.tolist())
    return dict(atlas=q @ z.T, fixed=fixed @ z.T, direct=direct), diag


def holdout(paths, states, family, budget, reverse=False):
    train = [p for p in paths if p["family"] != family]
    train_ids = [p["id"] for p in train]
    test_ids = [p["id"] for p in paths if p["family"] == family]
    require(test_ids == FAMILIES[family] and set(train_ids).isdisjoint(test_ids),
            "Family overlap or missing test path")
    seed = native.SEED + native.FAMILIES.index(family)
    y = np.concatenate([train_targets(p) for p in train])
    predictions, diagnostics, votes = {}, {}, {}

    def stack(ids, arm):
        x = np.concatenate([states[rid][arm] for rid in ids])
        return x.reshape(-1, 2, x.shape[-1])

    for arm in (reversed(ARMS) if reverse else ARMS):
        ref_arm = "live" if arm in ("clamp", "swap") else arm
        sim, diagnostics[arm] = solve(stack(train_ids, ref_arm), stack(test_ids, arm),
                                      seed, budget, save=ref_arm == "live")
        for name in READOUTS:
            key = f"{arm}/{name}"
            w, beta, capped = continuous_weights(sim[name])
            pred = w @ y
            require(np.isfinite(pred).all(), "Invalid forecast")
            votes[key] = dict(beta=beta.tolist(), capped=capped.tolist())
            if key == "live/atlas":
                weights = w.tolist()
            start = 0
            predictions[key] = {}
            for rid in test_ids:
                end = start + 2 * len(states[rid][arm])
                predictions[key][rid] = pred[start:end].reshape(-1, 2, len(TARGETS)).tolist()
                start = end
            require(start == len(pred), "Incorrect query count")
    for arm in ("clamp", "swap"):
        require(all(diagnostics[arm][k] == diagnostics["live"][k] for k in ("anchors", "scale")),
                "Query intervention changed the reference bath")
    return dict(family=family, seed=seed, train=train_ids, test=test_ids,
                predictions=predictions, diagnostics=diagnostics, votes=votes, weights=weights)


def check_pair(before, after, budget):
    """Same initialization, reference row order, direct controls and capital prefix."""
    require(all(before[k] == after[k] for k in ("seed", "family", "train", "test")),
            "Fold identity changed")
    for arm in ARMS:
        a, b = (fold["diagnostics"][arm] for fold in (before, after))
        require(a["scale"] == b["scale"] and b["steps"] <= budget
                and len(b["capital"]) == b["steps"] + 1 and b["monotone"]
                and b["capital"][:len(a["capital"])] == a["capital"],
                f"Capital prefix mismatch for {arm}")
        require(after["predictions"][arm + "/direct"] == before["predictions"][arm + "/direct"],
                f"Direct estimate drift for {arm}")
        if a["stop"] != "max_steps":
            require(a == b and all(after["predictions"][arm + "/" + name] ==
                                   before["predictions"][arm + "/" + name] for name in READOUTS),
                    f"Stopped trajectory changed for {arm}")


def checkpoint(parent, previous, budget, bundle, reverse=False):
    folds = [holdout(parent["paths"], parent["states"], family, budget, reverse)
             for family in native.FAMILIES]
    if previous is None:
        require(budget == 200 and encode(folds) == encode(parent["folds"]),
                "Failed to reproduce the complete M3D-05 baseline")
    else:
        for before, after in zip(previous["folds"], folds, strict=True):
            check_pair(before, after, budget)
    return dict(budget=budget, pre_run_bundle_sha256=bundle, folds=folds)
