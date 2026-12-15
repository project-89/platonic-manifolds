"""M3D-05. Fit a reference bath per arm, then forecast both outcomes with one vote."""

import numpy as np
from scipy.special import i0e, i1e

from . import native_atlas as native
from .adapter import require
from .native_summary import FAMILIES
from .readout import continuous_weights
from .transition_summary import ARMS, READOUTS, TARGETS


def train_targets(path):
    slopes = np.diff(np.column_stack([path[key] for key in TARGETS]), axis=0)
    slopes /= np.diff(path["s"])[:, None]
    return np.stack((slopes[1:], -slopes[:-1]), axis=1).reshape(-1, len(TARGETS))


def similarities(ref, query, seed, save=False):
    """Use exactly the M3D-03 settling and insertion, stopping before voting."""
    kernel, cross, direct, scale = native.affinity(ref, query)
    z, bath = native.settle(kernel, dim=16, p=.5, steps=200, seed=seed, tol=1e-6)
    fixed = native.insert(cross, bath)
    edges = cross.copy()
    for i in range(8):
        q = fixed if i == 0 else native.insert(edges, bath)
        edges += ((q @ z.T) * i1e(edges) / i0e(edges) - 2 * edges / 25) / 8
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


def holdout(paths, features, family, reverse=False):
    train = [p for p in paths if p["family"] != family]
    test = [p for p in paths if p["family"] == family]
    train_ids, test_ids = ([p["id"] for p in rows] for rows in (train, test))
    require(test_ids == FAMILIES[family] and set(train_ids).isdisjoint(test_ids),
            "Invalid holdout")
    seed = native.SEED + native.FAMILIES.index(family)
    y = np.concatenate([train_targets(p) for p in train])
    predictions, diagnostics, votes, weights = {}, {}, {}, {}

    def stack(ids, arm):
        return np.concatenate([features[rid][arm] for rid in ids]).reshape(
            -1, 2, features[ids[0]][arm].shape[-1])

    for arm in (reversed(ARMS) if reverse else ARMS):
        ref_arm = "live" if arm in ("clamp", "swap") else arm
        matrices, diagnostics[arm] = similarities(stack(train_ids, ref_arm), stack(test_ids, arm),
                                                   seed, save=ref_arm == "live")
        for name in READOUTS:
            key = f"{arm}/{name}"
            w, beta, capped = continuous_weights(matrices[name])
            pred = w @ y
            require(np.isfinite(pred).all(), "Nonfinite prediction")
            votes[key] = dict(beta=beta.tolist(), capped=capped.tolist())
            if key == "live/atlas":
                weights = w.tolist()
            offset = 0
            predictions[key] = {}
            for rid in test_ids:
                stop = offset + 2 * len(features[rid][arm])
                predictions[key][rid] = pred[offset:stop].reshape(-1, 2, len(TARGETS)).tolist()
                offset = stop
            require(offset == len(pred), "Missing held-out rows")

    for arm in ("clamp", "swap"):
        require(all(diagnostics[arm][field] == diagnostics["live"][field]
                    for field in ("anchors", "scale")), "Query intervention moved the bath")
    for name in READOUTS:
        require(predictions[f"uniform/{name}"] == predictions[f"last/{name}"],
                "Constant coordinate changed a vote")
    return dict(family=family, seed=seed, train=train_ids, test=test_ids,
                predictions=predictions, diagnostics=diagnostics, votes=votes, weights=weights)
