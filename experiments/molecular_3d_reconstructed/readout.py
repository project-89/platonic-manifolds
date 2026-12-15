"""M3D-04. Deterministic continuous and ten-neighbor votes on sealed similarities."""

import numpy as np

from .adapter import require
from .native_summary import IMAGES, METHODS

LIVE = "live/atlas"
BETA_MAX = 2. ** 30
EFFECTIVE = 10


def concentration(weights):
    return 1 / np.square(weights).sum(axis=1)


def hard_weights(s):
    """Original tie-aware rule, retained to check the mask and concentration."""
    delta = s - np.partition(s, -10, axis=1)[:, -10, None]
    above = delta > 1e-12
    tied = np.abs(delta) <= 1e-12
    share = (10 - above.sum(axis=1)) / tied.sum(axis=1)
    return (above + tied * share[:, None]) / 10


def continuous_weights(s):
    """One independent inverse temperature per query, chosen without labels."""
    require(s.ndim == 2 and s.shape[1] > EFFECTIVE and np.isfinite(s).all(),
            "Invalid similarity matrix")
    relative = s - s.max(axis=1, keepdims=True)

    def normalize(beta):
        w = np.exp(relative * beta[:, None])
        return w / w.sum(axis=1, keepdims=True)

    lo = np.zeros(len(s))
    hi = np.ones(len(s))
    for _ in range(30):
        expand = concentration(normalize(hi)) > EFFECTIVE
        if not np.any(expand):
            break
        hi[expand] *= 2.
    capped = concentration(normalize(hi)) > EFFECTIVE
    require(np.all(hi[capped] == BETA_MAX), "Incomplete bracket")
    for _ in range(60):
        mid = (lo + hi) / 2
        move = concentration(normalize(mid)) > EFFECTIVE
        lo = np.where(move, mid, lo)
        hi = np.where(move, hi, mid)
    w = normalize(hi)
    require(np.all(np.abs(w.sum(1) - 1) < 1e-12) and np.all(w >= 0)
            and np.all(capped | (np.abs(concentration(w) - EFFECTIVE) < 1e-8)),
            "Readout failed normalization or concentration")
    return w, hi, capped


def predict(fold, matrices, y_train):
    require(set(matrices) == set(METHODS), "Changed comparison arms")
    n_test = 2 * sum(IMAGES[r] - 2 for r in fold["test"])
    predictions, diagnostics, weights = {}, {}, {}
    for key, sim in matrices.items():
        require(sim.shape == (n_test, len(y_train)), "Inconsistent similarity rows")
        hard = hard_weights(sim)
        soft, beta, cap = continuous_weights(sim)
        p = soft @ y_train
        require(np.all(p >= y_train.min() - 1e-12) and np.all(p <= y_train.max() + 1e-12),
                "Prediction outside training range")
        cell = {}
        start = 0
        for rid in fold["test"]:
            stop = start + 2 * (IMAGES[rid] - 2)
            cell[rid] = p[start:stop].reshape(-1, 2).tolist()
            start = stop
        predictions[key] = cell
        diagnostics[key] = dict(beta=beta.tolist(), capped=cap.tolist(),
                                soft_eff=concentration(soft).tolist(),
                                hard_eff=concentration(hard).tolist())
        if key == LIVE:
            weights = dict(hard=hard.tolist(), soft=soft.tolist())
    return dict(family=fold["family"], seed=fold["seed"], train=fold["train"], test=fold["test"],
                predictions=predictions, diagnostics=diagnostics, weights=weights)
