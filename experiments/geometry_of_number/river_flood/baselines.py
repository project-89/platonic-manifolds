"""Non-oscillator baselines and symmetric dev-split hyperparameter selection.

All baselines receive ONLY anonymous `walks` (integer IDs in 0..N-1) and commit
each step's forecast strictly BEFORE observing `walks[:, t + 1]`.
Hyperparameters are tuned exclusively on the disjoint `dev` split.
"""
import numpy as np
from scipy.linalg import expm

from .physics import simulate_living
from .world import N, WARMUP, require


def run_uniform(walks):
    n, T1 = walks.shape
    horizon = T1 - 1
    pred = np.full((n, horizon, N), 1.0 / (N - 1), dtype=np.float64)
    ar = np.arange(n)
    for t in range(horizon):
        pred[ar, t, walks[:, t]] = 0.0
    return pred


def run_ewma_counts(walks, alpha=0.05, smooth=0.25):
    """Cumulative (alpha=0) or exponentially discounted symmetric pairwise counts."""
    n, T1 = walks.shape
    horizon = T1 - 1
    pred = np.zeros((n, horizon, N), dtype=np.float64)
    C = np.zeros((n, N, N), dtype=np.float64)
    ar = np.arange(n)
    decay = 1.0 - float(alpha)
    for t in range(horizon):
        u = walks[:, t]
        v = walks[:, t + 1]
        w = C[ar, u] + float(smooth)
        w[ar, u] = 0.0
        pred[:, t] = w / w.sum(axis=1, keepdims=True)
        C *= decay
        C[ar, u, v] += 1.0
        C[ar, v, u] += 1.0
    return pred


def run_sliding_counts(walks, window=20, smooth=0.25):
    """Sliding-window symmetric pairwise counts over the last `window` transitions."""
    n, T1 = walks.shape
    horizon = T1 - 1
    pred = np.zeros((n, horizon, N), dtype=np.float64)
    C = np.zeros((n, N, N), dtype=np.float64)
    ar = np.arange(n)
    W = int(window)
    for t in range(horizon):
        u = walks[:, t]
        v = walks[:, t + 1]
        w = C[ar, u] + float(smooth)
        w[ar, u] = 0.0
        pred[:, t] = w / w.sum(axis=1, keepdims=True)
        C[ar, u, v] += 1.0
        C[ar, v, u] += 1.0
        if t >= W:
            uo = walks[:, t - W]
            vo = walks[:, t - W + 1]
            C[ar, uo, vo] -= 1.0
            C[ar, vo, uo] -= 1.0
    return pred


def run_diffusion_kernel(walks, alpha=0.05, tau=1.5, smooth=0.25):
    """Transitive multi-hop heat kernel exp(tau * (P_disc - I)) on discounted counts."""
    n, T1 = walks.shape
    horizon = T1 - 1
    pred = np.zeros((n, horizon, N), dtype=np.float64)
    C = np.zeros((n, N, N), dtype=np.float64)
    ar = np.arange(n)
    decay = 1.0 - float(alpha)
    eye = np.eye(N, dtype=np.float64)
    for t in range(horizon):
        u = walks[:, t]
        v = walks[:, t + 1]
        for i in range(n):
            Ci = C[i]
            deg = Ci.sum(axis=1, keepdims=True)
            if deg.sum() < 1e-9:
                w = np.ones(N, dtype=np.float64)
            else:
                Pmat = np.where(deg > 0.0, Ci / np.maximum(deg, 1e-12), 0.0)
                H = expm(float(tau) * (Pmat - eye))
                w = np.maximum(H[u[i]], 0.0) + float(smooth) / N
            w[u[i]] = 0.0
            pred[i, t] = w / w.sum()
        C *= decay
        C[ar, u, v] += 1.0
        C[ar, v, u] += 1.0
    return pred


def run_spectral_counts(walks, alpha_adj=0.0, alpha_post=0.2, beta_gain=2.5):
    """Online 2D normalized-adjacency spectral embedding on counts + EWMA posture."""
    n, T1 = walks.shape
    horizon = T1 - 1
    pred = np.zeros((n, horizon, N), dtype=np.float64)
    A = np.zeros((n, N, N), dtype=np.float64)
    posture = np.zeros(n, dtype=np.float64)
    ar = np.arange(n)
    decay_a = 1.0 - float(alpha_adj)
    for t in range(horizon):
        u = walks[:, t]
        v = walks[:, t + 1]
        cos_u = np.zeros((n, N), dtype=np.float64)
        cos_uv = np.zeros(n, dtype=np.float64)
        for i in range(n):
            Ai = A[i]
            if Ai.sum() < 4.0:
                continue
            deg = Ai.sum(axis=1)
            inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            M = (Ai * inv_sqrt[:, None]) * inv_sqrt[None, :]
            _, evecs = np.linalg.eigh(M)
            emb = evecs[:, -3:-1]
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = np.where(norms > 1e-9, emb / np.maximum(norms, 1e-9), 0.0)
            sim = emb @ emb[u[i]]
            cos_u[i] = sim
            sim_other = (sim.sum() - sim[u[i]]) / (N - 1)
            cos_uv[i] = float(sim[v[i]] - sim_other)
        logits = (float(beta_gain) * posture)[:, None] * cos_u
        logits[ar, u] = -1e9
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p[ar, u] = 0.0
        pred[:, t] = p / p.sum(axis=1, keepdims=True)
        posture = (1.0 - float(alpha_post)) * posture + float(alpha_post) * cos_uv
        if alpha_adj > 0.0:
            A *= decay_a
        A[ar, u, v] += 1.0
        A[ar, v, u] += 1.0
    return pred


def _dev_mean_kl(pred_P, true_P):
    mask = true_P > 0.0
    ratio = np.where(mask, np.clip(true_P, 1e-15, 1.0) / np.clip(pred_P, 1e-15, 1.0), 1.0)
    kl = np.sum(np.where(mask, true_P * np.log(ratio), 0.0), axis=-1)
    return float(kl[:, WARMUP:].mean())


def select_dev_hyperparameters(dev_walks, dev_answers):
    """Symmetric dev-split hyperparameter selection for all baselines & ungated Hebbian controls.
    Locked `live` physics parameters are NEVER tuned here.
    """
    true_P = dev_answers["true_P"]
    selected = {}

    # 1. Cumulative counts: smooth
    best = (np.inf, None)
    for s in (0.1, 0.25, 0.5, 1.0, 2.0):
        val = _dev_mean_kl(run_ewma_counts(dev_walks, alpha=0.0, smooth=s), true_P)
        if val < best[0]:
            best = (val, dict(smooth=s))
    selected["cum_counts"] = dict(params=best[1], dev_kl=best[0])

    # 2. EWMA counts: (alpha, smooth)
    best = (np.inf, None)
    for a in (0.02, 0.04, 0.06, 0.08, 0.12, 0.16):
        for s in (0.15, 0.3, 0.6, 1.0):
            val = _dev_mean_kl(run_ewma_counts(dev_walks, alpha=a, smooth=s), true_P)
            if val < best[0]:
                best = (val, dict(alpha=a, smooth=s))
    selected["ewma_counts"] = dict(params=best[1], dev_kl=best[0])

    # 3. Sliding window counts: (window, smooth)
    best = (np.inf, None)
    for w in (10, 15, 20, 30, 40):
        for s in (0.15, 0.3, 0.6, 1.0):
            val = _dev_mean_kl(run_sliding_counts(dev_walks, window=w, smooth=s), true_P)
            if val < best[0]:
                best = (val, dict(window=w, smooth=s))
    selected["sliding_counts"] = dict(params=best[1], dev_kl=best[0])

    # 4. Diffusion heat kernel: (alpha, tau, smooth)
    best = (np.inf, None)
    for a in (0.02, 0.05, 0.10):
        for tau in (0.8, 1.5, 2.5):
            for s in (0.2, 0.5, 1.0):
                val = _dev_mean_kl(run_diffusion_kernel(dev_walks, alpha=a, tau=tau, smooth=s), true_P)
                if val < best[0]:
                    best = (val, dict(alpha=a, tau=tau, smooth=s))
    selected["diffusion_kernel"] = dict(params=best[1], dev_kl=best[0])

    # 5. Online Spectral embedding + EWMA posture: (alpha_adj, alpha_post, beta_gain)
    best = (np.inf, None)
    for aa in (0.0, 0.02, 0.05):
        for ap in (0.15, 0.25):
            for bg in (2.0, 3.0, 4.0):
                val = _dev_mean_kl(run_spectral_counts(dev_walks, alpha_adj=aa, alpha_post=ap, beta_gain=bg), true_P)
                if val < best[0]:
                    best = (val, dict(alpha_adj=aa, alpha_post=ap, beta_gain=bg))
    selected["spectral_counts"] = dict(params=best[1], dev_kl=best[0])

    # 6. Matched ungated CLR control: constant drive c_const (exact same RK4, mobility, maintenance; substeps=12)
    best = (np.inf, None)
    for cc in (0.5, 0.75, 1.0):
        out = simulate_living(dev_walks, mode="ungated_clr", ungated_drive=cc, substeps=12)
        val = _dev_mean_kl(out["pred"], true_P)
        if val < best[0]:
            best = (val, dict(ungated_drive=cc))
    selected["ungated_clr"] = dict(params=best[1], dev_kl=best[0])

    # 7. Ungated Hebbian control: delta_H (symmetric tuning on dev at substeps=12)
    best = (np.inf, None)
    for dh in (0.4, 0.8, 1.2):
        out = simulate_living(dev_walks, mode="hebbian", hebbian_delta=dh, substeps=12)
        val = _dev_mean_kl(out["pred"], true_P)
        if val < best[0]:
            best = (val, dict(hebbian_delta=dh))
    selected["hebbian"] = dict(params=best[1], dev_kl=best[0])

    # 8. Forgetting EWMA-Hebbian control: (alpha_H, delta_H) at substeps=12
    best = (np.inf, None)
    for ah in (0.02, 0.05, 0.10):
        for dh in (0.6, 1.0):
            out = simulate_living(dev_walks, mode="ewma_hebbian", ewma_hebbian_alpha=ah, ewma_hebbian_delta=dh, substeps=12)
            val = _dev_mean_kl(out["pred"], true_P)
            if val < best[0]:
                best = (val, dict(ewma_hebbian_alpha=ah, ewma_hebbian_delta=dh))
    selected["ewma_hebbian"] = dict(params=best[1], dev_kl=best[0])

    require(all(np.isfinite(v["dev_kl"]) for v in selected.values()), "Nonfinite dev score")
    return selected
