"""DEV-ONLY (101..160) test of our zero-clamp living CliffordCLR wave bridge (dK/dt != 0)
coupled directly to REAL frozen LLM hidden states (Qwen2.5-7B & OLMo-2-7B):
  Test A (Cross-Model Living Wave Transport, ZERO supervision):
    Place 1 = Qwen2.5-7B L4 unsupervised 1D magnitude coordinate x_llm (scaled by local step)
    Place 2 = OLMo-2-7B L16 unsupervised top-D PCA (both raw AND dec-orth periodic modes)
    Compare living zero-clamp CliffordCLR (dK/dt != 0) vs frozen K (dK/dt = 0) vs shuffled sham!
  Test B (Living-Lattice Analytical Straightening / Repair of Frozen LLM Number Geometry):
    Start an open 1D line x(0) = x_llm (the frozen LLM's noisy, distorted unsupervised PC1 on 101..160,
    where Spearman < 1 and spacing is warped!) coupled via our living zero-clamp CliffordCLR wave
    to the frozen LLM's own modular-clock subspace (or a companion model's clock subspace) on training
    sites ONLY (20% held out), with ZERO LLM weight updates. Does living co-evolution (dK/dt != 0)
    both amplify true K_wave / starve shuffled K_wave AND straighten x(T) vs the static frozen x_llm?
"""
import math
import os
import sys
import numpy as np
from scipy.stats import spearmanr, kendalltau

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from experiments.geometry_of_number.llm_prime_microscope_dev.analyze_dev_1_200 import (
    build_decimal_basis,
    residualize,
    top_k_pca_gram,
)
from experiments.geometry_of_number.blind_wave_demix.physics import (
    bessel_r0,
    demodulate_and_grad,
    skew_eigh_batch,
)

CACHE_DIR = os.environ.get("RJ2_DEV_CACHE", os.path.join(os.path.dirname(__file__), "dev_cache"))


def run_living_wave_bridge(x_init: np.ndarray, Q_target: np.ndarray, tr_idx: np.ndarray, held_idx: np.ndarray,
                           co_evolve_x: bool = False, living_K: bool = True, shuffle_tr: bool = False,
                           seed: int = 0, T_end: float = 40.0, dt: float = 0.02,
                           eta_om: float = 2.0, eta_x: float = 0.25, eta_k: float = 0.45,
                           r_wave: float = 5.0, n_restarts: int = 4) -> dict:
    """Zero-clamp living CliffordCLR SO(D) gauge-wave bridge with multi-start label-free F_w selection."""
    N, D = Q_target.shape
    rng = np.random.default_rng(seed)
    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[tr_idx] = True
    tr_pair = (tr_mask[:, None] & tr_mask[None, :]) & (~np.eye(N, dtype=bool))

    Q_use = Q_target.copy()
    if shuffle_tr:
        Q_use[tr_idx] = Q_target[rng.permutation(tr_idx)]

    # Normalize x_init strictly from training sites so 1 step ~ 1/10 unit (like R-J1's a_local!)
    x0 = x_init.copy()
    x0 = x0 - x0[tr_idx].mean()
    # Scale by training std (so x spans ~[-1.7, +1.7], step ~ 0.06; scale to unit-integer step a_step = 1.0!)
    # Local neighbor spacing on sorted training x
    diffs = np.diff(np.sort(x0[tr_idx]))
    pos_diffs = diffs[diffs > 1e-8]
    a_med = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else float(np.std(x0[tr_idx])) / max(len(tr_idx), 1)
    # Use dimensionless x_scaled where typical adjacent step is 0.20 (so mod-4/5/10 waves have ||Om|| ~ 3..8, well inside RK2!)
    scale = 0.20 / max(a_med, 1e-6)
    x_s0 = x0 * scale
    sx_tr0 = float(np.std(x_s0[tr_idx]))

    # Multi-start over random initial skew-symmetric Omega_0 (label-free F_w selection)
    Om_b = np.zeros((n_restarts, D, D), dtype=np.float64)
    for b in range(1, n_restarts):
        A = rng.normal(0.0, 0.4, size=(D, D))
        Om_b[b] = 0.5 * (A - A.T)
    x_b = np.repeat(x_s0[None, :], n_restarts, axis=0)
    Q_b = np.repeat(Q_use[None, :, :], n_restarts, axis=0)
    K_b = np.full(n_restarts, 0.45, dtype=np.float64)

    n_steps = int(round(T_end / dt))
    # Spring anchor to frozen x_s0 when co-evolving x (keeps gauge/scale anchored to static LLM while letting wave smooth local warps!)
    k_anchor = 0.08

    def step_rhs(x_in, Om_in, K_in, m_rg, env_val):
        dx = x_in[:, :, None] - x_in[:, None, :]
        sig = m_rg * sx_tr0
        W_base = np.exp(-0.5 * (dx / sig) ** 2) * tr_pair[None, :, :]
        W_sum = np.maximum(np.sum(W_base, axis=(1, 2), keepdims=True), 1e-12)
        W_norm = W_base / W_sum
        W_eff = K_in[:, None, None] * W_norm
        _, c_mat, _, gx, gOm = demodulate_and_grad(x_in, Q_b, Om_in, W_eff)
        c_avg = np.sum(W_norm * c_mat, axis=(1, 2))
        if living_K:
            r0 = bessel_r0(K_in)
            dK = env_val * eta_k * (c_avg * r0 - 2.0 * K_in / r_wave)
        else:
            dK = np.zeros_like(K_in)
        if co_evolve_x:
            # Update training x via wave force + gentle anchor to static LLM x_s0;
            # Held sites have ZERO wave force (strictly untouched during training!)
            gx_tot = gx * tr_mask[None, :] - k_anchor * (x_in - x_s0[None, :]) * tr_mask[None, :]
        else:
            gx_tot = np.zeros_like(x_in)
        return gx_tot, gOm, dK, c_avg

    c_avg = np.zeros(n_restarts)
    for step in range(n_steps):
        t = step * dt
        s_rg = min(1.0, t / 20.0)
        s_smooth = 0.5 * (1.0 - math.cos(math.pi * s_rg))
        m_rg = 0.15 + (1.20 - 0.15) * s_smooth
        env = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t - 16.0) / 8.0))))

        gx1, gOm1, dK1, c_avg = step_rhs(x_b, Om_b, K_b, m_rg, env)
        x_m = x_b + 0.5 * dt * eta_x * gx1
        Om_m = Om_b + 0.5 * dt * eta_om * gOm1
        Om_m = 0.5 * (Om_m - np.swapaxes(Om_m, -1, -2))
        K_m = np.maximum(K_b + 0.5 * dt * dK1, 1e-12)

        gx2, gOm2, dK2, c_avg = step_rhs(x_m, Om_m, K_m, m_rg, env)
        x_b = x_b + dt * eta_x * gx2
        Om_b = Om_b + dt * eta_om * gOm2
        Om_b = 0.5 * (Om_b - np.swapaxes(Om_b, -1, -2))
        K_b = np.maximum(K_b + dt * dK2, 1e-12)

    # Label-free selection by highest training wave coherence c_avg (or K*c)
    best = int(np.argmax(c_avg))
    Om_best = Om_b[best : best + 1]
    x_best = x_b[best]
    K_best = float(K_b[best])
    c_best = float(c_avg[best])

    # Out-of-sample held-site translation (both x -> Q and Q -> x!)
    evals, V = skew_eigh_batch(Om_best)
    lam = evals[0]
    V0 = V[0]
    Vh0 = V0.conj().T

    x2q_ok = 0
    x2q_cos = []
    q2x_ok = 0
    # Predict Q_hat(x_held) from training sites ONLY
    for hi in held_idx:
        dx_hi = x_best[hi] - x_best[tr_idx]
        w_hi = np.exp(-0.5 * (dx_hi / (1.20 * sx_tr0)) ** 2)
        w_hi /= max(float(np.sum(w_hi)), 1e-12)
        q_pred = np.zeros(D, dtype=np.float64)
        for wi, tj in zip(w_hi, tr_idx):
            dt_ij = x_best[hi] - x_best[tj]
            q_pred += wi * (V0 @ (np.exp(1j * dt_ij * lam) * (Vh0 @ Q_use[tj]))).real
        q_pred /= max(np.linalg.norm(q_pred), 1e-12)
        x2q_cos.append(float(q_pred @ Q_target[hi]))
        sims = Q_target[held_idx] @ q_pred
        if held_idx[int(np.argmax(sims))] == hi:
            x2q_ok += 1

    # Reverse direction: given Q_target[hi], find which held x_best[hj] aligns best via wave transport!
    for hi in held_idx:
        scores_h = []
        for hj in held_idx:
            dx_hj = x_best[hj] - x_best[tr_idx]
            w_hj = np.exp(-0.5 * (dx_hj / (1.20 * sx_tr0)) ** 2)
            w_hj /= max(float(np.sum(w_hj)), 1e-12)
            # Transport Q_target[hi] back to training sites using candidate x_best[hj]
            sc = 0.0
            for wi, tj in zip(w_hj, tr_idx):
                dt_ij = x_best[tj] - x_best[hj]
                q_t = (V0 @ (np.exp(1j * dt_ij * lam) * (Vh0 @ Q_target[hi]))).real
                sc += wi * float(q_t @ Q_use[tj])
            scores_h.append(sc)
        if held_idx[int(np.argmax(scores_h))] == hi:
            q2x_ok += 1

    return {
        "c_wave": c_best,
        "K_wave": K_best,
        "x2q_top1": x2q_ok / len(held_idx),
        "q2x_top1": q2x_ok / len(held_idx),
        "held_trans": 0.5 * (x2q_ok + q2x_ok) / len(held_idx),
        "held_cos": float(np.mean(x2q_cos)),
        "om_norm": float(np.linalg.norm(Om_best[0])),
        "x_tr_tau": float(kendalltau(x_best[tr_idx], tr_idx).statistic),
    }


def main():
    olmo = np.load(os.path.join(CACHE_DIR, "olmo2_7b_base_dev_1_200.npz"))
    qwen = np.load(os.path.join(CACHE_DIR, "qwen25_7b_base_dev_1_200.npz"))
    ns = olmo["integers"]
    sl = slice(100, 160)  # 101..160 (60 uniform 3-digit DEV integers)
    ns_w = ns[sl]
    N = len(ns_w)
    rng = np.random.default_rng(77)
    perm = rng.permutation(N)
    held_idx = np.sort(perm[:12])
    tr_idx = np.sort(perm[12:])

    # Unsupervised Qwen L4 PC1 (strictly fitted on training sites only!)
    Xq = qwen["H_p_integer"][4, sl, :].astype(np.float64)
    mu_q = Xq[tr_idx].mean(0, keepdims=True)
    _, Zq = top_k_pca_gram(Xq[tr_idx] - mu_q, Xq - mu_q, 1)
    x_qwen = Zq[:, 0].copy()
    if spearmanr(x_qwen[tr_idx], tr_idx).statistic < 0:
        x_qwen = -x_qwen

    # Unsupervised OLMo L4 PC1
    Xo4 = olmo["H_p_integer"][4, sl, :].astype(np.float64)
    mu_o4 = Xo4[tr_idx].mean(0, keepdims=True)
    _, Zo4 = top_k_pca_gram(Xo4[tr_idx] - mu_o4, Xo4 - mu_o4, 1)
    x_olmo = Zo4[:, 0].copy()
    if spearmanr(x_olmo[tr_idx], tr_idx).statistic < 0:
        x_olmo = -x_olmo

    print(f"Static LLM unsupervised PC1 on 101..160: Qwen tau={kendalltau(x_qwen, ns_w).statistic:+.4f}, OLMo tau={kendalltau(x_olmo, ns_w).statistic:+.4f}")

    # Target Place 2A: OLMo-2 L16 top-8 unsupervised PCA on S^7 (raw & dec-orth)
    Xo = olmo["H_p_integer"][16, sl, :].astype(np.float64)
    mu_o = Xo[tr_idx].mean(0, keepdims=True)
    _, Zo = top_k_pca_gram(Xo[tr_idx] - mu_o, Xo - mu_o, 8)
    Q_olmo_raw = Zo / np.maximum(np.linalg.norm(Zo, axis=1, keepdims=True), 1e-12)

    # Target Place 2B: Exact analytic Z_30 SO(8) prime-tower clock (mod 2, 3, 5 = R-J1's clock!)
    # Testing: Can a SINGLE living wave translate between a REAL FROZEN LLM's unsupervised number line
    # AND the exact algebraic Z_30 clock (or a second frozen LLM's hidden sphere)?!
    Q_z30 = np.zeros((N, 8), dtype=np.float64)
    for i, n in enumerate(ns_w):
        th2 = np.pi * (int(n) % 2)
        th3 = 2 * np.pi * (int(n) % 3) / 3.0
        th5 = 2 * np.pi * (int(n) % 5) / 5.0
        th5b = 4 * np.pi * (int(n) % 5) / 5.0
        Q_z30[i] = [math.cos(th2), math.sin(th2), math.cos(th3), math.sin(th3),
                    math.cos(th5), math.sin(th5), math.cos(th5b), math.sin(th5b)]
    Q_z30 /= np.linalg.norm(Q_z30, axis=1, keepdims=True)

    # Target Place 2C: Qwen2.5 L16 top-8 unsupervised PCA on S^7 (within-model magnitude -> deep sphere!)
    Xq16 = qwen["H_p_integer"][16, sl, :].astype(np.float64)
    mu_q16 = Xq16[tr_idx].mean(0, keepdims=True)
    _, Zq16 = top_k_pca_gram(Xq16[tr_idx] - mu_q16, Xq16 - mu_q16, 8)
    Q_qwen_raw = Zq16 / np.maximum(np.linalg.norm(Zq16, axis=1, keepdims=True), 1e-12)

    for label, x_src, Q_tgt in [
        ("Qwen L4 PC1 <-> OLMo L16 S^7 (CROSS-MODEL, ZERO LABELS!)", x_qwen, Q_olmo_raw),
        ("OLMo L4 PC1 <-> Qwen L16 S^7 (CROSS-MODEL, ZERO LABELS!)", x_olmo, Q_qwen_raw),
        ("Qwen L4 PC1 <-> Exact Z_30 Clock (LLM <-> ARITHMETIC!)", x_qwen, Q_z30),
        ("OLMo L4 PC1 <-> Exact Z_30 Clock (LLM <-> ARITHMETIC!)", x_olmo, Q_z30),
    ]:
        print(f"\n=== {label} ===")
        r_live = run_living_wave_bridge(x_src, Q_tgt, tr_idx, held_idx, co_evolve_x=False, living_K=True, shuffle_tr=False, seed=42)
        r_coev = run_living_wave_bridge(x_src, Q_tgt, tr_idx, held_idx, co_evolve_x=True, living_K=True, shuffle_tr=False, seed=42)
        r_shuf = run_living_wave_bridge(x_src, Q_tgt, tr_idx, held_idx, co_evolve_x=False, living_K=True, shuffle_tr=True, seed=42)
        for tag, r in [("live_wave  ", r_live), ("live_coevol", r_coev), ("shuffled   ", r_shuf)]:
            print(
                f"  {tag}: c_wave={r['c_wave']:+.4f}, K_wave={r['K_wave']:.4f}, "
                f"held_trans={r['held_trans']:.2%} (x2q={r['x2q_top1']:.2%}, q2x={r['q2x_top1']:.2%}), "
                f"held_cos={r['held_cos']:+.4f}, ||Om||={r['om_norm']:.2f}, x_tr_tau={r['x_tr_tau']:+.4f}"
            )


if __name__ == "__main__":
    main()
