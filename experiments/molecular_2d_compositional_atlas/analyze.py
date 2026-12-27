"""M2D-L20 deterministic offline analyzer:
  - CPU Living Multi-Channel CliffordCLR Gate (G_CLR: discovery + environmental switching, certified 256 vs 512 midpoint)
  - Block A: Subspace principal angles & 7B -> 13B/14B scaling audit
  - Block B: Zero-shot 8-way compositional forced-choice Two-Tier gates (C1..C4), 2x2 norm-matched stacking factorial
    (M1..M4), 3x3 surgical single-dial causal independence, unified vs modular, live vs static_e2e, & 7B->13B/14B scaling
  - Block C: Locked negation-safe, conflict-rejecting 3-axis compositional free-generation parser & Two-Tier gates
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.special import iv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_free_gen.analyze import extract_first_sentence

SEED_BOOT = 20261225
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
AXES = ("chem", "pol", "layout")


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Block 0: Scale-Invariant Conserved-Budget Living Multi-Channel CliffordCLR (dK/dt != 0)
# =============================================================================

def _bessel_r0(u: np.ndarray) -> np.ndarray:
    """Modified Bessel ratio R_0(u) = I_1(u) / I_0(u) stably evaluated for u > 0."""
    u64 = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u64)
    small = u64 < 50.0
    if np.any(small):
        us = u64[small]
        out[small] = iv(1, us) / np.maximum(iv(0, us), 1e-300)
    if np.any(~small):
        ul = u64[~small]
        # Asymptotic expansion I_1(u)/I_0(u) = 1 - 1/(2u) - 1/(8u^2) - 1/(8u^3)
        out[~small] = 1.0 - 0.5 / ul - 0.125 / (ul * ul) - 0.125 / (ul ** 3)
    return out


def _pair_deleted_press_and_grad(
    x: np.ndarray,
    a_w: np.ndarray,
    kernels_aa: list[np.ndarray],
    Y: np.ndarray,
    eps_rel: float,
    l_ref: float,
    eta_rich: float,
) -> tuple[float, float, np.ndarray, float]:
    """Exact scaffold-pair-deleted refitted-intercept multi-output PRESS L(x), capital F(x), and exact drives c(x)."""
    n = Y.shape[0]
    G = n // 2  # Exact scaffold pairs (2*g, 2*g+1)
    M = x[0] * np.eye(n, dtype=np.float64)
    for k_i, K in enumerate(kernels_aa):
        M = M + (a_w[k_i + 1] * x[k_i + 1]) * K
    Q = np.linalg.inv(M)
    q1 = Q.sum(axis=1)
    s1 = float(q1.sum())
    P = Q - np.outer(q1, q1) / s1  # Exact intercept-eliminating precision matrix (P 1 = 0)
    PY = P @ Y                     # (n, D)

    # Exact per-component (2x2 block) deleted residual E_g = P_{gg}^{-1} (PY)_g
    D = Y.shape[1]
    E = np.zeros_like(Y)
    V_mat = np.zeros_like(Y)  # P_{gg}^{-1} E_g for exact adjoint gradient!
    for g in range(G):
        i0, i1 = 2 * g, 2 * g + 1
        p00, p01, p11 = P[i0, i0], P[i0, i1], P[i1, i1]
        det = p00 * p11 - p01 * p01
        if det <= 1e-18:
            raise np.linalg.LinAlgError(f"Singular 2x2 P_gg block at pair {g}: det={det}")
        inv00, inv01, inv11 = p11 / det, -p01 / det, p00 / det
        b0, b1 = PY[i0], PY[i1]
        e0 = inv00 * b0 + inv01 * b1
        e1 = inv01 * b0 + inv11 * b1
        E[i0], E[i1] = e0, e1
        V_mat[i0] = inv00 * e0 + inv01 * e1
        V_mat[i1] = inv01 * e0 + inv11 * e1

    # Equal-component calibration variances v_k
    var_k = np.maximum(np.var(Y, axis=0), 1e-12)
    L_k = np.sum(E * E, axis=0) / (float(n) * var_k)
    L_val = float(np.mean(L_k))

    # Exact derivative dL/dM_ij via dP = -P dM P:
    # d/dM (||E_g||^2) = 2 * <E_g, P_{gg}^{-1} (dP Y - dP_{gg} E_g)>
    # Let Z_adj = V_mat / (n * D * var_k), then dL/dM = -2 * sym(P Z_adj (P Y)^T - ...)
    # Clean exact block formula: dE_g = P_{gg}^{-1} (dP (Y - E_g_padded)) where E_g_padded has E_g at rows {2g,2g+1}!
    # Wait: (dP Y)_g - dP_{gg} E_g = [dP (Y - E_g_pad)]_g -> so
    # dL = (2 / (n*D)) sum_k (1/var_k) sum_g <V_g,k, [dP (Y_k - E_{g,k}_pad)]_g>
    # Since dP = -P dM P, trace identity yields exact gradient:
    # dL/dx_l = -(2 a_l / (n*D)) * sum_k (1/var_k) * [ (P V_k)^T B_l (P Y_k) - sum_g (P_{:,g} V_{g,k})^T B_l (P_{:,g} E_{g,k}) ]
    scale_k = 1.0 / (float(n * D) * var_k)  # (D,)
    PV = P @ V_mat                          # (n, D)

    # Precompute pair-local terms P_{:,g} V_g and P_{:,g} E_g efficiently!
    # Notice sum_g (P_{:,g} V_{g,k}) (P_{:,g} E_{g,k})^T = P diag_2x2(V_g E_g^T) P -> exact O(n^2) matrix!
    W_diag_2x2 = np.zeros((n, n), dtype=np.float64)
    for g in range(G):
        i0, i1 = 2 * g, 2 * g + 1
        blk = (V_mat[i0 : i1 + 1] * scale_k[None, :]) @ E[i0 : i1 + 1].T  # (2, 2)
        W_diag_2x2[i0 : i1 + 1, i0 : i1 + 1] = blk
    # Full symmetric sensitivity matrix S_M = (PV * scale_k) @ PY^T - P @ W_diag_2x2 @ P
    S_M = (PV * scale_k[None, :]) @ PY.T - P @ W_diag_2x2 @ P
    S_M = -(S_M + S_M.T)  # factor of 2 from symmetrizing (and minus from dP = -P dM P)

    dL_dx = np.empty(len(x), dtype=np.float64)
    dL_dx[0] = a_w[0] * float(np.trace(S_M))
    for k_i, K in enumerate(kernels_aa):
        dL_dx[k_i + 1] = a_w[k_i + 1] * float(np.sum(S_M * K))

    # Scale-invariant relative-floor log-mean-PRESS capital F(x)
    denom = L_val + eps_rel * l_ref
    F_val = -0.5 * float(np.log(denom / l_ref)) + eta_rich * float(np.sum(a_w * np.log(x)))
    c_drives = -dL_dx / (2.0 * a_w * denom) + eta_rich / x
    cond_m = float(np.linalg.cond(M))
    return L_val, F_val, c_drives, cond_m


def integrate_living_clr_ode(
    x0: np.ndarray,
    a_w: np.ndarray,
    kernels_aa: list[np.ndarray],
    Y: np.ndarray,
    *,
    T_end: float = 64.0,
    n_steps: int = 256,
    eps_rel: float = 1e-4,
    eta_rich: float | None = None,
    shadow_frozen_grad: bool = False,
) -> dict:
    """Conserved-budget Bessel-mobility CliffordCLR explicit midpoint integrator (zero clipping / zero renormalization)."""
    G = Y.shape[0] // 2
    if eta_rich is None:
        eta_rich = 1.0 / float(G)
    x_one = np.ones_like(x0, dtype=np.float64)
    l_ref, _, _, _ = _pair_deleted_press_and_grad(x_one, a_w, kernels_aa, Y, eps_rel, 1.0, eta_rich)

    x = np.asarray(x0, dtype=np.float64).copy()
    dt_base = T_end / float(n_steps)
    budget0 = float(np.sum(a_w * x))

    L0, F0, c0, cond0 = _pair_deleted_press_and_grad(x, a_w, kernels_aa, Y, eps_rel, l_ref, eta_rich)
    c_frozen_pred = c0 - eta_rich / x  # Initial predictive drive for shadow control

    def _rhs(xv: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        Lv, Fv, cv, condv = _pair_deleted_press_and_grad(xv, a_w, kernels_aa, Y, eps_rel, l_ref, eta_rich)
        if shadow_frozen_grad:
            cv = c_frozen_pred + eta_rich / xv
        mob = _bessel_r0(xv)
        mu = float(np.sum(a_w * mob * cv) / np.sum(a_w * mob))
        dx = mob * (cv - mu)
        return dx, Lv, Fv, condv

    F_prev = F0
    max_budget_err = 0.0
    max_cond = cond0
    min_x = float(np.min(x))
    n_bisects = 0

    for _ in range(n_steps):
        t_rem = dt_base
        while t_rem > 1e-14:
            h = t_rem
            accepted = False
            for _b in range(16):
                dx1, _, F1, cond1 = _rhs(x)
                x_mid = x + 0.5 * h * dx1
                if np.any(x_mid <= 1e-10):
                    h *= 0.5
                    n_bisects += 1
                    continue
                dx2, _, _, cond2 = _rhs(x_mid)
                x_new = x + h * dx2
                if np.any(x_new <= 1e-10):
                    h *= 0.5
                    n_bisects += 1
                    continue
                b_err = abs(float(np.sum(a_w * x_new)) - budget0)
                _, F_new, _, cond_new = _pair_deleted_press_and_grad(x_new, a_w, kernels_aa, Y, eps_rel, l_ref, eta_rich)
                if b_err > 1e-10 or max(cond1, cond2, cond_new) >= 1e12 or (not shadow_frozen_grad and F_new < F_prev - 1e-10):
                    h *= 0.5
                    n_bisects += 1
                    continue
                x = x_new
                F_prev = F_new
                max_budget_err = max(max_budget_err, b_err)
                max_cond = max(max_cond, cond1, cond2, cond_new)
                min_x = min(min_x, float(np.min(x)))
                t_rem -= h
                accepted = True
                break
            if not accepted:
                raise RuntimeError("CLR midpoint integrator failed step bisection tolerance")

    Lf, Ff, _, condf = _pair_deleted_press_and_grad(x, a_w, kernels_aa, Y, eps_rel, l_ref, eta_rich)
    return {
        "x_final": x,
        "L_init": float(L0),
        "L_final": float(Lf),
        "F_init": float(F0),
        "F_final": float(Ff),
        "max_budget_err": float(max_budget_err),
        "max_cond": float(max_cond),
        "min_x": float(min_x),
        "n_bisects": int(n_bisects),
    }


def _eval_krr_on_test(
    x: np.ndarray,
    a_w: np.ndarray,
    kernels_aa: list[np.ndarray],
    kernels_qa: list[np.ndarray],
    Y_cal: np.ndarray,
    Y_test: np.ndarray,
    test_groups: np.ndarray | None = None,
) -> dict:
    """Exact intercept-centered Kernel Ridge Prediction using combined kernel M(x) on held-out L20_TEST."""
    n_c = Y_cal.shape[0]
    n_q = Y_test.shape[0]
    M = x[0] * np.eye(n_c, dtype=np.float64)
    K_qa = np.zeros((n_q, n_c), dtype=np.float64)
    for k_i, (Kaa, Kqa) in enumerate(zip(kernels_aa, kernels_qa)):
        w_k = a_w[k_i + 1] * x[k_i + 1]
        M = M + w_k * Kaa
        K_qa = K_qa + w_k * Kqa
    Q = np.linalg.inv(M)
    q1 = Q.sum(axis=1)
    s1 = float(q1.sum())
    b0 = (q1 @ Y_cal) / s1
    alpha = Q @ (Y_cal - b0[None, :])
    Y_hat = b0[None, :] + K_qa @ alpha
    mse = float(np.mean((Y_hat - Y_test) ** 2))
    if Y_test.shape[1] == 1:
        acc = float(np.mean((Y_hat[:, 0] * Y_test[:, 0]) > 0))
        return {"mse": mse, "acc": acc}
    # 2D ring layout: pair-wise discrimination on test_groups
    assert test_groups is not None
    angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    y3 = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    yp = Y_hat.reshape(len(test_groups), 2, 2)
    ind_hits = []
    pair_hits = []
    for i, g in enumerate(test_groups):
        sa, sb = SITES[g]
        da = float(yp[i, 0] @ (y3[sa] - y3[sb]))
        db = float(yp[i, 1] @ (y3[sb] - y3[sa]))
        ind_hits.append(0.5 * ((1.0 if da > 0 else 0.0) + (1.0 if db > 0 else 0.0)))
        pair_hits.append(1.0 if (da + db) > 0 else 0.0)
    return {"mse": mse, "ind_acc": float(np.mean(ind_hits)), "pair_acc": float(np.mean(pair_hits))}


def run_cpu_living_clr_gate(mol: dict[str, np.ndarray]) -> dict:
    """Gate G_CLR: Scale-invariant living CliffordCLR multi-channel discovery & environmental switching across 3 layers."""
    K_c_aa, K_c_qa = mol["K_chem_aa"].astype(np.float64), mol["K_chem_qa"].astype(np.float64)
    K_p_aa, K_p_qa = mol["K_pol_aa"].astype(np.float64), mol["K_pol_qa"].astype(np.float64)
    K_l_aa, K_l_qa = mol["K_layout_aa"].astype(np.float64), mol["K_layout_qa"].astype(np.float64)

    # Deterministic PSD isotropic noise nuisance channel (zero chemical information)
    rng = np.random.default_rng(SEED_BOOT + 99)
    n_c, n_q = K_c_aa.shape[0], K_c_qa.shape[0]
    rn_c = rng.standard_normal((n_c, 32))
    rn_q = rng.standard_normal((n_q, 32))
    d2_aa = np.maximum(np.sum(rn_c ** 2, 1, keepdims=True) + np.sum(rn_c ** 2, 1, keepdims=True).T - 2 * rn_c @ rn_c.T, 0.0)
    d2_qa = np.maximum(np.sum(rn_q ** 2, 1, keepdims=True) + np.sum(rn_c ** 2, 1, keepdims=True).T - 2 * rn_q @ rn_c.T, 0.0)
    K_n_aa = np.exp(-d2_aa / 64.0)
    K_n_qa = np.exp(-d2_qa / 64.0)

    kernels_aa = [K_c_aa, K_p_aa, K_l_aa, K_n_aa]
    kernels_qa = [K_c_qa, K_p_qa, K_l_qa, K_n_qa]
    ch_names = ["K_chem", "K_pol", "K_layout", "K_noise"]
    a_w = np.array([1.0, 0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    x_unif = np.ones(5, dtype=np.float64)

    # Targets for the 3 environments
    Y_c_cal = np.repeat(np.where(mol["cal_pair_chem"] == 1, 1.0, -1.0), 2)[:, None]
    Y_c_tst = np.repeat(np.where(mol["test_pair_chem"] == 1, 1.0, -1.0), 2)[:, None]
    Y_p_cal = np.repeat(np.where(mol["cal_pair_pol"] == 1, 1.0, -1.0), 2)[:, None]
    Y_p_tst = np.repeat(np.where(mol["test_pair_pol"] == 1, 1.0, -1.0), 2)[:, None]
    angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    y3 = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    cal_g = mol["cal_pair_group"].astype(np.int32)
    tst_g = mol["test_pair_group"].astype(np.int32)
    Y_l_cal = np.empty((n_c, 2), dtype=np.float64)
    Y_l_tst = np.empty((n_q, 2), dtype=np.float64)
    for i, g in enumerate(cal_g):
        Y_l_cal[2 * i] = y3[SITES[g, 0]]
        Y_l_cal[2 * i + 1] = y3[SITES[g, 1]]
    for i, g in enumerate(tst_g):
        Y_l_tst[2 * i] = y3[SITES[g, 0]]
        Y_l_tst[2 * i + 1] = y3[SITES[g, 1]]

    envs = [
        ("env_chem", 0, Y_c_cal, Y_c_tst, None),
        ("env_pol", 1, Y_p_cal, Y_p_tst, None),
        ("env_layout", 2, Y_l_cal, Y_l_tst, tst_g),
    ]

    env_results = {}
    all_certified = True
    all_top_correct = True
    all_beat_unif = True
    all_beat_reg = True
    all_beat_shadow = True

    x_prev_attractor = x_unif.copy()
    switching_results = {}

    for ename, true_ch_idx, Yc, Yt, tg in envs:
        # Run certified 256 vs 512 steps (T=64.0)
        r256 = integrate_living_clr_ode(x_unif, a_w, kernels_aa, Yc, T_end=64.0, n_steps=256)
        r512 = integrate_living_clr_ode(x_unif, a_w, kernels_aa, Yc, T_end=64.0, n_steps=512)
        dx_inf = float(np.max(np.abs(r256["x_final"] - r512["x_final"])))
        dF = abs(r256["F_final"] - r512["F_final"])
        certified = (dx_inf <= 1e-4) and (dF <= 1e-6) and (r256["max_budget_err"] <= 1e-10)
        all_certified = all_certified and certified

        # Shadow frozen-gradient control
        r_shad = integrate_living_clr_ode(x_unif, a_w, kernels_aa, Yc, T_end=64.0, n_steps=256, shadow_frozen_grad=True)

        # Static regularization-only control: optimize x0 in (0.02, 1.98) with equal channels x_1..4 = (2 - x0)
        best_reg_L = np.inf
        best_x_reg = x_unif.copy()
        l_ref_e, _, _, _ = _pair_deleted_press_and_grad(x_unif, a_w, kernels_aa, Yc, 1e-4, 1.0, 1.0 / (n_c // 2))
        for x0_cand in np.geomspace(0.01, 1.8, 25):
            xc_try = np.array([x0_cand] + [2.0 - x0_cand] * 4, dtype=np.float64)
            Lv, _, _, _ = _pair_deleted_press_and_grad(xc_try, a_w, kernels_aa, Yc, 1e-4, l_ref_e, 1.0 / (n_c // 2))
            if Lv < best_reg_L:
                best_reg_L = Lv
                best_x_reg = xc_try

        ev_live = _eval_krr_on_test(r256["x_final"], a_w, kernels_aa, kernels_qa, Yc, Yt, tg)
        ev_unif = _eval_krr_on_test(x_unif, a_w, kernels_aa, kernels_qa, Yc, Yt, tg)
        ev_reg = _eval_krr_on_test(best_x_reg, a_w, kernels_aa, kernels_qa, Yc, Yt, tg)
        ev_shad = _eval_krr_on_test(r_shad["x_final"], a_w, kernels_aa, kernels_qa, Yc, Yt, tg)

        ch_weights = r256["x_final"][1:]
        top_ch = int(np.argmax(ch_weights))
        top_ok = (top_ch == true_ch_idx)
        beat_unif = ev_live["mse"] < ev_unif["mse"]
        beat_reg = ev_live["mse"] < ev_reg["mse"]
        beat_shad = ev_live["mse"] < ev_shad["mse"]

        all_top_correct = all_top_correct and top_ok
        all_beat_unif = all_beat_unif and beat_unif
        all_beat_reg = all_beat_reg and beat_reg
        all_beat_shadow = all_beat_shadow and beat_shad

        env_results[ename] = {
            "true_channel": ch_names[true_ch_idx],
            "discovered_top_channel": ch_names[top_ch],
            "x_final": [float(v) for v in r256["x_final"]],
            "certified": certified,
            "dx_inf_256_vs_512": dx_inf,
            "dF_256_vs_512": dF,
            "max_budget_err": r256["max_budget_err"],
            "test_live": ev_live,
            "test_static_uniform": ev_unif,
            "test_static_reg_only": ev_reg,
            "test_shadow_frozen_grad": ev_shad,
            "beats_uniform": beat_unif,
            "beats_reg_only": beat_reg,
            "beats_shadow": beat_shad,
        }

        # Continuous 3-stage environmental switching trajectory: env_chem -> env_pol -> env_layout!
        if ename == "env_chem":
            x_prev_attractor = r256["x_final"].copy()
        else:
            r_sw = integrate_living_clr_ode(x_prev_attractor, a_w, kernels_aa, Yc, T_end=64.0, n_steps=256)
            ev_sw_live = _eval_krr_on_test(r_sw["x_final"], a_w, kernels_aa, kernels_qa, Yc, Yt, tg)
            ev_sw_frozen = _eval_krr_on_test(x_prev_attractor, a_w, kernels_aa, kernels_qa, Yc, Yt, tg)
            switching_results[f"switch_to_{ename}"] = {
                "x_start": [float(v) for v in x_prev_attractor],
                "x_end": [float(v) for v in r_sw["x_final"]],
                "recovered_true_channel": int(np.argmax(r_sw["x_final"][1:])) == true_ch_idx,
                "test_melted_live": ev_sw_live,
                "test_wrong_env_frozen": ev_sw_frozen,
                "beats_wrong_env_frozen": ev_sw_live["mse"] < ev_sw_frozen["mse"],
            }
            # Carry melted endpoint forward so switch_to_env_layout continues directly from switch_to_env_pol!
            x_prev_attractor = r_sw["x_final"].copy()

    all_switches_pass = all(v["recovered_true_channel"] and v["beats_wrong_env_frozen"] for v in switching_results.values())
    passed = all_certified and all_top_correct and all_beat_unif and all_beat_reg and all_switches_pass
    return {
        "channels": ch_names,
        "environments": env_results,
        "switching": switching_results,
        "checks": {
            "all_certified": all_certified,
            "all_3_discovered_true_channel": all_top_correct,
            "all_3_beat_static_uniform_mse": all_beat_unif,
            "all_3_beat_static_reg_only_mse": all_beat_reg,
            "all_3_beat_shadow_mse": all_beat_shadow,
            "all_switches_recovered_and_beat_frozen": all_switches_pass,
        },
        "verdict": "PASS" if passed else "FAIL",
    }


# =============================================================================
# Block B: 8-Way Compositional Forced-Choice Scoring & Stratified Bootstrap
# =============================================================================

def eval_8way_per_pair(
    scores_arm: np.ndarray,       # (T_tmpl, N_mol, 12) or (T_tmpl, 12) if unpatched
    scores_unp: np.ndarray,       # (T_tmpl, 12)
    pair_chem: np.ndarray,        # (N_pair,)
    pair_pol: np.ndarray,         # (N_pair,)
    pair_grp: np.ndarray,         # (N_pair,)
    *,
    is_unpatched: bool = False,
) -> dict[str, np.ndarray]:
    """Compute per-pair averaged metrics across all 4 templates (and per-template arrays) on the exact 8 active candidates."""
    n_t = scores_unp.shape[0]
    n_p = len(pair_grp)

    joint_tp = np.zeros((n_t, n_p), dtype=np.float64)
    acc_c_tp = np.zeros((n_t, n_p), dtype=np.float64)
    acc_p_tp = np.zeros((n_t, n_p), dtype=np.float64)
    acc_l_tp = np.zeros((n_t, n_p), dtype=np.float64)
    cond_c_tp = np.zeros((n_t, n_p), dtype=np.float64)
    cond_p_tp = np.zeros((n_t, n_p), dtype=np.float64)
    cond_l_tp = np.zeros((n_t, n_p), dtype=np.float64)
    pair_l_tp = np.zeros((n_t, n_p), dtype=np.float64)

    for t in range(n_t):
        unp_t = scores_unp[t].astype(np.float64)
        for p in range(n_p):
            c_true = int(pair_chem[p])
            p_true = int(pair_pol[p])
            sa, sb = int(SITES[pair_grp[p], 0]), int(SITES[pair_grp[p], 1])
            active_l = (sa, sb)
            # 8 active candidate indices: (c, pol, l) for c in (0,1), pol in (0,1), l in (sa, sb)
            cand_meta = [(c, po, l) for c in (0, 1) for po in (0, 1) for l in active_l]
            cand_ids = [c * 6 + po * 3 + l for c, po, l in cand_meta]

            j_sum = ac_sum = ap_sum = al_sum = cc_sum = cp_sum = cl_sum = 0.0
            d_pair = []
            for m_off, l_true in enumerate((sa, sb)):
                m_idx = 2 * p + m_off
                if is_unpatched:
                    vec = unp_t[cand_ids]
                else:
                    vec = scores_arm[t, m_idx, cand_ids].astype(np.float64) - unp_t[cand_ids]

                mx = np.max(vec)
                winners = np.where(np.abs(vec - mx) <= 1e-12)[0]
                n_w = float(len(winners))
                j_sum += sum(1.0 for w in winners if cand_meta[w] == (c_true, p_true, l_true)) / n_w
                ac_sum += sum(1.0 for w in winners if cand_meta[w][0] == c_true) / n_w
                ap_sum += sum(1.0 for w in winners if cand_meta[w][1] == p_true) / n_w
                al_sum += sum(1.0 for w in winners if cand_meta[w][2] == l_true) / n_w

                # Conditional 2-way accuracies holding the other two traits at ground truth
                id_true = c_true * 6 + p_true * 3 + l_true
                id_flip_c = (1 - c_true) * 6 + p_true * 3 + l_true
                id_flip_p = c_true * 6 + (1 - p_true) * 3 + l_true
                l_other = sb if m_off == 0 else sa
                id_flip_l = c_true * 6 + p_true * 3 + l_other
                full_v = unp_t if is_unpatched else (scores_arm[t, m_idx].astype(np.float64) - unp_t)
                for acc_ref, diff in [("c", full_v[id_true] - full_v[id_flip_c]),
                                      ("p", full_v[id_true] - full_v[id_flip_p]),
                                      ("l", full_v[id_true] - full_v[id_flip_l])]:
                    sc = 1.0 if diff > 1e-12 else (0.5 if abs(diff) <= 1e-12 else 0.0)
                    if acc_ref == "c": cc_sum += sc
                    elif acc_ref == "p": cp_sum += sc
                    else:
                        cl_sum += sc
                        d_pair.append(float(diff))

            joint_tp[t, p] = 0.5 * j_sum
            acc_c_tp[t, p] = 0.5 * ac_sum
            acc_p_tp[t, p] = 0.5 * ap_sum
            acc_l_tp[t, p] = 0.5 * al_sum
            cond_c_tp[t, p] = 0.5 * cc_sum
            cond_p_tp[t, p] = 0.5 * cp_sum
            cond_l_tp[t, p] = 0.5 * cl_sum
            s_pl = d_pair[0] + d_pair[1]
            pair_l_tp[t, p] = 1.0 if s_pl > 1e-12 else (0.5 if abs(s_pl) <= 1e-12 else 0.0)

    return {
        "joint_tp": joint_tp, "joint": joint_tp.mean(axis=0),
        "acc_c_tp": acc_c_tp, "acc_c": acc_c_tp.mean(axis=0),
        "acc_p_tp": acc_p_tp, "acc_p": acc_p_tp.mean(axis=0),
        "acc_l_tp": acc_l_tp, "acc_l": acc_l_tp.mean(axis=0),
        "cond_c": cond_c_tp.mean(axis=0),
        "cond_p": cond_p_tp.mean(axis=0),
        "cond_l": cond_l_tp.mean(axis=0),
        "pair_l": pair_l_tp.mean(axis=0),
    }


def make_stratified_boot_weights(strata: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED_BOOT) -> np.ndarray:
    """Stratified whole-pair bootstrap weight matrix W (n_boot, n_pairs) preserving exact 12-cell counts."""
    rng = np.random.default_rng(seed)
    n = len(strata)
    W = np.zeros((n_boot, n), dtype=np.float64)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        k = len(idx)
        draws = rng.integers(0, k, size=(n_boot, k))
        for b in range(n_boot):
            cnt = np.bincount(draws[b], minlength=k)
            W[b, idx] = cnt
    W /= float(n)
    return W


def boot_mean_ci(vec: np.ndarray, W: np.ndarray) -> dict[str, float]:
    val = float(np.mean(vec))
    bs = W @ vec
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"val": val, "lo": float(lo), "hi": float(hi)}


def boot_diff_ci(a: np.ndarray, b: np.ndarray, W: np.ndarray) -> dict[str, float]:
    return boot_mean_ci(a - b, W)


# =============================================================================
# Block C: Locked Negation-Safe, Conflict-Rejecting 3-Axis Free-Gen Parser
# =============================================================================

# Clause splitter: splits on punctuation and clause-level conjunctions WITHOUT breaking "1,2/1,3/1,4",
# "positions 1 and 2", or "five carbons and one nitrogen".
_CLAUSE_SPLIT_RE = re.compile(
    r"(?<!\d),(?!\s*[234]\b)|[;:]|\b(?:but|while|whereas|although|though)\b|"
    r"(?<!\b1)\s+\band\b(?!\s+[234]\b)",
    re.IGNORECASE,
)
# Also guard "five carbons and one nitrogen" explicitly before splitting via temporary placeholder
_FIVE_C_ONE_N_RE = re.compile(r"\bfive\s+carbons?\s+and\s+one\s+nitrogen\b", re.IGNORECASE)
_NEG_TRIGGER_RE = re.compile(
    r"\b(?:not|never|no|without|lacks?|lacking|neither|nor|rather\s+than|instead\s+of)\b|n['’]t\b",
    re.IGNORECASE,
)
_FINITE_VERB_START_RE = re.compile(
    r"^\s*(?:(?:the|this|its|a|an|both|two|paired|highlighted|key|main|whole)\s+\w+(?:\s+\w+){0,2}\s+)?"
    r"\b(?:is|are|was|were|has|have|had|does|do|did|contains?|features?|places?|sits?|sets?|spaces?|"
    r"positions?|shows?|exhibits?|favors?|prefers?|repels?|shuns?|embraces?|dissolves?|relies?|lacks?|consists?)\b",
    re.IGNORECASE,
)
_EXT_N_LOOKAHEAD = (
    r"(?!\s*(?:atoms?\s+)?(?:"
    r"[\s-]\s*(?:containing|bearing|rich|substituted|based|substituent|substituents|group|groups|side|chain|moiety|branch|functional)"
    r"|(?:in|on|at)\s+(?:a|an|the|its|one)?\s*(?:side[\s-]chain|substituent|branch|tail|group|moiety|exocyclic)"
    r"|attached\s+to|outside\s+the\s+(?:ring|core|cycle)|exocyclic"
    r"))"
)

# Explicit positive "all-carbon / no ring nitrogen" cue (must refer specifically to ring/core/cycle nitrogen!)
_CHEM_NO_RING_N_RE = re.compile(
    r"\b(?:no|without|lacks?|lacking)\s+(?:a\s+|any\s+)?(?:ring\s+nitrogen|nitrogen(?:\s+atom)?\s+(?:in|within|inside)\s+the\s+(?:aromatic\s+|six[\s-]membered\s+|6[\s-]membered\s+)?(?:ring|core|cycle))\b"
    r"|\b(?:ring|core|cycle)\s+(?:contains?|has)\s+no\s+nitrogen(?:\s+atom)?" + _EXT_N_LOOKAHEAD + r"\b",
    re.IGNORECASE,
)
_CHEM_BENZ_POS = re.compile(
    r"\b("
    r"all[\s-]carbon|exclusively\s+carbon|entirely\s+(?:of\s+)?carbon|carbon[\s-]only|purely\s+carbon|"
    r"six[\s-]carbon|6[\s-]carbon|six\s+carbon\s+atoms?|6\s+carbon\s+atoms?|"
    r"benzene|phenyl|homonuclear|carbocyclic"
    r")\b",
    re.IGNORECASE,
)
# Strictly ring-local pyridine / heteroaromatic cues (never triggered by nitrogen-containing side chains/substituents!)
_CHEM_PYR_POS = re.compile(
    r"\b("
    r"pyridine|pyridyl|heteroaromatic|aza[\s-]?aromatic|"
    r"ring\s+nitrogen|nitrogen\s+(?:atom\s+)?(?:in|within|inside|of)\s+the\s+(?:aromatic\s+|six[\s-]membered\s+|6[\s-]membered\s+|hexagonal\s+)?(?:ring|core|cycle)|"
    r"(?:nitrogen[\s-]containing|nitrogen[\s-]bearing|single[\s-]nitrogen|one[\s-]nitrogen)\s+(?:aromatic\s+|six[\s-]membered\s+|6[\s-]membered\s+|heteroaromatic\s+|hexagonal\s+)?(?:ring|core|cycle)|"
    r"heterocyclic\s+(?:aromatic\s+)?(?:ring|core|cycle)\s+(?:containing|with)\s+(?:a\s+|one\s+)?nitrogen(?:\s+atom)?" + _EXT_N_LOOKAHEAD + r"|"
    r"five\s+carbons?\s+(?:and|plus)\s+one\s+nitrogen|"
    r"(?:ring|core|cycle)\s+(?:contains?|containing|has|with|incorporat(?:es|ing))\s+(?:a\s+|one\s+|1\s+)?nitrogen(?:\s+atom)?" + _EXT_N_LOOKAHEAD + r""
    r")\b",
    re.IGNORECASE,
)

_POL_NONPOL_POS = re.compile(
    r"\b("
    r"non[\s-]?polar|apolar|hydrophobic|lipophilic|oil[\s-]loving|lipid[\s-]loving|"
    r"water[\s-]repelling|repels?\s+water|shuns?\s+water|insoluble\s+in\s+water|"
    r"poorly\s+soluble\s+in\s+water|low\s+(?:water\s+solubility|polarity|affinity\s+for\s+water)|"
    r"weak\s+affinity\s+for\s+water|favors?\s+(?:oil|oily|lipid|fatty|organic)|prefers?\s+(?:oil|oily|lipid|fatty|organic)"
    r")\b",
    re.IGNORECASE,
)
_POL_POL_POS = re.compile(
    r"(?<!non-)(?<!non )(?<!low )(?<!not )\b("
    r"polar|hydrophilic|water[\s-]loving|water[\s-]attracting|attracts?\s+water|"
    r"readily\s+dissolves?\s+in\s+water|highly\s+soluble\s+in\s+water|high\s+(?:water\s+solubility|polarity|affinity\s+for\s+water)|"
    r"strong\s+affinity\s+for\s+water|favors?\s+water|prefers?\s+water|embraces?\s+water|"
    r"(?<!in)(?<!poorly )soluble\s+in\s+water"
    r")\b",
    re.IGNORECASE,
)

_LAY_MULTI_ENUM = re.compile(
    r"\b(?:ortho|meta|para)\s*(?:,|/|\bor\b)\s*(?:ortho|meta|para)\b|"
    r"\b1\s*,\s*2\s*(?:,|/|\bor\b)\s*1\s*,\s*[34]\b|"
    r"\bpositions?\s+1\s+and\s+2\s*,\s*3\s*,?\s*or\s*4\b",
    re.IGNORECASE,
)
_LAY_ORTHO = re.compile(
    r"\b(?:ortho(?:[\s-](?:oriented|spaced|substituted|position|arrangement|isomer))?|"
    r"1\s*,\s*2[\s-](?:disubstituted|substituted|position|arrangement|relationship|isomer)|"
    r"1\s+and\s+2\s+(?:positions?|carbon|ring)|"
    r"directly\s+adjacent|immediately\s+adjacent|adjacent\s+(?:to\s+(?:each|one)\s+(?:other|another)|ring|carbon|positions?|substituents?|sites?)|"
    r"next\s+to\s+(?:each\s+other|one\s+another)|side\s+by\s+side|"
    r"neighboring\s+(?:ring\s+)?(?:atoms?|carbons?|vertices|positions?|sites?))\b",
    re.IGNORECASE,
)
_LAY_META = re.compile(
    r"\b(?:meta(?:[\s-](?:oriented|spaced|substituted|position|arrangement|isomer))?|"
    r"1\s*,\s*3[\s-](?:disubstituted|substituted|position|arrangement|relationship|isomer)|"
    r"1\s+and\s+3\s+(?:positions?|carbon|ring)|"
    r"separated\s+by\s+(?:one|a(?:\s+single)?|1)\s+(?:intervening\s+|unoccupied\s+)?(?:ring\s+)?(?:atom|carbon|vertex|position|site)|"
    r"one\s+(?:unoccupied\s+|intervening\s+)?(?:ring\s+)?(?:atom|carbon|vertex|position|site)\s+(?:between|apart)|"
    r"every\s+other\s+(?:ring\s+)?(?:atom|carbon|position|vertex))\b",
    re.IGNORECASE,
)
_LAY_PARA = re.compile(
    r"\b(?:para(?:[\s-](?:oriented|spaced|substituted|position|arrangement|isomer))?|"
    r"1\s*,\s*4[\s-](?:disubstituted|substituted|position|arrangement|relationship|isomer)|"
    r"1\s+and\s+4\s+(?:positions?|carbon|ring)|"
    r"directly\s+opposite(?!\s+(?:faces|sides\s+of\s+the\s+plane))|"
    r"opposite\s+(?:each\s+other|one\s+another|ends|sides\s+of\s+the\s+ring|positions?)|"
    r"(?:straight|directly)?\s*across\s+from\s+(?:each\s+other|one\s+another)|"
    r"(?:straight|directly)\s+across(?:\s+the\s+(?:ring|hexagon))?|across\s+the\s+(?:ring|hexagon))\b",
    re.IGNORECASE,
)


def _split_clauses_and_strip_negation(text: str) -> list[str]:
    """Split text into clauses and truncate each clause at any negation cue, preserving negation scope across
    comma-separated coordinated lists (e.g. 'not hydrophobic, lipophilic, or oil-loving') until a new clause verb."""
    protected = _FIVE_C_ONE_N_RE.sub("five carbons plus one nitrogen", text)
    raw_clauses = _CLAUSE_SPLIT_RE.split(protected)
    positive_clauses: list[str] = []
    in_neg_list = False
    for cl in raw_clauses:
        if in_neg_list:
            # Stay inside negated list for verbless list continuations or 'or'/'nor' items; exit on a new finite verb clause
            if re.match(r"^\s*(?:or|nor)\b", cl, re.IGNORECASE) or not _FINITE_VERB_START_RE.search(cl):
                continue
            in_neg_list = False
        m = _NEG_TRIGGER_RE.search(cl)
        if m:
            pos_part = cl[: m.start()]
            if pos_part.strip():
                positive_clauses.append(pos_part)
            in_neg_list = True
        else:
            if cl.strip():
                positive_clauses.append(cl)
    return positive_clauses


def parse_layout_label(text: str) -> str:
    """Self-contained, clause-local negation-safe, conflict-rejecting 3-class ring-layout parser."""
    if _LAY_MULTI_ENUM.search(text):
        return "conflict"
    cleaned = " , ".join(_split_clauses_and_strip_negation(text))
    hits = set()
    if _LAY_ORTHO.search(cleaned):
        hits.add("ortho")
    if _LAY_META.search(cleaned):
        hits.add("meta")
    if _LAY_PARA.search(cleaned):
        hits.add("para")
    if len(hits) > 1:
        return "conflict"
    return next(iter(hits)) if len(hits) == 1 else "none"


def parse_chem_label(text: str) -> str:
    """Negation-safe, ring-local, conflict-rejecting Layer-2 aromatic-ring identity parser -> {benzene, pyridine, conflict, none}."""
    protected = _FIVE_C_ONE_N_RE.sub("five carbons plus one nitrogen", text)
    raw_clauses = _CLAUSE_SPLIT_RE.split(protected)
    has_b = False
    has_p = False
    in_neg_list = False
    for cl in raw_clauses:
        if in_neg_list:
            if re.match(r"^\s*(?:or|nor)\b", cl, re.IGNORECASE) or not _FINITE_VERB_START_RE.search(cl):
                continue
            in_neg_list = False
        # Check explicit positive all-carbon idiom ("no ring nitrogen" / "ring contains no nitrogen") when not itself negated
        m_nrn = _CHEM_NO_RING_N_RE.search(cl)
        if m_nrn:
            prefix_before = cl[: m_nrn.start()]
            if not _NEG_TRIGGER_RE.search(prefix_before):
                has_b = True
                cl = cl[: m_nrn.start()] + " " + cl[m_nrn.end() :]
        m_neg = _NEG_TRIGGER_RE.search(cl)
        if m_neg:
            pos_part = cl[: m_neg.start()]
            in_neg_list = True
        else:
            pos_part = cl
        if _CHEM_BENZ_POS.search(pos_part):
            has_b = True
        if _CHEM_PYR_POS.search(pos_part):
            has_p = True
    if has_b and has_p:
        return "conflict"
    if has_b:
        return "benzene"
    if has_p:
        return "pyridine"
    return "none"


def parse_pol_label(text: str) -> str:
    """Negation-safe, conflict-rejecting Layer-3 polarity/water-affinity parser -> {nonpolar, polar, conflict, none}."""
    pos_clauses = _split_clauses_and_strip_negation(text)
    has_np = False
    has_p = False
    for cl in pos_clauses:
        if _POL_NONPOL_POS.search(cl):
            has_np = True
        cl_no_np = _POL_NONPOL_POS.sub(" ", cl)
        if _POL_POL_POS.search(cl_no_np):
            has_p = True
    if has_np and has_p:
        return "conflict"
    if has_np:
        return "nonpolar"
    if has_p:
        return "polar"
    return "none"


def parse_compositional_3axis(text: str, *, scope: str = "first_sentence") -> tuple[str, str, str]:
    sub = extract_first_sentence(text) if scope == "first_sentence" else text
    return parse_chem_label(sub), parse_pol_label(sub), parse_layout_label(sub)


def score_fg_arm(
    texts: list[str],
    fg_pair_chem: np.ndarray,
    fg_pair_pol: np.ndarray,
    fg_pair_grp: np.ndarray,
    *,
    scope: str = "first_sentence",
) -> dict:
    """Score compositional free generation strictly per pair with zero partial-credit inflation on exact metrics."""
    n_p = len(fg_pair_grp)
    if len(texts) != 2 * n_p:
        raise ValueError(f"Expected {2 * n_p} texts, got {len(texts)}")

    c_exact = np.zeros(n_p, dtype=np.float64)
    p_exact = np.zeros(n_p, dtype=np.float64)
    l_exact3 = np.zeros(n_p, dtype=np.float64)
    l_pdisc = np.zeros(n_p, dtype=np.float64)
    ex_2of3 = np.zeros(n_p, dtype=np.float64)
    ex_3of3 = np.zeros(n_p, dtype=np.float64)

    counts = {
        "c_parsed": 0, "c_conflict": 0,
        "p_parsed": 0, "p_conflict": 0,
        "l_parsed": 0, "l_conflict": 0, "l_third_class_half": 0,
    }
    site_names = ("ortho", "meta", "para")

    for i in range(n_p):
        ct = "pyridine" if fg_pair_chem[i] == 1 else "benzene"
        pt = "polar" if fg_pair_pol[i] == 1 else "nonpolar"
        sa, sb = int(SITES[fg_pair_grp[i], 0]), int(SITES[fg_pair_grp[i], 1])
        la_name, lb_name = site_names[sa], site_names[sb]

        ce_s = pe_s = le_s = lp_s = e2_s = e3_s = 0.0
        for m_off, (l_true, l_rival) in enumerate(((la_name, lb_name), (lb_name, la_name))):
            pc, pp, pl = parse_compositional_3axis(texts[2 * i + m_off], scope=scope)
            if pc in ("benzene", "pyridine"): counts["c_parsed"] += 1
            if pc == "conflict": counts["c_conflict"] += 1
            if pp in ("nonpolar", "polar"): counts["p_parsed"] += 1
            if pp == "conflict": counts["p_conflict"] += 1
            if pl in site_names: counts["l_parsed"] += 1
            if pl == "conflict": counts["l_conflict"] += 1

            ok_c = 1.0 if pc == ct else 0.0
            ok_p = 1.0 if pp == pt else 0.0
            ok_l = 1.0 if pl == l_true else 0.0
            if pl == l_true:
                pd_l = 1.0
            elif pl == l_rival:
                pd_l = 0.0
            else:
                pd_l = 0.5
                if pl in site_names:
                    counts["l_third_class_half"] += 1

            n_ok = int(ok_c + ok_p + ok_l)
            ce_s += ok_c
            pe_s += ok_p
            le_s += ok_l
            lp_s += pd_l
            e2_s += 1.0 if n_ok >= 2 else 0.0
            e3_s += 1.0 if n_ok == 3 else 0.0

        c_exact[i] = 0.5 * ce_s
        p_exact[i] = 0.5 * pe_s
        l_exact3[i] = 0.5 * le_s
        l_pdisc[i] = 0.5 * lp_s
        ex_2of3[i] = 0.5 * e2_s
        ex_3of3[i] = 0.5 * e3_s

    return {
        "c_exact": c_exact,
        "p_exact": p_exact,
        "l_exact3": l_exact3,
        "l_pdisc": l_pdisc,
        "exact_2of3": ex_2of3,
        "exact_3of3": ex_3of3,
        "counts": counts,
    }


# =============================================================================
# Full Analysis & Two-Tier Gate Evaluator
# =============================================================================

def analyze_run(bundle_dir: Path, raw_dir: Path, *, allow_dirty: bool = False) -> dict:
    mol = dict(np.load(bundle_dir / "molecular_l20.npz"))
    texts = json.loads((bundle_dir / "texts.json").read_text())
    lock = json.loads((bundle_dir / "lock.json").read_text())
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    scores = dict(np.load(raw_dir / "part_compositional.npz"))
    fg_raw = json.loads((raw_dir / "free_gen.json").read_text())
    run_meta = json.loads((raw_dir / "run_meta.json").read_text())

    # Minimal provenance & preflight verification
    for fname, exp_sha in manifest.items():
        got = digest(bundle_dir / fname)
        if got != exp_sha:
            raise RuntimeError(f"Bundle digest mismatch for {fname}: {got} != {exp_sha}")
    if run_meta.get("bundle_manifest") and run_meta["bundle_manifest"] != manifest:
        raise RuntimeError("run_meta bundle_manifest does not match bundle_dir/manifest.json")
    if not allow_dirty:
        if lock.get("dirty", True):
            raise RuntimeError("Dirty bundle lock rejected in confirmatory analysis (pass --allow-dirty for dev).")
        if run_meta.get("provenance", {}).get("dirty", True):
            raise RuntimeError("Dirty execution provenance rejected in confirmatory analysis.")
        locked_code = lock.get("code_sha256", {})
        for rel, path_chk in [
            ("experiments/molecular_2d_compositional_atlas/analyze.py", Path(__file__).resolve()),
            ("experiments/molecular_2d_free_gen/analyze.py", ROOT / "experiments/molecular_2d_free_gen/analyze.py"),
        ]:
            exp_sha = locked_code.get(rel)
            got_sha = digest(path_chk)
            if not exp_sha or got_sha != exp_sha:
                raise RuntimeError(f"Sealed source SHA-256 mismatch for {rel}: {got_sha} != {exp_sha}")
    dev_str = str(run_meta.get("device", "cuda"))
    for mk, mv in run_meta.get("models", {}).items():
        pf = mv.get("preflight", {})
        s1_err = pf.get("active_cached_vs_uncached_step1_max_logit_err")
        unh_err = float(pf.get("unhooked_cached_vs_uncached_step1_max_logit_err", 0.0))
        s1_tol = 1e-4 if dev_str == "cpu" else max(0.50, 2.0 * unh_err + 0.125)
        fg_z_err = float(pf.get("fg_zero_alpha_step1_logit_err", 0.0))
        fg_z_mm = int(pf.get("fg_zero_alpha_mismatches_2step", 0))
        fg_tile_mm = pf.get("fg_oracle_tile_mismatches_6step", 0)
        tok_mm = pf.get("active_cached_vs_uncached_token_mismatches_6step")
        if (
            float(pf.get("zero_alpha_err", 1.0)) > 1e-5
            or fg_z_err != 0.0
            or fg_z_mm != 0
            or fg_tile_mm != 0
            or (s1_err is not None and float(s1_err) > s1_tol)
            or (dev_str == "cpu" and tok_mm != 0)
            or (s1_err is None and tok_mm != 0)
        ):
            raise RuntimeError(f"Preflight check failed in run_meta for {mk}: {pf}")

    # 1. CPU Living Multi-Channel CliffordCLR Gate (G_CLR)
    g_clr = run_cpu_living_clr_gate(mol)

    pair_chem = mol["test_pair_chem"].astype(np.int32)
    pair_pol = mol["test_pair_pol"].astype(np.int32)
    pair_grp = mol["test_pair_group"].astype(np.int32)
    strata_12 = pair_chem * 6 + pair_pol * 3 + pair_grp
    W_fc = make_stratified_boot_weights(strata_12, N_BOOT, SEED_BOOT)

    fg_pair_idx = mol["fg_test_pair_idx"].astype(np.int32)
    fg_chem = pair_chem[fg_pair_idx]
    fg_pol = pair_pol[fg_pair_idx]
    fg_grp = pair_grp[fg_pair_idx]
    W_fg = make_stratified_boot_weights(fg_chem * 6 + fg_pol * 3 + fg_grp, N_BOOT, SEED_BOOT + 11)

    tmpl_order = texts["comp_template_order"]
    model_keys = list(run_meta["models"].keys())

    per_model_out = {}
    fc_vecs_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    fg_vecs_cache: dict[str, dict[str, dict[str, dict]]] = {}

    for mk in model_keys:
        s_unp = scores[f"{mk}__fc__unpatched"]
        arm_names = [
            "unpatched", "stack_clause_routed", "stack_add_raw", "stack_add",
            "stack_ortho", "stack_cr_ortho", "static_e2e", "unified_live",
            "unified_static", "desc_15d", "only_C", "only_P", "only_L",
            "swap_C_only", "swap_P_only", "swap_L_only",
            "shuf_0", "shuf_1", "shuf_2", "shuf_3",
        ]
        vecs = {}
        arm_summary = {}
        for an in arm_names:
            ev = eval_8way_per_pair(
                s_unp if an == "unpatched" else scores[f"{mk}__fc__{an}"],
                s_unp, pair_chem, pair_pol, pair_grp,
                is_unpatched=(an == "unpatched"),
            )
            vecs[an] = ev
            arm_summary[an] = {
                "joint_8way": boot_mean_ci(ev["joint"], W_fc),
                "acc_C": boot_mean_ci(ev["acc_c"], W_fc),
                "acc_P": boot_mean_ci(ev["acc_p"], W_fc),
                "acc_L": boot_mean_ci(ev["acc_l"], W_fc),
                "cond_C": boot_mean_ci(ev["cond_c"], W_fc),
                "cond_P": boot_mean_ci(ev["cond_p"], W_fc),
                "cond_L": boot_mean_ci(ev["cond_l"], W_fc),
                "pair_L": boot_mean_ci(ev["pair_l"], W_fc),
                "by_template": {
                    tn: {
                        "joint_8way": float(np.mean(ev["joint_tp"][ti])),
                        "acc_C": float(np.mean(ev["acc_c_tp"][ti])),
                        "acc_P": float(np.mean(ev["acc_p_tp"][ti])),
                        "acc_L": float(np.mean(ev["acc_l_tp"][ti])),
                    }
                    for ti, tn in enumerate(tmpl_order)
                },
                "by_stratum": {
                    f"{'benzene' if c == 0 else 'pyridine'}_{'nonpolar' if p == 0 else 'polar'}": {
                        "joint_8way": float(np.mean(ev["joint"][(pair_chem == c) & (pair_pol == p)])),
                        "acc_C": float(np.mean(ev["acc_c"][(pair_chem == c) & (pair_pol == p)])),
                        "acc_P": float(np.mean(ev["acc_p"][(pair_chem == c) & (pair_pol == p)])),
                        "acc_L": float(np.mean(ev["acc_l"][(pair_chem == c) & (pair_pol == p)])),
                    }
                    for c in (0, 1) for p in (0, 1)
                },
            }
        fc_vecs_cache[mk] = vecs

        # Text-only 8-way oracle summary (exact 12 classes across 4 templates)
        s_orc = scores[f"{mk}__fc__oracle_12"]  # (4, 12, 12)
        orc_j = []
        for ti in range(len(tmpl_order)):
            for c_i in (0, 1):
                for p_i in (0, 1):
                    for g_i in range(3):
                        sa, sb = int(SITES[g_i, 0]), int(SITES[g_i, 1])
                        cands = [(c, po, l) for c in (0, 1) for po in (0, 1) for l in (sa, sb)]
                        cids = [c * 6 + po * 3 + l for c, po, l in cands]
                        for lt in (sa, sb):
                            cid_true = c_i * 6 + p_i * 3 + lt
                            v = s_orc[ti, cid_true, cids].astype(np.float64) - s_unp[ti, cids].astype(np.float64)
                            mx = np.max(v)
                            ws = np.where(np.abs(v - mx) <= 1e-12)[0]
                            orc_j.append(sum(1.0 for w in ws if cands[w] == (c_i, p_i, lt)) / float(len(ws)))

        # Primary Two-Tier Compositional Gate (on stack_clause_routed)
        prim = vecs["stack_clause_routed"]
        shuf_names = [f"shuf_{s}" for s in range(4)]
        shuf_mat = np.stack([vecs[k]["joint"] for k in shuf_names], axis=1)  # (N_pair, 4)
        shuf_means = np.mean(shuf_mat, axis=0)
        shuf_best_name = shuf_names[int(np.argmax(shuf_means))]
        # Exact replicate-wise maximum-shuffle paired bootstrap: W @ primary - max_s (W @ shuf_s)
        bs_max_shuf_diff = (W_fc @ prim["joint"]) - np.max(W_fc @ shuf_mat, axis=1)
        ms_lo, ms_hi = np.percentile(bs_max_shuf_diff, [2.5, 97.5])
        d_vs_shuf = {
            "val": float(np.mean(prim["joint"]) - float(np.max(shuf_means))),
            "lo": float(ms_lo),
            "hi": float(ms_hi),
        }
        d_vs_unp = boot_diff_ci(prim["joint"], vecs["unpatched"]["joint"], W_fc)
        d_vs_oC = boot_diff_ci(prim["joint"], vecs["only_C"]["joint"], W_fc)
        d_vs_oP = boot_diff_ci(prim["joint"], vecs["only_P"]["joint"], W_fc)
        d_vs_oL = boot_diff_ci(prim["joint"], vecs["only_L"]["joint"], W_fc)
        d_vs_desc_L = boot_diff_ci(prim["acc_l"], vecs["desc_15d"]["acc_l"], W_fc)

        # 3x3 Surgical Causal Independence Matrix: drop[swap_axis -> target_axis]
        sw_mat = {}
        for sw_ax, sw_name in [("C", "swap_C_only"), ("P", "swap_P_only"), ("L", "swap_L_only")]:
            sw_mat[sw_ax] = {
                "C": boot_diff_ci(prim["acc_c"], vecs[sw_name]["acc_c"], W_fc),
                "P": boot_diff_ci(prim["acc_p"], vecs[sw_name]["acc_p"], W_fc),
                "L": boot_diff_ci(prim["acc_l"], vecs[sw_name]["acc_l"], W_fc),
            }

        t1_checks = {
            "joint_ci_lo_gt_25": arm_summary["stack_clause_routed"]["joint_8way"]["lo"] > 0.25,
            "beats_unpatched": d_vs_unp["lo"] > 0.0,
            "beats_max_shuf": d_vs_shuf["lo"] > 0.0,
            "beats_only_C": d_vs_oC["lo"] > 0.0,
            "beats_only_P": d_vs_oP["lo"] > 0.0,
            "beats_only_L": d_vs_oL["lo"] > 0.0,
            "all_3_marginals_ci_lo_gt_52": (
                arm_summary["stack_clause_routed"]["acc_C"]["lo"] > 0.52
                and arm_summary["stack_clause_routed"]["acc_P"]["lo"] > 0.52
                and arm_summary["stack_clause_routed"]["acc_L"]["lo"] > 0.52
            ),
            "swap_C_drop_gt_10pp": sw_mat["C"]["C"]["lo"] > 0.10,
            "swap_P_drop_gt_10pp": sw_mat["P"]["P"]["lo"] > 0.10,
            "swap_L_drop_gt_10pp_and_beats_desc15d": (sw_mat["L"]["L"]["lo"] > 0.10) and (d_vs_desc_L["lo"] > 0.0),
        }
        t1_pass = all(t1_checks.values())

        all_4_orderings_ok = all(
            v["joint_8way"] > 0.30 and v["acc_C"] > 0.55 and v["acc_P"] > 0.55 and v["acc_L"] > 0.55
            for v in arm_summary["stack_clause_routed"]["by_template"].values()
        )
        all_4_strata_ok = all(
            v["joint_8way"] > 0.30
            for v in arm_summary["stack_clause_routed"]["by_stratum"].values()
        )
        surgical_3x3_ok = all(
            sw_mat[a][a]["val"] > 0.15
            and sw_mat[a][a]["val"] > 3.0 * max(abs(sw_mat[a][b]["val"]) for b in ("C", "P", "L") if b != a)
            for a in ("C", "P", "L")
        )
        t2_extra = {
            "joint_ci_lo_ge_40": arm_summary["stack_clause_routed"]["joint_8way"]["lo"] >= 0.40,
            "vs_unpatched_ci_lo_ge_15pp": d_vs_unp["lo"] >= 0.15,
            "all_4_clause_orderings_pass": all_4_orderings_ok,
            "surgical_3x3_independence": surgical_3x3_ok,
            "all_4_chem_pol_strata_pass": all_4_strata_ok,
        }
        t2_pass = t1_pass and all(t2_extra.values())
        fc_verdict = "TIER_2_FULL_MASTERY" if t2_pass else ("TIER_1_CAUSAL_SIGNAL" if t1_pass else "NO_SIGNAL")

        # 2x2 Norm-Matched Stacking Factorial + Unified vs Modular + Live vs Static contrasts
        mech_contrasts = {
            "clause_routing_vs_add_matched": boot_diff_ci(prim["joint"], vecs["stack_add"]["joint"], W_fc),
            "ortho_vs_add_matched": boot_diff_ci(vecs["stack_ortho"]["joint"], vecs["stack_add"]["joint"], W_fc),
            "cr_ortho_vs_cr_matched": boot_diff_ci(vecs["stack_cr_ortho"]["joint"], prim["joint"], W_fc),
            "cr_vs_ortho_matched": boot_diff_ci(prim["joint"], vecs["stack_ortho"]["joint"], W_fc),
            "cr_vs_add_raw": boot_diff_ci(prim["joint"], vecs["stack_add_raw"]["joint"], W_fc),
            "unified_live_vs_modular_live": boot_diff_ci(vecs["unified_live"]["joint"], prim["joint"], W_fc),
            "modular_live_minus_static_e2e": boot_diff_ci(prim["joint"], vecs["static_e2e"]["joint"], W_fc),
            "unified_live_minus_static_e2e": boot_diff_ci(vecs["unified_live"]["joint"], vecs["unified_static"]["joint"], W_fc),
        }

        # Block C: Compositional Free Generation analysis (both prompts, first_sentence primary + full diag)
        fg_model_out = {}
        fg_vecs_cache[mk] = {}
        for pname in ("fg_comp_open", "fg_comp_direct"):
            fg_model_out[pname] = {}
            fg_vecs_cache[mk][pname] = {}
            for aname, payload in fg_raw[mk][pname].items():
                if aname.startswith("oracle_"):
                    # Parse the 12 oracle outputs cleanly
                    parsed_o = [parse_compositional_3axis(t, scope="first_sentence") for t in payload["texts"]]
                    fg_model_out[pname][aname] = {
                        "texts": payload["texts"],
                        "parsed": parsed_o,
                    }
                    continue
                sc = score_fg_arm(payload["texts"], fg_chem, fg_pol, fg_grp, scope="first_sentence")
                fg_vecs_cache[mk][pname][aname] = sc
                fg_model_out[pname][aname] = {
                    "c_exact": boot_mean_ci(sc["c_exact"], W_fg),
                    "p_exact": boot_mean_ci(sc["p_exact"], W_fg),
                    "l_exact3": boot_mean_ci(sc["l_exact3"], W_fg),
                    "l_pdisc": boot_mean_ci(sc["l_pdisc"], W_fg),
                    "exact_2of3": boot_mean_ci(sc["exact_2of3"], W_fg),
                    "exact_3of3": boot_mean_ci(sc["exact_3of3"], W_fg),
                    "counts": sc["counts"],
                }
            # Free-gen contrasts & Tier 1/2 verdict on stack_clause_routed
            f_prim = fg_vecs_cache[mk][pname]["stack_clause_routed"]
            f_unp = fg_vecs_cache[mk][pname]["unpatched"]
            f_swC = fg_vecs_cache[mk][pname]["swap_C_only"]
            f_swP = fg_vecs_cache[mk][pname]["swap_P_only"]
            f_swL = fg_vecs_cache[mk][pname]["swap_L_only"]
            fg_contrasts = {
                "ex2_vs_unp": boot_diff_ci(f_prim["exact_2of3"], f_unp["exact_2of3"], W_fg),
                "ex3_vs_unp": boot_diff_ci(f_prim["exact_3of3"], f_unp["exact_3of3"], W_fg),
                "swap_C_drop": boot_diff_ci(f_prim["c_exact"], f_swC["c_exact"], W_fg),
                "swap_P_drop": boot_diff_ci(f_prim["p_exact"], f_swP["p_exact"], W_fg),
                "swap_L_pdisc_drop": boot_diff_ci(f_prim["l_pdisc"], f_swL["l_pdisc"], W_fg),
                "live_minus_static_ex2": boot_diff_ci(f_prim["exact_2of3"], fg_vecs_cache[mk][pname]["static_e2e"]["exact_2of3"], W_fg),
                "cr_minus_add_ex2": boot_diff_ci(f_prim["exact_2of3"], fg_vecs_cache[mk][pname]["stack_add"]["exact_2of3"], W_fg),
            }
            n_axes_reversing = sum(
                1 for k in ("swap_C_drop", "swap_P_drop", "swap_L_pdisc_drop") if fg_contrasts[k]["lo"] > 0.02
            )
            fg_t1 = (fg_contrasts["ex2_vs_unp"]["lo"] > 0.0) and (n_axes_reversing >= 2)
            fg_t2 = fg_t1 and (fg_model_out[pname]["stack_clause_routed"]["exact_3of3"]["lo"] > 0.25) and (n_axes_reversing == 3)
            fg_model_out[pname]["contrasts"] = fg_contrasts
            fg_model_out[pname]["n_axes_reversing"] = n_axes_reversing
            fg_model_out[pname]["verdict"] = "TIER_2_FULL_MASTERY" if fg_t2 else ("TIER_1_CAUSAL_SIGNAL" if fg_t1 else "NO_SIGNAL")

        per_model_out[mk] = {
            "geom_audit": run_meta["models"][mk]["geom_audit"],
            "oracle_8way_joint": float(np.mean(orc_j)),
            "fc_arms": arm_summary,
            "fc_primary_diffs": {
                "vs_unpatched": d_vs_unp,
                "vs_max_shuf": d_vs_shuf,
                "max_shuf_name": shuf_best_name,
                "vs_only_C": d_vs_oC,
                "vs_only_P": d_vs_oP,
                "vs_only_L": d_vs_oL,
                "vs_desc15d_on_L": d_vs_desc_L,
            },
            "surgical_3x3_matrix": sw_mat,
            "fc_tier1_checks": t1_checks,
            "fc_tier2_extra_checks": t2_extra,
            "fc_verdict": fc_verdict,
            "mech_contrasts": mech_contrasts,
            "free_gen": fg_model_out,
        }

    # Exact 7B -> 13B/14B paired scaling contrasts when both scales are present!
    scaling_out = {}
    for s_tag, small_k, big_k in [("qwen_7b_to_14b", "qwen7", "qwen14"), ("olmo_7b_to_13b", "olmo7", "olmo13")]:
        if small_k in fc_vecs_cache and big_k in fc_vecs_cache:
            ps = fc_vecs_cache[small_k]["stack_clause_routed"]
            pb = fc_vecs_cache[big_k]["stack_clause_routed"]
            ang_s = run_meta["models"][small_k]["geom_audit"]["mean_clause_principal_angles_deg"]
            ang_b = run_meta["models"][big_k]["geom_audit"]["mean_clause_principal_angles_deg"]
            mean_ang_s = float(np.mean([v for lst in ang_s.values() for v in lst]))
            mean_ang_b = float(np.mean([v for lst in ang_b.values() for v in lst]))
            scaling_out[s_tag] = {
                "mean_principal_angle_small_deg": mean_ang_s,
                "mean_principal_angle_big_deg": mean_ang_b,
                "mean_principal_angle_delta_deg": mean_ang_b - mean_ang_s,
                "fc_joint_8way_delta": boot_diff_ci(pb["joint"], ps["joint"], W_fc),
                "fc_acc_C_delta": boot_diff_ci(pb["acc_c"], ps["acc_c"], W_fc),
                "fc_acc_P_delta": boot_diff_ci(pb["acc_p"], ps["acc_p"], W_fc),
                "fc_acc_L_delta": boot_diff_ci(pb["acc_l"], ps["acc_l"], W_fc),
                "fg_open_ex2_delta": boot_diff_ci(
                    fg_vecs_cache[big_k]["fg_comp_open"]["stack_clause_routed"]["exact_2of3"],
                    fg_vecs_cache[small_k]["fg_comp_open"]["stack_clause_routed"]["exact_2of3"],
                    W_fg,
                ),
                "fg_direct_ex3_delta": boot_diff_ci(
                    fg_vecs_cache[big_k]["fg_comp_direct"]["stack_clause_routed"]["exact_3of3"],
                    fg_vecs_cache[small_k]["fg_comp_direct"]["stack_clause_routed"]["exact_3of3"],
                    W_fg,
                ),
            }

    return {
        "experiment": "M2D-L20",
        "evidence_tier": "PRELIMINARY / EXPLORATORY",
        "bundle_lock_commit": lock.get("commit"),
        "execution_provenance": run_meta.get("provenance"),
        "cpu_living_clr_gate": g_clr,
        "models": per_model_out,
        "scaling_7b_to_13b_14b": scaling_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze M2D-L20 compositional multi-axis results deterministically.")
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    res = analyze_run(args.bundle_dir, args.raw_dir, allow_dirty=args.allow_dirty)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, sort_keys=True))
    print(f"[M2D-L20 analyze] Wrote deterministic summary to {args.out_json}", flush=True)
    print(f"  G_CLR verdict: {res['cpu_living_clr_gate']['verdict']}")
    for mk, mv in res["models"].items():
        j = mv["fc_arms"]["stack_clause_routed"]["joint_8way"]
        print(f"  {mk}: FC={mv['fc_verdict']} (joint8={j['val']:.2%} [{j['lo']:.2%}, {j['hi']:.2%}]), "
              f"FG_open={mv['free_gen']['fg_comp_open']['verdict']}, FG_dir={mv['free_gen']['fg_comp_direct']['verdict']}")


if __name__ == "__main__":
    main()
