"""Pure-physics 3D molecular calibration, non-degenerate correspondence controls,
paired-loss scale-invariant living CLR cavity (dK/dt != 0) vs 6 static/shadow controls,
and exact finite-sample Holm-6 inference for M3D-25 (speak3d01).

Zero neural networks. Zero test-set centering or scaling.
Formal companion: experiments/molecular_3d_reconstructed/lean/Speak3DClosure.lean
(9/9 Lean 4 theorems, 0 sorry, standard axioms only).
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import i0e, i1e

from .adapter import require
from .ring3d_physics import bernoulli_kl_upper_pvalue
from .stereo3d_physics import LAM_RIDGE, _rbf_kernel

DOSE_CLIP = 2.0
REL_FLOOR_EPS = 1e-4
ETA_RICH = 0.02
FLOW_HORIZON_T = 128.0
FLOW_STEPS_NOM = 256
FLOW_STEPS_REF = 512
N_PERM = 9999
N_BOOT = 9999
SEED_INFER = 20261225

# 3D-informed 4-channel living cavity (Blind_2D excluded from live cavity; Metric3D_2D_Ratio graph-distance dependency disclosed)
LIVING_CHANNELS_3D = (
    "Global_Spec3D",
    "Metric3D_2D_Ratio",
    "NormalBundle_Resolvent",
    "Chiral3D_Clifford",
)
ODD_CHANNELS = frozenset({"Chiral3D_Clifford"})
LOOCV_LAM_GRID = np.logspace(-4.0, 2.0, 61)


# ---------------------------------------------------------------------------
# 1. Exact Calibration-Only Normalization, Clipping & Non-Degenerate Controls
# ---------------------------------------------------------------------------

def calibrate_scalar_zero_intercept(
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    x_query: np.ndarray,
    *,
    lam: float = LAM_RIDGE,
    clip: float = DOSE_CLIP,
) -> Dict[str, object]:
    """Zero-intercept 1D scalar ridge calibrated STRICTLY on (x_cal, y_cal), RMS-normalized & clipped."""
    xc = np.asarray(x_cal, dtype=np.float64).ravel()
    yc = np.asarray(y_cal, dtype=np.float64).ravel()
    xq = np.asarray(x_query, dtype=np.float64).ravel()
    denom = float(np.dot(xc, xc)) + lam * float(len(xc))
    slope = float(np.dot(xc, yc) / max(denom, 1e-12))
    raw_cal = slope * xc
    c_rms = max(float(np.sqrt(np.mean(raw_cal * raw_cal))), 1e-12)
    raw_q = slope * xq
    norm_q = raw_q / c_rms
    clipped_q = np.clip(norm_q, -clip, clip)
    return {
        "slope": slope,
        "c_rms": c_rms,
        "raw_query": raw_q,
        "norm_query": norm_q,
        "dose": clipped_q,
        "clip_frac_all": float(np.mean(np.abs(norm_q) > clip)),
        "clip_frac_neg": float(np.mean(np.abs(norm_q[0::2]) > clip)),
        "clip_frac_pos": float(np.mean(np.abs(norm_q[1::2]) > clip)),
    }


def calibrate_linear_ridge(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_query: np.ndarray,
    *,
    lam: float = LAM_RIDGE,
    clip: float = DOSE_CLIP,
    center: bool = True,
) -> Dict[str, object]:
    """Calibration-only standardized linear ridge -> RMS-normalized & clipped scalar dose.

    Set `center=False` for reflection-odd channels (`Chiral3D_Clifford`) so exact mirror
    antisymmetry f(-x) = -f(x) is preserved bit-for-bit!
    """
    Xc = np.asarray(X_cal, dtype=np.float64)
    yc = np.asarray(y_cal, dtype=np.float64).ravel()
    Xq = np.asarray(X_query, dtype=np.float64)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
        Xq = Xq[:, None]

    if center:
        mu = Xc.mean(axis=0)
        sd = Xc.std(axis=0)
    else:
        mu = np.zeros(Xc.shape[1], dtype=np.float64)
        sd = np.sqrt(np.mean(Xc * Xc, axis=0))
    keep = sd > 1e-12
    if not np.any(keep):
        z = np.zeros(Xq.shape[0], dtype=np.float64)
        return {
            "raw_query": z,
            "norm_query": z,
            "dose": z,
            "c_rms": 1.0,
            "clip_frac_all": 0.0,
            "clip_frac_neg": 0.0,
            "clip_frac_pos": 0.0,
            "n_active_dims": 0,
        }

    Zc = (Xc[:, keep] - mu[keep]) / sd[keep]
    Zq = (Xq[:, keep] - mu[keep]) / sd[keep]
    n, d = Zc.shape
    cov = (Zc.T @ Zc) / float(n) + lam * np.eye(d, dtype=np.float64)
    rhs = (Zc.T @ yc) / float(n)
    w = np.linalg.solve(cov, rhs)
    raw_cal = Zc @ w
    c_rms = max(float(np.sqrt(np.mean(raw_cal * raw_cal))), 1e-12)
    raw_q = Zq @ w
    norm_q = raw_q / c_rms
    clipped_q = np.clip(norm_q, -clip, clip)
    return {
        "raw_query": raw_q,
        "norm_query": norm_q,
        "dose": clipped_q,
        "c_rms": c_rms,
        "clip_frac_all": float(np.mean(np.abs(norm_q) > clip)),
        "clip_frac_neg": float(np.mean(np.abs(norm_q[0::2]) > clip)),
        "clip_frac_pos": float(np.mean(np.abs(norm_q[1::2]) > clip)),
        "n_active_dims": int(np.sum(keep)),
    }


def _seed_from_tag(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")


def make_molecule_reassignments(
    doses: np.ndarray,
    *,
    tag: str,
    n_replicates: int = 4,
    cell_ids_per_pair: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Non-degenerate correspondence controls: independently permute molecule-level doses
    across all 2*N molecules (within ring cell if provided), preserving the exact marginal
    dose distribution while breaking partner pairing and true orientation!
    """
    d = np.asarray(doses, dtype=np.float64).ravel()
    require(len(d) % 2 == 0, "Expected even molecule count (2*N pairs)")
    n_pairs = len(d) // 2
    out: List[np.ndarray] = []
    for rep in range(n_replicates):
        rng = np.random.default_rng(_seed_from_tag(f"M3D-25:reassign:{tag}:{rep}"))
        perm_d = d.copy()
        if cell_ids_per_pair is not None:
            mol_cells = np.repeat(np.asarray(cell_ids_per_pair, dtype=np.int32), 2)
            for cid in np.unique(mol_cells):
                idx = np.where(mol_cells == cid)[0]
                perm_d[idx] = d[rng.permutation(idx)]
        else:
            perm_d = d[rng.permutation(len(d))]
        out.append(perm_d)
    return out


def make_sign_only_and_mag_shuf(doses: np.ndarray, *, tag: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (sign_only, mag_shuf_within_sign) separating binary sign from continuous magnitude."""
    d = np.asarray(doses, dtype=np.float64).ravel()
    sgn = np.sign(d)
    rng = np.random.default_rng(_seed_from_tag(f"M3D-25:magshuf:{tag}"))
    mag_shuf = d.copy()
    for val in (-1.0, 1.0):
        idx = np.where(sgn == val)[0]
        if len(idx) > 1:
            mags = np.abs(d[idx])
            mag_shuf[idx] = val * mags[rng.permutation(len(idx))]
    return sgn, mag_shuf


# ---------------------------------------------------------------------------
# 2. Secondary Ladder: Paired-Loss Scale-Invariant Living CLR Cavity (dK/dt != 0)
#    vs 6 Matched Static / Shadow / Shuffled Controls
# ---------------------------------------------------------------------------

def build_channel_kernel_pair(
    X_cal: np.ndarray,
    X_test: np.ndarray,
    *,
    is_odd: bool,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build calibration-only PSD Gram matrices (K_cal, K_test) + calibration channel variance.

    - Reflection-odd channels (`Chiral3D_Clifford`): exact odd linear normalized dot-product
      kernel `K(x, z) = (x . z) / scale^2` preserving exact reflection antisymmetry `K(-x, z) = -K(x, z)`.
    - Reflection-even scalar channel (`NormalBundle_Resolvent`, dim=1): exact linear normalized
      kernel `K(x, z) = (x * z) / rms^2` (transferable zero-recal sign & magnitude across alkenes and rings!).
    - Multi-dimensional reflection-even channels (`Global_Spec3D`, `Metric3D_2D_Ratio`):
      median-bandwidth RBF kernel standardized strictly on calibration set.
    """
    Xc = np.asarray(X_cal, dtype=np.float64)
    Xt = np.asarray(X_test, dtype=np.float64)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
        Xt = Xt[:, None]

    if is_odd:
        rms = np.sqrt(np.mean(Xc * Xc, axis=0))
        keep = rms > 1e-12
        if not np.any(keep):
            return np.zeros((len(Xc), len(Xc))), np.zeros((len(Xt), len(Xc))), 0.0
        Zc = Xc[:, keep] / rms[keep]
        Zt = Xt[:, keep] / rms[keep]
        d = float(Zc.shape[1])
        Kc = (Zc @ Zc.T) / d
        Kt = (Zt @ Zc.T) / d
        var = float(np.mean(np.diag(Kc)))
        return 0.5 * (Kc + Kc.T), Kt, var

    if Xc.shape[1] == 1:
        rms = float(np.sqrt(np.mean(Xc * Xc)))
        if rms <= 1e-12:
            return np.zeros((len(Xc), len(Xc))), np.zeros((len(Xt), len(Xc))), 0.0
        zc = Xc[:, 0] / rms
        zt = Xt[:, 0] / rms
        Kc = np.outer(zc, zc)
        Kt = np.outer(zt, zc)
        return 0.5 * (Kc + Kc.T), Kt, float(np.var(zc))

    mu = Xc.mean(axis=0)
    sd = Xc.std(axis=0)
    keep = sd > 1e-12
    if not np.any(keep):
        return np.zeros((len(Xc), len(Xc))), np.zeros((len(Xt), len(Xc))), 0.0
    Zc = (Xc[:, keep] - mu[keep]) / sd[keep]
    Zt = (Xt[:, keep] - mu[keep]) / sd[keep]
    diff_c = Zc[:, None, :] - Zc[None, :, :]
    sq_c = np.sum(diff_c * diff_c, axis=-1)
    iu = np.triu_indices(len(Zc), k=1)
    med = float(np.median(sq_c[iu]))
    bw = max(med, 1e-6)
    Kc = np.exp(-sq_c / (2.0 * bw))
    diff_t = Zt[:, None, :] - Zc[None, :, :]
    sq_t = np.sum(diff_t * diff_t, axis=-1)
    Kt = np.exp(-sq_t / (2.0 * bw))
    return 0.5 * (Kc + Kc.T), Kt, float(np.var(Zc))


def _clr_mobility(x: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Bessel-ratio alignment-coupled CLR mobility m(x) = x * I_1(beta*x) / I_0(beta*x) > 0."""
    bx = np.maximum(beta * x, 1e-12)
    return x * (i1e(bx) / np.maximum(i0e(bx), 1e-30))


def paired_press_capital_and_grad(
    K_list: Sequence[np.ndarray],
    y_cal: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    *,
    L_ref: Optional[float] = None,
    eps_rel: float = REL_FLOOR_EPS,
    eta_rich: float = ETA_RICH,
) -> Tuple[float, float, np.ndarray, np.ndarray, float]:
    """Exact leave-one-pair-out paired contrast loss L_pair = (1/G) sum_g (1 - (f_hat(pos) - f_hat(neg))/2)^2
    and its exact analytic gradient via projected block-Schur deletion (zero intercept offset leakage!).

    Assumes interleaved pair layout: pair g consists of indices (2g = neg [y=-1], 2g+1 = pos [y=+1]).
    """
    N = len(y_cal)
    require(N % 2 == 0, "Paired calibration requires interleaved 2*G molecules")
    G = N // 2
    M = len(K_list)
    A = float(x[0]) * np.eye(N, dtype=np.float64)
    for c in range(M):
        A += float(a[c + 1] * x[c + 1]) * K_list[c]
    A = 0.5 * (A + A.T)
    try:
        L_ch = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return float("-inf"), float("inf"), np.zeros(M + 1), np.zeros(M + 1), float("inf")

    Q = np.linalg.solve(L_ch.T, np.linalg.solve(L_ch, np.eye(N, dtype=np.float64)))
    q1 = np.sum(Q, axis=1)
    s1 = float(np.sum(q1))
    P = Q - np.outer(q1, q1) / s1
    P = 0.5 * (P + P.T)
    py = P @ y_cal

    i0 = np.arange(0, N, 2)
    i1 = np.arange(1, N, 2)
    p00 = P[i0, i0]
    p11 = P[i1, i1]
    p01 = P[i0, i1]
    det = p00 * p11 - p01 * p01
    tr = p00 + p11
    disc = np.sqrt(np.maximum((p00 - p11) ** 2 + 4.0 * p01 * p01, 0.0))
    lam_min = 0.5 * (tr - disc)
    lam_max = 0.5 * (tr + disc)
    if float(np.min(lam_min)) <= 0.0 or float(np.min(det)) <= 0.0:
        return float("-inf"), float("inf"), np.zeros(M + 1), np.zeros(M + 1), float("inf")
    max_cond = float(np.max(lam_max / lam_min))

    inv_det = 1.0 / det
    inv00 = p11 * inv_det
    inv11 = p00 * inv_det
    inv01 = -p01 * inv_det

    # Deleted-pair residual vector e = P_gg^{-1} (P y)_g; paired contrast error d_g = (e1 - e0) / 2
    e0 = inv00 * py[i0] + inv01 * py[i1]
    e1 = inv01 * py[i0] + inv11 * py[i1]
    d_pair = 0.5 * (e1 - e0)
    L_pair = float(np.mean(d_pair * d_pair))

    # Exact chain rule: dL_pair/de0 = -d_pair / G, dL_pair/de1 = +d_pair / G
    # Since e_g = P_gg^{-1} (Py)_g and dP = -P dA P:
    #   de_g = -P_gg^{-1} (dP_gg e_g) + P_gg^{-1} (dP y)_g
    # Let u_g = P_gg^{-1} g_e where g_e = [-d_pair/G, +d_pair/G].
    # Then dL = u_g^T (dP y)_g - u_g^T (dP_gg e_g) = tr(S_L dA),
    # with S_L = P H_blk P - (P u py^T + py (P u)^T)/... wait: exact symmetric matrix!
    # Derive carefully:
    #   d(u^T P y) = -u^T P dA P y = -tr( (P y (P u)^T) dA ) -> sym: -0.5 * (py (Pu)^T + (Pu) py^T) * 2
    #   Wait: d(u^T P y) = -(P u)^T dA (P y) = -tr( [(P y)(P u)^T] dA )
    #   and -u_g^T dP_gg e_g = +u_g^T (P dA P)_gg e_g = +tr( [P (u_g e_g^T) P] dA ).
    #   Since dA is symmetric, symmetrizing gives:
    #     S_L = 0.5 * P (H + H^T) P - 0.5 * ((P u) py^T + py (P u)^T), where H_gg = u_g e_g^T!
    ge0 = -d_pair / float(G)
    ge1 = +d_pair / float(G)
    u0 = inv00 * ge0 + inv01 * ge1
    u1 = inv01 * ge0 + inv11 * ge1

    u_full = np.zeros(N, dtype=np.float64)
    u_full[i0] = u0
    u_full[i1] = u1

    h00 = u0 * e0
    h11 = u1 * e1
    h01 = 0.5 * (u0 * e1 + e0 * u1)

    PH = np.empty((N, N), dtype=np.float64)
    P_i0 = P[:, i0]
    P_i1 = P[:, i1]
    PH[:, i0] = P_i0 * h00[None, :] + P_i1 * h01[None, :]
    PH[:, i1] = P_i0 * h01[None, :] + P_i1 * h11[None, :]
    PHP = PH @ P

    Pu = P @ u_full
    term_y = 0.5 * (np.outer(Pu, py) + np.outer(py, Pu))
    S_L = PHP - term_y

    dL_dx = np.zeros(M + 1, dtype=np.float64)
    dL_dx[0] = float(a[0]) * float(np.trace(S_L))
    for c in range(M):
        dL_dx[c + 1] = float(a[c + 1]) * float(np.sum(S_L * K_list[c]))

    Lref = float(L_pair) if L_ref is None else float(L_ref)
    F_pred = -0.5 * math.log((L_pair + eps_rel * Lref) / Lref)
    pref = -0.5 / (L_pair + eps_rel * Lref)
    c_pred = pref * (dL_dx / a)
    c_rich = (eta_rich / x) if eta_rich > 0.0 else np.zeros(M + 1, dtype=np.float64)
    c_total = c_pred + c_rich
    F_total = F_pred + (eta_rich * float(np.sum(a * np.log(x))) if eta_rich > 0.0 else 0.0)
    return F_total, L_pair, c_total, c_pred, max_cond


def integrate_paired_living_clr(
    K_list: Sequence[np.ndarray],
    y_cal: np.ndarray,
    *,
    horizon: float = FLOW_HORIZON_T,
    n_steps: int = FLOW_STEPS_NOM,
    eta_rich: float = ETA_RICH,
    eps_rel: float = REL_FLOOR_EPS,
    freeze_initial_pred_grad: bool = False,
) -> Dict[str, object]:
    """Conserved-budget midpoint ODE integrator for scale-invariant paired-loss living CLR (dK/dt != 0)."""
    M = len(K_list)
    a = np.concatenate([[1.0], np.full(M, 1.0 / float(M), dtype=np.float64)])
    x = np.ones(M + 1, dtype=np.float64)  # conserved budget sum(a * x) = 2.0
    budget0 = float(np.dot(a, x))

    F0, L0, c0, c_pred0, cond0 = paired_press_capital_and_grad(
        K_list, y_cal, x, a, L_ref=None, eps_rel=eps_rel, eta_rich=eta_rich
    )
    L_ref = max(float(L0), 1e-12)
    dt = float(horizon) / float(n_steps)

    def _velocity(xv: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        Fv, Lv, c_tot, c_pr, cond = paired_press_capital_and_grad(
            K_list, y_cal, xv, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
        )
        if freeze_initial_pred_grad:
            c_eff = c_pred0 + (eta_rich / xv)
        else:
            c_eff = c_tot
        m = _clr_mobility(xv)
        am = a * m
        mu = float(np.dot(am, c_eff) / np.sum(am))
        v = m * (c_eff - mu)
        return v, Fv, Lv, cond

    max_cond = cond0
    min_amp = float(np.min(x))
    max_budget_err = 0.0
    F_curr, L_curr = F0, L0

    for _ in range(n_steps):
        v1, F1, L1, c1 = _velocity(x)
        max_cond = max(max_cond, c1)
        # Adaptive substep halving if midpoint leaves positive orthant
        step_dt = dt
        x_next = None
        for _ in range(12):
            x_mid = x + 0.5 * step_dt * v1
            if np.all(x_mid > 1e-10):
                v_mid, _, _, c2 = _velocity(x_mid)
                cand = x + step_dt * v_mid
                if np.all(cand > 1e-10):
                    max_cond = max(max_cond, c2)
                    x_next = cand
                    break
            step_dt *= 0.5
        require(x_next is not None, "Living CLR midpoint step failed positivity guard")
        x = x_next
        min_amp = min(min_amp, float(np.min(x)))
        max_budget_err = max(max_budget_err, abs(float(np.dot(a, x)) - budget0))

    F_end, L_end, _, _, cond_end = paired_press_capital_and_grad(
        K_list, y_cal, x, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
    )
    max_cond = max(max_cond, cond_end)
    w_ch = (a[1:] * x[1:]) / float(np.sum(a[1:] * x[1:]))
    return {
        "x_final": x,
        "a": a,
        "weights_simplex": w_ch,
        "lam_eff": float(x[0] / np.sum(a[1:] * x[1:])),
        "L_init": float(L0),
        "L_final": float(L_end),
        "F_init": float(F0),
        "F_final": float(F_end),
        "min_amp": min_amp,
        "max_budget_err": max_budget_err,
        "max_cond": max_cond,
    }


def predict_cavity_readout(
    K_cal_list: Sequence[np.ndarray],
    K_test_list: Sequence[np.ndarray],
    y_cal: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    *,
    clip: float = DOSE_CLIP,
) -> Dict[str, object]:
    """Predict held-out molecules from frozen calibration-learned cavity state x (NEVER uses test partner!)."""
    N = len(y_cal)
    M = len(K_cal_list)
    A = float(x[0]) * np.eye(N, dtype=np.float64)
    K_cal_comb = np.zeros((N, N), dtype=np.float64)
    K_test_comb = np.zeros((K_test_list[0].shape[0], N), dtype=np.float64)
    for c in range(M):
        w = float(a[c + 1] * x[c + 1])
        A += w * K_cal_list[c]
        K_cal_comb += w * K_cal_list[c]
        K_test_comb += w * K_test_list[c]
    A = 0.5 * (A + A.T)
    L_ch = np.linalg.cholesky(A)
    q_y = np.linalg.solve(L_ch.T, np.linalg.solve(L_ch, y_cal))
    q_1 = np.linalg.solve(L_ch.T, np.linalg.solve(L_ch, np.ones(N, dtype=np.float64)))
    b = float(np.sum(q_y) / np.sum(q_1))
    alpha = q_y - b * q_1

    pred_cal = b + K_cal_comb @ alpha
    pred_test = b + K_test_comb @ alpha
    c_rms = max(float(np.sqrt(np.mean(pred_cal * pred_cal))), 1e-12)
    norm_test = pred_test / c_rms
    dose = np.clip(norm_test, -clip, clip)
    return {
        "pred_test": pred_test,
        "norm_test": norm_test,
        "dose": dose,
        "c_rms": c_rms,
    }


def fit_living_vs_static_suite(
    bundle: Dict[str, np.ndarray],
    cal_prefix: str,
    test_prefix: str,
    direct_channel: str,
    *,
    tag: str,
    compute_test_metrics: bool = False,
) -> Dict[str, object]:
    """Fit living paired-loss scale-invariant CLR cavity + all matched static/shadow/shuffled comparators.

    When `compute_test_metrics=False` (used during outcome-blind dose export), held-out test labels
    `{test_prefix}__y` are NEVER read and zero held-out performance metrics are computed.
    """
    y_cal = bundle[f"{cal_prefix}__y"].astype(np.float64)
    y_test = bundle[f"{test_prefix}__y"].astype(np.float64) if compute_test_metrics else None

    K_cal_list: List[np.ndarray] = []
    K_test_list: List[np.ndarray] = []
    cal_vars: Dict[str, float] = {}
    for ch in LIVING_CHANNELS_3D:
        Kc, Kt, v = build_channel_kernel_pair(
            bundle[f"{cal_prefix}__{ch}"],
            bundle[f"{test_prefix}__{ch}"],
            is_odd=(ch in ODD_CHANNELS),
        )
        K_cal_list.append(Kc)
        K_test_list.append(Kt)
        cal_vars[ch] = v

    M = len(LIVING_CHANNELS_3D)
    a = np.concatenate([[1.0], np.full(M, 1.0 / float(M), dtype=np.float64)])

    # 1. Living paired-loss scale-invariant CLR (nominal 256 + refined 512 certification!)
    live_nom = integrate_paired_living_clr(K_cal_list, y_cal, n_steps=FLOW_STEPS_NOM)
    live_ref = integrate_paired_living_clr(K_cal_list, y_cal, n_steps=FLOW_STEPS_REF)
    refine_dx = float(np.max(np.abs(live_nom["x_final"] - live_ref["x_final"])))
    refine_dF = abs(float(live_nom["F_final"] - live_ref["F_final"]))

    # 2. Static uniform (exact initial state x = ones, dK/dt = 0)
    x_unif = np.ones(M + 1, dtype=np.float64)

    # 3a. Static live-lambda-matched (uniform channels matching living_clr's exact realized shrinkage ratio!)
    live_ch_sum = float(np.sum(a[1:] * live_nom["x_final"][1:]))
    x_live_lam_matched = np.concatenate([[live_nom["x_final"][0]], np.full(M, live_ch_sum, dtype=np.float64)])

    # 3b. Static LOOCV-uniform (uniform channels, calibration-optimal lambda on paired PRESS)
    best_gm = None
    for lam in LOOCV_LAM_GRID:
        x_try = np.concatenate([[2.0 * lam / (1.0 + lam)], np.full(M, 2.0 / (1.0 + lam), dtype=np.float64)])
        _, L_try, _, _, _ = paired_press_capital_and_grad(K_cal_list, y_cal, x_try, a, eta_rich=0.0)
        if best_gm is None or L_try < best_gm[0]:
            best_gm = (L_try, x_try, float(lam))
    x_loocv_unif = best_gm[1]

    # 4. Static KTA (nonnegative kernel-target alignment on paired targets y_cal, matching living shrinkage)
    yy = np.outer(y_cal, y_cal)
    kta_raw = []
    for Kc in K_cal_list:
        num = float(np.sum(Kc * yy))
        den = max(float(np.linalg.norm(Kc, "fro") * np.linalg.norm(yy, "fro")), 1e-12)
        kta_raw.append(max(num / den, 1e-6))
    kta_w = np.array(kta_raw, dtype=np.float64)
    kta_w = kta_w / np.sum(kta_w)
    x_kta = np.concatenate([[live_nom["x_final"][0]], (live_ch_sum * kta_w) / a[1:]])

    # 5. Shadow initial predictive gradient (frozen initial c_pred0 + identical live richness barrier)
    shadow_res = integrate_paired_living_clr(
        K_cal_list, y_cal, n_steps=FLOW_STEPS_NOM, freeze_initial_pred_grad=True
    )

    # 6. Direct single channel (100% weight on direct_channel, regularization tuned on LOOCV)
    d_idx = LIVING_CHANNELS_3D.index(direct_channel)
    best_dir = None
    for lam in LOOCV_LAM_GRID:
        x_d = np.full(M + 1, 1e-9, dtype=np.float64)
        x_d[0] = 2.0 * lam / (1.0 + lam)
        x_d[d_idx + 1] = (2.0 / (1.0 + lam)) / a[d_idx + 1]
        _, L_d, _, _, _ = paired_press_capital_and_grad(K_cal_list, y_cal, x_d, a, eta_rich=0.0)
        if best_dir is None or L_d < best_dir[0]:
            best_dir = (L_d, x_d)
    x_direct = best_dir[1]

    # 7. Negative controls: shuffled calibration labels + permuted final live weights
    rng_shuf = np.random.default_rng(_seed_from_tag(f"M3D-25:clr_shuf:{tag}"))
    flips = rng_shuf.choice(np.array([-1.0, 1.0]), size=len(y_cal) // 2)
    y_shuf = y_cal * np.repeat(flips, 2)
    shuf_res = integrate_paired_living_clr(K_cal_list, y_shuf, n_steps=FLOW_STEPS_NOM)

    x_perm = live_nom["x_final"].copy()
    x_perm[1:] = np.roll(x_perm[1:], 1)

    arms_x = {
        "living_clr": (live_nom["x_final"], y_cal),
        "static_uniform": (x_unif, y_cal),
        "static_live_lambda_matched": (x_live_lam_matched, y_cal),
        "static_loocv_uniform": (x_loocv_unif, y_cal),
        "kta_static": (x_kta, y_cal),
        "shadow_initial_gradient": (shadow_res["x_final"], y_cal),
        "direct_single_channel": (x_direct, y_cal),
        "shuffled_cal": (shuf_res["x_final"], y_shuf),
        "permuted_final_weights": (x_perm, y_cal),
    }

    arm_outputs: Dict[str, dict] = {}
    for name, (xv, y_fit) in arms_x.items():
        pr = predict_cavity_readout(K_cal_list, K_test_list, y_fit, xv, a)
        w_simp = (a[1:] * xv[1:]) / float(np.sum(a[1:] * xv[1:]))
        entry: Dict[str, object] = {
            "weights_simplex": [float(v) for v in w_simp],
            "x_state": [float(v) for v in xv],
            "lam_eff": float(xv[0] / np.sum(a[1:] * xv[1:])),
            "dose": pr["dose"],
            "pred_test": pr["pred_test"],
        }
        if compute_test_metrics and y_test is not None:
            p_neg = pr["pred_test"][0::2]
            p_pos = pr["pred_test"][1::2]
            entry["test_mse"] = float(np.mean((pr["pred_test"] - y_test) ** 2))
            entry["test_l_pair"] = float(np.mean((1.0 - 0.5 * (p_pos - p_neg)) ** 2))
            entry["test_ind_acc"] = float(0.5 * (np.mean(p_neg < 0.0) + np.mean(p_pos > 0.0)))
            entry["test_pair_acc"] = float(np.mean(p_pos > p_neg))
        arm_outputs[name] = entry

    # Disagreement diagnostics (living_clr vs static_uniform & direct_single_channel)
    d_live = arm_outputs["living_clr"]["dose"]
    d_unif = arm_outputs["static_uniform"]["dose"]
    d_dir = arm_outputs["direct_single_channel"]["dose"]
    return {
        "channels": list(LIVING_CHANNELS_3D),
        "direct_channel": direct_channel,
        "cal_channel_variances": cal_vars,
        "live_cert": {
            "L_init": live_nom["L_init"],
            "L_final": live_nom["L_final"],
            "F_init": live_nom["F_init"],
            "F_final": live_nom["F_final"],
            "min_amp": live_nom["min_amp"],
            "max_budget_err": live_nom["max_budget_err"],
            "max_cond": live_nom["max_cond"],
            "refine_dx_inf": refine_dx,
            "refine_dF": refine_dF,
        },
        "disagreement": {
            "sign_disagree_vs_unif": float(np.mean(np.sign(d_live) != np.sign(d_unif))),
            "mean_abs_dose_diff_vs_unif": float(np.mean(np.abs(d_live - d_unif))),
            "sign_disagree_vs_direct": float(np.mean(np.sign(d_live) != np.sign(d_dir))),
            "mean_abs_dose_diff_vs_direct": float(np.mean(np.abs(d_live - d_dir))),
        },
        "arms": arm_outputs,
    }


# ---------------------------------------------------------------------------
# 3. Exact Finite-Sample Inference (Component Bernoulli-KL, Sign-Flip, Bootstrap, Holm-6)
# ---------------------------------------------------------------------------

def component_sign_flip_pvalue(diffs: np.ndarray, *, tag: str, n_perm: int = N_PERM) -> float:
    """One-sided paired component sign-flip permutation p-value (9,999 draws + 1 correction)."""
    d = np.asarray(diffs, dtype=np.float64).ravel()
    obs = float(np.mean(d))
    if obs <= 0.0:
        return 1.0
    rng = np.random.default_rng(_seed_from_tag(f"M3D-25:perm:{tag}"))
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, len(d)))
    perm_means = (signs @ d) / float(len(d))
    ge = int(np.sum(perm_means >= obs - 1e-15))
    return float((ge + 1) / (n_perm + 1))


def component_bootstrap_ci(vals: np.ndarray, *, tag: str, n_boot: int = N_BOOT) -> Tuple[float, float, float]:
    """9,999-draw component-cluster percentile 95% CI returning (mean, lo, hi)."""
    v = np.asarray(vals, dtype=np.float64).ravel()
    n = len(v)
    rng = np.random.default_rng(_seed_from_tag(f"M3D-25:boot:{tag}"))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(v)), float(lo), float(hi)


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Exact step-down Holm-Bonferroni preserving full m = len(pvals) slots."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return {k: adj[k] for k in pvals}


def binary_free_gen_pair_scores(neg_labels: Sequence[str], pos_labels: Sequence[str]) -> Dict[str, np.ndarray]:
    """Exact binary free-generation per-pair vectors matching Speak3DClosure.lean Thms 7 & 8."""
    require(len(neg_labels) == len(pos_labels), "Length mismatch between neg and pos labels")
    val_map = {"negative": -1.0, "positive": 1.0, "none": 0.0, "conflict": 0.0}
    z_neg = np.array([val_map[s] for s in neg_labels], dtype=np.float64)
    z_pos = np.array([val_map[s] for s in pos_labels], dtype=np.float64)
    pair_disc = 0.5 + 0.25 * (z_pos - z_neg)
    exact_acc = 0.5 * ((z_neg == -1.0).astype(np.float64) + (z_pos == 1.0).astype(np.float64))
    parsed_cov = 0.5 * ((z_neg != 0.0).astype(np.float64) + (z_pos != 0.0).astype(np.float64))
    both_correct = ((z_neg == -1.0) & (z_pos == 1.0)).astype(np.float64)
    neg_parsed = (z_neg != 0.0).astype(np.float64)
    pos_parsed = (z_pos != 0.0).astype(np.float64)
    neg_conflict = np.array([1.0 if s == "conflict" else 0.0 for s in neg_labels], dtype=np.float64)
    pos_conflict = np.array([1.0 if s == "conflict" else 0.0 for s in pos_labels], dtype=np.float64)
    return {
        "pair_disc": pair_disc,
        "exact_acc": exact_acc,
        "parsed_cov": parsed_cov,
        "both_correct": both_correct,
        "neg_parsed": neg_parsed,
        "pos_parsed": pos_parsed,
        "neg_conflict": neg_conflict,
        "pos_conflict": pos_conflict,
    }


def compute_all_molecular_doses(
    bundle: Dict[str, np.ndarray],
    *,
    compute_test_metrics: bool = False,
) -> Dict[str, object]:
    """Compute ALL locked calibration-only molecular doses & living-vs-static ladders cleanly."""
    # --- Ring cohort: A_cal -> B_test (ZERO ring labels ever seen!) ---
    y_A = bundle["A_cal__y"]
    nb_ring = calibrate_scalar_zero_intercept(
        bundle["A_cal__NormalBundle_Resolvent"], y_A, bundle["B_test__NormalBundle_Resolvent"]
    )
    lp_ring = calibrate_scalar_zero_intercept(
        bundle["A_cal__local_plane_angle_baseline"], y_A, bundle["B_test__local_plane_angle_baseline"]
    )
    mr_ring = calibrate_linear_ridge(bundle["A_cal__Metric3D_2D_Ratio"], y_A, bundle["B_test__Metric3D_2D_Ratio"])
    b2d_ring = calibrate_linear_ridge(bundle["A_cal__Blind_2D"], y_A, bundle["B_test__Blind_2D"])
    # Enforce exact 0 partner diff check on blind_2d_topo
    b2d_r_diff = float(np.max(np.abs(b2d_ring["dose"][0::2] - b2d_ring["dose"][1::2])))
    require(b2d_r_diff <= 1e-12, f"Ring blind_2d_topo partner diff > 1e-12: {b2d_r_diff}")

    ring_living = fit_living_vs_static_suite(
        bundle, "A_cal", "B_test", "NormalBundle_Resolvent", tag="ring", compute_test_metrics=compute_test_metrics
    )
    ring_sign, ring_mag_shuf = make_sign_only_and_mag_shuf(nb_ring["dose"], tag="ring")
    ring_reassign = make_molecule_reassignments(
        nb_ring["dose"], tag="ring", n_replicates=4, cell_ids_per_pair=bundle["B_test__cell_id"]
    )

    ring_doses = {
        "nb_live": nb_ring["dose"],
        "nb_swap": -nb_ring["dose"],
        "living_clr": ring_living["arms"]["living_clr"]["dose"],
        "static_uniform": ring_living["arms"]["static_uniform"]["dose"],
        "static_live_lambda_matched": ring_living["arms"]["static_live_lambda_matched"]["dose"],
        "static_loocv_uniform": ring_living["arms"]["static_loocv_uniform"]["dose"],
        "kta_static": ring_living["arms"]["kta_static"]["dose"],
        "shadow_initial_gradient": ring_living["arms"]["shadow_initial_gradient"]["dose"],
        "direct_single_channel": ring_living["arms"]["direct_single_channel"]["dose"],
        "shuffled_cal": ring_living["arms"]["shuffled_cal"]["dose"],
        "permuted_final_weights": ring_living["arms"]["permuted_final_weights"]["dose"],
        "local_plane": lp_ring["dose"],
        "sign_only": ring_sign,
        "mag_shuf": ring_mag_shuf,
        "metric_ratio": mr_ring["dose"],
        "blind_2d": b2d_ring["dose"],
        **{f"reassign_{i}": ring_reassign[i] for i in range(4)},
    }

    # --- Chiral cohort: C_cal -> C_test (indep + exact mirror!) ---
    y_C = bundle["C_cal__y"]
    ch_ind = calibrate_linear_ridge(
        bundle["C_cal__Chiral3D_Clifford"], y_C, bundle["C_test__Chiral3D_Clifford"], center=False
    )
    ch_mir = calibrate_linear_ridge(
        bundle["C_cal__Chiral3D_Clifford"], y_C, bundle["C_test_mirror__Chiral3D_Clifford"], center=False
    )
    b2d_ch_ind = calibrate_linear_ridge(bundle["C_cal__Blind_2D"], y_C, bundle["C_test__Blind_2D"])
    b2d_ch_mir = calibrate_linear_ridge(bundle["C_cal__Blind_2D"], y_C, bundle["C_test_mirror__Blind_2D"])
    e3_ch_ind = calibrate_linear_ridge(bundle["C_cal__Global_Spec3D"], y_C, bundle["C_test__Global_Spec3D"])
    e3_ch_mir = calibrate_linear_ridge(bundle["C_cal__Global_Spec3D"], y_C, bundle["C_test_mirror__Global_Spec3D"])

    # Exact symmetry verification on C_test_mirror!
    mir_e3_diff = float(np.max(np.abs(e3_ch_mir["dose"][0::2] - e3_ch_mir["dose"][1::2])))
    mir_b2d_diff = float(np.max(np.abs(b2d_ch_mir["dose"][0::2] - b2d_ch_mir["dose"][1::2])))
    mir_ch_odd = float(np.max(np.abs(ch_mir["dose"][0::2] + ch_mir["dose"][1::2])))
    require(mir_e3_diff <= 1e-12, f"Chiral mirror E(3) dose diff > 1e-12: {mir_e3_diff}")
    require(mir_b2d_diff <= 1e-12, f"Chiral mirror Blind_2D dose diff > 1e-12: {mir_b2d_diff}")
    require(mir_ch_odd <= 1e-12, f"Chiral mirror odd dose residual > 1e-12: {mir_ch_odd}")

    chiral_living = fit_living_vs_static_suite(
        bundle, "C_cal", "C_test", "Chiral3D_Clifford", tag="chiral", compute_test_metrics=compute_test_metrics
    )
    ch_sign, ch_mag_shuf = make_sign_only_and_mag_shuf(ch_ind["dose"], tag="chiral")
    ch_reassign = make_molecule_reassignments(ch_ind["dose"], tag="chiral", n_replicates=4)

    chiral_ind_doses = {
        "chiral_live": ch_ind["dose"],
        "chiral_swap": -ch_ind["dose"],
        "living_clr": chiral_living["arms"]["living_clr"]["dose"],
        "static_uniform": chiral_living["arms"]["static_uniform"]["dose"],
        "static_live_lambda_matched": chiral_living["arms"]["static_live_lambda_matched"]["dose"],
        "static_loocv_uniform": chiral_living["arms"]["static_loocv_uniform"]["dose"],
        "kta_static": chiral_living["arms"]["kta_static"]["dose"],
        "shadow_initial_gradient": chiral_living["arms"]["shadow_initial_gradient"]["dose"],
        "direct_single_channel": chiral_living["arms"]["direct_single_channel"]["dose"],
        "shuffled_cal": chiral_living["arms"]["shuffled_cal"]["dose"],
        "permuted_final_weights": chiral_living["arms"]["permuted_final_weights"]["dose"],
        "sign_only": ch_sign,
        "mag_shuf": ch_mag_shuf,
        "e3_mirror_blind": e3_ch_ind["dose"],
        "blind_2d": b2d_ch_ind["dose"],
        **{f"reassign_{i}": ch_reassign[i] for i in range(4)},
    }
    chiral_mir_doses = {
        "chiral_live": ch_mir["dose"],
        "e3_mirror_blind": e3_ch_mir["dose"],
        "blind_2d": b2d_ch_mir["dose"],
    }

    return {
        "ring_doses": ring_doses,
        "chiral_ind_doses": chiral_ind_doses,
        "chiral_mir_doses": chiral_mir_doses,
        "ring_cal_meta": {k: nb_ring[k] for k in ("slope", "c_rms", "clip_frac_all", "clip_frac_neg", "clip_frac_pos")},
        "chiral_cal_meta": {k: ch_ind[k] for k in ("c_rms", "clip_frac_all", "clip_frac_neg", "clip_frac_pos", "n_active_dims")},
        "ring_living": ring_living,
        "chiral_living": chiral_living,
        "symmetry_checks": {
            "ring_b2d_partner_diff": b2d_r_diff,
            "chiral_mir_e3_diff": mir_e3_diff,
            "chiral_mir_b2d_diff": mir_b2d_diff,
            "chiral_mir_odd_resid": mir_ch_odd,
        },
    }
