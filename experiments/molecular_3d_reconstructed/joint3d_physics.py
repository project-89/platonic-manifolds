"""Pure-physics multi-channel kernels & sequential Living CliffordCLR switching engine for M3D-27 (joint3d01).

Zero neural networks. Zero backpropagation. Zero RDKit TPSA/LogP/desc_15d or stereochemistry flags
inside feature extraction!

Implements Astra Stage-1 Co-Design Sections 4 & 5 verbatim:
  1. Pure-physics Track A / Track C kernels on stereo-stripped heavy-atom graphs + 3D conformers:
       - `K_pol`: Bond-order graph Laplacian L + Pauling electronegativity chi,
         q = (I + L)^{-1} L chi, phi_P = (||q||_1, ||q||_2^2, ||q||_inf, q^T e^{-L/4} q, q^T e^{-L} q, N^{-1}||q||_1),
         calibration-standardized median-bandwidth RBF kernel.
       - `K_chem`: Addressed-ring Laplacian L_R + elemental vector z_i = Z_i / 6,
         phi_C = (mean(z), mean(z^2), |R|^{-1} z^T e^{-L_R/4} z, |R|^{-1} z^T e^{-L_R} z),
         calibration-standardized median-bandwidth RBF kernel.
       - `K_stereo`: NormalBundle_Resolvent averaged over 4 conformers,
         K_S = s s^T / RMS_cal(s)^2 (exact linear rank-1 resolvent kernel, zero stereo flags!).
  2. Sequential 3-phase Living CliffordCLR switching (`dK/dt != 0`) across:
       Phase 1: Polarity (entering uniform w = (1/3, 1/3, 1/3))
       Phase 2: Ring composition (entering exact Phase-1 endpoint)
       Phase 3: 3D Cis/Trans (entering exact Phase-2 endpoint)
     with fixed ridge `lambda = 0.05` across ALL arms, grouped deleted-component PRESS,
     exact analytic gradient `c_a = 3 dF/dx_a`, positive Bessel mobility `m_a = x_a I_1(x_a)/I_0(x_a)`,
     budget-conserving velocity `dx_a/dt = m_a (c_a - mu)`, exact midpoint ODE integration
     (`T = 128`, 256 nominal & 512 refined steps), calibration-only wrong-channel deletion
     interference audit, and ALL 7 mandatory matched controls (`static_uniform`, `prev_env_frozen`,
     `kta_static`, `shuffled_clr` [plasticity-isolated + full-shuffled], `direct_single_channel`,
     `restarted_clr`, `shadow_initial_gradient`).
  3. Pure-physics Track B 2D ring-layout kernel (`K_topo_ring_spectral`):
     exact fourth-root replication kernel + single-square-root CPU diagnostic, top-128 calibration
     spectral extension, paired-difference ridge `lambda = 0.05`, unit-circle normalization,
     literal partner exchange primary control, and contrast-conditioned calibration swap diagnostic.
"""
from __future__ import annotations

from hashlib import sha256
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.special import i0e, i1e

# Pinned Pauling electronegativity table (zero RDKit TPSA/LogP/donor-acceptor labels!)
PAULING_EN: Dict[int, float] = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66,
}

# Locked Track C Living CliffordCLR Constants (Astra Sec. 5.2–5.3)
CHANNEL_NAMES = ("pol", "chem", "stereo")
RIDGE_LAM = 0.05
L_EPS_REL = 1e-4
ETA_RICH = 0.02
CLR_T_HORIZON = 128.0
CLR_STEPS_NOMINAL = 256
CLR_STEPS_REFINED = 512
CLR_CHECKPOINTS = (0, 2, 4, 8, 16, 32, 64, 128)
BANDWIDTH_FLOOR_D2 = 1e-6
DOSE_CLIP_ABS = 2.0

# Track B 2D canonical equilateral simplex vertices
Y3_UNIT = np.array(
    [[math.cos(a), math.sin(a)] for a in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)],
    dtype=np.float64,
)
SITES_2D = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)


# ---------------------------------------------------------------------------
# 1. Pure-Physics Feature Extraction (Zero RDKit TPSA/LogP/Stereo Flags!)
# ---------------------------------------------------------------------------
def extract_graph_polarity_features_from_adj(
    atomic_nums: Sequence[int],
    bond_adj: np.ndarray,
) -> np.ndarray:
    """Pure graph polarization proxy `phi_P` (6D) from heavy-atom atomic numbers and symmetric bond-order adjacency."""
    n = len(atomic_nums)
    if n < 2:
        return np.zeros(6, dtype=np.float64)
    A = np.asarray(bond_adj, dtype=np.float64)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    deg = np.sum(A, axis=1)
    L = np.diag(deg) - A
    chi = np.array([PAULING_EN.get(int(z), 2.55) for z in atomic_nums], dtype=np.float64)
    q = np.linalg.solve(np.eye(n, dtype=np.float64) + L, L @ chi)
    # Heat-kernel smoothed polarization energies via exact symmetric eigendecomposition
    evals, evecs = np.linalg.eigh(L)
    evals = np.maximum(evals, 0.0)
    q_hat = evecs.T @ q
    e_q4 = float(np.sum(np.exp(-0.25 * evals) * (q_hat ** 2)))
    e_q1 = float(np.sum(np.exp(-1.0 * evals) * (q_hat ** 2)))
    q_l1 = float(np.sum(np.abs(q)))
    q_l2sq = float(np.sum(q ** 2))
    q_linf = float(np.max(np.abs(q)))
    return np.array([q_l1, q_l2sq, q_linf, e_q4, e_q1, q_l1 / float(n)], dtype=np.float64)


def extract_ring_composition_features_from_cycle(ring_atomic_nums: Sequence[int]) -> np.ndarray:
    """Pure addressed-ring elemental geometry `phi_C` (4D) from cyclic atomic numbers `z_i = Z_i / 6`."""
    r = len(ring_atomic_nums)
    if r < 3:
        return np.zeros(4, dtype=np.float64)
    z = np.array([float(a) / 6.0 for a in ring_atomic_nums], dtype=np.float64)
    # Cycle graph Laplacian L_R of size r (unit bond weights around addressed saturated ring)
    A = np.zeros((r, r), dtype=np.float64)
    for k in range(r):
        A[k, (k + 1) % r] = 1.0
        A[(k + 1) % r, k] = 1.0
    L_r = np.diag(np.sum(A, axis=1)) - A
    evals, evecs = np.linalg.eigh(L_r)
    evals = np.maximum(evals, 0.0)
    z_hat = evecs.T @ z
    e_z4 = float(np.sum(np.exp(-0.25 * evals) * (z_hat ** 2))) / float(r)
    e_z1 = float(np.sum(np.exp(-1.0 * evals) * (z_hat ** 2))) / float(r)
    return np.array([float(np.mean(z)), float(np.mean(z ** 2)), e_z4, e_z1], dtype=np.float64)


def extract_mol_polarity_and_ring_features(mol_nh, target_ring: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract pure-physics (phi_P, phi_C) directly from stereo-stripped heavy-atom RDKit Mol + addressed ring."""
    n = mol_nh.GetNumAtoms()
    z_all = [mol_nh.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)]
    adj = np.zeros((n, n), dtype=np.float64)
    for b in mol_nh.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        w = float(b.GetBondTypeAsDouble())
        adj[u, v] = w
        adj[v, u] = w
    phi_p = extract_graph_polarity_features_from_adj(z_all, adj)
    ring_z = [z_all[int(idx)] for idx in target_ring]
    phi_c = extract_ring_composition_features_from_cycle(ring_z)
    return phi_p, phi_c


# ---------------------------------------------------------------------------
# 2. Calibration-Only Kernel Construction (Zero Test Leakage)
# ---------------------------------------------------------------------------
def build_rbf_kernel_pair(phi_cal: np.ndarray, phi_tst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Calibration-only column standardization (dropping constant cols) + median-pairwise-d2 RBF kernel."""
    Xc = np.asarray(phi_cal, dtype=np.float64)
    Xt = np.asarray(phi_tst, dtype=np.float64)
    mu = Xc.mean(axis=0)
    sd = Xc.std(axis=0)
    keep = sd > 1e-12
    if not np.any(keep):
        raise ValueError("All feature columns constant on calibration split")
    Zc = (Xc[:, keep] - mu[None, keep]) / sd[None, keep]
    Zt = (Xt[:, keep] - mu[None, keep]) / sd[None, keep]

    # Pairwise squared distances
    nc2 = np.sum(Zc ** 2, axis=1, keepdims=True)
    d2_cc = np.maximum(nc2 + nc2.T - 2.0 * (Zc @ Zc.T), 0.0)
    iu = np.triu_indices(len(Zc), k=1)
    pos_d2 = d2_cc[iu]
    med_d2 = float(np.median(pos_d2)) if len(pos_d2) > 0 else 1.0
    bw_d2 = max(med_d2, BANDWIDTH_FLOOR_D2)

    nt2 = np.sum(Zt ** 2, axis=1, keepdims=True)
    d2_tc = np.maximum(nt2 + nc2.T - 2.0 * (Zt @ Zc.T), 0.0)

    K_cc = np.exp(-d2_cc / (2.0 * bw_d2))
    K_cc = 0.5 * (K_cc + K_cc.T)
    K_tc = np.exp(-d2_tc / (2.0 * bw_d2))
    return K_cc, K_tc, {"n_kept_cols": int(np.sum(keep)), "median_d2": med_d2, "bw_d2": bw_d2}


def build_stereo_linear_kernel_pair(s_cal: np.ndarray, s_tst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Linear NormalBundle resolvent kernel K_S = s s^T / RMS_cal(s)^2 (zero stereo flags)."""
    sc = np.asarray(s_cal, dtype=np.float64).reshape(-1)
    st = np.asarray(s_tst, dtype=np.float64).reshape(-1)
    rms = float(np.sqrt(np.mean(sc ** 2)))
    if rms <= 1e-12:
        raise ValueError("Degenerate calibration normal-bundle resolvent scalar (RMS=0)")
    sc_n = sc / rms
    st_n = st / rms
    K_cc = np.outer(sc_n, sc_n)
    K_cc = 0.5 * (K_cc + K_cc.T)
    K_tc = np.outer(st_n, sc_n)
    return K_cc, K_tc, {"rms_cal": rms}


def build_joint3d_channel_kernels(
    phi_p_cal: np.ndarray,
    phi_p_tst: np.ndarray,
    phi_c_cal: np.ndarray,
    phi_c_tst: np.ndarray,
    s_stereo_cal: np.ndarray,
    s_stereo_tst: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, object]]:
    """Build the 3 pure-physics kernel pairs [K_pol, K_chem, K_stereo] strictly from calibration statistics."""
    Kp_cc, Kp_tc, mp = build_rbf_kernel_pair(phi_p_cal, phi_p_tst)
    Kc_cc, Kc_tc, mc = build_rbf_kernel_pair(phi_c_cal, phi_c_tst)
    Ks_cc, Ks_tc, ms = build_stereo_linear_kernel_pair(s_stereo_cal, s_stereo_tst)
    return [Kp_cc, Kc_cc, Ks_cc], [Kp_tc, Kc_tc, Ks_tc], {"pol": mp, "chem": mc, "stereo": ms}


# ---------------------------------------------------------------------------
# 3. Intercept-Residualized Ridge Readout & Grouped Deleted-Component PRESS
# ---------------------------------------------------------------------------
def predict_intercept_ridge(
    K_cc_list: Sequence[np.ndarray],
    K_tc_list: Sequence[np.ndarray],
    weights: np.ndarray,
    y_cal: np.ndarray,
    lam: float = RIDGE_LAM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form intercept-residualized kernel ridge readout at fixed `lam = 0.05`."""
    w = np.asarray(weights, dtype=np.float64)
    n = K_cc_list[0].shape[0]
    K_cc = sum(w[a] * K_cc_list[a] for a in range(len(K_cc_list)))
    K_tc = sum(w[a] * K_tc_list[a] for a in range(len(K_tc_list)))
    A = K_cc + float(lam) * np.eye(n, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    ones = np.ones(n, dtype=np.float64)
    Ainv1 = A_inv @ ones
    denom = float(ones @ Ainv1)
    P = A_inv - np.outer(Ainv1, Ainv1) / denom
    y = np.asarray(y_cal, dtype=np.float64)
    alpha = P @ y
    b0 = float((Ainv1 @ y) / denom)
    pred_cal = K_cc @ alpha + b0
    pred_tst = K_tc @ alpha + b0
    return pred_cal, pred_tst


def grouped_press_and_grad(
    K_cc_list: Sequence[np.ndarray],
    x: np.ndarray,
    y_cal: np.ndarray,
    groups: Sequence[np.ndarray],
    lam: float = RIDGE_LAM,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact grouped deleted-component PRESS `L(x)`, analytic gradient `dL/dx`, and deleted residuals `e`.

    Convention: `w_a = x_a / M`, `K(x) = sum_a w_a K_a`, `A = K(x) + lam * I`,
    `P = A^{-1} - (A^{-1} 1 1^T A^{-1}) / (1^T A^{-1} 1)`, `e_g = P_{gg}^{-1} (P y)_g`,
    `L = (1/G) sum_g ||e_g||^2 / (|g| Var(y))`.
    """
    M = len(K_cc_list)
    x64 = np.asarray(x, dtype=np.float64)
    w = x64 / float(M)
    n = K_cc_list[0].shape[0]
    y = np.asarray(y_cal, dtype=np.float64)
    var_y = float(np.var(y))
    if var_y <= 1e-12:
        raise ValueError("Zero target variance on calibration cohort")

    K_cc = sum(w[a] * K_cc_list[a] for a in range(M))
    A = K_cc + float(lam) * np.eye(n, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    ones = np.ones(n, dtype=np.float64)
    Ainv1 = A_inv @ ones
    denom = float(ones @ Ainv1)
    P = A_inv - np.outer(Ainv1, Ainv1) / denom
    Py = P @ y

    G = len(groups)
    all_singletons = (G == n) and all(len(g) == 1 and int(g[0]) == i for i, g in enumerate(groups))
    if all_singletons:
        # Exact vectorized O(n^2) singleton shortcut (bit-exact to general grouped formula!)
        diag_P = np.diag(P)
        e_all = Py / diag_P
        L_val = float(np.mean(e_all ** 2) / var_y)
        grad_x = np.empty(M, dtype=np.float64)
        for a in range(M):
            Ka = K_cc_list[a]
            PK = P @ Ka
            dPy = -(PK @ Py) / float(M)
            dP_diag = -np.sum(PK * P, axis=1) / float(M)
            de = (dPy - dP_diag * e_all) / diag_P
            grad_x[a] = float(2.0 * np.mean(e_all * de) / var_y)
        return L_val, grad_x, e_all

    e_all = np.empty(n, dtype=np.float64)
    Pgg_inv_list = []
    L_sum = 0.0
    for g in groups:
        P_gg = P[np.ix_(g, g)]
        P_gg_inv = np.linalg.inv(P_gg)
        Pgg_inv_list.append(P_gg_inv)
        eg = P_gg_inv @ Py[g]
        e_all[g] = eg
        L_sum += float(np.sum(eg ** 2)) / (float(len(g)) * var_y)
    L_val = L_sum / float(G)

    grad_x = np.empty(M, dtype=np.float64)
    for a in range(M):
        PK = P @ K_cc_list[a]
        dP = -(PK @ P) / float(M)
        dPy = dP @ y
        dL_a = 0.0
        for gi, g in enumerate(groups):
            eg = e_all[g]
            deg = Pgg_inv_list[gi] @ (dPy[g] - dP[np.ix_(g, g)] @ eg)
            dL_a += 2.0 * float(eg @ deg) / (float(len(g)) * var_y)
        grad_x[a] = dL_a / float(G)

    return float(L_val), grad_x, e_all


def bessel_mobility(x: np.ndarray) -> np.ndarray:
    x64 = np.maximum(np.asarray(x, dtype=np.float64), 1e-12)
    return x64 * (i1e(x64) / np.maximum(i0e(x64), 1e-300))


def phase_capital_and_drives(
    K_cc_list: Sequence[np.ndarray],
    x: np.ndarray,
    y_cal: np.ndarray,
    groups: Sequence[np.ndarray],
    L_ref: float,
    lam: float = RIDGE_LAM,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Return `(F, L, c_drives, e_deleted)` for phase-specific predictive + richness capital."""
    M = len(K_cc_list)
    x64 = np.maximum(np.asarray(x, dtype=np.float64), 1e-12)
    L_val, grad_L, e_all = grouped_press_and_grad(K_cc_list, x64, y_cal, groups, lam=lam)
    denom_L = L_val + L_EPS_REL * float(L_ref)
    F_pred = -0.5 * math.log(denom_L / float(L_ref))
    F_rich = (ETA_RICH / float(M)) * float(np.sum(np.log(x64)))
    F_tot = F_pred + F_rich
    dF_dx = (-0.5 / denom_L) * grad_L + (ETA_RICH / float(M)) / x64
    c_drives = float(M) * dF_dx
    return float(F_tot), float(L_val), c_drives, e_all


def clr_velocity(x: np.ndarray, c_drives: np.ndarray) -> np.ndarray:
    m = bessel_mobility(x)
    mu = float(np.sum(m * c_drives) / max(float(np.sum(m)), 1e-300))
    return m * (c_drives - mu)


def integrate_clr_phase(
    K_cc_list: Sequence[np.ndarray],
    x0: np.ndarray,
    y_cal: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    T: float = CLR_T_HORIZON,
    n_steps: int = CLR_STEPS_NOMINAL,
    checkpoints: Sequence[float] = CLR_CHECKPOINTS,
    freeze_initial_drive: bool = False,
    lam: float = RIDGE_LAM,
) -> Dict[str, object]:
    """Exact midpoint integration of projected Bessel-mobility CLR on `[0, T]` conserving `sum x = M`."""
    M = len(K_cc_list)
    budget = float(M)
    x_unif = np.ones(M, dtype=np.float64)
    L_ref, _, _ = grouped_press_and_grad(K_cc_list, x_unif, y_cal, groups, lam=lam)

    x = np.asarray(x0, dtype=np.float64).copy()
    x = np.maximum(x, 1e-9)
    x *= budget / float(np.sum(x))

    F0, L0, c0, _ = phase_capital_and_drives(K_cc_list, x, y_cal, groups, L_ref, lam=lam)
    c_frozen = c0.copy() if freeze_initial_drive else None

    dt = float(T) / float(n_steps)
    cp_set = {round(float(t), 6) for t in checkpoints}
    traj: Dict[str, Dict[str, object]] = {}
    if 0.0 in cp_set:
        traj["0"] = {"t": 0.0, "x": x.tolist(), "w": (x / budget).tolist(), "F": F0, "L": L0}

    max_budget_err = abs(float(np.sum(x)) - budget)
    min_x_seen = float(np.min(x))

    for step in range(1, n_steps + 1):
        # Stage 1: slope at x
        _, _, c_cur, _ = phase_capital_and_drives(K_cc_list, x, y_cal, groups, L_ref, lam=lam)
        v1 = clr_velocity(x, c_frozen if c_frozen is not None else c_cur)
        x_mid = np.maximum(x + 0.5 * dt * v1, 1e-9)
        x_mid *= budget / float(np.sum(x_mid))

        # Stage 2: midpoint slope
        _, _, c_mid, _ = phase_capital_and_drives(K_cc_list, x_mid, y_cal, groups, L_ref, lam=lam)
        v2 = clr_velocity(x_mid, c_frozen if c_frozen is not None else c_mid)
        x_next = x + dt * v2
        max_budget_err = max(max_budget_err, abs(float(np.sum(x_next)) - budget))
        # Exact remainder projection onto simplex sum(x) = M (keeps positivity & exact budget)
        x = np.maximum(x_next, 1e-9)
        x *= budget / float(np.sum(x))
        min_x_seen = min(min_x_seen, float(np.min(x)))

        t_now = step * dt
        if round(t_now, 6) in cp_set:
            Ft, Lt, _, _ = phase_capital_and_drives(K_cc_list, x, y_cal, groups, L_ref, lam=lam)
            key = str(int(round(t_now))) if abs(t_now - round(t_now)) < 1e-6 else f"{t_now:.3f}"
            traj[key] = {"t": t_now, "x": x.tolist(), "w": (x / budget).tolist(), "F": Ft, "L": Lt}

    FT, LT, _, _ = phase_capital_and_drives(K_cc_list, x, y_cal, groups, L_ref, lam=lam)
    return {
        "x0": np.asarray(x0, dtype=np.float64).tolist(),
        "x_end": x.tolist(),
        "w_end": (x / budget).tolist(),
        "L_ref": float(L_ref),
        "F0": float(F0),
        "FT": float(FT),
        "delta_F": float(FT - F0),
        "L0": float(L0),
        "LT": float(LT),
        "min_x": float(min_x_seen),
        "max_budget_err": float(max_budget_err),
        "checkpoints": traj,
    }


def balanced_derangement_labels(y: np.ndarray, seed_tag: str) -> np.ndarray:
    """Deterministic balanced derangement of binary {-1, +1} labels with zero fixed indices & preserved class counts."""
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(y64)
    seed = int.from_bytes(sha256(seed_tag.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    for _ in range(1000):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return y64[perm].copy()
    raise RuntimeError(f"Failed to sample derangement for {seed_tag}")


def compute_kta_weights(K_cc_list: Sequence[np.ndarray], y_cal: np.ndarray) -> np.ndarray:
    """Current calibration kernel-target alignment weights `w_a propto max(<K_a, yy^T>_F / (||K_a||_F ||yy^T||_F), 1e-6)`."""
    y = np.asarray(y_cal, dtype=np.float64).reshape(-1)
    yy_norm = float(np.sum(y ** 2))  # ||y y^T||_F == ||y||_2^2
    raw = []
    for K in K_cc_list:
        num = float(y @ (K @ y))
        k_norm = float(np.linalg.norm(K, ord="fro"))
        kta = num / max(k_norm * yy_norm, 1e-12)
        raw.append(max(kta, 1e-6))
    arr = np.array(raw, dtype=np.float64)
    return arr / float(np.sum(arr))


def compute_wrong_channel_deletion_interference(
    K_cc_list: Sequence[np.ndarray],
    x_entering: np.ndarray,
    target_idx: int,
    y_cal: np.ndarray,
    groups: Sequence[np.ndarray],
    lam: float = RIDGE_LAM,
) -> Dict[str, float]:
    """Calibration-only interference audit (Astra Sec. 5.5): delete wrong channels at frozen entering weights,
    preserving the target coefficient `w_target` and fixed ridge `lam = 0.05`."""
    M = len(K_cc_list)
    x_ent = np.asarray(x_entering, dtype=np.float64)
    _, _, e_full = grouped_press_and_grad(K_cc_list, x_ent, y_cal, groups, lam=lam)
    x_del = np.zeros(M, dtype=np.float64)
    x_del[target_idx] = x_ent[target_idx]
    _, _, e_target_only = grouped_press_and_grad(K_cc_list, x_del, y_cal, groups, lam=lam)
    # Note: deleted-component prediction change is -(e_full - e_target_only)
    diff = e_full - e_target_only
    rms_change = float(np.sqrt(np.mean(diff ** 2)))
    max_change = float(np.max(np.abs(diff)))
    return {
        "rms_deleted_pred_change": rms_change,
        "max_deleted_pred_change": max_change,
        "L_entering_full": float(np.mean(e_full ** 2) / max(float(np.var(y_cal)), 1e-12)),
        "L_entering_target_only": float(np.mean(e_target_only ** 2) / max(float(np.var(y_cal)), 1e-12)),
    }


def run_sequential_living_clr_suite(
    K_cc_list: Sequence[np.ndarray],
    K_tc_list: Sequence[np.ndarray],
    y_cal_dict: Dict[str, np.ndarray],
    groups_cal: Sequence[np.ndarray],
    *,
    lam: float = RIDGE_LAM,
) -> Dict[str, object]:
    """Run complete 3-phase sequential Living CliffordCLR experiment + ALL 7 matched controls (strictly calibration-driven!).

    Phases:
      Phase 1: pol    (entering uniform)
      Phase 2: chem   (entering Phase 1 endpoint)
      Phase 3: stereo (entering Phase 2 endpoint)
    Returns raw test predictions for every (phase, arm), common uniform-calibrated dose scales,
    downstream 3D dose matrices `(N_test, 3)` per arm, J4a mechanism audits, and final-state retention.
    """
    M = len(K_cc_list)
    assert M == 3
    n_tst = K_tc_list[0].shape[0]
    x_unif = np.ones(M, dtype=np.float64)
    w_unif = x_unif / float(M)

    phase_specs = [
        ("phase1_pol", "pol", 0),
        ("phase2_chem", "chem", 1),
        ("phase3_stereo", "stereo", 2),
    ]

    # Common calibration-derived scale per trait fixed strictly from uniform reference (Astra Sec. 5.4)
    uniform_cal_rms: Dict[str, float] = {}
    for _, trait, _ in phase_specs:
        pred_c_u, _ = predict_intercept_ridge(K_cc_list, K_tc_list, w_unif, y_cal_dict[trait], lam=lam)
        rms_u = float(np.sqrt(np.mean(pred_c_u ** 2)))
        uniform_cal_rms[trait] = max(rms_u, 1e-6)

    arms_all = (
        "living_clr",
        "static_uniform",
        "prev_env_frozen",
        "kta_static",
        "shuffled_clr",
        "shuffled_clr_full_shuf",
        "direct_single_channel",
        "restarted_clr",
        "shadow_initial_gradient",
    )

    x_live_cur = x_unif.copy()
    x_shuf_cur = x_unif.copy()

    phases_out: Dict[str, object] = {}
    raw_test_preds: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in arms_all}
    scaled_test_doses: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in arms_all}
    weights_by_phase: Dict[str, Dict[str, List[float]]] = {}

    for pname, trait, tidx in phase_specs:
        y_c = np.asarray(y_cal_dict[trait], dtype=np.float64)
        y_shuf = balanced_derangement_labels(y_c, f"M3D-27/joint3d01/shuf/{pname}")

        x_enter = x_live_cur.copy()
        w_enter = x_enter / float(M)

        # 1. Living CLR (nominal 256 & refined 512 midpoint steps)
        nom = integrate_clr_phase(K_cc_list, x_enter, y_c, groups_cal, T=CLR_T_HORIZON, n_steps=CLR_STEPS_NOMINAL, lam=lam)
        ref = integrate_clr_phase(K_cc_list, x_enter, y_c, groups_cal, T=CLR_T_HORIZON, n_steps=CLR_STEPS_REFINED, lam=lam)
        x_end = np.asarray(nom["x_end"], dtype=np.float64)
        w_live = x_end / float(M)
        x_ref_end = np.asarray(ref["x_end"], dtype=np.float64)

        # Kernel motion ||K_T - K_0||_F / ||K_0||_F
        K0_eff = sum(w_enter[a] * K_cc_list[a] for a in range(M))
        KT_eff = sum(w_live[a] * K_cc_list[a] for a in range(M))
        kernel_motion = float(np.linalg.norm(KT_eff - K0_eff, ord="fro") / max(float(np.linalg.norm(K0_eff, ord="fro")), 1e-12))

        # Calibration-only wrong-channel deletion interference audit at frozen entering weights
        interf = compute_wrong_channel_deletion_interference(K_cc_list, x_enter, tidx, y_c, groups_cal, lam=lam)

        # 2. Shuffled CLR (independently carried trajectory driven by balanced derangement of current labels)
        shuf_run = integrate_clr_phase(K_cc_list, x_shuf_cur, y_shuf, groups_cal, T=CLR_T_HORIZON, n_steps=CLR_STEPS_NOMINAL, lam=lam)
        x_shuf_end = np.asarray(shuf_run["x_end"], dtype=np.float64)
        w_shuf = x_shuf_end / float(M)

        # 3. Restarted CLR (uniform restart at each switch)
        rst_run = integrate_clr_phase(K_cc_list, x_unif, y_c, groups_cal, T=CLR_T_HORIZON, n_steps=CLR_STEPS_NOMINAL, lam=lam)
        w_rst = np.asarray(rst_run["w_end"], dtype=np.float64)

        # 4. Shadow initial gradient (predictive drive frozen at phase entry)
        shd_run = integrate_clr_phase(K_cc_list, x_enter, y_c, groups_cal, T=CLR_T_HORIZON, n_steps=CLR_STEPS_NOMINAL, freeze_initial_drive=True, lam=lam)
        w_shd = np.asarray(shd_run["w_end"], dtype=np.float64)

        # 5. KTA static & Direct single channel
        w_kta = compute_kta_weights(K_cc_list, y_c)
        w_dir = np.zeros(M, dtype=np.float64)
        w_dir[tidx] = 1.0

        arm_w_map = {
            "living_clr": w_live,
            "static_uniform": w_unif,
            "prev_env_frozen": w_enter,
            "kta_static": w_kta,
            "shuffled_clr": w_shuf,
            "shuffled_clr_full_shuf": w_shuf,
            "direct_single_channel": w_dir,
            "restarted_clr": w_rst,
            "shadow_initial_gradient": w_shd,
        }
        weights_by_phase[pname] = {k: [round(float(v), 6) for v in wv] for k, wv in arm_w_map.items()}

        scale_t = uniform_cal_rms[trait]
        for aname, wv in arm_w_map.items():
            y_readout = y_shuf if aname == "shuffled_clr_full_shuf" else y_c
            _, pred_t = predict_intercept_ridge(K_cc_list, K_tc_list, wv, y_readout, lam=lam)
            raw_test_preds[aname][trait] = pred_t
            scaled_test_doses[aname][trait] = np.clip(pred_t / scale_t, -DOSE_CLIP_ABS, DOSE_CLIP_ABS)

        # J4a per-phase mechanism summary
        ref_state_diff = float(np.max(np.abs(x_end - x_ref_end)))
        ref_F_diff = abs(float(nom["FT"]) - float(ref["FT"]))
        target_w_delta = float(w_live[tidx] - w_enter[tidx])

        phases_out[pname] = {
            "trait": trait,
            "target_channel_idx": tidx,
            "entering_x": x_enter.tolist(),
            "entering_w": w_enter.tolist(),
            "living_nominal": nom,
            "living_refined_end_x": x_ref_end.tolist(),
            "living_refined_FT": float(ref["FT"]),
            "refined_max_x_diff": ref_state_diff,
            "refined_F_diff": ref_F_diff,
            "target_weight_delta": target_w_delta,
            "effective_kernel_motion": kernel_motion,
            "calibration_interference": interf,
            "weights_all_arms": weights_by_phase[pname],
            "j4a_checks": {
                "positive_amplitudes": bool(nom["min_x"] > 0.0),
                "budget_err_lt_1e8": bool(nom["max_budget_err"] < 1e-8),
                "refined_state_lt_1e2": bool(ref_state_diff < 1e-2),
                "refined_F_lt_1e2": bool(ref_F_diff < 1e-2),
                "positive_capital_ascent": bool(nom["delta_F"] > 0.0),
                "target_weight_rise_ge_005": bool(target_w_delta >= 0.05),
                "kernel_motion_gt_001": bool(kernel_motion > 0.01),
                "calib_interference_ge_001": bool(interf["rms_deleted_pred_change"] >= 0.01),
            },
        }

        # Exact state handoff to next phase!
        x_live_cur = x_end.copy()
        x_shuf_cur = x_shuf_end.copy()

    # Final-state retention diagnostic: evaluate Phase-3 final weights on ALL 3 targets
    w_final = x_live_cur / float(M)
    retention_preds = {}
    for _, trait, _ in phase_specs:
        _, pred_ret = predict_intercept_ridge(K_cc_list, K_tc_list, w_final, y_cal_dict[trait], lam=lam)
        retention_preds[trait] = pred_ret

    # Assemble 3D dose matrices `(N_test, 3)` per arm
    # Also assemble switching-focused 3D dose matrices holding Phase-1 coordinate common to `living_clr` (Astra Sec. 5.5 J4c!)
    dose_mat_native: Dict[str, np.ndarray] = {}
    dose_mat_p1_held: Dict[str, np.ndarray] = {}
    p1_live = scaled_test_doses["living_clr"]["pol"]
    for aname in arms_all:
        dose_mat_native[aname] = np.stack(
            [scaled_test_doses[aname]["pol"], scaled_test_doses[aname]["chem"], scaled_test_doses[aname]["stereo"]],
            axis=1,
        ).astype(np.float32)
        dose_mat_p1_held[aname] = np.stack(
            [p1_live, scaled_test_doses[aname]["chem"], scaled_test_doses[aname]["stereo"]],
            axis=1,
        ).astype(np.float32)

    return {
        "uniform_cal_rms": uniform_cal_rms,
        "phases": phases_out,
        "raw_test_preds": raw_test_preds,
        "scaled_test_doses": scaled_test_doses,
        "dose_mat_native": dose_mat_native,
        "dose_mat_p1_held": dose_mat_p1_held,
        "retention_final_w": w_final.tolist(),
        "retention_raw_test_preds": retention_preds,
    }


# ---------------------------------------------------------------------------
# 4. Track B Pure-Physics 2D Ring-Layout Kernel & Spectral Readout
# ---------------------------------------------------------------------------
def _tanimoto_power_counts(A: np.ndarray, B: np.ndarray, apply_extra_sqrt: bool) -> np.ndarray:
    """Tanimoto similarity preserving exact fourth-root replication (`apply_extra_sqrt=True`) or single-sqrt diagnostic."""
    As = np.sqrt(np.maximum(A.astype(np.float64), 0.0)) if apply_extra_sqrt else np.maximum(A.astype(np.float64), 0.0)
    Bs = np.sqrt(np.maximum(B.astype(np.float64), 0.0)) if apply_extra_sqrt else np.maximum(B.astype(np.float64), 0.0)
    dot = As @ Bs.T
    na = np.sum(As ** 2, axis=1, keepdims=True)
    nb = np.sum(Bs ** 2, axis=1, keepdims=True).T
    return dot / np.maximum(na + nb - dot, 1e-12)


def _std_rbf_2d(Xc: np.ndarray, Xt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = Xc.mean(axis=0, keepdims=True)
    sd = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
    Zc = (Xc - mu) / sd
    Zt = (Xt - mu) / sd
    nc2 = np.sum(Zc ** 2, axis=1, keepdims=True)
    nt2 = np.sum(Zt ** 2, axis=1, keepdims=True)
    d2_cc = np.maximum(nc2 + nc2.T - 2.0 * (Zc @ Zc.T), 0.0)
    d2_tc = np.maximum(nt2 + nc2.T - 2.0 * (Zt @ Zc.T), 0.0)
    pos = d2_cc[d2_cc > 0]
    sc = max(float(np.sqrt(np.median(pos))) if len(pos) > 0 else 1.0, 1.0)
    # Exact historical RBF denominator `exp(-d^2 / sc)` matching molecular_2d_compositional_atlas/prepare.py:589
    # and probe_2d3d_prep.py:59 for bit-exact Track B J2 replication!
    K_cc = np.exp(-d2_cc / sc)
    K_tc = np.exp(-d2_tc / sc)
    return 0.5 * (K_cc + K_cc.T), K_tc


def compute_track_b_2d_doses(
    ap_c: np.ndarray, tt_c: np.ndarray, gl_c: np.ndarray, rs_c: np.ndarray,
    ap_t: np.ndarray, tt_t: np.ndarray, gl_t: np.ndarray, rs_t: np.ndarray,
    cal_g: np.ndarray,
    tst_g: np.ndarray,
    *,
    apply_extra_sqrt: bool = True,
    lam: float = 0.05,
    top_dim: int = 128,
) -> Dict[str, object]:
    """Calibration-only top-128 spectral extension + paired-difference ridge into canonical `Y3_UNIT`.

    Returns:
      - `u_live`: `(2 * N_test, 2)` unit-circle vectors
      - `u_partner_exchange`: literal partner exchange (`2i <-> 2i+1`, primary causal control per Astra Sec. 4.3!)
      - `u_cal_swap`: contrast-conditioned calibration-label swap (replication diagnostic)
    """
    k_ap_cc = _tanimoto_power_counts(ap_c, ap_c, apply_extra_sqrt)
    k_ap_tc = _tanimoto_power_counts(ap_t, ap_c, apply_extra_sqrt)
    k_tt_cc = _tanimoto_power_counts(tt_c, tt_c, apply_extra_sqrt)
    k_tt_tc = _tanimoto_power_counts(tt_t, tt_c, apply_extra_sqrt)
    k_gl_cc, k_gl_tc = _std_rbf_2d(gl_c, gl_t)
    k_rs_cc, k_rs_tc = _std_rbf_2d(rs_c, rs_t)

    K_cc = 0.25 * (k_ap_cc + k_tt_cc + k_gl_cc + k_rs_cc)
    K_cc = 0.5 * (K_cc + K_cc.T)
    K_tc = 0.25 * (k_ap_tc + k_tt_tc + k_gl_tc + k_rs_tc)

    evals, evecs = np.linalg.eigh(K_cc)
    k_use = min(int(top_dim), K_cc.shape[0])
    idx = np.argsort(evals)[::-1][:k_use]
    ev_pos = np.maximum(evals[idx], 1e-8)
    Z_cal = evecs[:, idx] * np.sqrt(ev_pos)[None, :]
    Z_tst = (K_tc @ evecs[:, idx]) / np.sqrt(ev_pos)[None, :]
    mu_cal = Z_cal.mean(axis=0, keepdims=True)

    cal_g_i = np.asarray(cal_g, dtype=np.int32)
    tst_g_i = np.asarray(tst_g, dtype=np.int32)

    def _fit_u(site_perm: Optional[np.ndarray]) -> np.ndarray:
        xp = Z_cal.reshape(len(cal_g_i), 2, -1)
        dx = xp[:, 0] - xp[:, 1]
        a_i = SITES_2D[cal_g_i, 0]
        b_i = SITES_2D[cal_g_i, 1]
        if site_perm is not None:
            a_i = site_perm[a_i]
            b_i = site_perm[b_i]
        dy = Y3_UNIT[a_i] - Y3_UNIT[b_i]
        cov = (dx.T @ dx) / float(len(dx)) + float(lam) * np.eye(dx.shape[1])
        rhs = (dx.T @ dy) / float(len(dx))
        W = np.linalg.solve(cov, rhs)
        raw = (Z_tst - mu_cal) @ W
        nrm = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        return (raw / nrm).astype(np.float32)

    u_live = _fit_u(None)

    # Literal partner exchange (swaps 2*i <-> 2*i+1 identically!)
    u_partner = u_live.reshape(len(tst_g_i), 2, 2)[:, ::-1, :].reshape(-1, 2).copy()

    # Contrast-conditioned calibration label swap (replication diagnostic)
    u_cal_swap = np.empty_like(u_live)
    u_cs_p = u_cal_swap.reshape(len(tst_g_i), 2, 2)
    for gi, (sa, sb) in enumerate(SITES_2D):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[sa], sp[sb] = sb, sa
        u_sp = _fit_u(sp).reshape(len(tst_g_i), 2, 2)
        u_cs_p[tst_g_i == gi] = u_sp[tst_g_i == gi]

    return {
        "u_live": u_live,
        "u_partner_exchange": u_partner,
        "u_cal_swap": u_cal_swap,
        "apply_extra_sqrt": apply_extra_sqrt,
        "top_dim": k_use,
        "lam": float(lam),
    }
