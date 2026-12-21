"""Pure-physics multi-site geometry & scale-invariant relative-floor Log-Mean-PRESS
living cavity CLR (dK/dt != 0) for M3D-24 (multisite01).

Zero neural networks. Zero stereochemistry flags inside feature extraction.
Formal companion: experiments/molecular_3d_reconstructed/lean/ScaleInvariantMultiSite.lean
(13/13 Lean 4 theorems, 0 sorry, standard axioms only).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from scipy.optimize import minimize
from scipy.special import i0e, i1e

from .adapter import require
from .ring3d_physics import (
    METRIC_RATIO_DIM,
    NB_TAU,
    StereoBlindGraph,
    bernoulli_kl_upper_pvalue,
    build_stereo_blind_graph,
    compute_metric_ratio_3d2d,
    extract_stereo_blind_cores,
    score_normal_bundle_tuple,
)
from .stereo3d_physics import (
    CHIRAL_TAU_SHIFTS,
    CHIRAL_TAU_Z2_SHIFTS,
    extract_blind_2d,
    extract_conformer_3d_features,
    extract_desc_15d,
)

# Locked M3D-24 Scale-Invariant Relative-Floor Living CLR Constants (Astra Stage-1 Co-Design Sec. 3 & 6)
REL_FLOOR_EPS = 1e-4
FLOW_HORIZON_T = 128.0
FLOW_STEPS_NOM = 256
FLOW_STEPS_REF = 512
SWITCH_CHECKPOINTS_N = 65  # t = 0, 2, 4, ..., 128
MAX_BISECT = 20

CERT_MIN_AMP = 1e-10
CERT_BUDGET_TOL = 1e-11
CERT_ASCENT_TOL = 1e-12
CERT_MAX_COND = 1e12
CERT_REFINE_DX_INF = 1e-4
CERT_REFINE_DF = 1e-7
CERT_REFINE_DINT = 1e-5
CERT_LOCAL_MID_HEUN_TOL = 2e-5
CERT_LOCAL_DF_TOL = 2e-9

RC_CHANNELS = (
    "Blind_2D",
    "NB_Ring",
    "Chiral_Acyclic",
    "Chiral_Ring",
    "Global_Spec3D",
    "Metric_3D2D",
)
AC_CHANNELS = (
    "Blind_2D",
    "NB_Alkene",
    "Chiral_Acyclic",
    "Global_Spec3D",
    "Metric_3D2D",
)
ODD_CHANNELS = frozenset({"Chiral_Acyclic", "Chiral_Ring", "Chiral_All"})

# Fixed deterministic LOOCV regularization grid matching M3D-21 CAVITY_PROTOCOL
LOOCV_LOG10_GRID = np.linspace(-6.0, 6.0, 241)


# ---------------------------------------------------------------------------
# 1. Pure-Physics Stereo-Blind Multi-Site Feature Extraction
# ---------------------------------------------------------------------------

def extract_split_chiral_clifford(mol_h: Chem.Mol, conf_id: int) -> Dict[str, np.ndarray]:
    """Compute exact SE(3)-invariant, reflection-odd 2D-Burg-Resolvent x Grade-3 Clifford
    pseudoscalars split purely by stereo-blind 2D graph ring membership:
      - Chiral_Acyclic (18D): summed ONLY over acyclic (`not IsInRing`) 4-coordinate atoms
      - Chiral_Ring    (18D): summed ONLY over ring (`IsInRing`) 4-coordinate atoms
      - Chiral_All     (18D): exact additive sum Chiral_Acyclic + Chiral_Ring (M3D-22 comparator)
    """
    m_h = Chem.Mol(mol_h)
    Chem.RemoveStereochemistry(m_h)
    conf = m_h.GetConformer(int(conf_id))
    n_h = m_h.GetNumAtoms()
    pos_h = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_h)],
        dtype=np.float64,
    )
    Z_h = np.array([float(a.GetAtomicNum()) for a in m_h.GetAtoms()], dtype=np.float64)

    A_bond = np.zeros((n_h, n_h), dtype=np.float64)
    for b in m_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        A_bond[i, j] = bo
        A_bond[j, i] = bo
    lam_max_A = float(np.linalg.eigvalsh(A_bond).max())

    tet_acyc: List[Tuple[List[int], float]] = []
    tet_ring: List[Tuple[List[int], float]] = []
    for a in m_h.GetAtoms():
        nbrs = [nb.GetIdx() for nb in a.GetNeighbors()]
        if len(nbrs) == 4:
            i = a.GetIdx()
            u = pos_h[nbrs] - pos_h[i]
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
            e0 = u[0] - u[3]
            e1 = u[1] - u[3]
            e2 = u[2] - u[3]
            vol = float(np.dot(e0, np.cross(e1, e2)))
            if a.IsInRing():
                tet_ring.append((nbrs, vol))
            else:
                tet_acyc.append((nbrs, vol))

    pot_specs = [(ts, Z_h) for ts in CHIRAL_TAU_SHIFTS] + [(ts, Z_h * Z_h) for ts in CHIRAL_TAU_Z2_SHIFTS]
    f_acyc: List[float] = []
    f_ring: List[float] = []
    for ts, z_vec in pot_specs:
        tau = lam_max_A + ts
        phi = np.linalg.solve(tau * np.eye(n_h) - A_bond, z_vec)

        def _sum_group(tets: Sequence[Tuple[List[int], float]]) -> Tuple[float, float, float]:
            s4 = s6 = ss = 0.0
            for nbrs, vol in tets:
                p0, p1, p2, p3 = phi[nbrs[0]], phi[nbrs[1]], phi[nbrs[2]], phi[nbrs[3]]
                p_scale = max(abs(p0), abs(p1), abs(p2), abs(p3), 1e-12)
                min_gap = min(
                    abs(p0 - p1), abs(p0 - p2), abs(p0 - p3),
                    abs(p1 - p2), abs(p1 - p3), abs(p2 - p3),
                )
                if min_gap <= 1e-12 * p_scale:
                    continue
                vand = (p0 - p1) * (p0 - p2) * (p0 - p3) * (p1 - p2) * (p1 - p3) * (p2 - p3)
                val = vand * vol
                sgn = 1.0 if val > 0.0 else (-1.0 if val < 0.0 else 0.0)
                s4 += sgn * math.log1p(abs(val) * 1e4)
                s6 += sgn * math.log1p(abs(val) * 1e6)
                ss += sgn
            return s4, s6, ss

        f_acyc.extend(_sum_group(tet_acyc))
        f_ring.extend(_sum_group(tet_ring))

    arr_acyc = np.array(f_acyc, dtype=np.float64)
    arr_ring = np.array(f_ring, dtype=np.float64)
    return {
        "Chiral_Acyclic": arr_acyc,
        "Chiral_Ring": arr_ring,
        "Chiral_All": arr_acyc + arr_ring,
    }


def canonical_tuple_sort_key(mol: Chem.Mol, t: dict, ranks: Optional[Sequence[int]] = None) -> tuple:
    """100% atom-numbering-invariant, stereo-blind canonical site key via exact 2D graph orbits."""
    if ranks is None:
        flat = Chem.Mol(mol)
        Chem.RemoveStereochemistry(flat)
        if flat.GetNumAtoms() > 0:
            flat = Chem.RemoveHs(flat)
        ranks = list(Chem.CanonicalRankAtoms(flat, breakTies=False))
    c_ranks = tuple(sorted(int(ranks[i]) for i in t["core"]))
    s_ranks = tuple(sorted([
        (int(ranks[t["site1"][0]]), int(ranks[t["site1"][1]])),
        (int(ranks[t["site2"][0]]), int(ranks[t["site2"][1]])),
    ]))
    return (str(t["kind"]), c_ranks, s_ranks)


def canonicalize_core_tuples(mol: Chem.Mol, core_info: dict) -> dict:
    """Return a copy of `core_info` with `tuples` sorted by atom-numbering-invariant canonical site key."""
    tuples = list(core_info["tuples"])
    if len(tuples) <= 1:
        return core_info
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    flat = Chem.RemoveHs(flat)
    ranks = list(Chem.CanonicalRankAtoms(flat, breakTies=False))
    tuples_sorted = sorted(tuples, key=lambda t: canonical_tuple_sort_key(flat, t, ranks=ranks))
    out = dict(core_info)
    out["tuples"] = tuples_sorted
    return out


def extract_multisite_conformer_features(
    mol_h: Chem.Mol,
    conf_id: int,
    core_info: Optional[dict] = None,
    tau: float = NB_TAU,
) -> Dict[str, np.ndarray]:
    """Extract all stereo-blind M3D-24 channels on one conformer (zero stereo flags)."""
    g = build_stereo_blind_graph(mol_h, conf_id)
    ci = core_info if core_info is not None else canonicalize_core_tuples(mol_h, extract_stereo_blind_cores(g))
    tuples = ci["tuples"]

    base = extract_conformer_3d_features(mol_h, conf_id)
    global_spec = np.concatenate([base["R3D_EffRes"], base["Spec3D_BurgHeat"], base["Shape3D_Fold"]], axis=0)
    metric_ratio = compute_metric_ratio_3d2d(g)
    chiral = extract_split_chiral_clifford(mol_h, conf_id)

    nb_ring_vals: List[float] = []
    nb_alk_vals: List[float] = []
    lp_ring_vals: List[float] = []
    lp_alk_vals: List[float] = []
    tuple_nb_scores: List[float] = []
    tuple_lp_scores: List[float] = []
    tuple_suff: List[float] = []

    for t in tuples:
        nb_t = score_normal_bundle_tuple(g.coords, t["core"], t["site1"], t["site2"], tau=tau)
        lp_t = float(nb_t["local_plane_angle"])
        tuple_nb_scores.append(float(nb_t["x_score"]))
        tuple_lp_scores.append(lp_t)
        tuple_suff.append(float(nb_t["suff_margin"]))
        if t["kind"] == "ring":
            nb_ring_vals.append(float(nb_t["x_score"]))
            lp_ring_vals.append(lp_t)
        else:
            nb_alk_vals.append(float(nb_t["x_score"]))
            lp_alk_vals.append(lp_t)

    nb_ring = float(np.mean(nb_ring_vals)) if nb_ring_vals else 0.0
    nb_alk = float(np.mean(nb_alk_vals)) if nb_alk_vals else 0.0
    nb_pooled = float(np.mean(tuple_nb_scores)) if tuple_nb_scores else 0.0
    lp_ring = float(np.mean(lp_ring_vals)) if lp_ring_vals else 0.0
    lp_alk = float(np.mean(lp_alk_vals)) if lp_alk_vals else 0.0
    lp_pooled = float(np.mean(tuple_lp_scores)) if tuple_lp_scores else 0.0

    # Pad up to 2 tuple slots cleanly for MM_hetero / MM_homo pair-differential evaluation
    t2_nb = np.zeros(2, dtype=np.float64)
    t2_lp = np.zeros(2, dtype=np.float64)
    t2_sf = np.zeros(2, dtype=np.float64)
    for k in range(min(2, len(tuple_nb_scores))):
        t2_nb[k] = tuple_nb_scores[k]
        t2_lp[k] = tuple_lp_scores[k]
        t2_sf[k] = tuple_suff[k]

    return {
        "NB_Ring": np.array([nb_ring], dtype=np.float64),
        "NB_Alkene": np.array([nb_alk], dtype=np.float64),
        "NB_Pooled": np.array([nb_pooled], dtype=np.float64),
        "LP_Ring": np.array([lp_ring], dtype=np.float64),
        "LP_Alkene": np.array([lp_alk], dtype=np.float64),
        "LP_Pooled": np.array([lp_pooled], dtype=np.float64),
        "Chiral_Acyclic": chiral["Chiral_Acyclic"],
        "Chiral_Ring": chiral["Chiral_Ring"],
        "Chiral_All": chiral["Chiral_All"],
        "Global_Spec3D": global_spec,
        "Metric_3D2D": metric_ratio,
        "tuple2_nb": t2_nb,
        "tuple2_lp": t2_lp,
        "tuple2_suff": t2_sf,
    }


def extract_multisite_molecule_features(
    mol_h: Chem.Mol,
    conf_ids: Sequence[int],
    core_info: Optional[dict] = None,
    tau: float = NB_TAU,
) -> Dict[str, np.ndarray]:
    """Arithmetic average across K conformers (zero favorable-conformer selection)."""
    require(len(conf_ids) >= 1, "Empty conf_ids")
    mol_nh = Chem.RemoveHs(Chem.Mol(mol_h))
    ap, tt, ph, mo = extract_blind_2d(mol_nh)
    d15 = extract_desc_15d(mol_nh)

    ci = core_info
    if ci is None:
        g0 = build_stereo_blind_graph(mol_h, int(conf_ids[0]))
        ci = canonicalize_core_tuples(mol_h, extract_stereo_blind_cores(g0))
    else:
        ci = canonicalize_core_tuples(mol_h, ci)

    c_list = [extract_multisite_conformer_features(mol_h, int(cid), core_info=ci, tau=tau) for cid in conf_ids]
    out: Dict[str, np.ndarray] = {
        "Blind_2D_ap": ap,
        "Blind_2D_tt": tt,
        "Blind_2D_ph": ph,
        "Blind_2D_mo": mo,
        "desc_15d": d15,
    }
    for key in c_list[0].keys():
        out[key] = np.mean([c[key] for c in c_list], axis=0).astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# 2. Anchor-Only Standardization & PSD Kernel Bank Diagnostics
# ---------------------------------------------------------------------------

def _tanimoto_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    Af = A.astype(np.float64)
    Bf = B.astype(np.float64)
    dot = Af @ Bf.T
    na = np.sum(Af, axis=1, keepdims=True)
    nb = np.sum(Bf, axis=1, keepdims=True).T
    den = na + nb - dot
    return np.where(den > 1e-12, dot / np.where(den > 1e-12, den, 1.0), 1.0)


def _rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    sq = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
    return np.exp(-gamma * sq)


def fit_anchor_channel_transforms(
    anc: Dict[str, np.ndarray],
    channels: Sequence[str],
) -> Dict[str, dict]:
    """Fit ALL feature scales and RBF bandwidths strictly on the unlabeled anchor bath.
    Preserves zero-centered RMS scaling for reflection-odd channels (`Chiral_*`) so
    exact reflection antisymmetry `Z(JX) = -Z(X)` holds identically!
    """
    tfms: Dict[str, dict] = {}
    for ch in channels:
        if ch == "Blind_2D":
            ph = anc["Blind_2D_ph"].astype(np.float64)
            mo = anc["Blind_2D_mo"].astype(np.float64)
            cont = np.concatenate([ph, mo], axis=1)
            mu = np.mean(cont, axis=0)
            sd = np.std(cont, axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            zc = (cont - mu) / sd
            a2 = np.sum(zc * zc, axis=1, keepdims=True)
            sq = np.maximum(a2 + a2.T - 2.0 * (zc @ zc.T), 0.0)
            nz = sq[sq > 1e-12]
            med = float(np.median(nz)) if nz.size > 0 else 1.0
            tfms[ch] = {"kind": "blind2d", "mu": mu, "sd": sd, "gamma": 1.0 / max(med, 1e-8)}
        else:
            X = anc[ch].astype(np.float64)
            if ch in ODD_CHANNELS:
                # Zero-centered RMS scaling preserves exact oddness f(JX) = -f(X)!
                mu = np.zeros(X.shape[1], dtype=np.float64)
                rms = np.sqrt(np.mean(X * X, axis=0))
                sd = np.where(rms > 1e-12, rms, 1.0)
            else:
                mu = np.mean(X, axis=0)
                sd = np.std(X, axis=0)
                sd = np.where(sd > 1e-12, sd, 1.0)
            Z = (X - mu) / sd
            a2 = np.sum(Z * Z, axis=1, keepdims=True)
            sq = np.maximum(a2 + a2.T - 2.0 * (Z @ Z.T), 0.0)
            nz = sq[sq > 1e-12]
            med = float(np.median(nz)) if nz.size > 0 else 1.0
            tfms[ch] = {
                "kind": "rbf_odd" if ch in ODD_CHANNELS else "rbf",
                "mu": mu,
                "sd": sd,
                "gamma": 1.0 / max(med, 1e-8),
                "anchor_rms_norm": float(np.sqrt(np.mean(np.sum(X * X, axis=1)))),
            }
    return tfms


def eval_channel_kernel(
    A_dict: Dict[str, np.ndarray],
    B_dict: Dict[str, np.ndarray],
    ch: str,
    tfm: dict,
) -> np.ndarray:
    """Evaluate symmetric/cross PSD kernel K_c(A, B) using anchor-frozen parameters."""
    if ch == "Blind_2D":
        k_ap = _tanimoto_kernel(A_dict["Blind_2D_ap"], B_dict["Blind_2D_ap"])
        k_tt = _tanimoto_kernel(A_dict["Blind_2D_tt"], B_dict["Blind_2D_tt"])
        ca = np.concatenate([A_dict["Blind_2D_ph"], A_dict["Blind_2D_mo"]], axis=1).astype(np.float64)
        cb = np.concatenate([B_dict["Blind_2D_ph"], B_dict["Blind_2D_mo"]], axis=1).astype(np.float64)
        za = (ca - tfm["mu"]) / tfm["sd"]
        zb = (cb - tfm["mu"]) / tfm["sd"]
        k_ct = _rbf_kernel(za, zb, tfm["gamma"])
        return (k_ap + k_tt + k_ct) / 3.0
    za = (A_dict[ch].astype(np.float64) - tfm["mu"]) / tfm["sd"]
    zb = (B_dict[ch].astype(np.float64) - tfm["mu"]) / tfm["sd"]
    return _rbf_kernel(za, zb, tfm["gamma"])


def build_kernel_bank(
    cal_dict: Dict[str, np.ndarray],
    query_dicts: Dict[str, Dict[str, np.ndarray]],
    anc_dict: Dict[str, np.ndarray],
    channels: Sequence[str],
) -> Tuple[List[np.ndarray], Dict[str, List[np.ndarray]], Dict[str, dict], dict]:
    """Build anchor-standardized calibration & query kernel banks plus Gram diagnostics."""
    tfms = fit_anchor_channel_transforms(anc_dict, channels)
    K_cal: List[np.ndarray] = []
    K_qs: Dict[str, List[np.ndarray]] = {qn: [] for qn in query_dicts}

    for ch in channels:
        Kcc = eval_channel_kernel(cal_dict, cal_dict, ch, tfms[ch])
        Kcc = 0.5 * (Kcc + Kcc.T)
        K_cal.append(Kcc)
        for qn, qd in query_dicts.items():
            K_qs[qn].append(eval_channel_kernel(qd, cal_dict, ch, tfms[ch]))

    # Gram diagnostics (Astra Stage-1 Co-Design Sec. 1): centered norms, pairwise KTA, eff rank
    N = K_cal[0].shape[0]
    H = np.eye(N, dtype=np.float64) - np.ones((N, N), dtype=np.float64) / float(N)
    centered = [H @ K @ H for K in K_cal]
    norms = [float(np.linalg.norm(Kc, "fro")) for Kc in centered]
    eff_ranks = []
    for Kc in centered:
        ev = np.maximum(np.linalg.eigvalsh(0.5 * (Kc + Kc.T)), 0.0)
        s = float(np.sum(ev))
        eff_ranks.append(float((s * s) / max(float(np.sum(ev * ev)), 1e-24)) if s > 1e-18 else 0.0)
    align_mat = np.zeros((len(channels), len(channels)), dtype=np.float64)
    for i in range(len(channels)):
        for j in range(len(channels)):
            den = norms[i] * norms[j]
            align_mat[i, j] = float(np.sum(centered[i] * centered[j]) / den) if den > 1e-24 else 0.0

    diag = {
        "channels": list(channels),
        "centered_fro_norms": {ch: round(v, 6) for ch, v in zip(channels, norms)},
        "effective_ranks": {ch: round(v, 4) for ch, v in zip(channels, eff_ranks)},
        "pairwise_alignment": {
            channels[i]: {channels[j]: round(float(align_mat[i, j]), 6) for j in range(len(channels))}
            for i in range(len(channels))
        },
    }
    return K_cal, K_qs, tfms, diag


# ---------------------------------------------------------------------------
# 3. Exact Grouped Projected-Precision Multi-Output Block-Schur PRESS & Gradient
# ---------------------------------------------------------------------------

def bessel_mobility(u: np.ndarray) -> np.ndarray:
    u_arr = np.asarray(u, dtype=np.float64)
    return i1e(u_arr) / i0e(u_arr)


def compute_equal_component_variances(Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Calibration-only equal-component target variance v_k > 0 per output axis k."""
    Y2 = np.atleast_2d(Y)
    if Y2.shape[0] != len(groups):
        Y2 = Y2.T
    uniq_g = np.unique(groups)
    G = len(uniq_g)
    D = Y2.shape[1]
    # Component-weighted mean & variance
    mu = np.zeros(D, dtype=np.float64)
    for g in uniq_g:
        idx = np.where(groups == g)[0]
        mu += np.mean(Y2[idx], axis=0)
    mu /= float(G)
    var = np.zeros(D, dtype=np.float64)
    for g in uniq_g:
        idx = np.where(groups == g)[0]
        diff = Y2[idx] - mu[None, :]
        var += np.mean(diff * diff, axis=0)
    var /= float(G)
    require(bool(np.all(var > 1e-12)), f"Degenerate target variance: {var}")
    return var


def grouped_projected_press_and_grad(
    K_list: Sequence[np.ndarray],
    x: np.ndarray,
    a: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    v_scales: np.ndarray,
    L_ref: Optional[float] = None,
    eps_rel: float = REL_FLOOR_EPS,
    eta_rich: float = 0.0,
    mode: str = "log_rel",
    _group_idx: Optional[Sequence[np.ndarray]] = None,
    _pair_idx: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    _K_flat: Optional[np.ndarray] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact grouped projected-precision multi-output block-Schur PRESS and analytical drives.

    Modes:
      - 'log_rel':       F(x) = -0.5 * log((L + eps_rel * L_ref) / L_ref) + eta_rich * sum a_l log x_l
      - 'add_rescaled':  F(x) = -0.5 * (L / L_ref) + eta_rich * sum a_l log x_l
      - 'add_raw':       F(x) = -0.5 * L + eta_rich * sum a_l log x_l

    Returns (F, L, L_axes, c_total, c_pred, max_cond).
    """
    N, D = Y.shape
    M = len(K_list)
    if _K_flat is not None:
        A = (a[1:] * x[1:]) @ _K_flat
        A = A.reshape(N, N)
        A[np.diag_indices(N)] += float(x[0])
    else:
        A = float(x[0]) * np.eye(N, dtype=np.float64)
        for c in range(M):
            A += float(a[c + 1] * x[c + 1]) * K_list[c]
    A = 0.5 * (A + A.T)

    # Conditioning check via eigenvalues (exact for symmetric matrices)
    ev_A = np.linalg.eigvalsh(A)
    if float(ev_A[0]) <= 0.0:
        return float("-inf"), float("inf"), np.full(D, np.inf), np.zeros(M + 1), np.zeros(M + 1), float("inf")
    cond_A = float(ev_A[-1] / ev_A[0])

    # Exact symmetric inverse Q = M^{-1} and projected precision P = Q - (Q1)(Q1)^T / (1^T Q 1)
    L_chol = np.linalg.cholesky(A)
    Q = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, np.eye(N, dtype=np.float64)))
    Q = 0.5 * (Q + Q.T)
    q1 = np.sum(Q, axis=1)
    s1 = float(np.sum(q1))
    P = Q - np.outer(q1, q1) / s1
    P = 0.5 * (P + P.T)

    PY = P @ Y  # (N, D)
    L_axes = np.zeros(D, dtype=np.float64)
    max_cond = cond_A
    PW_all = np.zeros((N, D), dtype=np.float64)

    # Exact vectorized fast path when ALL groups are size 2 (standard pair calibration splits!)
    if _pair_idx is not None:
        i0, i1 = _pair_idx
        G = len(i0)
        p00 = P[i0, i0]
        p11 = P[i1, i1]
        p01 = P[i0, i1]
        tr = p00 + p11
        det = p00 * p11 - p01 * p01
        disc = np.sqrt(np.maximum((p00 - p11) ** 2 + 4.0 * p01 * p01, 0.0))
        lam_min = 0.5 * (tr - disc)
        lam_max = 0.5 * (tr + disc)
        if float(np.min(lam_min)) <= 0.0 or float(np.min(det)) <= 0.0:
            return float("-inf"), float("inf"), np.full(D, np.inf), np.zeros(M + 1), np.zeros(M + 1), float("inf")
        max_cond = max(max_cond, float(np.max(lam_max / lam_min)))

        inv_det = 1.0 / det
        inv00 = p11 * inv_det
        inv11 = p00 * inv_det
        inv01 = -p01 * inv_det

        py0 = PY[i0, :]  # (G, D)
        py1 = PY[i1, :]  # (G, D)
        e0 = inv00[:, None] * py0 + inv01[:, None] * py1
        e1 = inv01[:, None] * py0 + inv11[:, None] * py1
        w0 = inv00[:, None] * e0 + inv01[:, None] * e1
        w1 = inv01[:, None] * e0 + inv11[:, None] * e1

        L_axes = np.sum(e0 * e0 + e1 * e1, axis=0) / (float(G) * 2.0 * v_scales)
        scales = 1.0 / (float(D) * float(G) * 2.0 * v_scales)
        w0s = w0 * scales[None, :]
        w1s = w1 * scales[None, :]
        PW_all[i0, :] = w0s
        PW_all[i1, :] = w1s

        # Block-sparse H_blk action on P: (P @ H_blk)[:, i0] = P[:, i0]*h00 + P[:, i1]*h10
        h00 = 2.0 * np.sum(w0s * e0, axis=1)
        h11 = 2.0 * np.sum(w1s * e1, axis=1)
        h01 = np.sum(w0s * e1 + e0 * w1s, axis=1)
        PH = np.empty((N, N), dtype=np.float64)
        P_i0 = P[:, i0]
        P_i1 = P[:, i1]
        PH[:, i0] = P_i0 * h00[None, :] + P_i1 * h01[None, :]
        PH[:, i1] = P_i0 * h01[None, :] + P_i1 * h11[None, :]
        PHP = PH @ P
    else:
        group_idx = _group_idx if _group_idx is not None else [np.where(groups == g)[0] for g in np.unique(groups)]
        G = len(group_idx)
        H_blk = np.zeros((N, N), dtype=np.float64)
        for idx in group_idx:
            ng = len(idx)
            Pgg = P[np.ix_(idx, idx)]
            Pgg = 0.5 * (Pgg + Pgg.T)
            ev_g = np.linalg.eigvalsh(Pgg)
            if float(ev_g[0]) <= 0.0:
                return float("-inf"), float("inf"), np.full(D, np.inf), np.zeros(M + 1), np.zeros(M + 1), float("inf")
            max_cond = max(max_cond, float(ev_g[-1] / ev_g[0]))
            Eg = np.linalg.solve(Pgg, PY[idx, :])  # (ng, D)
            Wg = np.linalg.solve(Pgg, Eg)          # (ng, D)
            for k in range(D):
                L_axes[k] += float(np.dot(Eg[:, k], Eg[:, k])) / (float(G) * float(ng) * float(v_scales[k]))
            scales = 1.0 / (float(D) * float(G) * float(ng) * v_scales)  # (D,)
            Wg_s = Wg * scales[None, :]
            PW_all[idx, :] += Wg_s
            H_blk[np.ix_(idx, idx)] += Wg_s @ Eg.T + Eg @ Wg_s.T
        PHP = P @ H_blk @ P

    L_mean = float(np.mean(L_axes))
    # Assemble exact symmetric S_L = P @ H_blk @ P - (P @ PW_all @ PY^T + PY @ (P @ PW_all)^T)
    P_PW = P @ PW_all  # (N, D)
    term_y = P_PW @ PY.T
    S_L = PHP - (term_y + term_y.T)

    dL_dx = np.zeros(M + 1, dtype=np.float64)
    dL_dx[0] = float(a[0]) * float(np.trace(S_L))
    if _K_flat is not None:
        dL_dx[1:] = a[1:] * (_K_flat @ S_L.ravel())
    else:
        for c in range(M):
            dL_dx[c + 1] = float(a[c + 1]) * float(np.sum(S_L * K_list[c]))

    Lref = float(L_mean) if L_ref is None else float(L_ref)
    if mode == "log_rel":
        F_pred = -0.5 * math.log((L_mean + eps_rel * Lref) / Lref)
        pref = -0.5 / (L_mean + eps_rel * Lref)
    elif mode == "add_rescaled":
        F_pred = -0.5 * (L_mean / Lref)
        pref = -0.5 / Lref
    elif mode == "add_raw":
        F_pred = -0.5 * L_mean
        pref = -0.5
    else:
        raise ValueError(f"Unknown mode: {mode}")

    c_pred = pref * (dL_dx / a)
    c_rich = (eta_rich / x) if eta_rich > 0.0 else np.zeros(M + 1, dtype=np.float64)
    c_total = c_pred + c_rich
    F_total = F_pred + (eta_rich * float(np.sum(a * np.log(x))) if eta_rich > 0.0 else 0.0)
    return F_total, L_mean, L_axes, c_total, c_pred, max_cond


# ---------------------------------------------------------------------------
# 4. Certified Conserved-Budget Midpoint ODE Integrator (Zero Clipping!)
# ---------------------------------------------------------------------------

def _predict_projected_ridge(
    K_cal_list: Sequence[np.ndarray],
    K_q_list: Sequence[np.ndarray],
    x: np.ndarray,
    a: np.ndarray,
    Y_cal: np.ndarray,
) -> np.ndarray:
    """Exact unpenalized-intercept multi-output ridge readout matching projected precision P."""
    N = Y_cal.shape[0]
    M = len(K_cal_list)
    A = float(x[0]) * np.eye(N, dtype=np.float64)
    Kq = np.zeros((K_q_list[0].shape[0], N), dtype=np.float64)
    for c in range(M):
        w = float(a[c + 1] * x[c + 1])
        A += w * K_cal_list[c]
        Kq += w * K_q_list[c]
    A = 0.5 * (A + A.T)
    L_ch = np.linalg.cholesky(A)
    Q_Y = np.linalg.solve(L_ch.T, np.linalg.solve(L_ch, Y_cal))
    q1 = np.linalg.solve(L_ch.T, np.linalg.solve(L_ch, np.ones(N, dtype=np.float64)))
    s1 = float(np.sum(q1))
    b = (np.ones(N, dtype=np.float64) @ Q_Y) / s1  # (D,)
    alpha = Q_Y - np.outer(q1, b)  # P @ Y_cal
    return b[None, :] + Kq @ alpha


def compute_oob_oof_predictions(
    K_cal_list: Sequence[np.ndarray],
    x: np.ndarray,
    a: np.ndarray,
    Y_cal: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    """Exact calibration out-of-component predictions Y_hat_{-g}(g) = Y_g - P_{gg}^{-1} (P Y)_g."""
    N, D = Y_cal.shape
    M = len(K_cal_list)
    A = float(x[0]) * np.eye(N, dtype=np.float64)
    for c in range(M):
        A += float(a[c + 1] * x[c + 1]) * K_cal_list[c]
    A = 0.5 * (A + A.T)
    L_ch = np.linalg.cholesky(A)
    Q = np.linalg.solve(L_ch.T, np.linalg.solve(L_ch, np.eye(N, dtype=np.float64)))
    q1 = np.sum(Q, axis=1)
    P = Q - np.outer(q1, q1) / float(np.sum(q1))
    PY = P @ Y_cal
    oof = np.zeros_like(Y_cal)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        Eg = np.linalg.solve(0.5 * (P[np.ix_(idx, idx)] + P[np.ix_(idx, idx)].T), PY[idx, :])
        oof[idx, :] = Y_cal[idx, :] - Eg
    return oof


def _matrix_and_block_cond(
    A: np.ndarray,
    group_idx: Sequence[np.ndarray],
    pair_idx: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> float:
    """Exact conditioning max(cond(M), max_g cond(P_{gg})) for shadow paths matching live paths."""
    N = A.shape[0]
    ev_A = np.linalg.eigvalsh(A)
    if float(ev_A[0]) <= 0.0:
        return float("inf")
    max_cond = float(ev_A[-1] / ev_A[0])
    L_chol = np.linalg.cholesky(A)
    Q = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, np.eye(N, dtype=np.float64)))
    Q = 0.5 * (Q + Q.T)
    q1 = np.sum(Q, axis=1)
    P = Q - np.outer(q1, q1) / float(np.sum(q1))
    P = 0.5 * (P + P.T)
    if pair_idx is not None:
        i0, i1 = pair_idx
        p00, p11, p01 = P[i0, i0], P[i1, i1], P[i0, i1]
        tr = p00 + p11
        disc = np.sqrt(np.maximum((p00 - p11) ** 2 + 4.0 * p01 * p01, 0.0))
        lam_min = 0.5 * (tr - disc)
        lam_max = 0.5 * (tr + disc)
        if float(np.min(lam_min)) <= 0.0:
            return float("inf")
        max_cond = max(max_cond, float(np.max(lam_max / lam_min)))
    else:
        for idx in group_idx:
            Pgg = 0.5 * (P[np.ix_(idx, idx)] + P[np.ix_(idx, idx)].T)
            ev_g = np.linalg.eigvalsh(Pgg)
            if float(ev_g[0]) <= 0.0:
                return float("inf")
            max_cond = max(max_cond, float(ev_g[-1] / ev_g[0]))
    return max_cond


def integrate_certified_clr(
    K_list: Sequence[np.ndarray],
    Y: np.ndarray,
    groups: np.ndarray,
    x_start: Optional[np.ndarray] = None,
    mode: str = "log_rel",
    shadow: str = "none",  # 'none' | 'frozen_total' | 'frozen_pred_live_rich'
    gamma_only: bool = False,
    T: float = FLOW_HORIZON_T,
    steps: int = FLOW_STEPS_NOM,
    eta_rich: Optional[float] = None,
    eps_rel: float = REL_FLOOR_EPS,
    checkpoint_times: Optional[Sequence[float]] = None,
    L_ref_override: Optional[float] = None,
    run_refinement: bool = True,
) -> Dict[str, object]:
    """Certified explicit midpoint integrator for conserved-budget living CLR.
    ZERO amplitude clipping, ZERO post-step renormalization, deterministic bisection up to MAX_BISECT=20.
    """
    M = len(K_list)
    a = np.array([1.0] + [1.0 / float(M)] * M, dtype=np.float64)
    B_budget = 2.0
    group_idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    G = len(group_idx)
    pair_idx = (
        (np.array([idx[0] for idx in group_idx], dtype=np.int64), np.array([idx[1] for idx in group_idx], dtype=np.int64))
        if all(len(idx) == 2 for idx in group_idx)
        else None
    )
    K_flat = np.stack([np.asarray(K, dtype=np.float64).ravel() for K in K_list], axis=0)
    eta_r = (1.0 / float(G)) if eta_rich is None else float(eta_rich)
    v_scales = compute_equal_component_variances(Y, groups)

    # L_ref is defined once at uniform x = 1 for the calibration environment!
    if L_ref_override is not None:
        L_ref = float(L_ref_override)
    else:
        _, L_ref, _, _, _, _ = grouped_projected_press_and_grad(
            K_list, np.ones(M + 1, dtype=np.float64), a, Y, groups, v_scales,
            L_ref=None, eps_rel=eps_rel, eta_rich=0.0, mode=mode,
            _group_idx=group_idx, _pair_idx=pair_idx, _K_flat=K_flat,
        )

    x0 = np.ones(M + 1, dtype=np.float64) if x_start is None else np.asarray(x_start, dtype=np.float64).copy()
    p_fixed = (a[1:] * x0[1:]) / float(np.sum(a[1:] * x0[1:]))

    F0, L0, L0_ax, c0_tot, c0_pred, cond0 = grouped_projected_press_and_grad(
        K_list, x0, a, Y, groups, v_scales, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_r, mode=mode,
        _group_idx=group_idx, _pair_idx=pair_idx, _K_flat=K_flat,
    )

    def _amp_ok(xv: np.ndarray) -> bool:
        return float(np.min(xv)) > CERT_MIN_AMP

    def _eval_obj_and_rhs(xv: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray, float]:
        if not _amp_ok(xv):
            return float("-inf"), float("inf"), np.zeros(M + 1), np.zeros(M + 1), float("inf")
        if abs(float(np.sum(a * xv)) - B_budget) > CERT_BUDGET_TOL:
            return float("-inf"), float("inf"), np.zeros(M + 1), np.zeros(M + 1), float("inf")

        if shadow == "frozen_total":
            # Certify against own linear shadow potential L_shadow(x) = sum a_l x_l c0_tot_l
            obj = float(np.sum(a * xv * c0_tot))
            cd = c0_tot
            A = ((a[1:] * xv[1:]) @ K_flat).reshape(Y.shape[0], Y.shape[0])
            A[np.diag_indices(Y.shape[0])] += float(xv[0])
            cnd = _matrix_and_block_cond(0.5 * (A + A.T), group_idx, pair_idx)
            L_val = float("nan")
        elif shadow == "frozen_pred_live_rich":
            obj = float(np.sum(a * xv * c0_pred)) + (eta_r * float(np.sum(a * np.log(xv))) if eta_r > 0.0 else 0.0)
            cd = c0_pred + (eta_r / xv if eta_r > 0.0 else 0.0)
            A = ((a[1:] * xv[1:]) @ K_flat).reshape(Y.shape[0], Y.shape[0])
            A[np.diag_indices(Y.shape[0])] += float(xv[0])
            cnd = _matrix_and_block_cond(0.5 * (A + A.T), group_idx, pair_idx)
            L_val = float("nan")
        else:
            obj, L_val, _, cd, _, cnd = grouped_projected_press_and_grad(
                K_list, xv, a, Y, groups, v_scales, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_r, mode=mode,
                _group_idx=group_idx, _pair_idx=pair_idx, _K_flat=K_flat,
            )

        mob = bessel_mobility(xv)
        if gamma_only:
            # Exact 1D projected CLR holding composition p_fixed constant (DrivenPauliLattice Thm 8)
            c_bar = float(np.sum(p_fixed * cd[1:]))
            inv_mob_eff = (1.0 / max(float(mob[0]), 1e-18)) + float(
                np.sum((p_fixed * p_fixed) / np.maximum(a[1:] * mob[1:], 1e-18))
            )
            du = (float(cd[0]) - c_bar) / inv_mob_eff
            vel = np.empty(M + 1, dtype=np.float64)
            vel[0] = du
            vel[1:] = -du * p_fixed / a[1:]
        else:
            mu = float(np.sum(a * mob * cd) / np.sum(a * mob))
            vel = mob * (cd - mu)
        return obj, L_val, vel, cd, cnd

    def _run_pass(n_steps: int) -> dict:
        dt_base = float(T) / float(n_steps)
        # Scale embedded midpoint-Heun local error tolerances by (steps/n_steps)^2 so 2x-step refinement is 4x tighter!
        scale2 = (float(steps) / float(n_steps)) ** 2
        loc_tol = CERT_LOCAL_MID_HEUN_TOL * scale2
        loc_df_tol = CERT_LOCAL_DF_TOL * scale2
        x = x0.copy()
        obj_cur, L_cur, vel_cur, cd_cur, cond_cur = _eval_obj_and_rhs(x)
        t_cur = 0.0
        max_budget_err = abs(float(np.sum(a * x)) - B_budget)
        min_amp = float(np.min(x))
        max_cond = cond_cur
        total_bisections = 0
        failed_reason = ""

        # Checkpoint schedule
        cp_times = sorted(float(tt) for tt in (checkpoint_times if checkpoint_times is not None else [0.0, T]))
        cp_states: Dict[float, np.ndarray] = {}
        if abs(cp_times[0] - 0.0) <= 1e-12:
            cp_states[cp_times[0]] = x.copy()
        next_cp_idx = 1 if (cp_times and abs(cp_times[0] - 0.0) <= 1e-12) else 0

        # Build exact sub-segment boundaries hitting every checkpoint cleanly
        step_targets: List[float] = []
        for s_i in range(1, n_steps + 1):
            step_targets.append(float(s_i) * dt_base)
        for tt in cp_times:
            if 0.0 < tt < T and all(abs(tt - st) > 1e-11 for st in step_targets):
                step_targets.append(tt)
        step_targets = sorted(step_targets)

        h_cur = dt_base
        clean_streak = 0
        total_microsteps = 0
        max_microsteps = max(20000, n_steps * 80)
        max_total_bisections = max(40000, n_steps * 160)
        boundary_exit = False
        for t_goal in step_targets:
            while t_cur < t_goal - 1e-12:
                if total_microsteps >= max_microsteps or total_bisections >= max_total_bisections:
                    failed_reason = f"subdivision_budget_exhausted_at_t={t_cur:.6f}"
                    boundary_exit = True
                    break
                h_try = min(h_cur, t_goal - t_cur)
                h = h_try
                accepted = False
                for b_depth in range(MAX_BISECT + 1):
                    # Reject steps smaller than floating-point time resolution (P0-3 fix!)
                    if (t_cur + h) <= t_cur or h <= 1e-12:
                        boundary_exit = True
                        break
                    xm = x + 0.5 * h * vel_cur
                    b_err_m = abs(float(np.sum(a * xm)) - B_budget)
                    if _amp_ok(xm) and b_err_m <= CERT_BUDGET_TOL:
                        obj_m, _, vel_m, _, cond_m = _eval_obj_and_rhs(xm)
                        if math.isfinite(obj_m) and cond_m < CERT_MAX_COND:
                            xn = x + h * vel_m
                            b_err = abs(float(np.sum(a * xn)) - B_budget)
                            if _amp_ok(xn) and b_err <= CERT_BUDGET_TOL:
                                obj_n, L_n, vel_n, cd_n, cond_n = _eval_obj_and_rhs(xn)
                                diff_mh = xn - (x + 0.5 * h * (vel_cur + vel_n))
                                loc_err = float(np.max(np.abs(diff_mh)))
                                loc_df = abs(float(np.sum(a * cd_n * diff_mh)))
                                if (
                                    math.isfinite(obj_n)
                                    and cond_n < CERT_MAX_COND
                                    and (obj_n >= obj_cur - CERT_ASCENT_TOL)
                                    and (loc_err <= loc_tol)
                                    and (loc_df <= loc_df_tol)
                                ):
                                    x = xn
                                    obj_cur = obj_n
                                    L_cur = L_n
                                    vel_cur = vel_n
                                    t_cur += h
                                    total_microsteps += 1
                                    max_budget_err = max(max_budget_err, b_err_m, b_err)
                                    min_amp = min(min_amp, float(np.min(x)))
                                    max_cond = max(max_cond, cond_m, cond_n)
                                    accepted = True
                                    if b_depth == 0:
                                        if loc_err <= 0.15 * loc_tol and loc_df <= 0.15 * loc_df_tol and abs(h - h_cur) <= 1e-12:
                                            clean_streak += 1
                                            if clean_streak >= 4:
                                                h_cur = min(dt_base, 1.5 * h_cur)
                                                clean_streak = 0
                                    else:
                                        h_cur = min(h_cur, h)
                                        clean_streak = 0
                                    break
                    h *= 0.5
                    total_bisections += 1
                if not accepted:
                    failed_reason = (
                        f"boundary_or_nonadvancing_exit_at_t={t_cur:.6f}"
                        if boundary_exit
                        else f"bisection_exhausted_at_t={t_cur:.6f}"
                    )
                    boundary_exit = True
                    break
            if failed_reason:
                break
            while next_cp_idx < len(cp_times) and abs(t_cur - cp_times[next_cp_idx]) <= 1e-9:
                cp_states[cp_times[next_cp_idx]] = x.copy()
                next_cp_idx += 1

        # Evaluate true objective F_true and PRESS L_true at final state x (last strictly interior state if boundary_exit!)
        F_end, L_end, L_end_ax, _, _, cond_end = grouped_projected_press_and_grad(
            K_list, x, a, Y, groups, v_scales, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_r, mode=mode,
            _group_idx=group_idx, _pair_idx=pair_idx, _K_flat=K_flat,
        )
        interior_valid = (
            _amp_ok(x)
            and (min_amp > CERT_MIN_AMP)
            and (max_budget_err <= CERT_BUDGET_TOL)
            and (max_cond < CERT_MAX_COND)
            and (cond_end < CERT_MAX_COND)
            and math.isfinite(F_end)
            and math.isfinite(L_end)
        )
        ok = (failed_reason == "") and interior_valid and (abs(t_cur - float(T)) <= 1e-9)
        return {
            "x_end": x,
            "F_end": F_end,
            "obj_end": obj_cur,
            "L_end": L_end,
            "L_end_axes": L_end_ax,
            "min_amp": min_amp,
            "max_budget_err": max_budget_err,
            "max_cond": max(max_cond, cond_end),
            "bisections": total_bisections,
            "microsteps": total_microsteps,
            "t_completed": t_cur,
            "boundary_exit": boundary_exit,
            "interior_valid": interior_valid,
            "ok": ok,
            "failed_reason": failed_reason,
            "cp_states": cp_states,
        }

    nom = _run_pass(steps)
    dx_inf = float("nan")
    dF = float("nan")
    ref_ok = False
    ref_res = None
    if run_refinement and nom["ok"]:
        ref_res = _run_pass(steps * 2)
        dx_inf = float(np.max(np.abs(nom["x_end"] - ref_res["x_end"])))
        dF = abs(float(nom["obj_end"]) - float(ref_res["obj_end"]))
        ref_ok = bool(ref_res["ok"]) and (dx_inf <= CERT_REFINE_DX_INF) and (dF <= CERT_REFINE_DF)

    x_end = nom["x_end"]
    p_end = (a[1:] * x_end[1:]) / float(np.sum(a[1:] * x_end[1:]))
    lam_end = float(x_end[0] / (B_budget - x_end[0]))
    certified = bool(run_refinement and nom["ok"] and ref_ok)
    return {
        "certified": certified,
        "nominal_ok": bool(nom["ok"]),
        "boundary_exit": bool(nom["boundary_exit"]),
        "interior_valid": bool(nom["interior_valid"]),
        "t_completed": float(nom["t_completed"]),
        "mode": mode,
        "shadow": shadow,
        "gamma_only": bool(gamma_only),
        "eta_rich": eta_r,
        "eps_rel": eps_rel,
        "L_ref": L_ref,
        "L_start": L0,
        "L_end": float(nom["L_end"]),
        "L_end_axes": [float(v) for v in nom["L_end_axes"]],
        "F_start": float(F0),
        "F_end": float(nom["F_end"]),
        "x_start": x0.tolist(),
        "x_end": x_end.tolist(),
        "p_end": p_end.tolist(),
        "lam_end": lam_end,
        "min_amp": float(nom["min_amp"]),
        "max_budget_err": float(nom["max_budget_err"]),
        "max_cond": float(nom["max_cond"]),
        "bisections": int(nom["bisections"]),
        "microsteps": int(nom["microsteps"]),
        "refine_checked": bool(run_refinement and nom["ok"]),
        "refine_dx_inf": None if not math.isfinite(dx_inf) else dx_inf,
        "refine_dF": None if not math.isfinite(dF) else dF,
        "failed_reason": (
            nom["failed_reason"]
            if not nom["ok"]
            else ("refinement_not_run" if not run_refinement else ("" if ref_ok else "refinement_tolerance"))
        ),
        "_x_end_arr": x_end,
        "_a_arr": a,
        "_cp_states": nom["cp_states"],
        "_ref_cp_states": ref_res["cp_states"] if ref_res is not None else None,
    }


# ---------------------------------------------------------------------------
# 5. Static, LOO-CV, KTA, Per-Axis, & Static-Optimized Comparators
# ---------------------------------------------------------------------------

def solve_grouped_loocv_1d(
    K_list: Sequence[np.ndarray],
    p_weights: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Deterministic global 1D minimization of exact grouped projected PRESS over log10(lam) in [-6, 6]."""
    M = len(K_list)
    a = np.array([1.0] + [1.0 / float(M)] * M, dtype=np.float64)
    p = np.asarray(p_weights, dtype=np.float64)
    p = p / float(np.sum(p))
    v_scales = compute_equal_component_variances(Y, groups)

    # Pre-combine K_mix = sum p_c K_c so 241 evaluations are fast!
    K_mix = np.zeros_like(K_list[0])
    for c in range(M):
        K_mix += float(p[c]) * K_list[c]
    a_1 = np.array([1.0, 1.0], dtype=np.float64)

    best_L = float("inf")
    best_lam = 1.0
    for lg in LOOCV_LOG10_GRID:
        lam = 10.0 ** float(lg)
        u0 = 2.0 * lam / (1.0 + lam)
        x1 = np.array([u0, 2.0 - u0], dtype=np.float64)
        _, L_val, _, _, _, cnd = grouped_projected_press_and_grad(
            [K_mix], x1, a_1, Y, groups, v_scales, mode="add_raw"
        )
        if cnd < CERT_MAX_COND and L_val < best_L - 1e-14:
            best_L = L_val
            best_lam = lam

    u0 = 2.0 * best_lam / (1.0 + best_lam)
    x_best = np.empty(M + 1, dtype=np.float64)
    x_best[0] = u0
    x_best[1:] = (2.0 - u0) * p / a[1:]
    return x_best, best_lam, best_L


def compute_kta_weights(K_list: Sequence[np.ndarray], Y: np.ndarray) -> np.ndarray:
    """Reference-only centered Kernel Target Alignment weights (uniform fallback if all zero)."""
    N = Y.shape[0]
    H = np.eye(N, dtype=np.float64) - np.ones((N, N), dtype=np.float64) / float(N)
    Yc = H @ Y
    Gy = Yc @ Yc.T
    ny = float(np.linalg.norm(Gy, "fro"))
    scores = np.zeros(len(K_list), dtype=np.float64)
    for i, K in enumerate(K_list):
        Kc = H @ K @ H
        nk = float(np.linalg.norm(Kc, "fro"))
        if nk > 1e-18 and ny > 1e-18:
            scores[i] = max(0.0, float(np.sum(Kc * Gy) / (nk * ny)))
    s = float(np.sum(scores))
    return (scores / s) if s > 1e-18 else np.full(len(K_list), 1.0 / float(len(K_list)), dtype=np.float64)


def solve_static_joint_opt(
    K_list: Sequence[np.ndarray],
    Y: np.ndarray,
    groups: np.ndarray,
    eps_rel: float = REL_FLOOR_EPS,
    eta_rich: Optional[float] = None,
    L_ref_override: Optional[float] = None,
) -> Dict[str, object]:
    """Static L-BFGS-B optimization of the EXACT SAME relative-floor Log-Mean-PRESS objective F(x)
    over log-simplex coordinates z in R^{M+1} (x_l = 2 * softmax(z)_l / a_l) as a strong static benchmark!
    """
    M = len(K_list)
    a = np.array([1.0] + [1.0 / float(M)] * M, dtype=np.float64)
    G = len(np.unique(groups))
    eta_r = (1.0 / float(G)) if eta_rich is None else float(eta_rich)
    v_scales = compute_equal_component_variances(Y, groups)
    if L_ref_override is not None:
        L_ref = float(L_ref_override)
    else:
        _, L_ref, _, _, _, _ = grouped_projected_press_and_grad(
            K_list, np.ones(M + 1, dtype=np.float64), a, Y, groups, v_scales, mode="log_rel"
        )

    def _z_to_x(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        zm = z - np.max(z)
        ez = np.exp(np.clip(zm, -40.0, 0.0))
        q = ez / float(np.sum(ez))
        return 2.0 * q / a, q

    def _fun_and_grad(z: np.ndarray) -> Tuple[float, np.ndarray]:
        xv, q = _z_to_x(z)
        if float(np.min(xv)) <= 1e-11:
            return 1e6, np.zeros_like(z)
        F_val, _, _, c_tot, _, cnd = grouped_projected_press_and_grad(
            K_list, xv, a, Y, groups, v_scales, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_r, mode="log_rel"
        )
        if not math.isfinite(F_val) or cnd >= CERT_MAX_COND:
            return 1e6, np.zeros_like(z)
        # dF/dz_j = sum_l (a_l c_tot_l) dx_l/dz_j; dx_l/dz_j = (2/a_l) q_l (delta_{lj} - q_j)
        # => dF/dz_j = 2 q_j (c_tot_j - sum_l q_l c_tot_l)
        g_z = 2.0 * q * (c_tot - float(np.sum(q * c_tot)))
        return -float(F_val), -g_z

    z0 = np.log(a / 2.0)  # corresponds exactly to x = 1!
    res = minimize(_fun_and_grad, z0, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-12})
    x_opt, _ = _z_to_x(res.x)
    F_opt, L_opt, L_ax, _, _, _ = grouped_projected_press_and_grad(
        K_list, x_opt, a, Y, groups, v_scales, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_r, mode="log_rel"
    )
    p_opt = (a[1:] * x_opt[1:]) / float(np.sum(a[1:] * x_opt[1:]))
    return {
        "x_end": x_opt.tolist(),
        "p_end": p_opt.tolist(),
        "lam_end": float(x_opt[0] / (2.0 - x_opt[0])),
        "F_end": float(F_opt),
        "L_end": float(L_opt),
        "success": bool(res.success),
        "_x_end_arr": x_opt,
        "_a_arr": a,
    }


def predict_from_state(
    K_cal_list: Sequence[np.ndarray],
    K_q_list: Sequence[np.ndarray],
    x: np.ndarray,
    Y_cal: np.ndarray,
) -> np.ndarray:
    M = len(K_cal_list)
    a = np.array([1.0] + [1.0 / float(M)] * M, dtype=np.float64)
    return _predict_projected_ridge(K_cal_list, K_q_list, np.asarray(x, dtype=np.float64), a, Y_cal)


# ---------------------------------------------------------------------------
# 6. Exact Statistical Inference (Component Sign-Flips, Bootstrap CIs, Holm)
# ---------------------------------------------------------------------------

def paired_component_signflip_and_boot(
    diff_per_unit: np.ndarray,
    groups: np.ndarray,
    threshold_delta: float = 0.0,
    n_perm: int = 9999,
    seed: int = 20261221,
) -> Dict[str, object]:
    """Paired component-level sign-flip randomization test AND intact-component bootstrap 95% CI.
    Exact finite-sample validity holds under symmetry/exchangeability of shifted component contrasts
    (d_g - threshold_delta) around 0; for shifted discrete contrasts, serves as a nonparametric
    randomization summary complemented by intact-component bootstrap CIs (Astra R1 P1-5).
    """
    uniq_g = np.unique(groups)
    G = len(uniq_g)
    comp_d = np.array([float(np.mean(diff_per_unit[groups == g])) for g in uniq_g], dtype=np.float64)
    shifted = comp_d - float(threshold_delta)
    obs = float(np.mean(comp_d))
    obs_shift = float(np.mean(shifted))
    tie_tol = max(1e-12, 1e-12 * float(np.sum(np.abs(shifted))))

    rng = np.random.default_rng(seed)
    # Paired sign-flips for H0: E[shifted] <= 0
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, G))
    perm_means = (signs @ shifted) / float(G)
    p_signflip = float((1 + int(np.sum(perm_means >= obs_shift - tie_tol))) / (n_perm + 1))

    # Intact-component bootstrap 95% CI
    rng_b = np.random.default_rng(seed + 100003)
    idx_b = rng_b.integers(0, G, size=(n_perm, G))
    boot_means = np.mean(comp_d[idx_b], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    return {
        "n_components": int(G),
        "obs": obs,
        "threshold": float(threshold_delta),
        "p_value": p_signflip,
        "ci95": [ci_lo, ci_hi],
    }


def weighted_stratified_signflip_and_boot(
    strata: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    threshold_delta: float = 0.0,
    n_perm: int = 9999,
    seed: int = 20261221,
) -> Dict[str, object]:
    """Paired component sign-flip randomization test & stratified intact-component bootstrap 95% CI
    for a convex combination sum_s weight_s * mean_{g in s}(diff_g) across mutually disjoint strata
    (finite-sample exact under symmetry of shifted component contrasts around threshold_delta).
    """
    comp_diffs: List[np.ndarray] = []
    comp_weights: List[np.ndarray] = []
    stratum_w: List[float] = []
    total_w = 0.0
    for diff_u, grps_u, w_s in strata:
        uniq_g = np.unique(grps_u)
        G_s = len(uniq_g)
        cd = np.array([float(np.mean(diff_u[grps_u == g])) for g in uniq_g], dtype=np.float64)
        comp_diffs.append(cd)
        comp_weights.append(np.full(G_s, float(w_s) / float(G_s), dtype=np.float64))
        stratum_w.append(float(w_s))
        total_w += float(w_s)
    require(abs(total_w - 1.0) <= 1e-12, f"Strata weights must sum to 1, got {total_w}")

    all_d = np.concatenate(comp_diffs, axis=0)
    all_w = np.concatenate(comp_weights, axis=0)
    G_tot = len(all_d)
    shifted = all_d - float(threshold_delta)
    obs = float(np.sum(all_w * all_d))
    obs_shift = float(np.sum(all_w * shifted))
    tie_tol = max(1e-12, 1e-12 * float(np.sum(np.abs(all_w * shifted))))

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, G_tot))
    perm_vals = signs @ (all_w * shifted)
    p_signflip = float((1 + int(np.sum(perm_vals >= obs_shift - tie_tol))) / (n_perm + 1))

    rng_b = np.random.default_rng(seed + 100003)
    boot_vals = np.zeros(n_perm, dtype=np.float64)
    for cd, w_s in zip(comp_diffs, stratum_w):
        Gs = len(cd)
        idx_b = rng_b.integers(0, Gs, size=(n_perm, Gs))
        boot_vals += w_s * np.mean(cd[idx_b], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))
    return {
        "n_components": int(G_tot),
        "obs": obs,
        "threshold": float(threshold_delta),
        "p_value": p_signflip,
        "ci95": [ci_lo, ci_hi],
    }


def holm_bonferroni(raw_p: Dict[str, float]) -> Dict[str, float]:
    keys = sorted(raw_p.keys(), key=lambda k: (raw_p[k], k))
    m = len(keys)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, k in enumerate(keys):
        val = min(1.0, float(raw_p[k]) * float(m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return {k: adj[k] for k in sorted(raw_p.keys())}
