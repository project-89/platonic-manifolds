"""Deterministic offline confirmatory evaluator, Holm-6 verifier, and receipt generator
for M3D-24 (multisite01).

Zero neural networks in molecular feature extraction or living CLR (dK/dt != 0).
Reuses M3D-23's sealed molecule-independent dual-7B GPU dose-response curves for G6.
Supports `--verify` for exact byte-for-byte reproducibility verification under `-B -O`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .adapter import ROOT, digest, require
from .multisite_cohort import OUT_DIR, verify_multisite_inputs
from .multisite_physics import (
    AC_CHANNELS,
    CERT_REFINE_DINT,
    FLOW_HORIZON_T,
    FLOW_STEPS_NOM,
    ODD_CHANNELS,
    RC_CHANNELS,
    SWITCH_CHECKPOINTS_N,
    build_kernel_bank,
    compute_kta_weights,
    compute_oob_oof_predictions,
    eval_channel_kernel,
    fit_anchor_channel_transforms,
    holm_bonferroni,
    integrate_certified_clr,
    paired_component_signflip_and_boot,
    predict_from_state,
    solve_grouped_loocv_1d,
    solve_static_joint_opt,
    weighted_stratified_signflip_and_boot,
)
from .multisite_view import render_multisite_html
from .ring3d_analyze import _scores_to_grid_idx
from .ring3d_physics import (
    bernoulli_kl_upper_pvalue,
    component_equal_weight_means,
    fit_zero_intercept_scalar_ridge,
)
from .ring3d_prompts import RING_SETS, SHARED_SETS, verify_prompt_integrity
from .stereo3d_analyze import (
    CANCEL_RATE_LIMIT,
    HOLM_ALPHA,
    _score_llm_block,
    _score_mol_metrics,
    _sign_only_from_scores,
    _strip_private,
)
from .stereo3d_physics import LAM_RIDGE

N_PERM = 9999
N_SHAM_DRAWS = 16
MIN_MULTISITE_COMP_FLOOR = 100

SEED_G1_SHAM = 20262401
SEED_G1_TEST = 20262410
SEED_G2_SHAM = 20262420
SEED_G2_TEST = 20262430
SEED_G3_TEST = 20262440
SEED_G5_TEST = 20262450
SEED_G6_TEST = 20262460

MS_FEAT_KEYS = (
    "Blind_2D_ap",
    "Blind_2D_tt",
    "Blind_2D_ph",
    "Blind_2D_mo",
    "desc_15d",
    "NB_Ring",
    "NB_Alkene",
    "NB_Pooled",
    "LP_Ring",
    "LP_Alkene",
    "LP_Pooled",
    "Chiral_Acyclic",
    "Chiral_Ring",
    "Chiral_All",
    "Global_Spec3D",
    "Metric_3D2D",
    "tuple2_nb",
    "tuple2_lp",
    "tuple2_suff",
)

G1_REQUIRED_CONTROLS = (
    "static_unif",
    "cav_gamma_only",
    "cav_gamma_matched",
    "kridge_loocv",
    "kta_static",
    "cav_shadow",
    "cav_shadow_live_rich",
    "cav_sham",
    "cav_additive_rescaled",
)

G2_REQUIRED_CONTROLS = (
    "wrong_env_frozen",
    "switch_gamma_only",
    "switch_shadow",
    "switch_sham",
)


def _extract_split(npz: Any, prefix: str) -> Dict[str, np.ndarray]:
    return {k: np.asarray(npz[f"{prefix}__{k}"]) for k in MS_FEAT_KEYS}


def _concat_splits(parts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in MS_FEAT_KEYS}


def _eval_bounded_kl(vals_pp: np.ndarray, groups: np.ndarray, threshold: float) -> Dict[str, Any]:
    comp_means, _ = component_equal_weight_means(vals_pp, groups)
    obs = float(np.mean(comp_means))
    p_kl = bernoulli_kl_upper_pvalue(obs, threshold, len(comp_means))
    return {"obs": obs, "threshold": float(threshold), "p_kl": p_kl, "n_components": int(len(comp_means))}


def _component_permute_Y(Y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Registered component-permuted sham null (Astra R1 P1-2):
    Permutes equal-size structural component label blocks across components AND independently
    randomizes row order inside each component block so row-packing (pos, neg) leaks zero
    orientation, while preserving exact marginal distributions, active-flip counts, spectator
    balance, and equal-component target variances v_k!
    """
    rng = np.random.default_rng(seed)
    Y_sh = np.empty_like(Y)
    uniq_g = np.unique(groups)
    by_sz: Dict[int, List[np.ndarray]] = {}
    for g in uniq_g:
        idx = np.where(groups == g)[0]
        by_sz.setdefault(len(idx), []).append(idx)
    for sz, idx_list in sorted(by_sz.items()):
        perm = rng.permutation(len(idx_list))
        for dst_i, src_i in enumerate(perm):
            src_block = Y[idx_list[int(src_i)], :]
            if sz > 1:
                row_perm = rng.permutation(sz)
                src_block = src_block[row_perm, :]
            Y_sh[idx_list[dst_i], :] = src_block
    return Y_sh


def _is_mirror_enantiomer_pair(pos_smi: str, neg_smi: str) -> bool:
    """Test whether neg_smi is the exact global mirror image (enantiomer) of pos_smi by
    inverting every tetrahedral center in pos_smi and comparing canonical isomeric SMILES (P1-3).
    """
    mp = Chem.MolFromSmiles(pos_smi)
    mn = Chem.MolFromSmiles(neg_smi)
    if mp is None or mn is None:
        return False
    for a in mp.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    inv_smi = Chem.MolToSmiles(mp, isomericSmiles=True, canonical=True)
    neg_can = Chem.MolToSmiles(mn, isomericSmiles=True, canonical=True)
    return inv_smi == neg_can


def _pair_axis_metrics(s_pos: np.ndarray, s_neg: np.ndarray, y_pos: np.ndarray, y_neg: np.ndarray) -> Dict[str, Any]:
    """Compute per-pair MSE, individual accuracy, and (when active flip) paired accuracy."""
    ep = (s_pos - y_pos) ** 2
    en = (s_neg - y_neg) ** 2
    mse_pp = 0.5 * (ep + en)
    ind_p = np.where(s_pos * y_pos > 0.0, 1.0, np.where(s_pos == 0.0, 0.5, 0.0))
    ind_n = np.where(s_neg * y_neg > 0.0, 1.0, np.where(s_neg == 0.0, 0.5, 0.0))
    ind_pp = 0.5 * (ind_p + ind_n)
    # Active flip paired accuracy meaningful when y_pos == +1 and y_neg == -1
    diff = s_pos - s_neg
    pair_pp = np.where(diff > 0.0, 1.0, np.where(diff == 0.0, 0.5, 0.0))
    return {
        "mse": float(np.mean(mse_pp)),
        "ind_acc": float(np.mean(ind_pp)),
        "pair_acc": float(np.mean(pair_pp)),
        "_mse_pp": mse_pp,
        "_ind_pp": ind_pp,
        "_pair_pp": pair_pp,
    }


def _eval_rc_4cell(
    p_rp: np.ndarray,
    p_rn: np.ndarray,
    p_cp: np.ndarray,
    p_cn: np.ndarray,
    y_rp: np.ndarray,
    y_rn: np.ndarray,
    y_cp: np.ndarray,
    y_cn: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate equal-weight 4-cell held-out MSE + per-cell metrics on RC_test_ring + RC_test_chiral."""
    c_rr = _pair_axis_metrics(p_rp[:, 0], p_rn[:, 0], y_rp[:, 0], y_rn[:, 0])  # Cell 1: ring flip, ring axis (active)
    c_rc = _pair_axis_metrics(p_rp[:, 1], p_rn[:, 1], y_rp[:, 1], y_rn[:, 1])  # Cell 2: ring flip, chiral axis (spec)
    c_cr = _pair_axis_metrics(p_cp[:, 0], p_cn[:, 0], y_cp[:, 0], y_cn[:, 0])  # Cell 3: chiral flip, ring axis (spec)
    c_cc = _pair_axis_metrics(p_cp[:, 1], p_cn[:, 1], y_cp[:, 1], y_cn[:, 1])  # Cell 4: chiral flip, chiral axis (active)

    mse_r_pp = 0.5 * (c_rr["_mse_pp"] + c_rc["_mse_pp"])
    mse_c_pp = 0.5 * (c_cr["_mse_pp"] + c_cc["_mse_pp"])
    mse_4cell = 0.5 * float(np.mean(mse_r_pp)) + 0.5 * float(np.mean(mse_c_pp))
    return {
        "mse_4cell": mse_4cell,
        "mse_ring_active": c_rr["mse"],
        "ind_ring_active": c_rr["ind_acc"],
        "pair_ring_active": c_rr["pair_acc"],
        "mse_ring_spec_chiral": c_rc["mse"],
        "ind_ring_spec_chiral": c_rc["ind_acc"],
        "mse_chiral_spec_ring": c_cr["mse"],
        "ind_chiral_spec_ring": c_cr["ind_acc"],
        "mse_chiral_active": c_cc["mse"],
        "ind_chiral_active": c_cc["ind_acc"],
        "pair_chiral_active": c_cc["pair_acc"],
        "_mse_r_pp": mse_r_pp,
        "_mse_c_pp": mse_c_pp,
        "_pred_rp": p_rp,
        "_pred_rn": p_rn,
        "_pred_cp": p_cp,
        "_pred_cn": p_cn,
    }


def _eval_switch_curve(
    cp_states: Optional[Dict[float, np.ndarray]],
    cp_times: Sequence[float],
    K_cal: Sequence[np.ndarray],
    K_qs: Dict[str, List[np.ndarray]],
    Y_cal_1d: np.ndarray,
    y_rp: np.ndarray,
    y_rn: np.ndarray,
    y_cp: np.ndarray,
    y_cn: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate normalized 65-checkpoint trapezoidal time-integrated held-out MSE (t in [0, T]).
    Returns `complete=False` cleanly without KeyError if any checkpoint is missing (P0-3).
    """
    ts = [float(t) for t in cp_times]
    n_cp = len(ts)
    if cp_states is None or any(t not in cp_states for t in ts):
        return {
            "complete": False,
            "int_mse": float("nan"),
            "int_mse_ring_stratum": float("nan"),
            "int_mse_chiral_stratum": float("nan"),
            "mse_t0": float("nan"),
            "mse_t8": float("nan"),
            "mse_t16": float("nan"),
            "mse_t32": float("nan"),
            "mse_t64": float("nan"),
            "mse_t128": float("nan"),
            "curve_mse": [],
            "_int_r_pp": np.full(len(y_rp), np.nan, dtype=np.float64),
            "_int_c_pp": np.full(len(y_cp), np.nan, dtype=np.float64),
        }
    trap_w = np.ones(n_cp, dtype=np.float64)
    trap_w[0] = 0.5
    trap_w[-1] = 0.5
    trap_w /= float(n_cp - 1)

    n_r = len(y_rp)
    n_c = len(y_cp)
    int_mse_r_pp = np.zeros(n_r, dtype=np.float64)
    int_mse_c_pp = np.zeros(n_c, dtype=np.float64)
    curve_mse: List[float] = []
    mse_by_t: Dict[float, float] = {}

    for j, t in enumerate(ts):
        xv = cp_states[t]
        prp = predict_from_state(K_cal, K_qs["RC_test_ring_pos"], xv, Y_cal_1d).ravel()
        prn = predict_from_state(K_cal, K_qs["RC_test_ring_neg"], xv, Y_cal_1d).ravel()
        pcp = predict_from_state(K_cal, K_qs["RC_test_chiral_pos"], xv, Y_cal_1d).ravel()
        pcn = predict_from_state(K_cal, K_qs["RC_test_chiral_neg"], xv, Y_cal_1d).ravel()
        mr = 0.5 * ((prp - y_rp) ** 2 + (prn - y_rn) ** 2)
        mc = 0.5 * ((pcp - y_cp) ** 2 + (pcn - y_cn) ** 2)
        int_mse_r_pp += trap_w[j] * mr
        int_mse_c_pp += trap_w[j] * mc
        val = 0.5 * float(np.mean(mr)) + 0.5 * float(np.mean(mc))
        curve_mse.append(val)
        mse_by_t[t] = val

    int_mse = 0.5 * float(np.mean(int_mse_r_pp)) + 0.5 * float(np.mean(int_mse_c_pp))
    return {
        "complete": True,
        "int_mse": int_mse,
        "int_mse_ring_stratum": float(np.mean(int_mse_r_pp)),
        "int_mse_chiral_stratum": float(np.mean(int_mse_c_pp)),
        "mse_t0": curve_mse[0],
        "mse_t8": mse_by_t.get(8.0, curve_mse[min(4, n_cp - 1)]),
        "mse_t16": mse_by_t.get(16.0, curve_mse[min(8, n_cp - 1)]),
        "mse_t32": mse_by_t.get(32.0, curve_mse[min(16, n_cp - 1)]),
        "mse_t64": mse_by_t.get(64.0, curve_mse[min(32, n_cp - 1)]),
        "mse_t128": curve_mse[-1],
        "curve_mse": curve_mse,
        "_int_r_pp": int_mse_r_pp,
        "_int_c_pp": int_mse_c_pp,
    }


def _fit_direct_linear_ridge(
    X_anc: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_queries: Dict[str, np.ndarray],
    odd_zero_center: bool = True,
    lam: float = LAM_RIDGE,
) -> Dict[str, Any]:
    """Direct standardized linear ridge calibrated strictly on anchor scales + calibration labels."""
    Xa = X_anc.astype(np.float64)
    if odd_zero_center:
        mu = np.zeros(Xa.shape[1], dtype=np.float64)
        rms = np.sqrt(np.mean(Xa * Xa, axis=0))
        sd = np.where(rms > 1e-12, rms, 1.0)
    else:
        mu = np.mean(Xa, axis=0)
        sd = np.std(Xa, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
    Zc = (X_cal.astype(np.float64) - mu) / sd
    N, p = Zc.shape
    if odd_zero_center:
        A = Zc.T @ Zc + (lam * float(N)) * np.eye(p, dtype=np.float64)
        w = np.linalg.solve(A, Zc.T @ y_cal)
        b = 0.0
    else:
        Zc1 = np.concatenate([Zc, np.ones((N, 1), dtype=np.float64)], axis=1)
        reg = np.diag([lam * float(N)] * p + [0.0])
        theta = np.linalg.solve(Zc1.T @ Zc1 + reg, Zc1.T @ y_cal)
        w, b = theta[:-1], float(theta[-1])
    preds = {qn: ((((Xq.astype(np.float64) - mu) / sd) @ w) + b) for qn, Xq in X_queries.items()}
    return {"w": w, "b": b, "preds": preds}


def run_analysis(
    out_dir: Path = OUT_DIR,
    verify_only: bool = False,
    n_perm: int = N_PERM,
) -> Dict[str, Any]:
    verify_prompt_integrity()
    _, sources = verify_multisite_inputs()

    lock_path = out_dir / "cohort_lock.json"
    bundle_path = out_dir / "cohort_bundle.npz"
    require(lock_path.exists() and bundle_path.exists(), f"Missing M3D-24 cohort files in {out_dir}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    require(digest(bundle_path) == lock["cohort_bundle_sha256"], "cohort_bundle.npz SHA mismatch vs cohort_lock.json")

    # Verify sealed M3D-23 dual-7B artifacts against Commit-1 pins (P0-1 fix!)
    pins = sources["sealed_dual7b_pins"]
    for rel_p, exp_sha in pins.items():
        require(digest(ROOT / rel_p) == exp_sha, f"Sealed dual-7B pin SHA mismatch for {rel_p}")
    gpu_meta_rel = "results/molecular_3d_reconstructed/ring3d01/raw/gpu_meta.json"
    qwen_rel = "results/molecular_3d_reconstructed/ring3d01/raw/raw_gpu_qwen.npz"
    olmo_rel = "results/molecular_3d_reconstructed/ring3d01/raw/raw_gpu_olmo2.npz"
    gpu_meta_path = ROOT / gpu_meta_rel
    qwen_path = ROOT / qwen_rel
    olmo_path = ROOT / olmo_rel

    gpu_meta = json.loads(gpu_meta_path.read_text(encoding="utf-8"))
    gpu_npzs = {"qwen": np.load(qwen_path), "olmo2": np.load(olmo_path)}
    bundle = np.load(bundle_path)

    # --- 1. Hard Preflight, Routing, Blind_2D, & Mirror-Symmetry Audits ---
    preflight_ok = True
    routing_audit: Dict[str, dict] = {}
    for mkey in ("qwen", "olmo2"):
        mm = gpu_meta["models"][mkey]
        pf = mm["preflight"]
        ok_pf = (
            pf["tile_spread"] <= 1e-6
            and pf["zero_single_err"] == 0.0
            and pf["zero_field_err"] == 0.0
            and pf["pre_colon_causal_err"] == 0.0
            and pf["prefix_vs_post_fdiv_err"] == 0.0
            and mm["max_global_tile_spread"] <= 1e-6
        )
        preflight_ok = preflight_ok and ok_pf
        dyn_el = sum(mm["routing"][f"ring__{sid}__dyn_post"]["eligible_positions"] for sid in RING_SETS)
        dyn_fb = sum(mm["routing"][f"ring__{sid}__dyn_post"]["fallback_count"] for sid in RING_SETS)
        dyn_rate = dyn_fb / max(dyn_el, 1)
        routing_audit[mkey] = {
            "preflight_ok": ok_pf,
            "ring_dyn_post_eligible": int(dyn_el),
            "ring_dyn_post_fallbacks": int(dyn_fb),
            "ring_dyn_post_fallback_rate": float(dyn_rate),
            "ring_dyn_post_valid": bool(dyn_rate <= CANCEL_RATE_LIMIT),
            "ring_const_post_valid": bool(not mm["atlas"]["const_post_fallback"]),
        }

    # Load RC splits
    RC_anc = _extract_split(bundle, "RC_anchor")
    RC_cal_rp, RC_cal_rn = _extract_split(bundle, "RC_cal_ring_pos"), _extract_split(bundle, "RC_cal_ring_neg")
    RC_cal_cp, RC_cal_cn = _extract_split(bundle, "RC_cal_chiral_pos"), _extract_split(bundle, "RC_cal_chiral_neg")
    RC_te_rp, RC_te_rn = _extract_split(bundle, "RC_test_ring_pos"), _extract_split(bundle, "RC_test_ring_neg")
    RC_te_cp, RC_te_cn = _extract_split(bundle, "RC_test_chiral_pos"), _extract_split(bundle, "RC_test_chiral_neg")
    RC_te_rp_ref, RC_te_rn_ref = _extract_split(bundle, "RC_test_ring_pos_ref"), _extract_split(bundle, "RC_test_ring_neg_ref")
    RC_te_cp_ref, RC_te_cn_ref = _extract_split(bundle, "RC_test_chiral_pos_ref"), _extract_split(bundle, "RC_test_chiral_neg_ref")

    # Load AC splits (AC_test_alk is optional diagnostic if scarce)
    AC_anc = _extract_split(bundle, "AC_anchor")
    AC_cal_ap, AC_cal_an = _extract_split(bundle, "AC_cal_alk_pos"), _extract_split(bundle, "AC_cal_alk_neg")
    AC_cal_cp, AC_cal_cn = _extract_split(bundle, "AC_cal_chiral_pos"), _extract_split(bundle, "AC_cal_chiral_neg")
    has_ac_te_alk = "AC_test_alk__groups" in bundle
    AC_te_ap = _extract_split(bundle, "AC_test_alk_pos") if has_ac_te_alk else None
    AC_te_an = _extract_split(bundle, "AC_test_alk_neg") if has_ac_te_alk else None
    AC_te_cp, AC_te_cn = _extract_split(bundle, "AC_test_chiral_pos"), _extract_split(bundle, "AC_test_chiral_neg")

    # Blind_2D exact 0.0 audit across ALL pair splits (BEFORE any shortcut!)
    b2d_pairs = [
        (RC_cal_rp, RC_cal_rn), (RC_cal_cp, RC_cal_cn),
        (RC_te_rp, RC_te_rn), (RC_te_cp, RC_te_cn),
        (AC_cal_ap, AC_cal_an), (AC_cal_cp, AC_cal_cn),
        (AC_te_cp, AC_te_cn),
    ]
    if has_ac_te_alk and AC_te_ap is not None and AC_te_an is not None:
        b2d_pairs.append((AC_te_ap, AC_te_an))
    has_mmh_r = "MM_hetero_ring__groups" in bundle
    has_mmh_a = "MM_hetero_alk__groups" in bundle
    has_mmho = "MM_homo__groups" in bundle
    if has_mmh_r:
        MMh_rp, MMh_rn = _extract_split(bundle, "MM_hetero_ring_pos"), _extract_split(bundle, "MM_hetero_ring_neg")
        b2d_pairs.append((MMh_rp, MMh_rn))
    if has_mmh_a:
        MMh_ap, MMh_an = _extract_split(bundle, "MM_hetero_alk_pos"), _extract_split(bundle, "MM_hetero_alk_neg")
        b2d_pairs.append((MMh_ap, MMh_an))
    if has_mmho:
        MMho_m1, MMho_m2 = _extract_split(bundle, "MM_homo_m1"), _extract_split(bundle, "MM_homo_m2")
        b2d_pairs.append((MMho_m1, MMho_m2))

    max_b2d_diff = 0.0
    for sp1, sp2 in b2d_pairs:
        for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo"):
            max_b2d_diff = max(max_b2d_diff, float(np.max(np.abs(sp1[bk].astype(np.float64) - sp2[bk].astype(np.float64)))))
    blind2d_exact_zero = max_b2d_diff <= 1e-12

    # Mirror symmetry & AC zero Chiral_Ring checks
    max_even_mirror = max(
        float(np.max(np.abs(a[ch] - b[ch])))
        for a, b in ((RC_te_rp, RC_te_rp_ref), (RC_te_rn, RC_te_rn_ref), (RC_te_cp, RC_te_cp_ref), (RC_te_cn, RC_te_cn_ref))
        for ch in ("NB_Ring", "NB_Alkene", "NB_Pooled", "Global_Spec3D", "Metric_3D2D")
    )
    max_odd_mirror = max(
        float(np.max(np.abs(a[ch] + b[ch])))
        for a, b in ((RC_te_rp, RC_te_rp_ref), (RC_te_rn, RC_te_rn_ref), (RC_te_cp, RC_te_cp_ref), (RC_te_cn, RC_te_cn_ref))
        for ch in ("Chiral_Acyclic", "Chiral_Ring", "Chiral_All")
    )
    ac_cr_splits = [AC_anc, AC_cal_ap, AC_cal_an, AC_cal_cp, AC_cal_cn, AC_te_cp, AC_te_cn]
    if has_ac_te_alk and AC_te_ap is not None and AC_te_an is not None:
        ac_cr_splits.extend([AC_te_ap, AC_te_an])
    max_ac_chiral_ring = max(float(np.max(np.abs(sp["Chiral_Ring"]))) for sp in ac_cr_splits)
    mirror_controls_ok = (max_even_mirror <= 1e-12) and (max_odd_mirror <= 1e-12) and (max_ac_chiral_ring <= 1e-12)

    # =========================================================================
    # GATE G1: Joint Multi-Site Scale-Invariant Living CLR on RC
    # =========================================================================
    RC_cal_joint = _concat_splits([RC_cal_rp, RC_cal_rn, RC_cal_cp, RC_cal_cn])
    RC_cal_groups = np.concatenate([
        np.asarray(bundle["RC_cal_ring__groups"], dtype=np.int64),
        np.asarray(bundle["RC_cal_ring__groups"], dtype=np.int64),
        np.asarray(bundle["RC_cal_chiral__groups"], dtype=np.int64),
        np.asarray(bundle["RC_cal_chiral__groups"], dtype=np.int64),
    ])
    Y_rc_cal = np.column_stack([
        np.concatenate([
            bundle["RC_cal_ring__pos_y_ring"], bundle["RC_cal_ring__neg_y_ring"],
            bundle["RC_cal_chiral__pos_y_ring"], bundle["RC_cal_chiral__neg_y_ring"],
        ]),
        np.concatenate([
            bundle["RC_cal_ring__pos_y_chiral"], bundle["RC_cal_ring__neg_y_chiral"],
            bundle["RC_cal_chiral__pos_y_chiral"], bundle["RC_cal_chiral__neg_y_chiral"],
        ]),
    ]).astype(np.float64)

    RC_te_r_groups = np.asarray(bundle["RC_test_ring__groups"], dtype=np.int64)
    RC_te_c_groups = np.asarray(bundle["RC_test_chiral__groups"], dtype=np.int64)
    Y_rc_te_rp = np.column_stack([bundle["RC_test_ring__pos_y_ring"], bundle["RC_test_ring__pos_y_chiral"]]).astype(np.float64)
    Y_rc_te_rn = np.column_stack([bundle["RC_test_ring__neg_y_ring"], bundle["RC_test_ring__neg_y_chiral"]]).astype(np.float64)
    Y_rc_te_cp = np.column_stack([bundle["RC_test_chiral__pos_y_ring"], bundle["RC_test_chiral__pos_y_chiral"]]).astype(np.float64)
    Y_rc_te_cn = np.column_stack([bundle["RC_test_chiral__neg_y_ring"], bundle["RC_test_chiral__neg_y_chiral"]]).astype(np.float64)

    rc_queries = {
        "RC_test_ring_pos": RC_te_rp,
        "RC_test_ring_neg": RC_te_rn,
        "RC_test_chiral_pos": RC_te_cp,
        "RC_test_chiral_neg": RC_te_cn,
        "RC_test_ring_pos_ref": RC_te_rp_ref,
        "RC_test_ring_neg_ref": RC_te_rn_ref,
        "RC_test_chiral_pos_ref": RC_te_cp_ref,
        "RC_test_chiral_neg_ref": RC_te_cn_ref,
    }
    K_rc_cal, K_rc_qs, rc_tfms, rc_gram_diag = build_kernel_bank(RC_cal_joint, rc_queries, RC_anc, RC_CHANNELS)
    M_rc = len(RC_CHANNELS)
    p_unif_rc = np.full(M_rc, 1.0 / float(M_rc), dtype=np.float64)

    def _eval_state_rc(x_vec: np.ndarray, role: str, extra: Optional[dict] = None) -> Dict[str, Any]:
        prp = predict_from_state(K_rc_cal, K_rc_qs["RC_test_ring_pos"], x_vec, Y_rc_cal)
        prn = predict_from_state(K_rc_cal, K_rc_qs["RC_test_ring_neg"], x_vec, Y_rc_cal)
        pcp = predict_from_state(K_rc_cal, K_rc_qs["RC_test_chiral_pos"], x_vec, Y_rc_cal)
        pcn = predict_from_state(K_rc_cal, K_rc_qs["RC_test_chiral_neg"], x_vec, Y_rc_cal)
        res = _eval_rc_4cell(prp, prn, pcp, pcn, Y_rc_te_rp, Y_rc_te_rn, Y_rc_te_cp, Y_rc_te_cn)
        a_rc = np.array([1.0] + [1.0 / float(M_rc)] * M_rc, dtype=np.float64)
        p_w = (a_rc[1:] * x_vec[1:]) / float(np.sum(a_rc[1:] * x_vec[1:]))
        res["role"] = role
        res["lam"] = float(x_vec[0] / max(2.0 - float(x_vec[0]), 1e-18))
        res["p_weights"] = {ch: round(float(w), 6) for ch, w in zip(RC_CHANNELS, p_w)}
        res["x_end"] = [float(v) for v in x_vec]
        if extra:
            res.update(extra)
        return res

    # Primary G1 Living CLR trajectory (certified 256/512!)
    g1_live_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal, RC_cal_groups, mode="log_rel", run_refinement=True)
    g1_gamma_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal, RC_cal_groups, mode="log_rel", gamma_only=True, run_refinement=True)
    g1_shad_tot_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal, RC_cal_groups, mode="log_rel", shadow="frozen_total", run_refinement=True)
    g1_shad_lr_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal, RC_cal_groups, mode="log_rel", shadow="frozen_pred_live_rich", run_refinement=True)
    g1_add_resc_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal, RC_cal_groups, mode="add_rescaled", run_refinement=True)
    g1_add_raw_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal, RC_cal_groups, mode="add_raw", run_refinement=True)

    # 16 fully certified component-permuted sham trajectories (P1-1 & P1-2 fixes!)
    sham_mse_r_list: List[np.ndarray] = []
    sham_mse_c_list: List[np.ndarray] = []
    sham_all_ok = True
    sham_max_dx = 0.0
    sham_max_dF = 0.0
    sham_p_accum = np.zeros(M_rc, dtype=np.float64)
    sham_lam_accum = 0.0
    sham_ring_act_m, sham_ring_act_i = [], []
    sham_chir_act_m, sham_chir_act_i = [], []
    for s_idx in range(N_SHAM_DRAWS):
        Y_sh = _component_permute_Y(Y_rc_cal, RC_cal_groups, seed=SEED_G1_SHAM + s_idx)
        tr_sh = integrate_certified_clr(K_rc_cal, Y_sh, RC_cal_groups, mode="log_rel", run_refinement=True)
        sham_all_ok = sham_all_ok and bool(tr_sh["certified"])
        if tr_sh["refine_dx_inf"] is not None:
            sham_max_dx = max(sham_max_dx, float(tr_sh["refine_dx_inf"]))
        if tr_sh["refine_dF"] is not None:
            sham_max_dF = max(sham_max_dF, float(tr_sh["refine_dF"]))
        ev_sh = _eval_state_rc(tr_sh["_x_end_arr"], role="required_ctrl")
        sham_mse_r_list.append(ev_sh["_mse_r_pp"])
        sham_mse_c_list.append(ev_sh["_mse_c_pp"])
        sham_p_accum += np.array(tr_sh["p_end"], dtype=np.float64)
        sham_lam_accum += float(tr_sh["lam_end"])
        sham_ring_act_m.append(ev_sh["mse_ring_active"])
        sham_ring_act_i.append(ev_sh["ind_ring_active"])
        sham_chir_act_m.append(ev_sh["mse_chiral_active"])
        sham_chir_act_i.append(ev_sh["ind_chiral_active"])
    sham_mse_r_mean = np.mean(sham_mse_r_list, axis=0)
    sham_mse_c_mean = np.mean(sham_mse_c_list, axis=0)

    # Static / LOOCV / KTA / Diagnostic comparators
    x_unif = np.ones(M_rc + 1, dtype=np.float64)
    x_gm = np.empty(M_rc + 1, dtype=np.float64)
    x_gm[0] = float(g1_live_traj["_x_end_arr"][0])
    x_gm[1:] = 2.0 - x_gm[0]
    x_loocv, _, _ = solve_grouped_loocv_1d(K_rc_cal, p_unif_rc, Y_rc_cal, RC_cal_groups)
    p_kta_joint = compute_kta_weights(K_rc_cal, Y_rc_cal)
    x_kta, _, _ = solve_grouped_loocv_1d(K_rc_cal, p_kta_joint, Y_rc_cal, RC_cal_groups)
    g1_static_opt = solve_static_joint_opt(K_rc_cal, Y_rc_cal, RC_cal_groups)

    # Diagnostic: per_axis_kta_loocv & best_single_per_axis
    per_axis_kta_p = {}
    per_axis_kta_preds = {k: np.zeros((rc_queries[k]["NB_Ring"].shape[0], 2), dtype=np.float64) for k in ("RC_test_ring_pos", "RC_test_ring_neg", "RC_test_chiral_pos", "RC_test_chiral_neg")}
    best_single_chosen = {}
    best_single_preds = {k: np.zeros((rc_queries[k]["NB_Ring"].shape[0], 2), dtype=np.float64) for k in ("RC_test_ring_pos", "RC_test_ring_neg", "RC_test_chiral_pos", "RC_test_chiral_neg")}
    for ax_i, ax_name in enumerate(("ring", "chiral")):
        Yk = Y_rc_cal[:, ax_i : ax_i + 1]
        pk = compute_kta_weights(K_rc_cal, Yk)
        xk, lam_k, _ = solve_grouped_loocv_1d(K_rc_cal, pk, Yk, RC_cal_groups)
        per_axis_kta_p[ax_name] = {ch: round(float(w), 6) for ch, w in zip(RC_CHANNELS, pk)}
        for qk in per_axis_kta_preds:
            per_axis_kta_preds[qk][:, ax_i] = predict_from_state(K_rc_cal, K_rc_qs[qk], xk, Yk).ravel()
        # Best single channel strictly by calibration grouped PRESS!
        best_c, best_L, best_xc = 0, float("inf"), None
        for ci in range(M_rc):
            xc1, _, Lc1 = solve_grouped_loocv_1d([K_rc_cal[ci]], np.array([1.0]), Yk, RC_cal_groups)
            if Lc1 < best_L:
                best_L, best_c, best_xc = Lc1, ci, xc1
        best_single_chosen[ax_name] = {"channel": RC_CHANNELS[best_c], "cal_press": float(best_L), "lam": float(best_xc[0] / (2.0 - best_xc[0]))}
        for qk in best_single_preds:
            best_single_preds[qk][:, ax_i] = predict_from_state([K_rc_cal[best_c]], [K_rc_qs[qk][best_c]], best_xc, Yk).ravel()

    g1_comps: Dict[str, Any] = {
        "cav_live": _eval_state_rc(g1_live_traj["_x_end_arr"], role="primary", extra={"certified": g1_live_traj["certified"]}),
        "static_unif": _eval_state_rc(x_unif, role="required_ctrl"),
        "cav_gamma_only": _eval_state_rc(g1_gamma_traj["_x_end_arr"], role="required_ctrl", extra={"certified": g1_gamma_traj["certified"]}),
        "cav_gamma_matched": _eval_state_rc(x_gm, role="required_ctrl"),
        "kridge_loocv": _eval_state_rc(x_loocv, role="required_ctrl"),
        "kta_static": _eval_state_rc(x_kta, role="required_ctrl"),
        "cav_shadow": _eval_state_rc(
            g1_shad_tot_traj["_x_end_arr"],
            role="required_ctrl",
            extra={
                "certified": g1_shad_tot_traj["certified"],
                "boundary_exit": g1_shad_tot_traj["boundary_exit"],
                "interior_valid": g1_shad_tot_traj["interior_valid"],
                "t_completed": g1_shad_tot_traj["t_completed"],
            },
        ),
        "cav_shadow_live_rich": _eval_state_rc(g1_shad_lr_traj["_x_end_arr"], role="required_ctrl", extra={"certified": g1_shad_lr_traj["certified"]}),
        "cav_sham": {
            "role": "required_ctrl",
            "n_draws": N_SHAM_DRAWS,
            "all_certified": sham_all_ok,
            "max_refine_dx_inf": sham_max_dx,
            "max_refine_dF": sham_max_dF,
            "mse_4cell": 0.5 * float(np.mean(sham_mse_r_mean)) + 0.5 * float(np.mean(sham_mse_c_mean)),
            "mse_ring_active": float(np.mean(sham_ring_act_m)),
            "ind_ring_active": float(np.mean(sham_ring_act_i)),
            "mse_chiral_active": float(np.mean(sham_chir_act_m)),
            "ind_chiral_active": float(np.mean(sham_chir_act_i)),
            "lam": float(sham_lam_accum / N_SHAM_DRAWS),
            "p_weights": {ch: round(float(v / N_SHAM_DRAWS), 6) for ch, v in zip(RC_CHANNELS, sham_p_accum)},
            "_mse_r_pp": sham_mse_r_mean,
            "_mse_c_pp": sham_mse_c_mean,
        },
        "cav_additive_rescaled": _eval_state_rc(g1_add_resc_traj["_x_end_arr"], role="required_ctrl", extra={"certified": g1_add_resc_traj["certified"]}),
        "cav_additive_m3d23": _eval_state_rc(g1_add_raw_traj["_x_end_arr"], role="diagnostic", extra={"certified": g1_add_raw_traj["certified"]}),
        "per_axis_kta_loocv": {
            **_eval_rc_4cell(
                per_axis_kta_preds["RC_test_ring_pos"], per_axis_kta_preds["RC_test_ring_neg"],
                per_axis_kta_preds["RC_test_chiral_pos"], per_axis_kta_preds["RC_test_chiral_neg"],
                Y_rc_te_rp, Y_rc_te_rn, Y_rc_te_cp, Y_rc_te_cn,
            ),
            "role": "diagnostic",
            "per_axis_kta_weights": per_axis_kta_p,
        },
        "best_single_per_axis": {
            **_eval_rc_4cell(
                best_single_preds["RC_test_ring_pos"], best_single_preds["RC_test_ring_neg"],
                best_single_preds["RC_test_chiral_pos"], best_single_preds["RC_test_chiral_neg"],
                Y_rc_te_rp, Y_rc_te_rn, Y_rc_te_cp, Y_rc_te_cn,
            ),
            "role": "diagnostic",
            "chosen_channels": best_single_chosen,
        },
        "static_joint_opt": _eval_state_rc(g1_static_opt["_x_end_arr"], role="diagnostic", extra={"opt_success": g1_static_opt["success"]}),
    }

    g1_contrasts: Dict[str, dict] = {}
    g1_req_ps: List[float] = []
    live_r_pp = g1_comps["cav_live"]["_mse_r_pp"]
    live_c_pp = g1_comps["cav_live"]["_mse_c_pp"]
    for idx_c, cname in enumerate([k for k in g1_comps if k != "cav_live"]):
        c_res = weighted_stratified_signflip_and_boot(
            [
                (g1_comps[cname]["_mse_r_pp"] - live_r_pp, RC_te_r_groups, 0.5),
                (g1_comps[cname]["_mse_c_pp"] - live_c_pp, RC_te_c_groups, 0.5),
            ],
            threshold_delta=0.0,
            n_perm=n_perm,
            seed=SEED_G1_TEST + idx_c,
        )
        g1_contrasts[cname] = c_res
        if cname in G1_REQUIRED_CONTROLS:
            g1_req_ps.append(float(c_res["p_value"]))

    # For cav_shadow (frozen_total without live richness barrier), accept either full T=128 certification
    # OR clean boundary exit at its last strictly interior well-conditioned state x_exit (M3D-24-AMEND-V1);
    # cav_shadow_live_rich, cav_live, cav_gamma_only, cav_additive_rescaled, & all 16 cav_sham MUST pass full 256/512 certification!
    shad_tot_usable = bool(g1_shad_tot_traj["certified"]) or (bool(g1_shad_tot_traj["boundary_exit"]) and bool(g1_shad_tot_traj["interior_valid"]))
    g1_det = (
        blind2d_exact_zero
        and bool(g1_live_traj["certified"])
        and bool(g1_gamma_traj["certified"])
        and shad_tot_usable
        and bool(g1_shad_lr_traj["certified"])
        and bool(g1_add_resc_traj["certified"])
        and sham_all_ok
    )
    p_G1_raw = max(g1_req_ps) if g1_det else 1.0

    # =========================================================================
    # GATE G2: Bidirectional Living Environmental Switching (Env-Ring <-> Env-Chiral)
    # =========================================================================
    cp_times = np.linspace(0.0, FLOW_HORIZON_T, SWITCH_CHECKPOINTS_N).tolist()
    env_ring_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal[:, 0:1], RC_cal_groups, mode="log_rel", run_refinement=True)
    env_chiral_traj = integrate_certified_clr(K_rc_cal, Y_rc_cal[:, 1:2], RC_cal_groups, mode="log_rel", run_refinement=True)

    def _run_switch_direction(
        x_start: np.ndarray,
        target_col: int,
        dir_seed_offset: int,
    ) -> Dict[str, Any]:
        Y_new = Y_rc_cal[:, target_col : target_col + 1]
        yrp = Y_rc_te_rp[:, target_col]
        yrn = Y_rc_te_rn[:, target_col]
        ycp = Y_rc_te_cp[:, target_col]
        ycn = Y_rc_te_cn[:, target_col]

        tr_live = integrate_certified_clr(
            K_rc_cal, Y_new, RC_cal_groups, x_start=x_start, mode="log_rel",
            checkpoint_times=cp_times, run_refinement=True,
        )
        tr_gam = integrate_certified_clr(
            K_rc_cal, Y_new, RC_cal_groups, x_start=x_start, mode="log_rel", gamma_only=True,
            checkpoint_times=cp_times, run_refinement=True,
        )
        # Strictly interior shadow control: frozen NEW-environment predictive gradient + live richness barrier!
        tr_shad = integrate_certified_clr(
            K_rc_cal, Y_new, RC_cal_groups, x_start=x_start, mode="log_rel", shadow="frozen_pred_live_rich",
            checkpoint_times=cp_times, run_refinement=True,
        )
        tr_cold = integrate_certified_clr(
            K_rc_cal, Y_new, RC_cal_groups, x_start=None, mode="log_rel",
            checkpoint_times=cp_times, run_refinement=True,
        )
        # Diagnostic frozen_total shadow (may hit boundary when starting from concentrated x_A)
        tr_shad_tot = integrate_certified_clr(
            K_rc_cal, Y_new, RC_cal_groups, x_start=x_start, mode="log_rel", shadow="frozen_total",
            checkpoint_times=cp_times, run_refinement=False,
        )

        # Evaluate nominal & refined integrated loss certification (`dIntLoss <= 1e-5`), guarding incomplete checkpoints!
        ev_live = _eval_switch_curve(tr_live["_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        ev_live_ref = _eval_switch_curve(tr_live["_ref_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        dint_live = abs(ev_live["int_mse"] - ev_live_ref["int_mse"]) if (ev_live["complete"] and ev_live_ref["complete"]) else float("inf")

        ev_gam = _eval_switch_curve(tr_gam["_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        ev_gam_ref = _eval_switch_curve(tr_gam["_ref_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        dint_gam = abs(ev_gam["int_mse"] - ev_gam_ref["int_mse"]) if (ev_gam["complete"] and ev_gam_ref["complete"]) else float("inf")

        ev_shad = _eval_switch_curve(tr_shad["_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        ev_shad_ref = _eval_switch_curve(tr_shad["_ref_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        dint_shad = abs(ev_shad["int_mse"] - ev_shad_ref["int_mse"]) if (ev_shad["complete"] and ev_shad_ref["complete"]) else float("inf")

        ev_cold = _eval_switch_curve(tr_cold["_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        frozen_cps = {float(t): x_start.copy() for t in cp_times}
        ev_froz = _eval_switch_curve(frozen_cps, cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)

        # 16 fully certified component-permuted sham trajectories starting from identical x_start (P1-1 & P1-2 fixes!)
        sh_int_r, sh_int_c, sh_curves = [], [], []
        sh_all_ok = True
        sh_max_dint = 0.0
        for s_idx in range(N_SHAM_DRAWS):
            Y_sh = _component_permute_Y(Y_new, RC_cal_groups, seed=SEED_G2_SHAM + dir_seed_offset + s_idx)
            tr_sh = integrate_certified_clr(
                K_rc_cal, Y_sh, RC_cal_groups, x_start=x_start, mode="log_rel",
                checkpoint_times=cp_times, run_refinement=True,
            )
            ev_s = _eval_switch_curve(tr_sh["_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
            ev_s_ref = _eval_switch_curve(tr_sh["_ref_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
            dint_s = abs(ev_s["int_mse"] - ev_s_ref["int_mse"]) if (ev_s["complete"] and ev_s_ref["complete"]) else float("inf")
            sh_all_ok = sh_all_ok and bool(tr_sh["certified"]) and ev_s["complete"] and ev_s_ref["complete"] and (dint_s <= CERT_REFINE_DINT)
            if math.isfinite(dint_s):
                sh_max_dint = max(sh_max_dint, dint_s)
            if ev_s["complete"]:
                sh_int_r.append(ev_s["_int_r_pp"])
                sh_int_c.append(ev_s["_int_c_pp"])
                sh_curves.append(ev_s["curve_mse"])
        sh_r_m = np.mean(sh_int_r, axis=0) if sh_int_r else np.full(len(yrp), np.nan)
        sh_c_m = np.mean(sh_int_c, axis=0) if sh_int_c else np.full(len(ycp), np.nan)
        sh_curve_m = np.mean(sh_curves, axis=0).tolist() if sh_curves else []
        ev_sham = {
            "complete": bool(len(sh_curves) == N_SHAM_DRAWS),
            "int_mse": (0.5 * float(np.mean(sh_r_m)) + 0.5 * float(np.mean(sh_c_m))) if sh_curves else float("nan"),
            "mse_t0": float(sh_curve_m[0]) if sh_curve_m else float("nan"),
            "mse_t8": float(sh_curve_m[4]) if sh_curve_m else float("nan"),
            "mse_t16": float(sh_curve_m[8]) if sh_curve_m else float("nan"),
            "mse_t32": float(sh_curve_m[16]) if sh_curve_m else float("nan"),
            "mse_t64": float(sh_curve_m[32]) if sh_curve_m else float("nan"),
            "mse_t128": float(sh_curve_m[-1]) if sh_curve_m else float("nan"),
            "curve_mse": sh_curve_m,
            "all_certified": sh_all_ok,
            "max_dIntLoss": sh_max_dint,
            "_int_r_pp": sh_r_m,
            "_int_c_pp": sh_c_m,
        }

        # Static diagnostics on new environment
        x_loocv_b, _, _ = solve_grouped_loocv_1d(K_rc_cal, p_unif_rc, Y_new, RC_cal_groups)
        ev_loocv_b = _eval_switch_curve({float(t): x_loocv_b for t in cp_times}, cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)
        opt_b = solve_static_joint_opt(K_rc_cal, Y_new, RC_cal_groups)
        ev_opt_b = _eval_switch_curve({float(t): opt_b["_x_end_arr"] for t in cp_times}, cp_times, K_rc_cal, K_rc_qs, Y_new, yrp, yrn, ycp, ycn)

        # Verify exact 0.0 loss parity at t = 0 across ALL 5 switching arms (when complete)!
        t0_vals = [ev_live["mse_t0"], ev_froz["mse_t0"], ev_gam["mse_t0"], ev_shad["mse_t0"], ev_sham["mse_t0"]]
        all_t0_finite = all(math.isfinite(v) for v in t0_vals)
        max_t0_diff = float(max(t0_vals) - min(t0_vals)) if all_t0_finite else float("inf")
        if all_t0_finite:
            require(max_t0_diff <= 1e-12, f"G2 t=0 readout refit parity violated: {max_t0_diff}")

        arms = {
            "switch_live": {**ev_live, "certified": bool(tr_live["certified"] and ev_live["complete"] and dint_live <= CERT_REFINE_DINT), "dIntLoss": None if not math.isfinite(dint_live) else dint_live, "p_end": {ch: round(float(v), 6) for ch, v in zip(RC_CHANNELS, tr_live["p_end"])}, "lam_end": tr_live["lam_end"]},
            "wrong_env_frozen": ev_froz,
            "switch_gamma_only": {**ev_gam, "certified": bool(tr_gam["certified"] and ev_gam["complete"] and dint_gam <= CERT_REFINE_DINT), "dIntLoss": None if not math.isfinite(dint_gam) else dint_gam},
            "switch_shadow": {**ev_shad, "certified": bool(tr_shad["certified"] and ev_shad["complete"] and dint_shad <= CERT_REFINE_DINT), "dIntLoss": None if not math.isfinite(dint_shad) else dint_shad, "shadow_mode": "frozen_pred_live_rich"},
            "switch_sham": ev_sham,
            "cold_B": {**ev_cold, "certified": tr_cold["certified"]},
            "new_env_loocv": ev_loocv_b,
            "static_opt_B": ev_opt_b,
            "switch_shadow_frozen_total_diag": {"certified": tr_shad_tot["certified"], "boundary_exit": tr_shad_tot["boundary_exit"], "t_completed": tr_shad_tot["t_completed"], "failed_reason": tr_shad_tot["failed_reason"]},
        }

        contrasts = {}
        req_ps = []
        for c_idx, cname in enumerate(("wrong_env_frozen", "switch_gamma_only", "switch_shadow", "switch_sham", "cold_B", "new_env_loocv", "static_opt_B")):
            if ev_live["complete"] and arms[cname].get("complete", True):
                cres = weighted_stratified_signflip_and_boot(
                    [
                        (arms[cname]["_int_r_pp"] - ev_live["_int_r_pp"], RC_te_r_groups, 0.5),
                        (arms[cname]["_int_c_pp"] - ev_live["_int_c_pp"], RC_te_c_groups, 0.5),
                    ],
                    threshold_delta=0.0,
                    n_perm=n_perm,
                    seed=SEED_G2_TEST + dir_seed_offset + c_idx,
                )
            else:
                cres = {"n_components": 0, "obs": float("nan"), "threshold": 0.0, "p_value": 1.0, "ci95": [float("nan"), float("nan")]}
            contrasts[cname] = cres
            if cname in G2_REQUIRED_CONTROLS:
                req_ps.append(float(cres["p_value"]))

        # Return-switch A -> B -> A diagnostic (certified)!
        orig_col = 1 - target_col
        Y_orig = Y_rc_cal[:, orig_col : orig_col + 1]
        tr_ret = integrate_certified_clr(
            K_rc_cal, Y_orig, RC_cal_groups, x_start=tr_live["_x_end_arr"], mode="log_rel",
            checkpoint_times=cp_times, run_refinement=True,
        )
        ev_ret = _eval_switch_curve(
            tr_ret["_cp_states"], cp_times, K_rc_cal, K_rc_qs, Y_orig,
            Y_rc_te_rp[:, orig_col], Y_rc_te_rn[:, orig_col], Y_rc_te_cp[:, orig_col], Y_rc_te_cn[:, orig_col],
        )

        dir_det = (
            max_t0_diff <= 1e-12
            and bool(arms["switch_live"]["certified"])
            and bool(arms["switch_gamma_only"]["certified"])
            and bool(arms["switch_shadow"]["certified"])
            and sh_all_ok
        )
        return {
            "checkpoint_times": cp_times,
            "max_t0_loss_diff": max_t0_diff,
            "det_ok": dir_det,
            "req_ps": req_ps,
            "arms": arms,
            "contrasts": contrasts,
            "return_switch_ABA": {
                "certified": tr_ret["certified"],
                "int_mse": ev_ret["int_mse"],
                "mse_t0": ev_ret["mse_t0"],
                "mse_t128": ev_ret["mse_t128"],
                "p_end": {ch: round(float(v), 6) for ch, v in zip(RC_CHANNELS, tr_ret["p_end"])},
            },
            "_tr_live": tr_live,
        }

    g2_r2c = _run_switch_direction(env_ring_traj["_x_end_arr"], target_col=1, dir_seed_offset=0)
    g2_c2r = _run_switch_direction(env_chiral_traj["_x_end_arr"], target_col=0, dir_seed_offset=50)
    g2_det = (
        blind2d_exact_zero
        and bool(env_ring_traj["certified"])
        and bool(env_chiral_traj["certified"])
        and bool(g2_r2c["det_ok"])
        and bool(g2_c2r["det_ok"])
    )
    p_G2_raw = max(g2_r2c["req_ps"] + g2_c2r["req_ps"]) if g2_det else 1.0

    # =========================================================================
    # GATE G3: Query-Free Simultaneous Multi-Site Recovery on MM_hetero
    # =========================================================================
    # Calibrate zero-site-ID NB_Ring on RC_cal_joint, NB_Alkene on AC_cal_joint, and blind NB_Pooled on both!
    AC_cal_joint = _concat_splits([AC_cal_ap, AC_cal_an, AC_cal_cp, AC_cal_cn])
    AC_cal_groups = np.concatenate([
        np.asarray(bundle["AC_cal_alk__groups"], dtype=np.int64),
        np.asarray(bundle["AC_cal_alk__groups"], dtype=np.int64),
        np.asarray(bundle["AC_cal_chiral__groups"], dtype=np.int64),
        np.asarray(bundle["AC_cal_chiral__groups"], dtype=np.int64),
    ])
    Y_ac_cal = np.column_stack([
        np.concatenate([
            bundle["AC_cal_alk__pos_y_alk"], bundle["AC_cal_alk__neg_y_alk"],
            bundle["AC_cal_chiral__pos_y_alk"], bundle["AC_cal_chiral__neg_y_alk"],
        ]),
        np.concatenate([
            bundle["AC_cal_alk__pos_y_chiral"], bundle["AC_cal_alk__neg_y_chiral"],
            bundle["AC_cal_chiral__pos_y_chiral"], bundle["AC_cal_chiral__neg_y_chiral"],
        ]),
    ]).astype(np.float64)

    def _fit_zero_int_slope(x_vec: np.ndarray, y_vec: np.ndarray) -> float:
        xv = x_vec.ravel().astype(np.float64)
        yv = y_vec.ravel().astype(np.float64)
        return float(np.dot(xv, yv) / max(float(np.dot(xv, xv)) + LAM_RIDGE * float(len(xv)), 1e-12))

    w_nb_ring = _fit_zero_int_slope(RC_cal_joint["NB_Ring"], Y_rc_cal[:, 0])
    w_nb_alk = _fit_zero_int_slope(AC_cal_joint["NB_Alkene"], Y_ac_cal[:, 0])
    w_nb_pool = _fit_zero_int_slope(
        np.concatenate([RC_cal_joint["NB_Pooled"].ravel(), AC_cal_joint["NB_Pooled"].ravel()]),
        np.concatenate([Y_rc_cal[:, 0], Y_ac_cal[:, 0]]),
    )
    w_lp_ring = _fit_zero_int_slope(RC_cal_joint["LP_Ring"], Y_rc_cal[:, 0])
    w_lp_alk = _fit_zero_int_slope(AC_cal_joint["LP_Alkene"], Y_ac_cal[:, 0])

    g3_groups_parts: List[np.ndarray] = []
    g3_both_parts: List[np.ndarray] = []
    g3_act_pair_parts: List[np.ndarray] = []
    g3_act_ind_parts: List[np.ndarray] = []
    g3_pool_ind_parts: List[np.ndarray] = []
    g3_lp_both_parts: List[np.ndarray] = []
    g3_lp_act_ind_parts: List[np.ndarray] = []
    g3_c0_parts: List[np.ndarray] = []
    g3_disagree_mol_both: List[float] = []
    g3_disagree_mol_pool: List[float] = []
    g3_strata_info: Dict[str, dict] = {}

    for sname, sp_flag, active_is_ring in (
        ("MM_hetero_ring", has_mmh_r, True),
        ("MM_hetero_alk", has_mmh_a, False),
    ):
        if not sp_flag:
            g3_strata_info[sname] = {"n_pairs": 0, "n_components": 0}
            continue
        sp_p = _extract_split(bundle, f"{sname}_pos")
        sp_n = _extract_split(bundle, f"{sname}_neg")
        grps = np.asarray(bundle[f"{sname}__groups"], dtype=np.int64)
        yr_p = bundle[f"{sname}__pos_y_ring"].astype(np.float64)
        yr_n = bundle[f"{sname}__neg_y_ring"].astype(np.float64)
        ya_p = bundle[f"{sname}__pos_y_alk"].astype(np.float64)
        ya_n = bundle[f"{sname}__neg_y_alk"].astype(np.float64)
        c0 = bundle[f"{sname}__is_strict_c0"].astype(np.int8)

        sr_p, sr_n = w_nb_ring * sp_p["NB_Ring"].ravel(), w_nb_ring * sp_n["NB_Ring"].ravel()
        sa_p, sa_n = w_nb_alk * sp_p["NB_Alkene"].ravel(), w_nb_alk * sp_n["NB_Alkene"].ravel()
        sp_pl_p, sp_pl_n = w_nb_pool * sp_p["NB_Pooled"].ravel(), w_nb_pool * sp_n["NB_Pooled"].ravel()
        lpr_p, lpr_n = w_lp_ring * sp_p["LP_Ring"].ravel(), w_lp_ring * sp_n["LP_Ring"].ravel()
        lpa_p, lpa_n = w_lp_alk * sp_p["LP_Alkene"].ravel(), w_lp_alk * sp_n["LP_Alkene"].ravel()

        ok_r_p, ok_r_n = (sr_p * yr_p > 0.0), (sr_n * yr_n > 0.0)
        ok_a_p, ok_a_n = (sa_p * ya_p > 0.0), (sa_n * ya_n > 0.0)
        both_p = (ok_r_p & ok_a_p).astype(np.float64)
        both_n = (ok_r_n & ok_a_n).astype(np.float64)
        both_pp = 0.5 * (both_p + both_n)

        lp_both_pp = 0.5 * (((lpr_p * yr_p > 0.0) & (lpa_p * ya_p > 0.0)).astype(np.float64) + ((lpr_n * yr_n > 0.0) & (lpa_n * ya_n > 0.0)).astype(np.float64))

        s_act_p, s_act_n = (sr_p, sr_n) if active_is_ring else (sa_p, sa_n)
        lp_act_p, lp_act_n = (lpr_p, lpr_n) if active_is_ring else (lpa_p, lpa_n)
        y_act_p, y_act_n = (yr_p, yr_n) if active_is_ring else (ya_p, ya_n)

        act_ind_pp = 0.5 * ((s_act_p * y_act_p > 0.0).astype(np.float64) + (s_act_n * y_act_n > 0.0).astype(np.float64))
        act_pair_pp = np.where((s_act_p - s_act_n) > 0.0, 1.0, np.where((s_act_p - s_act_n) == 0.0, 0.5, 0.0))
        pool_ind_pp = 0.5 * ((sp_pl_p * y_act_p > 0.0).astype(np.float64) + (sp_pl_n * y_act_n > 0.0).astype(np.float64))
        lp_act_ind_pp = 0.5 * ((lp_act_p * y_act_p > 0.0).astype(np.float64) + (lp_act_n * y_act_n > 0.0).astype(np.float64))

        # Track disagreement molecules (`y_ring != y_alk`)
        for i in range(len(grps)):
            if yr_p[i] != ya_p[i]:
                g3_disagree_mol_both.append(float(both_p[i]))
                g3_disagree_mol_pool.append(float(sp_pl_p[i] * y_act_p[i] > 0.0))
            if yr_n[i] != ya_n[i]:
                g3_disagree_mol_both.append(float(both_n[i]))
                g3_disagree_mol_pool.append(float(sp_pl_n[i] * y_act_n[i] > 0.0))

        g3_groups_parts.append(grps)
        g3_both_parts.append(both_pp)
        g3_act_pair_parts.append(act_pair_pp)
        g3_act_ind_parts.append(act_ind_pp)
        g3_pool_ind_parts.append(pool_ind_pp)
        g3_lp_both_parts.append(lp_both_pp)
        g3_lp_act_ind_parts.append(lp_act_ind_pp)
        g3_c0_parts.append(c0)
        g3_strata_info[sname] = {
            "n_pairs": int(len(grps)),
            "n_components": int(len(np.unique(grps))),
            "simultaneous_both_acc": float(np.mean(both_pp)),
            "active_pair_acc": float(np.mean(act_pair_pp)),
            "active_ind_acc": float(np.mean(act_ind_pp)),
            "nb_pooled_active_ind_acc": float(np.mean(pool_ind_pp)),
            "local_plane_both_acc": float(np.mean(lp_both_pp)),
            "n_strict_c0": int(np.sum(c0 == 1)),
        }

    if g3_groups_parts:
        g3_grps = np.concatenate(g3_groups_parts)
        g3_both = np.concatenate(g3_both_parts)
        g3_apair = np.concatenate(g3_act_pair_parts)
        g3_aind = np.concatenate(g3_act_ind_parts)
        g3_pind = np.concatenate(g3_pool_ind_parts)
        g3_lpb = np.concatenate(g3_lp_both_parts)
        g3_lpi = np.concatenate(g3_lp_act_ind_parts)
        g3_c0 = np.concatenate(g3_c0_parts)
        n_comp_g3 = int(len(np.unique(g3_grps)))
        g3_avail = n_comp_g3 >= MIN_MULTISITE_COMP_FLOOR
        g3_kl_both = _eval_bounded_kl(g3_both, g3_grps, 0.85)
        g3_kl_pair = _eval_bounded_kl(g3_apair, g3_grps, 0.90)
        g3_gain = paired_component_signflip_and_boot(g3_aind - g3_pind, g3_grps, threshold_delta=0.15, n_perm=n_perm, seed=SEED_G3_TEST)
        g3_det = g3_avail and blind2d_exact_zero and (w_nb_ring > 0.0) and (w_nb_alk > 0.0)
        p_G3_raw = max(g3_kl_both["p_kl"], g3_kl_pair["p_kl"], float(g3_gain["p_value"])) if g3_det else 1.0
        c0_mask = g3_c0 == 1
        g3_summary = {
            "available": g3_avail,
            "n_pairs": int(len(g3_grps)),
            "n_components": n_comp_g3,
            "slopes": {"NB_Ring": w_nb_ring, "NB_Alkene": w_nb_alk, "NB_Pooled": w_nb_pool, "LP_Ring": w_lp_ring, "LP_Alkene": w_lp_alk},
            "simultaneous_both_acc": g3_kl_both["obs"],
            "active_pair_acc": g3_kl_pair["obs"],
            "active_ind_acc": float(np.mean(g3_aind)),
            "nb_pooled_active_ind_acc": float(np.mean(g3_pind)),
            "local_plane_both_acc": float(np.mean(g3_lpb)),
            "local_plane_active_ind_acc": float(np.mean(g3_lpi)),
            "disagreement_n_mols": int(len(g3_disagree_mol_both)),
            "disagreement_both_acc": float(np.mean(g3_disagree_mol_both)) if g3_disagree_mol_both else None,
            "disagreement_nb_pooled_active_acc": float(np.mean(g3_disagree_mol_pool)) if g3_disagree_mol_pool else None,
            "strict_c0_n_pairs": int(np.sum(c0_mask)),
            "strict_c0_both_acc": float(np.mean(g3_both[c0_mask])) if np.any(c0_mask) else None,
            "strict_c0_active_ind_acc": float(np.mean(g3_aind[c0_mask])) if np.any(c0_mask) else None,
            "strata": g3_strata_info,
            "tests": {"both_kl": g3_kl_both, "active_pair_kl": g3_kl_pair, "gain_vs_pooled": g3_gain},
        }
    else:
        g3_avail, g3_det, p_G3_raw = False, False, 1.0
        g3_summary = {"available": False, "n_pairs": 0, "n_components": 0, "strata": g3_strata_info}

    # =========================================================================
    # GATE G4: Automorphism-Safe Unlabeled Pair-Differential Localization (MM_homo)
    # =========================================================================
    if has_mmho:
        g4_grps = np.asarray(bundle["MM_homo__groups"], dtype=np.int64)
        t_star = np.asarray(bundle["MM_homo__target_tuple_idx"], dtype=np.int8)
        y1_act = np.asarray(bundle["MM_homo__y1_active"], dtype=np.float64)
        y2_act = np.asarray(bundle["MM_homo__y2_active"], dtype=np.float64)
        is_r2 = np.asarray(bundle["MM_homo__is_ring2"], dtype=np.int8)
        n_ho = len(g4_grps)
        n_comp_g4 = int(len(np.unique(g4_grps)))
        g4_avail = n_comp_g4 >= MIN_MULTISITE_COMP_FLOOR

        def _eval_pair_diff(t1: np.ndarray, t2: np.ndarray, w_r: float, w_a: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            w_arr = np.where(is_r2 == 1, w_r, w_a)[:, None]
            x1 = w_arr * t1
            x2 = w_arr * t2
            d0 = np.abs(x1[:, 0] - x2[:, 0])
            d1 = np.abs(x1[:, 1] - x2[:, 1])
            # Ties = FAIL (-1)
            t_hat = np.where(d0 > d1, 0, np.where(d1 > d0, 1, -1))
            loc_ok = (t_hat == t_star).astype(np.float64)
            joint_ok = np.zeros(n_ho, dtype=np.float64)
            sign_chg_loc = np.zeros(n_ho, dtype=np.float64)
            for i in range(n_ho):
                th = int(t_hat[i])
                if th == int(t_star[i]) and (x1[i, th] * y1_act[i] > 0.0) and (x2[i, th] * y2_act[i] > 0.0):
                    joint_ok[i] = 1.0
                sc0 = (x1[i, 0] * x2[i, 0]) < 0.0
                sc1 = (x1[i, 1] * x2[i, 1]) < 0.0
                if (sc0 and not sc1 and int(t_star[i]) == 0) or (sc1 and not sc0 and int(t_star[i]) == 1):
                    sign_chg_loc[i] = 1.0
            # Lean Theorem 10 sufficient margin: |x1[t*] - x2[t*]| - |x1[other] - x2[other]| > 0
            margins = np.array([
                abs(x1[i, int(t_star[i])] - x2[i, int(t_star[i])]) - abs(x1[i, 1 - int(t_star[i])] - x2[i, 1 - int(t_star[i])])
                for i in range(n_ho)
            ], dtype=np.float64)
            return joint_ok, loc_ok, sign_chg_loc, margins

        g4_joint, g4_loc, g4_signchg, g4_margins = _eval_pair_diff(MMho_m1["tuple2_nb"], MMho_m2["tuple2_nb"], w_nb_ring, w_nb_alk)
        g4_lp_joint, g4_lp_loc, _, _ = _eval_pair_diff(MMho_m1["tuple2_lp"], MMho_m2["tuple2_lp"], w_lp_ring, w_lp_alk)

        # Partner-swap invariance verification (Lean Theorem 12!)
        w_arr_chk = np.where(is_r2 == 1, w_nb_ring, w_nb_alk)[:, None]
        x1_sw, x2_sw = w_arr_chk * MMho_m2["tuple2_nb"], w_arr_chk * MMho_m1["tuple2_nb"]
        d0_sw, d1_sw = np.abs(x1_sw[:, 0] - x2_sw[:, 0]), np.abs(x1_sw[:, 1] - x2_sw[:, 1])
        t_hat_sw = np.where(d0_sw > d1_sw, 0, np.where(d1_sw > d0_sw, 1, -1))
        joint_sw = np.array([
            1.0 if (int(t_hat_sw[i]) == int(t_star[i]) and x1_sw[i, int(t_hat_sw[i])] * y2_act[i] > 0.0 and x2_sw[i, int(t_hat_sw[i])] * y1_act[i] > 0.0) else 0.0
            for i in range(n_ho)
        ], dtype=np.float64)
        swap_invariant = bool(np.array_equal(g4_joint, joint_sw))
        require(swap_invariant, "G4 partner-swap invariance violated!")

        suff_min = np.minimum(np.min(MMho_m1["tuple2_suff"], axis=1), np.min(MMho_m2["tuple2_suff"], axis=1))
        g4_kl = _eval_bounded_kl(g4_joint, g4_grps, 0.90)
        g4_det = g4_avail and blind2d_exact_zero and swap_invariant and (w_nb_ring > 0.0) and (w_nb_alk > 0.0)
        p_G4_raw = g4_kl["p_kl"] if g4_det else 1.0

        def _ho_sub(mask: np.ndarray) -> dict:
            if not np.any(mask):
                return {"n_pairs": 0}
            return {
                "n_pairs": int(np.sum(mask)),
                "joint_acc": float(np.mean(g4_joint[mask])),
                "localization_acc": float(np.mean(g4_loc[mask])),
                "sign_change_loc_acc": float(np.mean(g4_signchg[mask])),
                "local_plane_joint_acc": float(np.mean(g4_lp_joint[mask])),
            }

        g4_summary = {
            "available": g4_avail,
            "n_pairs": int(n_ho),
            "n_components": n_comp_g4,
            "partner_swap_invariant": swap_invariant,
            "joint_acc": g4_kl["obs"],
            "localization_acc": float(np.mean(g4_loc)),
            "sign_change_loc_acc": float(np.mean(g4_signchg)),
            "local_plane_joint_acc": float(np.mean(g4_lp_joint)),
            "local_plane_loc_acc": float(np.mean(g4_lp_loc)),
            "lean_thm10_margin_gt0_rate": float(np.mean(g4_margins > 0.0)),
            "lean_thm13_suff_gt0_rate": float(np.mean(suff_min > 0.0)),
            "lean_thm13_suff_gt0_joint_acc": float(np.mean(g4_joint[suff_min > 0.0])) if np.any(suff_min > 0.0) else None,
            "subgroups": {
                "ring2": _ho_sub(is_r2 == 1),
                "alkene2": _ho_sub(is_r2 == 0),
            },
            "test_kl": g4_kl,
        }
    else:
        g4_avail, g4_det, p_G4_raw = False, False, 1.0
        g4_summary = {"available": False, "n_pairs": 0, "n_components": 0}

    # =========================================================================
    # GATE G5: Zero-Recalibration Cross-Motif Chiral-Distractor Isolation (AC -> RC_test_chiral)
    #          + Mandatory Chirality & Diastereomer Parity Battery (Astra Sec. 7)
    # =========================================================================
    ac_queries = {
        "AC_test_chiral_pos": AC_te_cp,
        "AC_test_chiral_neg": AC_te_cn,
        "RC_test_chiral_pos": RC_te_cp,
        "RC_test_chiral_neg": RC_te_cn,
        "RC_test_chiral_pos_ref": RC_te_cp_ref,
        "RC_test_chiral_neg_ref": RC_te_cn_ref,
    }
    if has_ac_te_alk and AC_te_ap is not None and AC_te_an is not None:
        ac_queries["AC_test_alk_pos"] = AC_te_ap
        ac_queries["AC_test_alk_neg"] = AC_te_an
    K_ac_cal, K_ac_qs, ac_tfms, ac_gram_diag = build_kernel_bank(AC_cal_joint, ac_queries, AC_anc, AC_CHANNELS)
    ac_live_traj = integrate_certified_clr(K_ac_cal, Y_ac_cal, AC_cal_groups, mode="log_rel", run_refinement=True)

    # Zero-recalibration evaluation of AC living cavity on RC_test_chiral (chiral axis = col 1)
    p_ac_live_rc_cp = predict_from_state(K_ac_cal, K_ac_qs["RC_test_chiral_pos"], ac_live_traj["_x_end_arr"], Y_ac_cal)[:, 1]
    p_ac_live_rc_cn = predict_from_state(K_ac_cal, K_ac_qs["RC_test_chiral_neg"], ac_live_traj["_x_end_arr"], Y_ac_cal)[:, 1]
    p_ac_live_rc_cp_ref = predict_from_state(K_ac_cal, K_ac_qs["RC_test_chiral_pos_ref"], ac_live_traj["_x_end_arr"], Y_ac_cal)[:, 1]
    p_ac_live_rc_cn_ref = predict_from_state(K_ac_cal, K_ac_qs["RC_test_chiral_neg_ref"], ac_live_traj["_x_end_arr"], Y_ac_cal)[:, 1]
    # Exact reflection-projected odd readout f_C^-(X) = 0.5 * (f_C(X) - f_C(JX))
    p_ac_live_rc_cp_odd = 0.5 * (p_ac_live_rc_cp - p_ac_live_rc_cp_ref)
    p_ac_live_rc_cn_odd = 0.5 * (p_ac_live_rc_cn - p_ac_live_rc_cn_ref)

    # AC-in-motif check
    p_ac_live_ac_cp = predict_from_state(K_ac_cal, K_ac_qs["AC_test_chiral_pos"], ac_live_traj["_x_end_arr"], Y_ac_cal)[:, 1]
    p_ac_live_ac_cn = predict_from_state(K_ac_cal, K_ac_qs["AC_test_chiral_neg"], ac_live_traj["_x_end_arr"], Y_ac_cal)[:, 1]

    # Matched Chiral_Acyclic vs Pooled Chiral_All (BOTH calibrated strictly on AC_cal_joint!)
    dir_acyc = _fit_direct_linear_ridge(
        AC_anc["Chiral_Acyclic"], AC_cal_joint["Chiral_Acyclic"], Y_ac_cal[:, 1],
        {"rc_cp": RC_te_cp["Chiral_Acyclic"], "rc_cn": RC_te_cn["Chiral_Acyclic"], "rc_cp_ref": RC_te_cp_ref["Chiral_Acyclic"]},
        odd_zero_center=True, lam=LAM_RIDGE,
    )
    dir_all = _fit_direct_linear_ridge(
        AC_anc["Chiral_All"], AC_cal_joint["Chiral_All"], Y_ac_cal[:, 1],
        {"rc_cp": RC_te_cp["Chiral_All"], "rc_cn": RC_te_cn["Chiral_All"], "rc_cp_ref": RC_te_cp_ref["Chiral_All"]},
        odd_zero_center=True, lam=LAM_RIDGE,
    )
    max_w_acyc_vs_all_on_ac = float(np.max(np.abs(dir_acyc["w"] - dir_all["w"])))
    require(max_w_acyc_vs_all_on_ac <= 1e-12, f"Chiral_All != Chiral_Acyclic on AC calibration: {max_w_acyc_vs_all_on_ac}")

    # Kernel-only comparators on Chiral_Acyclic vs Chiral_All (strictly AC_anchor scales!)
    idx_ca = AC_CHANNELS.index("Chiral_Acyclic")
    x_k_acyc, _, _ = solve_grouped_loocv_1d([K_ac_cal[idx_ca]], np.array([1.0]), Y_ac_cal[:, 1:2], AC_cal_groups)
    p_k_acyc_cp = predict_from_state([K_ac_cal[idx_ca]], [K_ac_qs["RC_test_chiral_pos"][idx_ca]], x_k_acyc, Y_ac_cal[:, 1:2]).ravel()
    p_k_acyc_cn = predict_from_state([K_ac_cal[idx_ca]], [K_ac_qs["RC_test_chiral_neg"][idx_ca]], x_k_acyc, Y_ac_cal[:, 1:2]).ravel()

    tfm_all_ac = fit_anchor_channel_transforms(AC_anc, ("Chiral_All",))["Chiral_All"]
    K_ac_all_cal = eval_channel_kernel(AC_cal_joint, AC_cal_joint, "Chiral_All", tfm_all_ac)
    K_ac_all_cal = 0.5 * (K_ac_all_cal + K_ac_all_cal.T)
    require(float(np.max(np.abs(K_ac_all_cal - K_ac_cal[idx_ca]))) <= 1e-12, "Kernel Chiral_All != Chiral_Acyclic on AC!")
    K_ac_all_rc_cp = eval_channel_kernel(RC_te_cp, AC_cal_joint, "Chiral_All", tfm_all_ac)
    K_ac_all_rc_cn = eval_channel_kernel(RC_te_cn, AC_cal_joint, "Chiral_All", tfm_all_ac)
    x_k_all, _, _ = solve_grouped_loocv_1d([K_ac_all_cal], np.array([1.0]), Y_ac_cal[:, 1:2], AC_cal_groups)
    p_k_all_cp = predict_from_state([K_ac_all_cal], [K_ac_all_rc_cp], x_k_all, Y_ac_cal[:, 1:2]).ravel()
    p_k_all_cn = predict_from_state([K_ac_all_cal], [K_ac_all_rc_cn], x_k_all, Y_ac_cal[:, 1:2]).ravel()

    # Parity battery: even-only predictor on RC_cal_joint (Global_Spec3D + Metric_3D2D + NB_Ring + Blind_2D)
    even_idxs = [RC_CHANNELS.index(c) for c in ("Blind_2D", "NB_Ring", "Global_Spec3D", "Metric_3D2D")]
    K_rc_even_cal = [K_rc_cal[i] for i in even_idxs]
    x_even, _, _ = solve_grouped_loocv_1d(K_rc_even_cal, np.full(len(even_idxs), 1.0 / len(even_idxs)), Y_rc_cal[:, 1:2], RC_cal_groups)
    p_even_cp = predict_from_state(K_rc_even_cal, [K_rc_qs["RC_test_chiral_pos"][i] for i in even_idxs], x_even, Y_rc_cal[:, 1:2]).ravel()
    p_even_cn = predict_from_state(K_rc_even_cal, [K_rc_qs["RC_test_chiral_neg"][i] for i in even_idxs], x_even, Y_rc_cal[:, 1:2]).ravel()
    p_even_cp_ref = predict_from_state(K_rc_even_cal, [K_rc_qs["RC_test_chiral_pos_ref"][i] for i in even_idxs], x_even, Y_rc_cal[:, 1:2]).ravel()

    # RC living cavity reflection-projected readouts (f_C^- and f_R^+)
    p_rc_live_cp_ref = predict_from_state(K_rc_cal, K_rc_qs["RC_test_chiral_pos_ref"], g1_live_traj["_x_end_arr"], Y_rc_cal)
    p_rc_live_cn_ref = predict_from_state(K_rc_cal, K_rc_qs["RC_test_chiral_neg_ref"], g1_live_traj["_x_end_arr"], Y_rc_cal)
    p_rc_live_rp_ref = predict_from_state(K_rc_cal, K_rc_qs["RC_test_ring_pos_ref"], g1_live_traj["_x_end_arr"], Y_rc_cal)
    p_rc_live_rn_ref = predict_from_state(K_rc_cal, K_rc_qs["RC_test_ring_neg_ref"], g1_live_traj["_x_end_arr"], Y_rc_cal)
    rc_live_cp_odd = 0.5 * (g1_comps["cav_live"]["_pred_cp"][:, 1] - p_rc_live_cp_ref[:, 1])
    rc_live_cn_odd = 0.5 * (g1_comps["cav_live"]["_pred_cn"][:, 1] - p_rc_live_cn_ref[:, 1])
    rc_live_rp_even = 0.5 * (g1_comps["cav_live"]["_pred_rp"][:, 0] + p_rc_live_rp_ref[:, 0])
    rc_live_rn_even = 0.5 * (g1_comps["cav_live"]["_pred_rn"][:, 0] + p_rc_live_rn_ref[:, 0])

    yc_p, yc_n = Y_rc_te_cp[:, 1], Y_rc_te_cn[:, 1]
    g5_arms = {
        "ac_live": _pair_axis_metrics(p_ac_live_rc_cp, p_ac_live_rc_cn, yc_p, yc_n),
        "ac_live_odd_proj": _pair_axis_metrics(p_ac_live_rc_cp_odd, p_ac_live_rc_cn_odd, yc_p, yc_n),
        "ac_chiral_acyclic_direct": _pair_axis_metrics(dir_acyc["preds"]["rc_cp"], dir_acyc["preds"]["rc_cn"], yc_p, yc_n),
        "ac_chiral_acyclic_kernel": _pair_axis_metrics(p_k_acyc_cp, p_k_acyc_cn, yc_p, yc_n),
        "ac_chiral_all_direct": _pair_axis_metrics(dir_all["preds"]["rc_cp"], dir_all["preds"]["rc_cn"], yc_p, yc_n),
        "ac_chiral_all_kernel": _pair_axis_metrics(p_k_all_cp, p_k_all_cn, yc_p, yc_n),
        "rc_even_only_diastereomer_ctrl": _pair_axis_metrics(p_even_cp, p_even_cn, yc_p, yc_n),
        "rc_live_chiral_odd_proj": _pair_axis_metrics(rc_live_cp_odd, rc_live_cn_odd, yc_p, yc_n),
    }

    # Mandatory Astra R1 P1-3 diastereomer vs mirror-enantiomer decomposition on RC_test_chiral & RC_cal_chiral!
    rc_cal_c_is_en = np.array([
        _is_mirror_enantiomer_pair(r["pos_smi"], r["neg_smi"]) for r in lock["manifests"]["RC_cal_chiral"]
    ], dtype=bool)
    rc_te_c_is_en = np.array([
        _is_mirror_enantiomer_pair(r["pos_smi"], r["neg_smi"]) for r in lock["manifests"]["RC_test_chiral"]
    ], dtype=bool)
    rc_te_c_is_dia = ~rc_te_c_is_en

    def _subset_g5(mask: np.ndarray) -> Dict[str, Any]:
        if not np.any(mask):
            return {"n_pairs": 0}
        return {
            "n_pairs": int(np.sum(mask)),
            "arms": {
                aname: {
                    "ind_acc": float(np.mean(arec["_ind_pp"][mask])),
                    "pair_acc": float(np.mean(arec["_pair_pp"][mask])),
                    "mse": float(np.mean(arec["_mse_pp"][mask])),
                }
                for aname, arec in g5_arms.items()
            },
        }

    diastereomer_breakdown = {
        "rc_cal_chiral_n_enantiomers": int(np.sum(rc_cal_c_is_en)),
        "rc_cal_chiral_n_diastereomers": int(np.sum(~rc_cal_c_is_en)),
        "rc_test_chiral_n_enantiomers": int(np.sum(rc_te_c_is_en)),
        "rc_test_chiral_n_diastereomers": int(np.sum(rc_te_c_is_dia)),
        "rc_test_chiral_enantiomer_indices": [int(i) for i in np.where(rc_te_c_is_en)[0]],
        "genuine_diastereomers_only": _subset_g5(rc_te_c_is_dia),
        "mirror_enantiomers_only": _subset_g5(rc_te_c_is_en),
    }

    # Exact mirror-pair (X_pos vs JX_pos, where y_chiral flips +1 -> -1!) parity audit
    mirror_battery = {
        "ac_live_exact_mirror": _pair_axis_metrics(p_ac_live_rc_cp, p_ac_live_rc_cp_ref, yc_p, -yc_p),
        "ac_chiral_acyclic_direct_exact_mirror": _pair_axis_metrics(dir_acyc["preds"]["rc_cp"], dir_acyc["preds"]["rc_cp_ref"], yc_p, -yc_p),
        "ac_chiral_all_direct_exact_mirror": _pair_axis_metrics(dir_all["preds"]["rc_cp"], dir_all["preds"]["rc_cp_ref"], yc_p, -yc_p),
        "rc_even_only_exact_mirror": _pair_axis_metrics(p_even_cp, p_even_cp_ref, yc_p, -yc_p),
        "rc_even_only_exact_mirror_max_abs_diff": float(np.max(np.abs(p_even_cp - p_even_cp_ref))),
        "rc_live_ring_even_proj": _pair_axis_metrics(rc_live_rp_even, rc_live_rn_even, Y_rc_te_rp[:, 0], Y_rc_te_rn[:, 0]),
    }

    g5_kl_I = _eval_bounded_kl(g5_arms["ac_live"]["_ind_pp"], RC_te_c_groups, 0.80)
    g5_kl_P = _eval_bounded_kl(g5_arms["ac_live"]["_pair_pp"], RC_te_c_groups, 0.85)
    g5_vs_all_dir = paired_component_signflip_and_boot(
        g5_arms["ac_live"]["_ind_pp"] - g5_arms["ac_chiral_all_direct"]["_ind_pp"],
        RC_te_c_groups, threshold_delta=0.0, n_perm=n_perm, seed=SEED_G5_TEST,
    )
    g5_vs_all_ker = paired_component_signflip_and_boot(
        g5_arms["ac_live"]["_ind_pp"] - g5_arms["ac_chiral_all_kernel"]["_ind_pp"],
        RC_te_c_groups, threshold_delta=0.0, n_perm=n_perm, seed=SEED_G5_TEST + 1,
    )
    g5_det = (
        blind2d_exact_zero
        and mirror_controls_ok
        and bool(ac_live_traj["certified"])
        and (max_w_acyc_vs_all_on_ac <= 1e-12)
        and (mirror_battery["rc_even_only_exact_mirror_max_abs_diff"] <= 1e-12)
    )
    p_G5_raw = max(g5_kl_I["p_kl"], g5_kl_P["p_kl"], float(g5_vs_all_dir["p_value"]), float(g5_vs_all_ker["p_value"])) if g5_det else 1.0

    # =========================================================================
    # GATE G6: Sealed-Curve Dual-7B Causal Steering on RC_test_ring
    # =========================================================================
    # Calibration conditional leave-one-component-out readout RMS normalization (Astra R1 P1-4:
    # exact component deletion in ridge readout at fixed calibration-learned x(T); zero held-out test leakage!)
    oof_live = compute_oob_oof_predictions(K_rc_cal, g1_live_traj["_x_end_arr"], g1_live_traj["_a_arr"], Y_rc_cal, RC_cal_groups)
    c_rms_live = max(float(np.sqrt(np.mean(oof_live[:, 0] ** 2))), 1e-12)

    oof_wrong = compute_oob_oof_predictions(
        K_rc_cal, env_chiral_traj["_x_end_arr"], env_chiral_traj["_a_arr"], Y_rc_cal[:, 0:1], RC_cal_groups
    )
    c_rms_wrong = max(float(np.sqrt(np.mean(oof_wrong[:, 0] ** 2))), 1e-12)

    s_live_rp = g1_comps["cav_live"]["_pred_rp"][:, 0]
    s_live_rn = g1_comps["cav_live"]["_pred_rn"][:, 0]
    s_wrong_rp = predict_from_state(K_rc_cal, K_rc_qs["RC_test_ring_pos"], env_chiral_traj["_x_end_arr"], Y_rc_cal[:, 0:1]).ravel()
    s_wrong_rn = predict_from_state(K_rc_cal, K_rc_qs["RC_test_ring_neg"], env_chiral_traj["_x_end_arr"], Y_rc_cal[:, 0:1]).ravel()

    # Additional steering diagnostics: raw NB_Ring, local-plane ring, sign-only, reflection-even projected, Blind_2D
    nb_fit = fit_zero_intercept_scalar_ridge(RC_cal_rp["NB_Ring"], RC_cal_rn["NB_Ring"], lam=LAM_RIDGE)
    lp_fit = fit_zero_intercept_scalar_ridge(RC_cal_rp["LP_Ring"], RC_cal_rn["LP_Ring"], lam=LAM_RIDGE)
    idx_live_p, idx_live_n = _scores_to_grid_idx(s_live_rp, c_rms_live), _scores_to_grid_idx(s_live_rn, c_rms_live)
    idx_sign_p, idx_sign_n = _sign_only_from_scores(s_live_rp, s_live_rn)

    g6_dose_arms = {
        "cav_live": (idx_live_p, idx_live_n),
        "wrong_env_frozen": (_scores_to_grid_idx(s_wrong_rp, c_rms_wrong), _scores_to_grid_idx(s_wrong_rn, c_rms_wrong)),
        "cav_live_sign_only": (idx_sign_p, idx_sign_n),
        "cav_live_even_proj": (_scores_to_grid_idx(rc_live_rp_even, c_rms_live), _scores_to_grid_idx(rc_live_rn_even, c_rms_live)),
        "raw_nb_ring": (
            _scores_to_grid_idx(nb_fit["slope"] * RC_te_rp["NB_Ring"].ravel(), nb_fit["c_rms"]),
            _scores_to_grid_idx(nb_fit["slope"] * RC_te_rn["NB_Ring"].ravel(), nb_fit["c_rms"]),
        ),
        "local_plane_ring": (
            _scores_to_grid_idx(lp_fit["slope"] * RC_te_rp["LP_Ring"].ravel(), lp_fit["c_rms"]),
            _scores_to_grid_idx(lp_fit["slope"] * RC_te_rn["LP_Ring"].ravel(), lp_fit["c_rms"]),
        ),
        "blind_2d": (np.full(len(RC_te_r_groups), 128, dtype=np.int32), np.full(len(RC_te_r_groups), 128, dtype=np.int32)),
    }

    sh_ids = list(SHARED_SETS.keys())
    rg_ids = list(RING_SETS.keys())
    g6_blocks = [
        ("shared_branch_single", "shared", sh_ids, "branch_single", 4, True),
        ("ring_dyn_post", "ring", rg_ids, "dyn_post", 5, True),
        ("ring_const_post_diag", "ring", rg_ids, "const_post", 0, False),
        ("ring_dyn_post_prefix_only_diag", "ring", rg_ids, "dyn_post_prefix_only", 0, False),
        ("ring_branch_single_diag", "ring", rg_ids, "branch_single", 0, False),
    ]

    g6_models: Dict[str, Dict[str, Any]] = {"qwen": {}, "olmo2": {}}
    g6_contrasts: Dict[str, Any] = {"qwen": {}, "olmo2": {}}
    g6_ps: List[float] = []
    g6_det = preflight_ok and blind2d_exact_zero and bool(g1_live_traj["certified"]) and bool(env_chiral_traj["certified"])

    for m_idx, mkey in enumerate(("qwen", "olmo2")):
        if not routing_audit[mkey]["ring_dyn_post_valid"]:
            g6_det = False
        gnpz = gpu_npzs[mkey]
        for b_idx, (bname, blk, sids, mode, min_breadth, is_conf) in enumerate(g6_blocks):
            g6_models[mkey][bname] = {}
            pp_cache: Dict[str, dict] = {}
            for aname, (ip, in_) in g6_dose_arms.items():
                need_pp = is_conf and aname in ("cav_live", "wrong_env_frozen")
                res = _score_llm_block(gnpz, blk, sids, mode, ip, in_, return_per_pair=need_pp)
                if need_pp:
                    pp_cache[aname] = res.pop("_pp")
                g6_models[mkey][bname][aname] = res

            if is_conf:
                pp_l = pp_cache["cav_live"]
                pp_w = pp_cache["wrong_env_frozen"]
                kI = _eval_bounded_kl(pp_l["ind"], RC_te_r_groups, 0.55)
                kP = _eval_bounded_kl(pp_l["ass"], RC_te_r_groups, 0.60)
                tR = paired_component_signflip_and_boot(pp_l["rev"], RC_te_r_groups, threshold_delta=0.10, n_perm=n_perm, seed=SEED_G6_TEST + 10 * m_idx + 3 * b_idx)
                tF = paired_component_signflip_and_boot(pp_l["fdiv_eff"], RC_te_r_groups, threshold_delta=0.0, n_perm=n_perm, seed=SEED_G6_TEST + 10 * m_idx + 3 * b_idx + 1)
                tW = paired_component_signflip_and_boot(pp_l["ind"] - pp_w["ind"], RC_te_r_groups, threshold_delta=0.0, n_perm=n_perm, seed=SEED_G6_TEST + 10 * m_idx + 3 * b_idx + 2)
                g6_contrasts[mkey][bname] = {"I_kl": kI, "P_kl": kP, "R_gt_010": tR, "F_gt_0": tF, "beat_wrong_env_frozen": tW}
                g6_ps.extend([kI["p_kl"], kP["p_kl"], float(tR["p_value"]), float(tF["p_value"]), float(tW["p_value"])])
                if g6_models[mkey][bname]["cav_live"]["breadth_pass"] < min_breadth:
                    g6_det = False
                # Verify Blind_2D zero-dose identity under established tie=0.5 convention (P0-2 fix!):
                # I = 0.5, P = 0.5 (chance tie assignment), R = 0.0 (zero reversal gain), F = 0.0 (zero divergence)
                b2 = g6_models[mkey][bname]["blind_2d"]
                if (
                    abs(b2["ind_acc"] - 0.5) > 1e-12
                    or abs(b2["pair_acc"] - 0.5) > 1e-12
                    or abs(b2["rev_gain"]) > 1e-12
                    or abs(b2["fdiv_eff"]) > 1e-12
                ):
                    g6_det = False

    p_G6_raw = max(g6_ps) if g6_det else 1.0

    # =========================================================================
    # HOLM-6 ADJUSTMENT & SUMMARY ASSEMBLY
    # =========================================================================
    raw_ps = {"G1": p_G1_raw, "G2": p_G2_raw, "G3": p_G3_raw, "G4": p_G4_raw, "G5": p_G5_raw, "G6": p_G6_raw}
    holm_ps = holm_bonferroni(raw_ps)

    def _verdict(det: bool, ph: float, avail: bool = True) -> str:
        if not avail:
            return "UNAVAILABLE"
        return "PASS" if (det and ph <= HOLM_ALPHA) else "FAIL"

    gates = {
        "G1": {
            "claim": "Scale-invariant Log-Mean-PRESS living CLR beats all 9 controls on RC equal-weight 4-cell MSE",
            "det_ok": g1_det,
            "p_raw": p_G1_raw,
            "p_holm": holm_ps["G1"],
            "verdict": _verdict(g1_det, holm_ps["G1"]),
            "detail": (
                f"cav_live MSE={g1_comps['cav_live']['mse_4cell']:.5f} vs unif={g1_comps['static_unif']['mse_4cell']:.5f}, "
                f"loocv={g1_comps['kridge_loocv']['mse_4cell']:.5f}, kta={g1_comps['kta_static']['mse_4cell']:.5f}, "
                f"add_resc={g1_comps['cav_additive_rescaled']['mse_4cell']:.5f}, sham={g1_comps['cav_sham']['mse_4cell']:.5f}"
            ),
        },
        "G2": {
            "claim": "Bidirectional living switching (Ring<->Chiral) beats frozen/gamma/shadow/sham on time-integrated MSE",
            "det_ok": g2_det,
            "p_raw": p_G2_raw,
            "p_holm": holm_ps["G2"],
            "verdict": _verdict(g2_det, holm_ps["G2"]),
            "detail": (
                f"R->C IntMSE={g2_r2c['arms']['switch_live']['int_mse']:.5f} (froz={g2_r2c['arms']['wrong_env_frozen']['int_mse']:.5f}, "
                f"shad={g2_r2c['arms']['switch_shadow']['int_mse']:.5f}); "
                f"C->R IntMSE={g2_c2r['arms']['switch_live']['int_mse']:.5f} (froz={g2_c2r['arms']['wrong_env_frozen']['int_mse']:.5f}, "
                f"shad={g2_c2r['arms']['switch_shadow']['int_mse']:.5f})"
            ),
        },
        "G3": {
            "claim": "Query-free simultaneous recovery on MM_hetero (both>85%, active P>90%, +15pp over blind NB_Pooled)",
            "available": g3_avail,
            "det_ok": g3_det,
            "p_raw": p_G3_raw,
            "p_holm": holm_ps["G3"],
            "verdict": _verdict(g3_det, holm_ps["G3"], avail=g3_avail),
            "detail": (
                f"n_comp={g3_summary.get('n_components', 0)}, both={100*g3_summary.get('simultaneous_both_acc', 0):.1f}%, "
                f"act_P={100*g3_summary.get('active_pair_acc', 0):.1f}%, "
                f"act_I={100*g3_summary.get('active_ind_acc', 0):.1f}% vs pooled={100*g3_summary.get('nb_pooled_active_ind_acc', 0):.1f}%"
                if g3_summary.get("n_components", 0) > 0 else "n_comp=0 (UNAVAILABLE)"
            ),
        },
        "G4": {
            "claim": "Automorphism-safe unlabeled pair-differential localization + signed orientation on MM_homo (>90%)",
            "available": g4_avail,
            "det_ok": g4_det,
            "p_raw": p_G4_raw,
            "p_holm": holm_ps["G4"],
            "verdict": _verdict(g4_det, holm_ps["G4"], avail=g4_avail),
            "detail": (
                f"n_comp={g4_summary.get('n_components', 0)}, joint={100*g4_summary.get('joint_acc', 0):.1f}%, "
                f"loc={100*g4_summary.get('localization_acc', 0):.1f}%, LP_joint={100*g4_summary.get('local_plane_joint_acc', 0):.1f}%"
                if g4_summary.get("n_components", 0) > 0 else "n_comp=0 (UNAVAILABLE)"
            ),
        },
        "G5": {
            "claim": "Zero-recalibration AC->RC_test_chiral distractor isolation (I>80%, P>85%, beats pooled Chiral_All)",
            "det_ok": g5_det,
            "p_raw": p_G5_raw,
            "p_holm": holm_ps["G5"],
            "verdict": _verdict(g5_det, holm_ps["G5"]),
            "detail": (
                f"ac_live I/P={100*g5_arms['ac_live']['ind_acc']:.1f}%/{100*g5_arms['ac_live']['pair_acc']:.1f}% "
                f"vs Chiral_All dir={100*g5_arms['ac_chiral_all_direct']['ind_acc']:.1f}%, "
                f"ker={100*g5_arms['ac_chiral_all_kernel']['ind_acc']:.1f}%"
            ),
        },
        "G6": {
            "claim": "Sealed-curve dual-7B steering from living-discovered ring readout beats wrong_env_frozen & Blind_2D",
            "det_ok": g6_det,
            "p_raw": p_G6_raw,
            "p_holm": holm_ps["G6"],
            "verdict": _verdict(g6_det, holm_ps["G6"]),
            "detail": (
                f"Qwen sh/rg I={100*g6_models['qwen']['shared_branch_single']['cav_live']['ind_acc']:.1f}%/"
                f"{100*g6_models['qwen']['ring_dyn_post']['cav_live']['ind_acc']:.1f}%; "
                f"OLMo2 sh/rg I={100*g6_models['olmo2']['shared_branch_single']['cav_live']['ind_acc']:.1f}%/"
                f"{100*g6_models['olmo2']['ring_dyn_post']['cav_live']['ind_acc']:.1f}%"
            ),
        },
    }

    disclosures = [
        "Evidence ceiling is PRELIMINARY / EXPLORATORY; PROVEN (Lean 4) applies strictly to the 13/13 declarations in lean/ScaleInvariantMultiSite.lean under their stated mathematical premises.",
        "Gate G6 reuses M3D-23's sealed molecule-independent prompt suite and dual-7B GPU dose-response curves (raw_gpu_qwen.npz, raw_gpu_olmo2.npz) verbatim without new prompt screening or GPU runs.",
        "Gate G6 dose normalization uses calibration conditional leave-one-component-out readout RMS at the fixed calibration-learned CLR state x(T) (zero held-out test leakage; distinct from nested per-fold CLR ODE re-integration).",
        "Carried forward from M3D-23: Qwen oracle_screen_v2_receipt.json had complete=false on ring_v2_stem_2 (20/24 variants; excluded from rg1..8) and ring prompts use 'cycloalkane' phrasing while RC rings include heterocycles.",
        "Paired component sign-flip p-values are exact finite-sample randomization tests under symmetry/exchangeability of shifted component contrasts around threshold_delta and are complemented by intact-component bootstrap 95% CIs.",
        "Zero neural networks and zero stereochemistry flags are used inside molecular feature extraction or living CLR coupling dynamics (dK/dt != 0); external ground-truth labels use RDKit rdCIPLabeler.AssignCIPLabels.",
    ]

    summary = _strip_private({
        "study_id": "M3D-24",
        "run_id": "multisite01",
        "evidence_tier": "PRELIMINARY / EXPLORATORY",
        "disclosures": disclosures,
        "custody": {
            "cohort_lock_sha256": digest(lock_path),
            "cohort_bundle_sha256": digest(bundle_path),
            "sealed_gpu_meta_sha256": pins[gpu_meta_rel],
            "sealed_raw_gpu_qwen_sha256": pins[qwen_rel],
            "sealed_raw_gpu_olmo2_sha256": pins[olmo_rel],
            "n_perm": int(n_perm),
            "n_sham_draws": int(N_SHAM_DRAWS),
            "holm_alpha": HOLM_ALPHA,
            "preflight_ok": preflight_ok,
            "blind2d_exact_zero": blind2d_exact_zero,
            "max_blind2d_diff": max_b2d_diff,
            "mirror_controls_ok": mirror_controls_ok,
            "max_even_mirror_diff": max_even_mirror,
            "max_odd_mirror_residual": max_odd_mirror,
            "max_ac_chiral_ring": max_ac_chiral_ring,
        },
        "routing_audit": routing_audit,
        "gates": gates,
        "n_gates_passed": sum(1 for g in gates.values() if g["verdict"] == "PASS"),
        "g1_joint_clr": {
            "channels": list(RC_CHANNELS),
            "gram_diagnostics": rc_gram_diag,
            "trajectories": {
                "cav_live": g1_live_traj,
                "cav_gamma_only": g1_gamma_traj,
                "cav_shadow": g1_shad_tot_traj,
                "cav_shadow_live_rich": g1_shad_lr_traj,
                "cav_additive_rescaled": g1_add_resc_traj,
                "cav_additive_m3d23": g1_add_raw_traj,
            },
            "comparators": g1_comps,
            "contrasts": g1_contrasts,
        },
        "g2_switching": {
            "pre_switch_env_ring": env_ring_traj,
            "pre_switch_env_chiral": env_chiral_traj,
            "ring_to_chiral": g2_r2c,
            "chiral_to_ring": g2_c2r,
        },
        "g3_mm_hetero": g3_summary,
        "g4_mm_homo": g4_summary,
        "g5_chiral_isolation": {
            "ac_channels": list(AC_CHANNELS),
            "ac_gram_diagnostics": ac_gram_diag,
            "ac_live_trajectory": ac_live_traj,
            "ac_in_motif_chiral": _pair_axis_metrics(p_ac_live_ac_cp, p_ac_live_ac_cn, bundle["AC_test_chiral__pos_y_chiral"].astype(np.float64), bundle["AC_test_chiral__neg_y_chiral"].astype(np.float64)),
            "max_w_acyc_vs_all_on_ac": max_w_acyc_vs_all_on_ac,
            "rc_test_chiral_arms": g5_arms,
            "diastereomer_vs_enantiomer_breakdown": diastereomer_breakdown,
            "parity_mirror_battery": mirror_battery,
            "tests": {
                "ac_live_I_kl": g5_kl_I,
                "ac_live_P_kl": g5_kl_P,
                "beat_chiral_all_direct": g5_vs_all_dir,
                "beat_chiral_all_kernel": g5_vs_all_ker,
            },
        },
        "g6_dual7b_steering": {
            "c_rms_live_cond_loocv": c_rms_live,
            "c_rms_wrong_env_cond_loocv": c_rms_wrong,
            "models": g6_models,
            "contrasts": g6_contrasts,
        },
    })

    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    html_bytes = render_multisite_html(summary).encode("utf-8")

    summary_path = out_dir / "summary.json"
    html_path = out_dir / "comparison.html"
    receipts_path = out_dir / "receipts.sha256"

    if verify_only:
        require(summary_path.exists() and html_path.exists() and receipts_path.exists(), "Cannot --verify: outputs missing")
        require(summary_path.read_bytes() == summary_bytes, "VERIFY FAILED: summary.json byte mismatch!")
        require(html_path.read_bytes() == html_bytes, "VERIFY FAILED: comparison.html byte mismatch!")
        for line in receipts_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_h, rel_p = line.split()
            target_p = (ROOT / rel_p) if (ROOT / rel_p).exists() else (out_dir / rel_p)
            require(digest(target_p) == exp_h, f"VERIFY FAILED: digest mismatch for {rel_p}")
        print("VERIFY PASS: summary.json, comparison.html, and all receipts.sha256 match byte-for-byte!", flush=True)
        return summary

    summary_path.write_bytes(summary_bytes)
    html_path.write_bytes(html_bytes)

    def _rel_label(p: Path) -> str:
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            return p.relative_to(out_dir).as_posix()

    tracked = sorted(
        [p for p in (lock_path, bundle_path, summary_path, html_path) if p.exists()],
        key=_rel_label,
    )
    receipts_path.write_text("\n".join(f"{digest(p)}  {_rel_label(p)}" for p in tracked) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path.name}, {html_path.name}, and {receipts_path.name} ({len(tracked)} receipts).", flush=True)
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        g = gates[gid]
        print(f"  {gid}: {g['verdict']:11s} (p_raw={g['p_raw']:.4g}, p_holm={g['p_holm']:.4g}) — {g['detail']}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run deterministic offline M3D-24 multisite01 analysis.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    run_analysis(out_dir=args.out_dir, verify_only=args.verify)


if __name__ == "__main__":
    main()
