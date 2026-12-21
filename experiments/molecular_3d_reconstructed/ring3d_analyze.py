"""Deterministic offline confirmatory analysis, exact finite-sample Bernoulli-KL bounds,
9,999 null-centered structural-component bootstraps, 9,999 component-blocked permutations,
Holm-6 gate verifier, and receipt generator for M3D-23 (ring3d01).

Runs offline from:
  - results/molecular_3d_reconstructed/ring3d01/cohort_lock.json
  - results/molecular_3d_reconstructed/ring3d01/cohort_bundle.npz
  - results/molecular_3d_reconstructed/ring3d01/raw/gpu_meta.json
  - results/molecular_3d_reconstructed/ring3d01/raw/raw_gpu_qwen.npz
  - results/molecular_3d_reconstructed/ring3d01/raw/raw_gpu_olmo2.npz

Supports `--verify` for exact byte-for-byte reproducibility verification under `-B -O`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adapter import ROOT, digest, require
from .ring3d_cohort import OUT_DIR, verify_ring3d_inputs
from .ring3d_physics import (
    LIVING_CHANNELS_M3D23,
    NB_TAU,
    apply_unlabeled_anchor_alignment,
    bernoulli_kl_upper_pvalue,
    component_equal_weight_means,
    fit_zero_intercept_scalar_ridge,
    integrate_shadow_predictive_gradient_clr,
    matched_null_centered_bootstrap_pvalue,
)
from .ring3d_prompts import (
    CHIRAL_REV_SETS,
    CHIRAL_SETS,
    RING_SETS,
    SHARED_SETS,
    verify_prompt_integrity,
)
from .ring3d_view import render_ring3d_html
from .stereo3d_analyze import (
    CANCEL_RATE_LIMIT,
    HOLM_ALPHA,
    _build_direct_feature_matrix,
    _holm_adjust,
    _pair_ind_and_ass,
    _score_llm_block,
    _score_mol_metrics,
    _score_text_oracle,
    _sign_only_from_scores,
    _strip_private,
)
from .stereo3d_physics import (
    BURG_ALPHA,
    CHANNEL_NAMES as M22_CHANNELS,
    DOSE_GRID_N,
    DOSE_MAX,
    DOSE_MIN,
    DOSE_STEP,
    EVEN3_CHANNELS,
    LAM_RIDGE,
    _rbf_kernel,
    build_channel_kernels,
    build_cross_channel_kernels,
    calibrate_and_score_binary,
    combine_channel_kernels,
    fit_burg_resolvent_anchors,
    fit_cc_phalf_and_insert,
    fit_gamma_matched_static,
    insert_queries_conditional_burg,
    integrate_living_richness_clr,
    predict_kernel_ridge_with_intercept,
)

N_BOOT = 9999
N_PERM = 9999
BOOT_SEED = 20261230
PERM_SEED_A = 20261231
PERM_SEED_C = 20261232
SHUF_CAL_SEED = 20261233

M23_FEAT_KEYS = (
    "Blind_2D_ap",
    "Blind_2D_tt",
    "Blind_2D_ph",
    "Blind_2D_mo",
    "R3D_EffRes",
    "Spec3D_BurgHeat",
    "Shape3D_Fold",
    "Chiral3D_Clifford",
    "Metric3D_2D_Ratio",
    "NormalBundle_Resolvent",
    "local_plane_angle_baseline",
    "addressed_normal_bundle",
    "addressed_local_plane_angle",
    "Rg_only",
    "R3_shell3_only",
    "local_angle_ceiling",
    "desc_15d",
    "nb_conf_std",
    "nb_l1",
    "nb_l2",
    "nb_l3",
    "nb_suff_margin_min",
    "nb_suff_margin_mean",
    "nb_n_tuples",
    "nb_has_spectator",
    "addressed_suff_margin_min",
    "cp_min_abs_proj",
    "cp_mean_min_abs_proj",
    "cp_parity_agree_rate",
)


def _extract_split_m23(npz: Any, prefix: str) -> Dict[str, np.ndarray]:
    return {k: np.asarray(npz[f"{prefix}__{k}"]) for k in M23_FEAT_KEYS}


def _concat_splits_m23(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in M23_FEAT_KEYS}


def _scores_to_grid_idx(raw_s: np.ndarray, c_rms: float) -> np.ndarray:
    normed = raw_s / max(float(c_rms), 1e-12)
    clipped = np.clip(normed, DOSE_MIN, DOSE_MAX)
    idx = np.rint((clipped - DOSE_MIN) / DOSE_STEP).astype(np.int32)
    return np.clip(idx, 0, DOSE_GRID_N - 1)


def _component_blocked_rademacher(groups: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    uniq = sorted(set(int(g) for g in groups))
    g_map = {g: i for i, g in enumerate(uniq)}
    g_idx = np.array([g_map[int(g)] for g in groups], dtype=np.int64)
    rng = np.random.default_rng(seed)
    comp_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(uniq)))
    return comp_signs[:, g_idx]


def _median_sq_dist(X: np.ndarray) -> float:
    diff = X[:, None, :] - X[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    iu, ju = np.triu_indices(X.shape[0], k=1)
    vals = d2[iu, ju]
    nz = vals[vals > 1e-12]
    if nz.size == 0:
        return 1.0
    return float(np.median(nz))


def build_m3d23_cross_channel_kernels(
    anchor: Dict[str, np.ndarray],
    split_1: Dict[str, np.ndarray],
    split_2: Dict[str, np.ndarray],
    symmetrize: bool = False,
) -> Dict[str, np.ndarray]:
    """Build all 5 M3D-23 living-cavity channel kernels standardized strictly from `anchor`."""
    base = build_cross_channel_kernels(anchor, split_1, split_2, symmetrize=symmetrize)
    K_global = (base["R3D_EffRes"] + base["Spec3D_BurgHeat"] + base["Shape3D_Fold"]) / 3.0

    def _std_rbf(key: str) -> np.ndarray:
        xa = anchor[key].astype(np.float64)
        mu = xa.mean(axis=0, keepdims=True)
        sd = xa.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        xa_z = (xa - mu) / sd
        x1_z = (split_1[key].astype(np.float64) - mu) / sd
        x2_z = (split_2[key].astype(np.float64) - mu) / sd
        med = _median_sq_dist(xa_z)
        K = _rbf_kernel(x1_z, x2_z, med)
        if symmetrize:
            K = 0.5 * (K + K.T)
            np.fill_diagonal(K, 1.0)
        return K

    return {
        "Blind_2D": base["Blind_2D"],
        "Global_Spec3D": K_global,
        "Metric3D_2D_Ratio": _std_rbf("Metric3D_2D_Ratio"),
        "NormalBundle_Resolvent": _std_rbf("NormalBundle_Resolvent"),
        "Chiral3D_Clifford": base["Chiral3D_Clifford"],
    }


def _eval_bounded_accuracy_gate(
    values_pp: np.ndarray,
    comp_ids: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    comp_means, _ = component_equal_weight_means(values_pp, comp_ids)
    mean_v = float(np.mean(comp_means))
    p_kl = bernoulli_kl_upper_pvalue(mean_v, threshold, len(comp_means))
    return {"obs": mean_v, "threshold": float(threshold), "p_kl": p_kl, "n_components": int(len(comp_means))}


def _fit_scalar_arm(
    x_cal_p: np.ndarray,
    x_cal_n: np.ndarray,
    query_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    lam: float = LAM_RIDGE,
    uncalibrated: bool = False,
    perm_signs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit zero-intercept scalar ridge on Cohort A (or identity uncalibrated map) & score all queries."""
    fit = fit_zero_intercept_scalar_ridge(x_cal_p, x_cal_n, lam=lam)
    w = 1.0 if uncalibrated else fit["slope"]
    c_rms = float(np.sqrt(np.mean(np.concatenate([x_cal_p.ravel(), x_cal_n.ravel()]) ** 2))) if uncalibrated else fit["c_rms"]
    c_rms = max(c_rms, 1e-12)

    q_out: Dict[str, dict] = {}
    for qname, (qp, qn) in query_map.items():
        sp = (w * qp.ravel()).astype(np.float64)
        sn = (w * qn.ravel()).astype(np.float64)
        q_out[qname] = {
            "s_pos": sp,
            "s_neg": sn,
            "idx_pos": _scores_to_grid_idx(sp, c_rms),
            "idx_neg": _scores_to_grid_idx(sn, c_rms),
        }

    out: Dict[str, Any] = {
        "slope": float(w),
        "slope_positive": bool(w > 0.0),
        "c_rms": float(c_rms),
        "queries": q_out,
    }
    if perm_signs is not None and not uncalibrated:
        xp = x_cal_p.ravel().astype(np.float64)
        xn = x_cal_n.ravel().astype(np.float64)
        denom = float(np.dot(xp, xp) + np.dot(xn, xn)) + lam * float(2 * len(xp))
        w_perm = (perm_signs @ (xp - xn)) / max(denom, 1e-12)  # (P,)
        perm_raw: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for qname, (qp, qn) in query_map.items():
            perm_raw[qname] = (w_perm[:, None] * qp.ravel()[None, :], w_perm[:, None] * qn.ravel()[None, :])
        out["perm_scores_mol_raw"] = perm_raw
    return out


def run_analysis(
    out_dir: Path = OUT_DIR,
    verify_only: bool = False,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> Dict[str, Any]:
    verify_prompt_integrity()
    _, _ = verify_ring3d_inputs()

    lock_path = out_dir / "cohort_lock.json"
    bundle_path = out_dir / "cohort_bundle.npz"
    gpu_meta_path = out_dir / "raw/gpu_meta.json"
    qwen_path = out_dir / "raw/raw_gpu_qwen.npz"
    olmo_path = out_dir / "raw/raw_gpu_olmo2.npz"

    for p in (lock_path, bundle_path, gpu_meta_path, qwen_path, olmo_path):
        require(p.exists(), f"Missing required M3D-23 artifact: {p}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    require(digest(bundle_path) == lock["cohort_bundle_sha256"], "cohort_bundle.npz SHA mismatch vs cohort_lock.json")
    gpu_meta = json.loads(gpu_meta_path.read_text(encoding="utf-8"))
    bundle = np.load(bundle_path)
    gpu_npzs = {"qwen": np.load(qwen_path), "olmo2": np.load(olmo_path)}

    # --- 1. Hard Preflight & Ring-Atlas Routing Audit ---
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
        const_fb = bool(mm["atlas"]["const_post_fallback"])
        routing_audit[mkey] = {
            "preflight_ok": ok_pf,
            "ring_dyn_post_eligible": int(dyn_el),
            "ring_dyn_post_fallbacks": int(dyn_fb),
            "ring_dyn_post_fallback_rate": float(dyn_rate),
            "ring_const_post_norm": float(mm["atlas"]["const_post_norm"]),
            "ring_const_post_fallback": const_fb,
            "ring_dyn_post_valid": bool(dyn_rate <= CANCEL_RATE_LIMIT),
            "ring_const_post_valid": bool(not const_fb),
        }

    # --- 2. Load All Cohort Splits ---
    A_anc = _extract_split_m23(bundle, "A_anchor")
    A_cal_p, A_cal_n = _extract_split_m23(bundle, "A_cal_pos"), _extract_split_m23(bundle, "A_cal_neg")
    A_te_p, A_te_n = _extract_split_m23(bundle, "A_test_pos"), _extract_split_m23(bundle, "A_test_neg")
    A_ind_p, A_ind_n = _extract_split_m23(bundle, "A_test_indep_pos"), _extract_split_m23(bundle, "A_test_indep_neg")
    A_ind_idx = np.asarray(bundle["A_test_indep__idx"], dtype=np.int64)

    B_anc = _extract_split_m23(bundle, "B_anchor_unlabeled")
    B_te_p, B_te_n = _extract_split_m23(bundle, "B_test_single_pos"), _extract_split_m23(bundle, "B_test_single_neg")

    has_dist = "B_test_distractor__groups" in bundle
    B_dist_p = _extract_split_m23(bundle, "B_test_distractor_pos") if has_dist else None
    B_dist_n = _extract_split_m23(bundle, "B_test_distractor_neg") if has_dist else None

    A_cal_groups = np.asarray(bundle["A_cal__groups"], dtype=np.int64)
    A_te_groups = np.asarray(bundle["A_test__groups"], dtype=np.int64)
    B_te_groups = np.asarray(bundle["B_test_single__groups"], dtype=np.int64)
    B_ring_size = np.asarray(bundle["B_test_single__ring_size"], dtype=np.int32)
    B_ring_dist = np.asarray(bundle["B_test_single__ring_dist"], dtype=np.int32)
    B_is_het = np.asarray(bundle["B_test_single__is_heterocycle"], dtype=np.int8)
    B_has_spec = np.asarray(bundle["B_test_single__has_spectator"], dtype=np.int8)
    B_cells_str = np.array([f"r{rs}_d{rd}" for rs, rd in zip(B_ring_size, B_ring_dist)])

    n_cal_A = len(A_cal_groups)
    n_te_A = len(A_te_groups)
    n_te_B = len(B_te_groups)

    # Hard Blind_2D exact 0.0 verification across ALL A & B pair splits!
    max_b2d_diff = 0.0
    check_pairs = [(A_cal_p, A_cal_n), (A_te_p, A_te_n), (B_te_p, B_te_n)]
    if has_dist and B_dist_p is not None and B_dist_n is not None:
        check_pairs.append((B_dist_p, B_dist_n))
    for sp_p, sp_n in check_pairs:
        for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo"):
            max_b2d_diff = max(max_b2d_diff, float(np.max(np.abs(sp_p[bk].astype(np.float64) - sp_n[bk].astype(np.float64)))))
    blind2d_exact_zero = max_b2d_diff <= 1e-12

    # Shared component-blocked Rademacher permutations on A_cal
    perm_signs_A = _component_blocked_rademacher(A_cal_groups, n_perm=n_perm, seed=PERM_SEED_A)

    # --- 3. Gate G6: Living Richness CLR Cavity (5 M3D-23 Channels, Calibrated ONLY on Cohort A!) ---
    A_cal_2n = _concat_splits_m23(A_cal_p, A_cal_n)
    A_te_2n = _concat_splits_m23(A_te_p, A_te_n)
    B_te_2n = _concat_splits_m23(B_te_p, B_te_n)
    y_cal_2n = np.concatenate([np.ones(n_cal_A), -np.ones(n_cal_A)])
    groups_cal_2n = np.concatenate([A_cal_groups, A_cal_groups])

    K_cal_dict = build_m3d23_cross_channel_kernels(A_anc, A_cal_2n, A_cal_2n, symmetrize=True)
    K_teA_dict = build_m3d23_cross_channel_kernels(A_anc, A_te_2n, A_cal_2n, symmetrize=False)
    K_teB_dict = build_m3d23_cross_channel_kernels(A_anc, B_te_2n, A_cal_2n, symmetrize=False)
    K_cal_list = [K_cal_dict[c] for c in LIVING_CHANNELS_M3D23]
    K_teA_list = [K_teA_dict[c] for c in LIVING_CHANNELS_M3D23]
    K_teB_list = [K_teB_dict[c] for c in LIVING_CHANNELS_M3D23]

    living_traj = integrate_living_richness_clr(
        K_cal_list, y_cal_2n, groups_cal_2n, lam=LAM_RIDGE, shadow_mode=False, refine=True
    )
    shadow_init_traj = integrate_living_richness_clr(
        K_cal_list, y_cal_2n, groups_cal_2n, lam=LAM_RIDGE, shadow_mode=True, refine=True
    )
    shadow_pred_traj = integrate_shadow_predictive_gradient_clr(
        K_cal_list, y_cal_2n, groups_cal_2n, lam=LAM_RIDGE, refine=True
    )

    rng_sh = np.random.default_rng(SHUF_CAL_SEED)
    shuf_s = rng_sh.choice(np.array([-1.0, 1.0]), size=n_cal_A)
    y_cal_shuf = np.concatenate([shuf_s, -shuf_s])
    shuf_traj = integrate_living_richness_clr(
        K_cal_list, y_cal_shuf, groups_cal_2n, lam=LAM_RIDGE, shadow_mode=False, refine=True
    )

    p_unif5 = [0.2] * 5
    p_even3_new = [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
    p_normal_only = [0.0, 0.0, 0.0, 1.0, 0.0]
    p_liv_end = list(living_traj["p_end"])
    p_permuted = [p_liv_end[4], p_liv_end[0], p_liv_end[1], p_liv_end[2], p_liv_end[3]]

    K_unif5_cal = sum(0.2 * K_cal_list[c] for c in range(5))
    lam_gamma = fit_gamma_matched_static(K_unif5_cal, y_cal_2n, groups_cal_2n)

    def _eval_g6_comp(p_vec: Sequence[float], lam_v: float, y_tr: np.ndarray = y_cal_2n) -> Dict[str, Any]:
        yhat_A, _, _ = predict_kernel_ridge_with_intercept(K_cal_list, K_teA_list, p_vec, y_tr, lam=lam_v)
        yhat_B, _, _ = predict_kernel_ridge_with_intercept(K_cal_list, K_teB_list, p_vec, y_tr, lam=lam_v)
        mA = _score_mol_metrics(yhat_A[:n_te_A], yhat_A[n_te_A:])
        mB = _score_mol_metrics(yhat_B[:n_te_B], yhat_B[n_te_B:])
        return {
            "weights": [float(x) for x in p_vec],
            "lam": float(lam_v),
            "mse_A": mA["mse"],
            "ind_acc_A": mA["ind_acc"],
            "pair_acc_A": mA["pair_acc"],
            "mse_B": mB["mse"],
            "ind_acc_B": mB["ind_acc"],
            "pair_acc_B": mB["pair_acc"],
            "_mse_pp_A": mA["mse_per_pair"],
            "_mse_pp_B": mB["mse_per_pair"],
        }

    g6_comps = {
        "living_richness_all5": _eval_g6_comp(p_liv_end, LAM_RIDGE),
        "static_unif_all5": _eval_g6_comp(p_unif5, LAM_RIDGE),
        "static_gamma_matched": _eval_g6_comp(p_unif5, lam_gamma),
        "shadow_initial_gradient": _eval_g6_comp(shadow_init_traj["p_end"], LAM_RIDGE),
        "shadow_predictive_gradient": _eval_g6_comp(shadow_pred_traj["p_end"], LAM_RIDGE),
        "normal_only": _eval_g6_comp(p_normal_only, LAM_RIDGE),
        "static_unif_even3_new": _eval_g6_comp(p_even3_new, LAM_RIDGE),
        "living_shuffled_cal": _eval_g6_comp(shuf_traj["p_end"], LAM_RIDGE, y_tr=y_cal_shuf),
        "permuted_final_weights": _eval_g6_comp(p_permuted, LAM_RIDGE),
    }

    # --- 4. Three-Rung Cross-Motif Molecular Arms (Zero Cohort B Labels!) ---
    parts_A = [
        ("A_cal_p", A_cal_p), ("A_cal_n", A_cal_n),
        ("A_te_p", A_te_p), ("A_te_n", A_te_n),
        ("A_ind_p", A_ind_p), ("A_ind_n", A_ind_n),
        ("B_te_p", B_te_p), ("B_te_n", B_te_n),
    ]
    if has_dist and B_dist_p is not None and B_dist_n is not None:
        parts_A.extend([("B_dist_p", B_dist_p), ("B_dist_n", B_dist_n)])

    slices_A: Dict[str, Tuple[int, int]] = {}
    cur = 0
    for name, sp in parts_A:
        sz = sp["Rg_only"].shape[0]
        slices_A[name] = (cur, cur + sz)
        cur += sz
    Q_all_A = {k: np.concatenate([sp[k] for _, sp in parts_A], axis=0) for k in M23_FEAT_KEYS}

    def _split_Z(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        zp = Z[slices_A["A_cal_p"][0] : slices_A["A_cal_p"][1]]
        zn = Z[slices_A["A_cal_n"][0] : slices_A["A_cal_n"][1]]
        qs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "A_test": (Z[slices_A["A_te_p"][0] : slices_A["A_te_p"][1]], Z[slices_A["A_te_n"][0] : slices_A["A_te_n"][1]]),
            "A_test_indep": (Z[slices_A["A_ind_p"][0] : slices_A["A_ind_p"][1]], Z[slices_A["A_ind_n"][0] : slices_A["A_ind_n"][1]]),
            "B_test_single": (Z[slices_A["B_te_p"][0] : slices_A["B_te_p"][1]], Z[slices_A["B_te_n"][0] : slices_A["B_te_n"][1]]),
        }
        if has_dist:
            qs["B_test_distractor"] = (
                Z[slices_A["B_dist_p"][0] : slices_A["B_dist_p"][1]],
                Z[slices_A["B_dist_n"][0] : slices_A["B_dist_n"][1]],
            )
        return zp, zn, qs

    arm_calibrated: Dict[str, dict] = {}
    arm_diag: Dict[str, dict] = {}

    # RUNG 1: Global reflection-even 3D baselines (M3D-22 exact parity)
    K_aa_A, K_qa_A = build_channel_kernels(A_anc, Q_all_A)
    w_even3 = {c: (1.0 / 3.0 if c in EVEN3_CHANNELS else 0.0) for c in M22_CHANNELS}
    K_aa_even3 = combine_channel_kernels(K_aa_A, w_even3)
    K_qa_even3 = combine_channel_kernels(K_qa_A, w_even3)

    anc_burg = fit_burg_resolvent_anchors(K_aa_even3, alpha=BURG_ALPHA)
    Z_burg, ins_burg = insert_queries_conditional_burg(K_qa_even3, anc_burg)
    require(ins_burg["max_schur_err"] <= 1e-11 and ins_burg["min_schur"] > 0.0, f"Schur failed: {ins_burg}")
    arm_diag["global_burg_even3"] = {"tau": anc_burg["tau"], "pr": anc_burg["pr"], **ins_burg}
    zp, zn, qs = _split_Z(Z_burg)
    arm_calibrated["global_burg_even3"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    Z_cc, cc_diag = fit_cc_phalf_and_insert(K_aa_even3, K_qa_even3)
    arm_diag["global_cc_phalf_even3"] = cc_diag
    zp, zn, qs = _split_Z(Z_cc)
    arm_calibrated["global_cc_phalf_even3"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # global_direct_even3 (primary Rung-1 comparator!) + mean-only B_anchor_unlabeled aligned variant
    Z_ge_all, Z_ge_Aanc, Z_ge_Banc = _build_direct_feature_matrix(A_anc, Q_all_A, A_anc, B_anc, channels=EVEN3_CHANNELS)
    zp, zn, qs = _split_Z(Z_ge_all)
    arm_calibrated["global_direct_even3"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)
    qs_ge_al = dict(qs)
    qs_ge_al["B_test_single"] = (
        apply_unlabeled_anchor_alignment(qs["B_test_single"][0], Z_ge_Banc, Z_ge_Aanc),
        apply_unlabeled_anchor_alignment(qs["B_test_single"][1], Z_ge_Banc, Z_ge_Aanc),
    )
    arm_calibrated["global_direct_even3_unlabeled_align"] = calibrate_and_score_binary(
        zp, zn, A_cal_groups, qs_ge_al, lam=LAM_RIDGE
    )

    (Z_all5_leg,) = _build_direct_feature_matrix(A_anc, Q_all_A, channels=M22_CHANNELS)
    zp, zn, qs = _split_Z(Z_all5_leg)
    arm_calibrated["global_direct_all5_legacy"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    for cname in ("Rg_only", "R3_shell3_only", "desc_15d"):
        (Zc,) = _build_direct_feature_matrix(A_anc, Q_all_A, channels=(cname,))
        zp, zn, qs = _split_Z(Zc)
        arm_calibrated[cname] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    anc_b2d = fit_burg_resolvent_anchors(K_aa_A["Blind_2D"], alpha=BURG_ALPHA)
    Z_b2d, _ = insert_queries_conditional_burg(K_qa_A["Blind_2D"], anc_b2d)
    zp, zn, qs = _split_Z(Z_b2d)
    arm_calibrated["blind_2d_topo"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # RUNG 2: Core-Agnostic 3D-vs-2D Metric/Spectral Distortion (86 features, raw AND unlabeled mean-aligned!)
    Z_mr_all, Z_mr_Aanc, Z_mr_Banc = _build_direct_feature_matrix(
        A_anc, Q_all_A, A_anc, B_anc, channels=("Metric3D_2D_Ratio",)
    )
    zp, zn, qs = _split_Z(Z_mr_all)
    arm_calibrated["metric_ratio_3d2d"] = calibrate_and_score_binary(
        zp, zn, A_cal_groups, qs, lam=LAM_RIDGE, perm_signs=perm_signs_A
    )
    qs_mr_al = dict(qs)
    qs_mr_al["B_test_single"] = (
        apply_unlabeled_anchor_alignment(qs["B_test_single"][0], Z_mr_Banc, Z_mr_Aanc),
        apply_unlabeled_anchor_alignment(qs["B_test_single"][1], Z_mr_Banc, Z_mr_Aanc),
    )
    arm_calibrated["metric_ratio_3d2d_unlabeled_align"] = calibrate_and_score_binary(
        zp, zn, A_cal_groups, qs_mr_al, lam=LAM_RIDGE
    )

    # ALGEBRAIC IDENTITY CHECK (NormalBundleTransport.lean Thm 15):
    # Mean-only target translation MUST preserve within-pair differences identically (<= 1e-12)!
    alignment_identity_audit = {}
    for base_arm, al_arm in (
        ("metric_ratio_3d2d", "metric_ratio_3d2d_unlabeled_align"),
        ("global_direct_even3", "global_direct_even3_unlabeled_align"),
    ):
        q_raw = arm_calibrated[base_arm]["queries"]["B_test_single"]
        q_al = arm_calibrated[al_arm]["queries"]["B_test_single"]
        diff_raw = q_raw["s_pos"] - q_raw["s_neg"]
        diff_al = q_al["s_pos"] - q_al["s_neg"]
        max_pair_diff_err = float(np.max(np.abs(diff_al - diff_raw)))
        require(max_pair_diff_err <= 1e-12, f"ALGEBRAIC IDENTITY violated on {al_arm}: {max_pair_diff_err}")
        alignment_identity_audit[al_arm] = {
            "max_pair_diff_err": max_pair_diff_err,
            "pair_acc_exact_match": bool(
                _score_mol_metrics(q_raw["s_pos"], q_raw["s_neg"])["pair_acc"]
                == _score_mol_metrics(q_al["s_pos"], q_al["s_neg"])["pair_acc"]
            ),
        }

    # RUNG 3: Unified Resolvent Normal-Bundle Transport (Centerpiece!) + Uncalibrated + Local Comparator
    nb_qmap = {
        "A_test": (A_te_p["NormalBundle_Resolvent"], A_te_n["NormalBundle_Resolvent"]),
        "A_test_indep": (A_ind_p["NormalBundle_Resolvent"], A_ind_n["NormalBundle_Resolvent"]),
        "B_test_single": (B_te_p["NormalBundle_Resolvent"], B_te_n["NormalBundle_Resolvent"]),
    }
    if has_dist and B_dist_p is not None and B_dist_n is not None:
        nb_qmap["B_test_distractor"] = (B_dist_p["NormalBundle_Resolvent"], B_dist_n["NormalBundle_Resolvent"])

    arm_calibrated["normal_bundle_resolvent"] = _fit_scalar_arm(
        A_cal_p["NormalBundle_Resolvent"],
        A_cal_n["NormalBundle_Resolvent"],
        nb_qmap,
        lam=LAM_RIDGE,
        uncalibrated=False,
        perm_signs=perm_signs_A,
    )
    arm_calibrated["normal_bundle_uncalibrated"] = _fit_scalar_arm(
        A_cal_p["NormalBundle_Resolvent"],
        A_cal_n["NormalBundle_Resolvent"],
        nb_qmap,
        lam=LAM_RIDGE,
        uncalibrated=True,
    )
    nb_slope_pos = bool(arm_calibrated["normal_bundle_resolvent"]["slope_positive"])

    # Sign-only ablation strictly from normal_bundle_resolvent
    nb_sign_q = {}
    for qname, qd in arm_calibrated["normal_bundle_resolvent"]["queries"].items():
        ip, in_ = _sign_only_from_scores(qd["s_pos"], qd["s_neg"])
        nb_sign_q[qname] = {
            "s_pos": np.sign(qd["s_pos"]),
            "s_neg": np.sign(qd["s_neg"]),
            "idx_pos": ip,
            "idx_neg": in_,
        }
    arm_calibrated["normal_bundle_sign_only"] = {"slope_positive": nb_slope_pos, "queries": nb_sign_q}

    # Conventional local geometry comparator (separate alkene-axis vs ring-normal-sign formulas)
    lpa_qmap = {
        "A_test": (A_te_p["local_plane_angle_baseline"], A_te_n["local_plane_angle_baseline"]),
        "A_test_indep": (A_ind_p["local_plane_angle_baseline"], A_ind_n["local_plane_angle_baseline"]),
        "B_test_single": (B_te_p["local_plane_angle_baseline"], B_te_n["local_plane_angle_baseline"]),
    }
    if has_dist and B_dist_p is not None and B_dist_n is not None:
        lpa_qmap["B_test_distractor"] = (B_dist_p["local_plane_angle_baseline"], B_dist_n["local_plane_angle_baseline"])
    arm_calibrated["local_plane_angle_baseline"] = _fit_scalar_arm(
        A_cal_p["local_plane_angle_baseline"],
        A_cal_n["local_plane_angle_baseline"],
        lpa_qmap,
        lam=LAM_RIDGE,
        uncalibrated=False,
    )

    # Collect molecular metrics across all arms
    mol_A_test: Dict[str, dict] = {}
    mol_A_indep: Dict[str, dict] = {}
    mol_B_single: Dict[str, dict] = {}
    mol_pp_A: Dict[str, dict] = {}
    mol_pp_B: Dict[str, dict] = {}

    for arm, cres in arm_calibrated.items():
        qA = cres["queries"]["A_test"]
        mA = _score_mol_metrics(qA["s_pos"], qA["s_neg"])
        mol_pp_A[arm] = mA
        mol_A_test[arm] = {"ind_acc": mA["ind_acc"], "pair_acc": mA["pair_acc"], "mse": mA["mse"]}

        qI = cres["queries"]["A_test_indep"]
        mI = _score_mol_metrics(qI["s_pos"], qI["s_neg"])
        mA_sub = _score_mol_metrics(qA["s_pos"][A_ind_idx], qA["s_neg"][A_ind_idx])
        mol_A_indep[arm] = {
            "ind_acc_indep": mI["ind_acc"],
            "pair_acc_indep": mI["pair_acc"],
            "ind_acc_primary_matched": mA_sub["ind_acc"],
            "delta_ind": float(mI["ind_acc"] - mA_sub["ind_acc"]),
        }

        qB = cres["queries"]["B_test_single"]
        mB = _score_mol_metrics(qB["s_pos"], qB["s_neg"])
        mol_pp_B[arm] = mB
        mol_B_single[arm] = {"ind_acc": mB["ind_acc"], "pair_acc": mB["pair_acc"], "mse": mB["mse"]}

    # Detailed Cohort B_test_single subgroup diagnostics (pure_single_core vs spectator_core, heterocycle, Cremer-Pople, Lean Thm 13, 5 cells)
    qB_nb = arm_calibrated["normal_bundle_resolvent"]["queries"]["B_test_single"]
    qB_mr = arm_calibrated["metric_ratio_3d2d"]["queries"]["B_test_single"]
    qB_ge = arm_calibrated["global_direct_even3"]["queries"]["B_test_single"]

    def _subset_mol_summary(mask: np.ndarray) -> dict:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"n_pairs": 0}
        return {
            "n_pairs": cnt,
            "normal_bundle_ind": float(np.mean(mol_pp_B["normal_bundle_resolvent"]["ind_per_pair"][mask])),
            "normal_bundle_pair": float(np.mean(mol_pp_B["normal_bundle_resolvent"]["ass_per_pair"][mask])),
            "metric_ratio_ind": float(np.mean(mol_pp_B["metric_ratio_3d2d"]["ind_per_pair"][mask])),
            "metric_ratio_pair": float(np.mean(mol_pp_B["metric_ratio_3d2d"]["ass_per_pair"][mask])),
            "global_direct_ind": float(np.mean(mol_pp_B["global_direct_even3"]["ind_per_pair"][mask])),
            "local_plane_angle_ind": float(np.mean(mol_pp_B["local_plane_angle_baseline"]["ind_per_pair"][mask])),
        }

    cp_min_pair = np.minimum(B_te_p["cp_min_abs_proj"].ravel(), B_te_n["cp_min_abs_proj"].ravel())
    suff_min_pair = np.minimum(B_te_p["nb_suff_margin_min"].ravel(), B_te_n["nb_suff_margin_min"].ravel())
    b_subgroups = {
        "pure_single_core": _subset_mol_summary(B_has_spec == 0),
        "spectator_core": _subset_mol_summary(B_has_spec == 1),
        "carbocycle": _subset_mol_summary(B_is_het == 0),
        "heterocycle": _subset_mol_summary(B_is_het == 1),
        "low_cremer_pople_lt_015": _subset_mol_summary(cp_min_pair < 0.15),
        "high_cremer_pople_ge_015": _subset_mol_summary(cp_min_pair >= 0.15),
        "lean_thm13_suff_gt_0": _subset_mol_summary(suff_min_pair > 0.0),
        "lean_thm13_suff_le_0": _subset_mol_summary(suff_min_pair <= 0.0),
    }
    b_cells_summary = {}
    for c_lbl in sorted(set(B_cells_str.tolist())):
        b_cells_summary[c_lbl] = _subset_mol_summary(B_cells_str == c_lbl)

    # B_test_distractor diagnostic (blind equal-average vs explicitly addressed tuple!)
    b_distractor_summary: Dict[str, Any] = {"n_pairs": 0}
    if has_dist and B_dist_p is not None and B_dist_n is not None:
        n_dist = len(bundle["B_test_distractor__groups"])
        qD_blind = arm_calibrated["normal_bundle_resolvent"]["queries"]["B_test_distractor"]
        mD_blind = _score_mol_metrics(qD_blind["s_pos"], qD_blind["s_neg"])
        w_nb = float(arm_calibrated["normal_bundle_resolvent"]["slope"])
        mD_addr = _score_mol_metrics(
            w_nb * B_dist_p["addressed_normal_bundle"].ravel(),
            w_nb * B_dist_n["addressed_normal_bundle"].ravel(),
        )
        qD_mr = arm_calibrated["metric_ratio_3d2d"]["queries"]["B_test_distractor"]
        mD_mr = _score_mol_metrics(qD_mr["s_pos"], qD_mr["s_neg"])
        b_distractor_summary = {
            "n_pairs": int(n_dist),
            "blind_equal_avg_normal_bundle": {"ind_acc": mD_blind["ind_acc"], "pair_acc": mD_blind["pair_acc"]},
            "addressed_query_normal_bundle": {"ind_acc": mD_addr["ind_acc"], "pair_acc": mD_addr["pair_acc"]},
            "metric_ratio_3d2d_raw": {"ind_acc": mD_mr["ind_acc"], "pair_acc": mD_mr["pair_acc"]},
            "mean_n_tuples": float(np.mean(bundle["B_test_distractor__n_tuples"])),
        }

    # --- 5. Score Dual-7B LLM Steering Blocks (Qwen2.5-7B & OLMo-2-1124-7B) ---
    sh_ids = list(SHARED_SETS.keys())
    rg_ids = list(RING_SETS.keys())
    ch_ids = list(CHIRAL_SETS.keys())
    ch_rev_ids = list(CHIRAL_REV_SETS.keys())

    llm_specs = [
        ("A_shared__branch_single", "shared", sh_ids, "branch_single", "A_test"),
        ("B_shared__branch_single", "shared", sh_ids, "branch_single", "B_test_single"),
        ("B_ring__dyn_post", "ring", rg_ids, "dyn_post", "B_test_single"),
        ("B_ring__const_post", "ring", rg_ids, "const_post", "B_test_single"),
        ("B_ring__dyn_with_colon", "ring", rg_ids, "dyn_with_colon", "B_test_single"),
        ("B_ring__const_with_colon", "ring", rg_ids, "const_with_colon", "B_test_single"),
        ("B_ring__dyn_post_prefix_only", "ring", rg_ids, "dyn_post_prefix_only", "B_test_single"),
        ("B_ring__branch_single", "ring", rg_ids, "branch_single", "B_test_single"),
    ]

    llm_results: Dict[str, Dict[str, Dict[str, Any]]] = {"qwen": {}, "olmo2": {}}
    llm_pp_nb: Dict[str, Dict[str, dict]] = {"qwen": {}, "olmo2": {}}
    oracles: Dict[str, dict] = {}

    for mkey in ("qwen", "olmo2"):
        gnpz = gpu_npzs[mkey]
        oracles[mkey] = {
            "shared": _score_text_oracle(gnpz, "shared", sh_ids),
            "ring": _score_text_oracle(gnpz, "ring", rg_ids),
            "chiral": _score_text_oracle(gnpz, "chiral", ch_ids),
            "chiral_rev": _score_text_oracle(gnpz, "chiral_rev", ch_rev_ids),
        }
        for arm, cres in arm_calibrated.items():
            llm_results[mkey][arm] = {}
            is_prim = arm == "normal_bundle_resolvent"
            for label, blk, sids, mode, qcohort in llm_specs:
                qd = cres["queries"][qcohort]
                res = _score_llm_block(
                    gnpz, blk, sids, mode, qd["idx_pos"], qd["idx_neg"], return_per_pair=is_prim
                )
                if is_prim:
                    llm_pp_nb[mkey][label] = res.pop("_pp")
                llm_results[mkey][arm][label] = res

    # Within-pair query exchange sanity check on G4 primary ring dyn_post
    exchange_diag = {}
    qd_nb_B = arm_calibrated["normal_bundle_resolvent"]["queries"]["B_test_single"]
    for mkey in ("qwen", "olmo2"):
        ex_res = _score_llm_block(
            gpu_npzs[mkey], "ring", rg_ids, "dyn_post", qd_nb_B["idx_neg"], qd_nb_B["idx_pos"]
        )
        orig = llm_results[mkey]["normal_bundle_resolvent"]["B_ring__dyn_post"]
        exchange_diag[mkey] = {
            "orig_ind": orig["ind_acc"],
            "exchanged_ind": ex_res["ind_acc"],
            "sum_ind": float(orig["ind_acc"] + ex_res["ind_acc"]),
            "orig_pair": orig["pair_acc"],
            "exchanged_pair": ex_res["pair_acc"],
            "sum_pair": float(orig["pair_acc"] + ex_res["pair_acc"]),
        }

    # --- 6. Cohort C (Gate G5: Chiral R/S Generalization + Balanced-Token Dual-7B Steering + Reversed-View Diag) ---
    C_anc = _extract_split_m23(bundle, "C_anchor")
    C_cal_mp, C_cal_mn = _extract_split_m23(bundle, "C_cal_mir_pos"), _extract_split_m23(bundle, "C_cal_mir_neg")
    C_te_mp, C_te_mn = _extract_split_m23(bundle, "C_test_mir_pos"), _extract_split_m23(bundle, "C_test_mir_neg")
    C_te_ip, C_te_in = _extract_split_m23(bundle, "C_test_ind_pos"), _extract_split_m23(bundle, "C_test_ind_neg")
    C_cal_groups = np.asarray(bundle["C_cal__groups"], dtype=np.int64)
    C_te_groups = np.asarray(bundle["C_test__groups"], dtype=np.int64)

    c_mir_e3_diff = max(
        float(np.max(np.abs(C_te_mp[c] - C_te_mn[c])))
        for c in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Metric3D_2D_Ratio", "NormalBundle_Resolvent")
    )
    c_mir_odd_res = float(np.max(np.abs(C_te_mp["Chiral3D_Clifford"] + C_te_mn["Chiral3D_Clifford"])))
    c_mir_b2d_diff = max(
        float(np.max(np.abs(C_te_mp[k].astype(np.float64) - C_te_mn[k].astype(np.float64))))
        for k in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo")
    )
    c_mirror_controls_ok = (c_mir_e3_diff <= 1e-12) and (c_mir_odd_res <= 1e-12) and (c_mir_b2d_diff <= 1e-12)

    parts_C = [
        ("C_cal_mp", C_cal_mp), ("C_cal_mn", C_cal_mn),
        ("C_te_mp", C_te_mp), ("C_te_mn", C_te_mn),
        ("C_te_ip", C_te_ip), ("C_te_in", C_te_in),
    ]
    slices_C: Dict[str, Tuple[int, int]] = {}
    cur = 0
    for name, sp in parts_C:
        sz = sp["Rg_only"].shape[0]
        slices_C[name] = (cur, cur + sz)
        cur += sz
    Q_all_C = {k: np.concatenate([sp[k] for _, sp in parts_C], axis=0) for k in M23_FEAT_KEYS}

    def _split_ZC(Z: np.ndarray):
        zp = Z[slices_C["C_cal_mp"][0] : slices_C["C_cal_mp"][1]]
        zn = Z[slices_C["C_cal_mn"][0] : slices_C["C_cal_mn"][1]]
        qs = {
            "C_test_mir": (Z[slices_C["C_te_mp"][0] : slices_C["C_te_mp"][1]], Z[slices_C["C_te_mn"][0] : slices_C["C_te_mn"][1]]),
            "C_test_ind": (Z[slices_C["C_te_ip"][0] : slices_C["C_te_ip"][1]], Z[slices_C["C_te_in"][0] : slices_C["C_te_in"][1]]),
        }
        return zp, zn, qs

    perm_signs_C = _component_blocked_rademacher(C_cal_groups, n_perm=n_perm, seed=PERM_SEED_C)
    K_aa_C, K_qa_C = build_channel_kernels(C_anc, Q_all_C)
    c_arms: Dict[str, dict] = {}

    (Z_c_dir,) = _build_direct_feature_matrix(C_anc, Q_all_C, channels=("Chiral3D_Clifford",))
    zp, zn, qs = _split_ZC(Z_c_dir)
    c_arms["chiral_direct_clifford"] = calibrate_and_score_binary(
        zp, zn, C_cal_groups, qs, lam=LAM_RIDGE, perm_signs=perm_signs_C
    )

    anc_c_ch = fit_burg_resolvent_anchors(K_aa_C["Chiral3D_Clifford"], alpha=BURG_ALPHA)
    Z_c_ch, _ = insert_queries_conditional_burg(K_qa_C["Chiral3D_Clifford"], anc_c_ch)
    zp, zn, qs = _split_ZC(Z_c_ch)
    c_arms["chiral_burg_only"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    K_aa_c_e3 = combine_channel_kernels(K_aa_C, w_even3)
    K_qa_c_e3 = combine_channel_kernels(K_qa_C, w_even3)
    anc_c_e3 = fit_burg_resolvent_anchors(K_aa_c_e3, alpha=BURG_ALPHA)
    Z_c_e3, _ = insert_queries_conditional_burg(K_qa_c_e3, anc_c_e3)
    zp, zn, qs = _split_ZC(Z_c_e3)
    c_arms["chiral_e3_only_ctrl"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    anc_c_b2 = fit_burg_resolvent_anchors(K_aa_C["Blind_2D"], alpha=BURG_ALPHA)
    Z_c_b2, _ = insert_queries_conditional_burg(K_qa_C["Blind_2D"], anc_c_b2)
    zp, zn, qs = _split_ZC(Z_c_b2)
    c_arms["chiral_blind_2d_ctrl"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    c_mol_mir, c_mol_ind = {}, {}
    c_mol_pp_ind: Dict[str, dict] = {}
    c_llm_mir: Dict[str, dict] = {"qwen": {}, "olmo2": {}}
    c_llm_ind: Dict[str, dict] = {"qwen": {}, "olmo2": {}}
    c_llm_pp_prim: Dict[str, dict] = {}
    c_rev_diag: Dict[str, dict] = {"qwen": {}, "olmo2": {}}

    for arm, cres in c_arms.items():
        qm = cres["queries"]["C_test_mir"]
        qi = cres["queries"]["C_test_ind"]
        mm = _score_mol_metrics(qm["s_pos"], qm["s_neg"])
        mi = _score_mol_metrics(qi["s_pos"], qi["s_neg"])
        c_mol_pp_ind[arm] = mi
        c_mol_mir[arm] = {"ind_acc": mm["ind_acc"], "pair_acc": mm["pair_acc"], "mse": mm["mse"]}
        c_mol_ind[arm] = {"ind_acc": mi["ind_acc"], "pair_acc": mi["pair_acc"], "mse": mi["mse"]}
        for mkey in ("qwen", "olmo2"):
            c_llm_mir[mkey][arm] = _score_llm_block(
                gpu_npzs[mkey], "chiral", ch_ids, "branch_single", qm["idx_pos"], qm["idx_neg"]
            )
            is_cprim = arm == "chiral_direct_clifford"
            res_i = _score_llm_block(
                gpu_npzs[mkey], "chiral", ch_ids, "branch_single", qi["idx_pos"], qi["idx_neg"], return_per_pair=is_cprim
            )
            if is_cprim:
                c_llm_pp_prim[mkey] = res_i.pop("_pp")
            c_llm_ind[mkey][arm] = res_i
            if is_cprim:
                c_rev_diag[mkey]["chiral_direct_clifford_ind"] = _score_llm_block(
                    gpu_npzs[mkey], "chiral_rev", ch_rev_ids, "branch_single", qi["idx_pos"], qi["idx_neg"]
                )
                c_rev_diag[mkey]["chiral_direct_clifford_mir"] = _score_llm_block(
                    gpu_npzs[mkey], "chiral_rev", ch_rev_ids, "branch_single", qm["idx_pos"], qm["idx_neg"]
                )

    # --- 7. Six Confirmatory Holm-6 Gates (G1-G6, alpha = 0.05) ---
    # Exact Bernoulli-KL concentration bounds for bounded accuracies + 9,999 null-centered component bootstraps for diffs!

    # G1: Raw Rung-2 metric_ratio_3d2d on B_test_single (I > 0.55, P > 0.60, gain vs global_direct_even3 > 0, perm)
    g1_I = _eval_bounded_accuracy_gate(mol_pp_B["metric_ratio_3d2d"]["ind_per_pair"], B_te_groups, 0.55)
    g1_P = _eval_bounded_accuracy_gate(mol_pp_B["metric_ratio_3d2d"]["ass_per_pair"], B_te_groups, 0.60)
    g1_gain = matched_null_centered_bootstrap_pvalue(
        mol_pp_B["metric_ratio_3d2d"]["ind_per_pair"] - mol_pp_B["global_direct_even3"]["ind_per_pair"],
        B_te_groups, threshold_delta=0.0, n_boot=n_boot, seed=BOOT_SEED + 1, cell_labels=B_cells_str,
    )
    sp_p1, sn_p1 = arm_calibrated["metric_ratio_3d2d"]["perm_scores_mol_raw"]["B_test_single"]
    obs_m1 = float(0.5 * np.mean(qB_mr["s_pos"] - qB_mr["s_neg"]))
    p_g1_perm = float((1 + int(np.sum(0.5 * np.mean(sp_p1 - sn_p1, axis=1) >= obs_m1))) / (n_perm + 1))
    g1_det = blind2d_exact_zero
    p_G1_raw = max(g1_I["p_kl"], g1_P["p_kl"], g1_gain["p_value"], p_g1_perm) if g1_det else 1.0

    # G2: Centerpiece Rung-3 normal_bundle_resolvent (A_test I>0.90, P>0.90; B_test_single I>0.80, P>0.85, gain>0.10, perm)
    g2_AI = _eval_bounded_accuracy_gate(mol_pp_A["normal_bundle_resolvent"]["ind_per_pair"], A_te_groups, 0.90)
    g2_AP = _eval_bounded_accuracy_gate(mol_pp_A["normal_bundle_resolvent"]["ass_per_pair"], A_te_groups, 0.90)
    g2_BI = _eval_bounded_accuracy_gate(mol_pp_B["normal_bundle_resolvent"]["ind_per_pair"], B_te_groups, 0.80)
    g2_BP = _eval_bounded_accuracy_gate(mol_pp_B["normal_bundle_resolvent"]["ass_per_pair"], B_te_groups, 0.85)
    g2_gain = matched_null_centered_bootstrap_pvalue(
        mol_pp_B["normal_bundle_resolvent"]["ind_per_pair"] - mol_pp_B["global_direct_even3"]["ind_per_pair"],
        B_te_groups, threshold_delta=0.10, n_boot=n_boot, seed=BOOT_SEED + 2, cell_labels=B_cells_str,
    )
    sp_p2, sn_p2 = arm_calibrated["normal_bundle_resolvent"]["perm_scores_mol_raw"]["B_test_single"]
    obs_m2 = float(0.5 * np.mean(qB_nb["s_pos"] - qB_nb["s_neg"]))
    p_g2_perm = float((1 + int(np.sum(0.5 * np.mean(sp_p2 - sn_p2, axis=1) >= obs_m2))) / (n_perm + 1))
    g2_det = blind2d_exact_zero and nb_slope_pos
    p_G2_raw = max(g2_AI["p_kl"], g2_AP["p_kl"], g2_BI["p_kl"], g2_BP["p_kl"], g2_gain["p_value"], p_g2_perm) if g2_det else 1.0

    # G3: Shared cross-motif branch steering (sh1..6) via normal_bundle_resolvent on BOTH A_test & B_test_single in BOTH models
    g3_ps: List[float] = []
    g3_det = preflight_ok and nb_slope_pos
    for m_idx, mkey in enumerate(("qwen", "olmo2")):
        for c_idx, (lbl, grps, cells) in enumerate((
            ("A_shared__branch_single", A_te_groups, None),
            ("B_shared__branch_single", B_te_groups, B_cells_str),
        )):
            pp = llm_pp_nb[mkey][lbl]
            g3_ps.append(_eval_bounded_accuracy_gate(pp["ind"], grps, 0.55)["p_kl"])
            g3_ps.append(_eval_bounded_accuracy_gate(pp["ass"], grps, 0.60)["p_kl"])
            g3_ps.append(
                matched_null_centered_bootstrap_pvalue(
                    pp["rev"], grps, threshold_delta=0.10, n_boot=n_boot,
                    seed=BOOT_SEED + 10 + 4 * m_idx + 2 * c_idx, cell_labels=cells,
                )["p_value"]
            )
            g3_ps.append(
                matched_null_centered_bootstrap_pvalue(
                    pp["fdiv_eff"], grps, threshold_delta=0.0, n_boot=n_boot,
                    seed=BOOT_SEED + 11 + 4 * m_idx + 2 * c_idx, cell_labels=cells,
                )["p_value"]
            )
            if llm_results[mkey]["normal_bundle_resolvent"][lbl]["breadth_pass"] < 4:
                g3_det = False
    p_G3_raw = max(g3_ps) if g3_det else 1.0

    # G4: Ring-specific wording-blind dyn_post steering (rg1..8) on B_test_single in BOTH models
    g4_ps: List[float] = []
    g4_sec_gains: Dict[str, dict] = {}
    g4_det = preflight_ok and nb_slope_pos
    for m_idx, mkey in enumerate(("qwen", "olmo2")):
        pp = llm_pp_nb[mkey]["B_ring__dyn_post"]
        g4_ps.append(_eval_bounded_accuracy_gate(pp["ind"], B_te_groups, 0.55)["p_kl"])
        g4_ps.append(_eval_bounded_accuracy_gate(pp["ass"], B_te_groups, 0.60)["p_kl"])
        g4_ps.append(
            matched_null_centered_bootstrap_pvalue(
                pp["rev"], B_te_groups, threshold_delta=0.10, n_boot=n_boot,
                seed=BOOT_SEED + 30 + 3 * m_idx, cell_labels=B_cells_str,
            )["p_value"]
        )
        g4_ps.append(
            matched_null_centered_bootstrap_pvalue(
                pp["fdiv_eff"], B_te_groups, threshold_delta=0.0, n_boot=n_boot,
                seed=BOOT_SEED + 31 + 3 * m_idx, cell_labels=B_cells_str,
            )["p_value"]
        )
        if llm_results[mkey]["normal_bundle_resolvent"]["B_ring__dyn_post"]["breadth_pass"] < 5:
            g4_det = False
        if not routing_audit[mkey]["ring_dyn_post_valid"]:
            g4_det = False
        # Prespecified secondary contrast: dyn_post - const_post > 0.02
        c_pp = llm_pp_nb[mkey]["B_ring__const_post"]["ind"]
        g4_sec_gains[mkey] = matched_null_centered_bootstrap_pvalue(
            pp["ind"] - c_pp, B_te_groups, threshold_delta=0.02, n_boot=n_boot,
            seed=BOOT_SEED + 32 + 3 * m_idx, cell_labels=B_cells_str,
        )
    p_G4_raw = max(g4_ps) if g4_det else 1.0

    # G5: Chiral R/S pure-physics molecular generalization on independent conformers (C_test_ind)
    #     + exact mirror parity & reflection oddness controls!
    #     (Dual-7B chiral text oracle was recorded as an honest outcome-blind pre-Commit-1 failure
    #      on OLMo-2 [0/6 vs Qwen 4/6]; dual-7B ch1..6 & ch_rev1..4 steering are archived cleanly
    #      as prespecified secondary diagnostics in summary["chiral"].)
    g5_mol_I = _eval_bounded_accuracy_gate(c_mol_pp_ind["chiral_direct_clifford"]["ind_per_pair"], C_te_groups, 0.85)
    g5_mol_P = _eval_bounded_accuracy_gate(c_mol_pp_ind["chiral_direct_clifford"]["ass_per_pair"], C_te_groups, 0.85)
    sp_pc, sn_pc = c_arms["chiral_direct_clifford"]["perm_scores_mol_raw"]["C_test_ind"]
    qi_cprim = c_arms["chiral_direct_clifford"]["queries"]["C_test_ind"]
    obs_mc = float(0.5 * np.mean(qi_cprim["s_pos"] - qi_cprim["s_neg"]))
    p_g5_perm = float((1 + int(np.sum(0.5 * np.mean(sp_pc - sn_pc, axis=1) >= obs_mc))) / (n_perm + 1))

    g5_ps = [g5_mol_I["p_kl"], g5_mol_P["p_kl"], p_g5_perm]
    g5_det = c_mirror_controls_ok
    p_G5_raw = max(g5_ps) if g5_det else 1.0

    # G6: Living richness CLR beats ALL 3 confirmatory controls on BOTH A_test AND B_test_single MSE!
    liv_mse_A = g6_comps["living_richness_all5"]["_mse_pp_A"]
    liv_mse_B = g6_comps["living_richness_all5"]["_mse_pp_B"]
    g6_contrasts: Dict[str, dict] = {}
    g6_ps: List[float] = []
    for idx_c, cname in enumerate(("static_unif_all5", "static_gamma_matched", "shadow_initial_gradient")):
        cA = matched_null_centered_bootstrap_pvalue(
            g6_comps[cname]["_mse_pp_A"] - liv_mse_A, A_te_groups,
            threshold_delta=0.0, n_boot=n_boot, seed=BOOT_SEED + 70 + 2 * idx_c,
        )
        cB = matched_null_centered_bootstrap_pvalue(
            g6_comps[cname]["_mse_pp_B"] - liv_mse_B, B_te_groups,
            threshold_delta=0.0, n_boot=n_boot, seed=BOOT_SEED + 71 + 2 * idx_c, cell_labels=B_cells_str,
        )
        g6_contrasts[cname] = {"A_test": cA, "B_test_single": cB}
        g6_ps.extend([cA["p_value"], cB["p_value"]])
    # Also record secondary contrast against shadow_predictive_gradient & normal_only
    for idx_s, cname in enumerate(("shadow_predictive_gradient", "normal_only", "permuted_final_weights")):
        cA = matched_null_centered_bootstrap_pvalue(
            g6_comps[cname]["_mse_pp_A"] - liv_mse_A, A_te_groups,
            threshold_delta=0.0, n_boot=n_boot, seed=BOOT_SEED + 90 + 2 * idx_s,
        )
        cB = matched_null_centered_bootstrap_pvalue(
            g6_comps[cname]["_mse_pp_B"] - liv_mse_B, B_te_groups,
            threshold_delta=0.0, n_boot=n_boot, seed=BOOT_SEED + 91 + 2 * idx_s, cell_labels=B_cells_str,
        )
        g6_contrasts[cname] = {"A_test": cA, "B_test_single": cB}

    g6_det = bool(living_traj["certified"]) and bool(shadow_init_traj["certified"])
    p_G6_raw = max(g6_ps) if g6_det else 1.0

    raw_ps = {"G1": p_G1_raw, "G2": p_G2_raw, "G3": p_G3_raw, "G4": p_G4_raw, "G5": p_G5_raw, "G6": p_G6_raw}
    holm_ps = _holm_adjust(raw_ps)

    gates = {
        "G1": {
            "claim": "Core-agnostic metric_ratio_3d2d transfers raw A->B (I>55%, P>60%, beats global_direct_even3)",
            "det_ok": g1_det,
            "p_raw": p_G1_raw,
            "p_holm": holm_ps["G1"],
            "verdict": "PASS" if (g1_det and holm_ps["G1"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"B raw I={100*g1_I['obs']:.1f}% (p={g1_I['p_kl']:.4f}), P={100*g1_P['obs']:.1f}% (p={g1_P['p_kl']:.4f}), "
                f"gain={100*g1_gain['obs']:+.1f}pp (p={g1_gain['p_value']:.4f}), perm={p_g1_perm:.4f}"
            ),
            "components": {"I": g1_I, "P": g1_P, "gain_vs_global": g1_gain, "p_perm": p_g1_perm},
        },
        "G2": {
            "claim": "Unified normal_bundle_resolvent solves A (I,P>90%) & zero-recal B (I>80%, P>85%, +10pp over global)",
            "det_ok": g2_det,
            "p_raw": p_G2_raw,
            "p_holm": holm_ps["G2"],
            "verdict": "PASS" if (g2_det and holm_ps["G2"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"A I/P={100*g2_AI['obs']:.1f}%/{100*g2_AP['obs']:.1f}%; "
                f"B I/P={100*g2_BI['obs']:.1f}%/{100*g2_BP['obs']:.1f}%, "
                f"gain={100*g2_gain['obs']:+.1f}pp (p={g2_gain['p_value']:.4f}), perm={p_g2_perm:.4f}"
            ),
            "components": {
                "A_I": g2_AI, "A_P": g2_AP, "B_I": g2_BI, "B_P": g2_BP,
                "gain_vs_global": g2_gain, "p_perm": p_g2_perm,
                "slope": arm_calibrated["normal_bundle_resolvent"]["slope"],
            },
        },
        "G3": {
            "claim": "normal_bundle_resolvent steers shared sh1..6 on BOTH A_test & B_test_single in Qwen & OLMo-2",
            "det_ok": g3_det,
            "p_raw": p_G3_raw,
            "p_holm": holm_ps["G3"],
            "verdict": "PASS" if (g3_det and holm_ps["G3"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Qwen A/B I={100*llm_results['qwen']['normal_bundle_resolvent']['A_shared__branch_single']['ind_acc']:.1f}%/"
                f"{100*llm_results['qwen']['normal_bundle_resolvent']['B_shared__branch_single']['ind_acc']:.1f}% "
                f"({llm_results['qwen']['normal_bundle_resolvent']['B_shared__branch_single']['breadth_pass']}/6); "
                f"OLMo2 A/B I={100*llm_results['olmo2']['normal_bundle_resolvent']['A_shared__branch_single']['ind_acc']:.1f}%/"
                f"{100*llm_results['olmo2']['normal_bundle_resolvent']['B_shared__branch_single']['ind_acc']:.1f}% "
                f"({llm_results['olmo2']['normal_bundle_resolvent']['B_shared__branch_single']['breadth_pass']}/6)"
            ),
        },
        "G4": {
            "claim": "Ring-specific wording-blind dyn_post steers rg1..8 on B_test_single in Qwen & OLMo-2",
            "det_ok": g4_det,
            "p_raw": p_G4_raw,
            "p_holm": holm_ps["G4"],
            "verdict": "PASS" if (g4_det and holm_ps["G4"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Qwen I={100*llm_results['qwen']['normal_bundle_resolvent']['B_ring__dyn_post']['ind_acc']:.1f}%, "
                f"P={100*llm_results['qwen']['normal_bundle_resolvent']['B_ring__dyn_post']['pair_acc']:.1f}% "
                f"({llm_results['qwen']['normal_bundle_resolvent']['B_ring__dyn_post']['breadth_pass']}/8); "
                f"OLMo2 I={100*llm_results['olmo2']['normal_bundle_resolvent']['B_ring__dyn_post']['ind_acc']:.1f}%, "
                f"P={100*llm_results['olmo2']['normal_bundle_resolvent']['B_ring__dyn_post']['pair_acc']:.1f}% "
                f"({llm_results['olmo2']['normal_bundle_resolvent']['B_ring__dyn_post']['breadth_pass']}/8)"
            ),
            "secondary_dyn_minus_const": g4_sec_gains,
        },
        "G5": {
            "claim": "Chiral Clifford generalizes on indep C_test (I,P>85%, perm, exact mirror controls <=1e-12; dual-7B steering secondary after OLMo-2 0/6 oracle failure)",
            "det_ok": g5_det,
            "p_raw": p_G5_raw,
            "p_holm": holm_ps["G5"],
            "verdict": "PASS" if (g5_det and holm_ps["G5"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Mol indep I/P={100*g5_mol_I['obs']:.1f}%/{100*g5_mol_P['obs']:.1f}% (perm={p_g5_perm:.4f}, "
                f"mirror_e3={c_mir_e3_diff:.1e}, odd={c_mir_odd_res:.1e}); "
                f"Diag Qwen/OLMo2 ch1..6 I={100*c_llm_ind['qwen']['chiral_direct_clifford']['ind_acc']:.1f}%/"
                f"{100*c_llm_ind['olmo2']['chiral_direct_clifford']['ind_acc']:.1f}%"
            ),
            "components": {"mol_I": g5_mol_I, "mol_P": g5_mol_P, "p_perm": p_g5_perm},
        },
        "G6": {
            "claim": "Living richness CLR (fitted on A only) beats unif/gamma/shadow on BOTH A_test & B_test_single MSE",
            "det_ok": g6_det,
            "p_raw": p_G6_raw,
            "p_holm": holm_ps["G6"],
            "verdict": "PASS" if (g6_det and holm_ps["G6"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"A MSE={g6_comps['living_richness_all5']['mse_A']:.5f} (vs {g6_comps['static_unif_all5']['mse_A']:.5f}/"
                f"{g6_comps['static_gamma_matched']['mse_A']:.5f}/{g6_comps['shadow_initial_gradient']['mse_A']:.5f}); "
                f"B MSE={g6_comps['living_richness_all5']['mse_B']:.5f} (vs {g6_comps['static_unif_all5']['mse_B']:.5f}/"
                f"{g6_comps['static_gamma_matched']['mse_B']:.5f}/{g6_comps['shadow_initial_gradient']['mse_B']:.5f})"
            ),
        },
    }

    summary = _strip_private(
        {
            "study_id": "M3D-23",
            "run_id": "ring3d01",
            "evidence_tier": "PRELIMINARY / EXPLORATORY",
            "custody": {
                "cohort_lock_sha256": digest(lock_path),
                "cohort_bundle_sha256": digest(bundle_path),
                "gpu_meta_sha256": digest(gpu_meta_path),
                "raw_gpu_qwen_sha256": digest(qwen_path),
                "raw_gpu_olmo2_sha256": digest(olmo_path),
                "nb_tau": NB_TAU,
                "n_boot": int(n_boot),
                "n_perm": int(n_perm),
                "holm_alpha": HOLM_ALPHA,
                "preflight_ok": preflight_ok,
                "blind2d_exact_zero": blind2d_exact_zero,
                "max_blind2d_diff": max_b2d_diff,
            },
            "routing_audit": routing_audit,
            "gates": gates,
            "n_gates_passed": sum(1 for g in gates.values() if g["verdict"] == "PASS"),
            "molecular": {
                "cohort_A_test": mol_A_test,
                "cohort_A_indep_60": mol_A_indep,
                "cohort_B_test_single": mol_B_single,
                "cohort_B_subgroups": b_subgroups,
                "cohort_B_cells": b_cells_summary,
                "cohort_B_distractor": b_distractor_summary,
                "unlabeled_alignment_identity_audit": alignment_identity_audit,
                "arm_diagnostics": arm_diag,
            },
            "living_cavity": {
                "channel_names": list(LIVING_CHANNELS_M3D23),
                "trajectory": living_traj,
                "shadow_initial_trajectory": shadow_init_traj,
                "shadow_predictive_trajectory": shadow_pred_traj,
                "shuffled_cal_trajectory": shuf_traj,
                "gamma_matched_lam": float(lam_gamma),
                "comparators": g6_comps,
                "contrasts": g6_contrasts,
            },
            "llm": llm_results,
            "within_pair_exchange_check": exchange_diag,
            "text_oracles": oracles,
            "chiral": {
                "symmetry_audit": {
                    "max_mirror_e3_diff": c_mir_e3_diff,
                    "max_mirror_chiral_odd_residual": c_mir_odd_res,
                    "max_mirror_blind2d_diff": c_mir_b2d_diff,
                    "mirror_controls_ok": c_mirror_controls_ok,
                },
                "molecular_mirror": c_mol_mir,
                "molecular_indep": c_mol_ind,
                "llm_mirror": c_llm_mir,
                "llm_indep": c_llm_ind,
                "reversed_view_diag": c_rev_diag,
            },
        }
    )

    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    html_bytes = render_ring3d_html(summary).encode("utf-8")

    summary_path = out_dir / "summary.json"
    html_path = out_dir / "comparison.html"
    receipts_path = out_dir / "receipts.sha256"

    if verify_only:
        require(summary_path.exists() and html_path.exists(), "Cannot --verify: summary.json or comparison.html missing")
        require(summary_path.read_bytes() == summary_bytes, "VERIFY FAILED: summary.json byte mismatch!")
        require(html_path.read_bytes() == html_bytes, "VERIFY FAILED: comparison.html byte mismatch!")
        require(receipts_path.exists(), "Cannot --verify: receipts.sha256 missing")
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

    tracked_files = sorted(
        [
            p for p in (
                out_dir / "oracle_screen_receipt.json",
                out_dir / "oracle_screen_v2_receipt.json",
                out_dir / "m3d22_retained_4700.json.gz",
                out_dir / "dev_shards_excl_v2.json.gz",
                out_dir / "cohort_lock.json",
                out_dir / "cohort_bundle.npz",
                out_dir / "raw/gpu_meta.json",
                out_dir / "raw/raw_gpu_qwen.npz",
                out_dir / "raw/raw_gpu_olmo2.npz",
                summary_path,
                html_path,
            )
            if p.exists()
        ],
        key=_rel_label,
    )
    lines = [f"{digest(p)}  {_rel_label(p)}" for p in tracked_files]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path.name}, {html_path.name}, and {receipts_path.name} ({len(lines)} receipts).", flush=True)
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        g = gates[gid]
        print(f"  {gid}: {g['verdict']:4s} (p_raw={g['p_raw']:.4g}, p_holm={g['p_holm']:.4g}) — {g['detail']}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run deterministic offline M3D-23 analysis.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    run_analysis(out_dir=args.out_dir, verify_only=args.verify)


if __name__ == "__main__":
    main()
