"""Deterministic independent Commit-3 analyzer & Holm-4 adjudicator for M3D-27 (joint3d01).

Recomputes every primary metric, componentwise statistical test, Holm-4 adjusted p-value,
9,999-permutation correspondence p-value, physical GPU replay equivalence check, and
SHA-256 receipt strictly from raw per-component GPU outputs + sealed cohort bundle.

Implements Astra Stage-1 Co-Design Sections 2, 3.4, 4.3, 5.5, and 6 verbatim:
  - Independent unit = ONE scaffold component (averaging both stereo partners & clause-order
    repetitions within each component; NEVER treating partners or templates as independent!).
  - Absolute bounded-mean gates (`x_i in [0, 1]`): one-sided exact Bernoulli-KL upper-tail
    Hoeffding/Chernoff bound `p = exp(-N * KL(mean || mu_0))` for `mean > mu_0` (else `1.0`).
  - Paired binary/component comparisons: exact one-sided discordant-component binomial test
    (`binomtest(n_wins, n_wins + n_losses, 0.5, alternative='greater')`).
  - CPU MSE precision (J4b): exact one-sided component win test (`tol = 1e-12`) + mandatory
    strictly positive mean MSE reduction + component-bootstrap 95% CI reported separately.
  - Intersection-Union Testing (IUT) inside each gate J1..J4: composite gate p-value equals
    the MAXIMUM required constituent p-value; any failed deterministic requirement or
    unavailable mandatory endpoint sets `p_J = 1.0`.
  - Multiplicity: Holm-4 at familywise `alpha = 0.05` across (J1, J2, J3, J4).

Usage:
  python -B -m experiments.molecular_3d_reconstructed.joint3d_analyze [--verify]
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from .adapter import HERE, RESULTS, digest, require
from .joint3d_physics import SITES_2D, Y3_UNIT, compute_track_b_2d_doses
from .joint3d_prompts import JOINT_COMBOS_8, SITE_NAMES_2D, parse_2d_label, parse_joint3d_fg

OUT_DIR = RESULTS / "joint3d01"
ALPHA_FWER = 0.05
CPU_TIE_TOL = 1e-12
N_PERMS = 9999


# ---------------------------------------------------------------------------
# Exact Statistical Tests (Scaffold-Component Level)
# ---------------------------------------------------------------------------
def bernoulli_kl_upper_pval(vals: np.ndarray, mu0: float) -> float:
    """Exact one-sided bounded-mean Bernoulli-KL tail bound for H0: E[X] <= mu0 with X_i in [0, 1]."""
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n == 0:
        return 1.0
    m = float(np.mean(arr))
    if m <= mu0:
        return 1.0
    if m >= 1.0:
        return float(math.exp(-n * (-math.log(max(mu0, 1e-300)))))
    kl = m * math.log(m / mu0) + (1.0 - m) * math.log((1.0 - m) / (1.0 - mu0))
    return float(min(1.0, math.exp(-n * kl)))


def discordant_sign_pval(a: np.ndarray, b: np.ndarray, tol: float = CPU_TIE_TOL) -> Dict[str, object]:
    """Exact one-sided discordant-component binomial test for H1: a > b."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    wins = int(np.sum(diff > tol))
    losses = int(np.sum(diff < -tol))
    ties = int(len(diff) - wins - losses)
    n_disc = wins + losses
    pval = float(binomtest(wins, n_disc, 0.5, alternative="greater").pvalue) if n_disc > 0 else 1.0
    mean_diff = float(np.mean(diff))
    return {
        "mean_diff": mean_diff,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_value": pval if mean_diff > 0.0 else 1.0,
    }


def component_bootstrap_ci(diff: np.ndarray, seed_tag: str, n_boot: int = 4000) -> Tuple[float, float]:
    d = np.asarray(diff, dtype=np.float64)
    seed = int.from_bytes(sha256(seed_tag.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


# ---------------------------------------------------------------------------
# Track A Evaluation Helpers (J1)
# ---------------------------------------------------------------------------
def _true_combo_indices(y_p: np.ndarray, y_c: np.ndarray, y_s: np.ndarray) -> np.ndarray:
    pb = (y_p > 0).astype(np.int32)
    cb = (y_c > 0).astype(np.int32)
    sb = (y_s > 0).astype(np.int32)
    return 4 * pb + 2 * cb + sb


def _eval_fc_scores_per_component(
    score_prim: np.ndarray,
    score_rev: Optional[np.ndarray],
    true_idx: np.ndarray,
) -> Dict[str, object]:
    """Compute per-scaffold-component metrics averaging across both stereo partners and (prim, rev) orders."""
    n_mols = len(true_idx)
    n_pairs = n_mols // 2
    true_bits = np.array([JOINT_COMBOS_8[int(i)] for i in true_idx], dtype=np.int32)  # (N, 3)

    mats = [score_prim] + ([score_rev] if score_rev is not None else [])
    comp_joint = np.zeros(n_pairs, dtype=np.float64)
    comp_bc = np.zeros(n_pairs, dtype=np.float64)
    comp_pol = np.zeros(n_pairs, dtype=np.float64)
    comp_chem = np.zeros(n_pairs, dtype=np.float64)
    comp_stereo = np.zeros(n_pairs, dtype=np.float64)

    for mat in mats:
        preds = np.argmax(mat, axis=1)
        p_bits = np.array([JOINT_COMBOS_8[int(i)] for i in preds], dtype=np.int32)
        j_hit = (preds == true_idx).astype(np.float64)
        pol_hit = (p_bits[:, 0] == true_bits[:, 0]).astype(np.float64)
        chem_hit = (p_bits[:, 1] == true_bits[:, 1]).astype(np.float64)
        st_hit = (p_bits[:, 2] == true_bits[:, 2]).astype(np.float64)

        j_pair = j_hit.reshape(n_pairs, 2)
        comp_joint += j_pair.mean(axis=1)
        comp_bc += (j_pair[:, 0] * j_pair[:, 1])
        comp_pol += pol_hit.reshape(n_pairs, 2).mean(axis=1)
        comp_chem += chem_hit.reshape(n_pairs, 2).mean(axis=1)
        comp_stereo += st_hit.reshape(n_pairs, 2).mean(axis=1)

    n_m = float(len(mats))
    comp_joint /= n_m
    comp_bc /= n_m
    comp_pol /= n_m
    comp_chem /= n_m
    comp_stereo /= n_m

    return {
        "joint8": float(np.mean(comp_joint)),
        "both_correct": float(np.mean(comp_bc)),
        "pol": float(np.mean(comp_pol)),
        "chem": float(np.mean(comp_chem)),
        "ring3d": float(np.mean(comp_stereo)),
        "comp_joint": comp_joint,
        "comp_bc": comp_bc,
        "comp_pol": comp_pol,
        "comp_chem": comp_chem,
        "comp_stereo": comp_stereo,
    }


def _eval_surgical_matrix_real(
    base_prim: np.ndarray,
    base_rev: np.ndarray,
    flips_prim: Sequence[np.ndarray],
    flips_rev: Sequence[np.ndarray],
    true_idx: np.ndarray,
) -> Dict[str, object]:
    """Compute exact real-molecule 3x3 flip matrix M_ij = Pr[y_hat_j(u^{flip i}) != y_hat_j(u)],
    counterfactual target accuracy, and continuous marginal score shifts (Astra Sec. 3.4)."""
    n_mols = len(true_idx)
    n_pairs = n_mols // 2
    true_bits = np.array([JOINT_COMBOS_8[int(i)] for i in true_idx], dtype=np.int32)
    combo_bits = np.array(JOINT_COMBOS_8, dtype=np.int32)  # (8, 3)

    M_comp = np.zeros((3, 3, n_pairs), dtype=np.float64)
    cf_target_acc = np.zeros(3, dtype=np.float64)
    cont_delta = np.zeros((3, 3), dtype=np.float64)

    for b_mat, f_list in ((base_prim, flips_prim), (base_rev, flips_rev)):
        b_preds = np.argmax(b_mat, axis=1)
        b_bits = combo_bits[b_preds]  # (N, 3)
        # Marginal continuous score per axis j: mean(score where bit_j=1) - mean(score where bit_j=0)
        base_m = np.stack([
            b_mat[:, combo_bits[:, j] == 1].mean(axis=1) - b_mat[:, combo_bits[:, j] == 0].mean(axis=1)
            for j in range(3)
        ], axis=1)  # (N, 3)

        for i in range(3):
            f_mat = f_list[i]
            f_preds = np.argmax(f_mat, axis=1)
            f_bits = combo_bits[f_preds]
            # Did bit j change?
            changed = (f_bits != b_bits).astype(np.float64)  # (N, 3)
            for j in range(3):
                M_comp[i, j] += changed[:, j].reshape(n_pairs, 2).mean(axis=1)
            # Did flipped bit i reach the counterfactual label (1 - true_bits[:, i])?
            cf_target_acc[i] += float(np.mean(f_bits[:, i] == (1 - true_bits[:, i])))

            flip_m = np.stack([
                f_mat[:, combo_bits[:, j] == 1].mean(axis=1) - f_mat[:, combo_bits[:, j] == 0].mean(axis=1)
                for j in range(3)
            ], axis=1)
            # Signed change relative to base bit polarity: -(2*true_bit - 1) * (flip_m - base_m) for diagonal, |diff| off-diag
            for j in range(3):
                if i == j:
                    sgn = 2.0 * true_bits[:, i] - 1.0
                    cont_delta[i, j] += float(np.mean(-sgn * (flip_m[:, j] - base_m[:, j])))
                else:
                    cont_delta[i, j] += float(np.mean(np.abs(flip_m[:, j] - base_m[:, j])))

    M_comp /= 2.0
    cf_target_acc /= 2.0
    cont_delta /= 2.0
    M_mean = M_comp.mean(axis=2)
    return {
        "M_flip_matrix": [[round(float(M_mean[i, j]), 4) for j in range(3)] for i in range(3)],
        "M_comp": M_comp,
        "counterfactual_target_acc": [round(float(x), 4) for x in cf_target_acc],
        "continuous_score_shift_matrix": [[round(float(cont_delta[i, j]), 4) for j in range(3)] for i in range(3)],
    }


def _reassignment_perm_test_track_a(
    score_prim: np.ndarray,
    score_rev: np.ndarray,
    true_idx: np.ndarray,
    prim_ord: np.ndarray,
    seed_tag: str,
) -> Dict[str, object]:
    """9,999 deterministic pair-level label/dose reassignments WITHIN clause-order nuisance strata
    (preserving balanced clause-order templates without stratifying away the tested P, C, S traits!)."""
    n_pairs = len(true_idx) // 2
    obs = _eval_fc_scores_per_component(score_prim, score_rev, true_idx)["joint8"]
    preds_p = np.argmax(score_prim, axis=1).reshape(n_pairs, 2)
    preds_r = np.argmax(score_rev, axis=1).reshape(n_pairs, 2)
    t_pair = true_idx.reshape(n_pairs, 2)
    strata_idx = [np.where(prim_ord == oi)[0] for oi in sorted(set(int(x) for x in prim_ord))]

    seed = int.from_bytes(sha256(seed_tag.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    ge = 0
    null_means = np.empty(N_PERMS, dtype=np.float64)
    perm = np.arange(n_pairs, dtype=np.int64)
    for k in range(N_PERMS):
        for idx_s in strata_idx:
            perm[idx_s] = rng.permutation(idx_s)
        tp = t_pair[perm]
        sc_k = 0.5 * (np.mean(preds_p == tp) + np.mean(preds_r == tp))
        null_means[k] = sc_k
        if sc_k >= obs - 1e-12:
            ge += 1
    return {
        "observed_joint8": float(obs),
        "null_mean_joint8": float(np.mean(null_means)),
        "p_value": float((ge + 1) / (N_PERMS + 1)),
        "stratified_by": "primary_order_idx",
    }


# ---------------------------------------------------------------------------
# Track B Evaluation Helpers (J2 & J3)
# ---------------------------------------------------------------------------
def _eval_track_b_arm(texts: Sequence[str], tst_g: np.ndarray) -> Dict[str, object]:
    n_pairs = len(tst_g)
    tst_sites = np.empty(2 * n_pairs, dtype=np.int32)
    tst_sites[0::2] = SITES_2D[tst_g, 0]
    tst_sites[1::2] = SITES_2D[tst_g, 1]

    lbls = [parse_2d_label(t) for t in texts]
    parsed = np.array([1.0 if l in SITE_NAMES_2D else 0.0 for l in lbls], dtype=np.float64)
    hit = np.array([1.0 if lbls[i] == SITE_NAMES_2D[tst_sites[i]] else 0.0 for i in range(2 * n_pairs)], dtype=np.float64)
    # Reversed hit (for literal partner exchange: did molecule 2i emit partner 2i+1's site AND vice versa?)
    rev_sites = tst_sites.reshape(n_pairs, 2)[:, ::-1].reshape(-1)
    rev_hit = np.array([1.0 if lbls[i] == SITE_NAMES_2D[rev_sites[i]] else 0.0 for i in range(2 * n_pairs)], dtype=np.float64)

    comp_ex3 = hit.reshape(n_pairs, 2).mean(axis=1)
    comp_bc = hit.reshape(n_pairs, 2)[:, 0] * hit.reshape(n_pairs, 2)[:, 1]
    comp_rev_bc = rev_hit.reshape(n_pairs, 2)[:, 0] * rev_hit.reshape(n_pairs, 2)[:, 1]

    per_class = {}
    per_class_rec = {}
    per_class_comp: Dict[str, np.ndarray] = {}
    for si, sn in enumerate(SITE_NAMES_2D):
        # Each pair containing class si has EXACTLY ONE molecule of class si -> independent component unit!
        mask_m = (tst_sites == si)
        per_class[sn] = dict(Counter(lbls[i] for i in range(2 * n_pairs) if mask_m[i]))
        arr_c = hit[mask_m]
        per_class_rec[sn] = float(np.mean(arr_c))
        per_class_comp[sn] = arr_c

    return {
        "parsed_rate": float(np.mean(parsed)),
        "exact3": float(np.mean(comp_ex3)),
        "both_correct": float(np.mean(comp_bc)),
        "reversed_both_correct": float(np.mean(comp_rev_bc)),
        "per_class_recall": per_class_rec,
        "per_class_counts": per_class,
        "comp_ex3": comp_ex3,
        "comp_bc": comp_bc,
        "comp_rev_bc": comp_rev_bc,
        "per_class_comp": per_class_comp,
    }


def _reassignment_perm_test_track_b(
    texts: Sequence[str],
    tst_g: np.ndarray,
    tst_el: np.ndarray,
    seed_tag: str,
) -> Dict[str, object]:
    """9,999 deterministic pair-level reassignments WITHIN halogen element nuisance strata (F, Cl, Br),
    preserving halogen counts without ever stratifying away the tested isomer contrast!"""
    n_pairs = len(tst_g)
    lbls = np.array([parse_2d_label(t) for t in texts]).reshape(n_pairs, 2)
    t_sites = np.stack([
        np.array([SITE_NAMES_2D[SITES_2D[g, 0]] for g in tst_g]),
        np.array([SITE_NAMES_2D[SITES_2D[g, 1]] for g in tst_g]),
    ], axis=1)
    el_arr = np.asarray(tst_el).astype(str)
    strata_idx = [np.where(el_arr == el)[0] for el in sorted(set(el_arr.tolist()))]
    obs = float(np.mean(lbls == t_sites))
    seed = int.from_bytes(sha256(seed_tag.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    ge = 0
    nulls = np.empty(N_PERMS, dtype=np.float64)
    perm = np.arange(n_pairs, dtype=np.int64)
    for k in range(N_PERMS):
        for idx_s in strata_idx:
            perm[idx_s] = rng.permutation(idx_s)
        sc_k = float(np.mean(lbls == t_sites[perm]))
        nulls[k] = sc_k
        if sc_k >= obs - 1e-12:
            ge += 1
    return {
        "observed_exact3": obs,
        "null_mean_exact3": float(np.mean(nulls)),
        "p_value": float((ge + 1) / (N_PERMS + 1)),
        "stratified_by": "halogen_element",
    }


# ---------------------------------------------------------------------------
# Main Analyzer
# ---------------------------------------------------------------------------
def run_analysis(out_dir: Path = OUT_DIR, verify: bool = False) -> Dict[str, object]:
    raw_dir = out_dir / "raw"
    cohort = np.load(out_dir / "cohort_bundle.npz")
    doses = np.load(out_dir / "doses_bundle.npz")
    clock = json.loads((out_dir / "cohort_lock.json").read_text(encoding="utf-8"))
    screen = json.loads((out_dir / "joint3d_screen_receipt.json").read_text(encoding="utf-8"))
    gpu_meta = json.loads((raw_dir / "gpu_meta.json").read_text(encoding="utf-8"))

    # Custody digest checks
    require(digest(out_dir / "cohort_bundle.npz") == clock["cohort_bundle_sha256"], "cohort_bundle SHA-256 mismatch")
    require(digest(out_dir / "doses_bundle.npz") == clock["doses_bundle_sha256"], "doses_bundle SHA-256 mismatch")
    require(gpu_meta["doses_bundle_sha256"] == clock["doses_bundle_sha256"], "GPU ran on mismatched doses_bundle")
    require(gpu_meta["screen_receipt_sha256"] == digest(out_dir / "joint3d_screen_receipt.json"), "GPU ran on mismatched screen receipt")

    # Track A ground truth
    y_p = cohort["A_test__y_pol"]
    y_c = cohort["A_test__y_chem"]
    y_s = cohort["A_test__y_stereo"]
    true_idx = _true_combo_indices(y_p, y_c, y_s)
    prim_ord = cohort["A_test__primary_order_idx"]
    n_pairs_a = len(prim_ord)

    # Track B ground truth + CPU single-sqrt vs fourth-root diagnostic
    b_cal_g = cohort["B_cal__g"]
    b_tst_g = cohort["B_test__g"]
    b_tst_el = cohort["B_test__element"]
    b_tst_sites = np.empty(2 * len(b_tst_g), dtype=np.int32)
    b_tst_sites[0::2] = SITES_2D[b_tst_g, 0]
    b_tst_sites[1::2] = SITES_2D[b_tst_g, 1]

    def _offline_2d_sep(u_vec: np.ndarray) -> Dict[str, float]:
        pred = np.argmax(u_vec @ Y3_UNIT.T, axis=1)
        ex3 = float(np.mean(pred == b_tst_sites))
        p_ok = []
        for i, gi in enumerate(b_tst_g):
            sa, sb = SITES_2D[gi]
            d = Y3_UNIT[sa] - Y3_UNIT[sb]
            p_ok.append(float((u_vec[2 * i] @ d) > (u_vec[2 * i + 1] @ d)))
        return {"exact3_offline": ex3, "pair_acc_offline": float(np.mean(p_ok))}

    track_b_cpu_diag = {
        "fourth_root_replication": _offline_2d_sep(doses["B_test__u_live"]),
        "single_sqrt_conventional": _offline_2d_sep(doses["B_test__u_live_single_sqrt"]),
    }

    # ------------------------------------------------------------------
    # GATE J1: Track A Real 2D+3D Composition & Surgical Selectivity (Dual-7B)
    # ------------------------------------------------------------------
    j1_models: Dict[str, object] = {}
    j1_pvals_all: List[float] = []
    j1_det_all_ok = True

    for mk in ("qwen", "olmo2"):
        ta_npz = np.load(raw_dir / f"track_a_fc_{mk}.npz")
        require(digest(raw_dir / f"track_a_fc_{mk}.npz") == gpu_meta["models"][mk]["track_a_npz_sha256"], f"track_a_fc_{mk} SHA mismatch")

        # Synthetic >= 85% check from Commit-1a screen receipt (stack_cr_ortho across all 12 templates)
        synth_j8 = float(screen["models"][mk]["track_a_synthetic_8way_fc"]["overall"]["stack_cr_ortho"]["joint8"])
        synth_ok = synth_j8 >= 0.85

        # Real fam_a (primary + reverse orders combined per scaffold component)
        dp_live = ta_npz["fam_a__delta_prim__living_clr"]
        dr_live = ta_npz["fam_a__delta_rev__living_clr"]
        rp_live = ta_npz["fam_a__raw_prim__living_clr"]
        rr_live = ta_npz["fam_a__raw_rev__living_clr"]
        up_p = ta_npz["fam_a__unpatched_raw_prim"]
        up_r = ta_npz["fam_a__unpatched_raw_rev"]

        ev_live = _eval_fc_scores_per_component(dp_live, dr_live, true_idx)
        ev_raw_live = _eval_fc_scores_per_component(rp_live, rr_live, true_idx)
        ev_unp = _eval_fc_scores_per_component(up_p, up_r, true_idx)

        # Clause-order stratum check: live beats unpatched constant-answer baseline in EVERY order stratum (0..5)
        # Check BOTH primary-order component strata AND exact primary-order evaluation directly!
        ev_live_prim_only = _eval_fc_scores_per_component(dp_live, None, true_idx)
        ev_unp_prim_only = _eval_fc_scores_per_component(up_p, None, true_idx)
        stratum_adv = {}
        stratum_adv_prim_only = {}
        all_strata_pos = True
        for oi in range(6):
            smask = (prim_ord == oi)
            adv = float(np.mean(ev_live["comp_joint"][smask]) - np.mean(ev_unp["comp_joint"][smask]))
            adv_p = float(np.mean(ev_live_prim_only["comp_joint"][smask]) - np.mean(ev_unp_prim_only["comp_joint"][smask]))
            stratum_adv[f"order_{oi}"] = round(adv, 4)
            stratum_adv_prim_only[f"order_{oi}"] = round(adv_p, 4)
            if adv <= 0.0 or adv_p <= 0.0:
                all_strata_pos = False

        # Real 3x3 surgical single-dial flips
        flips_p = [ta_npz[f"fam_a__delta_prim__flip_{ax}"] for ax in ("pol", "chem", "stereo")]
        flips_r = [ta_npz[f"fam_a__delta_rev__flip_{ax}"] for ax in ("pol", "chem", "stereo")]
        surg = _eval_surgical_matrix_real(dp_live, dr_live, flips_p, flips_r, true_idx)
        M_mat = np.array(surg["M_flip_matrix"], dtype=np.float64)
        diag_ok = bool(np.all(np.diag(M_mat) >= 0.75))
        off_vals = [M_mat[i, j] for i in range(3) for j in range(3) if i != j]
        off_ok = bool(max(off_vals) <= 0.10)

        # Physical GPU reassignment replay checks (4 runs) + exact replay invariance + 9,999 within-order permutation test
        gpu_reass = []
        gpu_reass_pvals = []
        gpu_replay_equiv_ok = True
        reassign_perms_m = gpu_meta["models"][mk]["track_a_diagnostics"].get("reassign_perms", {})
        for ri in range(4):
            rp_r = ta_npz[f"fam_a__delta_prim__reassign_{ri}"]
            rr_r = ta_npz[f"fam_a__delta_rev__reassign_{ri}"]
            ev_r = _eval_fc_scores_per_component(rp_r, rr_r, true_idx)
            cmp_r = discordant_sign_pval(ev_live["comp_joint"], ev_r["comp_joint"])
            replay_err = None
            if f"reassign_{ri}" in reassign_perms_m:
                perm_m = np.array(reassign_perms_m[f"reassign_{ri}"], dtype=np.int64)
                replay_err = float(max(
                    np.max(np.abs(rp_r - dp_live[perm_m])),
                    np.max(np.abs(rr_r - dr_live[perm_m])),
                ))
            if replay_err is None or replay_err > 1e-4:
                gpu_replay_equiv_ok = False
            gpu_reass.append({"id": f"reassign_{ri}", "joint8": ev_r["joint8"], "vs_live": cmp_r, "replay_equiv_max_err": replay_err})
            gpu_reass_pvals.append(cmp_r["p_value"])
        perm_9999 = _reassignment_perm_test_track_a(dp_live, dr_live, true_idx, prim_ord, f"M3D-27/perm_a/{mk}")

        # Second lexical paraphrase family `fam_b`
        ev_fb = _eval_fc_scores_per_component(
            ta_npz["fam_b__delta_prim__living_clr"],
            ta_npz["fam_b__delta_rev__living_clr"],
            true_idx,
        )
        surg_fb = _eval_surgical_matrix_real(
            ta_npz["fam_b__delta_prim__living_clr"],
            ta_npz["fam_b__delta_rev__living_clr"],
            [ta_npz[f"fam_b__delta_prim__flip_{ax}"] for ax in ("pol", "chem", "stereo")],
            [ta_npz[f"fam_b__delta_rev__flip_{ax}"] for ax in ("pol", "chem", "stereo")],
            true_idx,
        )

        # J1 constituent p-values (Astra Sec. 3.4)
        p_j8 = bernoulli_kl_upper_pval(ev_live["comp_joint"], 0.65)
        p_bc = bernoulli_kl_upper_pval(ev_live["comp_bc"], 0.50)
        p_pol = bernoulli_kl_upper_pval(ev_live["comp_pol"], 0.75)
        p_chem = bernoulli_kl_upper_pval(ev_live["comp_chem"], 0.75)
        p_st = bernoulli_kl_upper_pval(ev_live["comp_stereo"], 0.75)
        p_reass_max = max(max(gpu_reass_pvals), perm_9999["p_value"])

        det_ok_m = bool(synth_ok and diag_ok and off_ok and all_strata_pos and gpu_replay_equiv_ok)
        if not det_ok_m:
            j1_det_all_ok = False
        j1_pvals_all.extend([p_j8, p_bc, p_pol, p_chem, p_st, p_reass_max])

        j1_models[mk] = {
            "synthetic_joint8_stack_cr_ortho": synth_j8,
            "fam_a_delta_lp": {k: round(float(ev_live[k]), 4) for k in ("joint8", "both_correct", "pol", "chem", "ring3d")},
            "fam_a_raw_lp_joint8": round(float(ev_raw_live["joint8"]), 4),
            "fam_a_unpatched_joint8": round(float(ev_unp["joint8"]), 4),
            "fam_a_stratum_adv_over_unpatched": stratum_adv,
            "fam_a_stratum_adv_prim_only": stratum_adv_prim_only,
            "fam_a_surgical": {k: v for k, v in surg.items() if k != "M_comp"},
            "fam_a_gpu_reassignments": gpu_reass,
            "fam_a_perm_9999": perm_9999,
            "fam_b_delta_lp": {k: round(float(ev_fb[k]), 4) for k in ("joint8", "both_correct", "pol", "chem", "ring3d")},
            "fam_b_surgical": {k: v for k, v in surg_fb.items() if k != "M_comp"},
            "constituent_pvals": {
                "joint8_gt_65": p_j8,
                "both_correct_gt_50": p_bc,
                "pol_gt_75": p_pol,
                "chem_gt_75": p_chem,
                "ring3d_gt_75": p_st,
                "reassignment_max": p_reass_max,
            },
            "deterministic_checks": {
                "synth_ge_85": synth_ok,
                "diag_M_ge_75": diag_ok,
                "offdiag_M_le_10": off_ok,
                "all_order_strata_gt_unpatched": all_strata_pos,
                "gpu_replay_equiv_ok": gpu_replay_equiv_ok,
            },
        }
    p_J1 = max(j1_pvals_all) if j1_det_all_ok else 1.0

    # ------------------------------------------------------------------
    # GATE J2 (OLMo-2 Exact Replication) & GATE J3 (Qwen Affine Rescue)
    # ------------------------------------------------------------------
    tb_olmo = json.loads((raw_dir / "track_b_fg_olmo2.json").read_text(encoding="utf-8"))["arms"]
    tb_qwen = json.loads((raw_dir / "track_b_fg_qwen.json").read_text(encoding="utf-8"))["arms"]
    require(digest(raw_dir / "track_b_fg_olmo2.json") == gpu_meta["models"]["olmo2"]["track_b_json_sha256"], "track_b_olmo2 SHA mismatch")
    require(digest(raw_dir / "track_b_fg_qwen.json") == gpu_meta["models"]["qwen"]["track_b_json_sha256"], "track_b_qwen SHA mismatch")

    def _pack_b_summary(ev: dict) -> dict:
        return {
            "parsed_rate": round(ev["parsed_rate"], 4),
            "exact3": round(ev["exact3"], 4),
            "both_correct": round(ev["both_correct"], 4),
            "reversed_both_correct": round(ev["reversed_both_correct"], 4),
            "per_class_recall": {k: round(v, 4) for k, v in ev["per_class_recall"].items()},
            "per_class_counts": ev["per_class_counts"],
        }

    # --- J2: OLMo-2 exact historical equilateral tare replication ---
    o_live = _eval_track_b_arm(tb_olmo["eq_hist_tare_live"]["texts"], b_tst_g)
    o_pe = _eval_track_b_arm(tb_olmo["eq_hist_tare_partner_exch"]["texts"], b_tst_g)
    o_cs = _eval_track_b_arm(tb_olmo["eq_hist_tare_cal_swap"]["texts"], b_tst_g)
    o_u75 = _eval_track_b_arm(tb_olmo["eq_untared_075"]["texts"], b_tst_g)
    o_u100 = _eval_track_b_arm(tb_olmo["eq_untared_100"]["texts"], b_tst_g)
    o_to_txt = [tb_olmo["eq_hist_tare_only"]["text"]] * (2 * len(b_tst_g))
    o_to = _eval_track_b_arm(o_to_txt, b_tst_g)
    o_aff_live = _eval_track_b_arm(tb_olmo["aff_screen_tare_live"]["texts"], b_tst_g) if "aff_screen_tare_live" in tb_olmo else None
    o_aff_nm = _eval_track_b_arm(tb_olmo["aff_nm_screen_tare_live"]["texts"], b_tst_g) if "aff_nm_screen_tare_live" in tb_olmo else None
    o_perm = _reassignment_perm_test_track_b(tb_olmo["eq_hist_tare_live"]["texts"], b_tst_g, b_tst_el, "M3D-27/perm_b/olmo2")

    j2_pvals = {
        "exact3_gt_85": bernoulli_kl_upper_pval(o_live["comp_ex3"], 0.85),
        "both_correct_gt_75": bernoulli_kl_upper_pval(o_live["comp_bc"], 0.75),
        "ortho_gt_75": bernoulli_kl_upper_pval(o_live["per_class_comp"]["ortho"], 0.75),
        "meta_gt_75": bernoulli_kl_upper_pval(o_live["per_class_comp"]["meta"], 0.75),
        "para_gt_75": bernoulli_kl_upper_pval(o_live["per_class_comp"]["para"], 0.75),
        "vs_untared_075": discordant_sign_pval(o_live["comp_ex3"], o_u75["comp_ex3"])["p_value"],
        "vs_untared_100": discordant_sign_pval(o_live["comp_ex3"], o_u100["comp_ex3"])["p_value"],
        "vs_tare_only": discordant_sign_pval(o_live["comp_ex3"], o_to["comp_ex3"])["p_value"],
        "vs_partner_exch": discordant_sign_pval(o_live["comp_ex3"], o_pe["comp_ex3"])["p_value"],
        "rev_both_correct_gt_75": bernoulli_kl_upper_pval(o_pe["comp_rev_bc"], 0.75),
        "perm_9999": o_perm["p_value"],
    }
    j2_det_ok = bool(
        tb_olmo["eq_hist_tare_only"]["tile_mismatch_60"] == 0
        and tb_olmo["eq_hist_tare_live_rev_mismatch"] == 0
        and tb_olmo["unpatched"]["tile_mismatch_unpatched"] == 0
    )
    p_J2 = max(j2_pvals.values()) if j2_det_ok else 1.0

    # --- J3: Qwen affine rescue vs untared affine & equally screened equilateral ---
    q_aff_qual = bool(tb_qwen.get("aff_screen_tare_meta", {}).get("qualified", False))
    q_eq_qual = bool(tb_qwen.get("eq_screen_tare_meta", {}).get("qualified", False))
    q_u75_eq = _eval_track_b_arm(tb_qwen["eq_untared_075"]["texts"], b_tst_g)
    q_u100_eq = _eval_track_b_arm(tb_qwen["eq_untared_100"]["texts"], b_tst_g)
    q_u75_aff = _eval_track_b_arm(tb_qwen["aff_untared_075"]["texts"], b_tst_g)
    q_eq_scr = _eval_track_b_arm(tb_qwen["eq_screen_tare_live"]["texts"], b_tst_g) if "eq_screen_tare_live" in tb_qwen else q_u75_eq
    q_aff_live = _eval_track_b_arm(tb_qwen["aff_screen_tare_live"]["texts"], b_tst_g) if "aff_screen_tare_live" in tb_qwen else None
    q_aff_pe = _eval_track_b_arm(tb_qwen["aff_screen_tare_partner_exch"]["texts"], b_tst_g) if "aff_screen_tare_partner_exch" in tb_qwen else None
    q_aff_cs = _eval_track_b_arm(tb_qwen["aff_screen_tare_cal_swap"]["texts"], b_tst_g) if "aff_screen_tare_cal_swap" in tb_qwen else None
    q_aff_to = (
        _eval_track_b_arm([tb_qwen["aff_screen_tare_only"]["text"]] * (2 * len(b_tst_g)), b_tst_g)
        if "aff_screen_tare_only" in tb_qwen else None
    )
    q_aff_nm = _eval_track_b_arm(tb_qwen["aff_nm_screen_tare_live"]["texts"], b_tst_g) if "aff_nm_screen_tare_live" in tb_qwen else None
    q_perm = _reassignment_perm_test_track_b(tb_qwen["aff_screen_tare_live"]["texts"], b_tst_g, b_tst_el, "M3D-27/perm_b/qwen") if q_aff_live else None

    if q_aff_qual and q_aff_live is not None and q_aff_pe is not None and q_perm is not None:
        j3_pvals = {
            "exact3_gt_75": bernoulli_kl_upper_pval(q_aff_live["comp_ex3"], 0.75),
            "meta_gt_65": bernoulli_kl_upper_pval(q_aff_live["per_class_comp"]["meta"], 0.65),
            "both_correct_gt_60": bernoulli_kl_upper_pval(q_aff_live["comp_bc"], 0.60),
            "vs_untared_aff": discordant_sign_pval(q_aff_live["comp_ex3"], q_u75_aff["comp_ex3"])["p_value"],
            "vs_eq_screened": discordant_sign_pval(q_aff_live["comp_ex3"], q_eq_scr["comp_ex3"])["p_value"],
            "vs_partner_exch": discordant_sign_pval(q_aff_live["comp_ex3"], q_aff_pe["comp_ex3"])["p_value"],
            "perm_9999": q_perm["p_value"],
        }
        j3_det_ok = bool(
            tb_qwen["aff_screen_tare_only"]["tile_mismatch_60"] == 0
            and tb_qwen["aff_screen_tare_live_rev_mismatch"] == 0
            and tb_qwen["unpatched"]["tile_mismatch_unpatched"] == 0
        )
        p_J3 = max(j3_pvals.values()) if j3_det_ok else 1.0
    else:
        j3_pvals = {"affine_not_qualified": 1.0}
        j3_det_ok = False
        p_J3 = 1.0

    # ------------------------------------------------------------------
    # GATE J4: Track C Sequential Interfering Living CliffordCLR (J4a + J4b + J4c)
    # ------------------------------------------------------------------
    clr_phases = clock["clr_calibration_summary"]["phases"]
    j4a_by_phase = {}
    j4a_pass = True
    for pn in ("phase2_chem", "phase3_stereo"):
        ch = clr_phases[pn]["j4a_checks"]
        ok_p = bool(all(ch.values()))
        j4a_by_phase[pn] = {"passed": ok_p, "checks": ch, "calib_interference": clr_phases[pn]["calibration_interference"]}
        if not ok_p:
            j4a_pass = False

    # J4b: CPU held-out component MSE on BOTH switched phases (phase2_chem, phase3_stereo)
    y_by_trait = {"pol": y_p, "chem": y_c, "stereo": y_s}
    j4b_comparators = ("prev_env_frozen", "static_uniform", "kta_static", "shuffled_clr")
    all_cpu_arms = (
        "living_clr", "prev_env_frozen", "static_uniform", "kta_static",
        "shuffled_clr", "shuffled_clr_full_shuf", "direct_single_channel",
        "restarted_clr", "shadow_initial_gradient",
    )
    j4b_phases = {}
    j4b_pvals = []
    for pn, tr in (("phase1_pol", "pol"), ("phase2_chem", "chem"), ("phase3_stereo", "stereo")):
        yt = y_by_trait[tr]
        comp_mse = {}
        mean_mse = {}
        for a in all_cpu_arms:
            pred = doses[f"A_raw_pred__{a}__{tr}"]
            sq_err = ((yt - pred) ** 2).reshape(n_pairs_a, 2).mean(axis=1)
            comp_mse[a] = sq_err
            mean_mse[a] = float(np.mean(sq_err))
        # Elementary ring-atom inventory ceiling for chem
        extra = {}
        if tr == "chem":
            y_inv = np.where(cohort["A_test__has_no"] > 0, 1.0, -1.0)
            extra["ring_atom_inventory_ceiling_mse"] = float(np.mean((yt - y_inv) ** 2))
        comps = {}
        for cmp_a in j4b_comparators:
            # Living lower MSE => comp_mse[cmp_a] > comp_mse["living_clr"]
            st = discordant_sign_pval(comp_mse[cmp_a], comp_mse["living_clr"])
            lo, hi = component_bootstrap_ci(comp_mse[cmp_a] - comp_mse["living_clr"], f"M3D-27/ci/{pn}/{cmp_a}")
            st["boot_ci_95"] = [round(lo, 6), round(hi, 6)]
            comps[cmp_a] = st
            if pn in ("phase2_chem", "phase3_stereo"):
                j4b_pvals.append(st["p_value"])
        j4b_phases[pn] = {"mean_mse": {k: round(v, 6) for k, v in mean_mse.items()}, "vs_living": comps, **extra}

    # Retention diagnostic: Phase-3 final weights evaluated on all 3 targets
    retention_mse = {}
    for tr in ("pol", "chem", "stereo"):
        pred_r = doses[f"A_retention_pred__{tr}"]
        retention_mse[tr] = round(float(np.mean((y_by_trait[tr] - pred_r) ** 2)), 6)

    p_J4b = max(j4b_pvals) if j4b_pvals else 1.0

    # J4c: Downstream 8-way joint communication (living_clr vs prev_env_frozen_p1held & static_uniform_p1held on BOTH recipients!)
    j4c_models = {}
    j4c_pvals = []
    for mk in ("qwen", "olmo2"):
        ta_npz = np.load(raw_dir / f"track_a_fc_{mk}.npz")
        ev_l = _eval_fc_scores_per_component(ta_npz["fam_a__delta_prim__living_clr"], ta_npz["fam_a__delta_rev__living_clr"], true_idx)
        m_rec = {"living_clr": {"joint8": round(ev_l["joint8"], 4), "both_correct": round(ev_l["both_correct"], 4)}, "comparisons_p1held": {}, "comparisons_native": {}}
        for cmp_a in ("prev_env_frozen", "static_uniform", "kta_static", "shuffled_clr", "direct_single_channel", "restarted_clr"):
            ev_c = _eval_fc_scores_per_component(
                ta_npz[f"fam_a__delta_prim__{cmp_a}_p1held"],
                ta_npz[f"fam_a__delta_rev__{cmp_a}_p1held"],
                true_idx,
            )
            st_bc = discordant_sign_pval(ev_l["comp_bc"], ev_c["comp_bc"])
            st_j8 = discordant_sign_pval(ev_l["comp_joint"], ev_c["comp_joint"])
            m_rec["comparisons_p1held"][cmp_a] = {
                "joint8": round(ev_c["joint8"], 4),
                "both_correct": round(ev_c["both_correct"], 4),
                "bc_vs_living": st_bc,
                "joint8_vs_living": st_j8,
            }
            if cmp_a in ("prev_env_frozen", "static_uniform"):
                j4c_pvals.append(st_bc["p_value"])
            if f"fam_a__delta_prim__{cmp_a}_native" in ta_npz.files:
                ev_n = _eval_fc_scores_per_component(
                    ta_npz[f"fam_a__delta_prim__{cmp_a}_native"],
                    ta_npz[f"fam_a__delta_rev__{cmp_a}_native"],
                    true_idx,
                )
                m_rec["comparisons_native"][cmp_a] = {
                    "joint8": round(ev_n["joint8"], 4),
                    "both_correct": round(ev_n["both_correct"], 4),
                    "bc_vs_living": discordant_sign_pval(ev_l["comp_bc"], ev_n["comp_bc"]),
                }
        j4c_models[mk] = m_rec

    p_J4c = max(j4c_pvals) if j4c_pvals else 1.0
    p_J4 = max(p_J4b, p_J4c) if j4a_pass else 1.0

    # ------------------------------------------------------------------
    # Holm-4 Familywise Multiplicity Control (alpha = 0.05)
    # ------------------------------------------------------------------
    raw_gates = {"J1": float(p_J1), "J2": float(p_J2), "J3": float(p_J3), "J4": float(p_J4)}
    holm_gates = holm_adjust(raw_gates)
    verdicts = {k: ("PASS" if holm_gates[k] <= ALPHA_FWER else "FAIL") for k in ("J1", "J2", "J3", "J4")}
    if not q_aff_qual:
        verdicts["J3"] = "FAIL_UNQUALIFIED"

    summary = {
        "study_id": "M3D-27",
        "run_id": "joint3d01",
        "alpha_fwer": ALPHA_FWER,
        "holm4_raw_p": raw_gates,
        "holm4_adj_p": holm_gates,
        "verdicts": verdicts,
        "gate_J1_track_a_joint_2d3d": {
            "p_raw": p_J1,
            "p_holm": holm_gates["J1"],
            "verdict": verdicts["J1"],
            "models": j1_models,
        },
        "gate_J2_olmo2_2d_replication": {
            "p_raw": p_J2,
            "p_holm": holm_gates["J2"],
            "verdict": verdicts["J2"],
            "constituent_pvals": j2_pvals,
            "det_ok": j2_det_ok,
            "arms": {
                "eq_hist_tare_live": _pack_b_summary(o_live),
                "eq_hist_tare_partner_exch": _pack_b_summary(o_pe),
                "eq_hist_tare_cal_swap": _pack_b_summary(o_cs),
                "eq_untared_075": _pack_b_summary(o_u75),
                "eq_untared_100": _pack_b_summary(o_u100),
                "eq_hist_tare_only": _pack_b_summary(o_to),
                "aff_screen_tare_live": _pack_b_summary(o_aff_live) if o_aff_live else None,
                "aff_nm_screen_tare_live": _pack_b_summary(o_aff_nm) if o_aff_nm else None,
            },
            "perm_9999": o_perm,
        },
        "gate_J3_qwen_affine_rescue": {
            "p_raw": p_J3,
            "p_holm": holm_gates["J3"],
            "verdict": verdicts["J3"],
            "affine_qualified": q_aff_qual,
            "equilateral_qualified": q_eq_qual,
            "constituent_pvals": j3_pvals,
            "det_ok": j3_det_ok,
            "arms": {
                "eq_untared_075": _pack_b_summary(q_u75_eq),
                "eq_untared_100": _pack_b_summary(q_u100_eq),
                "eq_screen_tare_live": _pack_b_summary(q_eq_scr),
                "aff_untared_075": _pack_b_summary(q_u75_aff),
                "aff_screen_tare_live": _pack_b_summary(q_aff_live) if q_aff_live else None,
                "aff_screen_tare_partner_exch": _pack_b_summary(q_aff_pe) if q_aff_pe else None,
                "aff_screen_tare_cal_swap": _pack_b_summary(q_aff_cs) if q_aff_cs else None,
                "aff_screen_tare_only": _pack_b_summary(q_aff_to) if q_aff_to else None,
                "aff_nm_screen_tare_live": _pack_b_summary(q_aff_nm) if q_aff_nm else None,
            },
            "perm_9999": q_perm,
        },
        "gate_J4_living_clr_switching": {
            "p_raw": p_J4,
            "p_holm": holm_gates["J4"],
            "verdict": verdicts["J4"],
            "J4a_mechanism_pass": j4a_pass,
            "J4a_phases": j4a_by_phase,
            "J4b_cpu_p_raw": p_J4b,
            "J4b_cpu_pass_at_005": bool(p_J4b <= ALPHA_FWER),
            "J4b_phases": j4b_phases,
            "J4c_speech_p_raw": p_J4c,
            "J4c_speech_pass_at_005": bool(p_J4c <= ALPHA_FWER),
            "J4c_models": j4c_models,
            "retention_final_w": clock["clr_calibration_summary"]["retention_final_w"],
            "retention_test_mse": retention_mse,
        },
        "track_b_cpu_kernel_diagnostic": track_b_cpu_diag,
    }

    sum_path = out_dir / "summary.json"
    new_txt = json.dumps(summary, indent=2) + "\n"
    if verify:
        require(sum_path.exists(), f"Missing summary.json for --verify: {sum_path}")
        old_txt = sum_path.read_text(encoding="utf-8")
        require(old_txt == new_txt, "VERIFY FAIL: deterministic recomputation differed from saved summary.json!")
        print("[VERIFY PASS] Exact bit-identical recomputation of summary.json confirmed!", flush=True)
    else:
        sum_path.write_text(new_txt, encoding="utf-8")
        # Write receipts.sha256 covering every sealed artifact
        receipt_files = sorted([
            p for p in [
                out_dir / "joint3d_screen_receipt.json",
                out_dir / "cohort_bundle.npz",
                out_dir / "cohort_lock.json",
                out_dir / "doses_bundle.npz",
                raw_dir / "gpu_meta.json",
                raw_dir / "track_a_fc_qwen.npz",
                raw_dir / "track_a_fc_olmo2.npz",
                raw_dir / "track_b_fg_qwen.json",
                raw_dir / "track_b_fg_olmo2.json",
                sum_path,
            ] if p.exists()
        ])
        lines = [f"{digest(p)}  {p.relative_to(out_dir)}" for p in receipt_files]
        (out_dir / "receipts.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[DONE] Wrote {sum_path} and receipts.sha256 ({len(lines)} files)", flush=True)
        print(f"  Holm-4 verdicts: {verdicts}", flush=True)
        print(f"  Holm-4 adj p   : { {k: round(v, 6) for k, v in holm_gates.items()} }", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="M3D-27 (joint3d01) Independent Analyzer & Holm-4 Adjudicator")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    run_analysis(out_dir=args.out_dir, verify=args.verify)


if __name__ == "__main__":
    main()
