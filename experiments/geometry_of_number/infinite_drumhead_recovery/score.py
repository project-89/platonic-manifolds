"""Pre-registered 4-gate scoring & exact statistical evaluator for Experiment R-J17."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from physics import G4A_BARE_ALPHAS, G4A_INTERIOR_RATIOS, G4A_SCALED_RATIOS


def exact_auroc(pos_vals: List[float], neg_vals: List[float]) -> float:
    """Exact tie-aware Mann-Whitney AUROC (P(pos > neg) + 0.5*P(pos == neg))."""
    if not pos_vals or not neg_vals:
        return 0.5
    wins = 0.0
    total = float(len(pos_vals) * len(neg_vals))
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def exact_sign_test_one_sided(diffs: List[float], tol: float = 1e-12) -> Tuple[int, int, int, float]:
    """Exact one-sided sign test P(Bin(n_eff, 0.5) >= wins) for diffs > tol."""
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses
    n_eff = wins + losses
    if n_eff == 0:
        return wins, losses, ties, 1.0
    denom = float(2 ** n_eff)
    p_val = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1)) / denom
    return wins, losses, ties, float(p_val)


def holm_adjust(p_vals: Dict[str, float]) -> Dict[str, float]:
    """Exact step-down Holm-Bonferroni family-wise error rate adjustment."""
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p) in enumerate(items):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        out[key] = float(running_max)
    return out


def _curve_collapse_rmse(curves_by_b: Dict[int, np.ndarray]) -> float:
    """Mean pointwise cross-size RMS dispersion around the across-size mean curve."""
    mat = np.vstack([curves_by_b[b] for b in sorted(curves_by_b.keys())])
    mean_c = np.mean(mat, axis=0, keepdims=True)
    return float(np.sqrt(np.mean((mat - mean_c) ** 2)))


def evaluate_all_gates(
    spot: Dict[str, float],
    ode_rows: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    smoke: bool,
) -> Dict[str, Any]:
    g2_rows = [r for r in rows if r["gate"] == "G2"]
    g3a1_rows = [r for r in rows if r["gate"] == "G3A_1D"]
    g3a2_rows = [r for r in rows if r["gate"] == "G3A_2D"]
    g3b_rows = [r for r in rows if r["gate"] == "G3B"]
    g4a_rows = [r for r in rows if r["gate"] == "G4A"]
    g4b_rows = [r for r in rows if r["gate"] == "G4B"]

    # ---------------- Gate 1: Formal First Laws & Autonomous Living ODEs ----------------
    g1_checks = {
        "g1_rigid_washout_identity": spot["rigid_washout_err"] <= 1e-13,
        "g1_schur_formula_identity": spot["schur_formula_err"] <= 1e-13,
        "g1_log_time_emergence_ge_half": spot["min_log_time_drop"] >= 0.50,
        "g1_plaquette_gauge_invariance": spot["gauge_inv_err"] <= 1e-13 and spot["ramp_err"] <= 1e-13,
        "g1_2d_dirichlet_monotonicity_and_cut": spot["dirichlet_mono_ok"] == 1.0,
        "g1_recursive_tree_composition": spot["tree_comp_err"] <= 1e-13,
        "g1_feshbach_identity_and_ab_reciprocity": spot["feshbach_id_err"] <= 1e-12 and spot["ab_recip_err"] <= 1e-12,
        "g1_screened_recurrence_and_bypass": spot["screened_rec_err"] <= 1e-12 and spot["bypass_err"] <= 1e-14,
        "g1_ode_monotone_tk_ascent": all(
            r["tk_min_dF"] >= -1e-12 and r["tk_dF_total"] > 0.0 for r in ode_rows
        ),
        "g1_ode_tk_balance_and_rk2": all(
            r["tk_bal_prod"] <= 1e-3 and r["tk_bal_quarter"] <= 1e-4 and 0.10 <= r["tk_rk2_ratio"] <= 0.35
            for r in ode_rows
        ),
        "g1_ode_jm_norm_balance_and_rk2": all(
            r["jm_norm_drift"] <= 1e-12 and r["jm_bal_prod"] <= 1e-4 and r["jm_bal_quarter"] <= 1e-5
            and 0.10 <= r["jm_rk2_ratio"] <= 0.35
            for r in ode_rows
        ),
        "g1_ode_deterministic_restore_exact": all(r["restore_diff"] == 0.0 for r in ode_rows),
    }

    # ---------------- Gate 2: 2D Coupled Living Emergence & Decoy Rejection ----------------
    b_vals = sorted({int(r["b"]) for r in g2_rows})
    b_lo, b_mid, b_hi = b_vals[0], b_vals[len(b_vals) // 2], b_vals[-1]
    by_b = {b: [r for r in g2_rows if int(r["b"]) == b] for b in b_vals}
    g2_by_b_summary: Dict[str, Any] = {}
    for b in b_vals:
        rs = by_b[b]
        ls = [r["living_schur_seam"] for r in rs]
        ld = [r["living_schur_decoy"] for r in rs]
        lb = [r["living_schur_bulk"] for r in rs]
        fs = [r["frozen_schur_seam"] for r in rs]
        fd = [r["frozen_schur_decoy"] for r in rs]
        lr = [r["living_rigid_seam"] for r in rs]
        lrd = [r["living_rigid_decoy"] for r in rs]
        lf = [r["living_fourier_seam"] for r in rs]
        lfd = [r["living_fourier_decoy"] for r in rs]
        nls = [r["noisy_living_schur_seam"] for r in rs]
        nld = [r["noisy_living_schur_decoy"] for r in rs]
        nlr = [r["noisy_living_rigid_seam"] for r in rs]
        nlrd = [r["noisy_living_rigid_decoy"] for r in rs]
        nlf = [r["noisy_living_fourier_seam"] for r in rs]
        nlfd = [r["noisy_living_fourier_decoy"] for r in rs]
        g2_by_b_summary[str(b)] = {
            "n": len(rs),
            "living_schur_seam_mean": float(np.mean(ls)),
            "living_schur_seam_min": float(np.min(ls)),
            "living_schur_decoy_mean": float(np.mean(ld)),
            "living_schur_bulk_mean": float(np.mean(lb)),
            "frozen_schur_seam_mean": float(np.mean(fs)),
            "frozen_schur_decoy_mean": float(np.mean(fd)),
            "living_rigid_seam_mean": float(np.mean(lr)),
            "living_fourier_seam_mean": float(np.mean(lf)),
            "auroc_living_schur_seam_vs_decoy": float(exact_auroc(ls, ld)),
            "auroc_living_rigid_seam_vs_decoy_noisefree": float(exact_auroc(lr, lrd)),
            "auroc_living_fourier_seam_vs_decoy_noisefree": float(exact_auroc(lf, lfd)),
            "auroc_frozen_schur_seam_vs_decoy_structural": float(exact_auroc(fs, fd)),
            "auroc_noisy_living_schur": float(exact_auroc(nls, nld)),
            "auroc_noisy_living_rigid": float(exact_auroc(nlr, nlrd)),
            "auroc_noisy_living_fourier": float(exact_auroc(nlf, nlfd)),
            "contrast_ratio_living_schur": float(np.mean(ls) / max(abs(np.mean(ld)), 1e-6)),
        }

    # Paired contrasts across all Gate 2 worlds (Holm-4 family)
    g2_diffs = {
        "ls_vs_fs": [r["living_schur_seam"] - r["frozen_schur_seam"] for r in g2_rows],
        "ls_vs_lr": [r["living_schur_seam"] - r["living_rigid_seam"] for r in g2_rows],
        "ls_vs_lf": [r["living_schur_seam"] - r["living_fourier_seam"] for r in g2_rows],
        "ls_seam_vs_decoy": [r["living_schur_seam"] - r["living_schur_decoy"] for r in g2_rows],
    }
    g2_stats = {k: exact_sign_test_one_sided(v) for k, v in g2_diffs.items()}
    g2_holm = holm_adjust({k: st[3] for k, st in g2_stats.items()})
    p_cut_g2 = 0.05 if smoke else 0.001

    g2_hi = g2_by_b_summary[str(b_hi)]
    g2_lo = g2_by_b_summary[str(b_lo)]
    g2_checks = {
        "g2_living_schur_stays_O1_at_largest_b": g2_hi["living_schur_seam_mean"] >= 0.85 and g2_hi["living_schur_seam_min"] >= 0.80,
        "g2_living_schur_all_bands_ge_085": all(g2_by_b_summary[str(b)]["living_schur_seam_mean"] >= 0.85 for b in b_vals),
        "g2_decoy_self_heals_with_scale": g2_hi["living_schur_decoy_mean"] <= 0.03 and g2_hi["living_schur_decoy_mean"] < g2_lo["living_schur_decoy_mean"],
        "g2_contrast_ratio_grows_with_scale": g2_hi["contrast_ratio_living_schur"] >= 25.0 and g2_hi["contrast_ratio_living_schur"] > 3.0 * g2_lo["contrast_ratio_living_schur"],
        "g2_frozen_schur_washes_out_with_b": g2_hi["frozen_schur_seam_mean"] <= 0.15 and g2_hi["frozen_schur_seam_mean"] < 0.5 * g2_lo["frozen_schur_seam_mean"],
        "g2_living_rigid_washes_out_with_b": g2_hi["living_rigid_seam_mean"] <= 0.12 and g2_hi["living_rigid_seam_mean"] < 0.5 * g2_lo["living_rigid_seam_mean"],
        "g2_living_fourier_washes_out_with_b": g2_hi["living_fourier_seam_mean"] <= 0.15 and g2_hi["living_fourier_seam_mean"] < 0.6 * g2_lo["living_fourier_seam_mean"],
        "g2_perfect_seam_vs_decoy_auroc_largest_b": g2_hi["auroc_living_schur_seam_vs_decoy"] >= 0.99,
        "g2_noisy_readout_schur_beats_rigid_largest_b": (
            g2_hi["auroc_noisy_living_schur"] >= 0.99
            and g2_hi["auroc_noisy_living_schur"] > g2_hi["auroc_noisy_living_rigid"] + (0.0 if smoke else 0.05)
        ),
        "g2_holm_beats_frozen_schur": g2_holm["ls_vs_fs"] <= p_cut_g2,
        "g2_holm_beats_living_rigid": g2_holm["ls_vs_lr"] <= p_cut_g2,
        "g2_holm_beats_living_fourier": g2_holm["ls_vs_lf"] <= p_cut_g2,
        "g2_holm_seam_beats_decoy": g2_holm["ls_seam_vs_decoy"] <= p_cut_g2,
    }

    # ---------------- Gate 3: Million-Site Adaptive Recovery + AB Feshbach M-Port ----------------
    d1_vals = sorted({int(r["depth"]) for r in g3a1_rows})
    d1_max = d1_vals[-1]
    g3a1_max_rows = [r for r in g3a1_rows if int(r["depth"]) == d1_max]
    g3a1_d4_rows = [r for r in g3a1_rows if int(r["depth"]) == 4]

    d2_vals = sorted({int(r["depth"]) for r in g3a2_rows})
    d2_max = d2_vals[-1]
    g3a2_max_rows = [r for r in g3a2_rows if int(r["depth"]) == d2_max]

    g3_diffs = {
        "g3a1_kirch_vs_rigid_drop": [r["coarse_kirch_drop_seam"] - r["coarse_rigid_drop_seam"] for r in g3a1_rows],
        "g3a1_noisy_recovery_kirch_vs_rigid": [r["noisy_1site_kirch"] - r["noisy_1site_rigid"] for r in g3a1_rows],
        "g3a2_schur_vs_rigid_drop": [r["root_schur_drop_seam"] - r["root_rigid_drop_seam"] for r in g3a2_rows],
        "g3b_intact_gt_living": [r["nr_intact"] - r["nr_living_seam"] for r in g3b_rows],
        "g3b_decoy_gt_living": [r["nr_decoy"] - r["nr_living_seam"] for r in g3b_rows],
        "g3b_frozen_gt_living": [r["nr_frozen_weak"] - r["nr_living_seam"] for r in g3b_rows],
    }
    g3_stats = {k: exact_sign_test_one_sided(v) for k, v in g3_diffs.items()}
    g3_holm = holm_adjust({k: st[3] for k, st in g3_stats.items()})
    p_cut_g3 = 0.05 if smoke else 0.005

    g3b_auroc_int_vs_liv = exact_auroc([r["nr_intact"] for r in g3b_rows], [r["nr_living_seam"] for r in g3b_rows])
    g3b_auroc_dec_vs_liv = exact_auroc([r["nr_decoy"] for r in g3b_rows], [r["nr_living_seam"] for r in g3b_rows])
    g3b_auroc_frz_vs_liv = exact_auroc([r["nr_frozen_weak"] for r in g3b_rows], [r["nr_living_seam"] for r in g3b_rows])

    g3_checks = {
        "g3a1_100pct_exact_1site_recovery_all_depths": float(np.mean([r["exact_1site"] for r in g3a1_rows])) == 1.0,
        "g3a1_max_depth_noisy_kirch_beats_rigid_recovery": (
            float(np.mean([r["noisy_1site_kirch"] for r in g3a1_max_rows])) >= 0.90
            and float(np.mean([r["noisy_1site_rigid"] for r in g3a1_max_rows])) <= 0.20
        ),
        "g3a1_max_depth_kirch_drop_O1": float(np.mean([r["coarse_kirch_drop_seam"] for r in g3a1_max_rows])) >= 0.80,
        "g3a1_max_depth_rigid_washout": float(np.mean([r["coarse_rigid_drop_seam"] for r in g3a1_max_rows])) <= (1e-3 if smoke else 1e-4),
        "g3a1_max_depth_compression_ratio": float(np.min([r["compression_ratio"] for r in g3a1_max_rows])) >= (1000.0 if smoke else 20000.0),
        "g3a1_beats_frozen_tie_accuracy": float(np.mean([r["coarse_blk_correct_liv"] for r in g3a1_rows])) - float(np.mean([r["coarse_blk_correct_frz"] for r in g3a1_rows])) >= 0.40,
        "g3a1_d4_zoom_spectrum_beats_rigid": (
            float(np.mean([r["spec_zoom_kirch_rel_err"] for r in g3a1_d4_rows])) <= 0.005
            and float(np.mean([r["spec_zoom_kirch_rel_err"] for r in g3a1_d4_rows]))
            < 0.25 * float(np.mean([r["spec_coarse_kirch_rel_err"] for r in g3a1_d4_rows]))
            and float(np.mean([r["spec_rigid_rel_err"] for r in g3a1_d4_rows])) >= 5.0
        ),
        "g3a2_100pct_2d_quadtree_leaf_recovery": float(np.mean([r["exact_leaf_recovered"] for r in g3a2_rows])) == 1.0,
        "g3a2_max_depth_compression_and_gain": (
            float(np.min([r["compression_ratio"] for r in g3a2_max_rows])) >= (30.0 if smoke else 1500.0)
            and float(np.mean([r["schur_to_rigid_gain"] for r in g3a2_max_rows])) >= 2.5
        ),
        "g3b_exact_zero_static_pp_leakage": max(r["static_pp_diff"] for r in g3b_rows) == 0.0,
        "g3b_exact_zero_cut_reciprocity": max(r["nr_exact_cut"] for r in g3b_rows) <= 1e-13,
        "g3b_living_ab_suppression_ge_50x": float(np.min([r["living_suppression_ratio"] for r in g3b_rows])) >= 50.0,
        "g3b_perfect_auroc_vs_intact_decoy_frozen": (
            g3b_auroc_int_vs_liv == 1.0 and g3b_auroc_dec_vs_liv == 1.0 and g3b_auroc_frz_vs_liv == 1.0
        ),
        "g3_all_6_holm_contrasts_pass": all(v <= p_cut_g3 for v in g3_holm.values()),
    }

    # ---------------- Gate 4: Screening-Length Collapse & R-J16 Wall Unification ----------------
    g4_bs = sorted({int(r["b"]) for r in g4a_rows})
    scaled_mean_by_b = {
        b: np.mean([r["scaled_drops"] for r in g4a_rows if int(r["b"]) == b], axis=0) for b in g4_bs
    }
    interior_idxs = [G4A_SCALED_RATIOS.index(u) for u in G4A_INTERIOR_RATIOS]
    scaled_int_by_b = {b: scaled_mean_by_b[b][interior_idxs] for b in g4_bs}
    bare_mean_by_b = {
        b: np.mean([r["bare_drops"] for r in g4a_rows if int(r["b"]) == b], axis=0) for b in g4_bs
    }
    rmse_scaled_all = _curve_collapse_rmse(scaled_mean_by_b)
    rmse_scaled_interior = _curve_collapse_rmse(scaled_int_by_b)
    rmse_bare = _curve_collapse_rmse(bare_mean_by_b)
    # Apples-to-apples 4-point interior collapse gain!
    collapse_gain_interior = rmse_bare / max(rmse_scaled_interior, 1e-15)

    idx_u05 = G4A_SCALED_RATIOS.index(0.5)
    idx_u1 = G4A_SCALED_RATIOS.index(1.0)
    idx_u6 = G4A_SCALED_RATIOS.index(6.0)
    idx_u8 = G4A_SCALED_RATIOS.index(8.0)

    u05_drop_mean = float(np.mean([r["scaled_drops"][idx_u05] for r in g4a_rows]))
    u1_drop_mean = float(np.mean([r["scaled_drops"][idx_u1] for r in g4a_rows]))
    u1_hit_mean = float(np.mean([r["scaled_hits"][idx_u1] for r in g4a_rows]))
    u6_drop_mean = float(np.mean([r["scaled_drops"][idx_u6] for r in g4a_rows]))
    u8_drop_mean = float(np.mean([r["scaled_drops"][idx_u8] for r in g4a_rows]))
    near_weyl99_drop_mean = float(np.mean([abs(r["near_weyl99_drop"]) for r in g4a_rows]))
    weyl1_alarm_mean = float(np.mean([r["weyl1_alarm_frac"] for r in g4a_rows]))
    u1_alarm_mean = float(np.mean([r["scaled_alarms"][idx_u1] for r in g4a_rows]))

    g4b_comp = [r for r in g4b_rows if r["kind"] == "composite"]
    g4b_prime = [r for r in g4b_rows if r["kind"] == "prime"]
    max_pocket_se_diff = float(max(r["pocket_self_energy_diff"] for r in g4b_comp))
    g4b_ripple_auroc = exact_auroc(
        [r["bridge_ldos_ripple"] for r in g4b_comp], [r["bridge_ldos_ripple"] for r in g4b_prime]
    )
    g4b_cv_auroc = exact_auroc(
        [r["bridge_ldos_cv"] for r in g4b_comp], [r["bridge_ldos_cv"] for r in g4b_prime]
    )
    g4b_chance_tol = 0.35 if smoke else 0.25

    g4_checks = {
        "g4a_mean_field_screening_collapse_rmse": rmse_scaled_all <= 0.035 and rmse_scaled_interior <= 0.040,
        "g4a_interior_scaled_tighter_than_bare_by_4x": collapse_gain_interior >= 4.0,
        "g4a_unscreened_u05_and_u1_drops": u05_drop_mean >= 0.85 and u1_drop_mean >= 0.65,
        "g4a_unscreened_u1_100pct_localization": u1_hit_mean == 1.0,
        "g4a_unscreened_u1_sparse_alarms": u1_alarm_mean <= 0.40,
        "g4a_screened_u6_u8_suppressed": u6_drop_mean <= 0.08 and u8_drop_mean <= 0.03,
        "g4a_near_weyl99_nonvacuous_drop_collapsed": near_weyl99_drop_mean <= 0.02,
        "g4a_pure_weyl_global_coherence_collapse": weyl1_alarm_mean >= 0.90,
        "g4b_bare_weyl_exact_zero_pocket_self_energy": max_pocket_se_diff <= 1e-12,
        "g4b_bridge_broad_feshbach_chance_bound": (
            abs(g4b_ripple_auroc - 0.50) <= g4b_chance_tol and abs(g4b_cv_auroc - 0.50) <= g4b_chance_tol
        ),
    }

    gates = {
        "gate1": {"pass": all(g1_checks.values()), "passed": sum(g1_checks.values()), "total": len(g1_checks), "checks": g1_checks},
        "gate2": {"pass": all(g2_checks.values()), "passed": sum(g2_checks.values()), "total": len(g2_checks), "checks": g2_checks},
        "gate3": {"pass": all(g3_checks.values()), "passed": sum(g3_checks.values()), "total": len(g3_checks), "checks": g3_checks},
        "gate4": {"pass": all(g4_checks.values()), "passed": sum(g4_checks.values()), "total": len(g4_checks), "checks": g4_checks},
    }
    total_passed = sum(g["passed"] for g in gates.values())
    total_checks = sum(g["total"] for g in gates.values())
    gates_passed = sum(1 for g in gates.values() if g["pass"])
    overall_pass = all(g["pass"] for g in gates.values())

    return {
        "experiment": "R-J17_infinite_drumhead_recovery",
        "split": "DEV_SMOKE" if smoke else "CONFIRMATORY",
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "overall_pass": bool(overall_pass),
        "gates_passed": int(gates_passed),
        "gates_total": 4,
        "checks_passed": int(total_passed),
        "checks_total": int(total_checks),
        "n_ode_records": len(ode_rows),
        "n_world_rows": len(rows),
        "gate1_spot_checks": spot,
        "gate1_ode_rows": ode_rows,
        "gate2_summary": {
            "by_b": g2_by_b_summary,
            "paired_sign_tests": {
                k: {"wins": st[0], "losses": st[1], "ties": st[2], "p_raw": st[3], "p_holm": g2_holm[k]}
                for k, st in g2_stats.items()
            },
        },
        "gate3_summary": {
            "g3a1_by_depth": {
                str(d): {
                    "n": len([r for r in g3a1_rows if int(r["depth"]) == d]),
                    "N": int(16 * (2 ** d)),
                    "exact_1site_rate": float(np.mean([r["exact_1site"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "exact_1site_rigid_noisefree_rate": float(np.mean([r["exact_1site_rigid_noisefree"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "noisy_1site_kirch_rate": float(np.mean([r["noisy_1site_kirch"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "noisy_1site_rigid_rate": float(np.mean([r["noisy_1site_rigid"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "kirch_drop_mean": float(np.mean([r["coarse_kirch_drop_seam"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "decoy_drop_max_mean": float(np.mean([r["coarse_kirch_drop_decoy_max"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "rigid_drop_mean": float(np.mean([r["coarse_rigid_drop_seam"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "frozen_root_acc": float(np.mean([r["coarse_blk_correct_frz"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "active_osc_mean": float(np.mean([r["active_osc"] for r in g3a1_rows if int(r["depth"]) == d])),
                    "compression_ratio_min": float(np.min([r["compression_ratio"] for r in g3a1_rows if int(r["depth"]) == d])),
                }
                for d in d1_vals
            },
            "g3a1_d4_spec_zoom_kirch_rel_err": float(np.mean([r["spec_zoom_kirch_rel_err"] for r in g3a1_d4_rows])),
            "g3a1_d4_spec_coarse_kirch_rel_err": float(np.mean([r["spec_coarse_kirch_rel_err"] for r in g3a1_d4_rows])),
            "g3a1_d4_spec_rigid_rel_err": float(np.mean([r["spec_rigid_rel_err"] for r in g3a1_d4_rows])),
            "g3a2_by_depth": {
                str(d): {
                    "n": len([r for r in g3a2_rows if int(r["depth"]) == d]),
                    "L_grid": int(4 * (2 ** d)),
                    "N": int((4 * (2 ** d)) ** 2),
                    "exact_leaf_rate": float(np.mean([r["exact_leaf_recovered"] for r in g3a2_rows if int(r["depth"]) == d])),
                    "exact_leaf_rigid_noisefree_rate": float(np.mean([r["exact_leaf_rigid_noisefree"] for r in g3a2_rows if int(r["depth"]) == d])),
                    "schur_drop_mean": float(np.mean([r["root_schur_drop_seam"] for r in g3a2_rows if int(r["depth"]) == d])),
                    "rigid_drop_mean": float(np.mean([r["root_rigid_drop_seam"] for r in g3a2_rows if int(r["depth"]) == d])),
                    "schur_to_rigid_gain_mean": float(np.mean([r["schur_to_rigid_gain"] for r in g3a2_rows if int(r["depth"]) == d])),
                    "active_cells_mean": float(np.mean([r["active_cells"] for r in g3a2_rows if int(r["depth"]) == d])),
                    "compression_ratio_min": float(np.min([r["compression_ratio"] for r in g3a2_rows if int(r["depth"]) == d])),
                }
                for d in d2_vals
            },
            "g3b": {
                "n": len(g3b_rows),
                "max_static_pp_diff": float(max(r["static_pp_diff"] for r in g3b_rows)),
                "max_exact_cut_nr": float(max(r["nr_exact_cut"] for r in g3b_rows)),
                "nr_intact_mean": float(np.mean([r["nr_intact"] for r in g3b_rows])),
                "nr_decoy_mean": float(np.mean([r["nr_decoy"] for r in g3b_rows])),
                "nr_frozen_weak_mean": float(np.mean([r["nr_frozen_weak"] for r in g3b_rows])),
                "nr_living_seam_mean": float(np.mean([r["nr_living_seam"] for r in g3b_rows])),
                "min_living_suppression_ratio": float(np.min([r["living_suppression_ratio"] for r in g3b_rows])),
                "mean_living_suppression_ratio": float(np.mean([r["living_suppression_ratio"] for r in g3b_rows])),
                "auroc_intact_vs_living": float(g3b_auroc_int_vs_liv),
                "auroc_decoy_vs_living": float(g3b_auroc_dec_vs_liv),
                "auroc_frozen_vs_living": float(g3b_auroc_frz_vs_liv),
            },
            "paired_sign_tests": {
                k: {"wins": st[0], "losses": st[1], "ties": st[2], "p_raw": st[3], "p_holm": g3_holm[k]}
                for k, st in g3_stats.items()
            },
        },
        "gate4_summary": {
            "g4a": {
                "ratios_b_over_xi": list(G4A_SCALED_RATIOS),
                "interior_ratios": list(G4A_INTERIOR_RATIOS),
                "bare_alphas": list(G4A_BARE_ALPHAS),
                "scaled_mean_by_b": {str(b): [float(x) for x in scaled_mean_by_b[b]] for b in g4_bs},
                "bare_mean_by_b": {str(b): [float(x) for x in bare_mean_by_b[b]] for b in g4_bs},
                "rmse_scaled_all": float(rmse_scaled_all),
                "rmse_scaled_interior": float(rmse_scaled_interior),
                "rmse_bare": float(rmse_bare),
                "collapse_gain_interior": float(collapse_gain_interior),
                "u05_drop_mean": u05_drop_mean,
                "u1_drop_mean": u1_drop_mean,
                "u1_hit_mean": u1_hit_mean,
                "u1_alarm_mean": u1_alarm_mean,
                "u6_drop_mean": u6_drop_mean,
                "u8_drop_mean": u8_drop_mean,
                "near_weyl99_drop_mean": near_weyl99_drop_mean,
                "weyl1_alarm_mean": weyl1_alarm_mean,
            },
            "g4b": {
                "n_composite": len(g4b_comp),
                "n_prime": len(g4b_prime),
                "max_pocket_self_energy_diff": max_pocket_se_diff,
                "bridge_ldos_ripple_auroc": float(g4b_ripple_auroc),
                "bridge_ldos_cv_auroc": float(g4b_cv_auroc),
            },
        },
        "gates": gates,
    }
