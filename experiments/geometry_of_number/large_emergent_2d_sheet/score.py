"""Pre-registered statistical evaluation, Holm-Bonferroni correction & 40-check empirical gate scoring for R-J18.

Structural, algebraic, and by-construction design identities (10 total) are explicitly verified and
logged in `structural_invariants`, strictly excluded from the 40 empirical/numerical scored checks.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

from worlds import G2_NOISE_DRAWS, G4B_INTERIOR_U, G4B_U_GRID


def compute_auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(neg, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(p.size * n.size)


def compute_mean_draw_auroc(rows: Sequence[Dict[str, Any]], pos_key: str, neg_key: str) -> float:
    """Mean AUROC across G2_NOISE_DRAWS preregistered matched noise draws per band."""
    vals = []
    for d in range(G2_NOISE_DRAWS):
        pos = [r[pos_key][d] for r in rows]
        neg = [r[neg_key][d] for r in rows]
        vals.append(compute_auroc(pos, neg))
    return float(np.mean(vals))


def exact_sign_test_greater(a: Sequence[float], b: Sequence[float], tol: float = 0.0) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    wins = int(np.sum(d > tol))
    losses = int(np.sum(d < -tol))
    ties = int(len(d) - wins - losses)
    n_eff = wins + losses
    if n_eff == 0:
        pval = 1.0
    else:
        pval = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1)) / float(2 ** n_eff)
    return {"wins": wins, "losses": losses, "ties": ties, "n_eff": n_eff, "p_raw": float(pval)}


def holm_adjust(tests: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    keys = sorted(tests.keys(), key=lambda k: tests[k]["p_raw"])
    m = len(keys)
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank, k in enumerate(keys):
        adj = min(1.0, (m - rank) * tests[k]["p_raw"])
        running_max = max(running_max, adj)
        entry = dict(tests[k])
        entry["p_holm"] = float(running_max)
        out[k] = entry
    return out


def _rms_curve_spread(curves_by_L: Dict[int, List[float]]) -> float:
    Ls = sorted(curves_by_L.keys())
    mat = np.array([curves_by_L[L] for L in Ls], dtype=np.float64)
    mean_curve = np.mean(mat, axis=0, keepdims=True)
    return float(np.sqrt(np.mean((mat - mean_curve) ** 2)))


def evaluate_all_gates(
    spot: Dict[str, float],
    ode_rows: List[Dict[str, float]],
    world_rows: List[Dict[str, Any]],
    smoke: bool = False,
) -> Dict[str, Any]:
    tol_law = 1e-12

    # ------------------------------------------------------------------
    # Gate 1 (7 genuine numerical/solver checks; algebraic identities moved to structural_invariants)
    # ------------------------------------------------------------------
    g1_checks: Dict[str, bool] = {
        "g1_thm1_r5_supercritical_and_pi_flux_gap": bool(spot["thm1_err"] <= tol_law),
        "g1_thm2_frustrated_plaquette_subcritical_drift": bool(
            spot["thm2_err"] <= tol_law and spot["thm2_max_worst_drift"] < 0.0
        ),
        "g1_thm5_2d_spanning_seam_sparse_lu_vs_formula": bool(spot["thm5_err"] <= 1e-10),
        "g1_thm9_2d_weyl_cancellation_free_roundtrip": bool(spot["thm9_err"] <= tol_law),
        "g1_gauss_cf_matches_bessel_ive": bool(spot["gauss_cf_max_err"] <= 2e-15),
        "g1_2d_coupled_free_capital_monotone_and_balance": bool(
            all(r["dF_prod"] > 0.0 and r["min_dF_prod"] > 0.0 for r in ode_rows)
            and all(r["bal_prod"] <= 2e-3 and r["bal_qtr"] <= 2e-4 for r in ode_rows)
            and all(0.04 <= r["rk2_ratio"] <= 0.12 for r in ode_rows)
        ),
        "g1_split_step_matches_unsplit_rk2": bool(spot["strang_rel_err"] <= 5e-3),
    }

    # ------------------------------------------------------------------
    # Gate 2 (13 empirical checks; frozen design control moved to structural_invariants)
    # ------------------------------------------------------------------
    g2_rows = [r for r in world_rows if r["gate"] == "G2"]
    g2_Ls = sorted({int(r["L"]) for r in g2_rows})
    L_min, L_max = g2_Ls[0], g2_Ls[-1]
    by_L = {L: [r for r in g2_rows if int(r["L"]) == L] for L in g2_Ls}

    g2_metrics_by_L: Dict[str, Any] = {}
    for L in g2_Ls:
        rs = by_L[L]
        g2_metrics_by_L[str(L)] = {
            "n": len(rs),
            "schur_rel_mean": float(np.mean([r["living_schur_rel_seam"] for r in rs])),
            "schur_rel_min": float(np.min([r["living_schur_rel_seam"] for r in rs])),
            "schur_abs_mean": float(np.mean([r["living_schur_abs_seam"] for r in rs])),
            "decoy_rel_mean": float(np.mean([r["living_schur_rel_decoy"] for r in rs])),
            "rigid_rel_mean": float(np.mean([r["living_rigid_rel_seam"] for r in rs])),
            "fourier_rel_mean": float(np.mean([r["living_fourier_rel_seam"] for r in rs])),
            "gain_mean": float(np.mean([r["schur_over_rigid_gain"] for r in rs])),
            "seam_K_ratio_max": float(np.max([r["living_seam_K_ratio"] for r in rs])),
            "decoy_K_ratio_min": float(np.min([r["living_decoy_K_ratio"] for r in rs])),
            "auroc_frozen": compute_auroc([r["frozen_schur_abs_seam"] for r in rs], [r["frozen_schur_abs_decoy"] for r in rs]),
            "auroc_nf_rigid": compute_auroc([r["living_rigid_abs_seam"] for r in rs], [r["living_rigid_abs_decoy"] for r in rs]),
            # 25-draw expected noisy AUROCs (scored; eliminates 4-world single-draw MC variance)
            "auroc_abs_schur": compute_mean_draw_auroc(rs, "noisy_abs_schur_seam_draws", "noisy_abs_schur_decoy_draws"),
            "auroc_abs_rigid": compute_mean_draw_auroc(rs, "noisy_abs_rigid_seam_draws", "noisy_abs_rigid_decoy_draws"),
            "auroc_abs_fourier": compute_mean_draw_auroc(rs, "noisy_abs_fourier_seam_draws", "noisy_abs_fourier_decoy_draws"),
            "auroc_rel_schur": compute_mean_draw_auroc(rs, "noisy_rel_schur_seam_draws", "noisy_rel_schur_decoy_draws"),
            "auroc_rel_rigid": compute_mean_draw_auroc(rs, "noisy_rel_rigid_seam_draws", "noisy_rel_rigid_decoy_draws"),
            "auroc_rel_fourier": compute_mean_draw_auroc(rs, "noisy_rel_fourier_seam_draws", "noisy_rel_fourier_decoy_draws"),
            # Single-draw (draw 0) noisy AUROCs logged for transparency
            "auroc_abs_schur_draw0": compute_auroc([r["noisy_abs_schur_seam"] for r in rs], [r["noisy_abs_schur_decoy"] for r in rs]),
            "auroc_abs_rigid_draw0": compute_auroc([r["noisy_abs_rigid_seam"] for r in rs], [r["noisy_abs_rigid_decoy"] for r in rs]),
            "auroc_abs_fourier_draw0": compute_auroc([r["noisy_abs_fourier_seam"] for r in rs], [r["noisy_abs_fourier_decoy"] for r in rs]),
        }

    # All 4 Holm paired tests are genuinely empirical (no variational/zero-baseline guarantees!)
    g2_holm = holm_adjust({
        "schur_gt_fourier": exact_sign_test_greater([r["living_schur_abs_seam"] for r in g2_rows], [r["living_fourier_abs_seam"] for r in g2_rows]),
        "schur_seam_gt_decoy": exact_sign_test_greater([r["living_schur_abs_seam"] for r in g2_rows], [r["living_schur_abs_decoy"] for r in g2_rows]),
        "noisy_abs_sep_schur_gt_rigid": exact_sign_test_greater(
            [r["noisy_abs_sep_schur_mean"] for r in g2_rows],
            [r["noisy_abs_sep_rigid_mean"] for r in g2_rows],
        ),
        "noisy_abs_sep_schur_gt_fourier": exact_sign_test_greater(
            [r["noisy_abs_sep_schur_mean"] for r in g2_rows],
            [r["noisy_abs_sep_fourier_mean"] for r in g2_rows],
        ),
    })
    p_cut_g2 = 0.005
    frozen_auroc_all = compute_auroc([r["frozen_schur_abs_seam"] for r in g2_rows], [r["frozen_schur_abs_decoy"] for r in g2_rows])
    rigid_means = [g2_metrics_by_L[str(L)]["rigid_rel_mean"] for L in g2_Ls]
    gain_means = [g2_metrics_by_L[str(L)]["gain_mean"] for L in g2_Ls]

    g2_checks: Dict[str, bool] = {
        "g2_living_schur_seam_stays_O1_all_L": bool(all(g2_metrics_by_L[str(L)]["schur_rel_mean"] >= 0.90 for L in g2_Ls)),
        "g2_living_schur_worst_world_at_Lmax": bool(g2_metrics_by_L[str(L_max)]["schur_rel_min"] >= 0.85),
        "g2_living_seam_bonds_sever_from_full_Kstar": bool(max(r["living_seam_K_ratio"] for r in g2_rows) <= 0.02),
        "g2_living_decoy_heals_from_weak_init": bool(
            min(r["living_decoy_K_ratio"] for r in g2_rows) >= 0.90
            and max(r["living_schur_rel_decoy"] for r in g2_rows) <= 0.02
        ),
        "g2_living_rigid_washes_out_inv_L": bool(
            g2_metrics_by_L[str(L_max)]["rigid_rel_mean"] <= 2.0 / float(L_max)
            and all(rigid_means[i + 1] < rigid_means[i] for i in range(len(rigid_means) - 1))
        ),
        "g2_living_fourier_washes_out_with_L": bool(
            g2_metrics_by_L[str(L_max)]["fourier_rel_mean"] <= 0.55 * g2_metrics_by_L[str(L_min)]["fourier_rel_mean"]
            and g2_metrics_by_L[str(L_max)]["fourier_rel_mean"] <= 0.06
        ),
        "g2_schur_to_rigid_gain_grows_linearly_with_L": bool(
            g2_metrics_by_L[str(L_max)]["gain_mean"] >= 0.80 * float(L_max - 1)
            and all(gain_means[i + 1] > gain_means[i] for i in range(len(gain_means) - 1))
        ),
        "g2_noisy_abs_schur_perfect_auroc_all_L": bool(all(g2_metrics_by_L[str(L)]["auroc_abs_schur"] >= 0.98 for L in g2_Ls)),
        "g2_noisy_rel_schur_perfect_auroc_all_L": bool(all(g2_metrics_by_L[str(L)]["auroc_rel_schur"] >= 0.98 for L in g2_Ls)),
        "g2_noisy_abs_schur_beats_rigid_at_Lmax": bool(
            g2_metrics_by_L[str(L_max)]["auroc_abs_schur"] - g2_metrics_by_L[str(L_max)]["auroc_abs_rigid"] >= 0.15
        ),
        "g2_noisy_abs_schur_beats_fourier_at_Lmax": bool(
            g2_metrics_by_L[str(L_max)]["auroc_abs_schur"] - g2_metrics_by_L[str(L_max)]["auroc_abs_fourier"] >= 0.15
        ),
        "g2_holm_paired_empirical_contrasts": bool(all(v["p_holm"] < p_cut_g2 for v in g2_holm.values())),
        "g2_noise_free_rigid_parity_disclosed": bool(
            all(g2_metrics_by_L[str(L)]["auroc_nf_rigid"] >= 0.95 for L in g2_Ls)
        ),
    }

    # ------------------------------------------------------------------
    # Gate 3 (10 empirical checks; curl, frozen, query-ratio moved to structural_invariants)
    # ------------------------------------------------------------------
    g3a_rows = [r for r in world_rows if r["gate"] == "G3A"]
    g3b_rows = [r for r in world_rows if r["gate"] == "G3B"]

    g3a_abs_s = float(np.mean([r["abs_zoom_schur"] for r in g3a_rows]))
    g3a_abs_r = float(np.mean([r["abs_zoom_rigid"] for r in g3a_rows]))
    g3a_abs_f = float(np.mean([r["abs_zoom_fourier"] for r in g3a_rows]))
    g3a_rel_s = float(np.mean([r["rel_zoom_schur"] for r in g3a_rows]))
    g3a_rel_r = float(np.mean([r["rel_zoom_rigid"] for r in g3a_rows]))
    g3a_rel_f = float(np.mean([r["rel_zoom_fourier"] for r in g3a_rows]))

    g3_holm = holm_adjust({
        "abs_schur_gt_rigid": exact_sign_test_greater([r["abs_zoom_schur"] for r in g3a_rows], [r["abs_zoom_rigid"] for r in g3a_rows]),
        "abs_schur_gt_fourier": exact_sign_test_greater([r["abs_zoom_schur"] for r in g3a_rows], [r["abs_zoom_fourier"] for r in g3a_rows]),
        "rel_schur_gt_rigid": exact_sign_test_greater([r["rel_zoom_schur"] for r in g3a_rows], [r["rel_zoom_rigid"] for r in g3a_rows]),
        "rel_schur_gt_fourier": exact_sign_test_greater([r["rel_zoom_schur"] for r in g3a_rows], [r["rel_zoom_fourier"] for r in g3a_rows]),
    })
    p_cut_g3 = 0.05 if smoke else 0.01

    g3b_err_coarse = float(np.mean([r["err_schur_coarse"] for r in g3b_rows]))
    g3b_err_zoomed = float(np.mean([r["err_schur_zoomed"] for r in g3b_rows]))
    g3b_err_r = float(np.mean([r["err_rigid"] for r in g3b_rows]))
    g3b_err_r_zoomed = float(np.mean([r["err_rigid_zoomed"] for r in g3b_rows]))
    # Apples-to-apples coarse-vs-coarse improvement ratio (P1-1 fix!)
    g3b_impr_coarse = g3b_err_r / max(g3b_err_coarse, 1e-12)
    comp_min = 100.0 if smoke else 500.0

    g3_checks: Dict[str, bool] = {
        "g3a_living_fault_severs_and_decoy_heals": bool(
            max(r["fault_K_ratio"] for r in g3a_rows) <= 0.02
            and min(r["decoy_K_ratio"] for r in g3a_rows) >= 0.90
        ),
        "g3a_noise_free_schur_and_rigid_parity": bool(
            all(r["nf_zoom_schur"] == 1 for r in g3a_rows)
            and all(r["nf_zoom_rigid"] == 1 for r in g3a_rows)
        ),
        "g3a_fixed_abs_noise_schur_recovers": bool(
            g3a_abs_s >= 0.90 and float(np.mean([r["l1_mc_abs_schur"] for r in g3a_rows])) >= 0.95
        ),
        "g3a_fixed_rel_noise_schur_recovers": bool(
            g3a_rel_s >= 0.90 and float(np.mean([r["l1_mc_rel_schur"] for r in g3a_rows])) >= 0.95
        ),
        "g3a_fixed_abs_noise_rigid_and_fourier_fail": bool(g3a_abs_r <= 0.35 and g3a_abs_f <= 0.35),
        "g3a_fixed_rel_noise_rigid_and_fourier_fail": bool(g3a_rel_r <= 0.35 and g3a_rel_f <= 0.35),
        "g3a_holm_fixed_abs_schur_beats_controls": bool(
            g3_holm["abs_schur_gt_rigid"]["p_holm"] < p_cut_g3
            and g3_holm["abs_schur_gt_fourier"]["p_holm"] < p_cut_g3
        ),
        "g3a_holm_fixed_rel_schur_beats_controls": bool(
            g3_holm["rel_schur_gt_rigid"]["p_holm"] < p_cut_g3
            and g3_holm["rel_schur_gt_fourier"]["p_holm"] < p_cut_g3
        ),
        "g3b_2d_dtn_schur_preserves_lambda1": bool(g3b_err_zoomed <= 0.01 and g3b_err_coarse <= 0.15),
        "g3b_2d_dtn_coarse_schur_beats_coarse_rigid_by_1000x": bool(g3b_impr_coarse >= 1000.0),
    }

    # ------------------------------------------------------------------
    # Gate 4 (10 empirical checks; closed-form alpha_inv_L2 moved to structural_invariants)
    # ------------------------------------------------------------------
    g4a_rows = [r for r in world_rows if r["gate"] == "G4A"]
    g4b_rows = [r for r in world_rows if r["gate"] == "G4B"]

    ells = sorted({int(r["ell"]) for r in g4a_rows})
    g4a_by_ell: Dict[str, Any] = {}
    gain_ell_means = []
    for ell in ells:
        rs = [r for r in g4a_rows if int(r["ell"]) == ell]
        sm = float(np.mean([r["abs_schur"] for r in rs]))
        rm = float(np.mean([r["abs_rigid"] for r in rs]))
        gm = float(np.mean([r["gain"] for r in rs]))
        gain_ell_means.append(gm)
        g4a_by_ell[str(ell)] = {
            "n": len(rs),
            "slit_K_max": float(np.max([r["slit_K_ratio"] for r in rs])),
            "abs_schur_mean": sm,
            "abs_rigid_mean": rm,
            "gain_mean": gm,
            "gain_over_ell_mean": float(gm / ell),
        }

    fit_ells = [e for e in ells if e <= (16 if smoke else 32)]
    lx = np.log(np.array(fit_ells, dtype=np.float64))
    ly_s = np.log(np.array([g4a_by_ell[str(e)]["abs_schur_mean"] for e in fit_ells], dtype=np.float64))
    ly_r = np.log(np.array([g4a_by_ell[str(e)]["abs_rigid_mean"] for e in fit_ells], dtype=np.float64))
    slope_schur = float(np.polyfit(lx, ly_s, 1)[0])
    slope_rigid = float(np.polyfit(lx, ly_r, 1)[0])
    dipole_ells = [8, 16] if smoke else [16, 32]
    dipole_coeffs = [g4a_by_ell[str(e)]["gain_over_ell_mean"] for e in dipole_ells]
    gain_max_cut = 15.0 if smoke else 30.0

    g4b_Ls = sorted({int(r["L"]) for r in g4b_rows})
    u_keys_all = [f"u_{str(u).replace('.', 'p')}" for u in G4B_U_GRID]
    u_keys_int = [f"u_{str(u).replace('.', 'p')}" for u in G4B_INTERIOR_U]
    bare_keys = ["bare_0", "bare_1", "bare_2"]

    scaled_all_by_L: Dict[int, List[float]] = {}
    scaled_int_by_L: Dict[int, List[float]] = {}
    bare_by_L: Dict[int, List[float]] = {}
    for L in g4b_Ls:
        rs = [r for r in g4b_rows if int(r["L"]) == L]
        scaled_all_by_L[L] = [float(np.mean([r[k] for r in rs])) for k in u_keys_all]
        scaled_int_by_L[L] = [float(np.mean([r[k] for r in rs])) for k in u_keys_int]
        bare_by_L[L] = [float(np.mean([r[k] for r in rs])) for k in bare_keys]

    rmse_scaled_all = _rms_curve_spread(scaled_all_by_L)
    rmse_scaled_int = _rms_curve_spread(scaled_int_by_L)
    rmse_bare = _rms_curve_spread(bare_by_L)
    collapse_gain = rmse_bare / max(rmse_scaled_int, 1e-12)

    mean_drop_u05 = float(np.mean([r["u_0p5"] for r in g4b_rows]))
    mean_drop_u60 = float(np.mean([r["u_6p0"] for r in g4b_rows]))
    mean_drop_a99 = float(np.mean([r["drop_alpha_0p99"] for r in g4b_rows]))
    min_drop_a99 = float(np.min([r["drop_alpha_0p99"] for r in g4b_rows]))

    Lb_min, Lb_max = g4b_Ls[0], g4b_Ls[-1]
    a_u6_min = float(np.mean([r["alpha_u_6p0"] for r in g4b_rows if int(r["L"]) == Lb_min]))
    a_u6_max = float(np.mean([r["alpha_u_6p0"] for r in g4b_rows if int(r["L"]) == Lb_max]))
    inv_L2_bound = (6.0 ** 2) / (2.0 * float(Lb_max ** 2))
    alpha_shrink_ratio = a_u6_min / max(a_u6_max, 1e-15)
    expected_L2_ratio = float(Lb_max ** 2) / float(Lb_min ** 2)

    scram_collapse_mean = float(np.mean([r["scram_collapse_ratio"] for r in g3a_rows]))
    scram_noisy_hit_mean = float(np.mean([r["scram_noisy_l1_hit"] for r in g3a_rows]))
    scram_sign = exact_sign_test_greater([r["l1_schur_fault"] for r in g3a_rows], [r["scram_max_schur"] for r in g3a_rows])

    g4_checks: Dict[str, bool] = {
        "g4a_emergent_slits_sever_from_full_Kstar": bool(max(r["slit_K_ratio"] for r in g4a_rows) <= 0.03),
        "g4a_gain_strictly_monotone_with_ell": bool(
            all(gain_ell_means[i + 1] > gain_ell_means[i] for i in range(len(gain_ell_means) - 1))
        ),
        "g4a_schur_dipole_superlinear_slope": bool(slope_schur >= 1.75 and 0.95 <= slope_rigid <= 1.05),
        "g4a_conformal_pi_over_4_dipole_coeff": bool(all(0.65 <= c <= 1.00 for c in dipole_coeffs)),
        "g4a_large_slit_gain_exceeds_threshold": bool(gain_ell_means[-1] >= gain_max_cut),
        "g4b_2d_weyl_screening_collapse_rmse": bool(rmse_scaled_all <= 0.035 and rmse_scaled_int <= 0.035),
        "g4b_2d_weyl_collapse_gain_over_bare": bool(collapse_gain >= 4.0),
        "g4b_2d_weyl_signal_collapses_at_u6": bool(mean_drop_u60 <= 0.08 and mean_drop_u05 >= 0.90),
        "g4b_2d_weyl_nonvacuous_collapse_at_alpha99": bool(mean_drop_a99 <= 0.01 and min_drop_a99 > 0.0),
        "g4b_scrambled_layout_destroys_2d_schur_signal": bool(
            scram_collapse_mean >= (10.0 if smoke else 30.0)
            and scram_noisy_hit_mean <= 0.25
            and scram_sign["p_raw"] < (0.01 if smoke else 0.001)
        ),
    }

    # ------------------------------------------------------------------
    # Logged Structural & Algebraic Invariants (10 items, NOT scored in the 40 empirical checks)
    # ------------------------------------------------------------------
    structural_invariants: Dict[str, bool] = {
        "inv_thm3_gradient_gauge_zero_curl": bool(spot["thm3_err"] <= tol_law),
        "inv_thm4_2d_conformal_scale_identity": bool(spot["thm4_err"] <= tol_law),
        "inv_thm6_2d_vs_1d_noise_unit_identity": bool(spot["thm6_err"] <= tol_law),
        "inv_thm7_slit_dipole_quotient_identity": bool(spot["thm7_err"] <= tol_law),
        "inv_thm8_scalar_ranking_inversion_identity": bool(spot["thm8_err"] == 0.0),
        "inv_g2_frozen_design_control_decoy_ranked_higher": bool(frozen_auroc_all <= 0.05),
        "inv_g3a_decoy_gradient_gauge_zero_curl": bool(max(r["max_decoy_curl"] for r in g3a_rows) <= 1e-13),
        "inv_g3a_frozen_design_control_captures_decoy": bool(
            float(np.mean([r["frozen_hit_fault"] for r in g3a_rows])) <= 0.05
            and float(np.mean([r["frozen_hit_decoy"] for r in g3a_rows])) >= 0.95
        ),
        "inv_g3a_tile_solve_ratio": bool(min(r["compression_ratio"] for r in g3a_rows) >= comp_min),
        "inv_g4b_closed_form_alpha_inv_L2_bound": bool(
            a_u6_max <= inv_L2_bound + 1e-15 and alpha_shrink_ratio >= 0.95 * expected_L2_ratio
        ),
    }
    if not all(structural_invariants.values()):
        bad_inv = [k for k, v in structural_invariants.items() if not v]
        raise RuntimeError(f"Structural invariant violation: {bad_inv}")

    gates = {
        "Gate1": {
            "pass": all(g1_checks.values()),
            "passed": sum(g1_checks.values()),
            "total": len(g1_checks),
            "checks": g1_checks,
            "spot_checks": spot,
            "ode_rows": ode_rows,
        },
        "Gate2": {
            "pass": all(g2_checks.values()),
            "passed": sum(g2_checks.values()),
            "total": len(g2_checks),
            "checks": g2_checks,
            "by_L": g2_metrics_by_L,
            "frozen_auroc_all": frozen_auroc_all,
            "holm_tests": g2_holm,
        },
        "Gate3": {
            "pass": all(g3_checks.values()),
            "passed": sum(g3_checks.values()),
            "total": len(g3_checks),
            "checks": g3_checks,
            "g3a_summary": {
                "n_worlds": len(g3a_rows),
                "L": int(g3a_rows[0]["L"]),
                "ell": int(g3a_rows[0]["ell"]),
                "queries": int(g3a_rows[0]["queries"]),
                "compression_ratio": float(g3a_rows[0]["compression_ratio"]),
                "frozen_hit_fault": float(np.mean([r["frozen_hit_fault"] for r in g3a_rows])),
                "frozen_hit_decoy": float(np.mean([r["frozen_hit_decoy"] for r in g3a_rows])),
                "nf_schur": float(np.mean([r["nf_zoom_schur"] for r in g3a_rows])),
                "nf_rigid": float(np.mean([r["nf_zoom_rigid"] for r in g3a_rows])),
                "nf_fourier": float(np.mean([r["nf_zoom_fourier"] for r in g3a_rows])),
                "abs_schur": g3a_abs_s,
                "abs_rigid": g3a_abs_r,
                "abs_fourier": g3a_abs_f,
                "rel_schur": g3a_rel_s,
                "rel_rigid": g3a_rel_r,
                "rel_fourier": g3a_rel_f,
                "l1_mc_abs_schur": float(np.mean([r["l1_mc_abs_schur"] for r in g3a_rows])),
                "l1_mc_abs_rigid": float(np.mean([r["l1_mc_abs_rigid"] for r in g3a_rows])),
                "l1_mc_abs_fourier": float(np.mean([r["l1_mc_abs_fourier"] for r in g3a_rows])),
                "l1_mc_rel_schur": float(np.mean([r["l1_mc_rel_schur"] for r in g3a_rows])),
                "l1_mc_rel_rigid": float(np.mean([r["l1_mc_rel_rigid"] for r in g3a_rows])),
                "l1_mc_rel_fourier": float(np.mean([r["l1_mc_rel_fourier"] for r in g3a_rows])),
                "l1_schur_fault_mean": float(np.mean([r["l1_schur_fault"] for r in g3a_rows])),
                "l1_schur_decoy_mean": float(np.mean([r["l1_schur_decoy"] for r in g3a_rows])),
                "l1_rigid_fault_mean": float(np.mean([r["l1_rigid_fault"] for r in g3a_rows])),
                "l1_fourier_fault_mean": float(np.mean([r["l1_fourier_fault"] for r in g3a_rows])),
                "holm_tests": g3_holm,
            },
            "g3b_summary": {
                "n_worlds": len(g3b_rows),
                "L": int(g3b_rows[0]["L"]),
                "M": int(g3b_rows[0]["M"]),
                "err_schur_coarse_mean": g3b_err_coarse,
                "err_schur_zoomed_mean": g3b_err_zoomed,
                "err_rigid_mean": g3b_err_r,
                "err_rigid_zoomed_mean": g3b_err_r_zoomed,
                "improvement_ratio_coarse": g3b_impr_coarse,
            },
        },
        "Gate4": {
            "pass": all(g4_checks.values()),
            "passed": sum(g4_checks.values()),
            "total": len(g4_checks),
            "checks": g4_checks,
            "g4a_summary": {
                "by_ell": g4a_by_ell,
                "slope_schur": slope_schur,
                "slope_rigid": slope_rigid,
                "dipole_ells": dipole_ells,
                "dipole_coeffs": dipole_coeffs,
            },
            "g4b_summary": {
                "Ls": g4b_Ls,
                "scaled_all_by_L": {str(k): v for k, v in scaled_all_by_L.items()},
                "bare_by_L": {str(k): v for k, v in bare_by_L.items()},
                "rmse_scaled_all": rmse_scaled_all,
                "rmse_scaled_interior": rmse_scaled_int,
                "rmse_bare": rmse_bare,
                "collapse_gain": collapse_gain,
                "mean_drop_u05": mean_drop_u05,
                "mean_drop_u60": mean_drop_u60,
                "mean_drop_a99": mean_drop_a99,
                "min_drop_a99": min_drop_a99,
                "alpha_u6_Lmin": a_u6_min,
                "alpha_u6_Lmax": a_u6_max,
                "inv_L2_bound_Lmax": inv_L2_bound,
                "alpha_shrink_ratio": alpha_shrink_ratio,
                "scram_collapse_mean": scram_collapse_mean,
                "scram_noisy_l1_hit_mean": scram_noisy_hit_mean,
                "scram_sign_test": scram_sign,
            },
        },
    }

    gates_passed = sum(1 for g in gates.values() if g["pass"])
    checks_passed = sum(g["passed"] for g in gates.values())
    checks_total = sum(g["total"] for g in gates.values())
    return {
        "experiment": "R-J18",
        "name": "large_emergent_2d_sheet",
        "split": "DEV" if smoke else "CONFIRM",
        "overall_verdict": "PASS" if gates_passed == 4 else "FAIL",
        "gates_passed": gates_passed,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "structural_invariants_passed": sum(structural_invariants.values()),
        "structural_invariants_total": len(structural_invariants),
        "structural_invariants": structural_invariants,
        "n_worlds": len(world_rows),
        "gates": gates,
    }
