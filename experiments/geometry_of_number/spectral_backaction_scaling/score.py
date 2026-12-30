"""Pre-registered deterministic verifier & summary scorer for Experiment R-J15."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from worlds import ACTIVE_RAMP_INDICES, LAM_GRID


def deterministic_bank_gt(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    min_wins: int,
    min_mean_diff: float,
) -> Dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diffs = a - b
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)
    mean_diff = float(np.mean(diffs))
    passed = bool((wins >= min_wins) and (mean_diff >= min_mean_diff))
    return {
        "n": int(len(diffs)),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_diff,
        "median_diff": float(np.median(diffs)),
        "min_wins_required": int(min_wins),
        "min_mean_diff_required": float(min_mean_diff),
        "pass": passed,
    }


def compute_collapse_rmse(oct_curves: List[np.ndarray], indices: Sequence[int]) -> float:
    """Exact cross-octave curve-collapse RMSE matching Theorem 6 (sqrt(collapseVar))."""
    sub = np.stack([c[list(indices)] for c in oct_curves], axis=0)  # shape (3, G)
    mean_curve = np.mean(sub, axis=0, keepdims=True)
    return float(np.sqrt(np.mean((sub - mean_curve) ** 2)))


def fit_empirical_exponent(oct_q_means: List[float], oct_bare_curves: List[np.ndarray], q_mid_anchor: float) -> Dict[str, Any]:
    """Interpolate half-crossover flux Phi_half(o) per octave on each octave's baseline-normalized bare curve."""
    bare_grid = np.array([lam / np.sqrt(q_mid_anchor) for lam in LAM_GRID], dtype=np.float64)
    phi_halves: List[float] = []
    for c in oct_bare_curves:
        span = max(float(c[-1] - c[0]), 1e-6)
        norm_c = (c - c[0]) / span
        found = None
        for i in range(len(norm_c) - 1):
            if norm_c[i] <= 0.5 <= norm_c[i + 1] and norm_c[i + 1] > norm_c[i] + 1e-12:
                frac = (0.5 - norm_c[i]) / (norm_c[i + 1] - norm_c[i])
                found = float(bare_grid[i] + frac * (bare_grid[i + 1] - bare_grid[i]))
                break
        if found is None:
            idx = int(np.argmin(np.abs(norm_c[1:] - 0.5))) + 1
            found = float(bare_grid[idx])
        phi_halves.append(max(found, 1e-9))

    log_q = np.log(np.array(oct_q_means, dtype=np.float64))
    log_p = np.log(np.array(phi_halves, dtype=np.float64))
    slope, intercept = np.polyfit(log_q, log_p, 1)
    return {
        "oct_q_means": [float(x) for x in oct_q_means],
        "phi_halves": phi_halves,
        "alpha_hat": float(-slope),
        "log_intercept": float(intercept),
    }


def evaluate_all_gates(
    spot_checks: Dict[str, float],
    ode_rows: List[Dict[str, Any]],
    gate2_rows: List[Dict[str, Any]],
    gate3_rows: List[Dict[str, Any]],
    gate4_rows: List[Dict[str, Any]],
    smoke: bool,
) -> Dict[str, Any]:
    # --- GATE 1 (12 deterministic checks) ---
    g1_checks = {
        "g1_ortho_harmonics_and_smooth_bound": (
            spot_checks["ortho_harm_err"] <= 1e-13 and spot_checks["smooth_bound_ok"] == 1.0
        ),
        "g1_closed_loop_homeostasis_law": spot_checks["homeo_ok"] == 1.0,
        "g1_two_level_trs_critical_and_ssb": spot_checks["two_level_ssb_ok"] == 1.0,
        "g1_sff_invariance_and_bounds": (
            spot_checks["sff_inv_err"] <= 1e-13 and spot_checks["sff_bounds_ok"] == 1.0
        ),
        "g1_pandey_mehta_and_collapse_laws": (
            spot_checks["pm_inv_err"] <= 1e-13
            and spot_checks["pm_drift_ok"] == 1.0
            and spot_checks["collapse_id_ok"] == 1.0
        ),
        "g1_full_h3_symmetries_and_wigner": (
            spot_checks["full_h3_sym_err"] <= 1e-13
            and spot_checks["full_h3_trs_break"] >= 1.0
            and spot_checks["wigner_order_ok"] == 1.0
        ),
        "g1_ode_three_scales_present": len(ode_rows) == 3,
        "g1_ode_zero_work_and_norm": all(
            r["work_auto"] == 0.0 and r["norm_drift"] <= 1e-13 for r in ode_rows
        ),
        "g1_ode_positive_k_and_ascent": all(
            r["k_min"] > 0.0 and r["min_df_m"] >= 0.0 for r in ode_rows
        ),
        "g1_ode_bal_quarter_and_prod": all(
            r["bal_quarter"] <= 1e-5 and r["bal_prod"] <= 2e-4 for r in ode_rows
        ),
        "g1_ode_rk2_refinement": all(
            r["refine_ratio_k"] <= 0.30 and r["refine_ratio_psi"] <= 0.30 for r in ode_rows
        ),
        "g1_ode_bit_exact_restore": all(r["restore_diff"] == 0.0 for r in ode_rows),
    }

    # --- GATE 2 (12 deterministic scaling-collapse checks across 3 octaves & 2 potentials) ---
    q_mid_anchor = float(gate2_rows[0]["q_mid_anchor"])
    oct_q_means = [
        float(np.mean([r["prime_q"] for r in gate2_rows if r["octave"] == o]))
        for o in (1, 2, 3)
    ]

    def analyze_potential(pot_key: str) -> Dict[str, Any]:
        res_oct = [
            np.mean([r[pot_key]["rescaled_half"] for r in gate2_rows if r["octave"] == o], axis=0)
            for o in (1, 2, 3)
        ]
        bar_oct = [
            np.mean([r[pot_key]["bare_zero"] for r in gate2_rows if r["octave"] == o], axis=0)
            for o in (1, 2, 3)
        ]
        lin_oct = [
            np.mean([r[pot_key]["linear_one"] for r in gate2_rows if r["octave"] == o], axis=0)
            for o in (1, 2, 3)
        ]
        # Baseline-subtracted chiral shift curves Delta<r>_o(lam) = <r>_o(lam) - <r>_o(0)
        d_res_oct = [c - c[0] for c in res_oct]
        d_bar_oct = [c - c[0] for c in bar_oct]
        d_lin_oct = [c - c[0] for c in lin_oct]
        ramp_pos = [i for i in ACTIVE_RAMP_INDICES if i > 0]
        pooled_res = np.mean([r[pot_key]["rescaled_half"] for r in gate2_rows], axis=0)
        rmse_res = compute_collapse_rmse(d_res_oct, ramp_pos)
        rmse_bar = compute_collapse_rmse(d_bar_oct, ramp_pos)
        rmse_lin = compute_collapse_rmse(d_lin_oct, ramp_pos)
        exp_fit = fit_empirical_exponent(oct_q_means, bar_oct, q_mid_anchor)
        # Direct microscopic Pandey-Mehta exponent from <|m|A|m+1>|^2 / Delta^2 ~ q^(2 * alpha_micro)
        qs_all = np.array([r["prime_q"] for r in gate2_rows], dtype=np.float64)
        lam_p2 = np.array([r[pot_key]["micro_lambda_per_phi2"] for r in gate2_rows], dtype=np.float64)
        nn_m2 = np.array([r[pot_key]["micro_nn_mat2"] for r in gate2_rows], dtype=np.float64)
        slope_lam, _ = np.polyfit(np.log(qs_all), np.log(np.maximum(lam_p2, 1e-30)), 1)
        slope_nn, _ = np.polyfit(np.log(qs_all), np.log(np.maximum(nn_m2, 1e-30)), 1)
        return {
            "pooled_rescaled": [float(x) for x in pooled_res],
            "oct_rescaled": [[float(x) for x in c] for c in res_oct],
            "oct_bare": [[float(x) for x in c] for c in bar_oct],
            "oct_linear": [[float(x) for x in c] for c in lin_oct],
            "oct_delta_rescaled": [[float(x) for x in c] for c in d_res_oct],
            "oct_delta_bare": [[float(x) for x in c] for c in d_bar_oct],
            "oct_delta_linear": [[float(x) for x in c] for c in d_lin_oct],
            "rmse_rescaled_half": rmse_res,
            "rmse_bare_zero": rmse_bar,
            "rmse_linear_one": rmse_lin,
            "ratio_res_over_bare": float(rmse_res / max(rmse_bar, 1e-12)),
            "ratio_res_over_linear": float(rmse_res / max(rmse_lin, 1e-12)),
            "bare_mid_oct3_minus_oct1": float(d_bar_oct[2][2] - d_bar_oct[0][2]),
            "linear_mid_oct1_minus_oct3": float(d_lin_oct[0][2] - d_lin_oct[2][2]),
            "micro_nn_slope": float(slope_nn),
            "micro_lambda_slope": float(slope_lam),
            "alpha_micro": float(0.5 * slope_lam),
            "exponent_fit": exp_fit,
        }

    g2_canon = analyze_potential("canonical")
    g2_ortho = analyze_potential("ortho_smooth")

    def monotone_5pt_and_sat(curve: List[float]) -> bool:
        return bool(
            curve[0] < curve[1] < curve[2] < curve[3] < curve[4]
            and 0.575 <= curve[5] <= 0.625
        )

    ratio_cap = 1.0 if smoke else 0.75
    rmse_cap = 0.025 if smoke else 0.012
    alpha_lo, alpha_hi = (0.35, 0.65) if smoke else (0.40, 0.60)
    bare_gap_ok = (
        (g2_canon["bare_mid_oct3_minus_oct1"] > 0.0 and g2_ortho["bare_mid_oct3_minus_oct1"] > 0.0)
        if smoke
        else (g2_canon["bare_mid_oct3_minus_oct1"] >= 0.012 and g2_ortho["bare_mid_oct3_minus_oct1"] >= 0.012)
    )
    lin_gap_ok = (
        (g2_canon["linear_mid_oct1_minus_oct3"] > 0.0 and g2_ortho["linear_mid_oct1_minus_oct3"] > 0.0)
        if smoke
        else (g2_canon["linear_mid_oct1_minus_oct3"] >= 0.012 and g2_ortho["linear_mid_oct1_minus_oct3"] >= 0.012)
    )

    g2_checks = {
        "g2_canon_rescaled_monotone_ramp": monotone_5pt_and_sat(g2_canon["pooled_rescaled"]),
        "g2_ortho_rescaled_monotone_ramp": monotone_5pt_and_sat(g2_ortho["pooled_rescaled"]),
        "g2_canon_collapse_beats_bare": g2_canon["ratio_res_over_bare"] <= ratio_cap and g2_canon["rmse_rescaled_half"] < g2_canon["rmse_bare_zero"],
        "g2_canon_collapse_beats_linear": g2_canon["ratio_res_over_linear"] <= ratio_cap and g2_canon["rmse_rescaled_half"] < g2_canon["rmse_linear_one"],
        "g2_ortho_collapse_beats_bare": g2_ortho["ratio_res_over_bare"] <= ratio_cap and g2_ortho["rmse_rescaled_half"] < g2_ortho["rmse_bare_zero"],
        "g2_ortho_collapse_beats_linear": g2_ortho["ratio_res_over_linear"] <= ratio_cap and g2_ortho["rmse_rescaled_half"] < g2_ortho["rmse_linear_one"],
        "g2_canon_collapse_rmse_tight": g2_canon["rmse_rescaled_half"] <= rmse_cap,
        "g2_ortho_collapse_rmse_tight": g2_ortho["rmse_rescaled_half"] <= rmse_cap,
        "g2_bare_oct3_saturates_earlier_than_oct1": bare_gap_ok,
        "g2_linear_oct1_exceeds_oct3": lin_gap_ok,
        "g2_micro_exponent_brackets_half_canon": alpha_lo <= g2_canon["alpha_micro"] <= alpha_hi,
        "g2_micro_exponent_brackets_half_ortho": alpha_lo <= g2_ortho["alpha_micro"] <= alpha_hi,
    }

    # --- GATE 3 (11 deterministic closed-loop purification & homeostasis checks) ---
    n3 = len(gate3_rows)
    c_sh_h0_oct = [
        float(np.mean([r["c_shift_h0_only_mean"] for r in gate3_rows if r["octave"] == o]))
        for o in (1, 2, 3)
    ]
    c_sh_t0_oct = [
        float(np.mean([r["c_shift_t0_mean"] for r in gate3_rows if r["octave"] == o]))
        for o in (1, 2, 3)
    ]
    g3_homeo_bank = deterministic_bank_gt(
        [r["k_weyl_strong_mean"] for r in gate3_rows],
        [r["k_weyl_mean"] for r in gate3_rows],
        n3,
        0.18,
    )
    g3_homeo_vs_frozen_t0 = deterministic_bank_gt(
        [r["homeostasis_delta_k"] for r in gate3_rows],
        [r["frozen_t0_delta_k"] for r in gate3_rows],
        n3,
        0.15,
    )
    g3_sym_vs_melt = deterministic_bank_gt(
        [r["r_sym"] for r in gate3_rows],
        [r["r_melted"] for r in gate3_rows],
        15 if smoke else 34,
        0.10,
    )
    g3_metrics = {
        "n_clocks": n3,
        "max_k_melted": float(max(r["k_melted_max"] for r in gate3_rows)),
        "min_k_weyl": float(min(r["k_weyl_min"] for r in gate3_rows)),
        "mean_k_weyl": float(np.mean([r["k_weyl_mean"] for r in gate3_rows])),
        "max_k_shift": float(max(r["k_shift_max"] for r in gate3_rows)),
        "min_weyl_purity": float(min(r["weyl_channel_purity"] for r in gate3_rows)),
        "max_ic_conv_diff": float(max(r["ic_conv_diff"] for r in gate3_rows)),
        "mean_k_weyl_strong": float(np.mean([r["k_weyl_strong_mean"] for r in gate3_rows])),
        "mean_homeostasis_delta_k": float(np.mean([r["homeostasis_delta_k"] for r in gate3_rows])),
        "mean_frozen_t0_delta_k": float(np.mean([r["frozen_t0_delta_k"] for r in gate3_rows])),
        "max_open_loop_adapt_diff": float(max(r["open_loop_adapt_diff"] for r in gate3_rows)),
        "c_shift_h0_only_by_octave": c_sh_h0_oct,
        "c_shift_t0_live_by_octave": c_sh_t0_oct,
        "r_melted_mean": float(np.mean([r["r_melted"] for r in gate3_rows])),
        "r_sym_mean": float(np.mean([r["r_sym"] for r in gate3_rows])),
    }
    g3_checks = {
        "g3_subcritical_melting": g3_metrics["max_k_melted"] <= 1e-3,
        "g3_closed_loop_weyl_ignition": g3_metrics["min_k_weyl"] >= 1.50,
        "g3_closed_loop_shift_starvation": g3_metrics["max_k_shift"] <= (0.25 if smoke else 1e-3),
        "g3_closed_loop_weyl_purity": g3_metrics["min_weyl_purity"] >= (0.94 if smoke else 0.999),
        "g3_global_attractor_ic_independence": g3_metrics["max_ic_conv_diff"] <= (0.45 if smoke else 5e-3),
        "g3_negative_feedback_potential_homeostasis": g3_homeo_bank["pass"],
        "g3_closed_loop_homeostasis_beats_frozen_t0_drive": g3_homeo_vs_frozen_t0["pass"],
        "g3_open_loop_structural_negative_control": g3_metrics["max_open_loop_adapt_diff"] <= 1e-12,
        "g3_smooth_h0_shift_commutator_decays_across_octaves": (
            (c_sh_h0_oct[0] > c_sh_h0_oct[1] > c_sh_h0_oct[2]) if smoke
            else (c_sh_h0_oct[0] > 2.0 * c_sh_h0_oct[1] and c_sh_h0_oct[1] > 2.0 * c_sh_h0_oct[2])
        ),
        "g3_closed_loop_melted_poisson_band": 0.35 <= g3_metrics["r_melted_mean"] <= 0.43,
        "g3_closed_loop_sym_goe_band": (
            0.50 <= g3_metrics["r_sym_mean"] <= 0.56 and g3_sym_vs_melt["pass"]
        ),
    }

    # --- GATE 4 (14 deterministic closed-loop spontaneous TRS breaking & 4-diagnostic RMT checks) ---
    n4 = len(gate4_rows)
    r_melt = [r["melted"]["r_mean"] for r in gate4_rows]
    r_ring = [r["ring_1d_ascent"]["r_mean"] for r in gate4_rows]
    r_sym = [r["living_sym"]["r_mean"] for r in gate4_rows]
    r_asc = [r["living_sff_ascent"]["r_mean"] for r in gate4_rows]
    r_des = [r["r_desc"] for r in gate4_rows]
    r_fix = [r["r_fixed_chiral_ref"] for r in gate4_rows]

    p_melt = [r["melted"]["p_small_025"] for r in gate4_rows]
    p_sym = [r["living_sym"]["p_small_025"] for r in gate4_rows]
    p_asc = [r["living_sff_ascent"]["p_small_025"] for r in gate4_rows]

    s2_melt = [r["melted"]["sigma2_l3"] for r in gate4_rows]
    s2_ring = [r["ring_1d_ascent"]["sigma2_l3"] for r in gate4_rows]
    s2_sym = [r["living_sym"]["sigma2_l3"] for r in gate4_rows]
    s2_asc = [r["living_sff_ascent"]["sigma2_l3"] for r in gate4_rows]

    s_spec_sym = [r["s_spec_sym"] for r in gate4_rows]
    s_spec_asc = [r["s_spec_asc"] for r in gate4_rows]
    s_spec_des = [r["s_spec_desc"] for r in gate4_rows]

    ks_melt_pois = sum(1 for r in gate4_rows if r["melted"]["ks_class"] == "POISSON")
    ks_sym_goe = sum(1 for r in gate4_rows if r["living_sym"]["ks_class"] == "GOE")
    ks_asc_gue = sum(1 for r in gate4_rows if r["living_sff_ascent"]["ks_class"] == "GUE")

    min_unfolded = min(
        min(
            r["melted"]["min_unfolded_diff"],
            r["ring_1d_ascent"]["min_unfolded_diff"],
            r["living_sym"]["min_unfolded_diff"],
            r["living_sff_ascent"]["min_unfolded_diff"],
        )
        for r in gate4_rows
    )

    g4_bank = {
        "s_spec_asc_gt_sym": deterministic_bank_gt(s_spec_asc, s_spec_sym, n4, 0.05),
        "r_asc_gt_sym": deterministic_bank_gt(r_asc, r_sym, 16 if smoke else 34, 0.050),
        "r_asc_gt_desc": deterministic_bank_gt(r_asc, r_des, 16 if smoke else 34, 0.050),
        "r_asc_gt_ring1d": deterministic_bank_gt(r_asc, r_ring, n4, 0.15),
        "small_gap_melted_gt_sym": deterministic_bank_gt(p_melt, p_sym, 17 if smoke else 35, 0.08),
        "small_gap_sym_gt_asc": deterministic_bank_gt(p_sym, p_asc, 15 if smoke else 33, 0.02),
        "rigidity_melted_gt_sym": deterministic_bank_gt(s2_melt, s2_sym, n4, 0.80),
        "rigidity_ring1d_gt_asc": deterministic_bank_gt(s2_ring, s2_asc, 14 if smoke else 32, 0.15),
    }

    # Per-octave finite-size lift diagnostic (ASC - FIX across Octaves 1 -> 2 -> 3)
    asc_minus_fix_by_oct = [
        float(np.mean([
            r["living_sff_ascent"]["r_mean"] - r["r_fixed_chiral_ref"]
            for r in gate4_rows if r["octave"] == o
        ]))
        for o in (1, 2, 3)
    ]

    g4_metrics = {
        "n_clocks": n4,
        "max_grad_at_zero_norm": float(max(r["grad_at_zero_norm"] for r in gate4_rows)),
        "max_herm_err": float(max(r["herm_err"] for r in gate4_rows)),
        "min_weyl_purity_asc": float(min(r["weyl_purity_asc"] for r in gate4_rows)),
        "min_unfolded_diff": float(min_unfolded),
        "min_trs_break_asc": float(min(r["trs_break_asc"] for r in gate4_rows)),
        "mean_trs_break_asc": float(np.mean([r["trs_break_asc"] for r in gate4_rows])),
        "max_trs_break_desc": float(max(r["trs_break_desc"] for r in gate4_rows)),
        "mean_trs_break_desc": float(np.mean([r["trs_break_desc"] for r in gate4_rows])),
        "max_abs_r_desc_minus_sym": float(max(abs(r["r_desc"] - r["living_sym"]["r_mean"]) for r in gate4_rows)),
        "s_spec_sym_mean": float(np.mean(s_spec_sym)),
        "s_spec_asc_mean": float(np.mean(s_spec_asc)),
        "s_spec_desc_mean": float(np.mean(s_spec_des)),
        "r_melted_mean": float(np.mean(r_melt)),
        "r_ring1d_ascent_mean": float(np.mean(r_ring)),
        "r_sym_mean": float(np.mean(r_sym)),
        "r_asc_mean": float(np.mean(r_asc)),
        "r_desc_mean": float(np.mean(r_des)),
        "r_fixed_chiral_ref_mean": float(np.mean(r_fix)),
        "asc_minus_fix_by_octave": asc_minus_fix_by_oct,
        "max_ring_fro_match_err": float(max(r["ring_fro_match_err"] for r in gate4_rows)),
        "min_ring_phi_updates": int(min(r["ring_phi_updates"] for r in gate4_rows)),
        "p_small_melted_mean": float(np.mean(p_melt)),
        "p_small_sym_mean": float(np.mean(p_sym)),
        "p_small_asc_mean": float(np.mean(p_asc)),
        "ks_melted_as_poisson": int(ks_melt_pois),
        "ks_sym_as_goe": int(ks_sym_goe),
        "ks_asc_as_gue": int(ks_asc_gue),
        "sigma2_melted_mean": float(np.mean(s2_melt)),
        "sigma2_ring1d_mean": float(np.mean(s2_ring)),
        "sigma2_sym_mean": float(np.mean(s2_sym)),
        "sigma2_asc_mean": float(np.mean(s2_asc)),
    }

    g4_checks = {
        "g4_exact_trs_critical_point_at_zero": g4_metrics["max_grad_at_zero_norm"] <= 1e-12,
        "g4_joint_weyl_purification_preserved": (
            g4_metrics["min_weyl_purity_asc"] >= (0.94 if smoke else 0.999)
            and g4_metrics["max_herm_err"] <= 1e-13
            and g4_metrics["min_unfolded_diff"] > 0.0
        ),
        "g4_spontaneous_trs_breaking_vs_descent_restoration": (
            g4_metrics["min_trs_break_asc"] >= 2.0
            and g4_metrics["max_trs_break_desc"] <= 0.15
            and g4_metrics["mean_trs_break_desc"] <= 0.05
            and g4_metrics["max_abs_r_desc_minus_sym"] <= 5e-3
        ),
        "g4_sff_distinguishability_strict_ascent": g4_bank["s_spec_asc_gt_sym"]["pass"],
        "g4_ascent_r_beats_sym_and_descent": (
            g4_bank["r_asc_gt_sym"]["pass"] and g4_bank["r_asc_gt_desc"]["pass"]
        ),
        "g4_ascent_r_in_chiral_chaotic_band": (
            0.575 <= g4_metrics["r_asc_mean"] <= (0.660 if smoke else 0.640)
            and 0.500 <= g4_metrics["r_desc_mean"] <= 0.560
        ),
        "g4_ring_1d_ascent_stays_poisson": (
            g4_metrics["r_ring1d_ascent_mean"] <= 0.44
            and g4_metrics["sigma2_ring1d_mean"] >= 0.90
            and g4_metrics["max_ring_fro_match_err"] <= 1e-12
            and g4_metrics["min_ring_phi_updates"] == 38
            and g4_bank["r_asc_gt_ring1d"]["pass"]
        ),
        "g4_small_gap_repulsion_hierarchy": (
            g4_metrics["p_small_melted_mean"] >= 0.16
            and g4_metrics["p_small_sym_mean"] <= 0.075
            and g4_metrics["p_small_asc_mean"] <= 0.025
        ),
        "g4_bank_small_gap_sym_lt_melted": g4_bank["small_gap_melted_gt_sym"]["pass"],
        "g4_bank_small_gap_asc_lt_sym": g4_bank["small_gap_sym_gt_asc"]["pass"],
        "g4_ks_3x3_ensemble_classification": (
            ks_melt_pois >= (15 if smoke else 33)
            and ks_sym_goe >= (14 if smoke else 30)
            and ks_asc_gue >= (14 if smoke else 32)
        ),
        "g4_rigidity_sigma2_bands": (
            g4_metrics["sigma2_melted_mean"] >= 1.80
            and g4_metrics["sigma2_sym_mean"] <= (1.05 if smoke else 0.90)
            and g4_metrics["sigma2_asc_mean"] <= (0.85 if smoke else 0.72)
        ),
        "g4_bank_rigidity_sym_lt_melted": g4_bank["rigidity_melted_gt_sym"]["pass"],
        "g4_bank_rigidity_asc_lt_ring_and_sym": (
            g4_bank["rigidity_ring1d_gt_asc"]["pass"]
            and g4_metrics["sigma2_asc_mean"] < g4_metrics["sigma2_sym_mean"]
        ),
    }

    gates = {
        "gate1_spot_checks_and_metriplectic": {
            "pass": all(g1_checks.values()),
            "checks": g1_checks,
            "spot_checks": spot_checks,
            "ode_scales": ode_rows,
        },
        "gate2_universal_pandey_mehta_collapse": {
            "pass": all(g2_checks.values()),
            "checks": g2_checks,
            "oct_q_means": oct_q_means,
            "canonical": g2_canon,
            "ortho_smooth": g2_ortho,
        },
        "gate3_closed_loop_heisenberg_homeostasis": {
            "pass": all(g3_checks.values()),
            "checks": g3_checks,
            "metrics": g3_metrics,
            "finite_bank_comparisons": {
                "homeostasis_strong_gt_base": g3_homeo_bank,
                "homeostasis_closed_loop_gt_frozen_t0": g3_homeo_vs_frozen_t0,
                "r_sym_gt_melted": g3_sym_vs_melt,
            },
        },
        "gate4_spontaneous_trs_breaking_and_rmt": {
            "pass": all(g4_checks.values()),
            "checks": g4_checks,
            "metrics": g4_metrics,
            "finite_bank_comparisons": g4_bank,
        },
    }
    all_checks = [v for g in gates.values() for v in g["checks"].values()]
    gates_passed = sum(1 for g in gates.values() if g["pass"])
    return {
        "experiment": "R-J15",
        "slug": "spectral_backaction_scaling",
        "split": "DEV_SMOKE" if smoke else "SEALED_CONFIRM",
        "evidence_tier": (
            "PRELIMINARY / EXPLORATORY (DEV smoke)"
            if smoke
            else "PRELIMINARY / EXPLORATORY (pre-audit confirmatory archive)"
        ),
        "evaluation_accounting": {
            "gate1_spot_panel": 1,
            "gate1_seeded_ode_trajectories": len(ode_rows),
            "gate2_scaling_clocks": len(gate2_rows),
            "gate3_homeostasis_clocks": len(gate3_rows),
            "gate4_spontaneous_ssb_clocks": len(gate4_rows),
            "total": 1 + len(ode_rows) + len(gate2_rows) + len(gate3_rows) + len(gate4_rows),
        },
        "gates": gates,
        "gates_passed": int(gates_passed),
        "gates_total": 4,
        "checks_passed": int(sum(1 for x in all_checks if x)),
        "checks_total": int(len(all_checks)),
        "verdict": "PASS" if all(all_checks) else "FAIL",
    }
