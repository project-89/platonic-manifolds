"""Pre-registered 4-gate scoring & exact Holm-Bonferroni sign-test evaluator for Experiment MS-1."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .worlds import REWIRING_GRID


def exact_sign_test_one_sided(wins: int, losses: int) -> float:
    """Exact one-sided binomial sign-test p-value P(Bin(n_eff, 0.5) >= wins) ignoring exact ties."""
    n_eff = wins + losses
    if n_eff == 0:
        return 1.0
    tail = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1))
    return float(tail / (2.0 ** n_eff))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * float(m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_better_lower(a: Sequence[float], b: Sequence[float], tol: float = 1e-12) -> Tuple[int, int, int, float]:
    """Count (wins, losses, ties, one_sided_p) for hypothesis mean/paired a < b."""
    wins = losses = ties = 0
    for va, vb in zip(a, b):
        if va + tol < vb:
            wins += 1
        elif vb + tol < va:
            losses += 1
        else:
            ties += 1
    return wins, losses, ties, exact_sign_test_one_sided(wins, losses)


def score_experiment(
    split: str,
    spot_checks: Dict[str, float],
    ode_scales: List[Dict[str, float]],
    per_world_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """Evaluate all 4 pre-registered gates (44 checks total) directly from raw archived records."""
    is_confirm = split == "SEALED_CONFIRM"
    alpha_holm = 0.01 if is_confirm else 0.05

    g2_rows = [r for r in per_world_rows if r["gate"] == "gate2"]
    g3_rows = [r for r in per_world_rows if r["gate"] == "gate3"]
    g4_rows = [r for r in per_world_rows if r["gate"] == "gate4"]

    # ------------------------------------------------------------------
    # Gate 1: Formal First-Law Spot Checks & Autonomous Joint-Capital ODE
    # ------------------------------------------------------------------
    g1_checks = {
        "g1_kirchhoff_harmonic_lift_identities": bool(
            spot_checks["kirch_pyth_err"] <= 1e-13
            and spot_checks["rigid_excess_err"] <= 1e-13
            and spot_checks["rigid_ratio_err"] <= 1e-13
            and spot_checks["xy_strict_margin"] > 0.10
        ),
        "g1_topological_winding_and_escape": bool(
            spot_checks["winding_cons_err"] <= 1e-13
            and spot_checks["winding_escape_err"] <= 1e-13
        ),
        "g1_merge_variance_and_rotor_mse": bool(
            spot_checks["merge_var_err"] <= 1e-13
            and spot_checks["merge_mse_err"] <= 1e-13
        ),
        "g1_permutation_equivariance_and_scramble": bool(
            spot_checks["perm_energy_err"] <= 1e-12
            and spot_checks["perm_r_err"] <= 1e-13
            and spot_checks["scramble_coord_r"] <= 1e-14
            and abs(spot_checks["scramble_intr_r"] - 1.0) <= 1e-14
        ),
        "g1_clr_purification_and_subcrit_envelope": bool(
            spot_checks["k_eq_resid"] <= 1e-12
            and spot_checks["subcrit_env_ratio"] <= 1.0 + 1e-9
        ),
        "g1_sw_horizon_and_module92_bounds": bool(
            spot_checks["sw_horizon_err"] <= 1e-13
            and spot_checks["kirch_hom_err"] <= 1e-13
            and spot_checks["three_term_slack"] >= -1e-13
            and spot_checks["dwell_exact_err"] <= 1e-3
            and spot_checks["dwell_margin"] > 0.05
            and spot_checks["shadow_env_slack"] >= -1e-12
            and spot_checks["shadow_basin_slack"] > 0.05
            and spot_checks["maxwell_step_err"] <= 1e-14
            and spot_checks["maxwell_hierarchy_ratio"] > 5.0
            and spot_checks["drift_below_small_k"] < 0.0
            and spot_checks["drift_above_small_k"] > 0.0
            and spot_checks["k_eq_above"] > 0.1
        ),
        "g1_ode_three_scales_present": bool(len(ode_scales) == 3),
        "g1_ode_zero_work_and_positive_k": bool(
            all(float(o["work_auto"]) == 0.0 for o in ode_scales)
            and min(float(o["k_min"]) for o in ode_scales) > 0.0
        ),
        "g1_ode_monotone_free_capital_ascent": bool(
            min(float(o["min_df"]) for o in ode_scales) >= 0.0
        ),
        "g1_ode_energy_balance_prod_and_quarter": bool(
            max(float(o["bal_prod"]) for o in ode_scales) <= 5e-3
            and max(float(o["bal_quarter"]) for o in ode_scales) <= 5e-4
        ),
        "g1_ode_rk2_second_order_refinement": bool(
            max(float(o["refine_th"]) for o in ode_scales) <= 0.30
            and max(float(o["refine_k"]) for o in ode_scales) <= 0.30
        ),
        "g1_ode_bit_exact_restore": bool(
            max(float(o["restore_diff"]) for o in ode_scales) == 0.0
        ),
    }
    g1_pass = all(g1_checks.values())

    # ------------------------------------------------------------------
    # Gate 2: Coordinate-Scrambled Modular Physical Lattices
    # ------------------------------------------------------------------
    err_liv = [float(r["err_living"]) for r in g2_rows]
    err_crd = [float(r["err_coord"]) for r in g2_rows]
    err_frz = [float(r["err_frozen"]) for r in g2_rows]
    err_lky = [float(r["err_leaky"]) for r in g2_rows]

    w_crd, l_crd, t_crd, p_crd = paired_better_lower(err_liv, err_crd)
    w_frz, l_frz, t_frz, p_frz = paired_better_lower(err_liv, err_frz)
    w_lky, l_lky, t_lky, p_lky = paired_better_lower(err_liv, err_lky)
    p_holm_g2 = holm_adjust([p_crd, p_frz, p_lky])

    mean_adv_auroc = float(np.mean([float(r["living_adv_auroc"]) for r in g2_rows]))
    mean_liv_adv = float(np.mean([float(r["living_adv_ratio"]) for r in g2_rows]))
    mean_lky_adv = float(np.mean([float(r["leaky_adv_ratio"]) for r in g2_rows]))
    mean_frz_adv = float(np.mean([float(r["frozen_adv_ratio"]) for r in g2_rows]))
    mean_ari_liv = float(np.mean([float(r["ari_living"]) for r in g2_rows]))
    mean_ari_frz = float(np.mean([float(r["ari_frozen"]) for r in g2_rows]))
    mean_ari_lky = float(np.mean([float(r["ari_leaky"]) for r in g2_rows]))
    mean_ari_crd = float(np.mean([float(r["ari_coord"]) for r in g2_rows]))
    mean_r_liv = float(np.mean([float(r["r_living"]) for r in g2_rows]))
    mean_r_crd = float(np.mean([float(r["r_coord"]) for r in g2_rows]))
    mean_err_liv = float(np.mean(err_liv))
    mean_err_crd = float(np.mean(err_crd))
    mean_err_frz = float(np.mean(err_frz))
    mean_err_lky = float(np.mean(err_lky))

    g2_checks = {
        "g2_living_starves_adversarial_crosslinks": bool(mean_adv_auroc >= 0.98 and mean_liv_adv <= 0.08),
        "g2_living_beats_leaky_and_frozen_starvation": bool(
            mean_liv_adv < 0.25 * mean_lky_adv and mean_liv_adv < 0.15 * mean_frz_adv
        ),
        "g2_intrinsic_recovers_scrambled_domains": bool(mean_ari_liv >= 0.92 and mean_ari_crd <= 0.05),
        "g2_living_ari_beats_frozen": bool(mean_ari_liv > mean_ari_frz + 0.15),
        "g2_intrinsic_coherence_lifts_over_coord": bool(mean_r_liv >= 0.95 and mean_r_crd <= 0.65),
        "g2_living_low_slowmode_error": bool(mean_err_liv <= 0.12),
        "g2_holm_living_beats_coord_block": bool(p_holm_g2[0] <= alpha_holm and mean_err_liv < 0.45 * mean_err_crd),
        "g2_holm_living_beats_frozen_k": bool(p_holm_g2[1] <= alpha_holm and mean_err_liv < 0.70 * mean_err_frz),
        "g2_holm_living_beats_simple_leaky": bool(p_holm_g2[2] <= alpha_holm and mean_err_liv < 0.85 * mean_err_lky),
        "g2_ninefold_compression_verified": bool(all(abs(float(r["compression_ratio"]) - 9.0) <= 1e-12 for r in g2_rows)),
    }
    g2_pass = all(g2_checks.values())
    g2_metrics = {
        "n_worlds": len(g2_rows),
        "mean_living_adv_auroc": mean_adv_auroc,
        "mean_living_adv_ratio": mean_liv_adv,
        "mean_leaky_adv_ratio": mean_lky_adv,
        "mean_frozen_adv_ratio": mean_frz_adv,
        "mean_ari_living": mean_ari_liv,
        "mean_ari_frozen": mean_ari_frz,
        "mean_ari_leaky": mean_ari_lky,
        "mean_ari_coord": mean_ari_crd,
        "mean_r_living": mean_r_liv,
        "mean_r_coord": mean_r_crd,
        "mean_err_living": mean_err_liv,
        "mean_err_coord": mean_err_crd,
        "mean_err_frozen": mean_err_frz,
        "mean_err_leaky": mean_err_lky,
        "holm_vs_coord": {"wins": w_crd, "losses": l_crd, "ties": t_crd, "p_raw": p_crd, "p_holm": p_holm_g2[0]},
        "holm_vs_frozen": {"wins": w_frz, "losses": l_frz, "ties": t_frz, "p_raw": p_frz, "p_holm": p_holm_g2[1]},
        "holm_vs_leaky": {"wins": w_lky, "losses": l_lky, "ties": t_lky, "p_raw": p_lky, "p_holm": p_holm_g2[2]},
    }

    # ------------------------------------------------------------------
    # Gate 3: Live Bidirectional Moving Topological Defects & Domain Walls
    # ------------------------------------------------------------------
    v_rows = [r for r in g3_rows if r["regime"] == "vortex_pair"]
    w_rows = [r for r in g3_rows if r["regime"] == "domain_wall"]

    e_kir = [float(r["kirchhoff_living_phase_err"]) for r in g3_rows]
    e_crs = [float(r["uniform_coarse_phase_err"]) for r in g3_rows]
    e_sta = [float(r["static_mask_phase_err"]) for r in g3_rows]
    e_rig = [float(r["rigid_lift_phase_err"]) for r in g3_rows]
    sp_kir = [float(r["kirchhoff_living_mean_split_patch_err"]) for r in g3_rows]
    sp_rig_cf = [float(r["kirchhoff_living_mean_split_rigid_cf_err"]) for r in g3_rows]
    sp_rig_indep = [float(r["rigid_lift_mean_split_patch_err"]) for r in g3_rows]
    e_frz3 = [float(r["frozen_k_phase_err"]) for r in g3_rows]
    k_kir = [float(r["kirchhoff_living_k_err"]) for r in g3_rows]
    k_frz3 = [float(r["frozen_k_k_err"]) for r in g3_rows]

    w3_crs, l3_crs, t3_crs, p3_crs = paired_better_lower(e_kir, e_crs)
    w3_sta, l3_sta, t3_sta, p3_sta = paired_better_lower(e_kir, e_sta)
    w3_rig, l3_rig, t3_rig, p3_rig = paired_better_lower(sp_kir, sp_rig_cf)
    w3_frz, l3_frz, t3_frz, p3_frz = paired_better_lower(k_kir, k_frz3)
    p_holm_g3 = holm_adjust([p3_crs, p3_sta, p3_rig, p3_frz])

    min_v_travel = min(float(r["travel_dist"]) for r in v_rows)
    min_w_travel = min(float(r["travel_dist"]) for r in w_rows)
    v_wind_kir = float(np.mean([float(r["kirchhoff_living_winding_exact"]) for r in v_rows]))
    v_wind_crs = float(np.mean([float(r["uniform_coarse_winding_exact"]) for r in v_rows]))
    v_wind_sta = float(np.mean([float(r["static_mask_winding_exact"]) for r in v_rows]))
    v_core_kir = float(np.mean([float(r["kirchhoff_living_core_err"]) for r in v_rows]))
    v_core_sta = float(np.mean([float(r["static_mask_core_err"]) for r in v_rows]))
    v_core_crs = float(np.mean([float(r["uniform_coarse_core_err"]) for r in v_rows]))

    max_kir_kkt = max(float(r["kirchhoff_living_max_kkt_resid"]) for r in g3_rows)
    min_rig_kkt = min(float(r["rigid_lift_mean_kkt_resid"]) for r in g3_rows)
    mean_rig_kkt = float(np.mean([float(r["rigid_lift_mean_kkt_resid"]) for r in g3_rows]))
    min_event_kir_xy_sav = min(float(r["kirchhoff_living_min_xy_saving"]) for r in g3_rows)
    mean_kir_xy_sav = float(np.mean([float(r["kirchhoff_living_mean_xy_saving"]) for r in g3_rows]))
    max_kir_circ_rt = max(float(r["kirchhoff_living_max_circ_roundtrip_err"]) for r in g3_rows)
    mean_dof = float(np.mean([float(r["kirchhoff_living_mean_active_dof"]) for r in g3_rows]))
    max_peak_dof = max(float(r["kirchhoff_living_peak_active_dof"]) for r in g3_rows)
    min_splits = min(int(round(float(r["kirchhoff_living_n_splits"]))) for r in g3_rows)
    min_merges = min(int(round(float(r["kirchhoff_living_n_merges"]))) for r in g3_rows)
    mean_cfc = float(np.mean([float(r["kirchhoff_living_n_cfc_blocks"]) for r in g3_rows]))
    min_dwell = min(int(round(float(r["kirchhoff_living_min_dwell"]))) for r in g3_rows)
    w_wind_kir = float(np.mean([float(r["kirchhoff_living_winding_exact"]) for r in w_rows]))

    g3_checks = {
        "g3_defects_genuinely_traverse_blocks": bool(min_v_travel >= 3.5 and min_w_travel >= 3.5),
        "g3_vortex_winding_exact_preservation": bool(
            v_wind_kir >= 0.95 and w_wind_kir >= 0.95 and v_core_kir <= 1.00
        ),
        "g3_vortex_core_tracking_beats_static_and_coarse": bool(
            v_core_kir <= 1.00 and v_core_kir < 0.70 * v_core_sta and v_core_kir < 0.30 * v_core_crs
        ),
        "g3_kirchhoff_lift_eliminates_rigid_seam_shock": bool(
            max_kir_kkt <= 1e-12
            and min_rig_kkt > 0.05
            and min_event_kir_xy_sav > 0.05
            and max_kir_circ_rt <= 0.02
        ),
        "g3_holm_kirchhoff_beats_uniform_coarse": bool(
            p_holm_g3[0] <= alpha_holm and float(np.mean(e_kir)) < 0.35 * float(np.mean(e_crs))
        ),
        "g3_holm_kirchhoff_beats_static_mask": bool(
            p_holm_g3[1] <= alpha_holm and float(np.mean(e_kir)) < 0.55 * float(np.mean(e_sta))
        ),
        "g3_holm_kirchhoff_beats_rigid_lift": bool(
            p_holm_g3[2] <= alpha_holm and float(np.mean(sp_kir)) < 0.75 * float(np.mean(sp_rig_cf))
        ),
        "g3_holm_kirchhoff_beats_frozen_k_bonds": bool(
            p_holm_g3[3] <= alpha_holm
            and float(np.mean(k_kir)) < 0.50 * float(np.mean(k_frz3))
            and float(np.mean(e_kir)) <= float(np.mean(e_frz3)) + 0.02
        ),
        "g3_active_dof_genuinely_compressed": bool(mean_dof <= 0.55 and max_peak_dof <= 0.72),
        "g3_bidirectional_splits_and_merges_active": bool(min_splits >= 2 and min_merges >= 1),
        "g3_full_coarse_fine_coarse_lifecycle": bool(mean_cfc >= 1.5),
        "g3_hysteresis_zero_chatter_dwell": bool(min_dwell >= 8),
    }
    g3_pass = all(g3_checks.values())
    g3_metrics = {
        "n_worlds": len(g3_rows),
        "n_vortex": len(v_rows),
        "n_wall": len(w_rows),
        "min_vortex_travel": min_v_travel,
        "min_wall_travel": min_w_travel,
        "vortex_winding_kirchhoff": v_wind_kir,
        "vortex_winding_static": v_wind_sta,
        "vortex_winding_coarse": v_wind_crs,
        "wall_winding_kirchhoff": w_wind_kir,
        "vortex_core_err_kirchhoff": v_core_kir,
        "vortex_core_err_static": v_core_sta,
        "vortex_core_err_coarse": v_core_crs,
        "mean_phase_err_kirchhoff": float(np.mean(e_kir)),
        "mean_phase_err_rigid": float(np.mean(e_rig)),
        "mean_split_patch_err_kirchhoff": float(np.mean(sp_kir)),
        "mean_split_patch_err_rigid_cf": float(np.mean(sp_rig_cf)),
        "mean_split_patch_err_rigid_indep": float(np.mean(sp_rig_indep)),
        "mean_phase_err_static": float(np.mean(e_sta)),
        "mean_phase_err_coarse": float(np.mean(e_crs)),
        "mean_phase_err_frozen": float(np.mean(e_frz3)),
        "mean_k_err_kirchhoff": float(np.mean(k_kir)),
        "mean_k_err_frozen": float(np.mean(k_frz3)),
        "max_kirchhoff_kkt_resid": max_kir_kkt,
        "mean_rigid_kkt_resid": mean_rig_kkt,
        "min_rigid_kkt_resid": min_rig_kkt,
        "mean_kirchhoff_xy_saving": mean_kir_xy_sav,
        "min_event_kirchhoff_xy_saving": min_event_kir_xy_sav,
        "max_kirchhoff_circ_roundtrip_err": max_kir_circ_rt,
        "mean_active_dof": mean_dof,
        "max_peak_active_dof": max_peak_dof,
        "min_splits": min_splits,
        "min_merges": min_merges,
        "mean_cfc_blocks": mean_cfc,
        "min_dwell": min_dwell,
        "holm_vs_coarse": {"wins": w3_crs, "losses": l3_crs, "ties": t3_crs, "p_raw": p3_crs, "p_holm": p_holm_g3[0]},
        "holm_vs_static": {"wins": w3_sta, "losses": l3_sta, "ties": t3_sta, "p_raw": p3_sta, "p_holm": p_holm_g3[1]},
        "holm_vs_rigid": {"wins": w3_rig, "losses": l3_rig, "ties": t3_rig, "p_raw": p3_rig, "p_holm": p_holm_g3[2]},
        "holm_k_vs_frozen": {"wins": w3_frz, "losses": l3_frz, "ties": t3_frz, "p_raw": p3_frz, "p_holm": p_holm_g3[3]},
    }

    # ------------------------------------------------------------------
    # Gate 4: Universal Locality-to-Expander Phase Diagram & Self-Diagnostic
    # ------------------------------------------------------------------
    by_p_summary: Dict[str, Dict[str, float]] = {}
    for p_val in REWIRING_GRID:
        pk = f"{p_val:.2f}"
        by_p_summary[pk] = {
            "mean_disp_spatial": float(np.mean([float(r["by_p"][pk]["mean_disp_spatial"]) for r in g4_rows])),  # type: ignore[index]
            "mean_disp_intrinsic": float(np.mean([float(r["by_p"][pk]["mean_disp_intrinsic"]) for r in g4_rows])),  # type: ignore[index]
            "mean_active_spatial": float(np.mean([float(r["by_p"][pk]["active_frac_spatial"]) for r in g4_rows])),  # type: ignore[index]
            "mean_active_intrinsic": float(np.mean([float(r["by_p"][pk]["active_frac_intrinsic"]) for r in g4_rows])),  # type: ignore[index]
            "mean_err_uc": float(np.mean([float(r["by_p"][pk]["err_uniform_coarse"]) for r in g4_rows])),  # type: ignore[index]
            "mean_err_sp": float(np.mean([float(r["by_p"][pk]["err_spatial_adaptive"]) for r in g4_rows])),  # type: ignore[index]
            "mean_err_in": float(np.mean([float(r["by_p"][pk]["err_intrinsic_adaptive"]) for r in g4_rows])),  # type: ignore[index]
        }

    # Exact paired Holm-4 tests at p = 0.25 (small-world) and p = 1.00 (random expander)
    uc_25 = [float(r["by_p"]["0.25"]["err_uniform_coarse"]) for r in g4_rows]  # type: ignore[index]
    sp_25 = [float(r["by_p"]["0.25"]["err_spatial_adaptive"]) for r in g4_rows]  # type: ignore[index]
    in_25 = [float(r["by_p"]["0.25"]["err_intrinsic_adaptive"]) for r in g4_rows]  # type: ignore[index]
    uc_100 = [float(r["by_p"]["1.00"]["err_uniform_coarse"]) for r in g4_rows]  # type: ignore[index]
    sp_100 = [float(r["by_p"]["1.00"]["err_spatial_adaptive"]) for r in g4_rows]  # type: ignore[index]
    in_100 = [float(r["by_p"]["1.00"]["err_intrinsic_adaptive"]) for r in g4_rows]  # type: ignore[index]

    w4_sp25, l4_sp25, t4_sp25, p4_sp25 = paired_better_lower(sp_25, uc_25)
    w4_in25, l4_in25, t4_in25, p4_in25 = paired_better_lower(in_25, uc_25)
    w4_sp100, l4_sp100, t4_sp100, p4_sp100 = paired_better_lower(sp_100, uc_100)
    w4_in100, l4_in100, t4_in100, p4_in100 = paired_better_lower(in_100, uc_100)
    p_holm_g4 = holm_adjust([p4_sp25, p4_in25, p4_sp100, p4_in100])

    max_world_err_sp = max(float(r["by_p"][f"{p:.2f}"]["err_spatial_adaptive"]) for r in g4_rows for p in REWIRING_GRID)  # type: ignore[index]
    max_world_err_in = max(float(r["by_p"][f"{p:.2f}"]["err_intrinsic_adaptive"]) for r in g4_rows for p in REWIRING_GRID)  # type: ignore[index]
    d_curve = [by_p_summary[f"{p:.2f}"]["mean_disp_spatial"] for p in REWIRING_GRID]
    g4_checks = {
        "g4_local_regime_compressed_and_accurate": bool(
            by_p_summary["0.00"]["mean_active_spatial"] <= 0.30
            and by_p_summary["0.00"]["mean_active_intrinsic"] <= 0.30
            and by_p_summary["0.00"]["mean_err_sp"] <= 0.16
            and by_p_summary["0.00"]["mean_err_in"] <= 0.16
        ),
        "g4_dispersion_monotone_with_rewiring": bool(
            d_curve[0] < d_curve[1] < d_curve[2] < d_curve[3] < d_curve[4] < d_curve[5]
            and d_curve[5] > 4.0 * d_curve[0]
        ),
        "g4_active_frac_self_diagnoses_expander": bool(
            by_p_summary["0.00"]["mean_active_spatial"] <= 0.30
            and by_p_summary["1.00"]["mean_active_spatial"] >= 0.85
            and by_p_summary["0.00"]["mean_active_intrinsic"] <= 0.30
            and by_p_summary["1.00"]["mean_active_intrinsic"] >= 0.85
        ),
        "g4_uniform_coarse_error_explodes_on_expander": bool(
            by_p_summary["1.00"]["mean_err_uc"] > 2.5 * by_p_summary["0.00"]["mean_err_uc"]
            and by_p_summary["1.00"]["mean_err_uc"] >= 0.35
        ),
        "g4_zero_silent_failure_spatial_adaptive": bool(
            max(by_p_summary[f"{p:.2f}"]["mean_err_sp"] for p in REWIRING_GRID) <= 0.16
            and max_world_err_sp <= 0.22
        ),
        "g4_zero_silent_failure_intrinsic_adaptive": bool(
            max(by_p_summary[f"{p:.2f}"]["mean_err_in"] for p in REWIRING_GRID) <= 0.16
            and max_world_err_in <= 0.22
        ),
        "g4_small_world_compression_preserved": bool(
            by_p_summary["0.25"]["mean_active_spatial"] <= 0.70
            and by_p_summary["0.25"]["mean_err_sp"] < 0.75 * by_p_summary["0.25"]["mean_err_uc"]
            and by_p_summary["0.25"]["mean_active_intrinsic"] <= 0.70
            and by_p_summary["0.25"]["mean_err_in"] < 0.75 * by_p_summary["0.25"]["mean_err_uc"]
        ),
        "g4_holm_spatial_beats_uniform_coarse_p25": bool(p_holm_g4[0] <= alpha_holm),
        "g4_holm_intrinsic_beats_uniform_coarse_p25": bool(p_holm_g4[1] <= alpha_holm),
        "g4_holm_adaptive_beats_uniform_coarse_p100": bool(
            p_holm_g4[2] <= alpha_holm and p_holm_g4[3] <= alpha_holm
        ),
    }
    g4_pass = all(g4_checks.values())
    g4_metrics = {
        "n_worlds": len(g4_rows),
        "max_world_err_sp": max_world_err_sp,
        "max_world_err_in": max_world_err_in,
        "by_p": by_p_summary,
        "holm_sp_vs_uc_p25": {"wins": w4_sp25, "losses": l4_sp25, "ties": t4_sp25, "p_raw": p4_sp25, "p_holm": p_holm_g4[0]},
        "holm_in_vs_uc_p25": {"wins": w4_in25, "losses": l4_in25, "ties": t4_in25, "p_raw": p4_in25, "p_holm": p_holm_g4[1]},
        "holm_sp_vs_uc_p100": {"wins": w4_sp100, "losses": l4_sp100, "ties": t4_sp100, "p_raw": p4_sp100, "p_holm": p_holm_g4[2]},
        "holm_in_vs_uc_p100": {"wins": w4_in100, "losses": l4_in100, "ties": t4_in100, "p_raw": p4_in100, "p_holm": p_holm_g4[3]},
    }

    gates = {
        "gate1_spot_checks_and_autonomous_ode": {
            "pass": g1_pass,
            "checks": g1_checks,
            "spot_checks": spot_checks,
            "ode_scales": ode_scales,
        },
        "gate2_coordinate_scrambled_intrinsic_organogenesis": {
            "pass": g2_pass,
            "checks": g2_checks,
            "metrics": g2_metrics,
        },
        "gate3_bidirectional_moving_defects_and_walls": {
            "pass": g3_pass,
            "checks": g3_checks,
            "metrics": g3_metrics,
        },
        "gate4_locality_to_expander_self_diagnostic": {
            "pass": g4_pass,
            "checks": g4_checks,
            "metrics": g4_metrics,
        },
    }

    all_checks = [v for g in gates.values() for v in g["checks"].values()]  # type: ignore[union-attr]
    checks_passed = sum(1 for v in all_checks if v)
    checks_total = len(all_checks)
    gates_passed = sum(1 for g in gates.values() if g["pass"])
    verdict = "PASS" if gates_passed == len(gates) else "FAIL"

    return {
        "experiment": "MS-1",
        "slug": "adaptive_scale_handoff",
        "split": split,
        "verdict": verdict,
        "gates_passed": gates_passed,
        "gates_total": len(gates),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "evaluation_accounting": {
            "gate1_spot_panel": 1,
            "gate1_ode_scales": len(ode_scales),
            "gate2_worlds": len(g2_rows),
            "gate3_worlds": len(g3_rows),
            "gate4_worlds": len(g4_rows),
            "total": 1 + len(ode_scales) + len(per_world_rows),
        },
        "gates": gates,
    }
