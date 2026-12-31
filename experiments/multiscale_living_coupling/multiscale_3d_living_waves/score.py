"""Exact pre-registered gate evaluator & Holm-Bonferroni sign-test scorer for Experiment MS-4.

Recomputes every summary statistic, ratio, and multiple-testing-adjusted p-value strictly from
raw per-world records (`per_world.jsonl`) and the formal Gate 1 spot panel.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np


def exact_one_sided_sign_test(wins: int, losses: int) -> float:
    """Exact binomial one-sided p-value P(Bin(n, 0.5) >= wins) ignoring exact ties."""
    n = wins + losses
    if n == 0:
        return 1.0
    total = 0.0
    for k in range(wins, n + 1):
        total += math.comb(n, k) * (0.5 ** n)
    return min(1.0, float(total))


def holm_adjust(tests: List[Dict[str, Any]]) -> None:
    """In-place Holm-Bonferroni step-down family-wise adjustment."""
    m = len(tests)
    if m == 0:
        return
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, tests[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        tests[idx]["p_holm"] = float(running_max)


def paired_sign_comparison(
    name: str,
    vals_good_low: List[float],
    vals_bad_high: List[float],
    higher_is_better: bool = False,
) -> Dict[str, Any]:
    """Paired one-sided sign comparison over matched worlds."""
    if len(vals_good_low) != len(vals_bad_high):
        raise ValueError(f"Mismatched lengths in {name}")
    wins = losses = ties = 0
    for a, b in zip(vals_good_low, vals_bad_high):
        diff = (a - b) if higher_is_better else (b - a)
        if diff > 1e-15:
            wins += 1
        elif diff < -1e-15:
            losses += 1
        else:
            ties += 1
    p_raw = exact_one_sided_sign_test(wins, losses)
    m_a = float(np.mean(vals_good_low))
    m_b = float(np.mean(vals_bad_high))
    ratio = (m_a / max(m_b, 1e-15)) if higher_is_better else (m_b / max(m_a, 1e-15))
    return {
        "name": name,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n_eff": wins + losses,
        "mean_primary": m_a,
        "mean_baseline": m_b,
        "ratio": float(ratio),
        "p_raw": float(p_raw),
        "p_holm": float(p_raw),
    }


def _chk(name: str, passed: bool, detail: Any) -> Dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def evaluate_suite(spot: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    g1_rows = [r for r in records if r["gate"] == "gate1_ode"]
    g2_wave = [r for r in records if r["gate"] == "gate2_uniform_3d" and r["subfamily"] == "wave3d"]
    g2_damp = [r for r in records if r["gate"] == "gate2_uniform_3d" and r["subfamily"] == "damping_crossover"]
    g3_slab = [r for r in records if r["gate"] == "gate3_het_3d" and r["subfamily"] == "oblique_slab"]
    g3_lens = [r for r in records if r["gate"] == "gate3_het_3d" and r["subfamily"] == "spherical_lens"]
    g4_seam = [r for r in records if r["gate"] == "gate4_seam_horizon" and r["subfamily"] == "seam_vs_decoy"]
    g4_hor = [r for r in records if r["gate"] == "gate4_seam_horizon" and r["subfamily"] == "locality_horizon"]

    # -------------------- GATE 1: 3D Formal Spot & Autonomous Mixed-Octree ODE --------------------
    g1_damped = [r for r in g1_rows if r["gamma"] > 0.0 or r["eta_k"] > 0.0]
    g1_ham = [r for r in g1_rows if r["gamma"] == 0.0 and r["eta_k"] == 0.0]
    g1_checks = [
        _chk("g1_spot_thm1_conductance", spot["thm1_ramp_err"] <= 1e-12 and spot["thm1_micro_err"] <= 1e-12,
             {"ramp_err": spot["thm1_ramp_err"], "micro_err": spot["thm1_micro_err"]}),
        _chk("g1_spot_thm2_octree", spot["thm2_mass_err"] == 0.0 and bool(spot["thm2_bounds_ok"]),
             {"mass_err": spot["thm2_mass_err"], "bounds_ok": spot["thm2_bounds_ok"]}),
        _chk("g1_spot_thm3_pythagorean", spot["thm3_pyth_err"] <= 1e-10 and bool(spot["thm3_strict_compound"]),
             {"pyth_err": spot["thm3_pyth_err"], "strict_compound": spot["thm3_strict_compound"]}),
        _chk("g1_spot_thm4_eqnorm_vs_scalar",
             spot["thm4_eqnorm_err"] == 0.0 and spot["thm4_scalar_err"] > 1.0 and spot["thm4_scalar_id_err"] <= 1e-12 and spot["thm4_clr_eq_err"] <= 1e-12,
             {"eqnorm_err": spot["thm4_eqnorm_err"], "scalar_err": spot["thm4_scalar_err"], "id_err": spot["thm4_scalar_id_err"]}),
        _chk("g1_spot_thm5_3d_kkt", spot["thm5_pyth_err"] <= 1e-12 and spot["thm5_mean_err"] <= 1e-13,
             {"pyth_err": spot["thm5_pyth_err"], "mean_err": spot["thm5_mean_err"]}),
        _chk("g1_spot_thm6_7_8",
             spot["thm6_nyq_err"] <= 1e-12 and spot["thm6_crit_err"] <= 1e-12 and bool(spot["thm6_order_ok"])
             and spot["thm7_fresnel_err"] <= 1e-12 and abs(spot["thm7_focus_gain_ratio"] - 4.0) <= 1e-12 and bool(spot["thm8_ok"]),
             {"nyq_err": spot["thm6_nyq_err"], "fresnel_err": spot["thm7_fresnel_err"], "thm8_ok": spot["thm8_ok"]}),
        _chk("g1_ode_lyapunov_monotone",
             len(g1_damped) >= 2 and all(r["min_dL_dt4"] >= -1e-7 for r in g1_damped),
             {"min_dL_dt4": min(r["min_dL_dt4"] for r in g1_damped)}),
        _chk("g1_ode_balance_o_dt2",
             all(r["bal_err_dt4"] <= 1e-3 and r["bal_err_dt4"] < r["bal_err_dt1"] for r in g1_rows),
             {"max_bal_dt4": max(r["bal_err_dt4"] for r in g1_rows)}),
        _chk("g1_ode_hamiltonian_and_rk2",
             len(g1_ham) >= 1 and all(r["ham_drift_dt4"] <= 1e-4 for r in g1_ham)
             and all(0.15 <= r["rk2_ratio"] <= 0.35 for r in g1_rows),
             {"max_ham_drift": max(r["ham_drift_dt4"] for r in g1_ham), "rk2_ratios": [r["rk2_ratio"] for r in g1_rows]}),
        _chk("g1_ode_deterministic_restore",
             all(r["restore_diff"] == 0.0 for r in g1_rows),
             {"max_restore_diff": max(r["restore_diff"] for r in g1_rows)}),
    ]

    # -------------------- GATE 2: Uniform 64^3 Waves + 3D Damping Crossover --------------------
    g2_holm = [
        paired_sign_comparison(
            "g2_kn_vs_rigid_erad",
            [r["modes"]["kirchhoff_3lvl_kn"]["e_rad"] for r in g2_wave],
            [r["modes"]["rigid_3lvl"]["e_rad"] for r in g2_wave],
        ),
        paired_sign_comparison(
            "g2_kn_vs_rigid_vrms",
            [r["modes"]["kirchhoff_3lvl_kn"]["v_rms"] for r in g2_wave],
            [r["modes"]["rigid_3lvl"]["v_rms"] for r in g2_wave],
        ),
        paired_sign_comparison(
            "g2_kn_vs_fullv_paradox_th",
            [r["modes"]["kirchhoff_3lvl_kn"]["th_rms"] for r in g2_wave],
            [r["modes"]["kirchhoff_3lvl_fullv"]["th_rms"] for r in g2_wave],
        ),
        paired_sign_comparison(
            "g2_3lvl_vs_2lvl_memory",
            [r["modes"]["kirchhoff_3lvl_kn"]["memory_compression_ratio"] for r in g2_wave],
            [r["modes"]["kirchhoff_2lvl_kn"]["memory_compression_ratio"] for r in g2_wave],
            higher_is_better=True,
        ),
        paired_sign_comparison(
            "g2_3lvl_vs_2lvl_work",
            [r["modes"]["kirchhoff_3lvl_kn"]["work_compression_ratio"] for r in g2_wave],
            [r["modes"]["kirchhoff_2lvl_kn"]["work_compression_ratio"] for r in g2_wave],
            higher_is_better=True,
        ),
    ]
    holm_adjust(g2_holm)
    t2 = {t["name"]: t for t in g2_holm}

    mean_dof_g2 = float(np.mean([r["modes"]["kirchhoff_3lvl_kn"]["mean_active_dof"] for r in g2_wave]))
    mean_mem_g2 = float(np.mean([r["modes"]["kirchhoff_3lvl_kn"]["memory_compression_ratio"] for r in g2_wave]))
    mean_wrk_g2 = float(np.mean([r["modes"]["kirchhoff_3lvl_kn"]["work_compression_ratio"] for r in g2_wave]))
    coarse_ratio_g2 = (
        float(np.mean([r["modes"]["coarse_l1"]["th_rms"] for r in g2_wave]))
        / max(float(np.mean([r["modes"]["kirchhoff_3lvl_kn"]["th_rms"] for r in g2_wave])), 1e-12)
    )
    max_dt_kn = max(abs(r["modes"]["kirchhoff_3lvl_kn"]["sum_split_dT_kin"]) for r in g2_wave)
    min_dt_fv = min(r["modes"]["kirchhoff_3lvl_fullv"]["sum_split_dT_kin"] for r in g2_wave)
    min_damp_in = min(r["erad_ratio_inertial"] for r in g2_damp)
    mean_damp_in = float(np.mean([r["erad_ratio_inertial"] for r in g2_damp]))
    mean_damp_ov = float(np.mean([r["erad_ratio_overdamped"] for r in g2_damp]))
    min_kin_col = min(r["kin_collapse_factor"] for r in g2_damp)

    g2_checks = [
        _chk("g2_kn_beats_rigid_erad", t2["g2_kn_vs_rigid_erad"]["ratio"] >= 1.15 and t2["g2_kn_vs_rigid_erad"]["p_holm"] < 0.05, t2["g2_kn_vs_rigid_erad"]),
        _chk("g2_kn_beats_rigid_vrms", t2["g2_kn_vs_rigid_vrms"]["ratio"] >= 1.15 and t2["g2_kn_vs_rigid_vrms"]["p_holm"] < 0.05, t2["g2_kn_vs_rigid_vrms"]),
        _chk("g2_kn_beats_fullv_paradox", t2["g2_kn_vs_fullv_paradox_th"]["p_holm"] < 0.05 and max_dt_kn <= 1e-12 and min_dt_fv > 0.5,
             {**t2["g2_kn_vs_fullv_paradox_th"], "max_dT_kn": max_dt_kn, "min_dT_fullv": min_dt_fv}),
        _chk("g2_3lvl_beats_2lvl_memory", t2["g2_3lvl_vs_2lvl_memory"]["ratio"] >= 1.35 and t2["g2_3lvl_vs_2lvl_memory"]["p_holm"] < 0.05, t2["g2_3lvl_vs_2lvl_memory"]),
        _chk("g2_3lvl_beats_2lvl_work", t2["g2_3lvl_vs_2lvl_work"]["ratio"] >= 1.35 and t2["g2_3lvl_vs_2lvl_work"]["p_holm"] < 0.05, t2["g2_3lvl_vs_2lvl_work"]),
        _chk("g2_kn_beats_coarse_l1", coarse_ratio_g2 >= 2.0, {"coarse_over_kn_th_rms": coarse_ratio_g2}),
        _chk("g2_active_dof_compressed", mean_dof_g2 <= 0.05, {"mean_active_dof": mean_dof_g2}),
        _chk("g2_zero_omission_memory", mean_mem_g2 >= 12.0, {"mean_memory_ratio": mean_mem_g2}),
        _chk("g2_work_compression", mean_wrk_g2 >= 20.0, {"mean_force_edge_ratio": mean_wrk_g2}),
        _chk("g2_damping_inertial_win", min_damp_in >= 1.50, {"min_erad_ratio_inertial": min_damp_in, "mean_inertial": mean_damp_in}),
        _chk("g2_damping_overdamped_collapse", min_kin_col >= 50.0 and mean_damp_ov < mean_damp_in,
             {"min_kin_collapse": min_kin_col, "mean_inertial": mean_damp_in, "mean_overdamped": mean_damp_ov}),
    ]

    # -------------------- GATE 3: Heterogeneous 3D Slabs (Snell/Fresnel) & Spherical Lenses --------------------
    g3a_holm = [
        paired_sign_comparison(
            "g3a_slab_kn_vs_rigid_vrms",
            [r["modes"]["kirchhoff_3lvl_kn"]["v_rms"] for r in g3_slab],
            [r["modes"]["rigid_3lvl"]["v_rms"] for r in g3_slab],
        ),
        paired_sign_comparison(
            "g3a_slab_weighted_vs_unweighted_dirichlet",
            [r["if_dirichlet_w"] for r in g3_slab],
            [r["if_dirichlet_u"] for r in g3_slab],
        ),
    ]
    holm_adjust(g3a_holm)
    t3a = {t["name"]: t for t in g3a_holm}

    g3b_holm = [
        paired_sign_comparison(
            "g3b_lens_eqnorm_vs_legacy_bond",
            [r["modes"]["kirchhoff_3lvl_eqnorm"]["act_bond_rms"] for r in g3_lens],
            [r["modes"]["kirchhoff_3lvl_legacy_scalar"]["act_bond_rms"] for r in g3_lens],
        ),
        paired_sign_comparison(
            "g3b_lens_eqnorm_vs_legacy_th",
            [r["modes"]["kirchhoff_3lvl_eqnorm"]["th_rms"] for r in g3_lens],
            [r["modes"]["kirchhoff_3lvl_legacy_scalar"]["th_rms"] for r in g3_lens],
        ),
        paired_sign_comparison(
            "g3b_lens_living_vs_frozen_matched_bond",
            [r["modes"]["kirchhoff_3lvl_eqnorm"]["act_bond_rms"] for r in g3_lens],
            [r["modes"]["frozen_matched_schedule"]["act_bond_rms"] for r in g3_lens],
        ),
    ]
    holm_adjust(g3b_holm)
    t3b = {t["name"]: t for t in g3b_holm}

    snell_bends_all = all(r["snell_kn"]["theta_trans_deg"] < r["theta_inc_deg"] - 5.0 for r in g3_slab)
    snell_err_an = float(np.mean([abs(r["snell_kn"]["theta_trans_deg"] - r["theta2_analytic_deg"]) for r in g3_slab]))
    snell_err_gt = float(np.mean([abs(r["snell_kn"]["theta_trans_deg"] - r["snell_gt"]["theta_trans_deg"]) for r in g3_slab]))
    fresnel_sep_ok = all(
        0.08 <= r["snell_gt"]["refl_frac"] <= 0.50
        and 0.50 <= r["snell_gt"]["trans_frac"] <= 0.92
        and r["snell_kn"]["px_refl"] < 0.0
        and r["snell_kn"]["px_trans"] > 0.0
        for r in g3_slab
    )
    mean_foc_gt = float(np.mean([r["focal_gain_gt"] for r in g3_lens]))
    mean_foc_eq = float(np.mean([r["focal_gain_eqnorm"] for r in g3_lens]))
    min_foc_eq = min(r["focal_gain_eqnorm"] for r in g3_lens)
    max_foc_rel_err = max(abs(r["focal_gain_eqnorm"] - r["focal_gain_gt"]) / max(r["focal_gain_gt"], 1e-12) for r in g3_lens)
    mean_bruise_eq = float(np.mean([r["bruise_eqnorm"] for r in g3_lens]))
    max_bruise_frz = max(abs(r["bruise_frozen_matched"]) for r in g3_lens)
    mean_lens_dof = float(np.mean([r["modes"]["kirchhoff_3lvl_eqnorm"]["mean_active_dof"] for r in g3_lens]))
    mean_lens_mem = float(np.mean([r["modes"]["kirchhoff_3lvl_eqnorm"]["memory_compression_ratio"] for r in g3_lens]))

    g3_checks = [
        _chk("g3a_slab_snell_refraction_law", snell_bends_all and snell_err_an <= 2.5 and snell_err_gt <= 1.0,
             {"all_bend": snell_bends_all, "mean_err_vs_analytic_deg": snell_err_an, "mean_err_vs_gt_deg": snell_err_gt}),
        _chk("g3a_slab_fresnel_separation", fresnel_sep_ok,
             {"mean_refl_gt": float(np.mean([r["snell_gt"]["refl_frac"] for r in g3_slab])),
              "mean_refl_kn": float(np.mean([r["snell_kn"]["refl_frac"] for r in g3_slab]))}),
        _chk("g3a_slab_kn_beats_rigid_vrms", t3a["g3a_slab_kn_vs_rigid_vrms"]["ratio"] >= 1.15 and t3a["g3a_slab_kn_vs_rigid_vrms"]["p_holm"] < 0.05,
             t3a["g3a_slab_kn_vs_rigid_vrms"]),
        _chk("g3a_slab_weighted_dirichlet_optimal", t3a["g3a_slab_weighted_vs_unweighted_dirichlet"]["p_holm"] < 0.05,
             t3a["g3a_slab_weighted_vs_unweighted_dirichlet"]),
        _chk("g3b_lens_3d_volumetric_focusing",
             min_foc_eq >= 2.5 and mean_foc_eq >= 3.0 and mean_foc_gt >= 3.5 and max_foc_rel_err <= 0.25
             and all(bool(r["foc_gt"]["strictly_exterior"]) and bool(r["foc_eqnorm"]["strictly_exterior"]) for r in g3_lens),
             {"mean_focal_gain_gt": mean_foc_gt, "mean_focal_gain_eqnorm": mean_foc_eq, "min_eqnorm": min_foc_eq, "max_rel_err": max_foc_rel_err}),
        _chk("g3b_lens_eqnorm_cures_legacy_scalar_bond",
             t3b["g3b_lens_eqnorm_vs_legacy_bond"]["losses"] == 0
             and t3b["g3b_lens_eqnorm_vs_legacy_bond"]["ratio"] >= 5.0
             and t3b["g3b_lens_eqnorm_vs_legacy_bond"]["p_holm"] < 0.05,
             t3b["g3b_lens_eqnorm_vs_legacy_bond"]),
        _chk("g3b_lens_eqnorm_cures_legacy_scalar_wave",
             t3b["g3b_lens_eqnorm_vs_legacy_th"]["losses"] == 0
             and t3b["g3b_lens_eqnorm_vs_legacy_th"]["ratio"] >= 1.80
             and t3b["g3b_lens_eqnorm_vs_legacy_th"]["p_holm"] < 0.05,
             t3b["g3b_lens_eqnorm_vs_legacy_th"]),
        _chk("g3b_lens_living_beats_frozen_matched_schedule",
             t3b["g3b_lens_living_vs_frozen_matched_bond"]["ratio"] >= 1.50 and t3b["g3b_lens_living_vs_frozen_matched_bond"]["p_holm"] < 0.05,
             t3b["g3b_lens_living_vs_frozen_matched_bond"]),
        _chk("g3b_lens_real_living_bruising", mean_bruise_eq >= 0.08 and max_bruise_frz <= 0.02,
             {"mean_bruise_eqnorm": mean_bruise_eq, "max_abs_bruise_frozen": max_bruise_frz}),
        _chk("g3b_lens_3d_compression", mean_lens_dof <= 0.16 and mean_lens_mem >= 4.0,
             {"mean_active_dof": mean_lens_dof, "mean_memory_ratio": mean_lens_mem}),
    ]

    # -------------------- GATE 4: 3D Frustrated Seam vs Decoy & 3D Locality Horizon --------------------
    g4_holm = [
        paired_sign_comparison(
            "g4a_decoy_heals_vs_fault_tears",
            [r["k_fault_gt_ratio"] for r in g4_seam],
            [r["k_decoy_gt_ratio"] for r in g4_seam],
        ),
        paired_sign_comparison(
            "g4a_living_tears_vs_frozen_blind",
            [r["k_fault_sp_ratio"] for r in g4_seam],
            [r["k_fault_frz_ratio"] for r in g4_seam],
        ),
        paired_sign_comparison(
            "g4a_schur_vs_rigid_conductance_drop",
            [r["schur_drop_sp"] for r in g4_seam],
            [r["rigid_drop_sp"] for r in g4_seam],
            higher_is_better=True,
        ),
    ]
    holm_adjust(g4_holm)
    t4 = {t["name"]: t for t in g4_holm}

    max_kf_gt = max(r["k_fault_gt_ratio"] for r in g4_seam)
    max_kf_sp = max(r["k_fault_sp_ratio"] for r in g4_seam)
    min_kdec = min(r["k_decoy_gt_ratio"] for r in g4_seam)
    max_sp_diff = max(r["fault_sp_gt_abs_diff"] for r in g4_seam)
    min_l0_frac = min(r["sparse_fault_l0_frac"] for r in g4_seam)
    mean_g4_dof = float(np.mean([r["sparse_mean_active_dof"] for r in g4_seam]))
    mean_schur_gain = float(np.mean([r["schur_over_rigid_sp"] for r in g4_seam]))

    max_hor_loc = max(r["dof_local"] for r in g4_hor)
    min_hor_exp = min(r["dof_expander"] for r in g4_hor)
    min_hor_jmp = min(r["dof_jump"] for r in g4_hor)
    all_hor_mono = all(bool(r["monotone_nondecreasing"]) for r in g4_hor)

    g4_checks = [
        _chk("g4a_3d_fault_tears_decoy_heals",
             max_kf_gt <= 0.05 and max_kf_sp <= 0.05 and min_kdec >= 0.95 and t4["g4a_decoy_heals_vs_fault_tears"]["p_holm"] < 0.05,
             {**t4["g4a_decoy_heals_vs_fault_tears"], "max_kf_gt": max_kf_gt, "max_kf_sp": max_kf_sp, "min_decoy": min_kdec}),
        _chk("g4a_living_vs_frozen_blind",
             t4["g4a_living_tears_vs_frozen_blind"]["p_holm"] < 0.05
             and all(0.49 <= r["k_fault_frz_ratio"] <= 0.51 for r in g4_seam)
             and all(r["k_decoy_gt_ratio"] > r["k_fault_frz_ratio"] + 0.40 for r in g4_seam),
             {**t4["g4a_living_tears_vs_frozen_blind"], "min_decoy_heal_above_frozen": min(r["k_decoy_gt_ratio"] - r["k_fault_frz_ratio"] for r in g4_seam)}),
        _chk("g4a_sparse_3lvl_tracks_fault_at_low_dof",
             max_sp_diff <= 0.02 and min_l0_frac == 1.0 and mean_g4_dof <= 0.10,
             {"max_sp_gt_diff": max_sp_diff, "min_fault_l0_frac": min_l0_frac, "mean_active_dof": mean_g4_dof}),
        _chk("g4a_schur_beats_rigid_washout",
             mean_schur_gain >= 8.0 and t4["g4a_schur_vs_rigid_conductance_drop"]["p_holm"] < 0.05,
             {**t4["g4a_schur_vs_rigid_conductance_drop"], "mean_schur_over_rigid": mean_schur_gain}),
        _chk("g4b_3d_locality_horizon_self_diagnostic",
             max_hor_loc <= 0.15 and min_hor_exp >= 0.90 and min_hor_jmp >= 0.75 and all_hor_mono,
             {"max_dof_local": max_hor_loc, "min_dof_expander": min_hor_exp, "min_jump": min_hor_jmp, "all_monotone": all_hor_mono}),
    ]

    gates = {
        "gate1_formal_and_ode": {"passed": all(c["passed"] for c in g1_checks), "checks": g1_checks},
        "gate2_uniform_3d": {"passed": all(c["passed"] for c in g2_checks), "checks": g2_checks, "holm_tests": g2_holm},
        "gate3_het_3d": {"passed": all(c["passed"] for c in g3_checks), "checks": g3_checks, "holm_tests_3a": g3a_holm, "holm_tests_3b": g3b_holm},
        "gate4_seam_horizon": {"passed": all(c["passed"] for c in g4_checks), "checks": g4_checks, "holm_tests": g4_holm},
    }
    all_checks = g1_checks + g2_checks + g3_checks + g4_checks
    gates_passed = sum(1 for g in gates.values() if g["passed"])
    checks_passed = sum(1 for c in all_checks if c["passed"])
    all_holm = g2_holm + g3a_holm + g3b_holm + g4_holm
    holm_passed = sum(1 for t in all_holm if t["p_holm"] < 0.05)

    # Exploratory honest summary note on 3D 4-transverse-face slab th_rms parity (weighted vs unweighted)
    slab_w_th = float(np.mean([r["modes"]["kirchhoff_3lvl_kn"]["th_rms"] for r in g3_slab]))
    slab_u_th = float(np.mean([r["modes"]["kirchhoff_3lvl_unweighted"]["th_rms"] for r in g3_slab]))

    return {
        "verdict": "PASS" if gates_passed == len(gates) else "FAIL",
        "gates_passed": gates_passed,
        "gates_total": len(gates),
        "checks_passed": checks_passed,
        "checks_total": len(all_checks),
        "holm_passed": holm_passed,
        "holm_total": len(all_holm),
        "spot_panel": spot,
        "exploratory_notes": {
            "g3a_slab_full_rollout_th_rms_weighted_vs_unweighted": {
                "mean_weighted_th_rms": slab_w_th,
                "mean_unweighted_th_rms": slab_u_th,
                "ratio_unw_over_wgt": slab_u_th / max(slab_w_th, 1e-12),
                "note": "In 3D, straddling cubes have 4 transverse faces; weighted KKT strictly minimizes 3D Dirichlet energy on every split (Lean Thm 5) while full-rollout th_rms on curved 3D Gaussian beams stays near parity.",
            }
        },
        "gates": gates,
    }
