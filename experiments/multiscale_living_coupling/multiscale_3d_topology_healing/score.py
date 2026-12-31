"""Exact pre-registered gate evaluator & Holm-Bonferroni sign-test scorer for Experiment MS-4B.

Recomputes every acceptance check, summary statistic, and Holm-adjusted p-value strictly
from raw per-world records (`per_world.jsonl`) and the formal Gate 1 spot panel.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List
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
    vals_a: List[float],
    vals_b: List[float],
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Paired one-sided sign comparison over matched worlds."""
    if len(vals_a) != len(vals_b):
        raise ValueError(f"Mismatched lengths in {name}")
    wins = losses = ties = 0
    for a, b in zip(vals_a, vals_b):
        diff = (a - b) if higher_is_better else (b - a)
        if diff > 1e-15:
            wins += 1
        elif diff < -1e-15:
            losses += 1
        else:
            ties += 1
    p_raw = exact_one_sided_sign_test(wins, losses)
    m_a = float(np.mean(vals_a))
    m_b = float(np.mean(vals_b))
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
    g2_rows = [r for r in records if r["gate"] == "gate2_extended_horizon"]
    g3_rows = [r for r in records if r["gate"] == "gate3_matched_topology"]
    g4a_rows = [r for r in records if r["gate"] == "gate4_self_pinning_horizon" and r["subfamily"] == "self_pinning_cohomology"]
    g4b_rows = [r for r in records if r["gate"] == "gate4_self_pinning_horizon" and r["subfamily"] == "locality_horizon"]

    # -------------------- GATE 1: Formal Spot & Autonomous 3-Axis-Gauge Mixed-Octree ODE --------------------
    g1_damped = [r for r in g1_rows if r["gamma"] > 0.0 or r["eta_k"] > 0.0]
    g1_ham = [r for r in g1_rows if r["gamma"] == 0.0 and r["eta_k"] == 0.0]
    g1_checks = [
        _chk("g1_spot_thm1_poincare_cov",
             spot["thm1_pg_plaq_err"] <= 1e-12 and spot["thm1_pg_wilson_err"] <= 1e-12 and spot["thm1_cov_energy_err"] <= 1e-10,
             {"plaq": spot["thm1_pg_plaq_err"], "wilson": spot["thm1_pg_wilson_err"], "cov": spot["thm1_cov_energy_err"]}),
        _chk("g1_spot_thm2_membrane_and_h1",
             spot["thm2_fault_hol_err"] <= 1e-12 and spot["thm2_flat_plaq_err"] <= 1e-12
             and spot["thm2_flat_wilson_err"] <= 1e-12 and spot["thm2_dirichlet_margin"] >= -1e-12,
             {"fault_hol_err": spot["thm2_fault_hol_err"], "flat_plaq": spot["thm2_flat_plaq_err"],
              "flat_wilson_err": spot["thm2_flat_wilson_err"], "dirichlet_margin": spot["thm2_dirichlet_margin"]}),
        _chk("g1_spot_thm3_4_5_7_8",
             spot["thm3_lag_id_err"] <= 1e-12 and bool(spot["thm3_cross_ok"])
             and spot["thm4_pi_id_err"] <= 1e-12 and bool(spot["thm4_signs_ok"])
             and spot["thm5_local_match_err"] == 0.0
             and spot["thm7_schur_ratio_err"] <= 1e-10 and spot["thm8_survival_wall_err"] <= 1e-15,
             {"lag_err": spot["thm3_lag_id_err"], "pi_err": spot["thm4_pi_id_err"],
              "match_err": spot["thm5_local_match_err"], "schur_err": spot["thm7_schur_ratio_err"]}),
        _chk("g1_ode_3axis_lyapunov_monotone",
             len(g1_damped) >= 2 and all(r["min_dL_dt4"] >= -1e-7 for r in g1_damped),
             {"min_dL_dt4": min(r["min_dL_dt4"] for r in g1_damped)}),
        _chk("g1_ode_3axis_balance_o_dt2",
             all(r["bal_err_dt4"] <= 1e-3 and r["bal_err_dt4"] < r["bal_err_dt1"] for r in g1_rows),
             {"max_bal_dt4": max(r["bal_err_dt4"] for r in g1_rows)}),
        _chk("g1_ode_3axis_hamiltonian_rk2_restart",
             len(g1_ham) >= 1 and all(r["ham_drift_dt4"] <= 1e-4 for r in g1_ham)
             and all(0.15 <= r["rk2_ratio"] <= 0.35 for r in g1_rows)
             and all(r["restart_diff"] == 0.0 for r in g1_rows),
             {"max_ham_drift": max(r["ham_drift_dt4"] for r in g1_ham),
              "rk2_ratios": [r["rk2_ratio"] for r in g1_rows],
              "max_restart_diff": max(r["restart_diff"] for r in g1_rows)}),
    ]

    # -------------------- GATE 2: Extended-Horizon Smooth Healing (T=8.8 -> T=16.8) --------------------
    g2_holm = [
        paired_sign_comparison("g2_decoy_extended_gt_ms4", [r["k_decoy_t_ext"] for r in g2_rows], [r["k_decoy_t_ms4"] for r in g2_rows], True),
        paired_sign_comparison("g2_decoy_heals_above_frozen", [r["k_decoy_t_ext"] for r in g2_rows], [r["k_fault_frz_final"] for r in g2_rows], True),
        paired_sign_comparison("g2_fault_tears_below_frozen", [r["k_fault_sp_final"] for r in g2_rows], [r["k_fault_frz_final"] for r in g2_rows], False),
        paired_sign_comparison("g2_sparse_schur_beats_rigid", [r["schur_drop_sp"] for r in g2_rows], [r["rigid_drop_sp"] for r in g2_rows], True),
    ]
    holm_adjust(g2_holm)
    g2_checks = [
        _chk("g2_pure_gauge_holonomy_zero",
             all(r["decoy_plaquette_holonomy"] <= 1e-13 and r["decoy_global_wilson"] <= 1e-13 for r in g2_rows)
             and all(r["fault_plaquette_holonomy"] >= 2.60 for r in g2_rows),
             {"max_decoy_plaq": max(r["decoy_plaquette_holonomy"] for r in g2_rows),
              "max_decoy_wilson": max(r["decoy_global_wilson"] for r in g2_rows),
              "min_fault_plaq": min(r["fault_plaquette_holonomy"] for r in g2_rows)}),
        _chk("g2_extended_horizon_full_healing",
             all(r["k_decoy_t_ext"] >= 0.965 and r["k_decoy_t_ext"] > r["k_decoy_t_ms4"] for r in g2_rows),
             {"min_decoy_ms4": min(r["k_decoy_t_ms4"] for r in g2_rows),
              "min_decoy_ext": min(r["k_decoy_t_ext"] for r in g2_rows),
              "mean_decoy_ext": float(np.mean([r["k_decoy_t_ext"] for r in g2_rows])),
              "min_gain": min(r["k_decoy_healing_gain"] for r in g2_rows)}),
        _chk("g2_fault_tearing_and_mid_rollout_fidelity",
             all(r["k_fault_gt_final"] <= 0.01 and r["k_fault_sp_final"] <= 0.01 for r in g2_rows)
             and all(r["fault_mid_sp_gt_diff"] <= 0.01 and r["fault_final_sp_gt_diff"] <= 0.01 for r in g2_rows),
             {"max_fault_gt": max(r["k_fault_gt_final"] for r in g2_rows),
              "max_fault_sp": max(r["k_fault_sp_final"] for r in g2_rows),
              "max_mid_diff": max(r["fault_mid_sp_gt_diff"] for r in g2_rows),
              "max_final_diff": max(r["fault_final_sp_gt_diff"] for r in g2_rows)}),
        _chk("g2_sparse_dof_capture_and_schur",
             all(r["sparse_mean_active_dof"] <= 0.08 and r["sparse_fault_l0_capture"] >= 0.999 for r in g2_rows)
             and float(np.mean([r["schur_over_rigid_sp"] for r in g2_rows])) >= 10.0,
             {"mean_dof": float(np.mean([r["sparse_mean_active_dof"] for r in g2_rows])),
              "min_capture": min(r["sparse_fault_l0_capture"] for r in g2_rows),
              "mean_schur_ratio_sp": float(np.mean([r["schur_over_rigid_sp"] for r in g2_rows]))}),
        _chk("g2_holm_all_significant",
             all(t["p_holm"] < 0.05 and t["losses"] == 0 for t in g2_holm),
             {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in g2_holm}),
    ]

    # -------------------- GATE 3: Matched-Local-Mismatch Pure-Topology Isolation --------------------
    g3_holm = [
        paired_sign_comparison("g3_thin_pg_beats_fault", [r["k_thin_gt_final"] for r in g3_rows], [r["k_fault_gt_final"] for r in g3_rows], True),
        paired_sign_comparison("g3_ramp_pg_beats_fault", [r["k_ramp_gt_final"] for r in g3_rows], [r["k_fault_gt_final"] for r in g3_rows], True),
        paired_sign_comparison("g3_thin_pg_rebounds_above_frozen", [r["k_thin_gt_final"] for r in g3_rows], [r["k_frozen_final"] for r in g3_rows], True),
        paired_sign_comparison("g3_ramp_pg_rebounds_above_frozen", [r["k_ramp_gt_final"] for r in g3_rows], [r["k_frozen_final"] for r in g3_rows], True),
    ]
    holm_adjust(g3_holm)
    g3_checks = [
        _chk("g3_exact_local_mismatch_and_topology_contract",
             all(r["max_seam_mismatch_err"] <= 1e-13 and r["init_mismatch_diff_ft"] <= 1e-13
                 and r["init_mismatch_diff_fr"] <= 1e-13 and r["max_seam_init_cos"] < 0.0 for r in g3_rows)
             and all(r["thin_pg_plaquette_holonomy"] <= 1e-13 and r["thin_pg_global_wilson"] <= 1e-13 for r in g3_rows)
             and all(r["ramp_pg_plaquette_holonomy"] <= 1e-13 and r["ramp_pg_global_wilson"] <= 1e-13 for r in g3_rows)
             and all(r["fault_plaquette_holonomy"] >= 1.60 for r in g3_rows),
             {"max_seam_err": max(r["max_seam_mismatch_err"] for r in g3_rows),
              "max_diff_ft": max(r["init_mismatch_diff_ft"] for r in g3_rows),
              "max_diff_fr": max(r["init_mismatch_diff_fr"] for r in g3_rows),
              "max_seam_cos": max(r["max_seam_init_cos"] for r in g3_rows),
              "min_fault_hol": min(r["fault_plaquette_holonomy"] for r in g3_rows)}),
        _chk("g3_shared_initial_dip_before_rebound",
             all(r["k_thin_gt_min"] < 0.48 and r["k_ramp_gt_min"] < 0.45 for r in g3_rows),
             {"max_thin_min": max(r["k_thin_gt_min"] for r in g3_rows),
              "max_ramp_min": max(r["k_ramp_gt_min"] for r in g3_rows)}),
        _chk("g3_pure_topology_tearing_vs_rebound_healing",
             all(r["k_fault_gt_final"] <= 0.015 for r in g3_rows)
             and all(r["k_thin_gt_final"] >= 0.93 for r in g3_rows)
             and all(r["k_ramp_gt_final"] >= 0.72 for r in g3_rows),
             {"max_fault": max(r["k_fault_gt_final"] for r in g3_rows),
              "min_thin": min(r["k_thin_gt_final"] for r in g3_rows),
              "mean_thin": float(np.mean([r["k_thin_gt_final"] for r in g3_rows])),
              "min_ramp": min(r["k_ramp_gt_final"] for r in g3_rows),
              "mean_ramp": float(np.mean([r["k_ramp_gt_final"] for r in g3_rows]))}),
        _chk("g3_sparse_3axis_gauge_fidelity_and_compression",
             all(r["fault_sp_gt_diff"] <= 0.015 and r["thin_sp_gt_diff"] <= 0.025 and r["thin_min_sp_gt_diff"] <= 0.025 for r in g3_rows)
             and all(r["sparse_fault_dof"] <= 0.08 and r["sparse_thin_dof"] <= 0.14 for r in g3_rows)
             and all(r["sparse_fault_capture"] >= 0.999 and r["sparse_thin_capture"] >= 0.999 for r in g3_rows),
             {"max_fault_sp_diff": max(r["fault_sp_gt_diff"] for r in g3_rows),
              "max_thin_sp_diff": max(r["thin_sp_gt_diff"] for r in g3_rows),
              "max_thin_min_sp_diff": max(r["thin_min_sp_gt_diff"] for r in g3_rows),
              "mean_fault_dof": float(np.mean([r["sparse_fault_dof"] for r in g3_rows])),
              "mean_thin_dof": float(np.mean([r["sparse_thin_dof"] for r in g3_rows]))}),
        _chk("g3_holm_all_significant",
             all(t["p_holm"] < 0.05 and t["losses"] == 0 for t in g3_holm),
             {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in g3_holm}),
    ]

    # -------------------- GATE 4: Living Transient Self-Pinning & H^1(T^3) Cohomology + Collision-Free Horizon --------------------
    g4_holm = [
        paired_sign_comparison("g4a_slow_ramp_beats_fast_ramp_t16", [r["k_ramp_slow_t16"] for r in g4a_rows], [r["k_ramp_fast_t16"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_slow_ramp_beats_fast_ramp_t28", [r["k_ramp_slow_t28"] for r in g4a_rows], [r["k_ramp_fast_t28"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_fast_thin_beats_fast_ramp_t16", [r["k_thin_fast_t16"] for r in g4a_rows], [r["k_ramp_fast_t16"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_mid_halfp_beats_flat_wilson_h1", [r["k_halfp_mid"] for r in g4a_rows], [r["k_flatw_mid"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_slow_ramp_beats_slow_fault_t28", [r["k_ramp_slow_t28"] for r in g4a_rows], [r["k_fault_slow_t28"] for r in g4a_rows], True),
    ]
    holm_adjust(g4_holm)
    g4_checks = [
        _chk("g4a_matched_time_transient_self_pinning",
             all(r["k_fault_slow_t28"] <= 0.01 for r in g4a_rows)
             and all(r["k_ramp_slow_t16"] >= 0.60 and r["k_ramp_fast_t16"] <= 0.05 for r in g4a_rows)
             and all(r["k_ramp_slow_t28"] >= 0.85 and r["k_ramp_slow_t28"] > r["k_ramp_fast_t28"] and r["k_ramp_slow_min"] < 0.45 for r in g4a_rows)
             and all(r["k_thin_fast_t16"] >= 0.90 and r["k_thin_fast_min"] < 0.25 for r in g4a_rows),
             {"max_fault_slow_t28": max(r["k_fault_slow_t28"] for r in g4a_rows),
              "min_ramp_slow_t16": min(r["k_ramp_slow_t16"] for r in g4a_rows),
              "max_ramp_fast_t16": max(r["k_ramp_fast_t16"] for r in g4a_rows),
              "min_ramp_slow_t28": min(r["k_ramp_slow_t28"] for r in g4a_rows),
              "max_ramp_fast_t28": max(r["k_ramp_fast_t28"] for r in g4a_rows),
              "min_thin_fast_t16": min(r["k_thin_fast_t16"] for r in g4a_rows)}),
        _chk("g4a_matched_force_h1_torus_cohomology_separation",
             all(r["max_seam_mismatch_err"] <= 1e-13 and r["local_rw_mismatch_diff"] <= 1e-13
                 and r["init_accel_diff_hw"] <= 1e-13
                 and r["ramp_plaquette_holonomy"] <= 1e-13 and r["ramp_global_wilson"] <= 1e-13
                 and r["halfp_plaquette_holonomy"] <= 1e-13 and r["halfp_global_wilson"] <= 1e-13
                 and r["flatw_plaquette_holonomy"] <= 1e-13 and r["flatw_global_wilson_x"] >= 1.80 for r in g4a_rows)
             and all(r["k_halfp_mid"] > r["k_flatw_mid"] and r["k_ramp_mid"] >= 0.72 and r["k_flatw_mid"] <= 0.28
                     and r["k_halfp_slow_t28"] >= 0.75 for r in g4a_rows),
             {"max_init_accel_diff_hw": max(r["init_accel_diff_hw"] for r in g4a_rows),
              "min_halfp_slow_t28": min(r["k_halfp_slow_t28"] for r in g4a_rows),
              "mean_ramp_mid": float(np.mean([r["k_ramp_mid"] for r in g4a_rows])),
              "mean_halfp_mid": float(np.mean([r["k_halfp_mid"] for r in g4a_rows])),
              "mean_flatw_mid": float(np.mean([r["k_flatw_mid"] for r in g4a_rows])),
              "max_flatw_mid": max(r["k_flatw_mid"] for r in g4a_rows)}),
        _chk("g4a_holm_all_significant",
             all(t["p_holm"] < 0.05 and t["losses"] == 0 for t in g4_holm),
             {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in g4_holm}),
        _chk("g4b_collision_free_3d_locality_horizon",
             len(g4b_rows) >= 2
             and all(r["monotone_nondecreasing"] for r in g4b_rows)
             and float(np.mean([r["active_dof_by_p"][0] for r in g4b_rows])) <= 0.12
             and float(np.mean([r["active_dof_by_p"][-1] for r in g4b_rows])) >= 0.90,
             {"mean_dof_p0": float(np.mean([r["active_dof_by_p"][0] for r in g4b_rows])),
              "mean_dof_pmax": float(np.mean([r["active_dof_by_p"][-1] for r in g4b_rows])),
              "monotone_frac": float(np.mean([1.0 if r["monotone_nondecreasing"] else 0.0 for r in g4b_rows]))}),
    ]

    gates = {
        "gate1_ode": {"passed": all(c["passed"] for c in g1_checks), "checks": g1_checks, "holm_tests": []},
        "gate2_extended_horizon": {"passed": all(c["passed"] for c in g2_checks), "checks": g2_checks, "holm_tests": g2_holm},
        "gate3_matched_topology": {"passed": all(c["passed"] for c in g3_checks), "checks": g3_checks, "holm_tests": g3_holm},
        "gate4_self_pinning_horizon": {"passed": all(c["passed"] for c in g4_checks), "checks": g4_checks, "holm_tests": g4_holm},
    }
    all_checks = [c for g in gates.values() for c in g["checks"]]
    all_holm = [t for g in gates.values() for t in g["holm_tests"]]
    n_pass = sum(1 for c in all_checks if c["passed"])
    n_gates_pass = sum(1 for g in gates.values() if g["passed"])
    verdict = "PASS" if (n_gates_pass == len(gates) and n_pass == len(all_checks)) else "FAIL"

    return {
        "verdict": verdict,
        "gates_passed": n_gates_pass,
        "gates_total": len(gates),
        "checks_passed": n_pass,
        "checks_total": len(all_checks),
        "holm_passed": sum(1 for t in all_holm if t["p_holm"] < 0.05 and t["losses"] == 0),
        "holm_total": len(all_holm),
        "spot_panel": spot,
        "gates": gates,
    }
