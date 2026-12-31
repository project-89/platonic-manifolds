"""Exact pre-registered gate evaluator & Holm-Bonferroni sign-test scorer for Experiment MS-5.

Recomputes every acceptance check, summary statistic, and Holm-adjusted p-value strictly
from raw per-world records (`per_world.jsonl`) and the formal Gate 1 10-theorem spot panel.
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
    g2_rows = [r for r in records if r["gate"] == "gate2_dynamic_remesh"]
    g3_rows = [r for r in records if r["gate"] == "gate3_goldilocks_plasticity"]
    g4a_rows = [r for r in records if r["gate"] == "gate4_causal_lightcone" and r["subfamily"] == "causal_return_distance"]
    g4b_rows = [r for r in records if r["gate"] == "gate4_causal_lightcone" and r["subfamily"] == "rewiring_dof_accounting"]

    # -------------------- GATE 1: 10-Theorem Spot Panel & Relative-Energy Mixed-Octree ODE --------------------
    g1_damped = [r for r in g1_rows if r["gamma"] > 0.0 or r["eta_k"] > 0.0]
    g1_ham = [r for r in g1_rows if r["gamma"] == 0.0 and r["eta_k"] == 0.0]
    g1_checks = [
        _chk("g1_spot_10_lean_theorems",
             spot["thm1_shadow_rel_err"] <= 1e-12
             and bool(spot["thm1_1step_exceed_ok"])
             and bool(spot["thm2_rel_bound_ok"])
             and spot["thm2_quarter_err"] <= 1e-15
             and bool(spot["thm3_silence_ok"])
             and bool(spot["thm4_pigeonhole_ok"])
             and spot["thm4_mom_err"] <= 1e-12
             and spot["thm4_ke_id_err"] <= 1e-12
             and bool(spot["thm4_ke_pos_ok"])
             and spot["thm5_bessel_min_margin"] > 0.0
             and bool(spot["thm5_horizon_imposs_ok"])
             and bool(spot["thm5_collapse_ok"])
             and bool(spot["thm6_window_ok"])
             and spot["thm7_shrinking_cone_err"] <= 1e-15
             and spot["thm7_8_ball_err"] <= 1e-15
             and spot["thm8_wilson_err"] <= 1e-12
             and spot["thm9_dof_id_err"] <= 1e-15
             and bool(spot["thm9_mono_ok"])
             and spot["thm10_wall_err"] <= 1e-15
             and bool(spot["thm10_bridge_ok"]),
             {"shadow_err": spot["thm1_shadow_rel_err"], "thm3_ok": spot["thm3_silence_ok"],
              "ke_id_err": spot["thm4_ke_id_err"], "bessel_margin": spot["thm5_bessel_min_margin"],
              "thm7_cone_err": spot["thm7_shrinking_cone_err"], "dof_id_err": spot["thm9_dof_id_err"],
              "thm10_ok": spot["thm10_bridge_ok"]}),
        _chk("g1_ode_damped_lyapunov_monotone",
             len(g1_damped) >= 2 and all(r["min_dL_dt4"] >= -1e-7 for r in g1_damped),
             {"min_dL_dt4": min(r["min_dL_dt4"] for r in g1_damped)}),
        _chk("g1_ode_balance_o_dt2_strict",
             all(r["rel_bal_err_dt4"] <= 1e-5 and 15.0 <= r["bal_ratio_14"] <= 17.0 for r in g1_rows),
             {"max_rel_bal_dt4": max(r["rel_bal_err_dt4"] for r in g1_rows),
              "max_bal_dt4": max(r["bal_err_dt4"] for r in g1_rows),
              "bal_ratios_14": [r["bal_ratio_14"] for r in g1_rows]}),
        _chk("g1_ode_relative_hamiltonian_bound",
             len(g1_ham) >= 2 and all(r["rel_ham_drift_dt4"] <= 1e-5 for r in g1_ham),
             {"max_rel_ham_dt4": max(r["rel_ham_drift_dt4"] for r in g1_ham),
              "rel_ham_list": [r["rel_ham_drift_dt4"] for r in g1_ham]}),
        _chk("g1_ode_rk2_and_exact_restart",
             all(0.20 <= r["rk2_ratio"] <= 0.30 and r["restart_diff"] == 0.0 for r in g1_rows),
             {"rk2_ratios": [r["rk2_ratio"] for r in g1_rows],
              "max_restart_diff": max(r["restart_diff"] for r in g1_rows)}),
    ]

    # -------------------- GATE 2: Live 4-Way Dynamic Octree Remeshing vs Matched Static Control --------------------
    g2_holm = [
        paired_sign_comparison(
            "g2_adaptive_beats_static_rms",
            [r["rms_th_adaptive"] for r in g2_rows],
            [r["rms_th_static"] for r in g2_rows],
            higher_is_better=False,
        ),
        paired_sign_comparison(
            "g2_adaptive_beats_static_final_dof",
            [r["final_dof_adaptive"] for r in g2_rows],
            [r["final_dof_static"] for r in g2_rows],
            higher_is_better=False,
        ),
    ]
    holm_adjust(g2_holm)
    g2_checks = [
        _chk("g2_exact_atomic_ledger_reconciliation",
             all(r["l0_ledger_err"] == 0 and r["l2_ledger_err"] == 0 for r in g2_rows),
             {"max_l0_err": max(abs(r["l0_ledger_err"]) for r in g2_rows),
              "max_l2_err": max(abs(r["l2_ledger_err"]) for r in g2_rows)}),
        _chk("g2_live_four_way_mesh_activity",
             all(r["splits_l2_l1"] >= 1 and r["splits_l1_l0"] >= 20
                 and r["merges_l0_l1"] >= 40 and r["merges_l1_l2"] >= 2 for r in g2_rows),
             {"min_s21": min(r["splits_l2_l1"] for r in g2_rows),
              "min_s10": min(r["splits_l1_l0"] for r in g2_rows),
              "min_m01": min(r["merges_l0_l1"] for r in g2_rows),
              "min_m12": min(r["merges_l1_l2"] for r in g2_rows)}),
        _chk("g2_merge_momentum_and_ke_dissipation",
             all(r["max_merge_mom_err"] <= 1e-13 and r["max_merge_ke_id_err"] <= 1e-13
                 and r["max_merge_delta_ke"] <= 1e-13 and r["total_merge_ke_dissipated"] > 0.0 for r in g2_rows),
             {"max_mom_err": max(r["max_merge_mom_err"] for r in g2_rows),
              "max_ke_id_err": max(r["max_merge_ke_id_err"] for r in g2_rows),
              "max_delta_ke": max(r["max_merge_delta_ke"] for r in g2_rows),
              "min_ke_diss": min(r["total_merge_ke_dissipated"] for r in g2_rows)}),
        _chk("g2_sparse_accuracy_and_wake_compression",
             all(r["rms_th_adaptive"] <= 0.020 and r["mean_dof_adaptive"] <= 0.20
                 and r["final_dof_adaptive"] <= 0.02 for r in g2_rows),
             {"max_rms_ad": max(r["rms_th_adaptive"] for r in g2_rows),
              "mean_rms_ad": float(np.mean([r["rms_th_adaptive"] for r in g2_rows])),
              "mean_rms_st": float(np.mean([r["rms_th_static"] for r in g2_rows])),
              "mean_dof_ad": float(np.mean([r["mean_dof_adaptive"] for r in g2_rows])),
              "max_final_dof": max(r["final_dof_adaptive"] for r in g2_rows)}),
        _chk("g2_holm_all_significant",
             all(t["p_holm"] < 0.05 and t["losses"] == 0 for t in g2_holm),
             {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in g2_holm}),
    ]

    # -------------------- GATE 3: Goldilocks Inverted-U Living-Plasticity Window --------------------
    g3_holm = [
        paired_sign_comparison("g3_gold_beats_slow_horizon", [r["k_gold_final"] for r in g3_rows], [r["k_slow_final"] for r in g3_rows], True),
        paired_sign_comparison("g3_gold_beats_fast_self_pinned", [r["k_gold_final"] for r in g3_rows], [r["k_fast_final"] for r in g3_rows], True),
        paired_sign_comparison("g3_gold_rebounds_above_frozen", [r["k_gold_final"] for r in g3_rows], [r["k_frozen_final"] for r in g3_rows], True),
        paired_sign_comparison("g3_gold_beats_fault", [r["k_gold_final"] for r in g3_rows], [r["k_fault_final"] for r in g3_rows], True),
    ]
    holm_adjust(g3_holm)
    g3_checks = [
        _chk("g3_exact_seam_mismatch_and_holonomy",
             all(r["max_seam_mismatch_err"] <= 1e-13 and r["max_seam_init_cos"] < 0.0
                 and r["ramp_plaquette_holonomy"] <= 1e-13 and r["ramp_global_wilson"] <= 1e-13
                 and r["fault_plaquette_holonomy"] >= 1.80 for r in g3_rows),
             {"max_seam_err": max(r["max_seam_mismatch_err"] for r in g3_rows),
              "max_cos": max(r["max_seam_init_cos"] for r in g3_rows),
              "min_fault_hol": min(r["fault_plaquette_holonomy"] for r in g3_rows)}),
        _chk("g3_inverted_u_three_regimes",
             all(r["k_slow_min"] >= 0.44 and r["k_slow_final"] <= 0.62
                 and r["k_gold_min"] >= 0.20 and r["k_gold_final"] >= 0.72
                 and r["k_fast_final"] <= 0.05 and r["k_fault_final"] <= 0.005 for r in g3_rows),
             {"mean_slow": float(np.mean([r["k_slow_final"] for r in g3_rows])),
              "mean_gold": float(np.mean([r["k_gold_final"] for r in g3_rows])),
              "min_gold": min(r["k_gold_final"] for r in g3_rows),
              "mean_fast": float(np.mean([r["k_fast_final"] for r in g3_rows])),
              "max_fast": max(r["k_fast_final"] for r in g3_rows),
              "max_fault": max(r["k_fault_final"] for r in g3_rows)}),
        _chk("g3_goldilocks_strict_peak_per_world",
             all(r["k_gold_final"] > r["k_slow_final"] and r["k_gold_final"] > r["k_fast_final"] for r in g3_rows),
             {"min_gap_vs_slow": min(r["k_gold_final"] - r["k_slow_final"] for r in g3_rows),
              "min_gap_vs_fast": min(r["k_gold_final"] - r["k_fast_final"] for r in g3_rows)}),
        _chk("g3_holm_all_significant",
             all(t["p_holm"] < 0.05 and t["losses"] == 0 for t in g3_holm),
             {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in g3_holm}),
    ]

    # -------------------- GATE 4: Causal Light-Cone Onset Ordering (4A) & Theorem-9 Accounting (4B) --------------------
    g4_holm = [
        paired_sign_comparison("g4a_onset_d4_gt_d1", [r["onset_d4"] for r in g4a_rows], [r["onset_d1"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_onset_d8_gt_d4", [r["onset_d8"] for r in g4a_rows], [r["onset_d4"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_heal_d4_gt_d8", [r["k_d4_final"] for r in g4a_rows], [r["k_d8_final"] for r in g4a_rows], True),
        paired_sign_comparison("g4a_heal_d8_gt_flatw", [r["k_d8_final"] for r in g4a_rows], [r["k_flatw_final"] for r in g4a_rows], True),
    ]
    holm_adjust(g4_holm)
    g4_checks = [
        _chk("g4a_exact_sub_lightcone_indistinguishability",
             all(r["max_pg_holonomy"] <= 1e-13 and r["max_gauge_ball_diff"] <= 1e-15
                 and r["flatw_plaquette_holonomy"] <= 1e-13
                 and r["flatw_global_wilson_x"] >= 1.75
                 and r["max_subcone_diff_d2_to_d8"] <= 1e-15
                 and r["max_init_accel_diff_valid_ball"] <= 1e-15
                 and r["antipodal_d8_minus7_accel_diff"] > 0.1 for r in g4a_rows),
             {"max_gauge_ball_diff": max(r["max_gauge_ball_diff"] for r in g4a_rows),
              "max_subcone_diff": max(r["max_subcone_diff_d2_to_d8"] for r in g4a_rows),
              "max_accel_diff_valid_ball": max(r["max_init_accel_diff_valid_ball"] for r in g4a_rows),
              "min_antipodal_m7_accel": min(r["antipodal_d8_minus7_accel_diff"] for r in g4a_rows)}),
        _chk("g4a_causal_onset_strict_ordering",
             all(r["onset_strictly_increasing"] for r in g4a_rows),
             {"mean_onsets": [
                 float(np.mean([r[f"onset_d{d}"] for r in g4a_rows])) for d in (1, 2, 4, 6, 8)
             ]}),
        _chk("g4a_recovery_distance_strict_ordering",
             all(r["heal_strictly_decreasing"] for r in g4a_rows),
             {"mean_heals": [
                 float(np.mean([r[f"k_d{d}_final"] for r in g4a_rows])) for d in (1, 2, 4, 6, 8)
             ] + [float(np.mean([r["k_flatw_final"] for r in g4a_rows]))]}),
        _chk("g4a_holm_all_significant",
             all(t["p_holm"] < 0.05 and t["losses"] == 0 for t in g4_holm),
             {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in g4_holm}),
        _chk("g4b_thm9_accounting_and_empirical_horizon",
             len(g4b_rows) >= 4
             and all(r["max_thm9_accounting_err"] <= 1e-15 and r["monotone_nondecreasing"] for r in g4b_rows)
             and float(np.mean([r["active_dof_by_p"][0] for r in g4b_rows])) <= 0.12
             and float(np.mean([r["active_dof_by_p"][-1] for r in g4b_rows])) >= 0.90,
             {"max_thm9_err": max(r["max_thm9_accounting_err"] for r in g4b_rows),
              "mean_dof_p0": float(np.mean([r["active_dof_by_p"][0] for r in g4b_rows])),
              "mean_dof_pmax": float(np.mean([r["active_dof_by_p"][-1] for r in g4b_rows]))}),
    ]

    gates = {
        "gate1_ode": {"passed": all(c["passed"] for c in g1_checks), "checks": g1_checks, "holm_tests": []},
        "gate2_dynamic_remesh": {"passed": all(c["passed"] for c in g2_checks), "checks": g2_checks, "holm_tests": g2_holm},
        "gate3_goldilocks_plasticity": {"passed": all(c["passed"] for c in g3_checks), "checks": g3_checks, "holm_tests": g3_holm},
        "gate4_causal_lightcone": {"passed": all(c["passed"] for c in g4_checks), "checks": g4_checks, "holm_tests": g4_holm},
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
