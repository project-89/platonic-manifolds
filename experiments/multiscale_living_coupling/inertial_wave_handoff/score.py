"""Pre-registered 4-gate (46-check, 14-Holm-test) verdict evaluator for Experiment MS-2.

Computes exact one-sided paired sign-test p-values with Holm-Bonferroni familywise correction
within each gate family directly from raw per-world rows.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np


def exact_sign_test_one_sided(wins: int, losses: int) -> float:
    """Exact one-sided binomial sign test P(Bin(n, 0.5) >= wins) where n = wins + losses."""
    n = wins + losses
    if n <= 0:
        return 1.0
    total = 0.0
    denom = float(2 ** n)
    for k in range(wins, n + 1):
        total += math.comb(n, k) / denom
    return min(1.0, total)


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving dictionary keys."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        if val > running_max:
            running_max = val
        adj[k] = running_max
    return adj


def _paired_lt(xs: List[float], ys: List[float], tol: float = 0.0) -> Tuple[int, int, int, float]:
    """Count strict paired wins (x < y - tol), losses (x > y + tol), ties, and exact 1-sided p."""
    wins = sum(1 for x, y in zip(xs, ys) if x < y - tol)
    losses = sum(1 for x, y in zip(xs, ys) if x > y + tol)
    ties = len(xs) - wins - losses
    return wins, losses, ties, exact_sign_test_one_sided(wins, losses)


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def evaluate_all_gates(
    spot: Dict[str, Any],
    g1_rows: List[Dict[str, Any]],
    g2_rows: List[Dict[str, Any]],
    g3_rows: List[Dict[str, Any]],
    g4_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score all 4 pre-registered gates (46 strict checks + 14 Holm-Bonferroni tests)."""

    # -----------------------------------------------------------------------
    # Gate 1: Formal Spot Witnesses (All 10 Lean Laws) + Autonomous Inertial Living ODE (12 checks)
    # -----------------------------------------------------------------------
    g1_checks = {
        "g1_law1_lyap_err": bool(spot["law1_lyap_err"] <= 1e-10),
        "g1_law2_mom_and_pyth": bool(spot["law2_mom_err"] <= 1e-13 and spot["law2_pyth_err"] <= 1e-13),
        "g1_law3_bvp_ramp_recovery_3way": bool(
            spot["law3_sum_sq_err"] <= 1e-13
            and spot["law3_rec_max_err"] <= 1e-13
            and spot["law3_e_kirch_full"] <= 1e-26
            and spot["law3_hierarchy_ok"]
        ),
        "g1_law4_law5_dyn_underdamped_vs_para": bool(
            spot["law4_env_err"] <= 1e-13
            and spot["law5_para_erasure"] < 1e-12
            and abs(spot["law5_under_ratio"] - 1.0) <= 5e-2
        ),
        "g1_law6_living_bruising_vs_frozen": bool(
            spot["law6_drift_living"] < 0.0
            and spot["law6_bruising_margin"] >= -1e-15
            and abs(spot["law6_drift_frozen"]) <= 1e-15
        ),
        "g1_law7_to_law10_exact": bool(
            spot["law7_mom_balance_err"] <= 1e-14
            and spot["law8_pure_vel_defect"] > 0.0
            and spot["law9_quad_err"] <= 1e-14
            and spot["law9_xy_gap"] > 0.0
            and spot["law10_kirch_err"] <= 1e-14
            and spot["law10_maxwell_ordered"]
        ),
        "g1_ode_symp_mom_and_ham": bool(
            all(r["symp_max_mom_drift"] <= 1e-12 and r["symp_max_ham_drift"] <= 5e-3 for r in g1_rows)
        ),
        "g1_ode_2nd_order_convergence": bool(
            all(0.20 <= r["symp_refine_ratio"] <= 0.30 and 0.20 <= r["liv_refine_ratio"] <= 0.30 for r in g1_rows)
        ),
        "g1_ode_living_lyapunov_monotone": bool(
            all(r["work_auto"] == 0.0 and r["liv_min_dL"] >= -1e-12 and r["liv_dL_total"] > 0.1 for r in g1_rows)
        ),
        "g1_ode_living_k_pos_no_clamp": bool(all(r["liv_k_min"] > 0.2 for r in g1_rows)),
        "g1_ode_lyap_balance_and_f_osc": bool(
            all(
                r["liv_bal_prod"] <= 5e-3
                and r["liv_bal_quarter"] <= 0.12 * r["liv_bal_prod"]
                and r["liv_f_neg_steps"] > 0
                and r["liv_f_pos_steps"] > 0
                for r in g1_rows
            )
        ),
        "g1_ode_deterministic_restore": bool(all(r["restore_diff"] == 0.0 for r in g1_rows)),
    }
    g1_summary = {
        "passed": all(g1_checks.values()),
        "checks": g1_checks,
        "spot": spot,
        "ode_summary": {
            "max_symp_mom_drift": max(r["symp_max_mom_drift"] for r in g1_rows),
            "max_symp_ham_drift": max(r["symp_max_ham_drift"] for r in g1_rows),
            "symp_refine_ratios": [r["symp_refine_ratio"] for r in g1_rows],
            "liv_refine_ratios": [r["liv_refine_ratio"] for r in g1_rows],
            "min_liv_dL": min(r["liv_min_dL"] for r in g1_rows),
            "min_liv_k": min(r["liv_k_min"] for r in g1_rows),
            "max_bal_prod": max(r["liv_bal_prod"] for r in g1_rows),
            "max_bal_quarter": max(r["liv_bal_quarter"] for r in g1_rows),
            "min_f_neg_steps": min(r["liv_f_neg_steps"] for r in g1_rows),
            "min_f_pos_steps": min(r["liv_f_pos_steps"] for r in g1_rows),
            "max_restore_diff": max(r["restore_diff"] for r in g1_rows),
        },
    }

    # -----------------------------------------------------------------------
    # Gate 2: Operating-Regime Crossover (2A) + Isolated Pure-Damping Intervention (2B) (12 checks, 4 Holm tests)
    # -----------------------------------------------------------------------
    reg_labels = ("g0p05", "g0p20", "g1p00", "g4p00")
    g2_by_reg: Dict[str, Dict[str, Any]] = {}
    for lbl in reg_labels:
        rs = [r["regimes"][lbl] for r in g2_rows]
        g2_by_reg[lbl] = {
            "gamma": rs[0]["gamma"],
            "mean_travel": _mean([x["travel"] for x in rs]),
            "kn_winding_rate": _mean([float(x["kn_winding_ok"]) for x in rs]),
            "kn_mean_dof": _mean([x["kn_mean_dof"] for x in rs]),
            "rl_mean_dof": _mean([x["rl_mean_dof"] for x in rs]),
            "rm_mean_dof": _mean([x["rm_mean_dof"] for x in rs]),
            "split_cf_full_e": _mean([x["split_cf_full_e"] for x in rs]),
            "split_cf_kn_e": _mean([x["split_cf_kn_e"] for x in rs]),
            "split_cf_rig_e": _mean([x["split_cf_rig_e"] for x in rs]),
            "kn_max_split_kin_jump": max(x["kn_max_split_kin_jump"] for x in rs),
            "kn_mean_split_pot_jump": _mean([x["kn_mean_split_pot_jump"] for x in rs]),
            "kn_th_rms": _mean([x["kn_th_rms"] for x in rs]),
            "kf_th_rms": _mean([x["kf_th_rms"] for x in rs]),
            "rl_th_rms": _mean([x["rl_th_rms"] for x in rs]),
            "rm_th_rms": _mean([x["rm_th_rms"] for x in rs]),
            "kn_v_rms": _mean([x["kn_v_rms"] for x in rs]),
            "kf_v_rms": _mean([x["kf_v_rms"] for x in rs]),
            "rl_v_rms": _mean([x["rl_v_rms"] for x in rs]),
            "rm_v_rms": _mean([x["rm_v_rms"] for x in rs]),
            "kn_e_rad": _mean([x["kn_e_rad"] for x in rs]),
            "kf_e_rad": _mean([x["kf_e_rad"] for x in rs]),
            "rl_e_rad": _mean([x["rl_e_rad"] for x in rs]),
            "rm_e_rad": _mean([x["rm_e_rad"] for x in rs]),
            "kn_e_highk": _mean([x["kn_e_highk"] for x in rs]),
            "rl_e_highk": _mean([x["rl_e_highk"] for x in rs]),
            "rm_e_highk": _mean([x["rm_e_highk"] for x in rs]),
            "kn_e_far": _mean([x["kn_e_far"] for x in rs]),
            "rl_e_far": _mean([x["rl_e_far"] for x in rs]),
            "rm_e_far": _mean([x["rm_e_far"] for x in rs]),
            "erad_ratio_rl_over_kn": _mean([x["rl_e_rad"] for x in rs]) / max(_mean([x["kn_e_rad"] for x in rs]), 1e-12),
            "erad_ratio_rm_over_kn": _mean([x["rm_e_rad"] for x in rs]) / max(_mean([x["kn_e_rad"] for x in rs]), 1e-12),
            "ehk_ratio_rl_over_kn": _mean([x["rl_e_highk"] for x in rs]) / max(_mean([x["kn_e_highk"] for x in rs]), 1e-12),
            "v_ratio_rl_over_kn": _mean([x["rl_v_rms"] for x in rs]) / max(_mean([x["kn_v_rms"] for x in rs]), 1e-12),
            "wins_erad_kn_lt_rl": sum(1 for x in rs if x["kn_e_rad"] < x["rl_e_rad"]),
            "wins_erad_kn_lt_rm": sum(1 for x in rs if x["kn_e_rad"] < x["rm_e_rad"]),
            "wins_th_kn_lt_rl": sum(1 for x in rs if x["kn_th_rms"] < x["rl_th_rms"]),
        }

    iso_labels = ("iso_g0p02", "iso_g0p25", "iso_g2p00", "iso_g14p0")
    g2_by_iso: Dict[str, Dict[str, Any]] = {}
    for ilbl in iso_labels:
        irs = [r["isolated_damping"][ilbl] for r in g2_rows]
        g2_by_iso[ilbl] = {
            "gamma": irs[0]["gamma"],
            "min_shared_splits": min(x["shared_n_splits"] for x in irs),
            "mean_shared_splits": _mean([float(x["shared_n_splits"]) for x in irs]),
            "mean_shared_dof": _mean([x["shared_mean_dof"] for x in irs]),
            "kn_th_rms": _mean([x["kn_th_rms"] for x in irs]),
            "rm_th_rms": _mean([x["rm_th_rms"] for x in irs]),
            "kn_v_rms": _mean([x["kn_v_rms"] for x in irs]),
            "rm_v_rms": _mean([x["rm_v_rms"] for x in irs]),
            "kn_e_rad": _mean([x["kn_e_rad"] for x in irs]),
            "rm_e_rad": _mean([x["rm_e_rad"] for x in irs]),
            "kn_e_highk": _mean([x["kn_e_highk"] for x in irs]),
            "rm_e_highk": _mean([x["rm_e_highk"] for x in irs]),
            "erad_ratio_rm_over_kn": _mean([x["rm_e_rad"] for x in irs]) / max(_mean([x["kn_e_rad"] for x in irs]), 1e-12),
            "ehk_ratio_rm_over_kn": _mean([x["rm_e_highk"] for x in irs]) / max(_mean([x["kn_e_highk"] for x in irs]), 1e-12),
            "wins_erad_kn_lt_rm": sum(1 for x in irs if x["kn_e_rad"] < x["rm_e_rad"]),
        }

    r20 = [r["regimes"]["g0p20"] for r in g2_rows]
    r05 = [r["regimes"]["g0p05"] for r in g2_rows]
    i02 = [r["isolated_damping"]["iso_g0p02"] for r in g2_rows]
    t2_1 = _paired_lt([x["kn_e_rad"] for x in r20], [x["rl_e_rad"] for x in r20])
    t2_2 = _paired_lt([x["kn_e_highk"] for x in r20], [x["rm_e_highk"] for x in r20])
    t2_3 = _paired_lt([x["kn_e_rad"] for x in r05], [x["rm_e_rad"] for x in r05])
    t2_4 = _paired_lt([x["kn_e_rad"] for x in i02], [x["rm_e_rad"] for x in i02])
    g2_raw_p = {
        "g2a_g0p20_erad_kn_lt_rl": t2_1[3],
        "g2a_g0p20_ehk_kn_lt_rm": t2_2[3],
        "g2a_g0p05_erad_kn_lt_rm": t2_3[3],
        "g2b_iso_g0p02_erad_kn_lt_rm": t2_4[3],
    }
    g2_adj_p = holm_bonferroni(g2_raw_p)
    g2_holm_detail = {
        "g2a_g0p20_erad_kn_lt_rl": {"wins": t2_1[0], "losses": t2_1[1], "ties": t2_1[2], "p_raw": t2_1[3], "p_holm": g2_adj_p["g2a_g0p20_erad_kn_lt_rl"]},
        "g2a_g0p20_ehk_kn_lt_rm": {"wins": t2_2[0], "losses": t2_2[1], "ties": t2_2[2], "p_raw": t2_2[3], "p_holm": g2_adj_p["g2a_g0p20_ehk_kn_lt_rm"]},
        "g2a_g0p05_erad_kn_lt_rm": {"wins": t2_3[0], "losses": t2_3[1], "ties": t2_3[2], "p_raw": t2_3[3], "p_holm": g2_adj_p["g2a_g0p05_erad_kn_lt_rm"]},
        "g2b_iso_g0p02_erad_kn_lt_rm": {"wins": t2_4[0], "losses": t2_4[1], "ties": t2_4[2], "p_raw": t2_4[3], "p_holm": g2_adj_p["g2b_iso_g0p02_erad_kn_lt_rm"]},
    }

    g2_checks = {
        "g2a_all_terminal_winding_matched": bool(all(g2_by_reg[l]["kn_winding_rate"] == 1.0 for l in reg_labels)),
        "g2a_all_travel_ge_6": bool(all(g2_by_reg[l]["mean_travel"] >= 6.0 for l in reg_labels)),
        "g2a_instant_split_3way_ordered": bool(
            all(
                g2_by_reg[l]["split_cf_full_e"] < g2_by_reg[l]["split_cf_kn_e"] < g2_by_reg[l]["split_cf_rig_e"]
                for l in reg_labels
            )
        ),
        "g2a_holm_g0p20_erad_kn_lt_rl": bool(g2_adj_p["g2a_g0p20_erad_kn_lt_rl"] < 0.05),
        "g2a_holm_g0p20_ehk_kn_lt_rm": bool(g2_adj_p["g2a_g0p20_ehk_kn_lt_rm"] < 0.05),
        "g2a_holm_g0p05_erad_kn_lt_rm": bool(g2_adj_p["g2a_g0p05_erad_kn_lt_rm"] < 0.05),
        "g2a_g0p20_ratios_strong": bool(
            g2_by_reg["g0p20"]["erad_ratio_rl_over_kn"] >= 1.75
            and g2_by_reg["g0p20"]["ehk_ratio_rl_over_kn"] >= 2.00
            and g2_by_reg["g0p20"]["v_ratio_rl_over_kn"] >= 1.60
        ),
        "g2a_operating_regime_phase_crossover": bool(
            g2_by_reg["g0p20"]["kn_th_rms"] < g2_by_reg["g0p20"]["rl_th_rms"]
            and g2_by_reg["g0p05"]["kn_th_rms"] < g2_by_reg["g0p05"]["rl_th_rms"]
            and g2_by_reg["g4p00"]["kn_th_rms"] >= g2_by_reg["g4p00"]["rl_th_rms"] - 0.001
            and g2_by_reg["g4p00"]["kn_th_rms"] <= 0.06
            and g2_by_reg["g0p20"]["erad_ratio_rl_over_kn"] > g2_by_reg["g4p00"]["erad_ratio_rl_over_kn"]
        ),
        "g2b_iso_shared_splits_active": bool(
            all(g2_by_iso[l]["min_shared_splits"] >= 12 for l in iso_labels)
        ),
        "g2b_iso_holm_g0p02_erad_kn_lt_rm": bool(g2_adj_p["g2b_iso_g0p02_erad_kn_lt_rm"] < 0.05),
        "g2b_iso_underdamped_ratios_strong": bool(
            g2_by_iso["iso_g0p02"]["erad_ratio_rm_over_kn"] >= 1.35
            and g2_by_iso["iso_g0p02"]["ehk_ratio_rm_over_kn"] >= 1.45
            and g2_by_iso["iso_g0p25"]["erad_ratio_rm_over_kn"] >= 1.30
        ),
        "g2b_iso_all_modes_overdamped_collapse": bool(
            0.98 <= g2_by_iso["iso_g14p0"]["erad_ratio_rm_over_kn"] <= 1.03
            and 0.98 <= g2_by_iso["iso_g14p0"]["ehk_ratio_rm_over_kn"] <= 1.03
            and g2_by_iso["iso_g0p02"]["erad_ratio_rm_over_kn"] > g2_by_iso["iso_g2p00"]["erad_ratio_rm_over_kn"]
            and g2_by_iso["iso_g2p00"]["erad_ratio_rm_over_kn"] >= g2_by_iso["iso_g14p0"]["erad_ratio_rm_over_kn"]
        ),
    }
    g2_summary = {
        "passed": all(g2_checks.values()),
        "checks": g2_checks,
        "regimes": g2_by_reg,
        "isolated_damping": g2_by_iso,
        "holm_tests": g2_holm_detail,
    }

    # -----------------------------------------------------------------------
    # Gate 3: Lightly Damped Living Topological & Soliton Zoo (12 checks, 5 Holm tests)
    # -----------------------------------------------------------------------
    g3_flux = [r for r in g3_rows if r["subtype"] == "fluxon"]
    g3_puls = [r for r in g3_rows if r["subtype"] == "sg_pulse"]

    def _agg_modes(rows: List[Dict[str, Any]], mode_names: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for m in mode_names:
            ms = [r["modes"][m] for r in rows]
            out[m] = {
                "th_rms": _mean([x["th_rms"] for x in ms]),
                "v_rms": _mean([x["v_rms"] for x in ms]),
                "e_rad": _mean([x["e_rad"] for x in ms]),
                "e_highk": _mean([x["e_highk"] for x in ms]),
                "e_far": _mean([x["e_far"] for x in ms]),
                "k_rms": _mean([x["k_rms"] for x in ms]),
                "winding_rate": _mean([float(x["winding_ok"]) for x in ms]),
                "core_err": _mean([x["core_err"] for x in ms]),
                "mean_active_dof": _mean([x["mean_active_dof"] for x in ms]),
                "max_peak_dof": max(x["peak_active_dof"] for x in ms),
                "mean_splits": _mean([float(x["n_splits"]) for x in ms]),
                "mean_merges": _mean([float(x["n_merges"]) for x in ms]),
                "mean_cfc": _mean([float(x["cfc_blocks"]) for x in ms]),
                "min_dwell": float(min(x["min_dwell"] for x in ms)),
                "max_kkt_th": max(x["max_kkt_th"] for x in ms),
                "max_kkt_v": max(x["max_kkt_v"] for x in ms),
                "max_mom_lift": max(x["max_mom_lift"] for x in ms),
                "min_xy_saving": min(x["min_xy_saving"] for x in ms),
                "mean_xy_saving": _mean([x["mean_xy_saving"] for x in ms]),
                "mean_split_pot_jump": _mean([x["mean_split_pot_jump"] for x in ms]),
                "max_split_kin_jump": max(x["max_split_kin_jump"] for x in ms),
                "mean_split_kin_jump": _mean([x["mean_split_kin_jump"] for x in ms]),
                "split_cf_full_e": _mean([x["split_cf_full_e"] for x in ms]),
                "split_cf_kn_e": _mean([x["split_cf_kn_e"] for x in ms]),
                "split_cf_rig_e": _mean([x["split_cf_rig_e"] for x in ms]),
            }
        return out

    g3_mode_names = (
        "kirchhoff_kinetic_neutral",
        "kirchhoff_full",
        "rigid_lift",
        "rigid_matched_mask",
        "frozen_k",
        "static_mask",
        "uniform_coarse",
    )
    g3_all_agg = _agg_modes(g3_rows, g3_mode_names)
    g3_flux_agg = _agg_modes(g3_flux, g3_mode_names)
    g3_puls_agg = _agg_modes(g3_puls, g3_mode_names)

    t3_1 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["split_cf_full_e"] for r in g3_rows],
        [r["modes"]["kirchhoff_kinetic_neutral"]["split_cf_rig_e"] for r in g3_rows],
    )
    t3_2 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_rad"] for r in g3_rows],
        [r["modes"]["rigid_matched_mask"]["e_rad"] for r in g3_rows],
    )
    t3_3 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_highk"] for r in g3_rows],
        [r["modes"]["rigid_matched_mask"]["e_highk"] for r in g3_rows],
    )
    t3_4 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_rad"] for r in g3_rows],
        [r["modes"]["static_mask"]["e_rad"] for r in g3_rows],
    )
    t3_5 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["k_rms"] for r in g3_rows],
        [r["modes"]["frozen_k"]["k_rms"] for r in g3_rows],
    )
    g3_raw_p = {
        "split_e_full_lt_rig": t3_1[3],
        "erad_kn_lt_rm": t3_2[3],
        "ehk_kn_lt_rm": t3_3[3],
        "erad_kn_lt_static": t3_4[3],
        "krms_kn_lt_frozen": t3_5[3],
    }
    g3_adj_p = holm_bonferroni(g3_raw_p)
    g3_holm_detail = {
        "split_e_full_lt_rig": {"wins": t3_1[0], "losses": t3_1[1], "ties": t3_1[2], "p_raw": t3_1[3], "p_holm": g3_adj_p["split_e_full_lt_rig"]},
        "erad_kn_lt_rm": {"wins": t3_2[0], "losses": t3_2[1], "ties": t3_2[2], "p_raw": t3_2[3], "p_holm": g3_adj_p["erad_kn_lt_rm"]},
        "ehk_kn_lt_rm": {"wins": t3_3[0], "losses": t3_3[1], "ties": t3_3[2], "p_raw": t3_3[3], "p_holm": g3_adj_p["ehk_kn_lt_rm"]},
        "erad_kn_lt_static": {"wins": t3_4[0], "losses": t3_4[1], "ties": t3_4[2], "p_raw": t3_4[3], "p_holm": g3_adj_p["erad_kn_lt_static"]},
        "krms_kn_lt_frozen": {"wins": t3_5[0], "losses": t3_5[1], "ties": t3_5[2], "p_raw": t3_5[3], "p_holm": g3_adj_p["krms_kn_lt_frozen"]},
    }

    g3_checks = {
        "g3_holm_split_e_full_lt_rig": bool(g3_adj_p["split_e_full_lt_rig"] < 0.05),
        "g3_holm_erad_kn_lt_rm": bool(g3_adj_p["erad_kn_lt_rm"] < 0.05),
        "g3_holm_ehk_kn_lt_rm": bool(g3_adj_p["ehk_kn_lt_rm"] < 0.05),
        "g3_holm_erad_kn_lt_static": bool(g3_adj_p["erad_kn_lt_static"] < 0.05),
        "g3_holm_krms_kn_lt_frozen": bool(g3_adj_p["krms_kn_lt_frozen"] < 0.05),
        "g3_kkt_mom_and_kneutral_exact": bool(
            g3_all_agg["kirchhoff_kinetic_neutral"]["max_kkt_th"] <= 1e-12
            and g3_all_agg["kirchhoff_full"]["max_kkt_v"] <= 1e-12
            and g3_all_agg["kirchhoff_kinetic_neutral"]["max_mom_lift"] <= 1e-13
            and g3_all_agg["kirchhoff_full"]["max_mom_lift"] <= 1e-13
            and g3_all_agg["kirchhoff_kinetic_neutral"]["max_split_kin_jump"] <= 1e-12
        ),
        "g3_relative_xy_energy_saving": bool(
            g3_flux_agg["kirchhoff_kinetic_neutral"]["min_xy_saving"] > 0.0
            and all(r["modes"]["kirchhoff_kinetic_neutral"]["mean_xy_saving"] > 0.0 for r in g3_rows)
        ),
        "g3_instant_split_3way_ordered": bool(
            g3_flux_agg["kirchhoff_kinetic_neutral"]["split_cf_full_e"]
            < g3_flux_agg["kirchhoff_kinetic_neutral"]["split_cf_kn_e"]
            < g3_flux_agg["kirchhoff_kinetic_neutral"]["split_cf_rig_e"]
            and g3_puls_agg["kirchhoff_kinetic_neutral"]["split_cf_full_e"]
            < g3_puls_agg["kirchhoff_kinetic_neutral"]["split_cf_kn_e"]
            < g3_puls_agg["kirchhoff_kinetic_neutral"]["split_cf_rig_e"]
        ),
        "g3_fluxon_free_running_beats_rigid": bool(
            g3_flux_agg["kirchhoff_kinetic_neutral"]["e_rad"] < 0.80 * g3_flux_agg["rigid_lift"]["e_rad"]
            and g3_flux_agg["kirchhoff_kinetic_neutral"]["e_highk"] < 0.78 * g3_flux_agg["rigid_lift"]["e_highk"]
            and g3_flux_agg["kirchhoff_kinetic_neutral"]["v_rms"] < 0.88 * g3_flux_agg["rigid_lift"]["v_rms"]
            and g3_flux_agg["kirchhoff_kinetic_neutral"]["th_rms"] < g3_flux_agg["rigid_lift"]["th_rms"]
        ),
        "g3_fluxon_terminal_winding_100pct": bool(
            g3_flux_agg["kirchhoff_kinetic_neutral"]["winding_rate"] == 1.0
            and g3_flux_agg["static_mask"]["winding_rate"] < 0.5
            and g3_flux_agg["uniform_coarse"]["winding_rate"] < 0.5
        ),
        "g3_living_beats_frozen_fluxon": bool(
            g3_flux_agg["frozen_k"]["th_rms"] >= 5.0 * g3_flux_agg["kirchhoff_kinetic_neutral"]["th_rms"]
            and g3_flux_agg["frozen_k"]["e_rad"] >= 8.0 * g3_flux_agg["kirchhoff_kinetic_neutral"]["e_rad"]
        ),
        "g3_compression_dwell_travel_and_cfc": bool(
            g3_all_agg["kirchhoff_kinetic_neutral"]["mean_active_dof"] <= 0.62
            and g3_all_agg["kirchhoff_kinetic_neutral"]["max_peak_dof"] <= 0.80
            and g3_all_agg["kirchhoff_kinetic_neutral"]["min_dwell"] >= 8.0
            and min(r["travel"] for r in g3_rows) >= 6.0
            and g3_puls_agg["kirchhoff_kinetic_neutral"]["mean_cfc"] >= 5.0
        ),
    }
    g3_summary = {
        "passed": all(g3_checks.values()),
        "checks": g3_checks,
        "all_modes": g3_all_agg,
        "fluxon_modes": g3_flux_agg,
        "sg_pulse_modes": g3_puls_agg,
        "mean_travel_fluxon": _mean([r["travel"] for r in g3_flux]),
        "mean_travel_sg_pulse": _mean([r["travel"] for r in g3_puls]),
        "min_travel": min(r["travel"] for r in g3_rows),
        "holm_tests": g3_holm_detail,
    }

    # -----------------------------------------------------------------------
    # Gate 4: Ultra-Low-Damping Wave-Packet Echo Chamber (10 checks, 5 Holm tests)
    # -----------------------------------------------------------------------
    g4_mode_names = (
        "kirchhoff_kinetic_neutral",
        "kirchhoff_full",
        "kirchhoff_full_matched_mask",
        "rigid_lift",
        "rigid_matched_mask",
        "frozen_k",
        "uniform_coarse",
    )
    g4_agg: Dict[str, Dict[str, float]] = {}
    for m in g4_mode_names:
        ms = [r["modes"][m] for r in g4_rows]
        g4_agg[m] = {
            "th_rms": _mean([x["th_rms"] for x in ms]),
            "v_rms": _mean([x["v_rms"] for x in ms]),
            "e_rad": _mean([x["e_rad"] for x in ms]),
            "e_highk": _mean([x["e_highk"] for x in ms]),
            "e_far": _mean([x["e_far"] for x in ms]),
            "k_rms": _mean([x["k_rms"] for x in ms]),
            "mean_active_dof": _mean([x["mean_active_dof"] for x in ms]),
            "max_peak_dof": max(x["peak_active_dof"] for x in ms),
            "mean_splits": _mean([float(x["n_splits"]) for x in ms]),
            "mean_merges": _mean([float(x["n_merges"]) for x in ms]),
            "mean_cfc": _mean([float(x["cfc_blocks"]) for x in ms]),
            "min_dwell": float(min(x["min_dwell"] for x in ms)),
            "max_kkt_th": max(x["max_kkt_th"] for x in ms),
            "max_kkt_v": max(x["max_kkt_v"] for x in ms),
            "max_mom_lift": max(x["max_mom_lift"] for x in ms),
            "mean_split_pot_jump": _mean([x["mean_split_pot_jump"] for x in ms]),
            "max_split_kin_jump": max(x["max_split_kin_jump"] for x in ms),
            "mean_split_kin_jump": _mean([x["mean_split_kin_jump"] for x in ms]),
            "split_cf_full_e": _mean([x["split_cf_full_e"] for x in ms]),
            "split_cf_kn_e": _mean([x["split_cf_kn_e"] for x in ms]),
            "split_cf_rig_e": _mean([x["split_cf_rig_e"] for x in ms]),
        }

    t4_1 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_rad"] for r in g4_rows],
        [r["modes"]["rigid_matched_mask"]["e_rad"] for r in g4_rows],
    )
    t4_2 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_highk"] for r in g4_rows],
        [r["modes"]["rigid_matched_mask"]["e_highk"] for r in g4_rows],
    )
    t4_3 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_highk"] for r in g4_rows],
        [r["modes"]["rigid_lift"]["e_highk"] for r in g4_rows],
    )
    t4_4 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["mean_active_dof"] for r in g4_rows],
        [r["modes"]["rigid_lift"]["mean_active_dof"] for r in g4_rows],
    )
    # Equal-DOF matched-mask kinetic-injection comparison (isolating harmonic v-lift from schedule drift!)
    t4_5 = _paired_lt(
        [r["modes"]["kirchhoff_kinetic_neutral"]["e_rad"] for r in g4_rows],
        [r["modes"]["kirchhoff_full_matched_mask"]["e_rad"] for r in g4_rows],
    )
    g4_raw_p = {
        "rm_erad_kn_lt_rm": t4_1[3],
        "rm_ehk_kn_lt_rm": t4_2[3],
        "free_ehk_kn_lt_rl": t4_3[3],
        "free_dof_kn_lt_rl": t4_4[3],
        "kneutral_erad_kn_lt_kf_mm": t4_5[3],
    }
    g4_adj_p = holm_bonferroni(g4_raw_p)
    g4_holm_detail = {
        "rm_erad_kn_lt_rm": {"wins": t4_1[0], "losses": t4_1[1], "ties": t4_1[2], "p_raw": t4_1[3], "p_holm": g4_adj_p["rm_erad_kn_lt_rm"]},
        "rm_ehk_kn_lt_rm": {"wins": t4_2[0], "losses": t4_2[1], "ties": t4_2[2], "p_raw": t4_2[3], "p_holm": g4_adj_p["rm_ehk_kn_lt_rm"]},
        "free_ehk_kn_lt_rl": {"wins": t4_3[0], "losses": t4_3[1], "ties": t4_3[2], "p_raw": t4_3[3], "p_holm": g4_adj_p["free_ehk_kn_lt_rl"]},
        "free_dof_kn_lt_rl": {"wins": t4_4[0], "losses": t4_4[1], "ties": t4_4[2], "p_raw": t4_4[3], "p_holm": g4_adj_p["free_dof_kn_lt_rl"]},
        "kneutral_erad_kn_lt_kf_mm": {"wins": t4_5[0], "losses": t4_5[1], "ties": t4_5[2], "p_raw": t4_5[3], "p_holm": g4_adj_p["kneutral_erad_kn_lt_kf_mm"]},
    }
    k_wins_frz = sum(
        1 for r in g4_rows if r["modes"]["kirchhoff_kinetic_neutral"]["k_rms"] < r["modes"]["frozen_k"]["k_rms"]
    )
    g4_checks = {
        "g4_holm_rm_erad_kn_lt_rm": bool(g4_adj_p["rm_erad_kn_lt_rm"] < 0.05),
        "g4_holm_rm_ehk_kn_lt_rm": bool(g4_adj_p["rm_ehk_kn_lt_rm"] < 0.05),
        "g4_holm_free_ehk_kn_lt_rl": bool(g4_adj_p["free_ehk_kn_lt_rl"] < 0.05),
        "g4_holm_free_dof_kn_lt_rl": bool(g4_adj_p["free_dof_kn_lt_rl"] < 0.05),
        "g4_holm_kneutral_erad_kn_lt_kf_mm": bool(g4_adj_p["kneutral_erad_kn_lt_kf_mm"] < 0.05),
        "g4_instant_split_3way_and_kneutral_exact": bool(
            g4_agg["kirchhoff_kinetic_neutral"]["split_cf_full_e"]
            < g4_agg["kirchhoff_kinetic_neutral"]["split_cf_kn_e"]
            < g4_agg["kirchhoff_kinetic_neutral"]["split_cf_rig_e"]
            and g4_agg["kirchhoff_kinetic_neutral"]["max_split_kin_jump"] <= 1e-12
            and g4_agg["kirchhoff_full_matched_mask"]["mean_split_kin_jump"] > 0.0
        ),
        "g4_rm_ratios_strong": bool(
            (g4_agg["rigid_matched_mask"]["e_rad"] / max(g4_agg["kirchhoff_kinetic_neutral"]["e_rad"], 1e-12)) >= 1.35
            and (g4_agg["rigid_matched_mask"]["e_highk"] / max(g4_agg["kirchhoff_kinetic_neutral"]["e_highk"], 1e-12)) >= 1.50
            and (g4_agg["rigid_matched_mask"]["e_far"] / max(g4_agg["kirchhoff_kinetic_neutral"]["e_far"], 1e-12)) >= 1.30
        ),
        "g4_free_wake_recondensation_and_v": bool(
            g4_agg["kirchhoff_kinetic_neutral"]["mean_cfc"] >= 1.25 * max(g4_agg["rigid_lift"]["mean_cfc"], 1e-6)
            and g4_agg["kirchhoff_kinetic_neutral"]["mean_cfc"] >= 8.0
            and g4_agg["kirchhoff_kinetic_neutral"]["v_rms"] < g4_agg["rigid_lift"]["v_rms"]
        ),
        "g4_living_k_beats_frozen": bool(
            g4_agg["kirchhoff_kinetic_neutral"]["k_rms"] < g4_agg["frozen_k"]["k_rms"]
            and (k_wins_frz / float(len(g4_rows))) >= 0.85
        ),
        "g4_beats_uniform_coarse_dwell_and_travels": bool(
            (g4_agg["uniform_coarse"]["e_rad"] / max(g4_agg["kirchhoff_kinetic_neutral"]["e_rad"], 1e-12)) >= 8.0
            and min(r["travel"] for r in g4_rows) >= 6.0
            and g4_agg["kirchhoff_kinetic_neutral"]["mean_active_dof"] <= 0.55
            and g4_agg["kirchhoff_kinetic_neutral"]["min_dwell"] >= 8.0
        ),
    }
    g4_summary = {
        "passed": all(g4_checks.values()),
        "checks": g4_checks,
        "modes": g4_agg,
        "mean_travel": _mean([r["travel"] for r in g4_rows]),
        "min_travel": min(r["travel"] for r in g4_rows),
        "k_wins_vs_frozen": int(k_wins_frz),
        "n_worlds": len(g4_rows),
        "holm_tests": g4_holm_detail,
    }

    gates = {
        "gate1_formal_and_ode": g1_summary,
        "gate2_damping_crossover": g2_summary,
        "gate3_inertial_zoo": g3_summary,
        "gate4_wave_packet": g4_summary,
    }
    n_gates_pass = sum(1 for g in gates.values() if g["passed"])
    n_checks_pass = sum(sum(1 for v in g["checks"].values() if v) for g in gates.values())
    n_checks_total = sum(len(g["checks"]) for g in gates.values())
    return {
        "verdict": "PASS" if n_gates_pass == len(gates) else "FAIL",
        "gates_passed": n_gates_pass,
        "gates_total": len(gates),
        "checks_passed": n_checks_pass,
        "checks_total": n_checks_total,
        "gates": gates,
    }
