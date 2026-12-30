"""Pre-registered 4-gate statistical & scientific verdict evaluator for Experiment MS-3.

Computes all 46 strict pre-registered checks and 14 exact within-gate Holm-Bonferroni sign tests
directly from raw per-world records + Gate 1 spot panel.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np


def exact_sign_test_one_sided(wins: int, losses: int) -> float:
    """Exact one-sided binomial sign-test p-value P(Bin(n, 0.5) >= wins) ignoring ties."""
    n = wins + losses
    if n <= 0:
        return 1.0
    total = 0
    for k in range(wins, n + 1):
        total += math.comb(n, k)
    return float(total) / float(2 ** n)


def holm_bonferroni(raw_pvals: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni multiple-testing correction within a gate."""
    m = len(raw_pvals)
    ordered = sorted(raw_pvals.items(), key=lambda kv: (kv[1], kv[0]))
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_raw) in enumerate(ordered):
        p_adj = min(1.0, p_raw * float(m - rank))
        running_max = max(running_max, p_adj)
        adjusted[name] = running_max
    return adjusted


def _paired_wins(vals_a: List[float], vals_b: List[float], tol: float = 0.0) -> Tuple[int, int, int]:
    """Count (wins, losses, ties) for hypothesis vals_a < vals_b."""
    w = l = t = 0
    for a, b in zip(vals_a, vals_b):
        if a + tol < b:
            w += 1
        elif b + tol < a:
            l += 1
        else:
            t += 1
    return w, l, t


def score_gate1(spot: Dict[str, Any], ode_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Gate 1 (12 checks): 10 Lean formal law witnesses + 3 heterogeneous multi-level living ODE scales."""
    symp_mom = max(float(r["symp_max_mom_drift"]) for r in ode_rows)
    symp_ham = max(float(r["symp_max_ham_drift"]) for r in ode_rows)
    symp_refs = [float(r["symp_refine_ratio"]) for r in ode_rows]
    liv_refs = [float(r["liv_refine_ratio"]) for r in ode_rows]
    min_liv_dL = min(float(r["liv_min_dL"]) for r in ode_rows)
    min_liv_k = min(float(r["liv_min_k"]) for r in ode_rows)
    max_bal_prod = max(float(r["liv_bal_prod"]) for r in ode_rows)
    max_bal_q = max(float(r["liv_bal_quarter"]) for r in ode_rows)
    min_f_pos = min(int(r["liv_f_pos_steps"]) for r in ode_rows)
    min_f_neg = min(int(r["liv_f_neg_steps"]) for r in ode_rows)
    max_restore = max(float(r["restore_diff"]) for r in ode_rows)
    min_fast_e = min(int(r["n_fast_edges"]) for r in ode_rows)
    min_slow_e = min(int(r["n_slow_edges"]) for r in ode_rows)
    max_work = max(float(r["work_auto"]) for r in ode_rows)

    checks = {
        "g1_law1_multilevel_ramp_and_het_flux": bool(
            spot["law1_ramp_flux_err"] <= 1e-13 and spot["law1_het_flux_err"] <= 1e-13
        ),
        "g1_law2_tree_newton_momentum": bool(spot["law2_tree_mom_err"] <= 1e-12),
        "g1_law3_recursive_mom_pyth_compound": bool(
            spot["law3_rec_mom_err"] <= 1e-12
            and spot["law3_pyth_err"] <= 1e-12
            and spot["law3_compound_ok"] is True
        ),
        "g1_law4_law5_weighted_het_bvp_and_2d": bool(
            spot["law4_kkt_err"] <= 1e-13
            and spot["law5_rec_err"] <= 1e-13
            and spot["law5_unif_gap_err"] <= 1e-13
            and spot["law5_2d_ordered"] is True
        ),
        "g1_law6_law7_snell_fresnel_and_lyap": bool(
            spot["law6_n_ba"] > 2.0
            and spot["law6_fresnel_err"] <= 1e-14
            and spot["law7_het_lyap_err"] <= 1e-9
        ),
        "g1_law8_to_law10_tree_bruise_mod92": bool(
            spot["law8_tree_mass_dof_ok"] is True
            and spot["law9_het_bruising_ok"] is True
            and spot["law10_mod92_err"] <= 1e-14
        ),
        "g1_ode_symp_mom_and_ham": bool(symp_mom <= 1e-11 and symp_ham <= 0.025),
        "g1_ode_2nd_order_convergence": bool(
            all(0.20 <= x <= 0.30 for x in symp_refs) and all(0.20 <= x <= 0.30 for x in liv_refs)
        ),
        "g1_ode_living_lyapunov_monotone": bool(min_liv_dL >= -1e-12 and max_work == 0.0),
        "g1_ode_living_k_pos_no_clamp": bool(min_liv_k > 0.5 and min_fast_e > 0 and min_slow_e > 0),
        "g1_ode_lyap_balance_and_f_osc": bool(
            max_bal_prod <= 0.02
            and max_bal_q <= max_bal_prod * 0.12
            and min_f_pos >= 10
            and min_f_neg >= 10
        ),
        "g1_ode_deterministic_restore": bool(max_restore == 0.0),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "spot": spot,
        "ode_summary": {
            "max_symp_mom_drift": symp_mom,
            "max_symp_ham_drift": symp_ham,
            "symp_refine_ratios": symp_refs,
            "liv_refine_ratios": liv_refs,
            "min_liv_dL": min_liv_dL,
            "min_liv_k": min_liv_k,
            "max_bal_prod": max_bal_prod,
            "max_bal_quarter": max_bal_q,
            "min_f_pos_steps": min_f_pos,
            "min_f_neg_steps": min_f_neg,
            "min_fast_edges": min_fast_e,
            "min_slow_edges": min_slow_e,
            "max_restore_diff": max_restore,
        },
    }


def _agg_modes(rows: List[Dict[str, Any]], mode_names: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for m in mode_names:
        ms = [r["modes"][m] for r in rows]
        out[m] = {
            "e_rad": float(np.mean([x["e_rad"] for x in ms])),
            "e_highk": float(np.mean([x["e_highk"] for x in ms])),
            "e_far": float(np.mean([x["e_far"] for x in ms])),
            "th_rms": float(np.mean([x["th_rms"] for x in ms])),
            "v_rms": float(np.mean([x["v_rms"] for x in ms])),
            "k_rms": float(np.mean([x["k_rms"] for x in ms])),
            "k_act_rms": float(np.mean([x["k_act_rms"] for x in ms])),
            "all_invariants_ok": bool(all(x["invariants_ok"] for x in ms)),
            "mean_active_dof": float(np.mean([x["mean_active_dof"] for x in ms])),
            "max_peak_dof": float(max(x["peak_active_dof"] for x in ms)),
            "mean_state_bytes": float(np.mean([x["mean_state_bytes"] for x in ms])),
            "mean_mem_compression": float(np.mean([x["memory_compression_ratio"] for x in ms])),
            "mean_work_reduction": float(np.mean([x["work_reduction_ratio"] for x in ms])),
            "mean_splits_l2_l1": float(np.mean([x["n_splits_l2_l1"] for x in ms])),
            "mean_splits_l1_l0": float(np.mean([x["n_splits_l1_l0"] for x in ms])),
            "mean_merges_l0_l1": float(np.mean([x["n_merges_l0_l1"] for x in ms])),
            "mean_merges_l1_l2": float(np.mean([x["n_merges_l1_l2"] for x in ms])),
            "mean_cfc_l2": float(np.mean([x["cfc_l2_blocks"] for x in ms])),
            "mean_cfc_l1": float(np.mean([x["cfc_l1_blocks"] for x in ms])),
            "mean_deep_l2_l0": float(np.mean([x["deep_l2_to_l0_blocks"] for x in ms])),
            "mean_full_rec": float(np.mean([x["full_recursive_cycles"] for x in ms])),
            "min_dwell": float(min(x["min_dwell"] for x in ms)),
            "max_kkt_th": float(max(x["max_kkt_th"] for x in ms)),
            "max_kkt_v": float(max(x["max_kkt_v"] for x in ms)),
            "max_mom_lift": float(max(x["max_mom_lift"] for x in ms)),
            "max_split_kin_l2_l1": float(max(x["max_split_kin_jump_l2_l1"] for x in ms)),
            "mean_split_kin_l2_l1": float(np.mean([x["mean_split_kin_jump_l2_l1"] for x in ms])),
            "mean_split_pot_l2_l1": float(np.mean([x["mean_split_pot_jump_l2_l1"] for x in ms])),
            "max_split_kin_l1_l0": float(max(x["max_split_kin_jump_l1_l0"] for x in ms)),
            "mean_split_kin_l1_l0": float(np.mean([x["mean_split_kin_jump_l1_l0"] for x in ms])),
            "mean_split_pot_l1_l0": float(np.mean([x["mean_split_pot_jump_l1_l0"] for x in ms])),
            "split_cf_w_e": float(np.mean([x["split_cf_w_e"] for x in ms])),
            "split_cf_u_e": float(np.mean([x["split_cf_u_e"] for x in ms])),
            "split_cf_f_e": float(np.mean([x["split_cf_f_e"] for x in ms])),
            "split_cf_r_e": float(np.mean([x["split_cf_r_e"] for x in ms])),
            "mean_n_if_splits": float(np.mean([x["n_if_splits"] for x in ms])),
            "split_if_w_e": float(np.mean([x["split_if_w_e"] for x in ms])),
            "split_if_u_e": float(np.mean([x["split_if_u_e"] for x in ms])),
            "split_if_r_e": float(np.mean([x["split_if_r_e"] for x in ms])),
        }
    return out


def score_gate2(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Gate 2 (12 checks, 5 Holm tests): 128x128 3-level recursive handoff & 2-stage kinetic-injection paradox."""
    mode_names = (
        "kirchhoff_3lvl_kn",
        "kirchhoff_3lvl_full",
        "kirchhoff_3lvl_full_mm",
        "rigid_3lvl_free",
        "rigid_3lvl_mm",
        "kirchhoff_2lvl_kn",
        "frozen_k_3lvl",
        "uniform_l2",
    )
    agg = _agg_modes(rows, mode_names)
    kn = agg["kirchhoff_3lvl_kn"]
    kfm = agg["kirchhoff_3lvl_full_mm"]
    rf = agg["rigid_3lvl_free"]
    rm = agg["rigid_3lvl_mm"]
    k2 = agg["kirchhoff_2lvl_kn"]
    fr = agg["frozen_k_3lvl"]
    ul2 = agg["uniform_l2"]

    tests_spec = {
        "rm_erad_kn_lt_rm": (
            [r["modes"]["kirchhoff_3lvl_kn"]["e_rad"] for r in rows],
            [r["modes"]["rigid_3lvl_mm"]["e_rad"] for r in rows],
        ),
        "rm_ehk_kn_lt_rm": (
            [r["modes"]["kirchhoff_3lvl_kn"]["e_highk"] for r in rows],
            [r["modes"]["rigid_3lvl_mm"]["e_highk"] for r in rows],
        ),
        "kneutral_erad_kn_lt_full_mm": (
            [r["modes"]["kirchhoff_3lvl_kn"]["e_rad"] for r in rows],
            [r["modes"]["kirchhoff_3lvl_full_mm"]["e_rad"] for r in rows],
        ),
        "free_dof_kn_lt_rigid": (
            [r["modes"]["kirchhoff_3lvl_kn"]["mean_active_dof"] for r in rows],
            [r["modes"]["rigid_3lvl_free"]["mean_active_dof"] for r in rows],
        ),
        "mem_3lvl_lt_2lvl": (
            [r["modes"]["kirchhoff_3lvl_kn"]["mean_state_bytes"] for r in rows],
            [r["modes"]["kirchhoff_2lvl_kn"]["mean_state_bytes"] for r in rows],
        ),
    }
    raw_p: Dict[str, float] = {}
    holm_detail: Dict[str, Dict[str, Any]] = {}
    for name, (a, b) in tests_spec.items():
        w, l, t = _paired_wins(a, b)
        p = exact_sign_test_one_sided(w, l)
        raw_p[name] = p
        holm_detail[name] = {"wins": w, "losses": l, "ties": t, "p_raw": p}
    adj_p = holm_bonferroni(raw_p)
    for name, pa in adj_p.items():
        holm_detail[name]["p_holm"] = pa

    min_travel = min(float(r["gt_travel"]) for r in rows)
    mean_travel = float(np.mean([float(r["gt_travel"]) for r in rows]))
    k_act_wins = sum(
        1 for r in rows if r["modes"]["kirchhoff_3lvl_kn"]["k_act_rms"] < r["modes"]["frozen_k_3lvl"]["k_act_rms"]
    )
    all_inv_ok = all(agg[m]["all_invariants_ok"] for m in mode_names)

    checks = {
        "g2_holm_rm_erad_kn_lt_rm": bool(holm_detail["rm_erad_kn_lt_rm"]["p_holm"] < 0.05),
        "g2_holm_rm_ehk_kn_lt_rm": bool(holm_detail["rm_ehk_kn_lt_rm"]["p_holm"] < 0.05),
        "g2_holm_kneutral_erad_kn_lt_full_mm": bool(holm_detail["kneutral_erad_kn_lt_full_mm"]["p_holm"] < 0.05),
        "g2_holm_free_dof_kn_lt_rigid": bool(holm_detail["free_dof_kn_lt_rigid"]["p_holm"] < 0.05),
        "g2_holm_mem_3lvl_lt_2lvl": bool(holm_detail["mem_3lvl_lt_2lvl"]["p_holm"] < 0.05),
        "g2_tree_invariants_and_dwell_exact": bool(
            all_inv_ok
            and all(agg[m]["min_dwell"] >= 8.0 for m in mode_names)
            and kn["max_kkt_th"] <= 1e-12
            and kn["max_mom_lift"] <= 1e-13
        ),
        "g2_recursive_3lvl_lifecycle_active": bool(
            min_travel >= 18.0
            and kn["mean_splits_l2_l1"] >= 6.0
            and kn["mean_splits_l1_l0"] >= 20.0
            and kn["mean_merges_l1_l2"] >= 4.0
            and kn["mean_cfc_l2"] >= 2.0
            and kn["mean_cfc_l1"] >= 6.0
            and kn["mean_deep_l2_l0"] >= 1.0
        ),
        "g2_compounding_2stage_kinetic_injection_verified": bool(
            kn["max_split_kin_l2_l1"] <= 1e-12
            and kn["max_split_kin_l1_l0"] <= 1e-12
            and kfm["mean_split_kin_l2_l1"] > 0.0
            and kfm["mean_split_kin_l1_l0"] > 0.0
            and kn["split_cf_f_e"] < kn["split_cf_w_e"] < kn["split_cf_r_e"]
        ),
        "g2_rm_ratios_strong": bool(
            rm["e_rad"] / max(kn["e_rad"], 1e-12) >= 1.35
            and rm["e_highk"] / max(kn["e_highk"], 1e-12) >= 1.45
        ),
        "g2_free_wake_recondensation_superior": bool(
            kn["mean_merges_l1_l2"] >= 1.5 * max(rf["mean_merges_l1_l2"], 0.1)
            and kn["mean_cfc_l2"] >= 1.5 * max(rf["mean_cfc_l2"], 0.1)
        ),
        "g2_3lvl_compression_beats_2lvl_and_uniform": bool(
            kn["mean_active_dof"] <= 0.08
            and kn["mean_mem_compression"] >= 4.0
            and kn["mean_work_reduction"] >= 12.0
            and kn["mean_state_bytes"] <= 0.60 * k2["mean_state_bytes"]
            and ul2["e_rad"] / max(kn["e_rad"], 1e-12) >= 2.0
        ),
        "g2_living_active_bond_beats_frozen": bool(k_act_wins >= int(math.ceil(0.85 * len(rows)))),
    }
    return {
        "passed": all(checks.values()),
        "n_worlds": len(rows),
        "min_travel": min_travel,
        "mean_travel": mean_travel,
        "k_act_wins_vs_frozen": k_act_wins,
        "modes": agg,
        "holm_tests": holm_detail,
        "checks": checks,
    }


def score_gate3(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Gate 3 (12 checks, 5 Holm tests): 128x128 heterogeneous living wave refraction & weighted Kirchhoff."""
    mode_names = (
        "weighted_kirchhoff_kn",
        "unweighted_kirchhoff_kn",
        "unweighted_kirchhoff_mm",
        "rigid_3lvl_mm",
        "frozen_k_3lvl",
        "static_init_mask",
    )
    slab_rows = [r for r in rows if r["subtype"] == "oblique_slab"]
    lens_rows = [r for r in rows if r["subtype"] == "graded_lens"]
    agg_all = _agg_modes(rows, mode_names)
    agg_slab = _agg_modes(slab_rows, mode_names)
    agg_lens = _agg_modes(lens_rows, mode_names)

    wk = agg_all["weighted_kirchhoff_kn"]
    um = agg_all["unweighted_kirchhoff_mm"]
    rm = agg_all["rigid_3lvl_mm"]
    fr = agg_all["frozen_k_3lvl"]
    sm = agg_all["static_init_mask"]

    tests_spec = {
        "rm_erad_wk_lt_rm": (
            [r["modes"]["weighted_kirchhoff_kn"]["e_rad"] for r in rows],
            [r["modes"]["rigid_3lvl_mm"]["e_rad"] for r in rows],
        ),
        "rm_ehk_wk_lt_rm": (
            [r["modes"]["weighted_kirchhoff_kn"]["e_highk"] for r in rows],
            [r["modes"]["rigid_3lvl_mm"]["e_highk"] for r in rows],
        ),
        "interface_split_weighted_lt_unweighted": (
            [r["modes"]["weighted_kirchhoff_kn"]["split_if_w_e"] for r in rows],
            [r["modes"]["weighted_kirchhoff_kn"]["split_if_u_e"] for r in rows],
        ),
        "erad_wk_lt_static": (
            [r["modes"]["weighted_kirchhoff_kn"]["e_rad"] for r in rows],
            [r["modes"]["static_init_mask"]["e_rad"] for r in rows],
        ),
        "k_act_living_lt_frozen": (
            [r["modes"]["weighted_kirchhoff_kn"]["k_act_rms"] for r in rows],
            [r["modes"]["frozen_k_3lvl"]["k_act_rms"] for r in rows],
        ),
    }
    raw_p: Dict[str, float] = {}
    holm_detail: Dict[str, Dict[str, Any]] = {}
    for name, (a, b) in tests_spec.items():
        w, l, t = _paired_wins(a, b)
        p = exact_sign_test_one_sided(w, l)
        raw_p[name] = p
        holm_detail[name] = {"wins": w, "losses": l, "ties": t, "p_raw": p}
    adj_p = holm_bonferroni(raw_p)
    for name, pa in adj_p.items():
        holm_detail[name]["p_holm"] = pa

    min_slab_slow = min(float(r["slow_energy_frac"]) for r in slab_rows)
    min_slab_fast = min(float(r["fast_energy_frac"]) for r in slab_rows)
    min_lens_slow = min(float(r["slow_energy_frac"]) for r in lens_rows)
    min_if_splits = min(int(r["modes"]["weighted_kirchhoff_kn"]["n_if_splits"]) for r in rows)
    all_inv_ok = all(agg_all[m]["all_invariants_ok"] for m in mode_names)

    checks = {
        "g3_holm_rm_erad_wk_lt_rm": bool(holm_detail["rm_erad_wk_lt_rm"]["p_holm"] < 0.05),
        "g3_holm_rm_ehk_wk_lt_rm": bool(holm_detail["rm_ehk_wk_lt_rm"]["p_holm"] < 0.05),
        "g3_holm_interface_weighted_lt_unweighted": bool(holm_detail["interface_split_weighted_lt_unweighted"]["p_holm"] < 0.05),
        "g3_holm_erad_wk_lt_static": bool(holm_detail["erad_wk_lt_static"]["p_holm"] < 0.05),
        "g3_holm_k_act_living_lt_frozen": bool(holm_detail["k_act_living_lt_frozen"]["p_holm"] < 0.05),
        "g3_two_sided_interface_energy_occupancy": bool(
            min_slab_slow >= 0.20
            and min_slab_fast >= 0.15
            and min_lens_slow >= 0.20
            and min(float(r["gt_travel"]) for r in rows) >= 16.0
        ),
        "g3_interface_3way_ordered_both_subtypes": bool(
            min_if_splits >= 4
            and agg_slab["weighted_kirchhoff_kn"]["split_if_w_e"] < agg_slab["weighted_kirchhoff_kn"]["split_if_u_e"] < agg_slab["weighted_kirchhoff_kn"]["split_if_r_e"]
            and agg_lens["weighted_kirchhoff_kn"]["split_if_w_e"] < agg_lens["weighted_kirchhoff_kn"]["split_if_u_e"] < agg_lens["weighted_kirchhoff_kn"]["split_if_r_e"]
        ),
        "g3_weighted_kkt_mom_kneutral_and_invariants": bool(
            all_inv_ok
            and wk["max_kkt_th"] <= 1e-12
            and wk["max_mom_lift"] <= 1e-13
            and wk["max_split_kin_l2_l1"] <= 1e-12
            and wk["max_split_kin_l1_l0"] <= 1e-12
            and wk["min_dwell"] >= 8.0
        ),
        "g3_terminal_weighted_beats_unweighted_mm_and_rigid": bool(
            wk["e_rad"] < um["e_rad"]
            and rm["e_rad"] / max(wk["e_rad"], 1e-12) >= 1.35
            and rm["e_highk"] / max(wk["e_highk"], 1e-12) >= 1.50
        ),
        "g3_beats_static_mask_by_15x": bool(sm["e_rad"] / max(wk["e_rad"], 1e-12) >= 15.0),
        "g3_living_beats_frozen_active_bonds_and_erad": bool(
            fr["k_act_rms"] / max(wk["k_act_rms"], 1e-12) >= 1.20
            and wk["e_rad"] < fr["e_rad"]
        ),
        "g3_high_3lvl_compression_on_heterogeneous_media": bool(
            wk["mean_active_dof"] <= 0.08
            and wk["mean_mem_compression"] >= 4.0
            and wk["mean_work_reduction"] >= 12.0
        ),
    }
    return {
        "passed": all(checks.values()),
        "n_worlds": len(rows),
        "mean_slab_slow_frac": float(np.mean([float(r["slow_energy_frac"]) for r in slab_rows])),
        "mean_slab_fast_frac": float(np.mean([float(r["fast_energy_frac"]) for r in slab_rows])),
        "mean_lens_slow_frac": float(np.mean([float(r["slow_energy_frac"]) for r in lens_rows])),
        "min_if_splits": min_if_splits,
        "all_modes": agg_all,
        "slab_modes": agg_slab,
        "lens_modes": agg_lens,
        "holm_tests": holm_detail,
        "checks": checks,
    }


def score_gate4(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Gate 4 (10 checks, 4 Holm tests): 256x256 (65,536-site) 3-level scaling, memory & work compression."""
    mode_names = (
        "kirchhoff_3lvl_kn",
        "kirchhoff_3lvl_full_mm",
        "rigid_3lvl_mm",
        "kirchhoff_2lvl_kn",
        "uniform_l2",
    )
    agg = _agg_modes(rows, mode_names)
    kn = agg["kirchhoff_3lvl_kn"]
    kfm = agg["kirchhoff_3lvl_full_mm"]
    rm = agg["rigid_3lvl_mm"]
    k2 = agg["kirchhoff_2lvl_kn"]
    ul2 = agg["uniform_l2"]

    tests_spec = {
        "rm_erad_kn_lt_rm": (
            [r["modes"]["kirchhoff_3lvl_kn"]["e_rad"] for r in rows],
            [r["modes"]["rigid_3lvl_mm"]["e_rad"] for r in rows],
        ),
        "rm_ehk_kn_lt_rm": (
            [r["modes"]["kirchhoff_3lvl_kn"]["e_highk"] for r in rows],
            [r["modes"]["rigid_3lvl_mm"]["e_highk"] for r in rows],
        ),
        "kneutral_erad_kn_lt_full_mm": (
            [r["modes"]["kirchhoff_3lvl_kn"]["e_rad"] for r in rows],
            [r["modes"]["kirchhoff_3lvl_full_mm"]["e_rad"] for r in rows],
        ),
        "mem_bytes_3lvl_lt_2lvl": (
            [r["modes"]["kirchhoff_3lvl_kn"]["mean_state_bytes"] for r in rows],
            [r["modes"]["kirchhoff_2lvl_kn"]["mean_state_bytes"] for r in rows],
        ),
    }
    raw_p: Dict[str, float] = {}
    holm_detail: Dict[str, Dict[str, Any]] = {}
    for name, (a, b) in tests_spec.items():
        w, l, t = _paired_wins(a, b)
        p = exact_sign_test_one_sided(w, l)
        raw_p[name] = p
        holm_detail[name] = {"wins": w, "losses": l, "ties": t, "p_raw": p}
    adj_p = holm_bonferroni(raw_p)
    for name, pa in adj_p.items():
        holm_detail[name]["p_holm"] = pa

    all_inv_ok = all(agg[m]["all_invariants_ok"] for m in mode_names)
    checks = {
        "g4_holm_rm_erad_kn_lt_rm": bool(holm_detail["rm_erad_kn_lt_rm"]["p_holm"] < 0.05),
        "g4_holm_rm_ehk_kn_lt_rm": bool(holm_detail["rm_ehk_kn_lt_rm"]["p_holm"] < 0.05),
        "g4_holm_kneutral_erad_kn_lt_full_mm": bool(holm_detail["kneutral_erad_kn_lt_full_mm"]["p_holm"] < 0.05),
        "g4_holm_mem_bytes_3lvl_lt_2lvl": bool(holm_detail["mem_bytes_3lvl_lt_2lvl"]["p_holm"] < 0.05),
        "g4_tree_invariants_kkt_kneutral_exact": bool(
            all_inv_ok
            and kn["min_dwell"] >= 8.0
            and kn["max_kkt_th"] <= 1e-12
            and kn["max_mom_lift"] <= 1e-13
            and kn["max_split_kin_l2_l1"] <= 1e-12
            and kn["max_split_kin_l1_l0"] <= 1e-12
            and kfm["mean_split_kin_l2_l1"] > 0.0
            and kfm["mean_split_kin_l1_l0"] > 0.0
        ),
        "g4_massive_256_dof_and_memory_compression": bool(
            kn["mean_active_dof"] <= 0.03
            and kn["mean_mem_compression"] >= 12.0
            and kn["mean_work_reduction"] >= 35.0
        ),
        "g4_3lvl_beats_2lvl_by_3x_in_dof_mem_and_work": bool(
            k2["mean_active_dof"] / max(kn["mean_active_dof"], 1e-12) >= 3.0
            and k2["mean_state_bytes"] / max(kn["mean_state_bytes"], 1.0) >= 3.0
            and kn["mean_work_reduction"] / max(k2["mean_work_reduction"], 1e-12) >= 3.0
        ),
        "g4_rm_ratios_strong_at_256": bool(
            rm["e_rad"] / max(kn["e_rad"], 1e-12) >= 1.35
            and rm["e_highk"] / max(kn["e_highk"], 1e-12) >= 1.45
        ),
        "g4_beats_uniform_l2_by_5x": bool(ul2["e_rad"] / max(kn["e_rad"], 1e-12) >= 5.0),
        "g4_active_3lvl_travel_and_splits": bool(
            min(float(r["gt_travel"]) for r in rows) >= 14.0
            and kn["mean_splits_l2_l1"] >= 3.0
            and kn["mean_splits_l1_l0"] >= 15.0
        ),
    }
    return {
        "passed": all(checks.values()),
        "n_worlds": len(rows),
        "mean_travel": float(np.mean([float(r["gt_travel"]) for r in rows])),
        "modes": agg,
        "holm_tests": holm_detail,
        "checks": checks,
    }


def evaluate_suite(spot: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Assemble full 4-gate, 46-check, 14-Holm-test suite verdict."""
    g1_rows = [r for r in records if r["gate"] == "gate1_ode"]
    g2_rows = [r for r in records if r["gate"] == "gate2_recursive_3lvl"]
    g3_rows = [r for r in records if r["gate"] == "gate3_heterogeneous_media"]
    g4_rows = [r for r in records if r["gate"] == "gate4_scale_and_speedup"]

    g1 = score_gate1(spot, g1_rows)
    g2 = score_gate2(g2_rows)
    g3 = score_gate3(g3_rows)
    g4 = score_gate4(g4_rows)
    gates = {
        "gate1_formal_and_ode": g1,
        "gate2_recursive_3lvl": g2,
        "gate3_heterogeneous_media": g3,
        "gate4_scale_and_speedup": g4,
    }
    gates_passed = sum(1 for g in gates.values() if g["passed"])
    checks_passed = sum(sum(1 for v in g["checks"].values() if v) for g in gates.values())
    checks_total = sum(len(g["checks"]) for g in gates.values())
    verdict = "PASS" if (gates_passed == 4 and checks_passed == checks_total) else "FAIL"
    return {
        "verdict": verdict,
        "gates_passed": gates_passed,
        "gates_total": 4,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "gates": gates,
    }
