"""Pre-registered statistical inference and 4-gate verdict engine for Experiment R-J14."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

TIE_TOL: float = 1e-6


def exact_paired_sign_test(a: Sequence[float], b: Sequence[float], tie_tol: float = TIE_TOL) -> Dict[str, Any]:
    """Exact one-sided paired sign test for H1: a > b (excluding |a - b| <= tie_tol)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    wins = int(np.sum(diff > tie_tol))
    losses = int(np.sum(diff < -tie_tol))
    ties = int(len(diff) - wins - losses)
    n_eff = wins + losses
    if n_eff == 0:
        p_raw = 1.0
    else:
        p_raw = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1)) / float(2 ** n_eff)
    return {
        "n": int(len(diff)),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(np.mean(aa)),
        "mean_b": float(np.mean(bb)),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "p_raw": float(p_raw),
    }


def apply_holm_bonferroni(tests: Dict[str, Dict[str, Any]], alpha: float = 0.01) -> Dict[str, Dict[str, Any]]:
    """Step-down Holm-Bonferroni family-wise adjustment across a gate's primary tests."""
    names = list(tests.keys())
    m = len(names)
    order = sorted(names, key=lambda k: (tests[k]["p_raw"], k))
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank, name in enumerate(order):
        mult = m - rank
        p_adj = min(1.0, max(running_max, tests[name]["p_raw"] * mult))
        running_max = p_adj
        rec = dict(tests[name])
        rec["p_holm"] = float(p_adj)
        rec["pass"] = bool((p_adj < alpha) and (rec["mean_diff"] > 0.0))
        out[name] = rec
    return {k: out[k] for k in names}


def deterministic_bank_gt(
    a: Sequence[float],
    b: Sequence[float],
    min_wins: int,
    min_mean_diff: float,
    tie_tol: float = TIE_TOL,
) -> Dict[str, Any]:
    """Deterministic finite-bank comparison for H: a > b (zero stochastic null claimed)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    wins = int(np.sum(diff > tie_tol))
    losses = int(np.sum(diff < -tie_tol))
    ties = int(len(diff) - wins - losses)
    mean_diff = float(np.mean(diff))
    return {
        "n": int(len(diff)),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "min_wins_required": int(min_wins),
        "mean_a": float(np.mean(aa)),
        "mean_b": float(np.mean(bb)),
        "mean_diff": mean_diff,
        "median_diff": float(np.median(diff)),
        "min_mean_diff_required": float(min_mean_diff),
        "pass": bool((wins >= min_wins) and (mean_diff >= min_mean_diff)),
    }


def evaluate_all_gates(
    gate1_audit: Dict[str, Any],
    gate2_rows: List[Dict[str, Any]],
    gate3_rows: List[Dict[str, Any]],
    gate4_rows: List[Dict[str, Any]],
    smoke: bool = False,
) -> Dict[str, Any]:
    """Compute exact pre-registered checks, Holm families (Gates 2-3), and 4-gate verdict."""
    alpha_holm = 0.12 if smoke else 0.01

    # --- GATE 1 (12 checks) ---
    sc = gate1_audit["spot_checks"]
    odes = gate1_audit["ode_scales"]
    g1_checks = {
        "g1_am_gm_window_ok": sc["am_gm_window_ok"] == 1.0,
        "g1_full_h3_symmetries": sc["full_h3_symmetry_err"] <= 1e-14 and sc["full_h3_chiral_trs_break"] > 1.0,
        "g1_mixed_6ch_commutators": sc["mixed_6ch_commutator_err"] <= 1e-14,
        "g1_wigner_repulsion_order": sc["wigner_repulsion_order_ok"] == 1.0,
        "g1_number_variance_picket": sc["number_variance_picket_err"] <= 1e-14,
        "g1_ode_zero_work_and_norm": all(o["work_auto"] == 0.0 and o["norm_drift"] <= 1e-12 for o in odes),
        "g1_ode_positive_k_and_ascent": all(o["k_min"] > 1e-4 and o["min_df_m"] > 1e-5 for o in odes),
        "g1_ode_bal_quarter_and_prod": all(o["bal_quarter"] <= 1e-4 and o["bal_prod"] <= 5e-3 for o in odes),
        "g1_ode_rk2_refine_k": all(o["refine_ratio_k"] <= 0.30 for o in odes),
        "g1_ode_rk2_refine_psi": all(o["refine_ratio_psi"] <= 0.30 for o in odes),
        "g1_ode_bit_exact_restore": all(o["restore_diff"] == 0.0 for o in odes),
        "g1_ode_three_scales_present": len(odes) == 3,
    }

    # --- GATE 2 (10 checks, 5 Holm tests; blind contiguous window AM-GM single-target) ---
    g2_liv = [r["living_blind_schur_clr"] for r in gate2_rows]
    g2_add = [r["additive_sum_clr"] for r in gate2_rows]
    g2_exact = float(np.mean([x["exact"] for x in g2_liv]))
    g2_add_exact = float(np.mean([x["exact"] for x in g2_add]))
    g2_purity = float(np.mean([x["bond_purity"] for x in g2_liv]))
    g2_center_exact = float(np.mean([r["center_oracle_exact"] for r in gate2_rows]))
    g2_eval_ok = 1.0 if all(r["eval_count"] == 2400 for r in gate2_rows) else 0.0

    g2_primary = [x["composite_score"] for x in g2_liv]
    g2_holm = apply_holm_bonferroni(
        {
            "vs_additive_sum_clr": exact_paired_sign_test(
                g2_primary, [r["additive_sum_clr"]["composite_score"] for r in gate2_rows]
            ),
            "vs_archimedean_only_clr": exact_paired_sign_test(
                g2_primary, [r["archimedean_only_clr"]["composite_score"] for r in gate2_rows]
            ),
            "vs_modular_only_clr": exact_paired_sign_test(
                g2_primary, [r["modular_only_clr"]["composite_score"] for r in gate2_rows]
            ),
            "vs_frozen_k_schur": exact_paired_sign_test(
                g2_primary, [r["frozen_k_schur"]["composite_score"] for r in gate2_rows]
            ),
            "vs_simple_leaky_schur": exact_paired_sign_test(
                g2_primary, [r["simple_leaky_schur"]["composite_score"] for r in gate2_rows]
            ),
        },
        alpha=alpha_holm,
    )
    g2_checks = {
        "g2_exact_recovery_floor": g2_exact >= 0.95,
        "g2_bond_purity_floor": g2_purity >= 0.95,
        "g2_exact_beats_additive_point_est": (g2_exact - g2_add_exact) >= 0.50,
        "g2_honest_blind_eval_count": g2_eval_ok == 1.0,
        "g2_honest_center_oracle_blind": g2_center_exact <= 0.05,
        "g2_holm_vs_additive_sum": g2_holm["vs_additive_sum_clr"]["pass"],
        "g2_holm_vs_archimedean_only": g2_holm["vs_archimedean_only_clr"]["pass"],
        "g2_holm_vs_modular_only": g2_holm["vs_modular_only_clr"]["pass"],
        "g2_holm_vs_frozen_k": g2_holm["vs_frozen_k_schur"]["pass"],
        "g2_holm_vs_simple_leaky": g2_holm["vs_simple_leaky_schur"]["pass"],
    }

    # --- GATE 3 (10 checks, 5 Holm tests; blind contiguous window 2-target superposition) ---
    g3_liv = [r["living_blind_schur_clr"] for r in gate3_rows]
    g3_add = [r["additive_sum_clr"] for r in gate3_rows]
    g3_f1 = float(np.mean([x["target_f1"] for x in g3_liv]))
    g3_add_f1 = float(np.mean([x["target_f1"] for x in g3_add]))
    g3_exact_both = float(np.mean([x["exact_both"] for x in g3_liv]))
    g3_purity = float(np.mean([x["bond_purity"] for x in g3_liv]))
    g3_eval_ok = 1.0 if all(r["eval_count"] == 2400 for r in gate3_rows) else 0.0

    g3_primary = [x["composite_score"] for x in g3_liv]
    g3_holm = apply_holm_bonferroni(
        {
            "vs_additive_sum_clr": exact_paired_sign_test(
                g3_primary, [r["additive_sum_clr"]["composite_score"] for r in gate3_rows]
            ),
            "vs_archimedean_only_clr": exact_paired_sign_test(
                g3_primary, [r["archimedean_only_clr"]["composite_score"] for r in gate3_rows]
            ),
            "vs_modular_only_clr": exact_paired_sign_test(
                g3_primary, [r["modular_only_clr"]["composite_score"] for r in gate3_rows]
            ),
            "vs_frozen_k_schur": exact_paired_sign_test(
                g3_primary, [r["frozen_k_schur"]["composite_score"] for r in gate3_rows]
            ),
            "vs_simple_leaky_schur": exact_paired_sign_test(
                g3_primary, [r["simple_leaky_schur"]["composite_score"] for r in gate3_rows]
            ),
        },
        alpha=alpha_holm,
    )
    g3_checks = {
        "g3_target_f1_floor": g3_f1 >= 0.95,
        "g3_bond_purity_floor": g3_purity >= 0.95,
        "g3_exact_both_targets_floor": g3_exact_both >= 0.90,
        "g3_f1_beats_additive": (g3_f1 - g3_add_f1) >= 0.40,
        "g3_honest_blind_eval_count": g3_eval_ok == 1.0,
        "g3_holm_vs_additive_sum": g3_holm["vs_additive_sum_clr"]["pass"],
        "g3_holm_vs_archimedean_only": g3_holm["vs_archimedean_only_clr"]["pass"],
        "g3_holm_vs_modular_only": g3_holm["vs_modular_only_clr"]["pass"],
        "g3_holm_vs_frozen_k": g3_holm["vs_frozen_k_schur"]["pass"],
        "g3_holm_vs_simple_leaky": g3_holm["vs_simple_leaky_schur"]["pass"],
    }

    # --- GATE 4 (16 deterministic checks; 4 orthogonal RMT diagnostics + 6-ch purification) ---
    n4 = len(gate4_rows)
    r_melt = [r["melted"]["r_mean"] for r in gate4_rows]
    r_subch = [r["r_subcrit_chiral"] for r in gate4_rows]
    r_comm = [r["r_commuting_circ_amp_matched"] for r in gate4_rows]
    r_ring = [r["ring_1d"]["r_mean"] for r in gate4_rows]
    r_froz0 = [r["r_frozen_k0_chiral"] for r in gate4_rows]
    r_bmix = [r["r_blind_mixed_6ch"] for r in gate4_rows]
    r_goe = [r["living_goe"]["r_mean"] for r in gate4_rows]
    r_gue = [r["living_gue"]["r_mean"] for r in gate4_rows]
    r_x015 = [r["r_flux_015"] for r in gate4_rows]
    r_x040 = [r["r_flux_040"] for r in gate4_rows]

    p_melt = [r["melted"]["p_small_025"] for r in gate4_rows]
    p_goe = [r["living_goe"]["p_small_025"] for r in gate4_rows]
    p_gue = [r["living_gue"]["p_small_025"] for r in gate4_rows]

    s2_melt = [r["melted"]["sigma2_l3"] for r in gate4_rows]
    s2_ring = [r["ring_1d"]["sigma2_l3"] for r in gate4_rows]
    s2_goe = [r["living_goe"]["sigma2_l3"] for r in gate4_rows]
    s2_gue = [r["living_gue"]["sigma2_l3"] for r in gate4_rows]

    ks_melt_pois = sum(1 for r in gate4_rows if r["melted"]["ks_class"] == "POISSON")
    ks_sym_goe = sum(1 for r in gate4_rows if r["living_goe"]["ks_class"] == "GOE")
    ks_ch_gue = sum(1 for r in gate4_rows if r["living_gue"]["ks_class"] == "GUE")

    g4_bank = {
        "r_goe_vs_melted": deterministic_bank_gt(r_goe, r_melt, 5 if smoke else 23, 0.10),
        "r_gue_vs_goe": deterministic_bank_gt(r_gue, r_goe, 5 if smoke else 21, 0.045),
        "r_gue_vs_subcrit_chiral": deterministic_bank_gt(r_gue, r_subch, 6 if smoke else 24, 0.15),
        "r_gue_vs_frozen_k0": deterministic_bank_gt(r_gue, r_froz0, 6 if smoke else 24, 0.10),
        "r_gue_vs_1d_ring": deterministic_bank_gt(r_gue, r_ring, 6 if smoke else 24, 0.15),
        "small_gap_melted_gt_goe": deterministic_bank_gt(p_melt, p_goe, 6 if smoke else 24, 0.08),
        "small_gap_goe_gt_gue": deterministic_bank_gt(p_goe, p_gue, 5 if smoke else 20, 0.02),
        "rigidity_melted_gt_goe": deterministic_bank_gt(s2_melt, s2_goe, 6 if smoke else 24, 0.80),
        "rigidity_1d_ring_gt_gue": deterministic_bank_gt(s2_ring, s2_gue, 6 if smoke else 24, 0.50),
    }

    max_k_melt = max(float(r["k_melted_max"]) for r in gate4_rows)
    max_k_shift = max(float(r["k_shift_max"]) for r in gate4_rows)
    min_k_weyl = min(float(r["k_weyl_min"]) for r in gate4_rows)
    min_w_pur = min(float(r["weyl_channel_purity"]) for r in gate4_rows)
    max_herm = max(float(r["herm_err"]) for r in gate4_rows)
    max_trs_goe = max(float(r["trs_sym_err_goe"]) for r in gate4_rows)
    min_trs_gue = min(float(r["trs_break_gue"]) for r in gate4_rows)
    max_ep_diff = max(float(r["endpoint_equiv_diff"]) for r in gate4_rows)

    min_unfold_diff = min(
        min(float(r[k]["min_unfolded_diff"]) for k in ("melted", "ring_1d", "living_goe", "living_gue"))
        for r in gate4_rows
    )

    g4_checks = {
        "g4_mixed_6ch_autonomous_purification": (
            max_k_shift <= 1e-3 and min_k_weyl >= 2.0 and min_w_pur >= 0.9999 and max_k_melt <= 1e-3
        ),
        "g4_full_h3_symmetries_and_endpoint_equiv": (
            max_herm <= 1e-13
            and max_trs_goe <= 1e-13
            and min_trs_gue >= 1.0
            and max_ep_diff <= 1e-12
            and min_unfold_diff > 0.0
        ),
        "g4_r_reference_bands": (
            0.35 <= float(np.mean(r_melt)) <= 0.43
            and float(np.mean(r_comm)) <= 0.05
            and 0.50 <= float(np.mean(r_goe)) <= 0.56
            and 0.57 <= float(np.mean(r_gue)) <= 0.63
        ),
        "g4_bank_r_goe_vs_melted": g4_bank["r_goe_vs_melted"]["pass"],
        "g4_bank_r_gue_vs_goe": g4_bank["r_gue_vs_goe"]["pass"],
        "g4_bank_r_gue_vs_subcrit_chiral": g4_bank["r_gue_vs_subcrit_chiral"]["pass"],
        "g4_bank_r_gue_vs_frozen_k0": g4_bank["r_gue_vs_frozen_k0"]["pass"],
        "g4_bank_r_gue_vs_1d_ring": g4_bank["r_gue_vs_1d_ring"]["pass"],
        "g4_small_gap_repulsion_hierarchy": (
            float(np.mean(p_melt)) >= 0.16 and float(np.mean(p_goe)) <= 0.075 and float(np.mean(p_gue)) <= 0.030
        ),
        "g4_bank_small_gap_goe_lt_melted": g4_bank["small_gap_melted_gt_goe"]["pass"],
        "g4_bank_small_gap_gue_lt_goe": g4_bank["small_gap_goe_gt_gue"]["pass"],
        "g4_ks_3x3_ensemble_classification": (
            ks_melt_pois >= (5 if smoke else 22)
            and ks_sym_goe >= (5 if smoke else 20)
            and ks_ch_gue >= (4 if smoke else 20)
        ),
        "g4_rigidity_sigma2_bands": (
            float(np.mean(s2_melt)) >= 1.80
            and float(np.mean(s2_goe)) <= 0.90
            and float(np.mean(s2_gue)) <= 0.65
        ),
        "g4_bank_rigidity_goe_lt_melted": g4_bank["rigidity_melted_gt_goe"]["pass"],
        "g4_bank_rigidity_gue_lt_1d_ring": (
            g4_bank["rigidity_1d_ring_gt_gue"]["pass"] and float(np.mean(s2_gue)) < float(np.mean(s2_goe))
        ),
        "g4_flux_crossover_ordered": (
            float(np.mean(r_goe)) < float(np.mean(r_x015)) < float(np.mean(r_x040)) < float(np.mean(r_gue))
            and float(np.mean(r_x040)) > float(np.mean(r_goe)) + 0.04
        ),
    }

    gates = {
        "gate1_spot_checks_and_metriplectic": {
            "pass": all(g1_checks.values()),
            "checks": g1_checks,
            "spot_checks": sc,
            "ode_scales": odes,
        },
        "gate2_blind_window_amgm_single_target": {
            "pass": all(g2_checks.values()),
            "checks": g2_checks,
            "metrics": {
                "n_worlds": len(gate2_rows),
                "living_exact": g2_exact,
                "living_bond_purity": g2_purity,
                "living_composite": float(np.mean(g2_primary)),
                "additive_exact": g2_add_exact,
                "additive_bond_purity": float(np.mean([x["bond_purity"] for x in g2_add])),
                "additive_composite": float(np.mean([x["composite_score"] for x in g2_add])),
                "archimedean_only_exact": float(np.mean([r["archimedean_only_clr"]["exact"] for r in gate2_rows])),
                "modular_only_exact": float(np.mean([r["modular_only_clr"]["exact"] for r in gate2_rows])),
                "simple_leaky_exact": float(np.mean([r["simple_leaky_schur"]["exact"] for r in gate2_rows])),
                "simple_leaky_bond_purity": float(np.mean([r["simple_leaky_schur"]["bond_purity"] for r in gate2_rows])),
                "frozen_k_bond_purity": float(np.mean([r["frozen_k_schur"]["bond_purity"] for r in gate2_rows])),
                "center_oracle_exact": g2_center_exact,
                "honest_blind_eval_ok": g2_eval_ok,
            },
            "holm_tests": g2_holm,
        },
        "gate3_blind_window_multi_target": {
            "pass": all(g3_checks.values()),
            "checks": g3_checks,
            "metrics": {
                "n_worlds": len(gate3_rows),
                "living_target_f1": g3_f1,
                "living_exact_both": g3_exact_both,
                "living_bond_purity": g3_purity,
                "living_composite": float(np.mean(g3_primary)),
                "additive_target_f1": g3_add_f1,
                "additive_bond_purity": float(np.mean([x["bond_purity"] for x in g3_add])),
                "additive_composite": float(np.mean([x["composite_score"] for x in g3_add])),
                "simple_leaky_target_f1": float(np.mean([r["simple_leaky_schur"]["target_f1"] for r in gate3_rows])),
                "simple_leaky_bond_purity": float(np.mean([r["simple_leaky_schur"]["bond_purity"] for r in gate3_rows])),
                "archimedean_only_f1": float(np.mean([r["archimedean_only_clr"]["target_f1"] for r in gate3_rows])),
                "modular_only_f1": float(np.mean([r["modular_only_clr"]["target_f1"] for r in gate3_rows])),
                "frozen_k_f1": float(np.mean([r["frozen_k_schur"]["target_f1"] for r in gate3_rows])),
                "honest_blind_eval_ok": g3_eval_ok,
            },
            "holm_tests": g3_holm,
        },
        "gate4_multi_diagnostic_spectral_bank": {
            "pass": all(g4_checks.values()),
            "checks": g4_checks,
            "metrics": {
                "n_clocks": n4,
                "max_k_melted": max_k_melt,
                "max_k_shift": max_k_shift,
                "min_k_weyl": min_k_weyl,
                "min_weyl_channel_purity": min_w_pur,
                "max_herm_err": max_herm,
                "max_trs_sym_err_goe": max_trs_goe,
                "min_trs_break_gue": min_trs_gue,
                "max_endpoint_equiv_diff": max_ep_diff,
                "min_unfolded_diff": min_unfold_diff,
                "r_commuting_circ_mean": float(np.mean(r_comm)),
                "r_melted_mean": float(np.mean(r_melt)),
                "r_subcrit_chiral_mean": float(np.mean(r_subch)),
                "r_1d_ring_mean": float(np.mean(r_ring)),
                "r_frozen_k0_mean": float(np.mean(r_froz0)),
                "r_frozen_k0_weyl_only_mean": float(np.mean([r["r_frozen_k0_weyl_only"] for r in gate4_rows])),
                "r_blind_mixed_6ch_mean": float(np.mean(r_bmix)),
                "r_living_goe_mean": float(np.mean(r_goe)),
                "r_flux_015_mean": float(np.mean(r_x015)),
                "r_flux_040_mean": float(np.mean(r_x040)),
                "r_living_gue_mean": float(np.mean(r_gue)),
                "p_small_melted_mean": float(np.mean(p_melt)),
                "p_small_goe_mean": float(np.mean(p_goe)),
                "p_small_gue_mean": float(np.mean(p_gue)),
                "ks_melted_as_poisson": int(ks_melt_pois),
                "ks_sym_as_goe": int(ks_sym_goe),
                "ks_chiral_as_gue": int(ks_ch_gue),
                "ks_goe_mean_on_sym": float(np.mean([r["living_goe"]["ks_goe"] for r in gate4_rows])),
                "ks_gue_mean_on_chiral": float(np.mean([r["living_gue"]["ks_gue"] for r in gate4_rows])),
                "sigma2_melted_mean": float(np.mean(s2_melt)),
                "sigma2_1d_ring_mean": float(np.mean(s2_ring)),
                "sigma2_goe_mean": float(np.mean(s2_goe)),
                "sigma2_gue_mean": float(np.mean(s2_gue)),
            },
            "finite_bank_comparisons": g4_bank,
        },
    }

    n_passed = sum(1 for g in gates.values() if g["pass"])
    total_checks = sum(len(g["checks"]) for g in gates.values())
    passed_checks = sum(sum(1 for ok in g["checks"].values() if ok) for g in gates.values())
    return {
        "verdict": "PASS" if n_passed == 4 else "FAIL",
        "gates_passed": n_passed,
        "gates_total": 4,
        "checks_passed": passed_checks,
        "checks_total": total_checks,
        "alpha_holm": alpha_holm,
        "gates": gates,
    }
