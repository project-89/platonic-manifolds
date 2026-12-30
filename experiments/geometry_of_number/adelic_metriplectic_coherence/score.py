"""Pre-registered statistical inference, AUROC, and 4-gate verdict engine for Experiment R-J13."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

TIE_TOL: float = 1e-6


def auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC (positive class = True)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    pos = s[y]
    neg = s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0))
    ties = float(np.sum(diff == 0.0))
    return (wins + 0.5 * ties) / float(len(pos) * len(neg))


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


def deterministic_finite_bank_comparison(
    a: Sequence[float],
    b: Sequence[float],
    min_wins: int,
    min_mean_diff: float,
    tie_tol: float = TIE_TOL,
) -> Dict[str, Any]:
    """Deterministic finite-bank comparison (no stochastic i.i.d. coin-flip null claimed)."""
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
    """Compute exact pre-registered checks, Holm families, and 4-gate verdict."""
    # Confirmatory enforces strict alpha = 0.01; --smoke (n=6) uses 0.12 for n=6 sign tests (6/6 => p_holm=0.078125).
    alpha_holm = 0.12 if smoke else 0.01

    # --- GATE 1 (14 checks) ---
    fl = gate1_audit["first_laws"]
    odes = gate1_audit["ode_scales"]
    g1_checks = {
        "g1_weyl_unitary_and_commutator": fl["weyl_unitary_and_commutator_err"] <= 1e-12,
        "g1_normalizer_separation_ok": fl["normalizer_separation_ok"] == 1.0,
        "g1_qr_witness_ladder_and_scrambled": fl["qr_witness_ladder_and_scrambled_ok"] == 1.0,
        "g1_schur_rank_lift_err": fl["schur_rank_lift_err"] <= 1e-14,
        "g1_carry_cocycle_wrap_err": fl["carry_cocycle_wrap_err"] <= 1e-14,
        "g1_adelic_clr_starvation_ok": fl["adelic_clr_starvation_ok"] == 1.0,
        "g1_dft_and_gauss_sum_err": fl["dft_and_gauss_sum_err"] <= 1e-12,
        "g1_hamiltonian_symmetries": (
            fl["hamiltonian_symmetry_err"] <= 1e-14 and fl["hamiltonian_chiral_trs_break"] > 1e-2
        ),
        "g1_gap_ratio_invariance": fl["gap_ratio_invariance_err"] <= 1e-14,
        "g1_ode_zero_work_and_norm": all(o["work_auto"] == 0.0 and o["norm_drift"] <= 1e-12 for o in odes),
        "g1_ode_positive_k_and_ascent": all(o["k_min"] > 1e-4 and o["min_df_m"] > 1e-5 for o in odes),
        "g1_ode_bal_quarter_and_prod": all(o["bal_quarter"] <= 1e-4 and o["bal_prod"] <= 5e-3 for o in odes),
        "g1_ode_rk2_refine_ratio": all(o["refine_ratio_k"] <= 0.30 and o["refine_ratio_psi"] <= 0.30 for o in odes),
        "g1_ode_bit_exact_restore": all(o["restore_diff"] == 0.0 for o in odes),
    }

    # --- GATE 2 (11 checks, 5 Holm tests) ---
    g2_liv = [r["living_adelic_artin_clr"] for r in gate2_rows]
    g2_norm_auroc = float(np.mean([x["norm_auroc"] for x in g2_liv]))
    g2_norm_purity = float(np.mean([x["norm_purity"] for x in g2_liv]))
    g2_artin_f1 = float(np.mean([x["artin_f1"] for x in g2_liv]))
    g2_artin_purity = float(np.mean([x["artin_purity"] for x in g2_liv]))
    g2_scrambled_fp = float(np.mean([r["scrambled_composite_false_ignitions"] for r in gate2_rows]))
    g2_d17_cutoff = 1.0 if all(r["d17_witness_gain"] == 0.0 for r in gate2_rows) else 0.0

    g2_primary = [x["composite_score"] for x in g2_liv]
    g2_holm = apply_holm_bonferroni(
        {
            "vs_frozen_k_arm": exact_paired_sign_test(
                g2_primary, [r["frozen_k_arm"]["composite_score"] for r in gate2_rows]
            ),
            "vs_simple_leaky_arm": exact_paired_sign_test(
                g2_primary, [r["simple_leaky_arm"]["composite_score"] for r in gate2_rows]
            ),
            "vs_commuting_shifts_only_arm": exact_paired_sign_test(
                g2_primary, [r["commuting_shifts_only_arm"]["composite_score"] for r in gate2_rows]
            ),
            "vs_scrambled_order_ablation_arm": exact_paired_sign_test(
                g2_primary, [r["scrambled_order_ablation_arm"]["composite_score"] for r in gate2_rows]
            ),
            "vs_unfiltered_non_affine_arm": exact_paired_sign_test(
                g2_primary, [r["unfiltered_non_affine_arm"]["composite_score"] for r in gate2_rows]
            ),
        },
        alpha=alpha_holm,
    )
    g2_checks = {
        "g2_normalizer_auroc_floor": g2_norm_auroc >= 0.98,
        "g2_normalizer_purity_floor": g2_norm_purity >= 0.95,
        "g2_artin_f1_floor": g2_artin_f1 >= 0.95,
        "g2_artin_purity_floor": g2_artin_purity >= 0.95,
        "g2_honest_scrambled_false_ignitions": g2_scrambled_fp >= 0.50,
        "g2_honest_d17_finite_bank_cutoff": g2_d17_cutoff == 1.0,
        "g2_holm_vs_frozen_k": g2_holm["vs_frozen_k_arm"]["pass"],
        "g2_holm_vs_simple_leaky": g2_holm["vs_simple_leaky_arm"]["pass"],
        "g2_holm_vs_commuting_shifts": g2_holm["vs_commuting_shifts_only_arm"]["pass"],
        "g2_holm_vs_scrambled_order": g2_holm["vs_scrambled_order_ablation_arm"]["pass"],
        "g2_holm_vs_unfiltered_non_affine": g2_holm["vs_unfiltered_non_affine_arm"]["pass"],
    }

    # --- GATE 3 (10 checks, 5 Holm tests) ---
    g3_liv = [r["living_adelic_schur_clr"] for r in gate3_rows]
    g3_exact = float(np.mean([x["exact"] for x in g3_liv]))
    g3_wrap_auroc = float(np.mean([x["wrap_auroc"] for x in g3_liv]))
    g3_local_auroc = float(np.mean([x["local_auroc"] for x in g3_liv]))
    g3_bond_purity = float(np.mean([x["bond_purity"] for x in g3_liv]))
    g3_eval_honest = 1.0 if all(r["eval_count"] == r["n_candidates"] == 96 for r in gate3_rows) else 0.0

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
        "g3_exact_recovery_floor": g3_exact >= 0.95,
        "g3_wrap_alias_auroc_floor": g3_wrap_auroc >= 0.98,
        "g3_local_decoy_auroc_floor": g3_local_auroc >= 0.98,
        "g3_bond_purity_floor": g3_bond_purity >= 0.95,
        "g3_honest_classical_eval_count": g3_eval_honest == 1.0,
        "g3_holm_vs_additive_sum": g3_holm["vs_additive_sum_clr"]["pass"],
        "g3_holm_vs_archimedean_only": g3_holm["vs_archimedean_only_clr"]["pass"],
        "g3_holm_vs_modular_only": g3_holm["vs_modular_only_clr"]["pass"],
        "g3_holm_vs_frozen_k": g3_holm["vs_frozen_k_schur"]["pass"],
        "g3_holm_vs_simple_leaky": g3_holm["vs_simple_leaky_schur"]["pass"],
    }

    # --- GATE 4 (12 deterministic finite-bank checks; zero stochastic sign-test claims on fixed primes) ---
    g4_melted = float(np.mean([r["r_melted_poisson"] for r in gate4_rows]))
    g4_subch = float(np.mean([r["r_subcrit_chiral"] for r in gate4_rows]))
    g4_comm = float(np.mean([r["r_commuting_circ_amp_matched"] for r in gate4_rows]))
    g4_1d = float(np.mean([r["r_1d_chiral_ring"] for r in gate4_rows]))
    g4_frozen = float(np.mean([r["r_frozen_k_chiral"] for r in gate4_rows]))
    g4_frozen_ep = float(np.mean([r["r_frozen_matched_endpoint"] for r in gate4_rows]))
    g4_max_ep_diff = max(float(r["endpoint_equiv_diff"]) for r in gate4_rows)
    g4_goe = float(np.mean([r["r_living_goe"] for r in gate4_rows]))
    g4_gue = float(np.mean([r["r_living_gue"] for r in gate4_rows]))
    g4_max_k_melt = max(float(r["k_melted"]) for r in gate4_rows)
    g4_min_k_liv = min(float(r["k_living"]) for r in gate4_rows)
    g4_max_herm = max(float(r["herm_err"]) for r in gate4_rows)
    g4_max_trs_goe = max(float(r["trs_sym_err_goe"]) for r in gate4_rows)
    g4_min_trs_gue = min(float(r["trs_break_gue"]) for r in gate4_rows)

    g4_comp = {
        "living_goe_vs_melted_poisson": deterministic_finite_bank_comparison(
            [r["r_living_goe"] for r in gate4_rows],
            [r["r_melted_poisson"] for r in gate4_rows],
            min_wins=5 if smoke else 15,
            min_mean_diff=0.09,
        ),
        "living_gue_vs_living_goe": deterministic_finite_bank_comparison(
            [r["r_living_gue"] for r in gate4_rows],
            [r["r_living_goe"] for r in gate4_rows],
            min_wins=5 if smoke else 13,
            min_mean_diff=0.04,
        ),
        "living_gue_vs_subcritical_chiral": deterministic_finite_bank_comparison(
            [r["r_living_gue"] for r in gate4_rows],
            [r["r_subcrit_chiral"] for r in gate4_rows],
            min_wins=6 if smoke else 16,
            min_mean_diff=0.14,
        ),
        "living_gue_vs_frozen_k_chiral": deterministic_finite_bank_comparison(
            [r["r_living_gue"] for r in gate4_rows],
            [r["r_frozen_k_chiral"] for r in gate4_rows],
            min_wins=6 if smoke else 15,
            min_mean_diff=0.12,
        ),
        "living_gue_vs_1d_chiral_ring_matched": deterministic_finite_bank_comparison(
            [r["r_living_gue"] for r in gate4_rows],
            [r["r_1d_chiral_ring"] for r in gate4_rows],
            min_wins=6 if smoke else 15,
            min_mean_diff=0.12,
        ),
    }
    g4_checks = {
        "g4_melted_poisson_band": 0.34 <= g4_melted <= 0.44,
        "g4_commuting_degenerate_ceil": g4_comm <= 0.05,
        "g4_living_goe_band": 0.49 <= g4_goe <= 0.565,
        "g4_living_gue_band": 0.565 <= g4_gue <= 0.635,
        "g4_clr_phase_switch_ok": (g4_max_k_melt <= 1e-3 and g4_min_k_liv >= 2.0),
        "g4_hermitian_and_trs_exact": (
            g4_max_herm <= 1e-13 and g4_max_trs_goe <= 1e-13 and g4_min_trs_gue >= 1.0
        ),
        "g4_frozen_endpoint_equivalence": g4_max_ep_diff <= 1e-12,
        "g4_bank_goe_vs_melted": g4_comp["living_goe_vs_melted_poisson"]["pass"],
        "g4_bank_gue_vs_goe": g4_comp["living_gue_vs_living_goe"]["pass"],
        "g4_bank_gue_vs_subcrit_chiral": g4_comp["living_gue_vs_subcritical_chiral"]["pass"],
        "g4_bank_gue_vs_frozen_k": g4_comp["living_gue_vs_frozen_k_chiral"]["pass"],
        "g4_bank_gue_vs_1d_ring": g4_comp["living_gue_vs_1d_chiral_ring_matched"]["pass"],
    }

    gates = {
        "gate1_first_laws_and_metriplectic": {
            "pass": all(g1_checks.values()),
            "checks": g1_checks,
            "first_laws": fl,
            "ode_scales": odes,
        },
        "gate2_normalizer_and_artin_symmetry_breaking": {
            "pass": all(g2_checks.values()),
            "checks": g2_checks,
            "metrics": {
                "n_worlds": len(gate2_rows),
                "norm_auroc": g2_norm_auroc,
                "norm_purity": g2_norm_purity,
                "artin_f1": g2_artin_f1,
                "artin_purity": g2_artin_purity,
                "living_composite": float(np.mean(g2_primary)),
                "frozen_k_composite": float(np.mean([r["frozen_k_arm"]["composite_score"] for r in gate2_rows])),
                "simple_leaky_composite": float(np.mean([r["simple_leaky_arm"]["composite_score"] for r in gate2_rows])),
                "commuting_shifts_composite": float(np.mean([r["commuting_shifts_only_arm"]["composite_score"] for r in gate2_rows])),
                "scrambled_order_composite": float(np.mean([r["scrambled_order_ablation_arm"]["composite_score"] for r in gate2_rows])),
                "unfiltered_non_affine_composite": float(np.mean([r["unfiltered_non_affine_arm"]["composite_score"] for r in gate2_rows])),
                "scrambled_composite_false_ignitions_mean": g2_scrambled_fp,
                "d17_witness_cutoff_ok": g2_d17_cutoff,
            },
            "holm_tests": g2_holm,
        },
        "gate3_archimedean_modular_schur_holonomy": {
            "pass": all(g3_checks.values()),
            "checks": g3_checks,
            "metrics": {
                "n_worlds": len(gate3_rows),
                "exact_recovery": g3_exact,
                "wrap_auroc": g3_wrap_auroc,
                "local_auroc": g3_local_auroc,
                "bond_purity": g3_bond_purity,
                "living_composite": float(np.mean(g3_primary)),
                "additive_sum_composite": float(np.mean([r["additive_sum_clr"]["composite_score"] for r in gate3_rows])),
                "additive_sum_bond_purity": float(np.mean([r["additive_sum_clr"]["bond_purity"] for r in gate3_rows])),
                "archimedean_only_composite": float(np.mean([r["archimedean_only_clr"]["composite_score"] for r in gate3_rows])),
                "modular_only_composite": float(np.mean([r["modular_only_clr"]["composite_score"] for r in gate3_rows])),
                "frozen_k_composite": float(np.mean([r["frozen_k_schur"]["composite_score"] for r in gate3_rows])),
                "simple_leaky_composite": float(np.mean([r["simple_leaky_schur"]["composite_score"] for r in gate3_rows])),
                "honest_classical_eval_ok": g3_eval_honest,
            },
            "holm_tests": g3_holm,
        },
        "gate4_deterministic_poisson_goe_gue_universality": {
            "pass": all(g4_checks.values()),
            "checks": g4_checks,
            "metrics": {
                "n_worlds": len(gate4_rows),
                "r_melted_poisson_mean": g4_melted,
                "r_subcrit_chiral_mean": g4_subch,
                "r_commuting_circ_amp_matched_mean": g4_comm,
                "r_1d_chiral_ring_mean": g4_1d,
                "r_frozen_k_chiral_mean": g4_frozen,
                "r_frozen_matched_endpoint_mean": g4_frozen_ep,
                "max_endpoint_equiv_diff": g4_max_ep_diff,
                "r_living_goe_mean": g4_goe,
                "r_living_gue_mean": g4_gue,
                "max_k_melted": g4_max_k_melt,
                "min_k_living": g4_min_k_liv,
                "max_herm_err": g4_max_herm,
                "max_trs_sym_err_goe": g4_max_trs_goe,
                "min_trs_break_gue": g4_min_trs_gue,
            },
            "finite_bank_comparisons": g4_comp,
        },
    }

    n_passed = sum(1 for g in gates.values() if g["pass"])
    total_checks = sum(len(g["checks"]) for g in gates.values())
    passed_checks = sum(sum(1 for ok in g["checks"].values() if ok) for g in gates.values())
    all_pass = n_passed == 4
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "gates_passed": n_passed,
        "gates_total": 4,
        "checks_passed": passed_checks,
        "checks_total": total_checks,
        "alpha_holm": alpha_holm,
        "gates": gates,
    }
