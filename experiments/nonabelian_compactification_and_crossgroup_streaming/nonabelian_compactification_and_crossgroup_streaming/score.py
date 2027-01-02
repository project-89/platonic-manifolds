"""Exact Pre-Registered Statistical Scoring & 5-Gate Verdict Engine for Experiment NA-3.

Implements:
- Exact one-sided paired sign-flip test over non-tied worlds (binom(n_eff, k) / 2^{n_eff}).
- Step-down Holm-Bonferroni multiple-testing correction across 4 pre-registered families (16 tests).
- Exact evaluation of all 5 pre-registered confirmatory gates (25 checks total).
"""

from __future__ import annotations

from math import comb
from typing import Dict, List, Sequence, Tuple

import numpy as np


def exact_paired_sign_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    tol: float = 1e-12,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Exact one-sided paired sign test for H1: a > b (excluding exact ties within `tol`)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.ndim != 1 or len(xa) == 0:
        raise ValueError("Paired arrays must be non-empty 1-D arrays of identical length")
    diffs = xa - xb
    wins = int(np.sum(diffs > tol))
    losses = int(np.sum(diffs < -tol))
    ties = int(len(diffs) - wins - losses)
    n_eff = wins + losses
    if n_eff == 0:
        p_raw = 1.0
    else:
        p_raw = sum(comb(n_eff, k) for k in range(wins, n_eff + 1)) / float(2 ** n_eff)
    return {
        "n": int(len(diffs)),
        "n_eff": int(n_eff),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "mean_diff": float(np.mean(diffs)),
        "min_diff": float(np.min(diffs)),
        "max_diff": float(np.max(diffs)),
        "p_raw": float(p_raw),
        "pass_raw": bool(p_raw < alpha),
    }


def apply_holm_bonferroni(
    tests: List[Tuple[str, Dict[str, object]]],
    *,
    alpha: float = 0.05,
) -> List[Dict[str, object]]:
    """Apply exact step-down Holm-Bonferroni correction across a family of tests."""
    m = len(tests)
    indexed = sorted(enumerate(tests), key=lambda kv: (float(kv[1][1]["p_raw"]), kv[0]))
    out: List[Dict[str, object]] = [{} for _ in range(m)]
    running_max = 0.0
    for rank, (orig_idx, (tid, res)) in enumerate(indexed):
        p_adj = min(1.0, float(res["p_raw"]) * float(m - rank))
        running_max = max(running_max, p_adj)
        rec = dict(res)
        rec.pop("pass_raw", None)
        rec["id"] = tid
        rec["p_holm"] = float(running_max)
        rec["pass"] = bool(running_max < alpha)
        out[orig_idx] = rec
    return out


def evaluate_suite(
    world_rows: List[Dict[str, object]],
    theorem_witnesses: Dict[str, object],
    equiv_checks: Dict[str, object],
    *,
    split: str,
    git_head: str,
    git_dirty: bool,
    config_dict: Dict[str, object],
    env_info: Dict[str, object] | None = None,
) -> Dict[str, object]:
    """Compute exact 5-gate confirmatory verdict from raw per-world records."""
    g1_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate1_formal_and_dim_sweep"],
        key=lambda r: str(r["world_id"]),
    )
    g2_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate2_expansion_isolator"],
        key=lambda r: str(r["world_id"]),
    )
    g3_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate3_compactification_isolator"],
        key=lambda r: str(r["world_id"]),
    )
    g4_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate4_partial_factor_quarantine"],
        key=lambda r: str(r["world_id"]),
    )
    g5_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate5_crossgroup_streaming"],
        key=lambda r: str(r["world_id"]),
    )

    if (
        len(g1_rows) != 4
        or len(g2_rows) != 8
        or len(g3_rows) != 8
        or len(g4_rows) != 8
        or len(g5_rows) != 8
    ):
        raise RuntimeError(
            f"Unexpected world counts: G1={len(g1_rows)}, G2={len(g2_rows)}, "
            f"G3={len(g3_rows)}, G4={len(g4_rows)}, G5={len(g5_rows)}"
        )

    # ------------------------------------------------------------------
    # Gate 1: Formal Foundations, Gauge/Perm Equivariance, & Dimensional Phase-Boundary Sweep
    # ------------------------------------------------------------------
    w_pass = int(theorem_witnesses["n_passed"])
    w_tot = int(theorem_witnesses["n_total"])
    gauge_pos_err = max(
        float(equiv_checks["kk_gauge_pos_err"]),
        float(equiv_checks["thermo_gauge_pos_err"]),
    )
    gauge_neg_err = max(
        float(equiv_checks["kk_gauge_neg_err"]),
        float(equiv_checks["thermo_gauge_neg_err"]),
    )
    perm_kk_err = float(equiv_checks["kk_production_perm_err"])
    perm_stream_err = float(equiv_checks["stream_production_perm_err"])

    g1_so_err = max(
        max(
            float(r["methods"]["kk_k4"]["phase1_max_so_det_err"]),
            float(r["methods"]["kk_k_halfN"]["phase1_max_so_det_err"]),
            float(r["methods"]["stay_k_halfN"]["phase1_max_so_det_err"]),
        )
        for r in g1_rows
    )
    g1_stay_k4 = [float(r["methods"]["stay_k4"]["unseen_4hop_acc"]) for r in g1_rows]
    g1_stay_halfN = [float(r["methods"]["stay_k_halfN"]["unseen_4hop_acc"]) for r in g1_rows]
    g1_kk_halfN = [float(r["methods"]["kk_k_halfN"]["unseen_4hop_acc"]) for r in g1_rows]
    g1_kk_k0 = [float(r["methods"]["kk_k0"]["unseen_4hop_acc"]) for r in g1_rows]
    g1_kk_k4 = [float(r["methods"]["kk_k4"]["unseen_4hop_acc"]) for r in g1_rows]
    g1_stay_drop = [s4 - sh for s4, sh in zip(g1_stay_k4, g1_stay_halfN)]
    g1_stay_drop_from_k0 = [k0 - sh for k0, sh in zip(g1_kk_k0, g1_stay_halfN)]

    g1_checks = {
        "theorem_witnesses_6_of_6": (w_pass == 6 and w_tot == 6),
        "gauge_invariance_both_det_signs_and_so_le_1e12": (
            gauge_pos_err <= 1e-12 and gauge_neg_err <= 1e-12 and g1_so_err <= 1e-12
        ),
        "production_perm_equivariance_both_solvers_le_1e10": (
            perm_kk_err <= 1e-10 and perm_stream_err <= 1e-10
        ),
        "stay_lifted_overexpansion_drop_all_4_worlds": (
            all(d >= 0.20 for d in g1_stay_drop)
            and float(np.mean(g1_stay_k4)) >= 0.80
            and float(np.mean(g1_stay_halfN)) <= 0.55
        ),
        "compactified_beats_stay_at_halfN_all_4_and_k4_ge_0p90": (
            float(np.mean(g1_kk_k4)) >= 0.90
            and all(c > s + 0.10 for c, s in zip(g1_kk_halfN, g1_stay_halfN))
            and (float(np.mean(g1_kk_halfN)) - float(np.mean(g1_stay_halfN))) >= 0.25
        ),
    }
    gate1 = {
        "pass": all(g1_checks.values()),
        "checks": g1_checks,
        "metrics": {
            "witness_pass_count": w_pass,
            "witness_total": w_tot,
            "max_gauge_pos_err": gauge_pos_err,
            "max_gauge_neg_err": gauge_neg_err,
            "g1_phase1_max_so_det_err": g1_so_err,
            "kk_production_perm_err": perm_kk_err,
            "stream_production_perm_err": perm_stream_err,
            "kk_k0_mean_4hop": float(np.mean(g1_kk_k0)),
            "kk_k4_mean_4hop": float(np.mean(g1_kk_k4)),
            "kk_halfN_mean_4hop": float(np.mean(g1_kk_halfN)),
            "stay_k4_mean_4hop": float(np.mean(g1_stay_k4)),
            "stay_halfN_mean_4hop": float(np.mean(g1_stay_halfN)),
            "stay_min_overexpansion_drop_from_k4": float(min(g1_stay_drop)),
            "stay_min_overexpansion_drop_from_k0": float(min(g1_stay_drop_from_k0)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 2: Pillar I Expansion Isolator (Clean Hard G2 Composites, k = 4, N = 8)
    # ------------------------------------------------------------------
    g2_kk_atom = [float(r["methods"]["living_kk_lift"]["held_atomic_acc"]) for r in g2_rows]
    g2_kk_cross = [float(r["methods"]["living_kk_lift"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_kk_rep_mean = [float(r["methods"]["living_kk_lift"]["replica_mean_cross_acc"]) for r in g2_rows]
    g2_kk_perf = sum(int(r["methods"]["living_kk_lift"]["n_perfect_replicas"]) for r in g2_rows)
    g2_kk_so_err = max(float(r["methods"]["living_kk_lift"]["phase1_max_so_det_err"]) for r in g2_rows)

    g2_stay_atom = [float(r["methods"]["stay_lifted"]["held_atomic_acc"]) for r in g2_rows]
    g2_stay_cross = [float(r["methods"]["stay_lifted"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_stay_rep_mean = [float(r["methods"]["stay_lifted"]["replica_mean_cross_acc"]) for r in g2_rows]
    g2_stay_perf = sum(int(r["methods"]["stay_lifted"]["n_perfect_replicas"]) for r in g2_rows)
    g2_stay_so_err = max(float(r["methods"]["stay_lifted"]["phase1_max_so_det_err"]) for r in g2_rows)

    g2_nat_atom = [float(r["methods"]["native_r_matched_sched"]["held_atomic_acc"]) for r in g2_rows]
    g2_nat_cross = [float(r["methods"]["native_r_matched_sched"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_nat_rep_mean = [float(r["methods"]["native_r_matched_sched"]["replica_mean_cross_acc"]) for r in g2_rows]
    g2_nat_perf = sum(int(r["methods"]["native_r_matched_sched"]["n_perfect_replicas"]) for r in g2_rows)

    g2_natso_atom = [float(r["methods"]["native_so_matched_sched"]["held_atomic_acc"]) for r in g2_rows]
    g2_natso_cross = [float(r["methods"]["native_so_matched_sched"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_natso_rep_mean = [float(r["methods"]["native_so_matched_sched"]["replica_mean_cross_acc"]) for r in g2_rows]
    g2_natso_perf = sum(int(r["methods"]["native_so_matched_sched"]["n_perfect_replicas"]) for r in g2_rows)
    g2_natso_so_err = max(float(r["methods"]["native_so_matched_sched"]["phase1_max_so_det_err"]) for r in g2_rows)

    g2_ab_cross = [float(r["methods"]["abelian_kk_lift"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_dl_atom = [float(r["methods"]["direct_lookup"]["held_atomic_acc"]) for r in g2_rows]
    g2_dl_cross = [float(r["methods"]["direct_lookup"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_cl_cross = [float(r["methods"]["commuting_lookup"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_tot_reps = sum(int(r["methods"]["living_kk_lift"]["n_replicas"]) for r in g2_rows)

    holm_f1 = apply_holm_bonferroni([
        ("F1_1_kk_vs_abelian_cross_factor", exact_paired_sign_test(g2_kk_cross, g2_ab_cross)),
        ("F1_2_kk_vs_native_replica_mean_cross", exact_paired_sign_test(g2_kk_rep_mean, g2_nat_rep_mean)),
        ("F1_3_stay_vs_native_replica_mean_cross", exact_paired_sign_test(g2_stay_rep_mean, g2_nat_rep_mean)),
        ("F1_4_stay_vs_abelian_cross_factor", exact_paired_sign_test(g2_stay_cross, g2_ab_cross)),
    ])
    kk_vs_natso = exact_paired_sign_test(g2_kk_rep_mean, g2_natso_rep_mean)
    stay_vs_natso = exact_paired_sign_test(g2_stay_rep_mean, g2_natso_rep_mean)

    g2_checks = {
        "kk_and_stay_mean_atomic_and_cross_ge_0p90": (
            float(np.mean(g2_kk_atom)) >= 0.90
            and float(np.mean(g2_kk_cross)) >= 0.90
            and float(np.mean(g2_stay_atom)) >= 0.90
            and float(np.mean(g2_stay_cross)) >= 0.90
        ),
        "phase1_so_det_err_le_1e12": max(g2_kk_so_err, g2_stay_so_err, g2_natso_so_err) <= 1e-12,
        "both_kk_and_stay_yield_ge_1p8x_native_O_and_SO_matched": (
            float(g2_kk_perf) >= 1.8 * float(max(1, g2_nat_perf))
            and float(g2_stay_perf) >= 1.8 * float(max(1, g2_nat_perf))
            and float(g2_kk_perf) >= 1.8 * float(max(1, g2_natso_perf))
            and float(g2_stay_perf) >= 1.8 * float(max(1, g2_natso_perf))
            and int(kk_vs_natso["wins"]) >= 7
            and int(stay_vs_natso["wins"]) >= 7
        ),
        "lookup_direct_and_commuting_eq_0": (
            max(g2_dl_atom) == 0.0 and max(g2_dl_cross) == 0.0 and max(g2_cl_cross) == 0.0
        ),
        "holm_family1_all_4_pass": all(t["pass"] for t in holm_f1),
    }
    gate2 = {
        "pass": all(g2_checks.values()),
        "checks": g2_checks,
        "holm_family1": holm_f1,
        "metrics": {
            "kk_mean_atomic": float(np.mean(g2_kk_atom)),
            "kk_mean_cross": float(np.mean(g2_kk_cross)),
            "kk_replica_mean_cross": float(np.mean(g2_kk_rep_mean)),
            "kk_total_perfect_replicas": int(g2_kk_perf),
            "stay_mean_atomic": float(np.mean(g2_stay_atom)),
            "stay_mean_cross": float(np.mean(g2_stay_cross)),
            "stay_replica_mean_cross": float(np.mean(g2_stay_rep_mean)),
            "stay_total_perfect_replicas": int(g2_stay_perf),
            "native_mean_atomic": float(np.mean(g2_nat_atom)),
            "native_mean_cross": float(np.mean(g2_nat_cross)),
            "native_replica_mean_cross": float(np.mean(g2_nat_rep_mean)),
            "native_total_perfect_replicas": int(g2_nat_perf),
            "native_so_mean_atomic": float(np.mean(g2_natso_atom)),
            "native_so_mean_cross": float(np.mean(g2_natso_cross)),
            "native_so_replica_mean_cross": float(np.mean(g2_natso_rep_mean)),
            "native_so_total_perfect_replicas": int(g2_natso_perf),
            "kk_to_native_yield_ratio": float(g2_kk_perf) / float(max(1, g2_nat_perf)),
            "stay_to_native_yield_ratio": float(g2_stay_perf) / float(max(1, g2_nat_perf)),
            "kk_to_native_so_yield_ratio": float(g2_kk_perf) / float(max(1, g2_natso_perf)),
            "stay_to_native_so_yield_ratio": float(g2_stay_perf) / float(max(1, g2_natso_perf)),
            "kk_vs_native_so_wins": int(kk_vs_natso["wins"]),
            "stay_vs_native_so_wins": int(stay_vs_natso["wins"]),
            "total_replicas": int(g2_tot_reps),
            "abelian_mean_cross": float(np.mean(g2_ab_cross)),
            "max_phase1_so_det_err": float(max(g2_kk_so_err, g2_stay_so_err, g2_natso_so_err)),
            "direct_lookup_max_cross": float(max(g2_dl_cross)),
            "commuting_lookup_max_cross": float(max(g2_cl_cross)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 3: Pillar I Compactification Isolator (Over-Expanded 18% Replacement, r_lift = N//2, N = 8)
    # ------------------------------------------------------------------
    g3_kk_atom = [float(r["methods"]["living_kk_lift"]["held_atomic_acc"]) for r in g3_rows]
    g3_kk_4h = [float(r["methods"]["living_kk_lift"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_kk_kr = [float(r["methods"]["living_kk_lift"]["K_clean_to_bad_ratio"]) for r in g3_rows]
    g3_kk_so = max(float(r["methods"]["living_kk_lift"]["phase1_max_so_det_err"]) for r in g3_rows)
    g3_kk_tail = [float(r["methods"]["living_kk_lift"]["mean_tail_energy_frac"]) for r in g3_rows]

    g3_stay_atom = [float(r["methods"]["stay_lifted"]["held_atomic_acc"]) for r in g3_rows]
    g3_stay_4h = [float(r["methods"]["stay_lifted"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_stay_kr = [float(r["methods"]["stay_lifted"]["K_clean_to_bad_ratio"]) for r in g3_rows]

    g3_nat_atom = [float(r["methods"]["native_r_matched_sched"]["held_atomic_acc"]) for r in g3_rows]
    g3_nat_4h = [float(r["methods"]["native_r_matched_sched"]["unseen_4hop_acc"]) for r in g3_rows]

    g3_frz_atom = [float(r["methods"]["frozen_kk_lift"]["held_atomic_acc"]) for r in g3_rows]
    g3_frz_4h = [float(r["methods"]["frozen_kk_lift"]["unseen_4hop_acc"]) for r in g3_rows]

    g3_ab_atom = [float(r["methods"]["abelian_kk_lift"]["held_atomic_acc"]) for r in g3_rows]
    g3_ab_4h = [float(r["methods"]["abelian_kk_lift"]["unseen_4hop_acc"]) for r in g3_rows]

    g3_dl_atom = [float(r["methods"]["direct_lookup"]["held_atomic_acc"]) for r in g3_rows]
    g3_dl_4h = [float(r["methods"]["direct_lookup"]["unseen_4hop_acc"]) for r in g3_rows]

    holm_f2 = apply_holm_bonferroni([
        ("F2_1_kk_vs_stay_atomic", exact_paired_sign_test(g3_kk_atom, g3_stay_atom)),
        ("F2_2_kk_vs_stay_4hop", exact_paired_sign_test(g3_kk_4h, g3_stay_4h)),
        ("F2_3_kk_vs_frozen_4hop", exact_paired_sign_test(g3_kk_4h, g3_frz_4h)),
        ("F2_4_kk_vs_abelian_4hop", exact_paired_sign_test(g3_kk_4h, g3_ab_4h)),
    ])

    g3_checks = {
        "kk_mean_atomic_and_4hop_ge_0p90": (
            float(np.mean(g3_kk_atom)) >= 0.90
            and float(np.mean(g3_kk_4h)) >= 0.90
            and g3_kk_so <= 1e-12
        ),
        "stay_lifted_collapses_below_0p55_mean_4hop": float(np.mean(g3_stay_4h)) <= 0.55,
        "kk_clr_ratio_ge_2p5_all_8_and_beats_stay_median": (
            min(g3_kk_kr) >= 2.5 and float(np.median(g3_kk_kr)) > float(np.median(g3_stay_kr))
        ),
        "direct_lookup_eq_0": (max(g3_dl_atom) == 0.0 and max(g3_dl_4h) == 0.0),
        "holm_family2_all_4_pass": all(t["pass"] for t in holm_f2),
    }
    gate3 = {
        "pass": all(g3_checks.values()),
        "checks": g3_checks,
        "holm_family2": holm_f2,
        "metrics": {
            "kk_mean_atomic": float(np.mean(g3_kk_atom)),
            "kk_mean_4hop": float(np.mean(g3_kk_4h)),
            "kk_min_4hop": float(min(g3_kk_4h)),
            "kk_min_K_ratio": float(min(g3_kk_kr)),
            "kk_median_K_ratio": float(np.median(g3_kk_kr)),
            "kk_mean_tail_energy_frac": float(np.mean(g3_kk_tail)),
            "kk_phase1_max_so_det_err": float(g3_kk_so),
            "stay_mean_atomic": float(np.mean(g3_stay_atom)),
            "stay_mean_4hop": float(np.mean(g3_stay_4h)),
            "stay_median_K_ratio": float(np.median(g3_stay_kr)),
            "native_mean_atomic": float(np.mean(g3_nat_atom)),
            "native_mean_4hop": float(np.mean(g3_nat_4h)),
            "frozen_mean_atomic": float(np.mean(g3_frz_atom)),
            "frozen_mean_4hop": float(np.mean(g3_frz_4h)),
            "abelian_mean_atomic": float(np.mean(g3_ab_atom)),
            "abelian_mean_4hop": float(np.mean(g3_ab_4h)),
            "direct_lookup_max_4hop": float(max(g3_dl_4h)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 4: Pillar II Structure-Preserving Targeted Factor Quarantine & Partial Shift (N = 8)
    # ------------------------------------------------------------------
    g4_liv_A_f1 = [float(r["methods"]["living_thermo"]["A_clean_old"]["f1_atomic_acc"]) for r in g4_rows]
    g4_liv_B1_f1 = [float(r["methods"]["living_thermo"]["B1_targeted_poison"]["f1_atomic_acc"]) for r in g4_rows]
    g4_liv_B1_kr = [float(r["methods"]["living_thermo"]["B1_targeted_poison"]["K_clean_to_bad_ratio"]) for r in g4_rows]
    g4_liv_B1_F = [float(r["methods"]["living_thermo"]["B1_targeted_poison"]["F_obs"]) for r in g4_rows]
    g4_liv_B1_th_pk = [float(r["methods"]["living_thermo"]["B1_targeted_poison"]["theta_peak"]) for r in g4_rows]
    g4_liv_B2_f1 = [float(r["methods"]["living_thermo"]["B2_partial_shift"]["f1_atomic_acc"]) for r in g4_rows]
    g4_liv_B2_f2 = [float(r["methods"]["living_thermo"]["B2_partial_shift"]["f2_new_atomic_acc"]) for r in g4_rows]
    g4_liv_B2_F = [float(r["methods"]["living_thermo"]["B2_partial_shift"]["F_obs"]) for r in g4_rows]

    g4_frz_B1_f1 = [float(r["methods"]["frozen_thermo"]["B1_targeted_poison"]["f1_atomic_acc"]) for r in g4_rows]
    g4_mk_B1_f1 = [float(r["methods"]["frozen_matched_k"]["B1_targeted_poison"]["f1_atomic_acc"]) for r in g4_rows]
    g4_ab_B1_f1 = [float(r["methods"]["abelian_thermo"]["B1_targeted_poison"]["f1_atomic_acc"]) for r in g4_rows]
    g4_cold_B1_f1 = [float(r["methods"]["cold_living"]["B1_targeted_poison"]["f1_atomic_acc"]) for r in g4_rows]
    g4_cold_B2_f2 = [float(r["methods"]["cold_living"]["B2_partial_shift"]["f2_new_atomic_acc"]) for r in g4_rows]

    g4_dl_f1 = [float(r["methods"]["direct_lookup_cumulative"]["f1_exact_triple_coverage"]) for r in g4_rows]
    g4_dl_f2 = [float(r["methods"]["direct_lookup_cumulative"]["f2_new_exact_triple_coverage"]) for r in g4_rows]

    holm_f3 = apply_holm_bonferroni([
        ("F3_1_living_vs_frozen_B1_preserved_F1", exact_paired_sign_test(g4_liv_B1_f1, g4_frz_B1_f1)),
        ("F3_2_living_vs_matchedK_B1_preserved_F1", exact_paired_sign_test(g4_liv_B1_f1, g4_mk_B1_f1)),
        ("F3_3_living_coherent_B2_vs_poison_B1_F_obs", exact_paired_sign_test(g4_liv_B2_F, g4_liv_B1_F)),
        ("F3_4_living_vs_abelian_B1_preserved_F1", exact_paired_sign_test(g4_liv_B1_f1, g4_ab_B1_f1)),
    ])

    g4_checks = {
        "phaseA_clean_F1_ge_0p90_and_cumulative_lookup_eq_0": (
            float(np.mean(g4_liv_A_f1)) >= 0.90
            and max(g4_dl_f1) == 0.0
            and max(g4_dl_f2) == 0.0
        ),
        "B1_targeted_poison_mean_F1_ge_0p80_and_K_ratio_ge_2p0_all_8": (
            float(np.mean(g4_liv_B1_f1)) >= 0.80 and min(g4_liv_B1_kr) >= 2.0
        ),
        "B2_partial_shift_preserves_F1_ge_0p85_and_adapts_F2_ge_0p60": (
            float(np.mean(g4_liv_B2_f1)) >= 0.85 and float(np.mean(g4_liv_B2_f2)) >= 0.60
        ),
        "coherent_B2_strictly_higher_F_obs_than_poison_B1_all_8": (
            all(fc > fp for fc, fp in zip(g4_liv_B2_F, g4_liv_B1_F))
        ),
        "holm_family3_all_4_pass": all(t["pass"] for t in holm_f3),
    }
    gate4 = {
        "pass": all(g4_checks.values()),
        "checks": g4_checks,
        "holm_family3": holm_f3,
        "metrics": {
            "living_A_mean_f1": float(np.mean(g4_liv_A_f1)),
            "living_B1_mean_f1": float(np.mean(g4_liv_B1_f1)),
            "living_B1_min_f1": float(min(g4_liv_B1_f1)),
            "living_B1_min_K_ratio": float(min(g4_liv_B1_kr)),
            "living_B1_mean_K_ratio": float(np.mean(g4_liv_B1_kr)),
            "living_B1_mean_theta_peak": float(np.mean(g4_liv_B1_th_pk)),
            "living_B1_mean_F_obs": float(np.mean(g4_liv_B1_F)),
            "living_B2_mean_f1": float(np.mean(g4_liv_B2_f1)),
            "living_B2_mean_f2_new": float(np.mean(g4_liv_B2_f2)),
            "living_B2_mean_F_obs": float(np.mean(g4_liv_B2_F)),
            "living_B2_minus_B1_min_dF": float(min(fc - fp for fc, fp in zip(g4_liv_B2_F, g4_liv_B1_F))),
            "frozen_B1_mean_f1": float(np.mean(g4_frz_B1_f1)),
            "matchedK_B1_mean_f1": float(np.mean(g4_mk_B1_f1)),
            "abelian_B1_mean_f1": float(np.mean(g4_ab_B1_f1)),
            "cold_B1_mean_f1": float(np.mean(g4_cold_B1_f1)),
            "cold_B2_mean_f2_new": float(np.mean(g4_cold_B2_f2)),
            "direct_lookup_cum_max_f1": float(max(g4_dl_f1)),
            "direct_lookup_cum_max_f2_new": float(max(g4_dl_f2)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 5: Pillar II Non-Isomorphic Cross-Group Streaming Crucible (N = 8)
    # ------------------------------------------------------------------
    g5_liv_A = [float(r["methods"]["living_thermo"]["A_clean_old"]["old_4hop_acc"]) for r in g5_rows]
    g5_liv_B = [float(r["methods"]["living_thermo"]["B_poison25_old"]["old_4hop_acc"]) for r in g5_rows]
    g5_liv_C1 = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["new_4hop_acc"]) for r in g5_rows]
    g5_liv_C2 = [float(r["methods"]["living_thermo"]["C2_clean_new"]["new_4hop_acc"]) for r in g5_rows]
    g5_liv_B_th = [float(r["methods"]["living_thermo"]["B_poison25_old"]["theta_peak"]) for r in g5_rows]
    g5_liv_C1_th = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["theta_peak"]) for r in g5_rows]
    g5_liv_C1_th_end = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["theta_end"]) for r in g5_rows]
    g5_liv_C1_kr = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["K_clean_to_bad_ratio"]) for r in g5_rows]
    g5_liv_C1_melt = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["bad_melt_frac"]) for r in g5_rows]
    g5_liv_C1_F = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["F_obs"]) for r in g5_rows]
    g5_liv_inc_F = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["F_obs"]) for r in g5_rows]
    g5_liv_inc_th_pk = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["theta_peak"]) for r in g5_rows]
    g5_liv_inc_th_end = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["theta_end"]) for r in g5_rows]

    g5_frz_B = [float(r["methods"]["frozen_thermo"]["B_poison25_old"]["old_4hop_acc"]) for r in g5_rows]
    g5_frz_C1 = [float(r["methods"]["frozen_thermo"]["C1_75new_25old"]["new_4hop_acc"]) for r in g5_rows]
    g5_frz_C2 = [float(r["methods"]["frozen_thermo"]["C2_clean_new"]["new_4hop_acc"]) for r in g5_rows]
    g5_ab_C2 = [float(r["methods"]["abelian_thermo"]["C2_clean_new"]["new_4hop_acc"]) for r in g5_rows]
    g5_cold_C1 = [float(r["methods"]["cold_living"]["C1_75new_25old"]["new_4hop_acc"]) for r in g5_rows]
    g5_cold_C2 = [float(r["methods"]["cold_living"]["C2_clean_new"]["new_4hop_acc"]) for r in g5_rows]
    g5_cum_cov = [float(r["methods"]["direct_lookup_cumulative"]["new_4hop_exact_triple_coverage"]) for r in g5_rows]

    holm_f4 = apply_holm_bonferroni([
        ("F4_1_living_vs_frozen_phaseB_stability", exact_paired_sign_test(g5_liv_B, g5_frz_B)),
        ("F4_2_living_vs_frozen_phaseC1_plasticity", exact_paired_sign_test(g5_liv_C1, g5_frz_C1)),
        ("F4_3_living_vs_abelian_phaseC2_crossgroup", exact_paired_sign_test(g5_liv_C2, g5_ab_C2)),
        ("F4_4_living_coherent_C1_vs_incoherent75_F_obs", exact_paired_sign_test(g5_liv_C1_F, g5_liv_inc_F)),
    ])

    g5_checks = {
        "phaseA_ge_0p90_phaseB_ge_0p85_and_cum_lookup_eq_0": (
            float(np.mean(g5_liv_A)) >= 0.90
            and float(np.mean(g5_liv_B)) >= 0.85
            and max(g5_cum_cov) == 0.0
        ),
        "phaseC1_ge_0p75_and_phaseC2_ge_0p90": (
            float(np.mean(g5_liv_C1)) >= 0.75 and float(np.mean(g5_liv_C2)) >= 0.90
        ),
        "thermostat_autonomous_activation_C1_gt_B_and_self_cool_all_8": (
            all(c1 > b for c1, b in zip(g5_liv_C1_th, g5_liv_B_th))
            and float(np.mean(g5_liv_C1_th_end)) <= 0.08
            and all(fc > fi for fc, fi in zip(g5_liv_C1_F, g5_liv_inc_F))
        ),
        "phaseC1_old_group_melted_ratio_ge_1p75_all_8_mean_ge_2p5": (
            min(g5_liv_C1_kr) >= 1.75
            and float(np.mean(g5_liv_C1_kr)) >= 2.50
            and float(np.mean(g5_liv_C1_melt)) >= 0.45
        ),
        "holm_family4_all_4_pass": all(t["pass"] for t in holm_f4),
    }
    gate5 = {
        "pass": all(g5_checks.values()),
        "checks": g5_checks,
        "holm_family4": holm_f4,
        "metrics": {
            "living_phaseA_old_4hop": float(np.mean(g5_liv_A)),
            "living_phaseB_old_4hop": float(np.mean(g5_liv_B)),
            "living_phaseC1_new_4hop": float(np.mean(g5_liv_C1)),
            "living_phaseC2_new_4hop": float(np.mean(g5_liv_C2)),
            "living_phaseB_theta_peak": float(np.mean(g5_liv_B_th)),
            "living_phaseC1_theta_peak": float(np.mean(g5_liv_C1_th)),
            "living_phaseC1_theta_end": float(np.mean(g5_liv_C1_th_end)),
            "living_phaseC1_min_K_ratio": float(min(g5_liv_C1_kr)),
            "living_phaseC1_mean_K_ratio": float(np.mean(g5_liv_C1_kr)),
            "living_phaseC1_mean_melt_frac": float(np.mean(g5_liv_C1_melt)),
            "living_phaseC1_mean_F_obs": float(np.mean(g5_liv_C1_F)),
            "living_incoherent75_mean_F_obs": float(np.mean(g5_liv_inc_F)),
            "living_incoherent75_theta_peak": float(np.mean(g5_liv_inc_th_pk)),
            "living_incoherent75_theta_end": float(np.mean(g5_liv_inc_th_end)),
            "frozen_phaseB_old_4hop": float(np.mean(g5_frz_B)),
            "frozen_phaseC1_new_4hop": float(np.mean(g5_frz_C1)),
            "frozen_phaseC2_new_4hop": float(np.mean(g5_frz_C2)),
            "abelian_phaseC2_new_4hop": float(np.mean(g5_ab_C2)),
            "cold_phaseC1_new_4hop": float(np.mean(g5_cold_C1)),
            "cold_phaseC2_new_4hop": float(np.mean(g5_cold_C2)),
            "direct_lookup_cumulative_max_new_4hop": float(max(g5_cum_cov)),
        },
    }

    gates = {
        "gate1_formal_and_dim_sweep": gate1,
        "gate2_expansion_isolator": gate2,
        "gate3_compactification_isolator": gate3,
        "gate4_partial_factor_quarantine": gate4,
        "gate5_crossgroup_streaming": gate5,
    }
    gates_passed = sum(1 for g in gates.values() if g["pass"])
    checks_passed = sum(sum(1 for v in g["checks"].values() if v) for g in gates.values())
    checks_total = sum(len(g["checks"]) for g in gates.values())
    holm_all = holm_f1 + holm_f2 + holm_f3 + holm_f4
    holm_passed = sum(1 for t in holm_all if t["pass"])

    out_summary: Dict[str, object] = {
        "experiment": "NA-3",
        "name": "nonabelian_compactification_and_crossgroup_streaming",
        "split": split,
        "git_head": git_head,
        "git_dirty": bool(git_dirty),
        "config": config_dict,
        "theorem_witnesses": theorem_witnesses,
        "equivariance_checks": equiv_checks,
        "gates": gates,
        "gates_passed": int(gates_passed),
        "gates_total": 5,
        "checks_passed": int(checks_passed),
        "checks_total": int(checks_total),
        "holm_passed": int(holm_passed),
        "holm_total": len(holm_all),
        "overall_pass": bool(gates_passed == 5),
    }
    if env_info is not None:
        out_summary["environment"] = dict(env_info)
    return out_summary
