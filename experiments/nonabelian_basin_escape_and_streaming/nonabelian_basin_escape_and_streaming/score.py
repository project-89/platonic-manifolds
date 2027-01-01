"""Exact Pre-Registered Statistical Scoring & 4-Gate Verdict Engine for Experiment NA-2.

Implements:
- Exact one-sided paired sign-flip test over non-tied worlds (binom(n_eff, k) / 2^{n_eff},
  equivalent to exact enumeration of all 2^{n_eff} sign assignments).
- Step-down Holm-Bonferroni multiple-testing correction within each pre-registered family.
- Exact evaluation of all 4 pre-registered confirmatory gates.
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
    """Compute exact 4-gate confirmatory verdict from raw per-world records."""
    g1_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate1_formal_and_chiral_traj"],
        key=lambda r: str(r["world_id"]),
    )
    g2_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate2_chiral_unknotting"],
        key=lambda r: str(r["world_id"]),
    )
    g3_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate3_streaming_poison"],
        key=lambda r: str(r["world_id"]),
    )
    g4_rows = sorted(
        [r for r in world_rows if r["gate"] == "gate4_stability_plasticity"],
        key=lambda r: str(r["world_id"]),
    )

    if len(g1_rows) != 4 or len(g2_rows) != 12 or len(g3_rows) != 8 or len(g4_rows) != 8:
        raise RuntimeError(
            f"Unexpected world counts: G1={len(g1_rows)}, G2={len(g2_rows)}, "
            f"G3={len(g3_rows)}, G4={len(g4_rows)}"
        )

    # ------------------------------------------------------------------
    # Gate 1: Formal Foundations, Gauge/Perm Invariance, & Chiral-Locking Trajectory Proof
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

    g1_native_trapped_n = sum(int(r["methods"]["native_r_na1"]["n_misfolded_high_xcomm"]) for r in g1_rows)
    g1_native_subopt_n = sum(int(r["methods"]["native_r_na1"]["n_misfolded_strictly_lower_F"]) for r in g1_rows)
    g1_native_perf = sum(int(r["methods"]["native_r_na1"]["n_perfect_replicas"]) for r in g1_rows)
    g1_matched_perf = sum(int(r["methods"]["native_r_matched_sched"]["n_perfect_replicas"]) for r in g1_rows)
    g1_kk_perf = sum(int(r["methods"]["living_kk_lift"]["n_perfect_replicas"]) for r in g1_rows)
    g1_kk_so_err = max(float(r["methods"]["living_kk_lift"]["phase1_max_so_det_err"]) for r in g1_rows)
    g1_total_reps = sum(int(r["methods"]["native_r_na1"]["n_replicas"]) for r in g1_rows)

    g1_checks = {
        "theorem_witnesses_6_of_6": (w_pass == 6 and w_tot == 6),
        "gauge_invariance_both_det_signs_le_1e12": (
            gauge_pos_err <= 1e-12 and gauge_neg_err <= 1e-12 and g1_kk_so_err <= 1e-12
        ),
        "production_perm_equivariance_both_solvers_le_1e10": (
            perm_kk_err <= 1e-10 and perm_stream_err <= 1e-10
        ),
        "misfolded_high_xcomm_strictly_lower_F_all": (
            g1_native_trapped_n > 0 and g1_native_subopt_n == g1_native_trapped_n
        ),
        "kk_trajectory_yield_strictly_exceeds_native": (
            g1_kk_perf > g1_native_perf
            and g1_kk_perf >= 2 * max(1, g1_native_perf)
            and g1_kk_perf > g1_matched_perf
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
            "g1_kk_phase1_max_so_det_err": g1_kk_so_err,
            "kk_production_perm_err": perm_kk_err,
            "stream_production_perm_err": perm_stream_err,
            "g1_native_misfolded_high_xcomm_count": g1_native_trapped_n,
            "g1_native_misfolded_lower_F_count": g1_native_subopt_n,
            "g1_native_perfect_replicas": g1_native_perf,
            "g1_matched_sched_perfect_replicas": g1_matched_perf,
            "g1_kk_perfect_replicas": g1_kk_perf,
            "g1_total_replicas": g1_total_reps,
            "g1_kk_to_native_yield_ratio": float(g1_kk_perf) / float(max(1, g1_native_perf)),
            "g1_kk_to_matched_sched_yield_ratio": float(g1_kk_perf) / float(max(1, g1_matched_perf)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 2: Hard Composite G2 Cross-Factor Chiral Unknotting (N = 12 worlds)
    # ------------------------------------------------------------------
    g2_kk_atom = [float(r["methods"]["living_kk_lift"]["held_atomic_acc"]) for r in g2_rows]
    g2_kk_cross = [float(r["methods"]["living_kk_lift"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_kk_yield = [float(r["methods"]["living_kk_lift"]["replica_perfect_frac"]) for r in g2_rows]
    g2_kk_rep_mean_x = [float(r["methods"]["living_kk_lift"]["replica_mean_cross_acc"]) for r in g2_rows]
    g2_kk_xcomm = [float(r["methods"]["living_kk_lift"]["cross_factor_commutator_norm"]) for r in g2_rows]
    g2_kk_so_err = max(float(r["methods"]["living_kk_lift"]["phase1_max_so_det_err"]) for r in g2_rows)

    g2_ms_atom = [float(r["methods"]["native_r_matched_sched"]["held_atomic_acc"]) for r in g2_rows]
    g2_ms_cross = [float(r["methods"]["native_r_matched_sched"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_ms_yield = [float(r["methods"]["native_r_matched_sched"]["replica_perfect_frac"]) for r in g2_rows]
    g2_ms_rep_mean_x = [float(r["methods"]["native_r_matched_sched"]["replica_mean_cross_acc"]) for r in g2_rows]

    g2_na1_atom = [float(r["methods"]["native_r_na1"]["held_atomic_acc"]) for r in g2_rows]
    g2_na1_cross = [float(r["methods"]["native_r_na1"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_na1_yield = [float(r["methods"]["native_r_na1"]["replica_perfect_frac"]) for r in g2_rows]
    g2_na1_rep_mean_x = [float(r["methods"]["native_r_na1"]["replica_mean_cross_acc"]) for r in g2_rows]

    g2_stay_atom = [float(r["methods"]["stay_lifted"]["held_atomic_acc"]) for r in g2_rows]
    g2_stay_cross = [float(r["methods"]["stay_lifted"]["g2_cross_factor_acc"]) for r in g2_rows]

    g2_ab_atom = [float(r["methods"]["abelian_kk_lift"]["held_atomic_acc"]) for r in g2_rows]
    g2_ab_cross = [float(r["methods"]["abelian_kk_lift"]["g2_cross_factor_acc"]) for r in g2_rows]

    g2_dl_atom = [float(r["methods"]["direct_lookup"]["held_atomic_acc"]) for r in g2_rows]
    g2_dl_cross = [float(r["methods"]["direct_lookup"]["g2_cross_factor_acc"]) for r in g2_rows]
    g2_cl_cross = [float(r["methods"]["commuting_lookup"]["g2_cross_factor_acc"]) for r in g2_rows]

    g2_kk_perf_tot = sum(int(r["methods"]["living_kk_lift"]["n_perfect_replicas"]) for r in g2_rows)
    g2_ms_perf_tot = sum(int(r["methods"]["native_r_matched_sched"]["n_perfect_replicas"]) for r in g2_rows)
    g2_na1_perf_tot = sum(int(r["methods"]["native_r_na1"]["n_perfect_replicas"]) for r in g2_rows)
    g2_total_reps = sum(int(r["methods"]["living_kk_lift"]["n_replicas"]) for r in g2_rows)

    # Family 1 tests against schedule-matched native control (`native_r_matched_sched`) & block-preserving Abelian
    holm_f1 = apply_holm_bonferroni([
        ("F1_1_kk_vs_abelian_quadrant_atomic", exact_paired_sign_test(g2_kk_atom, g2_ab_atom)),
        ("F1_2_kk_vs_abelian_cross_factor", exact_paired_sign_test(g2_kk_cross, g2_ab_cross)),
        ("F1_3_kk_vs_matched_sched_replica_yield", exact_paired_sign_test(g2_kk_yield, g2_ms_yield)),
        ("F1_4_kk_vs_matched_sched_replica_mean_cross", exact_paired_sign_test(g2_kk_rep_mean_x, g2_ms_rep_mean_x)),
    ])

    g2_checks = {
        "kk_mean_quadrant_atomic_ge_0p90": float(np.mean(g2_kk_atom)) >= 0.90,
        "kk_mean_cross_factor_ge_0p90": float(np.mean(g2_kk_cross)) >= 0.90 and g2_kk_so_err <= 1e-12,
        "kk_total_replica_yield_ge_1p8x_native_and_matched": (
            float(g2_kk_perf_tot) >= 1.8 * float(max(1, g2_ms_perf_tot))
            and float(g2_kk_perf_tot) >= 1.8 * float(max(1, g2_na1_perf_tot))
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
            "kk_mean_quadrant_atomic": float(np.mean(g2_kk_atom)),
            "kk_mean_cross_factor": float(np.mean(g2_kk_cross)),
            "kk_worlds_perfect_cross": int(sum(x >= 1.0 - 1e-12 for x in g2_kk_cross)),
            "kk_max_cross_commutator_norm": float(max(g2_kk_xcomm)),
            "kk_phase1_max_so_det_err": float(g2_kk_so_err),
            "kk_total_perfect_replicas": int(g2_kk_perf_tot),
            "kk_replica_mean_cross_acc": float(np.mean(g2_kk_rep_mean_x)),
            "matched_sched_mean_quadrant_atomic": float(np.mean(g2_ms_atom)),
            "matched_sched_mean_cross_factor": float(np.mean(g2_ms_cross)),
            "matched_sched_worlds_perfect_cross": int(sum(x >= 1.0 - 1e-12 for x in g2_ms_cross)),
            "matched_sched_total_perfect_replicas": int(g2_ms_perf_tot),
            "matched_sched_replica_mean_cross_acc": float(np.mean(g2_ms_rep_mean_x)),
            "kk_to_matched_sched_yield_ratio": float(g2_kk_perf_tot) / float(max(1, g2_ms_perf_tot)),
            "native_mean_quadrant_atomic": float(np.mean(g2_na1_atom)),
            "native_mean_cross_factor": float(np.mean(g2_na1_cross)),
            "native_worlds_perfect_cross": int(sum(x >= 1.0 - 1e-12 for x in g2_na1_cross)),
            "native_total_perfect_replicas": int(g2_na1_perf_tot),
            "native_replica_mean_cross_acc": float(np.mean(g2_na1_rep_mean_x)),
            "kk_to_native_yield_ratio": float(g2_kk_perf_tot) / float(max(1, g2_na1_perf_tot)),
            "total_replicas": int(g2_total_reps),
            "stay_lifted_mean_quadrant_atomic": float(np.mean(g2_stay_atom)),
            "stay_lifted_mean_cross_factor": float(np.mean(g2_stay_cross)),
            "abelian_mean_quadrant_atomic": float(np.mean(g2_ab_atom)),
            "abelian_mean_cross_factor": float(np.mean(g2_ab_cross)),
            "direct_lookup_max_atomic": float(max(g2_dl_atom)),
            "direct_lookup_max_cross": float(max(g2_dl_cross)),
            "commuting_lookup_max_cross": float(max(g2_cl_cross)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 3: Online Streaming Growth + Mid-Stream Poisoning Immunity (N = 8 worlds)
    # ------------------------------------------------------------------
    g3_liv_t1_4h = [float(r["methods"]["living_thermo"]["T1_clean50"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_liv_t2_4h = [float(r["methods"]["living_thermo"]["T2_clean75"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_liv_t3_4h = [float(r["methods"]["living_thermo"]["T3_clean100"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_liv_t4_atom = [float(r["methods"]["living_thermo"]["T4_poison26"]["held_atomic_acc"]) for r in g3_rows]
    g3_liv_t4_2h = [float(r["methods"]["living_thermo"]["T4_poison26"]["noncomm_2hop_acc"]) for r in g3_rows]
    g3_liv_t4_4h = [float(r["methods"]["living_thermo"]["T4_poison26"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_liv_t4_kc = [float(r["methods"]["living_thermo"]["T4_poison26"]["K_clean_mean"]) for r in g3_rows]
    g3_liv_t4_kx = [float(r["methods"]["living_thermo"]["T4_poison26"]["K_bad_mean"]) for r in g3_rows]
    g3_liv_t4_ratio = [float(r["methods"]["living_thermo"]["T4_poison26"]["K_clean_to_bad_ratio"]) for r in g3_rows]
    g3_liv_t4_melt = [float(r["methods"]["living_thermo"]["T4_poison26"]["bad_melt_frac"]) for r in g3_rows]
    g3_liv_t4_th_end = [float(r["methods"]["living_thermo"]["T4_poison26"]["theta_end"]) for r in g3_rows]

    g3_frz_t4_atom = [float(r["methods"]["frozen_thermo"]["T4_poison26"]["held_atomic_acc"]) for r in g3_rows]
    g3_frz_t4_4h = [float(r["methods"]["frozen_thermo"]["T4_poison26"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_mk_t4_atom = [float(r["methods"]["frozen_matched_k"]["T4_poison26"]["held_atomic_acc"]) for r in g3_rows]
    g3_mk_t4_4h = [float(r["methods"]["frozen_matched_k"]["T4_poison26"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_ab_t4_2h = [float(r["methods"]["abelian_thermo"]["T4_poison26"]["noncomm_2hop_acc"]) for r in g3_rows]
    g3_ab_t4_4h = [float(r["methods"]["abelian_thermo"]["T4_poison26"]["unseen_4hop_acc"]) for r in g3_rows]
    g3_dl_t3_atom = [float(r["methods"]["direct_lookup_t3"]["held_atomic_acc"]) for r in g3_rows]
    g3_dl_t3_4h = [float(r["methods"]["direct_lookup_t3"]["unseen_4hop_acc"]) for r in g3_rows]

    holm_f2 = apply_holm_bonferroni([
        ("F2_1_living_vs_frozen_t4_atomic", exact_paired_sign_test(g3_liv_t4_atom, g3_frz_t4_atom)),
        ("F2_2_living_vs_matchedK_t4_atomic", exact_paired_sign_test(g3_liv_t4_atom, g3_mk_t4_atom)),
        ("F2_3_living_vs_matchedK_t4_4hop", exact_paired_sign_test(g3_liv_t4_4h, g3_mk_t4_4h)),
        ("F2_4_living_vs_abelian_t4_2hop", exact_paired_sign_test(g3_liv_t4_2h, g3_ab_t4_2h)),
    ])

    g3_checks = {
        "clean_streaming_growth_t3_ge_0p90_and_beats_t1": (
            float(np.mean(g3_liv_t3_4h)) >= 0.90
            and (float(np.mean(g3_liv_t3_4h)) - float(np.mean(g3_liv_t1_4h))) >= 0.30
            and all(t3 >= t1 - 1e-12 for t3, t1 in zip(g3_liv_t3_4h, g3_liv_t1_4h))
            and all(t3 > t1 for t3, t1 in zip(g3_liv_t3_4h, g3_liv_t1_4h) if t1 < 0.99)
        ),
        "t3_direct_lookup_strict_eq_0": (max(g3_dl_t3_atom) == 0.0 and max(g3_dl_t3_4h) == 0.0),
        "t4_living_atomic_ge_0p85_and_4hop_ge_0p80": (
            float(np.mean(g3_liv_t4_atom)) >= 0.85 and float(np.mean(g3_liv_t4_4h)) >= 0.80
        ),
        "t4_clr_purification_ge_2p5_all_8_and_melt_ge_0p70": (
            min(g3_liv_t4_ratio) >= 2.5 and float(np.mean(g3_liv_t4_melt)) >= 0.70
        ),
        "holm_family2_all_4_pass": all(t["pass"] for t in holm_f2),
    }
    gate3 = {
        "pass": all(g3_checks.values()),
        "checks": g3_checks,
        "holm_family2": holm_f2,
        "metrics": {
            "living_t1_mean_4hop": float(np.mean(g3_liv_t1_4h)),
            "living_t2_mean_4hop": float(np.mean(g3_liv_t2_4h)),
            "living_t3_mean_4hop": float(np.mean(g3_liv_t3_4h)),
            "living_t4_mean_atomic": float(np.mean(g3_liv_t4_atom)),
            "living_t4_mean_2hop": float(np.mean(g3_liv_t4_2h)),
            "living_t4_mean_4hop": float(np.mean(g3_liv_t4_4h)),
            "living_t4_K_clean_mean": float(np.mean(g3_liv_t4_kc)),
            "living_t4_K_corrupt_mean": float(np.mean(g3_liv_t4_kx)),
            "living_t4_min_K_ratio": float(min(g3_liv_t4_ratio)),
            "living_t4_mean_melt_frac": float(np.mean(g3_liv_t4_melt)),
            "living_t4_mean_theta_end": float(np.mean(g3_liv_t4_th_end)),
            "frozen_t4_mean_atomic": float(np.mean(g3_frz_t4_atom)),
            "frozen_t4_mean_4hop": float(np.mean(g3_frz_t4_4h)),
            "matchedK_t4_mean_atomic": float(np.mean(g3_mk_t4_atom)),
            "matchedK_t4_mean_4hop": float(np.mean(g3_mk_t4_4h)),
            "abelian_t4_mean_2hop": float(np.mean(g3_ab_t4_2h)),
            "abelian_t4_mean_4hop": float(np.mean(g3_ab_t4_4h)),
            "direct_lookup_t3_max_atomic": float(max(g3_dl_t3_atom)),
            "direct_lookup_t3_max_4hop": float(max(g3_dl_t3_4h)),
        },
    }

    # ------------------------------------------------------------------
    # Gate 4: Autonomous Online Stability-Plasticity Crucible (N = 8 worlds)
    # ------------------------------------------------------------------
    g4_liv_A_old = [float(r["methods"]["living_thermo"]["A_clean_old"]["old_4hop_acc"]) for r in g4_rows]
    g4_liv_B_old = [float(r["methods"]["living_thermo"]["B_poison25_old"]["old_4hop_acc"]) for r in g4_rows]
    g4_liv_C1_new = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["new_4hop_acc"]) for r in g4_rows]
    g4_liv_C2_new = [float(r["methods"]["living_thermo"]["C2_clean_new"]["new_4hop_acc"]) for r in g4_rows]
    g4_liv_B_th_pk = [float(r["methods"]["living_thermo"]["B_poison25_old"]["theta_peak"]) for r in g4_rows]
    g4_liv_C1_th_pk = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["theta_peak"]) for r in g4_rows]
    g4_liv_C1_th_end = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["theta_end"]) for r in g4_rows]
    g4_liv_C1_th_best_end = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["theta_best_end"]) for r in g4_rows]
    g4_liv_inc_th_pk = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["theta_peak"]) for r in g4_rows]
    g4_liv_inc_th_end = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["theta_end"]) for r in g4_rows]
    g4_liv_inc_cbar_end = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["c_bar_end"]) for r in g4_rows]
    g4_liv_inc_F = [float(r["methods"]["living_thermo"]["C1_incoherent75"]["F_obs"]) for r in g4_rows]
    g4_liv_inc_K_ratio = [
        float(r["methods"]["living_thermo"]["C1_incoherent75"]["K_incoh_mean"])
        / max(float(r["methods"]["living_thermo"]["C1_incoherent75"]["K_linger_mean"]), 1e-12)
        for r in g4_rows
    ]
    g4_liv_C1_F = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["F_obs"]) for r in g4_rows]
    g4_liv_C1_cbar_end = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["c_bar_end"]) for r in g4_rows]
    g4_liv_C1_ratio = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["K_clean_to_bad_ratio"]) for r in g4_rows]
    g4_liv_C1_melt = [float(r["methods"]["living_thermo"]["C1_75new_25old"]["bad_melt_frac"]) for r in g4_rows]
    g4_cum_cov = [float(r["methods"]["direct_lookup_cumulative"]["new_4hop_exact_triple_coverage"]) for r in g4_rows]

    g4_cold_B_old = [float(r["methods"]["cold_living"]["B_poison25_old"]["old_4hop_acc"]) for r in g4_rows]
    g4_cold_C1_new = [float(r["methods"]["cold_living"]["C1_75new_25old"]["new_4hop_acc"]) for r in g4_rows]
    g4_cold_C2_new = [float(r["methods"]["cold_living"]["C2_clean_new"]["new_4hop_acc"]) for r in g4_rows]

    g4_frz_B_old = [float(r["methods"]["frozen_thermo"]["B_poison25_old"]["old_4hop_acc"]) for r in g4_rows]
    g4_frz_C1_new = [float(r["methods"]["frozen_thermo"]["C1_75new_25old"]["new_4hop_acc"]) for r in g4_rows]
    g4_frz_C2_new = [float(r["methods"]["frozen_thermo"]["C2_clean_new"]["new_4hop_acc"]) for r in g4_rows]

    g4_ab_B_old = [float(r["methods"]["abelian_thermo"]["B_poison25_old"]["old_4hop_acc"]) for r in g4_rows]
    g4_ab_C1_new = [float(r["methods"]["abelian_thermo"]["C1_75new_25old"]["new_4hop_acc"]) for r in g4_rows]
    g4_ab_C2_new = [float(r["methods"]["abelian_thermo"]["C2_clean_new"]["new_4hop_acc"]) for r in g4_rows]

    holm_f3 = apply_holm_bonferroni([
        ("F3_1_living_vs_frozen_phaseB_stability", exact_paired_sign_test(g4_liv_B_old, g4_frz_B_old)),
        ("F3_2_living_vs_cold_phaseC1_plasticity", exact_paired_sign_test(g4_liv_C1_new, g4_cold_C1_new)),
        ("F3_3_living_vs_frozen_phaseC1_plasticity", exact_paired_sign_test(g4_liv_C1_new, g4_frz_C1_new)),
        ("F3_4_living_vs_abelian_phaseC2_new_law", exact_paired_sign_test(g4_liv_C2_new, g4_ab_C2_new)),
    ])

    g4_checks = {
        "phaseA_clean_old_ge_0p90_and_phaseB_poison_ge_0p85": (
            float(np.mean(g4_liv_A_old)) >= 0.90
            and float(np.mean(g4_liv_B_old)) >= 0.85
            and max(g4_cum_cov) == 0.0
        ),
        "phaseC1_mixed_new_ge_0p75_and_phaseC2_new_ge_0p90": (
            float(np.mean(g4_liv_C1_new)) >= 0.75 and float(np.mean(g4_liv_C2_new)) >= 0.90
        ),
        "thermostat_autonomous_activation_C1_gt_B_all_8": (
            all(c1 > b for c1, b in zip(g4_liv_C1_th_pk, g4_liv_B_th_pk))
            and float(np.mean(g4_liv_C1_th_end)) <= 0.08
            and all(fc > fi for fc, fi in zip(g4_liv_C1_F, g4_liv_inc_F))
        ),
        "phaseC1_old_linger_melted_ratio_ge_2p5_all_8": (
            min(g4_liv_C1_ratio) >= 2.5 and float(np.mean(g4_liv_C1_melt)) >= 0.70
        ),
        "holm_family3_all_4_pass": all(t["pass"] for t in holm_f3),
    }
    gate4 = {
        "pass": all(g4_checks.values()),
        "checks": g4_checks,
        "holm_family3": holm_f3,
        "metrics": {
            "living_phaseA_old_4hop": float(np.mean(g4_liv_A_old)),
            "living_phaseB_old_4hop": float(np.mean(g4_liv_B_old)),
            "living_phaseC1_new_4hop": float(np.mean(g4_liv_C1_new)),
            "living_phaseC2_new_4hop": float(np.mean(g4_liv_C2_new)),
            "living_phaseB_theta_peak": float(np.mean(g4_liv_B_th_pk)),
            "living_phaseC1_theta_peak": float(np.mean(g4_liv_C1_th_pk)),
            "living_phaseC1_theta_end": float(np.mean(g4_liv_C1_th_end)),
            "living_phaseC1_theta_best_end": float(np.mean(g4_liv_C1_th_best_end)),
            "living_phaseC1_cbar_end": float(np.mean(g4_liv_C1_cbar_end)),
            "living_phaseC1_mean_F_obs": float(np.mean(g4_liv_C1_F)),
            "living_incoherent75_theta_peak": float(np.mean(g4_liv_inc_th_pk)),
            "living_incoherent75_theta_end": float(np.mean(g4_liv_inc_th_end)),
            "living_incoherent75_cbar_end": float(np.mean(g4_liv_inc_cbar_end)),
            "living_incoherent75_mean_F_obs": float(np.mean(g4_liv_inc_F)),
            "living_incoherent75_max_K_ratio": float(max(g4_liv_inc_K_ratio)),
            "direct_lookup_cumulative_max_new_4hop": float(max(g4_cum_cov)),
            "living_phaseC1_min_K_new_to_old_ratio": float(min(g4_liv_C1_ratio)),
            "living_phaseC1_mean_old_melt_frac": float(np.mean(g4_liv_C1_melt)),
            "cold_phaseB_old_4hop": float(np.mean(g4_cold_B_old)),
            "cold_phaseC1_new_4hop": float(np.mean(g4_cold_C1_new)),
            "cold_phaseC2_new_4hop": float(np.mean(g4_cold_C2_new)),
            "frozen_phaseB_old_4hop": float(np.mean(g4_frz_B_old)),
            "frozen_phaseC1_new_4hop": float(np.mean(g4_frz_C1_new)),
            "frozen_phaseC2_new_4hop": float(np.mean(g4_frz_C2_new)),
            "abelian_phaseB_old_4hop": float(np.mean(g4_ab_B_old)),
            "abelian_phaseC1_new_4hop": float(np.mean(g4_ab_C1_new)),
            "abelian_phaseC2_new_4hop": float(np.mean(g4_ab_C2_new)),
        },
    }

    gates = {
        "gate1_formal_and_chiral_traj": gate1,
        "gate2_chiral_unknotting": gate2,
        "gate3_streaming_poison": gate3,
        "gate4_stability_plasticity": gate4,
    }
    gates_passed = sum(1 for g in gates.values() if g["pass"])
    checks_passed = sum(sum(1 for v in g["checks"].values() if v) for g in gates.values())
    checks_total = sum(len(g["checks"]) for g in gates.values())
    holm_all = holm_f1 + holm_f2 + holm_f3
    holm_passed = sum(1 for t in holm_all if t["pass"])

    out_summary = {
        "experiment": "NA-2",
        "name": "nonabelian_basin_escape_and_streaming",
        "split": split,
        "git_head": git_head,
        "git_dirty": bool(git_dirty),
        "config": config_dict,
        "theorem_witnesses": theorem_witnesses,
        "equivariance_checks": equiv_checks,
        "gates": gates,
        "gates_passed": int(gates_passed),
        "gates_total": 4,
        "checks_passed": int(checks_passed),
        "checks_total": int(checks_total),
        "holm_passed": int(holm_passed),
        "holm_total": len(holm_all),
        "overall_pass": bool(gates_passed == 4),
    }
    if env_info is not None:
        out_summary["environment"] = dict(env_info)
    return out_summary
