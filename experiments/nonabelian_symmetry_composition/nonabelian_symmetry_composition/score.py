"""Exact Gate Evaluator, Holm-Bonferroni Sign Tests, and Minimal Archive Verifier for NA-1.

Recomputes every primary gate check, effect size, within-world nesting check, and exact
one-sided binomial sign test directly from raw `per_world.jsonl` rows and `theorem_witnesses`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .worlds import DEV_SEED_HI, DEV_SEED_LO, SEALED_SEED_HI, SEALED_SEED_LO


ALPHA = 0.05


def exact_one_sided_sign_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Exact conservative one-sided binomial sign test for H1: a > b across n paired worlds.

    Ties are counted conservatively in the denominator n (never dropped).
    p_raw = P(Bin(n, 0.5) >= wins).
    """
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Mismatched or empty paired arrays: len(a)={len(a)}, len(b)={len(b)}")
    n = len(a)
    wins = 0
    losses = 0
    ties = 0
    diffs: List[float] = []
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite metric value in sign test: ({x}, {y})")
        d = float(x) - float(y)
        diffs.append(d)
        if d > tol:
            wins += 1
        elif d < -tol:
            losses += 1
        else:
            ties += 1
    p_raw = sum(math.comb(n, k) for k in range(wins, n + 1)) / float(2 ** n)
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(sum(a) / n),
        "mean_b": float(sum(b) / n),
        "mean_diff": float(sum(diffs) / n),
        "min_diff": float(min(diffs)),
        "max_diff": float(max(diffs)),
        "p_raw": float(p_raw),
    }


def apply_holm_bonferroni(tests: List[Dict[str, Any]], alpha: float = ALPHA) -> List[Dict[str, Any]]:
    """Apply exact step-down Holm-Bonferroni correction across a family of tests."""
    m = len(tests)
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = m - rank
        val = min(1.0, float(tests[idx]["p_raw"]) * mult)
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    out: List[Dict[str, Any]] = []
    for i, item in enumerate(tests):
        rec = dict(item)
        rec["p_holm"] = float(adjusted[i])
        rec["pass"] = bool(adjusted[i] < alpha and item["mean_diff"] > 0.0)
        out.append(rec)
    return out


def _check_finite_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite_recursive(v, f"{path}[{i}]")


def evaluate_suite(
    rows: List[Dict[str, Any]],
    theorem_witnesses: Dict[str, Any],
    split: str,
) -> Dict[str, Any]:
    """Recompute all 4 gates and 3 Holm families (12 exact sign tests) from raw rows."""
    _check_finite_recursive(rows, "rows")
    _check_finite_recursive(theorem_witnesses, "theorem_witnesses")

    lo, hi = (DEV_SEED_LO, DEV_SEED_HI) if split == "dev" else (SEALED_SEED_LO, SEALED_SEED_HI)
    seen_seeds = set()
    for r in rows:
        if r.get("split") != split:
            raise ValueError(f"Split mismatch in row {r.get('world_id')}: {r.get('split')} != {split}")
        s = int(r["seed"])
        bs = int(r["base_world_seed"])
        if not (lo <= s < hi):
            raise ValueError(f"Seed {s} outside {split} interval [{lo}, {hi})")
        if not (lo <= bs < hi):
            raise ValueError(f"base_world_seed {bs} outside {split} interval [{lo}, {hi})")
        if s in seen_seeds:
            raise ValueError(f"Duplicate seed {s} in rows")
        seen_seeds.add(s)

    g1_rows = sorted([r for r in rows if r["gate"] == "gate1_q8_obstruction"], key=lambda r: r["world_id"])
    g2_rows = sorted([r for r in rows if r["gate"] == "gate2_clean_composition"], key=lambda r: r["world_id"])
    g3_rows = sorted([r for r in rows if r["gate"] == "gate3_corrupted_living"], key=lambda r: r["world_id"])
    g4a_rows = sorted([r for r in rows if r["gate"] == "gate4a_g2_quadrant"], key=lambda r: r["world_id"])
    g4b_rows = sorted([r for r in rows if r["gate"] == "gate4b_phase_boundary"], key=lambda r: r["world_id"])

    if len(g1_rows) != 4 or len(g2_rows) != 8 or len(g3_rows) != 8 or len(g4a_rows) != 8 or len(g4b_rows) != 32:
        raise ValueError(
            f"Unexpected row counts: G1={len(g1_rows)} G2={len(g2_rows)} "
            f"G3={len(g3_rows)} G4A={len(g4a_rows)} G4B={len(g4b_rows)}"
        )

    # ------------------------------------------------------------------
    # Gate 1: 8-Theorem Witnesses, SO(r)/O(r) Gauge & Production Equivariance, Q8 Obstruction
    # ------------------------------------------------------------------
    witness_checks = theorem_witnesses.get("checks", {})
    witness_pass_count = sum(1 for v in witness_checks.values() if bool(v.get("pass")))
    witness_total = len(witness_checks)
    max_gauge_pos_err = max(float(r["gauge_invariance_pos_err"]) for r in g1_rows)
    max_gauge_neg_err = max(float(r["gauge_invariance_neg_err"]) for r in g1_rows)
    both_det_signs_ok = all(
        float(r["gauge_det_pos"]) > 0.999999 and float(r["gauge_det_neg"]) < -0.999999
        for r in g1_rows
    )
    max_cont_perm_err = max(float(r["continuous_step_perm_equivariance_err"]) for r in g1_rows)
    max_prod_perm_err = max(float(r["production_perm_equivariance_err"]) for r in g1_rows)

    q8_o3_mean_2hop = sum(float(r["methods"]["living_nonabelian_o3"]["noncomm_2hop_acc"]) for r in g1_rows) / 4.0
    q8_o3_max_2hop = max(float(r["methods"]["living_nonabelian_o3"]["noncomm_2hop_acc"]) for r in g1_rows)
    q8_o3_max_4hop = max(float(r["methods"]["living_nonabelian_o3"]["unseen_4hop_acc"]) for r in g1_rows)
    q8_o4_min_atom = min(float(r["methods"]["living_nonabelian_o4"]["held_atomic_acc"]) for r in g1_rows)
    q8_o4_min_2hop = min(float(r["methods"]["living_nonabelian_o4"]["noncomm_2hop_acc"]) for r in g1_rows)
    q8_o4_min_4hop = min(float(r["methods"]["living_nonabelian_o4"]["unseen_4hop_acc"]) for r in g1_rows)

    g1_checks = {
        "theorem_witnesses_8_of_8": bool(witness_total == 8 and witness_pass_count == 8),
        "gauge_invariance_both_det_signs_le_1e12": bool(
            both_det_signs_ok and max_gauge_pos_err <= 1e-12 and max_gauge_neg_err <= 1e-12
        ),
        "continuous_and_production_perm_equivariance_le_1e10": bool(
            max_cont_perm_err <= 1e-10 and max_prod_perm_err <= 1e-10
        ),
        "q8_o3_obstructed_mean_le_0p55_max_le_0p65": bool(
            q8_o3_mean_2hop <= 0.55 and q8_o3_max_2hop <= 0.65 and q8_o3_max_4hop <= 0.65
        ),
        "q8_o4_crystallized_ge_0p95": bool(
            q8_o4_min_atom >= 0.95 and q8_o4_min_2hop >= 0.95 and q8_o4_min_4hop >= 0.95
        ),
    }
    gate1 = {
        "pass": all(g1_checks.values()),
        "checks": g1_checks,
        "metrics": {
            "witness_pass_count": witness_pass_count,
            "witness_total": witness_total,
            "max_gauge_invariance_pos_err": max_gauge_pos_err,
            "max_gauge_invariance_neg_err": max_gauge_neg_err,
            "max_continuous_step_perm_equivariance_err": max_cont_perm_err,
            "max_production_perm_equivariance_err": max_prod_perm_err,
            "q8_o3_mean_noncomm_2hop": q8_o3_mean_2hop,
            "q8_o3_max_noncomm_2hop": q8_o3_max_2hop,
            "q8_o3_max_unseen_4hop": q8_o3_max_4hop,
            "q8_o4_mean_held_atomic": sum(r["methods"]["living_nonabelian_o4"]["held_atomic_acc"] for r in g1_rows) / 4.0,
            "q8_o4_min_held_atomic": q8_o4_min_atom,
            "q8_o4_min_noncomm_2hop": q8_o4_min_2hop,
            "q8_o4_min_unseen_4hop": q8_o4_min_4hop,
        },
    }

    # ------------------------------------------------------------------
    # Gate 2: Clean Sparse Non-Abelian Discovery & Strict Unseen Composition (Holm Family 1)
    # ------------------------------------------------------------------
    f1_raw = [
        {
            "id": "F1_1_living_vs_abelian_held_atomic",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g2_rows],
                [r["methods"]["living_abelian_u1"]["held_atomic_acc"] for r in g2_rows],
            ),
        },
        {
            "id": "F1_2_living_vs_abelian_noncomm_2hop",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["noncomm_2hop_acc"] for r in g2_rows],
                [r["methods"]["living_abelian_u1"]["noncomm_2hop_acc"] for r in g2_rows],
            ),
        },
        {
            "id": "F1_3_living_vs_abelian_unseen_4hop",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["unseen_4hop_acc"] for r in g2_rows],
                [r["methods"]["living_abelian_u1"]["unseen_4hop_acc"] for r in g2_rows],
            ),
        },
        {
            "id": "F1_4_living_vs_spectral_unseen_4hop",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["unseen_4hop_acc"] for r in g2_rows],
                [r["methods"]["static_spectral_procrustes"]["unseen_4hop_acc"] for r in g2_rows],
            ),
        },
    ]
    f1_holm = apply_holm_bonferroni(f1_raw)

    g2_living_atom = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g2_rows) / 8.0
    g2_living_2hop = sum(r["methods"]["living_nonabelian"]["noncomm_2hop_acc"] for r in g2_rows) / 8.0
    g2_living_4hop = sum(r["methods"]["living_nonabelian"]["unseen_4hop_acc"] for r in g2_rows) / 8.0
    g2_lookup_max_atom = max(float(r["methods"]["direct_lookup"]["held_atomic_acc"]) for r in g2_rows)
    g2_lookup_max_2hop = max(float(r["methods"]["direct_lookup"]["noncomm_2hop_acc"]) for r in g2_rows)
    g2_lookup_max_4hop = max(float(r["methods"]["direct_lookup"]["unseen_4hop_acc"]) for r in g2_rows)
    g2_comm_nonab_min = min(float(r["methods"]["living_nonabelian"]["mean_commutator_norm"]) for r in g2_rows)
    g2_comm_ab_max = max(float(r["methods"]["living_abelian_u1"]["mean_commutator_norm"]) for r in g2_rows)

    g2_checks = {
        "holm_family1_all_4_pass": all(t["pass"] for t in f1_holm),
        "living_mean_held_atomic_ge_0p90": bool(g2_living_atom >= 0.90),
        "living_mean_noncomm_2hop_ge_0p90": bool(g2_living_2hop >= 0.90),
        "living_mean_unseen_4hop_ge_0p85": bool(g2_living_4hop >= 0.85),
        "direct_lookup_all_strict_queries_eq_0": bool(
            g2_lookup_max_atom == 0.0 and g2_lookup_max_2hop == 0.0 and g2_lookup_max_4hop == 0.0
        ),
        "commutator_separation_8_of_8": bool(g2_comm_nonab_min > 0.25 and g2_comm_ab_max <= 1e-12),
    }
    gate2 = {
        "pass": all(g2_checks.values()),
        "checks": g2_checks,
        "holm_family1": f1_holm,
        "metrics": {
            "living_mean_held_atomic": g2_living_atom,
            "living_mean_noncomm_2hop": g2_living_2hop,
            "living_mean_unseen_4hop": g2_living_4hop,
            "abelian_mean_held_atomic": sum(r["methods"]["living_abelian_u1"]["held_atomic_acc"] for r in g2_rows) / 8.0,
            "abelian_mean_noncomm_2hop": sum(r["methods"]["living_abelian_u1"]["noncomm_2hop_acc"] for r in g2_rows) / 8.0,
            "abelian_mean_unseen_4hop": sum(r["methods"]["living_abelian_u1"]["unseen_4hop_acc"] for r in g2_rows) / 8.0,
            "spectral_mean_held_atomic": sum(r["methods"]["static_spectral_procrustes"]["held_atomic_acc"] for r in g2_rows) / 8.0,
            "spectral_mean_unseen_4hop": sum(r["methods"]["static_spectral_procrustes"]["unseen_4hop_acc"] for r in g2_rows) / 8.0,
            "direct_lookup_max_held_atomic": g2_lookup_max_atom,
            "direct_lookup_max_noncomm_2hop": g2_lookup_max_2hop,
            "direct_lookup_max_unseen_4hop": g2_lookup_max_4hop,
            "living_min_commutator_norm": g2_comm_nonab_min,
            "abelian_max_commutator_norm": g2_comm_ab_max,
        },
    }

    # ------------------------------------------------------------------
    # Gate 3: Living Lattice Necessity (dK/dt != 0) Under Blind Corruption (Holm Family 2)
    # ------------------------------------------------------------------
    f2_raw = [
        {
            "id": "F2_1_living_vs_frozen_held_atomic",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g3_rows],
                [r["methods"]["frozen_nonabelian"]["held_atomic_acc"] for r in g3_rows],
            ),
        },
        {
            "id": "F2_2_living_vs_matchedK_held_atomic",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g3_rows],
                [r["methods"]["frozen_matched_mean_k"]["held_atomic_acc"] for r in g3_rows],
            ),
        },
        {
            "id": "F2_3_living_vs_matchedK_unseen_4hop",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["unseen_4hop_acc"] for r in g3_rows],
                [r["methods"]["frozen_matched_mean_k"]["unseen_4hop_acc"] for r in g3_rows],
            ),
        },
        {
            "id": "F2_4_living_vs_abelian_noncomm_2hop",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["noncomm_2hop_acc"] for r in g3_rows],
                [r["methods"]["living_abelian_u1"]["noncomm_2hop_acc"] for r in g3_rows],
            ),
        },
    ]
    f2_holm = apply_holm_bonferroni(f2_raw)

    g3_living_atom = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g3_rows) / 8.0
    g3_living_2hop = sum(r["methods"]["living_nonabelian"]["noncomm_2hop_acc"] for r in g3_rows) / 8.0
    g3_living_4hop = sum(r["methods"]["living_nonabelian"]["unseen_4hop_acc"] for r in g3_rows) / 8.0
    g3_ratios = [
        float(r["methods"]["living_nonabelian"]["K_clean_mean"]) /
        max(float(r["methods"]["living_nonabelian"]["K_corrupt_mean"]), 1e-12)
        for r in g3_rows
    ]
    g3_melt_mean = sum(float(r["methods"]["living_nonabelian"]["corrupt_melt_frac"]) for r in g3_rows) / 8.0

    g3_checks = {
        "holm_family2_all_4_pass": all(t["pass"] for t in f2_holm),
        "living_mean_held_atomic_ge_0p85": bool(g3_living_atom >= 0.85),
        "living_mean_unseen_4hop_ge_0p80": bool(g3_living_4hop >= 0.80),
        "clr_purification_ratio_ge_2p5_all_8": bool(all(rat >= 2.5 for rat in g3_ratios)),
        "clr_corrupt_melt_frac_mean_ge_0p70": bool(g3_melt_mean >= 0.70),
    }
    gate3 = {
        "pass": all(g3_checks.values()),
        "checks": g3_checks,
        "holm_family2": f2_holm,
        "metrics": {
            "living_mean_held_atomic": g3_living_atom,
            "living_mean_noncomm_2hop": g3_living_2hop,
            "living_mean_unseen_4hop": g3_living_4hop,
            "frozen_mean_held_atomic": sum(r["methods"]["frozen_nonabelian"]["held_atomic_acc"] for r in g3_rows) / 8.0,
            "frozen_mean_unseen_4hop": sum(r["methods"]["frozen_nonabelian"]["unseen_4hop_acc"] for r in g3_rows) / 8.0,
            "matchedK_mean_held_atomic": sum(r["methods"]["frozen_matched_mean_k"]["held_atomic_acc"] for r in g3_rows) / 8.0,
            "matchedK_mean_unseen_4hop": sum(r["methods"]["frozen_matched_mean_k"]["unseen_4hop_acc"] for r in g3_rows) / 8.0,
            "abelian_mean_noncomm_2hop": sum(r["methods"]["living_abelian_u1"]["noncomm_2hop_acc"] for r in g3_rows) / 8.0,
            "spectral_mean_held_atomic": sum(r["methods"]["static_spectral_procrustes"]["held_atomic_acc"] for r in g3_rows) / 8.0,
            "K_clean_mean": sum(r["methods"]["living_nonabelian"]["K_clean_mean"] for r in g3_rows) / 8.0,
            "K_corrupt_mean": sum(r["methods"]["living_nonabelian"]["K_corrupt_mean"] for r in g3_rows) / 8.0,
            "min_K_clean_to_corrupt_ratio": min(g3_ratios),
            "corrupt_melt_frac_mean": g3_melt_mean,
        },
    }

    # ------------------------------------------------------------------
    # Gate 4: True G2 Disjoint Quadrant Generalization & Within-World Phase Boundary (Holm Family 3)
    # ------------------------------------------------------------------
    by_level: Dict[str, List[Dict[str, Any]]] = {"p00": [], "p25": [], "p50": [], "p75": []}
    for r in g4b_rows:
        tag = r["world_id"].split("_")[-1]
        if tag not in by_level:
            raise ValueError(f"Unexpected Gate 4B level tag in {r['world_id']}")
        by_level[tag].append(r)
    for tag, lst in by_level.items():
        lst.sort(key=lambda r: r["world_id"])
        if len(lst) != 8:
            raise ValueError(f"Expected 8 worlds at level {tag}, got {len(lst)}")

    # Verify true within-world pairing across all 8 Gate 4B replicates
    paired_nesting_ok = True
    for i in range(8):
        ref = by_level["p00"][i]
        for tag in ("p25", "p50", "p75"):
            cur = by_level[tag][i]
            if (
                int(cur["base_world_seed"]) != int(ref["base_world_seed"])
                or int(cur["metadata"]["n_obs_clean"]) != int(ref["metadata"]["n_obs_clean"])
                or cur["metadata"]["held_atomic_sha256"] != ref["metadata"]["held_atomic_sha256"]
                or cur["metadata"]["true_action_sha256"] != ref["metadata"]["true_action_sha256"]
            ):
                paired_nesting_ok = False

    f3_raw = [
        {
            "id": "F3_1_g2_living_vs_abelian_quadrant_atomic",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g4a_rows],
                [r["methods"]["living_abelian_u1"]["held_atomic_acc"] for r in g4a_rows],
            ),
        },
        {
            "id": "F3_2_g2_living_vs_spectral_quadrant_atomic",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g4a_rows],
                [r["methods"]["static_spectral_procrustes"]["held_atomic_acc"] for r in g4a_rows],
            ),
        },
        {
            "id": "F3_3_g2_living_vs_abelian_cross_factor",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["g2_cross_factor_acc"] for r in g4a_rows],
                [r["methods"]["living_abelian_u1"]["g2_cross_factor_acc"] for r in g4a_rows],
            ),
        },
        {
            "id": "F3_4_boundary_living_p25_vs_p75_within_world",
            **exact_one_sided_sign_test(
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in by_level["p25"]],
                [r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in by_level["p75"]],
            ),
        },
    ]
    f3_holm = apply_holm_bonferroni(f3_raw)

    g4a_living_atom = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in g4a_rows) / 8.0
    g4a_living_cross = sum(r["methods"]["living_nonabelian"]["g2_cross_factor_acc"] for r in g4a_rows) / 8.0
    g4a_lookup_max_atom = max(float(r["methods"]["direct_lookup"]["held_atomic_acc"]) for r in g4a_rows)
    g4a_lookup_max_cross = max(float(r["methods"]["direct_lookup"]["g2_cross_factor_acc"]) for r in g4a_rows)
    g4a_lookup_comm_max_cross = max(
        float(r["methods"]["direct_lookup"]["g2_cross_factor_commuting_acc"]) for r in g4a_rows
    )

    p00_living = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in by_level["p00"]) / 8.0
    p25_living = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in by_level["p25"]) / 8.0
    p50_living = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in by_level["p50"]) / 8.0
    p75_living = sum(r["methods"]["living_nonabelian"]["held_atomic_acc"] for r in by_level["p75"]) / 8.0

    p00_frozen = sum(r["methods"]["frozen_nonabelian"]["held_atomic_acc"] for r in by_level["p00"]) / 8.0
    p25_frozen = sum(r["methods"]["frozen_nonabelian"]["held_atomic_acc"] for r in by_level["p25"]) / 8.0
    p50_frozen = sum(r["methods"]["frozen_nonabelian"]["held_atomic_acc"] for r in by_level["p50"]) / 8.0
    p75_frozen = sum(r["methods"]["frozen_nonabelian"]["held_atomic_acc"] for r in by_level["p75"]) / 8.0

    g4_checks = {
        "holm_family3_all_4_pass": all(t["pass"] for t in f3_holm),
        "g2_living_quadrant_atomic_ge_0p85": bool(g4a_living_atom >= 0.85),
        "g2_living_cross_factor_ge_0p85": bool(g4a_living_cross >= 0.85),
        "g2_direct_and_commuting_lookup_eq_0": bool(
            g4a_lookup_max_atom == 0.0 and g4a_lookup_max_cross == 0.0 and g4a_lookup_comm_max_cross == 0.0
        ),
        "boundary_within_world_nesting_verified": bool(paired_nesting_ok),
        "boundary_p25_living_ge_0p85_and_beats_frozen_by_0p25": bool(
            p25_living >= 0.85 and (p25_living - p25_frozen) >= 0.25
        ),
        "boundary_p75_honest_breakdown_le_0p45": bool(p75_living <= 0.45),
    }
    gate4 = {
        "pass": all(g4_checks.values()),
        "checks": g4_checks,
        "holm_family3": f3_holm,
        "metrics": {
            "g2_living_mean_quadrant_atomic": g4a_living_atom,
            "g2_living_mean_cross_factor": g4a_living_cross,
            "g2_abelian_mean_quadrant_atomic": sum(r["methods"]["living_abelian_u1"]["held_atomic_acc"] for r in g4a_rows) / 8.0,
            "g2_abelian_mean_cross_factor": sum(r["methods"]["living_abelian_u1"]["g2_cross_factor_acc"] for r in g4a_rows) / 8.0,
            "g2_spectral_mean_quadrant_atomic": sum(r["methods"]["static_spectral_procrustes"]["held_atomic_acc"] for r in g4a_rows) / 8.0,
            "g2_direct_lookup_max_quadrant_atomic": g4a_lookup_max_atom,
            "g2_direct_lookup_max_cross_factor": g4a_lookup_max_cross,
            "g2_commuting_lookup_max_cross_factor": g4a_lookup_comm_max_cross,
            "g2_living_max_cross_commutator_norm": max(
                float(r["methods"]["living_nonabelian"]["cross_factor_commutator_norm"]) for r in g4a_rows
            ),
            "g2_living_max_cross_block_defect_norm": max(
                float(r["methods"]["living_nonabelian"]["cross_block_defect_norm"]) for r in g4a_rows
            ),
            "phase_boundary_living": {"p00": p00_living, "p25": p25_living, "p50": p50_living, "p75": p75_living},
            "phase_boundary_frozen": {"p00": p00_frozen, "p25": p25_frozen, "p50": p50_frozen, "p75": p75_frozen},
        },
    }

    all_gates = {
        "gate1_formal_and_obstruction": gate1,
        "gate2_clean_composition": gate2,
        "gate3_corrupted_living": gate3,
        "gate4_g2_and_phase_boundary": gate4,
    }
    n_gates_pass = sum(1 for g in all_gates.values() if g["pass"])
    all_checks = (
        list(g1_checks.values())
        + list(g2_checks.values())
        + list(g3_checks.values())
        + list(g4_checks.values())
    )
    all_holm = f1_holm + f2_holm + f3_holm
    return {
        "experiment": "NA-1",
        "name": "nonabelian_symmetry_composition",
        "split": split,
        "overall_pass": bool(n_gates_pass == 4),
        "gates_passed": n_gates_pass,
        "gates_total": 4,
        "checks_passed": sum(1 for c in all_checks if c),
        "checks_total": len(all_checks),
        "holm_passed": sum(1 for t in all_holm if t["pass"]),
        "holm_total": len(all_holm),
        "gates": all_gates,
        "theorem_witnesses": theorem_witnesses,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_archive(archive_dir: Path) -> Dict[str, Any]:
    """Minimal scientific provenance verifier: SHA-256 receipts, split seal, finiteness, exact recomputation."""
    summary_path = archive_dir / "summary.json"
    rows_path = archive_dir / "per_world.jsonl"
    receipts_path = archive_dir / "receipts.sha256"

    for p in (summary_path, rows_path, receipts_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required archive artifact: {p.name}")

    expected_hashes: Dict[str, str] = {}
    for line in receipts_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split("  ", 1)
        expected_hashes[fname] = digest
    for fname, expected in expected_hashes.items():
        actual = sha256_file(archive_dir / fname)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")

    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    recomputed = evaluate_suite(rows, stored["theorem_witnesses"], stored["split"])
    for key in ("overall_pass", "gates_passed", "checks_passed", "holm_passed", "gates"):
        if json.dumps(stored[key], sort_keys=True) != json.dumps(recomputed[key], sort_keys=True):
            raise ValueError(f"Recomputed summary mismatch on key {key!r}")

    return {
        "verified": True,
        "split": stored["split"],
        "overall_pass": stored["overall_pass"],
        "gates_passed": stored["gates_passed"],
        "checks_passed": stored["checks_passed"],
        "checks_total": stored["checks_total"],
        "holm_passed": stored["holm_passed"],
        "holm_total": stored["holm_total"],
        "n_rows": len(rows),
        "verified_files": sorted(expected_hashes.keys()),
    }
