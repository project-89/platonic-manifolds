"""Pre-registered evaluator & statistical gate scorer for Experiment R-J24.

Minimal, auditable scientific validator:
  - Schema & finiteness checks on per_world.jsonl
  - Exact split disjointness (DEV vs CONFIRMATORY vs SMOKE seed sets)
  - Exact paired sign-flip permutation p-values (exhaustive for n <= 16, 100,000 draws for n > 16)
  - Holm-Bonferroni adjustment within each gate family
  - Exact recomputation of all 4 gates and 5 core invariants from raw per-world rows.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from lattice_core import KSTAR_5

DEV_SEED_LO, DEV_SEED_HI = 1_310_000, 1_319_999
CONFIRM_SEED_LO, CONFIRM_SEED_HI = 2_400_000, 2_499_999
SMOKE_SEED_LO, SMOKE_SEED_HI = 9_240_000, 9_240_999


def exact_paired_signflip_pvalue(diffs: np.ndarray, *, alternative: str = "greater", seed: int = 24_000_001) -> float:
    """One-sided paired sign-flip permutation test on mean(diffs).

    Uses exact 2^n enumeration for n <= 16 and 100,000 deterministic sign flips for n > 16.
    """
    x = np.asarray(diffs, dtype=np.float64)
    n = len(x)
    if n == 0:
        return 1.0
    if alternative == "less":
        x = -x
    obs = float(np.mean(x))
    tol = 1e-12 * max(1.0, abs(obs))
    if n <= 16:
        # Exact enumeration over all 2^n sign assignments
        total = 1 << n
        # Vectorized bitmask signs for fast exact evaluation
        idx = np.arange(total, dtype=np.uint32)[:, None]
        bits = (idx >> np.arange(n, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        means = (signs @ x) / float(n)
        count = int(np.sum(means >= obs - tol))
        return float(count / total)
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    n_perm = 100_000
    chunk = 10_000
    ge_count = 0
    for _ in range(n_perm // chunk):
        signs = rng.choice([-1.0, 1.0], size=(chunk, n))
        means = (signs @ x) / float(n)
        ge_count += int(np.sum(means >= obs - tol))
    return float((ge_count + 1) / (n_perm + 1))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def ols_slope(xs: np.ndarray, ys: np.ndarray) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = float(np.dot(xm, xm))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(xm, ym) / denom)


def _check_finite_recursive(obj, path: str = "root") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite_recursive(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite_recursive(v, f"{path}[{i}]"))
    return bad


def score_rows(
    rows: list[dict],
    *,
    mode: str = "confirm",
    git_clean: bool | None = None,
    bundle_sha: str | None = None,
) -> dict:
    """Recompute all 4 gates, 14 checks, and 5 exact invariants purely from raw per-world rows."""
    if not rows:
        raise ValueError("No per-world rows provided.")

    bad_finite = _check_finite_recursive(rows, "rows")
    if bad_finite:
        raise ValueError(f"Non-finite values in per-world rows: {bad_finite[:5]}")

    seeds = [int(r["seed"]) for r in rows]
    unique_seeds = len(set(seeds)) == len(seeds)
    in_dev = any(DEV_SEED_LO <= s <= DEV_SEED_HI for s in seeds)
    if mode == "confirm":
        split_ok = unique_seeds and (not in_dev) and all(CONFIRM_SEED_LO <= s <= CONFIRM_SEED_HI for s in seeds) and len(rows) == 32
        prov_ok = split_ok and (git_clean is True) and bool(bundle_sha)
    else:
        split_ok = unique_seeds and (not in_dev) and all(SMOKE_SEED_LO <= s <= SMOKE_SEED_HI for s in seeds)
        prov_ok = split_ok and bool(bundle_sha if bundle_sha is not None else True)

    arm_20 = [r for r in rows if r["arm"] == "factoring_20b"]
    arm_24 = [r for r in rows if r["arm"] == "factoring_24b"]
    arm_fact = arm_20 + arm_24
    arm_44 = [r for r in rows if r["arm"] == "wall_44b"]

    # Exact invariants (5/5)
    inv1 = all(bool(r["invariants"]["primality_and_base_separation"]) for r in rows)
    inv2 = all(bool(r["invariants"]["unimodular_basis_exact"]) for r in rows)
    inv3 = all(bool(r["invariants"]["exact_factor_and_smooth_relations"]) for r in rows)
    inv4 = all(bool(r["invariants"]["continuous_capital_lyapunov"]) for r in rows)
    inv5 = bool(prov_ok)
    invariants = {
        "inv_primality_and_base_separation": inv1,
        "inv_unimodular_basis_exact": inv2,
        "inv_exact_factor_and_smooth_relations": inv3,
        "inv_continuous_capital_lyapunov": inv4,
        "inv_provenance_and_split_seal": inv5,
    }

    # --- Gate G1: Compact-Dimension End-to-End GF(2) Factorization & Zero-LLL Control ---
    fac_20_liv = sum(1 for r in arm_20 if r["methods"]["living_reset"]["factored"])
    fac_24_liv = sum(1 for r in arm_24 if r["methods"]["living_reset"]["factored"])
    fac_20_raw = sum(1 for r in arm_20 if r["methods"]["raw_living_reset"]["factored"])
    fac_fact_liv = np.array([1.0 if r["methods"]["living_reset"]["factored"] else 0.0 for r in arm_fact])
    fac_fact_bab = np.array([1.0 if r["methods"]["babai_same_bases"]["factored"] else 0.0 for r in arm_fact])
    p_g1_bab = exact_paired_signflip_pvalue(fac_fact_liv - fac_fact_bab, alternative="greater", seed=24_001)

    clash_20_liv = np.array([r["methods"]["living_reset"]["med_clash"] for r in arm_20], dtype=np.float64)
    clash_20_raw = np.array([r["methods"]["raw_living_reset"]["med_clash"] for r in arm_20], dtype=np.float64)
    yld_20_liv = np.array([r["methods"]["living_reset"]["smooth_yield"] for r in arm_20], dtype=np.float64)
    yld_20_raw = np.array([r["methods"]["raw_living_reset"]["smooth_yield"] for r in arm_20], dtype=np.float64)
    w_20_liv = np.array([r["methods"]["living_reset"]["med_log2w"] for r in arm_20], dtype=np.float64)
    w_20_raw = np.array([r["methods"]["raw_living_reset"]["med_log2w"] for r in arm_20], dtype=np.float64)
    p_g1_raw_yld = exact_paired_signflip_pvalue(yld_20_liv - yld_20_raw, alternative="greater", seed=24_007)
    p_g1_holm = holm_adjust([p_g1_bab, p_g1_raw_yld])

    raw_clash_ratio = float(np.median(clash_20_raw / np.maximum(clash_20_liv, 1e-30)))
    raw_yld_ratio = float(np.median(yld_20_liv / np.maximum(yld_20_raw, 1e-12)))
    raw_w_delta = float(np.median(w_20_liv - w_20_raw))

    req_20 = 9 if mode == "confirm" else max(1, len(arm_20))
    req_24 = 5 if mode == "confirm" else max(1, len(arm_24))
    g1_checks = {
        "g1_factor_rate_20b": {
            "passed": fac_20_liv >= req_20,
            "value": f"{fac_20_liv}/{len(arm_20)}",
            "threshold": f">= {req_20}/{len(arm_20)}",
        },
        "g1_factor_rate_24b": {
            "passed": fac_24_liv >= req_24,
            "value": f"{fac_24_liv}/{len(arm_24)}",
            "threshold": f">= {req_24}/{len(arm_24)}",
        },
        "g1_beats_babai_factoring": {
            "passed": bool(float(np.mean(fac_fact_liv)) > float(np.mean(fac_fact_bab)) and (p_g1_holm[0] < 0.05 if mode == "confirm" else True)),
            "living_rate": float(np.mean(fac_fact_liv)),
            "babai_rate": float(np.mean(fac_fact_bab)),
            "p_raw": p_g1_bab,
            "p_holm": p_g1_holm[0],
        },
        "g1_unimodular_beats_raw_zero_lll": {
            "passed": bool(
                raw_clash_ratio >= 1000.0
                and raw_w_delta <= -3.0
                and raw_yld_ratio >= 2.0
                and (p_g1_holm[1] < 0.01 if mode == "confirm" else True)
            ),
            "raw_factored_20b": f"{fac_20_raw}/{len(arm_20)}",
            "med_clash_compression_ratio": raw_clash_ratio,
            "med_log2w_delta_bits": raw_w_delta,
            "med_yield_ratio": raw_yld_ratio,
            "p_raw": p_g1_raw_yld,
            "p_holm": p_g1_holm[1],
        },
    }
    g1_pass = all(c["passed"] for c in g1_checks.values())

    # --- Gate G2: Living Foundation.CLR Ridge-Softening & Basin-Funneling Advantage over Frozen-K ---
    soft_ok_count = sum(
        1
        for r in rows
        if r["methods"]["living_reset"]["k_pre_min"] < 0.10 * KSTAR_5
        and (r["k"] * r["methods"]["living_reset"]["frac_soft"]) >= 0.80
        and abs(r["methods"]["frozen_K"]["k_pre_min"] - KSTAR_5) < 1e-9
        and r["methods"]["frozen_K"]["frac_soft"] == 0.0
    )
    clash_liv = np.array([r["methods"]["living_reset"]["med_clash"] for r in rows], dtype=np.float64)
    clash_frz = np.array([r["methods"]["frozen_K"]["med_clash"] for r in rows], dtype=np.float64)
    clash_ratios = clash_liv / np.maximum(clash_frz, 1e-30)
    log_clash_diff = np.log(np.maximum(clash_liv, 1e-30)) - np.log(np.maximum(clash_frz, 1e-30))

    w_liv = np.array([r["methods"]["living_reset"]["med_log2w"] for r in rows], dtype=np.float64)
    w_frz = np.array([r["methods"]["frozen_K"]["med_log2w"] for r in rows], dtype=np.float64)
    w_diff = w_liv - w_frz

    yld_liv_f = np.array([r["methods"]["living_reset"]["smooth_yield"] for r in arm_fact], dtype=np.float64)
    yld_frz_f = np.array([r["methods"]["frozen_K"]["smooth_yield"] for r in arm_fact], dtype=np.float64)
    yld_ratios = yld_liv_f / np.maximum(yld_frz_f, 1e-12)
    yld_diff = yld_liv_f - yld_frz_f

    p_g2_raw = [
        exact_paired_signflip_pvalue(log_clash_diff, alternative="less", seed=24_002),
        exact_paired_signflip_pvalue(w_diff, alternative="less", seed=24_003),
        exact_paired_signflip_pvalue(yld_diff, alternative="greater", seed=24_004),
    ]
    p_g2_holm = holm_adjust(p_g2_raw)
    p_thresh_g2 = 1e-4 if mode == "confirm" else 1.0
    p_thresh_g2y = 1e-3 if mode == "confirm" else 1.0

    g2_checks = {
        "g2_autonomous_ridge_softening": {
            "passed": soft_ok_count == len(rows),
            "value": f"{soft_ok_count}/{len(rows)}",
            "med_k_pre_min": float(np.median([r["methods"]["living_reset"]["k_pre_min"] for r in rows])),
            "med_soft_bonds_per_traj": float(np.median([r["k"] * r["methods"]["living_reset"]["frac_soft"] for r in rows])),
        },
        "g2_clash_reduction": {
            "passed": bool(float(np.median(clash_ratios)) <= 0.85 and (p_g2_holm[0] < 1e-4 if mode == "confirm" else True)),
            "med_ratio": float(np.median(clash_ratios)),
            "wins": f"{int(np.sum(clash_liv < clash_frz))}/{len(rows)}",
            "p_raw": p_g2_raw[0],
            "p_holm": p_g2_holm[0],
        },
        "g2_residue_reduction": {
            "passed": bool(float(np.median(w_diff)) <= -1.20 and (p_g2_holm[1] < 1e-4 if mode == "confirm" else True)),
            "med_delta_bits": float(np.median(w_diff)),
            "wins": f"{int(np.sum(w_liv < w_frz))}/{len(rows)}",
            "p_raw": p_g2_raw[1],
            "p_holm": p_g2_holm[1],
        },
        "g2_smooth_yield_gain": {
            "passed": bool(float(np.median(yld_ratios)) >= 1.25 and (p_g2_holm[2] < 1e-3 if mode == "confirm" else True)),
            "med_ratio": float(np.median(yld_ratios)),
            "wins": f"{int(np.sum(yld_liv_f > yld_frz_f))}/{len(arm_fact)}",
            "p_raw": p_g2_raw[2],
            "p_holm": p_g2_holm[2],
        },
    }
    g2_pass = all(c["passed"] for c in g2_checks.values())

    # --- Gate G3: R-J23 Zero-Knob Equilibrium Reset (K <- K*) Dead-Bond Trap Escape ---
    dist_rst = np.array([r["methods"]["living_reset"]["dist_to_Z"] for r in rows], dtype=np.float64)
    dist_no = np.array([r["methods"]["living_no_reset"]["dist_to_Z"] for r in rows], dtype=np.float64)
    dist_ratios = dist_rst / np.maximum(dist_no, 1e-12)
    dist_diff = dist_rst - dist_no

    uniq_rst = np.array([r["methods"]["living_reset"]["unique_e"] for r in rows], dtype=np.float64)
    uniq_no = np.array([r["methods"]["living_no_reset"]["unique_e"] for r in rows], dtype=np.float64)
    uniq_ratios = uniq_rst / np.maximum(uniq_no, 1.0)
    uniq_diff = uniq_rst - uniq_no

    p_g3_raw = [
        exact_paired_signflip_pvalue(dist_diff, alternative="less", seed=24_005),
        exact_paired_signflip_pvalue(uniq_diff, alternative="greater", seed=24_006),
    ]
    p_g3_holm = holm_adjust(p_g3_raw)

    g3_checks = {
        "g3_sharper_integer_lock": {
            "passed": bool(int(np.sum(dist_rst < dist_no)) == len(rows) and float(np.median(dist_ratios)) <= 0.78 and (p_g3_holm[0] < 1e-4 if mode == "confirm" else True)),
            "med_ratio": float(np.median(dist_ratios)),
            "wins": f"{int(np.sum(dist_rst < dist_no))}/{len(rows)}",
            "p_raw": p_g3_raw[0],
            "p_holm": p_g3_holm[0],
        },
        "g3_higher_diversity": {
            "passed": bool(float(np.median(uniq_ratios)) >= 1.08 and (p_g3_holm[1] < 1e-4 if mode == "confirm" else True)),
            "med_ratio": float(np.median(uniq_ratios)),
            "wins": f"{int(np.sum(uniq_rst > uniq_no))}/{len(rows)}",
            "p_raw": p_g3_raw[1],
            "p_holm": p_g3_holm[1],
        },
    }
    g3_pass = all(c["passed"] for c in g3_checks.values())

    # --- Gate G4: Honest Verification of Lean Theorem 3 (Schnorr-Ducas Precision-Smoothness Barrier) ---
    bits_arr = np.array([r["bits"] for r in rows], dtype=np.float64)
    w_bab = np.array([r["methods"]["babai_same_bases"]["med_log2w"] for r in rows], dtype=np.float64)
    slope_bab = ols_slope(bits_arr, w_bab)
    slope_liv = ols_slope(bits_arr, w_liv)

    l1_bab_20 = float(np.mean([r["methods"]["babai_same_bases"]["med_l1"] for r in arm_20]))
    l1_bab_44 = float(np.mean([r["methods"]["babai_same_bases"]["med_l1"] for r in arm_44]))
    yld_20 = float(np.mean([r["methods"]["living_reset"]["smooth_yield"] for r in arm_20]))
    yld_44 = float(np.mean([r["methods"]["living_reset"]["smooth_yield"] for r in arm_44]))
    fac_44 = sum(1 for r in arm_44 if r["methods"]["living_reset"]["factored"])

    g4_checks = {
        "g4_babai_residue_linear_growth": {
            "passed": bool(slope_bab >= 0.50),
            "slope_bits_per_bit": slope_bab,
            "threshold": ">= 0.50",
        },
        "g4_living_residue_linear_growth": {
            "passed": bool(slope_liv >= 0.60),
            "slope_bits_per_bit": slope_liv,
            "threshold": ">= 0.60",
        },
        "g4_l1_norm_growth": {
            "passed": bool(l1_bab_44 - l1_bab_20 >= 4.0),
            "mean_l1_20b": l1_bab_20,
            "mean_l1_44b": l1_bab_44,
            "delta": l1_bab_44 - l1_bab_20,
        },
        "g4_smooth_yield_collapse": {
            "passed": bool(yld_44 <= 0.15 * yld_20 and fac_44 == 0),
            "mean_yield_20b": yld_20,
            "mean_yield_44b": yld_44,
            "ratio_44_to_20": float(yld_44 / max(yld_20, 1e-12)),
            "factored_44b": f"{fac_44}/{len(arm_44)}",
        },
    }
    g4_pass = all(c["passed"] for c in g4_checks.values())

    all_checks = {**g1_checks, **g2_checks, **g3_checks, **g4_checks}
    gates = {
        "G1_compact_factoring_and_zero_lll": {"passed": g1_pass, "checks": g1_checks},
        "G2_living_clr_ridge_softening_advantage": {"passed": g2_pass, "checks": g2_checks},
        "G3_rj23_reset_dead_bond_escape": {"passed": g3_pass, "checks": g3_checks},
        "G4_schnorr_ducas_precision_smoothness_wall": {"passed": g4_pass, "checks": g4_checks},
    }
    n_gates_pass = sum(1 for g in gates.values() if g["passed"])
    n_checks_pass = sum(1 for c in all_checks.values() if c["passed"])
    n_inv_pass = sum(1 for v in invariants.values() if v)
    overall_pass = (n_gates_pass == len(gates)) and (n_inv_pass == len(invariants))

    # Per-arm descriptive rollup for clean reporting
    arm_order = ("factoring_20b", "factoring_24b", "wall_28b", "wall_32b", "wall_36b", "wall_44b")
    per_arm = {}
    for arm in arm_order:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        arm_summary = {"n_worlds": len(sub), "bits": sub[0]["bits"], "k": sub[0]["k"], "C_scale": sub[0]["C_scale"], "methods": {}}
        method_names = list(sub[0]["methods"].keys())
        for m in method_names:
            arm_summary["methods"][m] = {
                "factored_count": sum(1 for r in sub if r["methods"][m]["factored"]),
                "mean_smooth": float(np.mean([r["methods"][m]["smooth_count"] for r in sub])),
                "mean_unique_e": float(np.mean([r["methods"][m]["unique_e"] for r in sub])),
                "mean_smooth_yield": float(np.mean([r["methods"][m]["smooth_yield"] for r in sub])),
                "med_log2w": float(np.median([r["methods"][m]["med_log2w"] for r in sub])),
                "med_clash": float(np.median([r["methods"][m]["med_clash"] for r in sub])),
                "med_l1": float(np.median([r["methods"][m]["med_l1"] for r in sub])),
                "mean_dist_to_Z": float(np.mean([r["methods"][m]["dist_to_Z"] for r in sub])) if sub[0]["methods"][m]["dist_to_Z"] is not None else None,
            }
        per_arm[arm] = arm_summary

    return {
        "overall": "PASS" if overall_pass else "FAIL",
        "mode": mode,
        "worlds": len(rows),
        "gates_passed": n_gates_pass,
        "gates_total": len(gates),
        "checks_passed": n_checks_pass,
        "checks_total": len(all_checks),
        "invariants_passed": n_inv_pass,
        "invariants_total": len(invariants),
        "invariants": invariants,
        "gates": gates,
        "per_arm": per_arm,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Score Experiment R-J24 per_world.jsonl")
    parser.add_argument("per_world", type=Path)
    parser.add_argument("--mode", choices=("confirm", "smoke"), default="confirm")
    parser.add_argument("--summary", type=Path, default=None, help="Optional sibling summary.json to read provenance git_clean/bundle_sha")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.per_world.read_text(encoding="utf-8").splitlines() if line.strip()]
    git_clean = None
    bundle_sha = None
    sum_path = args.summary if args.summary is not None else args.per_world.with_name("summary.json")
    if sum_path.exists():
        prov = json.loads(sum_path.read_text(encoding="utf-8")).get("provenance", {})
        git_clean = prov.get("git_clean")
        bundle_sha = prov.get("pre_run_bundle_sha256")
    summary = score_rows(rows, mode=args.mode, git_clean=git_clean, bundle_sha=bundle_sha)
    print(
        f"OVERALL={summary['overall']} | gates={summary['gates_passed']}/{summary['gates_total']} | "
        f"checks={summary['checks_passed']}/{summary['checks_total']} | "
        f"invariants={summary['invariants_passed']}/{summary['invariants_total']} | worlds={summary['worlds']}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
