"""Pre-registered evaluator & statistical gate scorer for Experiment R-J25."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from bit_osc_core import KSTAR_5

DEV_SEED_LO, DEV_SEED_HI = 1_325_000, 1_329_999
CONFIRM_SEED_LO, CONFIRM_SEED_HI = 2_500_000, 2_599_999
SMOKE_SEED_LO, SMOKE_SEED_HI = 9_250_000, 9_250_999


def exact_paired_signflip_pvalue(diffs: np.ndarray, *, alternative: str = "greater", seed: int = 25_000_001) -> float:
    x = np.asarray(diffs, dtype=np.float64)
    n = len(x)
    if n == 0:
        return 1.0
    if alternative == "less":
        x = -x
    obs = float(np.mean(x))
    tol = 1e-12 * max(1.0, abs(obs))
    if n <= 16:
        total = 1 << n
        idx = np.arange(total, dtype=np.uint32)[:, None]
        bits = (idx >> np.arange(n, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        means = (signs @ x) / float(n)
        return float(int(np.sum(means >= obs - tol)) / total)
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    n_perm = 100_000
    chunk = 10_000
    ge = 0
    for _ in range(n_perm // chunk):
        signs = rng.choice([-1.0, 1.0], size=(chunk, n))
        means = (signs @ x) / float(n)
        ge += int(np.sum(means >= obs - tol))
    return float((ge + 1) / (n_perm + 1))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return adj


def ols_slope(xs: np.ndarray, ys: np.ndarray) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = float(np.dot(xm, xm))
    return float(np.dot(xm, ym) / denom) if denom > 0.0 else 0.0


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
    cpp_parity_ok: bool | None = None,
) -> dict:
    if not rows:
        raise ValueError("No per-world rows provided.")
    bad_f = _check_finite_recursive(rows, "rows")
    if bad_f:
        raise ValueError(f"Non-finite values: {bad_f[:5]}")

    seeds = [int(r["seed"]) for r in rows]
    Ms = [int(r["M"]) for r in rows]
    unique_seeds = len(set(seeds)) == len(seeds)
    unique_Ms = len(set(Ms)) == len(Ms)
    in_dev = any(DEV_SEED_LO <= s <= DEV_SEED_HI for s in seeds)

    if mode == "confirm":
        split_ok = unique_seeds and unique_Ms and (not in_dev) and all(CONFIRM_SEED_LO <= s <= CONFIRM_SEED_HI for s in seeds) and len(rows) == 32
        prov_ok = split_ok and (git_clean is True) and bool(bundle_sha)
    else:
        split_ok = unique_seeds and unique_Ms and (not in_dev) and all(SMOKE_SEED_LO <= s <= SMOKE_SEED_HI for s in seeds)
        prov_ok = split_ok and bool(bundle_sha if bundle_sha is not None else True)

    inv1 = unique_Ms and all(bool(r["invariants"]["primality_and_nbit"]) for r in rows)
    inv2 = all(bool(r["invariants"]["exact_factors_and_carries"]) for r in rows)
    inv3 = bool(cpp_parity_ok) if cpp_parity_ok is not None else all(bool(r["invariants"].get("cpp_vs_python_parity", False)) for r in rows)
    inv4 = all(bool(r["invariants"]["continuous_capital_lyapunov"]) for r in rows)
    inv5 = bool(prov_ok)
    invariants = {
        "inv_primality_distinct_and_nbit": inv1,
        "inv_exact_factors_and_carries": inv2,
        "inv_cpp_vs_python_parity": inv3,
        "inv_continuous_capital_lyapunov": inv4,
        "inv_provenance_and_split_seal": inv5,
    }

    arm_10 = [r for r in rows if r["arm"] == "bit_10b"]
    arm_12 = [r for r in rows if r["arm"] == "bit_12b"]
    arm_14 = [r for r in rows if r["arm"] == "bit_14b"]
    arm_16 = [r for r in rows if r["arm"] == "bit_16b"]
    arm_20 = [r for r in rows if r["arm"] == "bit_20b"]
    arm_24 = [r for r in rows if r["arm"] == "bit_24b"]
    arm_10_12 = arm_10 + arm_12
    arm_solv = arm_10 + arm_12 + arm_14 + arm_16
    arm_hard = arm_16 + arm_20 + arm_24

    # --- Gate G1 ---
    fac_10_12_rst = sum(1 for r in arm_10_12 if r["methods"]["living_reset"]["factored"])
    fac_10_12_mem = sum(1 for r in arm_10_12 if r["methods"]["living_mem_dual"]["factored"])
    fac_16_mem = sum(1 for r in arm_16 if r["methods"]["living_mem_dual"]["factored"])

    sr_rst_solv = np.array([r["methods"]["living_reset"]["solve_rate"] for r in arm_solv], dtype=np.float64)
    sr_fre_solv = np.array([r["methods"]["free_carry_abl"]["solve_rate"] for r in arm_solv], dtype=np.float64)
    q_ratios = sr_rst_solv / np.maximum(sr_fre_solv, 1e-6)
    p_g1_q = exact_paired_signflip_pvalue(
        np.log((sr_rst_solv + 1e-4) / (sr_fre_solv + 1e-4)), alternative="greater", seed=25_001
    )
    p_g1_holm = holm_adjust([p_g1_q])[0]

    req_16 = 5 if mode == "confirm" else max(1, len(arm_16))
    g1_checks = {
        "g1_factor_rate_10b_12b": {
            "passed": fac_10_12_rst == len(arm_10_12) and fac_10_12_mem == len(arm_10_12),
            "living_reset": f"{fac_10_12_rst}/{len(arm_10_12)}",
            "living_mem_dual": f"{fac_10_12_mem}/{len(arm_10_12)}",
        },
        "g1_factor_rate_16b": {
            "passed": fac_16_mem >= req_16,
            "value": f"{fac_16_mem}/{len(arm_16)}",
            "threshold": f">= {req_16}/{len(arm_16)}",
        },
        "g1_quantized_beats_free_carry": {
            "passed": bool(float(np.median(q_ratios)) >= 1.25 and (p_g1_holm < 0.01 if mode == "confirm" else True)),
            "med_ratio": float(np.median(q_ratios)),
            "wins": f"{int(np.sum(sr_rst_solv > sr_fre_solv))}/{len(arm_solv)}",
            "p_raw": p_g1_q,
            "p_holm": p_g1_holm,
        },
    }
    g1_pass = all(c["passed"] for c in g1_checks.values())

    # --- Gate G2 ---
    soft_ok = sum(
        1
        for r in rows
        if r["methods"]["living_reset"]["kbit_min_pre"] < 0.05 * KSTAR_5
        and r["methods"]["living_mem_dual"]["kbit_min_pre"] < 0.05 * KSTAR_5
        and abs(r["methods"]["frozen_K"]["kbit_min_pre"] - KSTAR_5) < 1e-9
    )
    sr_frz_s = np.array([r["methods"]["frozen_K"]["solve_rate"] for r in arm_solv], dtype=np.float64)
    sr_rst_s = np.array([r["methods"]["living_reset"]["solve_rate"] for r in arm_solv], dtype=np.float64)
    sr_mem_s = np.array([r["methods"]["living_mem_dual"]["solve_rate"] for r in arm_solv], dtype=np.float64)
    p_g2_raw = [
        exact_paired_signflip_pvalue(
            np.log((sr_rst_s + 1e-4) / (sr_frz_s + 1e-4)), alternative="greater", seed=25_002
        ),
        exact_paired_signflip_pvalue(
            np.log((sr_mem_s + 1e-4) / (sr_frz_s + 1e-4)), alternative="greater", seed=25_003
        ),
    ]
    p_g2_holm = holm_adjust(p_g2_raw)
    ratio_rst_frz = float(np.mean(sr_rst_s) / max(float(np.mean(sr_frz_s)), 1e-9))
    ratio_mem_frz = float(np.mean(sr_mem_s) / max(float(np.mean(sr_frz_s)), 1e-9))

    g2_checks = {
        "g2_autonomous_bit_softening": {
            "passed": soft_ok == len(rows),
            "value": f"{soft_ok}/{len(rows)}",
            "med_kbit_min_pre": float(np.median([r["methods"]["living_reset"]["kbit_min_pre"] for r in rows])),
        },
        "g2_living_reset_beats_frozen": {
            "passed": bool(ratio_rst_frz >= 1.25 and (p_g2_holm[0] < 1e-3 if mode == "confirm" else True)),
            "mean_ratio": ratio_rst_frz,
            "wins": f"{int(np.sum(sr_rst_s > sr_frz_s))}/{len(arm_solv)}",
            "p_raw": p_g2_raw[0],
            "p_holm": p_g2_holm[0],
        },
        "g2_living_mem_dual_beats_frozen": {
            "passed": bool(ratio_mem_frz >= 1.25 and (p_g2_holm[1] < 1e-3 if mode == "confirm" else True)),
            "mean_ratio": ratio_mem_frz,
            "wins": f"{int(np.sum(sr_mem_s > sr_frz_s))}/{len(arm_solv)}",
            "p_raw": p_g2_raw[1],
            "p_holm": p_g2_holm[1],
        },
    }
    g2_pass = all(c["passed"] for c in g2_checks.values())

    # --- Gate G3: Lean Thm 5b Clause Starvation vs R-J23 Reset & Dual-Sign Clause Memory ---
    res_no = np.array([r["methods"]["living_no_reset"]["med_res_l1"] for r in arm_hard], dtype=np.float64)
    res_frz = np.array([r["methods"]["frozen_K"]["med_res_l1"] for r in arm_hard], dtype=np.float64)
    res_rst = np.array([r["methods"]["living_reset"]["med_res_l1"] for r in arm_hard], dtype=np.float64)
    res_mem = np.array([r["methods"]["living_mem_dual"]["med_res_l1"] for r in arm_hard], dtype=np.float64)

    starve_k_ok = sum(1 for r in arm_hard if r["methods"]["living_no_reset"]["kcol_min_pre"] < 0.05 * KSTAR_5)
    reset_k_ok = sum(1 for r in arm_hard if r["methods"]["living_reset"]["kcol_end"] > r["methods"]["living_no_reset"]["kcol_end"])
    dual_k_ok = sum(1 for r in arm_hard if r["methods"]["living_mem_dual"]["kcol_end"] > 1.5 * KSTAR_5)

    p_g3_raw = [
        exact_paired_signflip_pvalue(res_no - res_frz, alternative="greater", seed=25_004),
        exact_paired_signflip_pvalue(res_rst - res_no, alternative="less", seed=25_005),
        exact_paired_signflip_pvalue(res_mem - res_no, alternative="less", seed=25_006),
    ]
    p_g3_holm = holm_adjust(p_g3_raw)

    med_starve_ratio = float(np.median(res_no / np.maximum(res_frz, 1e-6)))
    med_rst_ratio = float(np.median(res_rst / np.maximum(res_no, 1e-6)))
    med_mem_ratio = float(np.median(res_mem / np.maximum(res_no, 1e-6)))

    g3_checks = {
        "g3_unreset_clause_starvation": {
            "passed": bool(starve_k_ok == len(arm_hard) and med_starve_ratio >= 1.60 and (p_g3_holm[0] < 1e-3 if mode == "confirm" else True)),
            "kcol_starved": f"{starve_k_ok}/{len(arm_hard)}",
            "med_res_ratio_vs_frozen": med_starve_ratio,
            "p_raw": p_g3_raw[0],
            "p_holm": p_g3_holm[0],
        },
        "g3_reset_rescues_starvation": {
            "passed": bool(reset_k_ok == len(arm_hard) and med_rst_ratio <= 0.85 and (p_g3_holm[1] < 1e-3 if mode == "confirm" else True)),
            "kcol_lifted": f"{reset_k_ok}/{len(arm_hard)}",
            "med_res_ratio_vs_no_reset": med_rst_ratio,
            "p_raw": p_g3_raw[1],
            "p_holm": p_g3_holm[1],
        },
        "g3_dual_memory_eliminates_starvation": {
            "passed": bool(dual_k_ok == len(arm_hard) and med_mem_ratio <= 0.55 and (p_g3_holm[2] < 1e-3 if mode == "confirm" else True)),
            "kcol_amplified": f"{dual_k_ok}/{len(arm_hard)}",
            "med_res_ratio_vs_no_reset": med_mem_ratio,
            "p_raw": p_g3_raw[2],
            "p_holm": p_g3_holm[2],
        },
    }
    g3_pass = all(c["passed"] for c in g3_checks.values())

    # --- Gate G4: Honest Exponential Spin-Glass Scaling Barrier ---
    arm_order = ("bit_10b", "bit_12b", "bit_14b", "bit_16b", "bit_20b", "bit_24b")
    bits_rungs = []
    sr_rst_rungs = []
    sr_mem_rungs = []
    sr_sa_rungs = []
    for arm in arm_order:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        bits_rungs.append(float(sub[0]["bits"]))
        sr_rst_rungs.append(float(np.mean([r["methods"]["living_reset"]["solve_rate"] for r in sub])))
        sr_mem_rungs.append(float(np.mean([r["methods"]["living_mem_dual"]["solve_rate"] for r in sub])))
        sr_sa_rungs.append(float(np.mean([r["methods"]["discrete_sa"]["solve_rate"] for r in sub])))

    bits_arr = np.array(bits_rungs, dtype=np.float64)
    slope_rst = ols_slope(bits_arr, np.log2(np.array(sr_rst_rungs) + 1e-4))
    slope_mem = ols_slope(bits_arr, np.log2(np.array(sr_mem_rungs) + 1e-4))
    sr_rst_24 = float(np.mean([r["methods"]["living_reset"]["solve_rate"] for r in arm_24]))
    sr_mem_24 = float(np.mean([r["methods"]["living_mem_dual"]["solve_rate"] for r in arm_24]))
    sr_sa_10 = float(np.mean([r["methods"]["discrete_sa"]["solve_rate"] for r in arm_10]))
    sr_sa_16 = float(np.mean([r["methods"]["discrete_sa"]["solve_rate"] for r in arm_16]))
    sr_mem_16 = float(np.mean([r["methods"]["living_mem_dual"]["solve_rate"] for r in arm_16]))
    sr_sa_24 = float(np.mean([r["methods"]["discrete_sa"]["solve_rate"] for r in arm_24]))

    g4_checks = {
        "g4_continuous_exponential_collapse": {
            "passed": bool(slope_rst <= -0.40 and slope_mem <= -0.40 and sr_rst_24 <= 0.01 and sr_mem_24 <= 0.01),
            "slope_log2_living_reset": slope_rst,
            "slope_log2_living_mem_dual": slope_mem,
            "mean_solve_24b_reset": sr_rst_24,
            "mean_solve_24b_mem_dual": sr_mem_24,
        },
        "g4_discrete_sa_overhead_and_collapse": {
            "passed": bool(sr_sa_16 > 10.0 * sr_mem_16 and sr_sa_24 <= 0.05 * sr_sa_10),
            "sa_vs_mem_ratio_16b": float(sr_sa_16 / max(sr_mem_16, 1e-9)),
            "sa_10b": sr_sa_10,
            "sa_16b": sr_sa_16,
            "sa_24b": sr_sa_24,
            "sa_24b_to_10b_ratio": float(sr_sa_24 / max(sr_sa_10, 1e-9)),
        },
    }
    g4_pass = all(c["passed"] for c in g4_checks.values())

    all_checks = {**g1_checks, **g2_checks, **g3_checks, **g4_checks}
    gates = {
        "G1_compact_factoring_and_carry_quantization": {"passed": g1_pass, "checks": g1_checks},
        "G2_living_clr_beats_frozen_solve_rate": {"passed": g2_pass, "checks": g2_checks},
        "G3_clause_starvation_reset_and_dual_memory": {"passed": g3_pass, "checks": g3_checks},
        "G4_honest_exponential_spin_glass_wall": {"passed": g4_pass, "checks": g4_checks},
    }
    n_g = sum(1 for g in gates.values() if g["passed"])
    n_c = sum(1 for c in all_checks.values() if c["passed"])
    n_i = sum(1 for v in invariants.values() if v)
    overall = (n_g == len(gates)) and (n_i == len(invariants))

    per_arm = {}
    for arm in arm_order:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        arm_s = {"n_worlds": len(sub), "bits": sub[0]["bits"], "n": sub[0]["n"], "n_osc": sub[0]["n_osc"], "methods": {}}
        for m in sub[0]["methods"].keys():
            ms = [r["methods"][m] for r in sub]
            arm_s["methods"][m] = {
                "factored_count": sum(1 for x in ms if x["factored"]),
                "mean_solve_rate": float(np.mean([x["solve_rate"] for x in ms])),
                "med_res_l1": float(np.median([x["med_res_l1"] for x in ms])) if "med_res_l1" in ms[0] else None,
                "med_ham": float(np.median([x["med_ham"] for x in ms])),
                "mean_kcol_end": float(np.mean([x["kcol_end"] for x in ms])) if "kcol_end" in ms[0] else None,
            }
        per_arm[arm] = arm_s

    return {
        "overall": "PASS" if overall else "FAIL",
        "mode": mode,
        "worlds": len(rows),
        "gates_passed": n_g,
        "gates_total": len(gates),
        "checks_passed": n_c,
        "checks_total": len(all_checks),
        "invariants_passed": n_i,
        "invariants_total": len(invariants),
        "invariants": invariants,
        "gates": gates,
        "per_arm": per_arm,
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description="Score Experiment R-J25 per_world.jsonl")
    p.add_argument("per_world", type=Path)
    p.add_argument("--mode", choices=("confirm", "smoke"), default="confirm")
    p.add_argument("--summary", type=Path, default=None)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.per_world.read_text(encoding="utf-8").splitlines() if line.strip()]
    git_clean = None
    bundle_sha = None
    cpp_ok = None
    sp = args.summary if args.summary is not None else args.per_world.with_name("summary.json")
    if sp.exists():
        prov = json.loads(sp.read_text(encoding="utf-8")).get("provenance", {})
        git_clean = prov.get("git_clean")
        bundle_sha = prov.get("pre_run_bundle_sha256")
        cpp_ok = prov.get("cpp_vs_python_parity", {}).get("passed")
    summary = score_rows(rows, mode=args.mode, git_clean=git_clean, bundle_sha=bundle_sha, cpp_parity_ok=cpp_ok)
    print(
        f"OVERALL={summary['overall']} | gates={summary['gates_passed']}/{summary['gates_total']} | "
        f"checks={summary['checks_passed']}/{summary['checks_total']} | "
        f"invariants={summary['invariants_passed']}/{summary['invariants_total']} | worlds={summary['worlds']}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
