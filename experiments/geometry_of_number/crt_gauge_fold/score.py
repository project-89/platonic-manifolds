"""Pre-registered evaluator & statistical gate scorer for Experiment R-J26."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from crt_fold_core import KSTAR_5

DEV_SEED_LO, DEV_SEED_HI = 1_326_000, 1_329_999
CONFIRM_SEED_LO, CONFIRM_SEED_HI = 2_600_000, 2_699_999
SMOKE_SEED_LO, SMOKE_SEED_HI = 9_260_000, 9_260_999


def exact_paired_signflip_pvalue(diffs: np.ndarray, *, alternative: str = "greater", seed: int = 26_000_001) -> float:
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
        if alternative == "two-sided":
            return float(int(np.sum(np.abs(means) >= abs(obs) - tol)) / total)
        return float(int(np.sum(means >= obs - tol)) / total)
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    n_perm = 100_000
    chunk = 10_000
    ge = 0
    for _ in range(n_perm // chunk):
        signs = rng.choice([-1.0, 1.0], size=(chunk, n))
        means = (signs @ x) / float(n)
        if alternative == "two-sided":
            ge += int(np.sum(np.abs(means) >= abs(obs) - tol))
        else:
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
) -> dict:
    if not rows:
        raise ValueError("No per-world rows provided.")
    bad_f = _check_finite_recursive(rows, "rows")
    if bad_f:
        raise ValueError(f"Non-finite values: {bad_f[:5]}")

    N = len(rows)
    seeds = [int(r["seed"]) for r in rows]
    Ms = [int(r["M"]) for r in rows]
    unique_seeds = len(set(seeds)) == N
    unique_Ms = len(set(Ms)) == N
    in_dev = any(DEV_SEED_LO <= s <= DEV_SEED_HI for s in seeds)

    if mode == "confirm":
        split_ok = unique_seeds and unique_Ms and (not in_dev) and all(CONFIRM_SEED_LO <= s <= CONFIRM_SEED_HI for s in seeds) and N == 32
        prov_ok = split_ok and (git_clean is True) and bool(bundle_sha)
    else:
        split_ok = unique_seeds and unique_Ms and (not in_dev) and all(SMOKE_SEED_LO <= s <= SMOKE_SEED_HI for s in seeds)
        prov_ok = split_ok and bool(bundle_sha if bundle_sha is not None else True)

    inv1 = unique_Ms and all(bool(r["invariants"]["primality_distinct_and_crt_grid"]) for r in rows)
    inv2 = all(bool(r["invariants"]["exact_factors_and_seam_lock"]) for r in rows)
    inv3 = all(bool(r["invariants"]["exact_coset_orthogonality"]) for r in rows)
    inv4 = all(bool(r["invariants"]["continuous_capital_lyapunov"]) for r in rows)
    inv5 = bool(prov_ok)
    invariants = {
        "inv_primality_distinct_and_crt_grid": inv1,
        "inv_exact_factors_and_seam_lock": inv2,
        "inv_exact_coset_orthogonality": inv3,
        "inv_continuous_capital_lyapunov": inv4,
        "inv_provenance_and_split_seal": inv5,
    }

    # --- Gate G1: Oracle Uncloaked Living CLR vs Frozen-K ---
    au_ora = np.array([r["methods"]["oracle_living_p"]["auroc"] for r in rows], dtype=np.float64)
    au_frz = np.array([r["methods"]["oracle_frozen_p"]["auroc"] for r in rows], dtype=np.float64)
    rat_ora = np.array([r["methods"]["oracle_living_p"]["ratio_intra_inter"] for r in rows], dtype=np.float64)
    kin_ora = np.array([r["methods"]["oracle_living_p"]["k_intra_mean"] for r in rows], dtype=np.float64)
    kout_ora = np.array([r["methods"]["oracle_living_p"]["k_inter_mean"] for r in rows], dtype=np.float64)
    kin_frz = np.array([r["methods"]["oracle_frozen_p"]["k_intra_mean"] for r in rows], dtype=np.float64)
    kout_frz = np.array([r["methods"]["oracle_frozen_p"]["k_inter_mean"] for r in rows], dtype=np.float64)

    p_g1_raw = [
        exact_paired_signflip_pvalue(au_ora - au_frz, alternative="greater", seed=26_001),
        exact_paired_signflip_pvalue((kin_ora - kout_ora) - (kin_frz - kout_frz), alternative="greater", seed=26_002),
    ]
    p_g1_holm = holm_adjust(p_g1_raw)

    sep_ok = int(np.sum((rat_ora >= 10_000.0) & (au_ora >= 0.99)))
    fac_p_ok = sum(1 for r in rows if r["methods"]["oracle_living_p"]["recovered_target_factor"])
    k_band_ok = int(np.sum((kin_ora > 0.90 * KSTAR_5) & (kout_ora < 1e-4 * KSTAR_5)))

    g1_checks = {
        "g1_oracle_living_separation": {
            "passed": bool(sep_ok == N and (p_g1_holm[0] < 1e-4 if mode == "confirm" else True)),
            "worlds_ok": f"{sep_ok}/{N}",
            "min_ratio": float(np.min(rat_ora)),
            "min_auroc": float(np.min(au_ora)),
            "frozen_mean_auroc": float(np.mean(au_frz)),
            "p_raw": p_g1_raw[0],
            "p_holm": p_g1_holm[0],
        },
        "g1_oracle_top_bond_factor_extraction": {
            "passed": bool(fac_p_ok == N and k_band_ok == N and (p_g1_holm[1] < 1e-4 if mode == "confirm" else True)),
            "factor_p_recovered": f"{fac_p_ok}/{N}",
            "k_band_ok": f"{k_band_ok}/{N}",
            "min_k_intra": float(np.min(kin_ora)),
            "max_k_inter": float(np.max(kout_ora)),
            "p_raw": p_g1_raw[1],
            "p_holm": p_g1_holm[1],
        },
    }
    g1_pass = all(c["passed"] for c in g1_checks.values())

    # --- Gate G2: Non-Stationary Factor Switch (p -> q) & R-J23 Reset ---
    kin_no = np.array([r["methods"]["switch_no_reset_q"]["k_intra_mean"] for r in rows], dtype=np.float64)
    kin_rst = np.array([r["methods"]["switch_reset_q"]["k_intra_mean"] for r in rows], dtype=np.float64)
    rat_no = np.array([r["methods"]["switch_no_reset_q"]["ratio_intra_inter"] for r in rows], dtype=np.float64)
    rat_rst = np.array([r["methods"]["switch_reset_q"]["ratio_intra_inter"] for r in rows], dtype=np.float64)
    nau_no = np.array([r["methods"]["switch_no_reset_q"]["noisy_auroc"] for r in rows], dtype=np.float64)
    nau_rst = np.array([r["methods"]["switch_reset_q"]["noisy_auroc"] for r in rows], dtype=np.float64)

    p_g2_raw = [
        exact_paired_signflip_pvalue(nau_rst - nau_no, alternative="greater", seed=26_003),
        exact_paired_signflip_pvalue(kin_rst - kin_no, alternative="greater", seed=26_004),
        exact_paired_signflip_pvalue(np.log10(np.maximum(rat_rst, 1e-12) / np.maximum(rat_no, 1e-12)), alternative="greater", seed=26_005),
    ]
    p_g2_holm = holm_adjust(p_g2_raw)

    trap_ok = int(np.sum(kin_no < 1e-3 * KSTAR_5))
    resurrect_ok = int(np.sum((kin_rst > 0.70 * KSTAR_5) & (rat_rst >= 10_000.0)))
    noisy_rst_ok = int(np.sum(nau_rst >= 0.99))
    both_fac_ok = sum(
        1 for r in rows
        if r["methods"]["oracle_living_p"]["recovered_target_factor"]
        and r["methods"]["switch_reset_q"]["recovered_target_factor"]
        and r["methods"]["switch_reset_q"]["noisy_recovered_target_factor"]
    )

    g2_checks = {
        "g2_unreset_dead_bond_trap": {
            "passed": bool(trap_ok == N and float(np.median(nau_no)) <= 0.60 and (p_g2_holm[0] < 1e-4 if mode == "confirm" else True)),
            "dead_trapped": f"{trap_ok}/{N}",
            "max_k_intra_no_reset": float(np.max(kin_no)),
            "med_noisy_auroc_no_reset": float(np.median(nau_no)),
            "p_raw": p_g2_raw[0],
            "p_holm": p_g2_holm[0],
        },
        "g2_reset_resurrects_q_factor": {
            "passed": bool(resurrect_ok == N and (p_g2_holm[1] < 1e-4 if mode == "confirm" else True)),
            "resurrected": f"{resurrect_ok}/{N}",
            "min_k_intra_reset": float(np.min(kin_rst)),
            "min_ratio_reset": float(np.min(rat_rst)),
            "p_raw": p_g2_raw[1],
            "p_holm": p_g2_holm[1],
        },
        "g2_reset_noisy_recovery_and_both_factors": {
            "passed": bool(noisy_rst_ok == N and both_fac_ok == N and (p_g2_holm[2] < 1e-4 if mode == "confirm" else True)),
            "noisy_auroc_ge_99": f"{noisy_rst_ok}/{N}",
            "both_factors_recovered": f"{both_fac_ok}/{N}",
            "min_noisy_auroc_reset": float(np.min(nau_rst)),
            "med_ratio_gain_over_no_reset": float(np.median(rat_rst / np.maximum(rat_no, 1e-12))),
            "p_raw": p_g2_raw[2],
            "p_holm": p_g2_holm[2],
        },
    }
    g2_pass = all(c["passed"] for c in g2_checks.values())

    # --- Gate G3: Exact Archimedean Blind Multi-Harmonic Screening Wall ---
    orth_ok = sum(
        1 for r in rows
        if r["coset_orthogonality"]["oracle_abs_err"] <= 1e-12
        and r["coset_orthogonality"]["max_blind_abs_err"] <= 1e-11
    )
    au_b8 = np.array([r["methods"]["blind_B8"]["auroc"] for r in rows], dtype=np.float64)
    au_b32 = np.array([r["methods"]["blind_B32"]["auroc"] for r in rows], dtype=np.float64)
    au_qnl = np.array([r["methods"]["blind_quad_nl"]["auroc"] for r in rows], dtype=np.float64)
    rat_b8 = np.array([r["methods"]["blind_B8"]["ratio_intra_inter"] for r in rows], dtype=np.float64)
    rat_b32 = np.array([r["methods"]["blind_B32"]["ratio_intra_inter"] for r in rows], dtype=np.float64)
    rat_qnl = np.array([r["methods"]["blind_quad_nl"]["ratio_intra_inter"] for r in rows], dtype=np.float64)

    kin_b8 = np.array([r["methods"]["blind_B8"]["k_intra_mean"] for r in rows], dtype=np.float64)
    kin_b32 = np.array([r["methods"]["blind_B32"]["k_intra_mean"] for r in rows], dtype=np.float64)
    kin_qnl = np.array([r["methods"]["blind_quad_nl"]["k_intra_mean"] for r in rows], dtype=np.float64)

    p_g3_raw = [
        exact_paired_signflip_pvalue(au_ora - au_b8, alternative="greater", seed=26_006),
        exact_paired_signflip_pvalue(au_ora - au_b32, alternative="greater", seed=26_007),
        exact_paired_signflip_pvalue(au_ora - au_qnl, alternative="greater", seed=26_008),
    ]
    p_g3_holm = holm_adjust(p_g3_raw)

    blind_au_band = all(0.45 <= float(np.mean(a)) <= 0.55 for a in (au_b8, au_b32, au_qnl))
    blind_rat_ok = all(float(np.median(rt)) <= 2.0 for rt in (rat_b8, rat_b32, rat_qnl))
    blind_kin_collapsed = all(float(np.mean(ki)) < 0.10 * KSTAR_5 for ki in (kin_b8, kin_b32, kin_qnl))
    blind_p_ok = all(p < 1e-4 for p in p_g3_holm) if mode == "confirm" else True

    bs_rows = [r for r in rows if r["blind_search"] is not None]
    tot_blind_hits = sum(int(r["blind_search"]["blind_hits"]) for r in bs_rows)
    tot_rand_hits = sum(int(r["blind_search"]["rand_hits"]) for r in bs_rows)
    bs_ratio = float(tot_blind_hits / max(tot_rand_hits, 1))
    bs_p_two = exact_paired_signflip_pvalue(
        np.array([r["blind_search"]["blind_rate"] - r["blind_search"]["rand_rate"] for r in bs_rows], dtype=np.float64),
        alternative="two-sided",
        seed=26_009,
    )

    g3_checks = {
        "g3_exact_coset_orthogonality_gap": {
            "passed": orth_ok == N,
            "worlds_ok": f"{orth_ok}/{N}",
            "max_oracle_err": float(max(r["coset_orthogonality"]["oracle_abs_err"] for r in rows)),
            "max_blind_err": float(max(r["coset_orthogonality"]["max_blind_abs_err"] for r in rows)),
        },
        "g3_blind_living_folds_screened": {
            "passed": bool(blind_au_band and blind_rat_ok and blind_kin_collapsed and blind_p_ok),
            "mean_auroc_B8": float(np.mean(au_b8)),
            "mean_auroc_B32": float(np.mean(au_b32)),
            "mean_auroc_quad_nl": float(np.mean(au_qnl)),
            "med_ratio_B8": float(np.median(rat_b8)),
            "med_ratio_B32": float(np.median(rat_b32)),
            "med_ratio_quad_nl": float(np.median(rat_qnl)),
            "mean_k_intra_B8": float(np.mean(kin_b8)),
            "mean_k_intra_B32": float(np.mean(kin_b32)),
            "mean_k_intra_quad_nl": float(np.mean(kin_qnl)),
            "p_raw": p_g3_raw,
            "p_holm": p_g3_holm,
        },
        "g3_blind_gauge_search_zero_enrichment": {
            "passed": bool(0.85 <= bs_ratio <= 1.15),
            "n_worlds": len(bs_rows),
            "tot_blind_hits": int(tot_blind_hits),
            "tot_rand_hits": int(tot_rand_hits),
            "hit_ratio_blind_to_rand": bs_ratio,
            "p_two_sided_diagnostic": bs_p_two,
        },
    }
    g3_pass = all(c["passed"] for c in g3_checks.values())

    # --- Gate G4: Non-Archimedean gcd & Exact Theta(M^{1/4}) = Theta(2^{b/4}) Birthday Wall ---
    floyd_fac_ok = sum(1 for r in rows if r["floyd_iterquad"]["factored_all_starts"])
    floyd_lock_ok = sum(1 for r in rows if r["floyd_iterquad"]["seam_lock_20step_ok"])

    arm_order = ("crt_16b", "crt_20b", "crt_24b", "crt_28b", "crt_32b", "crt_36b")
    bits_rungs = []
    med_steps_rungs = []
    for arm in arm_order:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        bits_rungs.append(float(sub[0]["bits"]))
        med_steps_rungs.append(float(np.median([r["floyd_iterquad"]["median_steps"] for r in sub])))

    slope_birthday = ols_slope(np.array(bits_rungs, dtype=np.float64), np.log2(np.array(med_steps_rungs, dtype=np.float64)))
    ratio_36_16 = float(med_steps_rungs[-1] / max(med_steps_rungs[0], 1e-9))

    g4_checks = {
        "g4_iterquad_full_factoring_and_seam_lock": {
            "passed": bool(floyd_fac_ok == N and floyd_lock_ok == N),
            "factored_all_starts": f"{floyd_fac_ok}/{N}",
            "seam_lock_20step": f"{floyd_lock_ok}/{N}",
        },
        "g4_exact_birthday_quarter_bit_slope": {
            "passed": bool(0.18 <= slope_birthday <= 0.32 and ratio_36_16 >= 10.0),
            "ols_log2_steps_per_bit": slope_birthday,
            "theory_slope": 0.25,
            "med_steps_16b": med_steps_rungs[0],
            "med_steps_36b": med_steps_rungs[-1],
            "ratio_36b_to_16b": ratio_36_16,
        },
    }
    g4_pass = all(c["passed"] for c in g4_checks.values())

    all_checks = {**g1_checks, **g2_checks, **g3_checks, **g4_checks}
    gates = {
        "G1_oracle_living_clr_seam_tearing": {"passed": g1_pass, "checks": g1_checks},
        "G2_nonstationary_switch_and_rj23_reset": {"passed": g2_pass, "checks": g2_checks},
        "G3_blind_multiharmonic_coset_screening_wall": {"passed": g3_pass, "checks": g3_checks},
        "G4_nonarchimedean_gcd_and_birthday_wall": {"passed": g4_pass, "checks": g4_checks},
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
        per_arm[arm] = {
            "n_worlds": len(sub),
            "bits": sub[0]["bits"],
            "n": sub[0]["n"],
            "L": sub[0]["L"],
            "oracle_living_med_ratio": float(np.median([r["methods"]["oracle_living_p"]["ratio_intra_inter"] for r in sub])),
            "oracle_living_mean_auroc": float(np.mean([r["methods"]["oracle_living_p"]["auroc"] for r in sub])),
            "switch_no_reset_mean_k_in": float(np.mean([r["methods"]["switch_no_reset_q"]["k_intra_mean"] for r in sub])),
            "switch_no_reset_med_noisy_auroc": float(np.median([r["methods"]["switch_no_reset_q"]["noisy_auroc"] for r in sub])),
            "switch_reset_mean_k_in": float(np.mean([r["methods"]["switch_reset_q"]["k_intra_mean"] for r in sub])),
            "switch_reset_mean_noisy_auroc": float(np.mean([r["methods"]["switch_reset_q"]["noisy_auroc"] for r in sub])),
            "blind_B8_mean_auroc": float(np.mean([r["methods"]["blind_B8"]["auroc"] for r in sub])),
            "blind_B32_mean_auroc": float(np.mean([r["methods"]["blind_B32"]["auroc"] for r in sub])),
            "blind_quad_nl_mean_auroc": float(np.mean([r["methods"]["blind_quad_nl"]["auroc"] for r in sub])),
            "floyd_med_steps": float(np.median([r["floyd_iterquad"]["median_steps"] for r in sub])),
            "floyd_med_m_quarter": float(np.median([r["floyd_iterquad"]["m_quarter"] for r in sub])),
        }

    return {
        "overall": "PASS" if overall else "FAIL",
        "mode": mode,
        "worlds": N,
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

    p = argparse.ArgumentParser(description="Score Experiment R-J26 per_world.jsonl")
    p.add_argument("per_world", type=Path)
    p.add_argument("--mode", choices=("confirm", "smoke"), default="confirm")
    p.add_argument("--summary", type=Path, default=None)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.per_world.read_text(encoding="utf-8").splitlines() if line.strip()]
    git_clean = None
    bundle_sha = None
    sp = args.summary if args.summary is not None else args.per_world.with_name("summary.json")
    if sp.exists():
        prov = json.loads(sp.read_text(encoding="utf-8")).get("provenance", {})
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
