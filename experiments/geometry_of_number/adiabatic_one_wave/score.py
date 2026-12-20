"""Pre-registered statistical evaluator for Experiment R-X17 (The Adiabatic One-Wave Bridge).

4 Focused, Properly Powered Primary Confirmatory Gates (52 literal checks total: 22/10/10/10;
12 primary Holm-4 paired sign tests across Gates 2-4 with n = 24 worlds per empirical gate),
paired with a clearly separated Diagnostic Tier reported honestly alongside the primary verdict.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import wilcoxon

N_BOOT = 10000
TIE_TOL = 1e-14


def _exact_sign_p(wins: int, n_eff: int) -> float:
    """Exact one-sided binomial sign-test p-value P(Bin(n_eff, 0.5) >= wins)."""
    if n_eff <= 0:
        return 1.0
    tail = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1))
    return float(tail / (2 ** n_eff))


def paired_test(
    a: np.ndarray,
    b: np.ndarray,
    tag: str,
    higher_better: bool = True,
    ci_stat: str = "mean",
) -> Dict[str, Any]:
    """Paired exact one-sided sign test + companion Wilcoxon + deterministic bootstrap 95% CI.

    ci_stat:
      - 'mean'   : bootstrap 95% CI on mean(diff) (for bounded [0, 1] / spring metrics)
      - 'median' : bootstrap 95% CI on median(diff) (robust against single-world outliers on unbounded error metrics)
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"Invalid paired arrays for {tag}: {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError(f"Non-finite values in paired test {tag}")
    if ci_stat not in ("mean", "median"):
        raise ValueError(f"Unsupported ci_stat: {ci_stat}")

    diff = (a - b) if higher_better else (b - a)
    n = int(len(diff))
    wins = int(np.sum(diff > TIE_TOL))
    losses = int(np.sum(diff < -TIE_TOL))
    ties = n - wins - losses
    n_eff = wins + losses

    p_sign = _exact_sign_p(wins, n_eff)
    nz = diff[np.abs(diff) > TIE_TOL]
    if len(nz) == 0:
        p_wilc = 1.0
    else:
        p_wilc = float(wilcoxon(nz, alternative="greater", zero_method="wilcox", method="exact").pvalue)

    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little") % (2 ** 32)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    samples = diff[idx]
    boot_vals = np.mean(samples, axis=1) if ci_stat == "mean" else np.median(samples, axis=1)
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])

    return {
        "tag": tag,
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "ci_stat": ci_stat,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_sign": p_sign,
        "p_wilcoxon": p_wilc,
        "p_raw": p_sign,
        "p_holm": p_sign,
    }


def apply_holm(tests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Monotone step-down Holm-Bonferroni adjustment across a primary test family."""
    m = len(tests)
    if m == 0:
        return tests
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, tests[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        tests[idx]["p_holm"] = float(running_max)
    return tests


def _col(rows: List[Dict[str, Any]], key: str) -> np.ndarray:
    arr = np.array([float(r[key]) for r in rows], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite value in column {key}")
    return arr


def _arm_summary(rows: List[Dict[str, Any]], prefixes: Tuple[str, ...]) -> Dict[str, float]:
    metrics = (
        "arch_held", "fin_held", "fin_cos", "fin_max_cos", "ord",
        "lam_err", "med_ae", "mae", "wr_ar", "wr_fi",
        "c_wave", "K_wave", "x2q_held", "q2x_held", "held_trans",
        "x2q_held_cos", "x2q_loo", "q2x_loo", "x2q_loo_cos",
        "omega_max_angle_deg", "omega_n_active_planes",
    )
    out: Dict[str, float] = {}
    for pfx in prefixes:
        for k in metrics:
            col = f"{pfx}_{k}"
            if col in rows[0]:
                vals = [float(r[col]) for r in rows]
                out[col] = float(np.mean(vals))
    return out


def evaluate_gate1(g1: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 1: First Laws, Exact Frechet, 4-Symmetry Invariance & Full-Window Autonomous Lyapunov (22 checks)."""
    fr = g1["frechet"]
    gi = g1["gauge"]
    z30 = g1["z30"]
    z42 = g1["z42"]

    max_fr = max(
        fr["D8"]["err_x"], fr["D8"]["err_Q"], fr["D8"]["err_Om"],
        fr["D12"]["err_x"], fr["D12"]["err_Q"], fr["D12"]["err_Om"],
        fr["zero_Om"]["err_x"], fr["zero_Om"]["err_Q"], fr["zero_Om"]["err_Om"],
    )
    max_gi = max(gi["translation_err"], gi["dilation_err"], gi["rotation_err"], gi["permutation_err"])

    checks: Dict[str, bool] = {
        "frechet_exact": bool(max_fr <= 1e-8),
        "gauge_invariance_exact": bool(max_gi <= 1e-12),
    }
    summ: Dict[str, Any] = {
        "frechet_max_err": float(max_fr),
        "gauge_max_err": float(max_gi),
    }

    for tag, rows in (("z30", z30), ("z42", z42)):
        ortho = max(float(r["ortho_err"]) for r in rows)
        det = max(float(r["det_err"]) for r in rows)
        nrm = max(float(r["norm_err"]) for r in rows)
        skw = max(float(r["skew_err"]) for r in rows)
        kmin = min(float(r["K_min"]) for r in rows)
        w_auto = max(float(r["work_auto"]) for r in rows)
        bal = max(float(r["balance_err"]) for r in rows)
        min_dF = min(float(r["min_dF_post"]) for r in rows)
        r_st = max(float(r["restore_state_diff"]) for r in rows)
        r_F = max(float(r["restore_F_diff"]) for r in rows)
        ref_rat = max(float(r["refine_ratio"]) for r in rows)
        ref_agr = min(float(r["refine_pred_agree"]) for r in rows)

        checks[f"{tag}_ortho"] = bool(ortho <= 1e-11)
        checks[f"{tag}_det"] = bool(det <= 1e-11)
        checks[f"{tag}_norm"] = bool(nrm <= 1e-12)
        checks[f"{tag}_skew"] = bool(skw <= 1e-14)
        checks[f"{tag}_K_pos"] = bool(kmin > 0.0 and math.isfinite(kmin))
        checks[f"{tag}_zero_work_auto"] = bool(w_auto == 0.0)
        checks[f"{tag}_work_balance"] = bool(bal <= 1e-4)
        checks[f"{tag}_monotone_auto"] = bool(min_dF >= -1e-6)
        checks[f"{tag}_restore_exact"] = bool(r_st == 0.0 and r_F == 0.0)
        checks[f"{tag}_rk2_full_auto_refine"] = bool(ref_rat <= 0.30 and ref_agr >= 0.95)

        summ[f"{tag}_max_work_auto"] = w_auto
        summ[f"{tag}_max_balance_err"] = bal
        summ[f"{tag}_min_dF_post"] = min_dF
        summ[f"{tag}_min_K"] = kmin
        summ[f"{tag}_max_refine_ratio"] = ref_rat
        summ[f"{tag}_min_pred_agree"] = ref_agr

    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def _evaluate_bridge_gate(
    rows: List[Dict[str, Any]],
    g: str,
    prefixes: Tuple[str, ...],
    c_wave_diff_bar: float,
    k_wave_diff_bar: float,
    held_diff_bar: float,
    lam_med_bar: float,
    lam_alpha: float,
    c_wave_floor: float,
    k_wave_floor: float,
    held_trans_floor: float,
    arch_floor: float,
    fin_floor: float,
    has_frozen_sham: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Shared properly powered evaluator for Gates 2, 3, and 4 (10 primary checks each + full diagnostics)."""
    t_cw = paired_test(_col(rows, "one_wave_c_wave"), _col(rows, "shuffled_c_wave"), f"{g}_c_wave_vs_shuffled", True, "mean")
    t_kw = paired_test(_col(rows, "one_wave_K_wave"), _col(rows, "shuffled_K_wave"), f"{g}_K_wave_vs_shuffled", True, "mean")
    t_ht = paired_test(_col(rows, "one_wave_held_trans"), _col(rows, "shuffled_held_trans"), f"{g}_held_trans_vs_shuffled", True, "mean")
    t_lm = paired_test(_col(rows, "one_wave_lam_err"), _col(rows, "decoupled_lam_err"), f"{g}_lam_err_vs_decoupled", False, "median")
    tests = apply_holm([t_cw, t_kw, t_ht, t_lm])

    diagnostics = [
        paired_test(_col(rows, "one_wave_x2q_held"), _col(rows, "shuffled_x2q_held"), f"{g}_diag_x2q_held_vs_shuffled", True, "mean"),
        paired_test(_col(rows, "one_wave_q2x_held"), _col(rows, "shuffled_q2x_held"), f"{g}_diag_q2x_held_vs_shuffled", True, "mean"),
        paired_test(_col(rows, "one_wave_x2q_loo"), _col(rows, "shuffled_x2q_loo"), f"{g}_diag_x2q_loo_vs_shuffled", True, "mean"),
        paired_test(_col(rows, "one_wave_q2x_loo"), _col(rows, "shuffled_q2x_loo"), f"{g}_diag_q2x_loo_vs_shuffled", True, "mean"),
        paired_test(_col(rows, "one_wave_med_ae"), _col(rows, "decoupled_med_ae"), f"{g}_diag_med_ae_vs_decoupled", False, "median"),
        paired_test(_col(rows, "one_wave_mae"), _col(rows, "decoupled_mae"), f"{g}_diag_mae_vs_decoupled", False, "median"),
        paired_test(_col(rows, "one_wave_lam_err"), _col(rows, "shuffled_lam_err"), f"{g}_diag_lam_err_vs_shuffled", False, "median"),
        paired_test(_col(rows, "one_wave_arch_held"), _col(rows, "decoupled_arch_held"), f"{g}_diag_arch_vs_decoupled", True, "mean"),
        paired_test(_col(rows, "one_wave_fin_held"), _col(rows, "decoupled_fin_held"), f"{g}_diag_fin_vs_decoupled", True, "mean"),
        paired_test(_col(rows, "one_wave_ord"), _col(rows, "decoupled_ord"), f"{g}_diag_ord_vs_decoupled", True, "mean"),
    ]
    if has_frozen_sham:
        diagnostics.append(
            paired_test(_col(rows, "shuffled_K_wave"), _col(rows, "frozen_sham_K_wave"), f"{g}_diag_shuffled_K_wave_lt_frozen_sham", False, "mean")
        )
        diagnostics.append(
            paired_test(_col(rows, "shuffled_lam_err"), _col(rows, "frozen_sham_lam_err"), f"{g}_diag_shuffled_lam_err_vs_frozen_sham", False, "median")
        )

    s = _arm_summary(rows, prefixes)
    checks: Dict[str, bool] = {
        f"{g}_c_wave_vs_shuffled": bool(t_cw["p_holm"] < 0.001 and t_cw["mean_diff"] >= c_wave_diff_bar and t_cw["ci95_lo"] > 0.0),
        f"{g}_K_wave_vs_shuffled": bool(t_kw["p_holm"] < 0.001 and t_kw["mean_diff"] >= k_wave_diff_bar and t_kw["ci95_lo"] > 0.0),
        f"{g}_held_trans_vs_shuffled": bool(t_ht["p_holm"] < 0.001 and t_ht["mean_diff"] >= held_diff_bar and t_ht["ci95_lo"] > 0.0),
        f"{g}_lam_err_vs_decoupled": bool(t_lm["p_holm"] < lam_alpha and t_lm["median_diff"] >= lam_med_bar and t_lm["ci95_lo"] > 0.0),
        f"{g}_one_wave_c_wave_floor": bool(s["one_wave_c_wave"] >= c_wave_floor),
        f"{g}_one_wave_K_wave_floor": bool(s["one_wave_K_wave"] >= k_wave_floor),
        f"{g}_shuffled_K_wave_starved": bool(s["shuffled_K_wave"] <= 0.10),
        f"{g}_one_wave_held_trans_floor": bool(s["one_wave_held_trans"] >= held_trans_floor),
        f"{g}_arch_noninferior_decoupled": bool(
            s["one_wave_arch_held"] >= s["decoupled_arch_held"] - 0.05 and s["one_wave_arch_held"] >= arch_floor
        ),
        f"{g}_fin_noninferior_decoupled": bool(
            s["one_wave_fin_held"] >= s["decoupled_fin_held"] - 0.05 and s["one_wave_fin_held"] >= fin_floor
        ),
    }
    return {"checks": checks, "tests": tests, "diagnostics": diagnostics, "pass": bool(all(checks.values()))}, s


def evaluate_gate2(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 2: Z_30 Zero-Shared-Clues Intrinsic Bridge (25% lies, n = 24, 6 held sites, 10 primary checks)."""
    return _evaluate_bridge_gate(
        rows=rows, g="g2",
        prefixes=("decoupled", "one_wave", "shuffled", "frozen_sham"),
        c_wave_diff_bar=0.60, k_wave_diff_bar=0.75, held_diff_bar=0.70,
        lam_med_bar=0.005, lam_alpha=0.05,
        c_wave_floor=0.75, k_wave_floor=0.80,
        held_trans_floor=0.75,
        arch_floor=0.75, fin_floor=0.80,
        has_frozen_sham=True,
    )


def evaluate_gate3(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 3: Z_30 Heavy-Corruption Stress (35% open / 25% clock lies, n = 24, 6 held sites, 10 primary checks)."""
    return _evaluate_bridge_gate(
        rows=rows, g="g3",
        prefixes=("decoupled", "one_wave", "shuffled"),
        c_wave_diff_bar=0.55, k_wave_diff_bar=0.70, held_diff_bar=0.65,
        lam_med_bar=0.005, lam_alpha=0.05,
        c_wave_floor=0.72, k_wave_floor=0.75,
        held_trans_floor=0.72,
        arch_floor=0.75, fin_floor=0.80,
        has_frozen_sham=False,
    )


def evaluate_gate4(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 4: Z_42 Higher-Modulus SO(12) Bridge (25% lies, n = 24, 8 held sites, 10 primary checks)."""
    return _evaluate_bridge_gate(
        rows=rows, g="g4",
        prefixes=("decoupled", "one_wave", "shuffled"),
        c_wave_diff_bar=0.55, k_wave_diff_bar=0.60, held_diff_bar=0.65,
        lam_med_bar=0.010, lam_alpha=0.05,
        c_wave_floor=0.70, k_wave_floor=0.60,
        held_trans_floor=0.70,
        arch_floor=0.75, fin_floor=0.80,
        has_frozen_sham=False,
    )


def evaluate_all_gates(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate all 4 focused primary gates deterministically from raw_results.json."""
    g1_v, g1_s = evaluate_gate1(raw["gate1"])
    g2_v, g2_s = evaluate_gate2(raw["gate2"])
    g3_v, g3_s = evaluate_gate3(raw["gate3"])
    g4_v, g4_s = evaluate_gate4(raw["gate4"])

    gates = {"gate1": g1_v, "gate2": g2_v, "gate3": g3_v, "gate4": g4_v}
    n_checks_total = sum(len(g["checks"]) for g in gates.values())
    n_checks_passed = sum(sum(1 for v in g["checks"].values() if v) for g in gates.values())
    n_gates_passed = sum(1 for g in gates.values() if g["pass"])
    overall_pass = bool(all(g["pass"] for g in gates.values()))

    verdict = {
        "experiment": "R-X17",
        "overall_pass": overall_pass,
        "n_gates_passed": n_gates_passed,
        "n_gates_total": 4,
        "n_checks_passed": n_checks_passed,
        "n_checks_total": n_checks_total,
        "gates": gates,
    }
    summary = {
        "experiment": "R-X17",
        "overall_pass": overall_pass,
        "n_gates_passed": n_gates_passed,
        "n_gates_total": 4,
        "n_checks_passed": n_checks_passed,
        "n_checks_total": n_checks_total,
        "gate_pass_map": {k: bool(v["pass"]) for k, v in gates.items()},
        "gates": {"gate1": g1_s, "gate2": g2_s, "gate3": g3_s, "gate4": g4_s},
    }
    return verdict, summary
