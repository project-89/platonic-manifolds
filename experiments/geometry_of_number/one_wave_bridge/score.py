"""Pre-registered statistical evaluation and 5-gate verdict engine for Experiment R-X16."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.stats import binomtest, wilcoxon

ZERO_TOL = 1e-14


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(f"rx16:boot:{tag}".encode("utf-8")).digest()[:8], "little") % (2 ** 31 - 1)


def _bootstrap_ci_mean(diffs: np.ndarray, tag: str, n_boot: int = 10000) -> Tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    if float(np.max(diffs) - np.min(diffs)) <= ZERO_TOL:
        m = float(np.mean(diffs))
        return m, m
    rng = np.random.default_rng(_det_seed(tag))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diffs[idx], axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired_test(
    a: Sequence[float],
    b: Sequence[float],
    tag: str,
    lower_is_better: bool = False,
) -> Dict[str, Any]:
    """Degenerate-safe paired test: primary exact one-sided binomial sign test + deterministic 95% bootstrap CI."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if len(xa) != len(xb) or len(xa) == 0:
        raise ValueError(f"Invalid paired arrays for {tag}: len={len(xa)}, {len(xb)}")
    diffs = (xb - xa) if lower_is_better else (xa - xb)
    if not np.all(np.isfinite(diffs)):
        raise ValueError(f"Non-finite differences in {tag}")

    n = int(len(diffs))
    wins = int(np.sum(diffs > ZERO_TOL))
    losses = int(np.sum(diffs < -ZERO_TOL))
    ties = int(n - wins - losses)
    n_nz = wins + losses
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    ci_lo, ci_hi = _bootstrap_ci_mean(diffs, tag=tag)

    if n_nz == 0:
        p_sign = 1.0
        p_wilcoxon = 1.0
    else:
        p_sign = float(binomtest(wins, n_nz, p=0.5, alternative="greater").pvalue)
        nz = diffs[np.abs(diffs) > ZERO_TOL]
        try:
            p_wilcoxon = float(wilcoxon(nz, alternative="greater", method="exact").pvalue)
        except Exception:
            p_wilcoxon = float(wilcoxon(nz, alternative="greater").pvalue)

    return {
        "tag": tag,
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_sign": p_sign,
        "p_wilcoxon": p_wilcoxon,
        "p_raw": p_sign,
        "p_holm": p_sign,
    }


def holm_adjust(tests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    m = len(tests)
    if m == 0:
        return tests
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * tests[idx]["p_raw"])
        running_max = max(running_max, adj)
        tests[idx]["p_holm"] = float(running_max)
    return tests


def _check_all_finite(obj: Any, path: str = "root") -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {path}: {obj}")


def evaluate_all_gates(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute exact pre-registered 5-gate verdicts (96 literal checks) and compact summary."""
    _check_all_finite(raw)
    gates_out: Dict[str, Any] = {}
    summary_gates: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # GATE 1 — Continuous-Time One-Wave First Laws, Frechet & Gauge Audit (24 checks)
    # ------------------------------------------------------------------
    g1 = raw["gate1"]
    g1_checks: Dict[str, bool] = {}
    g1_sum: Dict[str, Any] = {}
    for key in ("z30", "z42"):
        rows = g1[key]
        g1_checks[f"{key}_zero_work_auto"] = all(r["work_auto"] == 0.0 for r in rows)
        g1_checks[f"{key}_monotone_auto"] = all(r["min_dF_post"] >= -1e-6 for r in rows)
        g1_checks[f"{key}_K_pos"] = all(r["K_min"] > 0.0 for r in rows)
        g1_checks[f"{key}_ortho"] = all(r["ortho_err"] <= 1e-11 for r in rows)
        g1_checks[f"{key}_det"] = all(r["det_err"] <= 1e-11 for r in rows)
        g1_checks[f"{key}_norm"] = all(r["norm_err"] <= 1e-12 for r in rows)
        g1_checks[f"{key}_skew"] = all(r["skew_err"] <= 1e-13 for r in rows)
        g1_checks[f"{key}_sl2_det"] = all(r["sl2_det_err"] <= 1e-13 for r in rows)
        g1_checks[f"{key}_work_balance"] = all(r["balance_err"] <= 1e-2 for r in rows)
        g1_checks[f"{key}_restore_exact"] = all(
            r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in rows
        )
        g1_checks[f"{key}_rk2_refine"] = all(
            r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in rows
        )
        g1_sum[f"{key}_max_work_auto"] = float(max(r["work_auto"] for r in rows))
        g1_sum[f"{key}_min_dF_post"] = float(min(r["min_dF_post"] for r in rows))
        g1_sum[f"{key}_min_K"] = float(min(r["K_min"] for r in rows))
        g1_sum[f"{key}_max_balance_err"] = float(max(r["balance_err"] for r in rows))
        g1_sum[f"{key}_max_refine_ratio"] = float(max(r["refine_ratio"] for r in rows))
        g1_sum[f"{key}_min_pred_agree"] = float(min(r["refine_pred_agree"] for r in rows))

    fr = g1["frechet"]
    gg = g1["gauge"]
    g1_checks["frechet_exact"] = (
        fr["d8"]["err_x"] <= 1e-8 and fr["d8"]["err_Q"] <= 1e-8 and fr["d8"]["err_Om"] <= 1e-8
        and fr["d12"]["err_x"] <= 1e-8 and fr["d12"]["err_Q"] <= 1e-8 and fr["d12"]["err_Om"] <= 1e-8
    )
    g1_checks["gauge_invariance_exact"] = (
        gg["translation_err"] <= 1e-12
        and gg["dilation_err"] <= 1e-12
        and gg["rotation_err"] <= 1e-12
        and gg["permutation_err"] <= 1e-12
    )
    g1_sum["frechet_max_err"] = float(max(
        fr["d8"]["err_x"], fr["d8"]["err_Q"], fr["d8"]["err_Om"],
        fr["d12"]["err_x"], fr["d12"]["err_Q"], fr["d12"]["err_Om"],
    ))
    g1_sum["gauge_max_err"] = float(max(
        gg["translation_err"], gg["dilation_err"], gg["rotation_err"], gg["permutation_err"],
    ))
    gates_out["gate1"] = {"pass": all(g1_checks.values()), "checks": g1_checks}
    summary_gates["gate1"] = g1_sum

    # ------------------------------------------------------------------
    # GATE 2 — Strictly Disjoint Z_30 One-Wave Bridge, Zero-Shot Held-Pair Translation & Living-CLR Shield (21 checks)
    # ------------------------------------------------------------------
    g2 = raw["gate2"]
    g2_ow_arch = float(np.mean([r["one_wave_arch_held"] for r in g2]))
    g2_ow_ord = float(np.mean([r["one_wave_ord"] for r in g2]))
    g2_ow_fin = float(np.mean([r["one_wave_fin_held"] for r in g2]))
    g2_ow_cw = float(np.mean([r["one_wave_c_wave"] for r in g2]))
    g2_ow_kw = float(np.mean([r["one_wave_K_wave"] for r in g2]))
    g2_ow_x2q_h = float(np.mean([r["one_wave_x2q_held"] for r in g2]))
    g2_ow_q2x_h = float(np.mean([r["one_wave_q2x_held"] for r in g2]))
    g2_ow_x2q_l = float(np.mean([r["one_wave_x2q_loo"] for r in g2]))
    g2_ow_q2x_l = float(np.mean([r["one_wave_q2x_loo"] for r in g2]))
    g2_ow_wrar = float(np.mean([r["one_wave_wr_ar"] for r in g2]))
    g2_ow_wrfi = float(np.mean([r["one_wave_wr_fi"] for r in g2]))
    g2_sh_cw = float(np.mean([r["shuffled_c_wave"] for r in g2]))
    g2_sh_kw = float(np.mean([r["shuffled_K_wave"] for r in g2]))

    g2_tests = holm_adjust([
        paired_test([r["one_wave_c_wave"] for r in g2], [r["shuffled_c_wave"] for r in g2], "g2_one_wave_c_wave_vs_shuffled"),
        paired_test([r["one_wave_K_wave"] for r in g2], [r["shuffled_K_wave"] for r in g2], "g2_one_wave_K_wave_vs_shuffled"),
        paired_test([r["one_wave_x2q_held"] for r in g2], [r["shuffled_x2q_held"] for r in g2], "g2_one_wave_x2q_held_vs_shuffled"),
        paired_test([r["one_wave_q2x_held"] for r in g2], [r["shuffled_q2x_held"] for r in g2], "g2_one_wave_q2x_held_vs_shuffled"),
        paired_test([r["one_wave_lam_err"] for r in g2], [r["decoupled_lam_err"] for r in g2], "g2_one_wave_lam_err_vs_decoupled", lower_is_better=True),
        paired_test([r["one_wave_med_ae"] for r in g2], [r["decoupled_med_ae"] for r in g2], "g2_one_wave_med_ae_vs_decoupled", lower_is_better=True),
        paired_test([r["one_wave_lam_err"] for r in g2], [r["shuffled_lam_err"] for r in g2], "g2_one_wave_lam_err_vs_shuffled", lower_is_better=True),
        paired_test([r["shuffled_lam_err"] for r in g2], [r["frozen_sham_lam_err"] for r in g2], "g2_shuffled_lam_err_vs_frozen_sham", lower_is_better=True),
    ])
    g2_t = {t["tag"]: t for t in g2_tests}
    g2_expl = [
        paired_test([r["one_wave_x2q_loo"] for r in g2], [r["shuffled_x2q_loo"] for r in g2], "g2_expl_one_wave_x2q_loo_vs_shuffled"),
        paired_test([r["one_wave_q2x_loo"] for r in g2], [r["shuffled_q2x_loo"] for r in g2], "g2_expl_one_wave_q2x_loo_vs_shuffled"),
        paired_test([r["one_wave_mae"] for r in g2], [r["decoupled_mae"] for r in g2], "g2_expl_one_wave_mae_vs_decoupled", lower_is_better=True),
        paired_test([r["one_wave_arch_held"] for r in g2], [r["decoupled_arch_held"] for r in g2], "g2_expl_one_wave_arch_vs_decoupled"),
        paired_test([r["shuffled_arch_held"] for r in g2], [r["frozen_sham_arch_held"] for r in g2], "g2_expl_shuffled_arch_vs_frozen_sham"),
    ]
    g2_checks = {
        "z30_one_wave_arch_ge_0.90": g2_ow_arch >= 0.90,
        "z30_one_wave_ord_ge_0.97": g2_ow_ord >= 0.97,
        "z30_one_wave_fin_ge_0.95": g2_ow_fin >= 0.95,
        "z30_one_wave_c_wave_ge_0.85": g2_ow_cw >= 0.85,
        "z30_one_wave_K_wave_ge_1.00": g2_ow_kw >= 1.00,
        "z30_one_wave_x2q_held_ge_0.85": g2_ow_x2q_h >= 0.85,
        "z30_one_wave_q2x_held_ge_0.85": g2_ow_q2x_h >= 0.85,
        "z30_one_wave_x2q_loo_ge_0.90": g2_ow_x2q_l >= 0.90,
        "z30_one_wave_q2x_loo_ge_0.90": g2_ow_q2x_l >= 0.90,
        "z30_one_wave_wr_ar_le_0.15": g2_ow_wrar <= 0.15,
        "z30_one_wave_wr_fi_le_0.05": g2_ow_wrfi <= 0.05,
        "z30_shuffled_c_wave_le_0.10": g2_sh_cw <= 0.10,
        "z30_shuffled_K_wave_le_0.10": g2_sh_kw <= 0.10,
        "one_wave_c_wave_vs_shuffled": (
            g2_t["g2_one_wave_c_wave_vs_shuffled"]["p_holm"] < 0.001
            and g2_t["g2_one_wave_c_wave_vs_shuffled"]["mean_diff"] >= 0.70
            and g2_t["g2_one_wave_c_wave_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_K_wave_vs_shuffled": (
            g2_t["g2_one_wave_K_wave_vs_shuffled"]["p_holm"] < 0.001
            and g2_t["g2_one_wave_K_wave_vs_shuffled"]["mean_diff"] >= 0.90
            and g2_t["g2_one_wave_K_wave_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_x2q_held_vs_shuffled": (
            g2_t["g2_one_wave_x2q_held_vs_shuffled"]["p_holm"] < 0.001
            and g2_t["g2_one_wave_x2q_held_vs_shuffled"]["mean_diff"] >= 0.75
            and g2_t["g2_one_wave_x2q_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_q2x_held_vs_shuffled": (
            g2_t["g2_one_wave_q2x_held_vs_shuffled"]["p_holm"] < 0.001
            and g2_t["g2_one_wave_q2x_held_vs_shuffled"]["mean_diff"] >= 0.75
            and g2_t["g2_one_wave_q2x_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_lam_err_vs_decoupled": (
            g2_t["g2_one_wave_lam_err_vs_decoupled"]["p_holm"] < 0.01
            and g2_t["g2_one_wave_lam_err_vs_decoupled"]["mean_diff"] >= 0.005
            and g2_t["g2_one_wave_lam_err_vs_decoupled"]["ci95_lo"] > 0.0
        ),
        "one_wave_med_ae_vs_decoupled": (
            g2_t["g2_one_wave_med_ae_vs_decoupled"]["p_holm"] < 0.05
            and g2_t["g2_one_wave_med_ae_vs_decoupled"]["mean_diff"] >= 0.05
            and g2_t["g2_one_wave_med_ae_vs_decoupled"]["ci95_lo"] > 0.0
        ),
        "one_wave_lam_err_vs_shuffled": (
            g2_t["g2_one_wave_lam_err_vs_shuffled"]["p_holm"] < 0.01
            and g2_t["g2_one_wave_lam_err_vs_shuffled"]["mean_diff"] >= 0.005
            and g2_t["g2_one_wave_lam_err_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "shuffled_lam_err_vs_frozen_sham": (
            g2_t["g2_shuffled_lam_err_vs_frozen_sham"]["p_holm"] < 0.01
            and g2_t["g2_shuffled_lam_err_vs_frozen_sham"]["mean_diff"] >= 0.02
            and g2_t["g2_shuffled_lam_err_vs_frozen_sham"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate2"] = {"pass": all(g2_checks.values()), "checks": g2_checks, "tests": g2_tests, "exploratory": g2_expl}
    summary_gates["gate2"] = _mean_arm_summary(g2, ("decoupled", "one_wave", "shuffled", "frozen_sham"))

    # ------------------------------------------------------------------
    # GATE 3 — Harsh 35% Open-Line Lies Stress Rescue & Causal Re-Awakening Split (16 checks)
    # ------------------------------------------------------------------
    g3 = raw["gate3"]
    g3_ow_arch = float(np.mean([r["one_wave_arch_held"] for r in g3]))
    g3_ow_ord = float(np.mean([r["one_wave_ord"] for r in g3]))
    g3_ow_fin = float(np.mean([r["one_wave_fin_held"] for r in g3]))
    g3_ow_cw = float(np.mean([r["one_wave_c_wave"] for r in g3]))
    g3_ow_kw = float(np.mean([r["one_wave_K_wave"] for r in g3]))
    g3_ow_x2q_h = float(np.mean([r["one_wave_x2q_held"] for r in g3]))
    g3_ow_q2x_h = float(np.mean([r["one_wave_q2x_held"] for r in g3]))
    g3_ow_x2q_l = float(np.mean([r["one_wave_x2q_loo"] for r in g3]))
    g3_ow_q2x_l = float(np.mean([r["one_wave_q2x_loo"] for r in g3]))
    g3_sh_kw = float(np.mean([r["shuffled_K_wave"] for r in g3]))

    g3_tests = holm_adjust([
        paired_test([r["one_wave_c_wave"] for r in g3], [r["shuffled_c_wave"] for r in g3], "g3_one_wave_c_wave_vs_shuffled"),
        paired_test([r["one_wave_x2q_held"] for r in g3], [r["shuffled_x2q_held"] for r in g3], "g3_one_wave_x2q_held_vs_shuffled"),
        paired_test([r["one_wave_q2x_held"] for r in g3], [r["shuffled_q2x_held"] for r in g3], "g3_one_wave_q2x_held_vs_shuffled"),
        paired_test([r["one_wave_lam_err"] for r in g3], [r["decoupled_lam_err"] for r in g3], "g3_one_wave_lam_err_vs_decoupled_reaw", lower_is_better=True),
        paired_test([r["one_wave_lam_err"] for r in g3], [r["shuffled_lam_err"] for r in g3], "g3_one_wave_lam_err_vs_shuffled", lower_is_better=True),
        paired_test([r["one_wave_arch_held"] for r in g3], [r["no_reaw_arch_held"] for r in g3], "g3_one_wave_arch_vs_no_reaw"),
    ])
    g3_t = {t["tag"]: t for t in g3_tests}
    g3_expl = [
        paired_test([r["one_wave_x2q_loo"] for r in g3], [r["shuffled_x2q_loo"] for r in g3], "g3_expl_one_wave_x2q_loo_vs_shuffled"),
        paired_test([r["one_wave_q2x_loo"] for r in g3], [r["shuffled_q2x_loo"] for r in g3], "g3_expl_one_wave_q2x_loo_vs_shuffled"),
        paired_test([r["one_wave_arch_held"] for r in g3], [r["decoupled_arch_held"] for r in g3], "g3_expl_one_wave_arch_vs_decoupled_reaw"),
        paired_test([r["one_wave_ord"] for r in g3], [r["decoupled_ord"] for r in g3], "g3_expl_one_wave_ord_vs_decoupled_reaw"),
        paired_test([r["decoupled_arch_held"] for r in g3], [r["no_reaw_arch_held"] for r in g3], "g3_expl_decoupled_reaw_arch_vs_no_reaw"),
        paired_test([r["one_wave_K_wave"] for r in g3], [r["shuffled_K_wave"] for r in g3], "g3_expl_one_wave_K_wave_vs_shuffled"),
    ]
    g3_checks = {
        "g3_one_wave_arch_ge_0.85": g3_ow_arch >= 0.85,
        "g3_one_wave_ord_ge_0.96": g3_ow_ord >= 0.96,
        "g3_one_wave_fin_ge_0.95": g3_ow_fin >= 0.95,
        "g3_one_wave_c_wave_ge_0.80": g3_ow_cw >= 0.80,
        "g3_one_wave_K_wave_ge_0.90": g3_ow_kw >= 0.90,
        "g3_one_wave_x2q_held_ge_0.80": g3_ow_x2q_h >= 0.80,
        "g3_one_wave_q2x_held_ge_0.80": g3_ow_q2x_h >= 0.80,
        "g3_one_wave_x2q_loo_ge_0.85": g3_ow_x2q_l >= 0.85,
        "g3_one_wave_q2x_loo_ge_0.85": g3_ow_q2x_l >= 0.85,
        "g3_shuffled_K_wave_le_0.10": g3_sh_kw <= 0.10,
        "one_wave_c_wave_vs_shuffled": (
            g3_t["g3_one_wave_c_wave_vs_shuffled"]["p_holm"] < 0.01
            and g3_t["g3_one_wave_c_wave_vs_shuffled"]["mean_diff"] >= 0.65
            and g3_t["g3_one_wave_c_wave_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_x2q_held_vs_shuffled": (
            g3_t["g3_one_wave_x2q_held_vs_shuffled"]["p_holm"] < 0.01
            and g3_t["g3_one_wave_x2q_held_vs_shuffled"]["mean_diff"] >= 0.70
            and g3_t["g3_one_wave_x2q_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_q2x_held_vs_shuffled": (
            g3_t["g3_one_wave_q2x_held_vs_shuffled"]["p_holm"] < 0.01
            and g3_t["g3_one_wave_q2x_held_vs_shuffled"]["mean_diff"] >= 0.70
            and g3_t["g3_one_wave_q2x_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_lam_err_vs_decoupled_reaw": (
            g3_t["g3_one_wave_lam_err_vs_decoupled_reaw"]["p_holm"] < 0.05
            and g3_t["g3_one_wave_lam_err_vs_decoupled_reaw"]["mean_diff"] >= 0.01
            and g3_t["g3_one_wave_lam_err_vs_decoupled_reaw"]["ci95_lo"] > 0.0
        ),
        "one_wave_lam_err_vs_shuffled": (
            g3_t["g3_one_wave_lam_err_vs_shuffled"]["p_holm"] < 0.05
            and g3_t["g3_one_wave_lam_err_vs_shuffled"]["mean_diff"] >= 0.01
            and g3_t["g3_one_wave_lam_err_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "one_wave_arch_vs_no_reaw": (
            g3_t["g3_one_wave_arch_vs_no_reaw"]["p_holm"] < 0.01
            and g3_t["g3_one_wave_arch_vs_no_reaw"]["mean_diff"] >= 0.15
            and g3_t["g3_one_wave_arch_vs_no_reaw"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate3"] = {"pass": all(g3_checks.values()), "checks": g3_checks, "tests": g3_tests, "exploratory": g3_expl}
    summary_gates["gate3"] = _mean_arm_summary(g3, ("no_reaw", "decoupled", "one_wave", "shuffled"))

    # ------------------------------------------------------------------
    # GATE 4 — Higher-Modulus Generalization: Strictly Disjoint Z_42 in SO(12) (17 checks)
    # ------------------------------------------------------------------
    g4 = raw["gate4"]
    g4_ow_arch = float(np.mean([r["one_wave_arch_held"] for r in g4]))
    g4_ow_ord = float(np.mean([r["one_wave_ord"] for r in g4]))
    g4_ow_lam = float(np.mean([r["one_wave_lam_err"] for r in g4]))
    g4_ow_fin = float(np.mean([r["one_wave_fin_held"] for r in g4]))
    g4_ow_cw = float(np.mean([r["one_wave_c_wave"] for r in g4]))
    g4_ow_kw = float(np.mean([r["one_wave_K_wave"] for r in g4]))
    g4_ow_x2q_h = float(np.mean([r["one_wave_x2q_held"] for r in g4]))
    g4_ow_q2x_h = float(np.mean([r["one_wave_q2x_held"] for r in g4]))
    g4_ow_x2q_l = float(np.mean([r["one_wave_x2q_loo"] for r in g4]))
    g4_ow_q2x_l = float(np.mean([r["one_wave_q2x_loo"] for r in g4]))
    g4_sh_kw = float(np.mean([r["shuffled_K_wave"] for r in g4]))

    g4_tests = holm_adjust([
        paired_test([r["one_wave_c_wave"] for r in g4], [r["shuffled_c_wave"] for r in g4], "g4_z42_one_wave_c_wave_vs_shuffled"),
        paired_test([r["one_wave_K_wave"] for r in g4], [r["shuffled_K_wave"] for r in g4], "g4_z42_one_wave_K_wave_vs_shuffled"),
        paired_test([r["one_wave_x2q_held"] for r in g4], [r["shuffled_x2q_held"] for r in g4], "g4_z42_one_wave_x2q_held_vs_shuffled"),
        paired_test([r["one_wave_q2x_held"] for r in g4], [r["shuffled_q2x_held"] for r in g4], "g4_z42_one_wave_q2x_held_vs_shuffled"),
        paired_test([r["one_wave_lam_err"] for r in g4], [r["decoupled_lam_err"] for r in g4], "g4_z42_one_wave_lam_err_vs_decoupled", lower_is_better=True),
        paired_test([r["one_wave_med_ae"] for r in g4], [r["decoupled_med_ae"] for r in g4], "g4_z42_one_wave_med_ae_vs_decoupled", lower_is_better=True),
    ])
    g4_t = {t["tag"]: t for t in g4_tests}
    g4_expl = [
        paired_test([r["one_wave_x2q_loo"] for r in g4], [r["shuffled_x2q_loo"] for r in g4], "g4_expl_z42_one_wave_x2q_loo_vs_shuffled"),
        paired_test([r["one_wave_q2x_loo"] for r in g4], [r["shuffled_q2x_loo"] for r in g4], "g4_expl_z42_one_wave_q2x_loo_vs_shuffled"),
        paired_test([r["one_wave_arch_held"] for r in g4], [r["decoupled_arch_held"] for r in g4], "g4_expl_z42_one_wave_arch_vs_decoupled"),
        paired_test([r["one_wave_mae"] for r in g4], [r["decoupled_mae"] for r in g4], "g4_expl_z42_one_wave_mae_vs_decoupled", lower_is_better=True),
        paired_test([r["one_wave_lam_err"] for r in g4], [r["shuffled_lam_err"] for r in g4], "g4_expl_z42_one_wave_lam_err_vs_shuffled", lower_is_better=True),
    ]
    g4_checks = {
        "z42_one_wave_arch_ge_0.75": g4_ow_arch >= 0.75,
        "z42_one_wave_ord_ge_0.93": g4_ow_ord >= 0.93,
        "z42_one_wave_lam_err_le_0.15": g4_ow_lam <= 0.15,
        "z42_one_wave_fin_ge_0.90": g4_ow_fin >= 0.90,
        "z42_one_wave_c_wave_ge_0.75": g4_ow_cw >= 0.75,
        "z42_one_wave_K_wave_ge_0.75": g4_ow_kw >= 0.75,
        "z42_one_wave_x2q_held_ge_0.80": g4_ow_x2q_h >= 0.80,
        "z42_one_wave_q2x_held_ge_0.80": g4_ow_q2x_h >= 0.80,
        "z42_one_wave_x2q_loo_ge_0.85": g4_ow_x2q_l >= 0.85,
        "z42_one_wave_q2x_loo_ge_0.85": g4_ow_q2x_l >= 0.85,
        "z42_shuffled_K_wave_le_0.10": g4_sh_kw <= 0.10,
        "z42_one_wave_c_wave_vs_shuffled": (
            g4_t["g4_z42_one_wave_c_wave_vs_shuffled"]["p_holm"] < 0.01
            and g4_t["g4_z42_one_wave_c_wave_vs_shuffled"]["mean_diff"] >= 0.60
            and g4_t["g4_z42_one_wave_c_wave_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "z42_one_wave_K_wave_vs_shuffled": (
            g4_t["g4_z42_one_wave_K_wave_vs_shuffled"]["p_holm"] < 0.01
            and g4_t["g4_z42_one_wave_K_wave_vs_shuffled"]["mean_diff"] >= 0.65
            and g4_t["g4_z42_one_wave_K_wave_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "z42_one_wave_x2q_held_vs_shuffled": (
            g4_t["g4_z42_one_wave_x2q_held_vs_shuffled"]["p_holm"] < 0.01
            and g4_t["g4_z42_one_wave_x2q_held_vs_shuffled"]["mean_diff"] >= 0.70
            and g4_t["g4_z42_one_wave_x2q_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "z42_one_wave_q2x_held_vs_shuffled": (
            g4_t["g4_z42_one_wave_q2x_held_vs_shuffled"]["p_holm"] < 0.01
            and g4_t["g4_z42_one_wave_q2x_held_vs_shuffled"]["mean_diff"] >= 0.70
            and g4_t["g4_z42_one_wave_q2x_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "z42_one_wave_lam_err_vs_decoupled": (
            g4_t["g4_z42_one_wave_lam_err_vs_decoupled"]["p_holm"] < 0.05
            and g4_t["g4_z42_one_wave_lam_err_vs_decoupled"]["mean_diff"] >= 0.005
            and g4_t["g4_z42_one_wave_lam_err_vs_decoupled"]["ci95_lo"] > 0.0
        ),
        "z42_one_wave_med_ae_vs_decoupled": (
            g4_t["g4_z42_one_wave_med_ae_vs_decoupled"]["p_holm"] < 0.05
            and g4_t["g4_z42_one_wave_med_ae_vs_decoupled"]["mean_diff"] >= 0.05
            and g4_t["g4_z42_one_wave_med_ae_vs_decoupled"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate4"] = {"pass": all(g4_checks.values()), "checks": g4_checks, "tests": g4_tests, "exploratory": g4_expl}
    summary_gates["gate4"] = _mean_arm_summary(g4, ("decoupled", "one_wave", "shuffled"))

    # ------------------------------------------------------------------
    # GATE 5 — Dual Head-to-Head on R-X14 AdelicWorld: Matched-Schedule Bridge Contrast + Legacy Benchmark (18 checks)
    # ------------------------------------------------------------------
    g5 = raw["gate5"]
    g5_ow_arch = float(np.mean([r["one_wave_arch_held"] for r in g5]))
    g5_ow_ord = float(np.mean([r["one_wave_ord"] for r in g5]))
    g5_ow_fin = float(np.mean([r["one_wave_fin_held"] for r in g5]))
    g5_ow_lam = float(np.mean([r["one_wave_lam_err"] for r in g5]))
    g5_hw_arch = float(np.mean([r["hand_wired_arch_held"] for r in g5]))
    g5_hw_lam = float(np.mean([r["hand_wired_lam_err"] for r in g5]))
    g5_ow_cw = float(np.mean([r["one_wave_c_wave"] for r in g5]))
    g5_ow_kw = float(np.mean([r["one_wave_K_wave"] for r in g5]))
    g5_ow_x2q_h = float(np.mean([r["one_wave_x2q_held"] for r in g5]))
    g5_ow_q2x_h = float(np.mean([r["one_wave_q2x_held"] for r in g5]))
    g5_ow_x2q_l = float(np.mean([r["one_wave_x2q_loo"] for r in g5]))
    g5_ow_q2x_l = float(np.mean([r["one_wave_q2x_loo"] for r in g5]))
    g5_sh_kw = float(np.mean([r["shuffled_K_wave"] for r in g5]))

    g5_tests = holm_adjust([
        paired_test([r["one_wave_c_wave"] for r in g5], [r["shuffled_c_wave"] for r in g5], "g5_one_wave_c_wave_vs_shuffled"),
        paired_test([r["one_wave_x2q_held"] for r in g5], [r["shuffled_x2q_held"] for r in g5], "g5_one_wave_x2q_held_vs_shuffled"),
        paired_test([r["one_wave_q2x_held"] for r in g5], [r["shuffled_q2x_held"] for r in g5], "g5_one_wave_q2x_held_vs_shuffled"),
        paired_test([r["one_wave_lam_err"] for r in g5], [r["decoupled_rx16_lam_err"] for r in g5], "g5_one_wave_lam_err_vs_decoupled_rx16", lower_is_better=True),
        paired_test([r["one_wave_lam_err"] for r in g5], [r["decoupled_rx14_lam_err"] for r in g5], "g5_one_wave_lam_err_vs_decoupled_rx14", lower_is_better=True),
        paired_test([r["one_wave_mae"] for r in g5], [r["decoupled_rx14_mae"] for r in g5], "g5_one_wave_mae_vs_decoupled_rx14", lower_is_better=True),
    ])
    g5_t = {t["tag"]: t for t in g5_tests}
    g5_expl = [
        paired_test([r["one_wave_med_ae"] for r in g5], [r["decoupled_rx16_med_ae"] for r in g5], "g5_expl_one_wave_med_ae_vs_decoupled_rx16", lower_is_better=True),
        paired_test([r["one_wave_x2q_loo"] for r in g5], [r["shuffled_x2q_loo"] for r in g5], "g5_expl_one_wave_x2q_loo_vs_shuffled"),
        paired_test([r["one_wave_arch_held"] for r in g5], [r["decoupled_rx14_arch_held"] for r in g5], "g5_expl_one_wave_arch_vs_decoupled_rx14"),
        paired_test([r["one_wave_lam_err"] for r in g5], [r["hand_wired_lam_err"] for r in g5], "g5_expl_one_wave_lam_err_vs_hand_wired", lower_is_better=True),
        paired_test([r["one_wave_arch_held"] for r in g5], [r["hand_wired_arch_held"] for r in g5], "g5_expl_one_wave_arch_vs_hand_wired"),
        paired_test([r["one_wave_mae"] for r in g5], [r["hand_wired_mae"] for r in g5], "g5_expl_one_wave_mae_vs_hand_wired", lower_is_better=True),
    ]
    g5_checks = {
        "g5_one_wave_arch_ge_0.90": g5_ow_arch >= 0.90,
        "g5_one_wave_ord_ge_0.97": g5_ow_ord >= 0.97,
        "g5_one_wave_fin_ge_0.90": g5_ow_fin >= 0.90,
        "g5_one_wave_c_wave_ge_0.85": g5_ow_cw >= 0.85,
        "g5_one_wave_K_wave_ge_1.00": g5_ow_kw >= 1.00,
        "g5_one_wave_x2q_held_ge_0.85": g5_ow_x2q_h >= 0.85,
        "g5_one_wave_q2x_held_ge_0.85": g5_ow_q2x_h >= 0.85,
        "g5_one_wave_x2q_loo_ge_0.90": g5_ow_x2q_l >= 0.90,
        "g5_one_wave_q2x_loo_ge_0.90": g5_ow_q2x_l >= 0.90,
        "g5_shuffled_K_wave_le_0.10": g5_sh_kw <= 0.10,
        "g5_desc_noninferior_hand_wired": (g5_ow_arch >= g5_hw_arch - 0.03) and (g5_ow_lam <= g5_hw_lam + 0.015),
        "g5_legacy_wave_unavailable": all(
            all(
                r[f"{arm}_{fld}"] is None
                for arm in ("hand_wired", "decoupled_rx14")
                for fld in (
                    "c_wave", "K_wave", "x2q_held", "q2x_held", "x2q_held_cos",
                    "x2q_loo", "q2x_loo", "x2q_loo_cos", "omega_max_angle_deg", "omega_n_active_planes",
                )
            )
            for r in g5
        ),
        "g5_one_wave_c_wave_vs_shuffled": (
            g5_t["g5_one_wave_c_wave_vs_shuffled"]["p_holm"] < 0.01
            and g5_t["g5_one_wave_c_wave_vs_shuffled"]["mean_diff"] >= 0.70
            and g5_t["g5_one_wave_c_wave_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "g5_one_wave_x2q_held_vs_shuffled": (
            g5_t["g5_one_wave_x2q_held_vs_shuffled"]["p_holm"] < 0.01
            and g5_t["g5_one_wave_x2q_held_vs_shuffled"]["mean_diff"] >= 0.75
            and g5_t["g5_one_wave_x2q_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "g5_one_wave_q2x_held_vs_shuffled": (
            g5_t["g5_one_wave_q2x_held_vs_shuffled"]["p_holm"] < 0.01
            and g5_t["g5_one_wave_q2x_held_vs_shuffled"]["mean_diff"] >= 0.75
            and g5_t["g5_one_wave_q2x_held_vs_shuffled"]["ci95_lo"] > 0.0
        ),
        "g5_one_wave_lam_err_vs_decoupled_rx16": (
            g5_t["g5_one_wave_lam_err_vs_decoupled_rx16"]["p_holm"] < 0.05
            and g5_t["g5_one_wave_lam_err_vs_decoupled_rx16"]["mean_diff"] >= 0.005
            and g5_t["g5_one_wave_lam_err_vs_decoupled_rx16"]["ci95_lo"] > 0.0
        ),
        "g5_one_wave_lam_err_vs_decoupled_rx14": (
            g5_t["g5_one_wave_lam_err_vs_decoupled_rx14"]["p_holm"] < 0.05
            and g5_t["g5_one_wave_lam_err_vs_decoupled_rx14"]["mean_diff"] >= 0.01
            and g5_t["g5_one_wave_lam_err_vs_decoupled_rx14"]["ci95_lo"] > 0.0
        ),
        "g5_one_wave_mae_vs_decoupled_rx14": (
            g5_t["g5_one_wave_mae_vs_decoupled_rx14"]["p_holm"] < 0.05
            and g5_t["g5_one_wave_mae_vs_decoupled_rx14"]["mean_diff"] >= 0.10
            and g5_t["g5_one_wave_mae_vs_decoupled_rx14"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate5"] = {"pass": all(g5_checks.values()), "checks": g5_checks, "tests": g5_tests, "exploratory": g5_expl}
    summary_gates["gate5"] = _mean_arm_summary(g5, ("decoupled_rx14", "hand_wired", "decoupled_rx16", "one_wave", "shuffled"))

    all_checks = [v for g in gates_out.values() for v in g["checks"].values()]
    n_pass = int(sum(1 for v in all_checks if v))
    n_tot = int(len(all_checks))
    n_gpass = int(sum(1 for g in gates_out.values() if g["pass"]))
    n_gtot = int(len(gates_out))
    overall = bool(all(g["pass"] for g in gates_out.values()))

    verdict = {
        "experiment": "R-X16",
        "overall_pass": overall,
        "n_gates_passed": n_gpass,
        "n_gates_total": n_gtot,
        "n_checks_passed": n_pass,
        "n_checks_total": n_tot,
        "gates": gates_out,
    }
    summary = {
        "experiment": "R-X16",
        "overall_pass": overall,
        "n_gates_passed": n_gpass,
        "n_gates_total": n_gtot,
        "n_checks_passed": n_pass,
        "n_checks_total": n_tot,
        "gate_pass_map": {k: bool(v["pass"]) for k, v in gates_out.items()},
        "gates": summary_gates,
    }
    return verdict, summary


def _mean_arm_summary(rows: List[Dict[str, Any]], arms: Tuple[str, ...]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    metrics = (
        "arch_held", "ord", "mae", "med_ae", "lam_err", "fin_held", "fin_cos", "fin_max_cos",
        "c_wave", "K_wave", "x2q_held", "q2x_held", "x2q_held_cos",
        "x2q_loo", "q2x_loo", "x2q_loo_cos", "wr_ar", "wr_fi",
        "omega_max_angle_deg", "omega_n_active_planes",
    )
    for arm in arms:
        for m in metrics:
            k = f"{arm}_{m}"
            if k in rows[0]:
                vals = [r[k] for r in rows]
                if all(v is None for v in vals):
                    out[k] = None
                else:
                    out[k] = float(np.mean(vals))
    return out
