"""Pre-registered statistical evaluation and 5-gate verdict engine for Experiment R-X15."""
import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.stats import binomtest, wilcoxon

ZERO_TOL = 1e-14


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(f"rx15:boot:{tag}".encode("utf-8")).digest()[:8], "little") % (2 ** 31 - 1)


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
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {path}: {obj}")


def evaluate_all_gates(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute exact pre-registered 5-gate verdicts (83 literal checks) and compact summary."""
    _check_all_finite(raw)
    gates_out: Dict[str, Any] = {}
    summary_gates: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # GATE 1 — Cyclotomic First Laws & Zero-Work Isometric Dimension Lift (29 checks)
    # ------------------------------------------------------------------
    g1 = raw["gate1"]
    g1_checks: Dict[str, bool] = {}
    g1_sum: Dict[str, Any] = {}
    for key, tag in (("z70", "z70"), ("z105", "z105"), ("z210", "z210")):
        rows = g1[key]
        g1_checks[f"{tag}_zero_work"] = all(r["work_total"] == 0.0 for r in rows)
        g1_checks[f"{tag}_monotone_all_t"] = all(r["min_dF_all"] >= -1e-6 for r in rows)
        g1_checks[f"{tag}_K_pos"] = all(r["K_min"] > 0.0 for r in rows)
        g1_checks[f"{tag}_ortho"] = all(r["ortho_err"] <= 1e-11 for r in rows)
        g1_checks[f"{tag}_det"] = all(r["det_err"] <= 1e-11 for r in rows)
        g1_checks[f"{tag}_norm"] = all(r["norm_err"] <= 1e-12 for r in rows)
        g1_checks[f"{tag}_work_balance"] = all(r["balance_err"] <= 1e-2 for r in rows)
        g1_checks[f"{tag}_restore_exact"] = all(
            r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in rows
        )
        g1_checks[f"{tag}_rk2_refine"] = all(
            r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in rows
        )
        g1_sum[f"{tag}_max_work"] = float(max(r["work_total"] for r in rows))
        g1_sum[f"{tag}_min_dF_all"] = float(min(r["min_dF_all"] for r in rows))
        g1_sum[f"{tag}_max_balance_err"] = float(max(r["balance_err"] for r in rows))
        g1_sum[f"{tag}_max_refine_ratio"] = float(max(r["refine_ratio"] for r in rows))
        g1_sum[f"{tag}_min_pred_agree"] = float(min(r["refine_pred_agree"] for r in rows))

    lift_rows = g1["lift"]
    g1_checks["lift_so12_to_so32_F_exact"] = all(r["lift_F_diff"] <= 1e-12 for r in lift_rows)
    g1_checks["lift_so12_to_so32_geom_exact"] = all(
        r["lift_G_diff"] <= 1e-13
        and r["lift_c_diff"] <= 1e-13
        and r["lift_ortho_err"] <= 1e-12
        and r["lift_det_err"] <= 1e-12
        for r in lift_rows
    )
    g1_sum["lift_max_F_diff"] = float(max(r["lift_F_diff"] for r in lift_rows))
    g1_sum["lift_max_G_diff"] = float(max(r["lift_G_diff"] for r in lift_rows))
    g1_sum["lift_max_c_diff"] = float(max(r["lift_c_diff"] for r in lift_rows))
    gates_out["gate1"] = {"pass": all(g1_checks.values()), "checks": g1_checks}
    summary_gates["gate1"] = g1_sum

    # ------------------------------------------------------------------
    # GATE 2 — Causal Galois Orbit-Dimension Dissociation on Z_70 (16 checks)
    # ------------------------------------------------------------------
    g2 = raw["gate2"]
    g2_so32_held = float(np.mean([r["so32_held"] for r in g2]))
    g2_so32_comp = float(np.mean([r["so32_comp"] for r in g2]))
    g2_so32_hcos = float(np.mean([r["so32_hcos"] for r in g2]))
    g2_so32_wr = float(np.mean([r["so32_wr"] for r in g2]))
    g2_so32_col = float(np.mean([r["so32_collapsed"] for r in g2]))
    g2_so24_comp = float(np.mean([r["so24_comp"] for r in g2]))
    g2_so24_col = float(np.mean([r["so24_collapsed"] for r in g2]))
    g2_small_comp = float(np.mean([r["small_comp"] for r in g2]))
    g2_small_col = float(np.mean([r["small_collapsed"] for r in g2]))

    g2_tests = holm_adjust([
        paired_test([r["so32_perf_rep"] for r in g2], [r["so12_perf_rep"] for r in g2], "g2_so32_perf_rep_vs_so12"),
        paired_test([r["so32_mean_rep_comp"] for r in g2], [r["so12_mean_rep_comp"] for r in g2], "g2_so32_mean_rep_comp_vs_so12"),
        paired_test([r["so32_mcos"] for r in g2], [r["so12_mcos"] for r in g2], "g2_so32_mcos_vs_so12", lower_is_better=True),
        paired_test([r["small_perf_rep"] for r in g2], [r["so12_perf_rep"] for r in g2], "g2_small_perf_rep_vs_full_so12"),
        paired_test([r["so32_held"] for r in g2], [r["fixed_held"] for r in g2], "g2_so32_held_vs_fixed"),
        paired_test([r["so32_mcos"] for r in g2], [r["fixed_mcos"] for r in g2], "g2_so32_mcos_vs_fixed", lower_is_better=True),
        paired_test([r["so32_hcos"] for r in g2], [r["frozen_hcos"] for r in g2], "g2_so32_hcos_vs_frozen"),
    ])
    g2_t = {t["tag"]: t for t in g2_tests}
    g2_expl = [
        paired_test([r["so32_comp"] for r in g2], [r["so12_comp"] for r in g2], "g2_expl_so32_comp_vs_so12"),
        paired_test([r["so24_perf_rep"] for r in g2], [r["so12_perf_rep"] for r in g2], "g2_expl_so24_perf_rep_vs_so12"),
        paired_test([r["so32_collapsed"] for r in g2], [r["fixed_collapsed"] for r in g2], "g2_expl_so32_collapse_vs_fixed", lower_is_better=True),
        paired_test([r["so32_held"] for r in g2], [r["frozen_held"] for r in g2], "g2_expl_so32_held_vs_frozen"),
        paired_test([r["small_comp"] for r in g2], [r["so12_comp"] for r in g2], "g2_expl_small_comp_vs_full_so12"),
    ]
    g2_checks = {
        "z70_so32_held_ge_0.96": g2_so32_held >= 0.96,
        "z70_so32_comp_ge_0.96": g2_so32_comp >= 0.96,
        "z70_so32_hcos_ge_0.98": g2_so32_hcos >= 0.98,
        "z70_so32_wr_le_0.04": g2_so32_wr <= 0.04,
        "z70_so32_collapse_le_0.04": g2_so32_col <= 0.04,
        "z70_so24_comp_ge_0.94": g2_so24_comp >= 0.94,
        "z70_so24_collapse_le_0.04": g2_so24_col <= 0.04,
        "z70_small_comp_ge_0.94": g2_small_comp >= 0.94,
        "z70_small_collapse_le_0.04": g2_small_col <= 0.04,
        "so32_perf_rep_vs_so12": (
            g2_t["g2_so32_perf_rep_vs_so12"]["p_holm"] < 0.001
            and g2_t["g2_so32_perf_rep_vs_so12"]["mean_diff"] >= 0.30
            and g2_t["g2_so32_perf_rep_vs_so12"]["ci95_lo"] > 0.0
        ),
        "so32_mean_rep_comp_vs_so12": (
            g2_t["g2_so32_mean_rep_comp_vs_so12"]["p_holm"] < 0.001
            and g2_t["g2_so32_mean_rep_comp_vs_so12"]["mean_diff"] >= 0.15
            and g2_t["g2_so32_mean_rep_comp_vs_so12"]["ci95_lo"] > 0.0
        ),
        "so32_mcos_vs_so12": (
            g2_t["g2_so32_mcos_vs_so12"]["p_holm"] < 0.001
            and g2_t["g2_so32_mcos_vs_so12"]["mean_diff"] >= 0.10
            and g2_t["g2_so32_mcos_vs_so12"]["ci95_lo"] > 0.0
        ),
        "small_perf_rep_vs_full_so12": (
            g2_t["g2_small_perf_rep_vs_full_so12"]["p_holm"] < 0.05
            and g2_t["g2_small_perf_rep_vs_full_so12"]["mean_diff"] >= 0.10
            and g2_t["g2_small_perf_rep_vs_full_so12"]["ci95_lo"] > 0.0
        ),
        "so32_held_vs_fixed": (
            g2_t["g2_so32_held_vs_fixed"]["p_holm"] < 0.05
            and g2_t["g2_so32_held_vs_fixed"]["mean_diff"] >= 0.08
            and g2_t["g2_so32_held_vs_fixed"]["ci95_lo"] > 0.0
        ),
        "so32_mcos_vs_fixed": (
            g2_t["g2_so32_mcos_vs_fixed"]["p_holm"] < 0.001
            and g2_t["g2_so32_mcos_vs_fixed"]["mean_diff"] >= 0.10
            and g2_t["g2_so32_mcos_vs_fixed"]["ci95_lo"] > 0.0
        ),
        "so32_hcos_vs_frozen": (
            g2_t["g2_so32_hcos_vs_frozen"]["p_holm"] < 0.001
            and g2_t["g2_so32_hcos_vs_frozen"]["mean_diff"] >= 0.05
            and g2_t["g2_so32_hcos_vs_frozen"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate2"] = {
        "pass": all(g2_checks.values()),
        "checks": g2_checks,
        "tests": g2_tests,
        "exploratory": g2_expl,
    }
    summary_gates["gate2"] = {
        "so32_held": g2_so32_held,
        "so32_comp": g2_so32_comp,
        "so32_hcos": g2_so32_hcos,
        "so32_mcos": float(np.mean([r["so32_mcos"] for r in g2])),
        "so32_wr": g2_so32_wr,
        "so32_collapse_rate": g2_so32_col,
        "so32_perf_rep": float(np.mean([r["so32_perf_rep"] for r in g2])),
        "so32_mean_rep_comp": float(np.mean([r["so32_mean_rep_comp"] for r in g2])),
        "so32_prim_power": float(np.mean([r["so32_prim_power"] for r in g2])),
        "so24_held": float(np.mean([r["so24_held"] for r in g2])),
        "so24_comp": g2_so24_comp,
        "so24_mcos": float(np.mean([r["so24_mcos"] for r in g2])),
        "so24_collapse_rate": g2_so24_col,
        "so24_perf_rep": float(np.mean([r["so24_perf_rep"] for r in g2])),
        "so12_held": float(np.mean([r["so12_held"] for r in g2])),
        "so12_comp": float(np.mean([r["so12_comp"] for r in g2])),
        "so12_mcos": float(np.mean([r["so12_mcos"] for r in g2])),
        "so12_perf_rep": float(np.mean([r["so12_perf_rep"] for r in g2])),
        "so12_mean_rep_comp": float(np.mean([r["so12_mean_rep_comp"] for r in g2])),
        "small_held": float(np.mean([r["small_held"] for r in g2])),
        "small_comp": g2_small_comp,
        "small_mcos": float(np.mean([r["small_mcos"] for r in g2])),
        "small_collapse_rate": g2_small_col,
        "small_perf_rep": float(np.mean([r["small_perf_rep"] for r in g2])),
        "fixed_held": float(np.mean([r["fixed_held"] for r in g2])),
        "fixed_mcos": float(np.mean([r["fixed_mcos"] for r in g2])),
        "fixed_collapse_rate": float(np.mean([r["fixed_collapsed"] for r in g2])),
        "frozen_held": float(np.mean([r["frozen_held"] for r in g2])),
        "frozen_hcos": float(np.mean([r["frozen_hcos"] for r in g2])),
    }

    # ------------------------------------------------------------------
    # GATE 3 — Causal Fork: Discontinuous Dimension Expansion, Matched Kick & Depleted-Bond Re-Awakening (14 checks)
    # ------------------------------------------------------------------
    g3 = raw["gate3"]
    g3_sr_held = float(np.mean([r["spawn_reaw_held"] for r in g3]))
    g3_sr_comp = float(np.mean([r["spawn_reaw_comp"] for r in g3]))
    g3_sr_hcos = float(np.mean([r["spawn_reaw_hcos"] for r in g3]))
    g3_sr_wr = float(np.mean([r["spawn_reaw_wr"] for r in g3]))
    g3_sr_col = float(np.mean([r["spawn_reaw_collapsed"] for r in g3]))
    g3_trig_f = float(np.mean([r["trigger_full"] for r in g3]))
    g3_trig_s = float(np.mean([r["trigger_small"] for r in g3]))
    g3_min_dK = float(min(r["reaw_min_dK"] for r in g3))

    g3_tests = holm_adjust([
        paired_test([r["spawn_reaw_mean_comp"] for r in g3], [r["stay_mean_comp"] for r in g3], "g3_spawn_reaw_mean_comp_vs_stay"),
        paired_test([r["spawn_reaw_mean_comp"] for r in g3], [r["stay_reaw_mean_comp"] for r in g3], "g3_spawn_reaw_mean_comp_vs_stay_reaw"),
        paired_test([r["spawn_reaw_mean_comp"] for r in g3], [r["stay_kick_reaw_mean_comp"] for r in g3], "g3_spawn_reaw_mean_comp_vs_stay_kick_reaw"),
        paired_test([r["spawn_reaw_mean_comp"] for r in g3], [r["spawn_dead_mean_comp"] for r in g3], "g3_spawn_reaw_mean_comp_vs_spawn_dead"),
        paired_test([r["spawn_reaw_end_frust"] for r in g3], [r["stay_end_frust"] for r in g3], "g3_spawn_reaw_end_frust_drop_vs_stay", lower_is_better=True),
        paired_test([r["trigger_full"] for r in g3], [r["trigger_small"] for r in g3], "g3_trigger_full_gt_small"),
    ])
    g3_t = {t["tag"]: t for t in g3_tests}
    g3_expl = [
        paired_test([r["spawn_reaw_perf_rep"] for r in g3], [r["stay_perf_rep"] for r in g3], "g3_expl_spawn_reaw_perf_rep_vs_stay"),
        paired_test([r["spawn_reaw_comp"] for r in g3], [r["stay_comp"] for r in g3], "g3_expl_spawn_reaw_best_comp_vs_stay"),
        paired_test([r["stay_reaw_mean_comp"] for r in g3], [r["stay_mean_comp"] for r in g3], "g3_expl_stay_reaw_mean_comp_vs_stay"),
        paired_test([r["stay_kick_reaw_mean_comp"] for r in g3], [r["stay_mean_comp"] for r in g3], "g3_expl_stay_kick_reaw_mean_comp_vs_stay"),
        paired_test([r["spawn_dead_mean_comp"] for r in g3], [r["stay_mean_comp"] for r in g3], "g3_expl_spawn_dead_mean_comp_vs_stay"),
        paired_test([r["spawn_reaw_mean_comp"] for r in g3], [r["cold_so32_mean_comp"] for r in g3], "g3_expl_spawn_reaw_vs_cold_so32"),
    ]
    g3_checks = {
        "spawn_reaw_held_ge_0.94": g3_sr_held >= 0.94,
        "spawn_reaw_comp_ge_0.92": g3_sr_comp >= 0.92,
        "spawn_reaw_hcos_ge_0.97": g3_sr_hcos >= 0.97,
        "spawn_reaw_wr_le_0.04": g3_sr_wr <= 0.04,
        "spawn_reaw_collapse_le_0.05": g3_sr_col <= 0.05,
        "trigger_full_ge_0.40": g3_trig_f >= 0.40,
        "trigger_small_le_0.25": g3_trig_s <= 0.25,
        "reaw_monotone_non_weakening": g3_min_dK >= 0.0,
        "spawn_reaw_mean_comp_vs_stay": (
            g3_t["g3_spawn_reaw_mean_comp_vs_stay"]["p_holm"] < 0.001
            and g3_t["g3_spawn_reaw_mean_comp_vs_stay"]["mean_diff"] >= 0.12
            and g3_t["g3_spawn_reaw_mean_comp_vs_stay"]["ci95_lo"] > 0.0
        ),
        "spawn_reaw_mean_comp_vs_stay_reaw": (
            g3_t["g3_spawn_reaw_mean_comp_vs_stay_reaw"]["p_holm"] < 0.001
            and g3_t["g3_spawn_reaw_mean_comp_vs_stay_reaw"]["mean_diff"] >= 0.10
            and g3_t["g3_spawn_reaw_mean_comp_vs_stay_reaw"]["ci95_lo"] > 0.0
        ),
        "spawn_reaw_mean_comp_vs_stay_kick_reaw": (
            g3_t["g3_spawn_reaw_mean_comp_vs_stay_kick_reaw"]["p_holm"] < 0.001
            and g3_t["g3_spawn_reaw_mean_comp_vs_stay_kick_reaw"]["mean_diff"] >= 0.10
            and g3_t["g3_spawn_reaw_mean_comp_vs_stay_kick_reaw"]["ci95_lo"] > 0.0
        ),
        "spawn_reaw_mean_comp_vs_spawn_dead": (
            g3_t["g3_spawn_reaw_mean_comp_vs_spawn_dead"]["p_holm"] < 0.05
            and g3_t["g3_spawn_reaw_mean_comp_vs_spawn_dead"]["mean_diff"] >= 0.04
            and g3_t["g3_spawn_reaw_mean_comp_vs_spawn_dead"]["ci95_lo"] > 0.0
        ),
        "spawn_reaw_end_frust_drop_vs_stay": (
            g3_t["g3_spawn_reaw_end_frust_drop_vs_stay"]["p_holm"] < 0.01
            and g3_t["g3_spawn_reaw_end_frust_drop_vs_stay"]["mean_diff"] >= 0.04
            and g3_t["g3_spawn_reaw_end_frust_drop_vs_stay"]["ci95_lo"] > 0.0
        ),
        "trigger_full_gt_small": (
            g3_t["g3_trigger_full_gt_small"]["p_holm"] < 0.001
            and g3_t["g3_trigger_full_gt_small"]["mean_diff"] >= 0.25
            and g3_t["g3_trigger_full_gt_small"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate3"] = {
        "pass": all(g3_checks.values()),
        "checks": g3_checks,
        "tests": g3_tests,
        "exploratory": g3_expl,
    }
    summary_gates["gate3"] = {
        "trigger_full": g3_trig_f,
        "trigger_small": g3_trig_s,
        "reaw_min_dK": g3_min_dK,
        "reaw_depleted_frac": float(np.mean([r["reaw_depleted_frac"] for r in g3])),
        "jump_dF_reaw": float(np.mean([r["jump_dF_reaw"] for r in g3])),
        "jump_dF_kick": float(np.mean([r["jump_dF_kick"] for r in g3])),
        "jump_dF_kick_reaw": float(np.mean([r["jump_dF_kick_reaw"] for r in g3])),
        "jump_dF_spawn": float(np.mean([r["jump_dF_spawn"] for r in g3])),
        "jump_dF_spawn_reaw": float(np.mean([r["jump_dF_spawn_reaw"] for r in g3])),
        "jump_dG_kick": float(np.mean([r["jump_dG_kick"] for r in g3])),
        "jump_dG_spawn": float(np.mean([r["jump_dG_spawn"] for r in g3])),
        "stay_held": float(np.mean([r["stay_held"] for r in g3])),
        "stay_comp": float(np.mean([r["stay_comp"] for r in g3])),
        "stay_mean_comp": float(np.mean([r["stay_mean_comp"] for r in g3])),
        "stay_perf_rep": float(np.mean([r["stay_perf_rep"] for r in g3])),
        "stay_end_frust": float(np.mean([r["stay_end_frust"] for r in g3])),
        "stay_reaw_mean_comp": float(np.mean([r["stay_reaw_mean_comp"] for r in g3])),
        "stay_reaw_perf_rep": float(np.mean([r["stay_reaw_perf_rep"] for r in g3])),
        "stay_kick_reaw_mean_comp": float(np.mean([r["stay_kick_reaw_mean_comp"] for r in g3])),
        "stay_kick_reaw_perf_rep": float(np.mean([r["stay_kick_reaw_perf_rep"] for r in g3])),
        "spawn_dead_mean_comp": float(np.mean([r["spawn_dead_mean_comp"] for r in g3])),
        "spawn_dead_perf_rep": float(np.mean([r["spawn_dead_perf_rep"] for r in g3])),
        "spawn_reaw_held": g3_sr_held,
        "spawn_reaw_comp": g3_sr_comp,
        "spawn_reaw_hcos": g3_sr_hcos,
        "spawn_reaw_mcos": float(np.mean([r["spawn_reaw_mcos"] for r in g3])),
        "spawn_reaw_wr": g3_sr_wr,
        "spawn_reaw_collapse_rate": g3_sr_col,
        "spawn_reaw_mean_comp": float(np.mean([r["spawn_reaw_mean_comp"] for r in g3])),
        "spawn_reaw_perf_rep": float(np.mean([r["spawn_reaw_perf_rep"] for r in g3])),
        "spawn_reaw_end_frust": float(np.mean([r["spawn_reaw_end_frust"] for r in g3])),
        "cold_so32_comp": float(np.mean([r["cold_so32_comp"] for r in g3])),
        "cold_so32_mean_comp": float(np.mean([r["cold_so32_mean_comp"] for r in g3])),
        "cold_so32_perf_rep": float(np.mean([r["cold_so32_perf_rep"] for r in g3])),
    }

    # ------------------------------------------------------------------
    # GATE 4 — Odd 3-Prime Ramanujan-Cyclotomic Z_105 = 3*5*7 (11 checks)
    # ------------------------------------------------------------------
    g4 = raw["gate4"]
    g4_held = float(np.mean([r["so48_held"] for r in g4]))
    g4_comp = float(np.mean([r["so48_comp"] for r in g4]))
    g4_hcos = float(np.mean([r["so48_hcos"] for r in g4]))
    g4_wr = float(np.mean([r["so48_wr"] for r in g4]))
    g4_col = float(np.mean([r["so48_collapsed"] for r in g4]))

    g4_tests = holm_adjust([
        paired_test([r["so48_perf_rep"] for r in g4], [r["so14_perf_rep"] for r in g4], "g4_z105_so48_perf_rep_vs_so14"),
        paired_test([r["so48_mcos"] for r in g4], [r["so14_mcos"] for r in g4], "g4_z105_so48_mcos_vs_so14", lower_is_better=True),
        paired_test([r["so48_mcos"] for r in g4], [r["fixed_mcos"] for r in g4], "g4_z105_so48_mcos_vs_fixed", lower_is_better=True),
        paired_test([r["so48_hcos"] for r in g4], [r["frozen_hcos"] for r in g4], "g4_z105_so48_hcos_vs_frozen"),
        paired_test([r["so48_held"] for r in g4], [r["abelian_held"] for r in g4], "g4_z105_so48_held_vs_abelian"),
        paired_test([r["so48_comp"] for r in g4], [r["abelian_comp"] for r in g4], "g4_z105_so48_comp_vs_abelian"),
    ])
    g4_t = {t["tag"]: t for t in g4_tests}
    g4_expl = [
        paired_test([r["so48_held"] for r in g4], [r["fixed_held"] for r in g4], "g4_expl_z105_so48_held_vs_fixed"),
        paired_test([r["so48_collapsed"] for r in g4], [r["fixed_collapsed"] for r in g4], "g4_expl_z105_so48_collapse_vs_fixed", lower_is_better=True),
        paired_test([r["so48_held"] for r in g4], [r["frozen_held"] for r in g4], "g4_expl_z105_so48_held_vs_frozen"),
        paired_test([r["so48_comp"] for r in g4], [r["so14_comp"] for r in g4], "g4_expl_z105_so48_comp_vs_so14"),
    ]
    g4_checks = {
        "z105_so48_held_ge_0.96": g4_held >= 0.96,
        "z105_so48_comp_ge_0.96": g4_comp >= 0.96,
        "z105_so48_hcos_ge_0.98": g4_hcos >= 0.98,
        "z105_so48_wr_le_0.03": g4_wr <= 0.03,
        "z105_so48_collapse_le_0.07": g4_col <= 0.07,
        "z105_so48_perf_rep_vs_so14": (
            g4_t["g4_z105_so48_perf_rep_vs_so14"]["p_holm"] < 0.01
            and g4_t["g4_z105_so48_perf_rep_vs_so14"]["mean_diff"] >= 0.20
            and g4_t["g4_z105_so48_perf_rep_vs_so14"]["ci95_lo"] > 0.0
        ),
        "z105_so48_mcos_vs_so14": (
            g4_t["g4_z105_so48_mcos_vs_so14"]["p_holm"] < 0.01
            and g4_t["g4_z105_so48_mcos_vs_so14"]["mean_diff"] >= 0.06
            and g4_t["g4_z105_so48_mcos_vs_so14"]["ci95_lo"] > 0.0
        ),
        "z105_so48_mcos_vs_fixed": (
            g4_t["g4_z105_so48_mcos_vs_fixed"]["p_holm"] < 0.01
            and g4_t["g4_z105_so48_mcos_vs_fixed"]["mean_diff"] >= 0.10
            and g4_t["g4_z105_so48_mcos_vs_fixed"]["ci95_lo"] > 0.0
        ),
        "z105_so48_hcos_vs_frozen": (
            g4_t["g4_z105_so48_hcos_vs_frozen"]["p_holm"] < 0.001
            and g4_t["g4_z105_so48_hcos_vs_frozen"]["mean_diff"] >= 0.06
            and g4_t["g4_z105_so48_hcos_vs_frozen"]["ci95_lo"] > 0.0
        ),
        "z105_so48_held_vs_abelian": (
            g4_t["g4_z105_so48_held_vs_abelian"]["p_holm"] < 0.001
            and g4_t["g4_z105_so48_held_vs_abelian"]["mean_diff"] >= 0.25
            and g4_t["g4_z105_so48_held_vs_abelian"]["ci95_lo"] > 0.0
        ),
        "z105_so48_comp_vs_abelian": (
            g4_t["g4_z105_so48_comp_vs_abelian"]["p_holm"] < 0.001
            and g4_t["g4_z105_so48_comp_vs_abelian"]["mean_diff"] >= 0.60
            and g4_t["g4_z105_so48_comp_vs_abelian"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate4"] = {
        "pass": all(g4_checks.values()),
        "checks": g4_checks,
        "tests": g4_tests,
        "exploratory": g4_expl,
    }
    summary_gates["gate4"] = {
        "so48_held": g4_held,
        "so48_comp": g4_comp,
        "so48_hcos": g4_hcos,
        "so48_mcos": float(np.mean([r["so48_mcos"] for r in g4])),
        "so48_wr": g4_wr,
        "so48_collapse_rate": g4_col,
        "so48_perf_rep": float(np.mean([r["so48_perf_rep"] for r in g4])),
        "so48_multi_prime_power": float(np.mean([r["so48_multi_prime_power"] for r in g4])),
        "so14_held": float(np.mean([r["so14_held"] for r in g4])),
        "so14_comp": float(np.mean([r["so14_comp"] for r in g4])),
        "so14_mcos": float(np.mean([r["so14_mcos"] for r in g4])),
        "so14_perf_rep": float(np.mean([r["so14_perf_rep"] for r in g4])),
        "fixed_held": float(np.mean([r["fixed_held"] for r in g4])),
        "fixed_mcos": float(np.mean([r["fixed_mcos"] for r in g4])),
        "fixed_collapse_rate": float(np.mean([r["fixed_collapsed"] for r in g4])),
        "frozen_held": float(np.mean([r["frozen_held"] for r in g4])),
        "frozen_hcos": float(np.mean([r["frozen_hcos"] for r in g4])),
        "abelian_held": float(np.mean([r["abelian_held"] for r in g4])),
        "abelian_comp": float(np.mean([r["abelian_comp"] for r in g4])),
    }

    # ------------------------------------------------------------------
    # GATE 5 — Shattering the Direct-Sum beta=12 Horizon on Z_210 = 2*3*5*7 (13 checks)
    # ------------------------------------------------------------------
    g5 = raw["gate5"]
    g5_held = float(np.mean([r["so48_held"] for r in g5]))
    g5_comp = float(np.mean([r["so48_comp"] for r in g5]))
    g5_hcos = float(np.mean([r["so48_hcos"] for r in g5]))
    g5_mcos = float(np.mean([r["so48_mcos"] for r in g5]))
    g5_wr = float(np.mean([r["so48_wr"] for r in g5]))
    g5_col = float(np.mean([r["so48_collapsed"] for r in g5]))

    g5_tests = holm_adjust([
        paired_test([r["so48_perf_rep"] for r in g5], [r["so14_perf_rep"] for r in g5], "g5_z210_so48_perf_rep_vs_so14"),
        paired_test([r["so48_comp"] for r in g5], [r["so14_comp"] for r in g5], "g5_z210_so48_comp_vs_so14"),
        paired_test([r["so48_mcos"] for r in g5], [r["so14_mcos"] for r in g5], "g5_z210_so48_mcos_vs_so14", lower_is_better=True),
        paired_test([r["so48_held"] for r in g5], [r["fixed_held"] for r in g5], "g5_z210_so48_held_vs_fixed"),
        paired_test([r["so48_mcos"] for r in g5], [r["fixed_mcos"] for r in g5], "g5_z210_so48_mcos_vs_fixed", lower_is_better=True),
        paired_test([r["so48_hcos"] for r in g5], [r["frozen_hcos"] for r in g5], "g5_z210_so48_hcos_vs_frozen"),
        paired_test([r["so48_comp"] for r in g5], [r["abelian_comp"] for r in g5], "g5_z210_so48_comp_vs_abelian"),
    ])
    g5_t = {t["tag"]: t for t in g5_tests}
    g5_expl = [
        paired_test([r["so48_collapsed"] for r in g5], [r["fixed_collapsed"] for r in g5], "g5_expl_z210_so48_collapse_vs_fixed", lower_is_better=True),
        paired_test([r["so48_held"] for r in g5], [r["so14_held"] for r in g5], "g5_expl_z210_so48_held_vs_so14"),
        paired_test([r["so48_held"] for r in g5], [r["abelian_held"] for r in g5], "g5_expl_z210_so48_held_vs_abelian"),
        paired_test([r["so48_held"] for r in g5], [r["frozen_held"] for r in g5], "g5_expl_z210_so48_held_vs_frozen"),
    ]
    g5_checks = {
        "z210_so48_held_ge_0.96": g5_held >= 0.96,
        "z210_so48_comp_ge_0.96": g5_comp >= 0.96,
        "z210_so48_hcos_ge_0.98": g5_hcos >= 0.98,
        "z210_so48_mcos_le_0.55": g5_mcos <= 0.55,
        "z210_so48_wr_le_0.03": g5_wr <= 0.03,
        "z210_so48_collapse_le_0.07": g5_col <= 0.07,
        "z210_so48_perf_rep_vs_so14": (
            g5_t["g5_z210_so48_perf_rep_vs_so14"]["p_holm"] < 0.001
            and g5_t["g5_z210_so48_perf_rep_vs_so14"]["mean_diff"] >= 0.40
            and g5_t["g5_z210_so48_perf_rep_vs_so14"]["ci95_lo"] > 0.0
        ),
        "z210_so48_comp_vs_so14": (
            g5_t["g5_z210_so48_comp_vs_so14"]["p_holm"] < 0.01
            and g5_t["g5_z210_so48_comp_vs_so14"]["mean_diff"] >= 0.10
            and g5_t["g5_z210_so48_comp_vs_so14"]["ci95_lo"] > 0.0
        ),
        "z210_so48_mcos_vs_so14": (
            g5_t["g5_z210_so48_mcos_vs_so14"]["p_holm"] < 0.001
            and g5_t["g5_z210_so48_mcos_vs_so14"]["mean_diff"] >= 0.10
            and g5_t["g5_z210_so48_mcos_vs_so14"]["ci95_lo"] > 0.0
        ),
        "z210_so48_held_vs_fixed": (
            g5_t["g5_z210_so48_held_vs_fixed"]["p_holm"] < 0.05
            and g5_t["g5_z210_so48_held_vs_fixed"]["mean_diff"] >= 0.15
            and g5_t["g5_z210_so48_held_vs_fixed"]["ci95_lo"] > 0.0
        ),
        "z210_so48_mcos_vs_fixed": (
            g5_t["g5_z210_so48_mcos_vs_fixed"]["p_holm"] < 0.001
            and g5_t["g5_z210_so48_mcos_vs_fixed"]["mean_diff"] >= 0.15
            and g5_t["g5_z210_so48_mcos_vs_fixed"]["ci95_lo"] > 0.0
        ),
        "z210_so48_hcos_vs_frozen": (
            g5_t["g5_z210_so48_hcos_vs_frozen"]["p_holm"] < 0.001
            and g5_t["g5_z210_so48_hcos_vs_frozen"]["mean_diff"] >= 0.04
            and g5_t["g5_z210_so48_hcos_vs_frozen"]["ci95_lo"] > 0.0
        ),
        "z210_so48_comp_vs_abelian": (
            g5_t["g5_z210_so48_comp_vs_abelian"]["p_holm"] < 0.001
            and g5_t["g5_z210_so48_comp_vs_abelian"]["mean_diff"] >= 0.70
            and g5_t["g5_z210_so48_comp_vs_abelian"]["ci95_lo"] > 0.0
        ),
    }
    gates_out["gate5"] = {
        "pass": all(g5_checks.values()),
        "checks": g5_checks,
        "tests": g5_tests,
        "exploratory": g5_expl,
    }
    summary_gates["gate5"] = {
        "so48_held": g5_held,
        "so48_comp": g5_comp,
        "so48_hcos": g5_hcos,
        "so48_mcos": g5_mcos,
        "so48_wr": g5_wr,
        "so48_collapse_rate": g5_col,
        "so48_perf_rep": float(np.mean([r["so48_perf_rep"] for r in g5])),
        "so48_multi_prime_power": float(np.mean([r["so48_multi_prime_power"] for r in g5])),
        "so14_held": float(np.mean([r["so14_held"] for r in g5])),
        "so14_comp": float(np.mean([r["so14_comp"] for r in g5])),
        "so14_mcos": float(np.mean([r["so14_mcos"] for r in g5])),
        "so14_perf_rep": float(np.mean([r["so14_perf_rep"] for r in g5])),
        "fixed_held": float(np.mean([r["fixed_held"] for r in g5])),
        "fixed_mcos": float(np.mean([r["fixed_mcos"] for r in g5])),
        "fixed_collapse_rate": float(np.mean([r["fixed_collapsed"] for r in g5])),
        "frozen_held": float(np.mean([r["frozen_held"] for r in g5])),
        "frozen_hcos": float(np.mean([r["frozen_hcos"] for r in g5])),
        "abelian_held": float(np.mean([r["abelian_held"] for r in g5])),
        "abelian_comp": float(np.mean([r["abelian_comp"] for r in g5])),
    }

    all_checks = [v for g in gates_out.values() for v in g["checks"].values()]
    n_pass = int(sum(1 for v in all_checks if v))
    n_tot = int(len(all_checks))
    n_gpass = int(sum(1 for g in gates_out.values() if g["pass"]))
    n_gtot = int(len(gates_out))
    overall = bool(all(g["pass"] for g in gates_out.values()))

    verdict = {
        "experiment": "R-X15",
        "overall_pass": overall,
        "n_gates_passed": n_gpass,
        "n_gates_total": n_gtot,
        "n_checks_passed": n_pass,
        "n_checks_total": n_tot,
        "gates": gates_out,
    }
    summary = {
        "experiment": "R-X15",
        "overall_pass": overall,
        "n_gates_passed": n_gpass,
        "n_gates_total": n_gtot,
        "n_checks_passed": n_pass,
        "n_checks_total": n_tot,
        "gate_pass_map": {k: bool(v["pass"]) for k, v in gates_out.items()},
        "gates": summary_gates,
    }
    return verdict, summary
