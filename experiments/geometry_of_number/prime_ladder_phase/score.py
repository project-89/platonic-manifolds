"""Minimal, degenerate-safe statistical inference and pre-registered 5-gate evaluator for R-X14."""
import hashlib
import math
from typing import Dict, List, Optional, Sequence
import numpy as np
from scipy.stats import binomtest, wilcoxon

COLLAPSE_MAX_COS_THRESHOLD: float = 0.95


def _det_seed(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def is_collapsed(max_cos: float) -> float:
    return 1.0 if float(max_cos) >= COLLAPSE_MAX_COS_THRESHOLD else 0.0


def paired_inference(
    x: Sequence[float],
    y: Sequence[float],
    name: str,
    higher_is_better: bool = True,
    n_boot: int = 10000,
    strata: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Finite-sample exact paired inference (zero symmetry/normality assumption, degenerate-safe).

    Primary p-value: exact one-sided binomial sign test on non-zero paired differences (|d| > 1e-14),
    H_0: P(d_i > 0 | d_i != 0) <= 0.5 (which reduces identically to the exact one-sided McNemar test
    when x, y are paired binary indicators such as collapse events).
    Companion effect size: mean/median paired gain + deterministic 95% percentile bootstrap CI
    (stratified within fixed strata when `strata` is provided) + one-sided Wilcoxon signed-rank p-value.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or len(xa) == 0:
        raise ValueError(f"Invalid paired arrays for {name}: {xa.shape} vs {ya.shape}")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError(f"Non-finite values in paired comparison {name}")

    d = (xa - ya) if higher_is_better else (ya - xa)
    n = len(d)
    mean_d = float(np.mean(d))
    med_d = float(np.median(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0

    nz = d[np.abs(d) > 1e-14]
    n_nz = int(len(nz))
    n_win = int(np.sum(nz > 0.0))
    n_loss = int(np.sum(nz < 0.0))
    n_tie = int(n - n_nz)

    if n_nz == 0:
        p_sign = 1.0
        p_wilcoxon = 1.0
    else:
        p_sign = float(binomtest(n_win, n_nz, p=0.5, alternative="greater").pvalue)
        if n_loss == 0 and n_win > 0:
            p_wilcoxon = float(0.5 ** n_nz)
        elif n_win == 0 and n_loss > 0:
            p_wilcoxon = 1.0
        else:
            p_wilcoxon = float(wilcoxon(nz, alternative="greater", zero_method="wilcox").pvalue)

    rng = np.random.default_rng(_det_seed(name))
    if strata is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = np.mean(d[idx], axis=1)
    else:
        st_arr = np.asarray(strata, dtype=np.int64)
        if st_arr.shape != (n,):
            raise ValueError(f"Strata shape mismatch for {name}: {st_arr.shape} vs ({n},)")
        boot_sums = np.zeros(n_boot, dtype=np.float64)
        for s_val in sorted(set(int(v) for v in st_arr)):
            pos = np.where(st_arr == s_val)[0]
            sub_idx = rng.integers(0, len(pos), size=(n_boot, len(pos)))
            boot_sums += np.sum(d[pos[sub_idx]], axis=1)
        boot_means = boot_sums / float(n)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])

    return {
        "name": name,
        "n": n,
        "n_win": n_win,
        "n_loss": n_loss,
        "n_tie": n_tie,
        "mean_x": float(np.mean(xa)),
        "mean_y": float(np.mean(ya)),
        "mean_diff": mean_d,
        "median_diff": med_d,
        "std_diff": std_d,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_sign": p_sign,
        "p_wilcoxon": p_wilcoxon,
    }


def apply_holm(results: List[Dict[str, float]], p_key: str = "p_sign") -> List[Dict[str, float]]:
    m = len(results)
    if m == 0:
        return results
    order = sorted(range(m), key=lambda i: results[i][p_key])
    running_max = 0.0
    adjusted = [0.0] * m
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * results[idx][p_key])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    out = []
    for i, r in enumerate(results):
        row = dict(r)
        row["p_holm"] = float(adjusted[i])
        out.append(row)
    return out


def _check_finite_rows(rows: List[Dict], tag: str) -> None:
    for i, row in enumerate(rows):
        for k, v in row.items():
            if isinstance(v, (int, float)) and not math.isfinite(float(v)):
                raise ValueError(f"Non-finite scalar in {tag}[{i}].{k}: {v}")


def evaluate_all_gates(raw: Dict) -> Dict:
    """Recompute every pre-registered R-X14 gate, Holm p-value, and summary directly from raw rows."""
    for key in (
        "gate1_z70",
        "gate1_z66",
        "gate1_adelic",
        "gate2_z30_tail",
        "gate3_ladder_z30",
        "gate3_ladder_z42",
        "gate3_ladder_z66",
        "gate3_ladder_z70",
        "gate4_phase_z42",
        "gate4_phase_z70",
        "gate5_adelic_tail",
    ):
        if key not in raw or not isinstance(raw[key], list) or len(raw[key]) == 0:
            raise ValueError(f"Missing or empty raw rows for {key}")
        _check_finite_rows(raw[key], key)

    # -------------------------------------------------------------------------
    # GATE 1: High-Dim Compact (Z_70 SO(12), Z_66 SO(14)) & Adelic First Laws
    # -------------------------------------------------------------------------
    g1_70 = raw["gate1_z70"]
    g1_66 = raw["gate1_z66"]
    g1_ad = raw["gate1_adelic"]
    g1_checks = {
        "z70_zero_work": all(r["work_total"] == 0.0 for r in g1_70),
        "z70_monotone_all_t": all(r["min_dF_all"] >= -1e-6 for r in g1_70),
        "z70_K_pos": all(r["K_min"] > 0.0 for r in g1_70),
        "z70_ortho": all(r["ortho_err"] <= 1e-11 for r in g1_70),
        "z70_det": all(r["det_err"] <= 1e-11 for r in g1_70),
        "z70_norm": all(r["norm_err"] <= 1e-12 for r in g1_70),
        "z70_work_balance": all(r["balance_err"] <= 1e-2 for r in g1_70),
        "z70_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_70),
        "z70_rk2_refine": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1_70),

        "z66_zero_work": all(r["work_total"] == 0.0 for r in g1_66),
        "z66_monotone_all_t": all(r["min_dF_all"] >= -1e-6 for r in g1_66),
        "z66_K_pos": all(r["K_min"] > 0.0 for r in g1_66),
        "z66_ortho": all(r["ortho_err"] <= 1e-11 for r in g1_66),
        "z66_det": all(r["det_err"] <= 1e-11 for r in g1_66),
        "z66_norm": all(r["norm_err"] <= 1e-12 for r in g1_66),
        "z66_work_balance": all(r["balance_err"] <= 1e-2 for r in g1_66),
        "z66_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_66),
        "z66_rk2_refine": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1_66),

        "adelic_post_cool_monotone": all(r["min_dF_post_cool"] >= -1e-6 for r in g1_ad),
        "adelic_K_pos": all(r["K_min"] > 0.0 for r in g1_ad),
        "adelic_compact_invariants": all(
            r["ortho_err"] <= 1e-11 and r["det_err"] <= 1e-11 and r["norm_err"] <= 1e-12 for r in g1_ad
        ),
        "adelic_sl2_det": all(r["sl2_det_err"] <= 1e-12 for r in g1_ad),
        "adelic_lam_unclipped": all(r["max_abs_lam"] < 3.0 for r in g1_ad),
        "adelic_work_balance": all(r["balance_err"] <= 1e-2 for r in g1_ad),
        "adelic_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_ad),
        "adelic_rk2_refine": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1_ad),
    }
    g1_pass = all(g1_checks.values())

    # -------------------------------------------------------------------------
    # GATE 2: Tail-Powered High-Degree Z_30 Closure (n = 48 fresh worlds)
    # -------------------------------------------------------------------------
    g2 = raw["gate2_z30_tail"]
    g2_col_live = [is_collapsed(r["live_eq_max_cos"]) for r in g2]
    g2_col_fix = [is_collapsed(r["fixed_gd05_max_cos"]) for r in g2]
    g2_tests = apply_holm([
        paired_inference([r["live_eq_held"] for r in g2], [r["fixed_gd05_held"] for r in g2], "g2_z30_held_vs_fixed_gd05"),
        paired_inference([r["live_eq_max_cos"] for r in g2], [r["fixed_gd05_max_cos"] for r in g2], "g2_z30_mcos_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_held_cos"] for r in g2], [r["frozen_k_eq_held_cos"] for r in g2], "g2_z30_cos_vs_frozen_k"),
        paired_inference([r["live_eq_held"] for r in g2], [r["abelian_so2_eq_held"] for r in g2], "g2_z30_held_vs_abelian"),
    ])
    g2_tmap = {t["name"]: t for t in g2_tests}
    g2_expl = [
        paired_inference(g2_col_live, g2_col_fix, "g2_expl_z30_collapse_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_wr"] for r in g2], [r["fixed_gd05_wr"] for r in g2], "g2_expl_z30_wr_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g2], [r["frozen_k_eq_held"] for r in g2], "g2_expl_z30_held_vs_frozen_k"),
    ]
    g2_checks = {
        "z30_held_ge_0.92": float(np.mean([r["live_eq_held"] for r in g2])) >= 0.92,
        "z30_comp_ge_0.92": float(np.mean([r["live_eq_comp"] for r in g2])) >= 0.92,
        "z30_held_cos_ge_0.97": float(np.mean([r["live_eq_held_cos"] for r in g2])) >= 0.97,
        "z30_wr_le_0.08": float(np.mean([r["live_eq_wr"] for r in g2])) <= 0.08,
        "z30_collapse_rate_le_0.04": float(np.mean(g2_col_live)) <= 0.04,
        "held_vs_fixed_gd05": g2_tmap["g2_z30_held_vs_fixed_gd05"]["p_holm"] < 0.05 and g2_tmap["g2_z30_held_vs_fixed_gd05"]["mean_diff"] >= 0.05 and g2_tmap["g2_z30_held_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "mcos_vs_fixed_gd05": g2_tmap["g2_z30_mcos_vs_fixed_gd05"]["p_holm"] < 0.01 and g2_tmap["g2_z30_mcos_vs_fixed_gd05"]["mean_diff"] >= 0.03 and g2_tmap["g2_z30_mcos_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "cos_vs_frozen_k": g2_tmap["g2_z30_cos_vs_frozen_k"]["p_holm"] < 0.01 and g2_tmap["g2_z30_cos_vs_frozen_k"]["mean_diff"] >= 0.04 and g2_tmap["g2_z30_cos_vs_frozen_k"]["ci95_lo"] > 0.0,
        "held_vs_abelian": g2_tmap["g2_z30_held_vs_abelian"]["p_holm"] < 0.01 and g2_tmap["g2_z30_held_vs_abelian"]["mean_diff"] >= 0.20 and g2_tmap["g2_z30_held_vs_abelian"]["ci95_lo"] > 0.0,
    }
    g2_pass = all(g2_checks.values())

    # -------------------------------------------------------------------------
    # GATE 3: 4-Modulus Universal Composite Ladder (Z_30, Z_42, Z_66, Z_70; n = 64)
    # -------------------------------------------------------------------------
    g3_z30 = raw["gate3_ladder_z30"]
    g3_z42 = raw["gate3_ladder_z42"]
    g3_z66 = raw["gate3_ladder_z66"]
    g3_z70 = raw["gate3_ladder_z70"]
    g3_pool = g3_z30 + g3_z42 + g3_z66 + g3_z70
    g3_strata = [0] * len(g3_z30) + [1] * len(g3_z42) + [2] * len(g3_z66) + [3] * len(g3_z70)
    g3_pool_col_live = [is_collapsed(r["live_eq_max_cos"]) for r in g3_pool]
    g3_pool_col_fix = [is_collapsed(r["fixed_gd05_max_cos"]) for r in g3_pool]

    g3_tests = apply_holm([
        paired_inference([r["live_eq_held"] for r in g3_pool], [r["fixed_gd05_held"] for r in g3_pool], "g3_pool_held_vs_fixed_gd05", strata=g3_strata),
        paired_inference([r["live_eq_max_cos"] for r in g3_pool], [r["fixed_gd05_max_cos"] for r in g3_pool], "g3_pool_mcos_vs_fixed_gd05", higher_is_better=False, strata=g3_strata),
        paired_inference(g3_pool_col_live, g3_pool_col_fix, "g3_pool_collapse_vs_fixed_gd05", higher_is_better=False, strata=g3_strata),
        paired_inference([r["live_eq_held_cos"] for r in g3_pool], [r["frozen_k_eq_held_cos"] for r in g3_pool], "g3_pool_cos_vs_frozen_k", strata=g3_strata),
        paired_inference([r["live_eq_held"] for r in g3_pool], [r["abelian_so2_eq_held"] for r in g3_pool], "g3_pool_held_vs_abelian", strata=g3_strata),
        paired_inference([r["live_eq_held"] for r in g3_pool], [r["live_nematic_held"] for r in g3_pool], "g3_pool_held_vs_nematic", strata=g3_strata),
        paired_inference([r["live_eq_held"] for r in g3_z42], [r["fixed_gd05_held"] for r in g3_z42], "g3_z42_held_vs_fixed_gd05"),
        paired_inference([r["live_eq_max_cos"] for r in g3_z42], [r["fixed_gd05_max_cos"] for r in g3_z42], "g3_z42_mcos_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g3_z66], [r["fixed_gd05_held"] for r in g3_z66], "g3_z66_held_vs_fixed_gd05"),
        paired_inference([r["live_eq_max_cos"] for r in g3_z66], [r["fixed_gd05_max_cos"] for r in g3_z66], "g3_z66_mcos_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g3_z70], [r["fixed_gd05_held"] for r in g3_z70], "g3_z70_held_vs_fixed_gd05"),
        paired_inference([r["live_eq_max_cos"] for r in g3_z70], [r["fixed_gd05_max_cos"] for r in g3_z70], "g3_z70_mcos_vs_fixed_gd05", higher_is_better=False),
    ])
    g3_tmap = {t["name"]: t for t in g3_tests}
    g3_expl = [
        paired_inference([r["live_eq_held"] for r in g3_z30], [r["fixed_gd05_held"] for r in g3_z30], "g3_expl_z30_held_vs_fixed_gd05"),
        paired_inference([r["live_eq_max_cos"] for r in g3_z30], [r["fixed_gd05_max_cos"] for r in g3_z30], "g3_expl_z30_mcos_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g3_pool], [r["frozen_k_eq_held"] for r in g3_pool], "g3_expl_pool_held_vs_frozen_k", strata=g3_strata),
        paired_inference([r["live_eq_wr"] for r in g3_pool], [r["fixed_gd05_wr"] for r in g3_pool], "g3_expl_pool_wr_vs_fixed_gd05", higher_is_better=False, strata=g3_strata),
    ]
    g3_checks = {
        "z30_held_ge_0.90": float(np.mean([r["live_eq_held"] for r in g3_z30])) >= 0.90,
        "z30_comp_ge_0.90": float(np.mean([r["live_eq_comp"] for r in g3_z30])) >= 0.90,
        "z30_held_cos_ge_0.96": float(np.mean([r["live_eq_held_cos"] for r in g3_z30])) >= 0.96,
        "z30_wr_le_0.10": float(np.mean([r["live_eq_wr"] for r in g3_z30])) <= 0.10,
        "z42_held_ge_0.90": float(np.mean([r["live_eq_held"] for r in g3_z42])) >= 0.90,
        "z42_comp_ge_0.90": float(np.mean([r["live_eq_comp"] for r in g3_z42])) >= 0.90,
        "z42_held_cos_ge_0.96": float(np.mean([r["live_eq_held_cos"] for r in g3_z42])) >= 0.96,
        "z42_wr_le_0.10": float(np.mean([r["live_eq_wr"] for r in g3_z42])) <= 0.10,
        "z66_held_ge_0.90": float(np.mean([r["live_eq_held"] for r in g3_z66])) >= 0.90,
        "z66_comp_ge_0.90": float(np.mean([r["live_eq_comp"] for r in g3_z66])) >= 0.90,
        "z66_held_cos_ge_0.96": float(np.mean([r["live_eq_held_cos"] for r in g3_z66])) >= 0.96,
        "z66_wr_le_0.10": float(np.mean([r["live_eq_wr"] for r in g3_z66])) <= 0.10,
        "z70_held_ge_0.90": float(np.mean([r["live_eq_held"] for r in g3_z70])) >= 0.90,
        "z70_comp_ge_0.90": float(np.mean([r["live_eq_comp"] for r in g3_z70])) >= 0.90,
        "z70_held_cos_ge_0.96": float(np.mean([r["live_eq_held_cos"] for r in g3_z70])) >= 0.96,
        "z70_wr_le_0.10": float(np.mean([r["live_eq_wr"] for r in g3_z70])) <= 0.10,
        "ladder_collapse_rate_le_0.04": float(np.mean(g3_pool_col_live)) <= 0.04,
        "pool_held_vs_fixed_gd05": g3_tmap["g3_pool_held_vs_fixed_gd05"]["p_holm"] < 0.001 and g3_tmap["g3_pool_held_vs_fixed_gd05"]["mean_diff"] >= 0.30 and g3_tmap["g3_pool_held_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "pool_mcos_vs_fixed_gd05": g3_tmap["g3_pool_mcos_vs_fixed_gd05"]["p_holm"] < 0.001 and g3_tmap["g3_pool_mcos_vs_fixed_gd05"]["mean_diff"] >= 0.25 and g3_tmap["g3_pool_mcos_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "pool_collapse_vs_fixed_gd05": g3_tmap["g3_pool_collapse_vs_fixed_gd05"]["p_holm"] < 0.001 and g3_tmap["g3_pool_collapse_vs_fixed_gd05"]["mean_diff"] >= 0.35 and g3_tmap["g3_pool_collapse_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "pool_cos_vs_frozen_k": g3_tmap["g3_pool_cos_vs_frozen_k"]["p_holm"] < 0.001 and g3_tmap["g3_pool_cos_vs_frozen_k"]["mean_diff"] >= 0.04 and g3_tmap["g3_pool_cos_vs_frozen_k"]["ci95_lo"] > 0.0,
        "pool_held_vs_abelian": g3_tmap["g3_pool_held_vs_abelian"]["p_holm"] < 0.001 and g3_tmap["g3_pool_held_vs_abelian"]["mean_diff"] >= 0.25 and g3_tmap["g3_pool_held_vs_abelian"]["ci95_lo"] > 0.0,
        "pool_held_vs_nematic": g3_tmap["g3_pool_held_vs_nematic"]["p_holm"] < 0.001 and g3_tmap["g3_pool_held_vs_nematic"]["mean_diff"] >= 0.35 and g3_tmap["g3_pool_held_vs_nematic"]["ci95_lo"] > 0.0,
        "z42_held_vs_fixed_gd05": g3_tmap["g3_z42_held_vs_fixed_gd05"]["p_holm"] < 0.05 and g3_tmap["g3_z42_held_vs_fixed_gd05"]["mean_diff"] >= 0.25 and g3_tmap["g3_z42_held_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z42_mcos_vs_fixed_gd05": g3_tmap["g3_z42_mcos_vs_fixed_gd05"]["p_holm"] < 0.01 and g3_tmap["g3_z42_mcos_vs_fixed_gd05"]["mean_diff"] >= 0.20 and g3_tmap["g3_z42_mcos_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z66_held_vs_fixed_gd05": g3_tmap["g3_z66_held_vs_fixed_gd05"]["p_holm"] < 0.05 and g3_tmap["g3_z66_held_vs_fixed_gd05"]["mean_diff"] >= 0.25 and g3_tmap["g3_z66_held_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z66_mcos_vs_fixed_gd05": g3_tmap["g3_z66_mcos_vs_fixed_gd05"]["p_holm"] < 0.01 and g3_tmap["g3_z66_mcos_vs_fixed_gd05"]["mean_diff"] >= 0.20 and g3_tmap["g3_z66_mcos_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z70_held_vs_fixed_gd05": g3_tmap["g3_z70_held_vs_fixed_gd05"]["p_holm"] < 0.05 and g3_tmap["g3_z70_held_vs_fixed_gd05"]["mean_diff"] >= 0.25 and g3_tmap["g3_z70_held_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z70_mcos_vs_fixed_gd05": g3_tmap["g3_z70_mcos_vs_fixed_gd05"]["p_holm"] < 0.01 and g3_tmap["g3_z70_mcos_vs_fixed_gd05"]["mean_diff"] >= 0.20 and g3_tmap["g3_z70_mcos_vs_fixed_gd05"]["ci95_lo"] > 0.0,
    }
    g3_pass = all(g3_checks.values())

    # -------------------------------------------------------------------------
    # GATE 4: Empirical alpha-Phase Diagram on Z_42 & Z_70 (n = 24)
    # -------------------------------------------------------------------------
    g4_42 = raw["gate4_phase_z42"]
    g4_70 = raw["gate4_phase_z70"]
    g4_pool = g4_42 + g4_70
    g4_strata = [0] * len(g4_42) + [1] * len(g4_70)

    g4_col_42_a25 = [is_collapsed(r["a025_max_cos"]) for r in g4_42]
    g4_col_42_a45 = [is_collapsed(r["a045_max_cos"]) for r in g4_42]
    g4_col_70_a25 = [is_collapsed(r["a025_max_cos"]) for r in g4_70]
    g4_col_70_a45 = [is_collapsed(r["a045_max_cos"]) for r in g4_70]
    g4_col_pool_a03 = [is_collapsed(r["a003_max_cos"]) for r in g4_pool]
    g4_col_pool_a25 = [is_collapsed(r["a025_max_cos"]) for r in g4_pool]

    g4_tests = apply_holm([
        paired_inference([r["a025_held"] for r in g4_pool], [r["a003_held"] for r in g4_pool], "g4_pool_a25_held_vs_a03", strata=g4_strata),
        paired_inference([r["a045_held"] for r in g4_pool], [r["a003_held"] for r in g4_pool], "g4_pool_a45_held_vs_a03", strata=g4_strata),
        paired_inference([r["a025_max_cos"] for r in g4_pool], [r["a003_max_cos"] for r in g4_pool], "g4_pool_a25_mcos_vs_a03", higher_is_better=False, strata=g4_strata),
        paired_inference([r["a045_max_cos"] for r in g4_pool], [r["a003_max_cos"] for r in g4_pool], "g4_pool_a45_mcos_vs_a03", higher_is_better=False, strata=g4_strata),
        paired_inference(g4_col_pool_a25, g4_col_pool_a03, "g4_pool_a25_collapse_vs_a03", higher_is_better=False, strata=g4_strata),
        paired_inference([r["a045_max_cos"] for r in g4_pool], [r["a008_max_cos"] for r in g4_pool], "g4_pool_a45_mcos_vs_a08", higher_is_better=False, strata=g4_strata),
        paired_inference([r["a045_wr"] for r in g4_pool], [r["a008_wr"] for r in g4_pool], "g4_pool_a45_wr_vs_a08", higher_is_better=False, strata=g4_strata),
    ])
    g4_tmap = {t["name"]: t for t in g4_tests}
    g4_expl = [
        paired_inference([r["a045_held"] for r in g4_pool], [r["a025_held"] for r in g4_pool], "g4_expl_a45_held_vs_a25", strata=g4_strata),
        paired_inference([r["a045_max_cos"] for r in g4_pool], [r["a025_max_cos"] for r in g4_pool], "g4_expl_a45_mcos_vs_a25", higher_is_better=False, strata=g4_strata),
        paired_inference([r["a045_wr"] for r in g4_pool], [r["a025_wr"] for r in g4_pool], "g4_expl_a45_wr_vs_a25", higher_is_better=False, strata=g4_strata),
        paired_inference([r["a025_max_cos"] for r in g4_pool], [r["a015_max_cos"] for r in g4_pool], "g4_expl_a25_mcos_vs_a15", higher_is_better=False, strata=g4_strata),
    ]
    g4_checks = {
        "z42_a25_held_ge_0.92": float(np.mean([r["a025_held"] for r in g4_42])) >= 0.92,
        "z42_a45_held_ge_0.92": float(np.mean([r["a045_held"] for r in g4_42])) >= 0.92,
        "z70_a25_held_ge_0.92": float(np.mean([r["a025_held"] for r in g4_70])) >= 0.92,
        "z70_a45_held_ge_0.92": float(np.mean([r["a045_held"] for r in g4_70])) >= 0.92,
        "z42_a25_collapse_le_0.10": float(np.mean(g4_col_42_a25)) <= 0.10,
        "z42_a45_collapse_le_0.10": float(np.mean(g4_col_42_a45)) <= 0.10,
        "z70_a25_collapse_le_0.10": float(np.mean(g4_col_70_a25)) <= 0.10,
        "z70_a45_collapse_le_0.10": float(np.mean(g4_col_70_a45)) <= 0.10,
        "pool_a25_held_vs_a03": g4_tmap["g4_pool_a25_held_vs_a03"]["p_holm"] < 0.01 and g4_tmap["g4_pool_a25_held_vs_a03"]["mean_diff"] >= 0.20 and g4_tmap["g4_pool_a25_held_vs_a03"]["ci95_lo"] > 0.0,
        "pool_a45_held_vs_a03": g4_tmap["g4_pool_a45_held_vs_a03"]["p_holm"] < 0.01 and g4_tmap["g4_pool_a45_held_vs_a03"]["mean_diff"] >= 0.20 and g4_tmap["g4_pool_a45_held_vs_a03"]["ci95_lo"] > 0.0,
        "pool_a25_mcos_vs_a03": g4_tmap["g4_pool_a25_mcos_vs_a03"]["p_holm"] < 0.001 and g4_tmap["g4_pool_a25_mcos_vs_a03"]["mean_diff"] >= 0.25 and g4_tmap["g4_pool_a25_mcos_vs_a03"]["ci95_lo"] > 0.0,
        "pool_a45_mcos_vs_a03": g4_tmap["g4_pool_a45_mcos_vs_a03"]["p_holm"] < 0.001 and g4_tmap["g4_pool_a45_mcos_vs_a03"]["mean_diff"] >= 0.25 and g4_tmap["g4_pool_a45_mcos_vs_a03"]["ci95_lo"] > 0.0,
        "pool_a25_collapse_vs_a03": g4_tmap["g4_pool_a25_collapse_vs_a03"]["p_holm"] < 0.01 and g4_tmap["g4_pool_a25_collapse_vs_a03"]["mean_diff"] >= 0.30 and g4_tmap["g4_pool_a25_collapse_vs_a03"]["ci95_lo"] > 0.0,
        "pool_a45_mcos_vs_a08": g4_tmap["g4_pool_a45_mcos_vs_a08"]["p_holm"] < 0.001 and g4_tmap["g4_pool_a45_mcos_vs_a08"]["mean_diff"] >= 0.06 and g4_tmap["g4_pool_a45_mcos_vs_a08"]["ci95_lo"] > 0.0,
        "pool_a45_wr_vs_a08": g4_tmap["g4_pool_a45_wr_vs_a08"]["p_holm"] < 0.001 and g4_tmap["g4_pool_a45_wr_vs_a08"]["mean_diff"] >= 0.01 and g4_tmap["g4_pool_a45_wr_vs_a08"]["ci95_lo"] > 0.0,
    }
    g4_pass = all(g4_checks.values())

    # -------------------------------------------------------------------------
    # GATE 5: Tail-Powered Coupled Adelic Closure & Cross-Place Rescue (n = 48)
    # -------------------------------------------------------------------------
    g5 = raw["gate5_adelic_tail"]
    g5_col_live = [is_collapsed(r["live_max_cos"]) for r in g5]
    g5_col_rx12 = [is_collapsed(r["rx12_max_cos"]) for r in g5]

    g5_tests = apply_holm([
        paired_inference([r["live_fin_held"] for r in g5], [r["rx12_fin_held"] for r in g5], "g5_fin_held_vs_rx12_anneal"),
        paired_inference([r["live_max_cos"] for r in g5], [r["rx12_max_cos"] for r in g5], "g5_mcos_vs_rx12_anneal", higher_is_better=False),
        paired_inference(g5_col_live, g5_col_rx12, "g5_fin_collapse_vs_rx12_anneal", higher_is_better=False),
        paired_inference([r["live_arch_held"] for r in g5], [r["decoupled_arch_held"] for r in g5], "g5_arch_held_vs_decoupled"),
        paired_inference([r["live_arch_held"] for r in g5], [r["frozen_arch_held"] for r in g5], "g5_arch_held_vs_frozen"),
        paired_inference([r["live_fin_cos"] for r in g5], [r["frozen_fin_cos"] for r in g5], "g5_fin_cos_vs_frozen"),
    ])
    g5_tmap = {t["name"]: t for t in g5_tests}
    g5_expl = [
        paired_inference([r["live_fin_held"] for r in g5], [r["frozen_fin_held"] for r in g5], "g5_expl_fin_held_vs_frozen"),
        paired_inference([r["live_fin_held"] for r in g5], [r["decoupled_fin_held"] for r in g5], "g5_expl_fin_held_vs_decoupled"),
        paired_inference([r["live_arch_held"] for r in g5], [r["rx12_arch_held"] for r in g5], "g5_expl_arch_held_vs_rx12"),
        paired_inference([r["live_w_sh"] for r in g5], [r["decoupled_w_sh"] for r in g5], "g5_expl_w_sh_vs_decoupled", higher_is_better=False),
    ]
    g5_checks = {
        "arch_held_ge_0.88": float(np.mean([r["live_arch_held"] for r in g5])) >= 0.88,
        "ord_ge_0.96": float(np.mean([r["live_ord"] for r in g5])) >= 0.96,
        "lam_err_le_0.22": float(np.mean([r["live_lam_err"] for r in g5])) <= 0.22,
        "fin_held_ge_0.92": float(np.mean([r["live_fin_held"] for r in g5])) >= 0.92,
        "fin_cos_ge_0.97": float(np.mean([r["live_fin_cos"] for r in g5])) >= 0.97,
        "fin_collapse_rate_le_0.04": float(np.mean(g5_col_live)) <= 0.04,
        "w_sh_le_0.10": float(np.mean([r["live_w_sh"] for r in g5])) <= 0.10,
        "adelic_log_ratio_err_le_0.28": (
            float(np.mean([r["live_adelic_log_ratio_err"] for r in g5])) <= 0.28
            and float(np.mean([r["live_adelic_log_ratio_n_valid"] for r in g5])) >= 4.5
        ),
        "fin_held_vs_rx12_anneal": g5_tmap["g5_fin_held_vs_rx12_anneal"]["p_holm"] < 0.01 and g5_tmap["g5_fin_held_vs_rx12_anneal"]["mean_diff"] >= 0.10 and g5_tmap["g5_fin_held_vs_rx12_anneal"]["ci95_lo"] > 0.0,
        "mcos_vs_rx12_anneal": g5_tmap["g5_mcos_vs_rx12_anneal"]["p_holm"] < 0.001 and g5_tmap["g5_mcos_vs_rx12_anneal"]["mean_diff"] >= 0.10 and g5_tmap["g5_mcos_vs_rx12_anneal"]["ci95_lo"] > 0.0,
        "fin_collapse_vs_rx12_anneal": g5_tmap["g5_fin_collapse_vs_rx12_anneal"]["p_holm"] < 0.01 and g5_tmap["g5_fin_collapse_vs_rx12_anneal"]["mean_diff"] >= 0.12 and g5_tmap["g5_fin_collapse_vs_rx12_anneal"]["ci95_lo"] > 0.0,
        "arch_held_vs_decoupled": g5_tmap["g5_arch_held_vs_decoupled"]["p_holm"] < 0.01 and g5_tmap["g5_arch_held_vs_decoupled"]["mean_diff"] >= 0.05 and g5_tmap["g5_arch_held_vs_decoupled"]["ci95_lo"] > 0.0,
        "arch_held_vs_frozen": g5_tmap["g5_arch_held_vs_frozen"]["p_holm"] < 0.001 and g5_tmap["g5_arch_held_vs_frozen"]["mean_diff"] >= 0.15 and g5_tmap["g5_arch_held_vs_frozen"]["ci95_lo"] > 0.0,
        "fin_cos_vs_frozen": g5_tmap["g5_fin_cos_vs_frozen"]["p_holm"] < 0.001 and g5_tmap["g5_fin_cos_vs_frozen"]["mean_diff"] >= 0.03 and g5_tmap["g5_fin_cos_vs_frozen"]["ci95_lo"] > 0.0,
    }
    g5_pass = all(g5_checks.values())

    gates = {
        "gate1": {"pass": g1_pass, "checks": g1_checks},
        "gate2": {"pass": g2_pass, "checks": g2_checks, "tests": g2_tests, "exploratory": g2_expl},
        "gate3": {"pass": g3_pass, "checks": g3_checks, "tests": g3_tests, "exploratory": g3_expl},
        "gate4": {"pass": g4_pass, "checks": g4_checks, "tests": g4_tests, "exploratory": g4_expl},
        "gate5": {"pass": g5_pass, "checks": g5_checks, "tests": g5_tests, "exploratory": g5_expl},
    }
    n_passed = sum(1 for g in gates.values() if g["pass"])
    total_checks = sum(len(g["checks"]) for g in gates.values())
    passed_checks = sum(sum(1 for ok in g["checks"].values() if ok) for g in gates.values())

    def _ladder_mod_summary(rows: List[Dict]) -> Dict[str, float]:
        return {
            "live_eq_held": float(np.mean([r["live_eq_held"] for r in rows])),
            "live_eq_comp": float(np.mean([r["live_eq_comp"] for r in rows])),
            "live_eq_held_cos": float(np.mean([r["live_eq_held_cos"] for r in rows])),
            "live_eq_max_cos": float(np.mean([r["live_eq_max_cos"] for r in rows])),
            "live_eq_wr": float(np.mean([r["live_eq_wr"] for r in rows])),
            "live_eq_collapse_rate": float(np.mean([is_collapsed(r["live_eq_max_cos"]) for r in rows])),
            "fixed_gd05_held": float(np.mean([r["fixed_gd05_held"] for r in rows])),
            "fixed_gd05_max_cos": float(np.mean([r["fixed_gd05_max_cos"] for r in rows])),
            "fixed_gd05_wr": float(np.mean([r["fixed_gd05_wr"] for r in rows])),
            "fixed_gd05_collapse_rate": float(np.mean([is_collapsed(r["fixed_gd05_max_cos"]) for r in rows])),
            "frozen_k_held": float(np.mean([r["frozen_k_eq_held"] for r in rows])),
            "frozen_k_held_cos": float(np.mean([r["frozen_k_eq_held_cos"] for r in rows])),
            "abelian_held": float(np.mean([r["abelian_so2_eq_held"] for r in rows])),
            "nematic_held": float(np.mean([r["live_nematic_held"] for r in rows])),
        }

    def _phase_mod_summary(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
        out_m: Dict[str, Dict[str, float]] = {}
        for tag in ("a003", "a008", "a015", "a025", "a045"):
            out_m[tag] = {
                "held": float(np.mean([r[f"{tag}_held"] for r in rows])),
                "comp": float(np.mean([r[f"{tag}_comp"] for r in rows])),
                "held_cos": float(np.mean([r[f"{tag}_held_cos"] for r in rows])),
                "max_cos": float(np.mean([r[f"{tag}_max_cos"] for r in rows])),
                "wr": float(np.mean([r[f"{tag}_wr"] for r in rows])),
                "collapse_rate": float(np.mean([is_collapsed(r[f"{tag}_max_cos"]) for r in rows])),
            }
        return out_m

    summary = {
        "n_gates_passed": n_passed,
        "n_gates_total": 5,
        "n_checks_passed": passed_checks,
        "n_checks_total": total_checks,
        "overall_pass": (n_passed == 5),
        "gate1": {
            "z70_max_work": float(max(r["work_total"] for r in g1_70)),
            "z70_min_dF_all": float(min(r["min_dF_all"] for r in g1_70)),
            "z70_max_balance_err": float(max(r["balance_err"] for r in g1_70)),
            "z70_max_refine_ratio": float(max(r["refine_ratio"] for r in g1_70)),
            "z66_max_work": float(max(r["work_total"] for r in g1_66)),
            "z66_min_dF_all": float(min(r["min_dF_all"] for r in g1_66)),
            "z66_max_balance_err": float(max(r["balance_err"] for r in g1_66)),
            "z66_max_refine_ratio": float(max(r["refine_ratio"] for r in g1_66)),
            "adelic_min_dF_post_cool": float(min(r["min_dF_post_cool"] for r in g1_ad)),
            "adelic_max_balance_err": float(max(r["balance_err"] for r in g1_ad)),
            "adelic_max_refine_ratio": float(max(r["refine_ratio"] for r in g1_ad)),
            "adelic_max_abs_lam": float(max(r["max_abs_lam"] for r in g1_ad)),
        },
        "gate2": {
            "live_eq_held": float(np.mean([r["live_eq_held"] for r in g2])),
            "live_eq_comp": float(np.mean([r["live_eq_comp"] for r in g2])),
            "live_eq_held_cos": float(np.mean([r["live_eq_held_cos"] for r in g2])),
            "live_eq_max_cos": float(np.mean([r["live_eq_max_cos"] for r in g2])),
            "live_eq_wr": float(np.mean([r["live_eq_wr"] for r in g2])),
            "live_eq_collapse_rate": float(np.mean(g2_col_live)),
            "fixed_gd05_held": float(np.mean([r["fixed_gd05_held"] for r in g2])),
            "fixed_gd05_max_cos": float(np.mean([r["fixed_gd05_max_cos"] for r in g2])),
            "fixed_gd05_wr": float(np.mean([r["fixed_gd05_wr"] for r in g2])),
            "fixed_gd05_collapse_rate": float(np.mean(g2_col_fix)),
            "frozen_k_held": float(np.mean([r["frozen_k_eq_held"] for r in g2])),
            "frozen_k_held_cos": float(np.mean([r["frozen_k_eq_held_cos"] for r in g2])),
            "abelian_held": float(np.mean([r["abelian_so2_eq_held"] for r in g2])),
        },
        "gate3": {
            "z30": _ladder_mod_summary(g3_z30),
            "z42": _ladder_mod_summary(g3_z42),
            "z66": _ladder_mod_summary(g3_z66),
            "z70": _ladder_mod_summary(g3_z70),
            "pooled_live_collapse_rate": float(np.mean(g3_pool_col_live)),
            "pooled_fixed_collapse_rate": float(np.mean(g3_pool_col_fix)),
        },
        "gate4": {
            "z42": _phase_mod_summary(g4_42),
            "z70": _phase_mod_summary(g4_70),
        },
        "gate5": {
            "live_arch_held": float(np.mean([r["live_arch_held"] for r in g5])),
            "live_ord": float(np.mean([r["live_ord"] for r in g5])),
            "live_lam_err": float(np.mean([r["live_lam_err"] for r in g5])),
            "live_fin_held": float(np.mean([r["live_fin_held"] for r in g5])),
            "live_fin_cos": float(np.mean([r["live_fin_cos"] for r in g5])),
            "live_max_cos": float(np.mean([r["live_max_cos"] for r in g5])),
            "live_collapse_rate": float(np.mean(g5_col_live)),
            "live_w_sh": float(np.mean([r["live_w_sh"] for r in g5])),
            "live_adelic_log_ratio_err": float(np.mean([r["live_adelic_log_ratio_err"] for r in g5])),
            "live_adelic_log_ratio_n_valid": float(np.mean([r["live_adelic_log_ratio_n_valid"] for r in g5])),
            "rx12_arch_held": float(np.mean([r["rx12_arch_held"] for r in g5])),
            "rx12_fin_held": float(np.mean([r["rx12_fin_held"] for r in g5])),
            "rx12_max_cos": float(np.mean([r["rx12_max_cos"] for r in g5])),
            "rx12_collapse_rate": float(np.mean(g5_col_rx12)),
            "decoupled_arch_held": float(np.mean([r["decoupled_arch_held"] for r in g5])),
            "decoupled_fin_held": float(np.mean([r["decoupled_fin_held"] for r in g5])),
            "decoupled_w_sh": float(np.mean([r["decoupled_w_sh"] for r in g5])),
            "frozen_arch_held": float(np.mean([r["frozen_arch_held"] for r in g5])),
            "frozen_fin_held": float(np.mean([r["frozen_fin_held"] for r in g5])),
            "frozen_fin_cos": float(np.mean([r["frozen_fin_cos"] for r in g5])),
        },
    }
    return {"gates": gates, "summary": summary}
