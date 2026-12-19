"""Minimal, degenerate-safe statistical inference and pre-registered 6-gate evaluator for R-X13."""
import hashlib
import math
from typing import Dict, List, Optional, Sequence
import numpy as np
from scipy.stats import binomtest, wilcoxon


def _det_seed(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def paired_inference(
    x: Sequence[float],
    y: Sequence[float],
    name: str,
    higher_is_better: bool = True,
    n_boot: int = 10000,
    strata: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Finite-sample exact paired inference (zero symmetry/normality assumption, degenerate-safe).

    Primary p-value: exact one-sided binomial sign test on non-zero paired differences (|d| > 1e-14)
    H_0: P(d_i > 0 | d_i != 0) <= 0.5.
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
    """Recompute every pre-registered R-X13 gate, Holm p-value, and summary directly from raw rows."""
    for key in (
        "gate1_compact",
        "gate1_spawn",
        "gate1_adelic",
        "gate2_clean",
        "gate2_corrupt",
        "gate3_highdeg_z30",
        "gate3_highdeg_z42",
        "gate4_spawn",
        "gate5_open",
        "gate5_fork",
        "gate6_adelic",
    ):
        if key not in raw or not isinstance(raw[key], list) or len(raw[key]) == 0:
            raise ValueError(f"Missing or empty raw rows for {key}")
        _check_finite_rows(raw[key], key)

    # -------------------------------------------------------------------------
    # GATE 1: Autonomous Compact, Product-Bundle Spawn & Coupled Adelic First Laws
    # -------------------------------------------------------------------------
    g1c = raw["gate1_compact"]
    g1s = raw["gate1_spawn"]
    g1a = raw["gate1_adelic"]
    g1_checks = {
        "compact_zero_work": all(r["work_total"] == 0.0 for r in g1c),
        "compact_monotone_all_t": all(r["min_dF_all"] >= -1e-6 for r in g1c),
        "compact_K_pos": all(r["K_min"] > 0.0 for r in g1c),
        "compact_ortho": all(r["ortho_err"] <= 1e-11 for r in g1c),
        "compact_det": all(r["det_err"] <= 1e-11 for r in g1c),
        "compact_norm": all(r["norm_err"] <= 1e-12 for r in g1c),
        "compact_work_balance": all(r["balance_err"] <= 1e-2 for r in g1c),
        "compact_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1c),
        "compact_rk2_refine": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1c),

        "spawn_post_rel_monotone": all(r["min_dF_post_rel"] >= -1e-6 for r in g1s),
        "spawn_fiber_norm_invariance": all(r["max_fiber_norm_err"] <= 1e-12 for r in g1s),
        "spawn_zero_work_handoff": all(r["handoff_jump"] <= 1e-12 for r in g1s),
        "spawn_K_pos": all(r["K_min"] > 0.0 for r in g1s),
        "spawn_ortho_det": all(r["ortho_err"] <= 1e-11 and r["det_err"] <= 1e-11 for r in g1s),
        "spawn_norm": all(r["norm_err"] <= 1e-12 for r in g1s),
        "spawn_work_balance": all(r["balance_err"] <= 1e-2 for r in g1s),
        "spawn_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1s),
        "spawn_rk2_refine": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1s),

        "adelic_post_cool_monotone": all(r["min_dF_post_cool"] >= -1e-6 for r in g1a),
        "adelic_K_pos": all(r["K_min"] > 0.0 for r in g1a),
        "adelic_compact_invariants": all(
            r["ortho_err"] <= 1e-11 and r["det_err"] <= 1e-11 and r["norm_err"] <= 1e-12 for r in g1a
        ),
        "adelic_sl2_det": all(r["sl2_det_err"] <= 1e-12 for r in g1a),
        "adelic_lam_unclipped": all(r["max_abs_lam"] < 3.0 for r in g1a),
        "adelic_work_balance": all(r["balance_err"] <= 1e-2 for r in g1a),
        "adelic_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1a),
        "adelic_rk2_refine": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1a),
    }
    g1_pass = all(g1_checks.values())

    # -------------------------------------------------------------------------
    # GATE 2: Compact Z_30 (3 ops) Autonomous Degree-Scaled Equilibrium
    # -------------------------------------------------------------------------
    g2cl = raw["gate2_clean"]
    g2co = raw["gate2_corrupt"]
    g2_pool = g2cl + g2co
    g2_pool_strata = [0] * len(g2cl) + [1] * len(g2co)

    g2_tests = apply_holm([
        paired_inference([r["live_eq_held"] for r in g2cl], [r["abelian_so2_eq_held"] for r in g2cl], "g2_clean_vs_abelian"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["live_nematic_held"] for r in g2co], "g2_corrupt_vs_nematic"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["frozen_k_eq_held"] for r in g2co], "g2_corrupt_vs_frozen_k"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["ungated_clr_eq_held"] for r in g2co], "g2_corrupt_vs_ungated"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["abelian_so2_eq_held"] for r in g2co], "g2_corrupt_vs_abelian"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["transition_table_held"] for r in g2co], "g2_corrupt_vs_table"),
    ])
    g2_tmap = {t["name"]: t for t in g2_tests}
    g2_expl = [
        paired_inference([r["live_eq_held"] for r in g2_pool], [r["rx12_anneal_held"] for r in g2_pool], "g2_expl_pool_vs_rx12_anneal", strata=g2_pool_strata),
        paired_inference([r["live_eq_held"] for r in g2co], [r["fixed_gd05_held"] for r in g2co], "g2_expl_corrupt_vs_fixed_gd05"),
        paired_inference([r["live_eq_max_cos"] for r in g2co], [r["fixed_gd05_max_cos"] for r in g2co], "g2_expl_corrupt_mcos_vs_fixed_gd05", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g2co], [r["rx12_anneal_held"] for r in g2co], "g2_expl_corrupt_vs_rx12_anneal"),
        paired_inference([r["live_eq_wr"] for r in g2co], [r["rx12_anneal_wr"] for r in g2co], "g2_expl_corrupt_wr_vs_rx12", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g2co], [r["huber_flow_held"] for r in g2co], "g2_expl_corrupt_vs_huber_flow"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["tukey_flow_held"] for r in g2co], "g2_expl_corrupt_vs_tukey_flow"),
        paired_inference([r["live_eq_held"] for r in g2co], [r["huber_irls_procrustes_held"] for r in g2co], "g2_expl_corrupt_vs_irls"),
    ]
    g2_checks = {
        "clean_held_ge_0.95": float(np.mean([r["live_eq_held"] for r in g2cl])) >= 0.95,
        "clean_comp_ge_0.95": float(np.mean([r["live_eq_comp"] for r in g2cl])) >= 0.95,
        "corrupt_held_ge_0.90": float(np.mean([r["live_eq_held"] for r in g2co])) >= 0.90,
        "corrupt_comp_ge_0.92": float(np.mean([r["live_eq_comp"] for r in g2co])) >= 0.92,
        "corrupt_wr_le_0.12": float(np.mean([r["live_eq_wr"] for r in g2co])) <= 0.12,
        "clean_vs_abelian": g2_tmap["g2_clean_vs_abelian"]["p_holm"] < 0.01 and g2_tmap["g2_clean_vs_abelian"]["mean_diff"] >= 0.20 and g2_tmap["g2_clean_vs_abelian"]["ci95_lo"] > 0.0,
        "corrupt_vs_nematic": g2_tmap["g2_corrupt_vs_nematic"]["p_holm"] < 0.01 and g2_tmap["g2_corrupt_vs_nematic"]["mean_diff"] >= 0.15 and g2_tmap["g2_corrupt_vs_nematic"]["ci95_lo"] > 0.0,
        "corrupt_vs_frozen_k": g2_tmap["g2_corrupt_vs_frozen_k"]["p_holm"] < 0.01 and g2_tmap["g2_corrupt_vs_frozen_k"]["mean_diff"] >= 0.10 and g2_tmap["g2_corrupt_vs_frozen_k"]["ci95_lo"] > 0.0,
        "corrupt_vs_ungated": g2_tmap["g2_corrupt_vs_ungated"]["p_holm"] < 0.01 and g2_tmap["g2_corrupt_vs_ungated"]["mean_diff"] >= 0.10 and g2_tmap["g2_corrupt_vs_ungated"]["ci95_lo"] > 0.0,
        "corrupt_vs_abelian": g2_tmap["g2_corrupt_vs_abelian"]["p_holm"] < 0.01 and g2_tmap["g2_corrupt_vs_abelian"]["mean_diff"] >= 0.15 and g2_tmap["g2_corrupt_vs_abelian"]["ci95_lo"] > 0.0,
        "corrupt_vs_table": g2_tmap["g2_corrupt_vs_table"]["p_holm"] < 0.01 and g2_tmap["g2_corrupt_vs_table"]["mean_diff"] >= 0.15 and g2_tmap["g2_corrupt_vs_table"]["ci95_lo"] > 0.0,
    }
    g2_pass = all(g2_checks.values())

    # -------------------------------------------------------------------------
    # GATE 3: OOD Universal Degree & Modulus Scaling (High-Deg Z_30 + High-Deg Z_42 in SO(10))
    # -------------------------------------------------------------------------
    g3_z30 = raw["gate3_highdeg_z30"]
    g3_z42 = raw["gate3_highdeg_z42"]
    g3_pool = g3_z30 + g3_z42
    g3_strata = [0] * len(g3_z30) + [1] * len(g3_z42)

    g3_tests = apply_holm([
        paired_inference([r["live_eq_held"] for r in g3_z30], [r["fixed_gd05_held"] for r in g3_z30], "g3_z30_vs_fixed_gd05"),
        paired_inference([r["live_eq_held"] for r in g3_z30], [r["live_nematic_held"] for r in g3_z30], "g3_z30_vs_nematic"),
        paired_inference([r["live_eq_held"] for r in g3_z30], [r["abelian_so2_eq_held"] for r in g3_z30], "g3_z30_vs_abelian"),
        paired_inference([r["live_eq_held_cos"] for r in g3_z30], [r["frozen_k_eq_held_cos"] for r in g3_z30], "g3_z30_cos_vs_frozen_k"),
        paired_inference([r["live_eq_held"] for r in g3_z42], [r["fixed_gd05_held"] for r in g3_z42], "g3_z42_vs_fixed_gd05"),
        paired_inference([r["live_eq_held"] for r in g3_z42], [r["live_nematic_held"] for r in g3_z42], "g3_z42_vs_nematic"),
        paired_inference([r["live_eq_held"] for r in g3_z42], [r["abelian_so2_eq_held"] for r in g3_z42], "g3_z42_vs_abelian"),
        paired_inference([r["live_eq_held_cos"] for r in g3_z42], [r["frozen_k_eq_held_cos"] for r in g3_z42], "g3_z42_cos_vs_frozen_k"),
    ])
    g3_tmap = {t["name"]: t for t in g3_tests}
    g3_expl = [
        paired_inference([r["live_eq_held"] for r in g3_z30], [r["rx12_anneal_held"] for r in g3_z30], "g3_expl_z30_vs_rx12_anneal"),
        paired_inference([r["live_eq_held"] for r in g3_z42], [r["rx12_anneal_held"] for r in g3_z42], "g3_expl_z42_vs_rx12_anneal"),
        paired_inference([r["live_eq_wr"] for r in g3_pool], [r["rx12_anneal_wr"] for r in g3_pool], "g3_expl_pool_wr_vs_rx12_anneal", higher_is_better=False, strata=g3_strata),
        paired_inference([r["live_eq_max_cos"] for r in g3_z30], [r["fixed_gd05_max_cos"] for r in g3_z30], "g3_expl_z30_mcos_vs_fixed", higher_is_better=False),
        paired_inference([r["live_eq_max_cos"] for r in g3_z42], [r["fixed_gd05_max_cos"] for r in g3_z42], "g3_expl_z42_mcos_vs_fixed", higher_is_better=False),
        paired_inference([r["live_eq_held"] for r in g3_z30], [r["frozen_k_eq_held"] for r in g3_z30], "g3_expl_z30_held_vs_frozen_k"),
        paired_inference([r["live_eq_held"] for r in g3_z42], [r["frozen_k_eq_held"] for r in g3_z42], "g3_expl_z42_held_vs_frozen_k"),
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
        "z30_vs_fixed_gd05": g3_tmap["g3_z30_vs_fixed_gd05"]["p_holm"] < 0.01 and g3_tmap["g3_z30_vs_fixed_gd05"]["mean_diff"] >= 0.15 and g3_tmap["g3_z30_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z30_vs_nematic": g3_tmap["g3_z30_vs_nematic"]["p_holm"] < 0.01 and g3_tmap["g3_z30_vs_nematic"]["mean_diff"] >= 0.25 and g3_tmap["g3_z30_vs_nematic"]["ci95_lo"] > 0.0,
        "z30_vs_abelian": g3_tmap["g3_z30_vs_abelian"]["p_holm"] < 0.01 and g3_tmap["g3_z30_vs_abelian"]["mean_diff"] >= 0.15 and g3_tmap["g3_z30_vs_abelian"]["ci95_lo"] > 0.0,
        "z30_cos_vs_frozen_k": g3_tmap["g3_z30_cos_vs_frozen_k"]["p_holm"] < 0.01 and g3_tmap["g3_z30_cos_vs_frozen_k"]["mean_diff"] >= 0.03 and g3_tmap["g3_z30_cos_vs_frozen_k"]["ci95_lo"] > 0.0,
        "z42_vs_fixed_gd05": g3_tmap["g3_z42_vs_fixed_gd05"]["p_holm"] < 0.01 and g3_tmap["g3_z42_vs_fixed_gd05"]["mean_diff"] >= 0.25 and g3_tmap["g3_z42_vs_fixed_gd05"]["ci95_lo"] > 0.0,
        "z42_vs_nematic": g3_tmap["g3_z42_vs_nematic"]["p_holm"] < 0.01 and g3_tmap["g3_z42_vs_nematic"]["mean_diff"] >= 0.25 and g3_tmap["g3_z42_vs_nematic"]["ci95_lo"] > 0.0,
        "z42_vs_abelian": g3_tmap["g3_z42_vs_abelian"]["p_holm"] < 0.01 and g3_tmap["g3_z42_vs_abelian"]["mean_diff"] >= 0.15 and g3_tmap["g3_z42_vs_abelian"]["ci95_lo"] > 0.0,
        "z42_cos_vs_frozen_k": g3_tmap["g3_z42_cos_vs_frozen_k"]["p_holm"] < 0.01 and g3_tmap["g3_z42_cos_vs_frozen_k"]["mean_diff"] >= 0.03 and g3_tmap["g3_z42_cos_vs_frozen_k"]["ci95_lo"] > 0.0,
    }
    g3_pass = all(g3_checks.values())

    # -------------------------------------------------------------------------
    # GATE 4: Online Parity-Lifted Product-Bundle Fiber Spawning (Universal Cold Floor)
    # -------------------------------------------------------------------------
    g4 = raw["gate4_spawn"]
    g4_tests = apply_holm([
        paired_inference([r["spawn_product_d9_held"] for r in g4], [r["frozen_d4_held"] for r in g4], "g4_prod_vs_frozen_d4"),
        paired_inference([r["spawn_product_d9_held"] for r in g4], [r["nematic_trig_held"] for r in g4], "g4_prod_vs_nematic_trig"),
        paired_inference([r["spawn_product_d9_held"] for r in g4], [r["rx11_spawn_d8_held"] for r in g4], "g4_prod_vs_rx11_d8"),
        paired_inference([r["spawn_product_d9_z6_retain_r"] for r in g4], [r["cold_d9_z6_retain_r"] for r in g4], "g4_retain_vs_cold_d9"),
    ])
    g4_tmap = {t["name"]: t for t in g4_tests}
    g4_expl = [
        paired_inference([r["spawn_product_d9_z6_retain_r"] for r in g4], [r["spawn_direct_d9_z6_retain_r"] for r in g4], "g4_expl_retain_prod_vs_direct"),
        paired_inference([r["spawn_product_d9_held"] for r in g4], [r["spawn_direct_d9_held"] for r in g4], "g4_expl_held_prod_vs_direct"),
        paired_inference([r["cold_d9_held"] for r in g4], [r["spawn_product_d9_held"] for r in g4], "g4_expl_plasticity_gap"),
    ]
    g4_mean_prod = float(np.mean([r["spawn_product_d9_held"] for r in g4]))
    g4_mean_cold = float(np.mean([r["cold_d9_held"] for r in g4]))
    g4_mean_ret = float(np.mean([r["spawn_product_d9_z6_retain_r"] for r in g4]))
    g4_plasticity_gap = g4_mean_cold - g4_mean_prod
    g4_checks = {
        "pr_invariance": max(r["abs_delta_pr"] for r in g4) <= 1e-11,
        "infonce_log5_law": max(r["abs_delta_infonce_err"] for r in g4) <= 1e-11,
        "infonce_all_triggered": all(bool(r["infonce_triggered"]) for r in g4),
        "nematic_none_triggered": all(not bool(r["nematic_triggered"]) for r in g4),
        "prod_held_ge_0.85": g4_mean_prod >= 0.85,
        "prod_retain_ge_0.85": g4_mean_ret >= 0.85,
        "plasticity_gap_le_0.12": g4_plasticity_gap <= 0.12,
        "prod_vs_frozen_d4": g4_tmap["g4_prod_vs_frozen_d4"]["p_holm"] < 0.01 and g4_tmap["g4_prod_vs_frozen_d4"]["mean_diff"] >= 0.40 and g4_tmap["g4_prod_vs_frozen_d4"]["ci95_lo"] > 0.0,
        "prod_vs_nematic_trig": g4_tmap["g4_prod_vs_nematic_trig"]["p_holm"] < 0.01 and g4_tmap["g4_prod_vs_nematic_trig"]["mean_diff"] >= 0.40 and g4_tmap["g4_prod_vs_nematic_trig"]["ci95_lo"] > 0.0,
        "prod_vs_rx11_d8": g4_tmap["g4_prod_vs_rx11_d8"]["p_holm"] < 0.01 and g4_tmap["g4_prod_vs_rx11_d8"]["mean_diff"] >= 0.10 and g4_tmap["g4_prod_vs_rx11_d8"]["ci95_lo"] > 0.0,
        "retain_vs_cold_d9": g4_tmap["g4_retain_vs_cold_d9"]["p_holm"] < 0.01 and g4_tmap["g4_retain_vs_cold_d9"]["mean_diff"] >= 0.30 and g4_tmap["g4_retain_vs_cold_d9"]["ci95_lo"] > 0.0,
    }
    g4_pass = all(g4_checks.values())

    # -------------------------------------------------------------------------
    # GATE 5: Open {1..30} Conformal Scale-Width Cooling + Causal Bond-Memory Fork
    # -------------------------------------------------------------------------
    g5o = raw["gate5_open"]
    g5f = raw["gate5_fork"]
    g5_tests = apply_holm([
        paired_inference([r["live_held"] for r in g5o], [r["frozen_k_held"] for r in g5o], "g5_held_vs_frozen_k"),
        paired_inference([r["live_held"] for r in g5o], [r["ungated_clr_held"] for r in g5o], "g5_held_vs_ungated"),
        paired_inference([r["live_held"] for r in g5o], [r["irls_aff_held"] for r in g5o], "g5_held_vs_irls"),
        paired_inference([r["live_held_mult"] for r in g5o], [r["mult_only_held_mult"] for r in g5o], "g5_mult_vs_mult_only"),
        paired_inference([r["live_comp"] for r in g5o], [r["compact_so8_comp"] for r in g5o], "g5_comp_vs_compact_so8"),
        paired_inference([r["preserved_k_held"] for r in g5f], [r["scrambled_k_held"] for r in g5f], "g5_fork_held"),
        paired_inference([r["preserved_k_ord"] for r in g5f], [r["scrambled_k_ord"] for r in g5f], "g5_fork_ord"),
        paired_inference([r["preserved_k_lam_err"] for r in g5f], [r["scrambled_k_lam_err"] for r in g5f], "g5_fork_lam_err", higher_is_better=False),
    ])
    g5_tmap = {t["name"]: t for t in g5_tests}
    g5_expl = [
        paired_inference([r["live_fork_held"] for r in g5f], [r["scrambled_k_held"] for r in g5f], "g5_expl_live_fork_vs_scrambled"),
        paired_inference([r["live_lam_err"] for r in g5o], [r["frozen_k_lam_err"] for r in g5o], "g5_expl_lam_vs_frozen", higher_is_better=False),
        paired_inference([r["live_held"] for r in g5o], [r["huber_sl2_held"] for r in g5o], "g5_expl_vs_huber_sl2"),
        paired_inference([r["live_held"] for r in g5o], [r["tukey_sl2_held"] for r in g5o], "g5_expl_vs_tukey_sl2"),
    ]
    g5_checks = {
        "ord_ge_0.97": float(np.mean([r["live_ord"] for r in g5o])) >= 0.97,
        "held_ge_0.88": float(np.mean([r["live_held"] for r in g5o])) >= 0.88,
        "lam_err_le_0.22": float(np.mean([r["live_lam_err"] for r in g5o])) <= 0.22,
        "zero_spread_le_0.80": float(np.mean([r["live_zero_spread_units"] for r in g5o])) <= 0.80,
        "n_hat_mae_le_2.00": float(np.mean([r["live_n_hat_mae"] for r in g5o])) <= 2.00,
        "wr_le_0.18": float(np.mean([r["live_wr"] for r in g5o])) <= 0.18,
        "max_y_le_0.04": float(np.mean([r["live_max_y"] for r in g5o])) <= 0.04,
        "fork_restore_exact": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g5f),
        "held_vs_frozen_k": g5_tmap["g5_held_vs_frozen_k"]["p_holm"] < 0.01 and g5_tmap["g5_held_vs_frozen_k"]["mean_diff"] >= 0.15 and g5_tmap["g5_held_vs_frozen_k"]["ci95_lo"] > 0.0,
        "held_vs_ungated": g5_tmap["g5_held_vs_ungated"]["p_holm"] < 0.01 and g5_tmap["g5_held_vs_ungated"]["mean_diff"] >= 0.15 and g5_tmap["g5_held_vs_ungated"]["ci95_lo"] > 0.0,
        "held_vs_irls": g5_tmap["g5_held_vs_irls"]["p_holm"] < 0.01 and g5_tmap["g5_held_vs_irls"]["mean_diff"] >= 0.15 and g5_tmap["g5_held_vs_irls"]["ci95_lo"] > 0.0,
        "mult_vs_mult_only": g5_tmap["g5_mult_vs_mult_only"]["p_holm"] < 0.01 and g5_tmap["g5_mult_vs_mult_only"]["mean_diff"] >= 0.15 and g5_tmap["g5_mult_vs_mult_only"]["ci95_lo"] > 0.0,
        "comp_vs_compact_so8": g5_tmap["g5_comp_vs_compact_so8"]["p_holm"] < 0.01 and g5_tmap["g5_comp_vs_compact_so8"]["mean_diff"] >= 0.15 and g5_tmap["g5_comp_vs_compact_so8"]["ci95_lo"] > 0.0,
        "fork_held": g5_tmap["g5_fork_held"]["p_holm"] < 0.01 and g5_tmap["g5_fork_held"]["mean_diff"] >= 0.25 and g5_tmap["g5_fork_held"]["ci95_lo"] > 0.0,
        "fork_ord": g5_tmap["g5_fork_ord"]["p_holm"] < 0.01 and g5_tmap["g5_fork_ord"]["mean_diff"] >= 0.05 and g5_tmap["g5_fork_ord"]["ci95_lo"] > 0.0,
        "fork_lam_err": g5_tmap["g5_fork_lam_err"]["p_holm"] < 0.01 and g5_tmap["g5_fork_lam_err"]["ci95_lo"] > 0.0,
    }
    g5_pass = all(g5_checks.values())

    # -------------------------------------------------------------------------
    # GATE 6: Joint Adelic Crystal Aff+(R) x SO(8) with Autonomous Degree-Scaled Finite Place
    # -------------------------------------------------------------------------
    g6 = raw["gate6_adelic"]
    g6_tests = apply_holm([
        paired_inference([r["live_arch_held"] for r in g6], [r["frozen_arch_held"] for r in g6], "g6_arch_vs_frozen"),
        paired_inference([r["live_fin_cos"] for r in g6], [r["frozen_fin_cos"] for r in g6], "g6_fin_cos_vs_frozen"),
        paired_inference([r["live_fin_held"] for r in g6], [r["rx12_fin_held"] for r in g6], "g6_fin_vs_rx12_anneal"),
        paired_inference([r["live_max_cos"] for r in g6], [r["rx12_max_cos"] for r in g6], "g6_max_cos_vs_rx12_anneal", higher_is_better=False),
    ])
    g6_tmap = {t["name"]: t for t in g6_tests}
    g6_expl = [
        paired_inference([r["live_fin_held"] for r in g6], [r["frozen_fin_held"] for r in g6], "g6_expl_fin_held_vs_frozen"),
        paired_inference([r["live_arch_held"] for r in g6], [r["decoupled_arch_held"] for r in g6], "g6_expl_arch_vs_decoupled"),
        paired_inference([r["live_fin_held"] for r in g6], [r["decoupled_fin_held"] for r in g6], "g6_expl_fin_vs_decoupled"),
        paired_inference([r["live_arch_held"] for r in g6], [r["rx12_arch_held"] for r in g6], "g6_expl_arch_vs_rx12"),
    ]
    g6_checks = {
        "arch_held_ge_0.88": float(np.mean([r["live_arch_held"] for r in g6])) >= 0.88,
        "ord_ge_0.96": float(np.mean([r["live_ord"] for r in g6])) >= 0.96,
        "lam_err_le_0.22": float(np.mean([r["live_lam_err"] for r in g6])) <= 0.22,
        "fin_held_ge_0.90": float(np.mean([r["live_fin_held"] for r in g6])) >= 0.90,
        "fin_cos_ge_0.97": float(np.mean([r["live_fin_cos"] for r in g6])) >= 0.97,
        "w_sh_le_0.12": float(np.mean([r["live_w_sh"] for r in g6])) <= 0.12,
        "adelic_log_ratio_err_le_0.28": (
            float(np.mean([r["live_adelic_log_ratio_err"] for r in g6])) <= 0.28
            and float(np.mean([r["live_adelic_log_ratio_n_valid"] for r in g6])) >= 4.5
        ),
        "arch_vs_frozen": g6_tmap["g6_arch_vs_frozen"]["p_holm"] < 0.01 and g6_tmap["g6_arch_vs_frozen"]["mean_diff"] >= 0.15 and g6_tmap["g6_arch_vs_frozen"]["ci95_lo"] > 0.0,
        "fin_cos_vs_frozen": g6_tmap["g6_fin_cos_vs_frozen"]["p_holm"] < 0.01 and g6_tmap["g6_fin_cos_vs_frozen"]["mean_diff"] >= 0.03 and g6_tmap["g6_fin_cos_vs_frozen"]["ci95_lo"] > 0.0,
        "fin_vs_rx12_anneal": g6_tmap["g6_fin_vs_rx12_anneal"]["p_holm"] < 0.05 and g6_tmap["g6_fin_vs_rx12_anneal"]["mean_diff"] >= 0.10 and g6_tmap["g6_fin_vs_rx12_anneal"]["ci95_lo"] > 0.0,
        "max_cos_vs_rx12_anneal": g6_tmap["g6_max_cos_vs_rx12_anneal"]["p_holm"] < 0.05 and g6_tmap["g6_max_cos_vs_rx12_anneal"]["mean_diff"] >= 0.10 and g6_tmap["g6_max_cos_vs_rx12_anneal"]["ci95_lo"] > 0.0,
    }
    g6_pass = all(g6_checks.values())

    gates = {
        "gate1": {"pass": g1_pass, "checks": g1_checks},
        "gate2": {"pass": g2_pass, "checks": g2_checks, "tests": g2_tests, "exploratory": g2_expl},
        "gate3": {"pass": g3_pass, "checks": g3_checks, "tests": g3_tests, "exploratory": g3_expl},
        "gate4": {"pass": g4_pass, "checks": g4_checks, "tests": g4_tests, "exploratory": g4_expl},
        "gate5": {"pass": g5_pass, "checks": g5_checks, "tests": g5_tests, "exploratory": g5_expl},
        "gate6": {"pass": g6_pass, "checks": g6_checks, "tests": g6_tests, "exploratory": g6_expl},
    }
    n_passed = sum(1 for g in gates.values() if g["pass"])
    total_checks = sum(len(g["checks"]) for g in gates.values())
    passed_checks = sum(sum(1 for ok in g["checks"].values() if ok) for g in gates.values())

    summary = {
        "n_gates_passed": n_passed,
        "n_gates_total": 6,
        "n_checks_passed": passed_checks,
        "n_checks_total": total_checks,
        "overall_pass": (n_passed == 6),
        "gate1": {
            "compact_max_work": float(max(r["work_total"] for r in g1c)),
            "compact_min_dF_all": float(min(r["min_dF_all"] for r in g1c)),
            "compact_max_balance_err": float(max(r["balance_err"] for r in g1c)),
            "compact_max_refine_ratio": float(max(r["refine_ratio"] for r in g1c)),
            "spawn_max_fiber_norm_err": float(max(r["max_fiber_norm_err"] for r in g1s)),
            "spawn_max_handoff_jump": float(max(r["handoff_jump"] for r in g1s)),
            "spawn_max_balance_err": float(max(r["balance_err"] for r in g1s)),
            "adelic_min_dF_post_cool": float(min(r["min_dF_post_cool"] for r in g1a)),
            "adelic_max_balance_err": float(max(r["balance_err"] for r in g1a)),
            "adelic_max_refine_ratio": float(max(r["refine_ratio"] for r in g1a)),
            "adelic_max_abs_lam": float(max(r["max_abs_lam"] for r in g1a)),
        },
        "gate2": {
            "clean_live_eq_held": float(np.mean([r["live_eq_held"] for r in g2cl])),
            "clean_live_eq_comp": float(np.mean([r["live_eq_comp"] for r in g2cl])),
            "clean_rx12_held": float(np.mean([r["rx12_anneal_held"] for r in g2cl])),
            "clean_fixed_gd05_held": float(np.mean([r["fixed_gd05_held"] for r in g2cl])),
            "clean_abelian_held": float(np.mean([r["abelian_so2_eq_held"] for r in g2cl])),
            "corrupt_live_eq_held": float(np.mean([r["live_eq_held"] for r in g2co])),
            "corrupt_live_eq_comp": float(np.mean([r["live_eq_comp"] for r in g2co])),
            "corrupt_live_eq_wr": float(np.mean([r["live_eq_wr"] for r in g2co])),
            "corrupt_live_eq_max_cos": float(np.mean([r["live_eq_max_cos"] for r in g2co])),
            "corrupt_rx12_held": float(np.mean([r["rx12_anneal_held"] for r in g2co])),
            "corrupt_fixed_gd05_held": float(np.mean([r["fixed_gd05_held"] for r in g2co])),
            "corrupt_fixed_gd05_max_cos": float(np.mean([r["fixed_gd05_max_cos"] for r in g2co])),
            "corrupt_nematic_held": float(np.mean([r["live_nematic_held"] for r in g2co])),
            "corrupt_frozen_k_held": float(np.mean([r["frozen_k_eq_held"] for r in g2co])),
            "corrupt_ungated_held": float(np.mean([r["ungated_clr_eq_held"] for r in g2co])),
            "corrupt_abelian_held": float(np.mean([r["abelian_so2_eq_held"] for r in g2co])),
            "corrupt_huber_flow_held": float(np.mean([r["huber_flow_held"] for r in g2co])),
            "corrupt_tukey_flow_held": float(np.mean([r["tukey_flow_held"] for r in g2co])),
            "corrupt_irls_held": float(np.mean([r["huber_irls_procrustes_held"] for r in g2co])),
            "corrupt_table_held": float(np.mean([r["transition_table_held"] for r in g2co])),
        },
        "gate3": {
            "z30_live_eq_held": float(np.mean([r["live_eq_held"] for r in g3_z30])),
            "z30_live_eq_comp": float(np.mean([r["live_eq_comp"] for r in g3_z30])),
            "z30_live_eq_held_cos": float(np.mean([r["live_eq_held_cos"] for r in g3_z30])),
            "z30_live_eq_wr": float(np.mean([r["live_eq_wr"] for r in g3_z30])),
            "z30_live_eq_max_cos": float(np.mean([r["live_eq_max_cos"] for r in g3_z30])),
            "z30_fixed_gd05_held": float(np.mean([r["fixed_gd05_held"] for r in g3_z30])),
            "z30_fixed_gd05_max_cos": float(np.mean([r["fixed_gd05_max_cos"] for r in g3_z30])),
            "z30_rx12_held": float(np.mean([r["rx12_anneal_held"] for r in g3_z30])),
            "z30_rx12_wr": float(np.mean([r["rx12_anneal_wr"] for r in g3_z30])),
            "z30_frozen_k_held": float(np.mean([r["frozen_k_eq_held"] for r in g3_z30])),
            "z30_frozen_k_held_cos": float(np.mean([r["frozen_k_eq_held_cos"] for r in g3_z30])),
            "z30_abelian_held": float(np.mean([r["abelian_so2_eq_held"] for r in g3_z30])),
            "z30_nematic_held": float(np.mean([r["live_nematic_held"] for r in g3_z30])),
            "z42_live_eq_held": float(np.mean([r["live_eq_held"] for r in g3_z42])),
            "z42_live_eq_comp": float(np.mean([r["live_eq_comp"] for r in g3_z42])),
            "z42_live_eq_held_cos": float(np.mean([r["live_eq_held_cos"] for r in g3_z42])),
            "z42_live_eq_wr": float(np.mean([r["live_eq_wr"] for r in g3_z42])),
            "z42_live_eq_max_cos": float(np.mean([r["live_eq_max_cos"] for r in g3_z42])),
            "z42_fixed_gd05_held": float(np.mean([r["fixed_gd05_held"] for r in g3_z42])),
            "z42_fixed_gd05_max_cos": float(np.mean([r["fixed_gd05_max_cos"] for r in g3_z42])),
            "z42_rx12_held": float(np.mean([r["rx12_anneal_held"] for r in g3_z42])),
            "z42_rx12_wr": float(np.mean([r["rx12_anneal_wr"] for r in g3_z42])),
            "z42_frozen_k_held": float(np.mean([r["frozen_k_eq_held"] for r in g3_z42])),
            "z42_frozen_k_held_cos": float(np.mean([r["frozen_k_eq_held_cos"] for r in g3_z42])),
            "z42_abelian_held": float(np.mean([r["abelian_so2_eq_held"] for r in g3_z42])),
            "z42_nematic_held": float(np.mean([r["live_nematic_held"] for r in g3_z42])),
        },
        "gate4": {
            "spawn_product_d9_held": g4_mean_prod,
            "spawn_direct_d9_held": float(np.mean([r["spawn_direct_d9_held"] for r in g4])),
            "rx11_spawn_d8_held": float(np.mean([r["rx11_spawn_d8_held"] for r in g4])),
            "cold_d9_held": g4_mean_cold,
            "frozen_d4_held": float(np.mean([r["frozen_d4_held"] for r in g4])),
            "spawn_product_d9_retain": g4_mean_ret,
            "spawn_direct_d9_retain": float(np.mean([r["spawn_direct_d9_z6_retain_r"] for r in g4])),
            "cold_d9_retain": float(np.mean([r["cold_d9_z6_retain_r"] for r in g4])),
            "plasticity_gap": g4_plasticity_gap,
            "max_abs_delta_pr": float(max(r["abs_delta_pr"] for r in g4)),
            "max_abs_delta_infonce_err": float(max(r["abs_delta_infonce_err"] for r in g4)),
        },
        "gate5": {
            "live_held": float(np.mean([r["live_held"] for r in g5o])),
            "live_ord": float(np.mean([r["live_ord"] for r in g5o])),
            "live_held_mult": float(np.mean([r["live_held_mult"] for r in g5o])),
            "live_comp": float(np.mean([r["live_comp"] for r in g5o])),
            "live_lam_err": float(np.mean([r["live_lam_err"] for r in g5o])),
            "live_zero_spread_units": float(np.mean([r["live_zero_spread_units"] for r in g5o])),
            "live_n_hat_mae": float(np.mean([r["live_n_hat_mae"] for r in g5o])),
            "live_wr": float(np.mean([r["live_wr"] for r in g5o])),
            "live_max_y": float(np.mean([r["live_max_y"] for r in g5o])),
            "frozen_k_held": float(np.mean([r["frozen_k_held"] for r in g5o])),
            "ungated_clr_held": float(np.mean([r["ungated_clr_held"] for r in g5o])),
            "mult_only_held_mult": float(np.mean([r["mult_only_held_mult"] for r in g5o])),
            "compact_so8_comp": float(np.mean([r["compact_so8_comp"] for r in g5o])),
            "irls_aff_held": float(np.mean([r["irls_aff_held"] for r in g5o])),
            "preserved_k_held": float(np.mean([r["preserved_k_held"] for r in g5f])),
            "scrambled_k_held": float(np.mean([r["scrambled_k_held"] for r in g5f])),
            "live_fork_held": float(np.mean([r["live_fork_held"] for r in g5f])),
            "preserved_k_lam_err": float(np.mean([r["preserved_k_lam_err"] for r in g5f])),
            "scrambled_k_lam_err": float(np.mean([r["scrambled_k_lam_err"] for r in g5f])),
        },
        "gate6": {
            "live_arch_held": float(np.mean([r["live_arch_held"] for r in g6])),
            "live_ord": float(np.mean([r["live_ord"] for r in g6])),
            "live_lam_err": float(np.mean([r["live_lam_err"] for r in g6])),
            "live_fin_held": float(np.mean([r["live_fin_held"] for r in g6])),
            "live_fin_cos": float(np.mean([r["live_fin_cos"] for r in g6])),
            "live_max_cos": float(np.mean([r["live_max_cos"] for r in g6])),
            "live_w_sh": float(np.mean([r["live_w_sh"] for r in g6])),
            "live_adelic_log_ratio_err": float(np.mean([r["live_adelic_log_ratio_err"] for r in g6])),
            "live_adelic_log_ratio_n_valid": float(np.mean([r["live_adelic_log_ratio_n_valid"] for r in g6])),
            "rx12_arch_held": float(np.mean([r["rx12_arch_held"] for r in g6])),
            "rx12_fin_held": float(np.mean([r["rx12_fin_held"] for r in g6])),
            "rx12_max_cos": float(np.mean([r["rx12_max_cos"] for r in g6])),
            "frozen_arch_held": float(np.mean([r["frozen_arch_held"] for r in g6])),
            "frozen_fin_held": float(np.mean([r["frozen_fin_held"] for r in g6])),
            "decoupled_arch_held": float(np.mean([r["decoupled_arch_held"] for r in g6])),
            "decoupled_fin_held": float(np.mean([r["decoupled_fin_held"] for r in g6])),
        },
    }
    return {"gates": gates, "summary": summary}
