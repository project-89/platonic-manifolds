"""Minimal, degenerate-safe statistical inference and pre-registered gate evaluator for R-X12."""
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
    """Recompute every pre-registered gate verdict directly from raw per-world rows."""
    gates: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # GATE 1: Open-System First Law, Post-Cool Autonomous Ascent, Zero-Work Release & RK2 Refinement
    # ------------------------------------------------------------------
    g1_c = raw["gate1_compact"]
    g1_s = raw["gate1_spawn"]
    g1_a = raw["gate1_conformal"]
    _check_finite_rows(g1_c, "gate1_compact")
    _check_finite_rows(g1_s, "gate1_spawn")
    _check_finite_rows(g1_a, "gate1_conformal")
    g1_checks = {
        "compact_post_cool_dF": all(r["min_dF_post_cool"] >= -1e-6 for r in g1_c),
        "compact_K_pos": all(r["K_min"] > 0.0 for r in g1_c),
        "compact_ortho": all(r["ortho_err"] <= 1e-11 for r in g1_c),
        "compact_det": all(r["det_err"] <= 1e-11 for r in g1_c),
        "compact_norm": all(r["norm_err"] <= 1e-12 for r in g1_c),
        "compact_work_balance": all(r["balance_err"] <= 1e-2 for r in g1_c),
        "compact_restore": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_c),
        "compact_refinement": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1_c),
        "spawn_post_rel_dF": all(r["min_dF_post_rel"] >= -1e-6 for r in g1_s),
        "spawn_fiber_norm": all(r["max_fiber_norm_err"] <= 1e-12 for r in g1_s),
        "spawn_zero_work_handoff": all(r["handoff_jump"] <= 1e-12 for r in g1_s),
        "spawn_K_pos": all(r["K_min"] > 0.0 for r in g1_s),
        "spawn_ortho": all(r["ortho_err"] <= 1e-11 and r["det_err"] <= 1e-11 for r in g1_s),
        "spawn_norm": all(r["norm_err"] <= 1e-12 for r in g1_s),
        "spawn_work_balance": all(r["balance_err"] <= 1e-2 for r in g1_s),
        "spawn_restore": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_s),
        "spawn_refinement": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1_s),
        "conformal_post_cool_dF": all(r["min_dF_post_cool"] >= -1e-6 for r in g1_a),
        "conformal_K_pos": all(r["K_min"] > 0.0 for r in g1_a),
        "conformal_sl2_det": all(r["sl2_det_err"] <= 1e-12 for r in g1_a),
        "conformal_unclipped_lam": all(r["max_abs_lam"] < 3.0 for r in g1_a),
        "conformal_work_balance": all(r["balance_err"] <= 1e-2 for r in g1_a),
        "conformal_restore": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_a),
        "conformal_refinement": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.90 for r in g1_a),
    }
    gates["gate1"] = {
        "pass": bool(all(g1_checks.values())),
        "checks": g1_checks,
        "compact_worst": {
            "min_dF_post_cool": min(r["min_dF_post_cool"] for r in g1_c),
            "K_min": min(r["K_min"] for r in g1_c),
            "max_ortho_err": max(r["ortho_err"] for r in g1_c),
            "max_det_err": max(r["det_err"] for r in g1_c),
            "max_balance_err": max(r["balance_err"] for r in g1_c),
            "max_refine_ratio": max(r["refine_ratio"] for r in g1_c),
            "min_refine_agree": min(r["refine_pred_agree"] for r in g1_c),
        },
        "spawn_worst": {
            "min_dF_post_rel": min(r["min_dF_post_rel"] for r in g1_s),
            "max_fiber_norm_err": max(r["max_fiber_norm_err"] for r in g1_s),
            "max_handoff_jump": max(r["handoff_jump"] for r in g1_s),
            "K_min": min(r["K_min"] for r in g1_s),
            "max_ortho_err": max(r["ortho_err"] for r in g1_s),
            "max_norm_err": max(r["norm_err"] for r in g1_s),
            "max_balance_err": max(r["balance_err"] for r in g1_s),
            "max_refine_ratio": max(r["refine_ratio"] for r in g1_s),
            "min_refine_agree": min(r["refine_pred_agree"] for r in g1_s),
        },
        "conformal_worst": {
            "min_dF_post_cool": min(r["min_dF_post_cool"] for r in g1_a),
            "K_min": min(r["K_min"] for r in g1_a),
            "max_sl2_det_err": max(r["sl2_det_err"] for r in g1_a),
            "max_abs_lam": max(r["max_abs_lam"] for r in g1_a),
            "max_balance_err": max(r["balance_err"] for r in g1_a),
            "max_refine_ratio": max(r["refine_ratio"] for r in g1_a),
            "min_refine_agree": min(r["refine_pred_agree"] for r in g1_a),
        },
    }

    # ------------------------------------------------------------------
    # GATE 2: Compact 3-Prime Primorial Tower Z_30 in SO(8) with Basin Annealing
    # ------------------------------------------------------------------
    g2_cl = raw["gate2_clean"]
    g2_co = raw["gate2_corrupt"]
    _check_finite_rows(g2_cl, "gate2_clean")
    _check_finite_rows(g2_co, "gate2_corrupt")

    g2_pooled_live = [r["live_anneal_held"] for r in g2_cl] + [r["live_anneal_held"] for r in g2_co]
    g2_pooled_rx11 = [r["rx11_unannealed_held"] for r in g2_cl] + [r["rx11_unannealed_held"] for r in g2_co]
    g2_pooled_strata = [0] * len(g2_cl) + [1] * len(g2_co)

    g2_conf_tests = apply_holm([
        paired_inference([r["live_anneal_held"] for r in g2_cl], [r["abelian_so2_anneal_held"] for r in g2_cl], "g2_clean_vs_abelian"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["live_nematic_held"] for r in g2_co], "g2_corrupt_vs_nematic"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["frozen_k_anneal_held"] for r in g2_co], "g2_corrupt_vs_frozen_k"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["ungated_clr_anneal_held"] for r in g2_co], "g2_corrupt_vs_ungated_clr"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["abelian_so2_anneal_held"] for r in g2_co], "g2_corrupt_vs_abelian"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["transition_table_held"] for r in g2_co], "g2_corrupt_vs_table"),
        paired_inference(g2_pooled_live, g2_pooled_rx11, "g2_pooled_vs_rx11_unannealed", strata=g2_pooled_strata),
    ])
    g2_by = {t["name"]: t for t in g2_conf_tests}

    g2_expl_tests = [
        paired_inference([r["live_anneal_held"] for r in g2_cl], [r["rx11_unannealed_held"] for r in g2_cl], "g2_clean_vs_rx11_unannealed"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["rx11_unannealed_held"] for r in g2_co], "g2_corrupt_vs_rx11_unannealed"),
        paired_inference([r["live_anneal_held"] for r in g2_cl], [r["live_nematic_held"] for r in g2_cl], "g2_clean_vs_nematic"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["huber_flow_held"] for r in g2_co], "g2_corrupt_vs_huber_flow"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["tukey_flow_held"] for r in g2_co], "g2_corrupt_vs_tukey_flow"),
        paired_inference([r["live_anneal_held"] for r in g2_co], [r["huber_irls_procrustes_held"] for r in g2_co], "g2_corrupt_vs_irls_procrustes"),
    ]

    g2_clean_held = float(np.mean([r["live_anneal_held"] for r in g2_cl]))
    g2_clean_comp = float(np.mean([r["live_anneal_comp"] for r in g2_cl]))
    g2_corr_held = float(np.mean([r["live_anneal_held"] for r in g2_co]))
    g2_corr_comp = float(np.mean([r["live_anneal_comp"] for r in g2_co]))
    g2_corr_wr = float(np.mean([r["live_anneal_wr"] for r in g2_co]))

    g2_checks = {
        "clean_held_ge_093": g2_clean_held >= 0.93,
        "clean_comp_ge_092": g2_clean_comp >= 0.92,
        "clean_beats_abelian": bool(g2_by["g2_clean_vs_abelian"]["p_holm"] < 0.01 and g2_by["g2_clean_vs_abelian"]["ci95_lo"] > 0.0 and g2_by["g2_clean_vs_abelian"]["mean_diff"] >= 0.20),
        "corrupt_held_ge_088": g2_corr_held >= 0.88,
        "corrupt_comp_ge_090": g2_corr_comp >= 0.90,
        "corrupt_wr_le_015": g2_corr_wr <= 0.15,
        "pooled_beats_rx11_unannealed": bool(g2_by["g2_pooled_vs_rx11_unannealed"]["p_holm"] < 0.05 and g2_by["g2_pooled_vs_rx11_unannealed"]["ci95_lo"] > 0.0),
    }
    for k in ("g2_corrupt_vs_nematic", "g2_corrupt_vs_frozen_k", "g2_corrupt_vs_ungated_clr", "g2_corrupt_vs_abelian", "g2_corrupt_vs_table"):
        t = g2_by[k]
        g2_checks[k] = bool(t["p_holm"] < 0.01 and t["ci95_lo"] > 0.0 and t["mean_diff"] >= 0.10)

    gates["gate2"] = {
        "pass": bool(all(g2_checks.values())),
        "checks": g2_checks,
        "summary": {
            "clean_live_held": g2_clean_held,
            "clean_live_comp": g2_clean_comp,
            "clean_rx11_held": float(np.mean([r["rx11_unannealed_held"] for r in g2_cl])),
            "corrupt_live_held": g2_corr_held,
            "corrupt_live_comp": g2_corr_comp,
            "corrupt_rx11_held": float(np.mean([r["rx11_unannealed_held"] for r in g2_co])),
            "corrupt_live_wr": g2_corr_wr,
        },
        "confirmatory_tests": g2_conf_tests,
        "exploratory_tests": g2_expl_tests,
    }

    # ------------------------------------------------------------------
    # GATE 3: Online Parity-Lifted Product-Bundle Prime-Fiber Spawning Z_6 (D=4) -> Z_30 (D=9)
    # ------------------------------------------------------------------
    g3 = raw["gate3_spawn"]
    _check_finite_rows(g3, "gate3_spawn")
    max_dpr = max(abs(r["delta_pr"]) for r in g3)
    max_dinfo_err = max(abs(r["delta_infonce_err"]) for r in g3)
    n_infonce_trig = sum(1 for r in g3 if r["infonce_triggered"])
    n_nematic_trig = sum(1 for r in g3 if r["nematic_triggered"])
    mean_spawn_held = float(np.mean([r["spawn_product_d9_held"] for r in g3]))
    mean_retain = float(np.mean([r["spawn_product_d9_z6_retain_r"] for r in g3]))
    mean_cold_held = float(np.mean([r["cold_d9_held"] for r in g3]))
    plasticity_gap = mean_cold_held - mean_spawn_held

    g3_conf_tests = apply_holm([
        paired_inference([r["spawn_product_d9_held"] for r in g3], [r["frozen_d4_held"] for r in g3], "g3_spawn_vs_frozen_d4"),
        paired_inference([r["spawn_product_d9_held"] for r in g3], [r["nematic_trig_held"] for r in g3], "g3_spawn_vs_nematic_trig"),
        paired_inference([r["spawn_product_d9_held"] for r in g3], [r["rx11_spawn_d8_held"] for r in g3], "g3_spawn_vs_rx11_d8"),
        paired_inference([r["spawn_product_d9_z6_retain_r"] for r in g3], [r["cold_d9_z6_retain_r"] for r in g3], "g3_retain_vs_cold_d9"),
    ])
    g3_by = {t["name"]: t for t in g3_conf_tests}
    g3_expl = [
        paired_inference([r["spawn_product_d9_held"] for r in g3], [r["spawn_direct_d9_held"] for r in g3], "g3_product_d9_vs_direct_d9_held"),
        paired_inference([r["spawn_product_d9_z6_retain_r"] for r in g3], [r["spawn_direct_d9_z6_retain_r"] for r in g3], "g3_product_d9_vs_direct_d9_retain"),
        paired_inference([r["spawn_product_d9_held"] for r in g3], [r["cold_d9_held"] for r in g3], "g3_spawn_vs_cold_d9_held"),
    ]
    g3_checks = {
        "exact_pr_invariance": max_dpr <= 1e-11,
        "exact_infonce_jump": max_dinfo_err <= 1e-11,
        "infonce_triggers_all": n_infonce_trig == len(g3),
        "nematic_triggers_none": n_nematic_trig == 0,
        "spawn_held_ge_085": mean_spawn_held >= 0.85,
        "spawn_retain_ge_085": mean_retain >= 0.85,
        "plasticity_gap_le_012": plasticity_gap <= 0.12,
        "beats_frozen_d4": bool(g3_by["g3_spawn_vs_frozen_d4"]["p_holm"] < 0.01 and g3_by["g3_spawn_vs_frozen_d4"]["ci95_lo"] > 0.0 and g3_by["g3_spawn_vs_frozen_d4"]["mean_diff"] >= 0.40),
        "beats_nematic_trig": bool(g3_by["g3_spawn_vs_nematic_trig"]["p_holm"] < 0.01 and g3_by["g3_spawn_vs_nematic_trig"]["ci95_lo"] > 0.0 and g3_by["g3_spawn_vs_nematic_trig"]["mean_diff"] >= 0.40),
        "beats_rx11_d8": bool(g3_by["g3_spawn_vs_rx11_d8"]["p_holm"] < 0.01 and g3_by["g3_spawn_vs_rx11_d8"]["ci95_lo"] > 0.0 and g3_by["g3_spawn_vs_rx11_d8"]["mean_diff"] >= 0.10),
        "retain_beats_cold_d9": bool(g3_by["g3_retain_vs_cold_d9"]["p_holm"] < 0.01 and g3_by["g3_retain_vs_cold_d9"]["ci95_lo"] > 0.0 and g3_by["g3_retain_vs_cold_d9"]["mean_diff"] >= 0.30),
    }
    gates["gate3"] = {
        "pass": bool(all(g3_checks.values())),
        "checks": g3_checks,
        "summary": {
            "max_abs_delta_pr": max_dpr,
            "max_abs_delta_infonce_err": max_dinfo_err,
            "infonce_trigger_count": n_infonce_trig,
            "nematic_trigger_count": n_nematic_trig,
            "mean_spawn_product_d9_held": mean_spawn_held,
            "mean_spawn_direct_d9_held": float(np.mean([r["spawn_direct_d9_held"] for r in g3])),
            "mean_rx11_spawn_d8_held": float(np.mean([r["rx11_spawn_d8_held"] for r in g3])),
            "mean_frozen_d4_held": float(np.mean([r["frozen_d4_held"] for r in g3])),
            "mean_cold_d9_held": mean_cold_held,
            "plasticity_gap_vs_cold": plasticity_gap,
            "mean_spawn_product_d9_retain": mean_retain,
            "mean_spawn_direct_d9_retain": float(np.mean([r["spawn_direct_d9_z6_retain_r"] for r in g3])),
            "mean_cold_d9_retain": float(np.mean([r["cold_d9_z6_retain_r"] for r in g3])),
        },
        "confirmatory_tests": g3_conf_tests,
        "exploratory_tests": g3_expl,
    }

    # ------------------------------------------------------------------
    # GATE 4: Open Unmodularized Integer Window W=30 with Conformal Scale-Width Cooling
    # ------------------------------------------------------------------
    g4_cl = raw["gate4_clean"]
    g4_co = raw["gate4_corrupt"]
    _check_finite_rows(g4_cl, "gate4_clean")
    _check_finite_rows(g4_co, "gate4_corrupt")

    g4_conf_tests = apply_holm([
        paired_inference([r["live_held"] for r in g4_co], [r["frozen_k_held"] for r in g4_co], "g4_held_vs_frozen_k"),
        paired_inference([r["live_held"] for r in g4_co], [r["ungated_clr_held"] for r in g4_co], "g4_held_vs_ungated_clr"),
        paired_inference([r["live_held_mult"] for r in g4_co], [r["mult_only_held_mult"] for r in g4_co], "g4_held_mult_vs_mult_only"),
        paired_inference([r["live_comp"] for r in g4_co], [r["compact_so8_comp"] for r in g4_co], "g4_comp_vs_compact_so8"),
        paired_inference([r["live_held"] for r in g4_co], [r["irls_aff_held"] for r in g4_co], "g4_held_vs_irls_aff"),
        paired_inference([r["live_lam_err"] for r in g4_co], [r["frozen_k_lam_err"] for r in g4_co], "g4_lam_vs_frozen_k", higher_is_better=False),
        paired_inference([r["live_lam_err"] for r in g4_co], [r["ungated_clr_lam_err"] for r in g4_co], "g4_lam_vs_ungated_clr", higher_is_better=False),
        paired_inference([r["live_lam_prime_err"] for r in g4_co], [r["mult_only_lam_prime_err"] for r in g4_co], "g4_lam_prime_vs_mult_only", higher_is_better=False),
    ])
    g4_by = {t["name"]: t for t in g4_conf_tests}
    g4_expl = [
        paired_inference([r["live_max_y"] for r in g4_cl], [r["rx11_max_y"] for r in g4_cl], "g4_clean_y_vs_rx11_fixed_sigma", higher_is_better=False),
        paired_inference([r["live_held"] for r in g4_co], [r["rx11_held"] for r in g4_co], "g4_corrupt_held_vs_rx11_fixed_sigma"),
        paired_inference([r["live_lam_err"] for r in g4_co], [r["rx11_lam_err"] for r in g4_co], "g4_corrupt_lam_vs_rx11_fixed_sigma", higher_is_better=False),
        paired_inference([r["live_max_y"] for r in g4_co], [r["rx11_max_y"] for r in g4_co], "g4_corrupt_y_vs_rx11_fixed_sigma", higher_is_better=False),
        paired_inference([r["live_held"] for r in g4_co], [r["compact_so8_held"] for r in g4_co], "g4_held_vs_compact_so8"),
        paired_inference([r["live_held_mult"] for r in g4_co], [r["compact_so8_held_mult"] for r in g4_co], "g4_held_mult_vs_compact_so8"),
        paired_inference([r["live_held"] for r in g4_co], [r["huber_sl2_held"] for r in g4_co], "g4_held_vs_huber_sl2"),
        paired_inference([r["live_held"] for r in g4_co], [r["tukey_sl2_held"] for r in g4_co], "g4_held_vs_tukey_sl2"),
    ]

    clean_ord = float(np.mean([r["live_ord"] for r in g4_cl]))
    clean_held = float(np.mean([r["live_held"] for r in g4_cl]))
    clean_lam = float(np.mean([r["live_lam_err"] for r in g4_cl]))
    clean_zsp = float(np.mean([r["live_zero_spread_units"] for r in g4_cl]))
    clean_nmae = float(np.mean([r["live_n_hat_mae"] for r in g4_cl]))
    clean_y = float(np.mean([r["live_max_y"] for r in g4_cl]))
    corr_ord = float(np.mean([r["live_ord"] for r in g4_co]))
    corr_held = float(np.mean([r["live_held"] for r in g4_co]))
    corr_held_mult = float(np.mean([r["live_held_mult"] for r in g4_co]))
    corr_comp = float(np.mean([r["live_comp"] for r in g4_co]))
    corr_lam = float(np.mean([r["live_lam_err"] for r in g4_co]))
    corr_zsp = float(np.mean([r["live_zero_spread_units"] for r in g4_co]))
    corr_nmae = float(np.mean([r["live_n_hat_mae"] for r in g4_co]))
    corr_wr = float(np.mean([r["live_wr"] for r in g4_co]))
    corr_y = float(np.mean([r["live_max_y"] for r in g4_co]))

    g4_checks = {
        "clean_ord_ge_099": clean_ord >= 0.99,
        "clean_held_ge_096": clean_held >= 0.96,
        "clean_lam_le_010": clean_lam <= 0.10,
        "clean_zero_spread_le_015": clean_zsp <= 0.15,
        "clean_n_mae_le_080": clean_nmae <= 0.80,
        "clean_y_le_001": clean_y <= 0.01,
        "corrupt_ord_ge_096": corr_ord >= 0.96,
        "corrupt_held_ge_082": corr_held >= 0.82,
        "corrupt_lam_le_024": corr_lam <= 0.24,
        "corrupt_zero_spread_le_100": corr_zsp <= 1.00,
        "corrupt_n_mae_le_220": corr_nmae <= 2.20,
        "corrupt_wr_le_020": corr_wr <= 0.20,
        "corrupt_y_le_005": corr_y <= 0.05,
    }
    for k in ("g4_held_vs_frozen_k", "g4_held_vs_ungated_clr", "g4_held_mult_vs_mult_only", "g4_comp_vs_compact_so8", "g4_held_vs_irls_aff"):
        t = g4_by[k]
        g4_checks[k] = bool(t["p_holm"] < 0.01 and t["ci95_lo"] > 0.0 and t["mean_diff"] >= 0.15)
    for k in ("g4_lam_vs_frozen_k", "g4_lam_vs_ungated_clr", "g4_lam_prime_vs_mult_only"):
        t = g4_by[k]
        g4_checks[k] = bool(t["p_holm"] < 0.01 and t["ci95_lo"] > 0.0)

    gates["gate4"] = {
        "pass": bool(all(g4_checks.values())),
        "checks": g4_checks,
        "summary": {
            "clean_ord": clean_ord,
            "clean_held": clean_held,
            "clean_lam_err": clean_lam,
            "clean_zero_spread_units": clean_zsp,
            "clean_n_hat_mae": clean_nmae,
            "clean_max_y": clean_y,
            "clean_rx11_max_y": float(np.mean([r["rx11_max_y"] for r in g4_cl])),
            "corrupt_ord": corr_ord,
            "corrupt_held": corr_held,
            "corrupt_held_mult": corr_held_mult,
            "corrupt_comp": corr_comp,
            "corrupt_lam_err": corr_lam,
            "corrupt_zero_spread_units": corr_zsp,
            "corrupt_n_hat_mae": corr_nmae,
            "corrupt_wr": corr_wr,
            "corrupt_max_y": corr_y,
            "corrupt_rx11_held": float(np.mean([r["rx11_held"] for r in g4_co])),
            "corrupt_rx11_lam_err": float(np.mean([r["rx11_lam_err"] for r in g4_co])),
            "compact_so8_mean_comp": float(np.mean([r["compact_so8_comp"] for r in g4_co])),
            "compact_so8_mean_held_mult": float(np.mean([r["compact_so8_held_mult"] for r in g4_co])),
        },
        "confirmatory_tests": g4_conf_tests,
        "exploratory_tests": g4_expl,
    }

    # ------------------------------------------------------------------
    # GATE 5: Matched Causal Bond-Memory Fork on Corrupted Open W=30
    # ------------------------------------------------------------------
    g5 = raw["gate5_fork"]
    _check_finite_rows(g5, "gate5_fork")
    g5_conf_tests = apply_holm([
        paired_inference([r["preserved_held"] for r in g5], [r["scrambled_held"] for r in g5], "g5_preserved_vs_scrambled_held"),
        paired_inference([r["preserved_ord"] for r in g5], [r["scrambled_ord"] for r in g5], "g5_preserved_vs_scrambled_ord"),
        paired_inference([r["preserved_lam_err"] for r in g5], [r["scrambled_lam_err"] for r in g5], "g5_preserved_vs_scrambled_lam", higher_is_better=False),
        paired_inference([r["live_fork_held"] for r in g5], [r["scrambled_held"] for r in g5], "g5_live_fork_vs_scrambled_held"),
    ])
    g5_by = {t["name"]: t for t in g5_conf_tests}
    g5_checks = {
        "preserved_beats_scrambled_held": bool(g5_by["g5_preserved_vs_scrambled_held"]["p_holm"] < 0.01 and g5_by["g5_preserved_vs_scrambled_held"]["ci95_lo"] > 0.0 and g5_by["g5_preserved_vs_scrambled_held"]["mean_diff"] >= 0.25),
        "preserved_beats_scrambled_ord": bool(g5_by["g5_preserved_vs_scrambled_ord"]["p_holm"] < 0.01 and g5_by["g5_preserved_vs_scrambled_ord"]["ci95_lo"] > 0.0 and g5_by["g5_preserved_vs_scrambled_ord"]["mean_diff"] >= 0.05),
        "preserved_beats_scrambled_lam": bool(g5_by["g5_preserved_vs_scrambled_lam"]["p_holm"] < 0.01 and g5_by["g5_preserved_vs_scrambled_lam"]["ci95_lo"] > 0.0),
        "live_fork_beats_scrambled_held": bool(g5_by["g5_live_fork_vs_scrambled_held"]["p_holm"] < 0.01 and g5_by["g5_live_fork_vs_scrambled_held"]["ci95_lo"] > 0.0 and g5_by["g5_live_fork_vs_scrambled_held"]["mean_diff"] >= 0.25),
        "restored_zero_diff": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g5),
    }
    gates["gate5"] = {
        "pass": bool(all(g5_checks.values())),
        "checks": g5_checks,
        "summary": {
            "mean_preserved_held": float(np.mean([r["preserved_held"] for r in g5])),
            "mean_live_fork_held": float(np.mean([r["live_fork_held"] for r in g5])),
            "mean_scrambled_held": float(np.mean([r["scrambled_held"] for r in g5])),
            "mean_preserved_ord": float(np.mean([r["preserved_ord"] for r in g5])),
            "mean_scrambled_ord": float(np.mean([r["scrambled_ord"] for r in g5])),
            "mean_preserved_lam_err": float(np.mean([r["preserved_lam_err"] for r in g5])),
            "mean_scrambled_lam_err": float(np.mean([r["scrambled_lam_err"] for r in g5])),
        },
        "confirmatory_tests": g5_conf_tests,
    }

    # ------------------------------------------------------------------
    # GATE 6: Joint Adelic Crystal Aff+(R) x SO(8) with Unified Basin Annealing (25% lies)
    # ------------------------------------------------------------------
    g6 = raw["gate6_adelic"]
    _check_finite_rows(g6, "gate6_adelic")
    g6_conf_tests = apply_holm([
        paired_inference([r["live_arch_held"] for r in g6], [r["frozen_arch_held"] for r in g6], "g6_arch_vs_frozen_k"),
        paired_inference([r["live_fin_cos"] for r in g6], [r["frozen_fin_cos"] for r in g6], "g6_fin_cos_vs_frozen_k"),
        paired_inference([r["live_fin_held"] for r in g6], [r["rx11_fin_held"] for r in g6], "g6_fin_held_vs_rx11_unannealed"),
    ])
    g6_by = {t["name"]: t for t in g6_conf_tests}
    g6_expl = [
        paired_inference([r["live_fin_held"] for r in g6], [r["frozen_fin_held"] for r in g6], "g6_fin_held_vs_frozen_k"),
        paired_inference([r["live_arch_held"] for r in g6], [r["decoupled_arch_held"] for r in g6], "g6_arch_vs_decoupled"),
        paired_inference([r["live_fin_held"] for r in g6], [r["decoupled_fin_held"] for r in g6], "g6_fin_vs_decoupled"),
        paired_inference([r["live_arch_held"] for r in g6], [r["rx11_arch_held"] for r in g6], "g6_arch_vs_rx11_unannealed"),
    ]
    g6_arch = float(np.mean([r["live_arch_held"] for r in g6]))
    g6_ord = float(np.mean([r["live_ord"] for r in g6]))
    g6_lam = float(np.mean([r["live_lam_err"] for r in g6]))
    g6_fin = float(np.mean([r["live_fin_held"] for r in g6]))
    g6_fin_cos = float(np.mean([r["live_fin_cos"] for r in g6]))
    g6_wsh = float(np.mean([r["live_w_sh"] for r in g6]))
    g6_lerr = float(np.mean([r["live_adelic_log_ratio_err"] for r in g6]))
    g6_nval = float(np.mean([r["live_adelic_log_ratio_n_valid"] for r in g6]))

    g6_checks = {
        "arch_held_ge_085": g6_arch >= 0.85,
        "arch_ord_ge_095": g6_ord >= 0.95,
        "arch_lam_le_026": g6_lam <= 0.26,
        "fin_held_ge_088": g6_fin >= 0.88,
        "fin_cos_ge_096": g6_fin_cos >= 0.96,
        "shared_w_lie_le_015": g6_wsh <= 0.15,
        "adelic_log_ratio_err_le_030": g6_lerr <= 0.30 and g6_nval >= 4.0,
        "beats_frozen_arch": bool(g6_by["g6_arch_vs_frozen_k"]["p_holm"] < 0.01 and g6_by["g6_arch_vs_frozen_k"]["ci95_lo"] > 0.0 and g6_by["g6_arch_vs_frozen_k"]["mean_diff"] >= 0.15),
        "beats_frozen_fin_cos": bool(g6_by["g6_fin_cos_vs_frozen_k"]["p_holm"] < 0.01 and g6_by["g6_fin_cos_vs_frozen_k"]["ci95_lo"] > 0.0),
        "beats_rx11_fin_held": bool(g6_by["g6_fin_held_vs_rx11_unannealed"]["p_holm"] < 0.05 and g6_by["g6_fin_held_vs_rx11_unannealed"]["ci95_lo"] > 0.0),
    }
    gates["gate6"] = {
        "pass": bool(all(g6_checks.values())),
        "checks": g6_checks,
        "summary": {
            "mean_live_arch_held": g6_arch,
            "mean_live_ord": g6_ord,
            "mean_live_lam_err": g6_lam,
            "mean_live_fin_held": g6_fin,
            "mean_live_fin_cos": g6_fin_cos,
            "mean_live_w_sh": g6_wsh,
            "mean_live_adelic_log_ratio_err": g6_lerr,
            "mean_live_adelic_log_ratio_n_valid": g6_nval,
            "mean_rx11_fin_held": float(np.mean([r["rx11_fin_held"] for r in g6])),
            "mean_frozen_arch_held": float(np.mean([r["frozen_arch_held"] for r in g6])),
            "mean_frozen_fin_held": float(np.mean([r["frozen_fin_held"] for r in g6])),
            "mean_frozen_fin_cos": float(np.mean([r["frozen_fin_cos"] for r in g6])),
            "mean_decoupled_arch_held": float(np.mean([r["decoupled_arch_held"] for r in g6])),
            "mean_decoupled_fin_held": float(np.mean([r["decoupled_fin_held"] for r in g6])),
        },
        "confirmatory_tests": g6_conf_tests,
        "exploratory_tests": g6_expl,
    }

    overall_pass = all(gates[f"gate{i}"]["pass"] for i in range(1, 7))
    return {
        "experiment": "R-X12",
        "overall_pass": bool(overall_pass),
        "gates_passed": sum(1 for i in range(1, 7) if gates[f"gate{i}"]["pass"]),
        "gates_total": 6,
        "gates": gates,
    }
