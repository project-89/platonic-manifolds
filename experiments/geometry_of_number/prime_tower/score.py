"""Minimal, degenerate-safe statistical inference and pre-registered gate evaluator for R-X11."""
import hashlib
import math
from typing import Dict, List, Sequence, Tuple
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
) -> Dict[str, float]:
    """Finite-sample exact paired inference (zero symmetry/normality assumption, degenerate-safe).

    Primary p-value: exact one-sided binomial sign test on non-zero paired differences
    H_0: P(d_i > 0 | d_i != 0) <= 0.5.
    Companion effect size: mean/median paired gain + deterministic 95% percentile bootstrap CI
    + one-sided Wilcoxon signed-rank p-value (handles all-zero / constant-positive gracefully).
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

    # Treat floating noise <= 1e-14 as exact tie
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
        # Wilcoxon signed-rank (degenerate-safe if all nz have identical positive magnitude)
        if n_loss == 0 and n_win > 0:
            p_wilcoxon = float(0.5 ** n_nz)
        elif n_win == 0 and n_loss > 0:
            p_wilcoxon = 1.0
        else:
            p_wilcoxon = float(wilcoxon(nz, alternative="greater", zero_method="wilcox").pvalue)

    rng = np.random.default_rng(_det_seed(name))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(d[idx], axis=1)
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
    """Apply Holm-Bonferroni step-down adjustment across a family of tests."""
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
    # GATE 1: Physics Fidelity, Conservation, Restoration & Refinement
    # ------------------------------------------------------------------
    g1_c = raw["gate1_compact"]
    g1_a = raw["gate1_conformal"]
    _check_finite_rows(g1_c, "gate1_compact")
    _check_finite_rows(g1_a, "gate1_conformal")
    g1_checks = {
        "compact_min_dF": all(r["min_dF"] >= -1e-6 for r in g1_c),
        "compact_K_pos": all(r["K_min"] > 0.0 for r in g1_c),
        "compact_ortho": all(r["ortho_err"] <= 1e-11 for r in g1_c),
        "compact_det": all(r["det_err"] <= 1e-11 for r in g1_c),
        "compact_norm": all(r["norm_err"] <= 1e-12 for r in g1_c),
        "compact_balance": all(r["balance_err"] <= 1e-2 for r in g1_c),
        "compact_restore": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_c),
        "compact_refinement": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.95 for r in g1_c),
        "conformal_min_dF": all(r["min_dF"] >= -1e-6 for r in g1_a),
        "conformal_K_pos": all(r["K_min"] > 0.0 for r in g1_a),
        "conformal_sl2_det": all(r["sl2_det_err"] <= 1e-12 for r in g1_a),
        "conformal_unclipped_lam": all(r["max_abs_lam"] < 3.0 for r in g1_a),
        "conformal_balance": all(r["balance_err"] <= 1e-2 for r in g1_a),
        "conformal_restore": all(r["restore_state_diff"] == 0.0 and r["restore_F_diff"] == 0.0 for r in g1_a),
        "conformal_refinement": all(r["refine_ratio"] < 0.50 and r["refine_pred_agree"] >= 0.95 for r in g1_a),
    }
    gates["gate1"] = {
        "pass": bool(all(g1_checks.values())),
        "checks": g1_checks,
        "compact_worst": {
            "min_dF": min(r["min_dF"] for r in g1_c),
            "K_min": min(r["K_min"] for r in g1_c),
            "max_ortho_err": max(r["ortho_err"] for r in g1_c),
            "max_det_err": max(r["det_err"] for r in g1_c),
            "max_norm_err": max(r["norm_err"] for r in g1_c),
            "max_balance_err": max(r["balance_err"] for r in g1_c),
            "max_refine_ratio": max(r["refine_ratio"] for r in g1_c),
            "min_refine_agree": min(r["refine_pred_agree"] for r in g1_c),
        },
        "conformal_worst": {
            "min_dF": min(r["min_dF"] for r in g1_a),
            "K_min": min(r["K_min"] for r in g1_a),
            "max_sl2_det_err": max(r["sl2_det_err"] for r in g1_a),
            "max_abs_lam": max(r["max_abs_lam"] for r in g1_a),
            "max_balance_err": max(r["balance_err"] for r in g1_a),
            "max_refine_ratio": max(r["refine_ratio"] for r in g1_a),
            "min_refine_agree": min(r["refine_pred_agree"] for r in g1_a),
        },
    }

    # ------------------------------------------------------------------
    # GATE 2: Compact 3-Prime Primorial Tower Z_30 (Clean + 20% Corrupt)
    # ------------------------------------------------------------------
    g2_cl = raw["gate2_clean"]
    g2_co = raw["gate2_corrupt"]
    _check_finite_rows(g2_cl, "gate2_clean")
    _check_finite_rows(g2_co, "gate2_corrupt")

    g2_conf_tests = [
        paired_inference([r["live_infonce_held"] for r in g2_cl], [r["abelian_so2_infonce_held"] for r in g2_cl], "g2_clean_vs_abelian"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["live_nematic_held"] for r in g2_co], "g2_corrupt_vs_nematic"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["frozen_k_infonce_held"] for r in g2_co], "g2_corrupt_vs_frozen_k"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["ungated_clr_infonce_held"] for r in g2_co], "g2_corrupt_vs_ungated_clr"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["abelian_so2_infonce_held"] for r in g2_co], "g2_corrupt_vs_abelian"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["transition_table_held"] for r in g2_co], "g2_corrupt_vs_table"),
    ]
    g2_conf_tests = apply_holm(g2_conf_tests)
    g2_by_name = {t["name"]: t for t in g2_conf_tests}

    g2_expl_tests = [
        paired_inference([r["live_infonce_held"] for r in g2_cl], [r["live_nematic_held"] for r in g2_cl], "g2_clean_vs_nematic_matched"),
        paired_inference([r["live_infonce_held"] for r in g2_cl], [r["live_nematic_strong_held"] for r in g2_cl], "g2_clean_vs_nematic_strong"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["live_nematic_strong_held"] for r in g2_co], "g2_corrupt_vs_nematic_strong"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["live_infonce_soft_clr_held"] for r in g2_co], "g2_corrupt_vs_soft_clr"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["huber_flow_infonce_held"] for r in g2_co], "g2_corrupt_vs_huber_flow"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["tukey_flow_infonce_held"] for r in g2_co], "g2_corrupt_vs_tukey_flow"),
        paired_inference([r["live_infonce_held"] for r in g2_co], [r["huber_irls_procrustes_held"] for r in g2_co], "g2_corrupt_vs_irls_procrustes"),
    ]

    g2_clean_held = float(np.mean([r["live_infonce_held"] for r in g2_cl]))
    g2_clean_comp = float(np.mean([r["live_infonce_comp"] for r in g2_cl]))
    g2_corr_held = float(np.mean([r["live_infonce_held"] for r in g2_co]))
    g2_corr_comp = float(np.mean([r["live_infonce_comp"] for r in g2_co]))
    g2_corr_wr = float(np.mean([r["live_infonce_wr"] for r in g2_co]))

    g2_checks = {
        "clean_held_ge_090": g2_clean_held >= 0.90,
        "clean_comp_ge_090": g2_clean_comp >= 0.90,
        "clean_beats_abelian": (g2_by_name["g2_clean_vs_abelian"]["p_holm"] < 0.01 and g2_by_name["g2_clean_vs_abelian"]["ci95_lo"] > 0.0 and g2_by_name["g2_clean_vs_abelian"]["mean_diff"] >= 0.20),
        "corrupt_held_ge_085": g2_corr_held >= 0.85,
        "corrupt_comp_ge_085": g2_corr_comp >= 0.85,
        "corrupt_wr_le_015": g2_corr_wr <= 0.15,
    }
    for k in ("g2_corrupt_vs_nematic", "g2_corrupt_vs_frozen_k", "g2_corrupt_vs_ungated_clr", "g2_corrupt_vs_abelian", "g2_corrupt_vs_table"):
        t = g2_by_name[k]
        g2_checks[k] = bool(t["p_holm"] < 0.01 and t["ci95_lo"] > 0.0 and t["mean_diff"] >= 0.10)

    gates["gate2"] = {
        "pass": bool(all(g2_checks.values())),
        "checks": g2_checks,
        "summary": {
            "clean_live_held": g2_clean_held,
            "clean_live_comp": g2_clean_comp,
            "corrupt_live_held": g2_corr_held,
            "corrupt_live_comp": g2_corr_comp,
            "corrupt_live_wr": g2_corr_wr,
        },
        "confirmatory_tests": g2_conf_tests,
        "exploratory_tests": g2_expl_tests,
    }

    # ------------------------------------------------------------------
    # GATE 3: Online Prime-Fiber Spawning Z_6 (D=4) -> Z_30 (D=8)
    # ------------------------------------------------------------------
    g3 = raw["gate3_spawn"]
    _check_finite_rows(g3, "gate3_spawn")
    max_dpr = max(abs(r["delta_pr"]) for r in g3)
    max_dinfo_err = max(abs(r["delta_infonce_err"]) for r in g3)
    n_infonce_trig = sum(1 for r in g3 if r["infonce_triggered"])
    n_nematic_trig = sum(1 for r in g3 if r["nematic_triggered"])
    mean_retain = float(np.mean([r["spawn_z6_retain_r"] for r in g3]))

    g3_conf_tests = apply_holm([
        paired_inference([r["spawn_held"] for r in g3], [r["frozen_d4_held"] for r in g3], "g3_spawn_vs_frozen_d4"),
        paired_inference([r["spawn_held"] for r in g3], [r["nematic_trig_held"] for r in g3], "g3_spawn_vs_nematic_trig"),
        paired_inference([r["spawn_z6_retain_r"] for r in g3], [r["cold_d8_z6_retain_r"] for r in g3], "g3_retain_vs_cold_d8"),
    ])
    g3_by = {t["name"]: t for t in g3_conf_tests}
    g3_expl = [
        paired_inference([r["spawn_held"] for r in g3], [r["cold_d8_held"] for r in g3], "g3_spawn_held_vs_cold_d8"),
    ]
    g3_checks = {
        "exact_pr_invariance": max_dpr <= 1e-11,
        "exact_infonce_jump": max_dinfo_err <= 1e-11,
        "infonce_triggers_all": n_infonce_trig == len(g3),
        "nematic_triggers_none": n_nematic_trig == 0,
        "beats_frozen_d4": bool(g3_by["g3_spawn_vs_frozen_d4"]["p_holm"] < 0.01 and g3_by["g3_spawn_vs_frozen_d4"]["ci95_lo"] > 0.0 and g3_by["g3_spawn_vs_frozen_d4"]["mean_diff"] >= 0.30),
        "beats_nematic_trig": bool(g3_by["g3_spawn_vs_nematic_trig"]["p_holm"] < 0.01 and g3_by["g3_spawn_vs_nematic_trig"]["ci95_lo"] > 0.0 and g3_by["g3_spawn_vs_nematic_trig"]["mean_diff"] >= 0.30),
        "retain_beats_cold_d8": bool(g3_by["g3_retain_vs_cold_d8"]["p_holm"] < 0.01 and g3_by["g3_retain_vs_cold_d8"]["ci95_lo"] > 0.0 and g3_by["g3_retain_vs_cold_d8"]["mean_diff"] >= 0.30 and mean_retain >= 0.70),
    }
    gates["gate3"] = {
        "pass": bool(all(g3_checks.values())),
        "checks": g3_checks,
        "summary": {
            "max_abs_delta_pr": max_dpr,
            "max_abs_delta_infonce_err": max_dinfo_err,
            "infonce_trigger_count": n_infonce_trig,
            "nematic_trigger_count": n_nematic_trig,
            "mean_spawn_held": float(np.mean([r["spawn_held"] for r in g3])),
            "mean_frozen_d4_held": float(np.mean([r["frozen_d4_held"] for r in g3])),
            "mean_cold_d8_held": float(np.mean([r["cold_d8_held"] for r in g3])),
            "mean_spawn_z6_retain_r": mean_retain,
            "mean_cold_d8_z6_retain_r": float(np.mean([r["cold_d8_z6_retain_r"] for r in g3])),
        },
        "confirmatory_tests": g3_conf_tests,
        "exploratory_tests": g3_expl,
    }

    # ------------------------------------------------------------------
    # GATE 4: Open Unmodularized Integer Window W=30 (2D Conformal SL2)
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
        paired_inference([r["live_held"] for r in g4_co], [r["mult_only_held"] for r in g4_co], "g4_held_all_vs_mult_only_missing_op_diag"),
        paired_inference([r["live_held"] for r in g4_co], [r["compact_so8_held"] for r in g4_co], "g4_held_vs_compact_so8"),
        paired_inference([r["live_held_mult"] for r in g4_co], [r["compact_so8_held_mult"] for r in g4_co], "g4_held_mult_vs_compact_so8"),
        paired_inference([r["live_held"] for r in g4_co], [r["huber_sl2_held"] for r in g4_co], "g4_held_vs_huber_sl2"),
        paired_inference([r["live_held"] for r in g4_co], [r["tukey_sl2_held"] for r in g4_co], "g4_held_vs_tukey_sl2"),
        paired_inference([r["live_lam_err"] for r in g4_co], [r["huber_sl2_lam_err"] for r in g4_co], "g4_lam_vs_huber_sl2", higher_is_better=False),
        paired_inference([r["live_lam_err"] for r in g4_co], [r["tukey_sl2_lam_err"] for r in g4_co], "g4_lam_vs_tukey_sl2", higher_is_better=False),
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
        "clean_ord_ge_098": clean_ord >= 0.98,
        "clean_held_ge_090": clean_held >= 0.90,
        "clean_lam_le_012": clean_lam <= 0.12,
        "clean_zero_spread_le_050": clean_zsp <= 0.50,
        "clean_n_mae_le_150": clean_nmae <= 1.50,
        "clean_y_le_001": clean_y <= 0.01,
        "corrupt_ord_ge_092": corr_ord >= 0.92,
        "corrupt_held_ge_075": corr_held >= 0.75,
        "corrupt_lam_le_025": corr_lam <= 0.25,
        "corrupt_zero_spread_le_150": corr_zsp <= 1.50,
        "corrupt_n_mae_le_250": corr_nmae <= 2.50,
        "corrupt_wr_le_025": corr_wr <= 0.25,
        "corrupt_y_le_008": corr_y <= 0.08,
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
            "corrupt_ord": corr_ord,
            "corrupt_held": corr_held,
            "corrupt_held_mult": corr_held_mult,
            "corrupt_comp": corr_comp,
            "corrupt_lam_err": corr_lam,
            "corrupt_zero_spread_units": corr_zsp,
            "corrupt_n_hat_mae": corr_nmae,
            "corrupt_wr": corr_wr,
            "corrupt_max_y": corr_y,
            "compact_so8_mean_comp": float(np.mean([r["compact_so8_comp"] for r in g4_co])),
            "compact_so8_mean_held_mult": float(np.mean([r["compact_so8_held_mult"] for r in g4_co])),
            "compact_so8_structural_log_det_err": float(np.mean([r["compact_so8_log_det_max_err"] for r in g4_co])),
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
        "preserved_beats_scrambled_held": bool(g5_by["g5_preserved_vs_scrambled_held"]["p_holm"] < 0.01 and g5_by["g5_preserved_vs_scrambled_held"]["ci95_lo"] > 0.0 and g5_by["g5_preserved_vs_scrambled_held"]["mean_diff"] >= 0.20),
        "preserved_beats_scrambled_ord": bool(g5_by["g5_preserved_vs_scrambled_ord"]["p_holm"] < 0.01 and g5_by["g5_preserved_vs_scrambled_ord"]["ci95_lo"] > 0.0 and g5_by["g5_preserved_vs_scrambled_ord"]["mean_diff"] >= 0.05),
        "preserved_beats_scrambled_lam": bool(g5_by["g5_preserved_vs_scrambled_lam"]["p_holm"] < 0.01 and g5_by["g5_preserved_vs_scrambled_lam"]["ci95_lo"] > 0.0),
        "live_fork_beats_scrambled_held": bool(g5_by["g5_live_fork_vs_scrambled_held"]["p_holm"] < 0.01 and g5_by["g5_live_fork_vs_scrambled_held"]["ci95_lo"] > 0.0 and g5_by["g5_live_fork_vs_scrambled_held"]["mean_diff"] >= 0.20),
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
    # GATE 6: Joint Adelic Crystal (Aff+(R) x SO(8) Shared Living CLR)
    # ------------------------------------------------------------------
    g6 = raw["gate6_adelic"]
    _check_finite_rows(g6, "gate6_adelic")
    g6_conf_tests = apply_holm([
        paired_inference([r["live_arch_held"] for r in g6], [r["frozen_arch_held"] for r in g6], "g6_arch_held_vs_frozen"),
        paired_inference([r["live_fin_held"] for r in g6], [r["frozen_fin_held"] for r in g6], "g6_fin_held_vs_frozen"),
    ])
    g6_by = {t["name"]: t for t in g6_conf_tests}
    g6_expl = [
        paired_inference([r["live_arch_held"] for r in g6], [r["decoupled_arch_held"] for r in g6], "g6_arch_held_vs_decoupled"),
        paired_inference([r["live_fin_held"] for r in g6], [r["decoupled_fin_held"] for r in g6], "g6_fin_held_vs_decoupled"),
    ]
    g6_arch = float(np.mean([r["live_arch_held"] for r in g6]))
    g6_ord = float(np.mean([r["live_ord"] for r in g6]))
    g6_fin = float(np.mean([r["live_fin_held"] for r in g6]))
    g6_wsh = float(np.mean([r["live_w_sh"] for r in g6]))

    g6_checks = {
        "arch_held_ge_075": g6_arch >= 0.75,
        "ord_ge_090": g6_ord >= 0.90,
        "fin_held_ge_075": g6_fin >= 0.75,
        "w_sh_le_020": g6_wsh <= 0.20,
        "beats_frozen_arch": bool(g6_by["g6_arch_held_vs_frozen"]["p_holm"] < 0.01 and g6_by["g6_arch_held_vs_frozen"]["ci95_lo"] > 0.0 and g6_by["g6_arch_held_vs_frozen"]["mean_diff"] >= 0.15),
        "beats_frozen_fin": bool(g6_by["g6_fin_held_vs_frozen"]["p_holm"] < 0.01 and g6_by["g6_fin_held_vs_frozen"]["ci95_lo"] > 0.0 and g6_by["g6_fin_held_vs_frozen"]["mean_diff"] >= 0.15),
    }
    gates["gate6"] = {
        "pass": bool(all(g6_checks.values())),
        "checks": g6_checks,
        "summary": {
            "mean_live_arch_held": g6_arch,
            "mean_live_ord": g6_ord,
            "mean_live_lam_err": float(np.mean([r["live_lam_err"] for r in g6])),
            "mean_live_fin_held": g6_fin,
            "mean_live_w_sh": g6_wsh,
            "mean_live_adelic_log_ratio_err": float(np.mean([r["live_adelic_log_ratio_err"] for r in g6])),
            "mean_live_adelic_log_ratio_n_valid": float(np.mean([r["live_adelic_log_ratio_n_valid"] for r in g6])),
            "mean_frozen_arch_held": float(np.mean([r["frozen_arch_held"] for r in g6])),
            "mean_frozen_fin_held": float(np.mean([r["frozen_fin_held"] for r in g6])),
            "mean_decoupled_arch_held": float(np.mean([r["decoupled_arch_held"] for r in g6])),
            "mean_decoupled_fin_held": float(np.mean([r["decoupled_fin_held"] for r in g6])),
        },
        "confirmatory_tests": g6_conf_tests,
        "exploratory_tests": g6_expl,
    }

    overall_pass = all(g["pass"] for g in gates.values())
    return {
        "overall_pass": bool(overall_pass),
        "gates_passed": sum(1 for g in gates.values() if g["pass"]),
        "gates_total": len(gates),
        "gates": gates,
    }
