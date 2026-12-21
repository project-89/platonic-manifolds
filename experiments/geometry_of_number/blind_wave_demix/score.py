"""Pre-registered statistical evaluator for Experiment R-J1 Panel 1.

4 Focused, Properly Powered Primary Confirmatory Gates:
  - Gate 1: First Laws, Variational env-Gated Chain Rule, Mirror +-Omega & Galois Exact Lock,
            Zero-Clamp Autonomous Lyapunov & Full-Window RK2 Convergence on BOTH bridge (Z_30, Z_42)
            AND blind de-mixing (Z_30) ODEs (31 literal checks)
  - Gate 2: Zero-Clamp Heavy-Corruption Co-Evolution vs. Post-Hoc Wave Fit & Scrambled Sham
            on Z_30 (35% open / 25% clock lies, n = 24, Holm-4 primary family + med_ae & post_hoc
            diagnostics + inferential bootstrap non-inferiority CIs on arch_held & fin_held; 10 checks)
  - Gate 3: Euler x Riemann Panel C — Blind 50/50 Coherent Galois-11 (11n+5 mod 30) Two-Wave De-Mixing
            (Z_30, S=7 rank-deficient local seed -> exact 1:1 24 vs 24 union, n = 24, Holm-4; 10 checks)
  - Gate 4: Euler x Riemann Panel C — Blind 50/50 Coherent Mirror (31 - n) Two-Wave De-Mixing
            (Z_30, S=7 rank-deficient local seed -> exact 1:1 24 vs 24 union, n = 24, Holm-4; 10 checks)
Total: 61 literal primary checks + full transparent Diagnostic Tier.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Tuple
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
    """Paired exact one-sided sign test + companion Wilcoxon + deterministic bootstrap 95% CI."""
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
        w_method = "exact" if len(np.unique(np.abs(nz))) == len(nz) else "approx"
        p_wilc = float(wilcoxon(nz, alternative="greater", zero_method="wilcox", method=w_method).pvalue)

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


def evaluate_gate1(g1: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 1: First Laws, Variational env-Gated Chain Rule, Mirror & Galois Exact Laws,
    Zero-Clamp Autonomous Lyapunov & Full-Window RK2 Convergence (31 literal checks)."""
    fr = g1["frechet"]
    gi = g1["gauge"]
    mg = g1["mirror_galois"]
    vg = g1["variational_env_grad"]
    z30 = g1["z30"]
    z42 = g1["z42"]
    dmx = g1["demix_z30"]

    max_fr = max(
        fr["D8"]["err_x"], fr["D8"]["err_Q"], fr["D8"]["err_Om"],
        fr["D12"]["err_x"], fr["D12"]["err_Q"], fr["D12"]["err_Om"],
        fr["zero_Om"]["err_x"], fr["zero_Om"]["err_Q"], fr["zero_Om"]["err_Om"],
    )
    max_gi = max(gi["translation_err"], gi["dilation_err"], gi["rotation_err"], gi["permutation_err"])
    max_mg = max(
        mg["mirror_equiv_err"], mg["mirror_zero_grad_err"],
        mg["galois11_lock_err"], mg["galois5_lock_err"],
    )
    max_vg = max(vg["err_train_dir"], vg["err_held_dir"], vg["err_shape_dir"])

    checks: Dict[str, bool] = {
        "frechet_exact": bool(max_fr <= 1e-8),
        "gauge_invariance_exact": bool(max_gi <= 1e-12),
        "variational_env_grad_exact": bool(max_vg <= 1e-5),
        "mirror_equivariance_and_zero_origin_exact": bool(
            mg["mirror_equiv_err"] <= 1e-12 and mg["mirror_zero_grad_err"] <= 1e-12
        ),
        "galois_exact_lock": bool(
            mg["galois11_lock_err"] <= 1e-12 and mg["galois5_lock_err"] <= 1e-12
        ),
    }
    summ: Dict[str, Any] = {
        "frechet_max_err": float(max_fr),
        "gauge_max_err": float(max_gi),
        "variational_env_grad_max_err": float(max_vg),
        "mirror_galois_max_err": float(max_mg),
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

    # Blind de-mixing ODE autonomous Lyapunov & RK2 convergence (Z_30, n=3)
    d_skw = max(float(r["skew_err"]) for r in dmx)
    d_kmin = min(float(r["K_min"]) for r in dmx)
    d_wauto = max(float(r["work_auto"]) for r in dmx)
    d_bal = max(float(r["balance_err"]) for r in dmx)
    d_mindf = min(float(r["min_dF_post"]) for r in dmx)
    d_ref = max(float(r["refine_ratio"]) for r in dmx)

    checks["demix_skew"] = bool(d_skw <= 1e-14)
    checks["demix_K_pos"] = bool(d_kmin > 0.0 and math.isfinite(d_kmin))
    checks["demix_zero_work_auto"] = bool(d_wauto == 0.0)
    checks["demix_work_balance"] = bool(d_bal <= 1e-4)
    checks["demix_monotone_auto"] = bool(d_mindf >= -1e-6)
    checks["demix_rk2_full_auto_refine"] = bool(d_ref <= 0.30)

    summ["demix_max_work_auto"] = d_wauto
    summ["demix_max_balance_err"] = d_bal
    summ["demix_min_dF_post"] = d_mindf
    summ["demix_min_K"] = d_kmin
    summ["demix_max_refine_ratio"] = d_ref

    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate2(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 2: Zero-Clamp Heavy-Corruption Co-Evolution vs. Post-Hoc Wave Fit & Scrambled Sham
    (Z_30, 35% open / 25% clock lies, n = 24, 6 held sites; 10 primary checks)."""
    t_cw = paired_test(_col(rows, "one_wave_c_wave"), _col(rows, "shuffled_c_wave"), "g2_c_wave_vs_shuffled", True, "mean")
    t_kw = paired_test(_col(rows, "one_wave_K_wave"), _col(rows, "shuffled_K_wave"), "g2_K_wave_vs_shuffled", True, "mean")
    t_ht = paired_test(_col(rows, "one_wave_held_trans"), _col(rows, "shuffled_held_trans"), "g2_held_trans_vs_shuffled", True, "mean")
    t_lm = paired_test(_col(rows, "one_wave_lam_err"), _col(rows, "decoupled_lam_err"), "g2_lam_err_vs_decoupled", False, "median")
    tests = apply_holm([t_cw, t_kw, t_ht, t_lm])

    # Inferential bootstrap 95% CIs on arch_held and fin_held non-inferiority (closing R-X17 Guardrail #4)
    t_arch_ni = paired_test(_col(rows, "one_wave_arch_held"), _col(rows, "decoupled_arch_held"), "g2_diag_arch_vs_decoupled", True, "mean")
    t_fin_ni = paired_test(_col(rows, "one_wave_fin_held"), _col(rows, "decoupled_fin_held"), "g2_diag_fin_vs_decoupled", True, "mean")

    diagnostics = [
        paired_test(_col(rows, "one_wave_med_ae"), _col(rows, "decoupled_med_ae"), "g2_diag_med_ae_vs_decoupled", False, "median"),
        paired_test(_col(rows, "one_wave_held_trans"), _col(rows, "post_hoc_held_trans"), "g2_diag_held_trans_vs_post_hoc", True, "mean"),
        paired_test(_col(rows, "one_wave_c_wave"), _col(rows, "post_hoc_c_wave"), "g2_diag_c_wave_vs_post_hoc", True, "mean"),
        paired_test(_col(rows, "one_wave_x2q_held"), _col(rows, "shuffled_x2q_held"), "g2_diag_x2q_held_vs_shuffled", True, "mean"),
        paired_test(_col(rows, "one_wave_q2x_held"), _col(rows, "shuffled_q2x_held"), "g2_diag_q2x_held_vs_shuffled", True, "mean"),
        paired_test(_col(rows, "one_wave_mae"), _col(rows, "decoupled_mae"), "g2_diag_mae_vs_decoupled", False, "median"),
        paired_test(_col(rows, "one_wave_lam_err"), _col(rows, "shuffled_lam_err"), "g2_diag_lam_err_vs_shuffled", False, "median"),
        t_arch_ni,
        t_fin_ni,
        paired_test(_col(rows, "one_wave_ord"), _col(rows, "decoupled_ord"), "g2_diag_ord_vs_decoupled", True, "mean"),
    ]

    prefixes = ("decoupled", "one_wave", "post_hoc", "shuffled")
    metrics = (
        "arch_held", "fin_held", "fin_cos", "ord", "lam_err", "med_ae", "mae",
        "wr_ar", "wr_fi", "c_wave", "K_wave", "x2q_held", "q2x_held", "held_trans", "x2q_held_cos",
    )
    s: Dict[str, float] = {}
    for pfx in prefixes:
        for k in metrics:
            col = f"{pfx}_{k}"
            if col in rows[0]:
                s[col] = float(np.mean(_col(rows, col)))
    for pfx in ("decoupled", "one_wave", "shuffled"):
        s[f"{pfx}_lam_err_median"] = float(np.median(_col(rows, f"{pfx}_lam_err")))
        s[f"{pfx}_med_ae_median"] = float(np.median(_col(rows, f"{pfx}_med_ae")))
    s["arch_diff_ci95_lo"] = float(t_arch_ni["ci95_lo"])
    s["fin_diff_ci95_lo"] = float(t_fin_ni["ci95_lo"])

    checks: Dict[str, bool] = {
        "g2_c_wave_vs_shuffled": bool(t_cw["p_holm"] < 0.001 and t_cw["mean_diff"] >= 0.55 and t_cw["ci95_lo"] > 0.0),
        "g2_K_wave_vs_shuffled": bool(t_kw["p_holm"] < 0.001 and t_kw["mean_diff"] >= 0.70 and t_kw["ci95_lo"] > 0.0),
        "g2_held_trans_vs_shuffled": bool(t_ht["p_holm"] < 0.001 and t_ht["mean_diff"] >= 0.65 and t_ht["ci95_lo"] > 0.0),
        "g2_lam_err_vs_decoupled": bool(t_lm["p_holm"] < 0.05 and t_lm["median_diff"] >= 0.005 and t_lm["ci95_lo"] > 0.0),
        "g2_one_wave_c_wave_floor": bool(s["one_wave_c_wave"] >= 0.75),
        "g2_one_wave_K_wave_floor": bool(s["one_wave_K_wave"] >= 0.75),
        "g2_shuffled_K_wave_starved": bool(s["shuffled_K_wave"] <= 0.10),
        "g2_one_wave_held_trans_floor": bool(s["one_wave_held_trans"] >= 0.75),
        "g2_arch_noninferior_inferential": bool(
            s["one_wave_arch_held"] >= s["decoupled_arch_held"] - 0.05
            and t_arch_ni["ci95_lo"] >= -0.08
            and s["one_wave_arch_held"] >= 0.75
        ),
        "g2_fin_noninferior_inferential": bool(
            s["one_wave_fin_held"] >= s["decoupled_fin_held"] - 0.05
            and t_fin_ni["ci95_lo"] >= -0.05
            and s["one_wave_fin_held"] >= 0.80
        ),
    }
    return {"checks": checks, "tests": tests, "diagnostics": diagnostics, "pass": bool(all(checks.values()))}, s


def _demix_summary(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    arms = ("live_single", "live_pool", "discrete_pool", "frozen", "seed_only")
    metrics = ("new_auc", "new_pa", "exact_pa", "t1_cliff", "cliff_margin", "held_trans")
    s: Dict[str, float] = {
        "dec_arch_held": float(np.mean(_col(rows, "dec_arch_held"))),
        "dec_fin_held": float(np.mean(_col(rows, "dec_fin_held"))),
        "dec_med_ae_median": float(np.median(_col(rows, "dec_med_ae"))),
        "phase1_c_seed_mean": float(np.mean(_col(rows, "phase1_c_seed"))),
    }
    for arm in arms:
        for k in metrics:
            col = f"{arm}_{k}"
            if col in rows[0]:
                s[col] = float(np.mean(_col(rows, col)))
    return s


def evaluate_gate3(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 3: Euler x Riemann Panel C — Blind 50/50 Coherent Galois-11 (11n+5 mod 30) SO(7)->SO(8) De-Mixing (n = 24; 10 checks)."""
    t_auc_d = paired_test(_col(rows, "live_single_new_auc"), _col(rows, "discrete_pool_new_auc"), "g3_new_auc_vs_discrete_pool", True, "mean")
    t_mrg_f = paired_test(_col(rows, "live_single_cliff_margin"), _col(rows, "frozen_cliff_margin"), "g3_margin_vs_frozen", True, "mean")
    t_auc_s = paired_test(_col(rows, "live_single_new_auc"), _col(rows, "seed_only_new_auc"), "g3_new_auc_vs_seed_only", True, "mean")
    t_ht_s = paired_test(_col(rows, "live_single_held_trans"), _col(rows, "seed_only_held_trans"), "g3_ht_vs_seed_only", True, "mean")
    tests = apply_holm([t_auc_d, t_mrg_f, t_auc_s, t_ht_s])

    diagnostics = [
        paired_test(_col(rows, "live_single_held_trans"), _col(rows, "discrete_pool_held_trans"), "g3_diag_ht_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_single_cliff_margin"), _col(rows, "discrete_pool_cliff_margin"), "g3_diag_margin_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_pool_new_auc"), _col(rows, "discrete_pool_new_auc"), "g3_diag_live_pool_auc_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_pool_cliff_margin"), _col(rows, "discrete_pool_cliff_margin"), "g3_diag_live_pool_margin_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_single_new_auc"), _col(rows, "frozen_new_auc"), "g3_diag_new_auc_vs_frozen", True, "mean"),
        paired_test(_col(rows, "live_single_held_trans"), _col(rows, "frozen_held_trans"), "g3_diag_ht_vs_frozen", True, "mean"),
        paired_test(_col(rows, "live_single_cliff_margin"), _col(rows, "seed_only_cliff_margin"), "g3_diag_margin_vs_seed_only", True, "mean"),
        paired_test(_col(rows, "live_single_new_pa"), _col(rows, "discrete_pool_new_pa"), "g3_diag_new_pa_vs_discrete_pool", True, "mean"),
    ]

    s = _demix_summary(rows)
    checks: Dict[str, bool] = {
        "g3_new_auc_vs_discrete_pool": bool(t_auc_d["p_holm"] < 0.01 and t_auc_d["mean_diff"] >= 0.12 and t_auc_d["ci95_lo"] > 0.0),
        "g3_margin_vs_frozen": bool(t_mrg_f["p_holm"] < 0.001 and t_mrg_f["mean_diff"] >= 0.30 and t_mrg_f["ci95_lo"] > 0.0),
        "g3_new_auc_vs_seed_only": bool(t_auc_s["p_holm"] < 0.001 and t_auc_s["mean_diff"] >= 0.30 and t_auc_s["ci95_lo"] > 0.0),
        "g3_ht_vs_seed_only": bool(t_ht_s["p_holm"] < 0.001 and t_ht_s["mean_diff"] >= 0.45 and t_ht_s["ci95_lo"] > 0.0),
        "g3_live_new_auc_floor": bool(s["live_single_new_auc"] >= 0.75),
        "g3_live_new_pa_floor": bool(s["live_single_new_pa"] >= 0.80),
        "g3_live_ht_floor": bool(s["live_single_held_trans"] >= 0.60),
        "g3_seed_only_rank_deficient": bool(s["seed_only_held_trans"] <= 0.35),
        "g3_frozen_t1_collapsed": bool(s["frozen_t1_cliff"] <= 0.10),
        "g3_live_beats_frozen_and_discrete_mean": bool(
            s["live_single_held_trans"] >= s["discrete_pool_held_trans"] + 0.15
            and s["live_single_new_auc"] >= s["frozen_new_auc"] + 0.04
        ),
    }
    return {"checks": checks, "tests": tests, "diagnostics": diagnostics, "pass": bool(all(checks.values()))}, s


def evaluate_gate4(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 4: Euler x Riemann Panel C — Blind 50/50 Coherent Mirror (31 - n) SO(7)->SO(8) De-Mixing (n = 24; 10 checks)."""
    t_mrg_d = paired_test(_col(rows, "live_single_cliff_margin"), _col(rows, "discrete_pool_cliff_margin"), "g4_margin_vs_discrete_pool", True, "mean")
    t_ht_d = paired_test(_col(rows, "live_single_held_trans"), _col(rows, "discrete_pool_held_trans"), "g4_ht_vs_discrete_pool", True, "mean")
    t_ht_f = paired_test(_col(rows, "live_single_held_trans"), _col(rows, "frozen_held_trans"), "g4_ht_vs_frozen", True, "mean")
    t_ht_s = paired_test(_col(rows, "live_single_held_trans"), _col(rows, "seed_only_held_trans"), "g4_ht_vs_seed_only", True, "mean")
    tests = apply_holm([t_mrg_d, t_ht_d, t_ht_f, t_ht_s])

    diagnostics = [
        paired_test(_col(rows, "live_single_new_auc"), _col(rows, "discrete_pool_new_auc"), "g4_diag_new_auc_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_single_new_auc"), _col(rows, "frozen_new_auc"), "g4_diag_new_auc_vs_frozen", True, "mean"),
        paired_test(_col(rows, "live_single_cliff_margin"), _col(rows, "frozen_cliff_margin"), "g4_diag_margin_vs_frozen", True, "mean"),
        paired_test(_col(rows, "live_single_new_auc"), _col(rows, "seed_only_new_auc"), "g4_diag_new_auc_vs_seed_only", True, "mean"),
        paired_test(_col(rows, "live_single_cliff_margin"), _col(rows, "seed_only_cliff_margin"), "g4_diag_margin_vs_seed_only", True, "mean"),
        paired_test(_col(rows, "live_pool_held_trans"), _col(rows, "discrete_pool_held_trans"), "g4_diag_live_pool_ht_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_pool_cliff_margin"), _col(rows, "discrete_pool_cliff_margin"), "g4_diag_live_pool_margin_vs_discrete_pool", True, "mean"),
        paired_test(_col(rows, "live_single_new_pa"), _col(rows, "frozen_new_pa"), "g4_diag_new_pa_vs_frozen", True, "mean"),
    ]

    s = _demix_summary(rows)
    checks: Dict[str, bool] = {
        "g4_margin_vs_discrete_pool": bool(t_mrg_d["p_holm"] < 0.01 and t_mrg_d["mean_diff"] >= 0.35 and t_mrg_d["ci95_lo"] > 0.0),
        "g4_ht_vs_discrete_pool": bool(t_ht_d["p_holm"] < 0.01 and t_ht_d["mean_diff"] >= 0.25 and t_ht_d["ci95_lo"] > 0.0),
        "g4_ht_vs_frozen": bool(t_ht_f["p_holm"] < 0.001 and t_ht_f["mean_diff"] >= 0.35 and t_ht_f["ci95_lo"] > 0.0),
        "g4_ht_vs_seed_only": bool(t_ht_s["p_holm"] < 0.001 and t_ht_s["mean_diff"] >= 0.45 and t_ht_s["ci95_lo"] > 0.0),
        "g4_live_new_auc_floor": bool(s["live_single_new_auc"] >= 0.88),
        "g4_live_new_pa_floor": bool(s["live_single_new_pa"] >= 0.88),
        "g4_live_ht_floor": bool(s["live_single_held_trans"] >= 0.80),
        "g4_live_t1_rate_floor": bool(s["live_single_t1_cliff"] >= 0.45),
        "g4_frozen_t1_collapsed": bool(s["frozen_t1_cliff"] <= 0.10),
        "g4_seed_only_rank_deficient": bool(s["seed_only_held_trans"] <= 0.35),
    }
    return {"checks": checks, "tests": tests, "diagnostics": diagnostics, "pass": bool(all(checks.values()))}, s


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
        "experiment": "R-J1-Panel1",
        "overall_pass": overall_pass,
        "n_gates_passed": n_gates_passed,
        "n_gates_total": 4,
        "n_checks_passed": n_checks_passed,
        "n_checks_total": n_checks_total,
        "gates": gates,
    }
    summary = {
        "experiment": "R-J1-Panel1",
        "overall_pass": overall_pass,
        "n_gates_passed": n_gates_passed,
        "n_gates_total": 4,
        "n_checks_passed": n_checks_passed,
        "n_checks_total": n_checks_total,
        "gate_pass_map": {k: bool(v["pass"]) for k, v in gates.items()},
        "gates": {"gate1": g1_s, "gate2": g2_s, "gate3": g3_s, "gate4": g4_s},
    }
    return verdict, summary
