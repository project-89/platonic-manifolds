"""Pre-registered statistical evaluator for Experiment R-J7
(Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference).

Four Primary Confirmatory Gates (44 literal primary checks) + Full Transparent Diagnostic Tier:
  - Gate 1 (18 literal checks): First Laws (SL(2, R) projective-warp collapse, smooth dilation gate,
            logarithmic prime-power & chi^(2) sum-frequency silence, D_max = 53 smoothness horizon,
            order-free sigma = 2 Dirichlet contraction, two-prime Euler cross-echo, Stormer-Verlet
            symplectic conservation), 8-sector Closed-Loop Wave <-> Crystal autonomous ascent & RK2
            refinement, and Multi-Bounce Logarithmic Dirichlet ODE contraction & RK2 refinement.
  - Gate 2 (10 literal checks): Door 1 + Door 2 Unified — Closed-Loop Wave <-> Crystal Co-Evolution
            (ZERO post-hoc Schur matrix solver!) + Collective Logarithmic Chi^(2) Sum-Frequency Prime
            & Factor Sieving on Anonymous Corrupted Graphs (W = 56, 25% lies, ZERO x5/x7/x11 edges,
            n = 24, Holm-5 paired sign-test family vs open_loop_no_backaction_clr, frozen_k,
            simple_leaky_pos, simple_leaky_ac, and repelled_irls_aff + ruler/lie/AUROC/factor/scaling
            capability floors).
  - Gate 3 (9 literal checks): Door 2 — Order-Free Unordered 300-Resonator Logarithmic Dirichlet
            Multi-Bounce Cavity & Emergent Truncated Riemann Euler-Product zeta_{<=53}(1.25 + i*gamma)
            under 40% Rival-Comb Corruption (n = 24, carrier OFF at readout, Holm-5 paired sign-test
            family on cavity_selectivity = 0.5*(ap_purity + basis_f1) vs shuffled_spatial_waveguide_clr,
            sorted_spatial_waveguide_clr, no_multibounce_log_clr, log_simple_leaky_pos, and
            log_frozen_uniform + carrier/purity/basis_f1/zeta_rel_err capability floors + transparent
            head-to-head diagnostics vs log_simple_leaky_ac and log_rational_pade).
  - Gate 4 (7 literal checks): Door 2 — Pure Collective 4-Digit [1001..2808] Euler-Product Wave Sieving
            (ZERO trial division x_n / L_a!), Non-Stationary Medium Shift (lam1 -> lam2 = 1.37*lam1)
            on Unordered Clouds & Transparent D_max-Smoothness Horizon (n = 24, Holm-4 paired sign-test
            family on Epoch-2 unordered prime selectivity = 0.5*(ep2_ap_purity + ep2_basis_f1) vs
            log_dirichlet_unshifted_clr, frozen_after_epoch1, shuffled_spatial_shift_clr, and
            online_log_simple_pos + static 4-digit hard-semiprime Euler AUROC & Epoch-2 Euler smooth
            AUROC / purity floors + transparent >53-rough horizon diagnostic).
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
    """Gate 1: First Laws, 8-Sector Wave-Crystal Ascent & Log-Dirichlet Contraction/Refinement (18 checks)."""
    fl = g1["first_laws"]
    wc = g1["wave_crystal_ode"]
    ld = g1["log_dirichlet_ode"]

    c_kmin = min(float(r["K_min"]) for r in wc)
    c_wauto = max(float(r["work_auto"]) for r in wc)
    c_bal = max(float(r["balance_err"]) for r in wc)
    c_mindf = min(float(r["min_dF_auto"]) for r in wc)
    c_rest = max(float(r["restore_F_diff"]) for r in wc)
    c_ref = max(float(r["refine_ratio"]) for r in wc)

    l_wauto = max(float(r["work_auto"]) for r in ld)
    l_psi = max(float(r["max_psi_abs"]) for r in ld)
    l_bal = max(float(r["balance_err"]) for r in ld)
    l_mindf = min(float(r["min_dF_auto"]) for r in ld)
    l_ref = max(float(r["multibounce_refine_ratio"]) for r in ld)

    checks: Dict[str, bool] = {
        "projective_warp_and_wave_collapse_exact": bool(fl["projective_warp_err"] <= 1e-13),
        "mu_gate_bounds_and_zero_exact": bool(fl["mu_gate_err"] <= 1e-14 and fl["mu_gate_in_unit"] == 1.0),
        "log_prime_power_and_chi2_silence_exact": bool(fl["log_law_mismatches"] == 0.0),
        "dmax_53_horizon_exact": bool(fl["horizon_mismatches"] == 0.0 and fl["witness_2491_118_ok"] == 1.0),
        "dirichlet_sigma2_order_free_contraction_exact": bool(
            fl["perm_invariance_err"] <= 1e-13 and fl["sigma2_max_psi_abs"] < 0.90
        ),
        "euler_two_prime_cross_echo_exact": bool(fl["euler_cross_echo_err"] <= 1e-13),
        "stormer_verlet_symplectic_det": bool(fl["sv_det_err"] <= 1e-13),
        "stormer_verlet_shadow_and_order": bool(
            fl["sv_shadow_dh_max"] <= 1e-11 and fl["sv_order_ratio"] <= 0.30 and fl["sv_phase_err_fine"] <= 1e-3
        ),
        "wc_K_pos": bool(c_kmin > 0.0 and math.isfinite(c_kmin)),
        "wc_zero_work_auto": bool(c_wauto == 0.0),
        "wc_energy_balance": bool(c_bal <= 1e-4),
        "wc_monotone_ascent": bool(c_mindf >= -1e-6),
        "wc_restore_exact": bool(c_rest == 0.0),
        "wc_rk2_refine": bool(c_ref <= 0.30),
        "log_zero_work_auto": bool(l_wauto == 0.0),
        "log_contraction_margin": bool(l_psi <= 0.85),
        "log_energy_balance_and_ascent": bool(l_bal <= 1e-4 and l_mindf >= -1e-6),
        "log_multi_bounce_rk2_refine": bool(l_ref <= 0.35),
    }
    summ: Dict[str, Any] = {
        "first_laws": dict(fl),
        "wc_min_K": c_kmin,
        "wc_max_balance_err": c_bal,
        "wc_min_dF_auto": c_mindf,
        "wc_max_refine_ratio": c_ref,
        "log_max_psi_abs": l_psi,
        "log_max_balance_err": l_bal,
        "log_min_dF_auto": l_mindf,
        "log_max_multibounce_refine_ratio": l_ref,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate2(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 2: Closed-Loop Wave <-> Crystal Co-Evolution (ZERO Schur Solver!) + Log Chi^(2) Sieve (10 checks)."""
    cl = _col(rows, "closed_loop_wave_clr_log_prime_auroc")
    t_ol = paired_test(cl, _col(rows, "open_loop_no_backaction_clr_log_prime_auroc"), "g2_log_prime_vs_open_loop_no_backaction", True, "mean")
    t_fr = paired_test(cl, _col(rows, "frozen_k_log_prime_auroc"), "g2_log_prime_vs_frozen_k", True, "mean")
    t_sp = paired_test(cl, _col(rows, "simple_leaky_pos_log_prime_auroc"), "g2_log_prime_vs_simple_leaky_pos", True, "mean")
    t_sa = paired_test(cl, _col(rows, "simple_leaky_ac_log_prime_auroc"), "g2_log_prime_vs_simple_leaky_ac", True, "mean")
    t_rp = paired_test(cl, _col(rows, "repelled_irls_aff_log_prime_auroc"), "g2_log_prime_vs_repelled_irls_aff", True, "mean")
    holm_family = apply_holm([t_ol, t_fr, t_sp, t_sa, t_rp])

    med_dr = float(np.median(_col(rows, "closed_loop_wave_clr_med_dr")))
    mean_lie = float(np.mean(_col(rows, "closed_loop_wave_clr_lie_auroc")))
    mean_pauc = float(np.mean(cl))
    mean_fac = float(np.mean(_col(rows, "closed_loop_wave_clr_log_factor_acc")))
    mult_locked_frac = float(np.mean(_col(rows, "closed_loop_wave_clr_n_mult") >= 1.99))

    checks: Dict[str, bool] = {
        "vs_open_loop_no_backaction_holm": bool(t_ol["p_holm"] <= 0.05 and t_ol["mean_diff"] > 0.0),
        "vs_frozen_k_holm": bool(t_fr["p_holm"] <= 0.05 and t_fr["mean_diff"] > 0.0),
        "vs_simple_leaky_pos_holm": bool(t_sp["p_holm"] <= 0.05 and t_sp["mean_diff"] > 0.0),
        "vs_simple_leaky_ac_holm": bool(t_sa["p_holm"] <= 0.05 and t_sa["mean_diff"] > 0.0),
        "vs_repelled_irls_aff_holm": bool(t_rp["p_holm"] <= 0.05 and t_rp["mean_diff"] > 0.0),
        "direct_wave_ruler_sharp": bool(med_dr <= 0.025),
        "lie_rejection_strong": bool(mean_lie >= 0.96),
        "log_prime_auroc_floor": bool(mean_pauc >= 0.88),
        "log_factor_acc_floor": bool(mean_fac >= 0.72),
        "mult_scaling_protection_floor": bool(mult_locked_frac >= 0.90),
    }

    arms = (
        "closed_loop_wave_clr",
        "open_loop_no_backaction_clr",
        "frozen_k",
        "simple_leaky_pos",
        "simple_leaky_ac",
        "repelled_irls_aff",
        "scrambled_k",
    )
    arm_means = {
        arm: {
            "log_prime_auroc_mean": float(np.mean(_col(rows, f"{arm}_log_prime_auroc"))),
            "lin_prime_auroc_mean": float(np.mean(_col(rows, f"{arm}_lin_prime_auroc"))),
            "log_factor_acc_mean": float(np.mean(_col(rows, f"{arm}_log_factor_acc"))),
            "med_dr_median": float(np.median(_col(rows, f"{arm}_med_dr"))),
            "max_add_lam_median": float(np.median(_col(rows, f"{arm}_max_add_lam"))),
            "n_mult_2_frac": float(np.mean(_col(rows, f"{arm}_n_mult") >= 1.99)),
            "lie_auroc_mean": float(np.mean(_col(rows, f"{arm}_lie_auroc"))),
            "held_edge_acc_mean": float(np.mean(_col(rows, f"{arm}_held_edge_acc"))),
        }
        for arm in arms
    }
    diag = {
        "vs_scrambled_k": paired_test(cl, _col(rows, "scrambled_k_log_prime_auroc"), "g2_diag_vs_scrambled_k", True, "mean"),
        "dr_vs_open_loop": paired_test(_col(rows, "closed_loop_wave_clr_med_dr"), _col(rows, "open_loop_no_backaction_clr_med_dr"), "g2_diag_dr_vs_open_loop", False, "median"),
        "dr_vs_repelled_irls": paired_test(_col(rows, "closed_loop_wave_clr_med_dr"), _col(rows, "repelled_irls_aff_med_dr"), "g2_diag_dr_vs_repelled_irls", False, "median"),
    }
    summ: Dict[str, Any] = {
        "n_worlds": len(rows),
        "primary_holm_family": holm_family,
        "arm_summaries": arm_means,
        "mult_locked_frac": mult_locked_frac,
        "diagnostics": diag,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate3(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 3: Unordered 300-Resonator Log-Dirichlet Multi-Bounce Cavity & Euler-Product Zeta (9 checks)."""
    sel = _col(rows, "log_dirichlet_clr_selectivity")
    t_shuf = paired_test(sel, _col(rows, "shuffled_spatial_waveguide_clr_selectivity"), "g3_sel_vs_shuffled_spatial_waveguide", True, "mean")
    t_sort = paired_test(sel, _col(rows, "sorted_spatial_waveguide_clr_selectivity"), "g3_sel_vs_sorted_spatial_waveguide", True, "mean")
    t_nomb = paired_test(sel, _col(rows, "no_multibounce_log_clr_selectivity"), "g3_sel_vs_no_multibounce_log_clr", True, "mean")
    t_spos = paired_test(sel, _col(rows, "log_simple_leaky_pos_selectivity"), "g3_sel_vs_log_simple_leaky_pos", True, "mean")
    t_frz = paired_test(sel, _col(rows, "log_frozen_uniform_selectivity"), "g3_sel_vs_log_frozen_uniform", True, "mean")
    holm_family = apply_holm([t_shuf, t_sort, t_nomb, t_spos, t_frz])

    mean_cerr = float(np.mean(_col(rows, "carrier_rel_err")))
    mean_pur = float(np.mean(_col(rows, "log_dirichlet_clr_ap_purity")))
    mean_f1 = float(np.mean(_col(rows, "log_dirichlet_clr_basis_f1")))
    mean_zerr = float(np.mean(_col(rows, "log_dirichlet_clr_zeta_rel_err")))

    checks: Dict[str, bool] = {
        "vs_shuffled_spatial_waveguide_holm": bool(t_shuf["p_holm"] <= 0.05 and t_shuf["mean_diff"] > 0.0),
        "vs_sorted_spatial_waveguide_holm": bool(t_sort["p_holm"] <= 0.05 and t_sort["mean_diff"] > 0.0),
        "vs_no_multibounce_log_clr_holm": bool(t_nomb["p_holm"] <= 0.05 and t_nomb["mean_diff"] > 0.0),
        "vs_log_simple_leaky_pos_holm": bool(t_spos["p_holm"] <= 0.05 and t_spos["mean_diff"] > 0.0),
        "vs_log_frozen_uniform_holm": bool(t_frz["p_holm"] <= 0.05 and t_frz["mean_diff"] > 0.0),
        "carrier_lock_accurate": bool(mean_cerr <= 5e-4),
        "unordered_prime_purity_floor": bool(mean_pur >= 0.98),
        "unordered_basis_f1_floor": bool(mean_f1 >= 0.96),
        "euler_zeta_wave_fidelity_floor": bool(mean_zerr <= 0.015),
    }

    arms = (
        "log_dirichlet_clr",
        "shuffled_spatial_waveguide_clr",
        "sorted_spatial_waveguide_clr",
        "no_multibounce_log_clr",
        "log_simple_leaky_pos",
        "log_frozen_uniform",
        "log_simple_leaky_ac",
        "log_rational_pade",
    )
    arm_means = {
        arm: {
            "selectivity_mean": float(np.mean(_col(rows, f"{arm}_selectivity"))),
            "ap_purity_mean": float(np.mean(_col(rows, f"{arm}_ap_purity"))),
            "basis_f1_mean": float(np.mean(_col(rows, f"{arm}_basis_f1"))),
            "zeta_rel_err_mean": float(np.mean(_col(rows, f"{arm}_zeta_rel_err"))),
            "euler_4d_smooth_auroc_mean": float(np.mean(_col(rows, f"{arm}_euler_4d_smooth_auroc"))),
            "euler_4d_hard_auroc_mean": float(np.mean(_col(rows, f"{arm}_euler_4d_hard_auroc"))),
        }
        for arm in arms
    }
    diag = {
        "purity_vs_log_simple_leaky_ac": paired_test(
            _col(rows, "log_dirichlet_clr_ap_purity"),
            _col(rows, "log_simple_leaky_ac_ap_purity"),
            "g3_diag_purity_vs_log_simple_leaky_ac",
            True,
            "mean",
        ),
        "zeta_err_vs_sorted_spatial": paired_test(
            _col(rows, "log_dirichlet_clr_zeta_rel_err"),
            _col(rows, "sorted_spatial_waveguide_clr_zeta_rel_err"),
            "g3_diag_zeta_err_vs_sorted_spatial",
            False,
            "mean",
        ),
        "purity_vs_log_rational_pade": paired_test(
            _col(rows, "log_dirichlet_clr_ap_purity"),
            _col(rows, "log_rational_pade_ap_purity"),
            "g3_diag_purity_vs_log_rational_pade",
            True,
            "mean",
        ),
        "rough_horizon_59_auroc_mean": float(np.mean(_col(rows, "log_dirichlet_clr_rough_horizon_auroc"))),
    }
    summ: Dict[str, Any] = {
        "n_worlds": len(rows),
        "carrier_rel_err_mean": mean_cerr,
        "primary_holm_family": holm_family,
        "arm_summaries": arm_means,
        "diagnostics": diag,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate4(g3_rows: List[Dict[str, Any]], g4_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 4: Zero-Division 4-Digit Euler-Product Wave Sieving & Unordered Medium Shift (7 checks)."""
    ep2_sel = 0.5 * (_col(g4_rows, "log_dirichlet_clr_ep2_ap_purity") + _col(g4_rows, "log_dirichlet_clr_ep2_basis_f1"))
    sel_unsh = 0.5 * (_col(g4_rows, "log_dirichlet_unshifted_clr_ep2_ap_purity") + _col(g4_rows, "log_dirichlet_unshifted_clr_ep2_basis_f1"))
    sel_froz = 0.5 * (_col(g4_rows, "frozen_after_epoch1_ep2_ap_purity") + _col(g4_rows, "frozen_after_epoch1_ep2_basis_f1"))
    sel_spat = 0.5 * (_col(g4_rows, "shuffled_spatial_shift_clr_ep2_ap_purity") + _col(g4_rows, "shuffled_spatial_shift_clr_ep2_basis_f1"))
    sel_onsp = 0.5 * (_col(g4_rows, "online_log_simple_pos_ep2_ap_purity") + _col(g4_rows, "online_log_simple_pos_ep2_basis_f1"))

    t_unsh = paired_test(ep2_sel, sel_unsh, "g4_ep2_sel_vs_unshifted_clr", True, "mean")
    t_froz = paired_test(ep2_sel, sel_froz, "g4_ep2_sel_vs_frozen_after_epoch1", True, "mean")
    t_spat = paired_test(ep2_sel, sel_spat, "g4_ep2_sel_vs_shuffled_spatial_shift", True, "mean")
    t_onsp = paired_test(ep2_sel, sel_onsp, "g4_ep2_sel_vs_online_log_simple_pos", True, "mean")
    holm_family = apply_holm([t_unsh, t_froz, t_spat, t_onsp])

    ep2_smooth = _col(g4_rows, "log_dirichlet_clr_ep2_euler_smooth_auroc")
    mean_static_hard_4d = float(np.mean(_col(g3_rows, "log_dirichlet_clr_euler_4d_hard_auroc")))
    mean_ep2_smooth = float(np.mean(ep2_smooth))
    mean_ep2_pur = float(np.mean(_col(g4_rows, "log_dirichlet_clr_ep2_ap_purity")))

    checks: Dict[str, bool] = {
        "vs_unshifted_clr_holm": bool(t_unsh["p_holm"] <= 0.05 and t_unsh["mean_diff"] > 0.0),
        "vs_frozen_after_epoch1_holm": bool(t_froz["p_holm"] <= 0.05 and t_froz["mean_diff"] > 0.0),
        "vs_shuffled_spatial_shift_holm": bool(t_spat["p_holm"] <= 0.05 and t_spat["mean_diff"] > 0.0),
        "vs_online_log_simple_pos_holm": bool(t_onsp["p_holm"] <= 0.05 and t_onsp["mean_diff"] > 0.0),
        "static_4d_hard_semiprime_euler_floor": bool(mean_static_hard_4d >= 0.96),
        "ep2_euler_smooth_auroc_floor": bool(mean_ep2_smooth >= 0.93),
        "ep2_unordered_purity_floor": bool(mean_ep2_pur >= 0.93),
    }

    arms = (
        "log_dirichlet_clr",
        "log_dirichlet_unshifted_clr",
        "frozen_after_epoch1",
        "shuffled_spatial_shift_clr",
        "online_log_simple_pos",
    )
    arm_means = {
        arm: {
            "ep2_euler_smooth_auroc_mean": float(np.mean(_col(g4_rows, f"{arm}_ep2_euler_smooth_auroc"))),
            "ep2_euler_hard_auroc_mean": float(np.mean(_col(g4_rows, f"{arm}_ep2_euler_hard_auroc"))),
            "ep2_ap_purity_mean": float(np.mean(_col(g4_rows, f"{arm}_ep2_ap_purity"))),
            "ep2_basis_f1_mean": float(np.mean(_col(g4_rows, f"{arm}_ep2_basis_f1"))),
        }
        for arm in arms
    }
    diag = {
        "static_4d_smooth_vs_shuffled_spatial": paired_test(
            _col(g3_rows, "log_dirichlet_clr_euler_4d_smooth_auroc"),
            _col(g3_rows, "shuffled_spatial_waveguide_clr_euler_4d_smooth_auroc"),
            "g4_diag_static_4d_vs_shuffled_spatial",
            True,
            "mean",
        ),
        "static_4d_rough_horizon_59_auroc_mean": float(np.mean(_col(g3_rows, "log_dirichlet_clr_rough_horizon_auroc"))),
    }
    summ: Dict[str, Any] = {
        "n_worlds": len(g4_rows),
        "ep1_ap_purity_mean": float(np.mean(_col(g4_rows, "ep1_ap_purity"))),
        "static_4d_hard_semiprime_euler_mean": mean_static_hard_4d,
        "primary_holm_family": holm_family,
        "arm_summaries": arm_means,
        "diagnostics": diag,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_all_gates(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Recompute all four primary confirmatory gates and summaries directly from raw per-world rows."""
    v1, s1 = evaluate_gate1(raw["gate1"])
    v2, s2 = evaluate_gate2(raw["gate2"])
    v3, s3 = evaluate_gate3(raw["gate3"])
    v4, s4 = evaluate_gate4(raw["gate3"], raw["gate4"])

    gates = {
        "gate1_first_laws_and_ode_convergence": v1,
        "gate2_closed_loop_wave_crystal_log_sieve": v2,
        "gate3_unordered_log_dirichlet_euler_cavity": v3,
        "gate4_zero_division_4digit_euler_and_shift": v4,
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])
    n_checks_pass = sum(sum(1 for ok in g["checks"].values() if ok) for g in gates.values())
    n_checks_tot = sum(len(g["checks"]) for g in gates.values())
    overall = "PASS" if n_pass == 4 else ("PARTIAL" if n_pass > 0 else "FAIL")

    verdict = {
        "overall_verdict": overall,
        "gates_passed": n_pass,
        "gates_total": 4,
        "checks_passed": n_checks_pass,
        "checks_total": n_checks_tot,
        "gates": gates,
    }
    summary = {
        "gate1": s1,
        "gate2": s2,
        "gate3": s3,
        "gate4": s4,
    }
    return verdict, summary
