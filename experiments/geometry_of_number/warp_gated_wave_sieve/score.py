"""Pre-registered statistical evaluator for Experiment R-J8
(Self-Timed Warp-Gated Wave-Crystal Capture & End-to-End Anonymous-Graph-to-Unordered-Cavity Prime Sieving).

Four Primary Confirmatory Gates (47 literal primary checks) + Full Transparent Diagnostic Tier:
  - Gate 1 (18 literal checks): First Laws of WarpGatedWaveSieve.lean (multiplicative-transparent warp
            gate, CliffordCLR sub-threshold washboard darkness & self-ignition, Tomlinson monomodal
            capture & +1 Frenkel-Kontorova phase-slip breakdown, blind cloud scale cancellation,
            D_max = 53 -> 67 horizon expansion & 3599/5041 witnesses, order-free sigma = 2 Dirichlet
            contraction, Stormer-Verlet conservation), 8-sector autonomous [8.0, 9.6] warp-gated
            ascent & RK2 refinement, and Multi-Bounce Log-Dirichlet ODE contraction & RK2 refinement.
  - Gate 2 (10 literal checks): Self-Timed Warp-Gated Wave <-> Crystal Capture (closing R-J7 Gate 2,
            ZERO post-hoc Schur solver, ZERO fixed washboard turn-on clock, W = 56, 25% lies, ZERO
            x5..x53 edges, n = 24): Holm-5 paired sign-test family (vs ungated_washboard_clr,
            open_loop_no_backaction_clr, frozen_k, simple_leaky_pos, and repelled_irls_aff) +
            5 strict capability floors exceeding R-J7's missed Gate-2 bars (med_dr <= 0.010,
            lie_auroc >= 0.97, log_prime_auroc >= 0.90, log_factor_acc >= 0.80,
            mult_locked_frac >= 0.95) + transparent head-to-head diagnostics vs fixed_clock_rj7_clr.
  - Gate 3 (10 literal checks): End-to-End Two-Organ Bridge (Anonymous Corrupted Graph W = 56 ->
            Unordered 300-Resonator Log-Dirichlet Cloud D_max = 53, 82.7% random defects, ZERO
            oracle integer training pulses, n = 24): Holm-5 paired sign-test family on e2e_score
            (vs e2e_ungated_washboard_clr, e2e_repelled_irls_clr, e2e_shuffled_spatial_clr,
            e2e_no_multibounce_clr, and e2e_log_simple_leaky_pos) + 5 capability floors
            (cloud_carrier_rel_err <= 5e-4, ap_purity >= 0.98, basis_f1 >= 0.97,
            zeta_rel_err <= 0.012, euler_4d_hard_auroc >= 0.96 & graph_euler_auroc >= 0.95).
  - Gate 4 (9 literal checks): 2 x 2 Causal Two-Organ Horizon Expansion ((W = 56 vs 68) x
            (D_max = 53 vs 67)) Rescuing [3481..4488] (59/61/67-Composites) & End-to-End Unordered
            Medium Shift (lam1 -> 1.37*lam1, ZERO oracle integer pulses, n = 24): Holm-6 paired
            sign-test family (e2e_w68_d67 vs e2e_w56_d53, e2e_w56_d67_mismatch, e2e_w68_d53_mismatch
            on [3481..4488], plus e2e_shift_clr vs e2e_shift_unshifted_clr, e2e_shift_frozen_ep1,
            and e2e_shift_shuffled_spatial_clr on Epoch-2 selectivity) + 3 capability floors +
            transparent >67-rough [5041..6499] (spf >= 71) new horizon diagnostic.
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
    """Gate 1: First Laws, Autonomous [8.0, 9.6] Warp-Gated Ascent & Log-Dirichlet Contraction (18 checks)."""
    fl = g1["first_laws"]
    wc = g1["warp_crystal_ode"]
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
        "warp_gate_bounds_and_mult_transparency_exact": bool(
            fl["warp_gate_err"] <= 1e-14
            and fl["warp_gate_bounds_and_antitone"] == 1.0
            and fl["warp_mult23_energy"] <= 5e-3
        ),
        "cw_gated_darkness_and_self_ignition_exact": bool(
            fl["cw_dark_ok"] == 1.0
            and fl["cw_ignite_drift"] > 0.0
            and fl["cw_min_torque_weight"] > 0.0
        ),
        "tomlinson_monomodal_and_fk_slip_exact": bool(
            fl["tomlinson_spurious_roots"] == 0.0 and fl["fk_slip_mismatches"] == 0.0
        ),
        "blind_cloud_scale_cancellation_exact": bool(fl["scale_cancel_err"] <= 1e-13),
        "horizon_expansion_53_to_67_and_witnesses_exact": bool(
            fl["horizon_mismatches"] == 0.0 and fl["witness_3599_5041_ok"] == 1.0
        ),
        "dirichlet_sigma2_order_free_contraction_exact": bool(
            fl["perm_invariance_err"] <= 1e-13 and fl["sigma2_max_psi_abs"] < 0.90
        ),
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
    """Gate 2: Self-Timed Warp-Gated Wave <-> Crystal Capture (Closing R-J7 Gate 2, 10 checks)."""
    wg = _col(rows, "warp_gated_wave_clr_log_prime_auroc")
    wg_dr = _col(rows, "warp_gated_wave_clr_med_dr")
    t_ug = paired_test(wg, _col(rows, "ungated_washboard_clr_log_prime_auroc"), "g2_log_prime_vs_ungated_washboard", True, "mean")
    t_ol = paired_test(wg_dr, _col(rows, "open_loop_no_backaction_clr_med_dr"), "g2_med_dr_vs_open_loop_no_backaction", False, "median")
    t_fr = paired_test(wg, _col(rows, "frozen_k_log_prime_auroc"), "g2_log_prime_vs_frozen_k", True, "mean")
    t_sp = paired_test(wg, _col(rows, "simple_leaky_pos_log_prime_auroc"), "g2_log_prime_vs_simple_leaky_pos", True, "mean")
    t_rp = paired_test(wg, _col(rows, "repelled_irls_aff_log_prime_auroc"), "g2_log_prime_vs_repelled_irls_aff", True, "mean")
    holm_family = apply_holm([t_ug, t_ol, t_fr, t_sp, t_rp])

    med_dr = float(np.median(wg_dr))
    mean_lie = float(np.mean(_col(rows, "warp_gated_wave_clr_lie_auroc")))
    mean_pauc = float(np.mean(wg))
    mean_fac = float(np.mean(_col(rows, "warp_gated_wave_clr_log_factor_acc")))
    mult_locked_frac = float(np.mean(_col(rows, "warp_gated_wave_clr_n_mult") >= 1.99))

    checks: Dict[str, bool] = {
        "vs_ungated_washboard_holm": bool(t_ug["p_holm"] <= 0.05 and t_ug["mean_diff"] > 0.0),
        "vs_open_loop_no_backaction_holm": bool(t_ol["p_holm"] <= 0.05 and t_ol["median_diff"] > 0.0),
        "vs_frozen_k_holm": bool(t_fr["p_holm"] <= 0.05 and t_fr["mean_diff"] > 0.0),
        "vs_simple_leaky_pos_holm": bool(t_sp["p_holm"] <= 0.05 and t_sp["mean_diff"] > 0.0),
        "vs_repelled_irls_aff_holm": bool(t_rp["p_holm"] <= 0.05 and t_rp["mean_diff"] > 0.0),
        "direct_wave_ruler_sharp": bool(med_dr <= 0.010),
        "lie_rejection_strong": bool(mean_lie >= 0.97),
        "log_prime_auroc_floor": bool(mean_pauc >= 0.90),
        "log_factor_acc_floor": bool(mean_fac >= 0.80),
        "mult_scaling_protection_floor": bool(mult_locked_frac >= 0.95),
    }

    arms = (
        "warp_gated_wave_clr",
        "ungated_washboard_clr",
        "fixed_clock_rj7_clr",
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
            "perfect_auroc_frac": float(np.mean(_col(rows, f"{arm}_log_prime_auroc") >= 1.0 - 1e-12)),
            "lin_prime_auroc_mean": float(np.mean(_col(rows, f"{arm}_lin_prime_auroc"))),
            "log_factor_acc_mean": float(np.mean(_col(rows, f"{arm}_log_factor_acc"))),
            "med_dr_median": float(np.median(_col(rows, f"{arm}_med_dr"))),
            "phase_slip_frac": float(np.mean(_col(rows, f"{arm}_med_dr") > 0.20)),
            "max_add_lam_median": float(np.median(_col(rows, f"{arm}_max_add_lam"))),
            "n_mult_2_frac": float(np.mean(_col(rows, f"{arm}_n_mult") >= 1.99)),
            "lie_auroc_mean": float(np.mean(_col(rows, f"{arm}_lie_auroc"))),
            "held_edge_acc_mean": float(np.mean(_col(rows, f"{arm}_held_edge_acc"))),
        }
        for arm in arms
    }
    diag = {
        "auroc_vs_open_loop": paired_test(wg, _col(rows, "open_loop_no_backaction_clr_log_prime_auroc"), "g2_diag_auroc_vs_open_loop", True, "mean"),
        "auroc_vs_fixed_clock_rj7": paired_test(wg, _col(rows, "fixed_clock_rj7_clr_log_prime_auroc"), "g2_diag_auroc_vs_fixed_clock_rj7", True, "mean"),
        "factor_vs_fixed_clock_rj7": paired_test(_col(rows, "warp_gated_wave_clr_log_factor_acc"), _col(rows, "fixed_clock_rj7_clr_log_factor_acc"), "g2_diag_factor_vs_fixed_clock_rj7", True, "mean"),
        "dr_vs_fixed_clock_rj7": paired_test(_col(rows, "warp_gated_wave_clr_med_dr"), _col(rows, "fixed_clock_rj7_clr_med_dr"), "g2_diag_dr_vs_fixed_clock_rj7", False, "median"),
        "vs_simple_leaky_ac": paired_test(wg, _col(rows, "simple_leaky_ac_log_prime_auroc"), "g2_diag_vs_simple_leaky_ac", True, "mean"),
        "vs_scrambled_k": paired_test(wg, _col(rows, "scrambled_k_log_prime_auroc"), "g2_diag_vs_scrambled_k", True, "mean"),
        "mean_t_ignite": float(np.mean(_col(rows, "warp_gated_wave_clr_t_ignite"))),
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
    """Gate 3: End-to-End Two-Organ Bridge W = 56 -> Unordered 300-Tube D_max = 53 (ZERO Oracle Pulses, 10 checks)."""
    sc = _col(rows, "e2e_warp_gated_clr_e2e_score")
    t_ug = paired_test(sc, _col(rows, "e2e_ungated_washboard_clr_e2e_score"), "g3_e2e_vs_ungated_washboard", True, "mean")
    t_rp = paired_test(sc, _col(rows, "e2e_repelled_irls_clr_e2e_score"), "g3_e2e_vs_repelled_irls", True, "mean")
    t_sp = paired_test(sc, _col(rows, "e2e_shuffled_spatial_clr_e2e_score"), "g3_e2e_vs_shuffled_spatial", True, "mean")
    t_nm = paired_test(sc, _col(rows, "e2e_no_multibounce_clr_e2e_score"), "g3_e2e_vs_no_multibounce", True, "mean")
    t_lp = paired_test(sc, _col(rows, "e2e_log_simple_leaky_pos_e2e_score"), "g3_e2e_vs_log_simple_leaky_pos", True, "mean")
    holm_family = apply_holm([t_ug, t_rp, t_sp, t_nm, t_lp])

    mean_cerr = float(np.mean(_col(rows, "cloud_carrier_rel_err")))
    mean_pur = float(np.mean(_col(rows, "e2e_warp_gated_clr_ap_purity")))
    mean_f1 = float(np.mean(_col(rows, "e2e_warp_gated_clr_basis_f1")))
    mean_zerr = float(np.mean(_col(rows, "e2e_warp_gated_clr_zeta_rel_err")))
    mean_4dh = float(np.mean(_col(rows, "e2e_warp_gated_clr_euler_4d_hard_auroc")))
    mean_gp = float(np.mean(_col(rows, "e2e_warp_gated_clr_graph_euler_auroc")))

    checks: Dict[str, bool] = {
        "vs_e2e_ungated_washboard_holm": bool(t_ug["p_holm"] <= 0.05 and t_ug["mean_diff"] > 0.0),
        "vs_e2e_repelled_irls_holm": bool(t_rp["p_holm"] <= 0.05 and t_rp["mean_diff"] > 0.0),
        "vs_e2e_shuffled_spatial_holm": bool(t_sp["p_holm"] <= 0.05 and t_sp["mean_diff"] > 0.0),
        "vs_e2e_no_multibounce_holm": bool(t_nm["p_holm"] <= 0.05 and t_nm["mean_diff"] > 0.0),
        "vs_e2e_log_simple_leaky_pos_holm": bool(t_lp["p_holm"] <= 0.05 and t_lp["mean_diff"] > 0.0),
        "blind_cloud_carrier_accurate": bool(mean_cerr <= 5e-4),
        "e2e_unordered_prime_purity_floor": bool(mean_pur >= 0.98),
        "e2e_unordered_basis_f1_floor": bool(mean_f1 >= 0.97),
        "e2e_euler_zeta_fidelity_floor": bool(mean_zerr <= 0.012),
        "e2e_4d_hard_and_graph_euler_floor": bool(mean_4dh >= 0.96 and mean_gp >= 0.95),
    }

    arms = (
        "e2e_warp_gated_clr",
        "e2e_ungated_washboard_clr",
        "e2e_fixed_clock_rj7_clr",
        "e2e_open_loop_clr",
        "e2e_repelled_irls_clr",
        "e2e_shuffled_spatial_clr",
        "e2e_no_multibounce_clr",
        "e2e_log_simple_leaky_pos",
    )
    arm_means = {
        arm: {
            "e2e_score_mean": float(np.mean(_col(rows, f"{arm}_e2e_score"))),
            "selectivity_mean": float(np.mean(_col(rows, f"{arm}_selectivity"))),
            "ap_purity_mean": float(np.mean(_col(rows, f"{arm}_ap_purity"))),
            "basis_f1_mean": float(np.mean(_col(rows, f"{arm}_basis_f1"))),
            "perfect_f1_frac": float(np.mean(_col(rows, f"{arm}_basis_f1") >= 1.0 - 1e-12)),
            "zeta_rel_err_mean": float(np.mean(_col(rows, f"{arm}_zeta_rel_err"))),
            "euler_4d_smooth_auroc_mean": float(np.mean(_col(rows, f"{arm}_euler_4d_smooth_auroc"))),
            "euler_4d_hard_auroc_mean": float(np.mean(_col(rows, f"{arm}_euler_4d_hard_auroc"))),
            "graph_euler_auroc_mean": float(np.mean(_col(rows, f"{arm}_graph_euler_auroc"))),
        }
        for arm in arms
    }
    diag = {
        "vs_e2e_open_loop": paired_test(sc, _col(rows, "e2e_open_loop_clr_e2e_score"), "g3_diag_vs_open_loop", True, "mean"),
        "vs_e2e_fixed_clock_rj7": paired_test(sc, _col(rows, "e2e_fixed_clock_rj7_clr_e2e_score"), "g3_diag_vs_fixed_clock_rj7", True, "mean"),
        "d53_band_59_67_horizon_auroc_mean": float(np.mean(_col(rows, "e2e_warp_gated_clr_band_59_67_auroc"))),
    }
    summ: Dict[str, Any] = {
        "n_worlds": len(rows),
        "cloud_carrier_rel_err_mean": mean_cerr,
        "primary_holm_family": holm_family,
        "arm_summaries": arm_means,
        "diagnostics": diag,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate4(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 4: 2 x 2 Causal Horizon Expansion ((W = 56/68) x (D_max = 53/67)) & E2E Medium Shift (9 checks)."""
    h_68_67 = _col(rows, "e2e_w68_d67_band_59_67_auroc")
    h_56_53 = _col(rows, "e2e_w56_d53_band_59_67_auroc")
    h_56_67 = _col(rows, "e2e_w56_d67_mismatch_band_59_67_auroc")
    h_68_53 = _col(rows, "e2e_w68_d53_mismatch_band_59_67_auroc")

    t_h_base = paired_test(h_68_67, h_56_53, "g4_horizon_w68_d67_vs_w56_d53", True, "mean")
    t_h_m1 = paired_test(h_68_67, h_56_67, "g4_horizon_w68_d67_vs_w56_d67_mismatch", True, "mean")
    t_h_m2 = paired_test(h_68_67, h_68_53, "g4_horizon_w68_d67_vs_w68_d53_mismatch", True, "mean")

    sh_sel = 0.5 * (_col(rows, "e2e_shift_clr_ep2_ap_purity") + _col(rows, "e2e_shift_clr_ep2_basis_f1"))
    sh_unsh = 0.5 * (_col(rows, "e2e_shift_unshifted_clr_ep2_ap_purity") + _col(rows, "e2e_shift_unshifted_clr_ep2_basis_f1"))
    sh_froz = 0.5 * (_col(rows, "e2e_shift_frozen_ep1_ep2_ap_purity") + _col(rows, "e2e_shift_frozen_ep1_ep2_basis_f1"))
    sh_spat = 0.5 * (_col(rows, "e2e_shift_shuffled_spatial_clr_ep2_ap_purity") + _col(rows, "e2e_shift_shuffled_spatial_clr_ep2_basis_f1"))

    t_s_un = paired_test(sh_sel, sh_unsh, "g4_e2e_shift_vs_unshifted_clr", True, "mean")
    t_s_fr = paired_test(sh_sel, sh_froz, "g4_e2e_shift_vs_frozen_ep1", True, "mean")
    t_s_sp = paired_test(sh_sel, sh_spat, "g4_e2e_shift_vs_shuffled_spatial", True, "mean")
    holm_family = apply_holm([t_h_base, t_h_m1, t_h_m2, t_s_un, t_s_fr, t_s_sp])

    mean_59_67 = float(np.mean(h_68_67))
    mean_d67_f1 = float(np.mean(_col(rows, "e2e_w68_d67_basis_f1")))
    mean_ep2_sm = float(np.mean(_col(rows, "e2e_shift_clr_ep2_euler_smooth_auroc")))
    mean_ep2_pur = float(np.mean(_col(rows, "e2e_shift_clr_ep2_ap_purity")))

    checks: Dict[str, bool] = {
        "horizon_w68_d67_vs_w56_d53_holm": bool(t_h_base["p_holm"] <= 0.05 and t_h_base["mean_diff"] > 0.0),
        "horizon_w68_d67_vs_w56_d67_mismatch_holm": bool(t_h_m1["p_holm"] <= 0.05 and t_h_m1["mean_diff"] > 0.0),
        "horizon_w68_d67_vs_w68_d53_mismatch_holm": bool(t_h_m2["p_holm"] <= 0.05 and t_h_m2["mean_diff"] > 0.0),
        "e2e_shift_vs_unshifted_clr_holm": bool(t_s_un["p_holm"] <= 0.05 and t_s_un["mean_diff"] > 0.0),
        "e2e_shift_vs_frozen_ep1_holm": bool(t_s_fr["p_holm"] <= 0.05 and t_s_fr["mean_diff"] > 0.0),
        "e2e_shift_vs_shuffled_spatial_holm": bool(t_s_sp["p_holm"] <= 0.05 and t_s_sp["mean_diff"] > 0.0),
        "horizon_59_67_rescue_auroc_floor": bool(mean_59_67 >= 0.88),
        "expanded_d67_unordered_basis_f1_floor": bool(mean_d67_f1 >= 0.95),
        "e2e_shift_ep2_euler_smooth_and_purity_floor": bool(mean_ep2_sm >= 0.94 and mean_ep2_pur >= 0.94),
    }

    horizon_cells = (
        "e2e_w56_d53",
        "e2e_w56_d67_mismatch",
        "e2e_w68_d53_mismatch",
        "e2e_w68_d67",
    )
    horizon_summaries = {
        cell: {
            "ap_purity_mean": float(np.mean(_col(rows, f"{cell}_ap_purity"))),
            "basis_f1_mean": float(np.mean(_col(rows, f"{cell}_basis_f1"))),
            "band_59_67_auroc_mean": float(np.mean(_col(rows, f"{cell}_band_59_67_auroc"))),
            "band_71_rough_auroc_mean": float(np.mean(_col(rows, f"{cell}_band_71_rough_auroc"))),
        }
        for cell in horizon_cells
    }
    shift_arms = (
        "e2e_shift_clr",
        "e2e_shift_unshifted_clr",
        "e2e_shift_frozen_ep1",
        "e2e_shift_shuffled_spatial_clr",
    )
    shift_summaries = {
        arm: {
            "ep2_ap_purity_mean": float(np.mean(_col(rows, f"{arm}_ep2_ap_purity"))),
            "ep2_basis_f1_mean": float(np.mean(_col(rows, f"{arm}_ep2_basis_f1"))),
            "ep2_euler_smooth_auroc_mean": float(np.mean(_col(rows, f"{arm}_ep2_euler_smooth_auroc"))),
            "ep2_euler_hard_auroc_mean": float(np.mean(_col(rows, f"{arm}_ep2_euler_hard_auroc"))),
        }
        for arm in shift_arms
    }
    diag = {
        "w68_crystal_log_prime_auroc_mean": float(np.mean(_col(rows, "w68_crystal_log_prime_auroc"))),
        "w68_crystal_med_dr_median": float(np.median(_col(rows, "w68_crystal_med_dr"))),
        "new_shifted_horizon_71_rough_auroc_mean": float(np.mean(_col(rows, "e2e_w68_d67_band_71_rough_auroc"))),
        "e2e_shift_max_carrier_rel_err": float(np.max(_col(rows, "e2e_shift_carrier_rel_err"))),
    }
    summ: Dict[str, Any] = {
        "n_worlds": len(rows),
        "primary_holm_family": holm_family,
        "horizon_2x2_summaries": horizon_summaries,
        "shift_arm_summaries": shift_summaries,
        "diagnostics": diag,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_all_gates(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Recompute all four primary confirmatory gates and summaries directly from raw per-world rows."""
    v1, s1 = evaluate_gate1(raw["gate1"])
    v2, s2 = evaluate_gate2(raw["gate2"])
    v3, s3 = evaluate_gate3(raw["gate3"])
    v4, s4 = evaluate_gate4(raw["gate4"])

    gates = {
        "gate1_first_laws_and_warp_ode_convergence": v1,
        "gate2_self_timed_warp_gated_wave_crystal_capture": v2,
        "gate3_end_to_end_anonymous_graph_to_unordered_cavity": v3,
        "gate4_causal_2x2_horizon_expansion_and_e2e_shift": v4,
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
