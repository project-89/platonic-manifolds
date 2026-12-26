"""Pre-registered statistical evaluator for Experiment R-J9
(Channel-Balanced Wave-Crystal Scaling, Quadratic Lever-Arm Warp Capture, and Resonator-Anchored Two-Organ Medium Shift).

Four Primary Confirmatory Gates (49 literal primary checks, 16 primary Holm-Bonferroni paired sign tests):
  - Gate 1 (19 literal checks): First Laws of ChannelBalancedWaveSieve.lean (19 proven declarations:
            channel-balanced capacity equalization & sparse-drop dominance, quadratic lever-arm warp
            scaling invariance, wave-train-bracketed resonator pull-in isolation & Airy detuning collapse,
            multiplicative-transparent warp gate at W=56 & W=68, CliffordCLR darkness & self-ignition,
            Tomlinson monomodal capture & +1 FK slip breakdown, blind scale cancellation, D_max = 53 -> 67
            horizon expansion & 3599/5041 witnesses, order-free sigma = 2 contraction, Stormer-Verlet
            conservation), channel-weighted 8-sector autonomous post-cooling ODE ascent & RK2 refinement
            audited at BOTH W = 56 and W = 68, and Multi-Bounce Log-Dirichlet ODE contraction & RK2 refinement.
  - Gate 2 (10 literal checks): Channel-Balanced Sparse-Multiplier Protection (W = 56) & Lever-Arm Scaled
            Crystal Capture (W = 68) (n = 24): Holm-5 paired sign-test family on W = 56 (vs
            ungated_washboard_clr, open_loop_no_backaction_clr on med_dr, frozen_k, simple_leaky_pos, and
            repelled_irls_aff) + 5 strict capability & scaling floors closing R-J8 Gate 2 and testing
            W = 68 scaling directly:
              * W = 56 median(med_dr) <= 0.010
              * W = 56 mean(lie_auroc) >= 0.97
              * W = 56 mean(log_prime_auroc) >= 0.92 & mean(log_factor_acc) >= 0.85
              * Dual-multiplier protection: mult_locked_frac(W = 56) >= 0.95 & mult_locked_frac(W = 68) >= 0.95
              * W = 68 lever-arm capture: mean(w68_log_prime_auroc) >= 0.88 & w68_phase_slip_frac <= 0.17
  - Gate 3 (10 literal checks): Zero-Oracle End-to-End Two-Organ Bridge (W = 56 -> Unordered 300-Tube
            D_max = 53, n = 24): Holm-5 paired sign-test family on e2e_score + 5 strict capability floors
            (cloud_carrier_rel_err <= 5e-4, ap_purity >= 0.98, basis_f1 >= 0.98, zeta_rel_err <= 0.010,
            euler_4d_hard_auroc >= 0.97 & graph_euler_auroc >= 0.95), plus transparent e2e_open_loop_clr
            and e2e_rj8_unbalanced_clr diagnostics.
  - Gate 4 (10 literal checks): 2 x 2 Causal Two-Organ Horizon Expansion ((W = 56 vs 68) x (D_max = 53 vs 67))
            & Resonator-Anchored End-to-End Medium Shift (lam1 -> 1.37*lam1, ZERO oracle pulses, n = 24):
            Holm-6 paired sign-test family + 4 strict capability & drift-immunity floors closing R-J8 Gate 4:
              * mean(e2e_w68_d67_band_59_67_auroc) >= 0.90
              * mean(e2e_w68_d67_basis_f1) >= 0.96
              * mean(e2e_shift_clr_ep2_euler_smooth_auroc) >= 0.95 & mean(e2e_shift_clr_ep2_ap_purity) >= 0.95
                & max(e2e_shift_carrier_rel_err) <= 1e-3
              * Controlled +0.6% crystal-tilt drift-immunity fork: mean(tilted_resonator_ep2_ap_purity) >= 0.94
                & mean(tilted_resonator_ep2_ap_purity - tilted_wavetrain_rj8_ep2_ap_purity) >= 0.50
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


def _ignite_stats(vals: np.ndarray) -> Tuple[float, float]:
    """Return (ignited_frac, mean_t_ignite_ignited) without averaging -1.0 un-ignited sentinels."""
    pos = vals[vals >= 0.0]
    frac = float(len(pos) / max(1, len(vals)))
    mean_pos = float(np.mean(pos)) if len(pos) > 0 else 0.0
    return frac, mean_pos


def evaluate_gate1(g1: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 1: First Laws of ChannelBalancedWaveSieve.lean & Autonomous ODE Convergence (19 checks)."""
    fl = g1["first_laws"]
    wc = g1["warp_crystal_ode"]
    ld = g1["log_dirichlet_ode"]

    c_kmin = min(float(r["K_min"]) for r in wc)
    c_wauto = max(float(r["work_auto"]) for r in wc)
    c_bal = max(float(r["balance_err"]) for r in wc)
    c_bal_prod = max(float(r["balance_err_prod_dt"]) for r in wc)
    c_mindf = min(float(r["min_dF_auto"]) for r in wc)
    c_rest = max(float(r["restore_F_diff"]) for r in wc)
    c_ref = max(float(r["refine_ratio"]) for r in wc)

    l_wauto = max(float(r["work_auto"]) for r in ld)
    l_psi = max(float(r["max_psi_abs"]) for r in ld)
    l_bal = max(float(r["balance_err"]) for r in ld)
    l_mindf = min(float(r["min_dF_auto"]) for r in ld)
    l_ref = max(float(r["multibounce_refine_ratio"]) for r in ld)

    checks: Dict[str, bool] = {
        "channel_balance_capacity_and_drop_dominance_exact": bool(
            fl["channel_cap_eq_err"] <= 1e-13 and fl["channel_dom_ok"] == 1.0
        ),
        "lever_arm_warp_scaling_invariance_exact": bool(
            fl["lever_inv_err"] <= 1e-14 and fl["lever_sub_half_and_growth_ok"] == 1.0
        ),
        "bracketed_resonator_pull_in_and_airy_detuning_exact": bool(
            fl["pull_in_isolation_ok"] == 1.0
            and fl["airy_lock_err"] <= 1e-14
            and fl["airy_detuned_d43"] <= 0.02
        ),
        "warp_gate_bounds_and_mult_transparency_exact": bool(
            fl["warp_gate_err"] <= 1e-14
            and fl["warp_gate_bounds_and_antitone"] == 1.0
            and fl["warp_mult23_energy_max"] <= 5e-3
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
        "wc_energy_balance": bool(c_bal <= 1e-4 and c_bal_prod <= 5e-3),
        "wc_monotone_ascent": bool(c_mindf >= -1e-6),
        "wc_restore_exact": bool(c_rest == 0.0),
        "wc_rk2_refine": bool(c_ref <= 0.30),
        "log_zero_work_auto": bool(l_wauto == 0.0),
        "log_contraction_balance_and_rk2_refine": bool(
            l_psi <= 0.85 and l_bal <= 1e-4 and l_mindf >= -1e-6 and l_ref <= 0.35
        ),
    }
    summ: Dict[str, Any] = {
        "first_laws": dict(fl),
        "wc_min_K": c_kmin,
        "wc_max_balance_err": c_bal,
        "wc_max_balance_err_prod_dt": c_bal_prod,
        "wc_min_dF_auto": c_mindf,
        "wc_max_refine_ratio": c_ref,
        "log_max_psi_abs": l_psi,
        "log_max_balance_err": l_bal,
        "log_min_dF_auto": l_mindf,
        "log_max_multibounce_refine_ratio": l_ref,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate2(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 2: Channel-Balanced Sparse-Multiplier Protection (W=56) & Lever-Arm Capture (W=68) (10 checks)."""
    cb = _col(rows, "channel_balanced_warp_clr_log_prime_auroc")
    cb_dr = _col(rows, "channel_balanced_warp_clr_med_dr")
    t_ug = paired_test(cb, _col(rows, "ungated_washboard_clr_log_prime_auroc"), "g2_log_prime_vs_ungated_washboard", True, "mean")
    t_ol = paired_test(cb_dr, _col(rows, "open_loop_no_backaction_clr_med_dr"), "g2_med_dr_vs_open_loop_no_backaction", False, "median")
    t_fr = paired_test(cb, _col(rows, "frozen_k_log_prime_auroc"), "g2_log_prime_vs_frozen_k", True, "mean")
    t_sp = paired_test(cb, _col(rows, "simple_leaky_pos_log_prime_auroc"), "g2_log_prime_vs_simple_leaky_pos", True, "mean")
    t_rp = paired_test(cb, _col(rows, "repelled_irls_aff_log_prime_auroc"), "g2_log_prime_vs_repelled_irls_aff", True, "mean")
    holm_family = apply_holm([t_ug, t_ol, t_fr, t_sp, t_rp])

    med_dr = float(np.median(cb_dr))
    mean_lie = float(np.mean(_col(rows, "channel_balanced_warp_clr_lie_auroc")))
    mean_pauc = float(np.mean(cb))
    mean_fac = float(np.mean(_col(rows, "channel_balanced_warp_clr_log_factor_acc")))
    mult56_frac = float(np.mean(_col(rows, "channel_balanced_warp_clr_n_mult") >= 1.99))
    mult68_frac = float(np.mean(_col(rows, "w68_lever_balanced_clr_n_mult") >= 1.99))
    w68_pauc = float(np.mean(_col(rows, "w68_lever_balanced_clr_log_prime_auroc")))
    w68_slip_frac = float(np.mean(_col(rows, "w68_lever_balanced_clr_med_dr") > 0.20))

    checks: Dict[str, bool] = {
        "vs_ungated_washboard_holm": bool(t_ug["p_holm"] <= 0.05 and t_ug["mean_diff"] > 0.0),
        "vs_open_loop_no_backaction_holm": bool(t_ol["p_holm"] <= 0.05 and t_ol["median_diff"] > 0.0),
        "vs_frozen_k_holm": bool(t_fr["p_holm"] <= 0.05 and t_fr["mean_diff"] > 0.0),
        "vs_simple_leaky_pos_holm": bool(t_sp["p_holm"] <= 0.05 and t_sp["mean_diff"] > 0.0),
        "vs_repelled_irls_aff_holm": bool(t_rp["p_holm"] <= 0.05 and t_rp["mean_diff"] > 0.0),
        "direct_wave_ruler_sharp": bool(med_dr <= 0.010),
        "lie_rejection_strong": bool(mean_lie >= 0.97),
        "log_prime_and_factor_floor": bool(mean_pauc >= 0.92 and mean_fac >= 0.85),
        "mult_scaling_protection_w56_and_w68_floor": bool(mult56_frac >= 0.95 and mult68_frac >= 0.95),
        "w68_lever_arm_capture_floor": bool(w68_pauc >= 0.88 and w68_slip_frac <= 0.17),
    }

    arms56 = (
        "channel_balanced_warp_clr",
        "rj8_unbalanced_warp_clr",
        "ungated_washboard_clr",
        "open_loop_no_backaction_clr",
        "frozen_k",
        "simple_leaky_pos",
        "simple_leaky_ac",
        "repelled_irls_aff",
        "scrambled_k",
    )
    arm_means = {}
    for arm in arms56:
        ig_frac, ig_mean = _ignite_stats(_col(rows, f"{arm}_t_ignite"))
        arm_means[arm] = {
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
            "ignited_frac": ig_frac,
            "mean_t_ignite_ignited": ig_mean,
        }

    w68_arms = ("w68_lever_balanced_clr", "w68_rj8_unscaled_clr")
    w68_summaries = {}
    for arm in w68_arms:
        ig_frac, ig_mean = _ignite_stats(_col(rows, f"{arm}_t_ignite"))
        w68_summaries[arm] = {
            "log_prime_auroc_mean": float(np.mean(_col(rows, f"{arm}_log_prime_auroc"))),
            "perfect_auroc_frac": float(np.mean(_col(rows, f"{arm}_log_prime_auroc") >= 1.0 - 1e-12)),
            "log_factor_acc_mean": float(np.mean(_col(rows, f"{arm}_log_factor_acc"))),
            "med_dr_median": float(np.median(_col(rows, f"{arm}_med_dr"))),
            "phase_slip_frac": float(np.mean(_col(rows, f"{arm}_med_dr") > 0.20)),
            "tail_detach_frac": float(np.mean(_col(rows, f"{arm}_tail_max_dr") > 1.50)),
            "n_mult_2_frac": float(np.mean(_col(rows, f"{arm}_n_mult") >= 1.99)),
            "lie_auroc_mean": float(np.mean(_col(rows, f"{arm}_lie_auroc"))),
            "held_edge_acc_mean": float(np.mean(_col(rows, f"{arm}_held_edge_acc"))),
            "ignited_frac": ig_frac,
            "mean_t_ignite_ignited": ig_mean,
        }

    diag = {
        "w56_auroc_vs_open_loop": paired_test(cb, _col(rows, "open_loop_no_backaction_clr_log_prime_auroc"), "g2_diag_w56_auroc_vs_open_loop", True, "mean"),
        "w56_auroc_vs_rj8_unbalanced": paired_test(cb, _col(rows, "rj8_unbalanced_warp_clr_log_prime_auroc"), "g2_diag_w56_auroc_vs_rj8", True, "mean"),
        "w68_auroc_vs_rj8_unscaled": paired_test(
            _col(rows, "w68_lever_balanced_clr_log_prime_auroc"),
            _col(rows, "w68_rj8_unscaled_clr_log_prime_auroc"),
            "g2_diag_w68_auroc_vs_rj8_unscaled",
            True,
            "mean",
        ),
        "w68_factor_vs_rj8_unscaled": paired_test(
            _col(rows, "w68_lever_balanced_clr_log_factor_acc"),
            _col(rows, "w68_rj8_unscaled_clr_log_factor_acc"),
            "g2_diag_w68_factor_vs_rj8_unscaled",
            True,
            "mean",
        ),
        "vs_simple_leaky_ac": paired_test(cb, _col(rows, "simple_leaky_ac_log_prime_auroc"), "g2_diag_vs_simple_leaky_ac", True, "mean"),
        "vs_scrambled_k": paired_test(cb, _col(rows, "scrambled_k_log_prime_auroc"), "g2_diag_vs_scrambled_k", True, "mean"),
    }
    summ: Dict[str, Any] = {
        "n_worlds": len(rows),
        "primary_holm_family": holm_family,
        "arm_summaries": arm_means,
        "w68_summaries": w68_summaries,
        "mult_locked_w56_frac": mult56_frac,
        "mult_locked_w68_frac": mult68_frac,
        "diagnostics": diag,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate3(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 3: Zero-Oracle End-to-End Two-Organ Bridge W = 56 -> Unordered 300-Tube D_max = 53 (10 checks)."""
    sc = _col(rows, "e2e_channel_balanced_clr_e2e_score")
    t_ug = paired_test(sc, _col(rows, "e2e_ungated_washboard_clr_e2e_score"), "g3_e2e_vs_ungated_washboard", True, "mean")
    t_rp = paired_test(sc, _col(rows, "e2e_repelled_irls_clr_e2e_score"), "g3_e2e_vs_repelled_irls", True, "mean")
    t_sp = paired_test(sc, _col(rows, "e2e_shuffled_spatial_clr_e2e_score"), "g3_e2e_vs_shuffled_spatial", True, "mean")
    t_nm = paired_test(sc, _col(rows, "e2e_no_multibounce_clr_e2e_score"), "g3_e2e_vs_no_multibounce", True, "mean")
    t_lp = paired_test(sc, _col(rows, "e2e_log_simple_leaky_pos_e2e_score"), "g3_e2e_vs_log_simple_leaky_pos", True, "mean")
    holm_family = apply_holm([t_ug, t_rp, t_sp, t_nm, t_lp])

    mean_cerr = float(np.mean(_col(rows, "cloud_carrier_rel_err")))
    mean_pur = float(np.mean(_col(rows, "e2e_channel_balanced_clr_ap_purity")))
    mean_f1 = float(np.mean(_col(rows, "e2e_channel_balanced_clr_basis_f1")))
    mean_zerr = float(np.mean(_col(rows, "e2e_channel_balanced_clr_zeta_rel_err")))
    mean_4dh = float(np.mean(_col(rows, "e2e_channel_balanced_clr_euler_4d_hard_auroc")))
    mean_gp = float(np.mean(_col(rows, "e2e_channel_balanced_clr_graph_euler_auroc")))

    checks: Dict[str, bool] = {
        "vs_e2e_ungated_washboard_holm": bool(t_ug["p_holm"] <= 0.05 and t_ug["mean_diff"] > 0.0),
        "vs_e2e_repelled_irls_holm": bool(t_rp["p_holm"] <= 0.05 and t_rp["mean_diff"] > 0.0),
        "vs_e2e_shuffled_spatial_holm": bool(t_sp["p_holm"] <= 0.05 and t_sp["mean_diff"] > 0.0),
        "vs_e2e_no_multibounce_holm": bool(t_nm["p_holm"] <= 0.05 and t_nm["mean_diff"] > 0.0),
        "vs_e2e_log_simple_leaky_pos_holm": bool(t_lp["p_holm"] <= 0.05 and t_lp["mean_diff"] > 0.0),
        "blind_cloud_carrier_accurate": bool(mean_cerr <= 5e-4),
        "e2e_unordered_prime_purity_floor": bool(mean_pur >= 0.98),
        "e2e_unordered_basis_f1_floor": bool(mean_f1 >= 0.98),
        "e2e_euler_zeta_fidelity_floor": bool(mean_zerr <= 0.010),
        "e2e_4d_hard_and_graph_euler_floor": bool(mean_4dh >= 0.97 and mean_gp >= 0.95),
    }

    arms = (
        "e2e_channel_balanced_clr",
        "e2e_rj8_unbalanced_clr",
        "e2e_ungated_washboard_clr",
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
        "vs_e2e_rj8_unbalanced": paired_test(sc, _col(rows, "e2e_rj8_unbalanced_clr_e2e_score"), "g3_diag_vs_rj8_unbalanced", True, "mean"),
        "d53_band_59_67_horizon_auroc_mean": float(np.mean(_col(rows, "e2e_channel_balanced_clr_band_59_67_auroc"))),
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
    """Gate 4: 2 x 2 Causal Horizon Expansion & Resonator-Anchored E2E Medium Shift (10 checks)."""
    h_68_67 = _col(rows, "e2e_w68_d67_band_59_67_auroc")
    h_56_53 = _col(rows, "e2e_w56_d53_band_59_67_auroc")
    h_56_67 = _col(rows, "e2e_w56_d67_mismatch_band_59_67_auroc")
    h_68_53 = _col(rows, "e2e_w68_d53_mismatch_band_59_67_auroc")

    t_h_base = paired_test(h_68_67, h_56_53, "g4_horizon_w68_d67_vs_w56_d53", True, "mean")
    t_h_m1 = paired_test(h_68_67, h_56_67, "g4_horizon_w68_d67_vs_w56_d67_mismatch", True, "mean")
    t_h_m2 = paired_test(h_68_67, h_68_53, "g4_horizon_w68_d67_vs_w68_d53_mismatch", True, "mean")

    sh_sel = 0.5 * (_col(rows, "e2e_shift_resonator_clr_ep2_ap_purity") + _col(rows, "e2e_shift_resonator_clr_ep2_basis_f1"))
    sh_unsh = 0.5 * (_col(rows, "e2e_shift_unshifted_clr_ep2_ap_purity") + _col(rows, "e2e_shift_unshifted_clr_ep2_basis_f1"))
    sh_froz = 0.5 * (_col(rows, "e2e_shift_frozen_ep1_ep2_ap_purity") + _col(rows, "e2e_shift_frozen_ep1_ep2_basis_f1"))
    sh_spat = 0.5 * (_col(rows, "e2e_shift_shuffled_spatial_clr_ep2_ap_purity") + _col(rows, "e2e_shift_shuffled_spatial_clr_ep2_basis_f1"))

    t_s_un = paired_test(sh_sel, sh_unsh, "g4_e2e_shift_vs_unshifted_clr", True, "mean")
    t_s_fr = paired_test(sh_sel, sh_froz, "g4_e2e_shift_vs_frozen_ep1", True, "mean")
    t_s_sp = paired_test(sh_sel, sh_spat, "g4_e2e_shift_vs_shuffled_spatial", True, "mean")
    holm_family = apply_holm([t_h_base, t_h_m1, t_h_m2, t_s_un, t_s_fr, t_s_sp])

    mean_59_67 = float(np.mean(h_68_67))
    mean_d67_f1 = float(np.mean(_col(rows, "e2e_w68_d67_basis_f1")))
    mean_ep2_sm = float(np.mean(_col(rows, "e2e_shift_resonator_clr_ep2_euler_smooth_auroc")))
    mean_ep2_pur = float(np.mean(_col(rows, "e2e_shift_resonator_clr_ep2_ap_purity")))
    max_cerr = float(np.max(_col(rows, "e2e_shift_resonator_carrier_rel_err")))

    tilt_res_pur = float(np.mean(_col(rows, "e2e_shift_tilted_resonator_clr_ep2_ap_purity")))
    tilt_wt_pur = float(np.mean(_col(rows, "e2e_shift_tilted_wavetrain_rj8_clr_ep2_ap_purity")))

    checks: Dict[str, bool] = {
        "horizon_w68_d67_vs_w56_d53_holm": bool(t_h_base["p_holm"] <= 0.05 and t_h_base["mean_diff"] > 0.0),
        "horizon_w68_d67_vs_w56_d67_mismatch_holm": bool(t_h_m1["p_holm"] <= 0.05 and t_h_m1["mean_diff"] > 0.0),
        "horizon_w68_d67_vs_w68_d53_mismatch_holm": bool(t_h_m2["p_holm"] <= 0.05 and t_h_m2["mean_diff"] > 0.0),
        "e2e_shift_vs_unshifted_clr_holm": bool(t_s_un["p_holm"] <= 0.05 and t_s_un["mean_diff"] > 0.0),
        "e2e_shift_vs_frozen_ep1_holm": bool(t_s_fr["p_holm"] <= 0.05 and t_s_fr["mean_diff"] > 0.0),
        "e2e_shift_vs_shuffled_spatial_holm": bool(t_s_sp["p_holm"] <= 0.05 and t_s_sp["mean_diff"] > 0.0),
        "horizon_59_67_rescue_auroc_floor": bool(mean_59_67 >= 0.90),
        "expanded_d67_unordered_basis_f1_floor": bool(mean_d67_f1 >= 0.96),
        "e2e_shift_ep2_euler_smooth_and_purity_floor": bool(
            mean_ep2_sm >= 0.95 and mean_ep2_pur >= 0.95 and max_cerr <= 1e-3
        ),
        "tilted_shift_drift_immunity_floor": bool(
            tilt_res_pur >= 0.94 and (tilt_res_pur - tilt_wt_pur) >= 0.50
        ),
    }

    horizon_cells = (
        "e2e_w56_d53",
        "e2e_w56_d67_mismatch",
        "e2e_w68_d53_mismatch",
        "e2e_w68_d67",
        "e2e_w68_d67_rj8_unscaled",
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
        "e2e_shift_resonator_clr",
        "e2e_shift_wavetrain_only_rj8_clr",
        "e2e_shift_unshifted_clr",
        "e2e_shift_frozen_ep1",
        "e2e_shift_shuffled_spatial_clr",
        "e2e_shift_tilted_resonator_clr",
        "e2e_shift_tilted_wavetrain_rj8_clr",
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
    sh_wt_sel = 0.5 * (
        _col(rows, "e2e_shift_wavetrain_only_rj8_clr_ep2_ap_purity")
        + _col(rows, "e2e_shift_wavetrain_only_rj8_clr_ep2_basis_f1")
    )
    diag = {
        "w68_crystal_log_prime_auroc_mean": float(np.mean(_col(rows, "w68_crystal_log_prime_auroc"))),
        "w68_crystal_med_dr_median": float(np.median(_col(rows, "w68_crystal_med_dr"))),
        "w68_rj8_unscaled_crystal_log_prime_auroc_mean": float(np.mean(_col(rows, "w68_rj8_unscaled_crystal_log_prime_auroc"))),
        "horizon_w68_d67_vs_rj8_unscaled": paired_test(
            h_68_67,
            _col(rows, "e2e_w68_d67_rj8_unscaled_band_59_67_auroc"),
            "g4_diag_w68_d67_vs_rj8_unscaled",
            True,
            "mean",
        ),
        "shift_resonator_vs_wavetrain_only_rj8": paired_test(
            sh_sel,
            sh_wt_sel,
            "g4_diag_shift_resonator_vs_wavetrain_rj8",
            True,
            "mean",
        ),
        "tilted_resonator_vs_tilted_wavetrain_rj8": paired_test(
            _col(rows, "e2e_shift_tilted_resonator_clr_ep2_ap_purity"),
            _col(rows, "e2e_shift_tilted_wavetrain_rj8_clr_ep2_ap_purity"),
            "g4_diag_tilted_resonator_vs_wavetrain_rj8",
            True,
            "mean",
        ),
        "new_shifted_horizon_71_rough_auroc_mean": float(np.mean(_col(rows, "e2e_w68_d67_band_71_rough_auroc"))),
        "e2e_shift_resonator_max_carrier_rel_err": max_cerr,
        "e2e_shift_wavetrain_rj8_max_carrier_rel_err": float(np.max(_col(rows, "e2e_shift_wavetrain_rj8_carrier_rel_err"))),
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
        "gate1_first_laws_and_channel_balanced_ode_convergence": v1,
        "gate2_channel_balanced_and_lever_arm_crystal_capture": v2,
        "gate3_zero_oracle_end_to_end_two_organ_bridge": v3,
        "gate4_causal_2x2_horizon_and_resonator_anchored_shift": v4,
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
