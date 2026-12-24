"""Pre-registered statistical evaluator for Experiment R-J6 (The Living Harmonic Wave Sieve).

Four Primary Confirmatory Gates + Full Transparent Diagnostic Tier:
  - Gate 1 (18 literal checks): First Laws, Fabry-Perot Airy identities, Subharmonic Sqrt-Cone Primality
            Equivalence, Subharmonic Octave-Aliasing Break, Stormer-Verlet Symplectic Area & Shadow-Hamiltonian
            Conservation, Zero-Work Autonomous Free-Capital Ascent, Snapshot/Restore, & RK2 Refinement.
  - Gate 2 (9 literal checks): Many-Body Anonymous Graph Crystallization + Emergent Symplectic Wave-Sieve
            Discovery of Unseen Primes & Hidden Factors (W = 56 anonymous vertices, 25% lies, ZERO x5/x7/x11
            edges, n = 24, Holm-5 paired sign-test family vs frozen_k, simple_leaky_pos, simple_leaky_ac,
            huber_flow, and scrambled_k + ruler/lie/AUROC/Hamiltonian capability floors + transparent
            diagnostic comparison against offline global matrix-inversion IRLS oracle irls_aff).
  - Gate 3 (9 literal checks): Self-Organizing Physical Fabry-Perot Waveguide Sieve on Unseen 4-Digit
            [1001..2808] Wave Pulses Under 40% Rival-Comb Corruption (300 unlabeled physical cavities,
            carrier OFF at readout, n = 24, Holm-5 paired sign-test family vs frozen_uniform, no_cascade_clr,
            simple_leaky_pos, fft_plus_simple_pos, and scrambled_irises + carrier/purity/transmission/SPF
            floors + transparent head-to-head diagnostics vs simple_leaky_ac and rational_pade_twin).
  - Gate 4 (7 literal checks): Non-Stationary Medium Shift (lam1 -> lam2 = 1.37 * lam1) Re-Organization
            on Fixed Physical Waveguide Bank (n = 24, Holm-4 paired sign-test family vs living_clr_unshifted,
            frozen_after_epoch1, batch_fft_pooled, and online_simple_pos + Epoch-2 transmission & purity floors).
Total: 43 literal primary checks + full transparent Diagnostic Tier.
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
    """Gate 1: First Laws, Symplectic Conservation, Autonomous Ascent & RK2 Refinement (18 literal checks)."""
    fl = g1["first_laws"]
    cf = g1["conformal_ode"]
    wg = g1["waveguide_ode"]

    c_kmin = min(float(r["K_min"]) for r in cf)
    c_wauto = max(float(r["work_auto"]) for r in cf)
    c_bal = max(float(r["balance_err"]) for r in cf)
    c_mindf = min(float(r["min_dF_auto"]) for r in cf)
    c_rest = max(float(r["restore_F_diff"]) for r in cf)
    c_ref = max(float(r["refine_ratio"]) for r in cf)

    w_wauto = max(float(r["work_auto"]) for r in wg)
    w_bal = max(float(r["balance_err"]) for r in wg)
    w_mindf = min(float(r["min_dF_auto"]) for r in wg)
    w_ref = max(float(r["cascade_refine_ratio"]) for r in wg)

    checks: Dict[str, bool] = {
        "airy_zero_cos_exact": bool(fl["airy_zero_cos_err"] <= 1e-13),
        "airy_affine_bridge_exact": bool(fl["airy_bridge_err"] <= 1e-13),
        "airy_zero_dc_integral_exact": bool(fl["airy_dc_integral_err"] <= 1e-13),
        "sqrt_cone_primality_exact": bool(fl["sqrt_cone_mismatches"] == 0.0),
        "octave_degeneracy_break_exact": bool(fl["octave_break_err"] <= 1e-12),
        "stormer_verlet_symplectic_det": bool(fl["sv_det_err"] <= 1e-13),
        "stormer_verlet_shadow_conserved": bool(fl["sv_shadow_dh_max"] <= 1e-11),
        "stormer_verlet_second_order": bool(
            fl["sv_order_ratio"] <= 0.30 and fl["sv_phase_err_fine"] <= 1e-3
        ),
        "conf_K_pos": bool(c_kmin > 0.0 and math.isfinite(c_kmin)),
        "conf_zero_work_auto": bool(c_wauto == 0.0),
        "conf_energy_balance": bool(c_bal <= 1e-4),
        "conf_monotone_ascent": bool(c_mindf >= -1e-6),
        "conf_restore_exact": bool(c_rest == 0.0),
        "conf_rk2_refine": bool(c_ref <= 0.30),
        "waveguide_zero_work_auto": bool(w_wauto == 0.0),
        "waveguide_energy_balance": bool(w_bal <= 1e-4),
        "waveguide_monotone_ascent": bool(w_mindf >= -1e-6),
        "waveguide_cascade_rk2_refine": bool(w_ref <= 0.35),
    }
    summ: Dict[str, Any] = {
        "first_laws": dict(fl),
        "conf_min_K": c_kmin,
        "conf_max_balance_err": c_bal,
        "conf_min_dF_auto": c_mindf,
        "conf_max_refine_ratio": c_ref,
        "waveguide_max_balance_err": w_bal,
        "waveguide_min_dF_auto": w_mindf,
        "waveguide_max_cascade_refine_ratio": w_ref,
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}, summ


def evaluate_gate2(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 2: Many-Body Anonymous Graph Crystallization + Emergent Symplectic Wave-Sieve (9 checks)."""
    t_fr = paired_test(_col(rows, "living_clr_prime_auroc"), _col(rows, "frozen_k_prime_auroc"), "g2_prime_auroc_vs_frozen_k", True, "mean")
    t_sp = paired_test(_col(rows, "living_clr_prime_auroc"), _col(rows, "simple_leaky_pos_prime_auroc"), "g2_prime_auroc_vs_simple_leaky_pos", True, "mean")
    t_sa = paired_test(_col(rows, "living_clr_prime_auroc"), _col(rows, "simple_leaky_ac_prime_auroc"), "g2_prime_auroc_vs_simple_leaky_ac", True, "mean")
    t_hb = paired_test(_col(rows, "living_clr_prime_auroc"), _col(rows, "huber_flow_prime_auroc"), "g2_prime_auroc_vs_huber_flow", True, "mean")
    t_sc = paired_test(_col(rows, "living_clr_prime_auroc"), _col(rows, "scrambled_k_prime_auroc"), "g2_prime_auroc_vs_scrambled_k", True, "mean")
    tests = apply_holm([t_fr, t_sp, t_sa, t_hb, t_sc])

    diagnostics = [
        paired_test(_col(rows, "living_clr_med_dr"), _col(rows, "frozen_k_med_dr"), "g2_diag_med_dr_vs_frozen_k", False, "median"),
        paired_test(_col(rows, "living_clr_med_dr"), _col(rows, "simple_leaky_pos_med_dr"), "g2_diag_med_dr_vs_simple_leaky_pos", False, "median"),
        paired_test(_col(rows, "living_clr_med_dr"), _col(rows, "simple_leaky_ac_med_dr"), "g2_diag_med_dr_vs_simple_leaky_ac", False, "median"),
        paired_test(_col(rows, "living_clr_med_dr"), _col(rows, "huber_flow_med_dr"), "g2_diag_med_dr_vs_huber_flow", False, "median"),
        paired_test(_col(rows, "living_clr_factor_acc"), _col(rows, "simple_leaky_ac_factor_acc"), "g2_diag_factor_vs_simple_leaky_ac", True, "mean"),
        paired_test(_col(rows, "living_clr_factor_acc"), _col(rows, "scrambled_k_factor_acc"), "g2_diag_factor_vs_scrambled_k", True, "mean"),
        # Transparent diagnostic comparison against offline global matrix-inversion + 61-pt grid-search IRLS oracle!
        paired_test(_col(rows, "living_clr_prime_auroc"), _col(rows, "irls_aff_prime_auroc"), "g2_diag_prime_auroc_vs_offline_irls", True, "mean"),
        paired_test(_col(rows, "living_clr_med_dr"), _col(rows, "irls_aff_med_dr"), "g2_diag_med_dr_vs_offline_irls", False, "median"),
        paired_test(_col(rows, "living_clr_factor_acc"), _col(rows, "irls_aff_factor_acc"), "g2_diag_factor_vs_offline_irls", True, "mean"),
    ]

    arms = ("living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow", "scrambled_k", "irls_aff")
    metrics = ("lie_auroc", "med_dr", "corr", "prime_auroc", "factor_acc", "max_shadow_dh", "held_edge_acc")
    s: Dict[str, float] = {}
    for arm in arms:
        for m in metrics:
            col_name = f"{arm}_{m}"
            if col_name in rows[0]:
                arr = _col(rows, col_name)
                s[f"mean_{col_name}"] = float(np.mean(arr))
                s[f"median_{col_name}"] = float(np.median(arr))
    s["max_living_shadow_dh"] = float(np.max(_col(rows, "living_clr_max_shadow_dh")))

    by_tag = {t["tag"]: t for t in tests}
    checks = {
        "beats_frozen_k_holm": bool(by_tag["g2_prime_auroc_vs_frozen_k"]["p_holm"] < 0.01),
        "beats_simple_leaky_pos_holm": bool(by_tag["g2_prime_auroc_vs_simple_leaky_pos"]["p_holm"] < 0.01),
        "beats_simple_leaky_ac_holm": bool(by_tag["g2_prime_auroc_vs_simple_leaky_ac"]["p_holm"] < 0.01),
        "beats_huber_flow_holm": bool(by_tag["g2_prime_auroc_vs_huber_flow"]["p_holm"] < 0.01),
        "beats_scrambled_k_holm": bool(by_tag["g2_prime_auroc_vs_scrambled_k"]["p_holm"] < 0.01),
        "lie_extinction_floor": bool(s["median_living_clr_lie_auroc"] >= 0.96),
        "emergent_ruler_precision_floor": bool(s["median_living_clr_med_dr"] <= 0.15),
        "unseen_prime_sieve_auroc_floor": bool(s["mean_living_clr_prime_auroc"] >= 0.90),
        "symplectic_shadow_hamiltonian_conserved": bool(s["max_living_shadow_dh"] <= 1e-11),
    }
    return {
        "checks": checks,
        "tests": tests,
        "diagnostics": diagnostics,
        "pass": bool(all(checks.values())),
    }, s


def evaluate_gate3(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 3: Physical Fabry-Perot Waveguide Sieve on Unseen 4-Digit [1001..2808] Pulses (9 checks)."""
    t_fr = paired_test(_col(rows, "living_clr_ap_purity"), _col(rows, "frozen_uniform_ap_purity"), "g3_purity_vs_frozen_uniform", True, "mean")
    t_nc = paired_test(_col(rows, "living_clr_ap_purity"), _col(rows, "no_cascade_clr_ap_purity"), "g3_purity_vs_no_cascade_clr", True, "mean")
    t_sp = paired_test(_col(rows, "living_clr_ap_purity"), _col(rows, "simple_leaky_pos_ap_purity"), "g3_purity_vs_simple_leaky_pos", True, "mean")
    t_ff = paired_test(_col(rows, "living_clr_ap_purity"), _col(rows, "fft_plus_simple_pos_ap_purity"), "g3_purity_vs_fft_plus_simple_pos", True, "mean")
    t_sc = paired_test(_col(rows, "living_clr_trans_auroc"), _col(rows, "scrambled_irises_trans_auroc"), "g3_trans_auroc_vs_scrambled_irises", True, "mean")
    tests = apply_holm([t_fr, t_nc, t_sp, t_ff, t_sc])

    diagnostics = [
        # Transparent head-to-head diagnostics against simple_leaky_ac (gifted zero-DC Airy kernel + cascade) & rational_pade_twin!
        paired_test(_col(rows, "living_clr_ap_purity"), _col(rows, "simple_leaky_ac_ap_purity"), "g3_diag_purity_vs_simple_leaky_ac", True, "mean"),
        paired_test(_col(rows, "living_clr_basis_f1"), _col(rows, "simple_leaky_ac_basis_f1"), "g3_diag_f1_vs_simple_leaky_ac", True, "mean"),
        paired_test(_col(rows, "living_clr_pf_jacc"), _col(rows, "simple_leaky_ac_pf_jacc"), "g3_diag_pf_jacc_vs_simple_leaky_ac", True, "mean"),
        paired_test(_col(rows, "living_clr_ap_purity"), _col(rows, "rational_pade_twin_ap_purity"), "g3_diag_purity_vs_rational_pade", True, "mean"),
        paired_test(_col(rows, "living_clr_pf_jacc"), _col(rows, "rational_pade_twin_pf_jacc"), "g3_diag_pf_jacc_vs_rational_pade", True, "mean"),
        paired_test(_col(rows, "living_clr_pf_exact"), _col(rows, "frozen_uniform_pf_exact"), "g3_diag_pf_exact_vs_frozen_uniform", True, "mean"),
        paired_test(_col(rows, "living_clr_pf_exact"), _col(rows, "no_cascade_clr_pf_exact"), "g3_diag_pf_exact_vs_no_cascade_clr", True, "mean"),
        paired_test(_col(rows, "living_clr_spf_acc"), _col(rows, "scrambled_irises_spf_acc"), "g3_diag_spf_vs_scrambled_irises", True, "mean"),
    ]

    arms = (
        "living_clr", "no_cascade_clr", "frozen_uniform", "simple_leaky_pos",
        "simple_leaky_ac", "fft_plus_simple_pos", "rational_pade_twin", "scrambled_irises",
    )
    metrics = ("carrier_rel_err", "ap_purity", "basis_f1", "trans_auroc", "spf_acc", "pf_jacc", "pf_exact")
    s: Dict[str, float] = {}
    for arm in arms:
        for m in metrics:
            col_name = f"{arm}_{m}"
            if col_name in rows[0]:
                arr = _col(rows, col_name)
                s[f"mean_{col_name}"] = float(np.mean(arr))
                s[f"median_{col_name}"] = float(np.median(arr))

    by_tag = {t["tag"]: t for t in tests}
    checks = {
        "purity_beats_frozen_uniform_holm": bool(by_tag["g3_purity_vs_frozen_uniform"]["p_holm"] < 0.01),
        "purity_beats_no_cascade_clr_holm": bool(by_tag["g3_purity_vs_no_cascade_clr"]["p_holm"] < 0.01),
        "purity_beats_simple_leaky_pos_holm": bool(by_tag["g3_purity_vs_simple_leaky_pos"]["p_holm"] < 0.01),
        "purity_beats_fft_plus_simple_pos_holm": bool(by_tag["g3_purity_vs_fft_plus_simple_pos"]["p_holm"] < 0.01),
        "transmission_beats_scrambled_irises_holm": bool(by_tag["g3_trans_auroc_vs_scrambled_irises"]["p_holm"] < 0.01),
        "blind_carrier_lock_floor": bool(s["median_living_clr_carrier_rel_err"] <= 1e-4),
        "prime_absorptance_purity_floor": bool(s["mean_living_clr_ap_purity"] >= 0.80),
        "four_digit_transmission_auroc_floor": bool(s["mean_living_clr_trans_auroc"] >= 0.95),
        "four_digit_spf_accuracy_floor": bool(s["mean_living_clr_spf_acc"] >= 0.72),
    }
    return {
        "checks": checks,
        "tests": tests,
        "diagnostics": diagnostics,
        "pass": bool(all(checks.values())),
    }, s


def evaluate_gate4(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Gate 4: Non-Stationary Medium Shift (lam1 -> lam2 = 1.37 * lam1) Re-Organization (7 checks)."""
    t_un = paired_test(_col(rows, "living_clr_shifted_spf_acc"), _col(rows, "living_clr_unshifted_spf_acc"), "g4_spf_vs_unshifted_clr", True, "mean")
    t_fr = paired_test(_col(rows, "living_clr_shifted_trans_auroc"), _col(rows, "frozen_after_epoch1_trans_auroc"), "g4_trans_vs_frozen_epoch1", True, "mean")
    t_bf = paired_test(_col(rows, "living_clr_shifted_ap_purity"), _col(rows, "batch_fft_pooled_ap_purity"), "g4_purity_vs_batch_fft_pooled", True, "mean")
    t_sp = paired_test(_col(rows, "living_clr_shifted_ap_purity"), _col(rows, "online_simple_pos_ap_purity"), "g4_purity_vs_online_simple_pos", True, "mean")
    tests = apply_holm([t_un, t_fr, t_bf, t_sp])

    diagnostics = [
        paired_test(_col(rows, "living_clr_shifted_ap_purity"), _col(rows, "living_clr_unshifted_ap_purity"), "g4_diag_purity_vs_unshifted_clr", True, "mean"),
        paired_test(_col(rows, "living_clr_shifted_trans_auroc"), _col(rows, "living_clr_unshifted_trans_auroc"), "g4_diag_trans_vs_unshifted_clr", True, "mean"),
        paired_test(_col(rows, "living_clr_shifted_trans_auroc"), _col(rows, "batch_fft_pooled_trans_auroc"), "g4_diag_trans_vs_batch_fft_pooled", True, "mean"),
        paired_test(_col(rows, "living_clr_shifted_trans_auroc"), _col(rows, "online_simple_pos_trans_auroc"), "g4_diag_trans_vs_online_simple_pos", True, "mean"),
        paired_test(_col(rows, "living_clr_shifted_ap_purity"), _col(rows, "online_simple_ac_ap_purity"), "g4_diag_purity_vs_online_simple_ac", True, "mean"),
    ]

    arms = (
        "living_clr_shifted", "living_clr_unshifted", "frozen_after_epoch1",
        "batch_fft_pooled", "online_simple_pos", "online_simple_ac",
    )
    metrics = ("carrier_rel_err", "ap_purity", "basis_f1", "trans_auroc", "spf_acc", "pf_jacc", "pf_exact")
    s: Dict[str, float] = {}
    for arm in arms:
        for m in metrics:
            col_name = f"{arm}_{m}"
            if col_name in rows[0]:
                arr = _col(rows, col_name)
                s[f"mean_{col_name}"] = float(np.mean(arr))
                s[f"median_{col_name}"] = float(np.median(arr))

    by_tag = {t["tag"]: t for t in tests}
    checks = {
        "spf_beats_unshifted_clr_holm": bool(by_tag["g4_spf_vs_unshifted_clr"]["p_holm"] < 0.01),
        "trans_beats_frozen_epoch1_holm": bool(by_tag["g4_trans_vs_frozen_epoch1"]["p_holm"] < 0.01),
        "purity_beats_batch_fft_pooled_holm": bool(by_tag["g4_purity_vs_batch_fft_pooled"]["p_holm"] < 0.01),
        "purity_beats_online_simple_pos_holm": bool(by_tag["g4_purity_vs_online_simple_pos"]["p_holm"] < 0.01),
        "ep2_carrier_lock_floor": bool(s["median_living_clr_shifted_carrier_rel_err"] <= 1e-4),
        "ep2_prime_purity_floor": bool(s["mean_living_clr_shifted_ap_purity"] >= 0.68),
        "ep2_transmission_auroc_floor": bool(s["mean_living_clr_shifted_trans_auroc"] >= 0.92),
    }
    return {
        "checks": checks,
        "tests": tests,
        "diagnostics": diagnostics,
        "pass": bool(all(checks.values())),
    }, s


def evaluate_all_gates(
    gate1_raw: Dict[str, Any],
    gate2_rows: List[Dict[str, Any]],
    gate3_rows: List[Dict[str, Any]],
    gate4_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    g1_ev, g1_sum = evaluate_gate1(gate1_raw)
    g2_ev, g2_sum = evaluate_gate2(gate2_rows)
    g3_ev, g3_sum = evaluate_gate3(gate3_rows)
    g4_ev, g4_sum = evaluate_gate4(gate4_rows)

    gates = {
        "gate1_first_laws_and_symplectic_conservation": g1_ev,
        "gate2_manybody_anonymous_wave_sieve": g2_ev,
        "gate3_physical_waveguide_four_digit_sieve": g3_ev,
        "gate4_nonstationary_medium_shift_reawakening": g4_ev,
    }
    summaries = {
        "gate1": g1_sum,
        "gate2": g2_sum,
        "gate3": g3_sum,
        "gate4": g4_sum,
    }
    n_checks_total = sum(len(g["checks"]) for g in gates.values())
    n_checks_passed = sum(sum(1 for v in g["checks"].values() if v) for g in gates.values())
    n_gates_passed = sum(1 for g in gates.values() if g["pass"])
    overall = bool(n_gates_passed == len(gates))

    return {
        "overall_pass": overall,
        "verdict": "PASS" if overall else ("MIXED_OR_INCONCLUSIVE" if n_gates_passed > 0 else "FAIL"),
        "gates_passed": n_gates_passed,
        "gates_total": len(gates),
        "checks_passed": n_checks_passed,
        "checks_total": n_checks_total,
        "gates": gates,
        "summaries": summaries,
    }
