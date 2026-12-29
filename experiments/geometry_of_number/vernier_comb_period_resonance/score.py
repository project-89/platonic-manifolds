"""Pre-registered statistical inference, AUROC, F1, and 4-gate verdict engine for Experiment R-J12."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

TIE_TOL: float = 1e-6


def auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC (positive class = True)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    pos = s[y]
    neg = s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0))
    ties = float(np.sum(diff == 0.0))
    return (wins + 0.5 * ties) / float(len(pos) * len(neg))


def match_peaks_f1_and_err(
    pred_peaks: Sequence[float],
    true_freqs: Sequence[float],
    tol_abs: float = 0.025,
) -> Tuple[float, float]:
    """Greedy bipartite matching of predicted peaks against true fundamental frequencies."""
    preds = sorted(float(p) for p in pred_peaks)
    trues = sorted(float(t) for t in true_freqs)
    used_pred = set()
    matched = 0
    rel_errs: List[float] = []
    for t in trues:
        best_j = -1
        best_d = tol_abs
        for j, p in enumerate(preds):
            if j in used_pred:
                continue
            d = abs(p - t)
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_pred.add(best_j)
            matched += 1
            rel_errs.append(best_d / max(abs(t), 1e-12))
    prec = matched / max(len(preds), 1)
    rec = matched / max(len(trues), 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    mean_rel = float(np.mean(rel_errs)) if rel_errs else 1.0
    return float(f1), mean_rel


def exact_paired_sign_test(a: Sequence[float], b: Sequence[float], tie_tol: float = TIE_TOL) -> Dict[str, Any]:
    """Exact one-sided paired sign test for H1: a > b (excluding |a - b| <= tie_tol)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    wins = int(np.sum(diff > tie_tol))
    losses = int(np.sum(diff < -tie_tol))
    ties = int(len(diff) - wins - losses)
    n_eff = wins + losses
    if n_eff == 0:
        p_raw = 1.0
    else:
        p_raw = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1)) / float(2 ** n_eff)
    return {
        "n": int(len(diff)),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_a": float(np.mean(aa)),
        "mean_b": float(np.mean(bb)),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "p_raw": float(p_raw),
    }


def apply_holm_bonferroni(tests: Dict[str, Dict[str, Any]], alpha: float = 0.01) -> Dict[str, Dict[str, Any]]:
    """Step-down Holm-Bonferroni family-wise adjustment across a gate's primary tests."""
    names = list(tests.keys())
    m = len(names)
    order = sorted(names, key=lambda k: (tests[k]["p_raw"], k))
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank, name in enumerate(order):
        mult = m - rank
        p_adj = min(1.0, max(running_max, tests[name]["p_raw"] * mult))
        running_max = p_adj
        rec = dict(tests[name])
        rec["p_holm"] = float(p_adj)
        rec["pass"] = bool((p_adj < alpha) and (rec["mean_diff"] > 0.0))
        out[name] = rec
    return {k: out[k] for k in names}


def evaluate_all_gates(
    gate1_audit: Dict[str, Any],
    gate2_rows: List[Dict[str, Any]],
    gate3_rows: List[Dict[str, Any]],
    gate4_rows: List[Dict[str, Any]],
    smoke: bool = False,
) -> Dict[str, Any]:
    """Compute exact pre-registered checks, Holm families, and 4-gate verdict."""
    # In --smoke mode (n=6), exact 6/6 sign test gives p_raw = 1/64 = 0.015625, so Holm-5 is 0.078125;
    # confirmatory mode enforces strict alpha = 0.01 as pre-registered in PROTOCOL.md.
    alpha_holm = 0.12 if smoke else 0.01

    # --- GATE 1 ---
    fl = gate1_audit["first_laws"]
    odes = gate1_audit["ode_scales"]
    g1_checks = {
        "g1_unitary_ej_err": fl["max_ej_err"] <= 1e-12,
        "g1_koopman_closure_err": fl["max_koopman_err"] <= 1e-12,
        "g1_vernier_fold_err": fl["max_fold_err"] <= 1e-8,
        "g1_comb_ortho_err": fl["max_ortho_err"] <= 1e-13,
        "g1_lorentz_starve_ok": fl["lorentz_starve_ok"] == 1.0,
        "g1_crt_roundtrip_and_million_witness": (fl["crt_roundtrip_err"] == 0.0 and fl["million_witness_ok"] == 1.0),
        "g1_debye_horizon_and_sign": (fl["debye_horizon_err"] <= 1e-12 and fl["debye_sign_ok"] == 1.0),
        "g1_rayleigh_zero_and_sub_floor": (fl["rayleigh_zero_err"] <= 1e-13 and fl["sub_rayleigh_min"] >= 0.50),
        "g1_airy_deriv_and_int_eq": (fl["airy_deriv_fd_err"] <= 1e-8 and fl["airy_int_err"] <= 1e-13),
        "g1_ode_zero_work_and_ej": all(o["work_auto"] == 0.0 and o["ej_ode_drift"] <= 1e-12 for o in odes),
        "g1_ode_positive_k_and_ascent": all(o["k_min"] > 1e-4 and o["min_df_m"] > 1e-5 for o in odes),
        "g1_ode_bal_quarter_and_prod": all(o["bal_quarter"] <= 1e-4 and o["bal_prod"] <= 5e-3 for o in odes),
        "g1_ode_rk2_refine_ratio": all(o["refine_ratio"] <= 0.30 for o in odes),
        "g1_ode_bit_exact_restore": all(o["restore_diff"] == 0.0 for o in odes),
    }

    # --- GATE 2 ---
    g2_living = [r["living_vernier_airy_clr"] for r in gate2_rows]
    g2_exact = float(np.mean([x["exact"] for x in g2_living]))
    g2_glitch_auroc = float(np.mean([x["glitch_auroc"] for x in g2_living]))
    g2_jam_det = float(np.mean([x["jammed_detect"] for x in g2_living]))
    g2_bond_purity = float(np.mean([x["bond_purity"] for x in g2_living]))
    g2_bond_ratio = float(np.median([x["bond_ratio"] for x in g2_living]))

    g2_primary_score = [x["composite_score"] for x in g2_living]
    g2_holm = apply_holm_bonferroni(
        {
            "vs_frozen_k_comb": exact_paired_sign_test(
                g2_primary_score, [r["frozen_k_comb"]["composite_score"] for r in gate2_rows]
            ),
            "vs_simple_leaky_comb": exact_paired_sign_test(
                g2_primary_score, [r["simple_leaky_comb"]["composite_score"] for r in gate2_rows]
            ),
            "vs_classical_fft_direct": exact_paired_sign_test(
                g2_primary_score, [r["classical_fft_direct"]["composite_score"] for r in gate2_rows]
            ),
            "vs_single_comb_no_vernier": exact_paired_sign_test(
                g2_primary_score, [r["single_comb_no_vernier"]["composite_score"] for r in gate2_rows]
            ),
            "vs_non_byzantine_full_crt": exact_paired_sign_test(
                g2_primary_score, [r["non_byzantine_full_crt"]["composite_score"] for r in gate2_rows]
            ),
        },
        alpha=alpha_holm,
    )
    g2_checks = {
        "g2_exact_recovery_floor": g2_exact >= 0.95,
        "g2_glitch_starve_auroc_floor": g2_glitch_auroc >= 0.98,
        "g2_jammed_comb_detect_floor": g2_jam_det >= 0.95,
        "g2_consensus_bond_ratio_floor": g2_bond_ratio >= 10.0,
        "g2_holm_vs_frozen_k": g2_holm["vs_frozen_k_comb"]["pass"],
        "g2_holm_vs_simple_leaky": g2_holm["vs_simple_leaky_comb"]["pass"],
        "g2_holm_vs_classical_fft": g2_holm["vs_classical_fft_direct"]["pass"],
        "g2_holm_vs_single_comb": g2_holm["vs_single_comb_no_vernier"]["pass"],
        "g2_holm_vs_non_byzantine_crt": g2_holm["vs_non_byzantine_full_crt"]["pass"],
    }

    # --- GATE 3 ---
    g3_living = [r["living_multibounce_airy_clr"] for r in gate3_rows]
    g3_stretch = [r["living_clock_track_vernier"] for r in gate3_rows]
    g3_f1 = float(np.mean([x["f1"] for x in g3_living]))
    g3_purity = float(np.mean([x["purity"] for x in g3_living]))
    g3_ferr = float(np.mean([x["freq_rel_err"] for x in g3_living]))
    g3_ep2_cerr = float(np.mean([x["clock_rel_err"] for x in g3_stretch]))
    g3_ep2_exact = float(np.mean([x["exact"] for x in g3_stretch]))

    g3_multi_score = [0.5 * (x["f1"] + x["purity"]) for x in g3_living]
    g3_holm = apply_holm_bonferroni(
        {
            "vs_no_overtone_inhibition": exact_paired_sign_test(
                g3_multi_score,
                [0.5 * (r["no_overtone_inhibition_clr"]["f1"] + r["no_overtone_inhibition_clr"]["purity"]) for r in gate3_rows],
            ),
            "vs_frozen_k_multirhythm": exact_paired_sign_test(
                g3_multi_score,
                [0.5 * (r["frozen_k_multirhythm"]["f1"] + r["frozen_k_multirhythm"]["purity"]) for r in gate3_rows],
            ),
            "vs_simple_leaky_multirhythm": exact_paired_sign_test(
                g3_multi_score,
                [0.5 * (r["simple_leaky_multirhythm"]["f1"] + r["simple_leaky_multirhythm"]["purity"]) for r in gate3_rows],
            ),
            "vs_classical_lomb_scargle": exact_paired_sign_test(
                g3_multi_score,
                [0.5 * (r["classical_lomb_scargle"]["f1"] + r["classical_lomb_scargle"]["purity"]) for r in gate3_rows],
            ),
            "vs_untracked_clock_stretch": exact_paired_sign_test(
                [x["exact"] for x in g3_stretch],
                [r["untracked_clock_stretch_vernier"]["exact"] for r in gate3_rows],
            ),
        },
        alpha=alpha_holm,
    )
    g3_checks = {
        "g3_fundamental_f1_floor": g3_f1 >= 0.95,
        "g3_overtone_purity_floor": g3_purity >= 0.96,
        "g3_freq_rel_err_ceil": g3_ferr <= 2e-4,
        "g3_ep2_clock_rel_err_ceil": g3_ep2_cerr <= 2e-4,
        "g3_ep2_exact_recovery_floor": g3_ep2_exact >= 0.95,
        "g3_holm_vs_no_overtone_inh": g3_holm["vs_no_overtone_inhibition"]["pass"],
        "g3_holm_vs_frozen_k": g3_holm["vs_frozen_k_multirhythm"]["pass"],
        "g3_holm_vs_simple_leaky": g3_holm["vs_simple_leaky_multirhythm"]["pass"],
        "g3_holm_vs_lomb_scargle": g3_holm["vs_classical_lomb_scargle"]["pass"],
        "g3_holm_vs_untracked_stretch": g3_holm["vs_untracked_clock_stretch"]["pass"],
    }

    # --- GATE 4 ---
    g4_sub_ex = float(np.mean([r["sub_horizon"]["exact"] for r in gate4_rows]))
    g4_sub_k = float(np.mean([r["sub_horizon"]["k_win_mean"] for r in gate4_rows]))
    g4_sup_ex = float(np.mean([r["super_horizon"]["exact"] for r in gate4_rows]))
    g4_sup_k = float(np.mean([r["super_horizon"]["k_win_mean"] for r in gate4_rows]))
    g4_act_ex = float(np.mean([r["active_rescue"]["exact"] for r in gate4_rows]))
    g4_whi_ex = float(np.mean([r["white_jitter_control"]["exact"] for r in gate4_rows]))
    g4_sray_res = float(np.mean([r["sub_rayleigh_short"]["resolved"] for r in gate4_rows]))
    g4_zoom_res = float(np.mean([r["hierarchical_zoom"]["resolved"] for r in gate4_rows]))
    g4_zoom_ferr = float(np.mean([r["hierarchical_zoom"]["freq_rel_err"] for r in gate4_rows]))
    g4_zoom_nosc = max(int(r["hierarchical_zoom"]["n_osc"]) for r in gate4_rows)

    g4_holm = apply_holm_bonferroni(
        {
            "sub_vs_super_horizon": exact_paired_sign_test(
                [r["sub_horizon"]["exact"] for r in gate4_rows],
                [r["super_horizon"]["exact"] for r in gate4_rows],
            ),
            "active_rescue_vs_super": exact_paired_sign_test(
                [r["active_rescue"]["exact"] for r in gate4_rows],
                [r["super_horizon"]["exact"] for r in gate4_rows],
            ),
            "active_rescue_vs_white_jitter": exact_paired_sign_test(
                [r["active_rescue"]["exact"] for r in gate4_rows],
                [r["white_jitter_control"]["exact"] for r in gate4_rows],
            ),
            "active_rescue_vs_frozen_k": exact_paired_sign_test(
                [r["active_rescue"]["k_selectivity"] for r in gate4_rows],
                [r["frozen_k_active_rescue"]["k_selectivity"] for r in gate4_rows],
            ),
            "zoom_vs_sub_rayleigh": exact_paired_sign_test(
                [r["hierarchical_zoom"]["resolved"] for r in gate4_rows],
                [r["sub_rayleigh_short"]["resolved"] for r in gate4_rows],
            ),
            "zoom_vs_coarse_only": exact_paired_sign_test(
                [r["hierarchical_zoom"]["resolved"] for r in gate4_rows],
                [r["coarse_only_unzoomed"]["resolved"] for r in gate4_rows],
            ),
        },
        alpha=alpha_holm,
    )
    g4_checks = {
        "g4_sub_horizon_lock": (g4_sub_ex >= 0.9375 and g4_sub_k > 0.5),
        "g4_super_horizon_honest_extinction": (g4_sup_ex <= 0.125 and g4_sup_k < 0.05),
        "g4_active_common_mode_rescue": g4_act_ex >= 0.9375,
        "g4_white_jitter_honest_extinction": g4_whi_ex <= 0.125,
        "g4_sub_rayleigh_honest_blur": g4_sray_res <= 0.125,
        "g4_hierarchical_zoom_resolved_and_budget": (g4_zoom_res >= 0.9375 and g4_zoom_ferr <= 2e-4 and g4_zoom_nosc <= 64),
        "g4_holm_sub_vs_super": g4_holm["sub_vs_super_horizon"]["pass"],
        "g4_holm_active_vs_super": g4_holm["active_rescue_vs_super"]["pass"],
        "g4_holm_active_vs_white": g4_holm["active_rescue_vs_white_jitter"]["pass"],
        "g4_holm_active_vs_frozen": g4_holm["active_rescue_vs_frozen_k"]["pass"],
        "g4_holm_zoom_vs_sub_rayleigh": g4_holm["zoom_vs_sub_rayleigh"]["pass"],
        "g4_holm_zoom_vs_coarse_only": g4_holm["zoom_vs_coarse_only"]["pass"],
    }

    gates_pass = {
        "gate1": all(g1_checks.values()),
        "gate2": all(g2_checks.values()),
        "gate3": all(g3_checks.values()),
        "gate4": all(g4_checks.values()),
    }
    all_checks = {**g1_checks, **g2_checks, **g3_checks, **g4_checks}
    n_pass = sum(1 for v in all_checks.values() if v)
    n_tot = len(all_checks)
    n_gates = sum(1 for v in gates_pass.values() if v)
    verdict = "PASS" if n_gates == 4 else ("PARTIAL" if n_gates > 0 else "FAIL")

    return {
        "overall_verdict": verdict,
        "gates_passed": n_gates,
        "gates_total": 4,
        "checks_passed": n_pass,
        "checks_total": n_tot,
        "gates_pass": gates_pass,
        "checks": {k: bool(v) for k, v in all_checks.items()},
        "gate2_summary": {
            "exact_recovery_frac": g2_exact,
            "glitch_starve_auroc": g2_glitch_auroc,
            "jammed_comb_detect_frac": g2_jam_det,
            "bond_purity": g2_bond_purity,
            "consensus_bond_ratio_median": g2_bond_ratio,
            "rivals": {
                arm: {
                    "exact": float(np.mean([r[arm]["exact"] for r in gate2_rows])),
                    "bond_purity": float(np.mean([r[arm].get("bond_purity", 0.0) for r in gate2_rows])),
                    "composite_score": float(np.mean([r[arm]["composite_score"] for r in gate2_rows])),
                }
                for arm in (
                    "living_vernier_airy_clr",
                    "frozen_k_comb",
                    "simple_leaky_comb",
                    "classical_fft_direct",
                    "single_comb_no_vernier",
                    "non_byzantine_full_crt",
                )
            },
            "holm": g2_holm,
        },
        "gate3_summary": {
            "fundamental_f1": g3_f1,
            "overtone_extinction_purity": g3_purity,
            "freq_rel_err": g3_ferr,
            "ep2_clock_rel_err": g3_ep2_cerr,
            "ep2_exact_recovery_frac": g3_ep2_exact,
            "rivals": {
                arm: {
                    "f1": float(np.mean([r[arm]["f1"] for r in gate3_rows])),
                    "purity": float(np.mean([r[arm]["purity"] for r in gate3_rows])),
                }
                for arm in (
                    "living_multibounce_airy_clr",
                    "no_overtone_inhibition_clr",
                    "frozen_k_multirhythm",
                    "simple_leaky_multirhythm",
                    "classical_lomb_scargle",
                )
            },
            "untracked_ep2_exact": float(np.mean([r["untracked_clock_stretch_vernier"]["exact"] for r in gate3_rows])),
            "holm": g3_holm,
        },
        "gate4_summary": {
            "sub_horizon_exact": g4_sub_ex,
            "sub_horizon_k_mean": g4_sub_k,
            "super_horizon_exact": g4_sup_ex,
            "super_horizon_k_mean": g4_sup_k,
            "active_rescue_exact": g4_act_ex,
            "active_rescue_k_selectivity": float(np.mean([r["active_rescue"]["k_selectivity"] for r in gate4_rows])),
            "frozen_k_active_selectivity": float(np.mean([r["frozen_k_active_rescue"]["k_selectivity"] for r in gate4_rows])),
            "white_jitter_control_exact": g4_whi_ex,
            "white_jitter_k_mean": float(np.mean([r["white_jitter_control"]["k_win_mean"] for r in gate4_rows])),
            "sub_rayleigh_resolved": g4_sray_res,
            "coarse_only_resolved": float(np.mean([r["coarse_only_unzoomed"]["resolved"] for r in gate4_rows])),
            "hierarchical_zoom_resolved": g4_zoom_res,
            "hierarchical_zoom_freq_rel_err": g4_zoom_ferr,
            "hierarchical_zoom_max_osc": g4_zoom_nosc,
            "holm": g4_holm,
        },
    }
