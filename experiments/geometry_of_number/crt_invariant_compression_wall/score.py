"""Pre-registered 4-gate, 44-check scoring engine for Experiment R-J16 (crt_invariant_compression_wall)."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from worlds import COMPRESSION_MODES, CONFIRM_SWEEP_MS, DEV_SWEEP_MS, HEALING_AMPS


def exact_auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Exact tie-averaged Mann-Whitney AUROC P(pos > neg) + 0.5 P(pos == neg)."""
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(neg, dtype=np.float64)
    if len(p) == 0 or len(q) == 0:
        return 0.5
    diff = p[:, None] - q[None, :]
    return float(np.mean((diff > 1e-12).astype(np.float64) + 0.5 * (np.abs(diff) <= 1e-12).astype(np.float64)))


def evaluate_all_gates(
    spot_checks: Dict[str, float],
    ode_rows: List[Dict[str, Any]],
    ring_rows: List[Dict[str, Any]],
    smoke: bool,
) -> Dict[str, Any]:
    # --- GATE 1 (12 deterministic checks) ---
    g1_checks = {
        "g1_gcd_and_crt_partition": (
            spot_checks["gcd_inv_ok"] == 1.0
            and spot_checks["crt_partition_err"] <= 1e-13
            and spot_checks["pocket_bound_ok"] == 1.0
        ),
        "g1_dft_weyl_and_zero_offblock": (
            spot_checks["dft_weyl_err"] <= 1e-11
            and spot_checks["offblock_leak_err"] <= 1e-11
        ),
        "g1_low_freq_wrap_blindness": spot_checks["low_freq_wrap_blind_err"] <= 1e-11,
        "g1_unit_krylov_pocket_exclusion": spot_checks["unit_krylov_pocket_leak"] <= 1e-11,
        "g1_nyquist_wall_and_smooth_bridge": (
            spot_checks["nyquist_wall_ok"] == 1.0
            and spot_checks["smooth_bridge_leak"] > 1e-2
        ),
        "g1_prime_coset_split_zero_leak": spot_checks["prime_coset_leak"] <= 1e-11,
        "g1_ode_three_scales_present": len(ode_rows) == 3,
        "g1_ode_zero_work_and_norm": all(
            r["work_auto"] == 0.0 and r["norm_drift"] <= 1e-13 for r in ode_rows
        ),
        "g1_ode_positive_k_and_ascent": all(
            r["k_min"] > 0.0 and r["min_df_m"] >= 0.0 for r in ode_rows
        ),
        "g1_ode_bal_quarter_and_prod": all(
            r["bal_quarter"] <= 1e-5 and r["bal_prod"] <= 2e-4 for r in ode_rows
        ),
        "g1_ode_rk2_refinement": all(
            r["refine_ratio_k"] <= 0.30 and r["refine_ratio_psi"] <= 0.30 for r in ode_rows
        ),
        "g1_ode_bit_exact_restore": all(r["restore_diff"] == 0.0 for r in ode_rows),
    }

    # Partition ring rows cleanly
    b1_c = [r for r in ring_rows if r["kind"] == "composite" and r["band"] == 1]
    b1_p = [r for r in ring_rows if r["kind"] == "prime_irred" and r["band"] == 1]
    b2_c = [r for r in ring_rows if r["kind"] == "composite" and r["band"] == 2]
    b2_p = [r for r in ring_rows if r["kind"] == "prime_irred" and r["band"] == 2]
    all_c = b1_c + b2_c
    all_p = b1_p + b2_p
    reds = [r for r in ring_rows if r["kind"] == "prime_reducible"]

    # --- GATE 2 (12 checks: Full-Clock CRT Invariant Splitting & O(1/sqrt(N)) Shrinkage) ---
    max_comp_offblock = max(r["gate2"]["offblock_leak"] for r in all_c)
    min_k_mean_g2 = min(r["gate2"]["k_mean"] for r in ring_rows)
    min_trs_g2 = min(r["gate2"]["trs_break"] for r in ring_rows)
    max_herm_g2 = max(r["gate2"]["herm_err"] for r in ring_rows)
    min_unf_g2 = min(r["gate2"]["min_unfolded_diff"] for r in ring_rows)

    vx_r_mean = float(np.mean([r["gate2"]["vx_r_mean"] for r in all_c]))
    vx_s2_mean = float(np.mean([r["gate2"]["vx_sigma2"] for r in all_c]))

    def g2_vals(rows: List[Dict[str, Any]], key: str) -> List[float]:
        return [float(r["gate2"][key]) for r in rows]

    auc_b1_s = exact_auroc(g2_vals(b1_p, "s_spec"), g2_vals(b1_c, "s_spec"))
    auc_b2_s = exact_auroc(g2_vals(b2_p, "s_spec"), g2_vals(b2_c, "s_spec"))
    auc_pool_s = exact_auroc(g2_vals(all_p, "s_spec"), g2_vals(all_c, "s_spec"))

    auc_b1_p25 = exact_auroc(g2_vals(b1_c, "p_small_025"), g2_vals(b1_p, "p_small_025"))
    auc_b2_p25 = exact_auroc(g2_vals(b2_c, "p_small_025"), g2_vals(b2_p, "p_small_025"))
    auc_pool_p25 = exact_auroc(g2_vals(all_c, "p_small_025"), g2_vals(all_p, "p_small_025"))

    auc_b1_s2 = exact_auroc(g2_vals(b1_c, "sigma2_l3"), g2_vals(b1_p, "sigma2_l3"))
    auc_b2_s2 = exact_auroc(g2_vals(b2_c, "sigma2_l3"), g2_vals(b2_p, "sigma2_l3"))
    auc_pool_s2 = exact_auroc(g2_vals(all_c, "sigma2_l3"), g2_vals(all_p, "sigma2_l3"))

    auc_b1_r = exact_auroc(g2_vals(b1_p, "r_mean"), g2_vals(b1_c, "r_mean"))
    auc_b2_r = exact_auroc(g2_vals(b2_p, "r_mean"), g2_vals(b2_c, "r_mean"))
    auc_pool_r = exact_auroc(g2_vals(all_p, "r_mean"), g2_vals(all_c, "r_mean"))

    delta_s_b1 = float(np.mean(g2_vals(b1_p, "s_spec")) - np.mean(g2_vals(b1_c, "s_spec")))
    delta_s_b2 = float(np.mean(g2_vals(b2_p, "s_spec")) - np.mean(g2_vals(b2_c, "s_spec")))
    delta_s_pool = float(np.mean(g2_vals(all_p, "s_spec")) - np.mean(g2_vals(all_c, "s_spec")))

    delta_p25_b1 = float(np.mean(g2_vals(b1_c, "p_small_025")) - np.mean(g2_vals(b1_p, "p_small_025")))
    delta_p25_b2 = float(np.mean(g2_vals(b2_c, "p_small_025")) - np.mean(g2_vals(b2_p, "p_small_025")))
    delta_p25_pool = float(np.mean(g2_vals(all_c, "p_small_025")) - np.mean(g2_vals(all_p, "p_small_025")))

    delta_s2_pool = float(np.mean(g2_vals(all_c, "sigma2_l3")) - np.mean(g2_vals(all_p, "sigma2_l3")))
    delta_r_pool = float(np.mean(g2_vals(all_p, "r_mean")) - np.mean(g2_vals(all_c, "r_mean")))

    mean_pock_b1 = float(np.mean([r["pocket_frac"] for r in b1_c]))
    mean_pock_b2 = float(np.mean([r["pocket_frac"] for r in b2_c]))

    mean_r_comp = float(np.mean(g2_vals(all_c, "r_mean")))
    mean_r_prime = float(np.mean(g2_vals(all_p, "r_mean")))
    mean_r_red = float(np.mean(g2_vals(reds, "r_mean")))
    mean_s_comp = float(np.mean(g2_vals(all_c, "s_spec")))
    mean_s_prime = float(np.mean(g2_vals(all_p, "s_spec")))
    mean_s_red = float(np.mean(g2_vals(reds, "s_spec")))
    max_red_coset_leak = max(float(r["gate2"]["coset_leak"]) for r in reds)

    g2_checks = {
        "g2_composite_zero_offblock_leakage": max_comp_offblock <= 1e-11,
        "g2_living_dynamics_alive_and_chiral": (
            min_k_mean_g2 >= 1.0 and min_trs_g2 >= 1.0 and max_herm_g2 <= 1e-13 and min_unf_g2 > 0.0
        ),
        "g2_composite_unit_block_is_gue": (
            vx_r_mean >= 0.575 and vx_r_mean > mean_r_comp + 0.015
        ),
        "g2_full_clock_s_spec_separates": (
            auc_b1_s >= (0.85 if smoke else 0.90)
            and auc_pool_s >= (0.85 if smoke else 0.88)
            and delta_s_pool >= 0.035
        ),
        "g2_full_clock_p25_separates": (
            auc_b1_p25 >= (0.85 if smoke else 0.90)
            and auc_pool_p25 >= (0.85 if smoke else 0.88)
            and delta_p25_pool >= 0.015
        ),
        "g2_full_clock_sigma2_separates": (
            auc_b1_s2 >= (0.83 if smoke else 0.88)
            and auc_pool_s2 >= (0.83 if smoke else 0.85)
            and delta_s2_pool >= 0.12
        ),
        "g2_full_clock_r_separates": (
            auc_b1_r >= (0.80 if smoke else 0.85)
            and auc_pool_r >= 0.80
            and delta_r_pool >= 0.020
        ),
        "g2_band2_pocket_fraction_smaller": mean_pock_b2 < (0.88 if smoke else 0.78) * mean_pock_b1,
        "g2_crack_shrinks_with_size_s_spec": delta_s_b2 < delta_s_b1,
        "g2_crack_shrinks_with_size_p25": delta_p25_b2 < delta_p25_b1,
        "g2_reducible_primes_stronger_crack_r": (
            mean_r_red <= 0.49 and mean_r_red < mean_r_comp - 0.03
        ),
        "g2_reducible_primes_stronger_crack_s_spec": (
            mean_s_red < mean_s_comp - 0.03 and max_red_coset_leak <= 1e-11
        ),
    }

    # --- GATE 3 (8 checks: Archimedean Crack-Healing Phase Transition) ---
    g3_by_amp: Dict[str, Dict[str, float]] = {}
    for amp in HEALING_AMPS:
        key = f"{amp:.2f}"
        sp = [float(r["gate3"]["amps"][key]["s_spec"]) for r in all_p]
        sc = [float(r["gate3"]["amps"][key]["s_spec"]) for r in all_c]
        s2p = [float(r["gate3"]["amps"][key]["sigma2_l3"]) for r in all_p]
        s2c = [float(r["gate3"]["amps"][key]["sigma2_l3"]) for r in all_c]
        rp = [float(r["gate3"]["amps"][key]["r_mean"]) for r in all_p]
        rc = [float(r["gate3"]["amps"][key]["r_mean"]) for r in all_c]
        leaks = [float(r["gate3"]["amps"][key]["offblock_leak"]) for r in all_c]
        g3_by_amp[key] = {
            "auroc_s_spec": exact_auroc(sp, sc),
            "auroc_sigma2": exact_auroc(s2c, s2p),
            "auroc_r": exact_auroc(rp, rc),
            "gap_s_spec": float(np.mean(sp) - np.mean(sc)),
            "gap_sigma2": float(np.mean(s2c) - np.mean(s2p)),
            "gap_r": float(np.mean(rp) - np.mean(rc)),
            "mean_leak": float(np.mean(leaks)),
            "min_leak": float(np.min(leaks)),
            "max_leak": float(np.max(leaks)),
        }

    # Band 1 full fresh living (K(t), Phi(t)) at amp = 1.05
    b1_liv_p = [r["gate3"]["living_105"] for r in b1_p]
    b1_liv_c = [r["gate3"]["living_105"] for r in b1_c]
    liv_min_k = min(float(x["k_mean"]) for x in b1_liv_p + b1_liv_c)
    liv_min_trs = min(float(x["trs_break"]) for x in b1_liv_p + b1_liv_c)
    liv_r_p = float(np.mean([float(x["r_mean"]) for x in b1_liv_p]))
    liv_r_c = float(np.mean([float(x["r_mean"]) for x in b1_liv_c]))
    liv_auc_s = exact_auroc([float(x["s_spec"]) for x in b1_liv_p], [float(x["s_spec"]) for x in b1_liv_c])
    liv_gap_s = float(np.mean([float(x["s_spec"]) for x in b1_liv_p]) - np.mean([float(x["s_spec"]) for x in b1_liv_c]))

    chance_tol = 0.24 if smoke else 0.18
    g3_checks = {
        "g3_zero_amp_offblock_leak_zero": g3_by_amp["0.00"]["max_leak"] <= 1e-11,
        "g3_positive_amp_activates_fourier_bridge": (
            all(g3_by_amp[f"{a:.2f}"]["min_leak"] > 0.0 for a in HEALING_AMPS[1:])
            and g3_by_amp["0.02"]["mean_leak"]
            < g3_by_amp["0.08"]["mean_leak"]
            < g3_by_amp["0.25"]["mean_leak"]
            < g3_by_amp["1.05"]["mean_leak"]
        ),
        "g3_amp0_strong_separation": (
            g3_by_amp["0.00"]["auroc_s_spec"] >= (0.85 if smoke else 0.88)
            and g3_by_amp["0.00"]["auroc_sigma2"] >= (0.83 if smoke else 0.85)
        ),
        "g3_amp105_heals_s_spec_to_chance": (
            abs(g3_by_amp["1.05"]["auroc_s_spec"] - 0.50) <= chance_tol
            and abs(g3_by_amp["1.05"]["gap_s_spec"]) <= 0.020
        ),
        "g3_amp105_heals_sigma2_to_chance": (
            abs(g3_by_amp["1.05"]["auroc_sigma2"] - 0.50) <= chance_tol
            and abs(g3_by_amp["1.05"]["gap_sigma2"]) <= 0.08
        ),
        "g3_amp105_heals_r_to_chance": (
            abs(g3_by_amp["1.05"]["auroc_r"] - 0.50) <= chance_tol
            and abs(g3_by_amp["1.05"]["gap_r"]) <= 0.020
        ),
        "g3_healing_gap_monotone_drop": (
            g3_by_amp["0.00"]["gap_s_spec"] > g3_by_amp["0.08"]["gap_s_spec"] > g3_by_amp["1.05"]["gap_s_spec"]
            and abs(g3_by_amp["1.05"]["gap_s_spec"]) <= 0.25 * g3_by_amp["0.00"]["gap_s_spec"]
        ),
        "g3_full_living_amp105_heals_crack": (
            liv_min_k >= 1.50
            and liv_min_trs >= 2.0
            and liv_r_p >= 0.575
            and liv_r_c >= 0.575
            and abs(liv_auc_s - 0.50) <= (0.28 if smoke else 0.22)
            and abs(liv_gap_s) <= 0.030
        ),
    }

    # --- GATE 4 (12 checks: Classical Compression Wall Across 5 Alive Modes) ---
    g4_modes: Dict[str, Dict[str, float]] = {}
    all_comp_k_min = 1e9
    all_comp_phi_disp_min = 1e9
    for mode in COMPRESSION_MODES:
        sp = [float(r["gate4"]["modes"][mode]["s_spec"]) for r in all_p]
        sc = [float(r["gate4"]["modes"][mode]["s_spec"]) for r in all_c]
        rp = [float(r["gate4"]["modes"][mode]["r_mean"]) for r in all_p]
        rc = [float(r["gate4"]["modes"][mode]["r_mean"]) for r in all_c]
        kp = [float(r["gate4"]["modes"][mode]["k_mean"]) for r in all_p]
        kc = [float(r["gate4"]["modes"][mode]["k_mean"]) for r in all_c]
        b2_sp = [float(r["gate4"]["modes"][mode]["s_spec"]) for r in b2_p]
        b2_sc = [float(r["gate4"]["modes"][mode]["s_spec"]) for r in b2_c]
        min_k_m = min(float(r["gate4"]["modes"][mode]["k_mean"]) for r in all_p + all_c)
        min_pdisp_m = min(float(r["gate4"]["modes"][mode]["phi_disp"]) for r in all_p + all_c)
        all_comp_k_min = min(all_comp_k_min, min_k_m)
        all_comp_phi_disp_min = min(all_comp_phi_disp_min, min_pdisp_m)
        auc_s = exact_auroc(sp, sc)
        auc_r = exact_auroc(rp, rc)
        auc_k = exact_auroc(kp, kc)
        auc_b2 = exact_auroc(b2_sp, b2_sc)
        g4_modes[mode] = {
            "min_k_mean": min_k_m,
            "min_phi_disp": min_pdisp_m,
            "mean_k_p": float(np.mean(kp)),
            "mean_k_c": float(np.mean(kc)),
            "auroc_s_spec": auc_s,
            "sym_auroc_s_spec": max(auc_s, 1.0 - auc_s),
            "auroc_r": auc_r,
            "sym_auroc_r": max(auc_r, 1.0 - auc_r),
            "auroc_k_mean": auc_k,
            "band2_auroc_s_spec": auc_b2,
        }

    max_fourier_mag_diff = max(float(r["gate4"]["modes"]["fourier"]["mag_graph_diff"]) for r in all_p + all_c)
    max_ksmooth_pocket = max(float(r["gate4"]["modes"]["krylov_smooth"]["pocket_overlap"]) for r in all_c)
    all_nyq_hold = all(r["comp_b"] < int(r["p1"]) for r in all_c)

    # Resolution sweep on Band 1
    sweep_ms = DEV_SWEEP_MS if smoke else CONFIRM_SWEEP_MS
    sweep_summary: Dict[str, Dict[str, float]] = {}
    for ms in sweep_ms:
        sk = str(ms)
        sweep_summary[sk] = {
            "krylov_e1_auroc": exact_auroc(
                [float(r["gate4"]["resolution_sweep"][sk]["krylov_e1_s_spec"]) for r in b1_p],
                [float(r["gate4"]["resolution_sweep"][sk]["krylov_e1_s_spec"]) for r in b1_c],
            ),
            "block_auroc": exact_auroc(
                [float(r["gate4"]["resolution_sweep"][sk]["block_s_spec"]) for r in b1_p],
                [float(r["gate4"]["resolution_sweep"][sk]["block_s_spec"]) for r in b1_c],
            ),
        }
    sweep_summary["full"] = {
        "auroc": exact_auroc(
            [float(r["gate4"]["resolution_sweep"]["full"]["s_spec"]) for r in b1_p],
            [float(r["gate4"]["resolution_sweep"]["full"]["s_spec"]) for r in b1_c],
        ),
    }

    primary_m_key = str(15 if smoke else 25)
    b2_tol = 0.28 if smoke else 0.22
    g4_checks = {
        "g4_all_compressed_living_lattices_alive": all_comp_k_min >= 0.50 and all_comp_phi_disp_min >= 0.01,
        "g4_fourier_exact_magnitude_wrap_blindness": max_fourier_mag_diff <= 1e-11,
        "g4_fourier_living_hits_wall": (
            abs(g4_modes["fourier"]["auroc_s_spec"] - 0.50) <= chance_tol
            and abs(g4_modes["fourier"]["auroc_k_mean"] - 0.50) <= chance_tol
            and abs(g4_modes["fourier"]["auroc_r"] - 0.50) <= chance_tol
        ),
        "g4_krylov_smooth_exact_zero_pocket_overlap": max_ksmooth_pocket <= 1e-11,
        "g4_krylov_smooth_living_hits_wall": (
            abs(g4_modes["krylov_smooth"]["auroc_s_spec"] - 0.50) <= chance_tol
            and abs(g4_modes["krylov_smooth"]["auroc_r"] - 0.50) <= chance_tol
        ),
        "g4_block_nyquist_wall_verified": (
            all_nyq_hold
            and abs(g4_modes["block"]["auroc_s_spec"] - 0.50) <= chance_tol
            and abs(g4_modes["block"]["auroc_r"] - 0.50) <= chance_tol
        ),
        "g4_krylov_e1_living_hits_wall": (
            abs(g4_modes["krylov_e1"]["auroc_s_spec"] - 0.50) <= chance_tol
            and abs(g4_modes["krylov_e1"]["auroc_r"] - 0.50) <= chance_tol
        ),
        "g4_haar_living_hits_wall": (
            abs(g4_modes["haar"]["auroc_s_spec"] - 0.50) <= chance_tol
            and abs(g4_modes["haar"]["auroc_r"] - 0.50) <= chance_tol
        ),
        "g4_full_beats_every_compressed_mode_s_spec": all(
            auc_pool_s >= g4_modes[m]["sym_auroc_s_spec"] + (0.12 if smoke else 0.18)
            for m in COMPRESSION_MODES
        ),
        "g4_full_beats_every_compressed_mode_r": all(
            auc_pool_r >= g4_modes[m]["sym_auroc_r"] + (0.08 if smoke else 0.12)
            for m in COMPRESSION_MODES
        ),
        "g4_band2_compressed_uniformly_null": all(
            abs(g4_modes[m]["band2_auroc_s_spec"] - 0.50) <= b2_tol
            for m in COMPRESSION_MODES
        ),
        "g4_resolution_sweep_wall_to_full_lift": (
            abs(sweep_summary[primary_m_key]["krylov_e1_auroc"] - 0.50) <= b2_tol
            and abs(sweep_summary[primary_m_key]["block_auroc"] - 0.50) <= b2_tol
            and sweep_summary["full"]["auroc"] >= (0.85 if smoke else 0.90)
        ),
    }

    gates = {
        "gate1_spot_checks_and_metriplectic": {
            "pass": all(g1_checks.values()),
            "checks": g1_checks,
            "spot_checks": spot_checks,
            "ode_scales": ode_rows,
        },
        "gate2_crt_invariant_splitting_and_scaling": {
            "pass": all(g2_checks.values()),
            "checks": g2_checks,
            "metrics": {
                "n_band1_comp": len(b1_c),
                "n_band1_prime": len(b1_p),
                "n_band2_comp": len(b2_c),
                "n_band2_prime": len(b2_p),
                "n_reducible_prime": len(reds),
                "max_comp_offblock_leak": float(max_comp_offblock),
                "max_red_coset_leak": float(max_red_coset_leak),
                "min_k_mean": float(min_k_mean_g2),
                "min_trs_break": float(min_trs_g2),
                "max_herm_err": float(max_herm_g2),
                "min_unfolded_diff": float(min_unf_g2),
                "vx_r_mean": vx_r_mean,
                "vx_sigma2_mean": vx_s2_mean,
                "mean_pock_band1": mean_pock_b1,
                "mean_pock_band2": mean_pock_b2,
                "mean_r_prime": mean_r_prime,
                "mean_r_comp": mean_r_comp,
                "mean_r_reducible": mean_r_red,
                "mean_s_spec_prime": mean_s_prime,
                "mean_s_spec_comp": mean_s_comp,
                "mean_s_spec_reducible": mean_s_red,
                "auroc_s_spec_band1": auc_b1_s,
                "auroc_s_spec_band2": auc_b2_s,
                "auroc_s_spec_pooled": auc_pool_s,
                "auroc_p25_band1": auc_b1_p25,
                "auroc_p25_band2": auc_b2_p25,
                "auroc_p25_pooled": auc_pool_p25,
                "auroc_sigma2_band1": auc_b1_s2,
                "auroc_sigma2_band2": auc_b2_s2,
                "auroc_sigma2_pooled": auc_pool_s2,
                "auroc_r_band1": auc_b1_r,
                "auroc_r_band2": auc_b2_r,
                "auroc_r_pooled": auc_pool_r,
                "delta_s_spec_band1": delta_s_b1,
                "delta_s_spec_band2": delta_s_b2,
                "delta_s_spec_pooled": delta_s_pool,
                "delta_p25_band1": delta_p25_b1,
                "delta_p25_band2": delta_p25_b2,
                "delta_p25_pooled": delta_p25_pool,
                "delta_sigma2_pooled": delta_s2_pool,
                "delta_r_pooled": delta_r_pool,
            },
        },
        "gate3_archimedean_crack_healing": {
            "pass": all(g3_checks.values()),
            "checks": g3_checks,
            "by_amp": g3_by_amp,
            "living_105_band1": {
                "min_k_mean": liv_min_k,
                "min_trs_break": liv_min_trs,
                "mean_r_prime": liv_r_p,
                "mean_r_comp": liv_r_c,
                "auroc_s_spec": liv_auc_s,
                "gap_s_spec": liv_gap_s,
            },
        },
        "gate4_classical_compression_wall": {
            "pass": all(g4_checks.values()),
            "checks": g4_checks,
            "modes": g4_modes,
            "metrics": {
                "all_comp_k_min": float(all_comp_k_min),
                "all_comp_phi_disp_min": float(all_comp_phi_disp_min),
                "max_fourier_mag_diff": float(max_fourier_mag_diff),
                "max_krylov_smooth_pocket_overlap": float(max_ksmooth_pocket),
                "all_nyquist_hold": bool(all_nyq_hold),
            },
            "resolution_sweep_band1": sweep_summary,
        },
    }

    all_checks = [v for g in gates.values() for v in g["checks"].values()]
    gates_passed = sum(1 for g in gates.values() if g["pass"])
    verdict = "PASS" if gates_passed == 4 else "FAIL"
    return {
        "experiment": "R-J16",
        "slug": "crt_invariant_compression_wall",
        "split": "DEV_SMOKE" if smoke else "SEALED_CONFIRM",
        "evidence_tier": "PRELIMINARY / EXPLORATORY (pre-audit confirmatory archive)" if not smoke else "PRELIMINARY / EXPLORATORY (DEV smoke)",
        "verdict": verdict,
        "gates_passed": gates_passed,
        "gates_total": 4,
        "checks_passed": sum(1 for v in all_checks if v),
        "checks_total": len(all_checks),
        "evaluation_accounting": {
            "gate1_spot_panel": 1,
            "gate1_seeded_ode_trajectories": len(ode_rows),
            "ring_clock_evaluations": len(ring_rows),
            "total": 1 + len(ode_rows) + len(ring_rows),
        },
        "gates": gates,
    }
