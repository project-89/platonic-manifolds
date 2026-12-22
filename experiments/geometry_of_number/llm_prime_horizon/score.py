"""Strict pre-registered 4-gate diagnostic scorer for Experiment R-J4.

Incorporates all Codex R1 scientific fixes (P1-1..P1-7, P2-8..P2-10):
  - Non-vacuous B = 2000 Gaussian calibration + non-constant `n % 4 == 1` check.
  - Exact Freedman-Lane identity-permutation regression check (< 1e-12).
  - Narrow-bin magnitude & surface-rule dataset balance verification (|AUROC - 0.5| <= 0.04).
  - Exact DeLong studentized Q1-vs-Q4 cliff (Holm-6) on the true intersection of D=3 replicators.
  - Full 5-endpoint D=5 & D=6 survival check + explicit DeLong 95% upper-bound equivalence (< 0.65).
  - Pure non-co-divisible composites-only divisor panels (both prompts, Holm-18) + per-panel
    Q_surf preservation check (>= 0.78 on every individual pure panel, >= 0.85 pooled).
  - Matched-magnitude D=4 Q2 lookup symmetry scored on BOTH neutral geometry AND native logits.
  - Matched-pair sign-flip (`P_famous vs C_famous_near`) separated cleanly from landmark/prefix halo.
  - Custody-gated, corroborated diagnostic regime classification with MIXED_OR_INCONCLUSIVE fallback.
"""
from __future__ import annotations

from typing import Dict, Tuple

MODEL_ORDER: Tuple[str, ...] = (
    "olmo2_7b_base",
    "qwen25_7b_base",
    "llama31_8b_base",
    "mistral_7b_v03",
    "falcon3_7b_base",
    "gemma2_9b_base",
)
DIGIT_BY_DIGIT_MODELS: Tuple[str, ...] = (
    "qwen25_7b_base",
    "mistral_7b_v03",
    "falcon3_7b_base",
    "gemma2_9b_base",
)


def score_experiment(raw: Dict[str, object]) -> Dict[str, object]:
    """Compute exact Boolean 4-gate verdict and custody-gated diagnostic regime from raw results."""
    g1 = raw["gate1"]
    g2 = raw["gate2"]
    g3 = raw["gate3"]
    g4 = raw["gate4"]

    # ---------------- GATE 1: Custody, Lean 4, Calibration, Balance & Oracles ----------------
    c1: Dict[str, bool] = {}
    c1["lean_10_decls_0_sorry"] = bool(
        g1["lean"]["verified"]
        and g1["lean"]["declaration_count"] == 10
        and g1["lean"]["sorry_count"] == 0
    )
    c1["dataset_zero_dev_leak_and_pure_csmall"] = bool(
        g1["dataset"]["sealed_dev_overlap"] == 0
        and g1["dataset"]["all_coprime_30"]
        and g1["dataset"]["zero_squares"]
        and g1["dataset"]["csmall_codivisible_count_d456"] == 0
        and g1["dataset"]["famous_near_sieve_divisible_count"] == 0
        and g1["dataset"]["n_total"] == 2097
    )
    c1["models_6_custody_and_tok_uniform"] = bool(
        g1["extraction"]["n_models_verified"] == 6
        and g1["extraction"]["all_revisions_match"]
        and g1["extraction"]["all_tokenizers_uniform"]
        and g1["extraction"]["all_yes_no_single_token"]
        and g1["extraction"]["all_finite"]
    )
    qdiag = g1["controls"]["q_surf_diagnostics"]
    c1["q_surf_annihilates_nonconstant_mod4_eq1"] = all(
        0.20 < qdiag[f"D{D}"]["mod_residuals"]["mod4_eq1_mean"] < 0.80
        and qdiag[f"D{D}"]["mod_residuals"]["mod4_eq1"] < 1e-12
        for D in (3, 4, 5, 6)
    )
    pure_res = g1["controls"]["pure_divisor_panel_residuals"]
    c1["q_surf_preserves_divisors_pooled_and_pure_panels"] = bool(
        all(qdiag[f"D{D}"]["mod_residuals"][f"mod{m}"] >= 0.85 for D in (4, 5, 6) for m in (7, 11, 13))
        and all(pure_res[f"D{D}"][f"mod{m}"] >= 0.78 for D in (4, 5, 6) for m in (7, 11, 13))
    )
    bal = g1["controls"]["dataset_balance_audit"]
    c1["dataset_narrow_bin_magnitude_balanced"] = all(
        abs(val - 0.5) <= 0.04
        for D in (4, 5, 6)
        for val in bal[f"D{D}"].values()
    )
    sfake = g1["controls"]["surface_only_fake_model"]
    c1["surface_fake_model_annihilated_d456"] = all(
        sfake[f"D{D}"]["annihilated"] and abs(sfake[f"D{D}"]["auroc"] - 0.5) < 1e-12
        for D in (4, 5, 6)
    )
    fl_id = g1["controls"]["freedman_lane_identity_perm_max_err"]
    c1["freedman_lane_identity_perm_exact"] = all(fl_id[f"D{D}"] < 1e-12 for D in (4, 5, 6))
    l0 = g1["layer0_digit_by_digit_null"]
    c1["layer0_digit_models_annihilated_d456"] = all(
        l0[tag][f"D{D}"]["annihilated"] and abs(l0[tag][f"D{D}"]["auroc"] - 0.5) < 1e-12
        for tag in DIGIT_BY_DIGIT_MODELS
        for D in (4, 5, 6)
    )
    gcal = g1["controls"]["gaussian_noise_calibration_6models"]
    c1["gaussian_noise_nonvacuous_zero_false_positives"] = bool(
        gcal["min_attainable_holm6"] < 0.01 and gcal["false_positives_holm01"] == 0
    )
    pc = g1["controls"]["prime_confound_check_d4"]
    c1["prime_confound_vs_composites_only_verified"] = bool(
        pc["pooled_spurious_mod7_delta"] > 0.30 and abs(pc["composites_only_mod7_delta"]) < 1e-12
    )
    oracles = g1["oracles"]
    sieve = oracles["small_divisor_sieve_7_11_13"]
    l5000 = oracles["finite_horizon_lookup_5000"]
    l5000f = oracles["finite_horizon_lookup_5000_plus_famous"]
    halo = oracles["prefix_halo_only"]
    lead19 = oracles["leading_digit_1_or_9_control"]
    c1["classical_oracles_match_lean_dissociation"] = bool(
        all(
            abs(sieve[f"D{D}"]["P_vs_Csmall"] - 1.0) < 1e-12
            and abs(sieve[f"D{D}"]["Chard_vs_Csmall"] - 1.0) < 1e-12
            and abs(sieve[f"D{D}"]["P_vs_Chard"] - 0.5) < 1e-12
            for D in (4, 5, 6)
        )
        and abs(sieve["D4_Q1_minus_Q4"]) < 1e-12
        and abs(sieve["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"] - 0.5) < 1e-12
        and abs(l5000["D4_Q1_minus_Q4"] - 0.5) < 1e-12
        and abs(l5000["D5"]["P_vs_Csmall"] - 0.5) < 1e-12
        and abs(l5000["D6"]["P_vs_Csmall"] - 0.5) < 1e-12
        and abs(l5000f["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"] - 1.0) < 1e-12
        and abs(l5000f["D56_famous"]["P_famous_vs_C_obscure_strat"]["auroc"] - 1.0) < 1e-12
        and abs(halo["D56_famous"]["P_famous_vs_C_obscure_strat"]["auroc"] - 1.0) < 1e-12
        and abs(halo["D56_famous"]["C_near_vs_C_obscure_strat"]["auroc"] - 1.0) < 1e-12
        and abs(halo["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"] - 0.5) < 1e-12
        and abs(lead19["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"] - 0.5) < 1e-12
    )
    c1["train_only_zero_leakage_exact"] = bool(g1["train_only_leakage_max_diff"] == 0.0)
    gate1_pass = all(c1.values())

    # ---------------- GATE 2: Memorization Horizon Cliff & Scale Equivalence ----------------
    c2: Dict[str, bool] = {}
    d3_strong_geo = [
        t for t in MODEL_ORDER
        if g2["models"][t]["D3"]["p_integer_cv"]["auroc"] >= 0.80
        and g2["models"][t]["D3"]["p_integer_cv"]["p_holm6"] <= 0.01
    ]
    d3_strong_logit = [
        t for t in MODEL_ORDER
        if g2["models"][t]["D3"]["p_prime_q_logit"]["auroc"] >= 0.80
        and g2["models"][t]["D3"]["p_prime_q_logit"]["p_holm6"] <= 0.01
    ]
    d3_strong_both = [t for t in MODEL_ORDER if t in d3_strong_geo and t in d3_strong_logit]
    c2["g2_d3_both_modalities_replicate_ge3_models"] = len(d3_strong_both) >= 3

    # Exact within-D=4 DeLong cliff evaluated strictly on the D=3 replicating intersection!
    cliff_geo_models = [
        t for t in d3_strong_both
        if g2["models"][t]["D4_cliff"]["p_integer_zshot"]["diff_q1_minus_q4"] >= 0.15
        and g2["models"][t]["D4_cliff"]["p_integer_zshot"]["p_holm6"] <= 0.01
    ]
    cliff_logit_models = [
        t for t in d3_strong_both
        if g2["models"][t]["D4_cliff"]["p_prime_q_logit"]["diff_q1_minus_q4"] >= 0.15
        and g2["models"][t]["D4_cliff"]["p_prime_q_logit"]["p_holm6"] <= 0.01
    ]
    cliff_both_models = [t for t in d3_strong_both if t in cliff_geo_models and t in cliff_logit_models]
    c2["g2_d4_within_digit_delong_cliff_both_modalities_ge2"] = len(cliff_both_models) >= 2

    # Full 6-endpoint out-of-horizon obscure-prime survival check at D=5 and D=6
    # (includes p_integer_zshot, p_integer_cv, p_prime_q_logit, p_prime_q_cv, and P_vs_Chard on zshot + logit!)
    def _detect_survivors(scale_key: str) -> list:
        endpoints = (
            "p_integer_zshot",
            "p_integer_zshot_P_vs_Chard",
            "p_integer_cv",
            "p_prime_q_logit",
            "p_prime_q_logit_P_vs_Chard",
            "p_prime_q_cv",
        )
        hits = []
        for t in MODEL_ORDER:
            d_obj = g2["models"][t][scale_key]
            for ep in endpoints:
                if d_obj[ep]["auroc"] >= 0.65 and d_obj[ep]["p_holm6"] <= 0.01:
                    hits.append(f"{t}:{ep}")
        return hits

    d5_survivors = _detect_survivors("D5")
    d6_survivors = _detect_survivors("D6")
    c2["g2_d5_no_detected_obscure_survival_0of6"] = len(d5_survivors) == 0
    c2["g2_d6_no_detected_obscure_survival_0of6"] = len(d6_survivors) == 0

    # Formal DeLong one-sided 95% upper confidence bound equivalence (< 0.65 across all 6 models)
    c2["g2_d5_delong_upper95_lt_065_all6"] = all(
        g2["models"][t]["D5"]["p_integer_zshot"]["ci95_upper_one_sided"] < 0.65
        and g2["models"][t]["D5"]["p_prime_q_logit"]["ci95_upper_one_sided"] < 0.65
        for t in MODEL_ORDER
    )
    c2["g2_d6_delong_upper95_lt_065_all6"] = all(
        g2["models"][t]["D6"]["p_integer_zshot"]["ci95_upper_one_sided"] < 0.65
        and g2["models"][t]["D6"]["p_prime_q_logit"]["ci95_upper_one_sided"] < 0.65
        for t in MODEL_ORDER
    )
    gate2_pass = all(c2.values())

    # ---------------- GATE 3: Sieve vs. Lookup Mechanism Dissociation ----------------
    c3: Dict[str, bool] = {}
    sieve_ch_cs_geo = [
        f"{t}_D{D}"
        for t in MODEL_ORDER
        for D in (4, 5, 6)
        if g3["chard_vs_csmall"]["p_integer_cv"][t][f"D{D}"]["auroc"] >= 0.65
        and g3["chard_vs_csmall"]["p_integer_cv"][t][f"D{D}"]["p_holm18"] <= 0.01
    ]
    sieve_ch_cs_logit = [
        f"{t}_D{D}"
        for t in MODEL_ORDER
        for D in (4, 5, 6)
        if g3["chard_vs_csmall"]["p_prime_q_logit"][t][f"D{D}"]["auroc"] >= 0.65
        and g3["chard_vs_csmall"]["p_prime_q_logit"][t][f"D{D}"]["p_holm18"] <= 0.01
    ]
    c3["g3_no_sieve_chard_vs_csmall_geo_0of18"] = len(sieve_ch_cs_geo) == 0
    c3["g3_no_sieve_chard_vs_csmall_logit_0of18"] = len(sieve_ch_cs_logit) == 0

    comp_div_hits_all = []
    for mod in (7, 11, 13):
        hits_int = [
            f"{t}_D{D}"
            for t in MODEL_ORDER
            for D in (4, 5, 6)
            if g3["composites_only_divisors"]["p_integer"][f"mod{mod}"][t][f"D{D}"]["delta"] >= 0.05
            and g3["composites_only_divisors"]["p_integer"][f"mod{mod}"][t][f"D{D}"]["p_holm18"] <= 0.01
        ]
        hits_q = [
            f"{t}_D{D}"
            for t in MODEL_ORDER
            for D in (4, 5, 6)
            if g3["composites_only_divisors"]["p_prime_q"][f"mod{mod}"][t][f"D{D}"]["delta"] >= 0.05
            and g3["composites_only_divisors"]["p_prime_q"][f"mod{mod}"][t][f"D{D}"]["p_holm18"] <= 0.01
        ]
        comp_div_hits_all.extend(hits_int)
        comp_div_hits_all.extend(hits_q)
        c3[f"g3_no_pure_comp_only_mod{mod}_d456_0of18"] = (len(hits_int) == 0 and len(hits_q) == 0)

    # Matched-magnitude D=4 Q2 [2500..5000) lookup symmetry scored on BOTH neutral geometry AND native logits!
    q2_geo_strong = [
        t for t in MODEL_ORDER
        if g3["d4_q2_matched"][t]["p_integer_zshot"]["P_vs_Csmall"]["auroc"] >= 0.70
    ]
    q2_geo_sym = [
        t for t in q2_geo_strong
        if g3["d4_q2_matched"][t]["p_integer_zshot"]["P_vs_Chard"]["auroc"] >= 0.65
        and g3["d4_q2_matched"][t]["p_integer_zshot"]["P_vs_Chard"]["p_perm"] <= 0.01
        and g3["d4_q2_matched"][t]["p_integer_zshot"]["Chard_vs_Csmall"]["auroc"] < 0.60
    ]
    q2_log_strong = [
        t for t in MODEL_ORDER
        if g3["d4_q2_matched"][t]["p_prime_q_logit"]["P_vs_Csmall"]["auroc"] >= 0.70
    ]
    q2_log_sym = [
        t for t in q2_log_strong
        if g3["d4_q2_matched"][t]["p_prime_q_logit"]["P_vs_Chard"]["auroc"] >= 0.65
        and g3["d4_q2_matched"][t]["p_prime_q_logit"]["P_vs_Chard"]["p_perm"] <= 0.01
        and g3["d4_q2_matched"][t]["p_prime_q_logit"]["Chard_vs_Csmall"]["auroc"] < 0.60
    ]
    c3["g3_d4_q2_lookup_symmetry_geo"] = (len(q2_geo_strong) >= 1 and len(q2_geo_sym) == len(q2_geo_strong))
    c3["g3_d4_q2_lookup_symmetry_logit"] = (len(q2_log_strong) >= 1 and len(q2_log_sym) == len(q2_log_strong))

    # D = 3 composites-only mod 7 anchor (same include_last2=True Q_surf basis!)
    d3_comp_m7_hits = [
        t for t in MODEL_ORDER
        if g3["d3_composites_only_anchor"][t]["mod7"]["delta"] >= 0.08
        and g3["d3_composites_only_anchor"][t]["mod7"]["p_holm6"] <= 0.01
    ]
    c3["g3_d3_composites_only_mod7_anchor_ge1"] = len(d3_comp_m7_hits) >= 1
    gate3_pass = all(c3.values())

    # ---------------- GATE 4: Out-of-Horizon Prime Memory vs. Prefix Halo + Cross-Model Residual Structure ----------------
    c4: Dict[str, bool] = {}
    # Primary specific prime-memory check: exact 1-to-1 matched-pair sign-flip (`P_famous vs C_famous_near`)!
    fam_specific_logit = [
        t for t in MODEL_ORDER
        if g4["d56_famous"][t]["p_prime_q_logit"]["P_famous_vs_C_near_paired"]["pair_win_rate"] >= 0.65
        and g4["d56_famous"][t]["p_prime_q_logit"]["P_famous_vs_C_near_paired"]["p_holm6"] <= 0.01
    ]
    fam_specific_geo = [
        t for t in MODEL_ORDER
        if g4["d56_famous"][t]["p_integer_zshot_qsurf"]["P_famous_vs_C_near_paired"]["pair_win_rate"] >= 0.65
        and g4["d56_famous"][t]["p_integer_zshot_qsurf"]["P_famous_vs_C_near_paired"]["p_holm6"] <= 0.01
    ]
    c4["g4_d56_famous_specific_paired_memory_ge2"] = (len(set(fam_specific_logit) | set(fam_specific_geo)) >= 2)

    # Cross-model shared residual representation structure beyond Q_surf (15/15 pairs at D = 4, 5, 6)
    for D in (4, 5, 6):
        cm = g4["cross_model_alignment_qsurf"][f"D{D}"]
        c4[f"g4_cross_model_qsurf_d{D}_15of15_pairs"] = bool(cm["n_sig_holm15"] == 15)
    gate4_pass = all(c4.values())

    all_checks = {**c1, **c2, **c3, **c4}
    n_pass = sum(1 for v in all_checks.values() if v)
    n_total = len(all_checks)
    gates_passed = sum(1 for g in (gate1_pass, gate2_pass, gate3_pass, gate4_pass) if g)

    # Custody-gated, corroborated diagnostic regime classification (Codex R1 P1-7)
    sieve_corroborated = sorted((set(sieve_ch_cs_geo) | set(sieve_ch_cs_logit)) & set(comp_div_hits_all))
    if not gate1_pass:
        regime = "CUSTODY_OR_CALIBRATION_FAILED"
    elif gate2_pass and gate3_pass:
        regime = "MEMORIZATION_HORIZON_SUPPORTED"
    elif len(sieve_corroborated) > 0:
        regime = "LIVE_SMALL_DIVISOR_SIEVE_DETECTED"
    else:
        regime = "MIXED_OR_INCONCLUSIVE"

    return {
        "overall_pass": bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass),
        "diagnostic_regime": regime,
        "gates_passed": int(gates_passed),
        "gates_total": 4,
        "checks_passed": int(n_pass),
        "checks_total": int(n_total),
        "gate1_pass": gate1_pass,
        "gate2_pass": gate2_pass,
        "gate3_pass": gate3_pass,
        "gate4_pass": gate4_pass,
        "checks": {
            "gate1": c1,
            "gate2": c2,
            "gate3": c3,
            "gate4": c4,
        },
        "highlights": {
            "d3_strong_geo": d3_strong_geo,
            "d3_strong_logit": d3_strong_logit,
            "d3_strong_both": d3_strong_both,
            "d4_cliff_geo_models": cliff_geo_models,
            "d4_cliff_logit_models": cliff_logit_models,
            "d4_cliff_both_models": cliff_both_models,
            "d5_obscure_survivors": d5_survivors,
            "d6_obscure_survivors": d6_survivors,
            "sieve_chard_vs_csmall_geo_hits": sieve_ch_cs_geo,
            "sieve_chard_vs_csmall_logit_hits": sieve_ch_cs_logit,
            "pure_comp_div_hits": sorted(set(comp_div_hits_all)),
            "sieve_corroborated_cells": sieve_corroborated,
            "q2_geo_strong": q2_geo_strong,
            "q2_geo_sym": q2_geo_sym,
            "q2_log_strong": q2_log_strong,
            "q2_log_sym": q2_log_sym,
            "d3_comp_m7_hits": d3_comp_m7_hits,
            "fam_specific_logit": fam_specific_logit,
            "fam_specific_geo": fam_specific_geo,
        },
    }
