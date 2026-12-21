"""Pre-registered 4-gate scorer and Holm-Bonferroni multiple-testing evaluator for Experiment R-J3.

Evaluates raw confirmatory receipts strictly against thresholds fixed BEFORE the execution PIN:
  - Gate 1: Lean 4 proof (13 decls, 0 sorry), 6-model custody & zero-leakage isolation,
            Q_dec_pair10 exact mod-4 annihilation, matched-K_init RK2 & Simpson balance
            on BOTH `live` and `frozen`, and exact two-path O(D) equivariance (det = +-1).
  - Gate 2: Non-commuting arithmetic operator geometry, 99-pentuple vertex-disjoint Affine Weyl
            clash, commuting-shift vs Weyl commutator & so(16) commutant rigidity collapse,
            prompt-shift invariance across all 6 labs, and cross-model operator conjugation
            alignment across all 15 pairs (RAW, DEC-ORTH, DEC2-ORTH).
  - Gate 3: Nonlinear digit-pair control Q_dec_pair10 (rank 120/799) across all 6 labs:
            verifying mod-4 annihilation, testing higher-order divisor survival (mod 8, 7/11/13),
            and testing coprime-to-30 non-square wave-sieve primality (207 items, exact LOO perm).
  - Gate 4: Zero-clamp living CliffordCLR + operator bridge vs matched-K_init=0.60 controls
            (procrustes_point, frozen_op_bridge, live_point, live_conj_only, live_op_bridge)
            across 4 cross-lab pairs (including 2 unseen pairs) x 2 corruption regimes x 5 draws.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple


def holm_adjust(p_values: List[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        if val > running_max:
            running_max = val
        adj[orig_idx] = running_max
    return adj


def _chk(name: str, passed: bool, value: object, threshold: str) -> Dict[str, object]:
    return {"name": name, "pass": bool(passed), "value": value, "threshold": threshold}


def score_rj3(raw: Dict[str, object]) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Compute complete summary and strict pre-registered 4-gate verdict from `raw_results`."""
    g1_raw = raw["gate1"]
    g2_raw = raw["gate2"]
    g3_raw = raw["gate3"]
    g4_raw = raw["gate4"]

    # =========================================================================
    # GATE 1: Custody, Zero-Leakage, Q_dec_pair10, First Laws & O(D) Equivariance
    # =========================================================================
    g1_checks: List[Dict[str, object]] = []
    lean = g1_raw["lean_proof"]
    g1_checks.append(_chk("lean_verified", bool(lean["verified"]), bool(lean["verified"]), "== True"))
    g1_checks.append(_chk("lean_decls_eq_13", int(lean["declaration_count"]) == 13, int(lean["declaration_count"]), "== 13"))
    g1_checks.append(_chk("lean_sorry_zero", int(lean["sorry_count"]) == 0, int(lean["sorry_count"]), "== 0"))

    cust = g1_raw["custody"]
    g1_checks.append(_chk("six_models_verified", int(cust["n_models"]) == 6 and bool(cust["all_finite"]) and bool(cust["all_tokenizer_verified"]),
                          {"n_models": cust["n_models"], "all_finite": cust["all_finite"], "all_tok": cust["all_tokenizer_verified"]},
                          "n_models == 6 & finite & tok_verified"))
    g1_checks.append(_chk("confirmatory_disjoint_from_dev", int(cust["min_integer"]) > int(cust["dev_max_integer"]) and int(cust["n_integers"]) == 799,
                          {"min_integer": cust["min_integer"], "dev_max": cust["dev_max_integer"], "n": cust["n_integers"]},
                          "min > 200 & n == 799"))
    g1_checks.append(_chk("rj2_locked_sha256_match", bool(cust["rj2_four_sha256_match"]), bool(cust["rj2_four_sha256_match"]), "== True"))

    leak = g1_raw["leakage_audit"]
    g1_checks.append(_chk("zero_leakage_operator_train_only", float(leak["max_abs_diff_under_test_perturbation"]) == 0.0,
                          float(leak["max_abs_diff_under_test_perturbation"]), "== 0.0"))

    q2 = g1_raw["q_dec_pair10_audit"]
    g1_checks.append(_chk("q_pair10_orthonormal", float(q2["max_ortho_err"]) <= 1e-13, float(q2["max_ortho_err"]), "<= 1e-13"))
    g1_checks.append(_chk("q_pair10_annihilates_mod4", float(q2["mod4_rel_residual"]) <= 1e-13, float(q2["mod4_rel_residual"]), "<= 1e-13"))
    g1_checks.append(_chk("q_pair10_annihilates_q_dec", float(q2["q_dec_max_proj"]) <= 1e-13, float(q2["q_dec_max_proj"]), "<= 1e-13"))
    g1_checks.append(_chk("q_pair10_preserves_mod8", float(q2["mod8_rel_residual"]) >= 0.50, float(q2["mod8_rel_residual"]), ">= 0.50"))

    ode = g1_raw["ode_first_laws"]
    for arm_tag in ("live", "frozen"):
        a = ode[arm_tag]
        g1_checks.append(_chk(f"ode_{arm_tag}_work_auto_zero", float(a["work_auto"]) == 0.0 and float(a["external_interventions"]) == 0.0,
                              {"work_auto": a["work_auto"], "ext": a["external_interventions"]}, "== 0.0"))
        g1_checks.append(_chk(f"ode_{arm_tag}_rk2_refine", 0.20 <= float(a["refine_ratio"]) <= 0.30,
                              float(a["refine_ratio"]), "in [0.20, 0.30]"))
        g1_checks.append(_chk(f"ode_{arm_tag}_simpson_balance", float(a["simpson_balance_err"]) <= 1e-5,
                              float(a["simpson_balance_err"]), "<= 1e-5"))
        g1_checks.append(_chk(f"ode_{arm_tag}_monotone_F", float(a["min_dF"]) >= -1e-12 and float(a["F_end"]) > float(a["F_start"]),
                              {"min_dF": a["min_dF"], "dF_tot": float(a["F_end"]) - float(a["F_start"])}, "min_dF >= -1e-12 & F_end > F_start"))
        g1_checks.append(_chk(f"ode_{arm_tag}_positive_K_and_SO", float(a["min_K"]) > 0.0 and float(a["max_ortho_err"]) <= 1e-12 and float(a["max_det_err"]) <= 1e-12,
                              {"min_K": a["min_K"], "ortho": a["max_ortho_err"], "det": a["max_det_err"]}, "min_K > 0 & SO(D) <= 1e-12"))

    eq = ode["two_path_equivariance"]
    for det_tag in ("det_plus1", "det_minus1"):
        e = eq[det_tag]
        g1_checks.append(_chk(f"equiv_{det_tag}", float(e["max_R_err"]) <= 1e-12 and float(e["max_K_err"]) <= 1e-12 and float(e["F_end_err"]) <= 1e-12,
                              {"R_err": e["max_R_err"], "K_err": e["max_K_err"], "F_err": e["F_end_err"]}, "all <= 1e-12"))

    g1_pass = all(c["pass"] for c in g1_checks)

    # =========================================================================
    # GATE 2: Non-Commuting Operator Geometry, Weyl Clash, Commutant Collapse & 15-Pair Conjugation
    # =========================================================================
    g2_checks: List[Dict[str, object]] = []
    model_tags = list(g2_raw["model_tags"])

    # 2A: Single-model RAW (p_integer) across 6 models, Holm-6 per family
    sm_raw = g2_raw["single_model_raw_p_integer"]
    p_p1_list = [float(sm_raw[t]["held_ops"]["+1"]["p_perm"]) for t in model_tags]
    p_x2_list = [float(sm_raw[t]["held_ops"]["x2"]["p_perm"]) for t in model_tags]
    p_weyl_list = [float(sm_raw[t]["weyl"]["ridge"]["p_weyl_vs_naive"]) for t in model_tags]
    p_tgt_list = [float(sm_raw[t]["weyl"]["ridge"]["p_target_2np2_vs_2np1"]) for t in model_tags]

    h_p1 = holm_adjust(p_p1_list)
    h_x2 = holm_adjust(p_x2_list)
    h_weyl = holm_adjust(p_weyl_list)
    h_tgt = holm_adjust(p_tgt_list)

    n_ops_pass = 0
    n_carry_pass = 0
    n_weyl_clash_pass = 0
    n_weyl_target_pass = 0
    n_comm_norm_pass = 0
    n_so_collapse_pass = 0
    sm_summary: Dict[str, Dict[str, object]] = {}
    for idx, t in enumerate(model_tags):
        m = sm_raw[t]
        c_p1 = float(m["held_ops"]["+1"]["ridge_held_cos"])
        c_x2 = float(m["held_ops"]["x2"]["ridge_held_cos"])
        c_carry = float(m["held_ops"]["+1"]["carry_ridge_cos"])
        c_noncarry = float(m["held_ops"]["+1"]["noncarry_ridge_cos"])
        w_diff = float(m["weyl"]["ridge"]["weyl_minus_naive"])
        w_diff_disj = float(m["weyl"]["ridge"]["weyl_minus_naive_disjoint"])
        t_diff = float(m["weyl"]["ridge"]["target_2np2_minus_2np1"])
        t_diff_disj = float(m["weyl"]["ridge"]["target_2np2_minus_2np1_disjoint"])
        norm_rat = float(m["weyl_vs_comm_norm_ratio"])
        so_rat = float(m["so_weyl_vs_comm_ratio"])

        ok_ops = c_p1 > 0.50 and c_x2 > 0.50 and h_p1[idx] <= 0.01 and h_x2[idx] <= 0.01
        ok_carry = c_carry > 0.50
        ok_weyl = w_diff > 0.0 and w_diff_disj > 0.0 and h_weyl[idx] <= 0.01
        ok_tgt = t_diff > 0.0 and t_diff_disj > 0.0 and h_tgt[idx] <= 0.01
        ok_cnorm = norm_rat >= 1.50
        ok_so = so_rat >= 1.50

        n_ops_pass += int(ok_ops)
        n_carry_pass += int(ok_carry)
        n_weyl_clash_pass += int(ok_weyl)
        n_weyl_target_pass += int(ok_tgt)
        n_comm_norm_pass += int(ok_cnorm)
        n_so_collapse_pass += int(ok_so)

        sm_summary[t] = {
            "p1_held_cos": c_p1,
            "p1_p_holm": h_p1[idx],
            "x2_held_cos": c_x2,
            "x2_p_holm": h_x2[idx],
            "carry_cos": c_carry,
            "noncarry_cos": c_noncarry,
            "weyl_cos": float(m["weyl"]["ridge"]["cos_weyl_identity"]),
            "naive_cos": float(m["weyl"]["ridge"]["cos_naive_comm"]),
            "weyl_minus_naive": w_diff,
            "weyl_p_holm": h_weyl[idx],
            "hit_2np2": float(m["weyl"]["ridge"]["hit_2np2_cos"]),
            "hit_2np1": float(m["weyl"]["ridge"]["hit_2np1_cos"]),
            "target_diff": t_diff,
            "target_p_holm": h_tgt[idx],
            "weyl_vs_comm_norm_ratio": norm_rat,
            "so_weyl_vs_comm_ratio": so_rat,
            "comm_ridge": m["commutator_ridge"],
            "so_min_sv": m["so_commutant_min_sv"],
        }

    g2_checks.append(_chk("raw_held_ops_6_of_6", n_ops_pass == 6, n_ops_pass, "== 6/6 (cos>0.50 & p_holm<=0.01)"))
    g2_checks.append(_chk("raw_carry_p1_6_of_6", n_carry_pass == 6, n_carry_pass, "== 6/6 (carry_cos>0.50)"))
    g2_checks.append(_chk("raw_weyl_clash_6_of_6", n_weyl_clash_pass == 6, n_weyl_clash_pass, "== 6/6 (weyl>naive & p_holm<=0.01)"))
    g2_checks.append(_chk("raw_weyl_target_2np2_6_of_6", n_weyl_target_pass == 6, n_weyl_target_pass, "== 6/6 (hit_2np2>hit_2np1 & p_holm<=0.01)"))
    g2_checks.append(_chk("raw_commutator_weyl_gt_shift_6_of_6", n_comm_norm_pass == 6, n_comm_norm_pass, "== 6/6 (ratio >= 1.50)"))
    g2_checks.append(_chk("raw_so16_commutant_collapse_6_of_6", n_so_collapse_pass == 6, n_so_collapse_pass, "== 6/6 (so_ratio >= 1.50)"))

    # 2B: Prompt-shift invariance (p_number) across 6 models
    sm_p2 = g2_raw["single_model_raw_p_number"]
    p2_weyl_list = [float(sm_p2[t]["weyl"]["ridge"]["p_weyl_vs_naive"]) for t in model_tags]
    h2_weyl = holm_adjust(p2_weyl_list)
    n_p2_weyl = sum(
        1 for i, t in enumerate(model_tags)
        if float(sm_p2[t]["weyl"]["ridge"]["weyl_minus_naive"]) > 0.0
        and float(sm_p2[t]["weyl"]["ridge"]["weyl_minus_naive_disjoint"]) > 0.0
        and h2_weyl[i] <= 0.01
    )
    n_p2_comm = sum(
        1 for t in model_tags if float(sm_p2[t]["weyl_vs_comm_norm_ratio"]) >= 1.50
    )
    g2_checks.append(_chk("prompt2_weyl_clash_6_of_6", n_p2_weyl == 6, n_p2_weyl, "== 6/6 (weyl>naive & p_holm<=0.01)"))
    g2_checks.append(_chk("prompt2_commutator_ratio_6_of_6", n_p2_comm == 6, n_p2_comm, "== 6/6 (ratio >= 1.50)"))

    # 2C: Cross-model operator conjugation across all 15 pairs in RAW, DEC-ORTH, DEC2-ORTH
    pair_keys = list(g2_raw["pair_keys"])
    conj_summary: Dict[str, Dict[str, object]] = {}
    for cond, min_pairs, min_cos in (("raw", 15, 0.30), ("dec_orth", 12, 0.20), ("dec2_orth", 12, 0.15)):
        cdata = g2_raw["cross_model_conjugation"][cond]
        p_c1 = [float(cdata[pk]["operators"]["+1"]["p_conj_perm"]) for pk in pair_keys]
        p_c2 = [float(cdata[pk]["operators"]["x2"]["p_conj_perm"]) for pk in pair_keys]
        h_c1 = holm_adjust(p_c1)
        h_c2 = holm_adjust(p_c2)
        pass_p1 = 0
        pass_x2 = 0
        pass_both = 0
        mean_c1 = 0.0
        mean_c2 = 0.0
        per_pair: Dict[str, Dict[str, float]] = {}
        for i, pk in enumerate(pair_keys):
            v1 = float(cdata[pk]["operators"]["+1"]["conj_cos"])
            v2 = float(cdata[pk]["operators"]["x2"]["conj_cos"])
            mean_c1 += v1
            mean_c2 += v2
            ok1 = v1 > min_cos and h_c1[i] <= 0.01
            ok2 = v2 > min_cos and h_c2[i] <= 0.01
            pass_p1 += int(ok1)
            pass_x2 += int(ok2)
            pass_both += int(ok1 and ok2)
            per_pair[pk] = {
                "point_held_cos": float(cdata[pk]["point_held_cos"]),
                "conj_p1_cos": v1,
                "conj_p1_p_holm": h_c1[i],
                "conj_x2_cos": v2,
                "conj_x2_p_holm": h_c2[i],
                "held_trans_p1": float(cdata[pk]["operators"]["+1"]["held_transport_cos"]),
                "held_trans_x2": float(cdata[pk]["operators"]["x2"]["held_transport_cos"]),
            }
        mean_c1 /= len(pair_keys)
        mean_c2 /= len(pair_keys)
        conj_summary[cond] = {
            "pass_p1": pass_p1,
            "pass_x2": pass_x2,
            "pass_both": pass_both,
            "mean_conj_p1": mean_c1,
            "mean_conj_x2": mean_c2,
            "per_pair": per_pair,
        }
        g2_checks.append(_chk(f"conj_{cond}_15pairs", pass_both >= min_pairs,
                              {"pass_both": pass_both, "pass_p1": pass_p1, "pass_x2": pass_x2,
                               "mean_p1": round(mean_c1, 4), "mean_x2": round(mean_c2, 4)},
                              f">= {min_pairs}/15 pairs (both +1 & x2 > {min_cos} & p_holm <= 0.01)"))

    g2_pass = all(c["pass"] for c in g2_checks)

    # =========================================================================
    # GATE 3: Nonlinear Digit-Pair Control Q_dec_pair10 Across All 6 Labs
    # =========================================================================
    g3_checks: List[Dict[str, object]] = []
    g3_models = g3_raw["models_f050_pair10"]
    unseen_tags = ("falcon3_7b_base", "gemma2_9b_base")

    # Mod-4 annihilation check across all 6 models (should be 0/6 significant!)
    mod4_sig = 0
    for t in model_tags:
        m4 = g3_models[t]["subharmonic"]["4"]
        if float(m4["diff"]) > 0.02 and float(m4["p_perm"]) <= 0.05:
            mod4_sig += 1
    g3_checks.append(_chk("pair10_mod4_annihilated_all_6", mod4_sig == 0, mod4_sig, "== 0/6 significant mod-4"))

    # Higher-order divisor survival beyond (d1, d0): mult-8 or mult-{7,11,13}
    # Strict Holm-24 FWER correction across ALL 6 models x 4 moduli = 24 Freedman-Lane tests!
    higher_mods = ("8", "7", "11", "13")
    flat_p_24: List[float] = []
    for t in model_tags:
        for mod in higher_mods:
            flat_p_24.append(float(g3_models[t]["subharmonic"][mod]["p_perm"]))
    flat_h_24 = holm_adjust(flat_p_24)
    mod_holm24: Dict[str, Dict[str, float]] = {t: {} for t in model_tags}
    k_flat = 0
    for t in model_tags:
        for mod in higher_mods:
            mod_holm24[t][mod] = flat_h_24[k_flat]
            k_flat += 1

    higher_surv_models: List[str] = []
    for t in model_tags:
        survived = any(
            float(g3_models[t]["subharmonic"][mod]["diff"]) > 0.0 and mod_holm24[t][mod] <= 0.01
            for mod in higher_mods
        )
        if survived:
            higher_surv_models.append(t)
    unseen_higher = [t for t in unseen_tags if t in higher_surv_models]
    g3_checks.append(_chk("pair10_higher_divisor_survival_ge_4_of_6", len(higher_surv_models) >= 4,
                          {"count": len(higher_surv_models), "models": higher_surv_models}, ">= 4/6 models (Holm-24 <= 0.01)"))
    g3_checks.append(_chk("pair10_higher_divisor_unseen_ge_1_of_2", len(unseen_higher) >= 1,
                          {"count": len(unseen_higher), "models": unseen_higher}, ">= 1/2 unseen models (Holm-24 <= 0.01)"))

    # Coprime-to-30 non-square wave-sieve primality after Q_dec_pair10 (207 items, Freedman-Lane perm, Holm-6)
    p_nsq_list = [float(g3_models[t]["cop30"]["p_auroc_nonsq"]) for t in model_tags]
    h_nsq = holm_adjust(p_nsq_list)
    cop30_surv_models: List[str] = []
    g3_summary_models: Dict[str, Dict[str, object]] = {}
    for i, t in enumerate(model_tags):
        auc_nsq = float(g3_models[t]["cop30"]["auroc_nonsq"])
        ok_c = auc_nsq >= 0.65 and h_nsq[i] <= 0.01
        if ok_c:
            cop30_surv_models.append(t)
        g3_summary_models[t] = {
            "mod4_diff": float(g3_models[t]["subharmonic"]["4"]["diff"]),
            "mod4_p": float(g3_models[t]["subharmonic"]["4"]["p_perm"]),
            "mod8_diff": float(g3_models[t]["subharmonic"]["8"]["diff"]),
            "mod8_p_holm24": mod_holm24[t]["8"],
            "mod7_diff": float(g3_models[t]["subharmonic"]["7"]["diff"]),
            "mod7_p_holm24": mod_holm24[t]["7"],
            "mod11_diff": float(g3_models[t]["subharmonic"]["11"]["diff"]),
            "mod11_p_holm24": mod_holm24[t]["11"],
            "mod13_diff": float(g3_models[t]["subharmonic"]["13"]["diff"]),
            "mod13_p_holm24": mod_holm24[t]["13"],
            "cop30_auroc_all": float(g3_models[t]["cop30"]["auroc_all"]),
            "cop30_auroc_nonsq": auc_nsq,
            "cop30_p_nonsq_holm": h_nsq[i],
            "cop30_iso_diff": float(g3_models[t]["cop30"]["infonce_dens_diff_c_minus_p"]),
            "cop30_p_iso_two_sided": float(g3_models[t]["cop30"]["p_iso_two_sided"]),
            "rel_residual_norm": float(g3_models[t]["rel_residual_norm"]),
        }
    unseen_cop30 = [t for t in unseen_tags if t in cop30_surv_models]
    g3_checks.append(_chk("pair10_cop30_nonsq_ge_4_of_6", len(cop30_surv_models) >= 4,
                          {"count": len(cop30_surv_models), "models": cop30_surv_models}, ">= 4/6 models (AUROC>=0.65 & p_holm<=0.01)"))
    g3_checks.append(_chk("pair10_cop30_nonsq_unseen_ge_1_of_2", len(unseen_cop30) >= 1,
                          {"count": len(unseen_cop30), "models": unseen_cop30}, ">= 1/2 unseen models"))

    # Layer-0 digit-by-digit zero-signal control (4 digit-by-digit models must be annihilated!)
    l0_ctrl = g3_raw["layer0_digit_zero_controls"]
    l0_all_annih = all(
        bool(v["zero_signal_annihilated"]) and float(v["auroc_nonsq"]) == 0.5 and float(v["p_auroc_nonsq"]) == 1.0
        for v in l0_ctrl.values()
    )
    g3_checks.append(_chk("layer0_digit_models_annihilated_exact", l0_all_annih,
                          {k: {"annih": v["zero_signal_annihilated"], "auc": v["auroc_nonsq"]} for k, v in l0_ctrl.items()},
                          "all 4 digit-by-digit models exact AUROC=0.5, p=1.0"))

    g3_pass = all(c["pass"] for c in g3_checks)

    # =========================================================================
    # GATE 4: Living CliffordCLR + Operator Bridge vs 4 Matched Controls (DEC-ORTH, 4 Pairs)
    # =========================================================================
    g4_checks: List[Dict[str, object]] = []
    g4_pairs = list(g4_raw["pair_keys"])
    g4_summary: Dict[str, Dict[str, object]] = {}

    for regime in ("mirror", "random_derange"):
        reg_data = g4_raw["regimes"][regime]
        n_conj_gt_proc = 0
        n_bridge_gt_proc = 0
        n_bridge_gt_frozen_cos = 0
        n_bridge_gt_frozen_auc = 0
        n_bridge_krat_ge5 = 0
        n_bridge_riv_lt_pt = 0
        n_bridge_krat_gt_pt = 0
        n_bridge_auc_gt_pt = 0
        n_bridge_caut_joint = 0
        n_conj_gt_pt_cos = 0
        n_conj_gt_pt_auc = 0
        n_conj_joint_gt_pt = 0

        agg_bridge_minus_proc: List[float] = []
        agg_conj_minus_proc: List[float] = []
        agg_bridge_riv: List[float] = []
        agg_pt_riv: List[float] = []
        per_pair_s: Dict[str, Dict[str, object]] = {}

        for pk in g4_pairs:
            p = reg_data["pairs"][pk]
            arms = p["arm_means"]
            proc_cos = float(arms["procrustes_point"]["held_cos"])
            frz_cos = float(arms["frozen_op_bridge"]["held_cos"])
            frz_auc = float(arms["frozen_op_bridge"]["lie_auc"])
            pt_cos = float(arms["live_point"]["held_cos"])
            pt_auc = float(arms["live_point"]["lie_auc"])
            pt_riv = float(arms["live_point"]["rival_gt_4_over_r"])
            pt_krat = float(arms["live_point"]["K_ratio"])
            cj_cos = float(arms["live_conj_only"]["held_cos"])
            cj_auc = float(arms["live_conj_only"]["lie_auc"])
            br_cos = float(arms["live_op_bridge"]["held_cos"])
            br_auc = float(arms["live_op_bridge"]["lie_auc"])
            br_riv = float(arms["live_op_bridge"]["rival_gt_4_over_r"])
            br_krat = float(arms["live_op_bridge"]["K_ratio"])

            n_conj_gt_proc += int(cj_cos > proc_cos)
            n_bridge_gt_proc += int(br_cos > proc_cos)
            n_bridge_gt_frozen_cos += int(br_cos > frz_cos)
            n_bridge_gt_frozen_auc += int(br_auc > frz_auc)
            n_bridge_krat_ge5 += int(br_krat >= 5.0)
            n_bridge_riv_lt_pt += int(br_riv < pt_riv)
            n_bridge_krat_gt_pt += int(br_krat > pt_krat)
            n_bridge_auc_gt_pt += int(br_auc > pt_auc)
            n_bridge_caut_joint += int(br_riv < pt_riv and br_krat > pt_krat and br_auc > pt_auc)
            n_conj_gt_pt_cos += int(cj_cos > pt_cos)
            n_conj_gt_pt_auc += int(cj_auc > pt_auc)
            n_conj_joint_gt_pt += int(cj_cos > pt_cos and cj_auc > pt_auc)

            agg_bridge_minus_proc.append(br_cos - proc_cos)
            agg_conj_minus_proc.append(cj_cos - proc_cos)
            agg_bridge_riv.append(br_riv)
            agg_pt_riv.append(pt_riv)

            per_pair_s[pk] = {
                "proc_cos": proc_cos,
                "frozen_cos": frz_cos,
                "live_point_cos": pt_cos,
                "live_conj_cos": cj_cos,
                "live_bridge_cos": br_cos,
                "bridge_minus_proc": br_cos - proc_cos,
                "conj_minus_proc": cj_cos - proc_cos,
                "bridge_minus_frozen": br_cos - frz_cos,
                "bridge_minus_point": br_cos - pt_cos,
                "conj_minus_point": cj_cos - pt_cos,
                "frozen_auc": frz_auc,
                "live_point_auc": pt_auc,
                "live_conj_auc": cj_auc,
                "live_bridge_auc": br_auc,
                "live_point_align_auc": float(arms["live_point"]["align_lie_auc"]),
                "live_bridge_align_auc": float(arms["live_op_bridge"]["align_lie_auc"]),
                "live_point_riv_gt_thr": pt_riv,
                "live_bridge_riv_gt_thr": br_riv,
                "live_point_K_ratio": pt_krat,
                "live_conj_K_ratio": float(arms["live_conj_only"]["K_ratio"]),
                "live_bridge_K_ratio": br_krat,
                "ci95_bridge_minus_proc": p["ci95_bridge_minus_proc"],
                "ci95_conj_minus_proc": p["ci95_conj_minus_proc"],
            }

        mean_br_dp = sum(agg_bridge_minus_proc) / len(agg_bridge_minus_proc)
        mean_cj_dp = sum(agg_conj_minus_proc) / len(agg_conj_minus_proc)
        mean_br_riv = sum(agg_bridge_riv) / len(agg_bridge_riv)
        mean_pt_riv = sum(agg_pt_riv) / len(agg_pt_riv)
        agg_ci_br = reg_data["aggregate_ci95_bridge_minus_proc"]
        agg_ci_cj = reg_data["aggregate_ci95_conj_minus_proc"]

        min_proc_pairs = 4 if regime == "random_derange" else 3
        g4_checks.append(_chk(f"{regime}_bridge_beats_proc",
                              n_bridge_gt_proc >= min_proc_pairs and mean_br_dp > 0.010 and float(agg_ci_br[0]) > 0.0,
                              {"pairs": n_bridge_gt_proc, "mean_d": round(mean_br_dp, 4), "ci95": agg_ci_br},
                              f">= {min_proc_pairs}/4 pairs & mean_d > +0.010 & CI95_lo > 0"))
        g4_checks.append(_chk(f"{regime}_conj_beats_proc",
                              n_conj_gt_proc >= min_proc_pairs and mean_cj_dp > 0.010 and float(agg_ci_cj[0]) > 0.0,
                              {"pairs": n_conj_gt_proc, "mean_d": round(mean_cj_dp, 4), "ci95": agg_ci_cj},
                              f">= {min_proc_pairs}/4 pairs & mean_d > +0.010 & CI95_lo > 0"))
        g4_checks.append(_chk(f"{regime}_live_beats_matched_frozen",
                              n_bridge_gt_frozen_cos == 4 and n_bridge_gt_frozen_auc == 4 and n_bridge_krat_ge5 == 4,
                              {"cos_wins": n_bridge_gt_frozen_cos, "auc_wins": n_bridge_gt_frozen_auc, "krat_ge5": n_bridge_krat_ge5},
                              "4/4 cos & 4/4 auc & 4/4 K_ratio >= 5.0"))
        g4_checks.append(_chk(f"{regime}_operator_rival_cauterization",
                              n_bridge_caut_joint >= 3 and mean_br_riv < mean_pt_riv,
                              {"joint_wins": n_bridge_caut_joint,
                               "riv_lt_pt": n_bridge_riv_lt_pt, "krat_gt_pt": n_bridge_krat_gt_pt,
                               "auc_gt_pt": n_bridge_auc_gt_pt, "mean_riv_pt": round(mean_pt_riv, 4),
                               "mean_riv_br": round(mean_br_riv, 4)},
                              ">= 3/4 pairs jointly (lower riv & higher K_ratio & higher auc) & mean_riv lower"))
        if regime == "random_derange":
            g4_checks.append(_chk("random_derange_conj_beats_live_point",
                                  n_conj_joint_gt_pt >= 3,
                                  {"joint_wins": n_conj_joint_gt_pt, "cos_wins": n_conj_gt_pt_cos, "auc_wins": n_conj_gt_pt_auc},
                                  ">= 3/4 pairs jointly (higher cos & higher auc) over live_point"))

        g4_summary[regime] = {
            "mean_bridge_minus_proc": mean_br_dp,
            "mean_conj_minus_proc": mean_cj_dp,
            "aggregate_ci95_bridge_minus_proc": agg_ci_br,
            "aggregate_ci95_conj_minus_proc": agg_ci_cj,
            "mean_rival_gt_4_over_r_live_point": mean_pt_riv,
            "mean_rival_gt_4_over_r_live_bridge": mean_br_riv,
            "pairs": per_pair_s,
        }

    g4_pass = all(c["pass"] for c in g4_checks)

    all_checks = g1_checks + g2_checks + g3_checks + g4_checks
    n_passed = sum(1 for c in all_checks if c["pass"])
    gates_passed = sum(int(x) for x in (g1_pass, g2_pass, g3_pass, g4_pass))

    verdict = {
        "experiment": "R-J3",
        "overall_pass": bool(g1_pass and g2_pass and g3_pass and g4_pass),
        "gates_passed": gates_passed,
        "gates_total": 4,
        "checks_passed": n_passed,
        "checks_total": len(all_checks),
        "gates": {
            "gate1_custody_first_laws_equivariance": {
                "pass": g1_pass,
                "passed": sum(1 for c in g1_checks if c["pass"]),
                "total": len(g1_checks),
                "checks": g1_checks,
            },
            "gate2_operator_weyl_and_conjugation": {
                "pass": g2_pass,
                "passed": sum(1 for c in g2_checks if c["pass"]),
                "total": len(g2_checks),
                "checks": g2_checks,
            },
            "gate3_nonlinear_pair10_control": {
                "pass": g3_pass,
                "passed": sum(1 for c in g3_checks if c["pass"]),
                "total": len(g3_checks),
                "checks": g3_checks,
            },
            "gate4_living_operator_bridge": {
                "pass": g4_pass,
                "passed": sum(1 for c in g4_checks if c["pass"]),
                "total": len(g4_checks),
                "checks": g4_checks,
            },
        },
    }

    summary = {
        "experiment": "R-J3",
        "overall_pass": verdict["overall_pass"],
        "gates_passed": gates_passed,
        "checks_passed": n_passed,
        "checks_total": len(all_checks),
        "gate2_single_model_raw_p_integer": sm_summary,
        "gate2_cross_model_conjugation": conj_summary,
        "gate3_pair10_models": g3_summary_models,
        "gate4_living_operator_bridge": g4_summary,
    }
    return summary, verdict
