"""Deterministic verification, independent parser rescoring, exact Holm-5 inference,
2x3 routing-by-offset matrix, 2x2 amplitude-by-taring factorial, Cremer-Pople puckering
stratification, 6 mandatory cliff/mirror/replication audits, and T5 continuous living CLR
analysis for M3D-26 (tare3d01).

Usage:
  python -B -O -m experiments.molecular_3d_reconstructed.tare3d_analyze
  python -B -O -m experiments.molecular_3d_reconstructed.tare3d_analyze --verify
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from .adapter import HERE, RESULTS, ROOT, digest, require
from .ring3d_cohort import B_CELLS
from .ring3d_physics import bernoulli_kl_upper_pvalue
from .speak3d_parser import parse_domain_output
from .speak3d_physics import (
    N_PERM,
    binary_free_gen_pair_scores,
    component_bootstrap_ci,
    holm_bonferroni,
    make_molecule_reassignments,
)
from .tare3d_gpu import (
    ATTENUATION_EPS_NONTRIVIAL,
    FROZEN_TARES,
    SCREEN_RECEIPT_EXPECTED_SHA256,
    T5_P2_ARMS,
    T5_P3_ARMS,
    TARE_PERTURB_NONZERO,
)
from .tare3d_physics import (
    bounded_mean_kl_diff_pvalue,
    compute_tare3d_molecular_doses,
    exact_discordant_pair_pvalue,
    exact_paired_mse_win_pvalue,
    run_living_switching_suite,
    stratified_transcript_randomization_pvalue,
)

OUT_DIR = RESULTS / "tare3d01"
RAW_DIR = OUT_DIR / "raw"
CELL_NAMES = [f"r{rs}_d{rd}" for rs, rd in B_CELLS]


def _parse_arm(
    arm_rec: dict,
    *,
    domain: str,
    lead_in: str,
    require_geometric: bool,
    tag: str,
) -> Dict[str, object]:
    """Independently rescore every generated transcript with locked speak3d_parser.py."""
    texts = arm_rec["texts"]
    n = len(texts)
    parsed = [parse_domain_output(domain, lead_in, t, require_geometric=require_geometric) for t in texts]
    labels = [p.label for p in parsed]
    lex_labels = [p.lexical_label for p in parsed]
    trunc_frac = float(np.mean([p.incomplete_truncation for p in parsed])) if n > 0 else 0.0

    if n == 1:
        # Baseline single-row arm (unpatched or tare_only)
        lbl = labels[0]
        return {
            "n_rows": 1,
            "label": lbl,
            "lexical_label": lex_labels[0],
            "text": texts[0],
            "both_correct_vec": np.zeros(1, dtype=np.float64),
            "both_correct": 0.0,
            "pair_disc": 0.5,
            "exact_acc": 0.5 if lbl in ("negative", "positive") else 0.0,
            "parsed_cov": 1.0 if lbl in ("negative", "positive") else 0.0,
            "trunc_frac": trunc_frac,
            "labels": labels,
        }

    require(n % 2 == 0, f"Expected even 2*N transcripts for {tag}, got {n}")
    neg_l = labels[0::2]
    pos_l = labels[1::2]
    sc = binary_free_gen_pair_scores(neg_l, pos_l)
    both_rev = np.array([1.0 if (a == "positive" and b == "negative") else 0.0 for a, b in zip(neg_l, pos_l)], dtype=np.float64)

    # Secondary lexical scoring (useful for T2 boundary diagnosis!)
    sc_lex = binary_free_gen_pair_scores(lex_labels[0::2], lex_labels[1::2])

    bc_m, bc_lo, bc_hi = component_bootstrap_ci(sc["both_correct"], tag=f"{tag}:bc")
    ea_m, ea_lo, ea_hi = component_bootstrap_ci(sc["exact_acc"], tag=f"{tag}:ea")
    pd_m, pd_lo, pd_hi = component_bootstrap_ci(sc["pair_disc"], tag=f"{tag}:pd")

    return {
        "n_pairs": n // 2,
        "labels": labels,
        "lex_labels": lex_labels,
        "both_correct_vec": sc["both_correct"],
        "both_reversed_vec": both_rev,
        "exact_acc_vec": sc["exact_acc"],
        "pair_disc_vec": sc["pair_disc"],
        "parsed_cov_vec": sc["parsed_cov"],
        "both_correct": bc_m,
        "both_correct_ci95": [bc_lo, bc_hi],
        "both_reversed": float(np.mean(both_rev)),
        "exact_acc": ea_m,
        "exact_acc_ci95": [ea_lo, ea_hi],
        "pair_disc": pd_m,
        "pair_disc_ci95": [pd_lo, pd_hi],
        "parsed_cov": float(np.mean(sc["parsed_cov"])),
        "neg_parsed": float(np.mean(sc["neg_parsed"])),
        "pos_parsed": float(np.mean(sc["pos_parsed"])),
        "neg_conflict": float(np.mean(sc["neg_conflict"])),
        "pos_conflict": float(np.mean(sc["pos_conflict"])),
        "conflict_max": float(max(np.mean(sc["neg_conflict"]), np.mean(sc["pos_conflict"]))),
        "trunc_frac": trunc_frac,
        "lexical_both_correct": float(np.mean(sc_lex["both_correct"])),
        "lexical_exact_acc": float(np.mean(sc_lex["exact_acc"])),
        "lexical_pair_disc": float(np.mean(sc_lex["pair_disc"])),
        "mean_field_norm": float(arm_rec["stats"].get("mean_field_norm", 0.0)),
        "clip_frac": float(arm_rec.get("meta", {}).get("clip_frac", 0.0)),
    }


def _strip_vecs(d: dict) -> dict:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray) and k not in ("labels", "lex_labels")}


def _verify_gpu_vs_cpu_reassignment(
    live_arm: dict,
    reassign_arms: Sequence[dict],
    base_doses: np.ndarray,
    *,
    tag: str,
    cell_ids_per_pair: Optional[np.ndarray],
) -> Dict[str, object]:
    """Verify exact deterministic correspondence between 4 real GPU reassignment arms and
    permuting the archived `tared_live` transcripts using the exact same permutation indices!
    """
    n_mols = len(base_doses)
    # Reconstruct exact permutation indices identically to make_molecule_reassignments
    idx_base = np.arange(n_mols, dtype=np.int64)
    # Note: make_molecule_reassignments uses tag='m3d26_ring' or 'm3d26_chiral'
    rng_tag = "m3d26_ring" if tag.startswith("ring") else "m3d26_chiral"
    perm_doses = make_molecule_reassignments(base_doses, tag=rng_tag, n_replicates=len(reassign_arms), cell_ids_per_pair=cell_ids_per_pair)

    live_texts = live_arm["texts"]
    live_tids = live_arm["token_ids"]
    total_rows = 0
    exact_text_matches = 0
    exact_tid_matches = 0
    per_rep = []
    for rep_i, r_arm in enumerate(reassign_arms):
        # Match by exact deterministic permutation indices on `idx_base`
        perm_idx = make_molecule_reassignments(idx_base.astype(np.float64), tag=rng_tag, n_replicates=rep_i + 1, cell_ids_per_pair=cell_ids_per_pair)[-1].astype(np.int64)
        require(np.array_equal(base_doses[perm_idx], perm_doses[rep_i]), f"Permutation index mismatch on {tag} rep {rep_i}")
        r_texts = r_arm["texts"]
        r_tids = r_arm["token_ids"]
        tm = sum(1 for i in range(n_mols) if r_texts[i] == live_texts[int(perm_idx[i])])
        idm = sum(1 for i in range(n_mols) if r_tids[i] == live_tids[int(perm_idx[i])])
        total_rows += n_mols
        exact_text_matches += tm
        exact_tid_matches += idm
        per_rep.append({"rep": rep_i, "text_match": tm, "tid_match": idm, "n": n_mols})
    return {
        "n_replicates": len(reassign_arms),
        "total_rows": total_rows,
        "exact_text_match_frac": float(exact_text_matches / max(total_rows, 1)),
        "exact_tid_match_frac": float(exact_tid_matches / max(total_rows, 1)),
        "per_rep": per_rep,
    }


def _evaluate_mirror_identity(arm_rec: dict, *, domain: str, lead_in: str, require_geometric: bool) -> Dict[str, object]:
    """Audit exact partner-to-partner identity on C_test_mirror (X, JX) under taring."""
    texts = arm_rec["texts"]
    tids = arm_rec["token_ids"]
    n_pairs = len(texts) // 2
    id_text = sum(1 for i in range(n_pairs) if texts[2 * i] == texts[2 * i + 1])
    id_tid = sum(1 for i in range(n_pairs) if tids[2 * i] == tids[2 * i + 1])
    id_len = sum(1 for i in range(n_pairs) if len(tids[2 * i]) == len(tids[2 * i + 1]))
    sc = _parse_arm(arm_rec, domain=domain, lead_in=lead_in, require_geometric=require_geometric, tag="mirror_audit")
    return {
        "n_pairs": n_pairs,
        "identical_text_frac": float(id_text / max(n_pairs, 1)),
        "identical_token_ids_frac": float(id_tid / max(n_pairs, 1)),
        "identical_len_frac": float(id_len / max(n_pairs, 1)),
        "both_correct": sc["both_correct"],
        "both_reversed": sc["both_reversed"],
        "exact_acc": sc["exact_acc"],
        "pair_disc": sc["pair_disc"],
    }


def _evaluate_t1_recipient(
    mk: str,
    b1: dict,
    cell_id: np.ndarray,
    cp_Q: np.ndarray,
    s_nb_live: np.ndarray,
) -> Dict[str, object]:
    lead = b1["lead_in"]
    arms_raw = b1["arms"]
    parsed: Dict[str, dict] = {}
    for aname, arec in arms_raw.items():
        parsed[aname] = _parse_arm(arec, domain="ring", lead_in=lead, require_geometric=True, tag=f"T1:{mk}:{aname}")

    live = parsed["tared_live"]
    n_pairs = live["n_pairs"]
    zero_vec = np.zeros(n_pairs, dtype=np.float64)

    # Exact GPU vs CPU reassignment verification + 9,999-draw stratified randomization test!
    gpu_cpu_check = _verify_gpu_vs_cpu_reassignment(
        arms_raw["tared_live"],
        [arms_raw[f"tared_reassign_{k}"] for k in range(4)],
        s_nb_live,
        tag=f"ring:{mk}",
        cell_ids_per_pair=cell_id,
    )
    rand_bc = stratified_transcript_randomization_pvalue(
        live["labels"], tag=f"T1:{mk}", strata_per_pair=cell_id, metric="both_correct", n_perm=N_PERM
    )
    rand_pd = stratified_transcript_randomization_pvalue(
        live["labels"], tag=f"T1:{mk}", strata_per_pair=cell_id, metric="pair_disc", n_perm=N_PERM
    )

    # All required T1 sub-tests (TARE3D_PROTOCOL.md Sec. 3)
    p_abs_bc = bernoulli_kl_upper_pvalue(live["both_correct"], 0.50, n_pairs)
    p_abs_ea = bernoulli_kl_upper_pvalue(live["exact_acc"], 0.65, n_pairs)
    p_abs_pd = bernoulli_kl_upper_pvalue(live["pair_disc"], 0.65, n_pairs)

    c_vs_amp = exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["amp_matched_untared"]["both_correct_vec"])
    c_vs_hist = exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["hist_untared"]["both_correct_vec"])
    c_vs_b2d = exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_blind_2d"]["both_correct_vec"])
    c_vs_mr = exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_metric_ratio"]["both_correct_vec"])
    c_vs_to = exact_discordant_pair_pvalue(live["both_correct_vec"], zero_vec)

    swap = parsed["tared_swap"]
    p_swap_disc = bernoulli_kl_upper_pvalue(1.0 - swap["pair_disc"], 0.50, n_pairs)
    p_swap_rev = bernoulli_kl_upper_pvalue(swap["both_reversed"], 0.50, n_pairs)

    # Pooled r6 rescue (cells 2, 3, 4 = r6_12, r6_13, r6_14) + per-cell breadth!
    r6_mask = cell_id >= 2
    n_r6 = int(np.sum(r6_mask))
    r6_live_bc = live["both_correct_vec"][r6_mask]
    r6_amp_bc = parsed["amp_matched_untared"]["both_correct_vec"][r6_mask]
    p_r6_abs = bernoulli_kl_upper_pvalue(float(np.mean(r6_live_bc)), 0.50, n_r6)
    c_r6_vs_amp = exact_discordant_pair_pvalue(r6_live_bc, r6_amp_bc)

    per_cell: Dict[str, dict] = {}
    for ci, cname in enumerate(CELL_NAMES):
        m = cell_id == ci
        l_bc = float(np.mean(live["both_correct_vec"][m]))
        a_bc = float(np.mean(parsed["amp_matched_untared"]["both_correct_vec"][m]))
        h_bc = float(np.mean(parsed["hist_untared"]["both_correct_vec"][m]))
        s0_bc = float(np.mean(parsed["untared_sign_only"]["both_correct_vec"][m]))
        st_bc = float(np.mean(parsed["tared_sign_only"]["both_correct_vec"][m]))
        q_pair = 0.5 * (cp_Q[0::2][m] + cp_Q[1::2][m])
        s_abs_pair = 0.5 * (np.abs(s_nb_live[0::2][m]) + np.abs(s_nb_live[1::2][m]))
        per_cell[cname] = {
            "n_pairs": int(np.sum(m)),
            "tared_live_bc": l_bc,
            "amp_matched_untared_bc": a_bc,
            "hist_untared_bc": h_bc,
            "delta_vs_amp": l_bc - a_bc,
            "delta_vs_hist": l_bc - h_bc,
            "untared_sign_only_bc": s0_bc,
            "tared_sign_only_bc": st_bc,
            "mean_cremer_pople_Q": float(np.nanmean(q_pair)),
            "mean_abs_s_nb": float(np.mean(s_abs_pair)),
        }

    r6_cell_names = [cname for ci, cname in enumerate(CELL_NAMES) if B_CELLS[ci][0] == 6]
    r6_all_cells_positive = all(per_cell[c]["delta_vs_amp"] > 0.0 for c in r6_cell_names)

    hygiene = {
        "neg_parsed_ge_080": bool(live["neg_parsed"] >= 0.80),
        "pos_parsed_ge_080": bool(live["pos_parsed"] >= 0.80),
        "conflict_le_005": bool(live["conflict_max"] <= 0.05),
        "blind_2d_bc_zero": bool(parsed["tared_blind_2d"]["both_correct"] == 0.0),
        "tare_only_bc_zero": bool(parsed["tare_only_dyn"]["both_correct"] == 0.0),
        "swap_disc_lt_050": bool(swap["pair_disc"] < 0.50),
        "r6_all_cells_positive_gain": bool(r6_all_cells_positive),
        "gpu_cpu_reassign_exact_100": bool(
            gpu_cpu_check["exact_text_match_frac"] == 1.0
            and gpu_cpu_check["exact_tid_match_frac"] == 1.0
        ),
    }
    hygiene_ok = all(hygiene.values())

    sub_pvals = {
        "abs_bc_gt_050": p_abs_bc,
        "abs_ea_gt_065": p_abs_ea,
        "abs_pd_gt_065": p_abs_pd,
        "vs_amp_matched_untared": c_vs_amp["p_value"],
        "vs_hist_untared": c_vs_hist["p_value"],
        "vs_blind_2d": c_vs_b2d["p_value"],
        "vs_metric_ratio": c_vs_mr["p_value"],
        "vs_tare_only": c_vs_to["p_value"],
        "stratified_rand_9999": rand_bc["p_value"],
        "swap_disc_reversed": p_swap_disc,
        "swap_both_reversed": p_swap_rev,
        "r6_pooled_bc_gt_050": p_r6_abs,
        "r6_pooled_vs_amp": c_r6_vs_amp["p_value"],
    }
    p_recip = 1.0 if not hygiene_ok else float(max(sub_pvals.values()))

    # 2x2 Amplitude-by-Taring Factorial (Astra Sec. 6)
    d_tare_cont = live["both_correct_vec"] - parsed["amp_matched_untared"]["both_correct_vec"]
    d_tare_sign = parsed["tared_sign_only"]["both_correct_vec"] - parsed["untared_sign_only"]["both_correct_vec"]
    inter_vec = d_tare_cont - d_tare_sign  # values in [-2, +2]
    factorial_2x2 = {
        "Y_0_C_amp_matched_untared": parsed["amp_matched_untared"]["both_correct"],
        "Y_T_C_tared_live": live["both_correct"],
        "Y_0_S_untared_sign_only": parsed["untared_sign_only"]["both_correct"],
        "Y_T_S_tared_sign_only": parsed["tared_sign_only"]["both_correct"],
        "delta_tare_cont": float(np.mean(d_tare_cont)),
        "delta_tare_sign": float(np.mean(d_tare_sign)),
        "interaction_I": float(np.mean(inter_vec)),
        "interaction_ci95": list(component_bootstrap_ci(inter_vec, tag=f"T1:{mk}:inter")[1:]),
        "interaction_p_kl_gt0": bounded_mean_kl_diff_pvalue(inter_vec, lo=-2.0, hi=2.0),
        "tared_live_vs_tared_sign_only": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_sign_only"]["both_correct_vec"]),
        "tared_live_vs_tared_mag_shuf": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_mag_shuf"]["both_correct_vec"]),
        "tared_live_vs_tared_local_plane": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_local_plane"]["both_correct_vec"]),
    }

    # Cremer-Pople puckering correlation with |s_nb| and continuous rescue delta_tare_cont (Astra Sec. 6)
    def _safe_spearman(a_arr: np.ndarray, b_arr: np.ndarray) -> dict:
        if len(a_arr) < 3 or float(np.std(a_arr)) <= 1e-15 or float(np.std(b_arr)) <= 1e-15:
            return {"rho": None, "p": None, "n": int(len(a_arr))}
        res_sr = spearmanr(a_arr, b_arr)
        rho_v = float(res_sr.statistic)
        p_v = float(res_sr.pvalue)
        return {
            "rho": rho_v if np.isfinite(rho_v) else None,
            "p": p_v if np.isfinite(p_v) else None,
            "n": int(len(a_arr)),
        }

    q_pair_all = 0.5 * (cp_Q[0::2] + cp_Q[1::2])
    s_abs_all = 0.5 * (np.abs(s_nb_live[0::2]) + np.abs(s_nb_live[1::2]))
    fin = np.isfinite(q_pair_all)
    fin_r6 = fin & r6_mask
    puckering_diag = {
        "all_rings_spearman_Q_vs_abs_s": _safe_spearman(q_pair_all[fin], s_abs_all[fin]),
        "all_rings_spearman_Q_vs_rescue": _safe_spearman(q_pair_all[fin], d_tare_cont[fin]),
        "r6_only_spearman_Q_vs_abs_s": _safe_spearman(q_pair_all[fin_r6], s_abs_all[fin_r6]),
        "r6_only_spearman_Q_vs_rescue": _safe_spearman(q_pair_all[fin_r6], d_tare_cont[fin_r6]),
    }

    # 2x3 Routing-by-Offset Matrix (Astra Sec. 5)
    mat_parsed = {
        cname: _parse_arm(crec, domain="ring", lead_in=lead, require_geometric=True, tag=f"2x3:{mk}:{cname}")
        for cname, crec in b1["routing_2x3"].items()
    }
    def _mat_contrast(a_k: str, b_k: str) -> dict:
        va = mat_parsed[a_k]["both_correct_vec"]
        vb = mat_parsed[b_k]["both_correct_vec"]
        diff = va - vb
        m, lo, hi = component_bootstrap_ci(diff, tag=f"2x3:{mk}:{a_k}_minus_{b_k}")
        return {
            "a": a_k,
            "b": b_k,
            "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)),
            "diff": m,
            "ci95": [lo, hi],
            "p_a_gt_b": exact_discordant_pair_pvalue(va, vb)["p_value"],
            "p_b_gt_a": exact_discordant_pair_pvalue(vb, va)["p_value"],
        }

    dd_cc = mat_parsed["DD"]["both_correct_vec"] - mat_parsed["CC"]["both_correct_vec"]
    d0_c0 = mat_parsed["D0"]["both_correct_vec"] - mat_parsed["C0"]["both_correct_vec"]
    shift_vec = dd_cc - d0_c0
    sm, slo, shi = component_bootstrap_ci(shift_vec, tag=f"2x3:{mk}:shift")
    routing_2x3 = {
        "D_common": float(b1["D_common_2x3"]),
        "t_dyn": float(b1["t_dyn"]),
        "t_const": float(b1["t_const"]),
        "cells": {k: _strip_vecs(v) for k, v in mat_parsed.items()},
        "contrasts": {
            "D0_minus_C0": _mat_contrast("D0", "C0"),
            "DD_minus_CD": _mat_contrast("DD", "CD"),
            "DC_minus_CC": _mat_contrast("DC", "CC"),
            "DD_minus_CC": _mat_contrast("DD", "CC"),
            "calibration_shift_DDCC_minus_D0C0": {"diff": sm, "ci95": [slo, shi]},
        },
    }

    # Tare Perturbation Robustness Curve (delta in -0.125, -0.0625, 0, +0.0625, +0.125)
    pert_curve: Dict[str, dict] = {"delta_+0.0000": _strip_vecs(live)}
    for delta in TARE_PERTURB_NONZERO:
        pk = f"delta_{delta:+.4f}"
        pert_curve[pk] = _strip_vecs(
            _parse_arm(b1["perturbations"][pk], domain="ring", lead_in=lead, require_geometric=True, tag=f"pert:{mk}:{pk}")
        )
    worst_pert_bc = min(v["both_correct"] for v in pert_curve.values())

    # Noise Attenuation Curve (eps in 0.00, 0.01, 0.05, 0.10, 0.25, 1.00 on balanced 60-pair subset)
    n_sub_p = min(60, n_pairs)
    atten_out: Dict[str, Dict[str, dict]] = {}
    for src_arm, eps_map in b1["attenuation"].items():
        row_e: Dict[str, dict] = {
            "eps_0.00": {"both_correct": 0.0, "exact_acc": parsed["tare_only_dyn"]["exact_acc"], "pair_disc": 0.5},
        }
        for eps in ATTENUATION_EPS_NONTRIVIAL:
            ek = f"eps_{eps:.2f}"
            row_e[ek] = _strip_vecs(
                _parse_arm(eps_map[ek], domain="ring", lead_in=lead, require_geometric=True, tag=f"att:{mk}:{src_arm}:{ek}")
            )
        # eps = 1.00 on exact same first 60 pairs
        arm_k = "tared_live" if src_arm == "nb_live" else f"tared_{src_arm}"
        sub_bc = float(np.mean(parsed[arm_k]["both_correct_vec"][:n_sub_p]))
        sub_ea = float(np.mean(parsed[arm_k]["exact_acc_vec"][:n_sub_p]))
        sub_pd = float(np.mean(parsed[arm_k]["pair_disc_vec"][:n_sub_p]))
        row_e["eps_1.00"] = {"both_correct": sub_bc, "exact_acc": sub_ea, "pair_disc": sub_pd}
        atten_out[src_arm] = row_e

    return {
        "recipient": mk,
        "prompt_id": b1["prompt_id"],
        "alpha": float(b1["alpha"]),
        "t_dyn": float(b1["t_dyn"]),
        "D_dyn": float(b1["D_dyn"]),
        "p_recipient": p_recip,
        "hygiene_ok": hygiene_ok,
        "hygiene": hygiene,
        "sub_pvals": sub_pvals,
        "contrasts": {
            "vs_amp_matched_untared": c_vs_amp,
            "vs_hist_untared": c_vs_hist,
            "vs_blind_2d": c_vs_b2d,
            "vs_metric_ratio": c_vs_mr,
            "vs_tare_only": c_vs_to,
            "r6_pooled_vs_amp": c_r6_vs_amp,
        },
        "randomization": {
            "gpu_vs_cpu_check": gpu_cpu_check,
            "stratified_9999_bc": rand_bc,
            "stratified_9999_pd": rand_pd,
        },
        "arms": {k: _strip_vecs(v) for k, v in parsed.items()},
        "per_cell": per_cell,
        "factorial_2x2": factorial_2x2,
        "puckering_diag": puckering_diag,
        "routing_2x3": routing_2x3,
        "perturbation_curve": pert_curve,
        "worst_perturbation_bc": float(worst_pert_bc),
        "attenuation_curve": atten_out,
        "_parsed_t5_phase3": {
            an: _parse_arm(b1["t5_phase3"][an], domain="ring", lead_in=lead, require_geometric=True, tag=f"T5p3:{mk}:{an}")
            for an in T5_P3_ARMS
        },
    }


def _evaluate_qwen_chiral_locked(b3: dict, s_ch_live: np.ndarray, doses_npz: Dict[str, np.ndarray]) -> Dict[str, object]:
    lead = b3["lead_in"]
    parsed = {
        an: _parse_arm(arec, domain="chiral", lead_in=lead, require_geometric=True, tag=f"ch_locked:{an}")
        for an, arec in b3["arms"].items()
    }
    live = parsed["tared_live"]
    gpu_cpu_check = _verify_gpu_vs_cpu_reassignment(
        b3["arms"]["tared_live"],
        [b3["arms"][f"tared_reassign_{k}"] for k in range(4)],
        s_ch_live,
        tag="chiral:qwen_locked",
        cell_ids_per_pair=None,
    )
    rand_bc = stratified_transcript_randomization_pvalue(
        live["labels"], tag="ch_locked", strata_per_pair=None, metric="both_correct", n_perm=N_PERM
    )

    mirror_audits = {
        mk: _evaluate_mirror_identity(mrec, domain="chiral", lead_in=lead, require_geometric=True)
        for mk, mrec in b3["mirror_arms"].items()
    }
    blind_mirror_exact_100 = bool(
        mirror_audits["tared_e3_mirror_blind"]["identical_text_frac"] == 1.0
        and mirror_audits["tared_e3_mirror_blind"]["identical_token_ids_frac"] == 1.0
        and mirror_audits["tared_blind_2d"]["identical_text_frac"] == 1.0
        and mirror_audits["tared_blind_2d"]["identical_token_ids_frac"] == 1.0
    )

    # Second-seed conformer replication agreement (C_test_rep2 vs first 60 pairs of C_test_ind)
    rep2_out = {}
    for rk, rrec in b3["rep2_arms"].items():
        p_r2 = _parse_arm(rrec, domain="chiral", lead_in=lead, require_geometric=True, tag=f"rep2:{rk}")
        seed1_key = "tared_live" if rk == "tared_chiral_live" else rk
        p_r1 = parsed[seed1_key]
        r1_raw = b3["arms"][seed1_key]
        n_rep = p_r2["n_pairs"]
        bc1 = p_r1["both_correct_vec"][:n_rep]
        bc2 = p_r2["both_correct_vec"]
        l1 = p_r1["labels"][: 2 * n_rep]
        l2 = p_r2["labels"]
        t1 = r1_raw["texts"][: 2 * n_rep]
        t2 = rrec["texts"]
        id1 = r1_raw["token_ids"][: 2 * n_rep]
        id2 = rrec["token_ids"]
        # Dose sign reproducibility across independent conformer seeds
        src_k = rk.replace("tared_", "")
        d1 = doses_npz[f"chiral_ind__{src_k}"][: 2 * n_rep]
        d2 = doses_npz[f"chiral_rep2__{src_k}"]
        pdiff1 = d1[1::2] - d1[0::2]
        pdiff2 = d2[1::2] - d2[0::2]
        rep2_out[rk] = {
            "n_pairs": n_rep,
            "seed1_key": seed1_key,
            "seed1_both_correct": float(np.mean(bc1)),
            "seed2_both_correct": float(np.mean(bc2)),
            "seed2_both_reversed": p_r2["both_reversed"],
            "pair_bc_agreement_frac": float(np.mean(bc1 == bc2)),
            "mol_verdict_agreement_frac": float(np.mean([a == b for a, b in zip(l1, l2)])),
            "mol_text_agreement_frac": float(np.mean([a == b for a, b in zip(t1, t2)])),
            "mol_tid_agreement_frac": float(np.mean([a == b for a, b in zip(id1, id2)])),
            "partner_dose_diff_sign_agreement": float(np.mean(np.sign(pdiff1) == np.sign(pdiff2))),
        }

    # Perturbation curves for live AND e3_mirror_blind
    pert_out: Dict[str, Dict[str, dict]] = {}
    for src_arm in ("chiral_live", "e3_mirror_blind"):
        base_k = "tared_live" if src_arm == "chiral_live" else "tared_e3_mirror_blind"
        row_p = {"delta_+0.0000": _strip_vecs(parsed[base_k])}
        for delta in TARE_PERTURB_NONZERO:
            pk = f"delta_{delta:+.4f}"
            row_p[pk] = _strip_vecs(
                _parse_arm(b3["perturbations"][src_arm][pk], domain="chiral", lead_in=lead, require_geometric=True, tag=f"ch_pert:{src_arm}:{pk}")
            )
        pert_out[src_arm] = row_p

    # Attenuation curves
    n_sub_p = min(60, live["n_pairs"])
    atten_out: Dict[str, Dict[str, dict]] = {}
    for src_arm, eps_map in b3["attenuation"].items():
        row_e: Dict[str, dict] = {
            "eps_0.00": {"both_correct": 0.0, "exact_acc": parsed["tare_only_dyn"]["exact_acc"], "pair_disc": 0.5},
        }
        for eps in ATTENUATION_EPS_NONTRIVIAL:
            ek = f"eps_{eps:.2f}"
            row_e[ek] = _strip_vecs(
                _parse_arm(eps_map[ek], domain="chiral", lead_in=lead, require_geometric=True, tag=f"ch_att:{src_arm}:{ek}")
            )
        arm_k = "tared_live" if src_arm == "chiral_live" else f"tared_{src_arm}"
        row_e["eps_1.00"] = {
            "both_correct": float(np.mean(parsed[arm_k]["both_correct_vec"][:n_sub_p])),
            "exact_acc": float(np.mean(parsed[arm_k]["exact_acc_vec"][:n_sub_p])),
            "pair_disc": float(np.mean(parsed[arm_k]["pair_disc_vec"][:n_sub_p])),
        }
        atten_out[src_arm] = row_e

    return {
        "prompt_id": b3["prompt_id"],
        "alpha": float(b3["alpha"]),
        "t_dyn": float(b3["t_dyn"]),
        "D_dyn": float(b3["D_dyn"]),
        "const_qualified": False,
        "arms": {k: _strip_vecs(v) for k, v in parsed.items()},
        "contrasts": {
            "vs_amp_matched_untared": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["amp_matched_untared"]["both_correct_vec"]),
            "vs_hist_untared": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["hist_untared"]["both_correct_vec"]),
            "vs_e3_mirror_blind": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_e3_mirror_blind"]["both_correct_vec"]),
            "vs_blind_2d": exact_discordant_pair_pvalue(live["both_correct_vec"], parsed["tared_blind_2d"]["both_correct_vec"]),
        },
        "randomization": {"gpu_vs_cpu_check": gpu_cpu_check, "stratified_9999_bc": rand_bc},
        "blind_mirror_identity_exact_100": blind_mirror_exact_100,
        "mirror_audits": mirror_audits,
        "rep2_replication": rep2_out,
        "perturbation_curves": pert_out,
        "attenuation_curves": atten_out,
        "_parsed_t5_phase2": {
            an: _parse_arm(b3["t5_phase2"][an], domain="chiral", lead_in=lead, require_geometric=True, tag=f"T5p2:qwen:{an}")
            for an in T5_P2_ARMS
        },
    }


def _evaluate_t4_descriptive(raw_npz: Dict[str, np.ndarray], t4_meta: dict, y_c: np.ndarray, delta: float = 0.05) -> Dict[str, object]:
    """Full descriptive 3-depth T4 viewpoint-reversal analysis with strict bilateral reversal & sign contingency table."""
    n_slots = len(t4_meta["slots"])
    out: Dict[str, object] = {}
    for dkey, dmeta in t4_meta["depths"].items():
        cut = int(dmeta["cut"])
        arm_res: Dict[str, dict] = {}
        unp_a = raw_npz[f"t4_cut{cut}_away__unpatched__full_mean"][0]
        unp_t = raw_npz[f"t4_cut{cut}_toward__unpatched__full_mean"][0]
        m0_a = np.array([unp_a[2 * s + 1] - unp_a[2 * s] for s in range(n_slots)], dtype=np.float64)
        m0_t = np.array([unp_t[2 * s + 1] - unp_t[2 * s] for s in range(n_slots)], dtype=np.float64)
        for aname in ("chiral_live", "e3_mirror_blind", "blind_2d"):
            fa = raw_npz[f"t4_cut{cut}_away__{aname}__full_mean"]
            ft = raw_npz[f"t4_cut{cut}_toward__{aname}__full_mean"]
            # Slot-averaged raw and prior-centered margins (M,)
            ma = np.mean([fa[:, 2 * s + 1] - fa[:, 2 * s] for s in range(n_slots)], axis=0)
            mt = np.mean([ft[:, 2 * s + 1] - ft[:, 2 * s] for s in range(n_slots)], axis=0)
            ca = ma - float(np.mean(m0_a))
            ct = mt - float(np.mean(m0_t))
            ya = y_c * ca
            yt = y_c * ct
            # Strictly mutually exclusive 5-way sign contingency partition (sums to exact 1.0!)
            strict_rev = ((ya > delta) & (yt < -delta)).astype(np.float64)
            strict_rev_pair = 0.5 * (strict_rev[0::2] + strict_rev[1::2])
            raw_rev = ((y_c * ma > 0.0) & (y_c * mt < 0.0)).astype(np.float64)
            both_same_pos = ((ya > delta) & (yt > delta)).astype(np.float64)
            both_same_neg = ((ya < -delta) & (yt < -delta)).astype(np.float64)
            wrong_rev = ((ya < -delta) & (yt > delta)).astype(np.float64)
            ties = ((np.abs(ya) <= delta) | (np.abs(yt) <= delta)).astype(np.float64)
            part_sum = float(np.mean(strict_rev + wrong_rev + both_same_pos + both_same_neg + ties))
            require(abs(part_sum - 1.0) <= 1e-12, f"T4 contingency partition sum != 1.0: {part_sum}")
            arm_res[aname] = {
                "strict_bilateral_reversal_rate": float(np.mean(strict_rev_pair)),
                "raw_margin_reversal_rate": float(np.mean(raw_rev)),
                "away_centered_acc": float(np.mean(ya > 0.0)),
                "toward_centered_acc_reversed": float(np.mean(yt < 0.0)),
                "contingency_mutually_exclusive": {
                    "away_pos_toward_neg_gt_delta": float(np.mean(strict_rev)),
                    "away_neg_toward_pos_gt_delta": float(np.mean(wrong_rev)),
                    "both_same_pos_gt_delta": float(np.mean(both_same_pos)),
                    "both_same_neg_lt_neg_delta": float(np.mean(both_same_neg)),
                    "within_delta_tie_frac": float(np.mean(ties)),
                    "partition_sum": part_sum,
                },
                "mean_y_c_away": float(np.mean(ya)),
                "mean_y_c_toward": float(np.mean(yt)),
            }
        out[dkey] = {"cut": cut, "depth_frac": float(dmeta["depth_frac"]), "arms": arm_res}
    return out


def _evaluate_t5_compound(
    bundle: Dict[str, np.ndarray],
    doses_lock: dict,
    qwen_p3: Dict[str, dict],
    olmo_p3: Dict[str, dict],
    qwen_p2: Dict[str, dict],
) -> Dict[str, object]:
    """Evaluate compound Gate T5 = T5a (mechanistic) ∧ T5b (functional CPU MSE + tared speech)."""
    sw = run_living_switching_suite(bundle, compute_test_metrics=True)

    # Verify exact bit-for-bit trajectory match against outcome-blind doses_lock.json!
    cert_lock = doses_lock["switching_trajectory_cert"]["phases"]
    for pname in ("phase1_A1", "phase2_C", "phase3_A2"):
        x_now = np.array(sw["phases"][pname]["live_cert"]["x_final"], dtype=np.float64)
        x_lk = np.array(cert_lock[pname]["live_cert"]["x_final"], dtype=np.float64)
        require(float(np.max(np.abs(x_now - x_lk))) <= 1e-12, f"T5 trajectory replay drift on {pname}")

    p1 = sw["phases"]["phase1_A1"]["live_cert"]
    p2 = sw["phases"]["phase2_C"]["live_cert"]
    p3 = sw["phases"]["phase3_A2"]["live_cert"]

    # T5a Mechanistic Checks (TARE3D_PROTOCOL.md Sec. 3)
    # Channel indices: 0=Global_Spec3D, 1=Metric3D_2D_Ratio, 2=NormalBundle_Resolvent, 3=Chiral3D_Clifford
    t5a_checks = {
        "exact_horizons": all(abs(p["t_elapsed"] - 128.0) < 1e-9 for p in (p1, p2, p3)),
        "budget_conserved": all(p["max_budget_err"] < 1e-8 for p in (p1, p2, p3)),
        "strict_positivity": all(p["min_amp"] > 1e-4 for p in (p1, p2, p3)),
        "nominal_refined_agreement": all(p["refine_dx_inf"] < 1e-2 and p["refine_dF"] < 1e-2 for p in (p1, p2, p3)),
        "positive_within_phase_ascent": all(p["delta_F_within"] > 0.0 for p in (p1, p2, p3)),
        "switch1_chiral_up_gt_005": bool(p2["weights_final"][3] > p1["weights_final"][3] + 0.05),
        "switch1_normal_down_gt_005": bool(p2["weights_final"][2] < p1["weights_final"][2] - 0.05),
        "switch2_normal_up_gt_005": bool(p3["weights_final"][2] > p2["weights_final"][2] + 0.05),
        "switch2_chiral_down_gt_005": bool(p3["weights_final"][3] < p2["weights_final"][3] - 0.05),
    }
    t5a_pass = all(t5a_checks.values())

    # T5b Functional: CPU molecular MSE + integrated transient regret across ALL comparators
    cpu_phases: Dict[str, dict] = {}
    t5b_cpu_pvals: Dict[str, float] = {}
    for pname in ("phase1_A1", "phase2_C", "phase3_A2"):
        ph = sw["phases"][pname]
        live_mse = ph["arms"]["living_clr_cont"]["per_pair_mse"]
        arm_summary = {}
        for aname, av in ph["arms"].items():
            arm_summary[aname] = {
                "weights_simplex": av["weights_simplex"],
                "lam_eff": av["lam_eff"],
                "test_mse": av["test_mse"],
                "test_l_pair": av["test_l_pair"],
                "test_ind_acc": av["test_ind_acc"],
                "test_pair_acc": av["test_pair_acc"],
            }
        contrasts_mse = {}
        for ctrl in ("prev_env_frozen", "static_uniform", "static_live_lambda_matched", "availability_matched_static", "kta_static", "direct_single_channel", "restarted_living_clr", "shadow_initial_gradient", "shuffled_cal"):
            c_mse = ph["arms"][ctrl]["per_pair_mse"]
            red = c_mse - live_mse  # positive = living_clr_cont has LOWER MSE!
            m_r, lo_r, hi_r = component_bootstrap_ci(red, tag=f"T5cpu:{pname}:{ctrl}")
            win_res = exact_paired_mse_win_pvalue(live_mse, c_mse)
            contrasts_mse[f"vs_{ctrl}"] = {
                **win_res,
                "mse_reduction_ci95": [lo_r, hi_r],
            }
            # Reconciled TARE3D_AMENDMENT_V1 mandatory confirmatory baseline set (4 controls on BOTH CPU & speech!)
            if pname in ("phase2_C", "phase3_A2") and ctrl in ("prev_env_frozen", "static_uniform", "static_live_lambda_matched", "shuffled_cal"):
                t5b_cpu_pvals[f"{pname}_mse_vs_{ctrl}"] = win_res["p_value"]

        # Integrated transient regret over [0, 128] using exact finite-sample componentwise paired MSE win test!
        tr_live = ph["transient"]["living_clr_cont"]
        tr_rest = ph["transient"]["restarted_living_clr"]
        transient_summary = {
            "living_clr_cont_time_avg_mse": tr_live["time_avg_test_mse"],
            "restarted_living_clr_time_avg_mse": tr_rest["time_avg_test_mse"],
            "living_clr_cont_time_avg_l_pair": tr_live["time_avg_test_l_pair"],
            "restarted_living_clr_time_avg_l_pair": tr_rest["time_avg_test_l_pair"],
            "cont_vs_restarted_time_avg_mse": exact_paired_mse_win_pvalue(
                tr_live["per_pair_time_avg_mse"], tr_rest["per_pair_time_avg_mse"]
            ),
            "cont_vs_prev_frozen_time_avg_mse": exact_paired_mse_win_pvalue(
                tr_live["per_pair_time_avg_mse"], ph["arms"]["prev_env_frozen"]["per_pair_mse"]
            ),
            "checkpoints_live": [
                {k: v for k, v in cp.items() if k != "per_pair_mse"} for cp in tr_live["checkpoints"]
            ],
        }
        cpu_phases[pname] = {
            "n_cal_pairs": ph["n_cal_pairs"],
            "env_jump_F_at_entry": ph["env_jump_F_at_entry"],
            "live_cert": ph["live_cert"],
            "restarted_cert": ph["restarted_cert"],
            "arms": arm_summary,
            "mse_contrasts": contrasts_mse,
            "transient": transient_summary,
        }

    # T5b Functional: Downstream tared speech comparisons
    speech_pvals: Dict[str, float] = {}
    speech_summary: Dict[str, dict] = {}
    for label, p_map, prefix in (
        ("phase2_C_qwen_chiral", qwen_p2, "t5_p2_"),
        ("phase3_A2_qwen_ring", qwen_p3, "t5_p3_"),
        ("phase3_A2_olmo2_ring", olmo_p3, "t5_p3_"),
    ):
        live_v = p_map[f"{prefix}living_clr_cont"]["both_correct_vec"]
        s_contrasts = {}
        for ctrl_suf in ("prev_env_frozen", "static_uniform", "static_live_lam", "avail_static", "kta_static", "direct_single", "restarted_clr", "shadow_grad", "shuffled_cal"):
            c_v = p_map[f"{prefix}{ctrl_suf}"]["both_correct_vec"]
            res_c = exact_discordant_pair_pvalue(live_v, c_v)
            s_contrasts[f"vs_{ctrl_suf}"] = res_c
            if ctrl_suf in ("prev_env_frozen", "static_uniform", "static_live_lam", "shuffled_cal"):
                speech_pvals[f"{label}_vs_{ctrl_suf}"] = res_c["p_value"]
        speech_summary[label] = {
            "arms": {k: _strip_vecs(v) for k, v in p_map.items()},
            "contrasts": s_contrasts,
        }

    all_t5b_pvals = {**t5b_cpu_pvals, **speech_pvals}
    p_t5_cpu_only = float(max(t5b_cpu_pvals.values())) if t5a_pass else 1.0
    p_t5_compound = float(max(all_t5b_pvals.values())) if t5a_pass else 1.0

    return {
        "a2_mode": sw["a2_mode"],
        "t5a_mechanistic_pass": bool(t5a_pass),
        "t5a_checks": t5a_checks,
        "p_t5_cpu_only_diagnostic": p_t5_cpu_only,
        "p_t5_compound": p_t5_compound,
        "t5b_cpu_pvals": t5b_cpu_pvals,
        "t5b_speech_pvals": speech_pvals,
        "cpu_phases": cpu_phases,
        "speech": speech_summary,
    }


def _build_html_chart(summary: dict) -> str:
    """Self-contained theme-aware HTML summary dashboard for M3D-26 (tare3d01)."""
    t1q = summary["T1"]["qwen"]
    t1o = summary["T1"]["olmo2"]
    r2q = t1q["routing_2x3"]["cells"]
    r2o = t1o["routing_2x3"]["cells"]
    holm = summary["holm5"]

    def _pct(x: float) -> str:
        return f"{100.0 * x:.1f}%"

    rows_t1 = [
        ("Historical untared", t1q["arms"]["hist_untared"]["both_correct"], t1o["arms"]["hist_untared"]["both_correct"]),
        ("Amp-matched untared", t1q["arms"]["amp_matched_untared"]["both_correct"], t1o["arms"]["amp_matched_untared"]["both_correct"]),
        ("Tared live (T1)", t1q["arms"]["tared_live"]["both_correct"], t1o["arms"]["tared_live"]["both_correct"]),
        ("Tared sign-only", t1q["arms"]["tared_sign_only"]["both_correct"], t1o["arms"]["tared_sign_only"]["both_correct"]),
        ("Tared metric_ratio", t1q["arms"]["tared_metric_ratio"]["both_correct"], t1o["arms"]["tared_metric_ratio"]["both_correct"]),
        ("Tared blind_2d", t1q["arms"]["tared_blind_2d"]["both_correct"], t1o["arms"]["tared_blind_2d"]["both_correct"]),
    ]

    bar_html = ""
    for lbl, qv, ov in rows_t1:
        bar_html += f"""
        <div class="row">
          <div class="lbl">{lbl}</div>
          <div class="bars">
            <div class="bar-wrap"><span class="bar qwen" style="width:{100*qv:.1f}%"></span><span class="val">{_pct(qv)}</span></div>
            <div class="bar-wrap"><span class="bar olmo" style="width:{100*ov:.1f}%"></span><span class="val">{_pct(ov)}</span></div>
          </div>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>M3D-26 (tare3d01) · Prompt Taring &amp; Continuous Living CLR Summary</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #0f1117; --card: #171b24; --fg: #e8ecf2; --muted: #98a2b3;
    --accent1: #3b82f6; --accent2: #10b981; --border: #2a3140;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #475569; --border: #e2e8f0; }}
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 24px; max-width: 980px; }}
  h1 {{ font-size: 20px; margin: 0 0 6px; }}
  p.sub {{ color: var(--muted); font-size: 13px; margin: 0 0 18px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
  h2 {{ font-size: 15px; margin: 0 0 12px; }}
  .row {{ display: grid; grid-template-columns: 155px 1fr; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }}
  .lbl {{ color: var(--muted); }}
  .bars {{ display: flex; flex-direction: column; gap: 3px; }}
  .bar-wrap {{ display: flex; align-items: center; gap: 6px; }}
  .bar {{ height: 9px; border-radius: 4px; display: inline-block; min-width: 2px; }}
  .qwen {{ background: var(--accent1); }}
  .olmo {{ background: var(--accent2); }}
  .val {{ font-variant-numeric: tabular-nums; font-size: 11px; color: var(--fg); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: right; font-variant-numeric: tabular-nums; }}
  th:first-child, td:first-child {{ text-align: left; }}
  .legend {{ font-size: 12px; color: var(--muted); margin-bottom: 10px; display: flex; gap: 14px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; }}
</style>
</head>
<body>
  <h1>M3D-26 (tare3d01) · Molecule-Blind Prompt Taring &amp; Continuous Living CLR</h1>
  <p class="sub">Evidence tier: PRELIMINARY / EXPLORATORY · Fixed Holm-5 (α = 0.05) · Dual-7B (Qwen2.5-7B-Instruct &amp; OLMo-2-1124-7B-Instruct)</p>
  <div class="grid">
    <div class="card">
      <h2>T1 Prospective Ring-Open Rescue (Both-Correct %)</h2>
      <div class="legend"><span><span class="dot qwen"></span>Qwen2.5-7B (ring_open_1)</span><span><span class="dot olmo"></span>OLMo-2-7B (ring_open_3)</span></div>
      {bar_html}
    </div>
    <div class="card">
      <h2>2 × 3 Routing-by-Offset Matrix (Both-Correct %)</h2>
      <table>
        <thead><tr><th>Cell</th><th>Qwen-7B</th><th>OLMo-2-7B</th></tr></thead>
        <tbody>
          <tr><td>D0 (Dyn, zero offset)</td><td>{_pct(r2q['D0']['both_correct'])}</td><td>{_pct(r2o['D0']['both_correct'])}</td></tr>
          <tr><td>C0 (Const, zero offset)</td><td>{_pct(r2q['C0']['both_correct'])}</td><td>{_pct(r2o['C0']['both_correct'])}</td></tr>
          <tr><td>DD (Dyn, dyn tare)</td><td>{_pct(r2q['DD']['both_correct'])}</td><td>{_pct(r2o['DD']['both_correct'])}</td></tr>
          <tr><td>CD (Const, dyn tare)</td><td>{_pct(r2q['CD']['both_correct'])}</td><td>{_pct(r2o['CD']['both_correct'])}</td></tr>
          <tr><td>DC (Dyn, const tare)</td><td>{_pct(r2q['DC']['both_correct'])}</td><td>{_pct(r2o['DC']['both_correct'])}</td></tr>
          <tr><td>CC (Const, const tare)</td><td>{_pct(r2q['CC']['both_correct'])}</td><td>{_pct(r2o['CC']['both_correct'])}</td></tr>
        </tbody>
      </table>
      <h2 style="margin-top:16px">Holm-5 Confirmatory Verdicts</h2>
      <table>
        <thead><tr><th>Gate</th><th>Status</th><th>Raw p</th><th>Holm p</th></tr></thead>
        <tbody>
          {''.join(f"<tr><td>{g}</td><td>{holm['verdicts'][g]}</td><td>{holm['raw_pvals'][g]:.6f}</td><td>{holm['holm_pvals'][g]:.6f}</td></tr>" for g in ('T1','T2','T3','T4','T5'))}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""


def run_analysis(*, verify_only: bool = False) -> Dict[str, object]:
    # 1. Custody & SHA-256 verification
    sources = json.loads((HERE / "tare3d_sources.json").read_text(encoding="utf-8"))
    cohort_lock = json.loads((OUT_DIR / "cohort_lock.json").read_text(encoding="utf-8"))
    doses_lock = json.loads((OUT_DIR / "doses_lock.json").read_text(encoding="utf-8"))
    gpu_meta = json.loads((RAW_DIR / "gpu_meta.json").read_text(encoding="utf-8"))

    require(digest(OUT_DIR / "tare_screen_receipt.json") == SCREEN_RECEIPT_EXPECTED_SHA256, "tare_screen_receipt SHA mismatch")
    screen_rec = json.loads((OUT_DIR / "tare_screen_receipt.json").read_text(encoding="utf-8"))
    elig = screen_rec["eligibility_summary"]
    require(FROZEN_TARES["qwen"]["ring_open_1"]["t_dyn"] == elig["T1"]["by_model"]["qwen"]["t_dyn"], "Qwen T1 t_dyn drift")
    require(FROZEN_TARES["qwen"]["ring_open_1"]["t_const"] == elig["T1"]["by_model"]["qwen"]["t_const"], "Qwen T1 t_const drift")
    require(FROZEN_TARES["olmo2"]["ring_open_3"]["t_dyn"] == elig["T1"]["by_model"]["olmo2"]["t_dyn"], "OLMo T1 t_dyn drift")
    require(FROZEN_TARES["olmo2"]["ring_open_3"]["t_const"] == elig["T1"]["by_model"]["olmo2"]["t_const"], "OLMo T1 t_const drift")
    require(FROZEN_TARES["qwen"]["chiral_open_3"]["t_dyn"] == elig["T3"]["locked_chiral_2x3"]["t_dyn"], "Qwen chiral t_dyn drift")
    require(FROZEN_TARES["olmo2"]["ring_direct_2"]["t_dyn"] == elig["secondary_eligibility_ledger"]["olmo2_ring_direct_2"]["t_frozen"], "OLMo rd2 t_dyn drift")
    for idx_t3, p_t3 in enumerate(elig["T3"]["prompts"]):
        pid = p_t3["prompt_id"]
        require(FROZEN_TARES["qwen"]["t3_chiral"][pid]["t_dyn"] == p_t3["t_frozen"], f"Qwen T3 {pid} t_dyn drift")
    require(digest(OUT_DIR / "cohort_bundle.npz") == cohort_lock["cohort_bundle_sha256"], "cohort_bundle SHA mismatch")
    require(digest(OUT_DIR / "doses_bundle.npz") == doses_lock["doses_bundle_sha256"], "doses_bundle SHA mismatch")
    require(gpu_meta["doses_bundle_sha256"] == doses_lock["doses_bundle_sha256"], "gpu_meta doses SHA mismatch")
    for mk in ("qwen", "olmo2"):
        mm = gpu_meta["models"][mk]
        require(digest(RAW_DIR / mm["transcripts_file"]) == mm["transcripts_sha256"], f"{mk} transcripts SHA mismatch")
        require(digest(RAW_DIR / mm["raw_gpu_file"]) == mm["raw_gpu_sha256"], f"{mk} raw_gpu SHA mismatch")

    raw_bundle = np.load(OUT_DIR / "cohort_bundle.npz")
    bundle = {k: raw_bundle[k] for k in raw_bundle.files}
    raw_doses = np.load(OUT_DIR / "doses_bundle.npz")
    doses_npz = {k: raw_doses[k] for k in raw_doses.files}

    tr_qwen = json.loads((RAW_DIR / "transcripts_qwen.json").read_text(encoding="utf-8"))["transcripts"]
    tr_olmo = json.loads((RAW_DIR / "transcripts_olmo2.json").read_text(encoding="utf-8"))["transcripts"]
    tr_qwen_full = json.loads((RAW_DIR / "transcripts_qwen.json").read_text(encoding="utf-8"))
    tr_olmo_full = json.loads((RAW_DIR / "transcripts_olmo2.json").read_text(encoding="utf-8"))
    fc_qwen = dict(np.load(RAW_DIR / "raw_gpu_qwen.npz"))
    fc_olmo = dict(np.load(RAW_DIR / "raw_gpu_olmo2.npz"))

    cell_id = bundle["B_test__cell_id"]
    cp_Q = bundle["B_test__cremer_pople_Q"]
    s_nb = doses_npz["ring__nb_live"]
    s_ch = doses_npz["chiral_ind__chiral_live"]

    # 2. Evaluate T1 (Qwen ∧ OLMo-2)
    t1_q = _evaluate_t1_recipient("qwen", tr_qwen["t1_locked_ring"], cell_id, cp_Q, s_nb)
    t1_o = _evaluate_t1_recipient("olmo2", tr_olmo["t1_locked_ring"], cell_id, cp_Q, s_nb)
    p_T1 = float(max(t1_q["p_recipient"], t1_o["p_recipient"]))

    # 3. Evaluate T2 Descriptive (4 new ring prompts, both models, UNAVAILABLE at Commit 1b -> p_T2 = 1.0)
    t2_desc: Dict[str, object] = {
        "confirmatory_status": "UNAVAILABLE (0/4 prompts qualified on Qwen and 0/4 on OLMo-2 in Commit-1b screen)",
        "shuffled_prompt_tare_status": "UNAVAILABLE (0/4 T2 prompts qualified; no calibrated prompt offsets to shuffle)",
    }
    for mk, tr_m in (("qwen", tr_qwen), ("olmo2", tr_olmo)):
        t2_desc[mk] = {}
        for pid, prec in tr_m["t2_new_ring_descriptive"].items():
            lead = prec["lead_in"]
            t2_desc[mk][pid] = {
                an: _strip_vecs(_parse_arm(arec, domain="ring", lead_in=lead, require_geometric=True, tag=f"T2:{mk}:{pid}:{an}"))
                for an, arec in prec["arms"].items()
            }

    # 4. Evaluate Locked Qwen Chiral + T3 Descriptive (2/4 qualified -> p_T3 = 1.0)
    ch_locked = _evaluate_qwen_chiral_locked(tr_qwen["locked_chiral_open_3"], s_ch, doses_npz)

    t3_desc: Dict[str, dict] = {}
    for pid, prec in tr_qwen["t3_new_chiral_descriptive"].items():
        lead = prec["lead_in"]
        p_arms = {
            an: _parse_arm(arec, domain="chiral", lead_in=lead, require_geometric=True, tag=f"T3:qwen:{pid}:{an}")
            for an, arec in prec["arms"].items()
        }
        row_t3: Dict[str, object] = {
            "screen_qualified": bool(prec["screen_qualified"]),
            "t_dyn": prec["t_dyn"],
            "shuffled_t": prec["shuffled_t"],
            "arms": {k: _strip_vecs(v) for k, v in p_arms.items()},
        }
        if prec["screen_qualified"]:
            lv = p_arms["tared_live"]
            row_t3["contrasts"] = {
                "vs_amp_matched_untared": exact_discordant_pair_pvalue(lv["both_correct_vec"], p_arms["amp_matched_untared"]["both_correct_vec"]),
                "vs_hist_untared": exact_discordant_pair_pvalue(lv["both_correct_vec"], p_arms["hist_untared"]["both_correct_vec"]),
                "vs_generic_old_tare": exact_discordant_pair_pvalue(lv["both_correct_vec"], p_arms["generic_old_tare"]["both_correct_vec"]),
                "vs_shuffled_prompt_tare": exact_discordant_pair_pvalue(lv["both_correct_vec"], p_arms["shuffled_prompt_tare"]["both_correct_vec"]),
                "vs_e3_mirror_blind": exact_discordant_pair_pvalue(lv["both_correct_vec"], p_arms["tared_e3_mirror_blind"]["both_correct_vec"]),
                "vs_blind_2d": exact_discordant_pair_pvalue(lv["both_correct_vec"], p_arms["tared_blind_2d"]["both_correct_vec"]),
            }
            row_t3["randomization"] = {
                "gpu_vs_cpu_check": _verify_gpu_vs_cpu_reassignment(
                    prec["arms"]["tared_live"],
                    [prec["arms"][f"tared_reassign_{k}"] for k in range(4)],
                    s_ch,
                    tag=f"chiral:t3:{pid}",
                    cell_ids_per_pair=None,
                ),
                "stratified_9999_bc": stratified_transcript_randomization_pvalue(
                    lv["labels"], tag=f"T3:{pid}", strata_per_pair=None, metric="both_correct", n_perm=N_PERM
                ),
            }
            row_t3["mirror_audits"] = {
                mk: _evaluate_mirror_identity(mrec, domain="chiral", lead_in=lead, require_geometric=True)
                for mk, mrec in prec["mirror_arms"].items()
            }
            row_t3["blind_mirror_identity_exact_100"] = bool(
                row_t3["mirror_audits"]["tared_e3_mirror_blind"]["identical_text_frac"] == 1.0
                and row_t3["mirror_audits"]["tared_e3_mirror_blind"]["identical_token_ids_frac"] == 1.0
                and row_t3["mirror_audits"]["tared_blind_2d"]["identical_text_frac"] == 1.0
                and row_t3["mirror_audits"]["tared_blind_2d"]["identical_token_ids_frac"] == 1.0
            )
        t3_desc[pid] = row_t3

    # 5. Secondary OLMo-2 ring_direct_2
    sec_rd = tr_olmo["sec_olmo2_ring_direct_2"]
    sec_rd_parsed = {
        an: _strip_vecs(_parse_arm(arec, domain="ring", lead_in=sec_rd["lead_in"], require_geometric=False, tag=f"sec_rd:{an}"))
        for an, arec in sec_rd["arms"].items()
    }

    # 6. T4 Descriptive 3-Depth Viewpoint Reversal (UNAVAILABLE at Commit 1b -> p_T4 = 1.0)
    y_c = bundle["C_test__y"].astype(np.float64)
    t4_desc = {
        "qwen": _evaluate_t4_descriptive(fc_qwen, tr_qwen_full["t4_meta"], y_c),
        "olmo2": _evaluate_t4_descriptive(fc_olmo, tr_olmo_full["t4_meta"], y_c),
    }

    # 7. T5 Compound Living CLR Switching (T5a ∧ T5b)
    t5_res = _evaluate_t5_compound(
        bundle, doses_lock,
        t1_q["_parsed_t5_phase3"],
        t1_o["_parsed_t5_phase3"],
        ch_locked["_parsed_t5_phase2"],
    )
    p_T5 = float(t5_res["p_t5_compound"])

    # Clean internal parsed caches before serialization
    t1_q_clean = {k: v for k, v in t1_q.items() if not k.startswith("_")}
    t1_o_clean = {k: v for k, v in t1_o.items() if not k.startswith("_")}
    ch_locked_clean = {k: v for k, v in ch_locked.items() if not k.startswith("_")}

    # 8. Fixed Holm-5 Confirmatory Family (m = 5 preserved, alpha = 0.05)
    raw_pvals = {"T1": p_T1, "T2": 1.0, "T3": 1.0, "T4": 1.0, "T5": p_T5}
    holm_pvals = holm_bonferroni(raw_pvals)
    verdicts = {
        "T1": "PASS" if holm_pvals["T1"] < 0.05 else "FAIL",
        "T2": "UNAVAILABLE",
        "T3": "UNAVAILABLE",
        "T4": "UNAVAILABLE",
        "T5": "PASS" if holm_pvals["T5"] < 0.05 else "FAIL",
    }

    summary = {
        "study_id": "M3D-26",
        "run_id": "tare3d01",
        "evidence_tier": "PRELIMINARY / EXPLORATORY",
        "custody": {
            "sources_sha256": digest(HERE / "tare3d_sources.json"),
            "screen_receipt_sha256": digest(OUT_DIR / "tare_screen_receipt.json"),
            "cohort_bundle_sha256": cohort_lock["cohort_bundle_sha256"],
            "cohort_lock_sha256": digest(OUT_DIR / "cohort_lock.json"),
            "doses_bundle_sha256": doses_lock["doses_bundle_sha256"],
            "doses_lock_sha256": digest(OUT_DIR / "doses_lock.json"),
            "gpu_meta_sha256": digest(RAW_DIR / "gpu_meta.json"),
        },
        "holm5": {
            "alpha": 0.05,
            "m": 5,
            "raw_pvals": raw_pvals,
            "holm_pvals": holm_pvals,
            "verdicts": verdicts,
        },
        "T1": {"p_T1": p_T1, "qwen": t1_q_clean, "olmo2": t1_o_clean},
        "T2_descriptive": t2_desc,
        "locked_chiral_open_3_qwen": ch_locked_clean,
        "T3_descriptive": t3_desc,
        "T4_descriptive": t4_desc,
        "T5": t5_res,
        "secondary_olmo2_ring_direct_2": sec_rd_parsed,
        "normalization_audits_pre_run_orientation_blind": doses_lock["normalization_audits"],
        "normalization_audits_post_run_signed": compute_tare3d_molecular_doses(bundle, compute_test_metrics=True)["normalization_audits"],
    }

    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    html_bytes = _build_html_chart(summary).encode("utf-8")
    summary_path = OUT_DIR / "summary.json"
    html_path = OUT_DIR / "comparison.html"
    receipts_path = OUT_DIR / "receipts.sha256"

    if verify_only:
        require(summary_path.exists() and summary_path.read_bytes() == summary_bytes, "Byte-exact summary.json replay mismatch!")
        require(html_path.exists() and html_path.read_bytes() == html_bytes, "Byte-exact comparison.html replay mismatch!")
        # Verify every line of receipts.sha256
        for line in receipts_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_h, rel = line.split("  ", 1)
            act_h = digest(ROOT / rel)
            require(act_h == exp_h, f"Receipt SHA mismatch on {rel}: {act_h} != {exp_h}")
        print("[VERIFY PASS] Byte-exact replay of summary.json, comparison.html, and all receipts.sha256 verified!", flush=True)
        return summary

    summary_path.write_bytes(summary_bytes)
    html_path.write_bytes(html_bytes)

    receipt_files = [
        OUT_DIR / "tare_screen_receipt.json",
        OUT_DIR / "m3d22_superseded_r1_r3_recovered.json.gz",
        OUT_DIR / "m2d_l20_excl.json.gz",
        OUT_DIR / "cohort_bundle.npz",
        OUT_DIR / "cohort_lock.json",
        OUT_DIR / "doses_bundle.npz",
        OUT_DIR / "doses_lock.json",
        RAW_DIR / "gpu_meta.json",
        RAW_DIR / "transcripts_qwen.json",
        RAW_DIR / "transcripts_olmo2.json",
        RAW_DIR / "raw_gpu_qwen.npz",
        RAW_DIR / "raw_gpu_olmo2.npz",
        summary_path,
        html_path,
    ]
    lines = [f"{digest(p)}  {p.relative_to(ROOT).as_posix()}" for p in receipt_files]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote summary.json, comparison.html, and {len(lines)} receipts -> {receipts_path}", flush=True)
    print(json.dumps(summary["holm5"], indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze & verify M3D-26 (tare3d01) GPU results.")
    ap.add_argument("--verify", action="store_true", help="Assert byte-exact deterministic replay against committed outputs")
    args = ap.parse_args()
    run_analysis(verify_only=args.verify)


if __name__ == "__main__":
    main()
