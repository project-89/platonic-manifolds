"""Deterministic standalone analyzer, dose exporter & byte-exact replay verifier for M3D-25 (speak3d01).

Usage:
  1. Export locked doses_bundle.npz for Colab GPU execution (outcome-blind!):
       python -B -m experiments.molecular_3d_reconstructed.speak3d_analyze --export-doses
  2. Analyze completed GPU outputs & write summary.json + receipts.sha256:
       python -B -m experiments.molecular_3d_reconstructed.speak3d_analyze
  3. Byte-exact replay verification under -B -O:
       python -B -O -m experiments.molecular_3d_reconstructed.speak3d_analyze --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adapter import HERE, RESULTS, ROOT, digest, require
from .ring3d_physics import bernoulli_kl_upper_pvalue
from .speak3d_parser import parse_domain_output
from .speak3d_physics import (
    binary_free_gen_pair_scores,
    component_bootstrap_ci,
    component_sign_flip_pvalue,
    compute_all_molecular_doses,
    holm_bonferroni,
)

OUT_DIR = RESULTS / "speak3d01"
RAW_DIR = OUT_DIR / "raw"
BUNDLE_PATH = OUT_DIR / "cohort_bundle.npz"
LOCK_PATH = OUT_DIR / "cohort_lock.json"
DOSES_PATH = OUT_DIR / "doses_bundle.npz"
SUMMARY_PATH = OUT_DIR / "summary.json"
RECEIPTS_PATH = OUT_DIR / "receipts.sha256"

RING_SLOTS = ("rg1", "rg2", "rg3", "rg4", "rg5", "rg6", "rg7", "rg8")
CHIRAL_SLOTS = ("ch1", "ch2", "ch3", "ch4", "ch5", "ch6")
REV_SLOTS = ("ch_rv1", "ch_rv2", "ch_rv3", "ch_rv4", "ch_rv5", "ch_rv6")


def export_doses_bundle() -> Path:
    """Compute calibration-only doses & living-vs-static readouts and seal doses_bundle.npz (ZERO test labels read!)."""
    require(BUNDLE_PATH.exists() and LOCK_PATH.exists(), "Run speak3d_cohort.py before exporting doses")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    require(digest(BUNDLE_PATH) == lock["cohort_bundle_sha256"], "cohort_bundle.npz SHA mismatch vs cohort_lock.json")
    with np.load(BUNDLE_PATH) as zf:
        bundle = {k: zf[k] for k in zf.files if k not in ("B_test__y", "C_test__y")}
    mol = compute_all_molecular_doses(bundle, compute_test_metrics=False)

    arrays: Dict[str, np.ndarray] = {}
    for k, v in mol["ring_doses"].items():
        arrays[f"ring__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in mol["chiral_ind_doses"].items():
        arrays[f"chiral_ind__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in mol["chiral_mir_doses"].items():
        arrays[f"chiral_mir__{k}"] = np.asarray(v, dtype=np.float64)

    np.savez_compressed(DOSES_PATH, **arrays)
    d_sha = digest(DOSES_PATH)
    def _cal_only_living(lv: dict) -> dict:
        return {
            "channels": lv["channels"],
            "cal_channel_variances": lv["cal_channel_variances"],
            "live_cert": lv["live_cert"],
            "arms_cal_state": {
                k: {"weights_simplex": v["weights_simplex"], "x_state": v["x_state"], "lam_eff": v["lam_eff"]}
                for k, v in lv["arms"].items()
            },
        }

    meta = {
        "study_id": "M3D-25",
        "run_id": "speak3d01",
        "outcome_blind": True,
        "cohort_bundle_sha256": lock["cohort_bundle_sha256"],
        "cohort_lock_sha256": digest(LOCK_PATH),
        "doses_bundle_sha256": d_sha,
        "ring_cal_meta": {k: mol["ring_cal_meta"][k] for k in ("slope", "c_rms")},
        "chiral_cal_meta": {k: mol["chiral_cal_meta"][k] for k in ("c_rms", "n_active_dims")},
        "symmetry_checks": mol["symmetry_checks"],
        "ring_living_cal": _cal_only_living(mol["ring_living"]),
        "chiral_living_cal": _cal_only_living(mol["chiral_living"]),
    }
    (OUT_DIR / "doses_lock.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[export] Wrote {DOSES_PATH} (sha={d_sha}) and doses_lock.json", flush=True)
    return DOSES_PATH


# ---------------------------------------------------------------------------
# Scoring Helpers (Forced Choice, Free Gen, Reversed View)
# ---------------------------------------------------------------------------

def score_fc_arm(
    arm_scores: np.ndarray,
    unpatched_scores: np.ndarray,
    n_slots: int,
) -> Dict[str, object]:
    """Compute prior-calibrated per-pair individual (I) and paired (P) accuracy across slots.

    arm_scores shape: (2*N_pairs, 2*n_slots), interleaved [neg_0, pos_0, ...] x [slot0_neg, slot0_pos, ...].
    unpatched_scores shape: (1, 2*n_slots).
    """
    n_mol, n_c = arm_scores.shape
    require(n_mol % 2 == 0 and n_c == 2 * n_slots, f"Unexpected FC shape {arm_scores.shape}")
    n_pairs = n_mol // 2
    cal = arm_scores.astype(np.float64) - unpatched_scores.astype(np.float64)  # prior-calibrated!

    # Margin m(mol, slot) = cal(mol, pos_cont) - cal(mol, neg_cont)
    m = cal[:, 1::2] - cal[:, 0::2]  # (2*N_pairs, n_slots)
    m_neg = m[0::2, :]  # true neg (-1) wants m_neg < 0
    m_pos = m[1::2, :]  # true pos (+1) wants m_pos > 0

    def _credit(x: np.ndarray) -> np.ndarray:
        return np.where(x > 1e-12, 1.0, np.where(x < -1e-12, 0.0, 0.5))

    ind_slot = 0.5 * (_credit(-m_neg) + _credit(m_pos))  # (N_pairs, n_slots)
    pair_slot = _credit(m_pos - m_neg)                   # (N_pairs, n_slots)

    ind_per_pair = ind_slot.mean(axis=1)
    pair_per_pair = pair_slot.mean(axis=1)
    return {
        "ind_per_pair": ind_per_pair,
        "pair_per_pair": pair_per_pair,
        "slot_ind": ind_slot.mean(axis=0),
        "slot_pair": pair_slot.mean(axis=0),
        "mean_signed_margin": float(0.5 * (np.mean(m_pos) - np.mean(m_neg))),
        "ind": float(np.mean(ind_per_pair)),
        "pair": float(np.mean(pair_per_pair)),
    }


def score_fg_arm(
    domain: str,
    lead_in: str,
    texts: Sequence[str],
    *,
    require_geometric: bool,
    n_pairs: int,
) -> Dict[str, object]:
    """Parse all transcripts for a free-gen arm (expanding single-row unpatched to 2*n_pairs)."""
    if len(texts) == 1:
        t_list = list(texts) * (2 * n_pairs)
    else:
        require(len(texts) == 2 * n_pairs, f"Expected {2*n_pairs} texts, got {len(texts)}")
        t_list = list(texts)

    parsed = [parse_domain_output(domain, lead_in, t, require_geometric=require_geometric) for t in t_list]
    neg_labels = [p.label for p in parsed[0::2]]
    pos_labels = [p.label for p in parsed[1::2]]
    scores = binary_free_gen_pair_scores(neg_labels, pos_labels)

    # Also compute secondary lexical endpoint (allowing bare cis/trans or R/S on open prompts)
    neg_lex = [p.lexical_label for p in parsed[0::2]]
    pos_lex = [p.lexical_label for p in parsed[1::2]]
    lex_scores = binary_free_gen_pair_scores(neg_lex, pos_lex)

    # Verify Lean Thm 7 algebraic identity D = A + (1 - P)/2 to machine precision!
    id_err = float(np.max(np.abs(scores["pair_disc"] - (scores["exact_acc"] + 0.5 * (1.0 - scores["parsed_cov"])))))
    require(id_err <= 1e-12, f"Binary pair_disc algebraic identity error: {id_err}")

    identical_partners = float(np.mean([t_list[2 * i] == t_list[2 * i + 1] for i in range(n_pairs)]))
    # Non-gating secondary parser-sensitivity diagnostic (Commit-1a parser remains 100% locked for all primary metrics!)
    sens_spaced_ccw = 0
    sens_trailing_neg = 0
    neg_markers = ("not clockwise", "not counterclockwise", "not counter-clockwise", "not cis", "not trans", "rather than", "instead of")
    for t in t_list:
        tl = t.lower()
        if "counter clockwise" in tl:
            sens_spaced_ccw += 1
        if any(nm in tl for nm in neg_markers):
            sens_trailing_neg += 1
    return {
        "scores": scores,
        "lex_scores": lex_scores,
        "both_correct": float(np.mean(scores["both_correct"])),
        "exact_acc": float(np.mean(scores["exact_acc"])),
        "pair_disc": float(np.mean(scores["pair_disc"])),
        "parsed_rate": float(np.mean(scores["parsed_cov"])),
        "parsed_rate_neg": float(np.mean(scores["neg_parsed"])),
        "parsed_rate_pos": float(np.mean(scores["pos_parsed"])),
        "conflict_rate_neg": float(np.mean(scores["neg_conflict"])),
        "conflict_rate_pos": float(np.mean(scores["pos_conflict"])),
        "incomplete_rate": float(np.mean([1.0 if p.incomplete_truncation else 0.0 for p in parsed])),
        "lex_both_correct": float(np.mean(lex_scores["both_correct"])),
        "lex_exact_acc": float(np.mean(lex_scores["exact_acc"])),
        "lex_pair_disc": float(np.mean(lex_scores["pair_disc"])),
        "identical_partner_frac": identical_partners,
        "parser_sensitivity_flags": {
            "n_spaced_counter_clockwise": int(sens_spaced_ccw),
            "n_trailing_negation_phrases": int(sens_trailing_neg),
        },
        "counts_neg": {k: int(sum(1 for x in neg_labels if x == k)) for k in ("negative", "positive", "none", "conflict")},
        "counts_pos": {k: int(sum(1 for x in pos_labels if x == k)) for k in ("negative", "positive", "none", "conflict")},
    }


def evaluate_free_gen_gate_one_model(
    tag: str,
    arm_res: Dict[str, dict],
    primary_arm: str,
    swap_arm: str,
    null_arms: Sequence[str],
    n_comp: int,
) -> Dict[str, object]:
    """Evaluate all Commit-1b confirmatory checks for one recipient on a free-gen gate."""
    live = arm_res[primary_arm]
    swap = arm_res[swap_arm]
    unp = arm_res["unpatched"]
    reass = [arm_res[f"reassign_{i}"] for i in range(4)]

    reass_bc_mean = np.mean([r["scores"]["both_correct"] for r in reass], axis=0)
    reass_pd_mean = np.mean([r["scores"]["pair_disc"] for r in reass], axis=0)
    max_reass_pd = max(r["pair_disc"] for r in reass)

    # 1. Deterministic hygiene checks
    hygiene = {
        "n_comp_ge_100": bool(n_comp >= 100),
        "parsed_neg_ge_080": bool(live["parsed_rate_neg"] >= 0.80),
        "parsed_pos_ge_080": bool(live["parsed_rate_pos"] >= 0.80),
        "conflict_neg_le_005": bool(live["conflict_rate_neg"] <= 0.05),
        "conflict_pos_le_005": bool(live["conflict_rate_pos"] <= 0.05),
        "swap_pd_lt_050": bool(swap["pair_disc"] < 0.50),
        "live_pd_gt_max_reassign": bool(live["pair_disc"] > max_reass_pd),
    }

    # 2. Component Bernoulli-KL bounds on absolute thresholds
    p_checks: Dict[str, float] = {
        "kl_both_correct_gt_050": bernoulli_kl_upper_pvalue(live["both_correct"], 0.50, n_comp),
        "kl_exact_acc_gt_065": bernoulli_kl_upper_pvalue(live["exact_acc"], 0.65, n_comp),
        "kl_pair_disc_gt_065": bernoulli_kl_upper_pvalue(live["pair_disc"], 0.65, n_comp),
        "perm_vs_reassign_bc": component_sign_flip_pvalue(live["scores"]["both_correct"] - reass_bc_mean, tag=f"{tag}:reass_bc"),
        "perm_vs_reassign_pd": component_sign_flip_pvalue(live["scores"]["pair_disc"] - reass_pd_mean, tag=f"{tag}:reass_pd"),
        "perm_vs_unpatched_bc": component_sign_flip_pvalue(live["scores"]["both_correct"] - unp["scores"]["both_correct"], tag=f"{tag}:unp_bc"),
    }
    for na in null_arms:
        p_checks[f"perm_vs_{na}_bc"] = component_sign_flip_pvalue(
            live["scores"]["both_correct"] - arm_res[na]["scores"]["both_correct"], tag=f"{tag}:{na}_bc"
        )

    # Per-replicate single-realization sign-flip checks (P1-4 diagnostic alongside Commit-1b mean contrast)
    reass_per_rep_bc = [
        component_sign_flip_pvalue(live["scores"]["both_correct"] - reass[i]["scores"]["both_correct"], tag=f"{tag}:reass{i}_bc")
        for i in range(4)
    ]
    reass_per_rep_pd = [
        component_sign_flip_pvalue(live["scores"]["pair_disc"] - reass[i]["scores"]["pair_disc"], tag=f"{tag}:reass{i}_pd")
        for i in range(4)
    ]

    p_raw = 1.0 if not all(hygiene.values()) else float(max(p_checks.values()))

    # Bootstrap 95% CIs on key metrics, dyn - const, and full living-vs-static ladder contrasts
    bc_ci = component_bootstrap_ci(live["scores"]["both_correct"], tag=f"{tag}:bc")
    ex_ci = component_bootstrap_ci(live["scores"]["exact_acc"], tag=f"{tag}:ex")
    pd_ci = component_bootstrap_ci(live["scores"]["pair_disc"], tag=f"{tag}:pd")
    const_key = f"{primary_arm}_const"
    dyn_vs_const_bc = (
        component_bootstrap_ci(live["scores"]["both_correct"] - arm_res[const_key]["scores"]["both_correct"], tag=f"{tag}:dyn_const_bc")
        if const_key in arm_res else None
    )
    living_contrasts_bc: Dict[str, Tuple[float, float, float]] = {}
    if "living_clr" in arm_res:
        for cmp_arm in ("static_uniform", "static_live_lambda_matched", "static_loocv_uniform", "kta_static", "shadow_initial_gradient", primary_arm):
            if cmp_arm in arm_res:
                living_contrasts_bc[f"living_clr_minus_{cmp_arm}"] = component_bootstrap_ci(
                    arm_res["living_clr"]["scores"]["both_correct"] - arm_res[cmp_arm]["scores"]["both_correct"],
                    tag=f"{tag}:clr_vs_{cmp_arm}_bc",
                )

    return {
        "p_raw": p_raw,
        "hygiene": hygiene,
        "p_checks": p_checks,
        "reassignment_per_rep_pvals": {
            "both_correct": reass_per_rep_bc,
            "pair_disc": reass_per_rep_pd,
            "max_bc": float(max(reass_per_rep_bc)),
            "max_pd": float(max(reass_per_rep_pd)),
        },
        "both_correct_ci": bc_ci,
        "exact_acc_ci": ex_ci,
        "pair_disc_ci": pd_ci,
        "dyn_minus_const_bc_ci": dyn_vs_const_bc,
        "living_clr_contrasts_bc_ci": living_contrasts_bc,
    }


def evaluate_fc_gate_one_model(
    tag: str,
    arm_res: Dict[str, dict],
    primary_arm: str,
    swap_arm: str,
    null_arms: Sequence[str],
    *,
    i_thresh: float,
    p_thresh: float,
    min_breadth: int,
    n_comp: int,
) -> Dict[str, object]:
    live = arm_res[primary_arm]
    swap = arm_res[swap_arm]
    reass = [arm_res[f"reassign_{i}"] for i in range(4)]

    reass_i_mean = np.mean([r["ind_per_pair"] for r in reass], axis=0)
    reass_p_mean = np.mean([r["pair_per_pair"] for r in reass], axis=0)
    max_reass_i = max(r["ind"] for r in reass)

    breadth = int(np.sum((live["slot_ind"] > 0.55) & (swap["slot_ind"] < 0.45)))
    hygiene = {
        "n_comp_ge_100": bool(n_comp >= 100),
        "breadth_passed": bool(breadth >= min_breadth),
        "swap_ind_lt_050": bool(swap["ind"] < 0.50),
        "live_ind_gt_max_reassign": bool(live["ind"] > max_reass_i),
    }

    p_checks: Dict[str, float] = {
        "kl_ind": bernoulli_kl_upper_pvalue(live["ind"], i_thresh, n_comp),
        "kl_pair": bernoulli_kl_upper_pvalue(live["pair"], p_thresh, n_comp),
        "perm_vs_reassign_ind": component_sign_flip_pvalue(live["ind_per_pair"] - reass_i_mean, tag=f"{tag}:reass_i"),
        "perm_vs_reassign_pair": component_sign_flip_pvalue(live["pair_per_pair"] - reass_p_mean, tag=f"{tag}:reass_p"),
    }
    for na in null_arms:
        p_checks[f"perm_vs_{na}_ind"] = component_sign_flip_pvalue(
            live["ind_per_pair"] - arm_res[na]["ind_per_pair"], tag=f"{tag}:{na}_i"
        )
        p_checks[f"perm_vs_{na}_pair"] = component_sign_flip_pvalue(
            live["pair_per_pair"] - arm_res[na]["pair_per_pair"], tag=f"{tag}:{na}_p"
        )

    # Per-replicate single-realization sign-flip checks (P1-4 diagnostic)
    reass_per_rep_i = [
        component_sign_flip_pvalue(live["ind_per_pair"] - reass[i]["ind_per_pair"], tag=f"{tag}:reass{i}_i")
        for i in range(4)
    ]
    reass_per_rep_p = [
        component_sign_flip_pvalue(live["pair_per_pair"] - reass[i]["pair_per_pair"], tag=f"{tag}:reass{i}_p")
        for i in range(4)
    ]

    p_raw = 1.0 if not all(hygiene.values()) else float(max(p_checks.values()))
    const_key = f"{primary_arm}_const"
    dyn_vs_const_i = (
        component_bootstrap_ci(live["ind_per_pair"] - arm_res[const_key]["ind_per_pair"], tag=f"{tag}:dyn_const_i")
        if const_key in arm_res else None
    )
    dyn_vs_const_p = (
        component_bootstrap_ci(live["pair_per_pair"] - arm_res[const_key]["pair_per_pair"], tag=f"{tag}:dyn_const_p")
        if const_key in arm_res else None
    )
    living_contrasts_i: Dict[str, Tuple[float, float, float]] = {}
    if "living_clr" in arm_res:
        for cmp_arm in (
            "static_uniform", "static_live_lambda_matched", "static_loocv_uniform",
            "kta_static", "shadow_initial_gradient", "direct_single_channel", primary_arm,
        ):
            if cmp_arm in arm_res:
                living_contrasts_i[f"living_clr_minus_{cmp_arm}"] = component_bootstrap_ci(
                    arm_res["living_clr"]["ind_per_pair"] - arm_res[cmp_arm]["ind_per_pair"],
                    tag=f"{tag}:clr_vs_{cmp_arm}_i",
                )
    return {
        "p_raw": p_raw,
        "breadth": breadth,
        "hygiene": hygiene,
        "p_checks": p_checks,
        "reassignment_per_rep_pvals": {
            "ind": reass_per_rep_i,
            "pair": reass_per_rep_p,
            "max_ind": float(max(reass_per_rep_i)),
            "max_pair": float(max(reass_per_rep_p)),
        },
        "ind_ci": component_bootstrap_ci(live["ind_per_pair"], tag=f"{tag}:ind"),
        "pair_ci": component_bootstrap_ci(live["pair_per_pair"], tag=f"{tag}:pair"),
        "dyn_minus_const_ind_ci": dyn_vs_const_i,
        "dyn_minus_const_pair_ci": dyn_vs_const_p,
        "living_clr_contrasts_ind_ci": living_contrasts_i,
        "slot_ind": [float(x) for x in live["slot_ind"]],
        "swap_slot_ind": [float(x) for x in swap["slot_ind"]],
    }


def analyze_all(*, verify_mode: bool = False) -> dict:
    require(BUNDLE_PATH.exists() and LOCK_PATH.exists(), "Missing cohort_bundle.npz / cohort_lock.json")
    require((RAW_DIR / "gpu_meta.json").exists(), "Missing raw/gpu_meta.json")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    require(digest(BUNDLE_PATH) == lock["cohort_bundle_sha256"], "cohort_bundle.npz SHA mismatch")
    gpu_meta = json.loads((RAW_DIR / "gpu_meta.json").read_text(encoding="utf-8"))
    require(digest(DOSES_PATH) == gpu_meta["doses_bundle_sha256"], "doses_bundle.npz SHA mismatch vs gpu_meta.json")

    bundle = dict(np.load(BUNDLE_PATH))
    mol = compute_all_molecular_doses(bundle, compute_test_metrics=True)
    n_comp_B = int(lock["splits"]["B_test"]["n_comp"])
    n_comp_C = int(lock["splits"]["C_test"]["n_comp"])

    # Load raw GPU FC arrays and transcripts per model (verifying SHA-256 against gpu_meta!)
    raw_fc: Dict[str, Dict[str, np.ndarray]] = {}
    raw_tr: Dict[str, dict] = {}
    for mk in ("qwen", "olmo2"):
        np_p = RAW_DIR / f"raw_gpu_{mk}.npz"
        tr_p = RAW_DIR / f"transcripts_{mk}.json"
        require(digest(np_p) == gpu_meta["models"][mk]["raw_gpu_npz_sha256"], f"SHA mismatch on {np_p}")
        require(digest(tr_p) == gpu_meta["models"][mk]["transcripts_json_sha256"], f"SHA mismatch on {tr_p}")
        raw_fc[mk] = dict(np.load(np_p))
        raw_tr[mk] = json.loads(tr_p.read_text(encoding="utf-8"))

    # Parse ALL free-generation suites & score ALL forced-choice suites
    parsed_fg: Dict[str, Dict[str, Dict[str, dict]]] = {"qwen": {}, "olmo2": {}}
    scored_fc: Dict[str, Dict[str, Dict[str, dict]]] = {"qwen": {}, "olmo2": {}}

    fg_meta_cfg = {
        "ring_open": ("ring", True, n_comp_B),
        "ring_open_unscreened": ("ring", True, n_comp_B),
        "ring_direct": ("ring", False, n_comp_B),
        "ring_direct_unscreened": ("ring", False, n_comp_B),
        "chiral_open_ind": ("chiral", True, n_comp_C),
        "chiral_open_mir": ("chiral", True, n_comp_C),
        "chiral_open_unscreened": ("chiral", True, n_comp_C),
        "chiral_direct_diag": ("chiral", False, n_comp_C),
    }
    for mk in ("qwen", "olmo2"):
        for sname, sdata in raw_tr[mk].items():
            dom, req_geo, n_p = fg_meta_cfg[sname]
            parsed_fg[mk][sname] = {
                arm: score_fg_arm(dom, sdata["lead_in"], adata["texts"], require_geometric=req_geo, n_pairs=n_p)
                for arm, adata in sdata["arms"].items()
            }

        # FC suites
        fc_suites_present = sorted({k.split("__")[0] for k in raw_fc[mk].keys()})
        for sname in fc_suites_present:
            n_slots = len(RING_SLOTS) if sname == "ring_fc" else len(CHIRAL_SLOTS)
            unp_arr = raw_fc[mk][f"{sname}__unpatched__full"]
            arms_present = sorted({
                k.split("__")[1] for k in raw_fc[mk].keys()
                if k.startswith(f"{sname}__") and k.endswith("__full") and k.split("__")[1] != "unpatched"
            })
            scored_fc[mk][sname] = {
                arm: score_fc_arm(raw_fc[mk][f"{sname}__{arm}__full"], unp_arr, n_slots)
                for arm in arms_present
            }

    # --- Evaluate Confirmatory Holm-6 Gates G1..G6 ---
    # G1: Ring Open Semantic Free Gen (BOTH Qwen & OLMo-2)
    g1_q = evaluate_free_gen_gate_one_model("G1_qwen", parsed_fg["qwen"]["ring_open"], "nb_live", "nb_swap", ("blind_2d", "metric_ratio"), n_comp_B)
    g1_o = evaluate_free_gen_gate_one_model("G1_olmo2", parsed_fg["olmo2"]["ring_open"], "nb_live", "nb_swap", ("blind_2d", "metric_ratio"), n_comp_B)
    p_G1 = max(g1_q["p_raw"], g1_o["p_raw"])

    # G2: Ring Direct Free Gen (OLMo-2 ONLY)
    g2_o = evaluate_free_gen_gate_one_model("G2_olmo2", parsed_fg["olmo2"]["ring_direct"], "nb_live", "nb_swap", ("blind_2d", "metric_ratio"), n_comp_B)
    p_G2 = g2_o["p_raw"]

    # G3: Ring Wording-Blind FC (BOTH Qwen & OLMo-2)
    g3_q = evaluate_fc_gate_one_model("G3_qwen", scored_fc["qwen"]["ring_fc"], "nb_live", "nb_swap", ("blind_2d", "metric_ratio"), i_thresh=0.65, p_thresh=0.75, min_breadth=6, n_comp=n_comp_B)
    g3_o = evaluate_fc_gate_one_model("G3_olmo2", scored_fc["olmo2"]["ring_fc"], "nb_live", "nb_swap", ("blind_2d", "metric_ratio"), i_thresh=0.65, p_thresh=0.75, min_breadth=6, n_comp=n_comp_B)
    p_G3 = max(g3_q["p_raw"], g3_o["p_raw"])

    # G4: Chiral Wording-Blind FC (Qwen ONLY) + exact mirror E(3) null audit
    mir_fc_e3 = raw_fc["qwen"]["chiral_fc_mir__e3_mirror_blind__full"]
    mir_fc_e3_diff = float(np.max(np.abs(mir_fc_e3[0::2] - mir_fc_e3[1::2])))
    g4_q = evaluate_fc_gate_one_model("G4_qwen", scored_fc["qwen"]["chiral_fc_ind"], "chiral_live", "chiral_swap", ("blind_2d", "e3_mirror_blind"), i_thresh=0.60, p_thresh=0.65, min_breadth=4, n_comp=n_comp_C)
    g4_q["hygiene"]["exact_mirror_e3_zero_diff"] = bool(mir_fc_e3_diff == 0.0)
    g4_q["exact_mirror_e3_max_diff"] = mir_fc_e3_diff
    p_G4 = 1.0 if mir_fc_e3_diff != 0.0 else g4_q["p_raw"]
    g4_q["p_raw"] = p_G4

    # G5: Chiral Open Semantic Free Gen (Qwen ONLY) + exact mirror identical-transcript audit
    mir_fg_e3_ident = parsed_fg["qwen"]["chiral_open_mir"]["e3_mirror_blind"]["identical_partner_frac"]
    mir_fg_b2d_ident = parsed_fg["qwen"]["chiral_open_mir"]["blind_2d"]["identical_partner_frac"]
    g5_q = evaluate_free_gen_gate_one_model("G5_qwen", parsed_fg["qwen"]["chiral_open_ind"], "chiral_live", "chiral_swap", ("blind_2d", "e3_mirror_blind"), n_comp_C)
    g5_q["hygiene"]["exact_mirror_e3_100pct_identical"] = bool(mir_fg_e3_ident == 1.0)
    g5_q["hygiene"]["exact_mirror_b2d_100pct_identical"] = bool(mir_fg_b2d_ident == 1.0)
    g5_q["exact_mirror_e3_identical_frac"] = mir_fg_e3_ident
    g5_q["exact_mirror_b2d_identical_frac"] = mir_fg_b2d_ident
    p_G5 = 1.0 if (mir_fg_e3_ident != 1.0 or mir_fg_b2d_ident != 1.0) else g5_q["p_raw"]
    g5_q["p_raw"] = p_G5

    # G6: UNAVAILABLE per Commit-1b (0/12 molecule-blind reversal); p_G6 = 1.0 preserved in Holm-6!
    p_G6 = 1.0

    raw_pvals = {"G1": p_G1, "G2": p_G2, "G3": p_G3, "G4": p_G4, "G5": p_G5, "G6": p_G6}
    holm_pvals = holm_bonferroni(raw_pvals)

    # Mechanistic G6 diagnostic on Qwen chiral_rev_away vs chiral_rev_toward
    q_aw_unp = raw_fc["qwen"]["chiral_rev_away__unpatched__full"]
    q_tw_unp = raw_fc["qwen"]["chiral_rev_toward__unpatched__full"]
    q_aw_live = raw_fc["qwen"]["chiral_rev_away__chiral_live__full"]
    q_tw_live = raw_fc["qwen"]["chiral_rev_toward__chiral_live__full"]
    q_aw_m = (q_aw_live[:, 1::2] - q_aw_live[:, 0::2])  # raw CW - CCW
    q_tw_m = (q_tw_live[:, 1::2] - q_tw_live[:, 0::2])
    q_aw_c = q_aw_m - (q_aw_unp[:, 1::2] - q_aw_unp[:, 0::2])  # prior-cal CW - CCW
    q_tw_c = q_tw_m - (q_tw_unp[:, 1::2] - q_tw_unp[:, 0::2])
    y_c_mol = bundle["C_test__y"]  # [-1, +1, -1, +1, ...]
    rev_diag = {
        "away_mean_signed_c": float(np.mean(y_c_mol[:, None] * q_aw_c)),
        "toward_mean_signed_c": float(np.mean(y_c_mol[:, None] * q_tw_c)),
        "strict_raw_reversal_rate": float(np.mean((y_c_mol[:, None] * q_aw_m > 0.0) & (y_c_mol[:, None] * q_tw_m < 0.0))),
        "centered_reversal_rate": float(np.mean((y_c_mol[:, None] * q_aw_c > 0.0) & (y_c_mol[:, None] * q_tw_c < 0.0))),
        "same_sign_rate": float(np.mean((y_c_mol[:, None] * q_aw_c > 0.0) & (y_c_mol[:, None] * q_tw_c > 0.0))),
    }

    def _strip_arrays_fg(mk: str, sn: str, arm: str, d: dict) -> dict:
        out = {k: v for k, v in d.items() if k not in ("scores", "lex_scores")}
        out["both_correct_ci"] = component_bootstrap_ci(d["scores"]["both_correct"], tag=f"fg:{mk}:{sn}:{arm}:bc")
        out["exact_acc_ci"] = component_bootstrap_ci(d["scores"]["exact_acc"], tag=f"fg:{mk}:{sn}:{arm}:ex")
        out["pair_disc_ci"] = component_bootstrap_ci(d["scores"]["pair_disc"], tag=f"fg:{mk}:{sn}:{arm}:pd")
        return out

    def _strip_arrays_fc(mk: str, sn: str, arm: str, d: dict) -> dict:
        return {
            "ind": d["ind"],
            "pair": d["pair"],
            "ind_ci": component_bootstrap_ci(d["ind_per_pair"], tag=f"fc:{mk}:{sn}:{arm}:ind"),
            "pair_ci": component_bootstrap_ci(d["pair_per_pair"], tag=f"fc:{mk}:{sn}:{arm}:pair"),
            "mean_signed_margin": d["mean_signed_margin"],
            "slot_ind": [float(x) for x in d["slot_ind"]],
            "slot_pair": [float(x) for x in d["slot_pair"]],
        }

    summary = {
        "study_id": "M3D-25",
        "run_id": "speak3d01",
        "evidence_tier": "PRELIMINARY / EXPLORATORY",
        "cohort_lock_sha256": digest(LOCK_PATH),
        "doses_bundle_sha256": digest(DOSES_PATH),
        "gpu_meta_sha256": digest(RAW_DIR / "gpu_meta.json"),
        "holm6": {
            g: {
                "p_raw": raw_pvals[g],
                "p_holm": holm_pvals[g],
                "verdict": ("UNAVAILABLE" if g == "G6" else ("PASS" if holm_pvals[g] < 0.05 else "FAIL")),
            }
            for g in ("G1", "G2", "G3", "G4", "G5", "G6")
        },
        "n_holm6_pass": int(sum(1 for g in ("G1", "G2", "G3", "G4", "G5") if holm_pvals[g] < 0.05)),
        "gates_detail": {
            "G1": {"qwen": g1_q, "olmo2": g1_o},
            "G2": {"olmo2": g2_o},
            "G3": {"qwen": g3_q, "olmo2": g3_o},
            "G4": {"qwen": g4_q},
            "G5": {"qwen": g5_q},
            "G6_diagnostic_qwen": rev_diag,
        },
        "free_gen_arms": {
            mk: {sn: {a: _strip_arrays_fg(mk, sn, a, av) for a, av in sv.items()} for sn, sv in mv.items()}
            for mk, mv in parsed_fg.items()
        },
        "forced_choice_arms": {
            mk: {sn: {a: _strip_arrays_fc(mk, sn, a, av) for a, av in sv.items()} for sn, sv in mv.items()}
            for mk, mv in scored_fc.items()
        },
        "molecular_summary": {
            "ring_cal_meta": mol["ring_cal_meta"],
            "chiral_cal_meta": mol["chiral_cal_meta"],
            "symmetry_checks": mol["symmetry_checks"],
            "ring_living": {
                "channels": mol["ring_living"]["channels"],
                "cal_channel_variances": mol["ring_living"]["cal_channel_variances"],
                "live_cert": mol["ring_living"]["live_cert"],
                "disagreement": mol["ring_living"]["disagreement"],
                "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("dose", "pred_test")} for k, v in mol["ring_living"]["arms"].items()},
            },
            "chiral_living": {
                "channels": mol["chiral_living"]["channels"],
                "cal_channel_variances": mol["chiral_living"]["cal_channel_variances"],
                "live_cert": mol["chiral_living"]["live_cert"],
                "disagreement": mol["chiral_living"]["disagreement"],
                "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("dose", "pred_test")} for k, v in mol["chiral_living"]["arms"].items()},
            },
        },
    }

    payload_text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if verify_mode:
        require(SUMMARY_PATH.exists(), "summary.json missing for --verify")
        existing = SUMMARY_PATH.read_text(encoding="utf-8")
        require(existing == payload_text, "Byte-exact replay MISMATCH on summary.json!")
        print("[VERIFY PASS] summary.json reproduced BYTE-EXACTLY under -B -O!", flush=True)
    else:
        SUMMARY_PATH.write_text(payload_text, encoding="utf-8")
        # Write complete SHA-256 receipts manifest
        receipt_files = [
            OUT_DIR / "oracle_screen_receipt.json",
            LOCK_PATH,
            BUNDLE_PATH,
            OUT_DIR / "doses_lock.json",
            DOSES_PATH,
            RAW_DIR / "gpu_meta.json",
            RAW_DIR / "raw_gpu_qwen.npz",
            RAW_DIR / "raw_gpu_olmo2.npz",
            RAW_DIR / "transcripts_qwen.json",
            RAW_DIR / "transcripts_olmo2.json",
            SUMMARY_PATH,
        ]
        lines = [f"{digest(p)}  {p.relative_to(ROOT)}" for p in receipt_files if p.exists()]
        RECEIPTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[DONE] Wrote {SUMMARY_PATH} & {RECEIPTS_PATH} ({len(lines)} receipts)", flush=True)
        print(json.dumps(summary["holm6"], indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-doses", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.export_doses:
        export_doses_bundle()
    else:
        analyze_all(verify_mode=args.verify)


if __name__ == "__main__":
    main()
