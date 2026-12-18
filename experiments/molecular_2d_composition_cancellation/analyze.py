"""Offline deterministic analyzer for M2D-L13A (LLM GPU) and M2D-L13B (Pure-Physics ZeroNN CPU).

Recomputes every summary, whole-pair stratified bootstrap 95% CI, paired difference CI,
synchronized permutation p-value, and pre-registered gate directly from raw .npz arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_composition_cancellation.run_zeronn import ring_metric_full
from experiments.molecular_2d_llm_positions.analyze import (
    BOOT_SEED,
    GROUPS,
    N_BOOT,
    SITES,
    TOL,
    boot_ci,
    credit,
    digest,
    steering_margins_from_lp,
    stratified_bootstrap_indices,
    summarize_margins,
)
from experiments.molecular_2d_llm_positions.prepare import CELLS, GROUPS as PGROUPS

TIER = "PRELIMINARY / EXPLORATORY"


def pair_ind_ass(margins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-pair individual and paired-assignment arrays from [W, P, 2] margins."""
    ind = credit(margins).mean(axis=(0, 2))
    ass = credit(margins.sum(axis=2)).mean(axis=0)
    return ind, ass


def summarize_diff_margins(dm: np.ndarray, group: np.ndarray, ix: np.ndarray) -> dict:
    """Summarize pair-difference margins [W, P] (from Δx = x_0 - x_1)."""
    pair_acc = credit(dm).mean(axis=0)
    return {
        "paired": boot_ci(pair_acc, ix),
        "by_group": {g: float(pair_acc[group == gi].mean()) for gi, g in enumerate(GROUPS)},
    }


def paired_diff_ci(a: np.ndarray, b: np.ndarray, ix: np.ndarray) -> dict:
    return boot_ci(a - b, ix)


def eval_align_gate(
    arm_sum: dict,
    arm_ind: np.ndarray,
    arm_ass: np.ndarray,
    base_ind: np.ndarray,
    base_ass: np.ndarray,
    matched_w_ind: np.ndarray,
    matched_w_ass: np.ndarray,
    desc_ind: np.ndarray,
    desc_ass: np.ndarray,
    swap_sum: dict,
    p_perm_ind: float,
    p_perm_ass: float,
    ix: np.ndarray,
) -> dict:
    """Strict M2D-L13 alignment gate: BOTH ind & ass, all 3 contrasts > 50%, beats base, matched_whitened & desc, swap < 50%, p_perm <= 0.01."""
    d_base_ind = paired_diff_ci(arm_ind, base_ind, ix)
    d_base_ass = paired_diff_ci(arm_ass, base_ass, ix)
    d_mw_ind = paired_diff_ci(arm_ind, matched_w_ind, ix)
    d_mw_ass = paired_diff_ci(arm_ass, matched_w_ass, ix)
    d_desc_ind = paired_diff_ci(arm_ind, desc_ind, ix)
    d_desc_ass = paired_diff_ci(arm_ass, desc_ass, ix)
    checks = {
        "ind_ci_gt_50": bool(arm_sum["individual"]["ci95"][0] > 0.5),
        "ass_ci_gt_50": bool(arm_sum["assigned"]["ci95"][0] > 0.5),
        "all_3_contrasts_ind_gt_50": all(arm_sum["by_group"][g]["individual"] > 0.5 for g in GROUPS),
        "all_3_contrasts_ass_gt_50": all(arm_sum["by_group"][g]["assigned"] > 0.5 for g in GROUPS),
        "beats_baseline_ind": bool(d_base_ind["ci95"][0] > 0.0),
        "beats_baseline_ass": bool(d_base_ass["ci95"][0] > 0.0),
        "beats_matched_whitened_ind": bool(d_mw_ind["ci95"][0] > 0.0),
        "beats_matched_whitened_ass": bool(d_mw_ass["ci95"][0] > 0.0),
        "beats_desc_ind": bool(d_desc_ind["ci95"][0] > 0.0),
        "beats_desc_ass": bool(d_desc_ass["ci95"][0] > 0.0),
        "swap_ind_lt_50": bool(swap_sum["individual"]["mean"] < 0.5),
        "swap_ass_lt_50": bool(swap_sum["assigned"]["mean"] < 0.5),
        "p_perm_ind_le_01": bool(p_perm_ind <= 0.01),
        "p_perm_ass_le_01": bool(p_perm_ass <= 0.01),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "diff_vs_baseline": {"individual": d_base_ind, "assigned": d_base_ass},
        "diff_vs_matched_whitened": {"individual": d_mw_ind, "assigned": d_mw_ass},
        "diff_vs_desc": {"individual": d_desc_ind, "assigned": d_desc_ass},
        "p_perm": {"individual": float(p_perm_ind), "assigned": float(p_perm_ass)},
    }


def eval_steer_gate(
    arm_sum: dict,
    arm_ind: np.ndarray,
    arm_ass: np.ndarray,
    base_ind: np.ndarray,
    base_ass: np.ndarray,
    matched_w_ind: np.ndarray,
    matched_w_ass: np.ndarray,
    shuf_ind: np.ndarray,
    shuf_ass: np.ndarray,
    desc_ind: np.ndarray,
    desc_ass: np.ndarray,
    swap_sum: dict,
    ix: np.ndarray,
    alt_sum: dict | None = None,
) -> dict:
    """Strict M2D-L13 steering gate: BOTH ind & ass, all 3 contrasts > 50%, beats base/matched_whitened/shuf/desc, swap < 50%."""
    d_base_ind = paired_diff_ci(arm_ind, base_ind, ix)
    d_base_ass = paired_diff_ci(arm_ass, base_ass, ix)
    d_mw_ind = paired_diff_ci(arm_ind, matched_w_ind, ix)
    d_mw_ass = paired_diff_ci(arm_ass, matched_w_ass, ix)
    d_shuf_ind = paired_diff_ci(arm_ind, shuf_ind, ix)
    d_shuf_ass = paired_diff_ci(arm_ass, shuf_ass, ix)
    d_desc_ind = paired_diff_ci(arm_ind, desc_ind, ix)
    d_desc_ass = paired_diff_ci(arm_ass, desc_ass, ix)
    checks = {
        "ind_ci_gt_50": bool(arm_sum["individual"]["ci95"][0] > 0.5),
        "ass_ci_gt_50": bool(arm_sum["assigned"]["ci95"][0] > 0.5),
        "all_3_contrasts_ind_gt_50": all(arm_sum["by_group"][g]["individual"] > 0.5 for g in GROUPS),
        "all_3_contrasts_ass_gt_50": all(arm_sum["by_group"][g]["assigned"] > 0.5 for g in GROUPS),
        "beats_baseline_ind": bool(d_base_ind["ci95"][0] > 0.0),
        "beats_baseline_ass": bool(d_base_ass["ci95"][0] > 0.0),
        "beats_matched_whitened_ind": bool(d_mw_ind["ci95"][0] > 0.0),
        "beats_matched_whitened_ass": bool(d_mw_ass["ci95"][0] > 0.0),
        "beats_shuffle_ind": bool(d_shuf_ind["ci95"][0] > 0.0),
        "beats_shuffle_ass": bool(d_shuf_ass["ci95"][0] > 0.0),
        "beats_desc_ind": bool(d_desc_ind["ci95"][0] > 0.0),
        "beats_desc_ass": bool(d_desc_ass["ci95"][0] > 0.0),
        "swap_ind_lt_50": bool(swap_sum["individual"]["mean"] < 0.5),
        "swap_ass_lt_50": bool(swap_sum["assigned"]["mean"] < 0.5),
    }
    if alt_sum is not None:
        checks["alt_ind_gt_50"] = bool(alt_sum["individual"]["mean"] > 0.5)
        checks["alt_ass_gt_50"] = bool(alt_sum["assigned"]["mean"] > 0.5)
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "diff_vs_baseline": {"individual": d_base_ind, "assigned": d_base_ass},
        "diff_vs_matched_whitened": {"individual": d_mw_ind, "assigned": d_mw_ass},
        "diff_vs_shuffle": {"individual": d_shuf_ind, "assigned": d_shuf_ass},
        "diff_vs_desc": {"individual": d_desc_ind, "assigned": d_desc_ass},
    }


def analyze_llm_model(bundle_dir: Path, model_dir: Path) -> dict:
    mol = dict(np.load(bundle_dir / "molecular.npz"))
    group = mol["l9_group"]
    cell = mol["l9_cell"]
    ix = stratified_bootstrap_indices(cell)
    meta = json.loads((model_dir / "run_meta.json").read_bytes())

    # ---- Part A: Alignment ----
    align_out: dict[str, dict] = {}
    with np.load(model_dir / "part_a_align.npz") as za:
        for L in (21, 14, 7):
            pref = f"L{L}__"
            layer_res: dict[str, dict] = {"arms": {}, "diff_upper": {}, "gates": {}}
            ind_cache: dict[str, np.ndarray] = {}
            ass_cache: dict[str, np.ndarray] = {}
            for key in sorted(k for k in za.files if k.startswith(pref)):
                sub = key[len(pref) :]
                if sub.endswith("__null_ind_twice") or sub.endswith("__null_ass_twice"):
                    continue
                arr = za[key]
                if arr.ndim == 2:
                    # Pair-diff upper bound (25, 900)
                    layer_res["diff_upper"][sub] = {
                        "l9_unfamiliar": summarize_diff_margins(arr[:8], group, ix),
                        "example": summarize_diff_margins(arr[8:9], group, ix),
                        "familiar": summarize_diff_margins(arr[9:10], group, ix),
                        "l10_unfamiliar": summarize_diff_margins(arr[10:25], group, ix),
                    }
                    continue
                # Standard single-molecule margins (25, 900, 2)
                s_l9 = summarize_margins(arr[:8], group, ix)
                layer_res["arms"][sub] = {
                    "l9_unfamiliar": s_l9,
                    "example": summarize_margins(arr[8:9], group, ix),
                    "familiar": summarize_margins(arr[9:10], group, ix),
                    "l10_unfamiliar": summarize_margins(arr[10:25], group, ix),
                }
                pi, pa = pair_ind_ass(arr[:8])
                ind_cache[sub] = pi
                ass_cache[sub] = pa

            # Evaluate alignment gates at L21 (primary) and L14 (diag)
            if L in (21, 14):
                base_k = "baseline_full_prose_32d__native"
                mw_k = "matched_full_prose_whitened__native"
                for gate_name, arm_prefix in (
                    ("gate_a1_recipe_subtracted", "recipe_subtracted_prose"),
                    ("gate_a2_pair_diff_l8_960", "pair_diff_l8_960"),
                    ("gate_a2b_stripped_pos_only_3", "stripped_pos_only_3"),
                ):
                    ak = f"{arm_prefix}__native"
                    dk = f"{arm_prefix}__desc__native"
                    sk = f"{arm_prefix}__swap__native"
                    null_i = za[f"{pref}{arm_prefix}__null_ind_twice"].astype(np.float64) / 32.0  # 8*2*2
                    null_a = za[f"{pref}{arm_prefix}__null_ass_twice"].astype(np.float64) / 16.0  # 8*2
                    obs_i = float(ind_cache[ak].mean())
                    obs_a = float(ass_cache[ak].mean())
                    p_i = float((1 + np.sum(null_i.mean(axis=1) >= obs_i - TOL)) / (len(null_i) + 1))
                    p_a = float((1 + np.sum(null_a.mean(axis=1) >= obs_a - TOL)) / (len(null_a) + 1))
                    layer_res["gates"][gate_name] = eval_align_gate(
                        layer_res["arms"][ak]["l9_unfamiliar"],
                        ind_cache[ak],
                        ass_cache[ak],
                        ind_cache[base_k],
                        ass_cache[base_k],
                        ind_cache[mw_k],
                        ass_cache[mw_k],
                        ind_cache[dk],
                        ass_cache[dk],
                        layer_res["arms"][sk]["l9_unfamiliar"],
                        p_i,
                        p_a,
                        ix,
                    )
            align_out[f"L{L}"] = layer_res

    # ---- Part C: Live Causal Steering ----
    steer_out: dict[str, dict] = {}
    pair_sites = np.array([SITES[g] for g in group]).reshape(-1)
    with np.load(model_dir / "part_c_steer.npz") as zc:
        for cut_key, sm in meta["steer_meta"].items():
            unp = zc[f"{cut_key}__unpatched_mean_lp"]
            or3 = zc[f"{cut_key}__oracle_3_mean_lp"]
            mlp = zc[f"{cut_key}__mean_lp"]  # (A, 1800, 9)
            arms = sm["arms"]
            slices = sm["set_slices"]
            cut_res: dict[str, dict] = {"arms": {}, "oracle": {}, "gates": {}}

            # Oracle ceiling on all 3 continuation sets
            or_full = or3[pair_sites]  # (1800, 9)
            for sname, sl in slices.items():
                m_cal = steering_margins_from_lp(or_full, unp, group, tuple(sl), prior_calibrated=True)
                m_raw = steering_margins_from_lp(or_full, unp, group, tuple(sl), prior_calibrated=False)
                cut_res["oracle"][sname] = {
                    "prior_calibrated": summarize_margins(m_cal, group, ix),
                    "raw": summarize_margins(m_raw, group, ix),
                }

            ind_prim: dict[str, np.ndarray] = {}
            ass_prim: dict[str, np.ndarray] = {}
            for ai, aname in enumerate(arms):
                arm_d: dict[str, dict] = {}
                for sname, sl in slices.items():
                    m_cal = steering_margins_from_lp(mlp[ai], unp, group, tuple(sl), prior_calibrated=True)
                    m_raw = steering_margins_from_lp(mlp[ai], unp, group, tuple(sl), prior_calibrated=False)
                    arm_d[sname] = {
                        "prior_calibrated": summarize_margins(m_cal, group, ix),
                        "raw": summarize_margins(m_raw, group, ix),
                    }
                    if sname == "unfamiliar_primary":
                        pi, pa = pair_ind_ass(m_cal)
                        ind_prim[aname] = pi
                        ass_prim[aname] = pa
                cut_res["arms"][aname] = arm_d

            # Evaluate full steering gates on primary cut7
            if cut_key == "cut7":
                for gate_name, arm_prefix, req_alt in (
                    ("gate_c1_recipe_subtracted", "recipe_subtracted_prose", False),
                    ("gate_c2_pair_diff_l8_960", "pair_diff_l8_960", True),
                    ("gate_c2b_stripped_pos_only_3", "stripped_pos_only_3", True),
                ):
                    shuf_keys = [f"{arm_prefix}__shuffle_{i}" for i in range(4)]
                    shuf_ind = np.mean([ind_prim[k] for k in shuf_keys], axis=0)
                    shuf_ass = np.mean([ass_prim[k] for k in shuf_keys], axis=0)
                    cut_res["arms"][f"{arm_prefix}__shuffle_mean"] = {
                        "unfamiliar_primary": {
                            "prior_calibrated": {
                                "individual": boot_ci(shuf_ind, ix),
                                "assigned": boot_ci(shuf_ass, ix),
                            }
                        }
                    }
                    alt_s = cut_res["arms"][arm_prefix]["unfamiliar_alt"]["prior_calibrated"] if req_alt else None
                    cut_res["gates"][gate_name] = eval_steer_gate(
                        cut_res["arms"][arm_prefix]["unfamiliar_primary"]["prior_calibrated"],
                        ind_prim[arm_prefix],
                        ass_prim[arm_prefix],
                        ind_prim["baseline_full_prose_32d"],
                        ass_prim["baseline_full_prose_32d"],
                        ind_prim["matched_full_prose_whitened"],
                        ass_prim["matched_full_prose_whitened"],
                        shuf_ind,
                        shuf_ass,
                        ind_prim[f"{arm_prefix}__desc"],
                        ass_prim[f"{arm_prefix}__desc"],
                        cut_res["arms"][f"{arm_prefix}__swap"]["unfamiliar_primary"]["prior_calibrated"],
                        ix,
                        alt_sum=alt_s,
                    )
            steer_out[cut_key] = cut_res

    return {
        "size": meta["size"],
        "repo": meta["repo"],
        "revision": meta["revision"],
        "parity_checks": meta["parity_checks"],
        "alignment": align_out,
        "steering": steer_out,
        "elapsed_s": meta["elapsed_s"],
    }


def analyze_zeronn(l8_panel: Path, l9_panel: Path, zeronn_dir: Path) -> dict:
    meta = json.loads((zeronn_dir / "run_meta.json").read_bytes())
    l8_pairs = json.loads((l8_panel / "pairs.json").read_bytes())
    l9_pairs = json.loads((l9_panel / "pairs.json").read_bytes())

    l8_test_idx = np.flatnonzero(np.array([p["split"] for p in l8_pairs]) == "test")
    l8_test_group = np.array([PGROUPS.index(l8_pairs[i]["group"]) for i in l8_test_idx], dtype=np.int32)
    l8_test_cell = np.array(
        [CELLS.index((l8_pairs[i]["group"], l8_pairs[i]["element"])) for i in l8_test_idx], dtype=np.int32
    )
    ix_l8 = stratified_bootstrap_indices(l8_test_cell)

    l9_group = np.array([PGROUPS.index(p["group"]) for p in l9_pairs], dtype=np.int32)
    l9_cell = np.array([CELLS.index((p["group"], p["element"])) for p in l9_pairs], dtype=np.int32)
    ix_l9 = stratified_bootstrap_indices(l9_cell)

    # ---- B4-v2 Gate (recomputed strictly offline from archived b4_v2_arrays.npz!) ----
    def _direct_sum(m: np.ndarray) -> dict:
        return {
            "individual_acc": float(credit(m).mean()),
            "paired_acc": float(credit(m.sum(axis=1)).mean()),
            "by_group_paired": {g: float(credit(m[l9_group == gi].sum(axis=1)).mean()) for gi, g in enumerate(GROUPS)},
        }

    with np.load(zeronn_dir / "b4_v2_arrays.npz") as zb4:
        b4 = {
            "morgan_512d_live": ring_metric_full(zb4["q_live"], l9_group),
            "morgan_512d_fixed": ring_metric_full(zb4["q_fixed"], l9_group),
            "topo_256d_live": ring_metric_full(zb4["q_topo_live"], l9_group),
            "topo_256d_fixed": ring_metric_full(zb4["q_topo_fixed"], l9_group),
            "desc_15d_std": ring_metric_full(zb4["q_desc_s"], l9_group),
            "direct_structural_morgan_512d_live": _direct_sum(zb4["direct_margin_morgan_512d_live"]),
            "direct_structural_topo_256d_live": _direct_sum(zb4["direct_margin_topo_256d_live"]),
            "direct_structural_topo_256d_fixed": _direct_sum(zb4["direct_margin_topo_256d_fixed"]),
        }
    b4_gate = {
        "pass": bool(
            b4["topo_256d_live"]["centroid_meta_between"]
            and b4["topo_256d_live"]["pair_meta_between"]
            and b4["direct_structural_topo_256d_live"]["paired_acc"] > 0.90
        ),
        "checks": {
            "centroid_meta_between": bool(b4["topo_256d_live"]["centroid_meta_between"]),
            "pair_meta_between": bool(b4["topo_256d_live"]["pair_meta_between"]),
            "direct_paired_gt_90": bool(b4["direct_structural_topo_256d_live"]["paired_acc"] > 0.90),
        },
        "metrics": b4,
    }

    # ---- B1-v2 Pooled Chemistry A + B ----
    b1_out: dict[str, dict] = {"pooled_chem": {}, "gates": {}}
    with np.load(zeronn_dir / "b1_v2_clause.npz") as zb1:
        modes = [
            "old_svd_bow",
            "cc_fiber_bundle",
            "cc_procrustes_gauge_relax",
            "clause_local_pairwise",
            "clause_local_pairwise_permuted",
            "clause_local_pairwise_abelian",
            "clause_local_pairwise_signed_neg",
            "clause_local_pairwise_permuted_signed_neg",
            "clause_bow_signed_neg",
        ]
        fwd_ind_c, fwd_ass_c, rev_ind_c, rev_ass_c = {}, {}, {}, {}
        for m in modes:
            mf = np.stack([zb1[f"100a_chemistry__{m}__fwd"], zb1[f"100b_chemistry__{m}__fwd"]], axis=0)
            mr = np.stack([zb1[f"100a_chemistry__{m}__rev"], zb1[f"100b_chemistry__{m}__rev"]], axis=0)
            sf = summarize_margins(mf, l8_test_group, ix_l8)
            sr = summarize_margins(mr, l8_test_group, ix_l8)
            san_a = meta["b1_v2_sanity"][f"100a_chemistry__{m}"]
            san_b = meta["b1_v2_sanity"][f"100b_chemistry__{m}"]
            b1_out["pooled_chem"][m] = {
                "forward": sf,
                "reversed": sr,
                "cos_cat_dog_mean": 0.5 * (san_a["cos_cat_dog"] + san_b["cos_cat_dog"]),
                "cos_fig1_fwd_mean": 0.5 * (san_a["cos_fig1_fwd"] + san_b["cos_fig1_fwd"]),
                "cos_fwd_vs_rev_diff_mean": 0.5 * (
                    san_a["cos_fig1_fwd_diff_vs_rev_diff"] + san_b["cos_fig1_fwd_diff_vs_rev_diff"]
                ),
            }
            fwd_ind_c[m], fwd_ass_c[m] = pair_ind_ass(mf)
            rev_ind_c[m], rev_ass_c[m] = pair_ind_ass(mr)

        for gate_name, m, perm_ctrl, signed_bow_ctrl in (
            ("gate_b1_v2_unsupervised_clause_local", "clause_local_pairwise", "clause_local_pairwise_permuted", None),
            (
                "gate_b1_v2_explicit_signed_neg",
                "clause_local_pairwise_signed_neg",
                "clause_local_pairwise_permuted_signed_neg",
                "clause_bow_signed_neg",
            ),
        ):
            rec = b1_out["pooled_chem"][m]
            d_bow_fi = paired_diff_ci(fwd_ind_c[m], fwd_ind_c["old_svd_bow"], ix_l8)
            d_bow_fa = paired_diff_ci(fwd_ass_c[m], fwd_ass_c["old_svd_bow"], ix_l8)
            d_bow_ri = paired_diff_ci(rev_ind_c[m], rev_ind_c["old_svd_bow"], ix_l8)
            d_bow_ra = paired_diff_ci(rev_ass_c[m], rev_ass_c["old_svd_bow"], ix_l8)
            d_perm_fi = paired_diff_ci(fwd_ind_c[m], fwd_ind_c[perm_ctrl], ix_l8)
            d_perm_fa = paired_diff_ci(fwd_ass_c[m], fwd_ass_c[perm_ctrl], ix_l8)
            d_perm_ri = paired_diff_ci(rev_ind_c[m], rev_ind_c[perm_ctrl], ix_l8)
            d_perm_ra = paired_diff_ci(rev_ass_c[m], rev_ass_c[perm_ctrl], ix_l8)
            checks = {
                "non_commutative_cat_dog": bool(rec["cos_cat_dog_mean"] < 0.99),
                "fwd_ind_ci_gt_50": bool(rec["forward"]["individual"]["ci95"][0] > 0.5),
                "fwd_ass_ci_gt_50": bool(rec["forward"]["assigned"]["ci95"][0] > 0.5),
                "rev_ind_ci_gt_50": bool(rec["reversed"]["individual"]["ci95"][0] > 0.5),
                "rev_ass_ci_gt_50": bool(rec["reversed"]["assigned"]["ci95"][0] > 0.5),
                "beats_old_svd_bow_fwd_ind": bool(d_bow_fi["ci95"][0] > 0.0),
                "beats_old_svd_bow_fwd_ass": bool(d_bow_fa["ci95"][0] > 0.0),
                "beats_old_svd_bow_rev_ind": bool(d_bow_ri["ci95"][0] > 0.0),
                "beats_old_svd_bow_rev_ass": bool(d_bow_ra["ci95"][0] > 0.0),
                "beats_matched_permuted_fwd_ind": bool(d_perm_fi["ci95"][0] > 0.0),
                "beats_matched_permuted_fwd_ass": bool(d_perm_fa["ci95"][0] > 0.0),
                "beats_matched_permuted_rev_ind": bool(d_perm_ri["ci95"][0] > 0.0),
                "beats_matched_permuted_rev_ass": bool(d_perm_ra["ci95"][0] > 0.0),
            }
            gate_entry = {
                "pass": all(checks.values()),
                "checks": checks,
                "matched_permuted_control": perm_ctrl,
                "diff_vs_old_svd_bow": {
                    "fwd_ind": d_bow_fi,
                    "fwd_ass": d_bow_fa,
                    "rev_ind": d_bow_ri,
                    "rev_ass": d_bow_ra,
                },
                "diff_vs_matched_permuted": {
                    "fwd_ind": d_perm_fi,
                    "fwd_ass": d_perm_fa,
                    "rev_ind": d_perm_ri,
                    "rev_ass": d_perm_ra,
                },
            }
            if signed_bow_ctrl is not None:
                gate_entry["diff_vs_signed_bow"] = {
                    "fwd_ind": paired_diff_ci(fwd_ind_c[m], fwd_ind_c[signed_bow_ctrl], ix_l8),
                    "fwd_ass": paired_diff_ci(fwd_ass_c[m], fwd_ass_c[signed_bow_ctrl], ix_l8),
                    "rev_ind": paired_diff_ci(rev_ind_c[m], rev_ind_c[signed_bow_ctrl], ix_l8),
                    "rev_ass": paired_diff_ci(rev_ass_c[m], rev_ass_c[signed_bow_ctrl], ix_l8),
                }
            b1_out["gates"][gate_name] = gate_entry

    # ---- B2-v2 Composition-Cancellation Ladder (Pooled Chemistry A+B & 1B) ----
    b2_out: dict[str, dict] = {"pooled_chem": {}, "atlas_1b": {}, "gates": {}}
    with np.load(zeronn_dir / "b2_v2_comp.npz") as zb2:
        # Pool Chemistry A + B for each mode
        mode_ind: dict[str, dict[str, np.ndarray]] = {}
        mode_ass: dict[str, dict[str, np.ndarray]] = {}
        for m in ("old_svd_bow", "cc_fiber_bundle", "cc_procrustes_gauge_relax", "clause_local_pairwise"):
            pref_a = f"100a_chemistry__{m}__"
            pref_b = f"100b_chemistry__{m}__"
            m_res: dict[str, dict] = {"arms": {}, "diff_upper": {}}
            mode_ind[m] = {}
            mode_ass[m] = {}
            for key_a in sorted(k for k in zb2.files if k.startswith(pref_a)):
                sub = key_a[len(pref_a) :]
                if sub.endswith("__null_ind_twice") or sub.endswith("__null_ass_twice"):
                    continue
                arr_a = zb2[key_a]
                arr_b = zb2[pref_b + sub]
                if arr_a.ndim == 2:
                    pooled = np.concatenate([arr_a[:8], arr_b[:8]], axis=0)
                    m_res["diff_upper"][sub] = {
                        "l9_unfamiliar": summarize_diff_margins(pooled, l9_group, ix_l9),
                        "familiar": summarize_diff_margins(np.concatenate([arr_a[9:10], arr_b[9:10]], axis=0), l9_group, ix_l9),
                    }
                    continue
                pooled_l9 = np.concatenate([arr_a[:8], arr_b[:8]], axis=0)
                pooled_fam = np.concatenate([arr_a[9:10], arr_b[9:10]], axis=0)
                pooled_l10 = np.concatenate([arr_a[10:25], arr_b[10:25]], axis=0)
                m_res["arms"][sub] = {
                    "l9_unfamiliar": summarize_margins(pooled_l9, l9_group, ix_l9),
                    "familiar": summarize_margins(pooled_fam, l9_group, ix_l9),
                    "l10_unfamiliar": summarize_margins(pooled_l10, l9_group, ix_l9),
                }
                mode_ind[m][sub], mode_ass[m][sub] = pair_ind_ass(pooled_l9)
            b2_out["pooled_chem"][m] = m_res

        # Synchronized pooled permutation gates for cc_fiber_bundle & cc_procrustes_gauge_relax
        old_base_i = mode_ind["old_svd_bow"]["baseline_full_prose_32d__native"]
        old_base_a = mode_ass["old_svd_bow"]["baseline_full_prose_32d__native"]
        for m in ("cc_fiber_bundle", "cc_procrustes_gauge_relax", "clause_local_pairwise"):
            base_k = "baseline_full_prose_32d__native"
            mw_k = "matched_full_prose_whitened__native"
            for arm_prefix in ("recipe_subtracted_prose", "pair_diff_l8_960"):
                ak = f"{arm_prefix}__native"
                dk = f"{arm_prefix}__desc__native"
                sk = f"{arm_prefix}__swap__native"
                ni_a = zb2[f"100a_chemistry__{m}__{arm_prefix}__null_ind_twice"].astype(np.float64) / 32.0
                ni_b = zb2[f"100b_chemistry__{m}__{arm_prefix}__null_ind_twice"].astype(np.float64) / 32.0
                na_a = zb2[f"100a_chemistry__{m}__{arm_prefix}__null_ass_twice"].astype(np.float64) / 16.0
                na_b = zb2[f"100b_chemistry__{m}__{arm_prefix}__null_ass_twice"].astype(np.float64) / 16.0
                null_i = 0.5 * (ni_a.mean(axis=1) + ni_b.mean(axis=1))
                null_a = 0.5 * (na_a.mean(axis=1) + na_b.mean(axis=1))
                obs_i = float(mode_ind[m][ak].mean())
                obs_a = float(mode_ass[m][ak].mean())
                p_i = float((1 + np.sum(null_i >= obs_i - TOL)) / (len(null_i) + 1))
                p_a = float((1 + np.sum(null_a >= obs_a - TOL)) / (len(null_a) + 1))
                g = eval_align_gate(
                    b2_out["pooled_chem"][m]["arms"][ak]["l9_unfamiliar"],
                    mode_ind[m][ak],
                    mode_ass[m][ak],
                    mode_ind[m][base_k],
                    mode_ass[m][base_k],
                    mode_ind[m][mw_k],
                    mode_ass[m][mw_k],
                    mode_ind[m][dk],
                    mode_ass[m][dk],
                    b2_out["pooled_chem"][m]["arms"][sk]["l9_unfamiliar"],
                    p_i,
                    p_a,
                    ix_l9,
                )
                d_svd_i = paired_diff_ci(mode_ind[m][ak], old_base_i, ix_l9)
                d_svd_a = paired_diff_ci(mode_ass[m][ak], old_base_a, ix_l9)
                g["checks"]["beats_old_svd_ind"] = bool(d_svd_i["ci95"][0] > 0.0)
                g["checks"]["beats_old_svd_ass"] = bool(d_svd_a["ci95"][0] > 0.0)
                g["pass"] = all(g["checks"].values())
                g["diff_vs_old_svd"] = {"individual": d_svd_i, "assigned": d_svd_a}
                b2_out["gates"][f"{m}__{arm_prefix}"] = g

        # 1B Multi-Domain Atlas summary
        pref_1b = "1b_cc_ordered_uv_phase__"
        res_1b: dict[str, dict] = {"arms": {}, "diff_upper": {}, "p_perm": {}}
        for key in sorted(k for k in zb2.files if k.startswith(pref_1b)):
            sub = key[len(pref_1b) :]
            if sub.endswith("__null_ind_twice") or sub.endswith("__null_ass_twice"):
                continue
            arr = zb2[key]
            if arr.ndim == 2:
                res_1b["diff_upper"][sub] = {"l9_unfamiliar": summarize_diff_margins(arr[:8], l9_group, ix_l9)}
            else:
                res_1b["arms"][sub] = {
                    "l9_unfamiliar": summarize_margins(arr[:8], l9_group, ix_l9),
                    "familiar": summarize_margins(arr[9:10], l9_group, ix_l9),
                    "l10_unfamiliar": summarize_margins(arr[10:25], l9_group, ix_l9),
                }
        for arm_prefix in ("recipe_subtracted_prose", "pair_diff_l8_960"):
            ak = f"{arm_prefix}__native"
            ni = zb2[f"{pref_1b}{arm_prefix}__null_ind_twice"].astype(np.float64) / 32.0
            na = zb2[f"{pref_1b}{arm_prefix}__null_ass_twice"].astype(np.float64) / 16.0
            pi_obs, pa_obs = pair_ind_ass(zb2[f"{pref_1b}{ak}"][:8])
            res_1b["p_perm"][arm_prefix] = {
                "individual": float((1 + np.sum(ni.mean(axis=1) >= float(pi_obs.mean()) - TOL)) / (len(ni) + 1)),
                "assigned": float((1 + np.sum(na.mean(axis=1) >= float(pa_obs.mean()) - TOL)) / (len(na) + 1)),
            }
        b2_out["atlas_1b"] = res_1b

    return {
        "b4_v2_ring_metric": b4_gate,
        "b1_v2_clause_gauge": b1_out,
        "b2_v2_composition": b2_out,
        "relax_diagnostics": meta["relax_diagnostics"],
        "elapsed_s": meta["elapsed_s"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("l8_panel", type=Path)
    ap.add_argument("l9_panel", type=Path)
    ap.add_argument("llm_raw_dir", type=Path)
    ap.add_argument("zeronn_raw_dir", type=Path)
    ap.add_argument("out_json", type=Path)
    args = ap.parse_args()

    llm_models = {}
    for sz in ("1.5", "7"):
        mdir = args.llm_raw_dir / f"qwen_{sz}"
        if mdir.exists():
            llm_models[f"qwen_{sz}"] = analyze_llm_model(args.bundle_dir, mdir)

    zeronn_summary = analyze_zeronn(args.l8_panel, args.l9_panel, args.zeronn_raw_dir)

    summary = {
        "tier": TIER,
        "experiment": "M2D-L13",
        "llm_models": llm_models,
        "zeronn": zeronn_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w") as f:
        json.dump(summary, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    print(f"Wrote deterministic summary to {args.out_json} (sha256={digest(args.out_json)})")


if __name__ == "__main__":
    main()
