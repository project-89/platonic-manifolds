"""Deterministic offline confirmatory analysis, 9,999-permutation & structural-component
bootstrap evaluator, Holm-6 gate verifier, and receipt generator for M3D-22 (stereo3d01).

Runs offline from:
  - results/molecular_3d_reconstructed/stereo3d01/cohort_lock.json
  - results/molecular_3d_reconstructed/stereo3d01/cohort_bundle.npz
  - results/molecular_3d_reconstructed/stereo3d01/raw/gpu_meta.json
  - results/molecular_3d_reconstructed/stereo3d01/raw/raw_gpu_qwen.npz
  - results/molecular_3d_reconstructed/stereo3d01/raw/raw_gpu_olmo2.npz

Supports `--verify` for exact byte-for-byte reproducibility verification under `-B -O`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adapter import HERE, RESULTS, ROOT, digest, require
from .stereo3d_cohort import (
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_SOURCES_SHA256,
    MANIFEST_PATH,
    OUT_DIR,
    SOURCES_PATH,
    verify_stereo3d_inputs,
)
from .stereo3d_physics import (
    BURG_ALPHA,
    CHANNEL_NAMES,
    DOSE_GRID_N,
    DOSE_MAX,
    DOSE_MIN,
    DOSE_STEP,
    EVEN3_CHANNELS,
    LAM_RIDGE,
    STATIC_WIDTH,
    build_channel_kernels,
    build_cross_channel_kernels,
    calibrate_and_score_binary,
    combine_channel_kernels,
    fit_burg_resolvent_anchors,
    fit_cc_phalf_and_insert,
    fit_gamma_matched_static,
    fit_static_eigh_and_insert,
    insert_queries_conditional_burg,
    integrate_living_richness_clr,
    predict_kernel_ridge_with_intercept,
)
from .stereo3d_prompts import (
    ALK_FULL_SETS,
    ALK_K0_SETS,
    CHIRAL_SETS,
    RING_SETS,
    SHARED_SETS,
    verify_prompt_integrity,
)
from .stereo3d_view import render_comparison_html

N_BOOT = 9999
N_PERM = 9999
BOOT_SEED = 20261222
PERM_SEED_A = 20261223
PERM_SEED_C = 20261224
SHUF_CAL_SEED = 20261225
HOLM_ALPHA = 0.05
CANCEL_RATE_LIMIT = 0.05

FEAT_KEYS = (
    "Blind_2D_ap",
    "Blind_2D_tt",
    "Blind_2D_ph",
    "Blind_2D_mo",
    "R3D_EffRes",
    "Spec3D_BurgHeat",
    "Shape3D_Fold",
    "Chiral3D_Clifford",
    "Rg_only",
    "R3_shell3_only",
    "local_angle_ceiling",
    "desc_15d",
)


def _extract_split(npz: Any, prefix: str) -> Dict[str, np.ndarray]:
    return {k: np.asarray(npz[f"{prefix}__{k}"]) for k in FEAT_KEYS}


def _concat_splits(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in FEAT_KEYS}


def _slice_split(d: Dict[str, np.ndarray], start: int, end: int) -> Dict[str, np.ndarray]:
    return {k: v[start:end] for k, v in d.items()}


def _make_cluster_boot_weights(groups: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Build deterministic (n_boot, G) cluster-bootstrap weight matrix for structural components."""
    uniq = sorted(set(int(g) for g in groups))
    idx_list = [np.where(groups == g)[0] for g in uniq]
    sizes = np.array([len(ix) for ix in idx_list], dtype=np.float64)
    G = len(uniq)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    # Count occurrences per row without giant loops via bincount / add.at
    W = np.zeros((n_boot, G), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), G)
    np.add.at(W, (rows, draws.ravel()), 1.0)
    return W, idx_list, sizes


def _cluster_boot_dist(
    per_item: np.ndarray,
    W: np.ndarray,
    idx_list: Sequence[np.ndarray],
    sizes: np.ndarray,
) -> np.ndarray:
    comp_sums = np.array([float(np.sum(per_item[ix])) for ix in idx_list], dtype=np.float64)
    denom = W @ sizes
    return (W @ comp_sums) / np.maximum(denom, 1e-12)


def _boot_p_gt(boot_vals: np.ndarray, margin: float) -> float:
    return float((1 + int(np.sum(boot_vals <= margin))) / (len(boot_vals) + 1))


def _boot_ci95(boot_vals: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(hi)


def _pair_ind_and_ass(s_pos: np.ndarray, s_neg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-pair individual accuracy I_i and paired assignment A_i (0.5 on ties)."""
    c_pos = np.where(s_pos > 0.0, 1.0, np.where(s_pos < 0.0, 0.0, 0.5))
    c_neg = np.where(s_neg < 0.0, 1.0, np.where(s_neg > 0.0, 0.0, 0.5))
    ind_i = 0.5 * (c_pos + c_neg)
    diff = s_pos - s_neg
    ass_i = np.where(diff > 0.0, 1.0, np.where(diff < 0.0, 0.0, 0.5))
    return ind_i, ass_i


def _score_mol_metrics(s_pos: np.ndarray, s_neg: np.ndarray) -> Dict[str, Any]:
    ind_i, ass_i = _pair_ind_and_ass(s_pos, s_neg)
    mse_i = 0.5 * ((s_pos - 1.0) ** 2 + (s_neg + 1.0) ** 2)
    return {
        "ind_acc": float(np.mean(ind_i)),
        "pair_acc": float(np.mean(ass_i)),
        "mse": float(np.mean(mse_i)),
        "ind_per_pair": ind_i,
        "ass_per_pair": ass_i,
        "mse_per_pair": mse_i,
    }


def _sign_only_from_scores(s_pos: np.ndarray, s_neg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw scores strictly to sign_only grid indices (-1 -> 64, 0 -> 128, +1 -> 192)."""
    def _to_idx(s: np.ndarray) -> np.ndarray:
        return np.where(s > 0.0, 192, np.where(s < 0.0, 64, 128)).astype(np.int32)
    return _to_idx(s_pos), _to_idx(s_neg)


def _margin_curves(
    gpu_npz: Any,
    block: str,
    set_id: str,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return prior-subtracted signed margin curves M_full[257], M_fdiv[257], and optional M_suf[257]."""
    p_full = np.asarray(gpu_npz[f"curves__{block}__{set_id}__{mode}__pos__full"], dtype=np.float64)
    n_full = np.asarray(gpu_npz[f"curves__{block}__{set_id}__{mode}__neg__full"], dtype=np.float64)
    p_fdiv = np.asarray(gpu_npz[f"curves__{block}__{set_id}__{mode}__pos__fdiv"], dtype=np.float64)
    n_fdiv = np.asarray(gpu_npz[f"curves__{block}__{set_id}__{mode}__neg__fdiv"], dtype=np.float64)
    m_full = (p_full - p_full[128]) - (n_full - n_full[128])
    m_fdiv = (p_fdiv - p_fdiv[128]) - (n_fdiv - n_fdiv[128])
    suf_p_key = f"curves__{block}__{set_id}__{mode}__pos__suf"
    m_suf = None
    if suf_p_key in gpu_npz:
        p_suf = np.asarray(gpu_npz[suf_p_key], dtype=np.float64)
        n_suf = np.asarray(gpu_npz[f"curves__{block}__{set_id}__{mode}__neg__suf"], dtype=np.float64)
        m_suf = (p_suf - p_suf[128]) - (n_suf - n_suf[128])
    return m_full, m_fdiv, m_suf


def _score_llm_block(
    gpu_npz: Any,
    block: str,
    set_ids: Sequence[str],
    mode: str,
    idx_pos: np.ndarray,
    idx_neg: np.ndarray,
    return_per_pair: bool = False,
) -> Dict[str, Any]:
    """Score (idx_pos, idx_neg) exactly on the 257-level GPU dose-response grid across set_ids."""
    n = len(idx_pos)
    neg_idx_pos = (DOSE_GRID_N - 1) - idx_pos
    neg_idx_neg = (DOSE_GRID_N - 1) - idx_neg

    ind_sum = np.zeros(n, dtype=np.float64)
    ass_sum = np.zeros(n, dtype=np.float64)
    neg_ind_sum = np.zeros(n, dtype=np.float64)
    neg_ass_sum = np.zeros(n, dtype=np.float64)
    fdiv_eff_sum = np.zeros(n, dtype=np.float64)
    fdiv_ind_sum = np.zeros(n, dtype=np.float64)
    suf_ind_sum = np.zeros(n, dtype=np.float64)
    suf_ass_sum = np.zeros(n, dtype=np.float64)
    suf_neg_ind_sum = np.zeros(n, dtype=np.float64)
    has_suf = True
    per_set: Dict[str, dict] = {}
    breadth_pass = 0

    for sid in set_ids:
        m_full, m_fdiv, m_suf = _margin_curves(gpu_npz, block, sid, mode)
        mp, mn = m_full[idx_pos], m_full[idx_neg]
        ind_i, ass_i = _pair_ind_and_ass(mp, mn)

        mp_neg, mn_neg = m_full[neg_idx_pos], m_full[neg_idx_neg]
        nind_i, nass_i = _pair_ind_and_ass(mp_neg, mn_neg)

        fp, fn = m_fdiv[idx_pos], m_fdiv[idx_neg]
        fdiv_eff_i = 0.5 * (fp - fn)
        fdiv_ind_i, _ = _pair_ind_and_ass(fp, fn)

        ind_s = float(np.mean(ind_i))
        nind_s = float(np.mean(nind_i))
        if ind_s > 0.55 and nind_s < 0.45:
            breadth_pass += 1

        set_rec = {
            "ind_acc": ind_s,
            "pair_acc": float(np.mean(ass_i)),
            "neg_ind_acc": nind_s,
            "rev_gain": float(ind_s - nind_s),
            "fdiv_eff": float(np.mean(fdiv_eff_i)),
            "fdiv_ind_acc": float(np.mean(fdiv_ind_i)),
        }
        if m_suf is not None:
            sp, sn = m_suf[idx_pos], m_suf[idx_neg]
            si, sa = _pair_ind_and_ass(sp, sn)
            sni, _ = _pair_ind_and_ass(m_suf[neg_idx_pos], m_suf[neg_idx_neg])
            suf_ind_sum += si
            suf_ass_sum += sa
            suf_neg_ind_sum += sni
            set_rec["suf_ind_acc"] = float(np.mean(si))
            set_rec["suf_pair_acc"] = float(np.mean(sa))
            set_rec["suf_rev_gain"] = float(np.mean(si - sni))
        else:
            has_suf = False

        per_set[sid] = set_rec
        ind_sum += ind_i
        ass_sum += ass_i
        neg_ind_sum += nind_i
        neg_ass_sum += nass_i
        fdiv_eff_sum += fdiv_eff_i
        fdiv_ind_sum += fdiv_ind_i

    k = float(len(set_ids))
    ind_pp = ind_sum / k
    ass_pp = ass_sum / k
    neg_ind_pp = neg_ind_sum / k
    rev_pp = ind_pp - neg_ind_pp
    fdiv_eff_pp = fdiv_eff_sum / k
    fdiv_ind_pp = fdiv_ind_sum / k

    out: Dict[str, Any] = {
        "ind_acc": float(np.mean(ind_pp)),
        "pair_acc": float(np.mean(ass_pp)),
        "neg_ind_acc": float(np.mean(neg_ind_pp)),
        "neg_pair_acc": float(np.mean(neg_ass_sum / k)),
        "rev_gain": float(np.mean(rev_pp)),
        "fdiv_eff": float(np.mean(fdiv_eff_pp)),
        "fdiv_ind_acc": float(np.mean(fdiv_ind_pp)),
        "suf_ind_acc": float(np.mean(suf_ind_sum / k)) if has_suf else None,
        "suf_pair_acc": float(np.mean(suf_ass_sum / k)) if has_suf else None,
        "suf_rev_gain": float(np.mean((suf_ind_sum - suf_neg_ind_sum) / k)) if has_suf else None,
        "breadth_pass": int(breadth_pass),
        "breadth_total": int(len(set_ids)),
        "per_set": per_set,
    }
    if return_per_pair:
        out["_pp"] = {
            "ind": ind_pp,
            "ass": ass_pp,
            "neg_ind": neg_ind_pp,
            "rev": rev_pp,
            "fdiv_eff": fdiv_eff_pp,
        }
    return out


def _score_llm_perm_block(
    gpu_npz: Any,
    block: str,
    set_ids: Sequence[str],
    mode: str,
    perm_idx_pos: np.ndarray,
    perm_idx_neg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized exact scoring of all 9,999 calibration-pair permutations on GPU dose curves."""
    P, N = perm_idx_pos.shape
    ind_acc = np.zeros(P, dtype=np.float64)
    ass_acc = np.zeros(P, dtype=np.float64)
    for sid in set_ids:
        m_full, _, _ = _margin_curves(gpu_npz, block, sid, mode)
        mp = m_full[perm_idx_pos]
        mn = m_full[perm_idx_neg]
        cp = np.where(mp > 0.0, 1.0, np.where(mp < 0.0, 0.0, 0.5))
        cn = np.where(mn < 0.0, 1.0, np.where(mn > 0.0, 0.0, 0.5))
        ind_acc += 0.5 * (cp.mean(axis=1) + cn.mean(axis=1))
        d = mp - mn
        ass_acc += np.where(d > 0.0, 1.0, np.where(d < 0.0, 0.0, 0.5)).mean(axis=1)
    k = float(len(set_ids))
    return ind_acc / k, ass_acc / k


def _score_text_oracle(gpu_npz: Any, block: str, set_ids: Sequence[str]) -> Dict[str, Any]:
    """Compute exact text-only familiar oracle ceiling for a block (full, first-div, and suffix)."""
    per_set = {}
    margins_full = []
    margins_fdiv = []
    margins_suf = []
    ind_accs = []
    for sid in set_ids:
        b_p = float(gpu_npz[f"base__{block}__{sid}__pos__full"][0])
        b_n = float(gpu_npz[f"base__{block}__{sid}__neg__full"][0])
        op_p = float(gpu_npz[f"oracle__{block}__{sid}__pos__pos__full"][0]) - b_p
        op_n = float(gpu_npz[f"oracle__{block}__{sid}__pos__neg__full"][0]) - b_n
        on_p = float(gpu_npz[f"oracle__{block}__{sid}__neg__pos__full"][0]) - b_p
        on_n = float(gpu_npz[f"oracle__{block}__{sid}__neg__neg__full"][0]) - b_n
        m_pos = op_p - op_n
        m_neg = on_p - on_n
        acc = 0.5 * ((1.0 if m_pos > 0 else 0.0) + (1.0 if m_neg < 0 else 0.0))

        bf_p = float(gpu_npz[f"base__{block}__{sid}__pos__fdiv"][0])
        bf_n = float(gpu_npz[f"base__{block}__{sid}__neg__fdiv"][0])
        ofp_p = float(gpu_npz[f"oracle__{block}__{sid}__pos__pos__fdiv"][0]) - bf_p
        ofp_n = float(gpu_npz[f"oracle__{block}__{sid}__pos__neg__fdiv"][0]) - bf_n
        ofn_p = float(gpu_npz[f"oracle__{block}__{sid}__neg__pos__fdiv"][0]) - bf_p
        ofn_n = float(gpu_npz[f"oracle__{block}__{sid}__neg__neg__fdiv"][0]) - bf_n
        fdiv_m = 0.5 * ((ofp_p - ofp_n) - (ofn_p - ofn_n))

        set_rec = {
            "ind_acc": acc,
            "margin_pos": m_pos,
            "margin_neg": m_neg,
            "fdiv_margin": fdiv_m,
        }
        suf_key = f"oracle__{block}__{sid}__pos__pos__suf"
        if suf_key in gpu_npz:
            bs_p = float(gpu_npz[f"base__{block}__{sid}__pos__suf"][0])
            bs_n = float(gpu_npz[f"base__{block}__{sid}__neg__suf"][0])
            osp_p = float(gpu_npz[f"oracle__{block}__{sid}__pos__pos__suf"][0]) - bs_p
            osp_n = float(gpu_npz[f"oracle__{block}__{sid}__pos__neg__suf"][0]) - bs_n
            osn_p = float(gpu_npz[f"oracle__{block}__{sid}__neg__pos__suf"][0]) - bs_p
            osn_n = float(gpu_npz[f"oracle__{block}__{sid}__neg__neg__suf"][0]) - bs_n
            suf_m = 0.5 * ((osp_p - osp_n) - (osn_p - osn_n))
            set_rec["suf_margin"] = suf_m
            margins_suf.append(suf_m)

        per_set[sid] = set_rec
        margins_full.append(0.5 * (m_pos - m_neg))
        margins_fdiv.append(fdiv_m)
        ind_accs.append(acc)
    return {
        "mean_ind_acc": float(np.mean(ind_accs)),
        "mean_signed_margin": float(np.mean(margins_full)),
        "mean_fdiv_margin": float(np.mean(margins_fdiv)),
        "mean_suf_margin": float(np.mean(margins_suf)) if margins_suf else None,
        "per_set": per_set,
    }


def _holm_adjust(raw_p: Dict[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(raw_p.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def _build_direct_feature_matrix(
    anchor: Dict[str, np.ndarray],
    *splits: Dict[str, np.ndarray],
    channels: Sequence[str],
) -> Tuple[np.ndarray, ...]:
    """Concatenate anchor-standardized raw feature channels (equal per-channel mean-square weight)."""
    mats: List[List[np.ndarray]] = [[] for _ in splits]
    for ch in channels:
        if ch == "Blind_2D":
            sub_keys = ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo")
        else:
            sub_keys = (ch,)
        ch_anc_blocks = []
        ch_sp_blocks: List[List[np.ndarray]] = [[] for _ in splits]
        for sk in sub_keys:
            anc_x = anchor[sk].astype(np.float64)
            signed = sk == "Chiral3D_Clifford"
            if signed:
                mu = np.zeros((1, anc_x.shape[1]), dtype=np.float64)
                sd = np.sqrt(np.mean(anc_x * anc_x, axis=0, keepdims=True))
            else:
                mu = anc_x.mean(axis=0, keepdims=True)
                sd = anc_x.std(axis=0, keepdims=True)
            sd = np.where(sd > 1e-12, sd, 1.0)
            ch_anc_blocks.append((anc_x - mu) / sd)
            for i, sp in enumerate(splits):
                ch_sp_blocks[i].append((sp[sk].astype(np.float64) - mu) / sd)
        # Scale each channel block to unit anchor mean-square energy so high-dim bit vectors
        # (4096 AP+TT dims) carry equal variance weight to 3D spectral channels!
        anc_ch = np.hstack(ch_anc_blocks)
        ch_rms = math.sqrt(max(float(np.mean(np.sum(anc_ch * anc_ch, axis=1))), 1e-12))
        for i in range(len(splits)):
            mats[i].append(np.hstack(ch_sp_blocks[i]) / ch_rms)
    return tuple(np.hstack(m) for m in mats)


def run_analysis(
    out_dir: Path = OUT_DIR,
    verify_only: bool = False,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> Dict[str, Any]:
    verify_prompt_integrity()
    _, _ = verify_stereo3d_inputs()

    lock_path = out_dir / "cohort_lock.json"
    bundle_path = out_dir / "cohort_bundle.npz"
    gpu_meta_path = out_dir / "raw/gpu_meta.json"
    qwen_path = out_dir / "raw/raw_gpu_qwen.npz"
    olmo_path = out_dir / "raw/raw_gpu_olmo2.npz"

    for p in (lock_path, bundle_path, gpu_meta_path, qwen_path, olmo_path):
        require(p.exists(), f"Missing required M3D-22 artifact: {p}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    require(
        digest(bundle_path) == lock["cohort_bundle_sha256"],
        "cohort_bundle.npz SHA-256 does not match cohort_lock.json",
    )
    gpu_meta = json.loads(gpu_meta_path.read_text(encoding="utf-8"))
    bundle = np.load(bundle_path)
    gpu_npzs = {"qwen": np.load(qwen_path), "olmo2": np.load(olmo_path)}

    # --- 1. Hard Preflight & Routing Validity Checks ---
    preflight_ok = True
    routing_audit: Dict[str, dict] = {}
    for mkey in ("qwen", "olmo2"):
        mm = gpu_meta["models"][mkey]
        pf = mm["preflight"]
        ok_pf = (
            pf["tile_spread"] <= 1e-6
            and pf["zero_single_err"] == 0.0
            and pf["zero_field_err"] == 0.0
            and pf["pre_colon_causal_err"] == 0.0
            and pf["prefix_vs_post_fdiv_err"] == 0.0
            and mm["max_global_tile_spread"] <= 1e-6
        )
        preflight_ok = preflight_ok and ok_pf

        # Aggregate fallback rates on primary alk_full dyn_post and const_post
        dyn_el = sum(mm["routing"][f"alk_full__{sid}__dyn_post"]["eligible_positions"] for sid in ALK_FULL_SETS)
        dyn_fb = sum(mm["routing"][f"alk_full__{sid}__dyn_post"]["fallback_count"] for sid in ALK_FULL_SETS)
        dyn_rate = dyn_fb / max(dyn_el, 1)
        const_fb = bool(mm["atlas"]["const_post_fallback"])
        routing_audit[mkey] = {
            "preflight_ok": ok_pf,
            "dyn_post_eligible": int(dyn_el),
            "dyn_post_fallbacks": int(dyn_fb),
            "dyn_post_fallback_rate": float(dyn_rate),
            "const_post_norm": float(mm["atlas"]["const_post_norm"]),
            "const_post_fallback": const_fb,
            "dyn_post_valid": bool(dyn_rate <= CANCEL_RATE_LIMIT),
            "const_post_valid": bool(not const_fb),
        }

    # --- 2. Load All Cohort Feature Splits ---
    A_anc = _extract_split(bundle, "A_anchor")
    A_cal_p, A_cal_n = _extract_split(bundle, "A_cal_pos"), _extract_split(bundle, "A_cal_neg")
    A_te_p, A_te_n = _extract_split(bundle, "A_test_pos"), _extract_split(bundle, "A_test_neg")
    A_ind_p, A_ind_n = _extract_split(bundle, "A_test_indep_pos"), _extract_split(bundle, "A_test_indep_neg")
    A_ind_idx = np.asarray(bundle["A_test_indep__idx"], dtype=np.int64)
    B_te_p, B_te_n = _extract_split(bundle, "B_test_pos"), _extract_split(bundle, "B_test_neg")

    A_cal_groups = np.asarray(bundle["A_cal__groups"], dtype=np.int64)
    A_te_groups = np.asarray(bundle["A_test__groups"], dtype=np.int64)
    B_te_groups = np.asarray(bundle["B_test__groups"], dtype=np.int64)
    B_ring_size = np.asarray(bundle["B_test__ring_size"], dtype=np.int32)
    B_ring_dist = np.asarray(bundle["B_test__ring_dist"], dtype=np.int32)

    n_cal_A = len(A_cal_groups)
    n_te_A = len(A_te_groups)
    n_ind_A = len(A_ind_idx)
    n_te_B = len(B_te_groups)

    # Hard Blind_2D exact 0.0 verification across A & B
    max_b2d_diff = 0.0
    for sp_p, sp_n in ((A_cal_p, A_cal_n), (A_te_p, A_te_n), (B_te_p, B_te_n)):
        for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo"):
            max_b2d_diff = max(max_b2d_diff, float(np.max(np.abs(sp_p[bk].astype(np.float64) - sp_n[bk].astype(np.float64)))))
    blind2d_exact_zero = max_b2d_diff <= 1e-12

    # Build combined query pool for Cohort A anchor bath so anchor normalization is 100% unified
    # Order: [A_cal_p, A_cal_n, A_te_p, A_te_n, A_ind_p, A_ind_n, B_te_p, B_te_n]
    slices_A: Dict[str, Tuple[int, int]] = {}
    parts_A = [
        ("A_cal_p", A_cal_p), ("A_cal_n", A_cal_n),
        ("A_te_p", A_te_p), ("A_te_n", A_te_n),
        ("A_ind_p", A_ind_p), ("A_ind_n", A_ind_n),
        ("B_te_p", B_te_p), ("B_te_n", B_te_n),
    ]
    cur = 0
    for name, sp in parts_A:
        sz = sp["Rg_only"].shape[0]
        slices_A[name] = (cur, cur + sz)
        cur += sz
    Q_all_A = {k: np.concatenate([sp[k] for _, sp in parts_A], axis=0) for k in FEAT_KEYS}

    def _split_Z(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        zp = Z[slices_A["A_cal_p"][0] : slices_A["A_cal_p"][1]]
        zn = Z[slices_A["A_cal_n"][0] : slices_A["A_cal_n"][1]]
        qs = {
            "A_test": (
                Z[slices_A["A_te_p"][0] : slices_A["A_te_p"][1]],
                Z[slices_A["A_te_n"][0] : slices_A["A_te_n"][1]],
            ),
            "A_test_indep": (
                Z[slices_A["A_ind_p"][0] : slices_A["A_ind_p"][1]],
                Z[slices_A["A_ind_n"][0] : slices_A["A_ind_n"][1]],
            ),
            "B_test": (
                Z[slices_A["B_te_p"][0] : slices_A["B_te_p"][1]],
                Z[slices_A["B_te_n"][0] : slices_A["B_te_n"][1]],
            ),
        }
        return zp, zn, qs

    K_aa_A, K_qa_A = build_channel_kernels(A_anc, Q_all_A)
    w_even3 = {c: (1.0 / 3.0 if c in EVEN3_CHANNELS else 0.0) for c in CHANNEL_NAMES}
    K_aa_even3 = combine_channel_kernels(K_aa_A, w_even3)
    K_qa_even3 = combine_channel_kernels(K_qa_A, w_even3)

    # Shared calibration-pair Rademacher sign-flip matrix for Cohort A
    rng_pA = np.random.default_rng(PERM_SEED_A)
    perm_signs_A = rng_pA.choice(np.array([-1.0, 1.0]), size=(n_perm, n_cal_A))

    # --- 3. Fit Gate G6 Living Richness Cavity (5 channels, grouped deleted-component PRESS + Burg richness) ---
    A_cal_2n = _concat_splits(A_cal_p, A_cal_n)
    A_te_2n = _concat_splits(A_te_p, A_te_n)
    B_te_2n = _concat_splits(B_te_p, B_te_n)
    y_cal_2n = np.concatenate([np.ones(n_cal_A), -np.ones(n_cal_A)])
    y_teA_2n = np.concatenate([np.ones(n_te_A), -np.ones(n_te_A)])
    y_teB_2n = np.concatenate([np.ones(n_te_B), -np.ones(n_te_B)])
    groups_cal_2n = np.concatenate([A_cal_groups, A_cal_groups])

    K_cal_dict = build_cross_channel_kernels(A_anc, A_cal_2n, A_cal_2n, symmetrize=True)
    K_teA_dict = build_cross_channel_kernels(A_anc, A_te_2n, A_cal_2n, symmetrize=False)
    K_teB_dict = build_cross_channel_kernels(A_anc, B_te_2n, A_cal_2n, symmetrize=False)
    K_cal_list = [K_cal_dict[c] for c in CHANNEL_NAMES]
    K_teA_list = [K_teA_dict[c] for c in CHANNEL_NAMES]
    K_teB_list = [K_teB_dict[c] for c in CHANNEL_NAMES]

    living_traj = integrate_living_richness_clr(
        K_cal_list, y_cal_2n, groups_cal_2n, lam=LAM_RIDGE, shadow_mode=False, refine=True
    )
    shadow_traj = integrate_living_richness_clr(
        K_cal_list, y_cal_2n, groups_cal_2n, lam=LAM_RIDGE, shadow_mode=True, refine=True
    )
    # Shuffled-calibration control (flip pair signs randomly with fixed seed)
    rng_sh = np.random.default_rng(SHUF_CAL_SEED)
    shuf_s = rng_sh.choice(np.array([-1.0, 1.0]), size=n_cal_A)
    y_cal_shuf = np.concatenate([shuf_s, -shuf_s])
    shuf_traj = integrate_living_richness_clr(
        K_cal_list, y_cal_shuf, groups_cal_2n, lam=LAM_RIDGE, shadow_mode=False, refine=True
    )

    p_unif5 = [0.2] * 5
    p_even3 = [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
    K_unif5_cal = sum(0.2 * K_cal_list[c] for c in range(5))
    lam_gamma = fit_gamma_matched_static(K_unif5_cal, y_cal_2n, groups_cal_2n)

    def _eval_krr_comparator(p_vec: Sequence[float], lam_v: float, y_tr: np.ndarray = y_cal_2n) -> Dict[str, Any]:
        yhat_A, _, _ = predict_kernel_ridge_with_intercept(K_cal_list, K_teA_list, p_vec, y_tr, lam=lam_v)
        yhat_B, _, _ = predict_kernel_ridge_with_intercept(K_cal_list, K_teB_list, p_vec, y_tr, lam=lam_v)
        sp_A, sn_A = yhat_A[:n_te_A], yhat_A[n_te_A:]
        sp_B, sn_B = yhat_B[:n_te_B], yhat_B[n_te_B:]
        mA = _score_mol_metrics(sp_A, sn_A)
        mB = _score_mol_metrics(sp_B, sn_B)
        return {
            "weights": [float(x) for x in p_vec],
            "lam": float(lam_v),
            "mse_A": mA["mse"],
            "ind_acc_A": mA["ind_acc"],
            "pair_acc_A": mA["pair_acc"],
            "mse_B": mB["mse"],
            "ind_acc_B": mB["ind_acc"],
            "pair_acc_B": mB["pair_acc"],
            "_mse_pp_A": mA["mse_per_pair"],
            "_mse_pp_B": mB["mse_per_pair"],
        }

    g6_comps = {
        "living_richness_all5": _eval_krr_comparator(living_traj["p_end"], LAM_RIDGE),
        "static_unif_all5": _eval_krr_comparator(p_unif5, LAM_RIDGE),
        "static_unif_even3": _eval_krr_comparator(p_even3, LAM_RIDGE),
        "static_gamma_matched": _eval_krr_comparator(p_unif5, lam_gamma),
        "shadow_initial_gradient": _eval_krr_comparator(shadow_traj["p_end"], LAM_RIDGE),
        "living_shuffled_cal": _eval_krr_comparator(shuf_traj["p_end"], LAM_RIDGE, y_tr=y_cal_shuf),
    }

    # --- 4. Fit All Cohort A Spectral, Living & Simple Control Arms for Steering ---
    arm_diag: Dict[str, dict] = {}
    arm_calibrated: Dict[str, dict] = {}

    # 4a. Primary arm: burg_resolvent_even3 (with full 9,999 permutations!)
    anc_burg_even3 = fit_burg_resolvent_anchors(K_aa_even3, alpha=BURG_ALPHA)
    Z_burg_even3, ins_diag_even3 = insert_queries_conditional_burg(K_qa_even3, anc_burg_even3)
    require(
        ins_diag_even3["max_schur_err"] <= 1e-11 and ins_diag_even3["min_schur"] > 0.0,
        f"Conditional Burg insertion Schur invariant failed: {ins_diag_even3}",
    )
    arm_diag["burg_resolvent_even3"] = {
        "tau": anc_burg_even3["tau"],
        "pr": anc_burg_even3["pr"],
        "min_sigma": anc_burg_even3["min_sigma"],
        "cond2": anc_burg_even3["cond2"],
        "anchor_drift": 0.0,
        **ins_diag_even3,
    }
    zp, zn, qs = _split_Z(Z_burg_even3)
    arm_calibrated["burg_resolvent_even3"] = calibrate_and_score_binary(
        zp, zn, A_cal_groups, qs, lam=LAM_RIDGE, perm_signs=perm_signs_A
    )

    # 4b. sign_only ablation strictly from burg_resolvent_even3 scores
    sign_q = {}
    for qname, qd in arm_calibrated["burg_resolvent_even3"]["queries"].items():
        ip, in_ = _sign_only_from_scores(qd["s_pos"], qd["s_neg"])
        sign_q[qname] = {
            "s_pos": np.sign(qd["s_pos"]),
            "s_neg": np.sign(qd["s_neg"]),
            "idx_pos": ip,
            "idx_neg": in_,
        }
    arm_calibrated["sign_only"] = {"zero_signal": False, "queries": sign_q}

    # 4c. cc_phalf_even3
    Z_cc, cc_diag = fit_cc_phalf_and_insert(K_aa_even3, K_qa_even3)
    arm_diag["cc_phalf_even3"] = cc_diag
    zp, zn, qs = _split_Z(Z_cc)
    arm_calibrated["cc_phalf_even3"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # 4d. static_eigh_even3 (enforce Hard Invalidation #4 rank adequacy!)
    Z_se, se_diag = fit_static_eigh_and_insert(K_aa_even3, K_qa_even3, width=STATIC_WIDTH)
    se_diag["rank_ok"] = bool(
        se_diag["width"] == min(STATIC_WIDTH, K_aa_even3.shape[0]) and se_diag["min_top_eval"] > 1e-12
    )
    require(se_diag["rank_ok"], f"Hard Invalidation #4: static_eigh_even3 inadequate rank: {se_diag}")
    arm_diag["static_eigh_even3"] = se_diag
    zp, zn, qs = _split_Z(Z_se)
    arm_calibrated["static_eigh_even3"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # 4e. living_richness_all5 (embedded through zero-drift Burg anchor bath with learned p_end!)
    w_liv = {c: float(w) for c, w in zip(CHANNEL_NAMES, living_traj["p_end"])}
    K_aa_liv = combine_channel_kernels(K_aa_A, w_liv)
    K_qa_liv = combine_channel_kernels(K_qa_A, w_liv)
    anc_liv = fit_burg_resolvent_anchors(K_aa_liv, alpha=BURG_ALPHA)
    Z_liv, ins_liv = insert_queries_conditional_burg(K_qa_liv, anc_liv)
    arm_diag["living_richness_all5"] = {"pr": anc_liv["pr"], **ins_liv}
    zp, zn, qs = _split_Z(Z_liv)
    arm_calibrated["living_richness_all5"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # 4f. Direct ridge & simple geometric / exact-null controls
    (Z_dir,) = _build_direct_feature_matrix(A_anc, Q_all_A, channels=CHANNEL_NAMES)
    zp, zn, qs = _split_Z(Z_dir)
    arm_calibrated["direct_ridge_all5"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    for cname in ("Rg_only", "R3_shell3_only", "local_angle_ceiling", "desc_15d"):
        (Zc,) = _build_direct_feature_matrix(A_anc, Q_all_A, channels=(cname,))
        zp, zn, qs = _split_Z(Zc)
        arm_calibrated[cname] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # Exact Blind_2D Burg resolvent negative control
    anc_b2d = fit_burg_resolvent_anchors(K_aa_A["Blind_2D"], alpha=BURG_ALPHA)
    Z_b2d, _ = insert_queries_conditional_burg(K_qa_A["Blind_2D"], anc_b2d)
    zp, zn, qs = _split_Z(Z_b2d)
    arm_calibrated["blind_2d_topo"] = calibrate_and_score_binary(zp, zn, A_cal_groups, qs, lam=LAM_RIDGE)

    # Molecular scores for all Cohort A arms on A_test, A_test_indep, and zero-recal B_test
    mol_A_test: Dict[str, dict] = {}
    mol_A_indep: Dict[str, dict] = {}
    mol_B_test: Dict[str, dict] = {}
    mol_pp_A: Dict[str, dict] = {}
    for arm, cal_res in arm_calibrated.items():
        qA = cal_res["queries"]["A_test"]
        mA = _score_mol_metrics(qA["s_pos"], qA["s_neg"])
        mol_pp_A[arm] = mA
        mol_A_test[arm] = {"ind_acc": mA["ind_acc"], "pair_acc": mA["pair_acc"], "mse": mA["mse"]}

        qI = cal_res["queries"]["A_test_indep"]
        mI = _score_mol_metrics(qI["s_pos"], qI["s_neg"])
        # Matched subset on primary conformers for exact 60-pair sensitivity comparison
        mA_sub = _score_mol_metrics(qA["s_pos"][A_ind_idx], qA["s_neg"][A_ind_idx])
        mol_A_indep[arm] = {
            "ind_acc_indep": mI["ind_acc"],
            "pair_acc_indep": mI["pair_acc"],
            "ind_acc_primary_matched": mA_sub["ind_acc"],
            "pair_acc_primary_matched": mA_sub["pair_acc"],
            "delta_ind": float(mI["ind_acc"] - mA_sub["ind_acc"]),
        }

        qB = cal_res["queries"]["B_test"]
        mB = _score_mol_metrics(qB["s_pos"], qB["s_neg"])
        mol_B_test[arm] = {"ind_acc": mB["ind_acc"], "pair_acc": mB["pair_acc"], "mse": mB["mse"]}

    # --- 5. Score All Arms on Both Frozen 7B Models (Qwen2.5-7B & OLMo-2-1124-7B) ---
    k0_ids = list(ALK_K0_SETS.keys())
    s_all_ids = list(ALK_FULL_SETS.keys())
    s_pref_ids = [k for k in s_all_ids if k != "s8"]  # div_k >= 6 shared-prefix sets
    sh_ids = list(SHARED_SETS.keys())
    rg_ids = list(RING_SETS.keys())
    ch_ids = list(CHIRAL_SETS.keys())

    llm_specs = [
        ("A_k0__branch_single", "alk_k0", k0_ids, "branch_single", "A_test"),
        ("A_full__branch_single", "alk_full", s_all_ids, "branch_single", "A_test"),
        ("A_full__dyn_post", "alk_full", s_all_ids, "dyn_post", "A_test"),
        ("A_full__const_post", "alk_full", s_all_ids, "const_post", "A_test"),
        ("A_full__dyn_with_colon", "alk_full", s_all_ids, "dyn_with_colon", "A_test"),
        ("A_full__const_with_colon", "alk_full", s_all_ids, "const_with_colon", "A_test"),
        ("A_full__dyn_post_prefix_only_all8", "alk_full", s_all_ids, "dyn_post_prefix_only", "A_test"),
        ("A_full__dyn_post_prefix_only_s1_7", "alk_full", s_pref_ids, "dyn_post_prefix_only", "A_test"),
        ("A_full__dyn_post_s1_7", "alk_full", s_pref_ids, "dyn_post", "A_test"),
        ("B_shared__branch_single", "shared", sh_ids, "branch_single", "B_test"),
        ("B_shared__dyn_post", "shared", sh_ids, "dyn_post", "B_test"),
        ("B_shared__const_post", "shared", sh_ids, "const_post", "B_test"),
        ("B_shared__dyn_with_colon", "shared", sh_ids, "dyn_with_colon", "B_test"),
        ("B_shared__const_with_colon", "shared", sh_ids, "const_with_colon", "B_test"),
        ("B_ring__dyn_post", "ring", rg_ids, "dyn_post", "B_test"),
        ("B_ring__const_post", "ring", rg_ids, "const_post", "B_test"),
        ("B_ring__dyn_with_colon", "ring", rg_ids, "dyn_with_colon", "B_test"),
        ("B_ring__const_with_colon", "ring", rg_ids, "const_with_colon", "B_test"),
    ]

    llm_results: Dict[str, Dict[str, Dict[str, Any]]] = {"qwen": {}, "olmo2": {}}
    llm_pp_primary: Dict[str, Dict[str, dict]] = {"qwen": {}, "olmo2": {}}
    oracles: Dict[str, dict] = {}

    for mkey in ("qwen", "olmo2"):
        gnpz = gpu_npzs[mkey]
        oracles[mkey] = {
            "alk_k0": _score_text_oracle(gnpz, "alk_k0", k0_ids),
            "alk_full": _score_text_oracle(gnpz, "alk_full", s_all_ids),
            "shared": _score_text_oracle(gnpz, "shared", sh_ids),
            "chiral": _score_text_oracle(gnpz, "chiral", ch_ids),
        }
        for arm, cal_res in arm_calibrated.items():
            llm_results[mkey][arm] = {}
            is_prim = arm == "burg_resolvent_even3"
            for label, blk, sids, mode, qcohort in llm_specs:
                qd = cal_res["queries"][qcohort]
                res = _score_llm_block(
                    gnpz, blk, sids, mode, qd["idx_pos"], qd["idx_neg"], return_per_pair=is_prim
                )
                if is_prim:
                    llm_pp_primary[mkey][label] = res.pop("_pp")
                llm_results[mkey][arm][label] = res

    # Within-pair query exchange sanity check on primary arm (swapping pos/neg flips I -> 1-I, A -> 1-A)
    exchange_diag = {}
    qd_prim_A = arm_calibrated["burg_resolvent_even3"]["queries"]["A_test"]
    for mkey in ("qwen", "olmo2"):
        ex_res = _score_llm_block(
            gpu_npzs[mkey], "alk_full", s_all_ids, "dyn_post", qd_prim_A["idx_neg"], qd_prim_A["idx_pos"]
        )
        orig = llm_results[mkey]["burg_resolvent_even3"]["A_full__dyn_post"]
        exchange_diag[mkey] = {
            "orig_ind": orig["ind_acc"],
            "exchanged_ind": ex_res["ind_acc"],
            "sum_ind": float(orig["ind_acc"] + ex_res["ind_acc"]),
            "orig_pair": orig["pair_acc"],
            "exchanged_pair": ex_res["pair_acc"],
            "sum_pair": float(orig["pair_acc"] + ex_res["pair_acc"]),
        }

    # Cohort B per-(ring_size, ring_dist) cell breakdown on G5 primary mode
    b_cell_breakdown = {}
    cells = sorted(set((int(rs), int(rd)) for rs, rd in zip(B_ring_size, B_ring_dist)))
    for rs, rd in cells:
        mask = (B_ring_size == rs) & (B_ring_dist == rd)
        ckey = f"r{rs}_d{rd}"
        b_cell_breakdown[ckey] = {
            "n_pairs": int(np.sum(mask)),
            "mol_ind": float(np.mean(_pair_ind_and_ass(
                arm_calibrated["burg_resolvent_even3"]["queries"]["B_test"]["s_pos"][mask],
                arm_calibrated["burg_resolvent_even3"]["queries"]["B_test"]["s_neg"][mask],
            )[0])),
            "qwen_G5_ind": float(np.mean(llm_pp_primary["qwen"]["B_shared__branch_single"]["ind"][mask])),
            "olmo2_G5_ind": float(np.mean(llm_pp_primary["olmo2"]["B_shared__branch_single"]["ind"][mask])),
        }

    # --- 6. Exact Structural-Component Bootstrap (9,999) + 9,999 Calibration Permutations + Holm-6 ---
    W_A, idx_A, sz_A = _make_cluster_boot_weights(A_te_groups, n_boot=n_boot, seed=BOOT_SEED)
    W_B, idx_B, sz_B = _make_cluster_boot_weights(B_te_groups, n_boot=n_boot, seed=BOOT_SEED + 1)

    # G1: Cohort A molecular generalization + 9,999 calibration-pair Rademacher permutations
    # Use un-normalized held-out ridge margin & negative MSE for exact non-saturating finite-sample
    # Rademacher calibration-correspondence testing (plus report sign-only perm_ind & perm_ass!).
    p_A_ind_boot = _boot_p_gt(_cluster_boot_dist(mol_pp_A["burg_resolvent_even3"]["ind_per_pair"], W_A, idx_A, sz_A), 0.55)
    p_A_ass_boot = _boot_p_gt(_cluster_boot_dist(mol_pp_A["burg_resolvent_even3"]["ass_per_pair"], W_A, idx_A, sz_A), 0.65)
    sp_perm_raw, sn_perm_raw = arm_calibrated["burg_resolvent_even3"]["perm_scores_mol_raw"]["A_test"]
    qA_prim = arm_calibrated["burg_resolvent_even3"]["queries"]["A_test"]
    obs_A_ind = mol_A_test["burg_resolvent_even3"]["ind_acc"]
    obs_A_ass = mol_A_test["burg_resolvent_even3"]["pair_acc"]
    obs_A_mse = mol_A_test["burg_resolvent_even3"]["mse"]
    obs_A_margin = float(0.5 * np.mean(qA_prim["s_pos"] - qA_prim["s_neg"]))

    perm_margin_A = 0.5 * np.mean(sp_perm_raw - sn_perm_raw, axis=1)
    perm_mse_A = 0.5 * np.mean((sp_perm_raw - 1.0) ** 2 + (sn_perm_raw + 1.0) ** 2, axis=1)
    p_G1_perm_margin = float((1 + int(np.sum(perm_margin_A >= obs_A_margin))) / (n_perm + 1))
    p_G1_perm_mse = float((1 + int(np.sum(perm_mse_A <= obs_A_mse))) / (n_perm + 1))

    cp_perm = np.where(sp_perm_raw > 0.0, 1.0, np.where(sp_perm_raw < 0.0, 0.0, 0.5))
    cn_perm = np.where(sn_perm_raw < 0.0, 1.0, np.where(sn_perm_raw > 0.0, 0.0, 0.5))
    perm_ind_A = 0.5 * (cp_perm.mean(axis=1) + cn_perm.mean(axis=1))
    d_perm = sp_perm_raw - sn_perm_raw
    perm_ass_A = np.where(d_perm > 0.0, 1.0, np.where(d_perm < 0.0, 0.0, 0.5)).mean(axis=1)
    p_G1_perm_ind = float((1 + int(np.sum(perm_ind_A >= obs_A_ind))) / (n_perm + 1))
    p_G1_perm_ass = float((1 + int(np.sum(perm_ass_A >= obs_A_ass))) / (n_perm + 1))
    # Component-blocked Rademacher sensitivity diagnostic for G1 (blocks sign flips by calibration comp_id)
    uniq_cal_g = sorted(set(int(g) for g in A_cal_groups))
    g_map_cal = {g: idx for idx, g in enumerate(uniq_cal_g)}
    cal_g_idx = np.array([g_map_cal[int(g)] for g in A_cal_groups], dtype=np.int64)
    rng_cb = np.random.default_rng(PERM_SEED_A + 100)
    comp_signs_A = rng_cb.choice(np.array([-1.0, 1.0]), size=(n_perm, len(uniq_cal_g)))
    perm_signs_A_comp = comp_signs_A[:, cal_g_idx]
    zp_pA, zn_pA, qs_pA = _split_Z(Z_burg_even3)
    res_cb = calibrate_and_score_binary(
        zp_pA, zn_pA, A_cal_groups, {"A_test": qs_pA["A_test"]}, lam=LAM_RIDGE, perm_signs=perm_signs_A_comp
    )
    sp_cb, sn_cb = res_cb["perm_scores_mol_raw"]["A_test"]
    p_G1_perm_margin_cb = float((1 + int(np.sum(0.5 * np.mean(sp_cb - sn_cb, axis=1) >= obs_A_margin))) / (n_perm + 1))
    p_G1_perm_mse_cb = float(
        (1 + int(np.sum(0.5 * np.mean((sp_cb - 1.0) ** 2 + (sn_cb + 1.0) ** 2, axis=1) <= obs_A_mse))) / (n_perm + 1)
    )

    g1_det = blind2d_exact_zero
    p_G1_raw = max(p_A_ind_boot, p_A_ass_boot, p_G1_perm_margin, p_G1_perm_mse) if g1_det else 1.0

    # Extra calibration-pair permutation diagnostics on primary LLM gates
    llm_perm_diag: Dict[str, dict] = {}
    pidx_A_p, pidx_A_n = arm_calibrated["burg_resolvent_even3"]["perm_idx"]["A_test"]
    pidx_B_p, pidx_B_n = arm_calibrated["burg_resolvent_even3"]["perm_idx"]["B_test"]
    for mkey in ("qwen", "olmo2"):
        gnpz = gpu_npzs[mkey]
        pi_g2, pa_g2 = _score_llm_perm_block(gnpz, "alk_full", s_all_ids, "branch_single", pidx_A_p, pidx_A_n)
        pi_g3, pa_g3 = _score_llm_perm_block(gnpz, "alk_full", s_all_ids, "dyn_post", pidx_A_p, pidx_A_n)
        pi_g5, pa_g5 = _score_llm_perm_block(gnpz, "shared", sh_ids, "branch_single", pidx_B_p, pidx_B_n)
        llm_perm_diag[mkey] = {
            "G2_full_perm_p_ind": float((1 + int(np.sum(pi_g2 >= llm_results[mkey]["burg_resolvent_even3"]["A_full__branch_single"]["ind_acc"]))) / (n_perm + 1)),
            "G3_dyn_post_perm_p_ind": float((1 + int(np.sum(pi_g3 >= llm_results[mkey]["burg_resolvent_even3"]["A_full__dyn_post"]["ind_acc"]))) / (n_perm + 1)),
            "G5_shared_perm_p_ind": float((1 + int(np.sum(pi_g5 >= llm_results[mkey]["burg_resolvent_even3"]["B_shared__branch_single"]["ind_acc"]))) / (n_perm + 1)),
            "G5_shared_perm_p_pair": float((1 + int(np.sum(pa_g5 >= llm_results[mkey]["burg_resolvent_even3"]["B_shared__branch_single"]["pair_acc"]))) / (n_perm + 1)),
        }

    # G2: Immediate K=0 & branch-aligned s1..8 in BOTH models
    g2_ps = []
    g2_breadth_ok = True
    for mkey in ("qwen", "olmo2"):
        for lbl in ("A_k0__branch_single", "A_full__branch_single"):
            pp = llm_pp_primary[mkey][lbl]
            g2_ps.append(_boot_p_gt(_cluster_boot_dist(pp["ind"], W_A, idx_A, sz_A), 0.55))
            g2_ps.append(_boot_p_gt(_cluster_boot_dist(pp["ass"], W_A, idx_A, sz_A), 0.60))
            g2_ps.append(_boot_p_gt(_cluster_boot_dist(pp["rev"], W_A, idx_A, sz_A), 0.10))
        if llm_results[mkey]["burg_resolvent_even3"]["A_full__branch_single"]["breadth_pass"] < 5:
            g2_breadth_ok = False
    g2_det = preflight_ok and g2_breadth_ok
    p_G2_raw = max(g2_ps) if g2_det else 1.0

    # G3: Wording-blind dyn_post (s1..8, full_mean_lp) + positive first-divergent-token effect in BOTH models
    g3_ps = []
    g3_det = preflight_ok
    for mkey in ("qwen", "olmo2"):
        pp = llm_pp_primary[mkey]["A_full__dyn_post"]
        g3_ps.append(_boot_p_gt(_cluster_boot_dist(pp["ind"], W_A, idx_A, sz_A), 0.55))
        g3_ps.append(_boot_p_gt(_cluster_boot_dist(pp["ass"], W_A, idx_A, sz_A), 0.60))
        g3_ps.append(_boot_p_gt(_cluster_boot_dist(pp["rev"], W_A, idx_A, sz_A), 0.10))
        g3_ps.append(_boot_p_gt(_cluster_boot_dist(pp["fdiv_eff"], W_A, idx_A, sz_A), 0.0))
        if llm_results[mkey]["burg_resolvent_even3"]["A_full__dyn_post"]["breadth_pass"] < 5:
            g3_det = False
        if not routing_audit[mkey]["dyn_post_valid"]:
            g3_det = False
    p_G3_raw = max(g3_ps) if g3_det else 1.0

    # G4: Dynamic routing gain dyn_post - const_post > 0.02 in BOTH models
    g4_ps = []
    g4_gains = {}
    g4_det = preflight_ok
    for mkey in ("qwen", "olmo2"):
        # Need const_post per-pair ind vector (extract cleanly!)
        d_pp = llm_pp_primary[mkey]["A_full__dyn_post"]["ind"]
        c_pp = llm_pp_primary[mkey]["A_full__const_post"]["ind"]
        diff_pp = d_pp - c_pp
        boot_diff = _cluster_boot_dist(diff_pp, W_A, idx_A, sz_A)
        p_m = _boot_p_gt(boot_diff, 0.02)
        g4_ps.append(p_m)
        lo, hi = _boot_ci95(boot_diff)
        g4_gains[mkey] = {"gain": float(np.mean(diff_pp)), "ci95": [lo, hi], "p_gt_002": p_m}
        if not (routing_audit[mkey]["dyn_post_valid"] and routing_audit[mkey]["const_post_valid"]):
            g4_det = False
    p_G4_raw = max(g4_ps) if g4_det else 1.0

    # G5: Zero-recalibration A -> B transfer onto saturated rings (sh1..4, shared stem) in BOTH models
    g5_ps = []
    for mkey in ("qwen", "olmo2"):
        pp = llm_pp_primary[mkey]["B_shared__branch_single"]
        g5_ps.append(_boot_p_gt(_cluster_boot_dist(pp["ind"], W_B, idx_B, sz_B), 0.55))
        g5_ps.append(_boot_p_gt(_cluster_boot_dist(pp["ass"], W_B, idx_B, sz_B), 0.60))
        g5_ps.append(_boot_p_gt(_cluster_boot_dist(pp["rev"], W_B, idx_B, sz_B), 0.10))
    g5_det = preflight_ok
    p_G5_raw = max(g5_ps) if g5_det else 1.0

    # G6: Living richness-regularized channel allocation lowers held-out Cohort A MSE vs all 3 static/shadow comparators
    liv_mse_pp = g6_comps["living_richness_all5"]["_mse_pp_A"]
    g6_contrasts = {}
    g6_ps = []
    for cname in ("static_unif_all5", "static_gamma_matched", "shadow_initial_gradient"):
        diff_mse = g6_comps[cname]["_mse_pp_A"] - liv_mse_pp  # positive => living has LOWER MSE!
        b_dist = _cluster_boot_dist(diff_mse, W_A, idx_A, sz_A)
        p_c = _boot_p_gt(b_dist, 0.0)
        lo, hi = _boot_ci95(b_dist)
        g6_contrasts[cname] = {"mse_reduction": float(np.mean(diff_mse)), "ci95": [lo, hi], "p_lt": p_c}
        g6_ps.append(p_c)
    g6_det = bool(living_traj["certified"]) and bool(shadow_traj["certified"])
    p_G6_raw = max(g6_ps) if g6_det else 1.0

    raw_ps = {
        "G1": p_G1_raw,
        "G2": p_G2_raw,
        "G3": p_G3_raw,
        "G4": p_G4_raw,
        "G5": p_G5_raw,
        "G6": p_G6_raw,
    }
    holm_ps = _holm_adjust(raw_ps)
    det_map = {"G1": g1_det, "G2": g2_det, "G3": g3_det, "G4": g4_det, "G5": g5_det, "G6": g6_det}

    gates = {
        "G1": {
            "claim": "3D molecular geometry generalizes on Cohort A (perm + cluster bootstrap)",
            "det_ok": g1_det,
            "p_raw": p_G1_raw,
            "p_holm": holm_ps["G1"],
            "verdict": "PASS" if (g1_det and holm_ps["G1"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"I={100*obs_A_ind:.1f}% (p={p_A_ind_boot:.4f}), A={100*obs_A_ass:.1f}% (p={p_A_ass_boot:.4f}), "
                f"perm_p(margin/mse)=({p_G1_perm_margin:.4f}/{p_G1_perm_mse:.4f}), Blind2D={max_b2d_diff:.1e}"
            ),
            "components": {
                "p_boot_ind_gt_055": p_A_ind_boot,
                "p_boot_ass_gt_065": p_A_ass_boot,
                "p_perm_margin": p_G1_perm_margin,
                "p_perm_mse": p_G1_perm_mse,
                "p_perm_margin_comp_blocked": p_G1_perm_margin_cb,
                "p_perm_mse_comp_blocked": p_G1_perm_mse_cb,
                "p_perm_ind_diag": p_G1_perm_ind,
                "p_perm_ass_diag": p_G1_perm_ass,
                "max_blind2d_diff": max_b2d_diff,
            },
        },
        "G2": {
            "claim": "Immediate K=0 & branch-aligned s1..8 steering replicates in Qwen & OLMo-2",
            "det_ok": g2_det,
            "p_raw": p_G2_raw,
            "p_holm": holm_ps["G2"],
            "verdict": "PASS" if (g2_det and holm_ps["G2"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Qwen k0/full I={100*llm_results['qwen']['burg_resolvent_even3']['A_k0__branch_single']['ind_acc']:.1f}%/"
                f"{100*llm_results['qwen']['burg_resolvent_even3']['A_full__branch_single']['ind_acc']:.1f}% "
                f"({llm_results['qwen']['burg_resolvent_even3']['A_full__branch_single']['breadth_pass']}/8); "
                f"OLMo2 k0/full I={100*llm_results['olmo2']['burg_resolvent_even3']['A_k0__branch_single']['ind_acc']:.1f}%/"
                f"{100*llm_results['olmo2']['burg_resolvent_even3']['A_full__branch_single']['ind_acc']:.1f}% "
                f"({llm_results['olmo2']['burg_resolvent_even3']['A_full__branch_single']['breadth_pass']}/8)"
            ),
        },
        "G3": {
            "claim": "Wording-blind dyn_post steering (t>=colon+1) + first-div effect in Qwen & OLMo-2",
            "det_ok": g3_det,
            "p_raw": p_G3_raw,
            "p_holm": holm_ps["G3"],
            "verdict": "PASS" if (g3_det and holm_ps["G3"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Qwen I={100*llm_results['qwen']['burg_resolvent_even3']['A_full__dyn_post']['ind_acc']:.1f}%, "
                f"A={100*llm_results['qwen']['burg_resolvent_even3']['A_full__dyn_post']['pair_acc']:.1f}%, "
                f"fdiv={llm_results['qwen']['burg_resolvent_even3']['A_full__dyn_post']['fdiv_eff']:.4f} "
                f"({llm_results['qwen']['burg_resolvent_even3']['A_full__dyn_post']['breadth_pass']}/8); "
                f"OLMo2 I={100*llm_results['olmo2']['burg_resolvent_even3']['A_full__dyn_post']['ind_acc']:.1f}%, "
                f"A={100*llm_results['olmo2']['burg_resolvent_even3']['A_full__dyn_post']['pair_acc']:.1f}%, "
                f"fdiv={llm_results['olmo2']['burg_resolvent_even3']['A_full__dyn_post']['fdiv_eff']:.4f} "
                f"({llm_results['olmo2']['burg_resolvent_even3']['A_full__dyn_post']['breadth_pass']}/8)"
            ),
        },
        "G4": {
            "claim": "Dynamic routing dyn_post beats norm-matched const_post by >2.0 pp in both models",
            "det_ok": g4_det,
            "p_raw": p_G4_raw,
            "p_holm": holm_ps["G4"],
            "verdict": "PASS" if (g4_det and holm_ps["G4"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Qwen gain={100*g4_gains['qwen']['gain']:+.2f} pp (p={g4_gains['qwen']['p_gt_002']:.4f}); "
                f"OLMo2 gain={100*g4_gains['olmo2']['gain']:+.2f} pp (p={g4_gains['olmo2']['p_gt_002']:.4f})"
            ),
            "gains": g4_gains,
        },
        "G5": {
            "claim": "Zero-recalibration cross-motif transfer (Alkene -> Saturated Ring) in Qwen & OLMo-2",
            "det_ok": g5_det,
            "p_raw": p_G5_raw,
            "p_holm": holm_ps["G5"],
            "verdict": "PASS" if (g5_det and holm_ps["G5"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"Qwen I={100*llm_results['qwen']['burg_resolvent_even3']['B_shared__branch_single']['ind_acc']:.1f}%, "
                f"A={100*llm_results['qwen']['burg_resolvent_even3']['B_shared__branch_single']['pair_acc']:.1f}%, "
                f"rev={100*llm_results['qwen']['burg_resolvent_even3']['B_shared__branch_single']['rev_gain']:.1f}%; "
                f"OLMo2 I={100*llm_results['olmo2']['burg_resolvent_even3']['B_shared__branch_single']['ind_acc']:.1f}%, "
                f"A={100*llm_results['olmo2']['burg_resolvent_even3']['B_shared__branch_single']['pair_acc']:.1f}%, "
                f"rev={100*llm_results['olmo2']['burg_resolvent_even3']['B_shared__branch_single']['rev_gain']:.1f}%"
            ),
        },
        "G6": {
            "claim": "Living richness CLR beats static_unif, static_gamma, & shadow on Cohort A held-out MSE",
            "det_ok": g6_det,
            "p_raw": p_G6_raw,
            "p_holm": holm_ps["G6"],
            "verdict": "PASS" if (g6_det and holm_ps["G6"] <= HOLM_ALPHA) else "FAIL",
            "detail": (
                f"MSE living={g6_comps['living_richness_all5']['mse_A']:.5f} vs "
                f"unif={g6_comps['static_unif_all5']['mse_A']:.5f}, "
                f"gamma={g6_comps['static_gamma_matched']['mse_A']:.5f} (lam*={lam_gamma}), "
                f"shadow={g6_comps['shadow_initial_gradient']['mse_A']:.5f}"
            ),
            "contrasts": g6_contrasts,
        },
    }

    # --- 7. Dedicated Secondary Evidence Ledger: Cohort C (Chiral R/S) ---
    C_anc = _extract_split(bundle, "C_anchor")
    C_cal_mp, C_cal_mn = _extract_split(bundle, "C_cal_mir_pos"), _extract_split(bundle, "C_cal_mir_neg")
    C_te_mp, C_te_mn = _extract_split(bundle, "C_test_mir_pos"), _extract_split(bundle, "C_test_mir_neg")
    C_te_ip, C_te_in = _extract_split(bundle, "C_test_ind_pos"), _extract_split(bundle, "C_test_ind_neg")
    C_cal_groups = np.asarray(bundle["C_cal__groups"], dtype=np.int64)
    C_te_groups = np.asarray(bundle["C_test__groups"], dtype=np.int64)

    # Exact symmetry audit on Cohort C mirror test pairs
    c_mir_e3_diff = max(
        float(np.max(np.abs(C_te_mp[c] - C_te_mn[c]))) for c in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold")
    )
    c_mir_odd_res = float(np.max(np.abs(C_te_mp["Chiral3D_Clifford"] + C_te_mn["Chiral3D_Clifford"])))
    c_mir_b2d_diff = max(
        float(np.max(np.abs(C_te_mp[k].astype(np.float64) - C_te_mn[k].astype(np.float64))))
        for k in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo")
    )

    # Raw tau_shift=30.0 (feature index 2*3 = 6 for s_log4, 7 for s_log6, 8 for s_sign) CIP sign alignment!
    # CHIRAL_TAU_SHIFTS = (8.0, 16.0, 30.0, 60.0) -> tau_shift=30.0 is block index 2 -> cols [6, 7, 8]
    raw_cip_mir_pos = C_te_mp["Chiral3D_Clifford"][:, 6]
    raw_cip_mir_neg = C_te_mn["Chiral3D_Clifford"][:, 6]
    raw_cip_ind_pos = C_te_ip["Chiral3D_Clifford"][:, 6]
    raw_cip_ind_neg = C_te_in["Chiral3D_Clifford"][:, 6]
    # Check both sign conventions (absolute alignment max(p, 1-p) and signed alignment calibrated on C_cal_mir!)
    cal_raw_sign = 1.0 if float(np.mean(C_cal_mp["Chiral3D_Clifford"][:, 6] - C_cal_mn["Chiral3D_Clifford"][:, 6])) >= 0 else -1.0
    cip_mir_agree = float(np.mean(cal_raw_sign * raw_cip_mir_pos > 0.0))
    cip_ind_agree = float(np.mean(cal_raw_sign * (raw_cip_ind_pos - raw_cip_ind_neg) > 0.0))
    cip_ind_opp_sign = float(np.mean((raw_cip_ind_pos * raw_cip_ind_neg) < 0.0))

    parts_C = [
        ("C_cal_mp", C_cal_mp), ("C_cal_mn", C_cal_mn),
        ("C_te_mp", C_te_mp), ("C_te_mn", C_te_mn),
        ("C_te_ip", C_te_ip), ("C_te_in", C_te_in),
    ]
    slices_C: Dict[str, Tuple[int, int]] = {}
    cur = 0
    for name, sp in parts_C:
        sz = sp["Rg_only"].shape[0]
        slices_C[name] = (cur, cur + sz)
        cur += sz
    Q_all_C = {k: np.concatenate([sp[k] for _, sp in parts_C], axis=0) for k in FEAT_KEYS}

    def _split_ZC(Z: np.ndarray):
        zp = Z[slices_C["C_cal_mp"][0] : slices_C["C_cal_mp"][1]]
        zn = Z[slices_C["C_cal_mn"][0] : slices_C["C_cal_mn"][1]]
        qs = {
            "C_test_mir": (
                Z[slices_C["C_te_mp"][0] : slices_C["C_te_mp"][1]],
                Z[slices_C["C_te_mn"][0] : slices_C["C_te_mn"][1]],
            ),
            "C_test_ind": (
                Z[slices_C["C_te_ip"][0] : slices_C["C_te_ip"][1]],
                Z[slices_C["C_te_in"][0] : slices_C["C_te_in"][1]],
            ),
        }
        return zp, zn, qs

    K_aa_C, K_qa_C = build_channel_kernels(C_anc, Q_all_C)
    c_arms: Dict[str, dict] = {}

    anc_c_ch = fit_burg_resolvent_anchors(K_aa_C["Chiral3D_Clifford"], alpha=BURG_ALPHA)
    Z_c_ch, _ = insert_queries_conditional_burg(K_qa_C["Chiral3D_Clifford"], anc_c_ch)
    zp, zn, qs = _split_ZC(Z_c_ch)
    c_arms["chiral_burg_only"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    (Z_c_dir,) = _build_direct_feature_matrix(C_anc, Q_all_C, channels=("Chiral3D_Clifford",))
    zp, zn, qs = _split_ZC(Z_c_dir)
    c_arms["chiral_direct_clifford"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    K_aa_c_e3 = combine_channel_kernels(K_aa_C, w_even3)
    K_qa_c_e3 = combine_channel_kernels(K_qa_C, w_even3)
    anc_c_e3 = fit_burg_resolvent_anchors(K_aa_c_e3, alpha=BURG_ALPHA)
    Z_c_e3, _ = insert_queries_conditional_burg(K_qa_c_e3, anc_c_e3)
    zp, zn, qs = _split_ZC(Z_c_e3)
    c_arms["chiral_e3_only_ctrl"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    anc_c_b2 = fit_burg_resolvent_anchors(K_aa_C["Blind_2D"], alpha=BURG_ALPHA)
    Z_c_b2, _ = insert_queries_conditional_burg(K_qa_C["Blind_2D"], anc_c_b2)
    zp, zn, qs = _split_ZC(Z_c_b2)
    c_arms["chiral_blind_2d_ctrl"] = calibrate_and_score_binary(zp, zn, C_cal_groups, qs, lam=LAM_RIDGE)

    c_mol_mir, c_mol_ind = {}, {}
    c_llm_mir = {"qwen": {}, "olmo2": {}}
    c_llm_ind = {"qwen": {}, "olmo2": {}}
    for arm, cres in c_arms.items():
        qm = cres["queries"]["C_test_mir"]
        qi = cres["queries"]["C_test_ind"]
        mm = _score_mol_metrics(qm["s_pos"], qm["s_neg"])
        mi = _score_mol_metrics(qi["s_pos"], qi["s_neg"])
        c_mol_mir[arm] = {"ind_acc": mm["ind_acc"], "pair_acc": mm["pair_acc"], "mse": mm["mse"]}
        c_mol_ind[arm] = {"ind_acc": mi["ind_acc"], "pair_acc": mi["pair_acc"], "mse": mi["mse"]}
        for mkey in ("qwen", "olmo2"):
            c_llm_mir[mkey][arm] = _score_llm_block(
                gpu_npzs[mkey], "chiral", ch_ids, "branch_single", qm["idx_pos"], qm["idx_neg"]
            )
            c_llm_ind[mkey][arm] = _score_llm_block(
                gpu_npzs[mkey], "chiral", ch_ids, "branch_single", qi["idx_pos"], qi["idx_neg"]
            )

    summary = _strip_private(
        {
            "study_id": "M3D-22",
            "run_id": "stereo3d01",
            "evidence_tier": "PRELIMINARY / EXPLORATORY",
            "custody": {
                "inputs_manifest_sha256": EXPECTED_MANIFEST_SHA256,
                "sources_sha256": EXPECTED_SOURCES_SHA256,
                "cohort_lock_sha256": digest(lock_path),
                "cohort_bundle_sha256": digest(bundle_path),
                "gpu_meta_sha256": digest(gpu_meta_path),
                "raw_gpu_qwen_sha256": digest(qwen_path),
                "raw_gpu_olmo2_sha256": digest(olmo_path),
                "n_boot": int(n_boot),
                "n_perm": int(n_perm),
                "holm_alpha": HOLM_ALPHA,
                "preflight_ok": preflight_ok,
                "blind2d_exact_zero": blind2d_exact_zero,
                "max_blind2d_diff": max_b2d_diff,
            },
            "routing_audit": routing_audit,
            "gates": gates,
            "n_gates_passed": sum(1 for g in gates.values() if g["verdict"] == "PASS"),
            "molecular": {
                "cohort_A_test": mol_A_test,
                "cohort_A_indep_60": mol_A_indep,
                "cohort_B_test": mol_B_test,
                "arm_diagnostics": arm_diag,
            },
            "living_cavity": {
                "channel_names": list(CHANNEL_NAMES),
                "trajectory": living_traj,
                "shadow_trajectory": shadow_traj,
                "shuffled_cal_trajectory": shuf_traj,
                "gamma_matched_lam": float(lam_gamma),
                "comparators": g6_comps,
                "contrasts": g6_contrasts,
            },
            "llm": llm_results,
            "llm_perm_diagnostics": llm_perm_diag,
            "within_pair_exchange_check": exchange_diag,
            "cohort_B_cell_breakdown": b_cell_breakdown,
            "text_oracles": oracles,
            "chiral_secondary": {
                "symmetry_audit": {
                    "max_mirror_e3_diff": c_mir_e3_diff,
                    "max_mirror_chiral_odd_residual": c_mir_odd_res,
                    "max_mirror_blind2d_diff": c_mir_b2d_diff,
                },
                "raw_clifford_tau30": {
                    "cal_sign_convention": cal_raw_sign,
                    "mirror_cip_agreement": cip_mir_agree,
                    "indep_conf_cip_agreement": cip_ind_agree,
                    "indep_conf_opposite_sign_rate": cip_ind_opp_sign,
                },
                "molecular_mirror": c_mol_mir,
                "molecular_indep": c_mol_ind,
                "llm_mirror": c_llm_mir,
                "llm_indep": c_llm_ind,
            },
        }
    )

    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    html_bytes = render_comparison_html(summary).encode("utf-8")

    summary_path = out_dir / "summary.json"
    html_path = out_dir / "comparison.html"
    receipts_path = out_dir / "receipts.sha256"

    if verify_only:
        require(summary_path.exists() and html_path.exists(), "Cannot --verify: summary.json or comparison.html missing")
        require(summary_path.read_bytes() == summary_bytes, "VERIFY FAILED: summary.json byte mismatch!")
        require(html_path.read_bytes() == html_bytes, "VERIFY FAILED: comparison.html byte mismatch!")
        # Verify receipts.sha256 entries
        require(receipts_path.exists(), "Cannot --verify: receipts.sha256 missing")
        for line in receipts_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_h, rel_p = line.split()
            target_p = (ROOT / rel_p) if (ROOT / rel_p).exists() else (out_dir / rel_p)
            require(digest(target_p) == exp_h, f"VERIFY FAILED: digest mismatch for {rel_p}")
        print("VERIFY PASS: summary.json, comparison.html, and all receipts.sha256 entries match byte-for-byte!", flush=True)
        return summary

    summary_path.write_bytes(summary_bytes)
    html_path.write_bytes(html_bytes)

    # Write clean repo-relative receipts.sha256 covering all run outputs & raw GPU inputs
    def _rel_label(p: Path) -> str:
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            return p.relative_to(out_dir).as_posix()

    tracked_files = sorted(
        [
            out_dir / "cohort_lock.json",
            out_dir / "cohort_bundle.npz",
            out_dir / "raw/gpu_meta.json",
            out_dir / "raw/raw_gpu_qwen.npz",
            out_dir / "raw/raw_gpu_olmo2.npz",
            summary_path,
            html_path,
        ],
        key=_rel_label,
    )
    lines = [f"{digest(p)}  {_rel_label(p)}" for p in tracked_files]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path.name}, {html_path.name}, and {receipts_path.name} ({len(lines)} receipts).", flush=True)
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        g = gates[gid]
        print(f"  {gid}: {g['verdict']:4s} (p_raw={g['p_raw']:.4f}, p_holm={g['p_holm']:.4f}) — {g['detail']}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run deterministic offline M3D-22 analysis.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    run_analysis(out_dir=args.out_dir, verify_only=args.verify)


if __name__ == "__main__":
    main()
