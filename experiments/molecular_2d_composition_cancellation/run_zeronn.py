"""Pure-physics CPU runner for M2D-L13B (Zero NNs, Zero SGD, Zero LLM Weights).

Runs:
  - B4-v2: 1D ring metric & structural isomer audit of new pure-physics 2D topological/resistance
           Coherence Capital manifold (mol_topo_live vs mol_topo_fixed) against legacy 512D Morgan & desc_15d.
  - B1-v2: Clause-order-invariant local pairwise non-Abelian gauge transport (zero negation list) AND
           explicit Z_2 signed negation reflection vs matched BOW/permuted/Abelian controls on L8 768 test pairs.
  - B2-v2: Composition-cancellation ladder across true Coherence Capital + Gauge ZeroNN language manifolds
           (100M Chemistry A+B pooled + 1B atlas + exact historical L9 SVD baseline) on 900 fresh L9 pairs.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.linalg import svd
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_composition_cancellation.prepare import (
    ELEM_NAMES,
    extract_recipe_only,
)
from experiments.molecular_2d_composition_cancellation.run_gpu import (
    AXES_32,
    LAM_DIFF,
    LAM_REC,
    LAM_X,
    N_PERM,
    SEED,
    SITES,
    credit,
    fit_pair_diff_map,
    fit_rect_procrustes,
    pca_chart,
    residualize_recipe_states,
    score_diff_margins,
    score_single_margins,
    site_axes,
    standardize_desc,
    unit,
    unit_or_zero,
    whiten_train_query,
    within_element_shuffle,
)
from experiments.molecular_2d_llm_positions.prepare import (
    CELLS,
    ELEMENTS,
    GROUPS,
    L9_PRIMARY,
    L10_SETS,
    POSITIONS,
    WORDS,
    digest,
    git_head_clean,
    make_position_variants,
    verify_manifest,
)
from experiments.molecular_2d_zeronn_true.run_benchmarks import (
    embed_1b_atlas,
    embed_batch_all_modes,
    embed_old_svd_bow,
    encode_sentences_gpt2,
    load_historical_l4_sif_weights,
    load_historical_l9_ref_support,
    sif_weights_from_freq,
)

TIER = "PRELIMINARY / EXPLORATORY"
CLAUSE_WINDOW = 3


def split_clauses(ids: list[int], stop_ids: set[int]) -> list[list[int]]:
    clauses: list[list[int]] = []
    cur: list[int] = []
    for t in ids:
        if t in stop_ids:
            if cur:
                clauses.append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        clauses.append(cur)
    return clauses


def embed_clause_local_modes(
    all_ids: list[list[int]],
    atlas_npz: Path,
    tok: Tokenizer,
    window: int = CLAUSE_WINDOW,
) -> dict[str, np.ndarray]:
    """Compute within-clause local pairwise non-Abelian gauge embeddings + exact matched controls."""
    stop_ids = {tok.encode(s).ids[0] for s in (" and", ",", ";", ".", "?", "!")}
    neg_ids = {tok.encode(s).ids[0] for s in (" absent", " not", " without", " no", " lacking", " neither")}

    with np.load(atlas_npz, allow_pickle=False) as z:
        tok_to_slot = z["tok_to_slot"]
        freq = z["freq"].astype(np.float64)
        U_out = z["U_out"].astype(np.float64)
        W_in = z["W_in"].astype(np.float64)
        Z_concat = z["Z_concat"].astype(np.float64)
        R_fwd_proc = z["R_fwd_proc"].astype(np.float64)
        R_bwd_proc = z["R_bwd_proc"].astype(np.float64)
        R_fwd_perm = z["R_fwd_perm"].astype(np.float64)
        R_bwd_perm = z["R_bwd_perm"].astype(np.float64)
        R_fwd_ab = z["R_fwd_ab"].astype(np.float64)
        R_bwd_ab = z["R_bwd_ab"].astype(np.float64)

    sif = 1e-3 / (1e-3 + freq / max(float(freq.sum()), 1.0))

    def _run_pairwise(R_f: np.ndarray, R_b: np.ndarray, signed_neg: bool) -> np.ndarray:
        out = np.empty((len(all_ids), 256), dtype=np.float32)
        for idx, ids in enumerate(all_ids):
            vf = np.zeros(128, dtype=np.float64)
            vb = np.zeros(128, dtype=np.float64)
            clauses = split_clauses(ids, stop_ids)
            for cl in clauses:
                sgn = -1.0 if (signed_neg and any(t in neg_ids for t in cl)) else 1.0
                m = len(cl)
                cf = np.zeros(128, dtype=np.float64)
                cb = np.zeros(128, dtype=np.float64)
                if m == 1:
                    t0 = cl[0]
                    cf += sif[t0] * W_in[t0]
                    cb += sif[t0] * U_out[t0]
                else:
                    for i in range(m):
                        sl_i = int(tok_to_slot[cl[i]])
                        wi = sif[cl[i]]
                        u_i = U_out[cl[i]]
                        for d in range(1, min(window + 1, m - i)):
                            j = i + d
                            sl_j = int(tok_to_slot[cl[j]])
                            wt = (wi * sif[cl[j]]) / float(d)
                            cf += wt * (R_f[sl_i] @ W_in[cl[j]])
                            cb += wt * (R_b[sl_j] @ u_i)
                vf += sgn * cf
                vb += sgn * cb
            vec = np.concatenate([vf, vb])
            nrm = float(np.linalg.norm(vec))
            out[idx] = (vec / nrm if nrm > 1e-12 else np.eye(1, 256)[0]).astype(np.float32)
        return out

    def _run_clause_bow_signed() -> np.ndarray:
        out = np.empty((len(all_ids), 256), dtype=np.float32)
        for idx, ids in enumerate(all_ids):
            acc = np.zeros(256, dtype=np.float64)
            for cl in split_clauses(ids, stop_ids):
                sgn = -1.0 if any(t in neg_ids for t in cl) else 1.0
                c_vec = np.zeros(256, dtype=np.float64)
                for t in cl:
                    c_vec += sif[t] * Z_concat[t]
                acc += sgn * c_vec
            nrm = float(np.linalg.norm(acc))
            out[idx] = (acc / nrm if nrm > 1e-12 else np.eye(1, 256)[0]).astype(np.float32)
        return out

    return {
        "clause_local_pairwise": _run_pairwise(R_fwd_proc, R_bwd_proc, signed_neg=False),
        "clause_local_pairwise_permuted": _run_pairwise(R_fwd_perm, R_bwd_perm, signed_neg=False),
        "clause_local_pairwise_abelian": _run_pairwise(R_fwd_ab, R_bwd_ab, signed_neg=False),
        "clause_local_pairwise_signed_neg": _run_pairwise(R_fwd_proc, R_bwd_proc, signed_neg=True),
        "clause_local_pairwise_permuted_signed_neg": _run_pairwise(R_fwd_perm, R_bwd_perm, signed_neg=True),
        "clause_bow_signed_neg": _run_clause_bow_signed(),
    }


def ring_metric_full(x_pairs: np.ndarray, group: np.ndarray) -> dict:
    """Compute both centroid cosine ring metric and mean within-scaffold pair Euclidean distance."""
    xp = np.asarray(x_pairs, dtype=np.float64)
    xu = unit(xp)
    pair_sites = np.array([SITES[g] for g in group]).reshape(-1)
    cent = np.stack([xu[pair_sites == s].mean(axis=0) for s in range(3)], axis=0)
    cu = unit(cent)
    d_om = float(1.0 - np.dot(cu[0], cu[1]))
    d_op = float(1.0 - np.dot(cu[0], cu[2]))
    d_mp = float(1.0 - np.dot(cu[1], cu[2]))

    x_p2 = xu.reshape(len(group), 2, -1)
    pair_d = {}
    for gi, gname in enumerate(GROUPS):
        mask = group == gi
        pair_d[gname] = float(np.linalg.norm(x_p2[mask, 0] - x_p2[mask, 1], axis=1).mean())
    return {
        "centroid_d_om": d_om,
        "centroid_d_op": d_op,
        "centroid_d_mp": d_mp,
        "centroid_meta_between": bool(d_op > max(d_om, d_mp)),
        "pair_d_23": pair_d["2-3"],
        "pair_d_24": pair_d["2-4"],
        "pair_d_34": pair_d["3-4"],
        "pair_meta_between": bool(pair_d["2-4"] > max(pair_d["2-3"], pair_d["3-4"])),
    }


def eval_direct_structural_margins(
    x_ref: np.ndarray, ref_pos: np.ndarray, x_q: np.ndarray, l9_group: np.ndarray
) -> np.ndarray:
    """Direct L8-fitted whitened structural isomer margins (900, 2) on L9 (zero text)."""
    tr_w, q_w = whiten_train_query(x_ref, x_q, LAM_X)
    y3 = np.eye(3) - 1.0 / 3.0
    _, _, vt = svd(y3, full_matrices=False)
    b2 = vt[:2].T  # (3, 2)
    y3_2 = unit(y3 @ b2)
    Q = fit_rect_procrustes(tr_w, y3_2[ref_pos])
    pred = unit(q_w @ Q)
    ax = np.stack([y3_2[a] - y3_2[b] for a, b in SITES], axis=0)[None, :, :]  # (1, 3, 2)
    return score_single_margins(pred, ax, l9_group)[0].astype(np.float32)  # (900, 2)


def eval_direct_structural(
    x_ref: np.ndarray, ref_pos: np.ndarray, x_q: np.ndarray, l9_group: np.ndarray
) -> dict:
    m = eval_direct_structural_margins(x_ref, ref_pos, x_q, l9_group)
    return {
        "individual_acc": float(credit(m).mean()),
        "paired_acc": float(credit(m.sum(axis=1)).mean()),
        "by_group_paired": {
            g: float(credit(m[l9_group == gi].sum(axis=1)).mean()) for gi, g in enumerate(GROUPS)
        },
    }


def eval_b1_raw_for_vecs(
    vecs: np.ndarray,
    i_ref3: slice,
    i_b1_fwd: slice,
    i_b1_rev: slice,
    i_sanity: slice,
    mol: dict[str, np.ndarray],
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate B1-v2 on L8 768 test pairs (calibrated strictly on L8 4,095 single refs — zero L8 pair leakage!)."""
    ref_pos = mol["ref_pos"] - 2
    row_idx = np.arange(len(ref_pos))
    v_ref = vecs[i_ref3].reshape(len(ref_pos), 3, -1)[row_idx, ref_pos]
    v_fwd = vecs[i_b1_fwd]
    v_rev = vecs[i_b1_rev]
    v_san = vecs[i_sanity]

    san_u = unit(v_san)
    sanity = {
        "cos_cat_dog": float(np.dot(san_u[0], san_u[1])),
        "cos_fig1_fwd": float(np.dot(san_u[2], san_u[3])),
        "cos_fig1_fwd_vs_rev_same": float(np.dot(san_u[2], san_u[4])),
        "cos_fig1_fwd_diff_vs_rev_diff": float(
            np.dot(unit(san_u[2] - san_u[3]), unit(san_u[4] - san_u[5]))
        )
        if float(np.linalg.norm(san_u[2] - san_u[3])) > 1e-10
        and float(np.linalg.norm(san_u[4] - san_u[5])) > 1e-10
        else 0.0,
    }

    # Exact M2D-L12 B1 32D Procrustes calibration on L8 4,095 single refs
    tr_x, q_x, _, _ = pca_chart(mol["ref_live"], mol["l8_test_live"], AXES_32)
    tr_y, y_fwd_p, mu_y, basis_y = pca_chart(v_ref, v_fwd, AXES_32)
    y_rev_p = (v_rev.astype(np.float64) - mu_y[None, :]) @ basis_y
    Q = fit_rect_procrustes(unit(tr_x), unit(tr_y))
    pred = unit(q_x) @ Q  # (2*768, 32)

    n_p = len(mol["l8_test_group"])
    # Each pair i has 2 candidate sentences [s_i0, s_i1] in v_fwd / v_rev
    yf = unit(y_fwd_p).reshape(n_p, 2, AXES_32)
    yr = unit(y_rev_p).reshape(n_p, 2, AXES_32)
    pr = pred.reshape(n_p, 2, AXES_32)
    # Mol 0 expects sent 0, Mol 1 expects sent 1
    df = yf[:, 0, :] - yf[:, 1, :]  # (768, 32)
    dr = yr[:, 0, :] - yr[:, 1, :]
    m_fwd = np.stack([(pr[:, 0] * df).sum(1), -(pr[:, 1] * df).sum(1)], axis=1).astype(np.float32)
    m_rev = np.stack([(pr[:, 0] * dr).sum(1), -(pr[:, 1] * dr).sum(1)], axis=1).astype(np.float32)
    return sanity, m_fwd, m_rev


def eval_b2_composition_ladder_for_vecs(
    vecs: np.ndarray,
    i_ref3: slice,
    i_rec: slice,
    i_pos9: slice,
    i_probes: slice,
    mol: dict[str, np.ndarray],
    perm_ref_orders: np.ndarray | None,
    perm_pair_flips: np.ndarray | None,
    *,
    include_pos9: bool = True,
) -> dict[str, np.ndarray]:
    """Run composition-cancellation ladder on one ZeroNN language manifold (scoring L9 900 pairs)."""
    ref_pos = mol["ref_pos"] - 2
    ref_elem = mol["ref_elem"]
    l8p_group = mol["l8p_group"]
    l9_group = mol["l9_group"]
    n_refs = len(ref_pos)
    row_idx = np.arange(n_refs)
    cell9 = ref_elem * 3 + ref_pos

    v_ref3 = vecs[i_ref3].reshape(n_refs, 3, -1).astype(np.float64)
    v_ref = v_ref3[row_idx, ref_pos]
    v_rec = vecs[i_rec].astype(np.float64)
    v_pos9 = vecs[i_pos9].astype(np.float64)
    v_probes = vecs[i_probes].astype(np.float64)  # 75 probes: [L9(24), ex(3), fam(3), L10(45)]
    v_fam3 = v_probes[27:30]

    native_axes = site_axes(unit(v_probes))  # (25, 3, D_lang)

    def _eval_native(pred_b_u: np.ndarray, basis_y: np.ndarray, allow_zero: bool = False) -> np.ndarray:
        return score_single_margins(
            (unit_or_zero if allow_zero else unit)(pred_b_u @ basis_y.T), native_axes, l9_group
        ).astype(np.float32)

    def _eval_proj_hist(pred_b_u: np.ndarray, mu_y: np.ndarray, basis_y: np.ndarray) -> np.ndarray:
        hc = v_probes - mu_y[None, :]
        full_norm = np.maximum(np.linalg.norm(hc, axis=1, keepdims=True), 1e-12)
        hp = (hc @ basis_y) / full_norm
        return score_single_margins(pred_b_u, site_axes(hp), l9_group).astype(np.float32)

    tr_live_32, q_live_32, _, _ = pca_chart(mol["ref_live"], mol["q_live"], AXES_32)
    tr_live_32u, q_live_32u = unit(tr_live_32), unit(q_live_32)
    tr_live_w, q_live_w = whiten_train_query(mol["ref_live"], mol["q_live"], LAM_X)
    _, q_fixed_q_w = whiten_train_query(mol["ref_live"], mol["q_fixed"], LAM_X)
    tr_static_w, q_static_w = whiten_train_query(mol["ref_fixed"], mol["q_fixed"], LAM_X)
    tr_topo_w, q_topo_w = whiten_train_query(mol["ref_topo_live"], mol["q_topo_live"], LAM_X)
    tr_topo_s_w, q_topo_s_w = whiten_train_query(mol["ref_topo_fixed"], mol["q_topo_fixed"], LAM_X)
    tr_desc_s, q_desc_s = standardize_desc(mol["ref_desc"], mol["q_desc"])
    tr_desc_w, q_desc_w = whiten_train_query(tr_desc_s, q_desc_s, LAM_X)
    _, l8p_desc_s = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    mu_live = mol["ref_live"].astype(np.float64).mean(axis=0)
    mu_static = mol["ref_fixed"].astype(np.float64).mean(axis=0)
    mu_topo = mol["ref_topo_live"].astype(np.float64).mean(axis=0)
    mu_topo_s = mol["ref_topo_fixed"].astype(np.float64).mean(axis=0)
    mu_desc = tr_desc_s.mean(axis=0)

    out: dict[str, np.ndarray] = {}

    # Arm 1: baseline_full_prose_32d (M2D-L12 exact setup) & Arm 1b: matched_full_prose_whitened
    y_b1, _, mu_b1, basis_b1 = pca_chart(v_ref, v_probes, AXES_32)
    y_b1_u = unit(y_b1)
    q_b1 = fit_rect_procrustes(tr_live_32u, y_b1_u)
    q_b1_w = fit_rect_procrustes(tr_live_w, y_b1_u)
    out["baseline_full_prose_32d__native"] = _eval_native(q_live_32u @ q_b1, basis_b1)
    out["baseline_full_prose_32d__proj_hist"] = _eval_proj_hist(q_live_32u @ q_b1, mu_b1, basis_b1)
    out["matched_full_prose_whitened__native"] = _eval_native(unit(q_live_w @ q_b1_w), basis_b1)
    out["matched_full_prose_whitened__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_b1_w), mu_b1, basis_b1)

    # Arm 2: recipe_subtracted_prose
    v_resid = residualize_recipe_states(v_ref, v_rec, k_rec=32, lam=LAM_REC)
    y_r2, _, mu_r2, basis_r2 = pca_chart(v_resid, v_probes, AXES_32)
    y_r2_u = unit(y_r2)
    q_r2 = fit_rect_procrustes(tr_live_w, y_r2_u)
    q_r2_static = fit_rect_procrustes(tr_static_w, y_r2_u)
    q_r2_topo = fit_rect_procrustes(tr_topo_w, y_r2_u)
    q_r2_topo_s = fit_rect_procrustes(tr_topo_s_w, y_r2_u)
    q_r2_desc = fit_rect_procrustes(tr_desc_w, y_r2_u)
    out["recipe_subtracted_prose__native"] = _eval_native(unit(q_live_w @ q_r2), basis_r2)
    out["recipe_subtracted_prose__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_r2), mu_r2, basis_r2)
    out["recipe_subtracted_prose__fixed_query__native"] = _eval_native(unit(q_fixed_q_w @ q_r2), basis_r2)
    out["recipe_subtracted_prose__static_full__native"] = _eval_native(unit(q_static_w @ q_r2_static), basis_r2)
    out["recipe_subtracted_prose__topo_live__native"] = _eval_native(unit(q_topo_w @ q_r2_topo), basis_r2)
    out["recipe_subtracted_prose__topo_static_full__native"] = _eval_native(unit(q_topo_s_w @ q_r2_topo_s), basis_r2)
    out["recipe_subtracted_prose__desc__native"] = _eval_native(unit(q_desc_w @ q_r2_desc), basis_r2)

    sw_r2 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sw_pos = ref_pos.copy()
        sw_pos[ref_pos == a] = b
        sw_pos[ref_pos == b] = a
        vr_sw = residualize_recipe_states(v_ref3[row_idx, sw_pos], v_rec, k_rec=32, lam=LAM_REC)
        ys, _, _, bs = pca_chart(vr_sw, v_probes, AXES_32)
        ms = _eval_native(unit(q_live_w @ fit_rect_procrustes(tr_live_w, unit(ys))), bs)
        mask = l9_group == g_idx
        sw_r2[:, mask, :] = ms[:, mask, :]
    out["recipe_subtracted_prose__swap__native"] = sw_r2

    # Arm 3: stripped_pos_prose_9 (omitted ONLY for additive linear BOW where 9 template rows have centered rank 5 < 8)
    if include_pos9:
        y_p9, _, _, basis_p9 = pca_chart(v_pos9, v_probes, 8)
        q_p9 = fit_rect_procrustes(tr_live_w, unit(y_p9[cell9]))
        out["stripped_pos_prose_9__native"] = _eval_native(unit(q_live_w @ q_p9), basis_p9)

    # Arm 4: stripped_pos_only_3
    y_f3, _, mu_f3, basis_f3 = pca_chart(v_fam3, v_probes, 2)
    y_f3_tr = unit(y_f3[ref_pos])
    q_f3 = fit_rect_procrustes(tr_live_w, y_f3_tr)
    q_f3_static = fit_rect_procrustes(tr_static_w, y_f3_tr)
    q_f3_topo = fit_rect_procrustes(tr_topo_w, y_f3_tr)
    q_f3_desc = fit_rect_procrustes(tr_desc_w, y_f3_tr)
    out["stripped_pos_only_3__native"] = _eval_native(unit(q_live_w @ q_f3), basis_f3)
    out["stripped_pos_only_3__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_f3), mu_f3, basis_f3)
    out["stripped_pos_only_3__static_full__native"] = _eval_native(unit(q_static_w @ q_f3_static), basis_f3)
    out["stripped_pos_only_3__topo_live__native"] = _eval_native(unit(q_topo_w @ q_f3_topo), basis_f3)
    out["stripped_pos_only_3__desc__native"] = _eval_native(unit(q_desc_w @ q_f3_desc), basis_f3)

    sw_f3 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sw_pos = ref_pos.copy()
        sw_pos[ref_pos == a] = b
        sw_pos[ref_pos == b] = a
        ms = _eval_native(unit(q_live_w @ fit_rect_procrustes(tr_live_w, unit(y_f3[sw_pos]))), basis_f3)
        mask = l9_group == g_idx
        sw_f3[:, mask, :] = ms[:, mask, :]
    out["stripped_pos_only_3__swap__native"] = sw_f3

    # Arm 5: pair_diff_l8_960
    ps_live, pd_live = fit_pair_diff_map(mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF)
    ps_fixq, _ = fit_pair_diff_map(mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_fixed"], lam=LAM_DIFF)
    ps_stat, _ = fit_pair_diff_map(mol["l8p_fixed"], l8p_group, y_f3, mu_static, mol["q_fixed"], lam=LAM_DIFF)
    ps_topo, pd_topo = fit_pair_diff_map(mol["l8p_topo_live"], l8p_group, y_f3, mu_topo, mol["q_topo_live"], lam=LAM_DIFF)
    ps_tstat, _ = fit_pair_diff_map(mol["l8p_topo_fixed"], l8p_group, y_f3, mu_topo_s, mol["q_topo_fixed"], lam=LAM_DIFF)
    ps_desc, _ = fit_pair_diff_map(
        l8p_desc_s, l8p_group, y_f3, mu_desc, q_desc_s, lam=LAM_DIFF, allow_zero_norm=True
    )
    out["pair_diff_l8_960__native"] = _eval_native(ps_live, basis_f3)
    out["pair_diff_l8_960__proj_hist"] = _eval_proj_hist(ps_live, mu_f3, basis_f3)
    out["pair_diff_l8_960__diff_upper__native"] = score_diff_margins(
        unit(pd_live @ basis_f3.T), native_axes, l9_group
    ).astype(np.float32)
    out["pair_diff_l8_960__fixed_query__native"] = _eval_native(ps_fixq, basis_f3)
    out["pair_diff_l8_960__static_full__native"] = _eval_native(ps_stat, basis_f3)
    out["pair_diff_l8_960__topo_live__native"] = _eval_native(ps_topo, basis_f3)
    out["pair_diff_l8_960__topo_static_full__native"] = _eval_native(ps_tstat, basis_f3)
    out["pair_diff_l8_960__topo_diff_upper__native"] = score_diff_margins(
        unit(pd_topo @ basis_f3.T), native_axes, l9_group
    ).astype(np.float32)
    out["pair_diff_l8_960__desc__native"] = _eval_native(ps_desc, basis_f3, allow_zero=True)

    sw_p5 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        ps_sw, _ = fit_pair_diff_map(mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF, site_perm=sp)
        ms = _eval_native(ps_sw, basis_f3)
        mask = l9_group == g_idx
        sw_p5[:, mask, :] = ms[:, mask, :]
    out["pair_diff_l8_960__swap__native"] = sw_p5

    if perm_ref_orders is not None and perm_pair_flips is not None:
        ax_l9_r2 = native_axes[:8] @ basis_r2
        ax_l9_f3 = native_axes[:8] @ basis_f3
        xp_l8 = mol["l8p_live"].astype(np.float64).reshape(len(l8p_group), 2, -1)
        dx_l8 = xp_l8[:, 0] - xp_l8[:, 1]
        A_inv_dx = np.linalg.solve(
            (dx_l8.T @ dx_l8) / float(len(dx_l8)) + LAM_DIFF * np.eye(512), dx_l8.T / float(len(dx_l8))
        )
        xq_c = mol["q_live"].astype(np.float64) - mu_live[None, :]
        dy_l8_base = y_f3[SITES[l8p_group, 0]] - y_f3[SITES[l8p_group, 1]]

        for arm_name in ("recipe_subtracted_prose", "pair_diff_l8_960"):
            null_ind_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
            null_ass_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
            for pi in range(N_PERM):
                if arm_name == "recipe_subtracted_prose":
                    qp = fit_rect_procrustes(tr_live_w, y_r2_u[perm_ref_orders[pi]])
                    m = score_single_margins(unit(q_live_w @ qp), ax_l9_r2, l9_group)
                else:
                    Mp = A_inv_dx @ (dy_l8_base * perm_pair_flips[pi][:, None])
                    m = score_single_margins(unit(xq_c @ Mp), ax_l9_f3, l9_group)
                null_ind_twice[pi] = np.rint(2.0 * credit(m).sum(axis=(0, 2))).astype(np.uint16)
                null_ass_twice[pi] = np.rint(2.0 * credit(m.sum(axis=2)).sum(axis=0)).astype(np.uint16)
            out[f"{arm_name}__null_ind_twice"] = null_ind_twice
            out[f"{arm_name}__null_ass_twice"] = null_ass_twice

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("atlas_dir", type=Path)
    ap.add_argument("l8_panel", type=Path)
    ap.add_argument("l9_panel", type=Path)
    ap.add_argument("topo_dir", type=Path)
    ap.add_argument("old_banks_dir", type=Path)
    ap.add_argument("l4_banks_dir", type=Path)
    ap.add_argument("l9_pack_dir", type=Path)
    ap.add_argument("atlas_1b", type=Path)
    ap.add_argument("tok_path", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if args.allow_dirty
        else git_head_clean(ROOT)
    )
    for folder in (args.atlas_dir, args.l8_panel, args.l9_panel, args.topo_dir, args.l9_pack_dir):
        verify_manifest(folder)

    w_hist = load_historical_l4_sif_weights(args.l4_banks_dir)
    l9_ref_support = load_historical_l9_ref_support(args.l9_pack_dir)
    tok = Tokenizer.from_file(str(args.tok_path))

    refs = json.loads((args.l8_panel / "references.json").read_bytes())
    l8_pairs = json.loads((args.l8_panel / "pairs.json").read_bytes())
    l9_pairs = json.loads((args.l9_panel / "pairs.json").read_bytes())
    all_scaffolds = [r["scaffold"] for r in refs] + [p["scaffold"] for p in l8_pairs + l9_pairs]
    assert len(set(all_scaffolds)) == len(all_scaffolds), "Scaffold overlap"

    l8_test_idx = np.flatnonzero(np.array([p["split"] for p in l8_pairs]) == "test")
    assert len(l8_test_idx) == 768
    l8_test_group = np.array([GROUPS.index(l8_pairs[i]["group"]) for i in l8_test_idx], dtype=np.int32)
    l8_test_cell = np.array(
        [CELLS.index((l8_pairs[i]["group"], l8_pairs[i]["element"])) for i in l8_test_idx], dtype=np.int32
    )

    ref_pos = np.array([int(r["position"]) for r in refs], dtype=np.int32)
    ref_elem = np.array([ELEMENTS.index(r["element"]) for r in refs], dtype=np.int32)
    l8p_group = np.array([GROUPS.index(p["group"]) for p in l8_pairs], dtype=np.int32)
    l9_group = np.array([GROUPS.index(p["group"]) for p in l9_pairs], dtype=np.int32)
    l9_cell = np.array([CELLS.index((p["group"], p["element"])) for p in l9_pairs], dtype=np.int32)

    with np.load(args.l8_panel / "physical.npz") as z8, np.load(args.l9_panel / "physical.npz") as z9, np.load(
        args.topo_dir / "topo_manifold.npz"
    ) as zt:
        n_ref = len(refs)
        l8_pair_all_live = z8["live"][n_ref:].astype(np.float32)
        mol = {
            "ref_live": z8["live"][:n_ref].astype(np.float32),
            "ref_fixed": z8["fixed"][:n_ref].astype(np.float32),
            "ref_desc": z8["desc"][:n_ref].astype(np.float64),
            "ref_pos": ref_pos,
            "ref_elem": ref_elem,
            "l8p_live": l8_pair_all_live,
            "l8p_fixed": z8["fixed"][n_ref:].astype(np.float32),
            "l8p_desc": z8["desc"][n_ref:].astype(np.float64),
            "l8p_group": l8p_group,
            "l8_test_live": l8_pair_all_live.reshape(len(l8_pairs), 2, 512)[l8_test_idx].reshape(-1, 512),
            "l8_test_group": l8_test_group,
            "l8_test_cell": l8_test_cell,
            "q_live": z9["live"].astype(np.float32),
            "q_fixed": z9["fixed"].astype(np.float32),
            "q_desc": z9["desc"].astype(np.float64),
            "l9_group": l9_group,
            "l9_cell": l9_cell,
            "ref_topo_live": zt["ref_live"].astype(np.float32),
            "ref_topo_fixed": zt["ref_fixed"].astype(np.float32),
            "l8p_topo_live": zt["l8_pair_live"].astype(np.float32),
            "l8p_topo_fixed": zt["l8_pair_fixed"].astype(np.float32),
            "q_topo_live": zt["l9_pair_live"].astype(np.float32),
            "q_topo_fixed": zt["l9_pair_fixed"].astype(np.float32),
        }

    # ---- B4-v2: 1D Ring Metric & Structural Discrimination on L9 900 pairs (raw arrays saved for offline replay!) ----
    tr_desc_s, q_desc_s = standardize_desc(mol["ref_desc"], mol["q_desc"])
    b4_raw_arrays = {
        "q_live": mol["q_live"],
        "q_fixed": mol["q_fixed"],
        "q_topo_live": mol["q_topo_live"],
        "q_topo_fixed": mol["q_topo_fixed"],
        "q_desc_s": q_desc_s.astype(np.float32),
        "direct_margin_morgan_512d_live": eval_direct_structural_margins(mol["ref_live"], ref_pos - 2, mol["q_live"], l9_group),
        "direct_margin_topo_256d_live": eval_direct_structural_margins(mol["ref_topo_live"], ref_pos - 2, mol["q_topo_live"], l9_group),
        "direct_margin_topo_256d_fixed": eval_direct_structural_margins(mol["ref_topo_fixed"], ref_pos - 2, mol["q_topo_fixed"], l9_group),
    }
    b4_metrics = {
        "morgan_512d_live": ring_metric_full(mol["q_live"], l9_group),
        "morgan_512d_fixed": ring_metric_full(mol["q_fixed"], l9_group),
        "topo_256d_live": ring_metric_full(mol["q_topo_live"], l9_group),
        "topo_256d_fixed": ring_metric_full(mol["q_topo_fixed"], l9_group),
        "desc_15d_std": ring_metric_full(q_desc_s, l9_group),
        "direct_structural_morgan_512d_live": eval_direct_structural(mol["ref_live"], ref_pos - 2, mol["q_live"], l9_group),
        "direct_structural_topo_256d_live": eval_direct_structural(mol["ref_topo_live"], ref_pos - 2, mol["q_topo_live"], l9_group),
        "direct_structural_topo_256d_fixed": eval_direct_structural(mol["ref_topo_fixed"], ref_pos - 2, mol["q_topo_fixed"], l9_group),
    }
    print("B4-v2 topo_256d_live:", b4_metrics["topo_256d_live"], flush=True)
    print("B4-v2 direct structural topo_live:", b4_metrics["direct_structural_topo_256d_live"], flush=True)

    # Assemble all sentences cleanly in one deterministic index table
    ref3_sents = [s for r in refs for s in make_position_variants(r["prose"], int(r["position"]))]
    rec_sents = [extract_recipe_only(r["prose"], int(r["position"])) for r in refs]
    pos9_sents = [
        f"The {ELEM_NAMES[e]} atom is {WORDS[p]} to the other substituent on a benzene ring."
        for e in ELEMENTS
        for p in POSITIONS
    ]
    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    l10_prompts = json.loads((ROOT / "experiments/molecular_2d_text_only/prompts.json").read_bytes())
    probes_75 = (
        [s for k in L9_PRIMARY for s in l9_prompts[k]]
        + list(l9_prompts["example"])
        + [f"The halogen is present at the {WORDS[p]} position." for p in POSITIONS]
        + [s for k in L10_SETS for s in l10_prompts[k]]
    )
    b1_fwd_sents, b1_rev_sents = [], []
    for idx in l8_test_idx:
        pp = l8_pairs[int(idx)]
        en = ELEM_NAMES[pp["element"]]
        w0, w1 = WORDS[pp["positions"][0]], WORDS[pp["positions"][1]]
        b1_fwd_sents.append(f"The {en} atom is present at the {w0} position and absent from the {w1} position.")
        b1_fwd_sents.append(f"The {en} atom is present at the {w1} position and absent from the {w0} position.")
        b1_rev_sents.append(f"The {en} atom is absent from the {w1} position and present at the {w0} position.")
        b1_rev_sents.append(f"The {en} atom is absent from the {w0} position and present at the {w1} position.")
    sanity_sents = [
        "the cat chased the dog",
        "the dog chased the cat",
        "The fluorine atom is present at the ortho position and absent from the meta position.",
        "The fluorine atom is present at the meta position and absent from the ortho position.",
        "The fluorine atom is absent from the meta position and present at the ortho position.",
        "The fluorine atom is absent from the ortho position and present at the meta position.",
    ]

    all_sents = ref3_sents + rec_sents + pos9_sents + probes_75 + b1_fwd_sents + b1_rev_sents + sanity_sents
    c0 = 0
    i_ref3 = slice(c0, c0 + len(ref3_sents)); c0 += len(ref3_sents)
    i_rec = slice(c0, c0 + len(rec_sents)); c0 += len(rec_sents)
    i_pos9 = slice(c0, c0 + len(pos9_sents)); c0 += len(pos9_sents)
    i_probes = slice(c0, c0 + len(probes_75)); c0 += len(probes_75)
    i_b1_fwd = slice(c0, c0 + len(b1_fwd_sents)); c0 += len(b1_fwd_sents)
    i_b1_rev = slice(c0, c0 + len(b1_rev_sents)); c0 += len(b1_rev_sents)
    i_sanity = slice(c0, c0 + len(sanity_sents)); c0 += len(sanity_sents)

    all_ids = encode_sentences_gpt2(tok, all_sents)
    print(f"Tokenized {len(all_ids)} total sentences for M2D-L13B", flush=True)

    # Synchronized permutation tables across Chemistry A & B draws!
    rng_sync = np.random.default_rng(SEED + 77)
    perm_ref_orders = np.stack([within_element_shuffle(rng_sync, ref_elem) for _ in range(N_PERM)], axis=0)
    perm_pair_flips = rng_sync.choice(np.array([-1.0, 1.0]), size=(N_PERM, len(l8p_group)))

    b1_arrays: dict[str, np.ndarray] = {}
    b2_arrays: dict[str, np.ndarray] = {}
    b1_sanity: dict[str, dict] = {}
    relax_diag: dict[str, dict] = {}

    # 1. Exact historical L9 SVD baseline on Chemistry A & B
    for draw in ("100a_chemistry", "100b_chemistry"):
        v_old = embed_old_svd_bow(
            all_ids,
            args.old_banks_dir / f"{draw}.npz",
            w_hist,
            ref_count=len(ref3_sents) + len(rec_sents) + len(pos9_sents),
            ref_support=l9_ref_support,
        )
        san, mf, mr = eval_b1_raw_for_vecs(v_old, i_ref3, i_b1_fwd, i_b1_rev, i_sanity, mol)
        b1_sanity[f"{draw}__old_svd_bow"] = san
        b1_arrays[f"{draw}__old_svd_bow__fwd"] = mf
        b1_arrays[f"{draw}__old_svd_bow__rev"] = mr
        r2 = eval_b2_composition_ladder_for_vecs(
            v_old, i_ref3, i_rec, i_pos9, i_probes, mol, None, None, include_pos9=False
        )
        for k, v in r2.items():
            b2_arrays[f"{draw}__old_svd_bow__{k}"] = v
        print(f"  [{draw}] old_svd_bow done", flush=True)

    # 2. True Coherence Capital + Gauge + New Clause-Local Pairwise modes on Chemistry A & B
    for draw in ("100a_chemistry", "100b_chemistry"):
        atlas_npz = args.atlas_dir / f"{draw}_cc_atlas.npz"
        with np.load(atlas_npz, allow_pickle=False) as z_at:
            atlas_dict = {k: z_at[k] for k in z_at.files}
        w_sif_draw = sif_weights_from_freq(atlas_dict["freq"])
        # Existing M2D-L12 modes (keep cc_fiber_bundle & cc_procrustes_gauge_relax)
        cc_modes, rdiag = embed_batch_all_modes(
            all_ids, atlas_dict, w_sif_draw, ["cc_fiber_bundle", "cc_procrustes_gauge_relax"]
        )
        relax_diag[draw] = rdiag
        cl_modes = embed_clause_local_modes(all_ids, atlas_npz, tok, window=CLAUSE_WINDOW)

        # B1-v2 suite on all clause-local modes + sequential cc_fiber_bundle baseline
        for mname, vecs in [
            ("cc_fiber_bundle", cc_modes["cc_fiber_bundle"]),
            ("cc_procrustes_gauge_relax", cc_modes["cc_procrustes_gauge_relax"]),
            *list(cl_modes.items()),
        ]:
            san, mf, mr = eval_b1_raw_for_vecs(vecs, i_ref3, i_b1_fwd, i_b1_rev, i_sanity, mol)
            b1_sanity[f"{draw}__{mname}"] = san
            b1_arrays[f"{draw}__{mname}__fwd"] = mf
            b1_arrays[f"{draw}__{mname}__rev"] = mr

        # B2-v2 composition-cancellation ladder on primary ZeroNN modes (with synchronized permutations!)
        for mname, vecs in (
            ("cc_fiber_bundle", cc_modes["cc_fiber_bundle"]),
            ("cc_procrustes_gauge_relax", cc_modes["cc_procrustes_gauge_relax"]),
            ("clause_local_pairwise", cl_modes["clause_local_pairwise"]),
        ):
            r2 = eval_b2_composition_ladder_for_vecs(
                vecs, i_ref3, i_rec, i_pos9, i_probes, mol, perm_ref_orders, perm_pair_flips
            )
            for k, v in r2.items():
                b2_arrays[f"{draw}__{mname}__{k}"] = v
            print(f"  [{draw}] {mname} B1-v2 + B2-v2 done", flush=True)

    # 3. 1B Multi-Domain Coherence Capital atlas (B2-v2 composition-cancellation ladder)
    vecs_1b, rdiag_1b = embed_1b_atlas(all_ids, args.atlas_1b)
    relax_diag["atlas_1b"] = rdiag_1b
    r2_1b = eval_b2_composition_ladder_for_vecs(
        vecs_1b["1b_cc_ordered_uv_phase"], i_ref3, i_rec, i_pos9, i_probes, mol, perm_ref_orders, perm_pair_flips
    )
    for k, v in r2_1b.items():
        b2_arrays[f"1b_cc_ordered_uv_phase__{k}"] = v
    print("  [1B] 1b_cc_ordered_uv_phase B2-v2 done", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out_dir / "b1_v2_clause.npz", **b1_arrays)
    np.savez_compressed(args.out_dir / "b2_v2_comp.npz", **b2_arrays)
    np.savez_compressed(args.out_dir / "b4_v2_arrays.npz", **b4_raw_arrays)

    meta = {
        "tier": TIER,
        "commit": commit,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "atlas_manifest_sha256": digest(args.atlas_dir / "manifest.json"),
        "topo_manifest_sha256": digest(args.topo_dir / "manifest.json"),
        "l8_panel_sha256": digest(args.l8_panel / "manifest.json"),
        "l9_panel_sha256": digest(args.l9_panel / "manifest.json"),
        "l9_pack_sha256": digest(args.l9_pack_dir / "manifest.json"),
        "atlas_1b_sha256": digest(args.atlas_1b),
        "clause_window": CLAUSE_WINDOW,
        "b4_v2_metrics": b4_metrics,
        "b1_v2_sanity": b1_sanity,
        "relax_diagnostics": relax_diag,
        "elapsed_s": time.monotonic() - t0,
    }
    with (args.out_dir / "run_meta.json").open("x") as f:
        json.dump(meta, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    manifest = {p.name: digest(p) for p in sorted(args.out_dir.iterdir()) if p.is_file()}
    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    print(f"=== M2D-L13B COMPLETE in {meta['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
