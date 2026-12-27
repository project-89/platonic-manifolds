"""M2D-L22 Part 2: Causal Forced-Choice Steering Under Strict Rigid Orthogonal Rotation
(Q* in O(k) & Stiefel Isometry V^T V = I, Zero Stretching/Shearing) vs. Ridge Linear W
on Frozen Base Models (OLMo-2-7B & Qwen2.5-7B), with NO Molecule Name and NO SMILES at Test Time.

Compares 10 arms on the exact M2D-L21 Benchmark A stratified 160-molecule held-out test panel
(10 unseen molecules per each of 16 cells, zero scaffold overlap) across 2 opposite-order cyclic
unseen templates (broad_1, broad_3):
  1. unpatched                : No intervention (measures blind base-model prior)
  2. ridge_W_live             : Standard M2D-L21 regularized linear ridge map (allowed to stretch/shear)
  3. rigid_stiefel_live       : Strict Stiefel isometry V in St(4, 512), V^T V = I_4 (all svals == 1.0, 1 global RMS scalar)
  4. rigid_stiefel_static     : Exact same strict Stiefel isometry on Static (dK/dt = 0) sphere
  5. rigid_pca4_live          : Strict O(4) rotation Q* on unsupervised top-4 ZeroNN PCs (all svals == 1.0)
  6. rigid_Q_zero_label_routed: 100% ZERO-LABEL rigid Q* in O(16) (ZeroNN -> LLM_SMILES) projected onto LLM English clause frame!
  7. rigid_Q_zero_label_direct: 100% ZERO-LABEL, ZERO-CLAUSE-ATLAS direct norm-matched injection of Q* z_test into L75!
  8. random_Q_live            : Haar-random orthogonal Q_rand in O(4) negative control
  9. shuf_stiefel_live        : Stratified label-shuffled Stiefel isometry negative control
 10. oracle_16                : Ground-truth +/-1 signs on all 4 axes (text-only ceiling)
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import orthogonal_procrustes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_compositional_atlas.run_gpu import (
    ALPHA_PRIMARY,
    GAMMA_MAX,
    LAM_BIN,
    TAU_PRIMARY,
    U_BIN_CLIP,
    binary_frame_2,
    capture_tail_context,
    collect_layer_hidden,
    fit_binary_direction,
    principal_angles_deg,
    score_continuation_batched,
    score_continuation_tail_batched,
    unit,
    unit_or_zero,
)
from experiments.molecular_2d_rigid_rotation.extract_and_overlap import (
    BROAD_AXES,
    LOCAL_MODELS,
    depth_layer_map,
    det_seed,
    random_orthogonal,
)
from zero_nn.procrustes import cluster_paired_test, fit_rigid_procrustes

SEED = 20261227
CELLS_16 = tuple(product((0, 1), repeat=4))
TEMPLATES_BALANCED = ("broad_1", "broad_3")  # Opposite clause orders: [arom,pol,nitro,hal] & [nitro,hal,arom,pol]
BATCH_SIZE = 20  # Exact divisor of 80 stratified unseen molecules (4 tiles -> 2.5x faster on MPS!)
N_PER_CELL = 5   # 5 unseen molecules x 16 cells = 80 stratified unseen molecules x 2 balanced templates = 160 judgments/arm


def format_base_header_ids(tokenizer, user_text: str) -> list[int]:
    txt = f"Chemistry Q&A\nQuestion: {user_text}\nAnswer:"
    return tokenizer.encode(txt, add_special_tokens=True)


def tokenize_base_with_header(tokenizer, user_text: str, cont_text: str) -> tuple[list[int], int]:
    hdr_txt = f"Chemistry Q&A\nQuestion: {user_text}\nAnswer:"
    full_txt = f"{hdr_txt} {cont_text}"
    hdr_ids = tokenizer.encode(hdr_txt, add_special_tokens=True)
    full_ids = tokenizer.encode(full_txt, add_special_tokens=True)
    if full_ids[: len(hdr_ids)] != hdr_ids:
        raise RuntimeError(f"Base tokenization boundary drift on continuation {cont_text[:30]!r}")
    return full_ids, len(hdr_ids)


def build_broad_candidate_text(tb: dict, tname: str, a: int, p: int, n: int, h: int) -> str:
    spec = tb["comp_templates"][tname]
    vals = {"arom": a, "pol": p, "nitro": n, "hal": h}
    return spec["prefix"] + "".join(spec["clauses"][ax][vals[ax]] for ax in spec["order"])


def build_base_broad_atlas(model, tokenizer, tb: dict, cut_layer: int, device) -> tuple[dict, dict]:
    """Build 4-axis semantic clause atlas purely from English chemistry definitions (ZERO molecules)."""
    atlas = {}
    mean_clause_bases = {}
    hdr_bases = {}
    radii_summary = {}

    for ax in BROAD_AXES:
        spec = tb["axis_cal_prompts"][ax]
        neu_u = spec["neutral_user"]
        cls_us = spec["class_users"]
        clauses = tb["generic_axis_atlas_clauses"][ax]

        hdr_seqs = [format_base_header_ids(tokenizer, u) for u in cls_us]
        hdr_hs = collect_layer_hidden(model, hdr_seqs, cut_layer, device)
        h_hdr_last = np.stack([h[-1] for h in hdr_hs], axis=0)
        _, _, b_hdr, r_hdr = binary_frame_2(h_hdr_last)
        hdr_bases[ax] = b_hdr

        keys_list, bases_list, y_list, rads_list, hc_list = [], [], [], [], []
        for cl in clauses:
            neu_ids, neu_hdr = tokenize_base_with_header(tokenizer, neu_u, cl)
            cls_pairs = [tokenize_base_with_header(tokenizer, u, cl) for u in cls_us]
            cont_len = len(neu_ids) - neu_hdr
            for c_ids, c_hdr in cls_pairs:
                if len(c_ids) - c_hdr != cont_len or c_ids[c_hdr:] != neu_ids[neu_hdr:]:
                    raise RuntimeError(f"Tokenization drift on {ax} clause {cl!r}")
            all_seqs = [neu_ids] + [p[0] for p in cls_pairs]
            hs = collect_layer_hidden(model, all_seqs, cut_layer, device)
            h_neu_cont = hs[0][neu_hdr:]
            h_cls_cont = [hs[1 + k][cls_pairs[k][1] :] for k in range(2)]
            for t in range(cont_len):
                ht = np.stack([h_cls_cont[0][t], h_cls_cont[1][t]], axis=0)
                if 0.5 * float(np.linalg.norm(ht[1] - ht[0])) <= 1e-4:
                    continue
                yf, mu_t, bt, rt = binary_frame_2(ht)
                keys_list.append(h_neu_cont[t])
                bases_list.append(bt)
                y_list.append(yf)
                rads_list.append(rt)
                hc_list.append(ht - mu_t[None, :])

        keys_arr = np.stack(keys_list, axis=0).astype(np.float64)
        bases_arr = np.stack(bases_list, axis=0).astype(np.float64)
        y_arr = np.stack(y_list, axis=0).astype(np.float64)
        rads_arr = np.array(rads_list, dtype=np.float64)
        hc_arr = np.stack(hc_list, axis=0).astype(np.float64)

        mu_k = keys_arr.mean(axis=0)
        k_unit = unit(keys_arr - mu_k[None, :])
        _, _, b_mean, _ = binary_frame_2(hc_arr.mean(axis=0))
        mean_clause_bases[ax] = b_mean  # (D, 1) unit vector pointing class 0 -> class 1!
        radii_summary[ax] = {"n_entries": int(len(rads_arr)), "header_rad": float(r_hdr), "clause_mean_rad": float(rads_arr.mean())}
        atlas[ax] = {
            "n_entries": int(len(rads_arr)),
            "n_classes": 2,
            "keys_raw": keys_arr,
            "mu_k": mu_k,
            "k_unit": k_unit,
            "bases": bases_arr,
            "y_cls": y_arr,
            "rads": rads_arr,
            "h_centered": hc_arr,
            "mean_dir": b_mean[:, 0],  # (D,)
        }

    all_keys_raw = np.concatenate([atlas[ax]["keys_raw"] for ax in BROAD_AXES], axis=0)
    mu_all = all_keys_raw.mean(axis=0)
    k_all_unit = unit(all_keys_raw - mu_all[None, :])
    log_prior_offset = np.concatenate(
        [np.full(atlas[ax]["n_entries"], -np.log(float(atlas[ax]["n_entries"])), dtype=np.float64) for ax in BROAD_AXES],
        axis=0,
    )
    slices = {}
    ofs = 0
    for ax in BROAD_AXES:
        n_e = atlas[ax]["n_entries"]
        slices[ax] = (ofs, ofs + n_e)
        ofs += n_e
    atlas["_axes"] = BROAD_AXES
    atlas["_unified"] = {"mu_all": mu_all, "k_all_unit": k_all_unit, "log_prior_offset": log_prior_offset, "slices": slices}

    angles_cls = {}
    for i in range(4):
        for j in range(i + 1, 4):
            k = f"{BROAD_AXES[i]}_vs_{BROAD_AXES[j]}"
            angles_cls[k] = principal_angles_deg(mean_clause_bases[BROAD_AXES[i]], mean_clause_bases[BROAD_AXES[j]])
    return atlas, {"radii": radii_summary, "mean_clause_principal_angles_deg": angles_cls}


def route_tokens_4ax(atlas: dict, h_neu_cont: np.ndarray, tau: float = TAU_PRIMARY) -> dict:
    h64 = np.asarray(h_neu_cont, dtype=np.float64)
    uni = atlas["_unified"]
    hu = unit_or_zero(h64 - uni["mu_all"][None, :])
    logits_all = tau * (hu @ uni["k_all_unit"].T) + uni["log_prior_offset"][None, :]
    logits_all -= logits_all.max(axis=1, keepdims=True)
    w_all = np.exp(logits_all)
    w_all /= w_all.sum(axis=1, keepdims=True)
    gates = {ax: w_all[:, uni["slices"][ax][0] : uni["slices"][ax][1]].sum(axis=1) for ax in BROAD_AXES}

    d_vecs = {}
    for ax in BROAD_AXES:
        ad = atlas[ax]
        ha = unit_or_zero(h64 - ad["mu_k"][None, :])
        logits = tau * (ha @ ad["k_unit"].T)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        blended_hc = np.einsum("tm,mcd->tcd", w, ad["h_centered"])
        r_blend = np.linalg.norm(blended_hc, axis=2).mean(axis=1)
        r_mean = w @ ad["rads"]
        gamma = np.minimum(r_mean / np.maximum(r_blend, 1e-8), GAMMA_MAX)
        w_eff = gamma[:, None] * w * ad["rads"][None, :]
        d_vecs[ax] = np.einsum("tm,md->td", w_eff, ad["bases"][:, :, 0]).astype(np.float32)
    return {"gates": gates, "d_vecs": d_vecs}


def fit_stiefel_isometry(Z_cal: np.ndarray, Y_pm1: np.ndarray, Z_test: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Strict Semi-Orthogonal Isometry V in St(4, D), V^T V = I_4 (all svals == 1.0, 1 global RMS scalar)."""
    Zc = np.asarray(Z_cal, dtype=np.float64)
    Zt = np.asarray(Z_test, dtype=np.float64)
    mu_z = Zc.mean(axis=0, keepdims=True)
    mu_y = Y_pm1.mean(axis=0, keepdims=True)
    C = (Zc - mu_z).T @ (Y_pm1 - mu_y)  # (D, 4)
    U, _, Vt = np.linalg.svd(C, full_matrices=False)
    V = U @ Vt  # (D, 4) exact polar factor -> V^T V = I_4!
    orth_err = float(np.linalg.norm(V.T @ V - np.eye(4), "fro"))
    svals = np.linalg.svd(V, compute_uv=False)
    if orth_err > 1e-10:
        raise RuntimeError(f"Stiefel orthogonality violated: {orth_err}")

    p_cal = (Zc - mu_z) @ V  # (N_cal, 4)
    p_tst = (Zt - mu_z) @ V  # (N_test, 4)
    # ONE single global RMS scalar across all 4 axes combined (NO per-axis stretching!)
    global_rms = float(np.sqrt(np.mean(p_cal ** 2)))
    u_tst = np.clip(p_tst / max(global_rms, 1e-12), -U_BIN_CLIP, U_BIN_CLIP).astype(np.float32)
    return {ax: u_tst[:, i] for i, ax in enumerate(BROAD_AXES)}, {
        "orth_fro_err": orth_err,
        "sval_min": float(svals.min()),
        "sval_max": float(svals.max()),
        "global_rms": global_rms,
    }


def fit_pca4_rigid_O4(
    Z_cal: np.ndarray, Y_pm1: np.ndarray, Z_test: np.ndarray, *, random_q: bool = False, seed: int = SEED
) -> tuple[dict[str, np.ndarray], dict]:
    """Strict O(4) orthogonal rotation on unsupervised top-4 PCA of Z_cal (ZERO labels choose subspace!)."""
    Zc = np.asarray(Z_cal, dtype=np.float64)
    Zt = np.asarray(Z_test, dtype=np.float64)
    mu_z = Zc.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Zc - mu_z, full_matrices=False)
    Pz = Vt[:4].T  # (D, 4) purely unsupervised!
    Zc4 = (Zc - mu_z) @ Pz
    Zt4 = (Zt - mu_z) @ Pz

    if random_q:
        Q = random_orthogonal(4, np.random.default_rng(seed))
    else:
        Q, _ = orthogonal_procrustes(Zc4, Y_pm1 - Y_pm1.mean(axis=0, keepdims=True))
    orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(4), "fro"))
    svals = np.linalg.svd(Q, compute_uv=False)
    if orth_err > 1e-10:
        raise RuntimeError(f"O(4) orthogonality violated: {orth_err}")

    p_cal = Zc4 @ Q
    p_tst = Zt4 @ Q
    global_rms = float(np.sqrt(np.mean(p_cal ** 2)))
    u_tst = np.clip(p_tst / max(global_rms, 1e-12), -U_BIN_CLIP, U_BIN_CLIP).astype(np.float32)
    return {ax: u_tst[:, i] for i, ax in enumerate(BROAD_AXES)}, {
        "orth_fro_err": orth_err,
        "sval_min": float(svals.min()),
        "sval_max": float(svals.max()),
        "global_rms": global_rms,
    }


def build_zero_label_rigid_arms(
    Z_cal: np.ndarray, H_cal: np.ndarray, Z_test: np.ndarray, atlas: dict, k: int = 16
) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """100% ZERO-LABEL rigid orthogonal rotation Q* in O(k) (ZeroNN -> LLM_SMILES at L75).

    Returns:
      - u_routed: dict[ax -> (N_test,)] scalar projections onto LLM's English clause directions (ZERO molecule labels!)
      - h_hat_test: (N_test, D_LLM) unit-norm rigidly rotated ZeroNN vectors in LLM L75 space for direct injection!
      - diag: orthogonality & calibration stats
    """
    chart = fit_rigid_procrustes(Z_cal, H_cal, d_proj=k)
    orth_err = float(np.linalg.norm(chart.R.T @ chart.R - np.eye(k), "fro"))
    svals = np.linalg.svd(chart.R, compute_uv=False)
    if orth_err > 1e-10:
        raise RuntimeError(f"O({k}) orthogonality violated: {orth_err}")

    # Rigidly rotate CAL and TEST ZeroNN vectors into full LLM L75 space (pure orthogonal embedding!)
    h_hat_cal = chart.transform_source(Z_cal) @ chart.Ph.T    # (N_cal, D_LLM), unit norm!
    h_hat_tst = chart.transform_source(Z_test) @ chart.Ph.T   # (N_test, D_LLM), unit norm!

    # Center on CAL mean (unlabeled!) so mean molecule offset doesn't bias all molecules to one pole
    mu_hat = h_hat_cal.mean(axis=0, keepdims=True)
    dh_cal = h_hat_cal - mu_hat
    dh_tst = h_hat_tst - mu_hat

    # Read out 4 coordinates purely via inner product against LLM's own English clause directions!
    V_cls = np.column_stack([atlas[ax]["mean_dir"] for ax in BROAD_AXES])  # (D_LLM, 4), unit cols!
    p_cal = dh_cal @ V_cls  # (N_cal, 4) — ZERO molecule labels touched!
    p_tst = dh_tst @ V_cls  # (N_test, 4)
    global_rms = float(np.sqrt(np.mean(p_cal ** 2)))
    u_tst = np.clip(p_tst / max(global_rms, 1e-12), -U_BIN_CLIP, U_BIN_CLIP).astype(np.float32)

    u_routed = {ax: u_tst[:, i] for i, ax in enumerate(BROAD_AXES)}
    # Normalize dh_tst rows to unit vectors for direct norm-matched injection
    dh_tst_u = unit_or_zero(dh_tst).astype(np.float32)
    return u_routed, dh_tst_u, {
        "k": int(k),
        "orth_fro_err": orth_err,
        "sval_min": float(svals.min()),
        "sval_max": float(svals.max()),
        "global_rms": global_rms,
    }


def make_routed_delta(routed: dict, u_map: dict[str, np.ndarray], alpha: float = ALPHA_PRIMARY) -> np.ndarray:
    """Compute float32 (T, N, D) clause-routed displacement tensor."""
    T, D = routed["d_vecs"]["arom"].shape
    N = len(u_map["arom"])
    acc = np.zeros((T, N, D), dtype=np.float32)
    for ax in BROAD_AXES:
        g = (4.0 * routed["gates"][ax])[:, None, None].astype(np.float32)
        dc = routed["d_vecs"][ax][:, None, :]  # (T, 1, D)
        u = u_map[ax][None, :, None].astype(np.float32)
        acc += g * dc * u
    return np.float32(alpha) * acc


def evaluate_fc_metrics(scores: np.ndarray, unp_scores: np.ndarray, y_test: np.ndarray) -> dict:
    """scores: (n_tmpl, N, 16), unp_scores: (n_tmpl, N, 16), y_test: (N, 4)."""
    cells_arr = np.array(CELLS_16, dtype=np.int32)  # (16, 4)
    true_cell = np.array([CELLS_16.index(tuple(row)) for row in y_test], dtype=np.int32)

    # Mean across templates (delta_lp and raw_lp)
    delta_s = scores - unp_scores
    pred_delta = np.argmax(delta_s, axis=2)  # (n_tmpl, N)
    pred_raw = np.argmax(scores, axis=2)     # (n_tmpl, N)

    joint_delta_per_mol = np.mean(pred_delta == true_cell[None, :], axis=0)  # (N,)
    joint_raw_per_mol = np.mean(pred_raw == true_cell[None, :], axis=0)      # (N,)

    ax_delta = {}
    ax_raw = {}
    for ai, ax in enumerate(BROAD_AXES):
        ax_delta[ax] = float(np.mean(cells_arr[pred_delta, ai] == y_test[None, :, ai]))
        ax_raw[ax] = float(np.mean(cells_arr[pred_raw, ai] == y_test[None, :, ai]))

    # True-cell delta_lp margin (mean across templates)
    n_t, N, _ = scores.shape
    true_dlp = np.mean([delta_s[t, np.arange(N), true_cell] for t in range(n_t)], axis=0)
    mean_other_dlp = (np.mean(delta_s, axis=0).sum(axis=1) - true_dlp) / 15.0
    margin_per_mol = true_dlp - mean_other_dlp

    return {
        "delta_lp_joint_16": float(np.mean(joint_delta_per_mol)),
        "raw_lp_joint_16": float(np.mean(joint_raw_per_mol)),
        "delta_lp_mean_axis": float(np.mean(list(ax_delta.values()))),
        "raw_lp_mean_axis": float(np.mean(list(ax_raw.values()))),
        "delta_lp_per_axis": ax_delta,
        "raw_lp_per_axis": ax_raw,
        "mean_true_cell_margin": float(np.mean(margin_per_mol)),
        "_joint_delta_vec": joint_delta_per_mol,
        "_margin_vec": margin_per_mol,
    }


def score_tail_fast_mps(
    model,
    tail_ctx: dict,
    hdr_len: int,
    cut_layer: int,
    delta_tbd: np.ndarray | None,
    batch_size: int,
    device,
) -> np.ndarray:
    """Exact tail-layer continuation scorer using fused cross_entropy (identical to score_continuation_tail_batched, lower MPS peak)."""
    import torch
    import torch.nn.functional as F

    base_inp = tail_ctx["base_inp"]
    T_full = tail_ctx["T_full"]
    N = 1 if delta_tbd is None else delta_tbd.shape[1]
    scores = np.zeros(N, dtype=np.float32)
    n_layers = len(model.model.layers)
    norm_fn = getattr(model.model, "norm", None)
    T_cont = T_full - hdr_len
    target_1d = base_inp[hdr_len:T_full]

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            B = b1 - b0
            pad = batch_size - B
            h = tail_ctx["h_cut"].clone()
            if delta_tbd is not None:
                db = delta_tbd[:, b0:b1, :]
                if pad > 0:
                    db = np.concatenate([db, np.repeat(db[:, :1, :], pad, axis=1)], axis=1)
                db_t = torch.from_numpy(np.ascontiguousarray(db.transpose(1, 0, 2))).to(device=device, dtype=torch.float32)
                h[:, hdr_len:, :] = (h[:, hdr_len:, :].to(torch.float32) + db_t).to(h.dtype)
            for li in range(cut_layer, n_layers):
                out_b = model.model.layers[li](h, *tail_ctx["tail_args"][li], **tail_ctx["tail_kwargs"][li])
                h = out_b[0] if isinstance(out_b, tuple) else out_b
            if norm_fn is not None:
                h = norm_fn(h)
            shift_logits = model.lm_head(h[:B, hdr_len - 1 : T_full - 1, :]).to(torch.float32)
            tgt = target_1d.unsqueeze(0).expand(B, -1).reshape(-1)
            nll = F.cross_entropy(shift_logits.reshape(B * T_cont, -1), tgt, reduction="none").reshape(B, T_cont)
            scores[b0:b1] = (-nll.mean(dim=1)).cpu().numpy()
            del shift_logits, nll
    return scores


def run_model_causal(model_key: str, bundle_dir: Path, cache_dir: Path, out_dir: Path) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = LOCAL_MODELS[model_key]
    snap = Path(spec["snapshot"])
    cut_layer = depth_layer_map(spec["layers"])["L75"]
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32

    texts = json.loads((bundle_dir / "texts.json").read_text())
    tb = texts["broad"]
    npz = np.load(bundle_dir / "molecular_l21.npz")
    hid = np.load(cache_dir / f"hidden_{model_key}.npz")

    # Exact balanced 5-per-cell stratified subset from locked broad_fg_test_idx (80 unseen molecules, zero cherry-picking)
    fg_all = npz["broad_fg_test_idx"].astype(np.int64)
    y_all_fg = npz["broad_test_y"][fg_all].astype(np.int32)
    sel_pos = []
    for cell in CELLS_16:
        hits = np.where(np.all(y_all_fg == np.array(cell, dtype=np.int32)[None, :], axis=1))[0]
        if len(hits) < N_PER_CELL:
            raise RuntimeError(f"Cell {cell} has only {len(hits)} molecules in broad_fg_test_idx")
        sel_pos.extend(hits[:N_PER_CELL].tolist())
    fg_idx = fg_all[np.array(sel_pos, dtype=np.int64)]  # 80 stratified unseen molecules (5/cell)
    Z_cal_live = npz["broad_cal_live"].astype(np.float64)
    Z_tst_live = npz["broad_test_live"][fg_idx].astype(np.float64)
    Z_cal_stat = npz["broad_cal_static"].astype(np.float64)
    Z_tst_stat = npz["broad_test_static"][fg_idx].astype(np.float64)
    H_cal_L75 = hid["broad_cal__L75"].astype(np.float64)
    y_cal = npz["broad_cal_y"].astype(np.int32)
    y_tst = npz["broad_test_y"][fg_idx].astype(np.int32)
    Y_cal_pm1 = 2.0 * y_cal.astype(np.float64) - 1.0

    t0 = time.time()
    print(f"\n=== [M2D-L22 Part 2] Loading {model_key} ({spec['repo']}) on {device} (cut_layer={cut_layer}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(str(snap), local_files_only=True, dtype=dtype).to(device)
    mdl.eval()

    atlas, geom_diag = build_base_broad_atlas(mdl, tok, tb, cut_layer, device)
    print(f"[{model_key}] Built base-model 4-axis semantic atlas (clause angles={geom_diag['mean_clause_principal_angles_deg']})", flush=True)

    # Construct all molecular bridge arms strictly on CAL -> 160 unseen TEST!
    u_ridge = {
        ax: fit_binary_direction(Z_cal_live, Y_cal_pm1[:, ai], Z_tst_live, lam=LAM_BIN)
        for ai, ax in enumerate(BROAD_AXES)
    }
    u_stief_live, diag_stief_live = fit_stiefel_isometry(Z_cal_live, Y_cal_pm1, Z_tst_live)
    u_stief_stat, diag_stief_stat = fit_stiefel_isometry(Z_cal_stat, Y_cal_pm1, Z_tst_stat)
    u_pca4_live, diag_pca4 = fit_pca4_rigid_O4(Z_cal_live, Y_cal_pm1, Z_tst_live, random_q=False)
    u_rand_q, diag_rand = fit_pca4_rigid_O4(Z_cal_live, Y_cal_pm1, Z_tst_live, random_q=True, seed=det_seed(SEED, "randq", model_key))
    u_zlab_routed, h_hat_zlab_dir, diag_zlab = build_zero_label_rigid_arms(Z_cal_live, H_cal_L75, Z_tst_live, atlas, k=16)

    # Stratified balanced label-shuffled Stiefel control
    rng_sh = np.random.default_rng(det_seed(SEED, "shuf_stief", model_key))
    Y_shuf = Y_cal_pm1.copy()
    for ai in range(4):
        for val in (-1.0, 1.0):
            idx = np.where(Y_cal_pm1[:, ai] == val)[0]
            half = len(idx) // 2
            fl = rng_sh.permutation(np.concatenate([np.ones(half), -np.ones(len(idx) - half)]))
            Y_shuf[idx, ai] *= fl
    u_shuf_stief, _ = fit_stiefel_isometry(Z_cal_live, Y_shuf, Z_tst_live)
    # Deduplicated 16-cell oracle directions (expanded back to N=80 by true cell -> 4x fewer passes!)
    cells_arr = np.array(CELLS_16, dtype=np.int32)
    true_cell_idx = np.array([CELLS_16.index(tuple(r)) for r in y_tst], dtype=np.int64)
    u_oracle_16 = {ax: (2.0 * cells_arr[:, ai] - 1.0).astype(np.float32) for ai, ax in enumerate(BROAD_AXES)}

    # Mandatory tail-vs-full equivalence & zero-alpha preflight before scoring
    pf_txt = build_broad_candidate_text(tb, TEMPLATES_BALANCED[0], 0, 0, 0, 0)
    pf_ids, pf_hdr = tokenize_base_with_header(tok, tb["fc_user_prompt"], pf_txt)
    pf_tail = capture_tail_context(mdl, pf_ids, cut_layer, BATCH_SIZE, device)
    pf_h_neu = pf_tail["h_cut"][0, pf_hdr:, :].to(torch.float32).cpu().numpy()
    pf_routed = route_tokens_4ax(atlas, pf_h_neu)
    pf_delta = make_routed_delta(pf_routed, {ax: u_ridge[ax][:BATCH_SIZE] for ax in BROAD_AXES})
    sc_tail_act = score_tail_fast_mps(mdl, pf_tail, pf_hdr, cut_layer, pf_delta, BATCH_SIZE, device)
    sc_full_act = score_continuation_batched(mdl, pf_ids, pf_hdr, cut_layer, pf_delta, BATCH_SIZE, device)
    sc_tail_zero = score_tail_fast_mps(mdl, pf_tail, pf_hdr, cut_layer, np.zeros_like(pf_delta), BATCH_SIZE, device)
    sc_tail_unp = score_tail_fast_mps(mdl, pf_tail, pf_hdr, cut_layer, None, BATCH_SIZE, device)
    pf_err = float(np.max(np.abs(sc_tail_act - sc_full_act)))
    pf_zero_err = float(np.max(np.abs(sc_tail_zero - sc_tail_unp)))
    pf_move = float(np.max(np.abs(sc_tail_act - sc_tail_unp)))
    print(f"[{model_key}] Preflight: tail_vs_full_err={pf_err:.3e}, zero_alpha_err={pf_zero_err:.3e}, active_move={pf_move:.3f}", flush=True)
    if pf_err > 0.25 or pf_zero_err > 1e-4 or pf_move < 1e-3:
        raise RuntimeError(f"[{model_key}] Preflight failed: err={pf_err}, zero={pf_zero_err}, move={pf_move}")
    del pf_tail

    arm_specs = [
        ("unpatched", None),
        ("ridge_W_live", u_ridge),
        ("rigid_stiefel_live", u_stief_live),
        ("rigid_stiefel_static", u_stief_stat),
        ("rigid_pca4_live", u_pca4_live),
        ("rigid_Q_zero_label_routed", u_zlab_routed),
        ("rigid_Q_zero_label_direct", "DIRECT_ZLAB"),
        ("random_Q_live", u_rand_q),
        ("shuf_stiefel_live", u_shuf_stief),
        ("oracle_16", "ORACLE_16"),
    ]
    N_tst = len(fg_idx)
    scores_by_arm = {name: np.empty((len(TEMPLATES_BALANCED), N_tst, 16), dtype=np.float32) for name, _ in arm_specs}

    for ti, tname in enumerate(TEMPLATES_BALANCED):
        t_tp = time.time()
        for ci, (a, p, n, h) in enumerate(CELLS_16):
            cand_txt = build_broad_candidate_text(tb, tname, a, p, n, h)
            full_ids, hdr_len = tokenize_base_with_header(tok, tb["fc_user_prompt"], cand_txt)
            tail_ctx = capture_tail_context(mdl, full_ids, cut_layer, BATCH_SIZE, device)
            h_neu = tail_ctx["h_cut"][0, hdr_len:, :].to(torch.float32).cpu().numpy()
            routed = route_tokens_4ax(atlas, h_neu)

            # Precompute ridge reference norms per (T, N) so direct zero-label arm is strictly norm-matched!
            delta_ridge_ref = make_routed_delta(routed, u_ridge)
            ref_norms = np.linalg.norm(delta_ridge_ref, axis=2, keepdims=True)  # (T, N, 1)

            for arm_name, payload in arm_specs:
                if payload is None:
                    sc = score_tail_fast_mps(mdl, tail_ctx, hdr_len, cut_layer, None, BATCH_SIZE, device)
                    scores_by_arm[arm_name][ti, :, ci] = sc[0]
                elif payload == "ORACLE_16":
                    delta_o = make_routed_delta(routed, u_oracle_16)
                    sc16 = score_tail_fast_mps(mdl, tail_ctx, hdr_len, cut_layer, delta_o, BATCH_SIZE, device)
                    scores_by_arm[arm_name][ti, :, ci] = sc16[true_cell_idx]
                elif payload == "DIRECT_ZLAB":
                    # Pure rigidly rotated ZeroNN vector Q* z_test injected uniformly across answer tokens, norm-matched!
                    delta_dir = (ref_norms * h_hat_zlab_dir[None, :, :]).astype(np.float32)
                    sc = score_tail_fast_mps(mdl, tail_ctx, hdr_len, cut_layer, delta_dir, BATCH_SIZE, device)
                    scores_by_arm[arm_name][ti, :, ci] = sc
                else:
                    delta_a = delta_ridge_ref if arm_name == "ridge_W_live" else make_routed_delta(routed, payload)
                    sc = score_tail_fast_mps(mdl, tail_ctx, hdr_len, cut_layer, delta_a, BATCH_SIZE, device)
                    scores_by_arm[arm_name][ti, :, ci] = sc
            del tail_ctx
            if device.type == "mps":
                torch.mps.empty_cache()
            if (ci + 1) % 4 == 0 or ci == 0:
                print(f"    [{model_key}] {tname} cand {ci+1}/16 done ({time.time()-t_tp:.1f}s elapsed)", flush=True)
        print(f"  [{model_key}] Template {ti+1}/{len(TEMPLATES_BALANCED)} ({tname}) done in {time.time()-t_tp:.1f}s", flush=True)

    # Save raw scores NPZ
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"causal_scores_{model_key}.npz", **scores_by_arm)

    # Evaluate every arm + paired cluster-bootstrap CIs vs controls!
    clusters = np.arange(N_tst, dtype=np.int64)
    unp = scores_by_arm["unpatched"]
    arm_metrics = {}
    vecs = {}
    for arm_name, _ in arm_specs:
        m = evaluate_fc_metrics(scores_by_arm[arm_name], unp, y_tst)
        vecs[arm_name] = (m.pop("_joint_delta_vec"), m.pop("_margin_vec"))
        arm_metrics[arm_name] = m
        print(
            f"  [{model_key}] {arm_name:26s} | delta16={m['delta_lp_joint_16']:6.2%} "
            f"(mean_ax={m['delta_lp_mean_axis']:6.2%}, raw16={m['raw_lp_joint_16']:6.2%}, margin={m['mean_true_cell_margin']:+.3f})",
            flush=True,
        )

    contrasts = {
        "stiefel_live_vs_shuf_joint": cluster_paired_test(vecs["rigid_stiefel_live"][0], vecs["shuf_stiefel_live"][0], clusters, n_boot=5000, seed=SEED + 1),
        "stiefel_live_vs_ridge_joint": cluster_paired_test(vecs["rigid_stiefel_live"][0], vecs["ridge_W_live"][0], clusters, n_boot=5000, seed=SEED + 2),
        "stiefel_live_vs_static_joint": cluster_paired_test(vecs["rigid_stiefel_live"][0], vecs["rigid_stiefel_static"][0], clusters, n_boot=5000, seed=SEED + 3),
        "pca4_live_vs_random_Q_joint": cluster_paired_test(vecs["rigid_pca4_live"][0], vecs["random_Q_live"][0], clusters, n_boot=5000, seed=SEED + 4),
        "zlab_routed_vs_random_Q_joint": cluster_paired_test(vecs["rigid_Q_zero_label_routed"][0], vecs["random_Q_live"][0], clusters, n_boot=5000, seed=SEED + 5),
        "zlab_routed_vs_shuf_joint": cluster_paired_test(vecs["rigid_Q_zero_label_routed"][0], vecs["shuf_stiefel_live"][0], clusters, n_boot=5000, seed=SEED + 6),
        "zlab_direct_vs_random_Q_margin": cluster_paired_test(vecs["rigid_Q_zero_label_direct"][1], vecs["random_Q_live"][1], clusters, n_boot=5000, seed=SEED + 7),
    }

    del mdl, tok
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    res_m = {
        "model_key": model_key,
        "repo": spec["repo"],
        "cut_layer": cut_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "preflight": {"tail_vs_full_err": pf_err, "zero_alpha_err": pf_zero_err, "active_move": pf_move},
        "geom_diag": geom_diag,
        "orthogonality_audits": {
            "rigid_stiefel_live": diag_stief_live,
            "rigid_stiefel_static": diag_stief_stat,
            "rigid_pca4_live": diag_pca4,
            "rigid_Q_zero_label": diag_zlab,
            "random_Q_live": diag_rand,
        },
        "arms": arm_metrics,
        "contrasts": contrasts,
    }
    (out_dir / f"part2_summary_{model_key}.json").write_text(json.dumps(res_m, indent=2))
    return res_m


def main() -> None:
    ap = argparse.ArgumentParser(description="M2D-L22 Part 2: Causal Steering Under Strict Rigid Orthogonal Rotation Q*")
    ap.add_argument("--bundle-dir", type=Path, default=Path("/Volumes/WOVEN/platonic-manifolds-cache/m2d_l21_20261225/bundle"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/Volumes/WOVEN/platonic-manifolds-cache/m2d_l22_20261226"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "molecular_2d_rigid_rotation")
    ap.add_argument("--models", nargs="+", default=["olmo7", "qwen7"])
    args = ap.parse_args()

    out = {"experiment": "M2D-L22-Part2", "evidence_tier": "PRELIMINARY / EXPLORATORY", "seed": SEED, "templates": list(TEMPLATES_BALANCED), "models": {}}
    for mk in args.models:
        out["models"][mk] = run_model_causal(mk, args.bundle_dir, args.cache_dir, args.out_dir)

    out_json = args.out_dir / "part2_causal_rigid_steering_summary.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\n=== M2D-L22 Part 2 COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
