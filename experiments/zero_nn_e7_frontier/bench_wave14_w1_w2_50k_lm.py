#!/usr/bin/env python3
"""
Wave 14 Empirical Suite — Pillars W1 & W2 on Full 50,257-Token WikiText-103 (`zero_nn v0.6.0`).

Exact apples-to-apples transition alignment with CONV-013 & CONV-014:
  - 60 real Wikipedia val articles -> exact 242,366 transitions
  - 60 real Wikipedia test articles -> 20 strictly article-disjoint chunks -> exact 277,498 transitions

Single-pass batched MKN-4 evaluation computes `log(P_mkn4)` ONCE per batch and scores
all sweep/test arms simultaneously on MPS with exact float64 CPU64 parity & normalization audits.

Zero neural networks, zero backpropagation, zero autograd, zero SGD.
All hyperparameters locked strictly on `train`+`val` (saved to `val_calibration_wave14_50k_lm.json`)
BEFORE evaluating `test` (saved to `results_wave14_w1_w2_50k_lm.json`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
PREV_CAL_JSON = ROOT / "val_calibration_organ4_procrustes_50k.json"
PREREG_MD = ROOT / "PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md"
CAL_OUT_JSON = ROOT / "val_calibration_wave14_50k_lm.json"
TEST_OUT_JSON = ROOT / "results_wave14_w1_w2_50k_lm.json"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
GPT2_SNAP = HF_HUB / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn import (
    build_centered_semantic_atlas,
    build_true_recursive_mkn4_prob_batch,
    fit_base_sector_operators_single_stage,
    fit_true_recursive_mkn4_eval_tables,
    holm_adjust,
    rollout_causal_semantic_base,
    rollout_continuous_curve_with_pivots,
    score_gibbs_fiber_bundle_cpu64,
    spectral_fiber_dimensions,
    truncate_atlas_subspace,
)
from bench_fiber_bundle_50k_lm import (
    EOS_ID,
    V,
    group_articles_with_meta,
    make_fiber_vec,
    partition_articles_into_20_chunks,
    sha256_file,
    solve_uw_banks,
)
from organ4_pillar1_r_super_npd import exact_wilcoxon_signed_rank_two_sided


def roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.bool_)
    sc = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(yt))
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    sc_s = sc[order]
    yt_s = yt[order]
    n = len(sc_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sc_s[j] == sc_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    u = float(np.sum(ranks[yt_s])) - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


def rollout_articles_wave14_aligned(
    articles: List[Dict[str, Any]],
    U_sem: np.ndarray,
    *,
    decay_lambda: float = 0.995,
    V_sm: Optional[np.ndarray] = None,
    eps_sm: float = 1.0,
    adaptive_lambda_lo: Optional[float] = None,
    pivot_deflection_thresh: Optional[float] = None,
) -> Dict[str, Any]:
    tok_parts: List[np.ndarray] = []
    p2_l, p1_l, cur_l, tgt_l, pos_l, para_l = [], [], [], [], [], []
    cursor = 0
    for art in articles:
        for bi, blk in enumerate(art["blocks"]):
            b_arr = np.asarray(blk, dtype=np.int64)
            L = len(b_arr)
            if L == 0:
                continue
            tok_parts.append(b_arr)
            if L >= 4:
                js = np.arange(1, L - 1, dtype=np.int64)
                p1_b = b_arr[js - 1]
                cur_b = b_arr[js]
                tgt_b = b_arr[js + 1]
                p2_b = np.where(js >= 2, b_arr[js - 2], -1)
                pos_b = cursor + js
                para_b = np.zeros(len(js), dtype=np.bool_)
                if bi > 0:
                    para_b[0] = True
                p2_l.append(p2_b)
                p1_l.append(p1_b)
                cur_l.append(cur_b)
                tgt_l.append(tgt_b)
                pos_l.append(pos_b)
                para_l.append(para_b)
            cursor += L
        tok_parts.append(np.array([EOS_ID], dtype=np.int64))
        cursor += 1

    toks_stream = np.concatenate(tok_parts)
    pos = np.concatenate(pos_l)
    curve = rollout_continuous_curve_with_pivots(
        toks_stream, U_sem, decay_lambda=decay_lambda, eos_id=EOS_ID,
        V_sm=V_sm, eps_sm=eps_sm,
        adaptive_lambda_lo=adaptive_lambda_lo,
        pivot_deflection_thresh=pivot_deflection_thresh,
    )
    return {
        "toks_stream": toks_stream,
        "pos": pos,
        "p2": np.concatenate(p2_l).astype(np.int32),
        "p1": np.concatenate(p1_l).astype(np.int32),
        "cur": np.concatenate(cur_l).astype(np.int32),
        "tgt": np.concatenate(tgt_l).astype(np.int32),
        "is_para_start": np.concatenate(para_l),
        "B_curve": curve["B_curve"][pos].astype(np.float32),
        "deflection_norm": curve["deflection_norm"][pos],
        "sm_innovation": curve["sm_innovation"][pos],
    }


def compute_sector_syntax_fiber(
    B_cur: np.ndarray,
    p1: np.ndarray,
    U_out: np.ndarray,
    centroids: np.ndarray,
    R_sectors: np.ndarray,
) -> np.ndarray:
    B64 = np.asarray(B_cur, dtype=np.float64)
    sec_idx = np.argmax(B64 @ centroids.T, axis=1).astype(np.int32)
    N, d = len(p1), U_out.shape[1]
    out = np.empty((N, d), dtype=np.float32)
    for k in range(len(R_sectors)):
        m = sec_idx == k
        if np.any(m):
            rot = U_out[p1[m]].astype(np.float64) @ R_sectors[k]
            rn = np.linalg.norm(rot, axis=1, keepdims=True)
            out[m] = np.where(rn > 1e-12, rot / np.maximum(rn, 1e-12), 0.0).astype(np.float32)
    return out


def build_sparse_article_cache_rows(
    toks_stream: np.ndarray,
    eval_pos: np.ndarray,
    decay: float,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    N = len(eval_pos)
    pos_map = {int(p): i for i, p in enumerate(eval_pos.tolist())}
    rows_k: List[Optional[np.ndarray]] = [None] * N
    rows_v: List[Optional[np.ndarray]] = [None] * N
    counts: Dict[int, float] = {}
    scale = 1.0
    total_scaled = 0.0
    for t in range(len(toks_stream)):
        wid = int(toks_stream[t])
        if wid == EOS_ID:
            counts.clear()
            scale = 1.0
            total_scaled = 0.0
            continue
        scale *= decay
        if scale < 1e-20:
            for k in list(counts.keys()):
                counts[k] *= scale
            total_scaled *= scale
            scale = 1.0
        inv_s = 1.0 / scale
        counts[wid] = counts.get(wid, 0.0) + inv_s
        total_scaled += inv_s
        ev_i = pos_map.get(t)
        if ev_i is not None and total_scaled > 0.0:
            ks = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
            vs64 = np.fromiter(counts.values(), dtype=np.float64, count=len(counts)) / total_scaled
            vs = vs64.astype(np.float32)
            rows_k[ev_i] = ks
            rows_v[ev_i] = vs
    return rows_k, rows_v


@torch.no_grad()
def score_standalone_mps(
    B_sem: np.ndarray,
    F_fib: np.ndarray,
    targets: np.ndarray,
    W_in: np.ndarray,
    log_uni: np.ndarray,
    *,
    beta_base: float,
    beta_fib: float,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    N = len(targets)
    nlls = np.empty(N, dtype=np.float64)
    W_t = torch.from_numpy(W_in.astype(np.float32)).to(device)
    lu_t = torch.from_numpy(log_uni.astype(np.float32)).to(device).unsqueeze(0)
    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        bt = torch.from_numpy(B_sem[s0:s1].astype(np.float32)).to(device)
        ft = torch.from_numpy(F_fib[s0:s1].astype(np.float32)).to(device)
        logits = lu_t + (float(beta_base) * bt + float(beta_fib) * ft) @ W_t.T
        lse = torch.logsumexp(logits, dim=1)
        tgt_t = torch.from_numpy(targets[s0:s1].astype(np.int64)).to(device)
        nlls[s0:s1] = (lse - logits[torch.arange(s1 - s0, device=device), tgt_t]).cpu().numpy().astype(np.float64)
        del bt, ft, logits, lse, tgt_t
    return nlls


@torch.no_grad()
def sweep_standalone_grid_mps(
    B_sem: np.ndarray,
    F_fib: np.ndarray,
    targets: np.ndarray,
    W_in: np.ndarray,
    log_uni: np.ndarray,
    bb_grid: List[float],
    bf_grid: List[float],
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[float, float, float]:
    N = len(targets)
    W_t = torch.from_numpy(W_in.astype(np.float32)).to(device)
    lu_t = torch.from_numpy(log_uni.astype(np.float32)).to(device).unsqueeze(0)
    pairs = [(bb, bf) for bb in bb_grid for bf in bf_grid]
    nll_sums = np.zeros(len(pairs), dtype=np.float64)
    for bi_idx, s0 in enumerate(range(0, N, batch_size)):
        s1 = min(N, s0 + batch_size)
        ar = torch.arange(s1 - s0, device=device)
        tgt_t = torch.from_numpy(targets[s0:s1].astype(np.int64)).to(device)
        db = torch.from_numpy(B_sem[s0:s1].astype(np.float32)).to(device) @ W_t.T
        df = torch.from_numpy(F_fib[s0:s1].astype(np.float32)).to(device) @ W_t.T
        b_sums = torch.empty(len(pairs), dtype=torch.float32, device=device)
        for pi, (bb, bf) in enumerate(pairs):
            logits = lu_t + float(bb) * db + float(bf) * df
            lse = torch.logsumexp(logits, dim=1)
            b_sums[pi] = (lse - logits[ar, tgt_t]).sum()
            del logits, lse
        nll_sums += b_sums.cpu().numpy().astype(np.float64)
        del db, df, b_sums, tgt_t, ar
        if device.type == "mps" and (bi_idx + 1) % 32 == 0:
            torch.mps.empty_cache()
    best_i = int(np.argmin(nll_sums))
    return float(pairs[best_i][0]), float(pairs[best_i][1]), float(np.exp(nll_sums[best_i] / float(N)))


def paired_wilcoxon_report(a: np.ndarray, b: np.ndarray, higher_is_better: bool = False) -> Dict[str, Any]:
    diff = (a - b) if higher_is_better else (b - a)
    p_raw = float(exact_wilcoxon_signed_rank_two_sided(diff))
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_gain": float(np.mean(diff)),
        "wins": int(np.sum(diff > 0)),
        "ties": int(np.sum(diff == 0)),
        "losses": int(np.sum(diff < 0)),
        "p_raw": p_raw,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Wave 14 W1/W2 Single-Pass] Starting on device={device} (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)

    tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    tok_bundle = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    tr_toks = tok_bundle["train"].numpy().astype(np.int32)
    val_toks_raw = tok_bundle["val"].numpy().astype(np.int32)
    te_toks_raw = tok_bundle["test"].numpy().astype(np.int32)
    del tok_bundle

    atlas_path = CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"
    uw_path = CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz"
    atlas = np.load(atlas_path)
    U_out = atlas["U_out"].astype(np.float32)
    W_in = atlas["W_in"].astype(np.float32)
    W_unit = W_in / np.maximum(np.linalg.norm(W_in, axis=1, keepdims=True), 1e-12)
    W_t_dev = torch.from_numpy(W_unit.T.copy()).to(device)  # (128, V)
    prev_cal = json.loads(PREV_CAL_JSON.read_text())
    prev_hp = prev_cal["locked_hyperparameters"]

    train_uni = np.bincount(tr_toks, minlength=V).astype(np.int64)
    uni_no_eos = train_uni.copy()
    uni_no_eos[EOS_ID] = 0
    log_uni = np.log((uni_no_eos.astype(np.float64) + 1.0) / float(uni_no_eos.sum() + V)).astype(np.float32)
    uni_surprisal_tbl = -log_uni.astype(np.float64)

    active_mask = np.linalg.norm(U_out, axis=1) > 1e-12
    U_cent, sif_w, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=float("inf"), center=True)

    bank_uw = solve_uw_banks(uw_path, prev_hp)
    t2s = bank_uw["tok_to_slot"]
    R_proc = bank_uw["R_proc"]
    a_proc_sa = float(prev_hp["alpha_lm_proc"])  # 0.45

    val_articles = group_articles_with_meta(val_toks_raw, tok)
    test_articles = group_articles_with_meta(te_toks_raw, tok)
    assert len(val_articles) == 60 and len(test_articles) == 60
    test_chunks = partition_articles_into_20_chunks(test_articles, n_chunks=20)

    # =========================================================================
    # PILLAR W1 — SPECTRAL FIBER-ROUTING OVERHEAD (TRAIN/VAL MEASUREMENTS)
    # =========================================================================
    print("\n--- [Pillar W1] Exact Wave 14 Thm 1 Spectral Dimensions ---", flush=True)
    uw_dat = np.load(uw_path)
    M_glob = uw_dat["M_glob"].astype(np.float64)
    del uw_dat

    spec_U_cent = spectral_fiber_dimensions(U_cent[active_mask])
    spec_W_unit = spectral_fiber_dimensions(W_unit[active_mask])
    spec_M_glob = spectral_fiber_dimensions(M_glob)
    V_sm_32 = truncate_atlas_subspace(U_cent[active_mask], U_cent, W_unit, rank=32)["V_r"]

    val_ev = rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=0.995, V_sm=V_sm_32, eps_sm=1.0)
    N_val = len(val_ev["tgt"])
    assert N_val == 242366, f"Expected 242,366 val transitions, got {N_val}"
    spec_B_val = spectral_fiber_dimensions(val_ev["B_curve"])

    d_eff_U = float(spec_U_cent["d_eff"])
    d_tot_U = float(spec_U_cent["d_total"])
    w1_ranks = {
        "r_half_deff": max(2, int(math.floor(d_eff_U / 2.0))),
        "r_deff": max(4, int(math.floor(d_eff_U))),
        "r_dtotal": min(127, max(8, int(math.floor(d_tot_U)))),
        "r_full": 128,
    }
    print(
        f"  U_cent: d_eff={d_eff_U:.2f}, d_total={d_tot_U:.2f}, M={spec_U_cent['fiber_multiplier']:.3f}x | "
        f"W_unit: d_eff={spec_W_unit['d_eff']:.2f}, d_total={spec_W_unit['d_total']:.2f}, M={spec_W_unit['fiber_multiplier']:.3f}x | "
        f"B_val_traj: d_eff={spec_B_val['d_eff']:.2f}, d_total={spec_B_val['d_total']:.2f}, M={spec_B_val['fiber_multiplier']:.3f}x | "
        f"M_glob: d_eff={spec_M_glob['d_eff']:.2f}, d_total={spec_M_glob['d_total']:.2f}, M={spec_M_glob['fiber_multiplier']:.3f}x",
        flush=True,
    )

    val_sub_n = 60000
    F_val_sa_full = make_fiber_vec(U_out, val_ev["p1"], val_ev["cur"], t2s, R_proc, a_proc_sa)
    F_val_hyb_full = make_fiber_vec(U_out, val_ev["p1"], val_ev["cur"], t2s, R_proc, 1.0)
    w1_val_cal: Dict[str, Any] = {}
    w1_trunc_objs: Dict[str, Dict[str, Any]] = {}
    bb_grid_w1 = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
    bf_grid_w1 = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
    val_art_blocks = [a["blocks"] for a in val_articles]

    for r_name, r_val in w1_ranks.items():
        if r_val < 128:
            tr_obj = truncate_atlas_subspace(U_cent[active_mask], U_cent, W_unit, rank=r_val)
            U_r = tr_obj["U_proj"].astype(np.float32)
            W_r = tr_obj["W_proj"].astype(np.float32)
            V_r = tr_obj["V_r"].astype(np.float32)
            F_r_val = F_val_sa_full[:val_sub_n] @ V_r
            F_r_val /= np.maximum(np.linalg.norm(F_r_val, axis=1, keepdims=True), 1e-12)
            _, _, _, _, B_r_all = rollout_causal_semantic_base(val_art_blocks, U_r, sif_w, decay_lambda=0.995)
            B_r_val = B_r_all[:val_sub_n]
            lost_e = tr_obj["lost_energy_frac"]
        else:
            tr_obj = {"rank": 128, "V_r": np.eye(128, dtype=np.float32), "U_proj": U_cent, "W_proj": W_unit, "kept_energy_frac": 1.0, "lost_energy_frac": 0.0}
            W_r = W_unit
            F_r_val = F_val_sa_full[:val_sub_n]
            B_r_val = val_ev["B_curve"][:val_sub_n]
            lost_e = 0.0
        w1_trunc_objs[r_name] = tr_obj
        b_bb, b_bf, best_ppl = sweep_standalone_grid_mps(
            B_r_val, F_r_val, val_ev["tgt"][:val_sub_n], W_r, log_uni, bb_grid_w1, bf_grid_w1, device=device,
        )
        w1_val_cal[r_name] = {
            "rank": r_val,
            "lost_energy_frac": float(lost_e),
            "best_bb": b_bb,
            "best_bf": b_bf,
            "val_ppl_60k": best_ppl,
            "hit_edge": bool(b_bb in (bb_grid_w1[0], bb_grid_w1[-1]) or b_bf in (bf_grid_w1[0], bf_grid_w1[-1])),
        }
        print(f"  W1 val {r_name:12s} (r={r_val:3d}, lostE={lost_e:.4f}): bb={b_bb}, bf={b_bf} -> val60k PPL={best_ppl:.2f}", flush=True)

    # =========================================================================
    # PILLAR W2 — SINGLE-PASS BATCHED VAL CALIBRATION (EXACT RECURSIVE MKN-4)
    # =========================================================================
    print("\n--- [Pillar W2] Fitting exact 4-level recursive Chen-Goodman MKN-4 on val ---", flush=True)
    t_mkn = time.perf_counter()
    mkn4_val = fit_true_recursive_mkn4_eval_tables(
        tr_toks, val_ev["p2"], val_ev["p1"], val_ev["cur"], vocab_size=V, eos_id=EOS_ID
    )
    print(f"  Built val true recursive MKN-4 in {time.perf_counter() - t_mkn:.1f}s (4g={mkn4_val.n_unique_train_4grams:,})", flush=True)

    val_def_m = float(np.mean(val_ev["deflection_norm"]))
    val_def_s = float(np.std(val_ev["deflection_norm"]) + 1e-12)
    val_sm_m = float(np.mean(val_ev["sm_innovation"]))
    val_sm_s = float(np.std(val_ev["sm_innovation"]) + 1e-12)
    val_pgeo = (val_ev["deflection_norm"] - val_def_m) / val_def_s + (val_ev["sm_innovation"] - val_sm_m) / val_sm_s
    val_auroc_pgeo = roc_auc_binary(val_ev["is_para_start"], val_pgeo)
    val_auroc_surp = roc_auc_binary(val_ev["is_para_start"], uni_surprisal_tbl[val_ev["cur"]])
    print(f"  W2-a val boundary AUROC (n_pos={int(np.sum(val_ev['is_para_start']))}): P_geo={val_auroc_pgeo:.4f}, unigram_surp={val_auroc_surp:.4f}", flush=True)

    # Pre-fit K=16 base-sector vertical O(128) fibers on 2.0M train slice (train-only!)
    print("  Fitting K=16 single-stage-shrunk base-sector fibers on 2.0M train slice...", flush=True)
    tr_slice = tr_toks[:2_000_000].astype(np.int64)
    curve_tr = rollout_continuous_curve_with_pivots(tr_slice, U_cent, decay_lambda=0.995, eos_id=EOS_ID)
    tr_ok = (tr_slice[:-2] != EOS_ID) & (tr_slice[1:-1] != EOS_ID) & (tr_slice[2:] != EOS_ID)
    idx_tr = np.flatnonzero(tr_ok) + 1
    idx_sub = idx_tr[:: max(1, len(idx_tr) // 300_000)]
    B_sub = curve_tr["B_curve"][idx_sub]
    U_prev_sub = U_out[tr_slice[idx_sub - 1]].astype(np.float64)
    W_next_sub = W_unit[tr_slice[idx_sub + 1]].astype(np.float64)
    del curve_tr
    sh_lams = [1e3, 1e4, 1e5, 1e6]
    sec_models = {
        sl: fit_base_sector_operators_single_stage(B_sub, U_prev_sub, W_next_sub, n_sectors=16, shrink_lambda=sl, seed=14002)
        for sl in sh_lams
    }
    F_val_secs = {
        sl: compute_sector_syntax_fiber(val_ev["B_curve"], val_ev["p1"], U_out, m["centroids"], m["R_sectors"])
        for sl, m in sec_models.items()
    }
    del B_sub, U_prev_sub, W_next_sub

    # Precompute all 18 pivot-base trajectories on val (CPU, fast ~4s total!)
    piv_cfgs: List[Dict[str, Any]] = []
    piv_Bs: List[np.ndarray] = []
    for lam_hi in [0.99, 0.995]:
        ev_hi = rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=lam_hi)
        for q_piv in [0.85, 0.90, 0.95]:
            thresh = float(np.quantile(ev_hi["deflection_norm"], q_piv))
            for lam_lo in [0.85, 0.92, 0.96]:
                ev_ad = rollout_articles_wave14_aligned(
                    val_articles, U_cent, decay_lambda=lam_hi,
                    adaptive_lambda_lo=lam_lo, pivot_deflection_thresh=thresh,
                )
                piv_cfgs.append({"lam_hi": lam_hi, "lam_lo": lam_lo, "q_piv": q_piv, "thresh": thresh})
                piv_Bs.append(ev_ad["B_curve"])

    # --- SINGLE PASS #1 ON VAL: baseline true_mkn4 + bb_grid (7) ---
    print("  [Val Single-Pass #1] Scoring true_mkn4 + bb_grid (7)...", flush=True)
    bb_grid = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    bf_grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    bf_sec_grid = [0.25, 0.5, 1.0, 1.5]

    nll_v_mkn4 = np.empty(N_val, dtype=np.float64)
    sum_bb = np.zeros(len(bb_grid), dtype=np.float64)
    bs = 512
    for bi_idx, s0 in enumerate(range(0, N_val, bs)):
        s1 = min(N_val, s0 + bs)
        ar = torch.arange(s1 - s0, device=device)
        tgt_t = torch.from_numpy(val_ev["tgt"][s0:s1].astype(np.int64)).to(device)
        P_np, _ = build_true_recursive_mkn4_prob_batch(
            mkn4_val, val_ev["cur"][s0:s1], mkn4_val.ctx2_idx[s0:s1], mkn4_val.ctx3_idx[s0:s1], dtype=np.float32
        )
        lp = torch.log(torch.clamp(torch.from_numpy(P_np).to(device), min=1e-38))
        nll_v_mkn4[s0:s1] = (torch.logsumexp(lp, dim=1) - lp[ar, tgt_t]).cpu().numpy().astype(np.float64)

        db = torch.from_numpy(val_ev["B_curve"][s0:s1]).to(device) @ W_t_dev
        b_bb = torch.empty(len(bb_grid), dtype=torch.float32, device=device)
        for bi, bb in enumerate(bb_grid):
            l_b = lp + float(bb) * db
            b_bb[bi] = (torch.logsumexp(l_b, dim=1) - l_b[ar, tgt_t]).sum()
            del l_b
        sum_bb += b_bb.cpu().numpy().astype(np.float64)
        del lp, db, b_bb, tgt_t, ar
        if device.type == "mps" and (bi_idx + 1) % 32 == 0:
            torch.mps.empty_cache()

    val_mkn4_ppl = float(np.exp(np.mean(nll_v_mkn4)))
    best_bi = int(np.argmin(sum_bb))
    best_bb_m4 = bb_grid[best_bi]
    best_ppl_bb = float(np.exp(sum_bb[best_bi] / N_val))
    bb_sweep = [{"bb": bb, "val_ppl": float(np.exp(sum_bb[i] / N_val))} for i, bb in enumerate(bb_grid)]
    print(f"  Val true_mkn4={val_mkn4_ppl:.2f} | base_only bb={best_bb_m4} -> {best_ppl_bb:.2f}", flush=True)

    # Classic Kuhn-De Mori discrete article unigram cache sweep (pure CPU, ~3s!)
    best_cache_cfg = {"alpha": 0.08, "decay": 0.995, "val_ppl": 1e18}
    cache_sweep = []
    p_mkn4_tgt_val = np.exp(-nll_v_mkn4)
    for dec in [0.98, 0.99, 0.995, 0.999]:
        rk_v, rv_v = build_sparse_article_cache_rows(val_ev["toks_stream"], val_ev["pos"], decay=dec)
        p_c_ev = np.zeros(N_val, dtype=np.float64)
        has_c = np.zeros(N_val, dtype=np.bool_)
        for i in range(N_val):
            ks = rk_v[i]
            if ks is not None:
                has_c[i] = True
                m_hit = ks == val_ev["tgt"][i]
                if np.any(m_hit):
                    p_c_ev[i] = float(rv_v[i][m_hit][0])
        assert np.all(np.isfinite(p_c_ev)), f"Non-finite unigram cache probabilities for decay={dec}"
        for alpha_c in [0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18]:
            p_mix = np.where(has_c, (1.0 - alpha_c) * p_mkn4_tgt_val + alpha_c * p_c_ev, p_mkn4_tgt_val)
            ppl_v = float(np.exp(np.mean(-np.log(np.maximum(p_mix, 1e-38)))))
            assert math.isfinite(ppl_v), f"Non-finite cache val_ppl for alpha={alpha_c}, decay={dec}"
            cache_sweep.append({"alpha": alpha_c, "decay": dec, "val_ppl": ppl_v})
            if ppl_v < best_cache_cfg["val_ppl"]:
                best_cache_cfg = {"alpha": alpha_c, "decay": dec, "val_ppl": ppl_v}
    print(f"  Val unigram_cache best={best_cache_cfg}", flush=True)

    # --- SINGLE PASS #2a ON VAL: per_tok bf (6) + 18 pivot bases (then free 2.25GB piv_Bs!) ---
    print("  [Val Single-Pass #2a] Scoring 6 per_tok bf + 18 pivot bases...", flush=True)
    sum_bfpt = np.zeros(len(bf_grid), dtype=np.float64)
    sum_piv = np.zeros(len(piv_cfgs), dtype=np.float64)
    for bi_idx, s0 in enumerate(range(0, N_val, bs)):
        s1 = min(N_val, s0 + bs)
        ar = torch.arange(s1 - s0, device=device)
        tgt_t = torch.from_numpy(val_ev["tgt"][s0:s1].astype(np.int64)).to(device)
        P_np, gate_np = build_true_recursive_mkn4_prob_batch(
            mkn4_val, val_ev["cur"][s0:s1], mkn4_val.ctx2_idx[s0:s1], mkn4_val.ctx3_idx[s0:s1], dtype=np.float32
        )
        lp = torch.log(torch.clamp(torch.from_numpy(P_np).to(device), min=1e-38))
        gt = torch.from_numpy(gate_np).to(device).unsqueeze(1)
        db = torch.from_numpy(val_ev["B_curve"][s0:s1]).to(device) @ W_t_dev
        l_base = lp + float(best_bb_m4) * db
        df_pt = gt * (torch.from_numpy(F_val_hyb_full[s0:s1]).to(device) @ W_t_dev)

        b_bfpt = torch.empty(len(bf_grid), dtype=torch.float32, device=device)
        for fi, bf in enumerate(bf_grid):
            l_bf = l_base if bf == 0.0 else (l_base + float(bf) * df_pt)
            b_bfpt[fi] = (torch.logsumexp(l_bf, dim=1) - l_bf[ar, tgt_t]).sum()
            if bf != 0.0:
                del l_bf
        sum_bfpt += b_bfpt.cpu().numpy().astype(np.float64)
        del b_bfpt, l_base, df_pt, db, gt

        b_piv = torch.empty(len(piv_cfgs), dtype=torch.float32, device=device)
        for pi_idx in range(len(piv_cfgs)):
            db_p = torch.from_numpy(piv_Bs[pi_idx][s0:s1]).to(device) @ W_t_dev
            l_p = lp + float(best_bb_m4) * db_p
            b_piv[pi_idx] = (torch.logsumexp(l_p, dim=1) - l_p[ar, tgt_t]).sum()
            del db_p, l_p
        sum_piv += b_piv.cpu().numpy().astype(np.float64)
        del b_piv, lp, tgt_t, ar
        if device.type == "mps" and (bi_idx + 1) % 32 == 0:
            torch.mps.empty_cache()

    del piv_Bs
    best_fi = int(np.argmin(sum_bfpt))
    best_bf_pt = bf_grid[best_fi]
    best_ppl_pt = float(np.exp(sum_bfpt[best_fi] / N_val))
    bf_pt_sweep = [{"bf": bf, "val_ppl": float(np.exp(sum_bfpt[i] / N_val))} for i, bf in enumerate(bf_grid)]

    best_pi_i = int(np.argmin(sum_piv))
    best_piv_cfg = {**piv_cfgs[best_pi_i], "val_ppl": float(np.exp(sum_piv[best_pi_i] / N_val))}
    piv_sweep = [{**piv_cfgs[i], "val_ppl": float(np.exp(sum_piv[i] / N_val))} for i in range(len(piv_cfgs))]
    print(f"  Val per_tok bf={best_bf_pt} -> {best_ppl_pt:.2f} | pivot_base={best_piv_cfg}", flush=True)

    # --- SINGLE PASS #2b ON VAL: 16 sector fibers + 6 cache+FB bb values (at locked best_bf_pt) ---
    print("  [Val Single-Pass #2b] Scoring 16 sector fibers + 6 cache+FB bb values...", flush=True)
    rk_v_best, rv_v_best = build_sparse_article_cache_rows(val_ev["toks_stream"], val_ev["pos"], decay=best_cache_cfg["decay"])
    a_c_f32 = np.float32(best_cache_cfg["alpha"])
    oma_c_f32 = np.float32(1.0 - best_cache_cfg["alpha"])
    cfb_bb_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    sum_sec = np.zeros((len(sh_lams), len(bf_sec_grid)), dtype=np.float64)
    sum_cfb = np.zeros(len(cfb_bb_grid), dtype=np.float64)

    for bi_idx, s0 in enumerate(range(0, N_val, bs)):
        s1 = min(N_val, s0 + bs)
        ar = torch.arange(s1 - s0, device=device)
        tgt_t = torch.from_numpy(val_ev["tgt"][s0:s1].astype(np.int64)).to(device)
        P_np, gate_np = build_true_recursive_mkn4_prob_batch(
            mkn4_val, val_ev["cur"][s0:s1], mkn4_val.ctx2_idx[s0:s1], mkn4_val.ctx3_idx[s0:s1], dtype=np.float32
        )
        lp = torch.log(torch.clamp(torch.from_numpy(P_np).to(device), min=1e-38))
        gt = torch.from_numpy(gate_np).to(device).unsqueeze(1)
        db = torch.from_numpy(val_ev["B_curve"][s0:s1]).to(device) @ W_t_dev
        l_base = lp + float(best_bb_m4) * db

        b_sec = torch.empty((len(sh_lams), len(bf_sec_grid)), dtype=torch.float32, device=device)
        for si, sl in enumerate(sh_lams):
            df_s = gt * (torch.from_numpy(F_val_secs[sl][s0:s1]).to(device) @ W_t_dev)
            for fi, bf in enumerate(bf_sec_grid):
                l_s = l_base + float(bf) * df_s
                b_sec[si, fi] = (torch.logsumexp(l_s, dim=1) - l_s[ar, tgt_t]).sum()
                del l_s
            del df_s
        sum_sec += b_sec.cpu().numpy().astype(np.float64)
        del b_sec, lp, l_base

        for bi_local, gi in enumerate(range(s0, s1)):
            ks = rk_v_best[gi]
            if ks is not None:
                P_np[bi_local] *= oma_c_f32
                P_np[bi_local, ks] += a_c_f32 * rv_v_best[gi]
        lp_c = torch.log(torch.clamp(torch.from_numpy(P_np).to(device), min=1e-38))
        df_pt = gt * (torch.from_numpy(F_val_hyb_full[s0:s1]).to(device) @ W_t_dev)
        lp_cf = lp_c if best_bf_pt == 0.0 else (lp_c + float(best_bf_pt) * df_pt)
        b_cfb = torch.empty(len(cfb_bb_grid), dtype=torch.float32, device=device)
        for ci_b, bb_c in enumerate(cfb_bb_grid):
            l_c = lp_cf + float(bb_c) * db
            b_cfb[ci_b] = (torch.logsumexp(l_c, dim=1) - l_c[ar, tgt_t]).sum()
            del l_c
        sum_cfb += b_cfb.cpu().numpy().astype(np.float64)
        del b_cfb, lp_c, lp_cf, db, df_pt, gt, tgt_t, ar
        if device.type == "mps" and (bi_idx + 1) % 32 == 0:
            torch.mps.empty_cache()

    best_si, best_sfi = np.unravel_index(int(np.argmin(sum_sec)), sum_sec.shape)
    best_sec_cfg = {"shrink_lam": sh_lams[int(best_si)], "bf": bf_sec_grid[int(best_sfi)], "val_ppl": float(np.exp(sum_sec[best_si, best_sfi] / N_val))}
    sec_sweep = [{"shrink_lam": sh_lams[i], "bf": bf_sec_grid[j], "val_ppl": float(np.exp(sum_sec[i, j] / N_val))} for i in range(len(sh_lams)) for j in range(len(bf_sec_grid))]

    best_ci_b = int(np.argmin(sum_cfb))
    best_cfb_bb = cfb_bb_grid[best_ci_b]
    best_cfb_ppl = float(np.exp(sum_cfb[best_ci_b] / N_val))
    cfb_sweep = [{"bb": bb, "val_ppl": float(np.exp(sum_cfb[i] / N_val))} for i, bb in enumerate(cfb_bb_grid)]
    print(f"  Val sector_fiber={best_sec_cfg} | cache+FB bb={best_cfb_bb} -> {best_cfb_ppl:.2f}", flush=True)

    # Save val calibration JSON BEFORE touching test!
    cal_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "splits_used": ["train", "val"],
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "preregistration_git_commit": "7c2a7579b4be3944d589cb03d69e4d21e173d50d",
            "wave14_module_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "wave14_continuous_fiber.py"),
            "script_sha256": sha256_file(Path(__file__)),
            "atlas_cache_sha256": sha256_file(atlas_path),
            "trigram_uw_cache_sha256": sha256_file(uw_path),
        },
        "pillar_w1_spectra_train_val": {
            "U_centered_active": {k: v for k, v in spec_U_cent.items() if k not in ("probs", "cumsum_energy")},
            "W_unit_active": {k: v for k, v in spec_W_unit.items() if k not in ("probs", "cumsum_energy")},
            "B_val_trajectory": {k: v for k, v in spec_B_val.items() if k not in ("probs", "cumsum_energy")},
            "M_glob_trigram": {k: v for k, v in spec_M_glob.items() if k not in ("probs", "cumsum_energy")},
            "w1_ranks": w1_ranks,
            "w1_val_cal": w1_val_cal,
        },
        "pillar_w2_val_cal": {
            "val_n_transitions": int(N_val),
            "val_pgeo_norm_stats": {"def_mean": val_def_m, "def_std": val_def_s, "sm_mean": val_sm_m, "sm_std": val_sm_s},
            "val_w2a_auroc_pgeo": val_auroc_pgeo,
            "val_w2a_auroc_unigram_surp": val_auroc_surp,
            "val_true_mkn4_ppl": val_mkn4_ppl,
            "true_mkn4_discounts": {
                "D4": list(mkn4_val.discounts_4),
                "D3_cont": list(mkn4_val.discounts_3_cont),
                "D2_cont": list(mkn4_val.discounts_2_cont),
            },
            "best_bb_base_only": best_bb_m4,
            "bb_sweep": bb_sweep,
            "best_bf_per_tok": best_bf_pt,
            "bf_pt_sweep": bf_pt_sweep,
            "best_pivot_cfg": best_piv_cfg,
            "piv_sweep": piv_sweep,
            "best_sector_cfg": best_sec_cfg,
            "sec_sweep": sec_sweep,
            "best_cache_cfg": best_cache_cfg,
            "cache_sweep": cache_sweep,
            "best_cache_plus_fb_bb": best_cfb_bb,
            "cfb_sweep": cfb_sweep,
        },
    }
    CAL_OUT_JSON.write_text(json.dumps(cal_payload, indent=2))
    print(f"Saved val calibration lock -> {CAL_OUT_JSON} (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)
    del mkn4_val, val_ev, F_val_sa_full, F_val_hyb_full, F_val_secs, rk_v_best, rv_v_best

    # =========================================================================
    # CONFIRMATORY TEST EVALUATION (20 STRICTLY ARTICLE-DISJOINT CHUNKS, SINGLE-PASS!)
    # =========================================================================
    print("\n=== [CONFIRMATORY TEST] Rollout 20 disjoint chunks & exact 4-level recursive MKN-4 ===", flush=True)
    chunk_evs = [
        rollout_articles_wave14_aligned(ch, U_cent, decay_lambda=0.995, V_sm=V_sm_32, eps_sm=1.0)
        for ch in test_chunks
    ]
    test_n_trans = sum(len(ce["tgt"]) for ce in chunk_evs)
    assert test_n_trans == 277498, f"Expected exact 277,498 test transitions, got {test_n_trans}"
    print(f"Verified exact 60 test articles -> 20 disjoint chunks -> N = {test_n_trans:,} transitions.", flush=True)

    all_te_p2 = np.concatenate([ce["p2"] for ce in chunk_evs])
    all_te_p1 = np.concatenate([ce["p1"] for ce in chunk_evs])
    all_te_cur = np.concatenate([ce["cur"] for ce in chunk_evs])
    mkn4_test = fit_true_recursive_mkn4_eval_tables(
        tr_toks, all_te_p2, all_te_p1, all_te_cur, vocab_size=V, eos_id=EOS_ID
    )
    del tr_toks
    chunk_slices: List[Tuple[int, int]] = []
    off = 0
    for ce in chunk_evs:
        chunk_slices.append((off, off + len(ce["tgt"])))
        off += len(ce["tgt"])

    # Audit 1: Exact float64 normalization across 20 edge/interior contexts (MKN-4 + Gibbs)
    audit_idx = np.linspace(0, len(all_te_cur) - 1, 20, dtype=np.int64)
    P_aud, g_aud = build_true_recursive_mkn4_prob_batch(
        mkn4_test, all_te_cur[audit_idx], mkn4_test.ctx2_idx[audit_idx], mkn4_test.ctx3_idx[audit_idx], dtype=np.float64
    )
    mkn4_max_norm_err = float(np.max(np.abs(np.sum(P_aud, axis=1) - 1.0)))
    all_te_B = np.concatenate([ce["B_curve"] for ce in chunk_evs])
    all_te_tgt = np.concatenate([ce["tgt"] for ce in chunk_evs])
    F_aud = make_fiber_vec(U_out, all_te_p1[audit_idx], all_te_cur[audit_idx], t2s, R_proc, 1.0)
    gibbs_20_res = score_gibbs_fiber_bundle_cpu64(
        P_aud, all_te_tgt[audit_idx], W_unit,
        B_sem=all_te_B[audit_idx], F_fib=F_aud, gate_fib=g_aud,
        tau_base=1.0, beta_base=best_bb_m4, beta_fib=best_bf_pt,
    )
    gibbs_20ctx_max_norm_err = float(gibbs_20_res["max_gibbs_norm_err"])
    del all_te_B, all_te_tgt
    print(f"  Audit: 20-ctx float64 max_sum_err: MKN-4={mkn4_max_norm_err:.3e}, Gibbs={gibbs_20ctx_max_norm_err:.3e}", flush=True)

    # Audit 2: Exact 0.0e+00 causality across ALL 5 components on chunk 0
    sec_best_model = sec_models[best_sec_cfg["shrink_lam"]]
    ce0 = chunk_evs[0]
    cut = len(ce0["toks_stream"]) // 2
    c0_orig = rollout_continuous_curve_with_pivots(
        ce0["toks_stream"], U_cent, decay_lambda=best_piv_cfg["lam_hi"], eos_id=EOS_ID, V_sm=V_sm_32, eps_sm=1.0,
        adaptive_lambda_lo=best_piv_cfg["lam_lo"], pivot_deflection_thresh=best_piv_cfg["thresh"],
    )
    toks0_mut = ce0["toks_stream"].copy()
    toks0_mut[cut:] = (toks0_mut[cut:] + 137) % (V - 1)
    c0_mut = rollout_continuous_curve_with_pivots(
        toks0_mut, U_cent, decay_lambda=best_piv_cfg["lam_hi"], eos_id=EOS_ID, V_sm=V_sm_32, eps_sm=1.0,
        adaptive_lambda_lo=best_piv_cfg["lam_lo"], pivot_deflection_thresh=best_piv_cfg["thresh"],
    )
    causality_max_b = float(np.max(np.abs(c0_orig["B_curve"][:cut] - c0_mut["B_curve"][:cut])))
    causality_max_def = float(np.max(np.abs(c0_orig["deflection_norm"][:cut] - c0_mut["deflection_norm"][:cut])))
    causality_max_sm = float(np.max(np.abs(c0_orig["sm_innovation"][:cut] - c0_mut["sm_innovation"][:cut])))
    # Unigram cache & base-sector routing causality on all eval rows strictly before cut
    pre_cut_mask = ce0["pos"] < cut
    rk_orig, rv_orig = build_sparse_article_cache_rows(ce0["toks_stream"], ce0["pos"], decay=best_cache_cfg["decay"])
    rk_mut, rv_mut = build_sparse_article_cache_rows(toks0_mut, ce0["pos"], decay=best_cache_cfg["decay"])
    causality_max_cache = 0.0
    for idx_i in np.flatnonzero(pre_cut_mask):
        ko, vo = rk_orig[int(idx_i)], rv_orig[int(idx_i)]
        km, vm = rk_mut[int(idx_i)], rv_mut[int(idx_i)]
        if ko is None and km is None:
            continue
        assert ko is not None and km is not None and np.array_equal(ko, km)
        causality_max_cache = max(causality_max_cache, float(np.max(np.abs(vo - vm))))
    pre_pos = ce0["pos"][pre_cut_mask]
    sec_orig = compute_sector_syntax_fiber(
        c0_orig["B_curve"][pre_pos], ce0["p1"][pre_cut_mask], U_out,
        sec_best_model["centroids"], sec_best_model["R_sectors"],
    )
    sec_mut = compute_sector_syntax_fiber(
        c0_mut["B_curve"][pre_pos], ce0["p1"][pre_cut_mask], U_out,
        sec_best_model["centroids"], sec_best_model["R_sectors"],
    )
    causality_max_sec = float(np.max(np.abs(sec_orig - sec_mut)))
    assert (
        causality_max_b == 0.0 and causality_max_def == 0.0 and causality_max_sm == 0.0
        and causality_max_cache == 0.0 and causality_max_sec == 0.0
    )
    print(
        f"  Audit: chunk-0 causality ({cut} rows, {int(np.sum(pre_cut_mask))} ev): "
        f"B={causality_max_b:.1e}, def={causality_max_def:.1e}, sm={causality_max_sm:.1e}, "
        f"cache={causality_max_cache:.1e}, sec={causality_max_sec:.1e}",
        flush=True,
    )

    # --- PILLAR W1 TEST ---
    print("\n--- [Pillar W1 TEST] Standalone truncation sweep across 20 chunks ---", flush=True)
    w1_chunk_nll: Dict[str, List[float]] = {k: [] for k in w1_ranks}
    w1_total_nll: Dict[str, float] = {k: 0.0 for k in w1_ranks}
    for ci, (ch, ce) in enumerate(zip(test_chunks, chunk_evs)):
        F_sa_c = make_fiber_vec(U_out, ce["p1"], ce["cur"], t2s, R_proc, a_proc_sa)
        ch_arts = [a["blocks"] for a in ch]
        for r_name, r_val in w1_ranks.items():
            tr_obj = w1_trunc_objs[r_name]
            U_r = tr_obj["U_proj"].astype(np.float32)
            W_r = tr_obj["W_proj"].astype(np.float32)
            V_r = tr_obj["V_r"].astype(np.float32)
            if r_val < 128:
                F_r = F_sa_c @ V_r
                F_r /= np.maximum(np.linalg.norm(F_r, axis=1, keepdims=True), 1e-12)
                _, _, _, _, B_r = rollout_causal_semantic_base(ch_arts, U_r, sif_w, decay_lambda=0.995)
            else:
                F_r = F_sa_c
                B_r = ce["B_curve"]
            nlls_c = score_standalone_mps(
                B_r, F_r, ce["tgt"], W_r, log_uni,
                beta_base=w1_val_cal[r_name]["best_bb"],
                beta_fib=w1_val_cal[r_name]["best_bf"],
                device=device,
            )
            w1_chunk_nll[r_name].append(float(np.mean(nlls_c)))
            w1_total_nll[r_name] += float(np.sum(nlls_c))

    w1_summary = {
        rn: {
            "rank": w1_ranks[rn],
            "lost_energy_frac": float(w1_val_cal[rn]["lost_energy_frac"]),
            "overall_nll": float(w1_total_nll[rn] / test_n_trans),
            "overall_ppl": float(np.exp(w1_total_nll[rn] / test_n_trans)),
            "per_chunk_nll": w1_chunk_nll[rn],
        }
        for rn in w1_ranks
    }
    for rn, s in w1_summary.items():
        print(f"  W1 TEST {rn:12s} (r={s['rank']:3d}): PPL={s['overall_ppl']:6.2f} (NLL={s['overall_nll']:.4f})", flush=True)

    w1_contrasts = [
        ("H-W1.1_dtotal_vs_deff", paired_wilcoxon_report(np.array(w1_chunk_nll["r_dtotal"]), np.array(w1_chunk_nll["r_deff"]))),
        ("H-W1.2_deff_vs_half_deff", paired_wilcoxon_report(np.array(w1_chunk_nll["r_deff"]), np.array(w1_chunk_nll["r_half_deff"]))),
        ("H-W1.3_full128_vs_dtotal", paired_wilcoxon_report(np.array(w1_chunk_nll["r_full"]), np.array(w1_chunk_nll["r_dtotal"]))),
    ]
    p_w1_adj = holm_adjust([c[1]["p_raw"] for c in w1_contrasts])
    for (cname, crec), padj in zip(w1_contrasts, p_w1_adj):
        crec["p_holm3"] = float(padj)
        crec["pass"] = bool(padj < 0.05 and crec["mean_gain"] > 0.0)
        print(f"  {cname:28s}: gain={crec['mean_gain']:+.5f} ({crec['wins']}/{crec['ties']}/{crec['losses']}), p_holm3={padj:.3e} -> {'PASS' if crec['pass'] else 'NULL'}", flush=True)

    # --- PILLAR W2 TEST (SINGLE PASS PER CHUNK FOR ALL 7 ARMS!) ---
    print("\n--- [Pillar W2 TEST] Single-Pass 20-Chunk Scoring for All 7 MKN-4 Arms ---", flush=True)
    w2a_chunk_pgeo, w2a_chunk_def, w2a_chunk_sm, w2a_chunk_surp = [], [], [], []
    w2a_total_pos = 0

    w2b_arms = [
        "true_mkn4",
        "true_mkn4_plus_unigram_cache",
        "true_mkn4_plus_base_only",
        "true_mkn4_plus_pivot_base",
        "true_mkn4_plus_sector_fiber",
        "true_mkn4_plus_per_tok_fiber",
        "true_mkn4_plus_cache_plus_fb",
    ]
    w2b_chunk_nll: Dict[str, List[float]] = {a: [] for a in w2b_arms}
    w2b_total_nll: Dict[str, float] = {a: 0.0 for a in w2b_arms}
    w2b_total_top1: Dict[str, float] = {a: 0.0 for a in w2b_arms}
    parity_audit: Dict[str, Any] = {}

    for ci, (ch, ce, (s0_c, s1_c)) in enumerate(zip(test_chunks, chunk_evs, chunk_slices)):
        n_c = len(ce["tgt"])
        c2_c = mkn4_test.ctx2_idx[s0_c:s1_c]
        c3_c = mkn4_test.ctx3_idx[s0_c:s1_c]

        pgeo_c = (ce["deflection_norm"] - val_def_m) / val_def_s + (ce["sm_innovation"] - val_sm_m) / val_sm_s
        y_para = ce["is_para_start"]
        w2a_total_pos += int(np.sum(y_para))
        w2a_chunk_pgeo.append(roc_auc_binary(y_para, pgeo_c))
        w2a_chunk_def.append(roc_auc_binary(y_para, ce["deflection_norm"]))
        w2a_chunk_sm.append(roc_auc_binary(y_para, ce["sm_innovation"]))
        w2a_chunk_surp.append(roc_auc_binary(y_para, uni_surprisal_tbl[ce["cur"]]))

        ev_piv_c = rollout_articles_wave14_aligned(
            ch, U_cent, decay_lambda=best_piv_cfg["lam_hi"],
            adaptive_lambda_lo=best_piv_cfg["lam_lo"], pivot_deflection_thresh=best_piv_cfg["thresh"],
        )
        F_pt_c = make_fiber_vec(U_out, ce["p1"], ce["cur"], t2s, R_proc, 1.0)
        F_sec_c = compute_sector_syntax_fiber(ce["B_curve"], ce["p1"], U_out, sec_best_model["centroids"], sec_best_model["R_sectors"])
        rk_c, rv_c = build_sparse_article_cache_rows(ce["toks_stream"], ce["pos"], decay=best_cache_cfg["decay"])

        c_nlls_buf = {a: np.empty(n_c, dtype=np.float64) for a in w2b_arms}
        c_t1_buf = {a: np.empty(n_c, dtype=np.float64) for a in w2b_arms}

        for b0 in range(0, n_c, bs):
            b1 = min(n_c, b0 + bs)
            ar = torch.arange(b1 - b0, device=device)
            tgt_t = torch.from_numpy(ce["tgt"][b0:b1].astype(np.int64)).to(device)
            P_np, gate_np = build_true_recursive_mkn4_prob_batch(
                mkn4_test, ce["cur"][b0:b1], c2_c[b0:b1], c3_c[b0:b1], dtype=np.float32
            )
            lp = torch.log(torch.clamp(torch.from_numpy(P_np).to(device), min=1e-38))
            gt = torch.from_numpy(gate_np).to(device).unsqueeze(1)
            db = torch.from_numpy(ce["B_curve"][b0:b1]).to(device) @ W_t_dev
            db_piv = torch.from_numpy(ev_piv_c["B_curve"][b0:b1]).to(device) @ W_t_dev
            df_pt = gt * (torch.from_numpy(F_pt_c[b0:b1]).to(device) @ W_t_dev)
            df_sec = gt * (torch.from_numpy(F_sec_c[b0:b1]).to(device) @ W_t_dev)

            # Mix cache into P_np after lp already extracted
            for bi_local, gi in enumerate(range(b0, b1)):
                ks = rk_c[gi]
                if ks is not None:
                    P_np[bi_local] *= oma_c_f32
                    P_np[bi_local, ks] += a_c_f32 * rv_c[gi]
            lp_c = torch.log(torch.clamp(torch.from_numpy(P_np).to(device), min=1e-38))

            logits_map = {
                "true_mkn4": lp,
                "true_mkn4_plus_unigram_cache": lp_c,
                "true_mkn4_plus_base_only": lp + float(best_bb_m4) * db,
                "true_mkn4_plus_pivot_base": lp + float(best_bb_m4) * db_piv,
                "true_mkn4_plus_sector_fiber": lp + float(best_bb_m4) * db + float(best_sec_cfg["bf"]) * df_sec,
                "true_mkn4_plus_per_tok_fiber": lp + float(best_bb_m4) * db + float(best_bf_pt) * df_pt,
                "true_mkn4_plus_cache_plus_fb": lp_c + float(best_cfb_bb) * db + float(best_bf_pt) * df_pt,
            }
            for aname, lg in logits_map.items():
                lse = torch.logsumexp(lg, dim=1)
                c_nlls_buf[aname][b0:b1] = (lse - lg[ar, tgt_t]).cpu().numpy().astype(np.float64)
                c_t1_buf[aname][b0:b1] = (torch.argmax(lg, dim=1) == tgt_t).cpu().numpy().astype(np.float64)
                del lse
            del logits_map, lp, lp_c, db, db_piv, df_pt, df_sec, gt, tgt_t, ar
        if device.type == "mps":
            torch.mps.empty_cache()

        for aname in w2b_arms:
            w2b_chunk_nll[aname].append(float(np.mean(c_nlls_buf[aname])))
            w2b_total_nll[aname] += float(np.sum(c_nlls_buf[aname]))
            w2b_total_top1[aname] += float(np.sum(c_t1_buf[aname]))

        # MPS-vs-CPU64 parity check on chunk 0 first 512 transitions for 4 key arms (including cache+FB)
        if ci == 0:
            n_par = min(512, n_c)
            P64, g64 = build_true_recursive_mkn4_prob_batch(
                mkn4_test, ce["cur"][:n_par], c2_c[:n_par], c3_c[:n_par], dtype=np.float64
            )
            P64_cache = P64.copy()
            a_c64 = float(best_cache_cfg["alpha"])
            oma_c64 = 1.0 - a_c64
            for gi in range(n_par):
                ks = rk_c[gi]
                if ks is not None:
                    P64_cache[gi] *= oma_c64
                    P64_cache[gi, ks] += a_c64 * rv_c[gi].astype(np.float64)
            for aname, p_arg, b_arg, f_arg, bb_v, bf_v in [
                ("true_mkn4", P64, None, None, 0.0, 0.0),
                ("true_mkn4_plus_base_only", P64, ce["B_curve"][:n_par], None, best_bb_m4, 0.0),
                ("true_mkn4_plus_per_tok_fiber", P64, ce["B_curve"][:n_par], F_pt_c[:n_par], best_bb_m4, best_bf_pt),
                ("true_mkn4_plus_cache_plus_fb", P64_cache, ce["B_curve"][:n_par], F_pt_c[:n_par], best_cfb_bb, best_bf_pt),
            ]:
                cpu_res = score_gibbs_fiber_bundle_cpu64(
                    p_arg, ce["tgt"][:n_par], W_unit,
                    B_sem=b_arg, F_fib=f_arg, gate_fib=g64 if f_arg is not None else None,
                    tau_base=1.0, beta_base=bb_v, beta_fib=bf_v,
                )
                diffs = np.abs(c_nlls_buf[aname][:n_par] - cpu_res["nll"])
                parity_audit[aname] = {
                    "n_rows": n_par,
                    "mean_abs_diff": float(np.mean(diffs)),
                    "max_abs_diff": float(np.max(diffs)),
                    "cpu64_base_norm_err": float(cpu_res["max_base_norm_err"]),
                    "cpu64_gibbs_norm_err": float(cpu_res["max_gibbs_norm_err"]),
                }
            print(f"  Audit: chunk-0 MPS-vs-CPU64 parity = {parity_audit}", flush=True)

    w2b_summary = {
        a: {
            "overall_nll": float(w2b_total_nll[a] / test_n_trans),
            "overall_ppl": float(np.exp(w2b_total_nll[a] / test_n_trans)),
            "top1_acc": float(w2b_total_top1[a] / test_n_trans),
            "per_chunk_nll": w2b_chunk_nll[a],
        }
        for a in w2b_arms
    }
    print(
        f"  W2-a TEST AUROC (n_pos={w2a_total_pos}): P_geo={np.mean(w2a_chunk_pgeo):.4f}, "
        f"def_only={np.mean(w2a_chunk_def):.4f}, sm_only={np.mean(w2a_chunk_sm):.4f}, "
        f"unigram_surp={np.mean(w2a_chunk_surp):.4f}",
        flush=True,
    )
    for a, s in w2b_summary.items():
        print(f"  W2-b TEST {a:32s}: PPL={s['overall_ppl']:6.2f} (NLL={s['overall_nll']:.4f}, Top-1={100*s['top1_acc']:.2f}%)", flush=True)

    w2_contrasts = [
        ("H-W2.1_pgeo_auroc_vs_chance", paired_wilcoxon_report(np.array(w2a_chunk_pgeo), np.full(20, 0.5), higher_is_better=True)),
        ("H-W2.2_pgeo_auroc_vs_surprisal", paired_wilcoxon_report(np.array(w2a_chunk_pgeo), np.array(w2a_chunk_surp), higher_is_better=True)),
        ("H-W2.3_base_only_vs_true_mkn4", paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_base_only"]), np.array(w2b_chunk_nll["true_mkn4"]))),
        ("H-W2.4_per_tok_fiber_vs_base_only", paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_per_tok_fiber"]), np.array(w2b_chunk_nll["true_mkn4_plus_base_only"]))),
        ("H-W2.5_pivot_base_vs_base_only", paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_pivot_base"]), np.array(w2b_chunk_nll["true_mkn4_plus_base_only"]))),
        ("H-W2.6_sector_fiber_vs_base_only", paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_sector_fiber"]), np.array(w2b_chunk_nll["true_mkn4_plus_base_only"]))),
        ("H-W2.7_cache_plus_fb_vs_cache", paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_cache_plus_fb"]), np.array(w2b_chunk_nll["true_mkn4_plus_unigram_cache"]))),
    ]
    p_w2_adj = holm_adjust([c[1]["p_raw"] for c in w2_contrasts])
    for (cname, crec), padj in zip(w2_contrasts, p_w2_adj):
        crec["p_holm7"] = float(padj)
        crec["pass"] = bool(padj < 0.05 and crec["mean_gain"] > 0.0)
        print(f"  {cname:36s}: gain={crec['mean_gain']:+.5f} ({crec['wins']}/{crec['ties']}/{crec['losses']}), p_holm7={padj:.3e} -> {'PASS' if crec['pass'] else 'NULL/NEG'}", flush=True)

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": float(time.perf_counter() - t0),
        "device": str(device),
        "n_test_articles": len(test_articles),
        "n_test_chunks": 20,
        "n_test_transitions": int(test_n_trans),
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "preregistration_git_commit": "7c2a7579b4be3944d589cb03d69e4d21e173d50d",
            "val_calibration_sha256": sha256_file(CAL_OUT_JSON),
            "wave14_module_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "wave14_continuous_fiber.py"),
            "script_sha256": sha256_file(Path(__file__)),
            "atlas_cache_sha256": sha256_file(atlas_path),
            "trigram_uw_cache_sha256": sha256_file(uw_path),
        },
        "verification_audits": {
            "mkn4_20ctx_float64_max_sum_err": mkn4_max_norm_err,
            "gibbs_20ctx_float64_max_sum_err": gibbs_20ctx_max_norm_err,
            "chunk0_causality_rows": int(cut),
            "chunk0_causality_eval_rows": int(np.sum(pre_cut_mask)),
            "chunk0_causality_max_b": causality_max_b,
            "chunk0_causality_max_def": causality_max_def,
            "chunk0_causality_max_sm": causality_max_sm,
            "chunk0_causality_max_cache": causality_max_cache,
            "chunk0_causality_max_sec": causality_max_sec,
            "mps_vs_cpu64_parity": parity_audit,
        },
        "pillar_w1": {
            "arms": w1_summary,
            "contrasts_holm3": {k: v for k, v in w1_contrasts},
            "ppl_diff_deff_minus_dtotal": float(w1_summary["r_deff"]["overall_ppl"] - w1_summary["r_dtotal"]["overall_ppl"]),
            "ppl_diff_dtotal_minus_full": float(w1_summary["r_dtotal"]["overall_ppl"] - w1_summary["r_full"]["overall_ppl"]),
            "dtotal_recovery_fraction_of_deff_to_128": (
                float(
                    (w1_summary["r_deff"]["overall_ppl"] - w1_summary["r_dtotal"]["overall_ppl"])
                    / (w1_summary["r_deff"]["overall_ppl"] - w1_summary["r_full"]["overall_ppl"])
                )
                if abs(w1_summary["r_deff"]["overall_ppl"] - w1_summary["r_full"]["overall_ppl"]) > 1e-9
                else None
            ),
        },
        "pillar_w2a": {
            "n_boundary_tokens": int(w2a_total_pos),
            "per_chunk_auroc_pgeo": w2a_chunk_pgeo,
            "per_chunk_auroc_def_only": w2a_chunk_def,
            "per_chunk_auroc_sm_only": w2a_chunk_sm,
            "per_chunk_auroc_unigram_surp": w2a_chunk_surp,
            "mean_auroc_pgeo": float(np.mean(w2a_chunk_pgeo)),
            "mean_auroc_def_only": float(np.mean(w2a_chunk_def)),
            "mean_auroc_sm_only": float(np.mean(w2a_chunk_sm)),
            "mean_auroc_unigram_surp": float(np.mean(w2a_chunk_surp)),
        },
        "pillar_w2b": {
            "arms": w2b_summary,
            "contrasts_holm7": {k: v for k, v in w2_contrasts},
        },
    }
    TEST_OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[Wave 14 W1/W2] DONE in {time.perf_counter() - t0:.1f}s -> {TEST_OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
