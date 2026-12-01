#!/usr/bin/env python3
"""
Wave 14 Empirical Suite — Pillars W1 & W2 (Round-2 Audited Remediation)
=======================================================================
Addresses every R1 Dual-Model (Neon Xhigh + Claude Opus 5.5) finding for W1 & W2:
  - P0-1: Uses fixed unbiased equal-weight EMA in `zero_nn.wave14_continuous_fiber`.
  - P0-2: Routes ALL 4 W1 ranks (r in {52, 105, 118, 128}) through the EXACT same
          clean EMA rollout pipeline, calibrated on FULL val (242,366 transitions).
  - P1-1: Matches PREREG grids verbatim (`bf_sec_grid = [0, 0.25, 0.5, 1.0, 1.5, 2.0]`,
          pivot thresholds from `val P_geo` quantiles `{0.85, 0.90, 0.95}`, full val W1).
  - P1-5: Scores TRUE paragraph-start tokens `blk[0]` (bi > 0) for W2-a boundary AUROC
          and logs exact `val`/`test` `n_pos` + top-10 boundary token histograms.
  - P1-8: Adds `ctrl_base_fixed_lam_hi` (matched non-adaptive fixed `lam_hi`) to isolate
          genuine curvature-pivot adaptation from faster fixed decay (`H-W2.5`).
  - P1-9: Records exact NLL overlap decomposition for `H-W2.7` (`cache` vs `FB` vs `cache+FB`).
  - P1-11: Sweeps `B_val_trajectory` spectral overhead `M(lam)` for `lam in {0.95, 0.98, 0.99, 0.995}`
           (centered & uncentered) alongside all 4 spectra without cherry-picking.
  - P1-12: Verifies pre-run git commit hashes dynamically via `git rev-parse` / `git show`.
  - P2-8 / P2-10 / P2-11: Uses tested `build_sparse_article_cache_rows` from `zero_nn`,
          audits causality on BOTH fixed-0.995 and adaptive-pivot streams, tests explicit
          edge+interior 20 contexts (`p2=-1`, unseen 4g/3g, interior 4g), and checks
          MPS-vs-CPU64 parity across ALL 9 test arms (+ `ctrl_global_k1_fiber`).

Zero neural networks, zero backpropagation, zero autograd, zero SGD.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
WAYFARING_ROOT = EXP_DIR.parents[3]
_PLATONIC_CANDIDATES = [
    EXP_DIR.parents[4] / "coherence-lattice" / "platonic-manifolds",
    EXP_DIR.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
CACHE_DIR = EXP_DIR / "cache"
TOK_PATH = EXP_DIR.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
GPT2_SNAP = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

sys.path.insert(0, str(PLATONIC_ROOT))
sys.path.insert(0, str(EXP_DIR))

from zero_nn.fiber_bundle_lm import (
    build_centered_semantic_atlas,
    score_gibbs_fiber_bundle_cpu64,
)
from zero_nn.procrustes import holm_adjust
from zero_nn.wave14_continuous_fiber import (
    build_sparse_article_cache_rows,
    build_true_recursive_mkn4_prob_batch,
    fit_base_sector_operators_single_stage,
    fit_true_recursive_mkn4_eval_tables,
    rollout_continuous_curve_with_pivots,
    spectral_fiber_dimensions,
    truncate_atlas_subspace,
)
from bench_organ4_procrustes_50k import exact_wilcoxon_signed_rank_two_sided
from bench_fiber_bundle_50k_lm import (
    group_articles_with_meta,
    make_fiber_vec,
    partition_articles_into_20_chunks,
    solve_uw_banks,
)

V = 50257
EOS_ID = 50256
PREREG_MD = EXP_DIR / "PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md"
PREREG_R2_MD = EXP_DIR / "PREREGISTRATION_WAVE14_R2_ADDENDUM.md"
PREV_CAL_JSON = EXP_DIR / "val_calibration_organ4_procrustes_50k.json"
CAL_OUT_JSON = EXP_DIR / "val_calibration_wave14_50k_lm_r2.json"
TEST_OUT_JSON = EXP_DIR / "results_wave14_w1_w2_50k_lm_r2.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", ref], text=True).strip()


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
    pivot_pgeo_thresh: Optional[float] = None,
    pgeo_norm_stats: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, Any]:
    """
    Build article-separated stream (EOS-delimited) and extract BOTH:
      1) Standard LM eval transitions (`L >= 4`, `js = 1..L-2`, exact 242,366 val / 277,498 test),
      2) Full stream-level TRUE paragraph-start mask (`is_blk0_para_start`: exact `blk[0]` for
         every block `bi > 0` inside each article, excluding EOS, fixing R1 P1-5!).
    """
    tok_parts: List[np.ndarray] = []
    p2_l, p1_l, cur_l, tgt_l, pos_l = [], [], [], [], []
    blk0_mask_parts: List[np.ndarray] = []
    valid_stream_parts: List[np.ndarray] = []
    cursor = 0
    for art in articles:
        for bi, blk in enumerate(art["blocks"]):
            b_arr = np.asarray(blk, dtype=np.int64)
            L = len(b_arr)
            if L == 0:
                continue
            tok_parts.append(b_arr)
            b0_m = np.zeros(L, dtype=np.bool_)
            val_m = np.ones(L, dtype=np.bool_)
            if bi == 0:
                # Skip very first token of article (no prior state b_{t-1})
                val_m[0] = False
            else:
                b0_m[0] = True
            blk0_mask_parts.append(b0_m)
            valid_stream_parts.append(val_m)
            if L >= 4:
                js = np.arange(1, L - 1, dtype=np.int64)
                p1_b = b_arr[js - 1]
                cur_b = b_arr[js]
                tgt_b = b_arr[js + 1]
                p2_b = np.where(js >= 2, b_arr[js - 2], -1)
                pos_b = cursor + js
                p2_l.append(p2_b)
                p1_l.append(p1_b)
                cur_l.append(cur_b)
                tgt_l.append(tgt_b)
                pos_l.append(pos_b)
            cursor += L
        tok_parts.append(np.array([EOS_ID], dtype=np.int64))
        blk0_mask_parts.append(np.array([False], dtype=np.bool_))
        valid_stream_parts.append(np.array([False], dtype=np.bool_))
        cursor += 1

    toks_stream = np.concatenate(tok_parts)
    pos = np.concatenate(pos_l)
    valid_stream = np.concatenate(valid_stream_parts)
    is_blk0_stream = np.concatenate(blk0_mask_parts)

    curve = rollout_continuous_curve_with_pivots(
        toks_stream,
        U_sem,
        decay_lambda=decay_lambda,
        eos_id=EOS_ID,
        V_sm=V_sm,
        eps_sm=eps_sm,
        adaptive_lambda_lo=adaptive_lambda_lo,
        pivot_pgeo_thresh=pivot_pgeo_thresh,
        pgeo_norm_stats=pgeo_norm_stats,
    )
    return {
        "toks_stream": toks_stream,
        "pos": pos,
        "p2": np.concatenate(p2_l).astype(np.int32),
        "p1": np.concatenate(p1_l).astype(np.int32),
        "cur": np.concatenate(cur_l).astype(np.int32),
        "tgt": np.concatenate(tgt_l).astype(np.int32),
        "B_curve": curve["B_curve"][pos].astype(np.float32),
        "deflection_norm_eval": curve["deflection_norm"][pos],
        "sm_innovation_eval": curve["sm_innovation"][pos],
        # Stream-level W2-a true `blk[0]` boundary arrays (all non-EOS tokens with prior state)
        "w2a_tok_ids": toks_stream[valid_stream].astype(np.int32),
        "w2a_is_blk0": is_blk0_stream[valid_stream],
        "w2a_deflection_norm": curve["deflection_norm"][valid_stream],
        "w2a_sm_innovation": curve["sm_innovation"][valid_stream],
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


def compute_global_k1_fiber(p1: np.ndarray, U_out: np.ndarray, R_global: np.ndarray) -> np.ndarray:
    rot = U_out[p1].astype(np.float64) @ R_global
    rn = np.linalg.norm(rot, axis=1, keepdims=True)
    return np.where(rn > 1e-12, rot / np.maximum(rn, 1e-12), 0.0).astype(np.float32)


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
    code_git_wayfaring = git_rev_parse(WAYFARING_ROOT, "HEAD")
    code_git_platonic = git_rev_parse(PLATONIC_ROOT, "HEAD")
    prereg_r1_commit = git_rev_parse(WAYFARING_ROOT, "7c2a7579b4be3944d589cb03d69e4d21e173d50d")
    print(f"[Wave 14 W1/W2 R2] Starting on device={device} (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)
    print(f"  Git anchors: wayfaring={code_git_wayfaring[:12]}, platonic={code_git_platonic[:12]}, prereg_r1={prereg_r1_commit[:12]}", flush=True)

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
    W_t_dev = torch.from_numpy(W_unit.T.copy()).to(device)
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
    # PILLAR W1 — SPECTRAL FIBER-ROUTING OVERHEAD (CLEAN EMA, FULL VAL!)
    # =========================================================================
    print("\n--- [Pillar W1 R2] Exact Spectral Dimensions & Lambda Sensitivity ---", flush=True)
    uw_dat = np.load(uw_path)
    M_glob = uw_dat["M_glob"].astype(np.float64)
    del uw_dat

    spec_U_cent = spectral_fiber_dimensions(U_cent[active_mask])
    spec_W_unit = spectral_fiber_dimensions(W_unit[active_mask])
    spec_M_glob = spectral_fiber_dimensions(M_glob)
    V_sm_32 = truncate_atlas_subspace(U_cent[active_mask], U_cent, W_unit, rank=32)["V_r"]
    load_val_lock = "--load-val-lock" in sys.argv
    bs = 512

    if load_val_lock:
        print(f"\n--- [LOAD VAL LOCK] Loading locked pre-test calibration from {CAL_OUT_JSON} ---", flush=True)
        cal_payload = json.loads(CAL_OUT_JSON.read_text())
        w1_sec = cal_payload["pillar_w1_spectra_train_val"]
        w2_sec = cal_payload["pillar_w2_val_cal"]
        w1_ranks = w1_sec["w1_ranks"]
        w1_val_cal = w1_sec["w1_val_cal"]
        w1_trunc_objs: Dict[str, Dict[str, Any]] = {}
        for r_name, r_val in w1_ranks.items():
            if r_val < 128:
                w1_trunc_objs[r_name] = truncate_atlas_subspace(U_cent[active_mask], U_cent, W_unit, rank=r_val)
            else:
                w1_trunc_objs[r_name] = {"rank": 128, "V_r": np.eye(128, dtype=np.float32), "U_proj": U_cent, "W_proj": W_unit, "kept_energy_frac": 1.0, "lost_energy_frac": 0.0}
        val_def_m = float(w2_sec["val_pgeo_norm_stats_0995"]["def_mean"])
        val_def_s = float(w2_sec["val_pgeo_norm_stats_0995"]["def_std"])
        val_sm_m = float(w2_sec["val_pgeo_norm_stats_0995"]["sm_mean"])
        val_sm_s = float(w2_sec["val_pgeo_norm_stats_0995"]["sm_std"])
        best_bb_m4 = float(w2_sec["best_bb_base_only"])
        best_bf_pt = float(w2_sec["best_bf_per_tok"])
        best_piv_cfg = w2_sec["best_pivot_cfg"]
        best_sec_cfg = w2_sec["best_sector_cfg"]
        best_k1_cfg = w2_sec["best_global_k1_cfg"]
        best_cache_cfg = w2_sec["best_cache_cfg"]
        best_cfb_bb = float(w2_sec["best_cache_plus_fb_bb"])
        a_c_f32 = np.float32(best_cache_cfg["alpha"])
        oma_c_f32 = np.float32(1.0 - best_cache_cfg["alpha"])

        # Recompute val pgeo stats for best_piv_cfg["lam_hi"] (~5s) and locked K=16 sector model on 2.0M train slice (~40s)
        ev_lh_val = rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=float(best_piv_cfg["lam_hi"]), V_sm=V_sm_32, eps_sm=1.0)
        pgeo_stats_by_lam = {
            float(best_piv_cfg["lam_hi"]): (
                float(np.mean(ev_lh_val["w2a_deflection_norm"])),
                float(np.std(ev_lh_val["w2a_deflection_norm"]) + 1e-12),
                float(np.mean(ev_lh_val["w2a_sm_innovation"])),
                float(np.std(ev_lh_val["w2a_sm_innovation"]) + 1e-12),
            )
        }
        del ev_lh_val
        print("  Rebuilding locked K=16 train base-sector model (seed=14002)...", flush=True)
        tr_slice = tr_toks[:2_000_000].astype(np.int64)
        curve_tr = rollout_continuous_curve_with_pivots(tr_slice, U_cent, decay_lambda=0.995, eos_id=EOS_ID)
        tr_ok = (tr_slice[:-2] != EOS_ID) & (tr_slice[1:-1] != EOS_ID) & (tr_slice[2:] != EOS_ID)
        idx_tr = np.flatnonzero(tr_ok) + 1
        idx_sub = idx_tr[:: max(1, len(idx_tr) // 300_000)]
        B_sub = curve_tr["B_curve"][idx_sub]
        U_prev_sub = U_out[tr_slice[idx_sub - 1]].astype(np.float64)
        W_next_sub = W_unit[tr_slice[idx_sub + 1]].astype(np.float64)
        del curve_tr
        locked_sl = float(best_sec_cfg["shrink_lam"])
        sec_models = {locked_sl: fit_base_sector_operators_single_stage(B_sub, U_prev_sub, W_next_sub, n_sectors=16, shrink_lambda=locked_sl, seed=14002)}
        R_global_k1 = sec_models[locked_sl]["R_global"]
        del B_sub, U_prev_sub, W_next_sub
    else:
        val_ev = rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=0.995, V_sm=V_sm_32, eps_sm=1.0)
        N_val = len(val_ev["tgt"])
        assert N_val == 242366, f"Expected 242,366 val transitions, got {N_val}"
        spec_B_val = spectral_fiber_dimensions(val_ev["B_curve"])

        # P1-11: Lambda sensitivity sweep (centered & uncentered) for B_val_trajectory
        b_val_lam_sweep: Dict[str, Any] = {}
        for lam_s in [0.95, 0.98, 0.99, 0.995]:
            B_s = val_ev["B_curve"] if lam_s == 0.995 else rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=lam_s)["B_curve"]
            s_unc = spectral_fiber_dimensions(B_s)
            B_sc = B_s.astype(np.float64) - np.mean(B_s.astype(np.float64), axis=0, keepdims=True)
            s_cen = spectral_fiber_dimensions(B_sc)
            b_val_lam_sweep[str(lam_s)] = {
                "uncentered": {k: v for k, v in s_unc.items() if k not in ("probs", "cumsum_energy")},
                "centered": {k: v for k, v in s_cen.items() if k not in ("probs", "cumsum_energy")},
            }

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
            f"B_val(0.995,clean): d_eff={spec_B_val['d_eff']:.2f}, d_total={spec_B_val['d_total']:.2f}, M={spec_B_val['fiber_multiplier']:.3f}x | "
            f"M_glob: d_eff={spec_M_glob['d_eff']:.2f}, d_total={spec_M_glob['d_total']:.2f}, M={spec_M_glob['fiber_multiplier']:.3f}x",
            flush=True,
        )

        # P0-2 + P1-1: ALL 4 ranks use the EXACT SAME clean `rollout_articles_wave14_aligned`
        # and calibrate on FULL val (all 242,366 transitions, exact PREREG {2..20} x {2..20})!
        F_val_sa_full = make_fiber_vec(U_out, val_ev["p1"], val_ev["cur"], t2s, R_proc, a_proc_sa)
        F_val_hyb_full = make_fiber_vec(U_out, val_ev["p1"], val_ev["cur"], t2s, R_proc, 1.0)
        w1_val_cal = {}
        w1_trunc_objs = {}
        bb_grid_w1 = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
        bf_grid_w1 = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]

        for r_name, r_val in w1_ranks.items():
            if r_val < 128:
                tr_obj = truncate_atlas_subspace(U_cent[active_mask], U_cent, W_unit, rank=r_val)
                U_r = tr_obj["U_proj"].astype(np.float32)
                W_r = tr_obj["W_proj"].astype(np.float32)
                V_r = tr_obj["V_r"].astype(np.float32)
                F_r_val = F_val_sa_full @ V_r
                F_r_val /= np.maximum(np.linalg.norm(F_r_val, axis=1, keepdims=True), 1e-12)
                B_r_val = rollout_articles_wave14_aligned(val_articles, U_r, decay_lambda=0.995)["B_curve"]
                lost_e = tr_obj["lost_energy_frac"]
            else:
                tr_obj = {"rank": 128, "V_r": np.eye(128, dtype=np.float32), "U_proj": U_cent, "W_proj": W_unit, "kept_energy_frac": 1.0, "lost_energy_frac": 0.0}
                W_r = W_unit
                F_r_val = F_val_sa_full
                B_r_val = val_ev["B_curve"]
                lost_e = 0.0
            w1_trunc_objs[r_name] = tr_obj
            b_bb, b_bf, best_ppl = sweep_standalone_grid_mps(
                B_r_val, F_r_val, val_ev["tgt"], W_r, log_uni, bb_grid_w1, bf_grid_w1, device=device, batch_size=512,
            )
            w1_val_cal[r_name] = {
                "rank": r_val,
                "lost_energy_frac": float(lost_e),
                "best_bb": b_bb,
                "best_bf": b_bf,
                "val_ppl_full": best_ppl,
                "hit_edge": bool(b_bb in (bb_grid_w1[0], bb_grid_w1[-1]) or b_bf in (bf_grid_w1[0], bf_grid_w1[-1])),
            }
            print(f"  W1 FULL-val {r_name:12s} (r={r_val:3d}, lostE={lost_e:.4f}): bb={b_bb}, bf={b_bf} -> val PPL={best_ppl:.2f}", flush=True)

        # =========================================================================
        # PILLAR W2 — CLEAN EMA, TRUE blk[0] W2-a, VERBATIM GRIDS, DECONFOUNDED CONTROLS
        # =========================================================================
        print("\n--- [Pillar W2 R2] Fitting nested-continuation 4-level recursive MKN-4 on val ---", flush=True)
        t_mkn = time.perf_counter()
        mkn4_val = fit_true_recursive_mkn4_eval_tables(
            tr_toks, val_ev["p2"], val_ev["p1"], val_ev["cur"], vocab_size=V, eos_id=EOS_ID
        )
        print(f"  Built val nested-continuation MKN-4 in {time.perf_counter() - t_mkn:.1f}s (4g={mkn4_val.n_unique_train_4grams:,})", flush=True)

        # W2-a on TRUE `blk[0]` paragraph-start tokens (fixing P1-5!)
        val_def_m = float(np.mean(val_ev["w2a_deflection_norm"]))
        val_def_s = float(np.std(val_ev["w2a_deflection_norm"]) + 1e-12)
        val_sm_m = float(np.mean(val_ev["w2a_sm_innovation"]))
        val_sm_s = float(np.std(val_ev["w2a_sm_innovation"]) + 1e-12)

        val_pgeo_w2a = (val_ev["w2a_deflection_norm"] - val_def_m) / val_def_s + (val_ev["w2a_sm_innovation"] - val_sm_m) / val_sm_s
        val_w2a_n_pos = int(np.sum(val_ev["w2a_is_blk0"]))
        val_w2a_n_tot = int(len(val_ev["w2a_is_blk0"]))
        val_auroc_pgeo = roc_auc_binary(val_ev["w2a_is_blk0"], val_pgeo_w2a)
        val_auroc_def = roc_auc_binary(val_ev["w2a_is_blk0"], val_ev["w2a_deflection_norm"])
        val_auroc_sm = roc_auc_binary(val_ev["w2a_is_blk0"], val_ev["w2a_sm_innovation"])
        val_auroc_surp = roc_auc_binary(val_ev["w2a_is_blk0"], uni_surprisal_tbl[val_ev["w2a_tok_ids"]])
        val_blk0_top10 = [
            {"token": tok.decode([tid]), "token_id": int(tid), "count": int(cnt)}
            for tid, cnt in Counter(val_ev["w2a_tok_ids"][val_ev["w2a_is_blk0"]].tolist()).most_common(10)
        ]
        print(
            f"  W2-a val TRUE blk[0] AUROC (n_pos={val_w2a_n_pos}/{val_w2a_n_tot}): "
            f"P_geo={val_auroc_pgeo:.4f}, def={val_auroc_def:.4f}, sm={val_auroc_sm:.4f}, surp={val_auroc_surp:.4f}",
            flush=True,
        )

        # Fit K=16 single-stage-shrunk base-sector fibers on 2.0M train slice using CLEAN EMA!
        print("  Fitting K=16 single-stage-shrunk base-sector fibers on 2.0M train slice (clean EMA)...", flush=True)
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
        R_global_k1 = sec_models[1e3]["R_global"]
        F_val_global_k1 = compute_global_k1_fiber(val_ev["p1"], U_out, R_global_k1)
        del B_sub, U_prev_sub, W_next_sub

        # Precompute all 18 pivot-base trajectories on val using EXACT PREREG `val P_geo` quantiles {0.85, 0.90, 0.95}!
        piv_cfgs: List[Dict[str, Any]] = []
        piv_Bs: List[np.ndarray] = []
        pgeo_stats_by_lam = {}
        for lam_hi in [0.99, 0.995]:
            ev_hi = val_ev if lam_hi == 0.995 else rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=lam_hi, V_sm=V_sm_32, eps_sm=1.0)
            dm = float(np.mean(ev_hi["w2a_deflection_norm"]))
            ds = float(np.std(ev_hi["w2a_deflection_norm"]) + 1e-12)
            sm = float(np.mean(ev_hi["w2a_sm_innovation"]))
            ss = float(np.std(ev_hi["w2a_sm_innovation"]) + 1e-12)
            st = (dm, ds, sm, ss)
            pgeo_stats_by_lam[lam_hi] = st
            pgeo_hi = (ev_hi["w2a_deflection_norm"] - dm) / ds + (ev_hi["w2a_sm_innovation"] - sm) / ss
            for q_piv in [0.85, 0.90, 0.95]:
                thresh = float(np.quantile(pgeo_hi, q_piv))
                for lam_lo in [0.85, 0.92, 0.96]:
                    ev_ad = rollout_articles_wave14_aligned(
                        val_articles, U_cent, decay_lambda=lam_hi, V_sm=V_sm_32, eps_sm=1.0,
                        adaptive_lambda_lo=lam_lo, pivot_pgeo_thresh=thresh, pgeo_norm_stats=st,
                    )
                    piv_cfgs.append({"lam_hi": lam_hi, "lam_lo": lam_lo, "q_piv": q_piv, "pgeo_thresh": thresh})
                    piv_Bs.append(ev_ad["B_curve"])
        B_val_fixed_099 = rollout_articles_wave14_aligned(val_articles, U_cent, decay_lambda=0.99)["B_curve"]

        # --- SINGLE PASS #1 ON VAL: baseline true_mkn4 + bb_grid (7) ---
        print("  [Val Single-Pass #1] Scoring true_mkn4 + bb_grid (7)...", flush=True)
        bb_grid = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
        bf_grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]

        nll_v_mkn4 = np.empty(N_val, dtype=np.float64)
        sum_bb = np.zeros(len(bb_grid), dtype=np.float64)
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

        best_cache_cfg = {"alpha": 0.08, "decay": 0.995, "val_ppl": 1e18}
        cache_sweep = []
        p_mkn4_tgt_val = np.exp(-nll_v_mkn4)
        for dec in [0.98, 0.99, 0.995, 0.999]:
            rk_v, rv_v = build_sparse_article_cache_rows(val_ev["toks_stream"], val_ev["pos"], decay=dec, eos_id=EOS_ID)
            p_c_ev = np.zeros(N_val, dtype=np.float64)
            has_c = np.zeros(N_val, dtype=np.bool_)
            for i in range(N_val):
                ks = rk_v[i]
                if ks is not None:
                    has_c[i] = True
                    m_hit = ks == val_ev["tgt"][i]
                    if np.any(m_hit):
                        p_c_ev[i] = float(rv_v[i][m_hit][0])
            assert np.all(np.isfinite(p_c_ev))
            for alpha_c in [0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18]:
                p_mix = np.where(has_c, (1.0 - alpha_c) * p_mkn4_tgt_val + alpha_c * p_c_ev, p_mkn4_tgt_val)
                ppl_v = float(np.exp(np.mean(-np.log(np.maximum(p_mix, 1e-38)))))
                assert math.isfinite(ppl_v)
                cache_sweep.append({"alpha": alpha_c, "decay": dec, "val_ppl": ppl_v})
                if ppl_v < best_cache_cfg["val_ppl"]:
                    best_cache_cfg = {"alpha": alpha_c, "decay": dec, "val_ppl": ppl_v}
        print(f"  Val unigram_cache best={best_cache_cfg}", flush=True)

        print("  [Val Single-Pass #2a] Scoring 6 per_tok bf + 18 P_geo pivot bases + fixed_099...", flush=True)
        sum_bfpt = np.zeros(len(bf_grid), dtype=np.float64)
        sum_piv = np.zeros(len(piv_cfgs), dtype=np.float64)
        sum_fix099 = 0.0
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

            db_f99 = torch.from_numpy(B_val_fixed_099[s0:s1]).to(device) @ W_t_dev
            l_f99 = lp + float(best_bb_m4) * db_f99
            sum_fix099 += float((torch.logsumexp(l_f99, dim=1) - l_f99[ar, tgt_t]).sum().item())
            del db_f99, l_f99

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

        del piv_Bs, B_val_fixed_099
        best_fi = int(np.argmin(sum_bfpt))
        best_bf_pt = bf_grid[best_fi]
        best_ppl_pt = float(np.exp(sum_bfpt[best_fi] / N_val))
        bf_pt_sweep = [{"bf": bf, "val_ppl": float(np.exp(sum_bfpt[i] / N_val))} for i, bf in enumerate(bf_grid)]

        best_pi_i = int(np.argmin(sum_piv))
        best_piv_cfg = {**piv_cfgs[best_pi_i], "val_ppl": float(np.exp(sum_piv[best_pi_i] / N_val))}
        piv_sweep = [{**piv_cfgs[i], "val_ppl": float(np.exp(sum_piv[i] / N_val))} for i in range(len(piv_cfgs))]
        val_fixed_099_ppl = float(np.exp(sum_fix099 / N_val))
        print(f"  Val per_tok bf={best_bf_pt} -> {best_ppl_pt:.2f} | fixed_099={val_fixed_099_ppl:.2f} | pivot_base={best_piv_cfg}", flush=True)

        print("  [Val Single-Pass #2b] Scoring 24 sector fibers (full bf_grid) + global K=1 + 6 cache+FB...", flush=True)
        rk_v_best, rv_v_best = build_sparse_article_cache_rows(val_ev["toks_stream"], val_ev["pos"], decay=best_cache_cfg["decay"], eos_id=EOS_ID)
        a_c_f32 = np.float32(best_cache_cfg["alpha"])
        oma_c_f32 = np.float32(1.0 - best_cache_cfg["alpha"])
        cfb_bb_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

        sum_sec = np.zeros((len(sh_lams), len(bf_grid)), dtype=np.float64)
        sum_gk1 = np.zeros(len(bf_grid), dtype=np.float64)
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

            b_sec = torch.empty((len(sh_lams), len(bf_grid)), dtype=torch.float32, device=device)
            for si, sl in enumerate(sh_lams):
                df_s = gt * (torch.from_numpy(F_val_secs[sl][s0:s1]).to(device) @ W_t_dev)
                for fi, bf in enumerate(bf_grid):
                    l_s = l_base if bf == 0.0 else (l_base + float(bf) * df_s)
                    b_sec[si, fi] = (torch.logsumexp(l_s, dim=1) - l_s[ar, tgt_t]).sum()
                    if bf != 0.0:
                        del l_s
                del df_s
            sum_sec += b_sec.cpu().numpy().astype(np.float64)
            del b_sec

            df_k1 = gt * (torch.from_numpy(F_val_global_k1[s0:s1]).to(device) @ W_t_dev)
            b_k1 = torch.empty(len(bf_grid), dtype=torch.float32, device=device)
            for fi, bf in enumerate(bf_grid):
                l_k1 = l_base if bf == 0.0 else (l_base + float(bf) * df_k1)
                b_k1[fi] = (torch.logsumexp(l_k1, dim=1) - l_k1[ar, tgt_t]).sum()
                if bf != 0.0:
                    del l_k1
            sum_gk1 += b_k1.cpu().numpy().astype(np.float64)
            del b_k1, df_k1, lp, l_base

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
        best_sec_cfg = {"shrink_lam": sh_lams[int(best_si)], "bf": bf_grid[int(best_sfi)], "val_ppl": float(np.exp(sum_sec[best_si, best_sfi] / N_val))}
        sec_sweep = [{"shrink_lam": sh_lams[i], "bf": bf_grid[j], "val_ppl": float(np.exp(sum_sec[i, j] / N_val))} for i in range(len(sh_lams)) for j in range(len(bf_grid))]

        best_k1_i = int(np.argmin(sum_gk1))
        best_k1_cfg = {"bf": bf_grid[best_k1_i], "val_ppl": float(np.exp(sum_gk1[best_k1_i] / N_val))}

        best_ci_b = int(np.argmin(sum_cfb))
        best_cfb_bb = cfb_bb_grid[best_ci_b]
        best_cfb_ppl = float(np.exp(sum_cfb[best_ci_b] / N_val))
        cfb_sweep = [{"bb": bb, "val_ppl": float(np.exp(sum_cfb[i] / N_val))} for i, bb in enumerate(cfb_bb_grid)]
        print(f"  Val sector_fiber={best_sec_cfg} | global_k1={best_k1_cfg} | cache+FB bb={best_cfb_bb} -> {best_cfb_ppl:.2f}", flush=True)

        cal_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "round": "R2",
            "splits_used": ["train", "val"],
            "provenance": {
                "preregistration_sha256": sha256_file(PREREG_MD),
                "preregistration_git_commit": prereg_r1_commit,
                "preregistration_r2_addendum_sha256": sha256_file(PREREG_R2_MD) if PREREG_R2_MD.exists() else None,
                "code_git_commit_wayfaring": code_git_wayfaring,
                "code_git_commit_platonic": code_git_platonic,
                "wave14_module_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "wave14_continuous_fiber.py"),
                "script_sha256": sha256_file(Path(__file__)),
                "atlas_cache_sha256": sha256_file(atlas_path),
                "trigram_uw_cache_sha256": sha256_file(uw_path),
            },
            "pillar_w1_spectra_train_val": {
                "U_centered_active": {k: v for k, v in spec_U_cent.items() if k not in ("probs", "cumsum_energy")},
                "W_unit_active": {k: v for k, v in spec_W_unit.items() if k not in ("probs", "cumsum_energy")},
                "B_val_trajectory_0995": {k: v for k, v in spec_B_val.items() if k not in ("probs", "cumsum_energy")},
                "B_val_lambda_sensitivity": b_val_lam_sweep,
                "M_glob_trigram": {k: v for k, v in spec_M_glob.items() if k not in ("probs", "cumsum_energy")},
                "w1_ranks": w1_ranks,
                "w1_val_cal": w1_val_cal,
            },
            "pillar_w2_val_cal": {
                "val_n_transitions": int(N_val),
                "val_w2a_n_pos_blk0": val_w2a_n_pos,
                "val_w2a_n_total_stream": val_w2a_n_tot,
                "val_w2a_blk0_top10": val_blk0_top10,
                "val_pgeo_norm_stats_0995": {"def_mean": val_def_m, "def_std": val_def_s, "sm_mean": val_sm_m, "sm_std": val_sm_s},
                "val_w2a_auroc_pgeo": val_auroc_pgeo,
                "val_w2a_auroc_def_only": val_auroc_def,
                "val_w2a_auroc_sm_only": val_auroc_sm,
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
                "val_fixed_099_ppl": val_fixed_099_ppl,
                "best_pivot_cfg": best_piv_cfg,
                "piv_sweep": piv_sweep,
                "best_sector_cfg": best_sec_cfg,
                "sec_sweep": sec_sweep,
                "best_global_k1_cfg": best_k1_cfg,
                "best_cache_cfg": best_cache_cfg,
                "cache_sweep": cache_sweep,
                "best_cache_plus_fb_bb": best_cfb_bb,
                "cfb_sweep": cfb_sweep,
            },
        }
        CAL_OUT_JSON.write_text(json.dumps(cal_payload, indent=2))
        print(f"Saved R2 val calibration lock -> {CAL_OUT_JSON} (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)
        del mkn4_val, val_ev, F_val_sa_full, F_val_hyb_full, F_val_secs, F_val_global_k1, rk_v_best, rv_v_best

    # =========================================================================
    # CONFIRMATORY TEST EVALUATION (20 STRICTLY ARTICLE-DISJOINT CHUNKS)
    # =========================================================================
    print("\n=== [CONFIRMATORY TEST R2] Rollout 20 disjoint chunks & nested MKN-4 ===", flush=True)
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

    # Audit 1 (P2-11): Explicit 20 edge/interior contexts (5 block-start p2=-1, 5 unseen-4g/seen-3g, 5 unseen-4g/unseen-3g, 5 seen-4g)
    g4_arr = np.where(mkn4_test.ctx3_idx >= 0, mkn4_test.gamma4[np.maximum(mkn4_test.ctx3_idx, 0)], 1.0)
    g3_arr = np.where(mkn4_test.ctx2_idx >= 0, mkn4_test.gamma3[np.maximum(mkn4_test.ctx2_idx, 0)], 1.0)
    idx_p2m1 = np.flatnonzero(all_te_p2 == -1)[:5]
    idx_un4 = np.flatnonzero((all_te_p2 != -1) & (g4_arr == 1.0) & (g3_arr < 1.0))[:5]
    idx_un3 = np.flatnonzero((all_te_p2 != -1) & (g4_arr == 1.0) & (g3_arr == 1.0))[:5]
    idx_int4 = np.flatnonzero((all_te_p2 != -1) & (g4_arr < 1.0))[:5]
    audit_idx = np.concatenate([idx_p2m1, idx_un4, idx_un3, idx_int4])
    assert len(audit_idx) == 20, f"Expected 20 explicit edge/interior contexts, got {len(audit_idx)}"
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
    print(f"  Audit 1 (explicit 5+5+5+5 edge/interior ctx): MKN-4={mkn4_max_norm_err:.3e}, Gibbs={gibbs_20ctx_max_norm_err:.3e}", flush=True)

    # Audit 2 (P2-10): Exact 0.0e+00 causality on BOTH fixed-0.995 AND adaptive-pivot streams + cache + sector
    sec_best_model = sec_models[best_sec_cfg["shrink_lam"]]
    piv_st_best = pgeo_stats_by_lam[best_piv_cfg["lam_hi"]]
    ce0 = chunk_evs[0]
    cut = len(ce0["toks_stream"]) // 2
    toks0_mut = ce0["toks_stream"].copy()
    toks0_mut[cut:] = (toks0_mut[cut:] + 137) % (V - 1)
    pre_cut_mask = ce0["pos"] < cut
    pre_pos = ce0["pos"][pre_cut_mask]

    c0_fix_o = rollout_continuous_curve_with_pivots(ce0["toks_stream"], U_cent, decay_lambda=0.995, eos_id=EOS_ID, V_sm=V_sm_32, eps_sm=1.0)
    c0_fix_m = rollout_continuous_curve_with_pivots(toks0_mut, U_cent, decay_lambda=0.995, eos_id=EOS_ID, V_sm=V_sm_32, eps_sm=1.0)
    c0_piv_o = rollout_continuous_curve_with_pivots(
        ce0["toks_stream"], U_cent, decay_lambda=best_piv_cfg["lam_hi"], eos_id=EOS_ID, V_sm=V_sm_32, eps_sm=1.0,
        adaptive_lambda_lo=best_piv_cfg["lam_lo"], pivot_pgeo_thresh=best_piv_cfg["pgeo_thresh"], pgeo_norm_stats=piv_st_best,
    )
    c0_piv_m = rollout_continuous_curve_with_pivots(
        toks0_mut, U_cent, decay_lambda=best_piv_cfg["lam_hi"], eos_id=EOS_ID, V_sm=V_sm_32, eps_sm=1.0,
        adaptive_lambda_lo=best_piv_cfg["lam_lo"], pivot_pgeo_thresh=best_piv_cfg["pgeo_thresh"], pgeo_norm_stats=piv_st_best,
    )
    caus_fix_b = float(np.max(np.abs(c0_fix_o["B_curve"][:cut] - c0_fix_m["B_curve"][:cut])))
    caus_piv_b = float(np.max(np.abs(c0_piv_o["B_curve"][:cut] - c0_piv_m["B_curve"][:cut])))
    caus_def = float(np.max(np.abs(c0_fix_o["deflection_norm"][:cut] - c0_fix_m["deflection_norm"][:cut])))
    caus_sm = float(np.max(np.abs(c0_fix_o["sm_innovation"][:cut] - c0_fix_m["sm_innovation"][:cut])))

    rk_orig, rv_orig = build_sparse_article_cache_rows(ce0["toks_stream"], ce0["pos"], decay=best_cache_cfg["decay"], eos_id=EOS_ID)
    rk_mut, rv_mut = build_sparse_article_cache_rows(toks0_mut, ce0["pos"], decay=best_cache_cfg["decay"], eos_id=EOS_ID)
    caus_cache = 0.0
    for idx_i in np.flatnonzero(pre_cut_mask):
        ko, vo = rk_orig[int(idx_i)], rv_orig[int(idx_i)]
        km, vm = rk_mut[int(idx_i)], rv_mut[int(idx_i)]
        if ko is None and km is None:
            continue
        assert ko is not None and km is not None and np.array_equal(ko, km)
        caus_cache = max(caus_cache, float(np.max(np.abs(vo - vm))))

    sec_o = compute_sector_syntax_fiber(c0_fix_o["B_curve"][pre_pos], ce0["p1"][pre_cut_mask], U_out, sec_best_model["centroids"], sec_best_model["R_sectors"])
    sec_m = compute_sector_syntax_fiber(c0_fix_m["B_curve"][pre_pos], ce0["p1"][pre_cut_mask], U_out, sec_best_model["centroids"], sec_best_model["R_sectors"])
    caus_sec = float(np.max(np.abs(sec_o - sec_m)))
    assert caus_fix_b == 0.0 and caus_piv_b == 0.0 and caus_def == 0.0 and caus_sm == 0.0 and caus_cache == 0.0 and caus_sec == 0.0
    print(f"  Audit 2 (chunk-0 causality {cut} rows): fixB={caus_fix_b:.1e}, pivB={caus_piv_b:.1e}, def={caus_def:.1e}, sm={caus_sm:.1e}, cache={caus_cache:.1e}, sec={caus_sec:.1e}", flush=True)

    # --- PILLAR W1 TEST (UNIFIED CLEAN PIPELINE ACROSS ALL 4 RANKS!) ---
    print("\n--- [Pillar W1 TEST R2] Standalone truncation sweep across 20 chunks ---", flush=True)
    w1_chunk_nll: Dict[str, List[float]] = {k: [] for k in w1_ranks}
    w1_total_nll: Dict[str, float] = {k: 0.0 for k in w1_ranks}
    for ci, (ch, ce) in enumerate(zip(test_chunks, chunk_evs)):
        F_sa_c = make_fiber_vec(U_out, ce["p1"], ce["cur"], t2s, R_proc, a_proc_sa)
        for r_name, r_val in w1_ranks.items():
            tr_obj = w1_trunc_objs[r_name]
            U_r = tr_obj["U_proj"].astype(np.float32)
            W_r = tr_obj["W_proj"].astype(np.float32)
            V_r = tr_obj["V_r"].astype(np.float32)
            if r_val < 128:
                F_r = F_sa_c @ V_r
                F_r /= np.maximum(np.linalg.norm(F_r, axis=1, keepdims=True), 1e-12)
                B_r = rollout_articles_wave14_aligned(ch, U_r, decay_lambda=0.995)["B_curve"]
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

    # --- PILLAR W2 TEST (ALL 7 PREREG ARMS + 2 R2 DECONFOUNDING CONTROLS) ---
    print("\n--- [Pillar W2 TEST R2] Single-Pass 20-Chunk Scoring for 9 MKN-4 Arms ---", flush=True)
    w2a_chunk_pgeo, w2a_chunk_def, w2a_chunk_sm, w2a_chunk_surp = [], [], [], []
    w2a_total_pos = 0
    w2a_total_stream = 0
    test_blk0_counter: Counter = Counter()

    w2b_arms = [
        "true_mkn4",
        "true_mkn4_plus_unigram_cache",
        "true_mkn4_plus_base_only",
        "true_mkn4_plus_pivot_base",
        "true_mkn4_plus_sector_fiber",
        "true_mkn4_plus_per_tok_fiber",
        "true_mkn4_plus_cache_plus_fb",
        "ctrl_base_fixed_lam_hi",
        "ctrl_global_k1_fiber",
    ]
    w2b_chunk_nll: Dict[str, List[float]] = {a: [] for a in w2b_arms}
    w2b_total_nll: Dict[str, float] = {a: 0.0 for a in w2b_arms}
    w2b_total_top1: Dict[str, float] = {a: 0.0 for a in w2b_arms}
    parity_audit: Dict[str, Any] = {}

    for ci, (ch, ce, (s0_c, s1_c)) in enumerate(zip(test_chunks, chunk_evs, chunk_slices)):
        n_c = len(ce["tgt"])
        c2_c = mkn4_test.ctx2_idx[s0_c:s1_c]
        c3_c = mkn4_test.ctx3_idx[s0_c:s1_c]

        # W2-a TRUE `blk[0]` paragraph-start evaluation (P1-5)
        pgeo_c = (ce["w2a_deflection_norm"] - val_def_m) / val_def_s + (ce["w2a_sm_innovation"] - val_sm_m) / val_sm_s
        y_blk0 = ce["w2a_is_blk0"]
        w2a_total_pos += int(np.sum(y_blk0))
        w2a_total_stream += int(len(y_blk0))
        test_blk0_counter.update(ce["w2a_tok_ids"][y_blk0].tolist())
        w2a_chunk_pgeo.append(roc_auc_binary(y_blk0, pgeo_c))
        w2a_chunk_def.append(roc_auc_binary(y_blk0, ce["w2a_deflection_norm"]))
        w2a_chunk_sm.append(roc_auc_binary(y_blk0, ce["w2a_sm_innovation"]))
        w2a_chunk_surp.append(roc_auc_binary(y_blk0, uni_surprisal_tbl[ce["w2a_tok_ids"]]))

        ev_piv_c = rollout_articles_wave14_aligned(
            ch, U_cent, decay_lambda=best_piv_cfg["lam_hi"], V_sm=V_sm_32, eps_sm=1.0,
            adaptive_lambda_lo=best_piv_cfg["lam_lo"], pivot_pgeo_thresh=best_piv_cfg["pgeo_thresh"], pgeo_norm_stats=piv_st_best,
        )
        ev_fix_lh = ce if best_piv_cfg["lam_hi"] == 0.995 else rollout_articles_wave14_aligned(ch, U_cent, decay_lambda=best_piv_cfg["lam_hi"])
        F_pt_c = make_fiber_vec(U_out, ce["p1"], ce["cur"], t2s, R_proc, 1.0)
        F_sec_c = compute_sector_syntax_fiber(ce["B_curve"], ce["p1"], U_out, sec_best_model["centroids"], sec_best_model["R_sectors"])
        F_k1_c = compute_global_k1_fiber(ce["p1"], U_out, R_global_k1)
        rk_c, rv_c = build_sparse_article_cache_rows(ce["toks_stream"], ce["pos"], decay=best_cache_cfg["decay"], eos_id=EOS_ID)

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
            db_flh = db if best_piv_cfg["lam_hi"] == 0.995 else (torch.from_numpy(ev_fix_lh["B_curve"][b0:b1]).to(device) @ W_t_dev)
            df_pt = gt * (torch.from_numpy(F_pt_c[b0:b1]).to(device) @ W_t_dev)
            df_sec = gt * (torch.from_numpy(F_sec_c[b0:b1]).to(device) @ W_t_dev)
            df_k1 = gt * (torch.from_numpy(F_k1_c[b0:b1]).to(device) @ W_t_dev)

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
                "ctrl_base_fixed_lam_hi": lp + float(best_bb_m4) * db_flh,
                "ctrl_global_k1_fiber": lp + float(best_bb_m4) * db + float(best_k1_cfg["bf"]) * df_k1,
            }
            for aname, lg in logits_map.items():
                lse = torch.logsumexp(lg, dim=1)
                c_nlls_buf[aname][b0:b1] = (lse - lg[ar, tgt_t]).cpu().numpy().astype(np.float64)
                c_t1_buf[aname][b0:b1] = (torch.argmax(lg, dim=1) == tgt_t).cpu().numpy().astype(np.float64)
                del lse
            del logits_map, lp, lp_c, db, db_piv, db_flh, df_pt, df_sec, df_k1, gt, tgt_t, ar
        if device.type == "mps":
            torch.mps.empty_cache()

        for aname in w2b_arms:
            w2b_chunk_nll[aname].append(float(np.mean(c_nlls_buf[aname])))
            w2b_total_nll[aname] += float(np.sum(c_nlls_buf[aname]))
            w2b_total_top1[aname] += float(np.sum(c_t1_buf[aname]))

        # MPS-vs-CPU64 parity check on chunk 0 first 512 transitions across ALL 9 arms (P2-11)!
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
            arm_specs = [
                ("true_mkn4", P64, None, None, 0.0, 0.0),
                ("true_mkn4_plus_unigram_cache", P64_cache, None, None, 0.0, 0.0),
                ("true_mkn4_plus_base_only", P64, ce["B_curve"][:n_par], None, best_bb_m4, 0.0),
                ("true_mkn4_plus_pivot_base", P64, ev_piv_c["B_curve"][:n_par], None, best_bb_m4, 0.0),
                ("true_mkn4_plus_sector_fiber", P64, ce["B_curve"][:n_par], F_sec_c[:n_par], best_bb_m4, best_sec_cfg["bf"]),
                ("true_mkn4_plus_per_tok_fiber", P64, ce["B_curve"][:n_par], F_pt_c[:n_par], best_bb_m4, best_bf_pt),
                ("true_mkn4_plus_cache_plus_fb", P64_cache, ce["B_curve"][:n_par], F_pt_c[:n_par], best_cfb_bb, best_bf_pt),
                ("ctrl_base_fixed_lam_hi", P64, ev_fix_lh["B_curve"][:n_par], None, best_bb_m4, 0.0),
                ("ctrl_global_k1_fiber", P64, ce["B_curve"][:n_par], F_k1_c[:n_par], best_bb_m4, best_k1_cfg["bf"]),
            ]
            for aname, p_arg, b_arg, f_arg, bb_v, bf_v in arm_specs:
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
            print(f"  Audit 3: ALL-9-arm chunk-0 MPS-vs-CPU64 max_abs_diff <= {max(v['max_abs_diff'] for v in parity_audit.values()):.3e}", flush=True)

    w2b_summary = {
        a: {
            "overall_nll": float(w2b_total_nll[a] / test_n_trans),
            "overall_ppl": float(np.exp(w2b_total_nll[a] / test_n_trans)),
            "top1_acc": float(w2b_total_top1[a] / test_n_trans),
            "per_chunk_nll": w2b_chunk_nll[a],
        }
        for a in w2b_arms
    }
    test_blk0_top10 = [
        {"token": tok.decode([tid]), "token_id": int(tid), "count": int(cnt)}
        for tid, cnt in test_blk0_counter.most_common(10)
    ]
    print(
        f"  W2-a TEST TRUE blk[0] AUROC (n_pos={w2a_total_pos}/{w2a_total_stream}): P_geo={np.mean(w2a_chunk_pgeo):.4f}, "
        f"def={np.mean(w2a_chunk_def):.4f}, sm={np.mean(w2a_chunk_sm):.4f}, surp={np.mean(w2a_chunk_surp):.4f}",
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

    # R2 Deconfounding Diagnostics (outside pre-registered Holm-7)
    diag_piv_vs_fix_lh = paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_pivot_base"]), np.array(w2b_chunk_nll["ctrl_base_fixed_lam_hi"]))
    diag_sec_vs_k1 = paired_wilcoxon_report(np.array(w2b_chunk_nll["true_mkn4_plus_sector_fiber"]), np.array(w2b_chunk_nll["ctrl_global_k1_fiber"]))
    diag_sm_vs_chance = paired_wilcoxon_report(np.array(w2a_chunk_sm), np.full(20, 0.5), higher_is_better=True)

    # P1-9: Exact NLL overlap decomposition (MKN-4 -> cache vs FB vs cache+FB)
    nll_m = w2b_summary["true_mkn4"]["overall_nll"]
    nll_c = w2b_summary["true_mkn4_plus_unigram_cache"]["overall_nll"]
    nll_fb = w2b_summary["true_mkn4_plus_per_tok_fiber"]["overall_nll"]
    nll_cfb = w2b_summary["true_mkn4_plus_cache_plus_fb"]["overall_nll"]
    gain_c = nll_m - nll_c
    gain_fb = nll_m - nll_fb
    gain_cfb = nll_m - nll_cfb
    gain_fb_atop_c = nll_c - nll_cfb
    overlap_nats = gain_fb - gain_fb_atop_c
    retained_frac = gain_fb_atop_c / max(gain_fb, 1e-12)

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "round": "R2",
        "elapsed_sec": float(time.perf_counter() - t0),
        "device": str(device),
        "n_test_articles": len(test_articles),
        "n_test_chunks": 20,
        "n_test_transitions": int(test_n_trans),
        "eval_subset_protocol": "blocks with length L >= 4, positions js in [1, L-2] (skipping block-initial js=0 and block-final js=L-1; n-gram contexts reset per block; continuous base/cache reset per article EOS).",
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "preregistration_git_commit": prereg_r1_commit,
            "preregistration_r2_addendum_sha256": sha256_file(PREREG_R2_MD) if PREREG_R2_MD.exists() else None,
            "code_git_commit_wayfaring": code_git_wayfaring,
            "code_git_commit_platonic": code_git_platonic,
            "loaded_from_val_lock": bool(load_val_lock),
            "val_calibration_git_commit_wayfaring": cal_payload.get("provenance", {}).get("code_git_commit_wayfaring"),
            "val_calibration_sha256": sha256_file(CAL_OUT_JSON),
            "wave14_module_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "wave14_continuous_fiber.py"),
            "script_sha256": sha256_file(Path(__file__)),
            "atlas_cache_sha256": sha256_file(atlas_path),
            "trigram_uw_cache_sha256": sha256_file(uw_path),
        },
        "verification_audits": {
            "mkn4_20ctx_explicit_edge_interior_max_sum_err": mkn4_max_norm_err,
            "gibbs_20ctx_explicit_edge_interior_max_sum_err": gibbs_20ctx_max_norm_err,
            "chunk0_causality_rows": int(cut),
            "chunk0_causality_eval_rows": int(np.sum(pre_cut_mask)),
            "chunk0_causality_max_fix_b": caus_fix_b,
            "chunk0_causality_max_piv_b": caus_piv_b,
            "chunk0_causality_max_def": caus_def,
            "chunk0_causality_max_sm": caus_sm,
            "chunk0_causality_max_cache": caus_cache,
            "chunk0_causality_max_sec": caus_sec,
            "mps_vs_cpu64_parity_all_9_arms": parity_audit,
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
        "pillar_w2a_true_blk0": {
            "n_boundary_tokens": int(w2a_total_pos),
            "n_total_stream_tokens": int(w2a_total_stream),
            "top10_boundary_tokens": test_blk0_top10,
            "per_chunk_auroc_pgeo": w2a_chunk_pgeo,
            "per_chunk_auroc_def_only": w2a_chunk_def,
            "per_chunk_auroc_sm_only": w2a_chunk_sm,
            "per_chunk_auroc_unigram_surp": w2a_chunk_surp,
            "mean_auroc_pgeo": float(np.mean(w2a_chunk_pgeo)),
            "mean_auroc_def_only": float(np.mean(w2a_chunk_def)),
            "mean_auroc_sm_only": float(np.mean(w2a_chunk_sm)),
            "mean_auroc_unigram_surp": float(np.mean(w2a_chunk_surp)),
            "exploratory_sm_only_vs_chance": diag_sm_vs_chance,
        },
        "pillar_w2b": {
            "arms": w2b_summary,
            "contrasts_holm7": {k: v for k, v in w2_contrasts},
            "deconfounding_diagnostics": {
                "pivot_vs_matched_fixed_lam_hi": diag_piv_vs_fix_lh,
                "sector_k16_vs_global_k1": diag_sec_vs_k1,
            },
            "cache_fb_nll_overlap_decomposition": {
                "gain_cache_only_nats": float(gain_c),
                "gain_fb_only_nats": float(gain_fb),
                "gain_cache_plus_fb_nats": float(gain_cfb),
                "gain_fb_atop_cache_nats": float(gain_fb_atop_c),
                "overlap_nats": float(overlap_nats),
                "fb_gain_retained_atop_cache_frac": float(retained_frac),
            },
        },
    }
    TEST_OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[Wave 14 W1/W2 R2] DONE in {time.perf_counter() - t0:.1f}s -> {TEST_OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
