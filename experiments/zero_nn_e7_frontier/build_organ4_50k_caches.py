#!/usr/bin/env python3
"""
Deterministic Cache Builder for the 50K Coherence Capital Atlas x Organ 4 Procrustes Gauge Study.

Builds (or verifies when already cached) strictly from WikiText-103 `train` (zero `val`/`test` access):
  1. `cache/cc_dirjw_p05_80st_s911.npz`
       50,257-token Directed Bipartite Jordan-Wielandt Coherence Capital Atlas (`dim=256`,
       `U_out, W_in in R^{50257 x 128}`, `p=0.5`, `steps=80`, `inner_steps=2`, `seed=911`)
       solved from `cache/wt103_pool49m_sppmi_dir.npz`.
  2. `cache/wt103_trigram_stats_k2000_uw.npz` (forward `U_out[t-1] -> W_in[t+1]`)
  3. `cache/wt103_trigram_stats_k2000_uu.npz` (forward `U_out[t-1] -> U_out[t+1]`)
  4. `cache/wt103_trigram_stats_k2000_ww.npz` (reverse `W_in[t+1] -> W_in[t-1]`)
       Per-slot `(M_w, G_w)` trigram sufficient statistics across all `119,085,169` WikiText-103
       `train` tokens for the top `K_op = 2,000` active tokens (strictly excluding `<|endoftext|>`).

Usage:
  python3 build_organ4_50k_caches.py           # verify existing caches or build missing ones
  python3 build_organ4_50k_caches.py --force   # rebuild all four caches from scratch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
SPPMI_DIR_PATH = CACHE_DIR / "wt103_pool49m_sppmi_dir.npz"
ATLAS_CACHE = CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))

from zero_nn import solve_sparse_directed_coherence_capital

EOS_ID = 50256
K_OP = 2000
MIN_COUNT = 50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_or_load_atlas(force: bool = False) -> Dict[str, Any]:
    """Solve or load the 50,257-token Directed Bipartite Jordan-Wielandt Coherence Capital atlas."""
    if ATLAS_CACHE.exists() and not force:
        dat = np.load(ATLAS_CACHE)
        return {
            "U_out": dat["U_out"].astype(np.float32),
            "W_in": dat["W_in"].astype(np.float32),
            "gamma_self": float(dat["gamma_self"]),
            "logC_final": float(dat["logC_final"]),
            "pr_jw": float(dat["pr_jw"]),
            "monotone_legal": bool(dat["monotone_legal"]),
            "cached": True,
        }

    ts = time.perf_counter()
    SPPMI_dir = sp.load_npz(SPPMI_DIR_PATH).tocsr().astype(np.float32)
    Z_jw, bath = solve_sparse_directed_coherence_capital(
        SPPMI_dir, dim=256, p=0.5, steps=80, inner_steps=2, seed=911
    )
    solve_time_s = round(time.perf_counter() - ts, 2)
    U_out = bath.U_out.astype(np.float32)
    W_in = bath.W_in.astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        ATLAS_CACHE,
        Z_concat=Z_jw.astype(np.float32),
        U_out=U_out,
        W_in=W_in,
        C_jw=bath.C_jw.astype(np.float64),
        gamma_self=np.array(float(bath.gamma_self), dtype=np.float64),
        logC_final=np.array(float(bath.log_capital), dtype=np.float64),
        pr_jw=np.array(float(bath.pr_jw), dtype=np.float64),
        monotone_legal=np.array(bool(bath.monotone_legal)),
        solve_time_s=np.array(solve_time_s, dtype=np.float64),
    )
    return {
        "U_out": U_out,
        "W_in": W_in,
        "gamma_self": float(bath.gamma_self),
        "logC_final": float(bath.log_capital),
        "pr_jw": float(bath.pr_jw),
        "monotone_legal": bool(bath.monotone_legal),
        "solve_time_s": solve_time_s,
        "cached": False,
    }


def build_or_load_trigram_stats(
    cache_path: Path,
    toks: np.ndarray,
    X_left: np.ndarray,
    Y_right: np.ndarray,
    top_ids: np.ndarray,
    *,
    reverse: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Single-pass chunked accumulation of per-slot (M_w, G_w) sufficient statistics from train tokens."""
    if cache_path.exists() and not force:
        return {"path": str(cache_path), "cached": True, "sha256": sha256_file(cache_path)}

    t0 = time.perf_counter()
    V, d = X_left.shape
    K = int(top_ids.size)
    tok_to_slot = np.full(V, K, dtype=np.int32)
    tok_to_slot[top_ids] = np.arange(K, dtype=np.int32)

    p2 = (toks[2:] if reverse else toks[:-2]).astype(np.int32, copy=False)
    mid = toks[1:-1].astype(np.int32, copy=False)
    nxt = (toks[:-2] if reverse else toks[2:]).astype(np.int32, copy=False)
    valid = (p2 != EOS_ID) & (mid != EOS_ID) & (nxt != EOS_ID)
    p2 = p2[valid]
    mid = mid[valid]
    nxt = nxt[valid]

    chunk = 350_000
    M_glob = np.zeros((d, d), dtype=np.float64)
    G_glob = np.zeros((d, d), dtype=np.float64)
    for s0 in range(0, mid.size, chunk):
        s1 = min(s0 + chunk, mid.size)
        Uc = X_left[p2[s0:s1]]
        Vc = Y_right[nxt[s0:s1]]
        M_glob += (Uc.T @ Vc).astype(np.float64)
        G_glob += (Uc.T @ Uc).astype(np.float64)

    slots_all = tok_to_slot[mid]
    in_top = slots_all < K
    slots_k = slots_all[in_top]
    p2_k = p2[in_top]
    nxt_k = nxt[in_top]
    order = np.argsort(slots_k, kind="quicksort").astype(np.int32)
    slots_s = slots_k[order]
    p2_s = p2_k[order]
    nxt_s = nxt_k[order]
    bounds = np.searchsorted(slots_s, np.arange(K + 1, dtype=np.int32))

    M_slots = np.zeros((K, d, d), dtype=np.float64)
    G_slots = np.zeros((K, d, d), dtype=np.float64)
    counts = np.zeros(K + 1, dtype=np.int64)
    counts[K] = int(mid.size)

    for s in range(K):
        lo, hi = int(bounds[s]), int(bounds[s + 1])
        cnt = hi - lo
        counts[s] = cnt
        if cnt < MIN_COUNT:
            continue
        if cnt <= chunk:
            Uw = X_left[p2_s[lo:hi]]
            Vw = Y_right[nxt_s[lo:hi]]
            M_slots[s] = (Uw.T @ Vw).astype(np.float64)
            G_slots[s] = (Uw.T @ Uw).astype(np.float64)
        else:
            Mw = np.zeros((d, d), dtype=np.float64)
            Gw = np.zeros((d, d), dtype=np.float64)
            for c0 in range(lo, hi, chunk):
                c1 = min(c0 + chunk, hi)
                Uc = X_left[p2_s[c0:c1]]
                Vc = Y_right[nxt_s[c0:c1]]
                Mw += (Uc.T @ Vc).astype(np.float64)
                Gw += (Uc.T @ Uc).astype(np.float64)
            M_slots[s] = Mw
            G_slots[s] = Gw

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        tok_to_slot=tok_to_slot,
        counts=counts,
        M_glob=M_glob,
        G_glob=G_glob,
        M_slots=M_slots,
        G_slots=G_slots,
    )
    return {
        "path": str(cache_path),
        "cached": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_trigrams": int(counts[K]),
        "sha256": sha256_file(cache_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/verify train-only Organ 4 50K caches.")
    parser.add_argument("--force", action="store_true", help="Rebuild all four caches from scratch.")
    args = parser.parse_args()

    started = datetime.now(timezone.utc).isoformat()
    print(f"[{started}] Organ 4 50K cache builder (force={args.force})", flush=True)

    atlas = build_or_load_atlas(force=args.force)
    U_out, W_in = atlas["U_out"], atlas["W_in"]
    V = U_out.shape[0]
    atlas_sha = sha256_file(ATLAS_CACHE)
    print(f"  Atlas ready (cached={atlas['cached']}): sha256={atlas_sha}", flush=True)

    uw_path = CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz"
    uu_path = CACHE_DIR / "wt103_trigram_stats_k2000_uu.npz"
    ww_path = CACHE_DIR / "wt103_trigram_stats_k2000_ww.npz"

    need_build = args.force or not (uw_path.exists() and uu_path.exists() and ww_path.exists())
    if need_build:
        SPPMI_dir = sp.load_npz(SPPMI_DIR_PATH).tocsr().astype(np.float32)
        toks_dict = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
        train_all = toks_dict["train"].numpy().astype(np.int32)
        del toks_dict  # Immediately drop val/test; strictly train-only cache build.

        train_uni_counts = np.bincount(train_all, minlength=V).astype(np.int64)
        row_deg = np.asarray(SPPMI_dir.sum(axis=1)).ravel()
        col_deg = np.asarray(SPPMI_dir.sum(axis=0)).ravel()
        valid_tok = np.flatnonzero((row_deg > 0) & (col_deg > 0) & (np.arange(V) != EOS_ID))
        top_k_ids = valid_tok[np.argsort(train_uni_counts[valid_tok])[::-1][:K_OP]]
    else:
        train_all = np.empty(0, dtype=np.int32)
        top_k_ids = np.empty(0, dtype=np.int64)

    r_uw = build_or_load_trigram_stats(uw_path, train_all, U_out, W_in, top_k_ids, reverse=False, force=args.force)
    r_uu = build_or_load_trigram_stats(uu_path, train_all, U_out, U_out, top_k_ids, reverse=False, force=args.force)
    r_ww = build_or_load_trigram_stats(ww_path, train_all, W_in, W_in, top_k_ids, reverse=True, force=args.force)

    summary = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "atlas_cache_sha256": atlas_sha,
        "trigram_uw_sha256": r_uw["sha256"],
        "trigram_uu_sha256": r_uu["sha256"],
        "trigram_ww_sha256": r_ww["sha256"],
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
