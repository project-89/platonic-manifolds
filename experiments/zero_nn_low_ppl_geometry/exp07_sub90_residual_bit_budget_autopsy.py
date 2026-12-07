"""
EXP-07 (Zero-NN Low-PPL Text Geometry): Surgical Residual Bit-Budget Autopsy of
the `88.62` PPL Pure-Physics Manifold (`EXP-06C`) on `WT-103 data/1` Validation.

Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
Strictly diagnostic X-ray on `WT-103 data/0` (119M) -> `WT-103 data/1` (`4,880`
valid tokens; sealed `data/2` untouched!). Pure NumPy, zero `scipy`, zero `torch`,
zero hardcoded host paths.

Dissects EVERY nat of the remaining `4.484` nats (`88.62` PPL) across 6 orthogonal
geometric axes:
  1. Exact Local Order Gap vs Empirical 2/3/4/5-gram Rulers (`WT-103 data/0`):
     Quantifies how much of `Arm 3 (141.48)` -> `5-gram (86.19)` lives in:
       (a) Top-512 Gauge pivots (UV 2-step curvature cusps / left-rank saturation),
       (b) Uncovered non-top-512 content pivots (missing IR class-gauge transport),
       (c) Order 4 & 5 longer non-Abelian chains.
  2. Token-Class & Frequency-Band Bit Budget (Routing / Gauge / Content / BPE / Numbers / Punct).
  3. Document-Echo Regime Breakdown (`Arm 3` CF vs `Arm 5` Zero-Ring vs `Arm 6` vs `Arm 7`):
     - Unseen-in-doc dilution check,
     - 1-site dipole vs 2-site quadrupole vs 3+-site echo (measuring exact `p=1`
       crosstalk tax in fixed `M_1, M_2` AND exact `Arm 7 - Arm 6` double-counting tax!).
  4. Topological Scope-Stack & Cross-Clause Autopsy:
     - Loss immediately after `)`, `"`, `,`, `.`, `\n`, inside vs outside `(...)`,
     - Direct measurement of pre-parenthetical anchor `w_pre` -> post-`)` target affinity
       (testing whether a Gauss-law topological fiber stack unlocks cross-parenthetical transport!).
  5. Calibration Temperature `T*`, Entropy-Bin Breakdown, and Channel-Overlap Diagnostics.
  6. Concrete Worst-Error & Highest-Leverage Trajectories (Top-20 `Arm 3 - 3-gram`,
     Top-20 `Arm 5 - Arm 6`, Top-15 `Arm 7 - Arm 6`, Top-20 overall surprise spikes).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np

from exp06_sub100_bipartite_quantum_geometry import (
    CHAIN_DIM,
    DIR_DIM,
    EOS_ID,
    LOCKED_FR_FLOOR,
    LOCKED_FR_W,
    LOCKED_PMI_W,
    N_CHAIN,
    N_GAUGE,
    VOCAB_SIZE,
    _build_all_frames,
    _extract_gauge_and_chain_hankel,
    _find_top_gauge_chains,
    _fit_spectral_syntax_k384,
    _load_id_to_token,
    _load_wt103_split,
    _locate_paths,
    _solve_bilin,
)
from exp06b_sub100_exact_split_uv_ir_fusion import _extract_exact_split_uv_ir_cliques
from exp06c_sub100_schur_multipole_renyi_purity import (
    _apply_schur_multipole_ring,
    _compute_born512_and_dual_m512_chunk,
)


def _compute_empirical_ngram_rulers(
    train_tokens: np.ndarray,
    h_all: np.ndarray,
    t_all: np.ndarray,
    vm: np.ndarray,
    p1: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Fast vectorized exact diagnostic 2/3/4/5-gram empirical backoff rulers on `WT-103 data/0`
    for the exact `n_q` validation positions (strictly a ruler to measure where remaining bits live!).
    Uses collision-free `int64` packing for 1-, 2-, and 3-token contexts and exact 4-token filter.
    """
    t0 = time.perf_counter()
    n_q = int(t_all.size)
    v_base = int(VOCAB_SIZE)
    v_sq = v_base * v_base

    # Extract validation context keys (orders 1, 2, 3, 4 = 2-gram..5-gram)
    w1 = h_all[:, 0].astype(np.int64)
    w2 = h_all[:, 1].astype(np.int64)
    w3 = h_all[:, 2].astype(np.int64)
    w4 = h_all[:, 3].astype(np.int64)
    tgt = t_all.astype(np.int64)

    ok1 = vm & (w1 >= 0) & (w1 < v_base) & (w1 != EOS_ID)
    ok2 = ok1 & (w2 >= 0) & (w2 < v_base) & (w2 != EOS_ID)
    ok3 = ok2 & (w3 >= 0) & (w3 < v_base) & (w3 != EOS_ID)
    ok4 = ok3 & (w4 >= 0) & (w4 < v_base) & (w4 != EOS_ID)

    k1_q = np.where(ok1, w1, -1)
    k2_q = np.where(ok2, w2 * v_base + w1, -1)
    k3_q = np.where(ok3, w3 * v_sq + w2 * v_base + w1, -1)

    u1 = np.unique(k1_q[ok1])
    u2 = np.unique(k2_q[ok2])
    u3 = np.unique(k3_q[ok3])

    # Map each query to unique context id
    q_to_u1 = np.full(n_q, -1, dtype=np.int32)
    q_to_u1[ok1] = np.searchsorted(u1, k1_q[ok1]).astype(np.int32)
    q_to_u2 = np.full(n_q, -1, dtype=np.int32)
    q_to_u2[ok2] = np.searchsorted(u2, k2_q[ok2]).astype(np.int32)
    q_to_u3 = np.full(n_q, -1, dtype=np.int32)
    q_to_u3[ok3] = np.searchsorted(u3, k3_q[ok3]).astype(np.int32)

    # For order 4: identify unique (u3_idx, w4) pairs
    k4_pair_q = np.where(ok4, q_to_u3.astype(np.int64) * v_base + w4, -1)
    u4 = np.unique(k4_pair_q[ok4])
    q_to_u4 = np.full(n_q, -1, dtype=np.int32)
    q_to_u4[ok4] = np.searchsorted(u4, k4_pair_q[ok4]).astype(np.int32)

    # Build lookup sets of target (ctx_id, tgt_id) pairs so we can count both N(ctx) and C(ctx, tgt)
    # and distinct continuations D(ctx) (for Witten-Bell exact smoothing!)
    def _build_pair_table(q_ctx: np.ndarray, ok_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pairs = q_ctx[ok_mask].astype(np.int64) * v_base + tgt[ok_mask]
        up = np.unique(pairs)
        q_pidx = np.full(n_q, -1, dtype=np.int32)
        q_pidx[ok_mask] = np.searchsorted(up, pairs).astype(np.int32)
        return up, q_pidx

    up1, qp1 = _build_pair_table(q_to_u1, ok1)
    up2, qp2 = _build_pair_table(q_to_u2, ok2)
    up3, qp3 = _build_pair_table(q_to_u3, ok3)
    up4, qp4 = _build_pair_table(q_to_u4, ok4)

    n_ctx1 = np.zeros(u1.size, dtype=np.int64)
    c_tgt1 = np.zeros(up1.size, dtype=np.int64)
    n_ctx2 = np.zeros(u2.size, dtype=np.int64)
    c_tgt2 = np.zeros(up2.size, dtype=np.int64)
    n_ctx3 = np.zeros(u3.size, dtype=np.int64)
    c_tgt3 = np.zeros(up3.size, dtype=np.int64)
    n_ctx4 = np.zeros(u4.size, dtype=np.int64)
    c_tgt4 = np.zeros(up4.size, dtype=np.int64)

    # Exact distinct-continuation trackers using compact sets for u2/u3/u4 and boolean matrix for u1
    # (u1 <= 1750, so u1 x 50257 uint8 is ~88 MB -> instant exact D(u1)!)
    seen1 = np.zeros((u1.size, v_base), dtype=np.uint8)
    seen2_sets: list[set[int]] = [set() for _ in range(u2.size)]
    seen3_sets: list[set[int]] = [set() for _ in range(u3.size)]
    seen4_sets: list[set[int]] = [set() for _ in range(u4.size)]

    lut1 = np.full(v_base, -1, dtype=np.int32)
    lut1[u1] = np.arange(u1.size, dtype=np.int32)

    n_tr = int(train_tokens.size)
    chunk_sz = 12_000_000
    for st in range(4, n_tr - 1, chunk_sz):
        ed = min(st + chunk_sz, n_tr - 1)
        x1 = train_tokens[st:ed].astype(np.int64)
        xt = train_tokens[st + 1 : ed + 1].astype(np.int64)
        valid_t = (xt >= 0) & (xt < v_base) & (xt != EOS_ID) & (x1 >= 0) & (x1 < v_base) & (x1 != EOS_ID)

        # Order 1 (2-gram)
        id1 = lut1[np.where(valid_t, x1, 0)]
        m1 = valid_t & (id1 >= 0)
        if not bool(np.any(m1)):
            continue
        pos1 = np.flatnonzero(m1)
        i1 = id1[pos1]
        t1 = xt[pos1]
        n_ctx1 += np.bincount(i1, minlength=u1.size)
        seen1[i1, t1] = 1
        p1_keys = i1.astype(np.int64) * v_base + t1
        idx_p1 = np.searchsorted(up1, p1_keys)
        hit_p1 = (idx_p1 < up1.size) & (up1[np.minimum(idx_p1, up1.size - 1)] == p1_keys)
        if bool(np.any(hit_p1)):
            c_tgt1 += np.bincount(idx_p1[hit_p1], minlength=up1.size)

        # Order 2 (3-gram) — only positions where x1 already matched u1!
        x2 = train_tokens[st + pos1 - 1].astype(np.int64)
        m2_v = (x2 >= 0) & (x2 < v_base) & (x2 != EOS_ID)
        if not bool(np.any(m2_v)):
            continue
        pos2_sub = pos1[m2_v]
        k2_tr = x2[m2_v] * v_base + x1[pos2_sub]
        idx2 = np.searchsorted(u2, k2_tr)
        hit2 = (idx2 < u2.size) & (u2[np.minimum(idx2, u2.size - 1)] == k2_tr)
        if not bool(np.any(hit2)):
            continue
        pos2 = pos2_sub[hit2]
        i2 = idx2[hit2]
        t2 = xt[pos2]
        n_ctx2 += np.bincount(i2, minlength=u2.size)
        p2_keys = i2.astype(np.int64) * v_base + t2
        for uk2 in np.unique(p2_keys).tolist():
            seen2_sets[uk2 // v_base].add(uk2 % v_base)
        idx_p2 = np.searchsorted(up2, p2_keys)
        hit_p2 = (idx_p2 < up2.size) & (up2[np.minimum(idx_p2, up2.size - 1)] == p2_keys)
        if bool(np.any(hit_p2)):
            c_tgt2 += np.bincount(idx_p2[hit_p2], minlength=up2.size)

        # Order 3 (4-gram) — only positions where (x2, x1) already matched u2!
        x3 = train_tokens[st + pos2 - 2].astype(np.int64)
        m3_v = (x3 >= 0) & (x3 < v_base) & (x3 != EOS_ID)
        if not bool(np.any(m3_v)):
            continue
        pos3_sub = pos2[m3_v]
        k3_tr = x3[m3_v] * v_sq + train_tokens[st + pos3_sub - 1].astype(np.int64) * v_base + x1[pos3_sub]
        idx3 = np.searchsorted(u3, k3_tr)
        hit3 = (idx3 < u3.size) & (u3[np.minimum(idx3, u3.size - 1)] == k3_tr)
        if not bool(np.any(hit3)):
            continue
        pos3 = pos3_sub[hit3]
        i3 = idx3[hit3]
        t3 = xt[pos3]
        n_ctx3 += np.bincount(i3, minlength=u3.size)
        p3_keys = i3.astype(np.int64) * v_base + t3
        for uk3 in np.unique(p3_keys).tolist():
            seen3_sets[uk3 // v_base].add(uk3 % v_base)
        idx_p3 = np.searchsorted(up3, p3_keys)
        hit_p3 = (idx_p3 < up3.size) & (up3[np.minimum(idx_p3, up3.size - 1)] == p3_keys)
        if bool(np.any(hit_p3)):
            c_tgt3 += np.bincount(idx_p3[hit_p3], minlength=up3.size)

        # Order 4 (5-gram) — only positions where (x3, x2, x1) already matched u3!
        x4 = train_tokens[st + pos3 - 3].astype(np.int64)
        m4_v = (x4 >= 0) & (x4 < v_base) & (x4 != EOS_ID)
        if not bool(np.any(m4_v)):
            continue
        pos4_sub = pos3[m4_v]
        k4_tr = i3[m4_v].astype(np.int64) * v_base + x4[m4_v]
        idx4 = np.searchsorted(u4, k4_tr)
        hit4 = (idx4 < u4.size) & (u4[np.minimum(idx4, u4.size - 1)] == k4_tr)
        if not bool(np.any(hit4)):
            continue
        pos4 = pos4_sub[hit4]
        i4 = idx4[hit4]
        t4 = xt[pos4]
        n_ctx4 += np.bincount(i4, minlength=u4.size)
        p4_keys = i4.astype(np.int64) * v_base + t4
        for uk4 in np.unique(p4_keys).tolist():
            seen4_sets[uk4 // v_base].add(uk4 % v_base)
        idx_p4 = np.searchsorted(up4, p4_keys)
        hit_p4 = (idx_p4 < up4.size) & (up4[np.minimum(idx_p4, up4.size - 1)] == p4_keys)
        if bool(np.any(hit_p4)):
            c_tgt4 += np.bincount(idx_p4[hit_p4], minlength=up4.size)

    d1 = seen1.sum(axis=1).astype(np.float64)
    d2 = np.array([len(s) for s in seen2_sets], dtype=np.float64)
    d3 = np.array([len(s) for s in seen3_sets], dtype=np.float64)
    d4 = np.array([len(s) for s in seen4_sets], dtype=np.float64)

    # Exact Witten-Bell recursive backoff probabilities (parameter-free standard ruler matching EXP-01!)
    p_1g = np.maximum(p1[np.clip(tgt, 0, v_base - 1)], 1e-12)
    p_2g = p_1g.copy()
    p_3g = np.zeros(n_q, dtype=np.float64)
    p_4g = np.zeros(n_q, dtype=np.float64)
    p_5g = np.zeros(n_q, dtype=np.float64)

    c2_raw = np.zeros(n_q, dtype=np.int64)
    n2_raw = np.zeros(n_q, dtype=np.int64)
    c3_raw = np.zeros(n_q, dtype=np.int64)
    n3_raw = np.zeros(n_q, dtype=np.int64)

    for i in range(n_q):
        if not vm[i]:
            p_2g[i] = p_3g[i] = p_4g[i] = p_5g[i] = 1.0
            continue
        p_cur = float(p_1g[i])
        if q_to_u1[i] >= 0:
            n_c = float(n_ctx1[q_to_u1[i]])
            d_c = max(float(d1[q_to_u1[i]]), 1.0)
            c_t = float(c_tgt1[qp1[i]]) if qp1[i] >= 0 else 0.0
            if n_c > 0:
                p_cur = (c_t + d_c * p_cur) / (n_c + d_c)
        p_2g[i] = p_cur

        if q_to_u2[i] >= 0:
            n_c = float(n_ctx2[q_to_u2[i]])
            d_c = max(float(d2[q_to_u2[i]]), 1.0)
            c_t = float(c_tgt2[qp2[i]]) if qp2[i] >= 0 else 0.0
            n2_raw[i], c2_raw[i] = int(n_c), int(c_t)
            if n_c > 0:
                p_cur = (c_t + d_c * p_cur) / (n_c + d_c)
        p_3g[i] = p_cur

        if q_to_u3[i] >= 0:
            n_c = float(n_ctx3[q_to_u3[i]])
            d_c = max(float(d3[q_to_u3[i]]), 1.0)
            c_t = float(c_tgt3[qp3[i]]) if qp3[i] >= 0 else 0.0
            n3_raw[i], c3_raw[i] = int(n_c), int(c_t)
            if n_c > 0:
                p_cur = (c_t + d_c * p_cur) / (n_c + d_c)
        p_4g[i] = p_cur

        if q_to_u4[i] >= 0:
            n_c = float(n_ctx4[q_to_u4[i]])
            d_c = max(float(d4[q_to_u4[i]]), 1.0)
            c_t = float(c_tgt4[qp4[i]]) if qp4[i] >= 0 else 0.0
            if n_c > 0:
                p_cur = (c_t + d_c * p_cur) / (n_c + d_c)
        p_5g[i] = p_cur

    print(
        f"  [Empirical 2..5-gram Diagnostic Rulers] Scanned 119M tokens in {time.perf_counter()-t0:.1f}s: "
        f"2g={math.exp(float(np.mean(-np.log(p_2g[vm])))):.2f}, "
        f"3g={math.exp(float(np.mean(-np.log(p_3g[vm])))):.2f}, "
        f"4g={math.exp(float(np.mean(-np.log(p_4g[vm])))):.2f}, "
        f"5g={math.exp(float(np.mean(-np.log(p_5g[vm])))):.2f}",
        flush=True,
    )
    return {
        "nll_2g": -np.log(np.maximum(p_2g, 1e-30)),
        "nll_3g": -np.log(np.maximum(p_3g, 1e-30)),
        "nll_4g": -np.log(np.maximum(p_4g, 1e-30)),
        "nll_5g": -np.log(np.maximum(p_5g, 1e-30)),
        "n2_ctx": n2_raw,
        "c2_tgt": c2_raw,
        "n3_ctx": n3_raw,
        "c3_tgt": c3_raw,
    }


def _load_or_fit_base_ops(
    wt_train: np.ndarray,
    atlas: dict[str, np.ndarray],
    p1: np.ndarray,
    frames: dict[str, np.ndarray],
    cache_env: str = "EXP06C_OPS_CACHE",
) -> dict[str, np.ndarray]:
    """
    Loads or fits the deterministic `WT-103 data/0` operators (`K=384` syntax +
    `GL(256)x512` + `Chain384`). Optionally persists to a caller-supplied scratch path
    (`EXP06C_OPS_CACHE`) so follow-up diagnostic & physics waves reuse the exact same
    deterministic `data/0` operators without re-scanning 119M tokens every run.
    """
    cache_str = os.environ.get(cache_env, "").strip()
    cache_p = Path(cache_str) if cache_str else None
    if cache_p is not None and cache_p.is_file():
        t0 = time.perf_counter()
        d = np.load(cache_p, allow_pickle=False)
        out = {k: d[k] for k in d.files}
        print(f"  [Loaded deterministic data/0 operators from cache in {time.perf_counter()-t0:.1f}s]", flush=True)
        return out

    cid384, b2_384, g3_384 = _fit_spectral_syntax_k384(wt_train, atlas, p1)
    p1_ne = p1.copy()
    p1_ne[EOS_ID] = -1.0
    gauge_ids = np.argsort(-p1_ne)[:N_GAUGE].astype(np.int32)
    chain_pairs_gidx = _find_top_gauge_chains(wt_train, gauge_ids, N_CHAIN)
    acc_m, acc_e, acc_2ch = _extract_gauge_and_chain_hankel(wt_train, gauge_ids, chain_pairs_gidx, frames, p1)
    ops_m = _solve_bilin(acc_m, ridge=0.35, eig_floor=0.25)
    ops_e = _solve_bilin(acc_e, ridge=0.35, eig_floor=0.25)
    ops_2ch = _solve_bilin(acc_2ch, ridge=0.45, eig_floor=0.25)

    out = {
        "cid384": cid384,
        "b2_384": b2_384,
        "g3_384": g3_384,
        "gauge_ids": gauge_ids,
        "chain_pairs_gidx": chain_pairs_gidx,
        "mu_lm": ops_m["mu_l"],
        "mu_rm": ops_m["mu_r"],
        "am_bil": ops_m["a_bilin"],
        "mu_le": ops_e["mu_l"],
        "mu_re": ops_e["mu_r"],
        "ae_bil": ops_e["a_bilin"],
        "mu_lc": ops_2ch["mu_l"],
        "mu_rc": ops_2ch["mu_r"],
        "ac_bil": ops_2ch["a_bilin"],
    }
    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_p, **out)
        print(f"  [Persisted deterministic data/0 operators cache -> {cache_p.name}]", flush=True)
    return out


def _finalize_temp_calibration(betas: np.ndarray, nll_sums: np.ndarray, n_vm: int) -> dict[str, float]:
    """Finalizes streaming inverse-temperature sweep `beta = 1/T` over log-probabilities."""
    means = nll_sums / max(n_vm, 1)
    best_idx = int(np.argmin(means))
    base_idx = int(np.argmin(np.abs(betas - 1.0)))
    base_nll = float(means[base_idx])
    cal_nll = float(means[best_idx])
    best_b = float(betas[best_idx])
    return {
        "base_nll": base_nll,
        "base_ppl": math.exp(base_nll),
        "best_beta": best_b,
        "best_T": 1.0 / best_b,
        "cal_nll": cal_nll,
        "cal_ppl": math.exp(cal_nll),
        "cal_gain_nats": cal_nll - base_nll,
    }


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-07 AUTOPSY: Loading 119M WT-103 data/0 (train), data/1 (VAL ONLY), and 119M Dualistic Atlas...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    sh_tok = -np.log(np.maximum(p1, 1e-12))

    # Token frequency rank lookup (0 = most frequent)
    rank_of = np.empty(VOCAB_SIZE, dtype=np.int32)
    rank_of[np.argsort(-p1)] = np.arange(VOCAB_SIZE, dtype=np.int32)

    frames = _build_all_frames(atlas)
    base_ops = _load_or_fit_base_ops(wt_train, atlas, p1, frames)
    cid384, b2_384, g3_384 = base_ops["cid384"], base_ops["b2_384"], base_ops["g3_384"]
    gauge_ids = base_ops["gauge_ids"]
    chain_pairs_gidx = base_ops["chain_pairs_gidx"]
    mu_lm, mu_rm, am_bil = base_ops["mu_lm"], base_ops["mu_rm"], base_ops["am_bil"]
    mu_le, mu_re, ae_bil = base_ops["mu_le"], base_ops["mu_re"], base_ops["ae_bil"]
    mu_lc, mu_rc, ac_bil = base_ops["mu_lc"], base_ops["mu_rc"], base_ops["ac_bil"]

    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(N_GAUGE, dtype=np.int32)
    lut_pair = np.full(N_GAUGE * N_GAUGE, -1, dtype=np.int32)
    for ci in range(N_CHAIN):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * N_GAUGE + int(chain_pairs_gidx[ci, 1])] = ci

    open_paren_ids = {i for i, s in enumerate(id_to_str) if s in {" (", "("}}
    close_paren_ids = {i for i, s in enumerate(id_to_str) if s in {" )", ")"}}
    quote_ids = {i for i, s in enumerate(id_to_str) if s in {' "', '"'}}
    eq_ids = {i for i, s in enumerate(id_to_str) if s in {" =", "="}}
    comma_ids = {i for i, s in enumerate(id_to_str) if s in {" ,", ","}}
    period_ids = {i for i, s in enumerate(id_to_str) if s in {" .", "."}}
    newline_ids = {i for i, s in enumerate(id_to_str) if s == "\\n"}
    punct_ids = {
        i
        for i, s in enumerate(id_to_str)
        if s.strip() != "" and all(not ch.isalnum() for ch in s.strip())
    }
    num_ids = {
        i
        for i, s in enumerate(id_to_str)
        if s.strip() != "" and any(ch.isdigit() for ch in s.strip()) and all(ch.isdigit() or ch in ",.-" for ch in s.strip())
    }
    bpe_cont_ids = {
        i
        for i, s in enumerate(id_to_str)
        if i != EOS_ID and len(s) > 0 and not s.startswith(" ") and s != "\\n" and any(ch.isalpha() for ch in s)
    }

    close_paren_arr = np.array(sorted(close_paren_ids), dtype=np.int32)
    quote_arr = np.array(sorted(quote_ids), dtype=np.int32)
    eq_arr = np.array(sorted(eq_ids), dtype=np.int32)

    n_chunks, eval_len, warm_len = 20, 250, 1200
    stride_v = (wt_val.size - eval_len - 32) // n_chunks
    n_q = n_chunks * eval_len
    val_l1, val_l2, val_l3 = [], [], []
    for ci in range(n_chunks):
        st = ci * stride_v + 16
        val_l1.append(wt_val[st - 1 : st + eval_len - 1])
        val_l2.append(wt_val[st - 2 : st + eval_len - 2])
        val_l3.append(wt_val[st - 3 : st + eval_len - 3])

    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]

    cliques_l1 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l1), p1, u_fr[0], w_fr[0], u_pmi[0], w_pmi[0],
        lag=1, top_k_emp=512, top_k_gibbs=128, smooth_alpha=6.0,
    )
    cliques_l2 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l2), p1, u_fr[1], w_fr[1], u_pmi[1], w_pmi[1],
        lag=2, top_k_emp=192, top_k_gibbs=32, smooth_alpha=10.0,
    )
    cliques_l3 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l3), p1, u_fr[2], w_fr[2], u_pmi[2], w_pmi[2],
        lag=3, top_k_emp=64, top_k_gibbs=0, smooth_alpha=18.0,
    )

    xm_f, xe_f, ec_f = frames["x_in_m"], frames["x_in_e"], frames["e_chain"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)
    psi512 = frames["psi_doc512"]
    psi512_T = np.ascontiguousarray(psi512.T, dtype=np.float32)
    doc_lams = (0.88, 0.965, 0.995)

    # Full per-token diagnostic arrays
    arms = ("arm0_dual4", "arm1_pure_cont", "arm3_cf_local", "arm5_fixed_q", "arm6_m12", "arm7_m14")
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    ent_loc = np.zeros(n_q, dtype=np.float64)
    ent_arm6 = np.zeros(n_q, dtype=np.float64)
    h_all = np.zeros((n_q, 8), dtype=np.int32)
    t_all = np.zeros(n_q, dtype=np.int32)
    vm = np.ones(n_q, dtype=bool)

    # Document-echo regime tags (0=unseen, 1=unigram-only, 2=1-site-dipole, 3=2-site-quad, 4=3+site)
    doc_regime = np.zeros(n_q, dtype=np.int32)
    doc_has_3site_prefix = np.zeros(n_q, dtype=bool)
    doc_3site_prefix_hit_tgt = np.zeros(n_q, dtype=bool)

    # Topological scope tags
    q_par_all = np.zeros(n_q, dtype=np.int32)
    q_quo_all = np.zeros(n_q, dtype=np.int32)
    just_closed_paren = np.zeros(n_q, dtype=bool)
    near_closed_paren = np.zeros(n_q, dtype=bool)  # 1..3 tokens after `)`
    just_closed_quote = np.zeros(n_q, dtype=bool)
    pre_paren_tok = np.full(n_q, -1, dtype=np.int32)
    pre_paren_span_len = np.zeros(n_q, dtype=np.int32)

    # Streaming calibration accumulators (0 GB RAM!)
    cal_betas = np.linspace(0.65, 1.35, 29)
    cal_sum_3 = np.zeros(cal_betas.size, dtype=np.float64)
    cal_sum_5 = np.zeros(cal_betas.size, dtype=np.float64)
    cal_sum_6 = np.zeros(cal_betas.size, dtype=np.float64)

    print("Running EXP-07 full per-token telemetry pass across 20 WT-103 data/1 chunks...", flush=True)
    for ci in range(n_chunks):
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        b512, m1_pred, m2_pred = _compute_born512_and_dual_m512_chunk(ext, warm, eval_len, psi512, sh_tok, doc_lams)

        c_par = c_quo = c_eq = 0
        paren_stack: list[tuple[int, int]] = []  # (token_before_open_paren, open_pos)
        last_closed_pre = -1
        last_closed_span = 0
        steps_since_close_paren = 999
        prev_quo = 0

        q_par = np.zeros(eval_len, dtype=np.int32)
        q_quo = np.zeros(eval_len, dtype=np.int32)
        q_eq = np.zeros(eval_len, dtype=np.int32)
        h_c = np.zeros((eval_len, 4), dtype=np.int32)
        h8_c = np.full((eval_len, 8), EOS_ID, dtype=np.int32)
        t_c_arr = np.zeros(eval_len, dtype=np.int32)
        v_c = np.ones(eval_len, dtype=bool)

        sl = slice(ci * eval_len, (ci + 1) * eval_len)

        for t in range(ext.size - 1):
            ti = int(ext[t])
            just_c_par = False
            just_c_quo = False
            if ti == EOS_ID:
                c_par = c_quo = c_eq = 0
                paren_stack.clear()
                steps_since_close_paren = 999
                prev_quo = 0
            elif 0 <= ti < VOCAB_SIZE:
                steps_since_close_paren += 1
                if ti in open_paren_ids:
                    c_par = min(c_par + 1, 3)
                    prev_tok = int(ext[t - 1]) if t >= 1 else EOS_ID
                    paren_stack.append((prev_tok, t))
                elif ti in close_paren_ids:
                    if c_par > 0:
                        just_c_par = True
                        steps_since_close_paren = 0
                    c_par = max(c_par - 1, 0)
                    if paren_stack:
                        last_closed_pre, open_pos = paren_stack.pop()
                        last_closed_span = t - open_pos
                    else:
                        last_closed_pre, last_closed_span = -1, 0
                if ti in quote_ids:
                    if c_quo == 1:
                        just_c_quo = True
                    c_quo ^= 1
                if ti in eq_ids:
                    c_eq = min(c_eq + 1, 4)
                elif id_to_str[ti] == "\\n":
                    c_eq = 0

            local = (t + 1) - warm
            if 0 <= local < eval_len:
                gidx = ci * eval_len + local
                p_ext = t + 1
                tgt = int(ext[p_ext])
                w1 = int(ext[p_ext - 1])
                t_c_arr[local] = tgt
                for k_l in range(8):
                    h8_c[local, k_l] = int(ext[p_ext - 1 - k_l]) if p_ext >= 1 + k_l else EOS_ID
                h_c[local] = h8_c[local, :4]
                if tgt == EOS_ID or w1 == EOS_ID:
                    v_c[local] = False
                q_par[local], q_quo[local], q_eq[local] = c_par, c_quo, c_eq
                q_par_all[gidx], q_quo_all[gidx] = c_par, c_quo
                just_closed_paren[gidx] = just_c_par
                near_closed_paren[gidx] = steps_since_close_paren in (0, 1, 2)
                just_closed_quote[gidx] = just_c_quo
                if just_c_par:
                    pre_paren_tok[gidx] = last_closed_pre
                    pre_paren_span_len[gidx] = last_closed_span

                # Exact causal document-echo regime classification
                if v_c[local]:
                    hist = ext[4:p_ext]
                    hits_u = np.flatnonzero(hist == tgt)
                    if hits_u.size == 0:
                        doc_regime[gidx] = 0
                    else:
                        # Check exact 1/2/3-site left match at any prior occurrence of tgt
                        best_m = 1  # unigram only
                        for pos_h in (hits_u + 4):
                            if int(ext[pos_h - 1]) == w1:
                                best_m = max(best_m, 2)
                                if int(ext[pos_h - 2]) == int(h_c[local, 1]):
                                    best_m = max(best_m, 3)
                                    if int(ext[pos_h - 3]) == int(h_c[local, 2]):
                                        best_m = max(best_m, 4)
                        doc_regime[gidx] = best_m

                    # Also check if 3-site prefix (w3, w2, w1) appeared earlier in doc (regardless of tgt)
                    if p_ext >= 7:
                        m3_pref = (
                            (ext[3 : p_ext - 1] == int(h_c[local, 0]))
                            & (ext[2 : p_ext - 2] == int(h_c[local, 1]))
                            & (ext[1 : p_ext - 3] == int(h_c[local, 2]))
                        )
                        if bool(np.any(m3_pref)):
                            doc_has_3site_prefix[gidx] = True
                            nexts = ext[4:p_ext][m3_pref]
                            doc_3site_prefix_hit_tgt[gidx] = bool(np.any(nexts == tgt))

        # Replicate EXP-06C exact forward equations
        fr_dots, pmi_dots = [], []
        for l_i in range(4):
            tok_l = h_c[:, l_i]
            vl = (tok_l >= 0) & (tok_l < VOCAB_SIZE) & (tok_l != EOS_ID)
            sl_t = np.where(vl, tok_l, 0)
            df = (u_fr[l_i][sl_t] @ w_fr[l_i].T).astype(np.float64)
            dp = (u_pmi[l_i][sl_t] @ w_pmi[l_i].T).astype(np.float64)
            df[~vl] = 0.0
            dp[~vl] = 0.0
            fr_dots.append(df)
            pmi_dots.append(dp)

        r_fr4 = 1.0 + sum(LOCKED_FR_W[l] * fr_dots[l] for l in range(4))
        e_pmi4 = sum(LOCKED_PMI_W[l] * pmi_dots[l] for l in range(4))
        lg_0 = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4

        p1p = np.clip(pmi_dots[0], 0.0, 5.0)
        p2p = np.clip(pmi_dots[1], 0.0, 4.0)
        p3p = np.clip(pmi_dots[2], 0.0, 3.5)
        e_schur = 0.14 * (p1p * p2p) + 0.07 * (p1p * p3p) + 0.05 * (p2p * p3p)

        e_cls = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        for bi in range(eval_len):
            w1_i, w2_i = int(h_c[bi, 0]), int(h_c[bi, 1])
            if 0 <= w1_i < VOCAB_SIZE and w1_i != EOS_ID:
                c1_i = int(cid384[w1_i])
                e_cls[bi] += 0.25 * b2_384[c1_i, cid384]
                if 0 <= w2_i < VOCAB_SIZE and w2_i != EOS_ID:
                    c2_i = int(cid384[w2_i])
                    e_cls[bi] += 0.65 * g3_384[c2_i, c1_i, cid384]

        q_m = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_m = np.zeros(eval_len, dtype=np.float32)
        q_e = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_e = np.zeros(eval_len, dtype=np.float32)
        q_ch = np.zeros((eval_len, CHAIN_DIM), dtype=np.float32)
        c_ch = np.zeros(eval_len, dtype=np.float32)
        for bi in range(eval_len):
            w1_i, w2_i, w3_i = int(h_c[bi, 0]), int(h_c[bi, 1]), int(h_c[bi, 2])
            g1 = int(lut_g[w1_i]) if 0 <= w1_i < VOCAB_SIZE else -1
            if g1 >= 0 and 0 <= w2_i < VOCAB_SIZE and w2_i != EOS_ID:
                vmq = (xm_f[w2_i] - mu_lm[g1]) @ am_bil[g1]
                q_m[bi], c_m[bi] = vmq, float(vmq @ mu_rm[g1])
                veq = (xe_f[w2_i] - mu_le[g1]) @ ae_bil[g1]
                q_e[bi], c_e[bi] = veq, float(veq @ mu_re[g1])
                g0 = int(lut_g[w2_i])
                if g0 >= 0 and 0 <= w3_i < VOCAB_SIZE and w3_i != EOS_ID:
                    cid = int(lut_pair[g0 * N_GAUGE + g1])
                    if cid >= 0:
                        vcq = (ec_f[w3_i] - mu_lc[cid]) @ ac_bil[cid]
                        q_ch[bi], c_ch[bi] = vcq, float(vcq @ mu_rc[cid])

        d_m = np.clip((q_m @ yfr_T).astype(np.float64) - c_m[:, None], -4.0, 20.0)
        d_e = np.clip((q_e @ ypmi_T).astype(np.float64) - c_e[:, None], -4.5, 4.5)
        d_ch = np.clip((q_ch @ ec_T).astype(np.float64) - c_ch[:, None], -4.0, 4.0)

        e_gauss = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        for bi in range(eval_len):
            if q_par[bi] > 0:
                e_gauss[bi, close_paren_arr] += 1.65
            else:
                e_gauss[bi, close_paren_arr] -= 2.20
            if q_quo[bi] == 1:
                e_gauss[bi, quote_arr] += 0.90
            else:
                e_gauss[bi, quote_arr] -= 0.45
            if q_eq[bi] > 0:
                e_gauss[bi, eq_arr] += 1.25

        lg_1 = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, LOCKED_FR_FLOOR), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_e + 0.28 * d_ch + e_gauss
        )

        e_clq1 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_clq2 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_clq3 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        for bi in range(eval_len):
            cl1 = cliques_l1.get(int(h_c[bi, 0]))
            if cl1 is not None:
                e_clq1[bi, cl1[0]] = cl1[1]
            cl2 = cliques_l2.get(int(h_c[bi, 1]))
            if cl2 is not None:
                e_clq2[bi, cl2[0]] = cl2[1]
            cl3 = cliques_l3.get(int(h_c[bi, 2]))
            if cl3 is not None:
                e_clq3[bi, cl3[0]] = cl3[1]

        lg_3 = lg_1 + 0.95 * e_clq1 + 0.32 * e_clq2 + 0.14 * e_clq3

        def _blend(bd: dict[tuple[int, int], np.ndarray], p_pow: int) -> np.ndarray:
            return (
                0.25 * bd[(0, p_pow)].astype(np.float64)
                + 0.35 * bd[(1, p_pow)].astype(np.float64)
                + 0.40 * bd[(2, p_pow)].astype(np.float64)
            )

        def _probs(lg: np.ndarray) -> np.ndarray:
            mx = np.max(lg, axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            return ex / np.sum(ex, axis=1, keepdims=True)

        p_0 = _probs(lg_0)
        p_1 = _probs(lg_1)
        p_3 = _probs(lg_3)
        h_loc = -np.sum(p_3 * np.log(np.maximum(p_3, 1e-30)), axis=1)
        g_h = np.clip((h_loc - 1.5) / 5.0, 0.0, 1.0)
        born_scale = (0.55 + 0.45 * g_h)[:, None]
        a_u_fixed = (0.115 * g_h)[:, None]

        bp1, bp2, bp4 = _blend(b512, 1), _blend(b512, 2), _blend(b512, 4)
        e_born = born_scale * (
            0.72 * np.log(np.maximum(bp1 * 512.0 + 0.15, 1e-6))
            + 0.30 * np.log(np.maximum(bp2 * 6000.0 + 0.20, 1e-6))
        )
        d1_bi = (m1_pred @ psi512_T).astype(np.float64)
        d2_bi = (m2_pred @ psi512_T).astype(np.float64)
        e_m1 = 0.90 * np.clip(d1_bi, -0.5, 1.6) + 2.40 * np.square(np.maximum(d1_bi - 0.22, 0.0))
        e_m2 = 1.15 * np.clip(d2_bi, -0.5, 1.6) + 2.20 * np.square(np.maximum(d2_bi - 0.22, 0.0))
        q_cap = bp4 * bp4
        q_cap /= np.maximum(np.sum(q_cap, axis=1, keepdims=True), 1e-30)

        p_5_e = _probs(lg_3 + e_born + e_m1 + e_m2)
        p_5 = (1.0 - a_u_fixed) * p_5_e + a_u_fixed * q_cap
        p_6, _ = _apply_schur_multipole_ring(p_5_e, q_cap, g_h, h_c, ext, warm, eval_len, psi512, max_order=2)
        p_7, _ = _apply_schur_multipole_ring(p_5_e, q_cap, g_h, h_c, ext, warm, eval_len, psi512, max_order=4)

        h_all[sl] = h8_c
        t_all[sl] = t_c_arr
        vm[sl] = v_c
        ent_loc[sl] = h_loc
        ent_arm6[sl] = -np.sum(p_6 * np.log(np.maximum(p_6, 1e-30)), axis=1)

        v_rows = np.flatnonzero(v_c)
        if v_rows.size > 0:
            t_vr = t_c_arr[v_rows]
            for pm_cal, acc_sum in ((p_3, cal_sum_3), (p_5, cal_sum_5), (p_6, cal_sum_6)):
                lp_v = np.log(np.maximum(pm_cal[v_rows], 1e-30))
                lp_t = lp_v[np.arange(v_rows.size), t_vr]
                for bi_c, b_val in enumerate(cal_betas):
                    sc_v = lp_v * float(b_val)
                    mx_v = np.max(sc_v, axis=1, keepdims=True)
                    lse_v = mx_v[:, 0] + np.log(np.sum(np.exp(sc_v - mx_v), axis=1))
                    acc_sum[bi_c] += float(np.sum(lse_v - lp_t * float(b_val)))

        rows_b = np.arange(eval_len)
        for k_a, pm in (
            ("arm0_dual4", p_0),
            ("arm1_pure_cont", p_1),
            ("arm3_cf_local", p_3),
            ("arm5_fixed_q", p_5),
            ("arm6_m12", p_6),
            ("arm7_m14", p_7),
        ):
            nll[k_a][sl] = -np.log(np.maximum(pm[rows_b, t_c_arr], 1e-30))

    # Exact empirical 2/3/4/5-gram rulers from WT-103 data/0
    rulers = _compute_empirical_ngram_rulers(wt_train, h_all, t_all, vm, p1)
    nll_2g, nll_3g, nll_4g, nll_5g = rulers["nll_2g"], rulers["nll_3g"], rulers["nll_4g"], rulers["nll_5g"]

    n_vm = int(np.sum(vm))
    summary: dict[str, object] = {"n_valid": n_vm}

    def _bucket_row(name: str, mask: np.ndarray) -> dict[str, float | int | str]:
        m = vm & mask
        cnt = int(np.sum(m))
        if cnt == 0:
            return {"bucket": name, "n": 0, "pct": 0.0}
        a3 = float(np.mean(nll["arm3_cf_local"][m]))
        a5 = float(np.mean(nll["arm5_fixed_q"][m]))
        a6 = float(np.mean(nll["arm6_m12"][m]))
        a7 = float(np.mean(nll["arm7_m14"][m]))
        r2 = float(np.mean(nll_2g[m]))
        r3 = float(np.mean(nll_3g[m]))
        r5 = float(np.mean(nll_5g[m]))
        return {
            "bucket": name,
            "n": cnt,
            "pct": 100.0 * cnt / n_vm,
            "ppl_a3": math.exp(a3),
            "ppl_a5": math.exp(a5),
            "ppl_a6": math.exp(a6),
            "ppl_a7": math.exp(a7),
            "ppl_2g": math.exp(r2),
            "ppl_3g": math.exp(r3),
            "ppl_5g": math.exp(r5),
            "gap_a3_minus_3g": a3 - r3,
            "gap_a3_minus_5g": a3 - r5,
            "gap_a5_minus_a6": a5 - a6,
            "gap_a7_minus_a6": a7 - a6,
            "global_nat_share_a6": float(np.sum(nll["arm6_m12"][m])) / n_vm,
            "global_gap_a3_3g_nats": float(np.sum(nll["arm3_cf_local"][m] - nll_3g[m])) / n_vm,
            "global_gap_a3_5g_nats": float(np.sum(nll["arm3_cf_local"][m] - nll_5g[m])) / n_vm,
            "global_gap_a5_a6_nats": float(np.sum(nll["arm5_fixed_q"][m] - nll["arm6_m12"][m])) / n_vm,
        }

    # --- SECTION 1: Global Local vs Document Bit Budget ---
    g_a1 = float(np.mean(nll["arm1_pure_cont"][vm]))
    g_a3 = float(np.mean(nll["arm3_cf_local"][vm]))
    g_a5 = float(np.mean(nll["arm5_fixed_q"][vm]))
    g_a6 = float(np.mean(nll["arm6_m12"][vm]))
    g_a7 = float(np.mean(nll["arm7_m14"][vm]))
    g_2g = float(np.mean(nll_2g[vm]))
    g_3g = float(np.mean(nll_3g[vm]))
    g_4g = float(np.mean(nll_4g[vm]))
    g_5g = float(np.mean(nll_5g[vm]))

    # Oracle min(Arm3, 5g) and linear-log blend diagnostic (how orthogonal are Arm 3 & 3g/5g?)
    print("\n" + "=" * 110)
    print(f"EXP-07 RESIDUAL BIT-BUDGET AUTOPSY OF 88.62 PPL PURE PHYSICS (WT-103 data/1, {n_vm} valid tok)")
    print("=" * 110)
    print(
        f"  GLOBAL RULERS:  Arm1(Cont)={math.exp(g_a1):.2f} ({g_a1:.4f})  |  Arm3(CF)={math.exp(g_a3):.2f} ({g_a3:.4f})  |  "
        f"Arm5(0-Ring)={math.exp(g_a5):.2f} ({g_a5:.4f})  |  Arm6(m12)={math.exp(g_a6):.2f} ({g_a6:.4f})  |  Arm7(m14)={math.exp(g_a7):.2f} ({g_a7:.4f})"
    )
    print(
        f"  DATA/0 NGRAMS:  2-gram={math.exp(g_2g):.2f} ({g_2g:.4f})  |  3-gram={math.exp(g_3g):.2f} ({g_3g:.4f})  |  "
        f"4-gram={math.exp(g_4g):.2f} ({g_4g:.4f})  |  5-gram={math.exp(g_5g):.2f} ({g_5g:.4f})"
    )
    print(
        f"  KEY GAPS:       Arm3 - 3g = {g_a3 - g_3g:+.4f} nats  |  3g - 4g = {g_3g - g_4g:+.4f} nats  |  "
        f"4g - 5g = {g_4g - g_5g:+.4f} nats  |  Arm5 - Arm6 = {g_a5 - g_a6:+.4f} nats"
    )

    # --- SECTION 2: Left-Pivot Gauge Coverage Autopsy (w_{t-1} geometry!) ---
    w1_arr = h_all[:, 0]
    w2_arr = h_all[:, 1]
    in_g1 = np.array([0 <= int(x) < VOCAB_SIZE and lut_g[int(x)] >= 0 for x in w1_arr])
    in_g2 = np.array([0 <= int(x) < VOCAB_SIZE and lut_g[int(x)] >= 0 for x in w2_arr])
    in_ch = np.array(
        [
            bool(in_g1[i] and in_g2[i] and lut_pair[int(lut_g[w2_arr[i]]) * N_GAUGE + int(lut_g[w1_arr[i]])] >= 0)
            for i in range(n_q)
        ]
    )
    pivot_rows = [
        _bucket_row("Pivot w1 in Top-512 Gauge (covered by GL256)", in_g1),
        _bucket_row("  -> of which (w2,w1) in Top-384 Chain", in_ch),
        _bucket_row("  -> of which (w2,w1) NOT in Top-384 Chain", in_g1 & ~in_ch),
        _bucket_row("Pivot w1 OUTSIDE Top-512 (ZERO GL256!)", ~in_g1),
        _bucket_row("  -> Content pivot rank 513..5000", (~in_g1) & (rank_of[np.clip(w1_arr, 0, VOCAB_SIZE - 1)] < 5000)),
        _bucket_row("  -> Rare/BPE pivot rank >= 5000", (~in_g1) & (rank_of[np.clip(w1_arr, 0, VOCAB_SIZE - 1)] >= 5000)),
    ]

    # --- SECTION 3: Target Token-Class Autopsy ---
    t_clip = np.clip(t_all, 0, VOCAB_SIZE - 1)
    t_rk = rank_of[t_clip]
    is_punct = np.array([int(x) in punct_ids for x in t_all])
    is_num = np.array([int(x) in num_ids for x in t_all])
    is_bpe = np.array([int(x) in bpe_cont_ids for x in t_all])
    tgt_rows = [
        _bucket_row("Target: Top-50 Routing/Hub", (t_rk < 50) & ~is_punct),
        _bucket_row("Target: Rank 50..511 Gauge", (t_rk >= 50) & (t_rk < 512) & ~is_punct & ~is_num),
        _bucket_row("Target: Content Rank 512..5000", (t_rk >= 512) & (t_rk < 5000) & ~is_punct & ~is_num & ~is_bpe),
        _bucket_row("Target: Content Rank 5000..20k", (t_rk >= 5000) & (t_rk < 20000) & ~is_punct & ~is_num & ~is_bpe),
        _bucket_row("Target: Tail Content > 20k", (t_rk >= 20000) & ~is_punct & ~is_num & ~is_bpe),
        _bucket_row("Target: BPE Subword Cont (no space)", is_bpe),
        _bucket_row("Target: Punctuation / Delimiters", is_punct),
        _bucket_row("Target: Numbers / Years", is_num),
    ]

    # --- SECTION 4: Document-Echo Regime Breakdown (Zero-Ring vs Schur Multipole!) ---
    doc_rows = [
        _bucket_row("Doc 0: UNSEEN in 1,200-tok doc", doc_regime == 0),
        _bucket_row("Doc 1: Seen unigram ONLY (new left ctx)", doc_regime == 1),
        _bucket_row("Doc 2: 1-Site Dipole Echo (w1 match only)", doc_regime == 2),
        _bucket_row("Doc 3: 2-Site Quadrupole Echo (w2,w1)", doc_regime == 3),
        _bucket_row("Doc 4: 3+-Site Phrase Echo (w3,w2,w1)", doc_regime == 4),
        _bucket_row("3-Site Prefix Hit -> SAME ending", doc_has_3site_prefix & doc_3site_prefix_hit_tgt),
        _bucket_row("3-Site Prefix Hit -> DIFFERENT ending!", doc_has_3site_prefix & ~doc_3site_prefix_hit_tgt),
    ]

    # --- SECTION 5: Topological Scope-Stack & Clause Boundary Autopsy ---
    w1_comma = np.array([int(x) in comma_ids for x in w1_arr])
    w1_period = np.array([int(x) in period_ids for x in w1_arr])
    w1_nl = np.array([int(x) in newline_ids for x in w1_arr])
    topo_rows = [
        _bucket_row("Immediately AFTER closing `)`", just_closed_paren),
        _bucket_row("Within 1..3 tokens AFTER `)`", near_closed_paren),
        _bucket_row("Inside open parenthetical (q_par > 0)", q_par_all > 0),
        _bucket_row("Immediately AFTER closing quote `\"`", just_closed_quote),
        _bucket_row("Immediately AFTER comma `,`", w1_comma),
        _bucket_row("Immediately AFTER period `.`", w1_period),
        _bucket_row("Immediately AFTER newline `\\n`", w1_nl),
    ]

    # Direct measurement of pre-parenthetical anchor `w_pre` -> post-`)` target affinity!
    cp_idx = np.flatnonzero(vm & just_closed_paren & (pre_paren_tok >= 0) & (pre_paren_tok < VOCAB_SIZE) & (pre_paren_tok != EOS_ID))
    pre_pmi_hits = []
    paren_pmi_hits = []
    pre_fr_hits = []
    span_lens = []
    paren_examples = []
    for idx_i in cp_idx:
        wp = int(pre_paren_tok[idx_i])
        wc = int(h_all[idx_i, 0])  # `)`
        wt = int(t_all[idx_i])
        pmi_pre = float(u_pmi[0][wp] @ w_pmi[0][wt])
        pmi_par = float(u_pmi[0][wc] @ w_pmi[0][wt])
        fr_pre = float(u_fr[0][wp] @ w_fr[0][wt])
        pre_pmi_hits.append(pmi_pre)
        paren_pmi_hits.append(pmi_par)
        pre_fr_hits.append(fr_pre)
        span_lens.append(int(pre_paren_span_len[idx_i]))
        if len(paren_examples) < 12:
            paren_examples.append(
                {
                    "pre_tok": id_to_str[wp],
                    "span_len": int(pre_paren_span_len[idx_i]),
                    "post_tgt": id_to_str[wt],
                    "pmi_pre_to_tgt": round(pmi_pre, 3),
                    "pmi_paren_to_tgt": round(pmi_par, 3),
                    "nll_a6": round(float(nll["arm6_m12"][idx_i]), 2),
                }
            )
    topo_stack_probe = {
        "n_post_paren": int(cp_idx.size),
        "mean_span_len": float(np.mean(span_lens)) if span_lens else 0.0,
        "mean_pmi_pre_to_post_tgt": float(np.mean(pre_pmi_hits)) if pre_pmi_hits else 0.0,
        "mean_pmi_paren_to_post_tgt": float(np.mean(paren_pmi_hits)) if paren_pmi_hits else 0.0,
        "frac_pre_pmi_gt_0_5": float(np.mean(np.array(pre_pmi_hits) > 0.5)) if pre_pmi_hits else 0.0,
        "frac_pre_beats_paren_pmi": float(np.mean(np.array(pre_pmi_hits) > np.array(paren_pmi_hits))) if pre_pmi_hits else 0.0,
        "examples": paren_examples,
    }

    # --- SECTION 6: Entropy-Bin Breakdown & Temperature Calibration ---
    ent_rows = [
        _bucket_row("Local H < 1.5 (near-deterministic)", ent_loc < 1.5),
        _bucket_row("Local H in [1.5, 3.0)", (ent_loc >= 1.5) & (ent_loc < 3.0)),
        _bucket_row("Local H in [3.0, 5.0)", (ent_loc >= 3.0) & (ent_loc < 5.0)),
        _bucket_row("Local H in [5.0, 7.0)", (ent_loc >= 5.0) & (ent_loc < 7.0)),
        _bucket_row("Local H >= 7.0 (open content slot)", ent_loc >= 7.0),
    ]

    cal3 = _finalize_temp_calibration(cal_betas, cal_sum_3, n_vm)
    cal5 = _finalize_temp_calibration(cal_betas, cal_sum_5, n_vm)
    cal6 = _finalize_temp_calibration(cal_betas, cal_sum_6, n_vm)

    # Pretty-print tables
    def _print_table(title: str, rows: list[dict]) -> None:
        print(f"\n--- {title} ---")
        print(
            f"  {'Bucket':<44s} | {'N':>5s} {'%':>5s} | {'A3_CF':>6s} {'A5_0R':>6s} {'A6_m2':>6s} {'A7_m4':>6s} | "
            f"{'3g':>6s} {'5g':>6s} | {'gA3-3g':>7s} {'gA5-A6':>7s} {'gA3-5g':>7s}"
        )
        print("  " + "-" * 124)
        for r in rows:
            if r["n"] == 0:
                continue
            print(
                f"  {r['bucket']:<44s} | {r['n']:5d} {r['pct']:4.1f}% | "
                f"{r['ppl_a3']:6.1f} {r['ppl_a5']:6.1f} {r['ppl_a6']:6.1f} {r['ppl_a7']:6.1f} | "
                f"{r['ppl_3g']:6.1f} {r['ppl_5g']:6.1f} | "
                f"{r['global_gap_a3_3g_nats']:+7.4f} {r['global_gap_a5_a6_nats']:+7.4f} {r['global_gap_a3_5g_nats']:+7.4f}"
            )

    _print_table("1. LEFT-PIVOT GAUGE COVERAGE (where the +0.496 nat Local Gap lives!)", pivot_rows)
    _print_table("2. TARGET TOKEN-CLASS BIT BUDGET", tgt_rows)
    _print_table("3. DOCUMENT-ECHO REGIMES (Zero-Ring M512 vs Schur Multipole Ring + Arm7 Double-Count)", doc_rows)
    _print_table("4. TOPOLOGICAL SCOPE-STACK & CLAUSE BOUNDARIES", topo_rows)
    _print_table("5. LOCAL ENTROPY-BIN BREAKDOWN", ent_rows)

    print("\n--- 6. THERMODYNAMIC TEMPERATURE CALIBRATION CHECK (over/under-confidence!) ---")
    for nm, c in (("Arm 3 (Cache-Free Local)", cal3), ("Arm 5 (Fixed Quantum 0-Ring)", cal5), ("Arm 6 (Full m=1..2 Ring)", cal6)):
        print(
            f"  {nm:<30s}: Base={c['base_ppl']:.2f} -> Cal(T*={c['best_T']:.3f}, beta*={c['best_beta']:.3f}) = "
            f"{c['cal_ppl']:.2f} ({c['cal_gain_nats']:+.4f} nats)"
        )

    print("\n--- 7. TOPOLOGICAL PRE-PARENTHETICAL ANCHOR PROBE (`w_pre` before `(` -> token after `)`) ---")
    print(
        f"  Post-`)` slots: n={topo_stack_probe['n_post_paren']}, mean span={topo_stack_probe['mean_span_len']:.1f} tok, "
        f"mean PMI(w_pre -> tgt)={topo_stack_probe['mean_pmi_pre_to_post_tgt']:+.3f} vs "
        f"PMI(')' -> tgt)={topo_stack_probe['mean_pmi_paren_to_post_tgt']:+.3f}, "
        f"pre>paren in {100*topo_stack_probe['frac_pre_beats_paren_pmi']:.1f}% of cases"
    )
    for ex in paren_examples[:8]:
        print(
            f"    pre={ex['pre_tok']!r:14s} (span {ex['span_len']:2d}) ) -> {ex['post_tgt']!r:14s} "
            f"| PMI_pre={ex['pmi_pre_to_tgt']:+.2f}, PMI_par={ex['pmi_paren_to_tgt']:+.2f}, A6_NLL={ex['nll_a6']:.2f}"
        )

    # Top concrete error lists for visual inspection
    def _fmt_ctx(idx_i: int, k: int = 5) -> str:
        toks = [id_to_str[int(h_all[idx_i, j])] for j in range(k - 1, -1, -1) if 0 <= int(h_all[idx_i, j]) < VOCAB_SIZE]
        return "".join(toks).replace("\n", "\\n")

    def _top_list(score: np.ndarray, top_k: int = 18) -> list[dict]:
        sc = np.where(vm, score, -1e9)
        idxs = np.argsort(-sc)[:top_k]
        out_l = []
        for idx_i in idxs:
            i = int(idx_i)
            out_l.append(
                {
                    "ctx5": _fmt_ctx(i, 5),
                    "tgt": id_to_str[int(t_all[i])],
                    "delta": round(float(score[i]), 3),
                    "a3": round(float(nll["arm3_cf_local"][i]), 2),
                    "a5": round(float(nll["arm5_fixed_q"][i]), 2),
                    "a6": round(float(nll["arm6_m12"][i]), 2),
                    "a7": round(float(nll["arm7_m14"][i]), 2),
                    "r3g": round(float(nll_3g[i]), 2),
                    "r5g": round(float(nll_5g[i]), 2),
                    "doc_reg": int(doc_regime[i]),
                    "w1_in_g": bool(in_g1[i]),
                }
            )
        return out_l

    top_a3_vs_3g = _top_list(nll["arm3_cf_local"] - nll_3g, 20)
    top_a5_vs_a6 = _top_list(nll["arm5_fixed_q"] - nll["arm6_m12"], 20)
    top_a7_vs_a6 = _top_list(nll["arm7_m14"] - nll["arm6_m12"], 15)
    top_a6_hard = _top_list(nll["arm6_m12"], 15)

    print("\n--- 8A. TOP-15 BIGGEST `Arm 3 (CF) - Exact 3-gram` MISSES (UV 2-Step Holonomy Cusps!) ---")
    for ex in top_a3_vs_3g[:15]:
        print(
            f"  +{ex['delta']:5.2f} | [{('G' if ex['w1_in_g'] else 'C')}] {ex['ctx5'][-38:]!r:>40s} -> {ex['tgt']!r:<14s} "
            f"(A3={ex['a3']:.2f}, 3g={ex['r3g']:.2f}, A6={ex['a6']:.2f})"
        )

    print("\n--- 8B. TOP-15 BIGGEST `Arm 5 (Zero-Ring) - Arm 6 (Ring)` MISSES (Where Fixed M512 Loses to Ring!) ---")
    for ex in top_a5_vs_a6[:15]:
        print(
            f"  +{ex['delta']:5.2f} | [doc={ex['doc_reg']}] {ex['ctx5'][-38:]!r:>40s} -> {ex['tgt']!r:<14s} "
            f"(A5={ex['a5']:.2f}, A6={ex['a6']:.2f}, A3={ex['a3']:.2f})"
        )

    print("\n--- 8C. TOP-12 BIGGEST `Arm 7 (m=1..4) - Arm 6 (m=1..2)` REGRESSIONS (Double-Counting Proof!) ---")
    for ex in top_a7_vs_a6[:12]:
        print(
            f"  +{ex['delta']:5.2f} | [doc={ex['doc_reg']}] {ex['ctx5'][-38:]!r:>40s} -> {ex['tgt']!r:<14s} "
            f"(A6={ex['a6']:.2f}, A7={ex['a7']:.2f})"
        )

    summary.update(
        {
            "elapsed_s": time.perf_counter() - t0,
            "global": {
                "arm1_cont": {"nll": g_a1, "ppl": math.exp(g_a1)},
                "arm3_cf": {"nll": g_a3, "ppl": math.exp(g_a3)},
                "arm5_0ring": {"nll": g_a5, "ppl": math.exp(g_a5)},
                "arm6_m12": {"nll": g_a6, "ppl": math.exp(g_a6)},
                "arm7_m14": {"nll": g_a7, "ppl": math.exp(g_a7)},
                "ruler_2g": {"nll": g_2g, "ppl": math.exp(g_2g)},
                "ruler_3g": {"nll": g_3g, "ppl": math.exp(g_3g)},
                "ruler_4g": {"nll": g_4g, "ppl": math.exp(g_4g)},
                "ruler_5g": {"nll": g_5g, "ppl": math.exp(g_5g)},
            },
            "pivot_rows": pivot_rows,
            "tgt_rows": tgt_rows,
            "doc_rows": doc_rows,
            "topo_rows": topo_rows,
            "ent_rows": ent_rows,
            "calibration": {"arm3": cal3, "arm5": cal5, "arm6": cal6},
            "topo_stack_probe": topo_stack_probe,
            "top_a3_vs_3g": top_a3_vs_3g,
            "top_a5_vs_a6": top_a5_vs_a6,
            "top_a7_vs_a6": top_a7_vs_a6,
            "top_a6_hard": top_a6_hard,
        }
    )

    out_json = Path(__file__).resolve().parent / "exp07_sub90_residual_bit_budget_autopsy.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-07 Autopsy JSON -> {out_json} (total elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
