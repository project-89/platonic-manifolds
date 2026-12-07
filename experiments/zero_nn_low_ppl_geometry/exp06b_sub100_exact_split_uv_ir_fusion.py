"""
EXP-06B (Zero-NN Low-PPL Text Geometry): Exact Split-UV/IR `e`-Flat Log-Ratio
Clique Residual + Expanded Non-Abelian `GL(256)` Gauge + Spectral `K=384` +
Target Schur Gate + Gauss-Law Charge + Fixed-Memory Tensor-Copy Born `rho_doc`
& Bipartite `M_doc` + Clean Single-Mix Bipartite `O(D)` Ring on WT-103.

Fixes the single normalization bug discovered in EXP-06 (`exp06` divided by
`smooth_alpha * p_d1` instead of `(rt + smooth_alpha) * p_d1`, inflating high-count
routing words like `' the'` by +9 nats while boosting Top-1 to 26.6%!).

Exact Split-UV/IR `e`-flat log-ratio residual (`CoherenceLLMPlugAndPlayLaws.lean`):
  delta_exact(u, v) = log((c(u, v) + alpha * p_d1(v)) / ((r_u + alpha) * p_d1(v)))
evaluated on the sparse union `top-128 empirical count U top-64 highest p_d1`
(`<= 192` edges per token):
  - `= 0.00` wherever rank-512 Dualistic Lag-1 already matches empirical frequency (`' the'`),
  - `= +4.84` where rank-512 misses a sharp local clique (`' purch' -> ' asers'`),
  - `< 0` where rank-512 places spurious Gibbs ringing mass on `c = 0` false positives,
  - `= 0.00` on all remaining `~50,065` tail words — preserving Gauge, Schur, Syntax & Born intact!

Zero NNs, zero SGD, zero `MKN-4`, zero corpus archive lookup, zero `scipy`, zero `torch`,
zero hardcoded host paths. Strictly `WT-103 data/0` -> `WT-103 data/1` valid (`4,880` tokens;
sealed `data/2` untouched!).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import zipfile

import numpy as np

from exp06_sub100_bipartite_quantum_geometry import (
    CHAIN_DIM,
    DIR_DIM,
    EOS_ID,
    K_SYNTAX,
    LOCKED_FR_FLOOR,
    LOCKED_FR_W,
    LOCKED_PMI_W,
    N_CHAIN,
    N_GAUGE,
    VOCAB_SIZE,
    _build_all_frames,
    _compute_exact_born_stream_chunk,
    _extract_gauge_and_chain_hankel,
    _find_top_gauge_chains,
    _fit_spectral_syntax_k384,
    _load_id_to_token,
    _load_wt103_split,
    _locate_paths,
    _solve_bilin,
)


def _extract_exact_split_uv_ir_cliques(
    train_tokens: np.ndarray,
    val_query_tokens: np.ndarray,
    p1: np.ndarray,
    u_fr_l: np.ndarray,
    w_fr_l: np.ndarray,
    u_pmi_l: np.ndarray,
    w_pmi_l: np.ndarray,
    *,
    lag: int = 1,
    top_k_emp: int = 128,
    top_k_gibbs: int = 64,
    smooth_alpha: float = 12.0,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Exact Split-UV/IR `e`-flat log-ratio residual:
      delta_exact(u, v) = log((c(u, v) + alpha * p_base(v|u)) / ((r_u + alpha) * p_base(v|u)))
    on the sparse local union of top-`top_k_emp` empirical edges and top-`top_k_gibbs`
    base-model peaks (curing BOTH rank-512 under-prediction AND Gibbs false-positive peaks!).
    """
    t0 = time.perf_counter()
    uniq_u = np.unique(
        val_query_tokens[(val_query_tokens >= 0) & (val_query_tokens < VOCAB_SIZE) & (val_query_tokens != EOS_ID)]
    )
    u_lut = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    u_lut[uniq_u] = np.arange(uniq_u.size, dtype=np.int32)
    n_u = int(uniq_u.size)

    counts = np.zeros((n_u, VOCAB_SIZE), dtype=np.int32)
    row_tot = np.zeros(n_u, dtype=np.float64)
    n_tr = int(train_tokens.size)
    for st in range(0, n_tr - lag, 12_000_000):
        ed = min(st + 12_000_000, n_tr - lag)
        src = train_tokens[st:ed]
        dst = train_tokens[st + lag : ed + lag]
        ui = u_lut[src]
        m = (ui >= 0) & (dst != EOS_ID) & (dst < VOCAB_SIZE)
        if lag == 2:
            m &= train_tokens[st + 1 : ed + 1] != EOS_ID
        if bool(np.any(m)):
            um, dm = ui[m], dst[m]
            np.add.at(counts, (um, dm), 1)
            row_tot += np.bincount(um, minlength=n_u).astype(np.float64)

    fr_w = LOCKED_FR_W[lag - 1]
    pmi_w = LOCKED_PMI_W[lag - 1]
    p1_safe = np.maximum(p1, 1e-12)
    cliques: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for idx_u in range(n_u):
        u_id = int(uniq_u[idx_u])
        rt = float(row_tot[idx_u])
        if rt < 3.0:
            continue
        row = counts[idx_u].astype(np.float64)
        nz = np.flatnonzero(row >= 2.0)
        if nz.size == 0:
            continue

        # Compute exact normalized single-lag Dualistic conditional distribution p_d(v | u)
        r_fr = np.maximum(1.0 + fr_w * (u_fr_l[u_id] @ w_fr_l.T).astype(np.float64), LOCKED_FR_FLOOR)
        e_pm = pmi_w * (u_pmi_l[u_id] @ w_pmi_l.T).astype(np.float64)
        lg_d = np.log(np.maximum(p1_safe * r_fr, 1e-300)) + e_pm
        mx = float(np.max(lg_d))
        lse = mx + math.log(float(np.sum(np.exp(lg_d - mx))))
        p_d = np.exp(lg_d - lse)

        sel_emp = nz[np.argpartition(-row[nz], top_k_emp)[:top_k_emp]] if nz.size > top_k_emp else nz
        if top_k_gibbs > 0:
            sel_gibbs = np.argpartition(-p_d, top_k_gibbs)[:top_k_gibbs]
            sel = np.unique(np.concatenate([sel_emp, sel_gibbs]))
        else:
            sel = sel_emp

        # EXACT Split-UV/IR Empirical-Bayes log-ratio residual (ZERO distortion on frequent hubs!)
        p_emp_sel = (row[sel] + smooth_alpha * p_d[sel]) / (rt + smooth_alpha)
        delta = np.log(np.maximum(p_emp_sel, 1e-12) / np.maximum(p_d[sel], 1e-12))
        if lag == 1:
            delta = np.clip(delta, -4.0, 8.5)
        else:
            delta = np.clip(delta, -2.0, 4.5)
        cliques[u_id] = (sel.astype(np.int32), delta.astype(np.float64))

    print(
        f"  [EXACT Split-UV/IR Cliques lag={lag} emp={top_k_emp}+gibbs={top_k_gibbs}] "
        f"Extracted {len(cliques)} tokens in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return cliques


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-06B: Loading 119M WT-103 data/0 (train), data/1 (VAL ONLY), and 119M Dualistic Atlas...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    sh_tok = -np.log(np.maximum(p1, 1e-12))

    # 1. Fit continuous K = 384 Spectral Syntax Grammar (B2 + G3)
    cid384, b2_384, g3_384 = _fit_spectral_syntax_k384(wt_train, atlas, p1)

    # 2. Top-512 routing tokens & top-384 2-step chains
    p1_ne = p1.copy()
    p1_ne[EOS_ID] = -1.0
    gauge_ids = np.argsort(-p1_ne)[:N_GAUGE].astype(np.int32)
    chain_pairs_gidx = _find_top_gauge_chains(wt_train, gauge_ids, N_CHAIN)
    frames = _build_all_frames(atlas)

    open_paren_ids = {i for i, s in enumerate(id_to_str) if s in {" (", "("}}
    close_paren_ids = {i for i, s in enumerate(id_to_str) if s in {" )", ")"}}
    quote_ids = {i for i, s in enumerate(id_to_str) if s in {' "', '"'}}
    eq_ids = {i for i, s in enumerate(id_to_str) if s in {" =", "="}}
    close_paren_arr = np.array(sorted(close_paren_ids), dtype=np.int32)
    quote_arr = np.array(sorted(quote_ids), dtype=np.int32)
    eq_arr = np.array(sorted(eq_ids), dtype=np.int32)

    n_chunks, eval_len, warm_len = 20, 250, 1200
    stride_v = (wt_val.size - eval_len - 32) // n_chunks
    n_q = n_chunks * eval_len
    val_l1, val_l2 = [], []
    for ci in range(n_chunks):
        st = ci * stride_v + 16
        val_l1.append(wt_val[st - 1 : st + eval_len - 1])
        val_l2.append(wt_val[st - 2 : st + eval_len - 2])

    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]

    # 3. EXACT Split-UV/IR e-flat Sparse Geodesic Clique Residuals (lag 1 & lag 2)
    cliques_l1 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l1), p1, u_fr[0], w_fr[0], u_pmi[0], w_pmi[0],
        lag=1, top_k_emp=128, top_k_gibbs=64, smooth_alpha=12.0,
    )
    cliques_l2 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l2), p1, u_fr[1], w_fr[1], u_pmi[1], w_pmi[1],
        lag=2, top_k_emp=64, top_k_gibbs=0, smooth_alpha=18.0,
    )

    # 4. Directed GL(256) Gauge (G=512) + 2-Step Chain Curvature (G2=384)
    acc_m, acc_e, acc_2ch = _extract_gauge_and_chain_hankel(wt_train, gauge_ids, chain_pairs_gidx, frames, p1)
    ops_m = _solve_bilin(acc_m, ridge=0.35, eig_floor=0.25)
    ops_e = _solve_bilin(acc_e, ridge=0.35, eig_floor=0.25)
    ops_2ch = _solve_bilin(acc_2ch, ridge=0.45, eig_floor=0.25)

    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(N_GAUGE, dtype=np.int32)
    lut_pair = np.full(N_GAUGE * N_GAUGE, -1, dtype=np.int32)
    for ci in range(N_CHAIN):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * N_GAUGE + int(chain_pairs_gidx[ci, 1])] = ci

    xm_f, xe_f, ec_f = frames["x_in_m"], frames["x_in_e"], frames["e_chain"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)
    mu_lm, mu_rm, am_bil = ops_m["mu_l"], ops_m["mu_r"], ops_m["a_bilin"]
    mu_le, mu_re, ae_bil = ops_e["mu_l"], ops_e["mu_r"], ops_e["a_bilin"]
    mu_lc, mu_rc, ac_bil = ops_2ch["mu_l"], ops_2ch["mu_r"], ops_2ch["a_bilin"]

    psi512 = frames["psi_doc512"]
    psi256 = frames["psi_bi256"]
    psi256_T = np.ascontiguousarray(psi256.T, dtype=np.float32)
    doc_lams = (0.88, 0.965, 0.995)

    # Permuted gauge+chain derangements for clean negative control inside sub-100 stack!
    rng_c = np.random.default_rng(60001)
    perm_g = rng_c.permutation(N_GAUGE)
    for i in range(N_GAUGE):
        if perm_g[i] == i:
            j = (i + 1) % N_GAUGE
            perm_g[i], perm_g[j] = perm_g[j], perm_g[i]
    perm_ch = rng_c.permutation(N_CHAIN)
    for i in range(N_CHAIN):
        if perm_ch[i] == i:
            j = (i + 1) % N_CHAIN
            perm_ch[i], perm_ch[j] = perm_ch[j], perm_ch[i]

    arms = (
        "0_base_dual4",
        "1_pure_cont_schur_k384_gl512_ch384_gauss",
        "2_plus_exact_eflat_cliques_L1_CF",
        "3_plus_exact_eflat_cliques_L1_L2_CF",
        "4_plus_fixed_born512_NO_RING",
        "5_plus_fixed_born512_AND_bipartite_M256_NO_RING",
        "6_FULL_plus_bipartite_2site_O_D_ring",
        "7_FULL_single_clean_mix_2and3site_O_D_ring",
        "C1_ctrl_perm_gauge_and_chain_in_arm5",
        "C2_ctrl_cross_article_shuffled_doc_in_arm5",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}
    top5 = {a: 0 for a in arms}
    vm = np.ones(n_q, dtype=bool)
    prev_b512 = None
    prev_mdoc = None

    print("Evaluating EXP-06B exact Split-UV/IR sub-100 PPL ladder across 20 WT-103 data/1 chunks...", flush=True)

    for ci in range(n_chunks):
        t_c = time.perf_counter()
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        b512, m_doc_pred = _compute_exact_born_stream_chunk(ext, warm, eval_len, psi512, psi256, sh_tok, doc_lams)
        if prev_b512 is None or prev_mdoc is None:
            st_alt = 10 * stride_v + 16
            w_alt = min(warm_len, st_alt)
            ext_alt = wt_val[st_alt - w_alt : st_alt + eval_len]
            shuf_b512, shuf_mdoc = _compute_exact_born_stream_chunk(ext_alt, w_alt, eval_len, psi512, psi256, sh_tok, doc_lams)
        else:
            shuf_b512, shuf_mdoc = prev_b512, prev_mdoc

        c_par = c_quo = c_eq = 0
        q_par = np.zeros(eval_len, dtype=np.int32)
        q_quo = np.zeros(eval_len, dtype=np.int32)
        q_eq = np.zeros(eval_len, dtype=np.int32)
        h_c = np.zeros((eval_len, 4), dtype=np.int32)
        t_c_arr = np.zeros(eval_len, dtype=np.int32)
        v_c = np.ones(eval_len, dtype=bool)

        for t in range(ext.size - 1):
            ti = int(ext[t])
            if ti == EOS_ID:
                c_par = c_quo = c_eq = 0
            elif 0 <= ti < VOCAB_SIZE:
                if ti in open_paren_ids:
                    c_par = min(c_par + 1, 3)
                elif ti in close_paren_ids:
                    c_par = max(c_par - 1, 0)
                if ti in quote_ids:
                    c_quo ^= 1
                if ti in eq_ids:
                    c_eq = min(c_eq + 1, 4)
                elif id_to_str[ti] == "\\n":
                    c_eq = 0
            local = (t + 1) - warm
            if 0 <= local < eval_len:
                p_ext = t + 1
                tgt = int(ext[p_ext])
                w1 = int(ext[p_ext - 1])
                t_c_arr[local] = tgt
                h_c[local] = [
                    w1,
                    int(ext[p_ext - 2]) if p_ext >= 2 else EOS_ID,
                    int(ext[p_ext - 3]) if p_ext >= 3 else EOS_ID,
                    int(ext[p_ext - 4]) if p_ext >= 4 else EOS_ID,
                ]
                if tgt == EOS_ID or w1 == EOS_ID:
                    v_c[local] = False
                q_par[local], q_quo[local], q_eq[local] = c_par, c_quo, c_eq

        z_ext = psi256[ext]
        sim_ext = (z_ext @ z_ext.T).astype(np.float64)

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
            w1, w2 = int(h_c[bi, 0]), int(h_c[bi, 1])
            if 0 <= w1 < VOCAB_SIZE and w1 != EOS_ID:
                c1_i = int(cid384[w1])
                e_cls[bi] += 0.25 * b2_384[c1_i, cid384]
                if 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID:
                    c2_i = int(cid384[w2])
                    e_cls[bi] += 0.65 * g3_384[c2_i, c1_i, cid384]

        q_m = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_m = np.zeros(eval_len, dtype=np.float32)
        q_e = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_e = np.zeros(eval_len, dtype=np.float32)
        q_ch = np.zeros((eval_len, CHAIN_DIM), dtype=np.float32)
        c_ch = np.zeros(eval_len, dtype=np.float32)
        q_mp = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_mp = np.zeros(eval_len, dtype=np.float32)
        q_ep = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_ep = np.zeros(eval_len, dtype=np.float32)
        q_chp = np.zeros((eval_len, CHAIN_DIM), dtype=np.float32)
        c_chp = np.zeros(eval_len, dtype=np.float32)

        for bi in range(eval_len):
            w1, w2, w3 = int(h_c[bi, 0]), int(h_c[bi, 1]), int(h_c[bi, 2])
            g1 = int(lut_g[w1]) if 0 <= w1 < VOCAB_SIZE else -1
            if g1 >= 0 and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID:
                vmq = (xm_f[w2] - mu_lm[g1]) @ am_bil[g1]
                q_m[bi], c_m[bi] = vmq, float(vmq @ mu_rm[g1])
                veq = (xe_f[w2] - mu_le[g1]) @ ae_bil[g1]
                q_e[bi], c_e[bi] = veq, float(veq @ mu_re[g1])

                gp = int(perm_g[g1])
                vmp = (xm_f[w2] - mu_lm[gp]) @ am_bil[gp]
                q_mp[bi], c_mp[bi] = vmp, float(vmp @ mu_rm[gp])
                vep = (xe_f[w2] - mu_le[gp]) @ ae_bil[gp]
                q_ep[bi], c_ep[bi] = vep, float(vep @ mu_re[gp])

                g0 = int(lut_g[w2])
                if g0 >= 0 and 0 <= w3 < VOCAB_SIZE and w3 != EOS_ID:
                    cid = int(lut_pair[g0 * N_GAUGE + g1])
                    if cid >= 0:
                        vcq = (ec_f[w3] - mu_lc[cid]) @ ac_bil[cid]
                        q_ch[bi], c_ch[bi] = vcq, float(vcq @ mu_rc[cid])
                        cp = int(perm_ch[cid])
                        vcqp = (ec_f[w3] - mu_lc[cp]) @ ac_bil[cp]
                        q_chp[bi], c_chp[bi] = vcqp, float(vcqp @ mu_rc[cp])

        d_m = np.clip((q_m @ yfr_T).astype(np.float64) - c_m[:, None], -4.0, 20.0)
        d_e = np.clip((q_e @ ypmi_T).astype(np.float64) - c_e[:, None], -4.5, 4.5)
        d_ch = np.clip((q_ch @ ec_T).astype(np.float64) - c_ch[:, None], -4.0, 4.0)
        d_mp = np.clip((q_mp @ yfr_T).astype(np.float64) - c_mp[:, None], -4.0, 20.0)
        d_ep = np.clip((q_ep @ ypmi_T).astype(np.float64) - c_ep[:, None], -4.5, 4.5)
        d_chp = np.clip((q_chp @ ec_T).astype(np.float64) - c_chp[:, None], -4.0, 4.0)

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
        lg_1_perm = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_mp, LOCKED_FR_FLOOR), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_ep + 0.28 * d_chp + e_gauss
        )

        # EXACT Split-UV/IR e-flat Sparse Geodesic Clique Residuals (lag 1 & lag 2)
        e_clq1 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_clq2 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        for bi in range(eval_len):
            cl1 = cliques_l1.get(int(h_c[bi, 0]))
            if cl1 is not None:
                e_clq1[bi, cl1[0]] = cl1[1]
            cl2 = cliques_l2.get(int(h_c[bi, 1]))
            if cl2 is not None:
                e_clq2[bi, cl2[0]] = cl2[1]

        lg_2 = lg_1 + 0.85 * e_clq1
        lg_3 = lg_2 + 0.28 * e_clq2
        lg_3_perm = lg_1_perm + 0.85 * e_clq1 + 0.28 * e_clq2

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

        bp1, bp2, bp4 = _blend(b512, 1), _blend(b512, 2), _blend(b512, 4)
        e_born1 = 0.72 * np.log(np.maximum(bp1 * 512.0 + 0.15, 1e-6)) + 0.30 * np.log(np.maximum(bp2 * 6000.0 + 0.20, 1e-6))
        e_mdoc = np.clip((m_doc_pred @ psi256_T).astype(np.float64), -1.0, 2.0) * 1.45
        q_cap = bp4 * bp4
        q_cap /= np.maximum(np.sum(q_cap, axis=1, keepdims=True), 1e-30)

        # Shuffled-article control C2
        sp1, sp2, sp4 = _blend(shuf_b512, 1), _blend(shuf_b512, 2), _blend(shuf_b512, 4)
        e_sborn = 0.72 * np.log(np.maximum(sp1 * 512.0 + 0.15, 1e-6)) + 0.30 * np.log(np.maximum(sp2 * 6000.0 + 0.20, 1e-6))
        e_smdoc = np.clip((shuf_mdoc @ psi256_T).astype(np.float64), -1.0, 2.0) * 1.45
        sq_cap = sp4 * sp4
        sq_cap /= np.maximum(np.sum(sq_cap, axis=1, keepdims=True), 1e-30)

        p_0 = _probs(lg_0)
        p_1 = _probs(lg_1)
        p_2 = _probs(lg_2)
        p_3 = _probs(lg_3)
        p_4 = 0.90 * _probs(lg_3 + e_born1) + 0.10 * q_cap
        p_5_e = _probs(lg_3 + e_born1 + e_mdoc)
        p_5 = 0.90 * p_5_e + 0.10 * q_cap
        p_c1 = 0.90 * _probs(lg_3_perm + e_born1 + e_mdoc) + 0.10 * q_cap
        p_c2 = 0.90 * _probs(lg_3 + e_sborn + e_smdoc) + 0.10 * sq_cap

        # Arms 6 & 7: Continuous O(D) Bipartite Sparse-Threshold Born Associative Ring (ZERO double-dilution!)
        p_6 = p_5.copy()
        p_7 = p_5_e.copy()
        for bi in range(eval_len):
            p_ext = warm + bi
            js = np.arange(3, p_ext)
            toks_j = ext[js]
            vj = toks_j != EOS_ID
            js_v, toks_v = js[vj], toks_j[vj]
            rec_v = np.power(0.997, (p_ext - js_v).astype(np.float64))

            s1 = sim_ext[p_ext - 1, js_v - 1]
            s2 = sim_ext[p_ext - 2, js_v - 2]
            s3 = sim_ext[p_ext - 3, js_v - 3]

            sc2 = 0.62 * s1 + 0.38 * s2
            lit2 = np.maximum(sc2 - 0.84, 0.0)
            a2 = 0.0
            row2_ids = np.empty(0, dtype=np.int32)
            row2_w = np.empty(0, dtype=np.float64)
            if bool(np.any(lit2 > 0.0)):
                w2a = np.where(lit2 > 0.0, rec_v * (lit2 / 0.16) * np.exp(34.0 * (sc2 - 1.0)), 0.0)
                sw2, sq2 = float(np.sum(w2a)), float(np.sum(w2a * w2a))
                if sw2 > 1e-12:
                    neff2 = (sw2 * sw2) / max(sq2, 1e-18)
                    a2 = 0.30 * (neff2 / (neff2 + 1.4))
                    nz2 = w2a > 1e-6 * sw2
                    row2_ids, row2_w = toks_v[nz2], w2a[nz2] / sw2

            sc3 = 0.45 * s1 + 0.33 * s2 + 0.22 * s3
            lit3 = np.maximum(sc3 - 0.85, 0.0)
            a3 = 0.0
            row3_ids = np.empty(0, dtype=np.int32)
            row3_w = np.empty(0, dtype=np.float64)
            if bool(np.any(lit3 > 0.0)):
                w3a = np.where(lit3 > 0.0, rec_v * (lit3 / 0.15) * np.exp(40.0 * (sc3 - 1.0)), 0.0)
                sw3, sq3 = float(np.sum(w3a)), float(np.sum(w3a * w3a))
                if sw3 > 1e-12:
                    neff3 = (sw3 * sw3) / max(sq3, 1e-18)
                    a3 = 0.28 * (neff3 / (neff3 + 0.8))
                    nz3 = w3a > 1e-6 * sw3
                    row3_ids, row3_w = toks_v[nz3], w3a[nz3] / sw3

            if a2 > 0.0:
                rp6 = (1.0 - a2) * p_6[bi]
                np.add.at(rp6, row2_ids, a2 * row2_w)
                p_6[bi] = rp6 / float(np.sum(rp6))

            a_u, a_rec = 0.055, 0.045
            a_tot = min(a_u + a_rec + a2 + a3, 0.82)
            sc_m = a_tot / max(a_u + a_rec + a2 + a3, 1e-12)
            au_s, ar_s, a2_s, a3_s = a_u * sc_m, a_rec * sc_m, a2 * sc_m, a3 * sc_m
            rp7 = (1.0 - a_tot) * p_5_e[bi] + au_s * q_cap[bi]
            if toks_v.size > 0:
                np.add.at(rp7, toks_v, ar_s * (rec_v / max(float(np.sum(rec_v)), 1e-12)))
            if a2_s > 0.0:
                np.add.at(rp7, row2_ids, a2_s * row2_w)
            if a3_s > 0.0:
                np.add.at(rp7, row3_ids, a3_s * row3_w)
            p_7[bi] = rp7 / float(np.sum(rp7))

        prev_b512, prev_mdoc = b512, m_doc_pred

        sl = slice(ci * eval_len, (ci + 1) * eval_len)
        vm[sl] = v_c
        rows_b = np.arange(eval_len)
        pack = {
            "0_base_dual4": p_0,
            "1_pure_cont_schur_k384_gl512_ch384_gauss": p_1,
            "2_plus_exact_eflat_cliques_L1_CF": p_2,
            "3_plus_exact_eflat_cliques_L1_L2_CF": p_3,
            "4_plus_fixed_born512_NO_RING": p_4,
            "5_plus_fixed_born512_AND_bipartite_M256_NO_RING": p_5,
            "6_FULL_plus_bipartite_2site_O_D_ring": p_6,
            "7_FULL_single_clean_mix_2and3site_O_D_ring": p_7,
            "C1_ctrl_perm_gauge_and_chain_in_arm5": p_c1,
            "C2_ctrl_cross_article_shuffled_doc_in_arm5": p_c2,
        }
        for k, pm in pack.items():
            pt = np.maximum(pm[rows_b, t_c_arr], 1e-30)
            nll[k][sl] = -np.log(pt)
            for bi in range(eval_len):
                if v_c[bi]:
                    rk = int(np.sum(pm[bi] > pt[bi]))
                    if rk == 0:
                        top1[k] += 1
                    if rk < 5:
                        top5[k] += 1

        if (ci + 1) % 5 == 0:
            cur_vm = vm[: (ci + 1) * eval_len]
            print(
                f"  [Chunk {ci+1:2d}/{n_chunks}] ({time.perf_counter()-t_c:.1f}s) "
                f"CF_Clq={math.exp(float(np.mean(nll['3_plus_exact_eflat_cliques_L1_L2_CF'][: (ci+1)*eval_len][cur_vm]))):.1f}  "
                f"FixedQuantum={math.exp(float(np.mean(nll['5_plus_fixed_born512_AND_bipartite_M256_NO_RING'][: (ci+1)*eval_len][cur_vm]))):.1f}  "
                f"FullSub100={math.exp(float(np.mean(nll['7_FULL_single_clean_mix_2and3site_O_D_ring'][: (ci+1)*eval_len][cur_vm]))):.1f}",
                flush=True,
            )

    n_vm = int(np.sum(vm))
    b0 = float(np.mean(nll["0_base_dual4"][vm]))
    labels = {
        "0_base_dual4": "0. Base Dualistic 4-Lag (EXP-01)",
        "1_pure_cont_schur_k384_gl512_ch384_gauss": "1. Pure Cont (Schur+K384+GL512+Ch384+Gauss)",
        "2_plus_exact_eflat_cliques_L1_CF": "2. + EXACT Split-UV/IR Cliques L1 (CF)",
        "3_plus_exact_eflat_cliques_L1_L2_CF": "3. + EXACT Split-UV/IR Cliques L1+L2 (CF)",
        "4_plus_fixed_born512_NO_RING": "4. + Fixed Born512 rho^(x p) [NO RING!]",
        "5_plus_fixed_born512_AND_bipartite_M256_NO_RING": "5. + Fixed Bipartite M_doc 256x256 [NO RING!]",
        "6_FULL_plus_bipartite_2site_O_D_ring": "6. + Bipartite 2-Site Continuous O(D) Ring",
        "7_FULL_single_clean_mix_2and3site_O_D_ring": "7. FULL Pure-Physics Stack (Sub-100 Target!)",
        "C1_ctrl_perm_gauge_and_chain_in_arm5": "C1. [Ctrl] Permuted Gauge+Chain inside Arm 5",
        "C2_ctrl_cross_article_shuffled_doc_in_arm5": "C2. [Ctrl] Cross-Article Shuffled Doc in Arm 5",
    }

    print("\n" + "=" * 102)
    print(f"EXP-06B RESULTS: EXACT SPLIT-UV/IR + SUB-100 PPL PURE PHYSICS ({n_vm} valid tok; 0 NNs, 0 MKN-4, 0 Archive)")
    print("=" * 102)
    print(f"  {'Arm':<50s} | {'NLL':>7s} {'PPL':>7s} {'dNLL':>7s} {'Top1%':>6s} {'Top5%':>6s}")
    print("  " + "-" * 92)
    arms_out = {}
    for a in arms:
        m = float(np.mean(nll[a][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        t5 = 100.0 * float(top5[a]) / float(n_vm)
        print(f"  {labels[a]:<50s} | {m:7.4f} {p:7.2f} {m-b0:+7.4f} {t1:5.1f}% {t5:5.1f}%")
        arms_out[a] = {"nll": m, "ppl": p, "delta_nats": m - b0, "top1_pct": t1, "top5_pct": t5}

    out_json = Path(__file__).resolve().parent / "exp06b_sub100_exact_split_uv_ir_fusion.json"
    out_json.write_text(
        json.dumps({"n_valid": n_vm, "elapsed_s": time.perf_counter() - t0, "arms": arms_out}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved EXP-06B JSON -> {out_json} (total elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
