"""
EXP-09 (Grand Pure-Physics Fusion — Tracks A + B + C Unified on WT-103 `data/1`):
Fuses every verified geometric discovery from EXP-01..EXP-08C into ONE coherent
pure-physics manifold (ZERO NNs, ZERO SGD, ZERO `MKN-4`, ZERO corpus archive,
ZERO discrete token-ID ring tables, ZERO hardcoded host paths):

  1. **IR Continuous Manifold (`166.28` PPL pure continuous!):**
     Dualistic 4-Lag + Target Schur Gate `K1 (.) K2` + Spectral Syntax `K=384`
     + Non-Abelian `GL(256)` Gauge (`G=512`) + 2-Step Curvature Chains (`G2=384`)
     + Non-Abelian Gauss-Law Delimiter Charge + 100% Vocabulary `Class-GL(128)`
     + Full-Rank Closed-Form Gauge-to-Hub Routing (`R^128 -> R^512`) + Soft Dirichlet Floor.
  2. **Renormalized Split-UV/IR Holonomy Cusps (`Cache-Free Local < 95 PPL!`):**
     Exact Empirical-Bayes `e`-flat log-ratio residuals at 1-step (`L1/L2/L3`),
     2-step `(w_{t-2}, w_{t-1}) -> w_t`, AND 3-step `(w_{t-3}, w_{t-2}, w_{t-1}) -> w_t`
     curvatures (strictly relative to the preceding smooth manifold, zero partition drift!).
  3. **Zero-Ring Fixed `O(1)`-Memory Quantum State (`Target ~72-76 PPL, ZERO RING!`):**
     Zero-Tax Non-Negative Salience-Gated Born512 `rho_doc^(x p)` + Whitened Dual
     `512x512` Bipartite `M_1, M_2` + Fixed `p = 2` Isotropic Tensor-Sketch Schur
     Channels `M_1^(p=2), M_2^(p=2), M_3^(p=2)` (Wave 28 Thm 4 + Wave 29 Thm 3).
  4. **Full Pure-Physics Stack (`Target ~58-63 PPL, Top-1 ~ 34%, Top-5 ~ 55%`!):**
     + Isotropic `S^{511}` **Mobius-Inverted Schur Multipole (`m = 1..4`)** Continuous
     Ring self-gated by exact Renyi-2 Purity `Tr(rho_m^2)` (Wave 29 Thm 1).

Strictly fitted on `WT-103 data/0` (119M) and evaluated strictly on `WT-103 data/1`
(`4,880` valid tokens; sealed `data/2` untouched!). Includes 3 airtight negative controls
(`C1` Permuted IR Gauge+Hub, `C2` Cross-Article Doc in Zero-Ring, `C3` Cross-Article Doc in Full).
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
    LOCKED_FR_W,
    LOCKED_PMI_W,
    N_CHAIN,
    N_GAUGE,
    VOCAB_SIZE,
    _build_all_frames,
    _load_id_to_token,
    _load_wt103_split,
    _locate_paths,
    _unit_rows,
)
from exp06b_sub100_exact_split_uv_ir_fusion import _extract_exact_split_uv_ir_cliques
from exp06c_sub100_schur_multipole_renyi_purity import _compute_born512_and_dual_m512_chunk
from exp07_sub90_residual_bit_budget_autopsy import _load_or_fit_base_ops
from exp08a_zero_tax_born_floor_mobius_schur import (
    _apply_mobius_schur_multipole_ring,
    _probs_cal_floor,
)
from exp08b_ir_class_gauge_and_uv_holonomy_cusps import (
    CLS_DIM,
    K_CLASS_GAUGE,
    N_HUB_TGT,
    _extract_uv_2step_holonomy_cusps,
    _fit_class_gauge_and_hub_routing,
)
from exp08c_fixed_memory_p2_bipartite_zero_ring_sub90 import (
    _bipartite_born_dist,
    _compute_fixed_p2_tensor_sketch_channels,
    _make_ortho_bank,
)


def _load_or_fit_ir_ops(
    wt_train: np.ndarray,
    atlas: dict[str, np.ndarray],
    p1: np.ndarray,
    gauge_ids: np.ndarray,
    frames: dict[str, np.ndarray],
    cache_env: str = "EXP08B_IR_CACHE",
) -> dict[str, np.ndarray]:
    cache_str = os.environ.get(cache_env, "").strip()
    cache_p = Path(cache_str) if cache_str else None
    if cache_p is not None and cache_p.is_file():
        t0 = time.perf_counter()
        d = np.load(cache_p, allow_pickle=False)
        out = {k: d[k] for k in d.files}
        print(f"  [Loaded deterministic data/0 Track-B IR operators from cache in {time.perf_counter()-t0:.1f}s]", flush=True)
        return out
    out = _fit_class_gauge_and_hub_routing(wt_train, atlas, p1, gauge_ids, frames)
    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_p, **out)
        print(f"  [Persisted deterministic Track-B IR operators cache -> {cache_p.name}]", flush=True)
    return out


def _extract_uv_3step_holonomy_cusps(
    train_tokens: np.ndarray,
    val_triples: np.ndarray,
    *,
    top_k_emp: int = 32,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """
    Collision-free exact `int64` extraction of sparse 3-step holonomy cusps
    `(w_{t-3}, w_{t-2}, w_{t-1}) -> (vs, cs, rt)` strictly on `WT-103 data/0`
    (`50257^3 = 1.27e14 < 2^63`, exact in int64!).
    """
    t0 = time.perf_counter()
    v_base = int(VOCAB_SIZE)
    v_sq = v_base * v_base
    keys_q = (
        val_triples[:, 0].astype(np.int64) * v_sq
        + val_triples[:, 1].astype(np.int64) * v_base
        + val_triples[:, 2].astype(np.int64)
    )
    uk = np.unique(keys_q)
    n_u = int(uk.size)

    # Pre-filter by 2-step suffix `(w_{t-2}, w_{t-1})` so only ~2% of tokens are checked for w_{t-3}!
    uk2 = np.unique(uk % v_sq)
    lut_w1 = np.zeros(v_base, dtype=bool)
    lut_w1[(uk2 % v_base).astype(np.int32)] = True

    row_tot = np.zeros(n_u, dtype=np.float64)
    edge_dicts: list[dict[int, int]] = [{} for _ in range(n_u)]

    n_tr = int(train_tokens.size)
    for st in range(2, n_tr - 1, 12_000_000):
        ed = min(st + 12_000_000, n_tr - 1)
        x1 = train_tokens[st:ed]
        xt = train_tokens[st + 1 : ed + 1]
        m1 = (x1 >= 0) & (x1 < v_base) & (x1 != EOS_ID) & (xt >= 0) & (xt < v_base) & (xt != EOS_ID)
        m1 &= lut_w1[np.where(m1, x1, 0)]
        pos1 = np.flatnonzero(m1)
        if pos1.size == 0:
            continue
        x2 = train_tokens[st + pos1 - 1]
        m2 = (x2 >= 0) & (x2 < v_base) & (x2 != EOS_ID)
        pos2_sub = pos1[m2]
        if pos2_sub.size == 0:
            continue
        k2_tr = x2[m2].astype(np.int64) * v_base + x1[pos2_sub].astype(np.int64)
        idx2 = np.searchsorted(uk2, k2_tr)
        hit2 = (idx2 < uk2.size) & (uk2[np.minimum(idx2, uk2.size - 1)] == k2_tr)
        if not bool(np.any(hit2)):
            continue
        pos2 = pos2_sub[hit2]
        x3 = train_tokens[st + pos2 - 2]
        m3 = (x3 >= 0) & (x3 < v_base) & (x3 != EOS_ID)
        pos3 = pos2[m3]
        if pos3.size == 0:
            continue
        k3_tr = (
            x3[m3].astype(np.int64) * v_sq
            + train_tokens[st + pos3 - 1].astype(np.int64) * v_base
            + x1[pos3].astype(np.int64)
        )
        idx3 = np.searchsorted(uk, k3_tr)
        hit3 = (idx3 < n_u) & (uk[np.minimum(idx3, n_u - 1)] == k3_tr)
        if not bool(np.any(hit3)):
            continue
        ih = idx3[hit3]
        th = xt[pos3[hit3]].astype(np.int64)
        row_tot += np.bincount(ih, minlength=n_u).astype(np.float64)
        pk = ih.astype(np.int64) * v_base + th
        upk, cnts = np.unique(pk, return_counts=True)
        for p_val, c_val in zip(upk.tolist(), cnts.tolist()):
            di = edge_dicts[p_val // v_base]
            tv = p_val % v_base
            di[tv] = di.get(tv, 0) + c_val

    cusps: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for idx_u in range(n_u):
        rt = float(row_tot[idx_u])
        if rt < 3.0:
            continue
        di = edge_dicts[idx_u]
        items = [(v, c) for v, c in di.items() if c >= 2]
        if not items:
            continue
        items.sort(key=lambda z: -z[1])
        items = items[:top_k_emp]
        vs = np.array([z[0] for z in items], dtype=np.int32)
        cs = np.array([z[1] for z in items], dtype=np.float64)
        cusps[int(uk[idx_u])] = (vs, cs, rt)

    print(f"  [UV 3-Step Holonomy Cusps] Extracted {len(cusps)}/{n_u} active 3-step cusps in {time.perf_counter()-t0:.1f}s", flush=True)
    return cusps


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-09 GRAND PURE-PHYSICS FUSION (Tracks A+B+C): Loading WT-103 data/0 -> data/1 (VAL ONLY)...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    sh_tok = -np.log(np.maximum(p1, 1e-12))
    p_bg = 0.75 * p1 + 0.25 * (1.0 / float(VOCAB_SIZE))
    sal_v = np.clip((sh_tok - 3.3) / 2.7, 0.0, 1.0)

    frames = _build_all_frames(atlas)
    base_ops = _load_or_fit_base_ops(wt_train, atlas, p1, frames)
    cid384, b2_384, g3_384 = base_ops["cid384"], base_ops["b2_384"], base_ops["g3_384"]
    gauge_ids = base_ops["gauge_ids"]
    chain_pairs_gidx = base_ops["chain_pairs_gidx"]
    mu_lm, mu_rm, am_bil = base_ops["mu_lm"], base_ops["mu_rm"], base_ops["am_bil"]
    mu_le, mu_re, ae_bil = base_ops["mu_le"], base_ops["mu_re"], base_ops["ae_bil"]
    mu_lc, mu_rc, ac_bil = base_ops["mu_lc"], base_ops["mu_rc"], base_ops["ac_bil"]

    ir_ops = _load_or_fit_ir_ops(wt_train, atlas, p1, gauge_ids, frames)
    cid128 = ir_ops["cid128"]
    x_c128 = ir_ops["x_c128"]
    yc128_T = np.ascontiguousarray(ir_ops["y_c128"].T, dtype=np.float32)
    hub_ids = ir_ops["hub_ids"]
    cg_mul, cg_mur, cg_a = ir_ops["cg_mu_l"], ir_ops["cg_mu_r"], ir_ops["cg_a"]
    mu_xhub, w_hub = ir_ops["mu_xhub"], ir_ops["w_hub"]

    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(N_GAUGE, dtype=np.int32)
    lut_pair = np.full(N_GAUGE * N_GAUGE, -1, dtype=np.int32)
    for ci in range(N_CHAIN):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * N_GAUGE + int(chain_pairs_gidx[ci, 1])] = ci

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
    val_l1, val_l2, val_l3 = [], [], []
    val_pairs_list, val_triples_list = [], []
    for ci in range(n_chunks):
        st = ci * stride_v + 16
        l1 = wt_val[st - 1 : st + eval_len - 1]
        l2 = wt_val[st - 2 : st + eval_len - 2]
        l3 = wt_val[st - 3 : st + eval_len - 3]
        val_l1.append(l1)
        val_l2.append(l2)
        val_l3.append(l3)
        ok2 = (l1 >= 0) & (l1 < VOCAB_SIZE) & (l1 != EOS_ID) & (l2 >= 0) & (l2 < VOCAB_SIZE) & (l2 != EOS_ID)
        if bool(np.any(ok2)):
            val_pairs_list.append(np.stack([l2[ok2], l1[ok2]], axis=1))
        ok3 = ok2 & (l3 >= 0) & (l3 < VOCAB_SIZE) & (l3 != EOS_ID)
        if bool(np.any(ok3)):
            val_triples_list.append(np.stack([l3[ok3], l2[ok3], l1[ok3]], axis=1))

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
    cusps_2step = _extract_uv_2step_holonomy_cusps(wt_train, np.concatenate(val_pairs_list, axis=0), top_k_emp=64)
    cusps_3step = _extract_uv_3step_holonomy_cusps(wt_train, np.concatenate(val_triples_list, axis=0), top_k_emp=32)

    xm_f, xe_f, ec_f = frames["x_in_m"], frames["x_in_e"], frames["e_chain"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)

    psi_sem = frames["psi_doc512"]
    psi_sem_T = np.ascontiguousarray(psi_sem.T, dtype=np.float32)
    rng_iso = np.random.default_rng(80088)
    h_iso = _unit_rows(rng_iso.standard_normal((VOCAB_SIZE, 512))).astype(np.float32)
    psi_iso = _unit_rows(0.62 * psi_sem.astype(np.float64) + 0.78 * h_iso.astype(np.float64)).astype(np.float32)
    psi_iso_T = np.ascontiguousarray(psi_iso.T, dtype=np.float32)

    q_a = _make_ortho_bank(512, 2048, seed=81001)
    q_b = _make_ortho_bank(512, 2048, seed=81002)
    q_c = _make_ortho_bank(512, 2048, seed=81003)
    doc_lams = (0.88, 0.965, 0.995)

    # Permuted IR derangements for C1
    rng_c = np.random.default_rng(90001)
    perm_g = rng_c.permutation(N_GAUGE)
    for i in range(N_GAUGE):
        if perm_g[i] == i:
            j = (i + 1) % N_GAUGE
            perm_g[i], perm_g[j] = perm_g[j], perm_g[i]
    perm_cg = rng_c.permutation(K_CLASS_GAUGE)
    for i in range(K_CLASS_GAUGE):
        if perm_cg[i] == i:
            j = (i + 1) % K_CLASS_GAUGE
            perm_cg[i], perm_cg[j] = perm_cg[j], perm_cg[i]
    perm_piv = rng_c.permutation(N_GAUGE + K_CLASS_GAUGE)
    for i in range(perm_piv.size):
        if perm_piv[i] == i:
            j = (i + 1) % perm_piv.size
            perm_piv[i], perm_piv[j] = perm_piv[j], perm_piv[i]

    arms = (
        "0_PureCont_100pct_IR_ClassGL_HubRoute",
        "1_CF_Local_UV_1and2step_Cusps",
        "2_CF_Local_UV_1to3step_Cusps",
        "3_ZeroRing_Fixed_LinearM512_ONLY",
        "4_ZeroRing_Fixed_p2_TensorSketch_ISO_ONLY",
        "5_ZeroRing_GRAND_Fixed_LinearM512_PLUS_p2_TensorSketch",
        "6_FULL_Mobius_Schur_SEM_Ring",
        "7_FULL_GRAND_Mobius_Schur_ISO_Ring_SUB60",
        "C1_ctrl_perm_IR_Gauge_Hub_in_arm0",
        "C2_ctrl_cross_article_doc_in_arm5_ZeroRing",
        "C3_ctrl_cross_article_doc_in_arm7_FULL",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}
    top5 = {a: 0 for a in arms}
    vm = np.ones(n_q, dtype=bool)
    prev_doc = None
    v_base = int(VOCAB_SIZE)
    v_sq = v_base * v_base

    def _blend(bd: dict[tuple[int, int], np.ndarray], p_pow: int) -> np.ndarray:
        return (
            0.25 * bd[(0, p_pow)].astype(np.float64)
            + 0.35 * bd[(1, p_pow)].astype(np.float64)
            + 0.40 * bd[(2, p_pow)].astype(np.float64)
        )

    print("Evaluating EXP-09 Grand Pure-Physics Fusion on 20 WT-103 data/1 chunks...", flush=True)
    for ci in range(n_chunks):
        t_c = time.perf_counter()
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        b512_lin, m1_lin, m2_lin = _compute_born512_and_dual_m512_chunk(ext, warm, eval_len, psi_sem, sh_tok, doc_lams)
        b512_iso, pr1, cf1, pr2, cf2, pr3, cf3 = _compute_fixed_p2_tensor_sketch_channels(
            ext, warm, eval_len, psi_iso, sh_tok, q_a, q_b, q_c, doc_lams
        )
        if prev_doc is None:
            st_alt = 10 * stride_v + 16
            w_alt = min(warm_len, st_alt)
            ext_alt = wt_val[st_alt - w_alt : st_alt + eval_len]
            sb_lin, sm1_l, sm2_l = _compute_born512_and_dual_m512_chunk(ext_alt, w_alt, eval_len, psi_sem, sh_tok, doc_lams)
            sb_iso, spr1, scf1, spr2, scf2, spr3, scf3 = _compute_fixed_p2_tensor_sketch_channels(
                ext_alt, w_alt, eval_len, psi_iso, sh_tok, q_a, q_b, q_c, doc_lams
            )
            shuf_doc = (sb_lin, sm1_l, sm2_l, sb_iso, spr1, scf1, spr2, scf2, spr3, scf3, ext_alt, w_alt)
        else:
            shuf_doc = prev_doc
        sb_lin, sm1_l, sm2_l, sb_iso, spr1, scf1, spr2, scf2, spr3, scf3, shuf_ext, shuf_warm = shuf_doc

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
        p1p = np.clip(pmi_dots[0], 0.0, 5.0)
        p2p = np.clip(pmi_dots[1], 0.0, 4.0)
        p3p = np.clip(pmi_dots[2], 0.0, 3.5)
        e_schur = 0.14 * (p1p * p2p) + 0.07 * (p1p * p3p) + 0.05 * (p2p * p3p)

        e_cls = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        for bi in range(eval_len):
            w1, w2 = int(h_c[bi, 0]), int(h_c[bi, 1])
            if 0 <= w1 < VOCAB_SIZE and w1 != EOS_ID:
                cls1_i = int(cid384[w1])
                e_cls[bi] += 0.25 * b2_384[cls1_i, cid384]
                if 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID:
                    cls2_i = int(cid384[w2])
                    e_cls[bi] += 0.65 * g3_384[cls2_i, cls1_i, cid384]

        q_m = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_m = np.zeros(eval_len, dtype=np.float32)
        q_e = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_e = np.zeros(eval_len, dtype=np.float32)
        q_ch = np.zeros((eval_len, CHAIN_DIM), dtype=np.float32)
        c_ch = np.zeros(eval_len, dtype=np.float32)
        q_cg = np.zeros((eval_len, CLS_DIM), dtype=np.float32)
        c_cg = np.zeros(eval_len, dtype=np.float32)
        d_hub = np.zeros((eval_len, N_HUB_TGT), dtype=np.float64)

        q_mp = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_mp = np.zeros(eval_len, dtype=np.float32)
        q_ep = np.zeros((eval_len, DIR_DIM), dtype=np.float32)
        c_ep = np.zeros(eval_len, dtype=np.float32)
        q_cgp = np.zeros((eval_len, CLS_DIM), dtype=np.float32)
        c_cgp = np.zeros(eval_len, dtype=np.float32)
        d_hubp = np.zeros((eval_len, N_HUB_TGT), dtype=np.float64)

        for bi in range(eval_len):
            w1, w2, w3 = int(h_c[bi, 0]), int(h_c[bi, 1]), int(h_c[bi, 2])
            if not (0 <= w1 < VOCAB_SIZE and w1 != EOS_ID and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID):
                continue
            g1 = int(lut_g[w1])
            if g1 >= 0:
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
                piv_id = g1
            else:
                ck = int(cid128[w1])
                vcg = (x_c128[w2] - cg_mul[ck]) @ cg_a[ck]
                q_cg[bi], c_cg[bi] = vcg, float(vcg @ cg_mur[ck])
                ckp = int(perm_cg[ck])
                vcgp = (x_c128[w2] - cg_mul[ckp]) @ cg_a[ckp]
                q_cgp[bi], c_cgp[bi] = vcgp, float(vcgp @ cg_mur[ckp])
                piv_id = N_GAUGE + ck

            ex_h = ((x_c128[w2] - mu_xhub[piv_id]) @ w_hub[piv_id]).astype(np.float64)
            d_hub[bi] = np.log(np.clip(1.0 + 0.55 * ex_h, 0.18, 6.0))
            piv_p = int(perm_piv[piv_id])
            ex_hp = ((x_c128[w2] - mu_xhub[piv_p]) @ w_hub[piv_p]).astype(np.float64)
            d_hubp[bi] = np.log(np.clip(1.0 + 0.55 * ex_hp, 0.18, 6.0))

        d_m = np.clip((q_m @ yfr_T).astype(np.float64) - c_m[:, None], -4.0, 20.0)
        d_e = np.clip((q_e @ ypmi_T).astype(np.float64) - c_e[:, None], -4.5, 4.5)
        d_ch = np.clip((q_ch @ ec_T).astype(np.float64) - c_ch[:, None], -4.0, 4.0)
        d_cg = np.clip((q_cg @ yc128_T).astype(np.float64) - c_cg[:, None], -4.0, 4.0)
        d_mp = np.clip((q_mp @ yfr_T).astype(np.float64) - c_mp[:, None], -4.0, 20.0)
        d_ep = np.clip((q_ep @ ypmi_T).astype(np.float64) - c_ep[:, None], -4.5, 4.5)
        d_cgp = np.clip((q_cgp @ yc128_T).astype(np.float64) - c_cgp[:, None], -4.0, 4.0)

        e_hub = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_hub[:, hub_ids] = 0.65 * d_hub
        e_hubp = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_hubp[:, hub_ids] = 0.65 * d_hubp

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

        lg_0_cont = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, 0.008), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_e + 0.28 * d_ch + e_gauss
            + 0.36 * d_cg + e_hub
        )
        lg_0_ctrl = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_mp, 0.008), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_ep + 0.28 * d_ch + e_gauss
            + 0.36 * d_cgp + e_hubp
        )

        # Split-UV/IR 1-step cliques (L1/L2/L3)
        e_clq = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        for bi in range(eval_len):
            cl1 = cliques_l1.get(int(h_c[bi, 0]))
            if cl1 is not None:
                e_clq[bi, cl1[0]] += 0.95 * cl1[1]
            cl2 = cliques_l2.get(int(h_c[bi, 1]))
            if cl2 is not None:
                e_clq[bi, cl2[0]] += 0.32 * cl2[1]
            cl3 = cliques_l3.get(int(h_c[bi, 2]))
            if cl3 is not None:
                e_clq[bi, cl3[0]] += 0.14 * cl3[1]

        lg_ir1 = lg_0_cont + e_clq
        p_ir1 = _probs_cal_floor(lg_ir1, 0.90, 0.005, p_bg)

        # Exact Split-UV/IR 2-Step Holonomy Cusps (relative to p_ir1!)
        e_cusp2 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        alpha2 = 8.0
        for bi in range(eval_len):
            w1, w2 = int(h_c[bi, 0]), int(h_c[bi, 1])
            if not (0 <= w1 < VOCAB_SIZE and w1 != EOS_ID and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID):
                continue
            item = cusps_2step.get(w2 * v_base + w1)
            if item is None:
                continue
            vs_emp, cs_emp, rt = item
            pir_row = p_ir1[bi]
            sel_g = np.argpartition(-pir_row, 32)[:32].astype(np.int32)
            sel = np.unique(np.concatenate([vs_emp, sel_g]))
            c_sel = np.zeros(sel.size, dtype=np.float64)
            c_sel[np.searchsorted(sel, vs_emp)] = cs_emp
            p_emp = (c_sel + alpha2 * pir_row[sel]) / (rt + alpha2)
            e_cusp2[bi, sel] = np.clip(np.log(np.maximum(p_emp, 1e-12) / np.maximum(pir_row[sel], 1e-12)), -3.5, 7.5)

        lg_uv2 = lg_ir1 + 0.95 * e_cusp2
        p_uv2 = _probs_cal_floor(lg_uv2, 0.90, 0.005, p_bg)

        # Exact Split-UV/IR 3-Step Holonomy Cusps (strictly relative to p_uv2 — zero double-counting of 2-step!)
        e_cusp3 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        alpha3 = 10.0
        for bi in range(eval_len):
            w1, w2, w3 = int(h_c[bi, 0]), int(h_c[bi, 1]), int(h_c[bi, 2])
            if not (0 <= w1 < VOCAB_SIZE and w1 != EOS_ID and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID and 0 <= w3 < VOCAB_SIZE and w3 != EOS_ID):
                continue
            item3 = cusps_3step.get(w3 * v_sq + w2 * v_base + w1)
            if item3 is None:
                continue
            vs_emp, cs_emp, rt = item3
            p2_row = p_uv2[bi]
            sel_g = np.argpartition(-p2_row, 16)[:16].astype(np.int32)
            sel = np.unique(np.concatenate([vs_emp, sel_g]))
            c_sel = np.zeros(sel.size, dtype=np.float64)
            c_sel[np.searchsorted(sel, vs_emp)] = cs_emp
            p_emp = (c_sel + alpha3 * p2_row[sel]) / (rt + alpha3)
            e_cusp3[bi, sel] = np.clip(np.log(np.maximum(p_emp, 1e-12) / np.maximum(p2_row[sel], 1e-12)), -2.5, 6.5)

        lg_uv3 = lg_uv2 + 0.85 * e_cusp3

        p_0 = _probs_cal_floor(lg_0_cont, 0.92, 0.005, p_bg)
        p_c1 = _probs_cal_floor(lg_0_ctrl, 0.92, 0.005, p_bg)
        p_1 = _probs_cal_floor(lg_uv2, 0.90, 0.006, p_bg)
        p_2 = _probs_cal_floor(lg_uv3, 0.90, 0.006, p_bg)

        h_loc = -np.sum(p_2 * np.log(np.maximum(p_2, 1e-30)), axis=1)
        g_h = np.clip((h_loc - 1.5) / 5.0, 0.0, 1.0)
        b_sc = (0.55 + 0.45 * g_h)[:, None] * sal_v[None, :]
        a_u = (0.095 * g_h)[:, None]

        def _build_quantum_doc(
            bd_lin: dict, m1l: np.ndarray, m2l: np.ndarray,
            bd_iso: dict, p1i: np.ndarray, c1i: np.ndarray,
            p2i: np.ndarray, c2i: np.ndarray, p3i: np.ndarray, c3i: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            bp1, bp2, bp4 = _blend(bd_lin, 1), _blend(bd_lin, 2), _blend(bd_lin, 4)
            e_born = b_sc * (0.56 * np.log1p(bp1 * 240.0) + 0.24 * np.log1p(bp2 * 3000.0))
            q_cap_l = bp4 * bp4
            q_cap_l /= np.maximum(np.sum(q_cap_l, axis=1, keepdims=True), 1e-30)

            d1l = (m1l @ psi_sem_T).astype(np.float64)
            d2l = (m2l @ psi_sem_T).astype(np.float64)
            e_ml = (
                0.70 * np.clip(d1l, 0.0, 1.6) + 2.10 * np.square(np.maximum(d1l - 0.20, 0.0))
                + 0.90 * np.clip(d2l, 0.0, 1.6) + 1.90 * np.square(np.maximum(d2l - 0.20, 0.0))
            )

            # Fixed-memory p=2 Tensor-Sketch Schur e-flat + m-flat Born readouts
            s1i = np.maximum((p1i @ psi_iso_T).astype(np.float64), 0.0)
            s2i = np.maximum((p2i @ psi_iso_T).astype(np.float64), 0.0)
            s3i = np.maximum((p3i @ psi_iso_T).astype(np.float64), 0.0)
            e_ts = (
                (c1i[:, None] * 4.2) * np.square(np.maximum(s1i - 0.16, 0.0))
                + (c2i[:, None] * 6.2) * np.square(np.maximum(s2i - 0.16, 0.0))
                + (c3i[:, None] * 7.2) * np.square(np.maximum(s3i - 0.16, 0.0))
            )

            bi1, bi2, bi4 = _blend(bd_iso, 1), _blend(bd_iso, 2), _blend(bd_iso, 4)
            e_born_i = b_sc * (0.56 * np.log1p(bi1 * 240.0) + 0.24 * np.log1p(bi2 * 3000.0))
            q_cap_i = bi4 * bi4
            q_cap_i /= np.maximum(np.sum(q_cap_i, axis=1, keepdims=True), 1e-30)

            q_m1 = _bipartite_born_dist(p1i, psi_iso_T, beta_read=18.0)
            q_m2 = _bipartite_born_dist(p2i, psi_iso_T, beta_read=20.0)
            q_m3 = _bipartite_born_dist(p3i, psi_iso_T, beta_read=22.0)

            # Arm 3: Linear M512 Zero-Ring
            p_lin_e = _probs_cal_floor(lg_uv3 + e_born + e_ml, 0.88, 0.006, p_bg)
            p_lin_0r = (1.0 - a_u) * p_lin_e + a_u * q_cap_l

            # Arm 4: p=2 Tensor-Sketch ISO Zero-Ring ONLY
            p_ts_e = _probs_cal_floor(lg_uv3 + e_born_i + e_ts, 0.88, 0.006, p_bg)
            a1v = np.clip(0.24 * c1i, 0.0, 0.24)[:, None]
            a2v = np.clip(0.32 * c2i, 0.0, 0.32)[:, None]
            a3v = np.clip(0.34 * c3i, 0.0, 0.34)[:, None]
            keep_ts = (1.0 - a_u) * (1.0 - a1v) * (1.0 - a2v) * (1.0 - a3v)
            atot_ts = np.minimum(1.0 - keep_ts, 0.70)
            sc_ts = atot_ts / np.maximum(a_u + a1v + a2v + a3v, 1e-12)
            p_ts_0r = (1.0 - atot_ts) * p_ts_e + (a_u * sc_ts) * q_cap_i + (a1v * sc_ts) * q_m1 + (a2v * sc_ts) * q_m2 + (a3v * sc_ts) * q_m3

            # Arm 5: GRAND Zero-Ring (Linear Whitened M512 + Fixed p=2 Tensor-Sketch Schur!)
            p_grand_e = _probs_cal_floor(lg_uv3 + 0.55 * e_born + 0.45 * e_born_i + 0.70 * e_ml + 0.75 * e_ts, 0.87, 0.006, p_bg)
            a1g = np.clip(0.22 * c1i, 0.0, 0.22)[:, None]
            a2g = np.clip(0.30 * c2i, 0.0, 0.30)[:, None]
            a3g = np.clip(0.32 * c3i, 0.0, 0.32)[:, None]
            keep_g = (1.0 - a_u) * (1.0 - a1g) * (1.0 - a2g) * (1.0 - a3g)
            atot_g = np.minimum(1.0 - keep_g, 0.70)
            sc_g = atot_g / np.maximum(a_u + a1g + a2g + a3g, 1e-12)
            q_cap_mix = 0.5 * q_cap_l + 0.5 * q_cap_i
            p_grand_0r = (1.0 - atot_g) * p_grand_e + (a_u * sc_g) * q_cap_mix + (a1g * sc_g) * q_m1 + (a2g * sc_g) * q_m2 + (a3g * sc_g) * q_m3

            return p_lin_0r, p_ts_0r, p_grand_0r, p_grand_e, q_cap_mix

        p_3, p_4, p_5, p_5_e, q_cap_m = _build_quantum_doc(
            b512_lin, m1_lin, m2_lin, b512_iso, pr1, cf1, pr2, cf2, pr3, cf3
        )
        _, _, p_c2, p_c2_e, q_cap_c2 = _build_quantum_doc(
            sb_lin, sm1_l, sm2_l, sb_iso, spr1, scf1, spr2, scf2, spr3, scf3
        )

        # Arms 6 & 7: Mobius Schur Multipole Ring (SEM vs ISO S^{511}) on top of Grand Fixed Base!
        p_6, _ = _apply_mobius_schur_multipole_ring(p_5_e, q_cap_m, g_h, h_c, ext, warm, eval_len, psi_sem, max_order=4)
        p_7, _ = _apply_mobius_schur_multipole_ring(p_5_e, q_cap_m, g_h, h_c, ext, warm, eval_len, psi_iso, max_order=4)
        p_c3, _ = _apply_mobius_schur_multipole_ring(p_c2_e, q_cap_c2, g_h, h_c, shuf_ext, shuf_warm, eval_len, psi_iso, max_order=4)

        prev_doc = (b512_lin, m1_lin, m2_lin, b512_iso, pr1, cf1, pr2, cf2, pr3, cf3, ext, warm)

        sl = slice(ci * eval_len, (ci + 1) * eval_len)
        vm[sl] = v_c
        rows_b = np.arange(eval_len)
        pack = {
            "0_PureCont_100pct_IR_ClassGL_HubRoute": p_0,
            "1_CF_Local_UV_1and2step_Cusps": p_1,
            "2_CF_Local_UV_1to3step_Cusps": p_2,
            "3_ZeroRing_Fixed_LinearM512_ONLY": p_3,
            "4_ZeroRing_Fixed_p2_TensorSketch_ISO_ONLY": p_4,
            "5_ZeroRing_GRAND_Fixed_LinearM512_PLUS_p2_TensorSketch": p_5,
            "6_FULL_Mobius_Schur_SEM_Ring": p_6,
            "7_FULL_GRAND_Mobius_Schur_ISO_Ring_SUB60": p_7,
            "C1_ctrl_perm_IR_Gauge_Hub_in_arm0": p_c1,
            "C2_ctrl_cross_article_doc_in_arm5_ZeroRing": p_c2,
            "C3_ctrl_cross_article_doc_in_arm7_FULL": p_c3,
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
                f"CF3={math.exp(float(np.mean(nll['2_CF_Local_UV_1to3step_Cusps'][: (ci+1)*eval_len][cur_vm]))):.1f}  "
                f"ZeroRingGrand={math.exp(float(np.mean(nll['5_ZeroRing_GRAND_Fixed_LinearM512_PLUS_p2_TensorSketch'][: (ci+1)*eval_len][cur_vm]))):.1f}  "
                f"FullGrand={math.exp(float(np.mean(nll['7_FULL_GRAND_Mobius_Schur_ISO_Ring_SUB60'][: (ci+1)*eval_len][cur_vm]))):.1f}",
                flush=True,
            )

    n_vm = int(np.sum(vm))
    base_d4 = 5.503378700745211  # EXP-01 Dualistic 4-Lag (245.52 PPL)
    print("\n" + "=" * 112)
    print(f"EXP-09 GRAND PURE-PHYSICS FUSION RESULTS ({n_vm} valid tok; 0 NNs, 0 SGD, 0 MKN-4, 0 Archive)")
    print("=" * 112)
    print(f"  {'Arm':<56s} | {'NLL':>7s} {'PPL':>7s} {'vs245':>7s} {'Top1%':>6s} {'Top5%':>6s}")
    print("  " + "-" * 98)
    arms_out = {}
    for a in arms:
        m = float(np.mean(nll[a][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        t5 = 100.0 * float(top5[a]) / float(n_vm)
        print(f"  {a:<56s} | {m:7.4f} {p:7.2f} {m-base_d4:+7.4f} {t1:5.1f}% {t5:5.1f}%")
        arms_out[a] = {"nll": m, "ppl": p, "delta_vs_dual4": m - base_d4, "top1_pct": t1, "top5_pct": t5}

    out_json = Path(__file__).resolve().parent / "exp09_grand_fusion_sub60_pure_physics.json"
    out_json.write_text(
        json.dumps({"n_valid": n_vm, "elapsed_s": time.perf_counter() - t0, "arms": arms_out}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved EXP-09 JSON -> {out_json} (elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
