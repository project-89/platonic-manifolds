"""
EXP-08B (Track B — Closing the `+0.338` Nat Local Order-2->3 Non-Abelian Gap):
  1. **100% IR Vocabulary Gauge Coverage (`Class-GL(128)` across `K_g = 128` spectral
     syntactic classes):** Covers ALL `38.8%` of non-top-512 content & BPE pivots that
     had ZERO `GL(256)` transport in EXP-06C (`+0.1502` global nats in EXP-07!).
  2. **Exact Full-Rank Gauge-to-Hub Routing Projection (`R^128 -> R^512`):** Directly
     predicts the 512 grammatical hubs & punctuation targets (`42.7%` of all text,
     `+0.135` global nats in EXP-07!) from continuous `x_{t-2}` with ZERO output
     compression, solved in closed form via ridge linear algebra on `WT-103 data/0`.
  3. **Renormalized Split-UV/IR 2-Step Holonomy Cusp Residual `Delta_2(w_{t-2}, w_{t-1}; v)`:**
     Applies the exact Empirical-Bayes `e`-flat log-ratio residual ONLY on sparse high-
     curvature 2-step holonomy spikes (`c >= 2`, top-64 edges per `(u, g)`) where smooth
     rank-256 IR transport saturates (`' World War -> II'`, `' one of -> the'`, `' arm -> construction'`).

Strictly reports BOTH:
  - **Pure IR Continuous Upgrades (ZERO 2-step UV cusps!)**, AND
  - **Full Renormalized IR + UV Bundle**, stacked cleanly with Track A's Zero-Tax Born,
    Soft Floor, and Mobius Schur Multipoles + strict negative controls!

Zero NNs, zero SGD, zero `MKN-4`, zero corpus archive, zero `scipy`, zero `torch`,
zero hardcoded host paths. Strictly `WT-103 data/0` -> `WT-103 data/1` (`4,880` valid tok;
sealed `data/2` untouched!).
"""
from __future__ import annotations

import json
import math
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
    _load_id_to_token,
    _load_wt103_split,
    _locate_paths,
    _solve_bilin,
    _unit_rows,
    _whiten_sph,
)
from exp06b_sub100_exact_split_uv_ir_fusion import _extract_exact_split_uv_ir_cliques
from exp06c_sub100_schur_multipole_renyi_purity import _compute_born512_and_dual_m512_chunk
from exp07_sub90_residual_bit_budget_autopsy import _load_or_fit_base_ops
from exp08a_zero_tax_born_floor_mobius_schur import (
    _apply_mobius_schur_multipole_ring,
    _probs_cal_floor,
)

K_CLASS_GAUGE: int = 128
CLS_DIM: int = 128
N_HUB_TGT: int = 512


def _fit_class_gauge_and_hub_routing(
    train_tokens: np.ndarray,
    atlas: dict[str, np.ndarray],
    p1: np.ndarray,
    gauge_ids: np.ndarray,
    frames: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Single streaming pass over `WT-103 data/0` (119M tokens) fitting TWO pure-continuous
    IR non-Abelian operators in closed form:
      1. `Class-GL(128)` (`K_g = 128` spectral classes covering ALL 50,257 pivots,
         specifically illuminating the 38.8% non-top-512 content & BPE pivots!);
      2. Full-Rank `Gauge-to-Hub` closed-form ridge operators `W_hub[g] in R^{128 x 512}`
         mapping continuous `x_{t-2}` directly to the exact excess probability over the
         Top-512 grammatical hubs & punctuation targets (ZERO output rank compression!).
    """
    t0 = time.perf_counter()
    # Build K_g = 128 spectral classes covering all 50,257 words
    x_cls_raw = _unit_rows(
        np.concatenate(
            [
                _unit_rows(atlas["u1_pmi"][:, :128].astype(np.float64)),
                _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64)),
                0.7 * _unit_rows(atlas["u1_fr"][:, :64].astype(np.float64)),
                0.7 * _unit_rows(atlas["w1_fr"][:, :64].astype(np.float64)),
            ],
            axis=1,
        )
    )
    freq_ids = np.where(p1 * 119e6 >= 25.0)[0]
    centers = np.zeros((K_CLASS_GAUGE, x_cls_raw.shape[1]), dtype=np.float64)
    centers[0] = x_cls_raw[int(freq_ids[int(np.argmax(p1[freq_ids]))])]
    max_sim = x_cls_raw[freq_ids] @ centers[0]
    for k in range(1, K_CLASS_GAUGE):
        nxt = int(freq_ids[int(np.argmin(max_sim))])
        centers[k] = x_cls_raw[nxt]
        max_sim = np.maximum(max_sim, x_cls_raw[freq_ids] @ centers[k])
    wts = np.log1p(p1[freq_ids] * 119e6)
    x_sub = x_cls_raw[freq_ids]
    for _ in range(8):
        assign = np.argmax(x_sub @ centers.T, axis=1)
        for k in range(K_CLASS_GAUGE):
            mk = assign == k
            if np.any(mk):
                cv = (x_sub[mk] * wts[mk, None]).sum(axis=0)
                cn = float(np.linalg.norm(cv))
                if cn > 1e-12:
                    centers[k] = cv / cn
    cid128 = np.argmax(x_cls_raw @ centers.T, axis=1).astype(np.int32)

    # Compact 128-D whitened left & right frames for Class-GL(128) and Hub-Routing
    w_temp = np.power(p1, 0.5)
    raw_in = np.concatenate(
        [
            _unit_rows(atlas["u1_fr"][:, :128].astype(np.float64)),
            _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64)),
            _unit_rows(atlas["u1_pmi"][:, :128].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    x_c128 = _whiten_sph(raw_in, w_temp, CLS_DIM, scale_sqrt_d=True)
    y_c128 = _whiten_sph(
        np.concatenate(
            [
                _unit_rows(atlas["w1_pmi"][:, :192].astype(np.float64)),
                0.55 * _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64)),
            ],
            axis=1,
        ),
        w_temp,
        CLS_DIM,
        scale_sqrt_d=True,
    )

    # Top-512 hub target LUT
    p1_ne = p1.copy()
    p1_ne[EOS_ID] = -1.0
    hub_ids = np.argsort(-p1_ne)[:N_HUB_TGT].astype(np.int32)
    lut_hub = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_hub[hub_ids] = np.arange(N_HUB_TGT, dtype=np.int32)

    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(N_GAUGE, dtype=np.int32)

    inv_w = np.clip(np.power(np.maximum(p1, 1e-12), -0.25), 0.1, 40.0).astype(np.float64)
    inv_w /= float(np.sum(p1 * inv_w))

    # Accumulators for Class-GL(128) (only on NON-top-512 pivots so it's 100% dedicated to uncovered pivots!)
    acc_cg = {
        "n": np.zeros(K_CLASS_GAUGE, dtype=np.float64),
        "sl": np.zeros((K_CLASS_GAUGE, CLS_DIM), dtype=np.float64),
        "sr": np.zeros((K_CLASS_GAUGE, CLS_DIM), dtype=np.float64),
        "ll": np.zeros((K_CLASS_GAUGE, CLS_DIM, CLS_DIM), dtype=np.float64),
        "rr": np.zeros((K_CLASS_GAUGE, CLS_DIM, CLS_DIM), dtype=np.float64),
        "lr": np.zeros((K_CLASS_GAUGE, CLS_DIM, CLS_DIM), dtype=np.float64),
    }

    # Accumulators for Full-Rank Hub-Routing Head (both top-512 gauge pivots AND 128 non-gauge class pivots!)
    n_piv_tot = N_GAUGE + K_CLASS_GAUGE  # 0..511 = exact gauge token, 512..639 = non-gauge class
    hub_n = np.zeros(n_piv_tot, dtype=np.float64)
    hub_sx = np.zeros((n_piv_tot, CLS_DIM), dtype=np.float64)
    hub_xx = np.zeros((n_piv_tot, CLS_DIM, CLS_DIM), dtype=np.float64)
    hub_cnt = np.zeros((n_piv_tot, N_HUB_TGT), dtype=np.float64)
    hub_xy = np.zeros((n_piv_tot, CLS_DIM, N_HUB_TGT), dtype=np.float64)

    n_tr = int(train_tokens.size)
    chunk_sz = 10_000_000
    for st in range(1, n_tr - 1, chunk_sz):
        ed = min(st + chunk_sz, n_tr - 1)
        t_cur = train_tokens[st:ed]
        t_m1 = train_tokens[st - 1 : ed - 1]
        t_p1 = train_tokens[st + 1 : ed + 1]
        v_all = (t_cur != EOS_ID) & (t_m1 != EOS_ID) & (t_p1 != EOS_ID) & (t_cur < VOCAB_SIZE) & (t_m1 < VOCAB_SIZE) & (t_p1 < VOCAB_SIZE)
        if not bool(np.any(v_all)):
            continue
        tc, tm1, tp1 = t_cur[v_all], t_m1[v_all], t_p1[v_all]
        gi = lut_g[tc]
        ci = cid128[tc]
        piv = np.where(gi >= 0, gi, N_GAUGE + ci)
        hi = lut_hub[tp1]

        # 1. Class-GL(128) on uncovered non-gauge pivots (`gi < 0`)
        m_ng = gi < 0
        if bool(np.any(m_ng)):
            c_ng, u_ng, v_ng = ci[m_ng], tm1[m_ng], tp1[m_ng]
            ord_c = np.argsort(c_ng, kind="mergesort")
            cs, us, vs = c_ng[ord_c], u_ng[ord_c], v_ng[ord_c]
            bc = np.searchsorted(cs, np.arange(K_CLASS_GAUGE + 1, dtype=np.int32))
            for k in range(K_CLASS_GAUGE):
                p0, p1_b = int(bc[k]), int(bc[k + 1])
                if p1_b <= p0:
                    continue
                uk, vk = us[p0:p1_b], vs[p0:p1_b]
                wk = inv_w[uk] * inv_w[vk]
                swk = np.sqrt(wk)[:, None]
                xl, yr = x_c128[uk], y_c128[vk]
                xlw, yrw = xl * swk, yr * swk
                acc_cg["n"][k] += float(wk.sum(dtype=np.float64))
                acc_cg["sl"][k] += (xl * wk[:, None]).sum(axis=0, dtype=np.float64)
                acc_cg["sr"][k] += (yr * wk[:, None]).sum(axis=0, dtype=np.float64)
                acc_cg["ll"][k] += (xlw.T @ xlw).astype(np.float64)
                acc_cg["rr"][k] += (yrw.T @ yrw).astype(np.float64)
                acc_cg["lr"][k] += (xlw.T @ yrw).astype(np.float64)

        # 2. Full-Rank Gauge-to-Hub Routing (`X^T X` & `X^T Y_onehot` across all 640 pivots!)
        ord_p = np.argsort(piv, kind="mergesort")
        ps, us_p, hs_p = piv[ord_p], tm1[ord_p], hi[ord_p]
        bp = np.searchsorted(ps, np.arange(n_piv_tot + 1, dtype=np.int32))
        for k in range(n_piv_tot):
            p0, p1_b = int(bp[k]), int(bp[k + 1])
            if p1_b <= p0:
                continue
            uk = us_p[p0:p1_b]
            hk = hs_p[p0:p1_b]
            xk = x_c128[uk]
            hub_n[k] += float(p1_b - p0)
            hub_sx[k] += xk.sum(axis=0, dtype=np.float64)
            hub_xx[k] += (xk.T @ xk).astype(np.float64)
            mh = hk >= 0
            if bool(np.any(mh)):
                h_hit = hk[mh]
                x_hit = xk[mh]
                hub_cnt[k] += np.bincount(h_hit, minlength=N_HUB_TGT).astype(np.float64)
                # Vectorized group sum into hub_xy[k, :, h]
                ord_h = np.argsort(h_hit, kind="mergesort")
                h_s = h_hit[ord_h]
                x_s = x_hit[ord_h]
                uh, start_h = np.unique(h_s, return_index=True)
                summed = np.add.reduceat(x_s, start_h, axis=0)
                hub_xy[k, :, uh] += summed

        print(f"  [EXP-08B IR Class-GL + Hub-Route Scan] {ed/1e6:5.1f}M / {n_tr/1e6:.1f}M ({time.perf_counter()-t0:.1f}s)", flush=True)

    ops_cg = _solve_bilin(acc_cg, ridge=0.40, eig_floor=0.25)

    # Solve exact closed-form ridge linear excess-probability operators W_hub[k] in R^{128 x 512}:
    # Predicts exact excess ratio (P(h | w2, piv) - P(h | piv)) / (P(h | piv) + eps) -> log-odds!
    w_hub = np.zeros((n_piv_tot, CLS_DIM, N_HUB_TGT), dtype=np.float32)
    mu_xhub = np.zeros((n_piv_tot, CLS_DIM), dtype=np.float32)
    p_hub_base = np.zeros((n_piv_tot, N_HUB_TGT), dtype=np.float32)
    eye_c = np.eye(CLS_DIM, dtype=np.float64)
    for k in range(n_piv_tot):
        nk = max(float(hub_n[k]), 1.0)
        mx = hub_sx[k] / nk
        py = (hub_cnt[k] + 0.5 * p1[hub_ids]) / (nk + 0.5)
        cx = hub_xx[k] / nk - np.outer(mx, mx)
        cx = 0.5 * (cx + cx.T)
        cxy = hub_xy[k] / nk - np.outer(mx, py)
        tr_c = max(float(np.trace(cx)) / CLS_DIM, 1e-6)
        reg = (0.35 + 220.0 / math.sqrt(nk)) * tr_c
        ev, q = np.linalg.eigh(cx + reg * eye_c)
        inv_cx = (q * (1.0 / np.maximum(ev, 0.25 * tr_c))[None, :]) @ q.T
        # Linear ridge estimate of relative excess density delta_p(h|x)/p(h) (exact chi^2 / Fisher-Rao!)
        w_k = inv_cx @ (cxy / np.maximum(py[None, :], 1e-5))
        mu_xhub[k] = mx.astype(np.float32)
        p_hub_base[k] = py.astype(np.float32)
        w_hub[k] = np.clip(w_k, -25.0, 25.0).astype(np.float32)

    print(f"  [EXP-08B] Solved Class-GL(128)x128 + Full-Rank Hub-Routing(128->512)x640 in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "cid128": cid128,
        "x_c128": x_c128,
        "y_c128": y_c128,
        "hub_ids": hub_ids,
        "cg_mu_l": ops_cg["mu_l"],
        "cg_mu_r": ops_cg["mu_r"],
        "cg_a": ops_cg["a_bilin"],
        "mu_xhub": mu_xhub,
        "w_hub": w_hub,
    }


def _extract_uv_2step_holonomy_cusps(
    train_tokens: np.ndarray,
    val_pairs: np.ndarray,
    *,
    top_k_emp: int = 64,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """
    Extracts exact sparse 2-step holonomy edge counts `(w_{t-2}, w_{t-1}) -> (top_k_v, c_v, row_tot)`
    strictly on `WT-103 data/0` for the unique 2-step validation paths `(u, g)`.
    Used to compute the exact Split-UV/IR curvature cusp residual relative to our smooth IR manifold
    `p_ir(v | u, g)` (ZERO brute-force backoff — strictly an `e`-flat log-ratio correction where
    smooth rank-256 IR transport saturates!).
    """
    t0 = time.perf_counter()
    v_base = int(VOCAB_SIZE)
    keys_q = val_pairs[:, 0].astype(np.int64) * v_base + val_pairs[:, 1].astype(np.int64)
    uk = np.unique(keys_q)
    n_u = int(uk.size)
    u_w1 = (uk % v_base).astype(np.int32)
    lut_w1 = np.zeros(v_base, dtype=bool)
    lut_w1[u_w1] = True

    row_tot = np.zeros(n_u, dtype=np.float64)
    edge_dicts: list[dict[int, int]] = [{} for _ in range(n_u)]

    n_tr = int(train_tokens.size)
    for st in range(1, n_tr - 1, 12_000_000):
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
        pos2 = pos1[m2]
        if pos2.size == 0:
            continue
        k_tr = x2[m2].astype(np.int64) * v_base + x1[pos2].astype(np.int64)
        idx = np.searchsorted(uk, k_tr)
        hit = (idx < n_u) & (uk[np.minimum(idx, n_u - 1)] == k_tr)
        if not bool(np.any(hit)):
            continue
        ih = idx[hit]
        th = xt[pos2[hit]].astype(np.int64)
        row_tot += np.bincount(ih, minlength=n_u).astype(np.float64)
        # Compact vectorized aggregation per chunk via np.unique on (ih, th)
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

    print(f"  [UV 2-Step Holonomy Cusps] Extracted {len(cusps)}/{n_u} active 2-step cusps in {time.perf_counter()-t0:.1f}s", flush=True)
    return cusps


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-08B (Track B): Loading WT-103 data/0, data/1 (VAL ONLY), and deterministic operators...", flush=True)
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

    # 1. Fit Track B's 100% IR Class-GL(128) + Full-Rank Hub-Routing Projection
    ir_ops = _fit_class_gauge_and_hub_routing(wt_train, atlas, p1, gauge_ids, frames)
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
    val_l1, val_l2, val_l3, val_pairs_list = [], [], [], []
    for ci in range(n_chunks):
        st = ci * stride_v + 16
        l1 = wt_val[st - 1 : st + eval_len - 1]
        l2 = wt_val[st - 2 : st + eval_len - 2]
        l3 = wt_val[st - 3 : st + eval_len - 3]
        val_l1.append(l1)
        val_l2.append(l2)
        val_l3.append(l3)
        ok_p = (l1 >= 0) & (l1 < VOCAB_SIZE) & (l1 != EOS_ID) & (l2 >= 0) & (l2 < VOCAB_SIZE) & (l2 != EOS_ID)
        if bool(np.any(ok_p)):
            val_pairs_list.append(np.stack([l2[ok_p], l1[ok_p]], axis=1))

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

    # 2. Extract sparse UV 2-step holonomy cusps `(w_{t-2}, w_{t-1}) -> (vs, cs, rt)`
    cusps_2step = _extract_uv_2step_holonomy_cusps(wt_train, np.concatenate(val_pairs_list, axis=0), top_k_emp=64)

    xm_f, xe_f, ec_f = frames["x_in_m"], frames["x_in_e"], frames["e_chain"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)
    psi512 = frames["psi_doc512"]
    psi512_T = np.ascontiguousarray(psi512.T, dtype=np.float32)
    doc_lams = (0.88, 0.965, 0.995)

    # Permuted Class-GL(128) & Hub-Routing derangement for C1 negative control!
    rng_c = np.random.default_rng(80002)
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
        "0_base_pure_cont_exp06c",
        "1_pure_cont_PLUS_ClassGL128_AND_HubRoute",
        "2_CF_local_IR_ONLY_no_2step_cusps",
        "3_CF_local_IR_PLUS_UV_2step_cusps",
        "4_ZeroRing_IR_ONLY_Born_M512",
        "5_ZeroRing_IR_PLUS_UV_2step_cusps",
        "6_FULL_IR_ONLY_Mobius_Schur_Ring",
        "7_FULL_IR_PLUS_UV_2step_Mobius_Ring",
        "C1_ctrl_perm_ClassGL_and_HubRoute_in_arm1",
        "C2_ctrl_cross_article_doc_in_arm7",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}
    top5 = {a: 0 for a in arms}
    vm = np.ones(n_q, dtype=bool)
    prev_pack = None

    def _blend(bd: dict[tuple[int, int], np.ndarray], p_pow: int) -> np.ndarray:
        return (
            0.25 * bd[(0, p_pow)].astype(np.float64)
            + 0.35 * bd[(1, p_pow)].astype(np.float64)
            + 0.40 * bd[(2, p_pow)].astype(np.float64)
        )

    print("Evaluating EXP-08B (Track B: 100% IR Class-GL + Hub-Routing + UV 2-Step Cusps) on 20 WT-103 data/1 chunks...", flush=True)
    for ci in range(n_chunks):
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        b512, m1_pred, m2_pred = _compute_born512_and_dual_m512_chunk(ext, warm, eval_len, psi512, sh_tok, doc_lams)
        if prev_pack is None:
            st_alt = 10 * stride_v + 16
            w_alt = min(warm_len, st_alt)
            ext_alt = wt_val[st_alt - w_alt : st_alt + eval_len]
            sb512, sm1, sm2 = _compute_born512_and_dual_m512_chunk(ext_alt, w_alt, eval_len, psi512, sh_tok, doc_lams)
            shuf_pack = (sb512, sm1, sm2, ext_alt, w_alt)
        else:
            shuf_pack = prev_pack
        shuf_b512, shuf_m1, shuf_m2, shuf_ext, shuf_warm = shuf_pack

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
        q_cg = np.zeros((eval_len, CLS_DIM), dtype=np.float32)
        c_cg = np.zeros(eval_len, dtype=np.float32)
        q_cg_p = np.zeros((eval_len, CLS_DIM), dtype=np.float32)
        c_cg_p = np.zeros(eval_len, dtype=np.float32)
        d_hub = np.zeros((eval_len, N_HUB_TGT), dtype=np.float64)
        d_hub_p = np.zeros((eval_len, N_HUB_TGT), dtype=np.float64)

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
                q_cg_p[bi], c_cg_p[bi] = vcgp, float(vcgp @ cg_mur[ckp])
                piv_id = N_GAUGE + ck

            # Full-Rank Gauge-to-Hub excess ratio -> log(max(1 + excess, 0.15))
            ex_h = ((x_c128[w2] - mu_xhub[piv_id]) @ w_hub[piv_id]).astype(np.float64)
            d_hub[bi] = np.log(np.clip(1.0 + 0.55 * ex_h, 0.18, 6.0))
            piv_p = int(perm_piv[piv_id])
            ex_hp = ((x_c128[w2] - mu_xhub[piv_p]) @ w_hub[piv_p]).astype(np.float64)
            d_hub_p[bi] = np.log(np.clip(1.0 + 0.55 * ex_hp, 0.18, 6.0))

        d_m = np.clip((q_m @ yfr_T).astype(np.float64) - c_m[:, None], -4.0, 20.0)
        d_e = np.clip((q_e @ ypmi_T).astype(np.float64) - c_e[:, None], -4.5, 4.5)
        d_ch = np.clip((q_ch @ ec_T).astype(np.float64) - c_ch[:, None], -4.0, 4.0)
        d_cg = np.clip((q_cg @ yc128_T).astype(np.float64) - c_cg[:, None], -4.0, 4.0)
        d_cg_p = np.clip((q_cg_p @ yc128_T).astype(np.float64) - c_cg_p[:, None], -4.0, 4.0)

        e_hub = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_hub[:, hub_ids] = 0.65 * d_hub
        e_hub_p = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        e_hub_p[:, hub_ids] = 0.65 * d_hub_p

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
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, LOCKED_FR_FLOOR), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_e + 0.28 * d_ch + e_gauss
        )
        lg_1_cont = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, 0.008), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_e + 0.28 * d_ch + e_gauss
            + 0.36 * d_cg + e_hub
        )
        lg_1_ctrl = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, 0.008), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_e + 0.28 * d_ch + e_gauss
            + 0.36 * d_cg_p + e_hub_p
        )

        # L1+L2+L3 Split-UV/IR 1-step cliques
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

        lg_2_ir = lg_1_cont + e_clq
        # Normalized smooth IR probability p_ir(v | w2, w1) for exact Split-UV/IR 2-step cusp residual!
        p_ir_base = _probs_cal_floor(lg_2_ir, 0.90, 0.005, p_bg)

        # Exact Split-UV/IR 2-Step Holonomy Cusp Residual:
        #   delta_2(u, g; v) = log((c(u, g, v) + alpha2 * p_ir(v)) / ((rt + alpha2) * p_ir(v)))
        # ONLY on sparse high-curvature spikes (c >= 2) + top-32 IR peaks to cure false positives!
        e_cusp2 = np.zeros((eval_len, VOCAB_SIZE), dtype=np.float64)
        alpha2 = 8.0
        for bi in range(eval_len):
            w1, w2 = int(h_c[bi, 0]), int(h_c[bi, 1])
            if not (0 <= w1 < VOCAB_SIZE and w1 != EOS_ID and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID):
                continue
            item = cusps_2step.get(w2 * VOCAB_SIZE + w1)
            if item is None:
                continue
            vs_emp, cs_emp, rt = item
            pir_row = p_ir_base[bi]
            # Also inspect top-32 IR peaks so spurious 2-step Gibbs peaks get damped cleanly!
            sel_g = np.argpartition(-pir_row, 32)[:32].astype(np.int32)
            sel = np.unique(np.concatenate([vs_emp, sel_g]))
            c_sel = np.zeros(sel.size, dtype=np.float64)
            pos_e = np.searchsorted(sel, vs_emp)
            c_sel[pos_e] = cs_emp
            p_emp = (c_sel + alpha2 * pir_row[sel]) / (rt + alpha2)
            d2 = np.log(np.maximum(p_emp, 1e-12) / np.maximum(pir_row[sel], 1e-12))
            e_cusp2[bi, sel] = np.clip(d2, -3.5, 7.5)

        lg_3_uv = lg_2_ir + 0.95 * e_cusp2

        # Calibrated probabilities (Track A hygiene: beta_loc=0.90, beta_doc=0.86, soft floor=0.006)
        p_0 = _probs_cal_floor(lg_0_cont, 1.0, 0.0, p_bg)
        p_1 = _probs_cal_floor(lg_1_cont, 0.92, 0.005, p_bg)
        p_c1 = _probs_cal_floor(lg_1_ctrl, 0.92, 0.005, p_bg)
        p_2 = _probs_cal_floor(lg_2_ir, 0.88, 0.006, p_bg)
        p_3 = _probs_cal_floor(lg_3_uv, 0.90, 0.006, p_bg)

        def _doc_stack(lg_loc: np.ndarray, p_loc: np.ndarray, bd: dict, m1p: np.ndarray, m2p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            h_l = -np.sum(p_loc * np.log(np.maximum(p_loc, 1e-30)), axis=1)
            gh = np.clip((h_l - 1.5) / 5.0, 0.0, 1.0)
            bsc = (0.55 + 0.45 * gh)[:, None] * sal_v[None, :]
            au = (0.105 * gh)[:, None]
            bp1, bp2, bp4 = _blend(bd, 1), _blend(bd, 2), _blend(bd, 4)
            eb = bsc * (0.58 * np.log1p(bp1 * 240.0) + 0.25 * np.log1p(bp2 * 3000.0))
            d1 = (m1p @ psi512_T).astype(np.float64)
            d2 = (m2p @ psi512_T).astype(np.float64)
            em = (
                0.75 * np.clip(d1, 0.0, 1.6) + 2.20 * np.square(np.maximum(d1 - 0.20, 0.0))
                + 0.95 * np.clip(d2, 0.0, 1.6) + 2.00 * np.square(np.maximum(d2 - 0.20, 0.0))
            )
            qc = bp4 * bp4
            qc /= np.maximum(np.sum(qc, axis=1, keepdims=True), 1e-30)
            pe = _probs_cal_floor(lg_loc + eb + em, 0.86, 0.006, p_bg)
            p_fix = (1.0 - au) * pe + au * qc
            return p_fix, pe, qc, gh

        p_4, p_4_e, q_4, g_4 = _doc_stack(lg_2_ir, p_2, b512, m1_pred, m2_pred)
        p_5, p_5_e, q_5, g_5 = _doc_stack(lg_3_uv, p_3, b512, m1_pred, m2_pred)
        _, p_c2_e, q_c2, g_c2 = _doc_stack(lg_3_uv, p_3, shuf_b512, shuf_m1, shuf_m2)

        p_6, _ = _apply_mobius_schur_multipole_ring(p_4_e, q_4, g_4, h_c, ext, warm, eval_len, psi512, max_order=4)
        p_7, _ = _apply_mobius_schur_multipole_ring(p_5_e, q_5, g_5, h_c, ext, warm, eval_len, psi512, max_order=4)
        p_c2, _ = _apply_mobius_schur_multipole_ring(p_c2_e, q_c2, g_c2, h_c, shuf_ext, shuf_warm, eval_len, psi512, max_order=4)

        prev_pack = (b512, m1_pred, m2_pred, ext, warm)

        sl = slice(ci * eval_len, (ci + 1) * eval_len)
        vm[sl] = v_c
        rows_b = np.arange(eval_len)
        pack = {
            "0_base_pure_cont_exp06c": p_0,
            "1_pure_cont_PLUS_ClassGL128_AND_HubRoute": p_1,
            "2_CF_local_IR_ONLY_no_2step_cusps": p_2,
            "3_CF_local_IR_PLUS_UV_2step_cusps": p_3,
            "4_ZeroRing_IR_ONLY_Born_M512": p_4,
            "5_ZeroRing_IR_PLUS_UV_2step_cusps": p_5,
            "6_FULL_IR_ONLY_Mobius_Schur_Ring": p_6,
            "7_FULL_IR_PLUS_UV_2step_Mobius_Ring": p_7,
            "C1_ctrl_perm_ClassGL_and_HubRoute_in_arm1": p_c1,
            "C2_ctrl_cross_article_doc_in_arm7": p_c2,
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

    n_vm = int(np.sum(vm))
    base_06c = 4.4844041200045135
    print("\n" + "=" * 108)
    print(f"EXP-08B (TRACK B) RESULTS: 100% IR CLASS-GL(128) + HUB-ROUTE + UV 2-STEP CUSPS ({n_vm} valid tok)")
    print("=" * 108)
    print(f"  {'Arm':<50s} | {'NLL':>7s} {'PPL':>7s} {'vs88.6':>7s} {'Top1%':>6s} {'Top5%':>6s}")
    print("  " + "-" * 94)
    arms_out = {}
    for a in arms:
        m = float(np.mean(nll[a][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        t5 = 100.0 * float(top5[a]) / float(n_vm)
        print(f"  {a:<50s} | {m:7.4f} {p:7.2f} {m-base_06c:+7.4f} {t1:5.1f}% {t5:5.1f}%")
        arms_out[a] = {"nll": m, "ppl": p, "delta_vs_exp06c": m - base_06c, "top1_pct": t1, "top5_pct": t5}

    out_json = Path(__file__).resolve().parent / "exp08b_ir_class_gauge_and_uv_holonomy_cusps.json"
    out_json.write_text(
        json.dumps({"n_valid": n_vm, "elapsed_s": time.perf_counter() - t0, "arms": arms_out}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved EXP-08B JSON -> {out_json} (elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
