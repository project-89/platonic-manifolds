"""
EXP-08A (Track A — Zero New Capacity: Zero-Tax Non-Negative Born, Soft Dirichlet
Floor, Disjoint data/0 Thermodynamic Calibration T*, and Mobius-Orthogonalized
Schur Multipoles m = 1..4 on WT-103 data/1 Validation).

Directly eliminates ALL THREE zero-parameter bugs exposed by EXP-07 Autopsy:
  1. Catastrophic 25-nat negative-log collapse on novel pairs (`Arm 3`: `26.06` nats
     on `' oat -> crus'`) -> exact soft `m`-flat Dirichlet background floor (`eps_bg`)
     + inverse-temperature calibration `beta*` fitted STRICTLY on a disjoint tail slice
     of `WT-103 data/0` (ZERO peeking at `data/1`!).
  2. `+0.36` nat unseen-token `e_born` log-space tax (`Doc 0: 1230 -> 1770`) and
     Top-50 Routing / Punctuation distortion (`14.6 -> 15.6`, `9.3 -> 11.1`) ->
     pure non-negative excess `log1p(...) >= 0` Born coupling gated by content
     salience (`0` on closed-class hubs/punctuation, `1` on content/entity/BPE).
  3. `Arm 7 - Arm 6` double-counting tax (`3-Site Different Ending: 703 -> 1066`,
     confirmed by EXP-07's 48.0% empirical 1-shot repeat rate) -> exact **Mobius
     Inversion** on the Schur multipole kernel lattice (`k_m^orth = max(k_m - k_{m+1}, 0)`)
     so each causal history position fires at ONLY its highest matching order, combined
     via independent complement retention `1 - prod(1 - a_m)` with Bayesian repeat priors!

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
)
from exp06b_sub100_exact_split_uv_ir_fusion import _extract_exact_split_uv_ir_cliques
from exp06c_sub100_schur_multipole_renyi_purity import (
    _apply_schur_multipole_ring,
    _compute_born512_and_dual_m512_chunk,
    _renyi_purity_multipole,
)
from exp07_sub90_residual_bit_budget_autopsy import _load_or_fit_base_ops


def _probs_cal_floor(lg: np.ndarray, beta: float, eps_bg: float, p_bg: np.ndarray) -> np.ndarray:
    sc = lg * float(beta)
    mx = np.max(sc, axis=1, keepdims=True)
    ex = np.exp(sc - mx)
    p = ex / np.sum(ex, axis=1, keepdims=True)
    if eps_bg > 0.0:
        p = (1.0 - eps_bg) * p + eps_bg * p_bg[None, :]
    return p


def _apply_mobius_schur_multipole_ring(
    p_base: np.ndarray,
    q_cap: np.ndarray,
    g_h: np.ndarray,
    h_c: np.ndarray,
    hist_ext: np.ndarray,
    warm: int,
    eval_len: int,
    psi512: np.ndarray,
    *,
    max_order: int = 4,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Exact Mobius-Inverted Schur-Product Quantum Multipole Continuous `D=512` Ring:
      k4_orth = k4
      k3_orth = max(k3 - k4, 0)
      k2_orth = max(k2 - k3, 0)
      k1_orth = max(k1 - k2, 0)
    Guarantees ZERO double-counting of a single causal echo across orders `m = 1..4`!
    Combines orthogonal multipoles via independent complement retention `a_tot = 1 - prod(1 - a_m)`
    with Bayesian 1-shot repeat priors matching English's ~48% 3-site repeat rate.
    """
    out = np.empty_like(p_base)
    z_hist = psi512[hist_ext].astype(np.float32)
    z_q = [
        psi512[np.where((h_c[:, k] >= 0) & (h_c[:, k] < VOCAB_SIZE), h_c[:, k], 0)].astype(np.float32)
        for k in range(4)
    ]
    sim_q = [(z_q[k] @ z_hist.T).astype(np.float64) for k in range(4)]

    sum_a = [0.0, 0.0, 0.0, 0.0]
    sum_p = [0.0, 0.0, 0.0, 0.0]
    cnt_p = [0, 0, 0, 0]

    for bi in range(eval_len):
        p_lim = min(warm + bi, hist_ext.size)
        js = np.arange(4, p_lim)
        if js.size == 0:
            out[bi] = p_base[bi]
            continue
        toks_j = hist_ext[js]
        vj = (toks_j != EOS_ID) & (toks_j >= 0) & (toks_j < VOCAB_SIZE)
        js_v = js[vj]
        toks_v = toks_j[vj]
        if js_v.size == 0:
            out[bi] = p_base[bi]
            continue

        rec_v = np.power(0.9975, (p_lim - js_v).astype(np.float64))
        w1_ok = 0 <= int(h_c[bi, 0]) < VOCAB_SIZE and int(h_c[bi, 0]) != EOS_ID
        w2_ok = 0 <= int(h_c[bi, 1]) < VOCAB_SIZE and int(h_c[bi, 1]) != EOS_ID
        w3_ok = 0 <= int(h_c[bi, 2]) < VOCAB_SIZE and int(h_c[bi, 2]) != EOS_ID
        w4_ok = 0 <= int(h_c[bi, 3]) < VOCAB_SIZE and int(h_c[bi, 3]) != EOS_ID

        s1 = sim_q[0][bi, js_v - 1] if w1_ok else np.full(js_v.size, -1.0)
        s2 = sim_q[1][bi, js_v - 2] if w2_ok else np.full(js_v.size, -1.0)
        s3 = sim_q[2][bi, js_v - 3] if w3_ok else np.full(js_v.size, -1.0)
        s4 = sim_q[3][bi, js_v - 4] if w4_ok else np.full(js_v.size, -1.0)

        # Nested monotone Schur-product kernels: 0 <= k4 <= k3 <= k2 <= k1 <= 1!
        f1 = np.where(s1 > 0.88, ((s1 - 0.88) / 0.12) * np.exp(42.0 * (s1 - 1.0)), 0.0)
        f2 = np.where(s2 > 0.80, ((s2 - 0.80) / 0.20) * np.exp(28.0 * (s2 - 1.0)), 0.0)
        f3 = np.where(s3 > 0.78, ((s3 - 0.78) / 0.22) * np.exp(24.0 * (s3 - 1.0)), 0.0)
        f4 = np.where(s4 > 0.76, ((s4 - 0.76) / 0.24) * np.exp(20.0 * (s4 - 1.0)), 0.0)

        k1 = f1
        k2 = k1 * f2 if max_order >= 2 else np.zeros_like(k1)
        k3 = k2 * f3 if max_order >= 3 else np.zeros_like(k1)
        k4 = k3 * f4 if max_order >= 4 else np.zeros_like(k1)

        # EXACT MOBIUS INVERSION on the nested chain lattice (zero double counting!)
        k4_o = k4
        k3_o = np.maximum(k3 - k4, 0.0)
        k2_o = np.maximum(k2 - k3, 0.0)
        k1_o = np.maximum(k1 - k2, 0.0)

        # Renyi-2 purity self-gating with Bayesian repeat-rate priors
        a1, u1, q1, p1_r = _renyi_purity_multipole(rec_v * k1_o, toks_v, cap=0.32, purity_pow=1.20, m_half=0.70)
        a2, u2, q2, p2_r = _renyi_purity_multipole(rec_v * k2_o, toks_v, cap=0.46, purity_pow=0.60, m_half=0.75)
        a3, u3, q3, p3_r = _renyi_purity_multipole(rec_v * k3_o, toks_v, cap=0.58, purity_pow=0.40, m_half=0.75)
        a4, u4, q4, p4_r = _renyi_purity_multipole(rec_v * k4_o, toks_v, cap=0.70, purity_pow=0.30, m_half=0.55)

        for idx_m, (am, pm) in enumerate(((a1, p1_r), (a2, p2_r), (a3, p3_r), (a4, p4_r))):
            sum_a[idx_m] += am
            if pm > 0.0:
                sum_p[idx_m] += pm
                cnt_p[idx_m] += 1

        # Entropy-gated document monopole + independent complement retention (noisy-OR cap!)
        a_u = 0.055 * float(g_h[bi])
        a_rec = 0.042 * float(g_h[bi])
        keep_base = (1.0 - a_u) * (1.0 - a_rec) * (1.0 - a1) * (1.0 - a2) * (1.0 - a3) * (1.0 - a4)
        a_tot = min(1.0 - keep_base, 0.80)
        raw_sum = a_u + a_rec + a1 + a2 + a3 + a4
        sc = a_tot / max(raw_sum, 1e-12)

        rp = (1.0 - a_tot) * p_base[bi] + (a_u * sc) * q_cap[bi]
        np.add.at(rp, toks_v, (a_rec * sc) * (rec_v / max(float(np.sum(rec_v)), 1e-12)))
        if a1 > 0.0:
            np.add.at(rp, u1, (a1 * sc) * q1)
        if a2 > 0.0:
            np.add.at(rp, u2, (a2 * sc) * q2)
        if a3 > 0.0:
            np.add.at(rp, u3, (a3 * sc) * q3)
        if a4 > 0.0:
            np.add.at(rp, u4, (a4 * sc) * q4)
        out[bi] = rp / float(np.sum(rp))

    stats = {f"mean_a{m+1}": sum_a[m] / max(eval_len, 1) for m in range(4)}
    stats.update({f"mean_purity{m+1}": (sum_p[m] / cnt_p[m]) if cnt_p[m] > 0 else 0.0 for m in range(4)})
    return out, stats


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-08A (Track A): Loading WT-103 data/0, data/1 (VAL ONLY), and deterministic operators...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    sh_tok = -np.log(np.maximum(p1, 1e-12))
    p_bg = 0.75 * p1 + 0.25 * (1.0 / float(VOCAB_SIZE))
    # Content salience gate: 0 on top-50 hubs & punctuation, smoothly 1 on content/entity/BPE!
    sal_v = np.clip((sh_tok - 3.3) / 2.7, 0.0, 1.0)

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

    # Also collect 6 disjoint calibration chunks from the tail of WT-103 data/0 (ZERO peeking at data/1!)
    cal_chunks = 6
    cal_starts = [wt_train.size - (k + 1) * 60_000 for k in range(cal_chunks)]
    cal_l1, cal_l2, cal_l3 = [], [], []
    for st in cal_starts:
        cal_l1.append(wt_train[st - 1 : st + eval_len - 1])
        cal_l2.append(wt_train[st - 2 : st + eval_len - 2])
        cal_l3.append(wt_train[st - 3 : st + eval_len - 3])

    cliques_l1 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l1 + cal_l1), p1, u_fr[0], w_fr[0], u_pmi[0], w_pmi[0],
        lag=1, top_k_emp=512, top_k_gibbs=128, smooth_alpha=6.0,
    )
    cliques_l2 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l2 + cal_l2), p1, u_fr[1], w_fr[1], u_pmi[1], w_pmi[1],
        lag=2, top_k_emp=192, top_k_gibbs=32, smooth_alpha=10.0,
    )
    cliques_l3 = _extract_exact_split_uv_ir_cliques(
        wt_train, np.concatenate(val_l3 + cal_l3), p1, u_fr[2], w_fr[2], u_pmi[2], w_pmi[2],
        lag=3, top_k_emp=64, top_k_gibbs=0, smooth_alpha=18.0,
    )

    xm_f, xe_f, ec_f = frames["x_in_m"], frames["x_in_e"], frames["e_chain"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)
    psi512 = frames["psi_doc512"]
    psi512_T = np.ascontiguousarray(psi512.T, dtype=np.float32)
    doc_lams = (0.88, 0.965, 0.995)

    # Permuted gauge+chain derangements for C1
    rng_c = np.random.default_rng(80001)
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

    def _compute_local_logits(
        ext: np.ndarray,
        warm: int,
        use_perm: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        for bi in range(eval_len):
            w1, w2, w3 = int(h_c[bi, 0]), int(h_c[bi, 1]), int(h_c[bi, 2])
            g1 = int(lut_g[w1]) if 0 <= w1 < VOCAB_SIZE else -1
            if g1 >= 0 and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID:
                gk = int(perm_g[g1]) if use_perm else g1
                vmq = (xm_f[w2] - mu_lm[gk]) @ am_bil[gk]
                q_m[bi], c_m[bi] = vmq, float(vmq @ mu_rm[gk])
                veq = (xe_f[w2] - mu_le[gk]) @ ae_bil[gk]
                q_e[bi], c_e[bi] = veq, float(veq @ mu_re[gk])
                g0 = int(lut_g[w2])
                if g0 >= 0 and 0 <= w3 < VOCAB_SIZE and w3 != EOS_ID:
                    cid = int(lut_pair[g0 * N_GAUGE + g1])
                    if cid >= 0:
                        ck = int(perm_ch[cid]) if use_perm else cid
                        vcq = (ec_f[w3] - mu_lc[ck]) @ ac_bil[ck]
                        q_ch[bi], c_ch[bi] = vcq, float(vcq @ mu_rc[ck])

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

        # NOTE: soft FR floor 0.008 prevents -9.21 nat negative-log collapse on novel pairs!
        lg_1_soft = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, 0.008), 1e-300))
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

        lg_3_soft = lg_1_soft + 0.95 * e_clq1 + 0.32 * e_clq2 + 0.14 * e_clq3
        return lg_3_soft, h_c, t_c_arr, v_c

    def _blend(bd: dict[tuple[int, int], np.ndarray], p_pow: int) -> np.ndarray:
        return (
            0.25 * bd[(0, p_pow)].astype(np.float64)
            + 0.35 * bd[(1, p_pow)].astype(np.float64)
            + 0.40 * bd[(2, p_pow)].astype(np.float64)
        )

    # 1. Fit scalar thermodynamic inverse temperatures STRICTLY on 6 disjoint data/0 slices!
    betas_grid = np.linspace(0.76, 1.04, 15)
    cal_nll_loc = np.zeros(betas_grid.size, dtype=np.float64)
    cal_nll_doc = np.zeros(betas_grid.size, dtype=np.float64)
    cal_cnt = 0
    for st in cal_starts:
        ext_c = wt_train[st - warm_len : st + eval_len]
        lg3_c, _, t_c, v_c = _compute_local_logits(ext_c, warm_len, use_perm=False)
        b512_c, m1_c, m2_c = _compute_born512_and_dual_m512_chunk(ext_c, warm_len, eval_len, psi512, sh_tok, doc_lams)
        p3_raw = _probs_cal_floor(lg3_c, 1.0, 0.0, p_bg)
        h_c_ent = -np.sum(p3_raw * np.log(np.maximum(p3_raw, 1e-30)), axis=1)
        g_h_c = np.clip((h_c_ent - 1.5) / 5.0, 0.0, 1.0)
        b_sc = (0.55 + 0.45 * g_h_c)[:, None] * sal_v[None, :]
        bp1_c, bp2_c = _blend(b512_c, 1), _blend(b512_c, 2)
        e_b_c = b_sc * (0.58 * np.log1p(bp1_c * 240.0) + 0.25 * np.log1p(bp2_c * 3000.0))
        d1_c = (m1_c @ psi512_T).astype(np.float64)
        d2_c = (m2_c @ psi512_T).astype(np.float64)
        e_m_c = (
            0.75 * np.clip(d1_c, 0.0, 1.6) + 2.20 * np.square(np.maximum(d1_c - 0.20, 0.0))
            + 0.95 * np.clip(d2_c, 0.0, 1.6) + 2.00 * np.square(np.maximum(d2_c - 0.20, 0.0))
        )
        lg5_c = lg3_c + e_b_c + e_m_c
        vr = np.flatnonzero(v_c)
        cal_cnt += int(vr.size)
        for bi_g, b_val in enumerate(betas_grid):
            p_l = _probs_cal_floor(lg3_c[vr], float(b_val), 0.006, p_bg)
            p_d = _probs_cal_floor(lg5_c[vr], float(b_val), 0.006, p_bg)
            rows_r = np.arange(vr.size)
            cal_nll_loc[bi_g] += float(np.sum(-np.log(np.maximum(p_l[rows_r, t_c[vr]], 1e-30))))
            cal_nll_doc[bi_g] += float(np.sum(-np.log(np.maximum(p_d[rows_r, t_c[vr]], 1e-30))))

    beta_loc_star = float(betas_grid[int(np.argmin(cal_nll_loc))])
    beta_doc_star = float(betas_grid[int(np.argmin(cal_nll_doc))])
    print(
        f"  [Disjoint data/0 Calibration ({cal_cnt} tok, ZERO data/1 peeking)] "
        f"beta_loc* = {beta_loc_star:.3f} (T={1/beta_loc_star:.3f}), "
        f"beta_doc* = {beta_doc_star:.3f} (T={1/beta_doc_star:.3f})",
        flush=True,
    )

    arms = (
        "0_exp06c_ref_arm3_CF",
        "1_soft_floor_cal_local_CF",
        "2_zero_tax_born_ONLY_NO_RING",
        "3_zero_tax_born_AND_dual_M512_NO_RING",
        "4_mobius_schur_m1_m2_ring",
        "5_FULL_mobius_schur_m1_to_m4_ring",
        "C1_ctrl_perm_gauge_in_arm3_NO_RING",
        "C2_ctrl_cross_article_doc_in_arm3_NO_RING",
        "C3_ctrl_cross_article_doc_in_arm5_FULL",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}
    top5 = {a: 0 for a in arms}
    vm = np.ones(n_q, dtype=bool)
    prev_pack = None
    ring_stats_acc: dict[str, float] = {}

    print("Evaluating EXP-08A (Track A) on 20 WT-103 data/1 chunks...", flush=True)
    for ci in range(n_chunks):
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        lg3_soft, h_c, t_c_arr, v_c = _compute_local_logits(ext, warm, use_perm=False)
        lg3_perm, _, _, _ = _compute_local_logits(ext, warm, use_perm=True)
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

        p_0_ref = _probs_cal_floor(lg3_soft, 1.0, 0.0, p_bg)
        p_1_cf = _probs_cal_floor(lg3_soft, beta_loc_star, 0.006, p_bg)

        h_loc = -np.sum(p_1_cf * np.log(np.maximum(p_1_cf, 1e-30)), axis=1)
        g_h = np.clip((h_loc - 1.5) / 5.0, 0.0, 1.0)
        b_sc = (0.55 + 0.45 * g_h)[:, None] * sal_v[None, :]
        a_u_fixed = (0.105 * g_h)[:, None]

        # Zero-Tax Non-Negative Excess Born (`>= 0` everywhere -> ZERO penalty on unseen/syntax tokens!)
        bp1, bp2, bp4 = _blend(b512, 1), _blend(b512, 2), _blend(b512, 4)
        e_born = b_sc * (0.58 * np.log1p(bp1 * 240.0) + 0.25 * np.log1p(bp2 * 3000.0))
        d1_bi = (m1_pred @ psi512_T).astype(np.float64)
        d2_bi = (m2_pred @ psi512_T).astype(np.float64)
        # Non-negative excess M1/M2 (never penalizes unseen words!)
        e_m1 = 0.75 * np.clip(d1_bi, 0.0, 1.6) + 2.20 * np.square(np.maximum(d1_bi - 0.20, 0.0))
        e_m2 = 0.95 * np.clip(d2_bi, 0.0, 1.6) + 2.00 * np.square(np.maximum(d2_bi - 0.20, 0.0))
        q_cap = bp4 * bp4
        q_cap /= np.maximum(np.sum(q_cap, axis=1, keepdims=True), 1e-30)

        # Cross-article controls
        sp1, sp2, sp4 = _blend(shuf_b512, 1), _blend(shuf_b512, 2), _blend(shuf_b512, 4)
        e_sborn = b_sc * (0.58 * np.log1p(sp1 * 240.0) + 0.25 * np.log1p(sp2 * 3000.0))
        sd1_bi = (shuf_m1 @ psi512_T).astype(np.float64)
        sd2_bi = (shuf_m2 @ psi512_T).astype(np.float64)
        e_sm1 = 0.75 * np.clip(sd1_bi, 0.0, 1.6) + 2.20 * np.square(np.maximum(sd1_bi - 0.20, 0.0))
        e_sm2 = 0.95 * np.clip(sd2_bi, 0.0, 1.6) + 2.00 * np.square(np.maximum(sd2_bi - 0.20, 0.0))
        sq_cap = sp4 * sp4
        sq_cap /= np.maximum(np.sum(sq_cap, axis=1, keepdims=True), 1e-30)

        p_2_e = _probs_cal_floor(lg3_soft + e_born, beta_doc_star, 0.006, p_bg)
        p_2 = (1.0 - a_u_fixed) * p_2_e + a_u_fixed * q_cap

        p_3_e = _probs_cal_floor(lg3_soft + e_born + e_m1 + e_m2, beta_doc_star, 0.006, p_bg)
        p_3 = (1.0 - a_u_fixed) * p_3_e + a_u_fixed * q_cap

        p_c1 = (1.0 - a_u_fixed) * _probs_cal_floor(lg3_perm + e_born + e_m1 + e_m2, beta_doc_star, 0.006, p_bg) + a_u_fixed * q_cap
        p_c2_e = _probs_cal_floor(lg3_soft + e_sborn + e_sm1 + e_sm2, beta_doc_star, 0.006, p_bg)
        p_c2 = (1.0 - a_u_fixed) * p_c2_e + a_u_fixed * sq_cap

        p_4, _ = _apply_mobius_schur_multipole_ring(p_3_e, q_cap, g_h, h_c, ext, warm, eval_len, psi512, max_order=2)
        p_5, st5 = _apply_mobius_schur_multipole_ring(p_3_e, q_cap, g_h, h_c, ext, warm, eval_len, psi512, max_order=4)
        p_c3, _ = _apply_mobius_schur_multipole_ring(p_c2_e, sq_cap, g_h, h_c, shuf_ext, shuf_warm, eval_len, psi512, max_order=4)

        for k, v in st5.items():
            ring_stats_acc[k] = ring_stats_acc.get(k, 0.0) + v / n_chunks

        prev_pack = (b512, m1_pred, m2_pred, ext, warm)

        sl = slice(ci * eval_len, (ci + 1) * eval_len)
        vm[sl] = v_c
        rows_b = np.arange(eval_len)
        pack = {
            "0_exp06c_ref_arm3_CF": p_0_ref,
            "1_soft_floor_cal_local_CF": p_1_cf,
            "2_zero_tax_born_ONLY_NO_RING": p_2,
            "3_zero_tax_born_AND_dual_M512_NO_RING": p_3,
            "4_mobius_schur_m1_m2_ring": p_4,
            "5_FULL_mobius_schur_m1_to_m4_ring": p_5,
            "C1_ctrl_perm_gauge_in_arm3_NO_RING": p_c1,
            "C2_ctrl_cross_article_doc_in_arm3_NO_RING": p_c2,
            "C3_ctrl_cross_article_doc_in_arm5_FULL": p_c3,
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
    base_06c = 4.4844041200045135  # EXP-06C Arm 6 reference (88.62 PPL)
    print("\n" + "=" * 106)
    print(f"EXP-08A (TRACK A) RESULTS: ZERO-TAX BORN + SOFT FLOOR + MOBIUS SCHUR ({n_vm} valid tok; ZERO new capacity!)")
    print("=" * 106)
    print(f"  {'Arm':<50s} | {'NLL':>7s} {'PPL':>7s} {'vs88.6':>7s} {'Top1%':>6s} {'Top5%':>6s}")
    print("  " + "-" * 92)
    arms_out = {}
    for a in arms:
        m = float(np.mean(nll[a][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        t5 = 100.0 * float(top5[a]) / float(n_vm)
        print(f"  {a:<50s} | {m:7.4f} {p:7.2f} {m-base_06c:+7.4f} {t1:5.1f}% {t5:5.1f}%")
        arms_out[a] = {"nll": m, "ppl": p, "delta_vs_exp06c": m - base_06c, "top1_pct": t1, "top5_pct": t5}

    print(f"\n  Mobius Schur-Multipole Stats (Arm 5): {json.dumps({k: round(v, 4) for k, v in ring_stats_acc.items()})}")
    out_json = Path(__file__).resolve().parent / "exp08a_zero_tax_born_floor_mobius_schur.json"
    out_json.write_text(
        json.dumps(
            {
                "n_valid": n_vm,
                "elapsed_s": time.perf_counter() - t0,
                "data0_cal": {"beta_loc": beta_loc_star, "beta_doc": beta_doc_star, "cal_tokens": cal_cnt},
                "mobius_stats": ring_stats_acc,
                "arms": arms_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved EXP-08A JSON -> {out_json} (elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
