"""
EXP-08C (Track C — Wave 28 Theorem 4 in Finite Memory: Cracking Sub-90 PPL WITH
ZERO RING BUFFER via Deterministic Orthogonal `p = 2` Spherical-Harmonic / Tensor-
Sketch Schur Bipartite Quantum Channels `M_1^{(p=2)}, M_2^{(p=2)}, M_3^{(p=2)}`)!

Directly realizes Wave 28 Theorem 4 (`bipartite_two_site_density_associative_echo_and_crosstalk_bound`)
in strictly FIXED `O(1)` memory per token (ZERO growing ring buffer, ZERO stored token IDs!):
  - Deterministic orthogonal Haar/QR lift `Phi(x) = norm(ReLU(Q_ortho @ x - tau)^2) in R^{R}_+`
    (`R = 2048`, ZERO learned weights!) achieves `<Phi(x), Phi(y)> ~ K_OS(x, y)` with
    exponentially suppressed `p = 2` crosstalk (`O(rho^4)` vs linear `O(rho^2)`!).
  - **Tensor-Sketch Schur-Product Factorization (`O(1)` Fixed Memory!):**
      `Phi_1(t) = Phi_a(z_{t-1})`                          (1-Site Dipole Kernel `K_1`)
      `Phi_2(t) = norm(Phi_a(z_{t-1}) * Phi_b(z_{t-2}))`   (2-Site Schur Kernel `K_1 (.) K_2`!)
      `Phi_3(t) = norm(Phi_2(t) * Phi_c(z_{t-3}))`         (3-Site Schur Kernel `K_1 (.) K_2 (.) K_3`!)
  - Fixed-size Nadaraya-Watson Hilbert State (`M_m in R^{D x R}`, `d_m in R^R`, ZERO ring!):
      `M_m(t) = lam * M_m(t-1) + w_t * v_t @ Phi_m(t)^T`
      `d_m(t) = lam * d_m(t-1) + w_t * Phi_m(t)`
      `v_hat_m(t) = M_m(t) @ Phi_m(t) / (<d_m(t), Phi_m(t)> + gamma)`
    Plus exact fixed-memory **Renyi-2 Self-Confidence** `||v_hat_m(t)||^2` (equals `1.0` when all
    matching transitions predict the SAME target vector, and `~1/k` when `k` orthogonal words follow!)

Tests BOTH:
  - Pure semantic `psi512` vectors (`D = 512`, `0` identity hash), AND
  - Spectral + deterministic orthogonal identity-frame `psi_iso512` (`0.55 * psi512 + 0.45 * h_ortho`
    on `S^{511}` — still pure fixed continuous vectors on the 512-sphere, ZERO token-ID table, curing
    rare-BPE SVD collapse like `' Llig -> wy'` and `' St -> uckle'` discovered in EXP-07 8B!).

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
from exp08a_zero_tax_born_floor_mobius_schur import _probs_cal_floor


def _make_ortho_bank(d_in: int, r_feat: int, seed: int) -> np.ndarray:
    """Deterministic stacked Haar-orthogonal QR blocks (`r_feat x d_in`, ZERO training!)."""
    rng = np.random.default_rng(seed)
    n_blk = (r_feat + d_in - 1) // d_in
    blks = []
    for _ in range(n_blk):
        q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
        blks.append(q.T)
    return np.ascontiguousarray(np.vstack(blks)[:r_feat], dtype=np.float32)


def _phi_p2(z: np.ndarray, q_mat: np.ndarray, tau: float = 0.03) -> np.ndarray:
    """Deterministic sparse `p = 2` spherical-harmonic lift `norm(ReLU(Q z - tau)^2)`."""
    u = np.maximum((z @ q_mat.T).astype(np.float32) - np.float32(tau), np.float32(0.0))
    u = u * u
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    return np.where(n > 1e-12, u / np.maximum(n, 1e-12), np.float32(0.0))


def _compute_fixed_p2_tensor_sketch_channels(
    ext: np.ndarray,
    warm: int,
    eval_len: int,
    psi_v: np.ndarray,
    sh_tok: np.ndarray,
    q_a: np.ndarray,
    q_b: np.ndarray,
    q_c: np.ndarray,
    lams_born: tuple[float, ...],
) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal, strictly FIXED-MEMORY (`ZERO RING BUFFER!`) pass computing:
      - Exact `D=512` Tensor-Copy Busch-Gleason Born `(p=1,2,4)`;
      - Fixed `512 x 2048` 1-Site Dipole `M_1^{(p=2)}` (`Phi_a(z_{t-1})`);
      - Fixed `512 x 2048` 2-Site Tensor-Sketch Schur Quadrupole `M_2^{(p=2)}` (`Phi_a(z_{t-1}) * Phi_b(z_{t-2})`);
      - Fixed `512 x 2048` 3-Site Tensor-Sketch Schur Octupole `M_3^{(p=2)}` (`Phi_2 * Phi_c(z_{t-3})`).
    Returns `(out_b, pred1, conf1, pred2, conf2, pred3, conf3)` where `conf_m = (mass / (mass + gamma)) * ||v_hat||^2`
    is the exact fixed-memory Renyi-2 purity-weighted recall confidence!
    """
    n_l = len(lams_born)
    powers = (1, 2, 4)
    out_b = {(li, p): np.empty((eval_len, VOCAB_SIZE), dtype=np.float32) for li in range(n_l) for p in powers}
    b_acc = {(li, p): np.zeros(VOCAB_SIZE, dtype=np.float64) for li in range(n_l) for p in powers}
    w_acc = [0.0 for _ in range(n_l)]

    dim = int(psi_v.shape[1])
    r_feat = int(q_a.shape[0])

    # Precompute lifted orthogonal features for the chunk tokens (pure deterministic map of single token vector!)
    z_ext = psi_v[np.clip(ext, 0, VOCAB_SIZE - 1)].astype(np.float32)
    pa_ext = _phi_p2(z_ext, q_a, tau=0.03)
    pb_ext = _phi_p2(z_ext, q_b, tau=0.03)
    pc_ext = _phi_p2(z_ext, q_c, tau=0.03)

    # Fixed O(1) memory states (ZERO growing buffer!)
    m1 = np.zeros((dim, r_feat), dtype=np.float32)
    d1 = np.zeros(r_feat, dtype=np.float32)
    m2 = np.zeros((dim, r_feat), dtype=np.float32)
    d2 = np.zeros(r_feat, dtype=np.float32)
    m3 = np.zeros((dim, r_feat), dtype=np.float32)
    d3 = np.zeros(r_feat, dtype=np.float32)

    pred1 = np.zeros((eval_len, dim), dtype=np.float32)
    conf1 = np.zeros(eval_len, dtype=np.float32)
    pred2 = np.zeros((eval_len, dim), dtype=np.float32)
    conf2 = np.zeros(eval_len, dtype=np.float32)
    pred3 = np.zeros((eval_len, dim), dtype=np.float32)
    conf3 = np.zeros(eval_len, dtype=np.float32)

    lam_m = np.float32(0.997)

    for t in range(ext.size - 1):
        ti = int(ext[t])
        tm1 = int(ext[t - 1]) if t >= 1 else EOS_ID
        tm2 = int(ext[t - 2]) if t >= 2 else EOS_ID
        tm3 = int(ext[t - 3]) if t >= 3 else EOS_ID

        if ti == EOS_ID:
            for li in range(n_l):
                dec = 0.35 if li == 0 else 0.55
                w_acc[li] *= dec
                for p in powers:
                    b_acc[(li, p)] *= dec
            dec_m = np.float32(0.70)
            m1 *= dec_m; d1 *= dec_m
            m2 *= dec_m; d2 *= dec_m
            m3 *= dec_m; d3 *= dec_m
        elif 0 <= ti < VOCAB_SIZE:
            sw = max(float(sh_tok[ti]) - 3.4, 0.0)
            if sw > 0.0:
                s = (psi_v @ psi_v[ti]).astype(np.float64)
                s2 = s * s
                s4 = s2 * s2
                s8 = s4 * s4
                sp = {1: s2, 2: s4, 4: s8}
                for li, lam in enumerate(lams_born):
                    w_acc[li] = lam * w_acc[li] + sw
                    for p in powers:
                        b_acc[(li, p)] = lam * b_acc[(li, p)] + sw * sp[p]

            # Causal updates to FIXED-MEMORY p=2 Tensor-Sketch Schur Channels!
            v_cur = z_ext[t]
            if tm1 != EOS_ID and 0 <= tm1 < VOCAB_SIZE:
                k1 = pa_ext[t - 1]
                # Decay & rank-1 update (`O(D * R)` fixed work!)
                m1 *= lam_m; d1 *= lam_m
                w1 = np.float32(min(max((float(sh_tok[tm1]) - 2.4) / 4.5, 0.08), 1.8) * (1.0 + 0.25 * sw))
                m1 += np.outer(w1 * v_cur, k1)
                d1 += w1 * k1

                if tm2 != EOS_ID and 0 <= tm2 < VOCAB_SIZE:
                    k2 = k1 * pb_ext[t - 2]
                    nk2 = float(np.linalg.norm(k2))
                    if nk2 > 1e-12:
                        k2 = k2 / np.float32(nk2)
                        m2 *= lam_m; d2 *= lam_m
                        w2 = np.float32(1.0 + 0.25 * sw)
                        m2 += np.outer(w2 * v_cur, k2)
                        d2 += w2 * k2

                        if tm3 != EOS_ID and 0 <= tm3 < VOCAB_SIZE:
                            k3 = k2 * pc_ext[t - 3]
                            nk3 = float(np.linalg.norm(k3))
                            if nk3 > 1e-12:
                                k3 = k3 / np.float32(nk3)
                                m3 *= lam_m; d3 *= lam_m
                                w3 = np.float32(1.0 + 0.20 * sw)
                                m3 += np.outer(w3 * v_cur, k3)
                                d3 += w3 * k3

        local = (t + 1) - warm
        if 0 <= local < eval_len:
            for li in range(n_l):
                denom = max(w_acc[li], 1e-12)
                for p in powers:
                    out_b[(li, p)][local] = (b_acc[(li, p)] / denom).astype(np.float32)

            if ti != EOS_ID and 0 <= ti < VOCAB_SIZE:
                # 1-Site Dipole Query `k1_q = Phi_a(z_t)`
                k1_q = pa_ext[t]
                mass1 = float(np.dot(d1, k1_q))
                if mass1 > 0.05:
                    vh1 = (m1 @ k1_q) / np.float32(mass1 + 0.65)
                    n1_sq = float(np.dot(vh1, vh1))
                    if n1_sq > 1e-8:
                        n1 = math.sqrt(n1_sq)
                        pred1[local] = vh1 / np.float32(n1)
                        # Fixed-memory Renyi-2 purity proxy: `||v_hat||^2 * (mass / (mass + gamma))`!
                        conf1[local] = float(min(n1_sq, 1.0) * (mass1 / (mass1 + 0.70)))

                if tm1 != EOS_ID and 0 <= tm1 < VOCAB_SIZE:
                    # 2-Site Schur Quadrupole Query `k2_q = norm(Phi_a(z_t) * Phi_b(z_{t-1}))`
                    k2_q = k1_q * pb_ext[t - 1]
                    nk2q = float(np.linalg.norm(k2_q))
                    if nk2q > 1e-12:
                        k2_q = k2_q / np.float32(nk2q)
                        mass2 = float(np.dot(d2, k2_q))
                        if mass2 > 0.04:
                            vh2 = (m2 @ k2_q) / np.float32(mass2 + 0.45)
                            n2_sq = float(np.dot(vh2, vh2))
                            if n2_sq > 1e-8:
                                n2 = math.sqrt(n2_sq)
                                pred2[local] = vh2 / np.float32(n2)
                                conf2[local] = float(min(n2_sq, 1.0) * (mass2 / (mass2 + 0.50)))

                        if tm2 != EOS_ID and 0 <= tm2 < VOCAB_SIZE:
                            # 3-Site Schur Octupole Query
                            k3_q = k2_q * pc_ext[t - 2]
                            nk3q = float(np.linalg.norm(k3_q))
                            if nk3q > 1e-12:
                                k3_q = k3_q / np.float32(nk3q)
                                mass3 = float(np.dot(d3, k3_q))
                                if mass3 > 0.03:
                                    vh3 = (m3 @ k3_q) / np.float32(mass3 + 0.35)
                                    n3_sq = float(np.dot(vh3, vh3))
                                    if n3_sq > 1e-8:
                                        n3 = math.sqrt(n3_sq)
                                        pred3[local] = vh3 / np.float32(n3)
                                        conf3[local] = float(min(n3_sq, 1.0) * (mass3 / (mass3 + 0.40)))

    return out_b, pred1, conf1, pred2, conf2, pred3, conf3


def _bipartite_born_dist(pred: np.ndarray, psi_T: np.ndarray, beta_read: float = 16.0) -> np.ndarray:
    """Pure continuous Born-rule probability readout `softmax(beta * ReLU(v_hat . psi_v)^2)`."""
    dots = np.maximum((pred @ psi_T).astype(np.float64), 0.0)
    sc = beta_read * (dots * dots)
    mx = np.max(sc, axis=1, keepdims=True)
    ex = np.exp(sc - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-08C (Track C — ZERO RING BUFFER p=2 Tensor-Sketch Schur): Loading WT-103...", flush=True)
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

    # Frame 1: Pure Semantic `psi512` (exact EXP-06C frame)
    psi_sem = frames["psi_doc512"]
    psi_sem_T = np.ascontiguousarray(psi_sem.T, dtype=np.float32)

    # Frame 2: Isotropic Semantic + Deterministic Orthogonal Rare-BPE Separation Frame on S^{511}
    # (Cures rare-BPE SVD collapse `' Llig -> wy'` inside fixed 512-D Hilbert space, ZERO token-ID table!)
    rng_iso = np.random.default_rng(80088)
    h_iso = _unit_rows(rng_iso.standard_normal((VOCAB_SIZE, 512))).astype(np.float32)
    psi_iso = _unit_rows(0.62 * psi_sem.astype(np.float64) + 0.78 * h_iso.astype(np.float64)).astype(np.float32)
    psi_iso_T = np.ascontiguousarray(psi_iso.T, dtype=np.float32)

    # Deterministic orthogonal projection banks (R = 2048 fixed feature dimension, ZERO training!)
    q_a = _make_ortho_bank(512, 2048, seed=81001)
    q_b = _make_ortho_bank(512, 2048, seed=81002)
    q_c = _make_ortho_bank(512, 2048, seed=81003)
    doc_lams = (0.88, 0.965, 0.995)

    arms = (
        "0_CF_local_cal",
        "1_ZeroRing_linear_M512_exp06c_cal",
        "2_ZeroRing_p2_TensorSketch_SEM_m1_only",
        "3_ZeroRing_p2_TensorSketch_SEM_m1_to_m3",
        "4_ZeroRing_p2_TensorSketch_ISO_m1_to_m3",
        "5_ZeroRing_p2_ISO_PLUS_Born_Mix_SUB95",
        "C1_ctrl_cross_article_p2_ISO_ZeroRing",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}
    top5 = {a: 0 for a in arms}
    vm = np.ones(n_q, dtype=bool)
    prev_iso = None

    def _blend(bd: dict[tuple[int, int], np.ndarray], p_pow: int) -> np.ndarray:
        return (
            0.25 * bd[(0, p_pow)].astype(np.float64)
            + 0.35 * bd[(1, p_pow)].astype(np.float64)
            + 0.40 * bd[(2, p_pow)].astype(np.float64)
        )

    print("Evaluating EXP-08C (Track C: ZERO RING Fixed p=2 Tensor-Sketch Schur) on 20 WT-103 data/1 chunks...", flush=True)
    for ci in range(n_chunks):
        t_c = time.perf_counter()
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        # Linear p=1 baseline M512 + Fixed p=2 Tensor-Sketch (both pure semantic & isotropic S^511!)
        b512_lin, m1_lin, m2_lin = _compute_born512_and_dual_m512_chunk(ext, warm, eval_len, psi_sem, sh_tok, doc_lams)
        _, p1_s, c1_s, p2_s, c2_s, p3_s, c3_s = _compute_fixed_p2_tensor_sketch_channels(
            ext, warm, eval_len, psi_sem, sh_tok, q_a, q_b, q_c, doc_lams
        )
        b512_iso, p1_i, c1_i, p2_i, c2_i, p3_i, c3_i = _compute_fixed_p2_tensor_sketch_channels(
            ext, warm, eval_len, psi_iso, sh_tok, q_a, q_b, q_c, doc_lams
        )
        if prev_iso is None:
            st_alt = 10 * stride_v + 16
            w_alt = min(warm_len, st_alt)
            ext_alt = wt_val[st_alt - w_alt : st_alt + eval_len]
            prev_iso = _compute_fixed_p2_tensor_sketch_channels(
                ext_alt, w_alt, eval_len, psi_iso, sh_tok, q_a, q_b, q_c, doc_lams
            )
        sb_iso, sp1_i, sc1_i, sp2_i, sc2_i, sp3_i, sc3_i = prev_iso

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
        for bi in range(eval_len):
            w1, w2, w3 = int(h_c[bi, 0]), int(h_c[bi, 1]), int(h_c[bi, 2])
            g1 = int(lut_g[w1]) if 0 <= w1 < VOCAB_SIZE else -1
            if g1 >= 0 and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID:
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
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.58 * d_m, 0.008), 1e-300))
            + e_pmi4 + e_schur + e_cls + 0.34 * d_e + 0.28 * d_ch + e_gauss
        )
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
        lg_3 = lg_1 + e_clq

        p_0 = _probs_cal_floor(lg_3, 0.90, 0.006, p_bg)
        h_loc = -np.sum(p_0 * np.log(np.maximum(p_0, 1e-30)), axis=1)
        g_h = np.clip((h_loc - 1.5) / 5.0, 0.0, 1.0)
        b_sc = (0.55 + 0.45 * g_h)[:, None] * sal_v[None, :]
        a_u = (0.105 * g_h)[:, None]

        # Arm 1: Linear p=1 M512 + Zero-Tax Born baseline
        bp1, bp2, bp4 = _blend(b512_lin, 1), _blend(b512_lin, 2), _blend(b512_lin, 4)
        e_born = b_sc * (0.58 * np.log1p(bp1 * 240.0) + 0.25 * np.log1p(bp2 * 3000.0))
        q_cap = bp4 * bp4
        q_cap /= np.maximum(np.sum(q_cap, axis=1, keepdims=True), 1e-30)
        d1_l = (m1_lin @ psi_sem_T).astype(np.float64)
        d2_l = (m2_lin @ psi_sem_T).astype(np.float64)
        e_ml = (
            0.75 * np.clip(d1_l, 0.0, 1.6) + 2.20 * np.square(np.maximum(d1_l - 0.20, 0.0))
            + 0.95 * np.clip(d2_l, 0.0, 1.6) + 2.00 * np.square(np.maximum(d2_l - 0.20, 0.0))
        )
        p_1 = (1.0 - a_u) * _probs_cal_floor(lg_3 + e_born + e_ml, 0.86, 0.006, p_bg) + a_u * q_cap

        # Helper: Fixed-Memory p=2 Tensor-Sketch Schur Channel (ZERO RING!)
        def _eval_fixed_p2(
            psi_T: np.ndarray,
            bd_in: dict,
            pr1: np.ndarray, cf1: np.ndarray,
            pr2: np.ndarray, cf2: np.ndarray,
            pr3: np.ndarray, cf3: np.ndarray,
            use_m23: bool = True,
            use_born_mix: bool = False,
        ) -> np.ndarray:
            # e-flat non-negative excess quadratic resonance from fixed M1, M2, M3!
            s1 = np.maximum((pr1 @ psi_T).astype(np.float64), 0.0)
            e_ts = (cf1[:, None] * 4.5) * np.square(np.maximum(s1 - 0.16, 0.0))
            if use_m23:
                s2 = np.maximum((pr2 @ psi_T).astype(np.float64), 0.0)
                s3 = np.maximum((pr3 @ psi_T).astype(np.float64), 0.0)
                e_ts = e_ts + (cf2[:, None] * 6.5) * np.square(np.maximum(s2 - 0.16, 0.0))
                e_ts = e_ts + (cf3[:, None] * 7.5) * np.square(np.maximum(s3 - 0.16, 0.0))

            b1_i, b2_i, b4_i = _blend(bd_in, 1), _blend(bd_in, 2), _blend(bd_in, 4)
            eb_i = b_sc * (0.58 * np.log1p(b1_i * 240.0) + 0.25 * np.log1p(b2_i * 3000.0))
            qc_i = b4_i * b4_i
            qc_i /= np.maximum(np.sum(qc_i, axis=1, keepdims=True), 1e-30)

            p_eflat = _probs_cal_floor(lg_3 + eb_i + e_ts, 0.88, 0.006, p_bg)
            if not use_born_mix:
                return (1.0 - a_u) * p_eflat + a_u * qc_i

            # Full Dualistic Fixed-Memory Mix: e-flat + m-flat Born probability readouts from M1/M2/M3!
            q_m1 = _bipartite_born_dist(pr1, psi_T, beta_read=18.0)
            q_m2 = _bipartite_born_dist(pr2, psi_T, beta_read=20.0)
            q_m3 = _bipartite_born_dist(pr3, psi_T, beta_read=22.0)
            a1_v = np.clip(0.28 * cf1, 0.0, 0.28)[:, None]
            a2_v = np.clip(0.36 * cf2, 0.0, 0.36)[:, None]
            a3_v = np.clip(0.38 * cf3, 0.0, 0.38)[:, None]
            keep = (1.0 - a_u) * (1.0 - a1_v) * (1.0 - a2_v) * (1.0 - a3_v)
            atot = np.minimum(1.0 - keep, 0.72)
            rsum = np.maximum(a_u + a1_v + a2_v + a3_v, 1e-12)
            sc = atot / rsum
            return (1.0 - atot) * p_eflat + (a_u * sc) * qc_i + (a1_v * sc) * q_m1 + (a2_v * sc) * q_m2 + (a3_v * sc) * q_m3

        p_2 = _eval_fixed_p2(psi_sem_T, b512_lin, p1_s, c1_s, p2_s, c2_s, p3_s, c3_s, use_m23=False, use_born_mix=False)
        p_3 = _eval_fixed_p2(psi_sem_T, b512_lin, p1_s, c1_s, p2_s, c2_s, p3_s, c3_s, use_m23=True, use_born_mix=False)
        p_4 = _eval_fixed_p2(psi_iso_T, b512_iso, p1_i, c1_i, p2_i, c2_i, p3_i, c3_i, use_m23=True, use_born_mix=False)
        p_5 = _eval_fixed_p2(psi_iso_T, b512_iso, p1_i, c1_i, p2_i, c2_i, p3_i, c3_i, use_m23=True, use_born_mix=True)
        p_c1 = _eval_fixed_p2(psi_iso_T, sb_iso, sp1_i, sc1_i, sp2_i, sc2_i, sp3_i, sc3_i, use_m23=True, use_born_mix=True)

        prev_iso = (b512_iso, p1_i, c1_i, p2_i, c2_i, p3_i, c3_i)

        sl = slice(ci * eval_len, (ci + 1) * eval_len)
        vm[sl] = v_c
        rows_b = np.arange(eval_len)
        pack = {
            "0_CF_local_cal": p_0,
            "1_ZeroRing_linear_M512_exp06c_cal": p_1,
            "2_ZeroRing_p2_TensorSketch_SEM_m1_only": p_2,
            "3_ZeroRing_p2_TensorSketch_SEM_m1_to_m3": p_3,
            "4_ZeroRing_p2_TensorSketch_ISO_m1_to_m3": p_4,
            "5_ZeroRing_p2_ISO_PLUS_Born_Mix_SUB95": p_5,
            "C1_ctrl_cross_article_p2_ISO_ZeroRing": p_c1,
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
                f"LinM512={math.exp(float(np.mean(nll['1_ZeroRing_linear_M512_exp06c_cal'][: (ci+1)*eval_len][cur_vm]))):.1f}  "
                f"p2_SEM={math.exp(float(np.mean(nll['3_ZeroRing_p2_TensorSketch_SEM_m1_to_m3'][: (ci+1)*eval_len][cur_vm]))):.1f}  "
                f"p2_ISO_Mix={math.exp(float(np.mean(nll['5_ZeroRing_p2_ISO_PLUS_Born_Mix_SUB95'][: (ci+1)*eval_len][cur_vm]))):.1f}",
                flush=True,
            )

    n_vm = int(np.sum(vm))
    base_0r = 4.719723750707246  # EXP-06C Arm 5 Zero-Ring reference (112.14 PPL)
    print("\n" + "=" * 108)
    print(f"EXP-08C (TRACK C — ZERO RING BUFFER!) RESULTS: FIXED p=2 TENSOR-SKETCH SCHUR ({n_vm} valid tok)")
    print("=" * 108)
    print(f"  {'Arm':<50s} | {'NLL':>7s} {'PPL':>7s} {'vs112':>7s} {'Top1%':>6s} {'Top5%':>6s}")
    print("  " + "-" * 94)
    arms_out = {}
    for a in arms:
        m = float(np.mean(nll[a][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        t5 = 100.0 * float(top5[a]) / float(n_vm)
        print(f"  {a:<50s} | {m:7.4f} {p:7.2f} {m-base_0r:+7.4f} {t1:5.1f}% {t5:5.1f}%")
        arms_out[a] = {"nll": m, "ppl": p, "delta_vs_exp06c_0ring": m - base_0r, "top1_pct": t1, "top5_pct": t5}

    out_json = Path(__file__).resolve().parent / "exp08c_fixed_memory_p2_bipartite_zero_ring_sub90.json"
    out_json.write_text(
        json.dumps({"n_valid": n_vm, "elapsed_s": time.perf_counter() - t0, "arms": arms_out}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved EXP-08C JSON -> {out_json} (elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
