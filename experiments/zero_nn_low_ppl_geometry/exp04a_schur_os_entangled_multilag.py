"""
EXP-04A (Zero-NN Low-PPL Text Geometry): Module 45 / Darboux Schur-Product &
Osterwalder-Schrader Entangled Multi-Lag Tensor Geometry on WT-103.

Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
Pure NumPy, zero `scipy`, zero `torch`, zero SGD, zero backprop, zero `MKN-4`,
zero hardcoded host paths. Strictly fitted on `WT-103 data/0` (119M) and evaluated
strictly on `WT-103 data/1` validation (`4,880` valid tokens matching EXP-01/02/03;
sealed `data/2` untouched!).

Directly operationalizes two already-proved Rung-2 Lean 4 theorems:
  - `FourDiamondReflectionPositivityAndRepSplitUnification.lean` (Module 45):
    OS Reflection-Positive exponential/Schur kernels (`PosSemidef`, zero ghost states).
  - `DarbouxEnsembleGeometry.lean` (`r3d_v3_pure_schur_darboux_psd`) &
    `LatticeYangMillsOSTensorBornAndKaehler.lean` (Module 40, `N < 2^N` entanglement wall):
    Hadamard/Schur products `K_1 (.) K_2` and 2-site Kronecker tensors `x_{t-1} (x) x_{t-2}`
    multiply effective rank from `r_1 + r_2` (separable) to `r_1 * r_2` (entangled!).

Tests three pure-geometry mechanisms across 100% of all 50,257 tokens (both content AND gauge!):
  1. Target-Side Multi-Lag Schur Intersection (`K_1 (.) K_2`, `K_1 (.) K_3`, `K_2 (.) K_3`
     with `0` extra parameters! Logical-AND intersection gate on existing Dualistic lag scores).
  2. Context-Side 2-Site OS Kronecker Tensor `Psi_{12} = x_{t-1} (x) x_{t-2} in R^{d^2}`
     (`d = 40 -> 1,600` dims, plus `Psi_{13} = x_{t-1} (x) x_{t-3}` at `d = 32 -> 1,024` dims),
     analytically projected via closed-form ridge onto BOTH `m`-flat (`w1_fr`) and `e`-flat
     (`w1_pmi`) Dualistic outgoing target spaces across 2.0M uniformly strided 119M triples.
  3. Exact Symmetry Decomposition of `Psi_{12}`:
     - `Sym^2` (order-blind symmetric co-occurrence interaction) vs.
     - `Lambda^2` (pure exterior wedge `x_{t-1} ^ x_{t-2}` chiral non-Abelian word-order sector!)
     + Swapped-Order Negative Control (`x_{t-2} (x) x_{t-1}`) + Permuted-Row Negative Control!
  4. Breakdown on **Content-Word Trigrams** (`rank > 320`, untouched by EXP-02/03 Gauge!) vs.
     **Gauge-Word Trigrams** (`rank <= 320`).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np

VOCAB_SIZE: int = 50_257
EOS_ID: int = 50_256
LOCKED_FR_W: tuple[float, ...] = (0.85, 0.22, 0.08, 0.04)
LOCKED_PMI_W: tuple[float, ...] = (0.68, 0.24, 0.11, 0.05)
LOCKED_FR_FLOOR: float = 1e-4

D_KRON12: int = 40       # 40 * 40 = 1,600 entangled 2-site dimensions
D_KRON13: int = 32       # 32 * 32 = 1,024 lag-(1,3) entangled dimensions
D_OUT: int = 256         # Outgoing Dualistic target dimension
N_SAMPLES: int = 2_000_000


def _locate_paths() -> dict[str, Path]:
    home = Path.home()
    repo_root = Path(__file__).resolve().parents[2]
    wt_zip = Path(
        os.environ.get(
            "WT103_TOKENS_ZIP",
            str(
                repo_root.parent.parent
                / "wayfaring/06_intelligence/coherence_lattice/"
                "coherence-lattice-compression/results/gate20a_v2_dryrun_svd/"
                "wikitext103_gpt2_tokens.pt"
            ),
        )
    )
    atlas_119m = Path(
        os.environ.get(
            "WT103_119M_ATLAS_NPZ",
            str(home / ".cache/living_mind_nonwiki_corpora/wave7_wt103_119m_atlas_v1.npz"),
        )
    )
    return {"wt_zip": wt_zip, "atlas_119m": atlas_119m}


def _load_wt103_split(zip_path: Path, member: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw = zf.read(member)
    if len(raw) % 8 == 0:
        a64 = np.frombuffer(raw, dtype=np.int64)
        if a64.size > 0 and int(np.min(a64[:1000])) >= 0 and int(np.max(a64[:1000])) < 60000:
            return a64.astype(np.int32)
    return np.frombuffer(raw, dtype=np.int32).copy()


def _unit_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > eps, x / np.maximum(n, eps), 0.0)


def _whiten_sph(raw_feat: np.ndarray, weights: np.ndarray, dim: int) -> np.ndarray:
    w = weights / float(np.sum(weights))
    mu = w @ raw_feat
    xc = raw_feat - mu[None, :]
    cov = (xc * w[:, None]).T @ xc
    ev, evec = np.linalg.eigh(cov)
    ord_i = np.argsort(ev)[::-1][:dim]
    xw = (xc @ evec[:, ord_i]) / np.sqrt(np.maximum(ev[ord_i], 1e-9))[None, :]
    return np.ascontiguousarray(_unit_rows(xw) * math.sqrt(float(dim)), dtype=np.float32)


def _build_val_queries(wt_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_chunks, eval_len = 20, 250
    stride = (wt_val.size - eval_len - 32) // n_chunks
    n_q = n_chunks * eval_len
    q_hist = np.zeros((n_q, 4), dtype=np.int32)
    q_tgt = np.zeros(n_q, dtype=np.int32)
    q_valid = np.ones(n_q, dtype=bool)
    for ci in range(n_chunks):
        start = ci * stride + 16
        for local in range(eval_len):
            qi = ci * eval_len + local
            p = start + local
            tgt = int(wt_val[p])
            w1 = int(wt_val[p - 1])
            q_tgt[qi] = tgt
            q_hist[qi] = [w1, int(wt_val[p - 2]), int(wt_val[p - 3]), int(wt_val[p - 4])]
            if tgt == EOS_ID or w1 == EOS_ID:
                q_valid[qi] = False
    return q_hist, q_tgt, q_valid


def _fit_kronecker_residual_map(
    pos_idx: np.ndarray,
    wt_train: np.ndarray,
    x_site: np.ndarray,
    y_out: np.ndarray,
    lag_a: int,
    lag_b: int,
    ridge_scale: float = 0.08,
    mode: str = "full",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact closed-form analytical solve for the 2-site OS Kronecker residual tensor map:
      Psi(u, w) = x_site[w_{t-lag_a}] (x) x_site[w_{t-lag_b}]
      First fits the separable additive linear map [1, x_a, x_b] -> y_out,
      then solves PURE NON-SEPARABLE ENTANGLED RESIDUAL:
        M_ent = (Psi^T Psi + lam I)^{-1} Psi^T (y_out - y_sep)
    so the Kronecker operator captures STRICTLY orthogonal non-additive 2-site interaction!
    `mode`: "full" (all d^2), "sym" (Sym^2 symmetric), "wedge" (Lambda^2 antisymmetric exterior).
    """
    t0 = time.perf_counter()
    d = int(x_site.shape[1])
    d_out = int(y_out.shape[1])
    n_tot = int(pos_idx.size)

    # Precompute index masks for Sym^2 and Lambda^2 if requested
    if mode == "sym":
        tri_i, tri_j = np.triu_indices(d)
        p_dim = int(tri_i.size)
    elif mode == "wedge":
        tri_i, tri_j = np.triu_indices(d, k=1)
        p_dim = int(tri_i.size)
    else:
        tri_i = tri_j = None
        p_dim = d * d

    # Pass 1: Fit separable additive linear baseline [1, x_a, x_b] -> y_out
    s_dim = 1 + 2 * d
    sts = np.zeros((s_dim, s_dim), dtype=np.float64)
    sty = np.zeros((s_dim, d_out), dtype=np.float64)
    blk = 100_000
    for i0 in range(0, n_tot, blk):
        i1 = min(n_tot, i0 + blk)
        p = pos_idx[i0:i1]
        xa = x_site[wt_train[p - lag_a]]
        xb = x_site[wt_train[p - lag_b]]
        yv = y_out[wt_train[p]]
        sb = np.empty((i1 - i0, s_dim), dtype=np.float32)
        sb[:, 0] = 1.0
        sb[:, 1 : 1 + d] = xa
        sb[:, 1 + d :] = xb
        sts += (sb.T @ sb).astype(np.float64)
        sty += (sb.T @ yv).astype(np.float64)
    m_sep = np.linalg.solve(sts + 100.0 * np.eye(s_dim, dtype=np.float64), sty).astype(np.float32)

    # Pass 2: Accumulate exact Kronecker covariance & entangled residual cross-covariance
    ptp = np.zeros((p_dim, p_dim), dtype=np.float64)
    pty = np.zeros((p_dim, d_out), dtype=np.float64)
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d)))
    sqrt2 = np.float32(math.sqrt(2.0))

    for i0 in range(0, n_tot, blk):
        i1 = min(n_tot, i0 + blk)
        b_sz = i1 - i0
        p = pos_idx[i0:i1]
        xa = x_site[wt_train[p - lag_a]]
        xb = x_site[wt_train[p - lag_b]]
        yv = y_out[wt_train[p]]
        sb = np.empty((b_sz, s_dim), dtype=np.float32)
        sb[:, 0] = 1.0
        sb[:, 1 : 1 + d] = xa
        sb[:, 1 + d :] = xb
        y_res = yv - (sb @ m_sep)

        kron = (xa[:, :, None] * xb[:, None, :]) * inv_sqrt_d  # (b, d, d)
        if mode == "full":
            psi = kron.reshape(b_sz, p_dim)
        elif mode == "sym":
            assert tri_i is not None and tri_j is not None
            sym = 0.5 * (kron + np.swapaxes(kron, 1, 2))
            psi = sym[:, tri_i, tri_j]
            off = tri_i != tri_j
            psi[:, off] *= sqrt2
        else:  # wedge (antisymmetric exterior product x_a ^ x_b)
            assert tri_i is not None and tri_j is not None
            wdg = 0.5 * (kron - np.swapaxes(kron, 1, 2))
            psi = wdg[:, tri_i, tri_j] * sqrt2

        ptp += (psi.T @ psi).astype(np.float64)
        pty += (psi.T @ y_res).astype(np.float64)

    tr_mean = float(np.trace(ptp)) / float(p_dim)
    lam = ridge_scale * tr_mean
    m_ent = np.linalg.solve(ptp + lam * np.eye(p_dim, dtype=np.float64), pty).astype(np.float32)
    frob_ent = float(np.linalg.norm(m_ent, ord="fro"))
    print(
        f"  [Kron ({lag_a},{lag_b}) mode={mode:<5s} p={p_dim:4d}] Solved on {n_tot/1e6:.2f}M triples in "
        f"{time.perf_counter()-t0:.1f}s (||M_ent||_F={frob_ent:.2f})",
        flush=True,
    )
    return m_sep, m_ent


def _eval_kron_feature(xa: np.ndarray, xb: np.ndarray, mode: str) -> np.ndarray:
    d = int(xa.shape[1])
    b_sz = int(xa.shape[0])
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d)))
    sqrt2 = np.float32(math.sqrt(2.0))
    kron = (xa[:, :, None] * xb[:, None, :]) * inv_sqrt_d
    if mode == "full":
        return kron.reshape(b_sz, d * d)
    if mode == "sym":
        tri_i, tri_j = np.triu_indices(d)
        sym = 0.5 * (kron + np.swapaxes(kron, 1, 2))
        psi = sym[:, tri_i, tri_j]
        psi[:, tri_i != tri_j] *= sqrt2
        return psi
    tri_i, tri_j = np.triu_indices(d, k=1)
    wdg = 0.5 * (kron - np.swapaxes(kron, 1, 2))
    return wdg[:, tri_i, tri_j] * sqrt2


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    print("EXP-04A: Loading 119M WT-103 data/0 (train), data/1 (VAL ONLY), and 119M Dualistic Atlas...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    w_temp = np.power(p1, 0.5)

    # Identify top-320 gauge tokens strictly to compare Content-Word vs Gauge-Word slices!
    p1_ne = p1.copy()
    p1_ne[EOS_ID] = -1.0
    top320 = set(np.argsort(-p1_ne)[:320].tolist())

    # Build unified site frames (d=40 for lags (1,2), d=32 for lags (1,3)) & outgoing Dualistic target frames (D=256)
    raw_site = np.concatenate(
        [
            _unit_rows(atlas["u1_fr"][:, :128].astype(np.float64)),
            _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64)),
            _unit_rows(atlas["u1_pmi"][:, :128].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64)),
            0.55 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    x_site40 = _whiten_sph(raw_site, w_temp, D_KRON12)
    x_site32 = _whiten_sph(raw_site, w_temp, D_KRON13)

    y_fr = _whiten_sph(
        np.concatenate(
            [_unit_rows(atlas["w1_fr"][:, :256].astype(np.float64)), 0.35 * _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64))],
            axis=1,
        ),
        p1,
        D_OUT,
    )
    y_pmi = _whiten_sph(
        np.concatenate(
            [_unit_rows(atlas["w1_pmi"][:, :256].astype(np.float64)), 0.45 * _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64))],
            axis=1,
        ),
        w_temp,
        D_OUT,
    )

    # Deterministic uniformly strided 2.0M valid 4-token training positions across ALL 119M tokens!
    stride_tr = max(1, (wt_train.size - 16) // (N_SAMPLES + 250_000))
    cand = np.arange(4, wt_train.size - 4, stride_tr, dtype=np.int64)
    v_tr = (
        (wt_train[cand] != EOS_ID)
        & (wt_train[cand - 1] != EOS_ID)
        & (wt_train[cand - 2] != EOS_ID)
        & (wt_train[cand - 3] != EOS_ID)
    )
    pos_tr = cand[v_tr][:N_SAMPLES]
    print(f"Sampled {pos_tr.size:,} uniformly strided 4-gram contexts across 119M WT-103 data/0.", flush=True)

    # Fit exact closed-form non-separable 2-site OS Kronecker residual maps:
    #   1. Full Kronecker (lag 1 x lag 2) -> both m-flat (Y_fr) and e-flat (Y_pmi)
    #   2. Sym^2 (order-blind) vs Lambda^2 (pure chiral wedge x_{t-1} ^ x_{t-2}) -> Y_pmi
    #   3. Skip Kronecker (lag 1 x lag 3) -> Y_pmi
    _, m_ent12_fr = _fit_kronecker_residual_map(pos_tr, wt_train, x_site40, y_fr, 1, 2, ridge_scale=0.10, mode="full")
    _, m_ent12_pmi = _fit_kronecker_residual_map(pos_tr, wt_train, x_site40, y_pmi, 1, 2, ridge_scale=0.10, mode="full")
    _, m_sym12_pmi = _fit_kronecker_residual_map(pos_tr, wt_train, x_site40, y_pmi, 1, 2, ridge_scale=0.10, mode="sym")
    _, m_wdg12_pmi = _fit_kronecker_residual_map(pos_tr, wt_train, x_site40, y_pmi, 1, 2, ridge_scale=0.10, mode="wedge")
    _, m_ent13_pmi = _fit_kronecker_residual_map(pos_tr, wt_train, x_site32, y_pmi, 1, 3, ridge_scale=0.12, mode="full")

    # Evaluate strictly on WT-103 data/1 validation (4,880 valid tokens)
    q_hist, q_tgt, vm = _build_val_queries(wt_val)
    n_q = int(q_tgt.size)
    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    yfr_T = np.ascontiguousarray(y_fr.T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(y_pmi.T, dtype=np.float32)

    # Permuted Kronecker negative control (row permutation on m_ent12_pmi)
    rng_c = np.random.default_rng(45001)
    m_ent12_perm = m_ent12_pmi[rng_c.permutation(m_ent12_pmi.shape[0])].copy()

    arms = (
        "0_base_dual4",
        "1_target_schur_and_gate",
        "2_kron12_sym2_only",
        "3_kron12_wedge_chiral_only",
        "4_kron12_full_eflat",
        "5_kron12_dual_mxe",
        "6_kron12_plus_kron13_dual",
        "7_kron12_13_plus_target_schur",
        "C1_ctrl_swapped_order_x2_x1",
        "C2_ctrl_permuted_kron",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}

    def _nll_t1(logits: np.ndarray, t_b: np.ndarray, v_b: np.ndarray) -> tuple[np.ndarray, int]:
        mx = np.max(logits, axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=1))
        tg = logits[np.arange(t_b.size), t_b]
        hits = 0
        for bi in range(t_b.size):
            if v_b[bi] and int(np.sum(logits[bi] > tg[bi])) == 0:
                hits += 1
        return lse - tg, hits

    blk = 128
    for i0 in range(0, n_q, blk):
        i1 = min(n_q, i0 + blk)
        b_sz = i1 - i0
        h_b = q_hist[i0:i1]
        t_b = q_tgt[i0:i1]
        v_b = vm[i0:i1]

        fr_dots, pmi_dots = [], []
        for l_i in range(4):
            tok_l = h_b[:, l_i]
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
        lg_base = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4

        # 1. Target-Side Multi-Lag Schur Intersection Gate (0 extra params! Module 45 / Darboux K1 (.) K2)
        # Positive-part Hadamard intersection across adjacent & skip lags (clipped to stay smooth)
        p1_pos = np.clip(pmi_dots[0], 0.0, 5.0)
        p2_pos = np.clip(pmi_dots[1], 0.0, 4.0)
        p3_pos = np.clip(pmi_dots[2], 0.0, 3.5)
        e_schur_tgt = 0.14 * (p1_pos * p2_pos) + 0.07 * (p1_pos * p3_pos) + 0.05 * (p2_pos * p3_pos)

        # 2. Context-Side 2-Site OS Kronecker Tensor (100% coverage across ALL 50,257 words!)
        w1_t, w2_t, w3_t = h_b[:, 0], h_b[:, 1], h_b[:, 2]
        ok12 = (w1_t >= 0) & (w1_t != EOS_ID) & (w2_t >= 0) & (w2_t != EOS_ID)
        ok13 = (w1_t >= 0) & (w1_t != EOS_ID) & (w3_t >= 0) & (w3_t != EOS_ID)
        x1_40 = x_site40[np.where(ok12, w1_t, 0)]
        x2_40 = x_site40[np.where(ok12, w2_t, 0)]
        x1_32 = x_site32[np.where(ok13, w1_t, 0)]
        x3_32 = x_site32[np.where(ok13, w3_t, 0)]

        psi12_full = _eval_kron_feature(x1_40, x2_40, "full")
        psi12_sym = _eval_kron_feature(x1_40, x2_40, "sym")
        psi12_wdg = _eval_kron_feature(x1_40, x2_40, "wedge")
        psi12_swap = _eval_kron_feature(x2_40, x1_40, "full")  # REVERSED ORDER NEGATIVE CONTROL!
        psi13_full = _eval_kron_feature(x1_32, x3_32, "full")

        # Outgoing Dualistic projections (scaled by 1/D_OUT so inner product is O(1)!)
        sc = 1.0 / float(D_OUT)
        d12_fr = np.clip(((psi12_full @ m_ent12_fr) @ yfr_T).astype(np.float64) * sc, -3.0, 12.0)
        d12_pmi = np.clip(((psi12_full @ m_ent12_pmi) @ ypmi_T).astype(np.float64) * sc, -4.0, 4.0)
        d12_sym = np.clip(((psi12_sym @ m_sym12_pmi) @ ypmi_T).astype(np.float64) * sc, -4.0, 4.0)
        d12_wdg = np.clip(((psi12_wdg @ m_wdg12_pmi) @ ypmi_T).astype(np.float64) * sc, -4.0, 4.0)
        d12_swap = np.clip(((psi12_swap @ m_ent12_pmi) @ ypmi_T).astype(np.float64) * sc, -4.0, 4.0)
        d12_perm = np.clip(((psi12_full @ m_ent12_perm) @ ypmi_T).astype(np.float64) * sc, -4.0, 4.0)
        d13_pmi = np.clip(((psi13_full @ m_ent13_pmi) @ ypmi_T).astype(np.float64) * sc, -3.0, 3.0)

        d12_fr[~ok12] = 0.0
        d12_pmi[~ok12] = 0.0
        d12_sym[~ok12] = 0.0
        d12_wdg[~ok12] = 0.0
        d12_swap[~ok12] = 0.0
        d12_perm[~ok12] = 0.0
        d13_pmi[~ok13] = 0.0

        # Analytical coupling strengths (moderate O(1) scales)
        a_fr_k = 1.4
        b_pmi_k = 1.15
        b_pmi_13 = 0.65

        lg_m_k = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + a_fr_k * d12_fr, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4

        logits_pack = {
            "0_base_dual4": lg_base,
            "1_target_schur_and_gate": lg_base + e_schur_tgt,
            "2_kron12_sym2_only": lg_base + b_pmi_k * d12_sym,
            "3_kron12_wedge_chiral_only": lg_base + b_pmi_k * d12_wdg,
            "4_kron12_full_eflat": lg_base + b_pmi_k * d12_pmi,
            "5_kron12_dual_mxe": lg_m_k + b_pmi_k * d12_pmi,
            "6_kron12_plus_kron13_dual": lg_m_k + b_pmi_k * d12_pmi + b_pmi_13 * d13_pmi,
            "7_kron12_13_plus_target_schur": lg_m_k + b_pmi_k * d12_pmi + b_pmi_13 * d13_pmi + e_schur_tgt,
            "C1_ctrl_swapped_order_x2_x1": lg_base + b_pmi_k * d12_swap,
            "C2_ctrl_permuted_kron": lg_base + b_pmi_k * d12_perm,
        }
        for k, lg in logits_pack.items():
            nl, ht = _nll_t1(lg, t_b, v_b)
            nll[k][i0:i1] = nl
            top1[k] += ht

    # Report overall + Gauge-Word (`w_{t-1} in top 320`) vs Content-Word (`w_{t-1} > 320`)!
    is_gauge = vm & np.array([int(x) in top320 for x in q_hist[:, 0]], dtype=bool)
    is_content = vm & (~is_gauge)
    n_vm = int(np.sum(vm))
    b_all = float(np.mean(nll["0_base_dual4"][vm]))
    b_g = float(np.mean(nll["0_base_dual4"][is_gauge]))
    b_c = float(np.mean(nll["0_base_dual4"][is_content]))

    labels = {
        "0_base_dual4": "0. Base Dualistic 4-Lag (EXP-01)",
        "1_target_schur_and_gate": "1. + Target-Side Schur Gate K1(.)K2 (0 params!)",
        "2_kron12_sym2_only": "2. + Kronecker Sym^2 Only (order-blind)",
        "3_kron12_wedge_chiral_only": "3. + Kronecker Wedge Lambda^2 Only (chiral!)",
        "4_kron12_full_eflat": "4. + Full Kronecker x1 (x) x2 (e-flat, 2.3MB)",
        "5_kron12_dual_mxe": "5. + Dualistic Kronecker (m-flat x e-flat)",
        "6_kron12_plus_kron13_dual": "6. + Dualistic Kron(1,2) + Kron(1,3)",
        "7_kron12_13_plus_target_schur": "7. FULL Schur+Kron(1,2)+(1,3) (100% continuous)",
        "C1_ctrl_swapped_order_x2_x1": "C1. [Ctrl] Swapped Order x2 (x) x1",
        "C2_ctrl_permuted_kron": "C2. [Ctrl] Permuted Kronecker Rows",
    }

    print("\n" + "=" * 100)
    print(f"EXP-04A RESULTS: SCHUR / OS ENTANGLED MULTI-LAG GEOMETRY ({n_vm} valid tok; 0 NNs, 0 tables, 0 archive)")
    print("=" * 100)
    print(f"  {'Arm':<48s} | {'AllPPL':>6s} {'dAll':>7s} {'T1%':>5s} | {'dGauge':>7s} {'dCont':>7s}")
    print("  " + "-" * 92)
    out_arms = {}
    for a in arms:
        ma = float(np.mean(nll[a][vm]))
        mg = float(np.mean(nll[a][is_gauge]))
        mc = float(np.mean(nll[a][is_content]))
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        print(
            f"  {labels[a]:<48s} | {math.exp(ma):6.2f} {ma-b_all:+7.4f} {t1:4.1f}% | {mg-b_g:+7.4f} {mc-b_c:+7.4f}"
        )
        out_arms[a] = {
            "nll": ma, "ppl": math.exp(ma), "delta_all": ma - b_all,
            "top1_pct": t1, "delta_gauge": mg - b_g, "delta_content": mc - b_c,
        }

    out_json = Path(__file__).resolve().parent / "exp04a_schur_os_entangled_multilag.json"
    out_json.write_text(
        json.dumps(
            {
                "n_valid": n_vm,
                "n_gauge_slice": int(np.sum(is_gauge)),
                "n_content_slice": int(np.sum(is_content)),
                "d_kron12": D_KRON12,
                "d_kron13": D_KRON13,
                "d_out": D_OUT,
                "n_train_samples": int(pos_tr.size),
                "elapsed_s": time.perf_counter() - t0,
                "arms": out_arms,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved EXP-04A JSON -> {out_json} (total elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
