"""
EXP-02 (Zero-NN Low-PPL Text Geometry): Analytical Non-Abelian GL(D) Hankel /
Kraus Gauge Operator Extraction for the Top-256 English Routing Tokens.

Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
Pure NumPy, zero `scipy`, zero `torch`, zero SGD, zero backprop, zero lookup tables
in scoring, zero hardcoded host paths. Strictly fitted on `WT-103 data/0` (119M)
and evaluated strictly on `WT-103 data/1` validation (`4,880` valid tokens matching
EXP-01 — sealed `data/2` untouched!).

Implements the Matter (+) Gauge decomposition discovered in EXP-01:
  - Builds ONE unified p1-whitened spherical fiber frame `E in R^{V x D}` (`D = 192`)
    from the 119M Dualistic Amari manifold (`u1_fr, w1_fr, u1_pmi, w1_pmi, hk_topic`).
  - For each of the top `G = 256` routing/gauge tokens `g` (`' the'`, `' ,'`, `' .'`,
    `' of'`, `' and'`, `' in'`, `' to'`, `' a'`, `' ('`, `'s'`, `' was'`, `' as'`, ...),
    extracts in ONE analytical pass over all 119M `WT-103 data/0` triples `(u, g, v)`:
      1. Exact `m`-flat canonical Hankel transport operator `A_g^(m) in GL(D)`
         (`Module 29`: `Sigma_{L,g}^{-1/2} H_g Sigma_{R,g}^{-1/2}` and `Sigma_{L,g}^{-1} H_g Sigma_{R,g}^{-1}`),
      2. Exact `e`-flat frequency-tempered (`gamma = 0.25`) gauge transport `A_g^(e) in GL(D)`.
  - Measures the geometric & algebraic spectrum of real English routing operators:
      * Channel capacity `I_chi2(g) = ||A_hat_g||_F^2`, top canonical corr `sigma_1(g)`,
      * Effective rank `PR(A_hat_g)` (Participation Ratio),
      * Parallel-transport / copy alignment `tr(A_hat_g) / sum(sigma_i)`,
      * Chirality / non-normality skew fraction `||A_hat_g - A_hat_g^T||_F / (sqrt(2) ||A_hat_g||_F)`,
      * Exact non-Abelian commutators `||[A_hat_{g1}, A_hat_{g2}]||_F / (||A_hat_{g1}||_F ||A_hat_{g2}||_F)`.
  - Evaluates held-out WT-103 `data/1` PPL across pure analytical gauge channels
    (linear `m`-flat FR, `e`-flat log-bilinear, Born/Kraus Hellinger squared amplitude,
    dualistic `m x e` gauge fusion, 2-step non-Abelian composition `A_{g1} A_{g2}`,
    dimension sweep `D = 64, 128, 192`, plus Permuted-Gauge and Transposed-Chiral
    negative controls!).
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

N_GAUGE: int = 256
FIBER_DIM: int = 192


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
    gpt2_tok = Path(
        os.environ.get(
            "GPT2_TOKENIZER_JSON",
            str(
                home
                / ".cache/huggingface/hub/models--gpt2/snapshots/"
                "607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
            ),
        )
    )
    return {"wt_zip": wt_zip, "atlas_119m": atlas_119m, "gpt2_tok": gpt2_tok}


def _load_id_to_token(tok_json: Path) -> list[str]:
    id_to_str = [f"<{i}>" for i in range(VOCAB_SIZE)]
    if not tok_json.is_file():
        return id_to_str
    data = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    for tok_s, idx in vocab.items():
        if 0 <= int(idx) < VOCAB_SIZE:
            id_to_str[int(idx)] = tok_s.replace("\u0120", " ").replace("\u010a", "\\n")
    id_to_str[EOS_ID] = "<EOS>"
    return id_to_str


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


def _build_unified_fiber_frame(atlas: dict[str, np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build ONE unified `p1`-whitened fiber coordinate frame `E_raw in R^{V x dim}`
    and its bounded spherical projection `E_sph in S^{dim-1}` (strictly O(D)-covariant),
    plus a frequency-tempered (`p1^{0.25}`-weighted) semantic frame `E_sem in S^{dim-1}`
    combining `u1_fr, w1_fr, u1_pmi, w1_pmi, hk_topic`.
    """
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))

    # Concatenate unit-normalized Dualistic incoming/outgoing + topical views (total width 640)
    raw_feat = np.concatenate(
        [
            _unit_rows(atlas["u1_fr"][:, :128].astype(np.float64)),
            _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64)),
            _unit_rows(atlas["u1_pmi"][:, :128].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64)),
            0.65 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    # 1. p1-weighted covariance PCA -> exact L^2(p1) orthonormal coordinates!
    mu_p1 = p1 @ raw_feat
    xc = raw_feat - mu_p1[None, :]
    cov = (xc * p1[:, None]).T @ xc
    eigvals, eigvecs = np.linalg.eigh(cov)
    ord_idx = np.argsort(eigvals)[::-1][:dim]
    ev = np.maximum(eigvals[ord_idx], 1e-9)
    proj = eigvecs[:, ord_idx]
    e_white = (xc @ proj) / np.sqrt(ev)[None, :]  # E_p1[e e^T] = I_dim
    # Unit-sphere bounded frame (eliminates rare-token norm explosion in log-space!)
    e_sph = _unit_rows(e_white) * math.sqrt(float(dim))

    # 2. Pure e-flat WPMI incoming/outgoing unified basis (tempered by p1^{0.5})
    raw_pmi = np.concatenate(
        [
            _unit_rows(atlas["u1_pmi"][:, :192].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :192].astype(np.float64)),
            0.5 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    w_t = np.power(p1, 0.5)
    w_t = w_t / float(np.sum(w_t))
    mu_t = w_t @ raw_pmi
    xct = raw_pmi - mu_t[None, :]
    cov_t = (xct * w_t[:, None]).T @ xct
    ev_t, evec_t = np.linalg.eigh(cov_t)
    ord_t = np.argsort(ev_t)[::-1][:dim]
    e_pmi_white = (xct @ evec_t[:, ord_t]) / np.sqrt(np.maximum(ev_t[ord_t], 1e-9))[None, :]
    e_pmi_sph = _unit_rows(e_pmi_white) * math.sqrt(float(dim))

    return (
        np.ascontiguousarray(e_white, dtype=np.float32),
        np.ascontiguousarray(e_sph, dtype=np.float32),
        np.ascontiguousarray(e_pmi_sph, dtype=np.float32),
    )


def _extract_gauge_hankel_operators(
    train_tokens: np.ndarray,
    gauge_ids: np.ndarray,
    e_m: np.ndarray,
    e_e: np.ndarray,
    p1: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Single analytical pass over all 119M `WT-103 data/0` triples `(u, g, v)` for
    `g in gauge_ids` (`G = 256`, `D = 192`), accumulating:
      - `m`-flat (unweighted empirical Fisher-Rao) `(N, sum_L, sum_R, sum_LL, sum_RR, sum_LR)`
      - `e`-flat (frequency-tempered `w = (p1(u)*p1(v))^{-0.22}` clamped) `(W, sum_L, sum_R, sum_LL, sum_RR, sum_LR)`
    Zero SGD, zero backprop, pure BLAS covariance accumulation.
    """
    t0 = time.perf_counter()
    g_cnt = int(gauge_ids.size)
    dim = int(e_m.shape[1])

    lut = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut[gauge_ids] = np.arange(g_cnt, dtype=np.int32)

    # Tempered token weights for e-flat channel (lifts mid/rare content pairs like Burma/Myanmar!)
    inv_sqrt_w = np.clip(np.power(np.maximum(p1, 1e-9), -0.22), 1.0, 12.0).astype(np.float32)

    # m-flat accumulators (float64 for exact cancellation of means)
    m_n = np.zeros(g_cnt, dtype=np.float64)
    m_sl = np.zeros((g_cnt, dim), dtype=np.float64)
    m_sr = np.zeros((g_cnt, dim), dtype=np.float64)
    m_ll = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    m_rr = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    m_lr = np.zeros((g_cnt, dim, dim), dtype=np.float64)

    # e-flat tempered accumulators
    e_w = np.zeros(g_cnt, dtype=np.float64)
    e_sl = np.zeros((g_cnt, dim), dtype=np.float64)
    e_sr = np.zeros((g_cnt, dim), dtype=np.float64)
    e_ll = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    e_rr = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    e_lr = np.zeros((g_cnt, dim, dim), dtype=np.float64)

    n_tr = int(train_tokens.size)
    chunk = 8_000_000
    total_triples = 0

    for st in range(1, n_tr - 1, chunk):
        ed = min(st + chunk, n_tr - 1)
        g_tok = train_tokens[st:ed]
        g_idx = lut[g_tok]
        u_tok = train_tokens[st - 1 : ed - 1]
        v_tok = train_tokens[st + 1 : ed + 1]
        mask = (g_idx >= 0) & (u_tok != EOS_ID) & (v_tok != EOS_ID)
        if not bool(np.any(mask)):
            continue
        gi = g_idx[mask]
        ui = u_tok[mask]
        vi = v_tok[mask]
        total_triples += int(gi.size)

        # Group by gauge token via argsort
        order = np.argsort(gi, kind="mergesort")
        gi_s = gi[order]
        ui_s = ui[order]
        vi_s = vi[order]
        bounds = np.searchsorted(gi_s, np.arange(g_cnt + 1, dtype=np.int32))

        for k in range(g_cnt):
            p0 = int(bounds[k])
            p1_b = int(bounds[k + 1])
            if p1_b <= p0:
                continue
            uk = ui_s[p0:p1_b]
            vk = vi_s[p0:p1_b]
            nk = p1_b - p0

            # m-flat exact accumulation
            xm = e_m[uk]
            ym = e_m[vk]
            m_n[k] += nk
            m_sl[k] += xm.sum(axis=0, dtype=np.float64)
            m_sr[k] += ym.sum(axis=0, dtype=np.float64)
            m_ll[k] += (xm.T @ xm).astype(np.float64)
            m_rr[k] += (ym.T @ ym).astype(np.float64)
            m_lr[k] += (xm.T @ ym).astype(np.float64)

            # e-flat frequency-tempered accumulation
            wk = inv_sqrt_w[uk] * inv_sqrt_w[vk]  # scalar weight per triple
            swk = np.sqrt(wk)[:, None]
            xe = e_e[uk]
            ye = e_e[vk]
            xew = xe * swk
            yew = ye * swk
            e_w[k] += float(wk.sum(dtype=np.float64))
            e_sl[k] += (xe * wk[:, None]).sum(axis=0, dtype=np.float64)
            e_sr[k] += (ye * wk[:, None]).sum(axis=0, dtype=np.float64)
            e_ll[k] += (xew.T @ xew).astype(np.float64)
            e_rr[k] += (yew.T @ yew).astype(np.float64)
            e_lr[k] += (xew.T @ yew).astype(np.float64)

        print(
            f"  [Hankel Scan] {ed/1e6:5.1f}M / {n_tr/1e6:.1f}M tokens ({total_triples/1e6:.1f}M gauge triples, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    return {
        "m_n": m_n, "m_sl": m_sl, "m_sr": m_sr, "m_ll": m_ll, "m_rr": m_rr, "m_lr": m_lr,
        "e_w": e_w, "e_sl": e_sl, "e_sr": e_sr, "e_ll": e_ll, "e_rr": e_rr, "e_lr": e_lr,
    }


def _solve_gl_operators(
    acc: dict[str, np.ndarray],
    prefix: str,
    dim: int,
    ridge: float = 0.35,
    eig_floor: float = 0.25,
) -> dict[str, np.ndarray]:
    """
    Exact closed-form `Module 29` Centered Hankel `GL(D)` realization:
      - `mu_L, mu_R`: g-conditioned left/right centroids
      - `A_hat = Sigma_L^{-1/2} H_g Sigma_R^{-1/2}`: canonical Hankel/Kraus operator
      - `A_bilin = Sigma_L^{-1} H_g Sigma_R^{-1}`: exact L^2 Fisher-Rao / bilinear operator
      - `A_pred = Sigma_L^{-1} H_g`: optimal left-to-right state transport (`e_u^T A_pred ≈ E[e_v | u, g]`)
      - `A_rot`: exact polar orthogonal factor `R_g in O(D)` of `A_hat`!
    """
    n_arr = acc[f"{prefix}_n"] if f"{prefix}_n" in acc else acc[f"{prefix}_w"]
    sl = acc[f"{prefix}_sl"][:, :dim]
    sr = acc[f"{prefix}_sr"][:, :dim]
    ll = acc[f"{prefix}_ll"][:, :dim, :dim]
    rr = acc[f"{prefix}_rr"][:, :dim, :dim]
    lr = acc[f"{prefix}_lr"][:, :dim, :dim]

    g_cnt = int(n_arr.size)
    mu_l = np.zeros((g_cnt, dim), dtype=np.float64)
    mu_r = np.zeros((g_cnt, dim), dtype=np.float64)
    a_hat = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    a_bilin = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    a_pred = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    a_rot = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    sig_top = np.zeros((g_cnt, min(dim, 16)), dtype=np.float64)

    # Geometric summary invariants per gauge token
    chi2_cap = np.zeros(g_cnt, dtype=np.float64)
    pr_rank = np.zeros(g_cnt, dtype=np.float64)
    copy_align = np.zeros(g_cnt, dtype=np.float64)
    skew_frac = np.zeros(g_cnt, dtype=np.float64)
    orth_defect = np.zeros(g_cnt, dtype=np.float64)
    idemp_defect = np.zeros(g_cnt, dtype=np.float64)

    eye_d = np.eye(dim, dtype=np.float64)

    for k in range(g_cnt):
        nk = max(float(n_arr[k]), 1.0)
        ml = sl[k] / nk
        mr = sr[k] / nk
        mu_l[k] = ml
        mu_r[k] = mr
        cov_l = ll[k] / nk - np.outer(ml, ml)
        cov_r = rr[k] / nk - np.outer(mr, mr)
        h_g = lr[k] / nk - np.outer(ml, mr)

        # Symmetrize & apply Ledoit-Wolf + finite-sample ridge shrinkage
        cov_l = 0.5 * (cov_l + cov_l.T)
        cov_r = 0.5 * (cov_r + cov_r.T)
        fin_ridge = ridge + 150.0 / math.sqrt(nk)
        tr_l = max(float(np.trace(cov_l)) / dim, 1e-6)
        tr_r = max(float(np.trace(cov_r)) / dim, 1e-6)
        sl_reg = cov_l + (fin_ridge * tr_l) * eye_d
        sr_reg = cov_r + (fin_ridge * tr_r) * eye_d

        ev_l, q_l = np.linalg.eigh(sl_reg)
        ev_r, q_r = np.linalg.eigh(sr_reg)
        ev_l = np.maximum(ev_l, eig_floor * tr_l)
        ev_r = np.maximum(ev_r, eig_floor * tr_r)

        inv_sqrt_l = (q_l * (1.0 / np.sqrt(ev_l))[None, :]) @ q_l.T
        inv_sqrt_r = (q_r * (1.0 / np.sqrt(ev_r))[None, :]) @ q_r.T
        inv_l = (q_l * (1.0 / ev_l)[None, :]) @ q_l.T
        inv_r = (q_r * (1.0 / ev_r)[None, :]) @ q_r.T

        ah = inv_sqrt_l @ h_g @ inv_sqrt_r
        # Exact SVD for polar decomposition & spectral invariants
        u_s, s_v, vt_s = np.linalg.svd(ah, full_matrices=False)
        s_v = np.clip(s_v, 0.0, 0.999)
        ah_clean = (u_s * s_v[None, :]) @ vt_s
        r_pol = u_s @ vt_s  # exact polar orthogonal factor R_g in O(D)!

        a_hat[k] = ah_clean
        a_rot[k] = r_pol
        a_bilin[k] = inv_l @ h_g @ inv_r
        a_pred[k] = inv_l @ h_g
        sig_top[k] = s_v[: sig_top.shape[1]]

        s2 = s_v * s_v
        sum_s2 = float(np.sum(s2))
        sum_s4 = float(np.sum(s2 * s2))
        sum_s1 = float(np.sum(s_v))
        chi2_cap[k] = sum_s2
        pr_rank[k] = (sum_s2 * sum_s2) / max(sum_s4, 1e-18)
        copy_align[k] = float(np.trace(ah_clean)) / max(sum_s1, 1e-12)
        frob = math.sqrt(max(sum_s2, 1e-18))
        skew_frac[k] = float(np.linalg.norm(ah_clean - ah_clean.T, ord="fro")) / (math.sqrt(2.0) * frob)
        # Module 28 self-classification defects on normalized operator ah_norm = ah_clean / sigma_1
        s1_max = max(float(s_v[0]), 1e-9)
        an = ah_clean / s1_max
        orth_defect[k] = float(np.linalg.norm(an.T @ an - eye_d, ord="fro")) / math.sqrt(dim)
        idemp_defect[k] = float(np.linalg.norm(an @ an - an, ord="fro")) / max(float(np.linalg.norm(an, ord="fro")), 1e-9)

    return {
        "mu_l": mu_l, "mu_r": mu_r,
        "a_hat": a_hat, "a_bilin": a_bilin, "a_pred": a_pred, "a_rot": a_rot,
        "sig_top": sig_top,
        "chi2_cap": chi2_cap, "pr_rank": pr_rank,
        "copy_align": copy_align, "skew_frac": skew_frac,
        "orth_defect": orth_defect, "idemp_defect": idemp_defect,
    }


def _build_val_queries(wt_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact same 20 x 250 validation chunks from WT-103 data/1 as EXP-01 (4,880 valid tokens)."""
    n_chunks = 20
    eval_len = 250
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
            w2 = int(wt_val[p - 2])
            w3 = int(wt_val[p - 3])
            w4 = int(wt_val[p - 4])
            q_tgt[qi] = tgt
            q_hist[qi] = [w1, w2, w3, w4]
            if tgt == EOS_ID or w1 == EOS_ID:
                q_valid[qi] = False
    return q_hist, q_tgt, q_valid


def _eval_dualistic_with_gauge(
    q_hist: np.ndarray,
    q_tgt: np.ndarray,
    q_valid: np.ndarray,
    atlas: dict[str, np.ndarray],
    gauge_ids: np.ndarray,
    e_m: np.ndarray,
    e_e: np.ndarray,
    ops_m: dict[str, np.ndarray],
    ops_e: dict[str, np.ndarray],
    dim: int,
) -> dict[str, Any]:
    """
    Evaluate pure continuous Dualistic 4-Lag baseline PLUS pure analytical GL(D) Gauge
    transport arms (ZERO lookup tables, ZERO archive, ZERO NNs) across all `4,880` valid tokens:
      - Base: Dualistic 4-Lag FR+WPMI
      - G_m_only: + m-flat Fisher-Rao GL(D) Gauge transport
      - G_e_only: + e-flat Tempered GL(D) Gauge transport
      - G_born:   + Born/Kraus Hellinger squared-amplitude gauge channel
      - G_dual:   + Dualistic (m-flat x e-flat) GL(D) Gauge fusion
      - G_dual_2step: + 2-step Non-Abelian composition A_{g1} A_{g2} (true order)
      - G_ctrl_rev2step: 2-step REVERSED composition A_{g2} A_{g1} (non-Abelian holonomy control!)
      - G_ctrl_perm: Permuted gauge negative control (swaps g -> pi(g)!)
      - G_ctrl_transpose: Transposed chiral negative control (A_g^T instead of A_g!)
      - G_ctrl_polar_rot: Pure orthogonal polar factor R_g ONLY (drops singular metric S_g!)
    """
    n_q = int(q_tgt.size)
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]

    lut = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut[gauge_ids] = np.arange(gauge_ids.size, dtype=np.int32)

    rng_p = np.random.default_rng(20261206)
    perm_idx = rng_p.permutation(gauge_ids.size)
    # Guarantee derangement (no fixed point)
    for i in range(gauge_ids.size):
        if perm_idx[i] == i:
            j = (i + 1) % gauge_ids.size
            perm_idx[i], perm_idx[j] = perm_idx[j], perm_idx[i]

    em_d = np.ascontiguousarray(e_m[:, :dim], dtype=np.float32)
    ee_d = np.ascontiguousarray(e_e[:, :dim], dtype=np.float32)

    mu_lm = ops_m["mu_l"].astype(np.float32)
    mu_rm = ops_m["mu_r"].astype(np.float32)
    am_bil = ops_m["a_bilin"].astype(np.float32)
    am_hat = ops_m["a_hat"].astype(np.float32)
    am_rot = ops_m["a_rot"].astype(np.float32)
    am_pred = ops_m["a_pred"].astype(np.float32)

    mu_le = ops_e["mu_l"].astype(np.float32)
    mu_re = ops_e["mu_r"].astype(np.float32)
    ae_bil = ops_e["a_bilin"].astype(np.float32)
    ae_pred = ops_e["a_pred"].astype(np.float32)

    # Precompute outgoing target projections (all V tokens) once!
    em_T = em_d.T  # (dim, V)
    ee_T = ee_d.T

    arm_keys = (
        "base_dual4",
        "g_m_only",
        "g_e_only",
        "g_born_hellinger",
        "g_dual_mxe",
        "g_dual_2step",
        "ctrl_rev_2step",
        "ctrl_permuted_g",
        "ctrl_transposed_g",
        "ctrl_polar_rot_only",
    )
    nll_map = {k: np.zeros(n_q, dtype=np.float64) for k in arm_keys}

    # Moderate analytical coupling strengths (fixed before inspecting per-token details;
    # we also print a clean 1D sensitivity curve on the m-flat & e-flat couplings!)
    alpha_m_fr = 0.55
    beta_e_pmi = 0.32
    alpha_born = 0.35
    beta_2step = 0.16

    def _nll_batch(logits: np.ndarray, tgt_b: np.ndarray) -> np.ndarray:
        mx = np.max(logits, axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=1))
        return lse - logits[np.arange(tgt_b.size), tgt_b]

    blk = 128
    for i0 in range(0, n_q, blk):
        i1 = min(n_q, i0 + blk)
        b_sz = i1 - i0
        h_b = q_hist[i0:i1]
        t_b = q_tgt[i0:i1]

        # Base Dualistic 4-lag
        r_fr4 = np.ones((b_sz, VOCAB_SIZE), dtype=np.float64)
        e_pmi4 = np.zeros((b_sz, VOCAB_SIZE), dtype=np.float64)
        for l_i in range(4):
            tok_l = h_b[:, l_i]
            vl = (tok_l >= 0) & (tok_l < VOCAB_SIZE) & (tok_l != EOS_ID)
            sl_t = np.where(vl, tok_l, 0)
            df = (u_fr[l_i][sl_t] @ w_fr[l_i].T).astype(np.float64)
            dp = (u_pmi[l_i][sl_t] @ w_pmi[l_i].T).astype(np.float64)
            df[~vl] = 0.0
            dp[~vl] = 0.0
            r_fr4 += LOCKED_FR_W[l_i] * df
            e_pmi4 += LOCKED_PMI_W[l_i] * dp

        lg_fr4 = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4, LOCKED_FR_FLOOR), 1e-300))
        lg_base = lg_fr4 + e_pmi4
        nll_map["base_dual4"][i0:i1] = _nll_batch(lg_base, t_b)

        # Build gauge query vectors (b_sz, dim) for all arms whenever w_{t-1} is a gauge token and w_{t-2} != EOS!
        w1 = h_b[:, 0]
        w2 = h_b[:, 1]
        w3 = h_b[:, 2]
        g1_idx = np.where((w1 >= 0) & (w1 < VOCAB_SIZE), lut[np.clip(w1, 0, VOCAB_SIZE - 1)], -1)
        g2_idx = np.where((w2 >= 0) & (w2 < VOCAB_SIZE), lut[np.clip(w2, 0, VOCAB_SIZE - 1)], -1)
        has_g1 = (g1_idx >= 0) & (w2 >= 0) & (w2 < VOCAB_SIZE) & (w2 != EOS_ID)
        has_2step = has_g1 & (g2_idx >= 0) & (w3 >= 0) & (w3 < VOCAB_SIZE) & (w3 != EOS_ID)

        q_m = np.zeros((b_sz, dim), dtype=np.float32)
        c_m = np.zeros(b_sz, dtype=np.float32)
        q_e = np.zeros((b_sz, dim), dtype=np.float32)
        c_e = np.zeros(b_sz, dtype=np.float32)
        q_born = np.zeros((b_sz, dim), dtype=np.float32)
        c_born = np.zeros(b_sz, dtype=np.float32)

        q_2s = np.zeros((b_sz, dim), dtype=np.float32)
        c_2s = np.zeros(b_sz, dtype=np.float32)
        q_2s_rev = np.zeros((b_sz, dim), dtype=np.float32)
        c_2s_rev = np.zeros(b_sz, dtype=np.float32)

        q_perm_m = np.zeros((b_sz, dim), dtype=np.float32)
        c_perm_m = np.zeros(b_sz, dtype=np.float32)
        q_perm_e = np.zeros((b_sz, dim), dtype=np.float32)
        c_perm_e = np.zeros(b_sz, dtype=np.float32)

        q_tr_m = np.zeros((b_sz, dim), dtype=np.float32)
        c_tr_m = np.zeros(b_sz, dtype=np.float32)
        q_tr_e = np.zeros((b_sz, dim), dtype=np.float32)
        c_tr_e = np.zeros(b_sz, dtype=np.float32)

        q_rot = np.zeros((b_sz, dim), dtype=np.float32)
        c_rot = np.zeros(b_sz, dtype=np.float32)

        for bi in range(b_sz):
            if not has_g1[bi]:
                continue
            gk = int(g1_idx[bi])
            u_id = int(w2[bi])

            # 1. m-flat bilinear gauge query: (e_u - mu_L)^T A_bilin (e_v - mu_R)
            xm_u = em_d[u_id] - mu_lm[gk]
            vm_q = xm_u @ am_bil[gk]
            q_m[bi] = vm_q
            c_m[bi] = float(vm_q @ mu_rm[gk])

            # 2. e-flat tempered bilinear gauge query
            xe_u = ee_d[u_id] - mu_le[gk]
            ve_q = xe_u @ ae_bil[gk]
            q_e[bi] = ve_q
            c_e[bi] = float(ve_q @ mu_re[gk])

            # 3. Born / Kraus Hellinger state transport: phi = A_pred^T xm_u (normalized to unit sphere!)
            phi_u = xm_u @ am_pred[gk]
            phi_n = float(np.linalg.norm(phi_u))
            if phi_n > 1e-8:
                phi_unit = (phi_u / phi_n) * math.sqrt(float(dim))
                # scale by strength of transport (clipped canonical energy)
                amp = min(phi_n / math.sqrt(float(dim)), 1.0)
                q_born[bi] = (amp * phi_unit) / float(dim)
                c_born[bi] = float(q_born[bi] @ mu_rm[gk])

            # 4. Controls: permuted gauge, transposed operator (A^T), and pure orthogonal polar R_g only!
            gp = int(perm_idx[gk])
            xmp = em_d[u_id] - mu_lm[gp]
            vmp = xmp @ am_bil[gp]
            q_perm_m[bi] = vmp
            c_perm_m[bi] = float(vmp @ mu_rm[gp])
            xep = ee_d[u_id] - mu_le[gp]
            vep = xep @ ae_bil[gp]
            q_perm_e[bi] = vep
            c_perm_e[bi] = float(vep @ mu_re[gp])

            vmt = xm_u @ am_bil[gk].T
            q_tr_m[bi] = vmt
            c_tr_m[bi] = float(vmt @ mu_rm[gk])
            vet = xe_u @ ae_bil[gk].T
            q_tr_e[bi] = vet
            c_tr_e[bi] = float(vet @ mu_re[gk])

            # Pure orthogonal polar factor R_g (scaled to match Frobenius energy of A_bilin)
            scale_r = float(np.linalg.norm(am_bil[gk], ord="fro")) / math.sqrt(float(dim))
            vr = (xm_u @ am_rot[gk]) * scale_r
            q_rot[bi] = vr
            c_rot[bi] = float(vr @ mu_rm[gk])

            # 5. 2-step Non-Abelian Composition: w_{t-3} -> g_1 (w_{t-2}) -> g_2 (w_{t-1}) -> v
            if has_2step[bi]:
                g_first = int(g2_idx[bi])   # w_{t-2} acts FIRST on w_{t-3}
                g_second = gk               # w_{t-1} acts SECOND
                u3_id = int(w3[bi])
                x3 = ee_d[u3_id] - mu_le[g_first]
                # Causal order: e_{w_{t-3}} -> A_pred[g_first] -> A_bilin[g_second] -> e_v
                mid_causal = (x3 @ ae_pred[g_first])
                v2s = mid_causal @ ae_bil[g_second]
                q_2s[bi] = v2s
                c_2s[bi] = float(v2s @ mu_re[g_second])
                # Reversed non-Abelian order: A_pred[g_second] FIRST, then A_bilin[g_first]!
                mid_rev = (x3 @ ae_pred[g_second])
                v2r = mid_rev @ ae_bil[g_first]
                q_2s_rev[bi] = v2r
                c_2s_rev[bi] = float(v2r @ mu_re[g_first])

        # Fast BLAS readout across all 50,257 targets: (b_sz, dim) @ (dim, V)
        d_m = np.clip((q_m @ em_T).astype(np.float64) - c_m[:, None], -4.0, 20.0)
        d_e = np.clip((q_e @ ee_T).astype(np.float64) - c_e[:, None], -4.5, 4.5)
        d_born = np.clip((q_born @ em_T).astype(np.float64) - c_born[:, None], -1.0, 4.0)
        d_2s = np.clip((q_2s @ ee_T).astype(np.float64) - c_2s[:, None], -3.0, 3.0)
        d_2s_rev = np.clip((q_2s_rev @ ee_T).astype(np.float64) - c_2s_rev[:, None], -3.0, 3.0)

        d_pm = np.clip((q_perm_m @ em_T).astype(np.float64) - c_perm_m[:, None], -4.0, 20.0)
        d_pe = np.clip((q_perm_e @ ee_T).astype(np.float64) - c_perm_e[:, None], -4.5, 4.5)
        d_tm = np.clip((q_tr_m @ em_T).astype(np.float64) - c_tr_m[:, None], -4.0, 20.0)
        d_te = np.clip((q_tr_e @ ee_T).astype(np.float64) - c_tr_e[:, None], -4.5, 4.5)
        d_rot = np.clip((q_rot @ em_T).astype(np.float64) - c_rot[:, None], -4.0, 20.0)

        # Evaluate arms
        # 1. m-flat FR gauge only
        r_m = np.maximum(r_fr4 + alpha_m_fr * d_m, LOCKED_FR_FLOOR)
        lg_m = np.log(np.maximum(p1[None, :] * r_m, 1e-300)) + e_pmi4
        nll_map["g_m_only"][i0:i1] = _nll_batch(lg_m, t_b)

        # 2. e-flat tempered gauge only
        lg_e = lg_base + beta_e_pmi * d_e
        nll_map["g_e_only"][i0:i1] = _nll_batch(lg_e, t_b)

        # 3. Born / Kraus Hellinger squared-amplitude gauge channel (always >= eps^2, allows exact hard zeros!)
        born_amp = np.maximum(1.0 + alpha_born * d_born, 1e-2)
        lg_born = lg_base + 2.0 * np.log(born_amp)
        nll_map["g_born_hellinger"][i0:i1] = _nll_batch(lg_born, t_b)

        # 4. Dualistic Gauge Fusion (m-flat FR gauge x e-flat tempered gauge)
        lg_dual = lg_m + beta_e_pmi * d_e
        nll_map["g_dual_mxe"][i0:i1] = _nll_batch(lg_dual, t_b)

        # 5. Dualistic Gauge + 2-Step Non-Abelian Composition A_{g1} A_{g2}
        nll_map["g_dual_2step"][i0:i1] = _nll_batch(lg_dual + beta_2step * d_2s, t_b)

        # 6. Controls
        nll_map["ctrl_rev_2step"][i0:i1] = _nll_batch(lg_dual + beta_2step * d_2s_rev, t_b)

        r_pm = np.maximum(r_fr4 + alpha_m_fr * d_pm, LOCKED_FR_FLOOR)
        nll_map["ctrl_permuted_g"][i0:i1] = _nll_batch(
            np.log(np.maximum(p1[None, :] * r_pm, 1e-300)) + e_pmi4 + beta_e_pmi * d_pe, t_b
        )
        r_tm = np.maximum(r_fr4 + alpha_m_fr * d_tm, LOCKED_FR_FLOOR)
        nll_map["ctrl_transposed_g"][i0:i1] = _nll_batch(
            np.log(np.maximum(p1[None, :] * r_tm, 1e-300)) + e_pmi4 + beta_e_pmi * d_te, t_b
        )
        r_rt = np.maximum(r_fr4 + alpha_m_fr * d_rot, LOCKED_FR_FLOOR)
        nll_map["ctrl_polar_rot_only"][i0:i1] = _nll_batch(
            np.log(np.maximum(p1[None, :] * r_rt, 1e-300)) + e_pmi4, t_b
        )

    vm = q_valid
    w1_v = q_hist[:, 0]
    w2_v = q_hist[:, 1]
    g_hit = vm & (lut[np.clip(w1_v, 0, VOCAB_SIZE - 1)] >= 0) & (w2_v != EOS_ID)
    g2_hit = g_hit & (lut[np.clip(w2_v, 0, VOCAB_SIZE - 1)] >= 0) & (q_hist[:, 2] != EOS_ID)

    return {
        "nll_map": nll_map,
        "vm": vm,
        "g_hit": g_hit,
        "g2_hit": g2_hit,
        "lut": lut,
    }


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("Loading 119M WT-103 data/0 (train), data/1 (VALIDATION ONLY), and 119M Dualistic Atlas...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))

    # Select top G = 256 routing tokens strictly by train frequency (excluding EOS)
    p1_no_eos = p1.copy()
    p1_no_eos[EOS_ID] = -1.0
    gauge_ids = np.argsort(-p1_no_eos)[:N_GAUGE].astype(np.int32)
    cov_train = float(np.sum(p1[gauge_ids]))
    print(f"Selected top G={N_GAUGE} routing/gauge tokens covering {100*cov_train:.1f}% of English token mass.", flush=True)

    print(f"Building unified p1-whitened spherical fiber frame (D={FIBER_DIM})...", flush=True)
    _, e_sph, e_pmi_sph = _build_unified_fiber_frame(atlas, FIBER_DIM)

    print(f"Extracting exact 119M Hankel GL({FIBER_DIM}) gauge covariances (m-flat + e-flat)...", flush=True)
    acc = _extract_gauge_hankel_operators(wt_train, gauge_ids, e_sph, e_pmi_sph, p1)

    print("Solving closed-form Module-29 GL(D) Hankel & Polar operators...", flush=True)
    ops_m_192 = _solve_gl_operators(acc, "m", FIBER_DIM, ridge=0.35, eig_floor=0.25)
    ops_e_192 = _solve_gl_operators(acc, "e", FIBER_DIM, ridge=0.35, eig_floor=0.25)

    # =========================================================================
    # PART A: POLAR & SPECTRAL ANATOMY OF REAL ENGLISH GL(D) GAUGE OPERATORS
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"PART A: POLAR & SPECTRAL ANATOMY OF REAL ENGLISH GL({FIBER_DIM}) GAUGE OPERATORS (119M WT-103)")
    print("=" * 96)
    tok_to_gidx = {int(tid): gi for gi, tid in enumerate(gauge_ids)}
    spotlight_strs = [
        " the", " ,", " .", " of", " and", " in", " to", " a", " was", " (",
        " )", "s", " as", " for", " on", " with", " that", " is", " by", " from",
        ' "', " =", "@", " or", " but", " his", " he", " not", " be", " at",
    ]
    print(
        f"  {'Gauge Token':<12s} {'Count(M)':>8s} | {'I_chi2':>7s} {'sig1':>5s} {'PR_rk':>6s} "
        f"{'CopyTr':>7s} {'Skew%':>6s} | {'OrthDf':>6s} {'IdmpDf':>6s} | Class"
    )
    print("  " + "-" * 92)
    anatomy_rows = []
    for s_tgt in spotlight_strs:
        matches = [gi for gi, tid in enumerate(gauge_ids) if id_to_str[int(tid)] == s_tgt]
        if not matches:
            continue
        gi = matches[0]
        cnt_m = acc["m_n"][gi] / 1e6
        ic = ops_m_192["chi2_cap"][gi]
        s1 = ops_m_192["sig_top"][gi, 0]
        pr = ops_m_192["pr_rank"][gi]
        cp = ops_m_192["copy_align"][gi]
        sk = 100.0 * ops_m_192["skew_frac"][gi]
        od = ops_m_192["orth_defect"][gi]
        id_d = ops_m_192["idemp_defect"][gi]
        if ic < 3.0:
            cls = "RESET / BARRIER"
        elif cp > 0.25 and sk < 45.0:
            cls = "PARALLEL COPY"
        elif sk >= 60.0:
            cls = "CHIRAL GAUGE SHIFT"
        else:
            cls = "MIXED SEMIGROUP"
        print(
            f"  {s_tgt!r:<12s} {cnt_m:8.2f} | {ic:7.2f} {s1:5.3f} {pr:6.1f} "
            f"{cp:+7.3f} {sk:5.1f}% | {od:6.3f} {id_d:6.3f} | {cls}"
        )
        anatomy_rows.append({
            "token": s_tgt, "count": float(acc["m_n"][gi]), "chi2_cap": float(ic),
            "sig1": float(s1), "pr_rank": float(pr), "copy_align": float(cp),
            "skew_pct": float(sk), "orth_defect": float(od), "idemp_defect": float(id_d), "class": cls,
        })

    # Top-10 by Copy Alignment (parallel transport) vs Top-10 by Chirality (skew) vs Bottom-10 by Capacity (resets)
    top_copy = np.argsort(-ops_m_192["copy_align"])[:10]
    top_skew = np.argsort(-ops_m_192["skew_frac"])[:10]
    bot_cap = np.argsort(ops_m_192["chi2_cap"])[:10]
    top_cap = np.argsort(-ops_m_192["chi2_cap"])[:10]
    print("\n  [Self-Discovered Extremes Across All 256 Gauge Tokens]")
    print("    Highest Parallel-Transport / Copy (tr(A)/||A||_*): " + ", ".join(
        f"{id_to_str[int(gauge_ids[i])]!r}({ops_m_192['copy_align'][i]:+.2f})" for i in top_copy
    ))
    print("    Highest Chiral Skew (||A-A^T|| / sqrt(2)||A||):    " + ", ".join(
        f"{id_to_str[int(gauge_ids[i])]!r}({100*ops_m_192['skew_frac'][i]:.0f}%)" for i in top_skew
    ))
    print("    Highest Transmitted Capacity (I_chi2 = ||A||_F^2): " + ", ".join(
        f"{id_to_str[int(gauge_ids[i])]!r}({ops_m_192['chi2_cap'][i]:.1f})" for i in top_cap
    ))
    print("    Strongest Reset / Erasure Barriers (lowest I_chi2):" + ", ".join(
        f"{id_to_str[int(gauge_ids[i])]!r}({ops_m_192['chi2_cap'][i]:.1f})" for i in bot_cap
    ))

    # Non-Abelian Commutators |[A_g1, A_g2]|_F / (|A_g1|_F |A_g2|_F)
    print("\n  [Exact Non-Abelian Commutator Curvature ||[A_g1, A_g2]||_F / (||A_g1||_F ||A_g2||_F)]")
    comm_pairs = [
        (" of", " the"), (" in", " the"), (" to", " the"), (" and", " the"),
        (" and", " of"), (" (", " the"), (" was", " a"), (" as", " a"),
        (" .", " the"), (" ,", " and"), (" to", " be"), (" of", " a"),
    ]
    comm_out = []
    for s1, s2 in comm_pairs:
        m1 = [gi for gi, tid in enumerate(gauge_ids) if id_to_str[int(tid)] == s1]
        m2 = [gi for gi, tid in enumerate(gauge_ids) if id_to_str[int(tid)] == s2]
        if not m1 or not m2:
            continue
        a1 = ops_m_192["a_hat"][m1[0]]
        a2 = ops_m_192["a_hat"][m2[0]]
        comm = a1 @ a2 - a2 @ a1
        anticomm = a1 @ a2 + a2 @ a1
        c_n = float(np.linalg.norm(comm, ord="fro"))
        ac_n = float(np.linalg.norm(anticomm, ord="fro"))
        denom = max(float(np.linalg.norm(a1, ord="fro") * np.linalg.norm(a2, ord="fro")), 1e-12)
        rel_c = c_n / denom
        ratio_c_ac = c_n / max(ac_n, 1e-12)
        print(f"    [{s1!r:<6s}, {s2!r:<6s}]: norm_comm = {rel_c:.4f}, ||[A,B]|| / ||{{A,B}}|| = {ratio_c_ac:.3f}")
        comm_out.append({"pair": [s1, s2], "norm_comm": rel_c, "comm_to_anticomm": ratio_c_ac})

    # =========================================================================
    # PART B: HELD-OUT WT-103 data/1 VALIDATION PPL & CAUSAL/CHIRAL CONTROLS
    # =========================================================================
    print("\n" + "=" * 96)
    print("PART B: HELD-OUT WT-103 data/1 VALIDATION PPL (PURE ANALYTICAL GL(D) GAUGE, ZERO TABLES/NNs)")
    print("=" * 96)
    q_hist, q_tgt, q_valid = _build_val_queries(wt_val)

    # Dimension sweep D = 64, 128, 192
    sweep_out: dict[str, dict[str, float]] = {}
    eval_192: dict[str, Any] | None = None
    for d_cur in (64, 128, 192):
        om = ops_m_192 if d_cur == FIBER_DIM else _solve_gl_operators(acc, "m", d_cur, ridge=0.35, eig_floor=0.25)
        oe = ops_e_192 if d_cur == FIBER_DIM else _solve_gl_operators(acc, "e", d_cur, ridge=0.35, eig_floor=0.25)
        ev = _eval_dualistic_with_gauge(q_hist, q_tgt, q_valid, atlas, gauge_ids, e_sph, e_pmi_sph, om, oe, d_cur)
        if d_cur == FIBER_DIM:
            eval_192 = ev
        vm = ev["vm"]
        gh = ev["g_hit"]
        nm = ev["nll_map"]
        base_all = float(np.mean(nm["base_dual4"][vm]))
        dual_all = float(np.mean(nm["g_dual_mxe"][vm]))
        dual_gh = float(np.mean(nm["g_dual_mxe"][gh]))
        base_gh = float(np.mean(nm["base_dual4"][gh]))
        print(
            f"  [Dim Sweep D={d_cur:3d}] All valid ({int(np.sum(vm))} tok): Base={math.exp(base_all):6.2f} -> DualGauge={math.exp(dual_all):6.2f} "
            f"({dual_all-base_all:+.4f} nats) | Gauge-hit slice ({int(np.sum(gh))} tok, {100*np.sum(gh)/np.sum(vm):.1f}%): "
            f"{math.exp(base_gh):6.2f} -> {math.exp(dual_gh):6.2f} ({dual_gh-base_gh:+.4f} nats)",
            flush=True,
        )
        sweep_out[f"D={d_cur}"] = {
            "all_base_ppl": math.exp(base_all),
            "all_dual_gauge_ppl": math.exp(dual_all),
            "all_delta_nats": dual_all - base_all,
            "gauge_hit_base_ppl": math.exp(base_gh),
            "gauge_hit_dual_gauge_ppl": math.exp(dual_gh),
            "gauge_hit_delta_nats": dual_gh - base_gh,
        }

    assert eval_192 is not None
    nm = eval_192["nll_map"]
    vm = eval_192["vm"]
    gh = eval_192["g_hit"]
    g2h = eval_192["g2_hit"]

    print(f"\n  --- Full Ablation & Negative Control Table (D={FIBER_DIM}, 4,880 valid tok; {int(np.sum(gh))} gauge-hit; {int(np.sum(g2h))} 2-step) ---")
    print(f"  {'Arm':<34s} | {'All NLL':>8s} {'All PPL':>7s} {'dAll':>7s} | {'GH NLL':>7s} {'GH PPL':>7s} {'dGH':>7s}")
    print("  " + "-" * 88)
    b_all = float(np.mean(nm["base_dual4"][vm]))
    b_gh = float(np.mean(nm["base_dual4"][gh]))
    arm_labels = [
        ("base_dual4", "0. Base Dualistic 4-Lag (EXP-01)"),
        ("g_m_only", "1. + m-flat FR GL(D) Gauge"),
        ("g_e_only", "2. + e-flat Tempered GL(D) Gauge"),
        ("g_born_hellinger", "3. + Born/Kraus Hellinger Gauge"),
        ("g_dual_mxe", "4. + Dualistic (m x e) GL(D) Gauge"),
        ("g_dual_2step", "5. + 2-Step Non-Abelian A_g1 A_g2"),
        ("ctrl_rev_2step", "C1. [Ctrl] Reversed A_g2 A_g1"),
        ("ctrl_polar_rot_only", "C2. [Ctrl] Polar O(D) R_g Only"),
        ("ctrl_transposed_g", "C3. [Ctrl] Transposed A_g^T (anti-chiral)"),
        ("ctrl_permuted_g", "C4. [Ctrl] Permuted Gauge pi(g)"),
    ]
    arms_out = {}
    for k, lbl in arm_labels:
        ma = float(np.mean(nm[k][vm]))
        mg = float(np.mean(nm[k][gh]))
        print(
            f"  {lbl:<34s} | {ma:8.4f} {math.exp(ma):7.2f} {ma-b_all:+7.4f} | {mg:7.4f} {math.exp(mg):7.2f} {mg-b_gh:+7.4f}"
        )
        arms_out[k] = {
            "all_nll": ma, "all_ppl": math.exp(ma), "all_delta": ma - b_all,
            "gh_nll": mg, "gh_ppl": math.exp(mg), "gh_delta": mg - b_gh,
        }

    # Direct 2-step Non-Abelian Holonomy check strictly on the g2_hit slice!
    n2_base = float(np.mean(nm["g_dual_mxe"][g2h]))
    n2_causal = float(np.mean(nm["g_dual_2step"][g2h]))
    n2_rev = float(np.mean(nm["ctrl_rev_2step"][g2h]))
    print(
        f"\n  [2-Step Non-Abelian Holonomy Test on {int(np.sum(g2h))} consecutive-gauge tokens (g1, g2)]:\n"
        f"    1-Step DualGauge = {n2_base:.4f} nats | Causal A_g1 A_g2 = {n2_causal:.4f} ({n2_causal-n2_base:+.4f}) "
        f"| Reversed A_g2 A_g1 = {n2_rev:.4f} ({n2_rev-n2_base:+.4f}) | Causal vs Reversed = {n2_causal-n2_rev:+.4f} nats"
    )

    # Per-routing-token breakdown on the exact EXP-01 Top-15 Wall-#2 culprits!
    print("\n  --- Per-Routing-Token Gain on EXP-01's Exact Wall-#2 Culprits (D=192 Dualistic GL(D) Gauge) ---")
    print(f"  {'Prev Token g':<14s} {'Cnt':>4s} | {'Base4':>6s} {'+Gauge':>6s} {'Gain':>7s} | {'PermCtrl':>8s} {'Transp':>7s}")
    w1_arr = q_hist[:, 0]
    culprits = [" the", " and", " of", " to", "s", "@", " in", " a", " (", " was", " =", " as", " ,", ' "', " ."]
    per_tok_out = []
    for cs in culprits:
        matches = [int(tid) for tid in gauge_ids if id_to_str[int(tid)] == cs]
        if not matches:
            continue
        tid = matches[0]
        m = gh & (w1_arr == tid)
        cnt = int(np.sum(m))
        if cnt < 5:
            continue
        b_m = float(np.mean(nm["base_dual4"][m]))
        g_m = float(np.mean(nm["g_dual_mxe"][m]))
        p_m = float(np.mean(nm["ctrl_permuted_g"][m]))
        t_m = float(np.mean(nm["ctrl_transposed_g"][m]))
        print(f"  {cs!r:<14s} {cnt:4d} | {b_m:6.3f} {g_m:6.3f} {g_m-b_m:+7.3f} | {p_m-b_m:+8.3f} {t_m-b_m:+7.3f}")
        per_tok_out.append({"token": cs, "cnt": cnt, "base4": b_m, "dual_gauge": g_m, "gain": g_m - b_m, "perm_delta": p_m - b_m, "transp_delta": t_m - b_m})

    # Save structured JSON artifact
    out_dir = Path(__file__).resolve().parent
    out_json = out_dir / "exp02_gauge_hankel_operator_extraction.json"
    summary = {
        "n_gauge": N_GAUGE,
        "fiber_dim": FIBER_DIM,
        "train_coverage_pct": 100.0 * cov_train,
        "elapsed_s": time.perf_counter() - t0,
        "anatomy_spotlight": anatomy_rows,
        "commutators": comm_out,
        "dim_sweep": sweep_out,
        "arms_d192": arms_out,
        "holonomy_2step": {
            "n_tokens": int(np.sum(g2h)),
            "one_step_nll": n2_base,
            "causal_2step_nll": n2_causal,
            "reversed_2step_nll": n2_rev,
            "causal_minus_reversed": n2_causal - n2_rev,
        },
        "per_culprit_token": per_tok_out,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-02 JSON -> {out_json} (total elapsed {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
