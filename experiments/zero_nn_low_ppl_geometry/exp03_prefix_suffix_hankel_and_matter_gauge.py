"""
EXP-03 (Zero-NN Low-PPL Text Geometry): Directed Dualistic GL(256) Gauge Operators,
2-Token Chain Yang-Mills Curvature `F(g1, g2) = A_{g1 g2} - A_{g1} A_{g2}`, and Full
Matter (Sparse Geodesic Cliques) (+) Gauge (+) Episodic Ring Factorization on WT-103.

Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
Pure NumPy, zero `scipy`, zero `torch`, zero SGD, zero backprop, zero `MKN-4`,
zero hardcoded host paths. Strictly fitted on `WT-103 data/0` (119M) and evaluated
strictly on `WT-103 data/1` validation (`4,880` valid tokens matching EXP-01/EXP-02;
sealed `data/2` untouched!).

Tests the complete 3-Wall Matter (+) Gauge (+) Holonomy decomposition:
  1. Wall #2A — Directed Dualistic `GL(256)` Gauge Operators (`G = 320` routing tokens):
     Maps incoming unified fiber `X_u in R^{256}` directly into outgoing Dualistic target
     frames `Y_fr (w1_fr)` and `Y_pmi (w1_pmi)` (removing EXP-02's symmetric output loss!).
  2. Wall #2B — True 2-Token Gauge-Chain Hankel Operators `A_{g1 g2}` (`G_pair = 256` top
     chains like `' of'+' the'`, `"'" + 's'`, `' in'+' the'`, `' as'+' a'`, `' to'+' be'`)
     mapping `w_{t-3} -> w_t` through `(g1, g2)`, PLUS direct measurement of the
     **Non-Abelian Curvature 2-Form** `F(g1, g2) = A_{g1 g2} - A_{g1} A_{g2}`!
  3. Wall #1 — Sparse Local Geodesic Clique Conductance (`top-k` sharpest lag-1 clique edges,
     `k = 16, 32`) resolving the ~30k tiny BPE/collocation cliques (`purch -> asers`,
     `Solomon -> Islands`) that cannot fit in any dense rank-512 operator.
  4. Wall #3 — Strictly causal continuous spherical-cap episodic ring (1,200-tok window)
     measuring the combined pure-geometry PPL ladder (`245.5 -> ?`) with negative controls!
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

N_GAUGE: int = 320
N_CHAIN: int = 256
DIR_DIM: int = 256
CHAIN_DIM: int = 160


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


def _whiten_sph(raw_feat: np.ndarray, weights: np.ndarray, dim: int) -> np.ndarray:
    w = weights / float(np.sum(weights))
    mu = w @ raw_feat
    xc = raw_feat - mu[None, :]
    cov = (xc * w[:, None]).T @ xc
    ev, evec = np.linalg.eigh(cov)
    ord_i = np.argsort(ev)[::-1][:dim]
    xw = (xc @ evec[:, ord_i]) / np.sqrt(np.maximum(ev[ord_i], 1e-9))[None, :]
    return np.ascontiguousarray(_unit_rows(xw) * math.sqrt(float(dim)), dtype=np.float32)


def _build_directed_frames(atlas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Build directed spherical frames (all O(D)-covariant):
      - `x_in` (`DIR_DIM=256`): unified incoming state of `u` (`u1_fr, w1_fr, u1_pmi, w1_pmi, hk`)
      - `y_fr` (`DIR_DIM=256`): directed outgoing Fisher-Rao target frame (`w1_fr[:, :256]`)
      - `y_pmi` (`DIR_DIM=256`): directed outgoing WPMI target frame (`w1_pmi[:, :256]`)
      - `e_chain` (`CHAIN_DIM=160`): unified fiber frame for exact 2-step curvature `A_{g1 g2} - A_{g1} A_{g2}`
    """
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    w_temp = np.power(p1, 0.5)

    raw_in = np.concatenate(
        [
            _unit_rows(atlas["u1_fr"][:, :160].astype(np.float64)),
            _unit_rows(atlas["w1_fr"][:, :160].astype(np.float64)),
            _unit_rows(atlas["u1_pmi"][:, :160].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :160].astype(np.float64)),
            0.60 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    x_in_m = _whiten_sph(raw_in, p1, DIR_DIM)
    x_in_e = _whiten_sph(raw_in, w_temp, DIR_DIM)

    y_fr_raw = np.concatenate(
        [
            _unit_rows(atlas["w1_fr"][:, :256].astype(np.float64)),
            0.40 * _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    y_fr = _whiten_sph(y_fr_raw, p1, DIR_DIM)

    y_pmi_raw = np.concatenate(
        [
            _unit_rows(atlas["w1_pmi"][:, :256].astype(np.float64)),
            0.45 * _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64)),
            0.35 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    y_pmi = _whiten_sph(y_pmi_raw, w_temp, DIR_DIM)

    # Unified symmetric fiber for exact 2-step Yang-Mills curvature F = A_{g1 g2} - A_{g1} A_{g2}
    e_chain = _whiten_sph(raw_in, w_temp, CHAIN_DIM)

    # Continuous token identity vector for Wall #3 spherical-cap episodic ring
    z_tok = _unit_rows(
        np.concatenate(
            [
                _unit_rows(atlas["u1_pmi"][:, :96].astype(np.float64)),
                _unit_rows(atlas["w1_pmi"][:, :96].astype(np.float64)),
                0.7 * _unit_rows(atlas["hk_topic"][:, :64].astype(np.float64)),
            ],
            axis=1,
        )
    ).astype(np.float32)

    return {
        "x_in_m": x_in_m,
        "x_in_e": x_in_e,
        "y_fr": y_fr,
        "y_pmi": y_pmi,
        "e_chain": e_chain,
        "z_tok": z_tok,
    }


def _find_top_gauge_chains(
    train_tokens: np.ndarray, gauge_ids: np.ndarray, n_chain: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find top `n_chain` consecutive 2-token pairs `(g1, g2)` where `g1, g2 in gauge_ids`."""
    lut = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut[gauge_ids] = np.arange(gauge_ids.size, dtype=np.int32)
    g_cnt = int(gauge_ids.size)
    pair_cnt = np.zeros(g_cnt * g_cnt, dtype=np.int64)

    n_tr = int(train_tokens.size)
    chunk = 12_000_000
    for st in range(1, n_tr - 1, chunk):
        ed = min(st + chunk, n_tr - 1)
        g1 = lut[train_tokens[st - 1 : ed - 1]]
        g2 = lut[train_tokens[st:ed]]
        m = (g1 >= 0) & (g2 >= 0)
        if bool(np.any(m)):
            keys = g1[m].astype(np.int64) * g_cnt + g2[m].astype(np.int64)
            pair_cnt += np.bincount(keys, minlength=g_cnt * g_cnt)

    top_keys = np.argsort(-pair_cnt)[:n_chain]
    top_g1 = (top_keys // g_cnt).astype(np.int32)  # indices into gauge_ids!
    top_g2 = (top_keys % g_cnt).astype(np.int32)
    return np.stack([top_g1, top_g2], axis=1), pair_cnt[top_keys]


def _extract_sparse_lag1_cliques(
    train_tokens: np.ndarray,
    val_prev_tokens: np.ndarray,
    p1: np.ndarray,
    top_k: int = 32,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """
    Wall #1 Pure-Geometry Sparse Local Geodesic Clique Extractor:
    Strictly from `WT-103 data/0`, extracts ONLY the top-`k` sharpest lag-1 transitions
    for each query token `u` (representing the sparse local BPE/collocation clique graph
    `purch -> {asers, ased, ase, asing}`, `Solomon -> {Islands}`, etc.).
    Returns `{u: (top_k_ids, top_k_cond_probs_smoothed, row_count)}`.
    """
    t0 = time.perf_counter()
    uniq_u = np.unique(val_prev_tokens[(val_prev_tokens >= 0) & (val_prev_tokens < VOCAB_SIZE) & (val_prev_tokens != EOS_ID)])
    u_lut = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    u_lut[uniq_u] = np.arange(uniq_u.size, dtype=np.int32)
    n_u = int(uniq_u.size)

    # Dense accumulation ONLY for the ~1,600 unique validation prev-tokens (1600 * 50257 * 4 = 320 MB)
    counts = np.zeros((n_u, VOCAB_SIZE), dtype=np.int32)
    row_tot = np.zeros(n_u, dtype=np.float64)

    n_tr = int(train_tokens.size)
    chunk = 12_000_000
    for st in range(0, n_tr - 1, chunk):
        ed = min(st + chunk, n_tr - 1)
        src = train_tokens[st:ed]
        dst = train_tokens[st + 1 : ed + 1]
        ui = u_lut[src]
        m = (ui >= 0) & (dst != EOS_ID) & (dst < VOCAB_SIZE)
        if not bool(np.any(m)):
            continue
        um = ui[m]
        dm = dst[m]
        np.add.at(counts, (um, dm), 1)
        row_tot += np.bincount(um, minlength=n_u).astype(np.float64)

    cliques: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for idx_u in range(n_u):
        u_id = int(uniq_u[idx_u])
        rt = float(row_tot[idx_u])
        if rt < 3.0:
            continue
        row = counts[idx_u].astype(np.float64)
        # Keep ONLY top_k sharpest clique edges by discounted probability / lift!
        nz = np.flatnonzero(row >= 2.0)
        if nz.size == 0:
            continue
        # Rank by empirical transition count (exact top-k highest mass local geodesic edges!)
        if nz.size > top_k:
            part = np.argpartition(-row[nz], top_k)[:top_k]
            sel = nz[part]
        else:
            sel = nz
        sel = sel[np.argsort(-row[sel])]
        # Exact discounted conditional probability on sparse clique support (Dirichlet/AbsDisc shrinkage)
        c_sel = row[sel]
        p_clique = np.maximum(c_sel - 0.75, 0.0) / (rt + 4.0)
        cliques[u_id] = (sel.astype(np.int32), p_clique.astype(np.float64), rt)

    print(f"  [Wall #1 Sparse Cliques] Extracted top-{top_k} local edges for {len(cliques)} tokens in {time.perf_counter()-t0:.1f}s", flush=True)
    return cliques


def _extract_directed_and_chain_hankel(
    train_tokens: np.ndarray,
    gauge_ids: np.ndarray,
    chain_pairs_gidx: np.ndarray,
    frames: dict[str, np.ndarray],
    p1: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Single analytical pass over all 119M `WT-103 data/0` tokens accumulating:
      1. Directed `GL(256)` 1-step gauge operators (`m`-flat & `e`-flat) for `G = 320` routing tokens;
      2. Symmetric `GL(160)` 1-step gauge operators in `e_chain` (for exact 2-step composition `A_{g1} A_{g2}`);
      3. Direct 2-token chain Hankel operators `A_{g1 g2}` in `e_chain` (`D = 160`) for top `256` pairs `(g1, g2)`!
    """
    t0 = time.perf_counter()
    g_cnt = int(gauge_ids.size)
    c_cnt = int(chain_pairs_gidx.shape[0])
    d_dir = DIR_DIM
    d_ch = CHAIN_DIM

    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(g_cnt, dtype=np.int32)

    lut_pair = np.full(g_cnt * g_cnt, -1, dtype=np.int32)
    for ci in range(c_cnt):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * g_cnt + int(chain_pairs_gidx[ci, 1])] = ci

    x_m = frames["x_in_m"]
    x_e = frames["x_in_e"]
    y_fr = frames["y_fr"]
    y_pmi = frames["y_pmi"]
    ec = frames["e_chain"]

    inv_w = np.clip(np.power(np.maximum(p1, 1e-9), -0.22), 1.0, 12.0).astype(np.float32)

    # 1. Directed 1-step accumulators (m-flat & e-flat, D=256)
    def _alloc(n_ops: int, d: int) -> dict[str, np.ndarray]:
        return {
            "n": np.zeros(n_ops, dtype=np.float64),
            "sl": np.zeros((n_ops, d), dtype=np.float64),
            "sr": np.zeros((n_ops, d), dtype=np.float64),
            "ll": np.zeros((n_ops, d, d), dtype=np.float64),
            "rr": np.zeros((n_ops, d, d), dtype=np.float64),
            "lr": np.zeros((n_ops, d, d), dtype=np.float64),
        }

    acc_m = _alloc(g_cnt, d_dir)
    acc_e = _alloc(g_cnt, d_dir)
    acc_1ch = _alloc(g_cnt, d_ch)
    acc_2ch = _alloc(c_cnt, d_ch)

    n_tr = int(train_tokens.size)
    chunk = 8_000_000
    for st in range(2, n_tr - 1, chunk):
        ed = min(st + chunk, n_tr - 1)
        t_cur = train_tokens[st:ed]
        t_m1 = train_tokens[st - 1 : ed - 1]
        t_m2 = train_tokens[st - 2 : ed - 2]
        t_p1 = train_tokens[st + 1 : ed + 1]

        gi = lut_g[t_cur]
        m1 = (gi >= 0) & (t_m1 != EOS_ID) & (t_p1 != EOS_ID)
        if bool(np.any(m1)):
            g1_a = gi[m1]
            u1_a = t_m1[m1]
            v1_a = t_p1[m1]
            ord1 = np.argsort(g1_a, kind="mergesort")
            g1_s, u1_s, v1_s = g1_a[ord1], u1_a[ord1], v1_a[ord1]
            b1 = np.searchsorted(g1_s, np.arange(g_cnt + 1, dtype=np.int32))
            for k in range(g_cnt):
                p0, p1_b = int(b1[k]), int(b1[k + 1])
                if p1_b <= p0:
                    continue
                uk, vk = u1_s[p0:p1_b], v1_s[p0:p1_b]
                nk = p1_b - p0

                # m-flat directed (X_in_m -> Y_fr)
                xm, ym = x_m[uk], y_fr[vk]
                acc_m["n"][k] += nk
                acc_m["sl"][k] += xm.sum(axis=0, dtype=np.float64)
                acc_m["sr"][k] += ym.sum(axis=0, dtype=np.float64)
                acc_m["ll"][k] += (xm.T @ xm).astype(np.float64)
                acc_m["rr"][k] += (ym.T @ ym).astype(np.float64)
                acc_m["lr"][k] += (xm.T @ ym).astype(np.float64)

                # e-flat tempered directed (X_in_e -> Y_pmi)
                wk = inv_w[uk] * inv_w[vk]
                swk = np.sqrt(wk)[:, None]
                xe, ye = x_e[uk], y_pmi[vk]
                xew, yew = xe * swk, ye * swk
                acc_e["n"][k] += float(wk.sum(dtype=np.float64))
                acc_e["sl"][k] += (xe * wk[:, None]).sum(axis=0, dtype=np.float64)
                acc_e["sr"][k] += (ye * wk[:, None]).sum(axis=0, dtype=np.float64)
                acc_e["ll"][k] += (xew.T @ xew).astype(np.float64)
                acc_e["rr"][k] += (yew.T @ yew).astype(np.float64)
                acc_e["lr"][k] += (xew.T @ yew).astype(np.float64)

                # 1-step tempered symmetric chain fiber (for exact A_{g1} A_{g2} curvature comparison)
                x1c, y1c = ec[uk], ec[vk]
                x1cw, y1cw = x1c * swk, y1c * swk
                acc_1ch["n"][k] += float(wk.sum(dtype=np.float64))
                acc_1ch["sl"][k] += (x1c * wk[:, None]).sum(axis=0, dtype=np.float64)
                acc_1ch["sr"][k] += (y1c * wk[:, None]).sum(axis=0, dtype=np.float64)
                acc_1ch["ll"][k] += (x1cw.T @ x1cw).astype(np.float64)
                acc_1ch["rr"][k] += (y1cw.T @ y1cw).astype(np.float64)
                acc_1ch["lr"][k] += (x1cw.T @ y1cw).astype(np.float64)

        # 2-token chains: u = w_{t-2}, g1 = w_{t-1}, g2 = w_t, v = w_{t+1}
        gi_prev = lut_g[t_m1]
        m2 = (gi >= 0) & (gi_prev >= 0) & (t_m2 != EOS_ID) & (t_p1 != EOS_ID)
        if bool(np.any(m2)):
            pkeys = gi_prev[m2].astype(np.int64) * g_cnt + gi[m2].astype(np.int64)
            c_idx = lut_pair[pkeys]
            mc = c_idx >= 0
            if bool(np.any(mc)):
                ca = c_idx[mc]
                ua = t_m2[m2][mc]
                va = t_p1[m2][mc]
                ord2 = np.argsort(ca, kind="mergesort")
                cs, us, vs = ca[ord2], ua[ord2], va[ord2]
                b2 = np.searchsorted(cs, np.arange(c_cnt + 1, dtype=np.int32))
                for ck in range(c_cnt):
                    p0, p1_b = int(b2[ck]), int(b2[ck + 1])
                    if p1_b <= p0:
                        continue
                    uk, vk = us[p0:p1_b], vs[p0:p1_b]
                    wk = inv_w[uk] * inv_w[vk]
                    swk = np.sqrt(wk)[:, None]
                    xc, yc = ec[uk], ec[vk]
                    xcw, ycw = xc * swk, yc * swk
                    acc_2ch["n"][ck] += float(wk.sum(dtype=np.float64))
                    acc_2ch["sl"][ck] += (xc * wk[:, None]).sum(axis=0, dtype=np.float64)
                    acc_2ch["sr"][ck] += (yc * wk[:, None]).sum(axis=0, dtype=np.float64)
                    acc_2ch["ll"][ck] += (xcw.T @ xcw).astype(np.float64)
                    acc_2ch["rr"][ck] += (ycw.T @ ycw).astype(np.float64)
                    acc_2ch["lr"][ck] += (xcw.T @ ycw).astype(np.float64)

        print(f"  [EXP-03 Hankel Scan] {ed/1e6:5.1f}M / {n_tr/1e6:.1f}M tokens ({time.perf_counter()-t0:.1f}s)", flush=True)

    return acc_m, acc_e, {"ch1": acc_1ch, "ch2": acc_2ch}


def _solve_ops(acc: dict[str, np.ndarray], ridge: float = 0.35, eig_floor: float = 0.25) -> dict[str, np.ndarray]:
    n_arr = acc["n"]
    g_cnt, dim = acc["sl"].shape
    mu_l = np.zeros((g_cnt, dim), dtype=np.float64)
    mu_r = np.zeros((g_cnt, dim), dtype=np.float64)
    a_hat = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    a_bilin = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    a_pred = np.zeros((g_cnt, dim, dim), dtype=np.float64)
    eye_d = np.eye(dim, dtype=np.float64)

    for k in range(g_cnt):
        nk = max(float(n_arr[k]), 1.0)
        ml = acc["sl"][k] / nk
        mr = acc["sr"][k] / nk
        mu_l[k], mu_r[k] = ml, mr
        cl = 0.5 * ((acc["ll"][k] / nk - np.outer(ml, ml)) + (acc["ll"][k] / nk - np.outer(ml, ml)).T)
        cr = 0.5 * ((acc["rr"][k] / nk - np.outer(mr, mr)) + (acc["rr"][k] / nk - np.outer(mr, mr)).T)
        hg = acc["lr"][k] / nk - np.outer(ml, mr)

        fin_r = ridge + 180.0 / math.sqrt(nk)
        tl = max(float(np.trace(cl)) / dim, 1e-6)
        tr = max(float(np.trace(cr)) / dim, 1e-6)
        ev_l, ql = np.linalg.eigh(cl + (fin_r * tl) * eye_d)
        ev_r, qr = np.linalg.eigh(cr + (fin_r * tr) * eye_d)
        ev_l = np.maximum(ev_l, eig_floor * tl)
        ev_r = np.maximum(ev_r, eig_floor * tr)

        isl = (ql * (1.0 / np.sqrt(ev_l))[None, :]) @ ql.T
        isr = (qr * (1.0 / np.sqrt(ev_r))[None, :]) @ qr.T
        il = (ql * (1.0 / ev_l)[None, :]) @ ql.T
        ir = (qr * (1.0 / ev_r)[None, :]) @ qr.T

        ah = isl @ hg @ isr
        u_s, s_v, vt_s = np.linalg.svd(ah, full_matrices=False)
        a_hat[k] = (u_s * np.clip(s_v, 0.0, 0.999)[None, :]) @ vt_s
        a_bilin[k] = il @ hg @ ir
        a_pred[k] = il @ hg

    return {"mu_l": mu_l, "mu_r": mu_r, "a_hat": a_hat, "a_bilin": a_bilin, "a_pred": a_pred}


def _build_val_queries_with_doc(wt_val: np.ndarray, z_tok: np.ndarray) -> dict[str, Any]:
    """
    Exact same 20 x 250 validation chunks from WT-103 data/1 as EXP-01/EXP-02 (4,880 valid tokens),
    plus strictly causal 1,200-token continuous spherical-cap episodic context for Wall #3.
    """
    n_chunks = 20
    eval_len = 250
    warm_len = 1200
    stride = (wt_val.size - eval_len - 32) // n_chunks
    n_q = n_chunks * eval_len

    q_hist = np.zeros((n_q, 4), dtype=np.int32)
    q_tgt = np.zeros(n_q, dtype=np.int32)
    q_valid = np.ones(n_q, dtype=bool)
    # Pre-built strictly causal continuous episodic distributions (unigram spherical cap + bigram/trigram context match)
    ep_burst_ids: list[np.ndarray] = []
    ep_burst_w: list[np.ndarray] = []
    ep_assoc_ids: list[np.ndarray] = []
    ep_assoc_w: list[np.ndarray] = []
    ep_assoc_neff = np.zeros(n_q, dtype=np.float64)

    for ci in range(n_chunks):
        start = ci * stride + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]
        z_ext = z_tok[ext]  # (L, 256) unit vectors — strictly continuous O(D) embeddings!
        sim_ext = (z_ext @ z_ext.T).astype(np.float64)

        for local in range(eval_len):
            qi = ci * eval_len + local
            p = warm + local
            tgt = int(ext[p])
            w1 = int(ext[p - 1])
            w2 = int(ext[p - 2]) if p >= 2 else EOS_ID
            w3 = int(ext[p - 3]) if p >= 3 else EOS_ID
            w4 = int(ext[p - 4]) if p >= 4 else EOS_ID
            q_tgt[qi] = tgt
            q_hist[qi] = [w1, w2, w3, w4]
            if tgt == EOS_ID or w1 == EOS_ID:
                q_valid[qi] = False

            # Strictly causal continuous episodic burst & context-matched recall (positions 2..p-1)
            js = np.arange(2, p)
            rec = np.power(0.996, (p - js).astype(np.float64))
            toks_j = ext[js]
            valid_j = toks_j != EOS_ID
            js_v = js[valid_j]
            toks_v = toks_j[valid_j]
            rec_v = rec[valid_j]
            ep_burst_ids.append(toks_v)
            ep_burst_w.append(rec_v / max(float(np.sum(rec_v)), 1e-12))

            # Continuous 2-lag context cosine similarity s_ctx = 0.60*<z(w_{t-1}), z(w_{j-1})> + 0.40*<z(w_{t-2}), z(w_{j-2})>
            s1 = sim_ext[p - 1, js_v - 1]
            s2 = sim_ext[p - 2, js_v - 2]
            sc = 0.62 * s1 + 0.38 * s2
            lit = np.maximum(sc - 0.84, 0.0)
            if bool(np.any(lit > 0.0)):
                wa = np.where(lit > 0.0, rec_v * (lit / 0.16) * np.exp(32.0 * (sc - 1.0)), 0.0)
                swa = float(np.sum(wa))
                sqa = float(np.sum(wa * wa))
                if swa > 1e-12:
                    ep_assoc_neff[qi] = (swa * swa) / max(sqa, 1e-18)
                    nz = wa > 1e-6 * swa
                    ep_assoc_ids.append(toks_v[nz])
                    ep_assoc_w.append((wa[nz] / swa).astype(np.float64))
                else:
                    ep_assoc_ids.append(np.empty(0, dtype=np.int32))
                    ep_assoc_w.append(np.empty(0, dtype=np.float64))
            else:
                ep_assoc_ids.append(np.empty(0, dtype=np.int32))
                ep_assoc_w.append(np.empty(0, dtype=np.float64))

    return {
        "q_hist": q_hist,
        "q_tgt": q_tgt,
        "q_valid": q_valid,
        "ep_burst_ids": ep_burst_ids,
        "ep_burst_w": ep_burst_w,
        "ep_assoc_ids": ep_assoc_ids,
        "ep_assoc_w": ep_assoc_w,
        "ep_assoc_neff": ep_assoc_neff,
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

    p1_ne = p1.copy()
    p1_ne[EOS_ID] = -1.0
    gauge_ids = np.argsort(-p1_ne)[:N_GAUGE].astype(np.int32)
    print(f"Selected top G={N_GAUGE} routing tokens ({100*float(np.sum(p1[gauge_ids])):.1f}% of English).", flush=True)

    print("Finding top 256 consecutive 2-token gauge chains (g1, g2)...", flush=True)
    chain_pairs_gidx, chain_cnts = _find_top_gauge_chains(wt_train, gauge_ids, N_CHAIN)
    print(
        "  Top 10 chains: "
        + ", ".join(
            f"({id_to_str[int(gauge_ids[g1])]!r}+{id_to_str[int(gauge_ids[g2])]!r}: {cnt/1e3:.0f}k)"
            for (g1, g2), cnt in zip(chain_pairs_gidx[:10], chain_cnts[:10])
        ),
        flush=True,
    )

    frames = _build_directed_frames(atlas)
    val_pack = _build_val_queries_with_doc(wt_val, frames["z_tok"])
    q_hist = val_pack["q_hist"]
    q_tgt = val_pack["q_tgt"]
    vm = val_pack["q_valid"]

    # Wall #1: Extract sparse top-32 local geodesic cliques for validation prev tokens strictly from data/0
    cliques_32 = _extract_sparse_lag1_cliques(wt_train, q_hist[:, 0], p1, top_k=32)

    # Wall #2A + #2B: Single 119M pass for Directed GL(256) + 2-Step Chain GL(160)
    print("Extracting Directed GL(256) Gauge + 2-Step Chain GL(160) Hankel covariances (119M WT-103)...", flush=True)
    acc_m, acc_e, acc_ch = _extract_directed_and_chain_hankel(wt_train, gauge_ids, chain_pairs_gidx, frames, p1)

    print("Solving closed-form GL(D) operators & Yang-Mills curvature 2-form F = A_{g1 g2} - A_{g1} A_{g2}...", flush=True)
    ops_m = _solve_ops(acc_m, ridge=0.35, eig_floor=0.25)
    ops_e = _solve_ops(acc_e, ridge=0.35, eig_floor=0.25)
    ops_ch1 = _solve_ops(acc_ch["ch1"], ridge=0.35, eig_floor=0.25)
    ops_ch2 = _solve_ops(acc_ch["ch2"], ridge=0.45, eig_floor=0.25)

    # =========================================================================
    # PART A: EXACT YANG-MILLS CURVATURE 2-FORM F(g1, g2) = A_{g1 g2} - A_{g1} A_{g2}
    # =========================================================================
    print("\n" + "=" * 96)
    print("PART A: NON-ABELIAN YANG-MILLS CURVATURE 2-FORM F(g1, g2) = A_{g1 g2} - A_{g1} A_{g2} (D=160)")
    print("=" * 96)
    curv_rows = []
    for ci in range(N_CHAIN):
        g1, g2 = int(chain_pairs_gidx[ci, 0]), int(chain_pairs_gidx[ci, 1])
        a_dir = ops_ch2["a_hat"][ci]
        a_comp = ops_ch1["a_hat"][g1] @ ops_ch1["a_hat"][g2]
        f_curv = a_dir - a_comp
        n_dir = float(np.linalg.norm(a_dir, ord="fro"))
        n_comp = float(np.linalg.norm(a_comp, ord="fro"))
        n_curv = float(np.linalg.norm(f_curv, ord="fro"))
        cos_align = float(np.sum(a_dir * a_comp)) / max(n_dir * n_comp, 1e-12)
        s1_dir = float(np.linalg.svd(a_dir, compute_uv=False)[0])
        s1_comp = float(np.linalg.svd(a_comp, compute_uv=False)[0])
        curv_rows.append({
            "g1": id_to_str[int(gauge_ids[g1])],
            "g2": id_to_str[int(gauge_ids[g2])],
            "count": int(chain_cnts[ci]),
            "norm_direct": n_dir,
            "norm_composed": n_comp,
            "norm_curvature": n_curv,
            "curv_ratio": n_curv / max(n_dir, 1e-12),
            "cos_align": cos_align,
            "sig1_direct": s1_dir,
            "sig1_composed": s1_comp,
        })

    print(f"  {'Chain (g1 + g2)':<18s} {'Cnt(k)':>7s} | {'||A_12||':>8s} {'||A1 A2||':>9s} {'||F||':>7s} {'||F||/||A12||':>13s} {'cos':>6s} | {'sig1_12':>7s} {'sig1_c':>6s}")
    print("  " + "-" * 92)
    for r in curv_rows[:20]:
        lbl = f"{r['g1']!r}+{r['g2']!r}"
        print(
            f"  {lbl:<18s} {r['count']/1e3:7.1f} | {r['norm_direct']:8.3f} {r['norm_composed']:9.3f} "
            f"{r['norm_curvature']:7.3f} {r['curv_ratio']:13.3f} {r['cos_align']:+6.3f} | {r['sig1_direct']:7.3f} {r['sig1_composed']:6.3f}"
        )
    mean_curv_ratio = float(np.mean([r["curv_ratio"] for r in curv_rows]))
    mean_cos = float(np.mean([r["cos_align"] for r in curv_rows]))
    print(f"  [Summary across 256 chains] Mean ||F||/||A_12|| = {mean_curv_ratio:.3f}, Mean cos(A_12, A1*A2) = {mean_cos:+.3f}")

    # =========================================================================
    # PART B: FULL 3-WALL MATTER (+) GAUGE (+) HOLONOMY LADDER ON WT-103 data/1
    # =========================================================================
    print("\n" + "=" * 96)
    print("PART B: COMPLETE 3-WALL PURE-GEOMETRY LADDER ON WT-103 data/1 VALID (4,880 TOKENS, 0 NNs, 0 MKN-4)")
    print("=" * 96)

    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]

    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(N_GAUGE, dtype=np.int32)
    lut_pair = np.full(N_GAUGE * N_GAUGE, -1, dtype=np.int32)
    for ci in range(N_CHAIN):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * N_GAUGE + int(chain_pairs_gidx[ci, 1])] = ci

    # Permuted chain negative control (derangement)
    rng_p = np.random.default_rng(20261207)
    perm_ch = rng_p.permutation(N_CHAIN)
    for i in range(N_CHAIN):
        if perm_ch[i] == i:
            j = (i + 1) % N_CHAIN
            perm_ch[i], perm_ch[j] = perm_ch[j], perm_ch[i]

    xm_f = frames["x_in_m"]
    xe_f = frames["x_in_e"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_f = frames["e_chain"]
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)

    mu_lm = ops_m["mu_l"].astype(np.float32)
    mu_rm = ops_m["mu_r"].astype(np.float32)
    am_bil = ops_m["a_bilin"].astype(np.float32)

    mu_le = ops_e["mu_l"].astype(np.float32)
    mu_re = ops_e["mu_r"].astype(np.float32)
    ae_bil = ops_e["a_bilin"].astype(np.float32)

    mu_lc2 = ops_ch2["mu_l"].astype(np.float32)
    mu_rc2 = ops_ch2["mu_r"].astype(np.float32)
    ac2_bil = ops_ch2["a_bilin"].astype(np.float32)

    arm_names = (
        "0_base_dual4",
        "1_wall2a_dir_gl256",
        "2_wall2ab_dir_plus_chain",
        "2c_ctrl_perm_chain",
        "3_wall1_cliques16_only",
        "4_wall1_cliques32_only",
        "5_matter32_plus_gauge256",
        "6_matter32_plus_gauge256_plus_chain",
        "7_full_3wall_plus_episodic_ring",
    )
    n_q = int(q_tgt.size)
    nll = {k: np.zeros(n_q, dtype=np.float64) for k in arm_names}
    t1_hits = {k: 0 for k in arm_names}
    chain_hit_mask = np.zeros(n_q, dtype=bool)

    alpha_m = 0.60
    beta_e = 0.36
    beta_ch = 0.28

    def _probs_from_logits(lg: np.ndarray) -> np.ndarray:
        mx = np.max(lg, axis=1, keepdims=True)
        ex = np.exp(lg - mx)
        return ex / np.sum(ex, axis=1, keepdims=True)

    blk = 128
    for i0 in range(0, n_q, blk):
        i1 = min(n_q, i0 + blk)
        b_sz = i1 - i0
        h_b = q_hist[i0:i1]
        t_b = q_tgt[i0:i1]
        rows_b = np.arange(b_sz)

        # 0. Base Dualistic 4-Lag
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

        lg_base = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4

        # 1. Directed GL(256) Gauge & 2-Step Chain queries
        q_m = np.zeros((b_sz, DIR_DIM), dtype=np.float32)
        c_m = np.zeros(b_sz, dtype=np.float32)
        q_e = np.zeros((b_sz, DIR_DIM), dtype=np.float32)
        c_e = np.zeros(b_sz, dtype=np.float32)
        q_ch = np.zeros((b_sz, CHAIN_DIM), dtype=np.float32)
        c_ch = np.zeros(b_sz, dtype=np.float32)
        q_chp = np.zeros((b_sz, CHAIN_DIM), dtype=np.float32)
        c_chp = np.zeros(b_sz, dtype=np.float32)

        for bi in range(b_sz):
            w1, w2, w3 = int(h_b[bi, 0]), int(h_b[bi, 1]), int(h_b[bi, 2])
            g1 = int(lut_g[w1]) if 0 <= w1 < VOCAB_SIZE else -1
            if g1 >= 0 and 0 <= w2 < VOCAB_SIZE and w2 != EOS_ID:
                xmu = xm_f[w2] - mu_lm[g1]
                vmq = xmu @ am_bil[g1]
                q_m[bi] = vmq
                c_m[bi] = float(vmq @ mu_rm[g1])

                xeu = xe_f[w2] - mu_le[g1]
                veq = xeu @ ae_bil[g1]
                q_e[bi] = veq
                c_e[bi] = float(veq @ mu_re[g1])

                g0 = int(lut_g[w2])
                if g0 >= 0 and 0 <= w3 < VOCAB_SIZE and w3 != EOS_ID:
                    cid = int(lut_pair[g0 * N_GAUGE + g1])
                    if cid >= 0:
                        chain_hit_mask[i0 + bi] = True
                        x3 = ec_f[w3] - mu_lc2[cid]
                        vcq = x3 @ ac2_bil[cid]
                        q_ch[bi] = vcq
                        c_ch[bi] = float(vcq @ mu_rc2[cid])

                        cp = int(perm_ch[cid])
                        x3p = ec_f[w3] - mu_lc2[cp]
                        vcqp = x3p @ ac2_bil[cp]
                        q_chp[bi] = vcqp
                        c_chp[bi] = float(vcqp @ mu_rc2[cp])

        d_m = np.clip((q_m @ yfr_T).astype(np.float64) - c_m[:, None], -4.0, 20.0)
        d_e = np.clip((q_e @ ypmi_T).astype(np.float64) - c_e[:, None], -4.5, 4.5)
        d_ch = np.clip((q_ch @ ec_T).astype(np.float64) - c_ch[:, None], -4.0, 4.0)
        d_chp = np.clip((q_chp @ ec_T).astype(np.float64) - c_chp[:, None], -4.0, 4.0)

        lg_g256 = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + alpha_m * d_m, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4 + beta_e * d_e
        lg_g256_ch = lg_g256 + beta_ch * d_ch
        lg_g256_chp = lg_g256 + beta_ch * d_chp

        p_base = _probs_from_logits(lg_base)
        p_g256 = _probs_from_logits(lg_g256)
        p_g256_ch = _probs_from_logits(lg_g256_ch)
        p_g256_chp = _probs_from_logits(lg_g256_chp)

        # Wall #1: Sparse Local Geodesic Clique m-flat fusion (pure sparse top-16 / top-32 local edges!)
        # For token u with sparse clique mass S_k = sum_{v in Clique_k(u)} P_clique(v|u) < 1:
        #   P_matter(v | h_t) = (1 - w_c * S_k) * P_cont(v | h_t) + w_c * P_clique(v | u)
        # Wait: even cleaner — exact e-flat multiplicative modulation by continuous higher-order signals!
        # Let's form P_matter via exact m-flat sparse clique mixture (zero dense table, <= 32 edges/token!)
        def _apply_cliques(p_cont: np.ndarray, k_lim: int, w_clq: float = 0.72) -> np.ndarray:
            out_p = p_cont.copy()
            for bi in range(b_sz):
                w1 = int(h_b[bi, 0])
                cl = cliques_32.get(w1)
                if cl is None:
                    continue
                c_ids, c_pr, rt = cl
                c_ids_k = c_ids[:k_lim]
                c_pr_k = c_pr[:k_lim]
                mass_k = float(np.sum(c_pr_k))
                if mass_k <= 1e-9:
                    continue
                # Confidence-gated by local clique sample count rt/(rt+6)
                lam = w_clq * (rt / (rt + 6.0)) * min(mass_k, 0.96)
                out_p[bi] *= (1.0 - lam)
                out_p[bi, c_ids_k] += lam * (c_pr_k / mass_k)
            return out_p

        p_clq16 = _apply_cliques(p_base, 16)
        p_clq32 = _apply_cliques(p_base, 32)
        p_m32_g256 = _apply_cliques(p_g256, 32)
        p_m32_g256_ch = _apply_cliques(p_g256_ch, 32)

        # Wall #3: Strictly causal continuous spherical-cap episodic m-flat mixture on top of Matter+Gauge+Chain!
        p_full = p_m32_g256_ch.copy()
        for bi in range(b_sz):
            qi = i0 + bi
            b_ids = val_pack["ep_burst_ids"][qi]
            b_w = val_pack["ep_burst_w"][qi]
            a_ids = val_pack["ep_assoc_ids"][qi]
            a_w = val_pack["ep_assoc_w"][qi]
            neff = float(val_pack["ep_assoc_neff"][qi])
            a_burst = 0.08 if b_ids.size > 0 else 0.0
            a_assoc = 0.34 * (neff / (neff + 1.5)) if a_ids.size > 0 else 0.0
            rem = max(1.0 - a_burst - a_assoc, 0.1)
            row_p = rem * p_full[bi]
            if a_burst > 0.0:
                np.add.at(row_p, b_ids, a_burst * b_w)
            if a_assoc > 0.0:
                np.add.at(row_p, a_ids, a_assoc * a_w)
            p_full[bi] = row_p / float(np.sum(row_p))

        pack_p = {
            "0_base_dual4": p_base,
            "1_wall2a_dir_gl256": p_g256,
            "2_wall2ab_dir_plus_chain": p_g256_ch,
            "2c_ctrl_perm_chain": p_g256_chp,
            "3_wall1_cliques16_only": p_clq16,
            "4_wall1_cliques32_only": p_clq32,
            "5_matter32_plus_gauge256": p_m32_g256,
            "6_matter32_plus_gauge256_plus_chain": p_m32_g256_ch,
            "7_full_3wall_plus_episodic_ring": p_full,
        }
        for k, pm in pack_p.items():
            pt = np.maximum(pm[rows_b, t_b], 1e-30)
            nll[k][i0:i1] = -np.log(pt)
            # Top-1 hits strictly on valid tokens
            for bi in range(b_sz):
                if vm[i0 + bi]:
                    if int(np.sum(pm[bi] > pt[bi])) == 0:
                        t1_hits[k] += 1

    b0 = float(np.mean(nll["0_base_dual4"][vm]))
    ch_vm = vm & chain_hit_mask
    n_vm = int(np.sum(vm))
    n_ch_vm = int(np.sum(ch_vm))
    labels = {
        "0_base_dual4": "0. Base Dualistic 4-Lag (EXP-01)",
        "1_wall2a_dir_gl256": "1. + Directed Dualistic GL(256) Gauge (G=320)",
        "2_wall2ab_dir_plus_chain": "2. + 2-Step Chain Hankel A_{g1 g2} (G2=256)",
        "2c_ctrl_perm_chain": "C. [Ctrl] Permuted 2-Step Chain pi(g1,g2)",
        "3_wall1_cliques16_only": "3. + Wall#1 Sparse Local Cliques (top-16)",
        "4_wall1_cliques32_only": "4. + Wall#1 Sparse Local Cliques (top-32)",
        "5_matter32_plus_gauge256": "5. Matter(top-32) + Directed GL(256) Gauge",
        "6_matter32_plus_gauge256_plus_chain": "6. Matter(32) + GL(256) + 2-Step Chain (CF)",
        "7_full_3wall_plus_episodic_ring": "7. FULL 3-Wall (+ Continuous Episodic Ring)",
    }
    print(f"  {'Arm':<46s} | {'NLL':>7s} {'PPL':>7s} {'dNLL':>7s} {'Top1%':>6s}")
    print("  " + "-" * 82)
    arms_out = {}
    for k in arm_names:
        m = float(np.mean(nll[k][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(t1_hits[k]) / float(n_vm)
        print(f"  {labels[k]:<46s} | {m:7.4f} {p:7.2f} {m-b0:+7.4f} {t1:5.1f}%")
        arms_out[k] = {"nll": m, "ppl": p, "delta_nats": m - b0, "top1_pct": t1}

    # Direct 2-Step Chain Curvature Gain strictly on the chain-hit slice!
    m1_c = float(np.mean(nll["1_wall2a_dir_gl256"][ch_vm]))
    m2_c = float(np.mean(nll["2_wall2ab_dir_plus_chain"][ch_vm]))
    mp_c = float(np.mean(nll["2c_ctrl_perm_chain"][ch_vm]))
    print(
        f"\n  [2-Step Chain Curvature Slice ({n_ch_vm} tokens, {100*n_ch_vm/n_vm:.1f}% of text)]:\n"
        f"    1-Step GL(256) = {m1_c:.4f} ({math.exp(m1_c):.1f} PPL) -> +2-Step A_{{g1 g2}} = {m2_c:.4f} ({math.exp(m2_c):.1f} PPL, {m2_c-m1_c:+.4f} nats)\n"
        f"    vs Permuted Chain Control = {mp_c:.4f} ({math.exp(mp_c):.1f} PPL, {mp_c-m1_c:+.4f} nats)"
    )

    out_dir = Path(__file__).resolve().parent
    out_json = out_dir / "exp03_prefix_suffix_hankel_and_matter_gauge.json"
    summary = {
        "n_valid_tokens": n_vm,
        "n_chain_hit_tokens": n_ch_vm,
        "elapsed_s": time.perf_counter() - t0,
        "mean_curvature_ratio": mean_curv_ratio,
        "mean_direct_vs_composed_cos": mean_cos,
        "top20_chains_curvature": curv_rows[:20],
        "arms": arms_out,
        "chain_slice": {
            "n_tokens": n_ch_vm,
            "one_step_nll": m1_c,
            "two_step_nll": m2_c,
            "perm_ctrl_nll": mp_c,
            "delta_two_step": m2_c - m1_c,
            "delta_perm_ctrl": mp_c - m1_c,
        },
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-03 JSON -> {out_json} (total elapsed {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
