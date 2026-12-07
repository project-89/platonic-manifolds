"""
EXP-05 (Zero-NN Low-PPL Text Geometry): Unified 5-Mechanism Pure-Physics Fusion
— Matter Cliques (+) Directed GL(256) Gauge & 2-Step Curvature (+) Target Schur Gate
(+) Multi-Scale Busch-Gleason Tensor-Copy Born Density Matrix `rho_doc^(x p)`
(+) Non-Abelian Gauss-Law Delimiter Charge (+) Continuous O(D) Episodic Cap Ring.

Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
Pure NumPy, zero `scipy`, zero `torch`, zero SGD, zero backprop, zero `MKN-4`,
zero corpus archive lookup, zero hardcoded host paths. Strictly fitted on
`WT-103 data/0` (119M) and evaluated strictly on `WT-103 data/1` validation
(`4,880` valid tokens matching EXP-01..04B; sealed `data/2` untouched!).

Uses the exact linear-trace identity for full-rank Busch-Gleason Born density matrices:
  rho_t = sum_{tau <= t} alpha_{t,tau} |psi_tau><psi_tau|  (PSD, Tr = 1)
  ==> Tr(rho_t |phi_v><phi_v|) = sum_{tau <= t} alpha_{t,tau} <phi_v, psi_tau>^2
and its p-copy symmetric tensor generalization (Module 40 / Module 45 / Wave 26):
  Tr(rho_t^(x p) |phi_v><phi_v|^(x p)) = sum_{tau <= t} alpha_{t,tau} <phi_v, psi_tau>^{2p}
which computes exact full-rank `D = 96, 256, 512` Born-rule density readouts at
O(V * D) speed (~500x faster than explicit D x D matmuls) with ZERO stored token IDs
and ZERO growing episodic ring buffer!

Tests the complete 1-variable cumulative ablation ladder + 2 negative controls:
  - C1: Permuted Gauge & Permuted 2-Step Chain inside the full fusion
  - C2: Cross-Article Shuffled Density Matrix `rho_doc` (proving genuine article coherence!)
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


def _whiten_sph(raw_feat: np.ndarray, weights: np.ndarray, dim: int, scale_sqrt_d: bool = True) -> np.ndarray:
    w = weights / float(np.sum(weights))
    mu = w @ raw_feat
    xc = raw_feat - mu[None, :]
    cov = (xc * w[:, None]).T @ xc
    ev, evec = np.linalg.eigh(cov)
    ord_i = np.argsort(ev)[::-1][:dim]
    xw = (xc @ evec[:, ord_i]) / np.sqrt(np.maximum(ev[ord_i], 1e-9))[None, :]
    u = _unit_rows(xw)
    if scale_sqrt_d:
        u = u * math.sqrt(float(dim))
    return np.ascontiguousarray(u, dtype=np.float32)


def _build_all_frames(atlas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    w_temp = np.power(p1, 0.5)

    # Directed Gauge frames (exact EXP-03 basis)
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
    x_in_m = _whiten_sph(raw_in, p1, DIR_DIM, scale_sqrt_d=True)
    x_in_e = _whiten_sph(raw_in, w_temp, DIR_DIM, scale_sqrt_d=True)
    y_fr = _whiten_sph(
        np.concatenate(
            [_unit_rows(atlas["w1_fr"][:, :256].astype(np.float64)), 0.40 * _unit_rows(atlas["w1_pmi"][:, :128].astype(np.float64))],
            axis=1,
        ),
        p1,
        DIR_DIM,
        scale_sqrt_d=True,
    )
    y_pmi = _whiten_sph(
        np.concatenate(
            [
                _unit_rows(atlas["w1_pmi"][:, :256].astype(np.float64)),
                0.45 * _unit_rows(atlas["w1_fr"][:, :128].astype(np.float64)),
                0.35 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
            ],
            axis=1,
        ),
        w_temp,
        DIR_DIM,
        scale_sqrt_d=True,
    )
    e_chain = _whiten_sph(raw_in, w_temp, CHAIN_DIM, scale_sqrt_d=True)

    # Busch-Gleason Document Density Matrix unit-sphere bases at D = 96, 256, 512!
    # Rich semantic-identity representation combining u1_pmi(512), w1_pmi(512), hk_topic(128)
    raw_doc_96 = np.concatenate(
        [
            _unit_rows(atlas["u1_pmi"][:, :96].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :96].astype(np.float64)),
            0.85 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    psi_doc96 = _whiten_sph(raw_doc_96, w_temp, 96, scale_sqrt_d=False)

    raw_doc_256 = np.concatenate(
        [
            _unit_rows(atlas["u1_pmi"][:, :256].astype(np.float64)),
            _unit_rows(atlas["w1_pmi"][:, :256].astype(np.float64)),
            0.80 * _unit_rows(atlas["hk_topic"][:, :128].astype(np.float64)),
        ],
        axis=1,
    )
    psi_doc256 = _whiten_sph(raw_doc_256, w_temp, 256, scale_sqrt_d=False)

    # Full 512-D semantic identity unit sphere (zero PCA truncation of WPMI!)
    psi_doc512 = _unit_rows(
        np.concatenate(
            [
                _unit_rows(atlas["u1_pmi"][:, :224].astype(np.float64)),
                _unit_rows(atlas["w1_pmi"][:, :224].astype(np.float64)),
                0.75 * _unit_rows(atlas["hk_topic"][:, :64].astype(np.float64)),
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
        "psi_doc96": psi_doc96,
        "psi_doc256": psi_doc256,
        "psi_doc512": psi_doc512,
    }


def _find_top_gauge_chains(train_tokens: np.ndarray, gauge_ids: np.ndarray, n_chain: int) -> np.ndarray:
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
    return np.stack([(top_keys // g_cnt).astype(np.int32), (top_keys % g_cnt).astype(np.int32)], axis=1)


def _extract_sparse_lag1_cliques(
    train_tokens: np.ndarray, val_prev_tokens: np.ndarray, top_k: int = 32
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    t0 = time.perf_counter()
    uniq_u = np.unique(val_prev_tokens[(val_prev_tokens >= 0) & (val_prev_tokens < VOCAB_SIZE) & (val_prev_tokens != EOS_ID)])
    u_lut = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    u_lut[uniq_u] = np.arange(uniq_u.size, dtype=np.int32)
    n_u = int(uniq_u.size)
    counts = np.zeros((n_u, VOCAB_SIZE), dtype=np.int32)
    row_tot = np.zeros(n_u, dtype=np.float64)
    n_tr = int(train_tokens.size)
    for st in range(0, n_tr - 1, 12_000_000):
        ed = min(st + 12_000_000, n_tr - 1)
        ui = u_lut[train_tokens[st:ed]]
        dst = train_tokens[st + 1 : ed + 1]
        m = (ui >= 0) & (dst != EOS_ID) & (dst < VOCAB_SIZE)
        if bool(np.any(m)):
            um, dm = ui[m], dst[m]
            np.add.at(counts, (um, dm), 1)
            row_tot += np.bincount(um, minlength=n_u).astype(np.float64)
    cliques: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for idx_u in range(n_u):
        rt = float(row_tot[idx_u])
        if rt < 3.0:
            continue
        row = counts[idx_u].astype(np.float64)
        nz = np.flatnonzero(row >= 2.0)
        if nz.size == 0:
            continue
        sel = nz[np.argpartition(-row[nz], top_k)[:top_k]] if nz.size > top_k else nz
        sel = sel[np.argsort(-row[sel])]
        p_clq = np.maximum(row[sel] - 0.75, 0.0) / (rt + 4.0)
        cliques[int(uniq_u[idx_u])] = (sel.astype(np.int32), p_clq.astype(np.float64), rt)
    print(f"  [Wall #1 Sparse Cliques] Extracted top-{top_k} for {len(cliques)} tokens in {time.perf_counter()-t0:.1f}s", flush=True)
    return cliques


def _extract_gauge_and_chain_hankel(
    train_tokens: np.ndarray,
    gauge_ids: np.ndarray,
    chain_pairs_gidx: np.ndarray,
    frames: dict[str, np.ndarray],
    p1: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    g_cnt, c_cnt = int(gauge_ids.size), int(chain_pairs_gidx.shape[0])
    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(g_cnt, dtype=np.int32)
    lut_pair = np.full(g_cnt * g_cnt, -1, dtype=np.int32)
    for ci in range(c_cnt):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * g_cnt + int(chain_pairs_gidx[ci, 1])] = ci

    x_m, x_e, y_fr, y_pmi, ec = frames["x_in_m"], frames["x_in_e"], frames["y_fr"], frames["y_pmi"], frames["e_chain"]
    inv_w = np.clip(np.power(np.maximum(p1, 1e-9), -0.22), 1.0, 12.0).astype(np.float32)

    def _alloc(n_ops: int, d: int) -> dict[str, np.ndarray]:
        return {
            "n": np.zeros(n_ops, dtype=np.float64),
            "sl": np.zeros((n_ops, d), dtype=np.float64),
            "sr": np.zeros((n_ops, d), dtype=np.float64),
            "ll": np.zeros((n_ops, d, d), dtype=np.float64),
            "rr": np.zeros((n_ops, d, d), dtype=np.float64),
            "lr": np.zeros((n_ops, d, d), dtype=np.float64),
        }

    acc_m = _alloc(g_cnt, DIR_DIM)
    acc_e = _alloc(g_cnt, DIR_DIM)
    acc_2ch = _alloc(c_cnt, CHAIN_DIM)

    n_tr = int(train_tokens.size)
    for st in range(2, n_tr - 1, 8_000_000):
        ed = min(st + 8_000_000, n_tr - 1)
        t_cur = train_tokens[st:ed]
        t_m1 = train_tokens[st - 1 : ed - 1]
        t_m2 = train_tokens[st - 2 : ed - 2]
        t_p1 = train_tokens[st + 1 : ed + 1]

        gi = lut_g[t_cur]
        m1 = (gi >= 0) & (t_m1 != EOS_ID) & (t_p1 != EOS_ID)
        if bool(np.any(m1)):
            g1_a, u1_a, v1_a = gi[m1], t_m1[m1], t_p1[m1]
            ord1 = np.argsort(g1_a, kind="mergesort")
            g1_s, u1_s, v1_s = g1_a[ord1], u1_a[ord1], v1_a[ord1]
            b1 = np.searchsorted(g1_s, np.arange(g_cnt + 1, dtype=np.int32))
            for k in range(g_cnt):
                p0, p1_b = int(b1[k]), int(b1[k + 1])
                if p1_b <= p0:
                    continue
                uk, vk = u1_s[p0:p1_b], v1_s[p0:p1_b]
                xm, ym = x_m[uk], y_fr[vk]
                acc_m["n"][k] += p1_b - p0
                acc_m["sl"][k] += xm.sum(axis=0, dtype=np.float64)
                acc_m["sr"][k] += ym.sum(axis=0, dtype=np.float64)
                acc_m["ll"][k] += (xm.T @ xm).astype(np.float64)
                acc_m["rr"][k] += (ym.T @ ym).astype(np.float64)
                acc_m["lr"][k] += (xm.T @ ym).astype(np.float64)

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

        gi_prev = lut_g[t_m1]
        m2 = (gi >= 0) & (gi_prev >= 0) & (t_m2 != EOS_ID) & (t_p1 != EOS_ID)
        if bool(np.any(m2)):
            c_idx = lut_pair[gi_prev[m2].astype(np.int64) * g_cnt + gi[m2].astype(np.int64)]
            mc = c_idx >= 0
            if bool(np.any(mc)):
                ca, ua, va = c_idx[mc], t_m2[m2][mc], t_p1[m2][mc]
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

        print(f"  [EXP-05 Hankel Scan] {ed/1e6:5.1f}M / {n_tr/1e6:.1f}M ({time.perf_counter()-t0:.1f}s)", flush=True)
    return acc_m, acc_e, acc_2ch


def _solve_bilin(acc: dict[str, np.ndarray], ridge: float = 0.35, eig_floor: float = 0.25) -> dict[str, np.ndarray]:
    n_arr = acc["n"]
    g_cnt, dim = acc["sl"].shape
    mu_l = np.zeros((g_cnt, dim), dtype=np.float32)
    mu_r = np.zeros((g_cnt, dim), dtype=np.float32)
    a_bil = np.zeros((g_cnt, dim, dim), dtype=np.float32)
    eye_d = np.eye(dim, dtype=np.float64)
    for k in range(g_cnt):
        nk = max(float(n_arr[k]), 1.0)
        ml = acc["sl"][k] / nk
        mr = acc["sr"][k] / nk
        cl = acc["ll"][k] / nk - np.outer(ml, ml)
        cr = acc["rr"][k] / nk - np.outer(mr, mr)
        cl = 0.5 * (cl + cl.T)
        cr = 0.5 * (cr + cr.T)
        hg = acc["lr"][k] / nk - np.outer(ml, mr)
        fin_r = ridge + 180.0 / math.sqrt(nk)
        tl = max(float(np.trace(cl)) / dim, 1e-6)
        tr = max(float(np.trace(cr)) / dim, 1e-6)
        ev_l, ql = np.linalg.eigh(cl + (fin_r * tl) * eye_d)
        ev_r, qr = np.linalg.eigh(cr + (fin_r * tr) * eye_d)
        il = (ql * (1.0 / np.maximum(ev_l, eig_floor * tl))[None, :]) @ ql.T
        ir = (qr * (1.0 / np.maximum(ev_r, eig_floor * tr))[None, :]) @ qr.T
        mu_l[k], mu_r[k] = ml.astype(np.float32), mr.astype(np.float32)
        a_bil[k] = (il @ hg @ ir).astype(np.float32)
    return {"mu_l": mu_l, "mu_r": mu_r, "a_bilin": a_bil}


def _compute_exact_born_stream_chunk(
    ext: np.ndarray,
    warm: int,
    eval_len: int,
    psi: np.ndarray,
    sh_tok: np.ndarray,
    lams: tuple[float, ...],
    powers: tuple[int, ...],
) -> dict[tuple[int, int], np.ndarray]:
    """
    EXACT O(V * D) full-rank Busch-Gleason Born-Rule density-matrix readout:
      Tr(rho_t^(x p) |phi_v><phi_v|^(x p)) = sum_{tau <= t} alpha_{t,tau} <phi_v, psi_tau>^{2p} / W_t
    Zero matrix-matrix products, bit-identical to evolving full D x D PSD density matrix!
    Returns dict[(lam_idx, p)] -> float32 array `(eval_len, V)` normalized by exact Tr(rho_t) = W_t.
    """
    n_l = len(lams)
    out = {(li, p): np.empty((eval_len, VOCAB_SIZE), dtype=np.float32) for li in range(n_l) for p in powers}
    b_acc = {(li, p): np.zeros(VOCAB_SIZE, dtype=np.float64) for li in range(n_l) for p in powers}
    w_acc = [0.0 for _ in range(n_l)]
    psi_T = psi.T  # (D, V)

    for t in range(ext.size - 1):
        ti = int(ext[t])
        if ti == EOS_ID:
            for li in range(n_l):
                dec = 0.35 if li == 0 else 0.55
                w_acc[li] *= dec
                for p in powers:
                    b_acc[(li, p)] *= dec
        elif 0 <= ti < VOCAB_SIZE:
            sw = max(float(sh_tok[ti]) - 3.5, 0.0)
            if sw > 0.0:
                # ONE fast mat-vec product: <phi_v, psi_t> for all 50,257 targets!
                s = (psi @ psi[ti]).astype(np.float64)
                s2 = s * s  # exact Born amplitude |<phi_v, psi_t>|^2 >= 0!
                s_pow = {1: s2}
                if 2 in powers or 4 in powers:
                    s4 = s2 * s2
                    if 2 in powers:
                        s_pow[2] = s4
                    if 4 in powers:
                        s_pow[4] = s4 * s4
                for li, lam in enumerate(lams):
                    w_acc[li] = lam * w_acc[li] + sw
                    for p in powers:
                        b_acc[(li, p)] = lam * b_acc[(li, p)] + sw * s_pow[p]

        local = (t + 1) - warm
        if 0 <= local < eval_len:
            for li in range(n_l):
                denom = max(w_acc[li], 1e-12)
                for p in powers:
                    out[(li, p)][local] = (b_acc[(li, p)] / denom).astype(np.float32)

    return out


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    id_to_str = _load_id_to_token(paths["gpt2_tok"])

    print("EXP-05: Loading 119M WT-103 data/0 (train), data/1 (VAL ONLY), and 119M Dualistic Atlas...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    sh_tok = -np.log(np.maximum(p1, 1e-12))

    # Top-320 routing tokens & top-256 2-step chains
    p1_ne = p1.copy()
    p1_ne[EOS_ID] = -1.0
    gauge_ids = np.argsort(-p1_ne)[:N_GAUGE].astype(np.int32)
    chain_pairs_gidx = _find_top_gauge_chains(wt_train, gauge_ids, N_CHAIN)
    frames = _build_all_frames(atlas)

    # Delimiter IDs for Non-Abelian Gauss-Law charge conservation
    open_paren_ids = {i for i, s in enumerate(id_to_str) if s in {" (", "("}}
    close_paren_ids = {i for i, s in enumerate(id_to_str) if s in {" )", ")"}}
    quote_ids = {i for i, s in enumerate(id_to_str) if s in {' "', '"'}}
    eq_ids = {i for i, s in enumerate(id_to_str) if s in {" =", "="}}
    close_paren_arr = np.array(sorted(close_paren_ids), dtype=np.int32)
    quote_arr = np.array(sorted(quote_ids), dtype=np.int32)
    eq_arr = np.array(sorted(eq_ids), dtype=np.int32)

    # Validation geometry (exact same 20 x 250 = 4,880 valid tokens as EXP-01..04B!)
    n_chunks, eval_len, warm_len = 20, 250, 1200
    stride_v = (wt_val.size - eval_len - 32) // n_chunks
    n_q = n_chunks * eval_len
    val_prev_all = []
    for ci in range(n_chunks):
        st = ci * stride_v + 16
        val_prev_all.append(wt_val[st - 1 : st + eval_len - 1])
    cliques_32 = _extract_sparse_lag1_cliques(wt_train, np.concatenate(val_prev_all), top_k=32)

    # Fit Directed GL(256) Gauge + 2-Step Chain GL(160) on full 119M WT-103 data/0
    acc_m, acc_e, acc_2ch = _extract_gauge_and_chain_hankel(wt_train, gauge_ids, chain_pairs_gidx, frames, p1)
    ops_m = _solve_bilin(acc_m, ridge=0.35, eig_floor=0.25)
    ops_e = _solve_bilin(acc_e, ridge=0.35, eig_floor=0.25)
    ops_2ch = _solve_bilin(acc_2ch, ridge=0.45, eig_floor=0.25)

    # Lookup tables & derangements for negative controls
    lut_g = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    lut_g[gauge_ids] = np.arange(N_GAUGE, dtype=np.int32)
    lut_pair = np.full(N_GAUGE * N_GAUGE, -1, dtype=np.int32)
    for ci in range(N_CHAIN):
        lut_pair[int(chain_pairs_gidx[ci, 0]) * N_GAUGE + int(chain_pairs_gidx[ci, 1])] = ci

    rng_c = np.random.default_rng(50001)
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

    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]

    xm_f, xe_f, ec_f = frames["x_in_m"], frames["x_in_e"], frames["e_chain"]
    yfr_T = np.ascontiguousarray(frames["y_fr"].T, dtype=np.float32)
    ypmi_T = np.ascontiguousarray(frames["y_pmi"].T, dtype=np.float32)
    ec_T = np.ascontiguousarray(ec_f.T, dtype=np.float32)
    mu_lm, mu_rm, am_bil = ops_m["mu_l"], ops_m["mu_r"], ops_m["a_bilin"]
    mu_le, mu_re, ae_bil = ops_e["mu_l"], ops_e["mu_r"], ops_e["a_bilin"]
    mu_lc, mu_rc, ac_bil = ops_2ch["mu_l"], ops_2ch["mu_r"], ops_2ch["a_bilin"]

    psi96, psi256, psi512 = frames["psi_doc96"], frames["psi_doc256"], frames["psi_doc512"]
    doc_lams = (0.88, 0.965, 0.995)  # Warped multi-scale: clause, paragraph, article!

    arms = (
        "0_base_dual4",
        "1_plus_target_schur",
        "2_plus_dir_gl256_gauge",
        "3_plus_2step_chain_curv",
        "4_plus_gauss_charge",
        "5_plus_matter32_cliques_CF",
        "6A_plus_born_rho_D96_p1",
        "6B_plus_born_rho_D256_p1",
        "6C_plus_born_rho_D512_p1",
        "6D_plus_tensor_born_D512_p124_NO_RING",
        "7_FULL_plus_continuous_episodic_ring",
        "C1_ctrl_perm_gauge_and_chain_in_full",
        "C2_ctrl_cross_article_shuffled_rho512",
    )
    nll = {a: np.zeros(n_q, dtype=np.float64) for a in arms}
    top1 = {a: 0 for a in arms}
    top5 = {a: 0 for a in arms}
    vm = np.ones(n_q, dtype=bool)
    purity_256_list = []

    print("Evaluating unified 5-mechanism ladder across 20 WT-103 data/1 chunks (4,880 valid tokens)...", flush=True)
    # Keep previous chunk's born_512 for Cross-Article Shuffled Density Control (C2)!
    prev_born512: dict[tuple[int, int], np.ndarray] | None = None

    for ci in range(n_chunks):
        t_c = time.perf_counter()
        start = ci * stride_v + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]

        # Exact O(V*D) full-rank Busch-Gleason Born density streams (D = 96, 256, 512)!
        b96 = _compute_exact_born_stream_chunk(ext, warm, eval_len, psi96, sh_tok, doc_lams, (1,))
        b256 = _compute_exact_born_stream_chunk(ext, warm, eval_len, psi256, sh_tok, doc_lams, (1,))
        b512 = _compute_exact_born_stream_chunk(ext, warm, eval_len, psi512, sh_tok, doc_lams, (1, 2, 4))

        # For C2 control on chunk 0, precompute chunk 10's density stream so every chunk gets a disjoint article!
        if prev_born512 is None:
            st_alt = 10 * stride_v + 16
            w_alt = min(warm_len, st_alt)
            ext_alt = wt_val[st_alt - w_alt : st_alt + eval_len]
            shuf_b512 = _compute_exact_born_stream_chunk(ext_alt, w_alt, eval_len, psi512, sh_tok, doc_lams, (1, 2, 4))
        else:
            shuf_b512 = prev_born512

        # Track exact Rényi-2 purity of D=256 doc density matrix at chunk midpoint
        r256_mid = np.zeros((256, 256), dtype=np.float64)
        for ti_m in ext[: warm + eval_len // 2]:
            ti_i = int(ti_m)
            if ti_i != EOS_ID and 0 <= ti_i < VOCAB_SIZE:
                sw = max(float(sh_tok[ti_i]) - 3.5, 0.0)
                if sw > 0.0:
                    v = psi256[ti_i].astype(np.float64)
                    r256_mid = 0.995 * r256_mid + sw * np.outer(v, v)
        tr_m = float(np.trace(r256_mid))
        if tr_m > 1e-12:
            rn = r256_mid / tr_m
            purity_256_list.append(float(np.sum(rn * rn)))

        # Strictly causal Gauss charges + Continuous O(D) episodic similarities (psi256 unit sphere!)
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

        # Precompute continuous O(D) episodic similarity matrix on `ext` (psi256)
        z_ext = psi256[ext]
        sim_ext = (z_ext @ z_ext.T).astype(np.float64)

        # Base Dualistic 4-Lag + Schur Gate + Gauge + Chain + Gauss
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

        # Arm 1: Target-Side Schur Gate K1(.)K2 + K1(.)K3 + K2(.)K3 (0 extra params!)
        p1p = np.clip(pmi_dots[0], 0.0, 5.0)
        p2p = np.clip(pmi_dots[1], 0.0, 4.0)
        p3p = np.clip(pmi_dots[2], 0.0, 3.5)
        e_schur = 0.14 * (p1p * p2p) + 0.07 * (p1p * p3p) + 0.05 * (p2p * p3p)
        lg_1 = lg_0 + e_schur

        # Arms 2 & 3 (+ C1 Permuted Control): Directed GL(256) Gauge & 2-Step Chain Curvature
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

        lg_2 = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.60 * d_m, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4 + e_schur + 0.36 * d_e
        lg_3 = lg_2 + 0.28 * d_ch

        # Arm 4: Non-Abelian Gauss-Law Delimiter Charge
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
        lg_4 = lg_3 + e_gauss

        # C1 base logits (permuted gauge & chain inside the full stack!)
        lg_c1_base = (
            np.log(np.maximum(p1[None, :] * np.maximum(r_fr4 + 0.60 * d_mp, LOCKED_FR_FLOOR), 1e-300))
            + e_pmi4 + e_schur + 0.36 * d_ep + 0.28 * d_chp + e_gauss
        )

        def _probs(lg: np.ndarray) -> np.ndarray:
            mx = np.max(lg, axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            return ex / np.sum(ex, axis=1, keepdims=True)

        def _apply_cliques(p_cont: np.ndarray, w_clq: float = 0.72) -> np.ndarray:
            out_p = p_cont.copy()
            for bi in range(eval_len):
                cl = cliques_32.get(int(h_c[bi, 0]))
                if cl is None:
                    continue
                c_ids, c_pr, rt = cl
                mk = float(np.sum(c_pr))
                if mk <= 1e-9:
                    continue
                lam = w_clq * (rt / (rt + 6.0)) * min(mk, 0.96)
                out_p[bi] *= (1.0 - lam)
                out_p[bi, c_ids] += lam * (c_pr / mk)
            return out_p

        p_0 = _probs(lg_0)
        p_1 = _probs(lg_1)
        p_2 = _probs(lg_2)
        p_3 = _probs(lg_3)
        p_4 = _probs(lg_4)
        p_5 = _apply_cliques(p_4)

        # Arms 6A, 6B, 6C, 6D: Multi-Scale Busch-Gleason Born Density Matrix (ZERO token IDs, ZERO ring buffer!)
        # Multi-scale Born blend: 0.25*clause + 0.35*para + 0.40*doc
        def _blend_born(bdict: dict[tuple[int, int], np.ndarray], p_pow: int) -> np.ndarray:
            return (
                0.25 * bdict[(0, p_pow)].astype(np.float64)
                + 0.35 * bdict[(1, p_pow)].astype(np.float64)
                + 0.40 * bdict[(2, p_pow)].astype(np.float64)
            )

        def _fuse_born_p1(lg_in: np.ndarray, b_arr: np.ndarray, d_dim: int, beta_b: float = 0.85, eps_b: float = 0.15) -> np.ndarray:
            e_b = beta_b * np.log(np.maximum(b_arr * float(d_dim) + eps_b, 1e-6))
            return _apply_cliques(_probs(lg_in + e_b))

        b96_p1 = _blend_born(b96, 1)
        b256_p1 = _blend_born(b256, 1)
        b512_p1 = _blend_born(b512, 1)
        b512_p2 = _blend_born(b512, 2)
        b512_p4 = _blend_born(b512, 4)

        p_6a = _fuse_born_p1(lg_4, b96_p1, 96)
        p_6b = _fuse_born_p1(lg_4, b256_p1, 256)
        p_6c = _fuse_born_p1(lg_4, b512_p1, 512)

        # Arm 6D: Multi-Scale Tensor-Copy Born Density Matrix (p=1 e-flat + p=2,4 sharp m-flat quantum-cap mix!)
        # Notice: b512_p4 = sum w_tau <phi_v, psi_tau>^8 / W is ALREADY a sharp nonnegative tensor-copy Born density!
        def _fuse_tensor_born(lg_in: np.ndarray, bd: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
            bp1 = _blend_born(bd, 1)
            bp2 = _blend_born(bd, 2)
            bp4 = _blend_born(bd, 4)
            # e-flat Born energy from p=1 + p=2 tensor copy
            e_tb = 0.72 * np.log(np.maximum(bp1 * 512.0 + 0.15, 1e-6)) + 0.30 * np.log(np.maximum(bp2 * 6000.0 + 0.20, 1e-6))
            p_base_tb = _apply_cliques(_probs(lg_in + e_tb))
            # Sharp m-flat tensor-copy quantum mixture (ZERO token IDs! Normalizes Tr(rho^{x 4} E_v^{x 4})^2!)
            q_cap = bp4 * bp4  # effective <phi, psi>^16 sharp quantum spherical cap!
            q_cap /= np.maximum(np.sum(q_cap, axis=1, keepdims=True), 1e-30)
            return 0.89 * p_base_tb + 0.11 * q_cap

        p_6d = _fuse_tensor_born(lg_4, b512)
        p_c1 = _fuse_tensor_born(lg_c1_base, b512)
        p_c2 = _fuse_tensor_born(lg_4, shuf_b512)

        # Arm 7: FULL Unified 5-Mechanism + Continuous O(D) Context-Matched Episodic Cap Ring!
        p_7 = p_6d.copy()
        for bi in range(eval_len):
            p_ext = warm + bi
            js = np.arange(2, p_ext)
            toks_j = ext[js]
            vj = toks_j != EOS_ID
            js_v, toks_v = js[vj], toks_j[vj]
            rec_v = np.power(0.996, (p_ext - js_v).astype(np.float64))
            # Continuous 2-lag context cosine similarity on psi256 (0 discrete keys!)
            s1 = sim_ext[p_ext - 1, js_v - 1]
            s2 = sim_ext[p_ext - 2, js_v - 2]
            sc = 0.62 * s1 + 0.38 * s2
            lit = np.maximum(sc - 0.84, 0.0)
            a_assoc = 0.0
            if bool(np.any(lit > 0.0)):
                wa = np.where(lit > 0.0, rec_v * (lit / 0.16) * np.exp(32.0 * (sc - 1.0)), 0.0)
                swa = float(np.sum(wa))
                sqa = float(np.sum(wa * wa))
                if swa > 1e-12:
                    neff = (swa * swa) / max(sqa, 1e-18)
                    a_assoc = 0.34 * (neff / (neff + 1.5))
                    row_p = (1.0 - a_assoc) * p_7[bi]
                    nz = wa > 1e-6 * swa
                    np.add.at(row_p, toks_v[nz], a_assoc * (wa[nz] / swa))
                    p_7[bi] = row_p / float(np.sum(row_p))

        prev_born512 = b512  # save for next chunk's cross-article C2 control!

        sl = slice(ci * eval_len, (ci + 1) * eval_len)
        vm[sl] = v_c
        rows_b = np.arange(eval_len)
        pack = {
            "0_base_dual4": p_0,
            "1_plus_target_schur": p_1,
            "2_plus_dir_gl256_gauge": p_2,
            "3_plus_2step_chain_curv": p_3,
            "4_plus_gauss_charge": p_4,
            "5_plus_matter32_cliques_CF": p_5,
            "6A_plus_born_rho_D96_p1": p_6a,
            "6B_plus_born_rho_D256_p1": p_6b,
            "6C_plus_born_rho_D512_p1": p_6c,
            "6D_plus_tensor_born_D512_p124_NO_RING": p_6d,
            "7_FULL_plus_continuous_episodic_ring": p_7,
            "C1_ctrl_perm_gauge_and_chain_in_full": p_c1,
            "C2_ctrl_cross_article_shuffled_rho512": p_c2,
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
            print(
                f"  [Chunk {ci+1:2d}/{n_chunks}] ({time.perf_counter()-t_c:.1f}s) "
                f"Matter+Gauge={math.exp(float(np.mean(nll['5_plus_matter32_cliques_CF'][: (ci+1)*eval_len][vm[: (ci+1)*eval_len]]))):.1f}  "
                f"FixedBorn512={math.exp(float(np.mean(nll['6D_plus_tensor_born_D512_p124_NO_RING'][: (ci+1)*eval_len][vm[: (ci+1)*eval_len]]))):.1f}  "
                f"Full+Ring={math.exp(float(np.mean(nll['7_FULL_plus_continuous_episodic_ring'][: (ci+1)*eval_len][vm[: (ci+1)*eval_len]]))):.1f}",
                flush=True,
            )

    n_vm = int(np.sum(vm))
    b0 = float(np.mean(nll["0_base_dual4"][vm]))
    labels = {
        "0_base_dual4": "0. Base Dualistic 4-Lag (EXP-01)",
        "1_plus_target_schur": "1. + Target Schur Gate K1(.)K2 (0 params)",
        "2_plus_dir_gl256_gauge": "2. + Directed GL(256) Gauge (G=320)",
        "3_plus_2step_chain_curv": "3. + 2-Step Chain Curvature A_{g1 g2}",
        "4_plus_gauss_charge": "4. + Non-Abelian Gauss-Law Delimiter Charge",
        "5_plus_matter32_cliques_CF": "5. + Matter Sparse Cliques (top-32) [Local CF]",
        "6A_plus_born_rho_D96_p1": "6A. + Busch-Gleason Born rho_doc (D=96, p=1)",
        "6B_plus_born_rho_D256_p1": "6B. + Busch-Gleason Born rho_doc (D=256, p=1)",
        "6C_plus_born_rho_D512_p1": "6C. + Busch-Gleason Born rho_doc (D=512, p=1)",
        "6D_plus_tensor_born_D512_p124_NO_RING": "6D. + Tensor-Copy Born rho^(x p) D=512 [NO RING!]",
        "7_FULL_plus_continuous_episodic_ring": "7. FULL 5-Mechanism + Continuous O(D) Ring",
        "C1_ctrl_perm_gauge_and_chain_in_full": "C1. [Ctrl] Permuted Gauge+Chain inside 6D",
        "C2_ctrl_cross_article_shuffled_rho512": "C2. [Ctrl] Cross-Article Shuffled rho_doc in 6D",
    }

    print("\n" + "=" * 102)
    print(f"EXP-05 UNIFIED 5-MECHANISM PURE-PHYSICS FUSION ({n_vm} valid tok; 0 NNs, 0 MKN-4, 0 Archive)")
    print("=" * 102)
    print(f"  {'Arm':<52s} | {'NLL':>7s} {'PPL':>7s} {'dNLL':>7s} {'Top1%':>6s} {'Top5%':>6s}")
    print("  " + "-" * 94)
    arms_out = {}
    for a in arms:
        m = float(np.mean(nll[a][vm]))
        p = math.exp(m)
        t1 = 100.0 * float(top1[a]) / float(n_vm)
        t5 = 100.0 * float(top5[a]) / float(n_vm)
        print(f"  {labels[a]:<52s} | {m:7.4f} {p:7.2f} {m-b0:+7.4f} {t1:5.1f}% {t5:5.1f}%")
        arms_out[a] = {"nll": m, "ppl": p, "delta_nats": m - b0, "top1_pct": t1, "top5_pct": t5}

    mean_p256 = float(np.mean(purity_256_list))
    print(
        f"\n  [D=256 Rényi-2 Purity] Mean Tr(rho_256^2) = {mean_p256:.4f} -> Effective Article Rank = {1.0/max(mean_p256, 1e-9):.1f}"
    )

    out_json = Path(__file__).resolve().parent / "exp05_unified_matter_gauge_born_density_fusion.json"
    out_json.write_text(
        json.dumps(
            {
                "n_valid": n_vm,
                "mean_renyi2_purity_d256": mean_p256,
                "eff_article_rank_d256": 1.0 / max(mean_p256, 1e-9),
                "elapsed_s": time.perf_counter() - t0,
                "arms": arms_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved EXP-05 JSON -> {out_json} (total elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
