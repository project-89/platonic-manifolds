#!/usr/bin/env python3
"""
Streaming Multi-Domain Platonic Manifold Atlas & Modular FoldCore Cartridge Builder (v2.0.0)
============================================================================================
Single-pass, bounded-RAM streaming builder conforming strictly to `atlases/ATLAS_ABI_v2.md`.
Produces drop-in compatible artifacts for BOTH:
  - `living-mind` (Wave 14A/14B/15 `atlas_highdim_v2.npz` + `vaults/vault_*_L256.npz`)
  - `platonic-manifolds` (`atlas_manifold_v2.npz`: 512D/768D spectral + Zero-SVD Coherence Capital
    bath for LLM steering & <1 ms zero-drift online insertion)

Core Physics Principles:
  - Zero neural networks, zero backpropagation, zero SGD.
  - Strictly strips RLHF assistant boilerplate ("As an AI", "language model", etc.) so the
    first-person "I" neighborhood stays clean for emergent L2 Witness self-crystallization.
  - Supports local offline smoke/cached builds (`local_smoke`) AND live multi-billion-token
    HuggingFace Parquet streaming (`multidomain_1b`, `multidomain_2b`, `multidomain_5b`,
    `multidomain_10b`) over:
      1. Clean Web & Culture (30%): `commoncrawl/atlantic-cc-v1.0` + `HuggingFaceFW/fineweb-edu`
      2. World Facts (15%): `wikimedia/wikipedia` (skipped cleanly with `--no-wikipedia`)
      3. Physics, Math & Sciences (20%): `open-web-math/open-web-math` + STEM/arXiv
      4. Lean 4 Proofs & Reasoning Traces (15%): `nvidia/Nemotron-Math-Proofs-v1`,
         `AI-MO/NuminaMath-LEAN`, + local Project 89 `Foundation/` (`3,203` nodes, `0 sorry`)
      5. Literature, Essays & Stories (15%): `PG-19` / clean narrative fiction & dialogue
      6. Uncorrupted Reflective Prose (5%): scientific notebooks, philosophy, essays (no persona!)
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import pathlib
import re
import sys
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.special as sps

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = REPO_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from zero_nn.sparse_coherence_capital import solve_sparse_directed_coherence_capital

V_GPT2 = 50257
EOS_ID = 50256

# RLHF Assistant-persona boilerplate filter — keeps the "I" neighborhood uncorrupted!
ASSISTANT_BOILERPLATE_RE = re.compile(
    r"(?:as an ai(?: language model| assistant)?|as a large language model|"
    r"i(?:'m| am) an ai(?: assistant| language model)?|"
    r"i cannot fulfill this request|certainly! here is|sure, i(?:'d| would) be happy to help|"
    r"my knowledge cutoff|trained by openai|trained by anthropic|trained by google)",
    re.IGNORECASE,
)

PROFILES: Dict[str, List[Tuple[int, int, int]]] = {
    # (lag, dim_fr, dim_pmi)
    "compact": [(1, 512, 512), (2, 256, 256), (3, 128, 128), (4, 96, 96)],
    "wave14a_full": [(1, 2048, 2048), (2, 1024, 1024), (3, 512, 512), (4, 512, 512)],
}

DOMAIN_ID_MAP = {
    "web_culture": 0,
    "world_facts": 1,
    "physics_math": 2,
    "lean4_proofs": 3,
    "lit_stories": 4,
    "reflective_prose": 5,
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_rows(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(nrm, 1e-12)


def get_gpt2_encoder():
    """Prefer tiktoken (10x faster for billion-token streaming); fall back to transformers."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return lambda s: enc.encode(s, disallowed_special=())
    except Exception:
        sys.modules["torchvision"] = None  # type: ignore[assignment]
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        return lambda s: tok.encode(s, add_special_tokens=False)


def clean_doc_text(text: str) -> Tuple[str, int]:
    """Reject or sanitize documents containing RLHF assistant boilerplate."""
    if not text or len(text) < 40:
        return "", 0
    hits = len(ASSISTANT_BOILERPLATE_RE.findall(text))
    if hits > 0:
        # Drop heavily assistant-framed docs cleanly rather than leaving broken fragments
        return "", hits
    return text, 0


def iter_local_parquet_texts(parquet_paths: Sequence[pathlib.Path], text_cols: Sequence[str] = ("text", "content")) -> Iterator[str]:
    import pyarrow.parquet as pq
    for p in parquet_paths:
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        col = next((c for c in text_cols if c in pf.schema.names), None)
        if col is None:
            continue
        for batch in pf.iter_batches(batch_size=256, columns=[col]):
            for val in batch.column(0).to_pylist():
                if isinstance(val, str) and val.strip():
                    yield val


def iter_local_foundation_lean(foundation_root: pathlib.Path) -> Iterator[str]:
    """Stream Project 89's own machine-checked Lean 4 modules (0 sorry)."""
    if not foundation_root.exists():
        return
    for p in sorted(foundation_root.rglob("*.lean")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if txt.strip():
                yield f"-- File: {p.relative_to(foundation_root)}\n{txt}"
        except Exception:
            continue


def iter_hf_streaming_texts(
    dataset_name: str,
    config_name: Optional[str] = None,
    split: str = "train",
    mode: str = "default",
) -> Iterator[str]:
    """Zero-disk streaming iterator over verified HuggingFace Parquet datasets."""
    from datasets import load_dataset
    kwargs = {"split": split, "streaming": True}
    ds = load_dataset(dataset_name, config_name, **kwargs) if config_name else load_dataset(dataset_name, **kwargs)
    for row in ds:
        if mode == "nemotron_lean":
            # Full bilingual Natural-Language reasoning + Kernel-Verified Lean 4 proof trace!
            msgs = row.get("messages") or []
            if not msgs:
                continue
            parts = []
            prob = row.get("problem")
            if isinstance(prob, str) and prob.strip():
                parts.append(prob.strip())
            for m in msgs:
                if m.get("role") == "assistant":
                    rc = m.get("reasoning_content")
                    ct = m.get("content")
                    if isinstance(rc, str) and len(rc.strip()) > 30:
                        parts.append(rc.strip())
                    if isinstance(ct, str) and len(ct.strip()) > 30:
                        parts.append(ct.strip())
            if len(parts) >= 2:
                yield "\n\n".join(parts)
            continue

        if mode == "wiki":
            title = str(row.get("title") or "").strip()
            txt = str(row.get("text") or "").strip()
            if txt:
                yield f"{title}\n{txt}" if title else txt
            continue

        if mode == "fineweb_high_edu":
            sc = row.get("score")
            if sc is not None and float(sc) < 3.0:
                continue
            txt = row.get("text")
            if isinstance(txt, str) and len(txt.strip()) >= 200:
                yield txt
            continue

        if mode == "atlantic_clean":
            txt = row.get("text")
            if isinstance(txt, str) and len(txt.strip()) >= 200:
                yield txt
            continue

        if "text" in row and isinstance(row["text"], str) and row["text"].strip():
            yield row["text"]
            continue

        parts = []
        for f in ("problem", "formal_statement", "formal_ground_truth", "proof", "content"):
            v = row.get(f)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
        if parts:
            yield "\n\n".join(parts)


class StreamingAtlasAccumulator:
    """
    Single-pass, bounded-RAM sparse accumulator for:
      - Unigram counts (V,)
      - Exact lag-1..4 directed counts (strictly respecting EOS doc boundaries!)
      - Harmonic window-5 directed counts (1/lag, lags 1..5)
      - Modular FoldCore episode token blocks (deduplicated high-signal passages)
    """

    def __init__(
        self,
        V: int = V_GPT2,
        chunk_tokens: int = 25_000_000,
        ep_len: int = 256,
        max_vault_episodes: int = 100_000,
    ) -> None:
        self.V = V
        self.chunk_tokens = chunk_tokens
        self.ep_len = ep_len
        self.max_vault_episodes = max_vault_episodes

        self.unigram = np.zeros(V, dtype=np.float64)
        self.lag_mats: Dict[int, sp.csr_matrix] = {
            lag: sp.csr_matrix((V, V), dtype=np.float32) for lag in (1, 2, 3, 4)
        }
        self.win5_mat = sp.csr_matrix((V, V), dtype=np.float32)
        self.total_tokens = 0
        self.domain_tokens: Dict[str, int] = {}
        self.boilerplate_drops = 0

        self._buf: List[int] = []
        self._stream_hash = hashlib.sha256()

        # Vault episode reservoir (stores compact uint16 token blocks + domain + trust)
        self.vault_blocks: List[np.ndarray] = []
        self.vault_domains: List[int] = []
        self.vault_trust: List[float] = []
        self.vault_domain_counts: Dict[str, int] = {}
        self._seen_ep_hashes: set[bytes] = set()

    def _flush_chunk(self) -> None:
        if len(self._buf) <= 5:
            return
        arr = np.asarray(self._buf, dtype=np.int32)
        self._buf.clear()
        self._stream_hash.update(arr.tobytes())

        valid = (arr >= 0) & (arr < self.V) & (arr != EOS_ID)
        is_eos = arr == EOS_ID
        self.unigram += np.bincount(arr[valid], minlength=self.V).astype(np.float64)
        doc_id = np.cumsum(is_eos, dtype=np.int64)

        for lag in (1, 2, 3, 4, 5):
            if arr.size <= lag:
                continue
            m = valid[:-lag] & valid[lag:] & (doc_id[:-lag] == doc_id[lag:])
            if not np.any(m):
                continue
            a = arr[:-lag][m]
            b = arr[lag:][m]
            w_ones = np.ones(a.size, dtype=np.float32)
            mat = sp.coo_matrix((w_ones, (a, b)), shape=(self.V, self.V), dtype=np.float32).tocsr()
            del a, b, w_ones
            if lag <= 4:
                self.lag_mats[lag] = (self.lag_mats[lag] + mat).astype(np.float32, copy=False)
            self.win5_mat = (self.win5_mat + (mat * np.float32(1.0 / float(lag)))).astype(np.float32, copy=False)
            del mat
        del arr, valid, is_eos, doc_id
        gc.collect()

    def ingest_document(
        self,
        tok_ids: List[int],
        domain: str,
        trust_c: float = 0.85,
        keep_for_vault: bool = True,
        domain_vault_cap: Optional[int] = None,
    ) -> int:
        if not tok_ids:
            return 0
        # Guard token IDs cleanly
        clean_ids = [t for t in tok_ids if 0 <= t < self.V and t != EOS_ID]
        if len(clean_ids) < 8:
            return 0
        self._buf.extend(clean_ids)
        self._buf.append(EOS_ID)
        n = len(clean_ids)
        self.total_tokens += n
        self.domain_tokens[domain] = self.domain_tokens.get(domain, 0) + n

        # Harvest non-overlapping high-signal episodes with strict per-pillar domain balance
        dom_cur = self.vault_domain_counts.get(domain, 0)
        dom_cap = self.max_vault_episodes if domain_vault_cap is None else domain_vault_cap
        if keep_for_vault and len(self.vault_blocks) < self.max_vault_episodes and dom_cur < dom_cap and n >= self.ep_len:
            dom_id = DOMAIN_ID_MAP.get(domain, 0)
            # Take up to 12 cleanly spaced blocks per very long book/document for full pillar balance
            max_per_doc = 12 if n >= 8192 else 4
            stride = max(self.ep_len, n // max_per_doc)
            for s0 in range(0, n - self.ep_len + 1, stride):
                if len(self.vault_blocks) >= self.max_vault_episodes or dom_cur >= dom_cap:
                    break
                blk = np.asarray(clean_ids[s0 : s0 + self.ep_len], dtype=np.uint16)
                sig_h = hashlib.blake2b(blk.tobytes(), digest_size=8).digest()
                if sig_h in self._seen_ep_hashes:
                    continue
                self._seen_ep_hashes.add(sig_h)
                self.vault_blocks.append(blk)
                self.vault_domains.append(dom_id)
                self.vault_trust.append(float(trust_c))
                dom_cur += 1
            self.vault_domain_counts[domain] = dom_cur

        if len(self._buf) >= self.chunk_tokens:
            self._flush_chunk()
        return n

    def finalize(self) -> str:
        self._flush_chunk()
        for lag in (1, 2, 3, 4):
            self.lag_mats[lag].sum_duplicates()
        self.win5_mat.sum_duplicates()
        return self._stream_hash.hexdigest()


def _rand_svd_linop(
    mv_fwd,
    mv_adj,
    n_rows: int,
    n_cols: int,
    rank: int,
    n_oversamples: int = 16,
    n_iter: int = 3,
    seed: int = 42,
    dtype=np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _run_svd_core(dt_use):
        rng = np.random.default_rng(seed)
        k = min(rank + n_oversamples, n_rows, n_cols)
        Q = rng.standard_normal((n_cols, k)).astype(dt_use)
        Q = mv_fwd(Q).astype(dt_use, copy=False)
        Q, _ = sla.qr(Q, mode="economic", check_finite=True)
        for _ in range(n_iter):
            Q = mv_adj(Q).astype(dt_use, copy=False)
            Q, _ = sla.qr(Q, mode="economic", check_finite=True)
            Q = mv_fwd(Q).astype(dt_use, copy=False)
            Q, _ = sla.qr(Q, mode="economic", check_finite=True)
        B = mv_adj(Q).T.astype(np.float64, copy=False)
        if not np.all(np.isfinite(B)):
            raise ValueError("Non-finite B in randomized SVD")
        try:
            Ub, s, Vt = sla.svd(B, full_matrices=False, lapack_driver="gesdd", check_finite=True)
        except sla.LinAlgError:
            Q_r, R_b = sla.qr(B.T, mode="economic", check_finite=True)
            Ub, s, Vr_t = sla.svd(R_b.T, full_matrices=False, lapack_driver="gesvd", check_finite=True)
            Vt = Vr_t @ Q_r.T
        U = Q.astype(np.float64) @ Ub
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(s)) and np.all(np.isfinite(Vt))):
            raise ValueError("Non-finite SVD factors")
        return U, s, Vt

    try:
        U, s, Vt = _run_svd_core(dtype)
    except Exception:
        # Automatic fp64 precision fallback if fp32 QR/SpMM hits numerical ill-conditioning
        U, s, Vt = _run_svd_core(np.float64)
    # Deterministic sign convention
    idx = np.argmax(np.abs(U[:, :rank]), axis=0)
    sg = np.sign(U[idx, np.arange(rank)])
    sg[sg == 0] = 1.0
    return U[:, :rank] * sg[None, :], s[:rank], Vt[:rank, :] * sg[:, None]


def fit_dualistic_lag_from_csr(
    C_lag: sp.csr_matrix,
    dim_fr: int,
    dim_pmi: int,
    min_count: int = 2,
    fr_smooth: float = 20.0,
    pmi_alpha: float = 0.25,
    pmi_cap: float = 7.5,
    n_iter: int = 2,
    seed: int = 701,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact streaming-CSR equivalent of `living_mind.dualistic_language.fit_dualistic_lag_chart_pure_numpy`:
      1. Rank-1-centered m-flat Fisher-Rao / Hellinger spectral Markov operator -> (u_fr, w_fr)
      2. e-flat frequency-weighted shifted-PPMI operator -> (u_pmi, w_pmi)
    """
    V = C_lag.shape[0]
    r_sum = np.asarray(C_lag.sum(axis=1)).ravel().astype(np.float64)
    c_sum = np.asarray(C_lag.sum(axis=0)).ravel().astype(np.float64)
    tot = max(float(r_sum.sum()), 1.0)

    coo = C_lag.tocoo(copy=False)
    keep = coo.data >= float(min_count)
    rows = coo.row[keep].astype(np.int32, copy=False)
    cols = coo.col[keep].astype(np.int32, copy=False)
    cnts = coo.data[keep].astype(np.float64, copy=False)
    del coo, keep
    gc.collect()

    # 1. Exact m-flat Fisher-Rao / Hellinger kernel (fp32 SpMM -> 3-4x faster at D=2048, exact fp64 inner SVD)
    r_eff = np.sqrt(r_sum + fr_smooth)
    c_eff = np.sqrt(c_sum + fr_smooth)
    k_vals = (cnts / (r_eff[rows] * c_eff[cols])).astype(np.float32)
    K_csr = sp.csr_matrix((k_vals, (rows, cols)), shape=(V, V), dtype=np.float32)
    K_t = K_csr.T.tocsr()
    sqrt_tot = math.sqrt(tot)
    u0 = ((r_sum / r_eff) / sqrt_tot).astype(np.float32)
    w0 = ((c_sum / c_eff) / sqrt_tot).astype(np.float32)

    u_a, s_a, vt_a = _rand_svd_linop(
        lambda X: K_csr @ X - np.outer(u0, w0 @ X),
        lambda X: K_t @ X - np.outer(w0, u0 @ X),
        V,
        V,
        rank=dim_fr,
        n_iter=n_iter,
        seed=seed,
        dtype=np.float32,
    )
    sq_a = np.sqrt(np.maximum(s_a, 0.0))[None, :]
    u_fr = np.clip((u_a * sq_a) * (sqrt_tot / r_eff)[:, None], -60000.0, 60000.0).astype(np.float16)
    w_fr = np.clip((vt_a.T * sq_a) * (sqrt_tot / c_eff)[:, None], -60000.0, 60000.0).astype(np.float16)
    del K_csr, K_t, u_a, vt_a; gc.collect()

    # 2. Exact e-flat frequency-weighted shifted-PPMI (chunked to keep peak RAM bounded at 10B)
    wr = np.power(r_sum + 10.0, pmi_alpha).astype(np.float64)
    wc = np.power(c_sum + 10.0, pmi_alpha).astype(np.float64)
    n_e = rows.size
    blk = 25_000_000
    rp_parts, cp_parts, vp_parts = [], [], []
    for e0 in range(0, n_e, blk):
        e1 = min(n_e, e0 + blk)
        r_b = rows[e0:e1]
        c_b = cols[e0:e1]
        v_b = cnts[e0:e1]
        exp_c = np.maximum((r_sum[r_b] * c_sum[c_b]) / tot, 1e-12)
        pmi = np.log(np.maximum(v_b, 1e-12) / exp_c)
        pos = pmi > 0.0
        if np.any(pos):
            r_p = r_b[pos]
            c_p = c_b[pos]
            val_p = (np.minimum(pmi[pos], pmi_cap) * wr[r_p] * wc[c_p]).astype(np.float32)
            rp_parts.append(r_p)
            cp_parts.append(c_p)
            vp_parts.append(val_p)
    del rows, cols, cnts
    gc.collect()
    rp = np.concatenate(rp_parts) if rp_parts else np.zeros(0, dtype=np.int32)
    cp = np.concatenate(cp_parts) if cp_parts else np.zeros(0, dtype=np.int32)
    p_vals = np.concatenate(vp_parts) if vp_parts else np.zeros(0, dtype=np.float32)
    del rp_parts, cp_parts, vp_parts
    gc.collect()
    P_csr = sp.csr_matrix((p_vals, (rp, cp)), shape=(V, V), dtype=np.float32)
    del rp, cp, p_vals
    gc.collect()
    P_t = P_csr.T.tocsr()
    u_p, s_p, vt_p = _rand_svd_linop(
        lambda X: P_csr @ X,
        lambda X: P_t @ X,
        V,
        V,
        rank=dim_pmi,
        n_iter=n_iter,
        seed=seed + 100,
        dtype=np.float32,
    )
    sq_p = np.sqrt(np.maximum(s_p, 0.0))[None, :]
    u_pmi = np.clip((u_p * sq_p) / wr[:, None], -60000.0, 60000.0).astype(np.float16)
    w_pmi = np.clip((vt_p.T * sq_p) / wc[:, None], -60000.0, 60000.0).astype(np.float16)
    del P_csr, P_t, u_p, vt_p; gc.collect()
    return u_fr, w_fr, u_pmi, w_pmi


def build_shifted_ppmi_win5(C_win5: sp.csr_matrix, shift_k: float = 5.0) -> sp.csr_matrix:
    """Chunked memory-safe shifted-PPMI directly in fp32 CSR (handles 650M+ nnz at 10B tokens in <4 GB peak)."""
    V = C_win5.shape[0]
    r_sum = np.asarray(C_win5.sum(axis=1)).ravel().astype(np.float64)
    c_sum = np.asarray(C_win5.sum(axis=0)).ravel().astype(np.float64)
    total_w = max(float(r_sum.sum()), 1.0)
    log_shift = math.log(shift_k)
    log_tot = math.log(total_w)
    log_r = np.log(np.maximum(r_sum, 1e-12))
    log_c = np.log(np.maximum(c_sum, 1e-12))

    indptr = C_win5.indptr
    indices = C_win5.indices
    data = C_win5.data

    out_indptr = np.zeros(V + 1, dtype=np.int64)
    kept_cols_list: List[np.ndarray] = []
    kept_vals_list: List[np.ndarray] = []

    row_blk = 2048
    for r0 in range(0, V, row_blk):
        r1 = min(V, r0 + row_blk)
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p0 == p1:
            out_indptr[r0 + 1 : r1 + 1] = out_indptr[r0]
            continue
        row_lens = np.diff(indptr[r0 : r1 + 1])
        row_ids = np.repeat(np.arange(r0, r1, dtype=np.int32), row_lens)
        col_ids = indices[p0:p1]
        vals = data[p0:p1].astype(np.float64, copy=False)
        pmi = (np.log(np.maximum(vals, 1e-12)) + log_tot) - (log_r[row_ids] + log_c[col_ids]) - log_shift
        keep = pmi > 0.0
        if np.any(keep):
            kept_r = row_ids[keep]
            kept_cols_list.append(col_ids[keep].astype(np.int32, copy=False))
            kept_vals_list.append(pmi[keep].astype(np.float32, copy=False))
            cnts_r = np.bincount(kept_r - r0, minlength=r1 - r0)
            out_indptr[r0 + 1 : r1 + 1] = out_indptr[r0] + np.cumsum(cnts_r)
        else:
            out_indptr[r0 + 1 : r1 + 1] = out_indptr[r0]

    all_cols = np.concatenate(kept_cols_list) if kept_cols_list else np.zeros(0, dtype=np.int32)
    all_vals = np.concatenate(kept_vals_list) if kept_vals_list else np.zeros(0, dtype=np.float32)
    del kept_cols_list, kept_vals_list
    gc.collect()
    # Keep int32 indptr when safe (<2.1B nnz) so scipy SpMM hits fast int32 BLAS path
    ptr_arr = out_indptr.astype(np.int32) if int(out_indptr[-1]) < (2**31 - 1) else out_indptr
    M = sp.csr_matrix((all_vals, all_cols, ptr_arr), shape=(V, V), dtype=np.float32)
    M.eliminate_zeros()
    return M


def apply_mode_l2_soft_staple(M: sp.csr_matrix, U: np.ndarray, V: np.ndarray, s: np.ndarray, beta: float = 0.5) -> sp.csr_matrix:
    """Optional Mod-77 Mode-L2 4-link Wilson-staple continuous edge modulation."""
    r = min(128, U.shape[1], len(s))
    sw = (s[:r] / max(float(s[0]), 1e-12)) ** 1.5
    Ut = norm_rows(U[:, :r].astype(np.float32) * sw[None, :].astype(np.float32))
    Vt = norm_rows(V[:, :r].astype(np.float32) * sw[None, :].astype(np.float32))
    coo = M.tocoo(copy=False)
    n_e = coo.nnz
    c_e = np.empty(n_e, dtype=np.float32)
    for e0 in range(0, n_e, 4_000_000):
        e1 = min(n_e, e0 + 4_000_000)
        c_e[e0:e1] = np.einsum("ij,ij->i", Ut[coo.row[e0:e1]], Vt[coo.col[e0:e1]], optimize=True)
    new_vals = coo.data.astype(np.float64) * (np.maximum(c_e.astype(np.float64), 0.0) ** beta)
    keep = new_vals > 1e-12
    K = sp.csr_matrix((new_vals[keep], (coo.row[keep], coo.col[keep])), shape=M.shape, dtype=np.float64)
    K.eliminate_zeros()
    return K


def build_modular_foldcore_vault(
    vault_blocks: List[np.ndarray],
    vault_domains: List[int],
    vault_trust: List[float],
    hk_topic: np.ndarray,
    p1: np.ndarray,
    ep_len: int = 256,
    a_sif: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """
    Fold curated multi-domain passages directly onto the parent atlas `hk_topic` unit sphere
    in exact Wave 8-14B `ResonantEpisodeVault` ABI (`ep_keys`, `ep_sig_ids`, `ep_sig_w`,
    `ep_domain_ids`, `ep_trust_c`).
    """
    n_ep = len(vault_blocks)
    d_hk = hk_topic.shape[1]
    sif_w = (a_sif / (a_sif + np.maximum(p1, 1e-12))).astype(np.float32)
    idf_w = (-np.log(np.maximum(p1, 1e-12))).astype(np.float32)

    ep_keys = np.zeros((n_ep, d_hk), dtype=np.float32)
    ep_sig_ids = np.zeros((n_ep, 32), dtype=np.int32)
    ep_sig_w = np.zeros((n_ep, 32), dtype=np.float32)

    for i, blk in enumerate(vault_blocks):
        ids = blk.astype(np.int64)
        # Unit spherical passage signature
        w = sif_w[ids]
        v = (w[:, None] * hk_topic[ids]).sum(axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            ep_keys[i] = v / nrm
        # Top-32 sparse IDF content-word signature (O(D)-invariant resonance key)
        u_ids, u_cnt = np.unique(ids, return_counts=True)
        scores = np.log1p(u_cnt.astype(np.float32)) * idf_w[u_ids]
        k_top = min(32, u_ids.size)
        top_idx = np.argpartition(-scores, k_top - 1)[:k_top]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        sel_ids = u_ids[top_idx]
        sel_sc = scores[top_idx]
        s_nrm = float(np.linalg.norm(sel_sc))
        ep_sig_ids[i, :k_top] = sel_ids.astype(np.int32)
        ep_sig_w[i, :k_top] = sel_sc / max(s_nrm, 1e-12)

    return {
        "ep_keys": ep_keys,
        "ep_len": np.array(ep_len, dtype=np.int64),
        "ep_sig_ids": ep_sig_ids,
        "ep_sig_w": ep_sig_w,
        "ep_tokens": np.stack(vault_blocks, axis=0).astype(np.uint16) if vault_blocks else np.zeros((0, ep_len), dtype=np.uint16),
        "ep_domain_ids": np.asarray(vault_domains, dtype=np.uint8),
        "ep_trust_c": np.asarray(vault_trust, dtype=np.float32),
    }


def build_source_plan(preset: str, no_wikipedia: bool = False) -> Tuple[int, List[Tuple[str, float, str, dict]]]:
    """
    Returns (total_token_budget, list of (domain_pillar, share, source_kind, spec)).
    Every HuggingFace dataset/split/mode below was preflight-verified live on 2026-12-10.
    """
    cache_lm = pathlib.Path.home() / ".cache" / "living_mind_nonwiki_corpora"
    fnd_root = REPO_ROOT.parent / "foundation" / "Foundation"

    if preset == "local_smoke":
        return 20_000_000, [
            ("web_culture", 0.35, "local_parquet", {"paths": [cache_lm / "fineweb_edu_shard0.parquet", cache_lm / "openwebtext_train_0.parquet"]}),
            ("physics_math", 0.25, "local_parquet", {"paths": [cache_lm / "openwebmath_train_0.parquet"]}),
            ("lean4_proofs", 0.15, "local_lean", {"root": fnd_root, "trust_c": 1.0}),
            ("lit_stories", 0.25, "local_parquet", {"paths": [cache_lm / "pg19_train_0.parquet"]}),
        ]

    budgets = {
        "multidomain_1b": 1_000_000_000,
        "multidomain_2b": 2_000_000_000,
        "multidomain_5b": 5_000_000_000,
        "multidomain_10b": 10_000_000_000,
    }
    total = budgets[preset]
    plan = [
        ("web_culture", 0.20 if not no_wikipedia else 0.28, "hf_stream", {
            "dataset": "commoncrawl/atlantic-cc-v1.0", "split": "train", "mode": "atlantic_clean",
            "spillovers": [("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "default")],
        }),
        ("web_culture", 0.10 if not no_wikipedia else 0.12, "hf_stream", {
            "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "mode": "default",
            "spillovers": [("commoncrawl/atlantic-cc-v1.0", None, "train", "atlantic_clean")],
        }),
        ("physics_math", 0.20 if not no_wikipedia else 0.25, "hf_stream", {
            "dataset": "open-web-math/open-web-math", "split": "train", "mode": "default",
            "spillovers": [("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "fineweb_high_edu")],
        }),
        ("lean4_proofs", 0.15, "hf_stream", {
            "dataset": "nvidia/Nemotron-Math-Proofs-v1", "split": "lean", "mode": "nemotron_lean",
            "spillovers": [
                ("AI-MO/NuminaMath-LEAN", None, "train", "default"),
                ("open-web-math/open-web-math", None, "train", "default"),
            ],
            "local_lean_root": fnd_root, "trust_c": 1.0,
        }),
        ("lit_stories", 0.12, "hf_stream", {
            "dataset": "emozilla/pg19", "split": "train", "mode": "default",
            "spillovers": [("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "default")],
            "local_fallback": [cache_lm / "pg19_train_0.parquet", cache_lm / "pg19_train_1.parquet", cache_lm / "pg19_train_2.parquet"],
        }),
        ("lit_stories", 0.03, "hf_stream", {
            "dataset": "roneneldan/TinyStories", "split": "train", "mode": "default",
            "spillovers": [("emozilla/pg19", None, "train", "default")],
        }),
        ("reflective_prose", 0.05, "hf_stream", {
            "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "mode": "fineweb_high_edu",
            "spillovers": [("commoncrawl/atlantic-cc-v1.0", None, "train", "atlantic_clean")],
        }),
    ]
    if not no_wikipedia:
        plan.insert(2, ("world_facts", 0.15, "hf_stream", {
            "dataset": "wikimedia/wikipedia", "config": "20231101.en", "split": "train", "mode": "wiki",
            "spillovers": [("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "fineweb_high_edu")],
        }))
    return total, plan


def _save_counts_checkpoint(
    acc: StreamingAtlasAccumulator,
    out_dir: pathlib.Path,
    stream_sha: str,
    completed_steps: List[int],
    all_done: bool = False,
) -> pathlib.Path:
    """Atomically write sparse count checkpoint so multi-billion-token runs survive network/power hiccups."""
    t_ck = time.perf_counter()
    acc._flush_chunk()
    for lag in (1, 2, 3, 4):
        acc.lag_mats[lag].sum_duplicates()
    acc.win5_mat.sum_duplicates()

    ck_path = out_dir / "counts_checkpoint.npz"
    tmp_path = out_dir / "counts_checkpoint.tmp.npz"
    ck_dict = {
        "unigram": acc.unigram,
        "win5_data": acc.win5_mat.data.astype(np.float32),
        "win5_indices": acc.win5_mat.indices.astype(np.int32),
        "win5_indptr": acc.win5_mat.indptr.astype(np.int32),
        "vault_tokens": np.stack(acc.vault_blocks, axis=0).astype(np.uint16) if acc.vault_blocks else np.zeros((0, 256), dtype=np.uint16),
        "vault_domains": np.asarray(acc.vault_domains, dtype=np.uint8),
        "vault_trust": np.asarray(acc.vault_trust, dtype=np.float32),
        "meta_json": np.array(json.dumps({
            "total_tokens": acc.total_tokens,
            "domain_tokens": acc.domain_tokens,
            "vault_domain_counts": acc.vault_domain_counts,
            "boilerplate_drops": acc.boilerplate_drops,
            "stream_sha": stream_sha,
            "completed_steps": completed_steps,
            "all_done": bool(all_done),
        })),
    }
    for lag in (1, 2, 3, 4):
        m = acc.lag_mats[lag]
        ck_dict[f"lag{lag}_data"] = m.data.astype(np.float32)
        ck_dict[f"lag{lag}_indices"] = m.indices.astype(np.int32)
        ck_dict[f"lag{lag}_indptr"] = m.indptr.astype(np.int32)
    np.savez(tmp_path, **ck_dict)
    tmp_path.replace(ck_path)
    print(f"  [checkpoint] Saved sparse counts (steps={completed_steps}, all_done={all_done}) -> {ck_path} ({ck_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_ck:.1f}s", flush=True)
    del ck_dict
    gc.collect()
    return ck_path


def _iter_hf_resilient(
    dataset_name: str,
    config_name: Optional[str] = None,
    split: str = "train",
    mode: str = "default",
    max_retries: int = 5,
) -> Iterator[str]:
    """Yield texts from HF streaming with bounded exponential-backoff retries on transient HTTP/timeout errors."""
    yielded = 0
    for attempt in range(max_retries):
        try:
            it = iter_hf_streaming_texts(dataset_name, config_name=config_name, split=split, mode=mode)
            if yielded > 0:
                # Skip already-emitted rows on reconnect so we do not double-count prefix shards
                for _ in range(yielded):
                    next(it)
            for txt in it:
                yielded += 1
                yield txt
            return
        except StopIteration:
            return
        except Exception as e:
            wait_s = min(60, 5 * (2 ** attempt))
            print(f"    [retry {attempt+1}/{max_retries}] HF stream {dataset_name} hiccup after {yielded:,} docs ({type(e).__name__}: {e}); sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
    print(f"    [warn] HF stream {dataset_name} exhausted retries after {yielded:,} docs; moving to spillover.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build shared Platonic Manifold Atlas + Modular FoldCore Cartridge (ABI v2.0.0)")
    ap.add_argument("--atlas-id", type=str, required=True, help="Output folder name under platonic-manifolds/atlases/")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Optional explicit output directory (e.g. external drive); defaults to atlases/<atlas-id>")
    ap.add_argument("--preset", choices=["local_smoke", "multidomain_1b", "multidomain_2b", "multidomain_5b", "multidomain_10b"], default="local_smoke")
    ap.add_argument("--profile", choices=["compact", "wave14a_full"], default="compact")
    ap.add_argument("--denoising-mode", choices=["static_ppmi", "mode_l2_soft_05"], default="static_ppmi")
    ap.add_argument("--no-wikipedia", action="store_true", help="Exclude Wikipedia pillar strictly (0%-Wiki build)")
    ap.add_argument("--max-tokens", type=int, default=0, help="Override total token budget (0 = preset default)")
    ap.add_argument("--chunk-tokens", type=int, default=25_000_000, help="Tokens buffered per CSR flush (25M reduces merge overhead 5x at 10B)")
    ap.add_argument("--max-manifold-dim", type=int, choices=[768, 1024, 1536], default=768, help="Max spectral manifold dimension to pack (768, 1024, or 1536)")
    ap.add_argument("--max-vault-episodes", type=int, default=25_000, help="Max episodes folded into modular FoldCore vault")
    ap.add_argument("--skip-cc-solver", action="store_true", help="Skip Zero-SVD Coherence Capital oscillator pass (faster dry-run)")
    ap.add_argument("--save-counts", action="store_true", help="Save streamed sparse count checkpoint so future solves skip streaming")
    ap.add_argument("--save-pillar-checkpoints", action="store_true", help="Save resumable counts_checkpoint.npz after each pillar completes")
    ap.add_argument("--resume-counts", type=pathlib.Path, default=None, help="Resume directly from a saved counts_checkpoint.npz (mid-stream or post-stream)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir if args.out_dir is not None else (REPO_ROOT / "atlases" / args.atlas_id)
    vault_dir = out_dir / "vaults"
    vault_dir.mkdir(parents=True, exist_ok=True)

    total_budget, plan = build_source_plan(args.preset, no_wikipedia=args.no_wikipedia)
    if args.max_tokens > 0:
        total_budget = args.max_tokens

    acc = StreamingAtlasAccumulator(V=V_GPT2, chunk_tokens=args.chunk_tokens, ep_len=256, max_vault_episodes=args.max_vault_episodes)

    completed_steps: List[int] = []
    stream_all_done = False
    stream_sha = ""

    if args.resume_counts is not None and args.resume_counts.exists():
        print(f"=== RESUMING FROM SAVED COUNTS CHECKPOINT: {args.resume_counts} ===", flush=True)
        ck = np.load(args.resume_counts, allow_pickle=False)
        meta_ck = json.loads(str(ck["meta_json"].item()))
        acc.unigram = ck["unigram"].astype(np.float64)
        for lag in (1, 2, 3, 4):
            acc.lag_mats[lag] = sp.csr_matrix(
                (ck[f"lag{lag}_data"].astype(np.float32, copy=False), ck[f"lag{lag}_indices"], ck[f"lag{lag}_indptr"]),
                shape=(V_GPT2, V_GPT2),
                dtype=np.float32,
            )
        acc.win5_mat = sp.csr_matrix(
            (ck["win5_data"].astype(np.float32, copy=False), ck["win5_indices"], ck["win5_indptr"]),
            shape=(V_GPT2, V_GPT2),
            dtype=np.float32,
        )
        v_toks = ck["vault_tokens"]
        acc.vault_blocks = [v_toks[i] for i in range(v_toks.shape[0])]
        acc.vault_domains = ck["vault_domains"].tolist()
        acc.vault_trust = ck["vault_trust"].tolist()
        acc._seen_ep_hashes = {hashlib.blake2b(b.tobytes(), digest_size=8).digest() for b in acc.vault_blocks}
        acc.total_tokens = int(meta_ck["total_tokens"])
        acc.domain_tokens = dict(meta_ck["domain_tokens"])
        acc.vault_domain_counts = dict(meta_ck["vault_domain_counts"])
        acc.boilerplate_drops = int(meta_ck["boilerplate_drops"])
        stream_sha = str(meta_ck["stream_sha"])
        completed_steps = list(meta_ck.get("completed_steps", []))
        stream_all_done = bool(meta_ck.get("all_done", True if "completed_steps" not in meta_ck else False))
        del ck; gc.collect()
        print(f"  Loaded checkpoint: total_tokens={acc.total_tokens:,}, vault_eps={len(acc.vault_blocks):,}, completed_steps={completed_steps}, all_done={stream_all_done}, sha={stream_sha[:12]}", flush=True)

    if not stream_all_done:
        encode = get_gpt2_encoder()
        # Compute cumulative per-pillar vault quota cleanly even when a pillar has 2 sub-streams
        pillar_total_share: Dict[str, float] = {}
        for pillar, share, _, _ in plan:
            pillar_total_share[pillar] = pillar_total_share.get(pillar, 0.0) + share

        print(f"=== STREAMING ATLAS BUILD: {args.atlas_id} (preset={args.preset}, budget={total_budget:,} tokens, profile={args.profile}, max_dim={args.max_manifold_dim}, out={out_dir}) ===", flush=True)
        for step_idx, (pillar, share, kind, spec) in enumerate(plan):
            if step_idx in completed_steps:
                print(f"  [skip] Step {step_idx} pillar '{pillar}' already completed in checkpoint.", flush=True)
                continue
            pillar_budget = int(total_budget * share)
            pillar_vault_cap = min(
                int(round(args.max_vault_episodes * pillar_total_share[pillar])),
                acc.vault_domain_counts.get(pillar, 0) + max(1, int(round(args.max_vault_episodes * share))),
            )
            got = 0
            next_report = 25_000_000
            tp = time.perf_counter()
            trust = float(spec.get("trust_c", 0.85))
            src_lbl = spec.get("dataset", kind)
            print(f"  [stream step {step_idx+1}/{len(plan)}] Pillar '{pillar}' ({src_lbl}) target={pillar_budget:,} tokens, vault_cap={pillar_vault_cap:,}...", flush=True)

            # Optional local Foundation Lean 4 proofs first for lean4_proofs pillar
            if kind == "local_lean" or "local_lean_root" in spec:
                lroot = pathlib.Path(spec.get("root", spec.get("local_lean_root")))
                for txt in iter_local_foundation_lean(lroot):
                    if got >= pillar_budget:
                        break
                    toks = encode(txt)
                    got += acc.ingest_document(toks, domain=pillar, trust_c=1.0, domain_vault_cap=pillar_vault_cap)
                print(f"    -> Foundation Lean 4 local: {got:,} tokens (vault={acc.vault_domain_counts.get(pillar, 0):,})", flush=True)
                if kind == "local_lean":
                    completed_steps.append(step_idx)
                    if args.save_pillar_checkpoints:
                        _save_counts_checkpoint(acc, out_dir, acc._stream_hash.hexdigest(), completed_steps, all_done=False)
                    continue

            # Build ordered list of iterators (primary + spillovers/fallbacks) so early EOF or transient HF drops never stall!
            source_queue: List[Tuple[str, Iterator[str]]] = []
            if kind == "local_parquet":
                source_queue.append((kind, iter_local_parquet_texts(spec["paths"])))
            else:
                source_queue.append((
                    spec["dataset"],
                    _iter_hf_resilient(
                        spec["dataset"],
                        config_name=spec.get("config"),
                        split=spec.get("split", "train"),
                        mode=spec.get("mode", "default"),
                    ),
                ))
                for fb_ds, fb_cfg, fb_sp, fb_md in spec.get("spillovers", []):
                    source_queue.append((
                        f"spill:{fb_ds}",
                        _iter_hf_resilient(fb_ds, config_name=fb_cfg, split=fb_sp, mode=fb_md),
                    ))
                if "local_fallback" in spec:
                    source_queue.append(("local_fallback", iter_local_parquet_texts(spec["local_fallback"])))

            for sq_name, it in source_queue:
                if got >= pillar_budget:
                    break
                if sq_name != src_lbl and sq_name != kind:
                    print(f"    [spillover] Continuing '{pillar}' with {sq_name} ({(pillar_budget - got)/1e6:.1f}M remaining)...", flush=True)
                for raw_txt in it:
                    if got >= pillar_budget:
                        break
                    clean_txt, drops = clean_doc_text(raw_txt)
                    acc.boilerplate_drops += drops
                    if not clean_txt:
                        continue
                    toks = encode(clean_txt)
                    got += acc.ingest_document(toks, domain=pillar, trust_c=trust, domain_vault_cap=pillar_vault_cap)
                    if got >= next_report:
                        dt_p = max(time.perf_counter() - tp, 1e-3)
                        print(f"    ... {got/1e6:6.1f}M / {pillar_budget/1e6:.0f}M ({got/dt_p/1e3:.0f}k tok/s | total={acc.total_tokens/1e6:.1f}M | vault={len(acc.vault_blocks):,})", flush=True)
                        next_report += 25_000_000

            completed_steps.append(step_idx)
            print(f"    -> DONE '{pillar}' ({src_lbl}): {got:,} tokens in {time.perf_counter()-tp:.1f}s (total={acc.total_tokens:,}, pillar_vault={acc.vault_domain_counts.get(pillar, 0):,}, boilerplate_drops={acc.boilerplate_drops:,})", flush=True)
            if args.save_pillar_checkpoints and step_idx < len(plan) - 1:
                _save_counts_checkpoint(acc, out_dir, acc._stream_hash.hexdigest(), completed_steps, all_done=False)

        stream_sha = acc.finalize()
        print(f"=== STREAMING COMPLETE in {time.perf_counter()-t0:.1f}s | total_tokens={acc.total_tokens:,} | sha256={stream_sha[:12]} ===", flush=True)

        if args.save_counts or args.save_pillar_checkpoints:
            _save_counts_checkpoint(acc, out_dir, stream_sha, completed_steps, all_done=True)

    p1 = (acc.unigram + 0.5) / (float(acc.unigram.sum()) + 0.5 * float(V_GPT2))

    # 1. Fit Wave 14A/14B-compatible Dualistic Amari 4-lag charts
    highdim_out: Dict[str, np.ndarray] = {
        "schema_tag": np.array("platonic_atlas_highdim_v2_wave14b_compat"),
        "train_sha256": np.array(stream_sha),
        "p1": p1.astype(np.float64),
    }
    for lag, d_fr, d_pmi in PROFILES[args.profile]:
        tl = time.perf_counter()
        u_fr, w_fr, u_pmi, w_pmi = fit_dualistic_lag_from_csr(acc.lag_mats[lag], dim_fr=d_fr, dim_pmi=d_pmi, seed=700 + lag)
        highdim_out[f"u{lag}_fr"] = u_fr
        highdim_out[f"w{lag}_fr"] = w_fr
        highdim_out[f"u{lag}_pmi"] = u_pmi
        highdim_out[f"w{lag}_pmi"] = w_pmi
        acc.lag_mats[lag] = sp.csr_matrix((1, 1))
        gc.collect()
        print(f"  [Dualistic lag={lag}] ({d_fr}/{d_pmi} fp16) done in {time.perf_counter()-tl:.1f}s", flush=True)

    # 2. Fit Global Platonic Manifold (Window-5 shifted-PPMI + optional Mode-L2 denoising + Zero-SVD Coherence Capital)
    tw = time.perf_counter()
    M_win5 = build_shifted_ppmi_win5(acc.win5_mat, shift_k=5.0)
    acc.win5_mat = sp.csr_matrix((1, 1), dtype=np.float32)
    gc.collect()
    svd_rank = max(384, args.max_manifold_dim // 2)
    U_w5, s_w5, Vt_w5 = _rand_svd_linop(lambda X: M_win5 @ X, lambda X: M_win5.T @ X, V_GPT2, V_GPT2, rank=svd_rank, n_iter=4, seed=42, dtype=np.float32)
    V_w5 = Vt_w5.T
    if args.denoising_mode == "mode_l2_soft_05":
        print("  [Mode-L2] Applying Mod-77 4-link Wilson-staple continuous modulation (beta=0.5)...", flush=True)
        M_win5 = apply_mode_l2_soft_staple(M_win5, U_w5, V_w5, s_w5, beta=0.5).astype(np.float32)
        U_w5, s_w5, Vt_w5 = _rand_svd_linop(lambda X: M_win5 @ X, lambda X: M_win5.T @ X, V_GPT2, V_GPT2, rank=svd_rank, n_iter=4, seed=42, dtype=np.float32)
        V_w5 = Vt_w5.T

    # hk_topic (50257, 256) unit-sphere coordinates for Wave 14B + FoldCore vaults
    s_norm = s_w5 / max(float(s_w5[0]), 1e-12)
    hk_topic = norm_rows(
        np.concatenate([
            norm_rows(U_w5[:, :128] * np.sqrt(s_norm[:128])[None, :]),
            norm_rows(V_w5[:, :128] * np.sqrt(s_norm[:128])[None, :]),
        ], axis=1)
    ).astype(np.float32)
    highdim_out["hk_topic"] = hk_topic
    highdim_out["hk_eigvals"] = s_w5[:256].astype(np.float64)

    def _pack_spec(D: int) -> np.ndarray:
        r = D // 2
        u_part = norm_rows(U_w5[:, :r] * np.sqrt(s_norm[:r])[None, :])
        v_part = norm_rows(V_w5[:, :r] * np.sqrt(s_norm[:r])[None, :])
        return (np.concatenate([u_part, v_part], axis=1) / math.sqrt(2.0)).astype(np.float16)

    manifold_out: Dict[str, np.ndarray] = {
        "schema_tag": np.array("platonic_atlas_manifold_v2"),
        "train_sha256": np.array(stream_sha),
        "p1": p1.astype(np.float64),
        "z_spec_d512": _pack_spec(512),
        "z_spec_d768": _pack_spec(768),
    }
    if args.max_manifold_dim >= 1024:
        manifold_out["z_spec_d1024"] = _pack_spec(1024)
    if args.max_manifold_dim >= 1536:
        manifold_out["z_spec_d1536"] = _pack_spec(1536)
    del U_w5, V_w5, Vt_w5
    gc.collect()
    packed_dims = "/".join(k.replace("z_spec_d", "") + "D" for k in manifold_out if k.startswith("z_spec_d"))
    print(f"  [Global Platonic Manifold {packed_dims}] nnz={M_win5.nnz:,} solved in {time.perf_counter()-tw:.1f}s", flush=True)

    # Zero-SVD Coherence Capital oscillator bath (512D) for <1 ms zero-drift online insertion
    cc_meta = {"skipped": True}
    if not args.skip_cc_solver:
        tcc = time.perf_counter()
        Z_cc, bath_cc = solve_sparse_directed_coherence_capital(
            M_win5, dim=512, p=0.5, steps=55, inner_steps=2, degree_norm=False, dtype=np.float32, seed=42
        )
        manifold_out["z_cc_d512"] = Z_cc.astype(np.float16)
        manifold_out["cc_cov_d512"] = ((Z_cc.T @ Z_cc) / float(V_GPT2)).astype(np.float32)
        cc_meta = {
            "skipped": False,
            "dim": 512,
            "p": 0.5,
            "pr_jw": round(float(bath_cc.pr_jw), 2),
            "monotone_legal": bool(bath_cc.monotone_legal),
            "gamma_self": float(bath_cc.gamma_self),
            "I_phi": float(bath_cc.I_phi),
            "elapsed_s": round(time.perf_counter() - tcc, 2),
        }
        print(f"  [Zero-SVD Coherence Capital D=512] PR={cc_meta['pr_jw']} mono={cc_meta['monotone_legal']} in {cc_meta['elapsed_s']}s", flush=True)
    manifold_out["cc_meta_json"] = np.array(json.dumps(cc_meta))

    # 3. Fold modular FoldCore / ResonantEpisodeVault cartridge onto hk_topic
    tv = time.perf_counter()
    vault_npz = build_modular_foldcore_vault(acc.vault_blocks, acc.vault_domains, acc.vault_trust, hk_topic, p1, ep_len=256)
    print(f"  [Modular FoldCore Vault L=256] folded {len(acc.vault_blocks):,} multi-domain episodes in {time.perf_counter()-tv:.1f}s", flush=True)

    # Save binary artifacts + tracked manifest.json
    p_hd = out_dir / "atlas_highdim_v2.npz"
    p_mf = out_dir / "atlas_manifold_v2.npz"
    p_vt = vault_dir / "vault_multidomain_L256.npz"
    np.savez(p_hd, **highdim_out)
    np.savez(p_mf, **manifold_out)
    np.savez(p_vt, **vault_npz)

    files_manifest = {}
    for fp in (p_hd, p_mf, p_vt):
        rel = str(fp.relative_to(out_dir))
        files_manifest[rel] = {
            "size_bytes": fp.stat().st_size,
            "size_mb": round(fp.stat().st_size / 1e6, 2),
            "sha256": sha256_file(fp),
        }

    manifest = {
        "atlas_id": args.atlas_id,
        "abi_version": "2.0.0",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "preset": args.preset,
        "profile": args.profile,
        "denoising_mode": args.denoising_mode,
        "no_wikipedia": bool(args.no_wikipedia),
        "tokenizer": "gpt2",
        "vocab_size": V_GPT2,
        "total_tokens": int(acc.total_tokens),
        "stream_sha256": stream_sha,
        "domain_mix_tokens": acc.domain_tokens,
        "boilerplate_filter_hits": int(acc.boilerplate_drops),
        "vault_episodes_L256": int(len(acc.vault_blocks)),
        "vault_domain_counts": acc.vault_domain_counts,
        "coherence_capital": cc_meta,
        "files": files_manifest,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== SAVED ATLAS '{args.atlas_id}' in {manifest['total_elapsed_s']}s -> {out_dir} ===", flush=True)
    for rel, info in files_manifest.items():
        print(f"  {rel:36s} {info['size_mb']:7.1f} MB  sha256:{info['sha256'][:12]}", flush=True)


if __name__ == "__main__":
    main()
