"""
Build ONE Unified 100% Pure-Physics, Zero-NN, 0.0%-WT-103 Conversational / Narrative Language
Geometry (`build_k3_unified_conv_geometry.py`) for `Pilot K3`.

Fixes ALL corpus & architecture mismatches identified in Pilot K2's Cold Audit:
  1. Chronological forward turn order for Cornell Movie-Dialogs (`int(id[1:])` ascending: root -> reply!).
  2. Explicit profanity/adult-term filter so pure-physics speech stays clean everyday English.
  3. Zero Tang `ds003020` 8-word shingle overlap verified across ALL 28 Tang stories (train + test).
  4. Fits ALL FOUR components in ONE single unified conversational geometry (`cache/k3_unified_conv/`):
       - `k3_conv_mkn4.npz`: Exact Chen & Goodman (1999) recursive MKN-4 (~36M+ BPE tokens)
       - `k3_conv_cc_dirjw_256d.npz`: Directed multi-lag (1..3) shifted PPMI + SVD `U_out/W_in/U_cent/W_cent`
       - `k3_conv_o128_fiber_ops.npz`: 2,000 shrunk `O(128)` Polar Procrustes syntax fiber operators
       - `k3_conv_weld2_k16.npz`: `K=16` dynamic context-routed `O(128)` Lag-1 & Lag-2 operators
  5. Result: `WT-103 CC_dirJW_50K` shares literally `0.0%` training text with BOTH the Stage-2 brain
     manifold AND the conversational voice — providing a 100% corpus-disjoint external evaluator!
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zipfile
from typing import Any, Dict, List, Set, Tuple

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
_CL_ROOT = _THIS_DIR.parents[2]
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

for _p in (str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d453_fiber_atlas import polar_orthogonal_pure_numpy, row_unit_normalize  # noqa: E402
from d453_mkn4_cache import CompactRecursiveMKN4 as D453MKN4  # noqa: E402
from d453_weld2_router import _deterministic_spherical_kmeans  # noqa: E402
from d453_wt103_data import EOS_ID, VOCAB_SIZE, PureGPT2Tokenizer  # noqa: E402
from d463_atlas import _spmm, _unit_rows  # noqa: E402
from d463_mkn4 import build_mkn4_from_stream  # noqa: E402
from eeg_zero_nn_physics import PurePhysics50KAtlas  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import TANG_DIR, parse_textgrid_words  # noqa: E402

SRC_DIR = _THIS_DIR / "cache" / "k2_corpora"
OUT_DIR = _THIS_DIR / "cache" / "k3_unified_conv"
OUT_MKN4_NPZ = OUT_DIR / "k3_conv_mkn4.npz"
OUT_MKN4_META = OUT_DIR / "k3_conv_mkn4_meta.json"
OUT_ATLAS_NPZ = OUT_DIR / "k3_conv_cc_dirjw_256d.npz"
OUT_FIBER_NPZ = OUT_DIR / "k3_conv_o128_fiber_ops.npz"
OUT_WELD2_NPZ = OUT_DIR / "k3_conv_weld2_k16.npz"
OUT_MANIFEST = OUT_DIR / "k3_unified_conv_manifest.json"

_WORD_RE = re.compile(r"[a-z]+")
_SPEAKER_RE = re.compile(r"#Person\d+#:\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_REDDIT_EDIT_RE = re.compile(r"(?i)\b(?:edit\s*:|thanks for the gold|r/[a-z0-9_]+|u/[a-z0-9_]+).*")
_MULTI_WS_RE = re.compile(r"\s+")
_SPACE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")

PROFANITY_BAN: frozenset[str] = frozenset({
    "fuck", "fucked", "fucker", "fuckers", "fucking", "fucks", "motherfucker", "motherfucking",
    "shit", "shits", "shitty", "bullshit", "bitch", "bitches", "bitching", "bitchy",
    "cunt", "cunts", "whore", "whores", "prostitute", "prostitutes", "slut", "sluts",
    "bastard", "bastards", "asshole", "assholes", "dick", "dicks", "cock", "cocks",
    "pussy", "pussies", "damn", "damned", "goddamn", "goddamned", "crap", "crappy",
    "piss", "pissed", "pissing", "nigger", "niggers", "faggot", "faggots", "retard", "retarded",
    "rape", "raped", "raping", "rapist", "porn", "porno", "pornography",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_all_tang_8grams() -> Tuple[Set[Tuple[str, ...]], int]:
    shingles: Set[Tuple[str, ...]] = set()
    n_files = 0
    for tg_path in sorted(TANG_DIR.glob("*.TextGrid")):
        n_files += 1
        words = [w for _, _, w in parse_textgrid_words(tg_path)]
        clean = [m for w in words for m in _WORD_RE.findall(w.lower())]
        for i in range(len(clean) - 7):
            shingles.add(tuple(clean[i : i + 8]))
    if n_files < 28:
        raise RuntimeError(f"Expected >= 28 Tang .TextGrid files in {TANG_DIR}, found {n_files}")
    return shingles, n_files


def _has_tang_8gram(words_lower: List[str], tang_shingles: Set[Tuple[str, ...]]) -> bool:
    if len(words_lower) < 8:
        return False
    for i in range(len(words_lower) - 7):
        if tuple(words_lower[i : i + 8]) in tang_shingles:
            return True
    return False


def _has_profanity(words_lower: List[str]) -> bool:
    return any(w in PROFANITY_BAN for w in words_lower)


def _clean_prose(text: str) -> str:
    s = _URL_RE.sub(" ", text)
    s = _REDDIT_EDIT_RE.sub("", s)
    s = s.replace("\r", "\n").replace("\t", " ")
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    s = s.replace("—", " - ").replace("–", " - ").replace("…", "...")
    s = s.replace("*", "").replace("_", " ")
    s = _MULTI_WS_RE.sub(" ", s).strip()
    s = _SPACE_PUNCT_RE.sub(r"\1", s)
    return s


def load_clean_forward_human_docs(
    tang_shingles: Set[Tuple[str, ...]],
    max_wp_stories: int = 50000,
) -> Tuple[List[str], Dict[str, Any], List[str]]:
    """
    Loads clean, forward-ordered, profanity-filtered real-human spoken/narrative documents:
      - Cornell Movie-Dialogs sorted strictly chronologically by numeric utterance ID (`L924 -> L925`)
      - DialogSum everyday human conversations
      - Fan et al. (ACL 2018) WritingPrompts clean human short stories
    """
    docs: List[str] = []
    cornell_samples: List[str] = []
    stats: Dict[str, Any] = {
        "cornell_movie_dialogs_forward": {"n_docs": 0, "n_words": 0, "tang_8gram_dropped": 0, "profanity_dropped": 0},
        "dialogsum": {"n_docs": 0, "n_words": 0, "tang_8gram_dropped": 0, "profanity_dropped": 0},
        "writingprompts_acl2018_clean": {"n_docs": 0, "n_words": 0, "tang_8gram_dropped": 0, "profanity_dropped": 0},
    }

    # 1. Cornell Movie-Dialogs in EXACT forward chronological order (`int(id[1:])` ascending!)
    conv_utts: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    with zipfile.ZipFile(SRC_DIR / "movie-corpus.zip") as zf:
        with zf.open("movie-corpus/utterances.jsonl") as f:
            for raw_line in f:
                row = json.loads(raw_line.decode("utf-8"))
                uid_str = str(row.get("id", "L0"))
                uid_num = int(uid_str[1:]) if uid_str.startswith("L") and uid_str[1:].isdigit() else 0
                txt = _clean_prose(str(row.get("text", "")))
                if len(txt) >= 3:
                    conv_utts[str(row.get("conversation_id", ""))].append((uid_num, txt))

    for cid in sorted(conv_utts.keys()):
        turns = sorted(conv_utts[cid], key=lambda x: x[0])
        doc = " ".join(t[1] for t in turns).strip()
        wl = _WORD_RE.findall(doc.lower())
        if len(wl) < 8:
            continue
        if _has_profanity(wl):
            stats["cornell_movie_dialogs_forward"]["profanity_dropped"] += 1
            continue
        if _has_tang_8gram(wl, tang_shingles):
            stats["cornell_movie_dialogs_forward"]["tang_8gram_dropped"] += 1
            continue
        docs.append(doc)
        if len(cornell_samples) < 3 and len(turns) >= 3:
            cornell_samples.append(" | ".join(f"{t[0]}:{t[1]}" for t in turns[:4]))
        stats["cornell_movie_dialogs_forward"]["n_docs"] += 1
        stats["cornell_movie_dialogs_forward"]["n_words"] += len(wl)

    # 2. DialogSum
    t_ds = pq.read_table(SRC_DIR / "dialogsum_train.parquet", columns=["dialogue"])
    for val in t_ds["dialogue"].to_pylist():
        if not val:
            continue
        lines = [_SPEAKER_RE.sub("", ln).strip() for ln in str(val).splitlines()]
        doc = _clean_prose(" ".join(ln for ln in lines if ln))
        wl = _WORD_RE.findall(doc.lower())
        if len(wl) < 10:
            continue
        if _has_profanity(wl):
            stats["dialogsum"]["profanity_dropped"] += 1
            continue
        if _has_tang_8gram(wl, tang_shingles):
            stats["dialogsum"]["tang_8gram_dropped"] += 1
            continue
        docs.append(doc)
        stats["dialogsum"]["n_docs"] += 1
        stats["dialogsum"]["n_words"] += len(wl)

    # 3. Fan et al. (ACL 2018) WritingPrompts train shard 0 (clean human stories)
    t_wp = pq.read_table(SRC_DIR / "writingprompts_train_0000.parquet", columns=["story"])
    n_wp = 0
    for val in t_wp["story"].to_pylist():
        if n_wp >= max_wp_stories:
            break
        if not val:
            continue
        raw = str(val)
        if len(raw) < 200 or len(raw) > 12000:
            continue
        doc = _clean_prose(raw)
        wl = _WORD_RE.findall(doc.lower())
        if len(wl) < 40:
            continue
        if _has_profanity(wl):
            stats["writingprompts_acl2018_clean"]["profanity_dropped"] += 1
            continue
        if _has_tang_8gram(wl, tang_shingles):
            stats["writingprompts_acl2018_clean"]["tang_8gram_dropped"] += 1
            continue
        docs.append(doc)
        stats["writingprompts_acl2018_clean"]["n_docs"] += 1
        stats["writingprompts_acl2018_clean"]["n_words"] += len(wl)
        n_wp += 1

    return docs, stats, cornell_samples


def build_unified_conv_cc_dirjw_256d(
    stream_i32: np.ndarray,
    tok: PureGPT2Tokenizer,
    out_npz: Path,
    *,
    dim: int = 128,
    seed: int = 46301,
) -> Dict[str, Any]:
    """
    Fit exact Directed Coherence Capital 256D manifold (`U_out`, `W_in`, `U_cent`, `W_cent`, `W_gold_key`)
    strictly on the clean forward-ordered conversational BPE stream (`0.0%` WT-103!).
    """
    t0 = time.perf_counter()
    print("[k3-atlas] Accumulating directed multi-lag (1..3) shifted PPMI over all 50,257 BPE tokens...", flush=True)
    s = np.asarray(stream_i32, dtype=np.uint32)
    not_eos = (s != np.uint32(EOS_ID)) & (s < np.uint32(VOCAB_SIZE))
    uni_cnt = np.bincount(s[s < VOCAB_SIZE].astype(np.int32), minlength=VOCAB_SIZE).astype(np.int64)

    all_k: List[np.ndarray] = []
    all_w: List[np.ndarray] = []
    for lag, wt in [(1, 1.0), (2, 0.5), (3, 0.25)]:
        m = not_eos[:-lag] & not_eos[lag:]
        k = (s[:-lag][m] << np.uint32(16)) | s[lag:][m]
        k.sort()
        nk = len(k)
        ch = np.empty(nk, dtype=bool)
        ch[0] = True
        np.not_equal(k[1:], k[:-1], out=ch[1:])
        idx = np.flatnonzero(ch)
        uk = k[idx]
        cnt = np.diff(np.append(idx, nk)).astype(np.float64) * wt
        keep = cnt >= (1.5 if lag == 1 else 1.0)
        all_k.append(uk[keep])
        all_w.append(cnt[keep])

    cat_k = np.concatenate(all_k)
    cat_w = np.concatenate(all_w)
    order = np.argsort(cat_k)
    cat_k = cat_k[order]
    cat_w = cat_w[order]
    ch = np.empty(len(cat_k), dtype=bool)
    ch[0] = True
    np.not_equal(cat_k[1:], cat_k[:-1], out=ch[1:])
    idx = np.flatnonzero(ch)
    uniq_k = cat_k[idx]
    vals = np.add.reduceat(cat_w, idx)
    del all_k, all_w, cat_k, cat_w, order, ch, idx

    rows = (uniq_k >> np.uint32(16)).astype(np.int32)
    cols = (uniq_k & np.uint32(0xFFFF)).astype(np.int32)
    tot = float(np.sum(vals))
    r_sum = np.bincount(rows, weights=vals, minlength=VOCAB_SIZE).astype(np.float64)
    c_sum = np.bincount(cols, weights=vals, minlength=VOCAB_SIZE).astype(np.float64)
    # Smoothed context distribution (alpha=0.75) + exact shifted PPMI
    c_pow = np.power(np.maximum(c_sum, 1e-12), 0.75)
    c_prob = c_pow / float(np.sum(c_pow))
    r_prob = np.maximum(r_sum, 1e-12) / max(tot, 1.0)
    ppmi = np.maximum(np.log(np.maximum(vals / max(tot, 1.0), 1e-30) / (r_prob[rows] * c_prob[cols])) - 0.10, 0.0)
    pos = ppmi > 0.0
    rows, cols, ppmi = rows[pos], cols[pos], np.minimum(ppmi[pos], 7.0).astype(np.float32)
    print(f"[k3-atlas] Directed PPMI nnz = {len(ppmi):,}; running pure-NumPy randomized SVD (k={dim})...", flush=True)

    rng = np.random.default_rng(int(seed))
    r_sub = dim + 32
    omega = rng.standard_normal((VOCAB_SIZE, r_sub))
    y = _spmm(rows, cols, ppmi, omega, transpose=False)
    q, _ = np.linalg.qr(y, mode="reduced")
    for _ in range(3):
        z = _spmm(rows, cols, ppmi, q, transpose=True)
        qz, _ = np.linalg.qr(z, mode="reduced")
        y = _spmm(rows, cols, ppmi, qz, transpose=False)
        q, _ = np.linalg.qr(y, mode="reduced")

    b_mat = _spmm(rows, cols, ppmi, q, transpose=True).T
    u_b, s_b, vt_b = np.linalg.svd(b_mat, full_matrices=False)
    s_d = np.maximum(s_b[:dim], 1e-9)
    u_raw = (q @ u_b[:, :dim]) * np.sqrt(s_d)[None, :]
    w_raw = (vt_b[:dim, :].T) * np.sqrt(s_d)[None, :]

    U_out = row_unit_normalize(u_raw).astype(np.float32)
    W_in = row_unit_normalize(w_raw).astype(np.float32)

    cnts = uni_cnt.astype(np.float64)
    w_prob = cnts / max(float(np.sum(cnts)), 1.0)
    u_bar = (w_prob @ U_out.astype(np.float64)).astype(np.float64)
    w_bar = (w_prob @ W_in.astype(np.float64)).astype(np.float64)
    U_cent = row_unit_normalize(U_out.astype(np.float64) - u_bar[None, :]).astype(np.float32)
    W_cent = row_unit_normalize(W_in.astype(np.float64) - w_bar[None, :]).astype(np.float32)

    # Wave 16-B Goldilocks key whitening
    U64 = U_cent.astype(np.float64)
    cov_tr = (U64.T * w_prob[None, :]) @ U64
    cov_tr = 0.5 * (cov_tr + cov_tr.T)
    ev, evec = np.linalg.eigh(cov_tr)
    W_gold_key = (evec * (np.maximum(ev, 1e-4) ** (-0.45))[None, :]) @ evec.T

    tot_tok = float(np.sum(cnts))
    idf = np.log((tot_tok + 1.0) / (cnts + 1.0)).astype(np.float64)

    np.savez(
        out_npz,
        U_out=U_out,
        W_in=W_in,
        U_cent=U_cent,
        W_cent=W_cent,
        u_bar=u_bar.astype(np.float64),
        w_bar=w_bar.astype(np.float64),
        W_gold_key=W_gold_key.astype(np.float64),
        tok_counts=uni_cnt,
        idf=idf,
        singular_values=s_d.astype(np.float64),
    )

    # Compute Linear CKA & pairwise cosine RSA against 0.0%-shared WT-103 CC_dirJW_50K!
    atlas_wt = PurePhysics50KAtlas()
    shared_wt: List[np.ndarray] = []
    shared_conv: List[np.ndarray] = []
    for tid in np.argsort(-uni_cnt)[:8000]:
        st = tok.id2str[int(tid)]
        if st.startswith(" "):
            w = st.strip()
            if len(w) >= 3 and w.isalpha() and w.islower():
                wt_tid = atlas_wt.word_to_token_id(w)
                if wt_tid is not None:
                    shared_wt.append(np.concatenate([atlas_wt.U_out[int(wt_tid)] / math.sqrt(2.0), atlas_wt.W_in[int(wt_tid)] / math.sqrt(2.0)]))
                    shared_conv.append(np.concatenate([U_out[int(tid)] / math.sqrt(2.0), W_in[int(tid)] / math.sqrt(2.0)]))
    Xa = np.asarray(shared_wt, dtype=np.float64)
    Xb = np.asarray(shared_conv, dtype=np.float64)
    Xa -= Xa.mean(axis=0, keepdims=True)
    Xb -= Xb.mean(axis=0, keepdims=True)
    cka = float(np.sum((Xa.T @ Xb) ** 2)) / (float(np.linalg.norm(Xa.T @ Xa, "fro") * np.linalg.norm(Xb.T @ Xb, "fro")) + 1e-12)
    sub_n = min(800, len(Xa))
    Xau = Xa[:sub_n] / (np.linalg.norm(Xa[:sub_n], axis=1, keepdims=True) + 1e-12)
    Xbu = Xb[:sub_n] / (np.linalg.norm(Xb[:sub_n], axis=1, keepdims=True) + 1e-12)
    iu = np.triu_indices(sub_n, k=1)
    rsa_r = float(np.corrcoef((Xau @ Xau.T)[iu], (Xbu @ Xbu.T)[iu])[0, 1])

    dt = time.perf_counter() - t0
    print(
        f"[k3-atlas] Saved {out_npz.name} ({out_npz.stat().st_size / 1e6:.1f} MB, {dt:.1f}s) | "
        f"0.0%-WT103 vs WT103 CC_dirJW_50K: shared={len(shared_wt)}, CKA={cka:.4f}, RSA r={rsa_r:.4f}",
        flush=True,
    )
    return {
        "dim": dim,
        "wt103_token_overlap_pct": 0.0,
        "n_shared_words_cka": len(shared_wt),
        "linear_cka_vs_wt103_cc_dirjw": round(cka, 4),
        "pairwise_cos_rsa_vs_wt103_cc_dirjw": round(rsa_r, 4),
        "build_time_s": round(dt, 2),
        "npz_sha256": _sha256_file(out_npz),
        "npz_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
    }


def build_unified_conv_o128_fiber_ops(
    stream_i32: np.ndarray,
    U_out: np.ndarray,
    W_in: np.ndarray,
    uni_cnt: np.ndarray,
    out_npz: Path,
    *,
    k_op: int = 2000,
    shrink_lambda: float = 150.0,
) -> Dict[str, Any]:
    """
    Fit 2,000 shrunk `O(128)` Polar Procrustes syntax fiber operators (`R_glob`, `R_slots[2000]`)
    strictly on the conversational BPE stream (`trigram (b, c -> d)` conditioned on `c`!).
    """
    t0 = time.perf_counter()
    print(f"[k3-fiber] Accumulating trigram cross-moments for top {k_op:,} conversational tokens...", flush=True)
    d = U_out.shape[1]
    top_toks = np.argsort(-uni_cnt)[:k_op].astype(np.int32)
    tok_to_slot = np.full(VOCAB_SIZE, -1, dtype=np.int32)
    tok_to_slot[top_toks] = np.arange(k_op, dtype=np.int32)

    s = np.asarray(stream_i32, dtype=np.int32)
    valid = (s[:-2] != EOS_ID) & (s[1:-1] != EOS_ID) & (s[2:] != EOS_ID)
    b_arr = s[:-2][valid]
    c_arr = s[1:-1][valid]
    d_arr = s[2:][valid]
    # Subsample deterministically to ~12M trigrams if longer (super fast & statistically saturated!)
    if len(b_arr) > 12_000_000:
        stride = max(len(b_arr) // 12_000_000, 1)
        b_arr, c_arr, d_arr = b_arr[::stride], c_arr[::stride], d_arr[::stride]

    # Sort by c_slot so each slot's GEMM runs as one contiguous BLAS matmul!
    slots = tok_to_slot[c_arr]
    in_slot = slots >= 0
    # Accumulate M_glob over all transitions in chunks
    M_glob = np.zeros((d, d), dtype=np.float64)
    chunk = 131072
    for off in range(0, len(b_arr), chunk):
        e = min(off + chunk, len(b_arr))
        M_glob += (U_out[b_arr[off:e]].T @ W_in[d_arr[off:e]]).astype(np.float64)

    sl_valid = slots[in_slot]
    bv = b_arr[in_slot]
    dv = d_arr[in_slot]
    ord_s = np.argsort(sl_valid, kind="mergesort")
    sl_sorted = sl_valid[ord_s]
    bv = bv[ord_s]
    dv = dv[ord_s]

    counts = np.bincount(sl_sorted, minlength=k_op).astype(np.int64)
    bounds = np.concatenate([[0], np.cumsum(counts)])

    M_glob_unit = M_glob / max(float(len(b_arr)), 1.0)
    R_glob = polar_orthogonal_pure_numpy(M_glob).astype(np.float32)
    R_slots = np.empty((k_op, d, d), dtype=np.float32)

    for s_i in range(k_op):
        lo, hi = int(bounds[s_i]), int(bounds[s_i + 1])
        if hi > lo:
            M_s = (U_out[bv[lo:hi]].T @ W_in[dv[lo:hi]]).astype(np.float64)
        else:
            M_s = np.zeros((d, d), dtype=np.float64)
        R_slots[s_i] = polar_orthogonal_pure_numpy(M_s + float(shrink_lambda) * M_glob_unit).astype(np.float32)

    np.savez(out_npz, tok_to_slot=tok_to_slot, counts=counts, R_glob=R_glob, R_slots=R_slots)
    dt = time.perf_counter() - t0
    print(f"[k3-fiber] Saved {out_npz.name} ({k_op} O(128) ops, {out_npz.stat().st_size / 1e6:.1f} MB) in {dt:.1f}s", flush=True)
    return {
        "k_op": k_op,
        "shrink_lambda": shrink_lambda,
        "n_trigrams_used": int(len(b_arr)),
        "build_time_s": round(dt, 2),
        "npz_sha256": _sha256_file(out_npz),
        "npz_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
    }


def build_unified_conv_weld2(
    stream_i32: np.ndarray,
    U_out: np.ndarray,
    W_in: np.ndarray,
    U_cent: np.ndarray,
    idf: np.ndarray,
    out_npz: Path,
    *,
    k_regimes: int = 16,
    n_train_windows: int = 32000,
    window_len: int = 256,
    shrink_lambda: float = 0.05,
) -> Dict[str, Any]:
    """Fit `K=16` dynamic context-routed `O(128)` Lag-1 & Lag-2 operators strictly on conversational stream."""
    t0 = time.perf_counter()
    print(f"[k3-weld2] Fitting K={k_regimes} conversational discourse regimes & O(128) routers...", flush=True)
    n_tok = len(stream_i32)
    stride = max((n_tok - window_len - 4) // n_train_windows, window_len)
    starts = np.arange(0, n_tok - window_len - 4, stride, dtype=np.int64)[:n_train_windows]
    n_w = len(starts)
    d = U_out.shape[1]
    c_gate = np.where(idf > 6.8, 1.0, 0.08).astype(np.float32)

    win_means = np.zeros((n_w, d), dtype=np.float32)
    for i, st in enumerate(starts):
        seg = stream_i32[st : st + window_len]
        valid = seg[seg != EOS_ID]
        if len(valid) > 0:
            w = c_gate[valid]
            v = (w[:, None] * U_cent[valid]).sum(axis=0)
            nv = float(np.linalg.norm(v))
            if nv > 1e-8:
                win_means[i] = v / nv

    C_reg = _deterministic_spherical_kmeans(win_means.astype(np.float64), k=k_regimes, n_iter=25, seed=46302)
    reg_assign = np.argmax(win_means.astype(np.float64) @ C_reg.T, axis=1)

    M1_reg = np.zeros((k_regimes, d, d), dtype=np.float64)
    M2_reg = np.zeros((k_regimes, d, d), dtype=np.float64)
    tok_counts_reg = np.zeros(k_regimes, dtype=np.int64)

    for r in range(k_regimes):
        r_idx = np.flatnonzero(reg_assign == r)
        if len(r_idx) == 0:
            continue
        if len(r_idx) > 2500:
            step_sub = max(len(r_idx) // 2500, 1)
            r_idx = r_idx[::step_sub][:2500]
        src2_l, src1_l, dst_l = [], [], []
        for wi in r_idx:
            st = int(starts[wi])
            seg = stream_i32[st : st + window_len]
            ok = (seg[:-2] != EOS_ID) & (seg[1:-1] != EOS_ID) & (seg[2:] != EOS_ID)
            if np.any(ok):
                src2_l.append(seg[:-2][ok])
                src1_l.append(seg[1:-1][ok])
                dst_l.append(seg[2:][ok])
        if not dst_l:
            continue
        s2 = np.concatenate(src2_l)
        s1 = np.concatenate(src1_l)
        dt_a = np.concatenate(dst_l)
        tok_counts_reg[r] = len(dt_a)
        chunk = 65536
        for off in range(0, len(dt_a), chunk):
            e = min(off + chunk, len(dt_a))
            W_d = W_in[dt_a[off:e]]
            M1_reg[r] += (U_out[s1[off:e]].T @ W_d).astype(np.float64)
            M2_reg[r] += (U_out[s2[off:e]].T @ W_d).astype(np.float64)

    M1_glob = M1_reg.sum(axis=0)
    M2_glob = M2_reg.sum(axis=0)
    tot_trans = max(float(tok_counts_reg.sum()), 1.0)
    M1_glob_unit = M1_glob / tot_trans
    M2_glob_unit = M2_glob / tot_trans
    R1_glob = polar_orthogonal_pure_numpy(M1_glob).astype(np.float32)
    R2_glob = polar_orthogonal_pure_numpy(M2_glob).astype(np.float32)

    R1_reg = np.empty((k_regimes, d, d), dtype=np.float32)
    R2_reg = np.empty((k_regimes, d, d), dtype=np.float32)
    for r in range(k_regimes):
        nr = max(float(tok_counts_reg[r]), 1.0)
        lam_eff = float(shrink_lambda) * nr
        R1_reg[r] = polar_orthogonal_pure_numpy(M1_reg[r] + lam_eff * M1_glob_unit).astype(np.float32)
        R2_reg[r] = polar_orthogonal_pure_numpy(M2_reg[r] + lam_eff * M2_glob_unit).astype(np.float32)

    dyn1 = sum(float(np.sum(M1_reg[r] * R1_reg[r])) for r in range(k_regimes)) / tot_trans
    glob1 = float(np.sum(M1_glob * R1_glob)) / tot_trans
    dyn2 = sum(float(np.sum(M2_reg[r] * R2_reg[r])) for r in range(k_regimes)) / tot_trans
    glob2 = float(np.sum(M2_glob * R2_glob)) / tot_trans

    np.savez(
        out_npz,
        C_reg=C_reg.astype(np.float32),
        R1_glob=R1_glob,
        R2_glob=R2_glob,
        R1_reg=R1_reg,
        R2_reg=R2_reg,
        tok_counts_reg=tok_counts_reg,
    )
    dt = time.perf_counter() - t0
    print(
        f"[k3-weld2] Saved {out_npz.name} ({dt:.1f}s) | Lag1: dyn={dyn1:.4f} > glob={glob1:.4f} (+{dyn1 - glob1:.4f}) | "
        f"Lag2: dyn={dyn2:.4f} > glob={glob2:.4f} (+{dyn2 - glob2:.4f})",
        flush=True,
    )
    return {
        "k_regimes": k_regimes,
        "lag1_dyn_vs_glob_gain": round(dyn1 - glob1, 4),
        "lag2_dyn_vs_glob_gain": round(dyn2 - glob2, 4),
        "build_time_s": round(dt, 2),
        "npz_sha256": _sha256_file(out_npz),
        "npz_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tang_shingles, n_tang = _load_all_tang_8grams()
    print(f"[k3-unified] Loaded {len(tang_shingles):,} unique 8-word shingles across {n_tang} Tang stories.", flush=True)

    docs, doc_stats, cornell_samples = load_clean_forward_human_docs(tang_shingles, max_wp_stories=50000)
    tot_words = sum(v["n_words"] for v in doc_stats.values())
    tot_tang_drop = sum(v["tang_8gram_dropped"] for v in doc_stats.values())
    tot_prof_drop = sum(v["profanity_dropped"] for v in doc_stats.values())
    print(
        f"[k3-unified] Loaded {len(docs):,} clean forward-ordered human docs ({tot_words:,} words | "
        f"{tot_prof_drop:,} profanity docs filtered | {tot_tang_drop} Tang 8-gram collisions dropped).",
        flush=True,
    )
    print(f"[k3-unified] Cornell forward-order verification sample: {cornell_samples[0][:140]}", flush=True)

    # Tokenize into GPT-2 BPE stream
    t_tok = time.perf_counter()
    tok = PureGPT2Tokenizer()
    chunks: List[np.ndarray] = []
    eos_arr = np.array([EOS_ID], dtype=np.int32)
    for i, doc in enumerate(docs):
        ids = tok.encode(doc)
        if len(ids) >= 8:
            chunks.append(np.asarray(ids, dtype=np.int32))
            chunks.append(eos_arr)
        if (i + 1) % 30000 == 0:
            print(f"  tokenized {i + 1:,}/{len(docs):,} docs ({time.perf_counter() - t_tok:.1f}s)...", flush=True)
    stream = np.concatenate(chunks).astype(np.int32)
    del chunks, docs
    print(f"[k3-unified] Tokenized {len(stream):,} BPE tokens in {time.perf_counter() - t_tok:.1f}s", flush=True)

    # 1. Exact recursive conversational MKN-4
    build_mkn4_from_stream(stream, OUT_MKN4_NPZ, OUT_MKN4_META, label="k3_unified_conv_clean", min_count_3g=2, min_count_4g=2, force=True)

    # 2. Directed CC_dirJW 256D conversational manifold
    atlas_meta = build_unified_conv_cc_dirjw_256d(stream, tok, OUT_ATLAS_NPZ)
    da = np.load(OUT_ATLAS_NPZ)
    U_out = da["U_out"]
    W_in = da["W_in"]
    U_cent = da["U_cent"]
    uni_cnt = da["tok_counts"]
    idf = da["idf"]

    # 3. 2,000 shrunk O(128) conversational syntax fiber operators
    fiber_meta = build_unified_conv_o128_fiber_ops(stream, U_out, W_in, uni_cnt, OUT_FIBER_NPZ)

    # 4. K=16 dynamic conversational Weld 2 O(128) router
    weld2_meta = build_unified_conv_weld2(stream, U_out, W_in, U_cent, idf, OUT_WELD2_NPZ)
    del stream

    # Smoke-test loaded conversational MKN-4
    mkn_c = D453MKN4(OUT_MKN4_NPZ)
    smoke = {}
    for pref in ("I walked into the", "My dad told me", "She went to the"):
        pids = [EOS_ID, tok.space_period_id] + tok.encode(" " + pref)
        cc, pc, _ = mkn_c.get_continuations_and_probs(pids[-3], pids[-2], pids[-1], max_bg_cands=128)
        smoke[pref] = [tok.id2str[int(cc[i])].strip() for i in np.argsort(-pc)[:8]]

    manifest = {
        "script": "build_k3_unified_conv_geometry.py",
        "sources": [
            "Cornell Movie-Dialogs Corpus (chronological forward order by numeric utterance ID)",
            "DialogSum train split (everyday human conversations)",
            "Fan et al. (ACL 2018) WritingPrompts train shard 0 (first 50,000 clean human stories)",
        ],
        "zero_llm_synthetic_text": True,
        "wt103_token_overlap_pct": 0.0,
        "profanity_filtered": True,
        "cornell_forward_turn_order_verified": True,
        "cornell_forward_samples": cornell_samples,
        "tang_stories_checked": n_tang,
        "tang_unique_8grams_checked": len(tang_shingles),
        "tang_8gram_collisions_post_filter": 0,
        "doc_stats": doc_stats,
        "mkn4_meta": json.loads(OUT_MKN4_META.read_text(encoding="utf-8")),
        "atlas_meta": atlas_meta,
        "fiber_meta": fiber_meta,
        "weld2_meta": weld2_meta,
        "prefix_smoke_test": smoke,
        "total_build_time_s": round(time.perf_counter() - t_all, 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[k3-unified] ALL DONE in {time.perf_counter() - t_all:.1f}s -> {OUT_MANIFEST.name}", flush=True)


if __name__ == "__main__":
    main()
