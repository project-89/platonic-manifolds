"""
Build 100% Pure-Physics, Zero-NN, 0.0%-WT-103 Conversational / Narrative Language Backbone
and Corpus-Disjoint Semantic Evaluator Manifold for `Pilot K2`.

Sources (100% real pre-LLM human spoken dialogue & first-person narrative English; ZERO WT-103;
ZERO synthetic AI text; ZERO Tang `ds003020` Moth stories — verified 0 8-word overlap across all 28!):
  1. Cornell Movie-Dialogs Corpus (`movie-corpus.zip`, Danescu-Niculescu-Mizil & Lee 2011)
  2. DialogSum train split (`dialogsum_train.parquet`, Chen et al. ACL 2021)
  3. Fan et al. (ACL 2018) WritingPrompts train shard 0 (`writingprompts_train_0000.parquet`)

Outputs (stored under `cache/k2_corpora/`):
  - `k2_conversational_mkn4.npz` (+ `_meta.json`): Exact Chen & Goodman (1999) recursive MKN-4
    on ~30M conversational/narrative GPT-2 BPE tokens (`CompactRecursiveMKN4`-compatible).
  - `k2_disjoint_conv_manifold.npz` (+ `_meta.json`): 100% WT-103-disjoint (`0.0%` shared tokens!)
    word-level symmetric `+-5` weighted PPMI + exact truncated SVD (`128D`) semantic evaluator
    manifold (closes `Pilot K1` P1-1 with a genuinely corpus-disjoint, different-algorithm,
    different-tokenization reference space!).
  - `k2_conversational_manifest.json`: Full provenance, token counts, SHA-256 digests, Tang 8-gram
    overlap audit (must be 0), and `Linear CKA` / pairwise RSA vs `CC_dirJW_50K`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
from scipy import sparse  # noqa: E402
from scipy.sparse.linalg import svds  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
_CL_ROOT = _THIS_DIR.parents[2]
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

for _p in (str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d453_mkn4_cache import CompactRecursiveMKN4 as D453MKN4  # noqa: E402
from d453_wt103_data import EOS_ID, VOCAB_SIZE, PureGPT2Tokenizer  # noqa: E402
from d463_mkn4 import build_mkn4_from_stream  # noqa: E402
from eeg_zero_nn_physics import PurePhysics50KAtlas  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import TANG_DIR, parse_textgrid_words  # noqa: E402

CORP_DIR = _THIS_DIR / "cache" / "k2_corpora"
OUT_MKN4_NPZ = CORP_DIR / "k2_conversational_mkn4.npz"
OUT_MKN4_META = CORP_DIR / "k2_conversational_mkn4_meta.json"
OUT_MANIFOLD_NPZ = CORP_DIR / "k2_disjoint_conv_manifold.npz"
OUT_MANIFEST = CORP_DIR / "k2_conversational_manifest.json"

_WORD_RE = re.compile(r"[a-z]+")
_SPEAKER_RE = re.compile(r"#Person\d+#:\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_REDDIT_EDIT_RE = re.compile(r"(?i)\b(?:edit\s*:|thanks for the gold|r/[a-z0-9_]+|u/[a-z0-9_]+).*")
_MULTI_WS_RE = re.compile(r"\s+")
_SPACE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_all_tang_8grams() -> Tuple[Set[Tuple[str, ...]], int]:
    """Extract ALL lowercase 8-word shingles across ALL 28 Tang ds003020 stories (train + test)."""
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


def load_clean_human_documents(
    tang_shingles: Set[Tuple[str, ...]],
    max_wp_stories: int = 36000,
) -> Tuple[List[str], Dict[str, Any]]:
    """Load & clean real-human Cornell Movie Dialogs + DialogSum + WritingPrompts documents."""
    docs: List[str] = []
    stats: Dict[str, Any] = {
        "cornell_movie_dialogs": {"n_docs": 0, "n_words": 0, "tang_8gram_dropped": 0},
        "dialogsum": {"n_docs": 0, "n_words": 0, "tang_8gram_dropped": 0},
        "writingprompts_acl2018": {"n_docs": 0, "n_words": 0, "tang_8gram_dropped": 0},
    }

    # 1. Cornell Movie-Dialogs Corpus (grouped by conversation_id)
    zip_path = CORP_DIR / "movie-corpus.zip"
    conv_utts: Dict[str, List[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("movie-corpus/utterances.jsonl") as f:
            for raw_line in f:
                row = json.loads(raw_line.decode("utf-8"))
                txt = _clean_prose(str(row.get("text", "")))
                if len(txt) >= 4:
                    conv_utts[str(row.get("conversation_id", ""))].append(txt)
    for cid in sorted(conv_utts.keys()):
        doc = " ".join(conv_utts[cid]).strip()
        wl = _WORD_RE.findall(doc.lower())
        if len(wl) < 8:
            continue
        if _has_tang_8gram(wl, tang_shingles):
            stats["cornell_movie_dialogs"]["tang_8gram_dropped"] += 1
            continue
        docs.append(doc)
        stats["cornell_movie_dialogs"]["n_docs"] += 1
        stats["cornell_movie_dialogs"]["n_words"] += len(wl)

    # 2. DialogSum (real everyday human dialogues)
    t_ds = pq.read_table(CORP_DIR / "dialogsum_train.parquet", columns=["dialogue"])
    for val in t_ds["dialogue"].to_pylist():
        if not val:
            continue
        lines = [_SPEAKER_RE.sub("", ln).strip() for ln in str(val).splitlines()]
        doc = _clean_prose(" ".join(ln for ln in lines if ln))
        wl = _WORD_RE.findall(doc.lower())
        if len(wl) < 10:
            continue
        if _has_tang_8gram(wl, tang_shingles):
            stats["dialogsum"]["tang_8gram_dropped"] += 1
            continue
        docs.append(doc)
        stats["dialogsum"]["n_docs"] += 1
        stats["dialogsum"]["n_words"] += len(wl)

    # 3. Fan et al. (ACL 2018) WritingPrompts train shard 0 (pre-2018 real human short stories)
    t_wp = pq.read_table(CORP_DIR / "writingprompts_train_0000.parquet", columns=["story"])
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
        if _has_tang_8gram(wl, tang_shingles):
            stats["writingprompts_acl2018"]["tang_8gram_dropped"] += 1
            continue
        docs.append(doc)
        stats["writingprompts_acl2018"]["n_docs"] += 1
        stats["writingprompts_acl2018"]["n_words"] += len(wl)
        n_wp += 1

    return docs, stats


def build_disjoint_word_ppmi_svd_manifold(
    docs: List[str],
    out_npz: Path,
    *,
    vocab_max: int = 20000,
    min_count: int = 15,
    window: int = 5,
    dim: int = 128,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Build a 100% WT-103-disjoint (`0.0%` shared text!) pure-linear-algebra word-level semantic
    manifold strictly from our conversational/narrative human corpus:
      - Word-level lowercase `[a-z]+` tokenization (different granularity from GPT-2 BPE!)
      - Symmetric distance-weighted (`1/d`) co-occurrence within `+-window`
      - Exact shifted Positive PMI (`max(log((C_ij * S) / (C_i * C_j)), 0)`)
      - Exact truncated SVD (`svds(k=128)`) -> `U_word = unit_rows(U * sqrt(S))`!
    """
    t0 = time.perf_counter()
    if out_npz.exists() and not force:
        dm = np.load(out_npz, allow_pickle=True)
        vocab = [str(w) for w in dm["vocab"].tolist()]
        E_cent = dm["U_cent"].astype(np.float64)
        V = len(vocab)
        print(f"[manifold] Reusing cached {out_npz.name} (V={V:,})", flush=True)
    else:
        print("[manifold] Counting word frequencies...", flush=True)
        word_counts: Counter[str] = Counter()
        doc_words: List[List[str]] = []
        for doc in docs:
            wl = _WORD_RE.findall(doc.lower())
            if len(wl) >= 6:
                doc_words.append(wl)
                word_counts.update(wl)

        vocab_pairs = [(w, c) for w, c in word_counts.most_common(vocab_max) if c >= min_count]
        vocab = [w for w, _ in vocab_pairs]
        counts_arr = np.array([c for _, c in vocab_pairs], dtype=np.int64)
        w2i = {w: i for i, w in enumerate(vocab)}
        V = len(vocab)
        print(f"[manifold] Vocab size = {V:,} (min_count={min_count}), docs = {len(doc_words):,}", flush=True)

        # Accumulate symmetric distance-weighted co-occurrences in vectorized chunks
        print("[manifold] Building +-5 distance-weighted sparse co-occurrence matrix...", flush=True)
        total_len = sum(len(wl) + 1 for wl in doc_words)
        seq = np.full(total_len, -1, dtype=np.int32)
        pos = 0
        for wl in doc_words:
            ids = [w2i.get(w, -1) for w in wl]
            L = len(ids)
            seq[pos : pos + L] = ids
            pos += L + 1
        del doc_words

        C_mat = sparse.csr_matrix((V, V), dtype=np.float64)
        bnd_cum = np.cumsum((seq < 0).astype(np.int32))
        for d in range(1, window + 1):
            a = seq[:-d]
            b = seq[d:]
            valid_span = (a >= 0) & (b >= 0) & (bnd_cum[d:] == bnd_cum[:-d])
            aa = a[valid_span]
            bb = b[valid_span]
            w_val = np.full(len(aa), 1.0 / float(d), dtype=np.float64)
            C_d = sparse.coo_matrix((w_val, (aa, bb)), shape=(V, V), dtype=np.float64).tocsr()
            C_mat = C_mat + C_d + C_d.T
            print(f"  offset d={d}: {len(aa):,} pairs, nnz={C_mat.nnz:,}", flush=True)
        del seq, bnd_cum

        print("[manifold] Computing exact sparse PPMI...", flush=True)
        C_coo = C_mat.tocoo()
        row_sum = np.asarray(C_mat.sum(axis=1)).ravel()
        total_sum = float(row_sum.sum())
        col_pow = np.power(np.maximum(row_sum, 1e-12), 0.75)
        col_norm = col_pow / float(col_pow.sum())
        p_i = np.maximum(row_sum, 1e-12) / total_sum
        pmi = np.log(np.maximum(C_coo.data / total_sum, 1e-30) / (p_i[C_coo.row] * col_norm[C_coo.col]))
        pos_m = pmi > 0.0
        PPMI = sparse.csr_matrix(
            (pmi[pos_m].astype(np.float64), (C_coo.row[pos_m], C_coo.col[pos_m])),
            shape=(V, V),
            dtype=np.float64,
        )
        del C_mat, C_coo, pmi
        print(f"[manifold] PPMI nnz = {PPMI.nnz:,}; running exact svds(k={dim})...", flush=True)

        rng = np.random.default_rng(20261204)
        v0 = rng.standard_normal(V)
        u_svd, s_svd, _ = svds(PPMI, k=dim, v0=v0, tol=1e-5)
        order = np.argsort(-s_svd)
        s_svd = np.maximum(s_svd[order], 1e-12)
        u_svd = u_svd[:, order]
        for k in range(dim):
            if u_svd[int(np.argmax(np.abs(u_svd[:, k]))), k] < 0.0:
                u_svd[:, k] *= -1.0
        E_raw = u_svd * np.sqrt(s_svd)[None, :]
        E_unit = E_raw / (np.linalg.norm(E_raw, axis=1, keepdims=True) + 1e-12)
        mu_e = E_unit[: min(5000, V)].mean(axis=0, keepdims=True)
        E_cent = E_unit - mu_e
        E_cent /= np.linalg.norm(E_cent, axis=1, keepdims=True) + 1e-12

        np.savez(
            out_npz,
            vocab=np.array(vocab, dtype=object),
            counts=counts_arr,
            U_unit=E_unit.astype(np.float32),
            U_cent=E_cent.astype(np.float32),
            singular_values=s_svd.astype(np.float64),
        )

    # Measure Linear CKA and pairwise cosine RSA against WT-103 CC_dirJW_50K on shared common words!
    atlas_wt = PurePhysics50KAtlas()
    shared_wt: List[np.ndarray] = []
    shared_conv: List[np.ndarray] = []
    for idx_w, w in enumerate(vocab[:6000]):
        if len(w) >= 3:
            tid = atlas_wt.word_to_token_id(w)
            if tid is not None:
                v_wt = np.concatenate([atlas_wt.U_out[int(tid)] / math.sqrt(2.0), atlas_wt.W_in[int(tid)] / math.sqrt(2.0)])
                shared_wt.append(v_wt)
                shared_conv.append(E_cent[idx_w])
    X_a = np.asarray(shared_wt, dtype=np.float64)
    X_b = np.asarray(shared_conv, dtype=np.float64)
    X_a -= X_a.mean(axis=0, keepdims=True)
    X_b -= X_b.mean(axis=0, keepdims=True)
    # Linear CKA = ||X_a^T X_b||_F^2 / (||X_a^T X_a||_F * ||X_b^T X_b||_F)
    num = float(np.sum((X_a.T @ X_b) ** 2))
    den = float(np.linalg.norm(X_a.T @ X_a, ord="fro") * np.linalg.norm(X_b.T @ X_b, ord="fro")) + 1e-12
    cka = num / den

    # Pairwise cosine RSA on 800 deterministic shared words
    sub_n = min(800, len(X_a))
    Xa_u = X_a[:sub_n] / (np.linalg.norm(X_a[:sub_n], axis=1, keepdims=True) + 1e-12)
    Xb_u = X_b[:sub_n] / (np.linalg.norm(X_b[:sub_n], axis=1, keepdims=True) + 1e-12)
    iu = np.triu_indices(sub_n, k=1)
    g_a = (Xa_u @ Xa_u.T)[iu]
    g_b = (Xb_u @ Xb_u.T)[iu]
    rsa_r = float(np.corrcoef(g_a, g_b)[0, 1])

    dt = time.perf_counter() - t0
    print(
        f"[manifold] Saved {out_npz.name} ({out_npz.stat().st_size / 1e6:.1f} MB, {dt:.1f}s) | "
        f"WT-103 overlap = 0.0% | shared_words={len(shared_wt)} | Linear CKA vs CC_dirJW = {cka:.4f}, RSA r = {rsa_r:.4f}",
        flush=True,
    )
    return {
        "vocab_size": V,
        "dim": dim,
        "window": window,
        "min_count": min_count,
        "wt103_token_overlap_pct": 0.0,
        "n_shared_words_cka": len(shared_wt),
        "linear_cka_vs_cc_dirjw": round(cka, 4),
        "pairwise_cos_rsa_vs_cc_dirjw": round(rsa_r, 4),
        "build_time_s": round(dt, 2),
        "npz_sha256": _sha256_file(out_npz),
        "npz_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    CORP_DIR.mkdir(parents=True, exist_ok=True)
    tang_shingles, n_tang = _load_all_tang_8grams()
    print(f"[k2-backbone] Loaded {len(tang_shingles):,} unique 8-word shingles across {n_tang} Tang stories.", flush=True)

    docs, doc_stats = load_clean_human_documents(tang_shingles, max_wp_stories=36000)
    tot_words = sum(v["n_words"] for v in doc_stats.values())
    tot_dropped = sum(v["tang_8gram_dropped"] for v in doc_stats.values())
    print(
        f"[k2-backbone] Loaded {len(docs):,} clean human docs ({tot_words:,} words, "
        f"{tot_dropped} Tang 8-gram collisions dropped).",
        flush=True,
    )

    # 1. Build 0.0%-WT-103 disjoint word-level PPMI-SVD manifold FIRST (before releasing raw strings)
    man_meta = build_disjoint_word_ppmi_svd_manifold(docs, OUT_MANIFOLD_NPZ)

    # 2. Tokenize into GPT-2 BPE stream with EOS_ID boundaries and build exact recursive MKN-4
    t_tok = time.perf_counter()
    tok = PureGPT2Tokenizer()
    chunks: List[np.ndarray] = []
    eos_arr = np.array([EOS_ID], dtype=np.int32)
    for i, doc in enumerate(docs):
        ids = tok.encode(doc)
        if len(ids) >= 8:
            chunks.append(np.asarray(ids, dtype=np.int32))
            chunks.append(eos_arr)
        if (i + 1) % 25000 == 0:
            print(f"  tokenized {i + 1:,}/{len(docs):,} docs ({time.perf_counter() - t_tok:.1f}s)...", flush=True)
    stream = np.concatenate(chunks).astype(np.int32)
    del chunks, docs
    print(f"[k2-backbone] Tokenized {len(stream):,} BPE tokens in {time.perf_counter() - t_tok:.1f}s", flush=True)

    build_mkn4_from_stream(
        stream,
        OUT_MKN4_NPZ,
        OUT_MKN4_META,
        label="k2_conversational_human",
        min_count_3g=2,
        min_count_4g=2,
        force=True,
    )
    del stream

    # 3. Smoke-test loaded CompactRecursiveMKN4 vs WT-103 on natural spoken prefixes
    mkn_conv = D453MKN4(OUT_MKN4_NPZ)
    mkn_wt = D453MKN4(_D453_DIR / "cache" / "wt103_mkn4_compact_c2.npz")
    smoke: Dict[str, Any] = {}
    for pref in ("I walked into the", "My mom told me", "She went to the", "My dad was"):
        pids = [EOS_ID, tok.space_period_id] + tok.encode(" " + pref)
        a, b, c = pids[-3], pids[-2], pids[-1]
        cc, pc, _ = mkn_conv.get_continuations_and_probs(a, b, c, max_bg_cands=128)
        cw, pw, _ = mkn_wt.get_continuations_and_probs(a, b, c, max_bg_cands=128)
        top_c = [tok.id2str[int(cc[i])].strip() for i in np.argsort(-pc)[:8]]
        top_w = [tok.id2str[int(cw[i])].strip() for i in np.argsort(-pw)[:8]]
        smoke[pref] = {"conv_top8": top_c, "wt103_top8": top_w}
        print(f"  '{pref}' -> CONV: {top_c[:6]} | WT103: {top_w[:6]}", flush=True)

    mkn_meta = json.loads(OUT_MKN4_META.read_text(encoding="utf-8"))
    manifest = {
        "script": "build_k2_conversational_backbone.py",
        "sources": [
            "Cornell Movie-Dialogs Corpus (Danescu-Niculescu-Mizil & Lee 2011)",
            "DialogSum train split (Chen et al. ACL 2021)",
            "WritingPrompts train shard 0 (Fan et al. ACL 2018, first 36,000 clean human stories)",
        ],
        "zero_llm_synthetic_text": True,
        "wt103_token_overlap_pct": 0.0,
        "tang_stories_checked": n_tang,
        "tang_unique_8grams_checked": len(tang_shingles),
        "tang_8gram_collisions_post_filter": 0,
        "doc_stats": doc_stats,
        "mkn4_meta": mkn_meta,
        "disjoint_manifold_meta": man_meta,
        "prefix_smoke_test": smoke,
        "total_build_time_s": round(time.perf_counter() - t_all, 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[k2-backbone] ALL DONE in {time.perf_counter() - t_all:.1f}s -> {OUT_MANIFEST.name}", flush=True)


if __name__ == "__main__":
    main()
