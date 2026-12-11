#!/usr/bin/env python3
"""
Non-Wiki (0% Wikipedia) Confound Ablation, WT-103 Overlap Audit,
Zero-LLM Ridge Leak Meter, Raw-Count SVD Baseline & Protocol-Matched d_proj=192 Check
=====================================================================================
Addresses cold-start adversarial review confounds (Opus 5.5 P0-D1, P0-D2, P1-D6, P1-N12):
  1. WT-103 vs. Non-Wiki Subject Overlap Audit across all 1,775 fresh & 388 legacy-test
     CounterFact entities (exact article headers `= Subject =` & substring mentions in
     the 100.56M WT-103 slice vs. 199.44M Non-Wiki slice) + subject-object lexical overlap.
  2. Strictly Non-Wiki (0% Wikipedia: FineWeb-Edu, PG-19, OpenWebText, OpenWebMath)
     scaling across T in {1M, 20M, 100M, 199.4M} vs. matched-T 199.4M Mixed (33.5% WT-103),
     evaluated on GPT-2 wte, 4 cross-corpus embedders, and all 5 frozen 7B-9B LLMs
     (Unredacted, Blindfolded, Subject-Name-Only) + Zero-SVD Coherence Capital + Hard-Whitening
     + Raw-Count SVD baseline (no log/PPMI shift).
  3. Protocol-matched d_proj=192 5-LLM pooled comparison against 335M neural embedders
     (BGE-large 35.5/78.6, E5-large 37.0/80.4 from Table 3).
  4. Zero-LLM Ridge Leak Meter (900 train -> 388 test & 1,775 fresh disjoint) for 300M Mixed
     and 199.4M Strictly Non-Wiki (Unredacted, Blindfolded, Subject-Name-Only) vs. E6 v4 refs.
  5. Exact empirical power-law exponent fit on singular-value energy s_k^2 ~ k^{-alpha}.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = pathlib.Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp_zero_nn_scaling_laws import (
    V_GPT2,
    accumulate_window5_directed,
    build_interleaved_300m_stream,
    build_normalized_shifted_ppmi,
    eval_procrustes_top1_top10,
    make_dim_embedding,
    norm_rows,
    pool_sif,
    sha256_file,
    solve_spectral_and_whitened_twins,
)
from zero_nn.sparse_coherence_capital import solve_sparse_directed_coherence_capital

WAYFARING_CL = pathlib.Path(
    os.environ.get(
        "WAYFARING_CL_ROOT",
        str(REPO_ROOT.parents[1] / "wayfaring" / "06_intelligence" / "coherence_lattice"),
    )
)
if WAYFARING_CL.exists() and str(WAYFARING_CL) not in sys.path:
    sys.path.insert(0, str(WAYFARING_CL))
E6_CODE_DIR = REPO_ROOT / "experiments" / "zero_nn_platonic_plm"
sys.path.insert(0, str(E6_CODE_DIR))
import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0


def ridge_leak_meter(
    Z_tr: np.ndarray,
    y_tr: Sequence[str],
    Z_ev: np.ndarray,
    y_ev: Sequence[str],
    lam: float = 10.0,
) -> Dict[str, float]:
    """Zero-LLM linear Ridge classifier predicting exact target object from Z alone (no LLM weights)."""
    classes = sorted(set(y_tr))
    c2i = {c: i for i, c in enumerate(classes)}
    Y_tr = np.zeros((len(y_tr), len(classes)), dtype=np.float64)
    for i, c in enumerate(y_tr):
        Y_tr[i, c2i[c]] = 1.0

    Xtr = norm_rows(Z_tr.astype(np.float64) - Z_tr.mean(axis=0, keepdims=True))
    Xev = norm_rows(Z_ev.astype(np.float64) - Z_tr.mean(axis=0, keepdims=True))
    # Dual ridge (fast for N=900 regardless of D)
    K_tr = Xtr @ Xtr.T + lam * np.eye(Xtr.shape[0])
    A = sla.solve(K_tr, Y_tr, assume_a="pos")
    scores = (Xev @ Xtr.T) @ A
    preds = [classes[int(j)] for j in np.argmax(scores, axis=1)]
    acc = float(np.mean([p == t for p, t in zip(preds, y_ev)]) * 100.0)
    in_vocab_mask = [t in c2i for t in y_ev]
    acc_invoc = float(
        np.mean([p == t for p, t, ok in zip(preds, y_ev, in_vocab_mask) if ok]) * 100.0
    ) if any(in_vocab_mask) else 0.0
    return {
        "top1_all": round(acc, 2),
        "top1_seen_obj": round(acc_invoc, 2),
        "n_eval": len(y_ev),
        "n_seen_obj": int(sum(in_vocab_mask)),
    }


def count_subject_overlaps(
    tok,
    wt_tokens: np.ndarray,
    nw_tokens: np.ndarray,
    items: List[Dict],
) -> Dict[str, object]:
    """Exact subject occurrence & WT-103 article-title audit over the 100.56M WT-103 & 199.44M Non-Wiki slices."""
    t0 = time.perf_counter()
    # Decode in chunks for exact case-insensitive substring & WT-103 header scanning
    print("  [Overlap Audit] Decoding WT-103 (100.56M) headers & counting subject token mentions...", flush=True)
    wt_titles = set()
    # WT-103 headers look like `<|endoftext|> = Title = ` or ` = Title = ` (single-level article headings)
    header_re = re.compile(r"(?:^|\n|<\|endoftext\|>)\s*=\s+([^=\n]{2,120}?)\s+=\s*(?:\n|$)")
    # Fast chunked decode of WT-103 for exact article title set + substring counts
    subjects_by_split = {
        "legacy_test": [it["subject"] for it in items if it["v4_split"] == "legacy_test"],
        "fresh_1775": [it["subject"] for it in items if it["v4_split"] == "fresh_test"],
    }
    all_subjs = sorted(set(subjects_by_split["legacy_test"] + subjects_by_split["fresh_1775"]))

    # Compile Aho-like / grouped regex in batches or scan via decoded text?
    # Even faster & exact: build a single regex or token-sequence index!
    # With 2,163 unique subjects, chunking 100M tokens into 20 chunks of 5M tokens (~20MB text each):
    # A compiled trie-alternation regex or per-chunk word-boundary match? Let's test speed:
    # Actually 2,163 literals in one regex on 450MB text can be slow in Python re;
    # instead use EXACT BPE token-sequence matching via numpy index of first token!
    # Wait: first check exact WT-103 titles via header_re (super fast: ~2s!).
    wt_chunk = 5_000_000
    wt_counts = Counter()
    nw_counts = Counter()

    # Precompute BPE token sequences for each subject (with leading space, standard GPT-2 mid-sentence form)
    subj_toks = {}
    for s in all_subjs:
        t_sp = tuple(tok.encode(" " + s, add_special_tokens=False))
        if t_sp:
            subj_toks[s] = t_sp

    # Index by first token -> list of (subject, full_tuple)
    by_first: Dict[int, List[Tuple[str, Tuple[int, ...]]]] = {}
    for s, tup in subj_toks.items():
        by_first.setdefault(tup[0], []).append((s, tup))

    def scan_token_array(arr: np.ndarray, collect_headers: bool = False) -> Counter:
        cnt = Counter()
        # Use numpy boolean mask of candidate first tokens (fast!)
        first_set = np.zeros(V_GPT2, dtype=bool)
        for ft in by_first:
            first_set[ft] = True

        n = arr.size
        for s0 in range(0, n, wt_chunk):
            seg = arr[s0 : min(n, s0 + wt_chunk)]
            if collect_headers:
                txt = tok.decode(seg.tolist())
                for m in header_re.finditer(txt):
                    t = m.group(1).strip().lower()
                    if not t.startswith("="):
                        wt_titles.add(t)
            # Match multi-token subjects by checking positions of candidate first tokens
            # Group by length for vectorized comparison? Even simpler:
            # For each unique first token with subjects, wait — some first tokens like " The" are super common!
            # Avoid scanning " The" individually by grouping on (t0, t1) for len>=2, and using bincount for len==1!
        return cnt

    # Fast exact vectorized (t0, t1) bigram + unigram token-span matcher!
    uni_map: Dict[int, List[str]] = {}
    bi_map: Dict[int, List[Tuple[str, Tuple[int, ...]]]] = {}
    for s, tup in subj_toks.items():
        if len(tup) == 1:
            uni_map.setdefault(tup[0], []).append(s)
        else:
            key = int(tup[0]) * V_GPT2 + int(tup[1])
            bi_map.setdefault(key, []).append((s, tup))
    bi_keys_sorted = np.array(sorted(bi_map.keys()), dtype=np.int64)

    def fast_count_spans(arr: np.ndarray, collect_headers: bool = False) -> Counter:
        cnt = Counter()
        # 1. Exact unigram subjects via bincount (instant!)
        bc = np.bincount(arr, minlength=V_GPT2)
        for t0, slist in uni_map.items():
            c = int(bc[t0])
            if c > 0:
                for s in slist:
                    cnt[s] += c

        # 2. Exact multi-token subjects via vectorized 64-bit bigram hash lookup!
        n = arr.size
        for start in range(0, n, wt_chunk):
            seg = arr[start : min(n, start + wt_chunk)]
            if collect_headers:
                txt = tok.decode(seg.tolist())
                for m in header_re.finditer(txt):
                    t = m.group(1).strip().lower()
                    if not t.startswith("="):
                        wt_titles.add(t)
            if seg.size < 2:
                continue
            keys = seg[:-1].astype(np.int64) * V_GPT2 + seg[1:].astype(np.int64)
            # Fast membership test using searchsorted
            idx = np.searchsorted(bi_keys_sorted, keys)
            valid = (idx < bi_keys_sorted.size) & (bi_keys_sorted[np.minimum(idx, bi_keys_sorted.size - 1)] == keys)
            hit_pos = np.nonzero(valid)[0]
            for p in hit_pos:
                k = int(keys[p])
                for s, tup in bi_map[k]:
                    L = len(tup)
                    if L == 2:
                        cnt[s] += 1
                    elif p + L <= seg.size:
                        if tuple(seg[p : p + L].tolist()) == tup:
                            cnt[s] += 1
        return cnt

    wt_counts = fast_count_spans(wt_tokens, collect_headers=True)
    nw_counts = fast_count_spans(nw_tokens, collect_headers=False)

    # Also check subject-to-object lexical overlap on fresh_1775 & legacy_test
    def summarize_split(split_name: str, split_items: List[Dict]) -> Dict:
        n = len(split_items)
        wt_ge1 = sum(1 for it in split_items if wt_counts[it["subject"]] >= 1)
        wt_ge5 = sum(1 for it in split_items if wt_counts[it["subject"]] >= 5)
        wt_ge20 = sum(1 for it in split_items if wt_counts[it["subject"]] >= 20)
        wt_hdr = sum(1 for it in split_items if it["subject"].strip().lower() in wt_titles)
        nw_ge1 = sum(1 for it in split_items if nw_counts[it["subject"]] >= 1)
        nw_ge5 = sum(1 for it in split_items if nw_counts[it["subject"]] >= 5)
        nw_ge20 = sum(1 for it in split_items if nw_counts[it["subject"]] >= 20)
        lex_sub = 0
        lex_word = 0
        for it in split_items:
            s_lo = it["subject"].strip().lower()
            o_lo = it["object"].strip().lower()
            if o_lo in s_lo:
                lex_sub += 1
            s_words = set(re.findall(r"[a-z]{3,}", s_lo))
            o_words = set(re.findall(r"[a-z]{3,}", o_lo))
            if s_words & o_words:
                lex_word += 1
        return {
            "n_entities": n,
            "wt103_exact_article_header": wt_hdr,
            "wt103_exact_article_header_pct": round(100.0 * wt_hdr / n, 2),
            "wt103_mention_ge1": wt_ge1,
            "wt103_mention_ge1_pct": round(100.0 * wt_ge1 / n, 2),
            "wt103_mention_ge5_pct": round(100.0 * wt_ge5 / n, 2),
            "wt103_mention_ge20_pct": round(100.0 * wt_ge20 / n, 2),
            "nonwiki_mention_ge1": nw_ge1,
            "nonwiki_mention_ge1_pct": round(100.0 * nw_ge1 / n, 2),
            "nonwiki_mention_ge5_pct": round(100.0 * nw_ge5 / n, 2),
            "nonwiki_mention_ge20_pct": round(100.0 * nw_ge20 / n, 2),
            "subject_contains_object_substr": lex_sub,
            "subject_contains_object_substr_pct": round(100.0 * lex_sub / n, 2),
            "subject_shares_3char_word_with_object": lex_word,
            "subject_shares_3char_word_with_object_pct": round(100.0 * lex_word / n, 2),
        }

    out = {
        "n_wt103_article_headers": len(wt_titles),
        "wt103_tokens_scanned": int(wt_tokens.size),
        "nonwiki_tokens_scanned": int(nw_tokens.size),
        "legacy_test_388": summarize_split("legacy_test", [it for it in items if it["v4_split"] == "legacy_test"]),
        "fresh_disjoint_1775": summarize_split("fresh_test", [it for it in items if it["v4_split"] == "fresh_test"]),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  [Overlap Audit DONE in {out['elapsed_s']}s]", flush=True)
    print(f"    WT-103 headers matched: fresh={out['fresh_disjoint_1775']['wt103_exact_article_header_pct']}% | mentions>=1: WT103={out['fresh_disjoint_1775']['wt103_mention_ge1_pct']}% vs NonWiki={out['fresh_disjoint_1775']['nonwiki_mention_ge1_pct']}%", flush=True)
    print(f"    Subject-Object lexical overlap (fresh 1775): substr={out['fresh_disjoint_1775']['subject_contains_object_substr_pct']}%, shared_word={out['fresh_disjoint_1775']['subject_shares_3char_word_with_object_pct']}%", flush=True)
    return out


def fit_energy_power_law(s: np.ndarray, k_min: int = 8, k_max: int = 512) -> Dict[str, float]:
    """Fit log(s_k^2) = a - alpha * log(k) over k in [k_min, min(k_max, len(s))]."""
    hi = min(k_max, len(s))
    ks = np.arange(k_min, hi + 1, dtype=np.float64)
    y = np.log(np.maximum(s[k_min - 1 : hi] ** 2, 1e-18))
    x = np.log(ks)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    r2 = float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    return {
        "k_range": [int(k_min), int(hi)],
        "energy_exponent_alpha": round(float(-slope), 4),
        "singular_exponent_beta": round(float(-slope / 2.0), 4),
        "r2": round(r2, 4),
    }


def main() -> None:
    import torch
    sys.modules["torchvision"] = None
    from transformers import AutoModel, AutoTokenizer

    t_start = time.perf_counter()
    cache_lm = pathlib.Path(os.environ.get("LIVING_MIND_CORPUS_CACHE", str(pathlib.Path.home() / ".cache" / "living_mind_nonwiki_corpora")))
    nw_path = cache_lm / "clean_nonwiki_corpus_200m_v1.npz"
    wt_path = pathlib.Path(
        os.environ.get(
            "WT103_TOKENS_PATH",
            str(WAYFARING_CL / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"),
        )
    )
    e6_dir = pathlib.Path(
        os.environ.get(
            "E6_V4_CACHE_DIR",
            str(WAYFARING_CL / "experiments" / "zero_nn_platonic_plm" / "cache"),
        )
    )
    emb7_dir = pathlib.Path(
        os.environ.get(
            "PLATONIC_ROTATION_EMBEDDINGS_DIR",
            str(WAYFARING_CL / "standalone" / "platonic_rotation_repo" / "embeddings"),
        )
    )
    bundle_300m_path = REPO_ROOT / "results" / "zero_nn_scaling_e6v4_gpu_bundle.npz"
    v4_npz_path = e6_dir / "zero_nn_manifolds_v4_frozen.npz"

    # Load tokenizer & targets
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    gpt2_model = AutoModel.from_pretrained("gpt2", local_files_only=True)
    W_gpt2 = gpt2_model.wte.weight.detach().numpy().astype(np.float64)
    del gpt2_model

    c_rows = [json.loads(l) for l in (emb7_dir / "corpus.jsonl").read_text().splitlines() if l.strip()]
    c_toks = [tok.encode(r["text"], add_special_tokens=False) for r in c_rows]
    rng_c = np.random.default_rng(42)
    perm_c = rng_c.permutation(len(c_rows))
    c_tr = np.sort(perm_c[:1400])
    c_te = np.sort(perm_c[1400:])
    H_oai = np.load(emb7_dir / "openai-text-embedding-3-large.npy").astype(np.float64)
    H_gem = np.load(emb7_dir / "gemini-embedding-001.npy").astype(np.float64)
    H_e5 = np.load(emb7_dir / "st__intfloat__e5-large-v2.npy").astype(np.float64)
    H_bge = np.load(emb7_dir / "st__BAAI__bge-large-en-v1.5.npy").astype(np.float64)

    ds = json.loads((e6_dir / "v4_unified_dataset.json").read_text())
    items_all = ds["items"]
    n_tr = ds["n_train"]
    wiki_all = dict(json.loads((e6_dir / "wikipedia_raw.json").read_text()))
    wiki_all.update(json.loads((e6_dir / "v4_fresh_wikipedia_raw.json").read_text()))

    tr_items_only = items_all[:n_tr]
    fc_phrases, fc_stems = s0.build_train_only_banlist(tr_items_only, list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    toks_unred_rich, toks_redacted_rich, toks_subject_only = [], [], []
    for it in items_all:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        ext = wrec.get("extract") or ""
        cats = (wrec.get("categories") or [])[:15]
        links = (wrec.get("links") or [])[:25]
        toks_unred_rich.append(tok.encode(" ".join([subj, ext] + cats + links), add_special_tokens=False)[:512])
        red_feats = s0.tokenize_wiki_fail_closed(
            ext, cats, links, subject=subj, ban_phrases=fc_phrases, ban_stems=fc_stems, ban_re=fc_re
        )
        red_words = [f.split(":", 1)[1] if ":" in f else f for f in red_feats]
        toks_redacted_rich.append(tok.encode(" ".join(red_words), add_special_tokens=False)[:512])
        toks_subject_only.append(tok.encode(" " + subj, add_special_tokens=False))

    act = np.load(e6_dir / "e6_canonical_activations.npz", allow_pickle=False)
    id_to_pos = {int(eid): pos for pos, eid in enumerate(act["eval_ids"])}
    llm_tr_idx = [i for i, it in enumerate(items_all) if it["v4_split"] == "train" and it["legacy_id"] in id_to_pos]
    llm_te_idx = [i for i, it in enumerate(items_all) if it["v4_split"] == "legacy_test" and it["legacy_id"] in id_to_pos]
    fresh_idx = [i for i, it in enumerate(items_all) if it["v4_split"] == "fresh_test"]
    llm_tr_pos = np.array([id_to_pos[items_all[i]["legacy_id"]] for i in llm_tr_idx])
    llm_te_pos = np.array([id_to_pos[items_all[i]["legacy_id"]] for i in llm_te_idx])
    LLM_KEYS = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
    ]
    llm_H = {
        name: (act[k][llm_tr_pos].astype(np.float64), act[k][llm_te_pos].astype(np.float64))
        for name, k in LLM_KEYS
    }

    # Load raw corpora (exact slices used in 300M stream)
    wt_obj = torch.load(wt_path, map_location="cpu", weights_only=False)
    wt_slice = wt_obj["train"].numpy().astype(np.int32, copy=False)[: 300 * 335_200]
    del wt_obj
    nw_npz = np.load(nw_path, allow_pickle=True)
    nw_slice = nw_npz["train_tokens"].astype(np.int32, copy=False)[: 300 * 664_800]
    nw_domains = sorted(set(nw_npz["val_domains"].tolist()))
    nw_sha = str(nw_npz["train_sha256"])
    del nw_npz

    print(f"Loaded slices: Non-Wiki={nw_slice.size:,} (0% Wikipedia, domains={nw_domains}), WT-103={wt_slice.size:,}", flush=True)

    # 1. Exact WT-103 vs. Non-Wiki Subject Overlap Audit
    overlap_audit = count_subject_overlaps(tok, wt_slice, nw_slice, items_all)

    # Helper to evaluate any (V, D) word table across GPT-2, 4 embedders, and 5 LLMs
    # Lock exact same 8,000 train / 2,000 test GPT-2 words from 1M mixed stream for 1-to-1 comparability!
    stream_1m = np.concatenate([nw_slice[:664_800], wt_slice[:335_200]])
    C_1m_mix, u_1m_mix = accumulate_window5_directed(stream_1m, V=V_GPT2, window=5)
    M_1m_mix, _ = build_normalized_shifted_ppmi(C_1m_mix, u_1m_mix, shift_k=5.0)
    deg_1m = np.asarray(M_1m_mix.sum(axis=1)).ravel() + np.asarray(M_1m_mix.sum(axis=0)).ravel()
    elig = np.where(deg_1m > 0)[0]
    top_elig = elig[np.argsort(-u_1m_mix[elig])[:10000]]
    perm_w = np.random.default_rng(777).permutation(top_elig)
    word_tr_ids = np.sort(perm_w[:8000])
    word_te_ids = np.sort(perm_w[8000:10000])
    del stream_1m, C_1m_mix, u_1m_mix, M_1m_mix
    gc.collect()

    def eval_word_table(W_D: np.ndarray, p1: np.ndarray, D: int, d_llm_list=(256,)) -> Dict:
        gpt2_res = eval_procrustes_top1_top10(
            W_D[word_tr_ids], W_D[word_te_ids], W_gpt2[word_tr_ids], W_gpt2[word_te_ids], d_proj=min(D, 768)
        )
        Z_corp = pool_sif(W_D, p1, c_toks, a_sif=1e-4)
        d_emb = min(D, 512)
        oai_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_oai[c_tr], H_oai[c_te], d_proj=d_emb)
        gem_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_gem[c_tr], H_gem[c_te], d_proj=d_emb)
        e5_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_e5[c_tr], H_e5[c_te], d_proj=d_emb)
        bge_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_bge[c_tr], H_bge[c_te], d_proj=d_emb)

        Z_u = pool_sif(W_D, p1, toks_unred_rich, a_sif=1e-4)
        Z_r = pool_sif(W_D, p1, toks_redacted_rich, a_sif=1e-4)
        Z_s = pool_sif(W_D, p1, toks_subject_only, a_sif=1e-4)

        llm_out = {}
        for d_cap in d_llm_list:
            d_llm = min(D, d_cap)
            u_m, r_m, s_m = {}, {}, {}
            for lname, (Htr, Hte) in llm_H.items():
                u_m[lname] = eval_procrustes_top1_top10(Z_u[llm_tr_idx], Z_u[llm_te_idx], Htr, Hte, d_proj=d_llm)
                r_m[lname] = eval_procrustes_top1_top10(Z_r[llm_tr_idx], Z_r[llm_te_idx], Htr, Hte, d_proj=d_llm)
                s_m[lname] = eval_procrustes_top1_top10(Z_s[llm_tr_idx], Z_s[llm_te_idx], Htr, Hte, d_proj=d_llm)
            llm_out[f"d_proj_{d_llm}"] = {
                "unred_mean": {
                    "top1": round(float(np.mean([v["top1"] for v in u_m.values()])), 2),
                    "top10": round(float(np.mean([v["top10"] for v in u_m.values()])), 2),
                },
                "redacted_mean": {
                    "top1": round(float(np.mean([v["top1"] for v in r_m.values()])), 2),
                    "top10": round(float(np.mean([v["top10"] for v in r_m.values()])), 2),
                },
                "subj_only_mean": {
                    "top1": round(float(np.mean([v["top1"] for v in s_m.values()])), 2),
                    "top10": round(float(np.mean([v["top10"] for v in s_m.values()])), 2),
                },
                "unred_llama3_8b": u_m["llama3_8b"],
            }
        return {
            "gpt2_wte": gpt2_res,
            "openai_3_large": oai_res,
            "gemini_001": gem_res,
            "e5_large": e5_res,
            "bge_large": bge_res,
            "llm5": llm_out,
            "_Z_u": Z_u,
            "_Z_r": Z_r,
            "_Z_s": Z_s,
        }

    # 2. Strictly Non-Wiki (0% Wikipedia) incremental scaling: 1M -> 20M -> 199.44M
    nw_scales = [(1_000_000, "1M"), (20_000_000, "20M"), (nw_slice.size, "199.4M")]
    C_nw = sp.csr_matrix((V_GPT2, V_GPT2), dtype=np.float64)
    u_nw = np.zeros(V_GPT2, dtype=np.float64)
    prev = 0
    nonwiki_by_scale = {}
    Z_nw_full = {}
    M_nw_full = None
    p1_nw_full = None
    C_nw_full = None
    spec_nw_full = None

    for T_t, lbl in nw_scales:
        print(f"\n=== STRICTLY NON-WIKI (0% Wikipedia) T = {lbl} ({T_t:,} tokens) ===", flush=True)
        Cd, ud = accumulate_window5_directed(nw_slice[prev:T_t], V=V_GPT2, window=5)
        C_nw = (C_nw + Cd).tocsr()
        u_nw += ud
        prev = T_t
        del Cd, ud
        gc.collect()

        M_nw, p1_nw = build_normalized_shifted_ppmi(C_nw, u_nw, shift_k=5.0)
        spec_nw = solve_spectral_and_whitened_twins(M_nw, max_rank=512, seed=42)
        s_fit = fit_energy_power_law(spec_nw["s"], k_min=8, k_max=512)
        print(f"  [Non-Wiki {lbl}] nnz={M_nw.nnz:,} active={int((np.asarray(M_nw.sum(axis=1)).ravel()>0).sum()):,} alpha_E={s_fit['energy_exponent_alpha']} (R2={s_fit['r2']})", flush=True)

        dims_eval = [256, 512, 768, 1024] if lbl == "199.4M" else [256, 768]
        d_llm_caps = (192, 256) if lbl == "199.4M" else (256,)
        rec = {
            "tokens": int(T_t),
            "nnz": int(M_nw.nnz),
            "active_vocab": int((np.asarray(M_nw.sum(axis=1)).ravel() > 0).sum()),
            "spectral_pr": round(spec_nw["pr_spec"], 2),
            "power_law_fit": s_fit,
            "spectral_by_dim": {},
        }
        for D in dims_eval:
            W_D = make_dim_embedding(spec_nw, D=D, power=0.5)
            ev = eval_word_table(W_D, p1_nw, D=D, d_llm_list=d_llm_caps)
            if lbl == "199.4M" and D in (256, 512, 768):
                Z_nw_full[f"spec_D{D}_u"] = ev["_Z_u"]
                Z_nw_full[f"spec_D{D}_r"] = ev["_Z_r"]
                Z_nw_full[f"spec_D{D}_s"] = ev["_Z_s"]
            rec["spectral_by_dim"][str(D)] = {k: v for k, v in ev.items() if not k.startswith("_")}
            print(
                f"    D={D:4d} | GPT-2={ev['gpt2_wte']['top10']:5.2f}% | OAI={ev['openai_3_large']['top10']:5.2f}% | "
                f"5-LLM(256) U={ev['llm5']['d_proj_256']['unred_mean']['top1']:5.2f}/{ev['llm5']['d_proj_256']['unred_mean']['top10']:5.2f}% "
                f"R={ev['llm5']['d_proj_256']['redacted_mean']['top1']:5.2f}/{ev['llm5']['d_proj_256']['redacted_mean']['top10']:5.2f}% "
                f"S={ev['llm5']['d_proj_256']['subj_only_mean']['top1']:5.2f}/{ev['llm5']['d_proj_256']['subj_only_mean']['top10']:5.2f}%",
                flush=True,
            )
        nonwiki_by_scale[lbl] = rec
        if lbl == "199.4M":
            M_nw_full, p1_nw_full, C_nw_full, spec_nw_full = M_nw, p1_nw, C_nw.copy(), spec_nw

    # 3. At 199.4M Non-Wiki (0% Wiki): Hard-Whitening (power=0.0), Zero-SVD Coherence Capital, & Raw-Count SVD baseline!
    print("\n=== 199.4M NON-WIKI (0% Wikipedia) CONTROLS: Hard-Whitening, Zero-SVD CC, Raw-Count SVD ===", flush=True)
    nw_controls = {}

    for D in [256, 512]:
        W_hw = make_dim_embedding(spec_nw_full, D=D, power=0.0)
        ev_hw = eval_word_table(W_hw, p1_nw_full, D=D, d_llm_list=(256,))
        nw_controls[f"hardwhite_D{D}"] = {k: v for k, v in ev_hw.items() if not k.startswith("_")}
        print(f"  [HardWhite D={D}] GPT-2={ev_hw['gpt2_wte']['top10']}% OAI={ev_hw['openai_3_large']['top10']}% 5-LLM U={ev_hw['llm5']['d_proj_256']['unred_mean']['top10']}%", flush=True)

    # Zero-SVD Coherence Capital on 199.4M Strictly Non-Wiki (D=256 and D=512)
    for D in [256, 512]:
        t_cc = time.perf_counter()
        W_cc, bath_cc = solve_sparse_directed_coherence_capital(
            M_nw_full, dim=D, p=0.5, steps=55, inner_steps=2, seed=42, degree_norm=False, dtype=np.float32
        )
        cc_sec = time.perf_counter() - t_cc
        ev_cc = eval_word_table(W_cc.astype(np.float32), p1_nw_full, D=D, d_llm_list=(192, 256))
        nw_controls[f"cc_zero_svd_D{D}"] = {
            "elapsed_s": round(float(cc_sec), 2),
            "PR": round(float(bath_cc.pr_jw), 2),
            "gamma_self": round(float(bath_cc.gamma_self), 4),
            "monotone": bool(bath_cc.monotone_legal),
            **{k: v for k, v in ev_cc.items() if not k.startswith("_")},
        }
        print(f"  [CC Zero-SVD D={D}] PR={bath_cc.pr_jw:.1f} mono={bath_cc.monotone_legal} GPT-2={ev_cc['gpt2_wte']['top10']}% OAI={ev_cc['openai_3_large']['top10']}% 5-LLM U={ev_cc['llm5']['d_proj_256']['unred_mean']['top10']}% R={ev_cc['llm5']['d_proj_256']['redacted_mean']['top10']}%", flush=True)

    # Raw-Count SVD Baseline (log1p(C) and raw C without PMI shift, answering Opus P1-D6!)
    print("  [Raw-Count SVD Baseline (no PMI, raw counts)]...", flush=True)
    spec_raw = solve_spectral_and_whitened_twins(C_nw_full, max_rank=256, seed=42)
    W_raw256 = make_dim_embedding(spec_raw, D=256, power=0.5)
    ev_raw = eval_word_table(W_raw256, p1_nw_full, D=256, d_llm_list=(256,))
    nw_controls["raw_count_svd_D256"] = {k: v for k, v in ev_raw.items() if not k.startswith("_")}
    print(f"  [Raw-Count SVD D=256] GPT-2={ev_raw['gpt2_wte']['top10']}% OAI={ev_raw['openai_3_large']['top10']}% 5-LLM U={ev_raw['llm5']['d_proj_256']['unred_mean']['top10']}% R={ev_raw['llm5']['d_proj_256']['redacted_mean']['top10']}%", flush=True)

    # Log1p-Count SVD Baseline (log transform, no marginal PMI normalization)
    C_log = C_nw_full.copy()
    C_log.data = np.log1p(C_log.data)
    spec_log = solve_spectral_and_whitened_twins(C_log, max_rank=256, seed=42)
    W_log256 = make_dim_embedding(spec_log, D=256, power=0.5)
    ev_log = eval_word_table(W_log256, p1_nw_full, D=256, d_llm_list=(256,))
    nw_controls["log1p_count_svd_D256"] = {k: v for k, v in ev_log.items() if not k.startswith("_")}
    print(f"  [Log1p-Count SVD D=256] GPT-2={ev_log['gpt2_wte']['top10']}% OAI={ev_log['openai_3_large']['top10']}% 5-LLM U={ev_log['llm5']['d_proj_256']['unred_mean']['top10']}% R={ev_log['llm5']['d_proj_256']['redacted_mean']['top10']}%", flush=True)
    del C_log, spec_raw, spec_log, C_nw_full, M_nw_full, spec_nw_full
    gc.collect()

    # 4. Matched-Token 199.4M Mixed (2:1 Non-Wiki/WT-103) Direct Apples-to-Apples Comparison + d_proj=192 on 300M!
    print("\n=== MATCHED-TOKEN 199.4M MIXED (33.5% WT-103) DIRECT COMPARISON ===", flush=True)
    stream_300m = build_interleaved_300m_stream(wt_path, nw_path)
    C_mix200, u_mix200 = accumulate_window5_directed(stream_300m[: nw_slice.size], V=V_GPT2, window=5)
    M_mix200, p1_mix200 = build_normalized_shifted_ppmi(C_mix200, u_mix200, shift_k=5.0)
    spec_mix200 = solve_spectral_and_whitened_twins(M_mix200, max_rank=512, seed=42)
    matched_mix200 = {"tokens": int(nw_slice.size), "nnz": int(M_mix200.nnz), "spectral_by_dim": {}}
    for D in [256, 512, 768, 1024]:
        W_D = make_dim_embedding(spec_mix200, D=D, power=0.5)
        ev = eval_word_table(W_D, p1_mix200, D=D, d_llm_list=(192, 256))
        matched_mix200["spectral_by_dim"][str(D)] = {k: v for k, v in ev.items() if not k.startswith("_")}
        print(
            f"  [Mixed 199.4M D={D:4d}] GPT-2={ev['gpt2_wte']['top10']:5.2f}% OAI={ev['openai_3_large']['top10']:5.2f}% "
            f"5-LLM(256) U={ev['llm5']['d_proj_256']['unred_mean']['top1']:5.2f}/{ev['llm5']['d_proj_256']['unred_mean']['top10']:5.2f}% "
            f"R={ev['llm5']['d_proj_256']['redacted_mean']['top1']:5.2f}/{ev['llm5']['d_proj_256']['redacted_mean']['top10']:5.2f}% "
            f"S={ev['llm5']['d_proj_256']['subj_only_mean']['top1']:5.2f}/{ev['llm5']['d_proj_256']['subj_only_mean']['top10']:5.2f}%",
            flush=True,
        )
    del C_mix200, u_mix200, M_mix200, spec_mix200, stream_300m
    gc.collect()

    # 5. Protocol-Matched d_proj=192 Check on the exact 300M Mixed Bundle (answering Opus P1-N12!)
    # AND Zero-LLM Ridge Leak Meter across 300M Mixed, 199.4M Non-Wiki, and E6 v4 Refs (answering Opus P0-D2!)
    print("\n=== ZERO-LLM RIDGE LEAK METER & PROTOCOL-MATCHED d_proj=192 CHECK ===", flush=True)
    sc = np.load(bundle_300m_path, allow_pickle=False)
    v4 = np.load(v4_npz_path, allow_pickle=False)

    d192_check = {}
    for arm_name, Z_arr in [
        ("300M_mixed_spec_D256_unred", sc["Z_spec_300M_D256_unred"]),
        ("300M_mixed_spec_D768_unred", sc["Z_spec_300M_D768_unred"]),
        ("300M_mixed_spec_D256_red", sc["Z_spec_300M_D256_red"]),
        ("300M_mixed_spec_D256_subj", sc["Z_spec_300M_D256_subj"]),
        ("300M_mixed_cc_D512_unred", sc["Z_cc_300M_D512_unred"]),
        ("199.4M_nonwiki_spec_D256_unred", Z_nw_full["spec_D256_u"]),
        ("199.4M_nonwiki_spec_D768_unred", Z_nw_full["spec_D768_u"]),
    ]:
        per_m = {}
        for lname, (Htr, Hte) in llm_H.items():
            per_m[lname] = eval_procrustes_top1_top10(Z_arr[llm_tr_idx], Z_arr[llm_te_idx], Htr, Hte, d_proj=192)
        d192_check[arm_name] = {
            "d_proj": 192,
            "mean_5llm_top1": round(float(np.mean([v["top1"] for v in per_m.values()])), 2),
            "mean_5llm_top10": round(float(np.mean([v["top10"] for v in per_m.values()])), 2),
            "llama3_8b": per_m["llama3_8b"],
            "per_model": per_m,
        }
        print(
            f"  [d_proj=192] {arm_name:<32s}: 5-LLM={d192_check[arm_name]['mean_5llm_top1']:5.2f}/{d192_check[arm_name]['mean_5llm_top10']:5.2f}% "
            f"(Llama={per_m['llama3_8b']['top1']:5.2f}/{per_m['llama3_8b']['top10']:5.2f}%)",
            flush=True,
        )

    y_tr = [items_all[i]["object"].strip().lower() for i in range(n_tr)]
    y_te = [items_all[i]["object"].strip().lower() for i in llm_te_idx]
    y_fr = [items_all[i]["object"].strip().lower() for i in fresh_idx]
    tr_idx_900 = list(range(n_tr))

    # Domain majority baseline on fresh_1775
    dom_maj = {}
    for dom in set(items_all[i]["domain"] for i in tr_idx_900):
        c = Counter(items_all[i]["object"].strip().lower() for i in tr_idx_900 if items_all[i]["domain"] == dom)
        dom_maj[dom] = c.most_common(1)[0][0]
    dom_maj_fr = round(100.0 * float(np.mean([dom_maj.get(items_all[i]["domain"], "") == items_all[i]["object"].strip().lower() for i in fresh_idx])), 2)
    dom_maj_te = round(100.0 * float(np.mean([dom_maj.get(items_all[i]["domain"], "") == items_all[i]["object"].strip().lower() for i in llm_te_idx])), 2)

    leak_meter = {
        "domain_majority_baseline": {"legacy_test_388": dom_maj_te, "fresh_disjoint_1775": dom_maj_fr},
        "arms": {},
    }
    for name, Z_arr in [
        ("E6v4_L0_unred_g10", v4["Z_L0_unred_lohe_g10"]),
        ("E6v4_L3_blind_g20", v4["Z_L3_fc_lohe_g20"]),
        ("E6v4_CTRL_name_3_5gram", v4["Z_CTRL_name_lohe_g10"]),
        ("300M_mixed_D256_unred", sc["Z_spec_300M_D256_unred"]),
        ("300M_mixed_D768_unred", sc["Z_spec_300M_D768_unred"]),
        ("300M_mixed_D256_red", sc["Z_spec_300M_D256_red"]),
        ("300M_mixed_D768_red", sc["Z_spec_300M_D768_red"]),
        ("300M_mixed_D256_subj", sc["Z_spec_300M_D256_subj"]),
        ("199.4M_nonwiki_D256_unred", Z_nw_full["spec_D256_u"]),
        ("199.4M_nonwiki_D768_unred", Z_nw_full["spec_D768_u"]),
        ("199.4M_nonwiki_D256_red", Z_nw_full["spec_D256_r"]),
        ("199.4M_nonwiki_D768_red", Z_nw_full["spec_D768_r"]),
        ("199.4M_nonwiki_D256_subj", Z_nw_full["spec_D256_s"]),
    ]:
        r_te = ridge_leak_meter(Z_arr[tr_idx_900], y_tr, Z_arr[llm_te_idx], y_te, lam=10.0)
        r_fr = ridge_leak_meter(Z_arr[tr_idx_900], y_tr, Z_arr[fresh_idx], y_fr, lam=10.0)
        leak_meter["arms"][name] = {"legacy_test_388": r_te, "fresh_disjoint_1775": r_fr}
        print(f"  [Ridge Leak] {name:<28s}: test388={r_te['top1_all']:5.2f}% | fresh1775={r_fr['top1_all']:5.2f}%", flush=True)

    # Also compute empirical singular energy exponent on the 300M mixed receipt sample
    sc300 = json.loads((REPO_ROOT / "results" / "results_zero_nn_scaling_laws_300m.json").read_text())
    s_300_sample = np.array(sc300["by_scale"]["300M"]["singular_spectrum_sample"], dtype=np.float64)
    ks_300 = np.array([1, 8, 16, 32, 64, 128, 256, 512], dtype=np.float64)
    sl_300, _ = np.polyfit(np.log(ks_300[1:]), np.log(s_300_sample[1:] ** 2), 1)

    final_out = {
        "meta": {
            "description": "Strictly Non-Wiki (0% Wikipedia) 1M->199.4M Confound Ablation, WT-103 Subject Overlap Audit, Zero-LLM Ridge Leak Meter, Raw-Count SVD Baseline & d_proj=192 Protocol-Matched Check",
            "nonwiki_corpus_domains": nw_domains,
            "nonwiki_train_sha256": nw_sha,
            "nonwiki_tokens_total": int(nw_slice.size),
            "wt103_tokens_in_300m_stream": int(wt_slice.size),
            "elapsed_total_s": round(time.perf_counter() - t_start, 1),
        },
        "wt103_vs_nonwiki_overlap_audit": overlap_audit,
        "nonwiki_0pct_wikipedia_by_scale": nonwiki_by_scale,
        "nonwiki_199_4m_controls": nw_controls,
        "matched_199_4m_mixed_33_5pct_wt103": matched_mix200,
        "protocol_matched_d_proj_192_check": d192_check,
        "zero_llm_ridge_leak_meter": leak_meter,
        "mixed_300m_spectrum_sample_energy_exponent_k8_512": round(float(-sl_300), 4),
    }

    out_path = REPO_ROOT / "results" / "results_nonwiki_200m_confound_audit.json"
    out_path.write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    h = sha256_file(out_path)
    print(f"\nALL DONE in {time.perf_counter() - t_start:.1f}s! Wrote {out_path} ({out_path.stat().st_size/1024:.1f} KB, sha256:{h[:12]}..)", flush=True)


if __name__ == "__main__":
    main()
