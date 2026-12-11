#!/usr/bin/env python3
"""
Two-Level Corpus-Scramble Falsification Ablation (50M Strictly 0%-Wikipedia Tokens)
===================================================================================
Directly tests whether Zero-NN Platonic Manifold alignment arises from genuine
relational co-occurrence structure rather than unigram frequency, document length,
or bag-of-words projection artifacts.

Constructs FOUR strictly matched arms on the exact first 50M tokens (whole documents,
EOS=50256 respected so no window crosses document boundaries) of the sealed 0%-Wikipedia
corpus (`clean_nonwiki_corpus_200m_v1.npz`):

  1. `intact`: Exact natural English token order inside each document.
  2. `within_doc_scramble`: Independently permutes tokens strictly inside each real
     document (preserves exact corpus unigrams, exact document lengths, and exact
     document-level topic multisets; destroys local window-5 syntax/proximity).
  3. `global_scramble`: Uniformly permutes ALL non-EOS tokens across the entire 50M
     corpus, keeping EOS at the exact original positions (preserves exact corpus
     unigrams and exact document lengths; destroys ALL local and topical co-occurrence).
  4. `random_unit_sphere`: IID Haar random unit vectors per word (zero corpus
     co-occurrence; isolates the pure Johnson-Lindenstrauss lexical bag-of-words floor
     under SIF pooling + Procrustes).

Evaluates BOTH Analytical Spectral Equilibrium (D=256 and D=768) AND Zero-SVD Directed
Coherence Capital (C_{1/2}, D=256) with exact paired bootstrap 95% CIs and McNemar p-values
across:
  - GPT-2 wte (2,000 held-out single words — zero bag-of-words pooling confound!)
  - OpenAI text-embedding-3-large & Google gemini-embedding-001 (600 held-out sentences)
  - 5 Flagship 7B-9B LLMs (388 held-out E6 v4 entities: Unredacted, Blindfolded,
    AND Entity-Name-Only — zero article bag-of-words!)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.stats import binomtest

sys.modules["torchvision"] = None  # type: ignore[assignment]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = REPO_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from zero_nn import fit_rigid_procrustes
from zero_nn.sparse_coherence_capital import solve_sparse_directed_coherence_capital
from exp_zero_nn_scaling_laws import (
    V_GPT2,
    build_normalized_shifted_ppmi,
    make_dim_embedding,
    norm_rows,
    pool_sif,
    solve_spectral_and_whitened_twins,
)

WAYFARING_CL = pathlib.Path(
    os.environ.get(
        "WAYFARING_CL_ROOT",
        str(REPO_ROOT.parents[1] / "wayfaring" / "06_intelligence" / "coherence_lattice"),
    )
)
E6_CODE_DIR = REPO_ROOT / "experiments" / "zero_nn_platonic_plm"
if str(E6_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(E6_CODE_DIR))
import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0

EOS_ID = 50256
TARGET_TOKENS = 50_000_000


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def accumulate_window5_eos_aware(
    tokens: np.ndarray,
    V: int = V_GPT2,
    window: int = 5,
    chunk_size: int = 10_000_000,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Harmonic-weighted window-5 directed co-occurrence strictly respecting EOS (50256)
    document boundaries so no co-occurrence pair ever spans two different documents.
    """
    valid_all = (tokens >= 0) & (tokens < V) & (tokens != EOS_ID)
    unigram = np.bincount(tokens[valid_all], minlength=V).astype(np.float64)
    total_mat = sp.csr_matrix((V, V), dtype=np.float32)
    n = tokens.size
    for s0_i in range(0, n, chunk_size):
        s1_i = min(n, s0_i + chunk_size)
        seg = tokens[s0_i:s1_i]
        valid = (seg >= 0) & (seg < V) & (seg != EOS_ID)
        doc_id = np.cumsum(seg == EOS_ID, dtype=np.int64)
        for lag in range(1, window + 1):
            if seg.size <= lag:
                continue
            m = valid[:-lag] & valid[lag:] & (doc_id[:-lag] == doc_id[lag:])
            if not np.any(m):
                continue
            a = seg[:-lag][m]
            b = seg[lag:][m]
            w = np.full(a.size, 1.0 / float(lag), dtype=np.float32)
            mat = sp.coo_matrix((w, (a, b)), shape=(V, V), dtype=np.float32).tocsr()
            total_mat = (total_mat + mat).astype(np.float32, copy=False)
    total_mat.sum_duplicates()
    return total_mat.astype(np.float64), unigram


def make_within_doc_scramble(tokens: np.ndarray, seed: int = 42) -> np.ndarray:
    """Permute tokens independently inside every real EOS-delimited document."""
    rng = np.random.default_rng(seed)
    out = tokens.copy()
    eos_pos = np.where(out == EOS_ID)[0]
    start = 0
    for ep in eos_pos:
        if ep - start > 1:
            rng.shuffle(out[start:ep])
        start = int(ep) + 1
    if out.size - start > 1:
        rng.shuffle(out[start:])
    return out


def make_global_scramble(tokens: np.ndarray, seed: int = 42) -> np.ndarray:
    """Permute ALL non-EOS tokens uniformly across the entire corpus, keeping EOS positions fixed."""
    rng = np.random.default_rng(seed)
    out = tokens.copy()
    mask = out != EOS_ID
    non_eos = out[mask]
    rng.shuffle(non_eos)
    out[mask] = non_eos
    return out


def eval_procrustes_with_hits(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    H_tr: np.ndarray,
    H_te: np.ndarray,
    d_proj: int,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Strictly inductive Procrustes eval returning summary metrics plus per-item Top-1 & Top-10 hits."""
    chart = fit_rigid_procrustes(Z_tr, H_tr, d_proj=d_proj)
    Zp = norm_rows(chart.transform_source(Z_te))
    Hp = norm_rows(chart.project_target(H_te))
    S = Zp @ Hp.T
    diag = np.diag(S)
    # Exact rank = number of columns strictly greater than the true diagonal similarity
    ranks = (S > diag[:, None]).sum(axis=1)
    h1 = (ranks < 1).astype(np.int8)
    h10 = (ranks < 10).astype(np.int8)
    res = {
        "top1": round(float(h1.mean() * 100.0), 2),
        "top10": round(float(h10.mean() * 100.0), 2),
        "cos": round(float(diag.mean()), 4),
        "n_test": int(h1.size),
    }
    return res, h1, h10


def paired_contrast(h_a: np.ndarray, h_b: np.ndarray, n_boot: int = 4000, seed: int = 2026) -> Dict:
    """Exact paired McNemar p-value + paired bootstrap 95% CI in percentage points (A - B)."""
    a = h_a.astype(np.int8)
    b = h_b.astype(np.int8)
    diff = float((a.mean() - b.mean()) * 100.0)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    p_mc = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(seed)
    n = a.size
    d_vec = (a - b).astype(np.float64) * 100.0
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d_vec[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "a_pct": round(float(a.mean() * 100.0), 2),
        "b_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(diff, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "n10": n10,
        "n01": n01,
        "p_mcnemar": float(f"{p_mc:.3e}"),
    }


def paired_cluster_contrast_5llm(hits_a: Dict[str, np.ndarray], hits_b: Dict[str, np.ndarray], n_boot: int = 4000, seed: int = 2026) -> Dict:
    """Entity-clustered paired bootstrap 95% CI across all 5 LLMs (clustering on the 388 shared entities)."""
    models = sorted(hits_a.keys())
    A = np.stack([hits_a[m].astype(np.float64) for m in models], axis=0)  # (5, 388)
    B = np.stack([hits_b[m].astype(np.float64) for m in models], axis=0)
    ent_a = A.mean(axis=0) * 100.0
    ent_b = B.mean(axis=0) * 100.0
    d_ent = ent_a - ent_b
    rng = np.random.default_rng(seed)
    n = d_ent.size
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d_ent[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Also compute exact sign test / paired z on entity-level mean differences
    se = float(d_ent.std(ddof=1) / math.sqrt(n))
    return {
        "a_pct": round(float(ent_a.mean()), 2),
        "b_pct": round(float(ent_b.mean()), 2),
        "diff_pp": round(float(d_ent.mean()), 2),
        "se_clustered_pp": round(se, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "n_entities": int(n),
    }


def main() -> None:
    t0 = time.perf_counter()
    cache_lm = pathlib.Path.home() / ".cache" / "living_mind_nonwiki_corpora"
    nw_path = cache_lm / "clean_nonwiki_corpus_200m_v1.npz"
    e6_dir = WAYFARING_CL / "experiments" / "zero_nn_platonic_plm" / "cache"
    emb7_dir = WAYFARING_CL / "standalone" / "platonic_rotation_repo" / "embeddings"

    # 1. Slice exact whole-document prefix <= 50M tokens from strictly 0%-Wikipedia corpus
    raw_nw = np.load(nw_path, allow_pickle=False)["train_tokens"].astype(np.int32, copy=False)
    eos_all = np.where(raw_nw[:TARGET_TOKENS] == EOS_ID)[0]
    cut_end = int(eos_all[-1]) + 1
    toks_intact = raw_nw[:cut_end].copy()
    del raw_nw
    gc.collect()

    n_docs = int(eos_all.size)
    doc_lens = np.diff(np.concatenate([[-1], eos_all])) - 1  # non-EOS token length per doc
    print(f"=== TWO-LEVEL CORPUS-SCRAMBLE ABLATION (0%-Wikipedia, T={toks_intact.size:,} tokens, {n_docs:,} whole docs) ===", flush=True)
    print(f"  Doc length stats: mean={doc_lens.mean():.1f}, median={np.median(doc_lens):.1f}, p10={np.percentile(doc_lens, 10):.0f}, p90={np.percentile(doc_lens, 90):.0f}", flush=True)

    # 2. Load frozen target benchmarks (GPT-2 wte, OpenAI/Gemini/E5/BGE, 5 Flagship 7B-9B LLMs)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    gpt2_m = AutoModel.from_pretrained("gpt2", local_files_only=True)
    W_gpt2 = gpt2_m.wte.weight.detach().numpy().astype(np.float64)
    del gpt2_m

    c_rows = [json.loads(l) for l in (emb7_dir / "corpus.jsonl").read_text().splitlines() if l.strip()]
    c_toks = [tok.encode(r["text"], add_special_tokens=False) for r in c_rows]
    emb_targets = {
        "openai_3_large": np.load(emb7_dir / "openai-text-embedding-3-large.npy").astype(np.float64),
        "gemini_001": np.load(emb7_dir / "gemini-embedding-001.npy").astype(np.float64),
        "e5_large": np.load(emb7_dir / "st__intfloat__e5-large-v2.npy").astype(np.float64),
        "bge_large": np.load(emb7_dir / "st__BAAI__bge-large-en-v1.5.npy").astype(np.float64),
    }
    doms_c = np.array([r["domain"] for r in c_rows])
    rng_s = np.random.default_rng(42)
    s_tr_l, s_te_l = [], []
    for dom in sorted(set(doms_c.tolist())):
        idx = np.where(doms_c == dom)[0]
        p = rng_s.permutation(idx)
        s_tr_l.extend(p[:140].tolist())
        s_te_l.extend(p[140:].tolist())
    s_tr, s_te = np.sort(s_tr_l), np.sort(s_te_l)

    ds = json.loads((e6_dir / "v4_unified_dataset.json").read_text())
    items_all = ds["items"]
    n_tr = ds["n_train"]
    wiki_all = dict(json.loads((e6_dir / "wikipedia_raw.json").read_text()))
    wiki_all.update(json.loads((e6_dir / "v4_fresh_wikipedia_raw.json").read_text()))
    fc_phrases, fc_stems = s0.build_train_only_banlist(items_all[:n_tr], list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    toks_unred, toks_red, toks_subj = [], [], []
    for it in items_all:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        ext = wrec.get("extract") or ""
        cats = (wrec.get("categories") or [])[:15]
        links = (wrec.get("links") or [])[:25]
        toks_unred.append(tok.encode(" ".join([subj, ext] + cats + links), add_special_tokens=False)[:512])
        red_feats = s0.tokenize_wiki_fail_closed(ext, cats, links, subject=subj, ban_phrases=fc_phrases, ban_stems=fc_stems, ban_re=fc_re)
        red_words = [f.split(":", 1)[1] if ":" in f else f for f in red_feats]
        toks_red.append(tok.encode(" ".join(red_words), add_special_tokens=False)[:512])
        toks_subj.append(tok.encode(" " + subj, add_special_tokens=False))

    act = np.load(e6_dir / "e6_canonical_activations.npz", allow_pickle=False)
    id_to_pos = {int(eid): pos for pos, eid in enumerate(act["eval_ids"])}
    e_tr = np.array([i for i, it in enumerate(items_all) if it["v4_split"] == "train" and it["legacy_id"] in id_to_pos])
    e_te = np.array([i for i, it in enumerate(items_all) if it["v4_split"] == "legacy_test" and it["legacy_id"] in id_to_pos])
    llm_tr_pos = np.array([id_to_pos[items_all[i]["legacy_id"]] for i in e_tr])
    llm_te_pos = np.array([id_to_pos[items_all[i]["legacy_id"]] for i in e_te])
    LLM_KEYS = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
    ]
    llm_H = {nm: (act[k][llm_tr_pos].astype(np.float64), act[k][llm_te_pos].astype(np.float64)) for nm, k in LLM_KEYS}

    # 3. Build the 3 corpus token streams + strict invariance assertions
    toks_within = make_within_doc_scramble(toks_intact, seed=42)
    toks_global = make_global_scramble(toks_intact, seed=42)

    # Bit-exact structural preservation checks!
    assert np.array_equal(np.where(toks_intact == EOS_ID)[0], np.where(toks_within == EOS_ID)[0])
    assert np.array_equal(np.where(toks_intact == EOS_ID)[0], np.where(toks_global == EOS_ID)[0])
    uni_ref = np.bincount(toks_intact[toks_intact != EOS_ID], minlength=V_GPT2).astype(np.float64)
    uni_w = np.bincount(toks_within[toks_within != EOS_ID], minlength=V_GPT2).astype(np.float64)
    uni_g = np.bincount(toks_global[toks_global != EOS_ID], minlength=V_GPT2).astype(np.float64)
    assert np.array_equal(uni_ref, uni_w), "Within-doc scramble altered unigram counts!"
    assert np.array_equal(uni_ref, uni_g), "Global scramble altered unigram counts!"
    p1_shared = uni_ref / max(float(uni_ref.sum()), 1.0)
    print("  [Invariance Check PASS] Exact bit-identical unigram counts & EOS doc boundaries across all 3 arms!", flush=True)

    # Lock shared Top-10,000 word split (8,000 train / 2,000 held-out) strictly from shared unigram counts
    top10k = np.argsort(-uni_ref)[:10_000]
    rng_w = np.random.default_rng(777)
    pw = rng_w.permutation(top10k)
    word_tr, word_te = np.sort(pw[:8000]), np.sort(pw[8000:])

    def eval_embedding_matrix(label: str, W_D: np.ndarray, d_emb_max: int = 512) -> Tuple[Dict, Dict]:
        D = W_D.shape[1]
        gpt2_res, g_h1, g_h10 = eval_procrustes_with_hits(
            W_D[word_tr], W_D[word_te], W_gpt2[word_tr], W_gpt2[word_te], d_proj=min(D, 768)
        )
        Z_sent = pool_sif(W_D, p1_shared, c_toks, a_sif=1e-4)
        embs_out = {}
        emb_hits = {}
        for ek, H_e in emb_targets.items():
            er, eh1, eh10 = eval_procrustes_with_hits(Z_sent[s_tr], Z_sent[s_te], H_e[s_tr], H_e[s_te], d_proj=min(D, d_emb_max))
            embs_out[ek] = er
            emb_hits[ek] = (eh1, eh10)

        Z_u = pool_sif(W_D, p1_shared, toks_unred, a_sif=1e-4)
        Z_r = pool_sif(W_D, p1_shared, toks_red, a_sif=1e-4)
        Z_s = pool_sif(W_D, p1_shared, toks_subj, a_sif=1e-4)

        d_llm = min(D, 256)
        llm_per = {"unred": {}, "red": {}, "subj": {}}
        llm_hits = {"unred": ({}, {}), "red": ({}, {}), "subj": ({}, {})}
        for mk, (H_tr, H_te) in llm_H.items():
            for mode_k, Z_m in (("unred", Z_u), ("red", Z_r), ("subj", Z_s)):
                mr, mh1, mh10 = eval_procrustes_with_hits(Z_m[e_tr], Z_m[e_te], H_tr, H_te, d_proj=d_llm)
                llm_per[mode_k][mk] = mr
                llm_hits[mode_k][0][mk] = mh1
                llm_hits[mode_k][1][mk] = mh10

        llm_summary = {}
        for mode_k in ("unred", "red", "subj"):
            llm_summary[mode_k] = {
                "top1": round(float(np.mean([v["top1"] for v in llm_per[mode_k].values()])), 2),
                "top10": round(float(np.mean([v["top10"] for v in llm_per[mode_k].values()])), 2),
                "cos": round(float(np.mean([v["cos"] for v in llm_per[mode_k].values()])), 4),
                "per_model": llm_per[mode_k],
            }

        print(
            f"  [{label:28s} D={D:3d}] GPT2={gpt2_res['top1']:5.2f}/{gpt2_res['top10']:5.2f}% | "
            f"OAI={embs_out['openai_3_large']['top1']:5.2f}/{embs_out['openai_3_large']['top10']:5.2f}% | "
            f"5LLM U={llm_summary['unred']['top1']:5.2f}/{llm_summary['unred']['top10']:5.2f}% | "
            f"Bld={llm_summary['red']['top1']:5.2f}/{llm_summary['red']['top10']:5.2f}% | "
            f"Subj={llm_summary['subj']['top1']:5.2f}/{llm_summary['subj']['top10']:5.2f}%",
            flush=True,
        )
        rec = {"D": D, "gpt2_wte": gpt2_res, "embedders": embs_out, "llm5_d256": llm_summary}
        hits = {"gpt2": (g_h1, g_h10), "emb": emb_hits, "llm5": llm_hits}
        return rec, hits

    results = {
        "meta": {
            "description": "Two-Level Corpus-Scramble Falsification Ablation (Intact vs. Within-Doc Scramble vs. Global Corpus Scramble vs. Random Unit-Sphere BoW Floor)",
            "corpus": "clean_nonwiki_corpus_200m_v1.npz (strictly 0% Wikipedia)",
            "tokens_total": int(toks_intact.size),
            "tokens_non_eos": int(uni_ref.sum()),
            "n_docs": n_docs,
            "doc_len_mean": round(float(doc_lens.mean()), 2),
            "doc_len_median": round(float(np.median(doc_lens)), 1),
            "window": 5,
            "shift_k": 5.0,
            "seed": 42,
            "invariance_verified": {
                "unigram_exact_match": True,
                "doc_boundaries_exact_match": True,
            },
        },
        "arms": {},
        "paired_contrasts": {},
    }

    stored_hits: Dict[str, Dict] = {}

    corpus_arms = [
        ("intact", toks_intact),
        ("within_doc_scramble", toks_within),
        ("global_scramble", toks_global),
    ]

    for arm_name, arm_toks in corpus_arms:
        ta = time.perf_counter()
        print(f"\n--- Building arm '{arm_name}' ---", flush=True)
        C_dir, uni = accumulate_window5_eos_aware(arm_toks, V=V_GPT2, window=5)
        raw_nnz = int(C_dir.nnz)
        M_ppmi, _ = build_normalized_shifted_ppmi(C_dir, uni, shift_k=5.0)
        del C_dir
        gc.collect()
        ppmi_nnz = int(M_ppmi.nnz)
        active_v = int((np.asarray(M_ppmi.sum(axis=1)).ravel() > 0).sum())
        mean_ppmi_val = float(M_ppmi.data.mean()) if ppmi_nnz > 0 else 0.0
        print(f"  [PPMI {arm_name}] raw_nnz={raw_nnz:,} -> pos_ppmi_nnz={ppmi_nnz:,} ({100.0*ppmi_nnz/max(raw_nnz,1):.1f}% kept), active_vocab={active_v:,}, mean_val={mean_ppmi_val:.3f}", flush=True)

        # Solve Spectral Equilibrium up to D=768 (rank=384)
        spec = solve_spectral_and_whitened_twins(M_ppmi, max_rank=384, seed=42)
        arm_rec = {
            "operator_stats": {
                "raw_cooc_nnz": raw_nnz,
                "shifted_ppmi_nnz": ppmi_nnz,
                "ppmi_survival_pct": round(100.0 * ppmi_nnz / max(raw_nnz, 1), 2),
                "active_vocab": active_v,
                "mean_ppmi_edge": round(mean_ppmi_val, 4),
                "s_top1": round(float(spec["s"][0]), 4),
                "s_top10": round(float(spec["s"][9]), 4),
                "s_top128": round(float(spec["s"][127]), 4),
                "s_top384": round(float(spec["s"][383]), 4),
                "spectral_pr": round(float(spec["pr_spec"]), 2),
            },
            "spectral": {},
            "cc_zero_svd_d256": {},
        }

        for D in (256, 768):
            W_D = make_dim_embedding(spec, D=D, power=0.5)
            rec_d, hits_d = eval_embedding_matrix(f"{arm_name} spec", W_D)
            arm_rec["spectral"][str(D)] = rec_d
            stored_hits[f"{arm_name}_spec_D{D}"] = hits_d

        # Solve Zero-SVD Directed Coherence Capital (C_{1/2}, D=256)
        tcc = time.perf_counter()
        Z_cc, bath_cc = solve_sparse_directed_coherence_capital(
            M_ppmi, dim=256, p=0.5, steps=55, inner_steps=2, seed=42, degree_norm=False, dtype=np.float32
        )
        cc_rec, cc_hits = eval_embedding_matrix(f"{arm_name} CC", Z_cc.astype(np.float64))
        cc_rec["solve_s"] = round(time.perf_counter() - tcc, 2)
        cc_rec["pr_jw"] = round(float(bath_cc.pr_jw), 2)
        cc_rec["monotone_legal"] = bool(bath_cc.monotone_legal)
        arm_rec["cc_zero_svd_d256"] = cc_rec
        stored_hits[f"{arm_name}_cc_D256"] = cc_hits

        arm_rec["elapsed_s"] = round(time.perf_counter() - ta, 2)
        results["arms"][arm_name] = arm_rec
        del M_ppmi, spec, Z_cc
        gc.collect()

    # 4. Arm 4: IID Random Unit-Sphere Word Vectors (Zero corpus co-occurrence — pure JL BoW floor!)
    print("\n--- Building arm 'random_unit_sphere' (pure JL BoW floor, zero co-occurrence) ---", flush=True)
    rng_r = np.random.default_rng(42)
    rand_rec = {"spectral": {}}
    for D in (256, 768):
        W_rand = norm_rows(rng_r.standard_normal((V_GPT2, D)))
        rec_r, hits_r = eval_embedding_matrix("random_unit_sphere", W_rand)
        rand_rec["spectral"][str(D)] = rec_r
        stored_hits[f"random_unit_sphere_spec_D{D}"] = hits_r
    results["arms"]["random_unit_sphere"] = rand_rec

    # 5. Compute exact paired contrasts across all key comparisons at D=768 (spectral) and D=256 (CC)
    pairs_to_test = [
        ("intact_vs_global_spec768", "intact_spec_D768", "global_scramble_spec_D768"),
        ("intact_vs_withindoc_spec768", "intact_spec_D768", "within_doc_scramble_spec_D768"),
        ("withindoc_vs_global_spec768", "within_doc_scramble_spec_D768", "global_scramble_spec_D768"),
        ("global_vs_random_spec768", "global_scramble_spec_D768", "random_unit_sphere_spec_D768"),
        ("intact_vs_global_cc256", "intact_cc_D256", "global_scramble_cc_D256"),
        ("intact_vs_withindoc_cc256", "intact_cc_D256", "within_doc_scramble_cc_D256"),
    ]
    for cname, ka, kb in pairs_to_test:
        ha, hb = stored_hits[ka], stored_hits[kb]
        results["paired_contrasts"][cname] = {
            "gpt2_top1": paired_contrast(ha["gpt2"][0], hb["gpt2"][0]),
            "gpt2_top10": paired_contrast(ha["gpt2"][1], hb["gpt2"][1]),
            "openai_top1": paired_contrast(ha["emb"]["openai_3_large"][0], hb["emb"]["openai_3_large"][0]),
            "openai_top10": paired_contrast(ha["emb"]["openai_3_large"][1], hb["emb"]["openai_3_large"][1]),
            "llm5_unred_top1": paired_cluster_contrast_5llm(ha["llm5"]["unred"][0], hb["llm5"]["unred"][0]),
            "llm5_unred_top10": paired_cluster_contrast_5llm(ha["llm5"]["unred"][1], hb["llm5"]["unred"][1]),
            "llm5_red_top1": paired_cluster_contrast_5llm(ha["llm5"]["red"][0], hb["llm5"]["red"][0]),
            "llm5_red_top10": paired_cluster_contrast_5llm(ha["llm5"]["red"][1], hb["llm5"]["red"][1]),
            "llm5_subj_top1": paired_cluster_contrast_5llm(ha["llm5"]["subj"][0], hb["llm5"]["subj"][0]),
            "llm5_subj_top10": paired_cluster_contrast_5llm(ha["llm5"]["subj"][1], hb["llm5"]["subj"][1]),
        }

    results["elapsed_total_s"] = round(time.perf_counter() - t0, 2)
    out_json = REPO_ROOT / "results" / "results_corpus_scramble_ablation_50m.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== CORPUS-SCRAMBLE ABLATION COMPLETE in {results['elapsed_total_s']}s ===", flush=True)
    print(f"  Receipt: {out_json} (sha256={sha256_file(out_json)[:16]})", flush=True)


if __name__ == "__main__":
    main()
