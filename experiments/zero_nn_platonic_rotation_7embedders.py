#!/usr/bin/env python3
"""
Zero-NN Coherence Capital Platonic Manifold <-> 7 Pretrained Text Embedders
(Closing the circle with May 2026's 'The Platonic Rotation' & 'Platonic Centroid').

Tests TWO independent pure-physics (Zero-NN, Zero-eigh, Zero-gamma) regimes against
the 7 cached embedders from the 2,000-sentence, 10-domain Platonic Rotation corpus
(OpenAI text-embedding-3-large, Google gemini-embedding-001, BGE-small/base/large,
E5-large-v2, MPNet-base-v2) AND their equal-weighted 7-encoder spherical Platonic
Centroid (anchored on OpenAI text-embedding-3-large, refit strictly on train/LODO folds):

  Regime A (Inductive Corpus Coherence Capital):
    Train-only TF-IDF coupling on 1,400 train sentences -> solve_coherence_capital_lohe
    (p=0.5, D=128) -> settle 600 unseen test sentences via frozen-bath physical settling
    (insert_online_coherence_capital, 0.0 anchor drift). Also contrasts frozen-key R_0
    physical settling vs. recomputed eigh frame collapse directly against OpenAI & Gemini.

  Regime B (Cross-Corpus WikiText-103 50,257-Word Zero-NN Atlas — Zero Corpus TF-IDF):
    Uses the pre-built 50,257-word WikiText-103 Coherence Capital atlas
    (cc_dirjw_p05_80st_s911.npz, built strictly from Wikipedia with zero neural networks,
    zero SVD, and zero access to corpus.jsonl). Composes each sentence by simple mean
    pooling of its pure-physics Wikipedia word coordinates, then rotates directly into
    all 7 neural embedders via a single closed-form orthogonal Procrustes key R in O(D).

Rigorous generalization controls (both regimes):
  1. Global 600-sentence held-out retrieval (Top-1, Top-5, Top-10, Domain@1, cos, CKA)
  2. Within-domain fine-grained retrieval (exact sentence out of 60 same-domain unseen
     sentences — rules out coarse topic clustering)
  3. Leave-One-Domain-Out (LODO) transfer across all 10 semantic domains (holds out an
     entire unseen domain from Procrustes fitting; tests out-of-domain Top-1/Top-10)
  4. Within-family scaling (BGE-small -> BGE-base -> BGE-large) toward Zero-NN coordinates
  5. Haar random orthogonal rotation null (50 draws)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import (
    fit_rigid_procrustes,
    insert_online_coherence_capital,
    solve_coherence_capital_lohe,
)


EMBEDDER_SPECS = [
    ("openai_3_large", "OpenAI text-embedding-3-large", "openai-text-embedding-3-large.npy"),
    ("gemini_001", "Google gemini-embedding-001", "gemini-embedding-001.npy"),
    ("bge_large", "BGE-large-en-v1.5", "st__BAAI__bge-large-en-v1.5.npy"),
    ("e5_large", "E5-large-v2", "st__intfloat__e5-large-v2.npy"),
    ("bge_base", "BGE-base-en-v1.5", "st__BAAI__bge-base-en-v1.5.npy"),
    ("bge_small", "BGE-small-en-v1.5", "st__BAAI__bge-small-en-v1.5.npy"),
    ("mpnet_base", "MPNet-base-v2", "st__sentence-transformers__all-mpnet-base-v2.npy"),
]


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.linalg.norm(Xc.T @ Yc, "fro") ** 2)
    hsic_xx = float(np.linalg.norm(Xc.T @ Xc, "fro") ** 2)
    hsic_yy = float(np.linalg.norm(Yc.T @ Yc, "fro") ** 2)
    return hsic_xy / max(np.sqrt(hsic_xx * hsic_yy), 1e-12)


def normalize_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def eval_procrustes_alignment(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    H_tr: np.ndarray,
    H_te: np.ndarray,
    te_domains: List[str],
    d_proj: int,
) -> Dict[str, float]:
    mu_h = H_tr.mean(axis=0, keepdims=True)
    H_tr_n = normalize_rows(H_tr - mu_h)
    H_te_n = normalize_rows(H_te - mu_h)

    chart = fit_rigid_procrustes(Z_tr, H_tr_n, d_proj=d_proj)
    ortho_err = float(np.linalg.norm(chart.R.T @ chart.R - np.eye(d_proj)))
    Z_te_rot = chart.transform_source(Z_te)
    H_te_proj = chart.project_target(H_te_n)

    S = Z_te_rot @ H_te_proj.T
    n_te = S.shape[0]
    ranks = np.argsort(-S, axis=1)
    top1 = float(np.mean([i == ranks[i, 0] for i in range(n_te)]) * 100.0)
    top5 = float(np.mean([i in ranks[i, :5] for i in range(n_te)]) * 100.0)
    top10 = float(np.mean([i in ranks[i, :10] for i in range(n_te)]) * 100.0)
    dom1 = float(np.mean([te_domains[i] == te_domains[ranks[i, 0]] for i in range(n_te)]) * 100.0)
    mean_cos = float(np.mean(np.diag(S)))
    cka = linear_cka(Z_te_rot, H_te_proj)

    # Within-domain fine-grained retrieval (exact sentence among same-domain held-out items)
    dom_set = sorted(set(te_domains))
    wd_t1, wd_t5, wd_t10 = [], [], []
    for d in dom_set:
        idx = [i for i, dom in enumerate(te_domains) if dom == d]
        if len(idx) < 2:
            continue
        Sd = S[np.ix_(idx, idx)]
        rd = np.argsort(-Sd, axis=1)
        m = len(idx)
        wd_t1.extend([k == rd[k, 0] for k in range(m)])
        wd_t5.extend([k in rd[k, :5] for k in range(m)])
        wd_t10.extend([k in rd[k, :10] for k in range(m)])

    return {
        "top1": round(top1, 2),
        "top5": round(top5, 2),
        "top10": round(top10, 2),
        "domain_top1": round(dom1, 2),
        "within_domain_top1": round(float(np.mean(wd_t1) * 100.0), 2),
        "within_domain_top5": round(float(np.mean(wd_t5) * 100.0), 2),
        "within_domain_top10": round(float(np.mean(wd_t10) * 100.0), 2),
        "mean_cos": round(mean_cos, 4),
        "linear_cka": round(cka, 4),
        "ortho_err": float(f"{ortho_err:.3e}"),
    }


def eval_lodo(
    Z_all: np.ndarray,
    H_all: Optional[np.ndarray],
    domains: List[str],
    d_proj: int,
    embs_for_centroid: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    """Leave-One-Domain-Out: hold out an ENTIRE semantic domain (200 sentences) from Procrustes
    (and refit the 7-encoder Platonic Centroid strictly on the 9 training domains when evaluating it)."""
    dom_list = sorted(set(domains))
    t1s, t5s, t10s, cosines = [], [], [], []
    for held_dom in dom_list:
        tr = np.array([i for i, d in enumerate(domains) if d != held_dom])
        te = np.array([i for i, d in enumerate(domains) if d == held_dom])
        if embs_for_centroid is not None:
            H_fold = build_platonic_centroid(embs_for_centroid, tr, d_chart=d_proj)
        else:
            assert H_all is not None
            H_fold = H_all
        mu_h = H_fold[tr].mean(axis=0, keepdims=True)
        H_tr_n = normalize_rows(H_fold[tr] - mu_h)
        H_te_n = normalize_rows(H_fold[te] - mu_h)
        chart = fit_rigid_procrustes(Z_all[tr], H_tr_n, d_proj=d_proj)
        Z_rot = chart.transform_source(Z_all[te])
        H_proj = chart.project_target(H_te_n)
        S = Z_rot @ H_proj.T
        m = S.shape[0]
        rk = np.argsort(-S, axis=1)
        t1s.append(float(np.mean([i == rk[i, 0] for i in range(m)]) * 100.0))
        t5s.append(float(np.mean([i in rk[i, :5] for i in range(m)]) * 100.0))
        t10s.append(float(np.mean([i in rk[i, :10] for i in range(m)]) * 100.0))
        cosines.append(float(np.mean(np.diag(S))))
    return {
        "lodo_mean_top1": round(float(np.mean(t1s)), 2),
        "lodo_min_top1": round(float(np.min(t1s)), 2),
        "lodo_max_top1": round(float(np.max(t1s)), 2),
        "lodo_mean_top5": round(float(np.mean(t5s)), 2),
        "lodo_mean_top10": round(float(np.mean(t10s)), 2),
        "lodo_mean_cos": round(float(np.mean(cosines)), 4),
    }


def build_platonic_centroid(
    embs: Dict[str, np.ndarray],
    tr_idx: np.ndarray,
    d_chart: int = 128,
) -> np.ndarray:
    """Project all 7 embedders into one Procrustes chart anchored on OpenAI-3-large (fit on train) and average."""
    ref_raw = embs["openai_3_large"]
    mu_ref = ref_raw[tr_idx].mean(axis=0, keepdims=True)
    ref_n = normalize_rows(ref_raw - mu_ref)
    # PCA basis on train of reference
    _, _, Vt = np.linalg.svd(ref_n[tr_idx], full_matrices=False)
    B = Vt[:d_chart].T
    ref_chart = normalize_rows(ref_n @ B)

    aligned = [ref_chart]
    for key, _, _ in EMBEDDER_SPECS[1:]:
        raw = embs[key]
        mu = raw[tr_idx].mean(axis=0, keepdims=True)
        hn = normalize_rows(raw - mu)
        ch = fit_rigid_procrustes(hn[tr_idx], ref_chart[tr_idx], d_proj=d_chart)
        # align source (hn) into ref_chart
        proj_all = ch.transform_source(hn)
        aligned.append(normalize_rows(proj_all))
    centroid = np.mean(np.stack(aligned, axis=0), axis=0)
    return normalize_rows(centroid)


def build_train_only_tfidf_coupling(
    texts: List[str],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly train-only vocabulary + IDF TF-IDF cosine coupling (zero leakage from test)."""
    tok_re = re.compile(r"[a-z0-9]+")
    docs = [tok_re.findall(t.lower()) for t in texts]
    vocab: Dict[str, int] = {}
    for i in tr_idx:
        for w in docs[i]:
            if len(w) >= 2 and w not in vocab:
                vocab[w] = len(vocab)
    V = len(vocab)
    N = len(texts)

    # Sparse-style dense matrix (2000 x ~5500 is tiny, ~88 MB)
    tf = np.zeros((N, V), dtype=np.float64)
    for i, d in enumerate(docs):
        for w in d:
            j = vocab.get(w)
            if j is not None:
                tf[i, j] += 1.0
    # Sublinear TF + strictly train-only IDF
    tf = np.log1p(tf)
    df_tr = (tf[tr_idx] > 0).sum(axis=0)
    idf = np.log((len(tr_idx) + 1.0) / (df_tr + 1.0)) + 1.0
    X = normalize_rows(tf * idf[None, :])

    # Symmetric normalized coupling on train
    W_tr = np.maximum(X[tr_idx] @ X[tr_idx].T, 0.0)
    np.fill_diagonal(W_tr, 0.0)
    d_tr = np.maximum(W_tr.sum(axis=1), 1e-12)
    inv_sqrt_tr = 1.0 / np.sqrt(d_tr)
    K_tr = (W_tr * inv_sqrt_tr[:, None]) * inv_sqrt_tr[None, :]
    K_tr = 0.5 * (K_tr + K_tr.T)

    # Cross coupling test -> train using train degrees
    W_cross = np.maximum(X[te_idx] @ X[tr_idx].T, 0.0)
    d_te = np.maximum(W_cross.sum(axis=1), 1e-12)
    K_cross = (W_cross / np.sqrt(d_te)[:, None]) * inv_sqrt_tr[None, :]

    # Full normalized K (used ONLY for the recomputed-eigh collapse demonstration)
    W_full = np.maximum(X @ X.T, 0.0)
    np.fill_diagonal(W_full, 0.0)
    inv_sqrt_f = 1.0 / np.sqrt(np.maximum(W_full.sum(axis=1), 1e-12))
    K_full = (W_full * inv_sqrt_f[:, None]) * inv_sqrt_f[None, :]
    K_full = 0.5 * (K_full + K_full.T)
    return K_tr, K_cross, K_full


def compose_wikitext50k_sentences(
    texts: List[str],
    atlas_path: pathlib.Path,
    tokenizer_path: pathlib.Path,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compose corpus.jsonl sentences strictly from the WikiText-103 50,257-word Zero-NN Coherence Capital atlas."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    npz = np.load(atlas_path)
    Z_vocab = npz["Z_concat"].astype(np.float64)  # (50257, 256), unit-norm rows

    # Zero corpus statistics: unweighted mean of WikiText-103 Coherence Capital token coordinates
    # across all GPT-2 BPE tokens in each sentence (the 50K WT-103 atlas has 45,529 active
    # training tokens and 4,728 inactive rows retaining unit-sphere initialization).
    Z_sent = np.zeros((len(texts), Z_vocab.shape[1]), dtype=np.float64)
    in_vocab_toks, total_toks = 0, 0
    for i, text in enumerate(texts):
        ids = tok.encode(text).ids
        valid = [tid for tid in ids if tid < Z_vocab.shape[0]]
        total_toks += len(ids)
        in_vocab_toks += len(valid)
        if valid:
            Z_sent[i] = Z_vocab[valid].mean(axis=0)
    Z_sent = normalize_rows(Z_sent)
    meta = {
        "atlas_vocab_size": int(Z_vocab.shape[0]),
        "atlas_dim": int(Z_vocab.shape[1]),
        "atlas_wt103_active_tokens_from_receipt": 45529,
        "atlas_gamma_self": float(npz["gamma_self"]),
        "atlas_pr_jw": float(npz["pr_jw"]),
        "atlas_monotone_legal": bool(npz["monotone_legal"]),
        "gpt2_vocab_lookup_pct": round(100.0 * in_vocab_toks / max(total_toks, 1), 2),
    }
    return Z_sent, meta


def make_figure(
    results: Dict,
    Z_te_rot_oai: np.ndarray,
    H_te_proj_oai: np.ndarray,
    te_domains: List[str],
    fig_path: pathlib.Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)

    # Panel A: 7-Embedder + Platonic Centroid Bar Chart (Regime A Inductive + Regime B Cross-Corpus WT-103)
    keys = ["platonic_centroid", "openai_3_large", "gemini_001", "bge_large", "e5_large", "bge_base", "bge_small", "mpnet_base"]
    labels = ["Platonic\nCentroid", "OpenAI\n3-large", "Gemini\n001", "BGE\nlarge", "E5\nlarge", "BGE\nbase", "BGE\nsmall", "MPNet\nbase"]
    regA_t10 = [results["regime_a_inductive_cc"]["embedders"][k]["top10"] for k in keys]
    regB_t10 = [results["regime_b_cross_corpus_wt103"]["embedders"][k]["top10"] for k in keys]
    regA_t1 = [results["regime_a_inductive_cc"]["embedders"][k]["top1"] for k in keys]
    regB_t1 = [results["regime_b_cross_corpus_wt103"]["embedders"][k]["top1"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    axes[0].bar(x - w/2, regA_t10, w, color="#2563eb", alpha=0.88, label="Zero-NN CC Inductive (Top-10)")
    axes[0].bar(x + w/2, regB_t10, w, color="#059669", alpha=0.88, label="Cross-Corpus WT-103 50K Atlas (Top-10)")
    axes[0].plot(x - w/2, regA_t1, "o-", color="#1e3a8a", ms=4, lw=1.3, label="Zero-NN CC Inductive (Top-1)")
    axes[0].plot(x + w/2, regB_t1, "s--", color="#065f46", ms=4, lw=1.3, label="WT-103 50K Atlas (Top-1)")
    axes[0].axhline(results["haar_null_openai"]["top10"], color="#dc2626", ls=":", lw=1.3, label=f"Haar Null T10 ({results['haar_null_openai']['top10']:.1f}%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Held-Out Retrieval on 600 Unseen Sentences (%)")
    axes[0].set_title("A. Zero-NN Platonic Coordinates -> 7 Pretrained Embedders")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=6.8, loc="lower left")

    # Panel B: 2D PCA Joint Overlay (600 Unseen Sentences: OpenAI-3-large vs Rotated Zero-NN CC)
    mu = H_te_proj_oai.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(H_te_proj_oai - mu, full_matrices=False)
    B2 = Vt[:2].T
    H2 = (H_te_proj_oai - mu) @ B2
    Z2 = (Z_te_rot_oai - mu) @ B2
    dom_nice = {
        "astronomy": "Astronomy",
        "compilers": "Compilers",
        "cryptography": "Crypto",
        "mathematics": "Math",
        "molecular_biology": "Mol. Bio",
        "neuroscience": "Neurosci",
        "nlp": "NLP",
        "optics": "Optics",
        "statistics": "Statistics",
        "thermodynamics": "Thermo",
    }
    doms = sorted(set(te_domains))
    cmap = plt.get_cmap("tab10")
    for di, dom in enumerate(doms):
        mask = np.array([d == dom for d in te_domains])
        col = cmap(di)
        lbl = dom_nice.get(dom, dom[:7].title())
        axes[1].scatter(H2[mask, 0], H2[mask, 1], color=col, s=16, alpha=0.72, marker="o", label=lbl)
        axes[1].scatter(Z2[mask, 0], Z2[mask, 1], color=col, s=14, alpha=0.65, marker="x", lw=0.9)
    axes[1].set_title("B. Shared Chart: OpenAI-3-large (o) vs Rotated Zero-NN (x)")
    axes[1].set_xlabel("PC 1 (600 unseen sentences, 10 domains)")
    axes[1].set_ylabel("PC 2")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=6.5, ncol=2, loc="best", framealpha=0.88)

    # Panel C: Generalization & Frozen-Key Stress Tests (Within-Domain, LODO, Frozen-Key vs eigh)
    fk = results["frozen_key_vs_eigh_openai"]
    oai_a = results["regime_a_inductive_cc"]["embedders"]["openai_3_large"]
    oai_b = results["regime_b_cross_corpus_wt103"]["embedders"]["openai_3_large"]
    lodo_b = results["regime_b_cross_corpus_wt103"]["lodo"]["openai_3_large"]

    bars_lbl = [
        "Global T10\n(Inductive)",
        "Global T10\n(WT-103 50K)",
        "Within-Dom\n(WT-103)",
        "LODO T10\n(WT-103)",
        f"Frozen R0\n({fk['frozen_bath_ms_per_sentence']:.2f} ms)",
        "Frozen R0\nRecomp. eigh",
    ]
    bars_val = [
        oai_a["top10"],
        oai_b["top10"],
        oai_b["within_domain_top10"],
        lodo_b["lodo_mean_top10"],
        fk["frozen_bath_top10"],
        fk["recomputed_eigh_top10"],
    ]
    bars_col = ["#2563eb", "#059669", "#0d9488", "#7c3aed", "#16a34a", "#dc2626"]
    xb = np.arange(len(bars_lbl))
    rects = axes[2].bar(xb, bars_val, 0.62, color=bars_col, alpha=0.9)
    for r in rects:
        axes[2].text(r.get_x() + r.get_width()/2, r.get_height() + 1.6, f"{r.get_height():.1f}%",
                     ha="center", fontsize=7.8, fontweight="bold")
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(bars_lbl, fontsize=7.0)
    axes[2].set_ylim(0, 110)
    axes[2].set_ylabel("Held-Out Top-10 Into OpenAI-3-large (%)")
    axes[2].set_title("C. Anti-Shortcut & Frozen-Key Stress Tests (OpenAI-3-large)")
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings-dir",
        type=pathlib.Path,
        default=pathlib.Path(
            os.environ.get(
                "PLATONIC_ROTATION_EMBEDDINGS_DIR",
                str(REPO_ROOT / "data" / "platonic_rotation_embeddings"),
            )
        ),
        help="Path to the May 2026 Platonic Rotation embeddings/ directory (from project-89/platonic_rotation).",
    )
    parser.add_argument(
        "--atlas-npz",
        type=pathlib.Path,
        default=REPO_ROOT / "experiments" / "exp_next_15_multimodel_harvesting" / "cache" / "cc_dirjw_p05_80st_s911.npz",
    )
    parser.add_argument(
        "--tokenizer-json",
        type=pathlib.Path,
        default=REPO_ROOT / "experiments" / "exp_next_15_multimodel_harvesting" / "cache" / "gpt2_tokenizer.json",
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=REPO_ROOT / "results" / "results_zero_nn_platonic_rotation_7embedders.json",
    )
    parser.add_argument(
        "--out-fig",
        type=pathlib.Path,
        default=REPO_ROOT / "papers" / "the_platonic_manifold" / "figures" / "fig7_zero_nn_7embedders_rotation.png",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    # 1. Load May 2026 2,000-sentence corpus & all 7 cached embedders
    rows = [json.loads(line) for line in (args.embeddings_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r["text"] for r in rows]
    domains = [r["domain"] for r in rows]
    N = len(texts)
    assert N == 2000

    embs: Dict[str, np.ndarray] = {}
    for key, _, fname in EMBEDDER_SPECS:
        arr = np.load(args.embeddings_dir / fname).astype(np.float64)
        assert arr.shape[0] == N, (key, arr.shape)
        embs[key] = arr

    # Stratified 70/30 split (1,400 train / 600 unseen test = 60 per domain)
    rng = np.random.default_rng(42)
    tr_list, te_list = [], []
    for dom in sorted(set(domains)):
        d_idx = np.array([i for i, d in enumerate(domains) if d == dom])
        perm = rng.permutation(d_idx)
        tr_list.extend(perm[:140].tolist())
        te_list.extend(perm[140:].tolist())
    tr_idx = np.array(sorted(tr_list))
    te_idx = np.array(sorted(te_list))
    te_domains = [domains[i] for i in te_idx]
    assert len(tr_idx) == 1400 and len(te_idx) == 600

    # Add 7-encoder Platonic Centroid (fitted strictly on train)
    embs["platonic_centroid"] = build_platonic_centroid(embs, tr_idx, d_chart=128)

    # =========================================================================
    # REGIME A: Inductive Zero-NN Coherence Capital (train-only TF-IDF, D=128)
    # =========================================================================
    K_tr, K_cross, K_full = build_train_only_tfidf_coupling(texts, tr_idx, te_idx)
    t0 = time.perf_counter()
    Z_tr_a, bath_a = solve_coherence_capital_lohe(K_tr, dim=128, p=0.5, steps=300, seed=42)
    t_solve_a = time.perf_counter() - t0
    Z_tr_snap = Z_tr_a.copy()

    t1 = time.perf_counter()
    Z_te_a = insert_online_coherence_capital(K_cross, bath_a, query_steps=40)
    ms_per_sent_a = (time.perf_counter() - t1) * 1000.0 / len(te_idx)
    anchor_drift_a = float(np.max(np.abs(bath_a.Z_anchors - Z_tr_snap)))
    assert anchor_drift_a == 0.0

    regA_res: Dict[str, Dict[str, float]] = {}
    for key in ["platonic_centroid"] + [s[0] for s in EMBEDDER_SPECS]:
        regA_res[key] = eval_procrustes_alignment(
            Z_tr_a, Z_te_a, embs[key][tr_idx], embs[key][te_idx], te_domains, d_proj=128
        )

    # Save aligned OpenAI coords for Hero Figure Panel B
    mu_oai = embs["openai_3_large"][tr_idx].mean(axis=0, keepdims=True)
    ch_oai = fit_rigid_procrustes(Z_tr_a, normalize_rows(embs["openai_3_large"][tr_idx] - mu_oai), d_proj=128)
    Z_te_rot_oai = ch_oai.transform_source(Z_te_a)
    H_te_proj_oai = ch_oai.project_target(normalize_rows(embs["openai_3_large"][te_idx] - mu_oai))

    # Frozen-key R_0 settling vs recomputed dense eigh directly into OpenAI-3-large & Gemini-001
    ev0, U0 = np.linalg.eigh(K_tr)
    ord0 = np.argsort(ev0)[::-1][:128]
    Z_tr_eigh = U0[:, ord0] * np.sqrt(np.maximum(ev0[ord0], 0.0))[None, :]
    s0 = np.sign(Z_tr_eigh[0]); s0[s0 == 0] = 1.0; Z_tr_eigh *= s0[None, :]
    Z_tr_eigh = normalize_rows(Z_tr_eigh)

    t_e0 = time.perf_counter()
    evf, Uf = np.linalg.eigh(K_full)
    ordf = np.argsort(evf)[::-1][:128]
    Z_full_eigh = Uf[:, ordf] * np.sqrt(np.maximum(evf[ordf], 0.0))[None, :]
    sf = np.sign(Z_full_eigh[tr_idx[0]]); sf[sf == 0] = 1.0; Z_full_eigh *= sf[None, :]
    Z_full_eigh = normalize_rows(Z_full_eigh)
    ms_eigh_full = (time.perf_counter() - t_e0) * 1000.0
    frame_cos_eigh = float(np.mean(np.sum(Z_tr_eigh * Z_full_eigh[tr_idx], axis=1)))

    ch_eigh_oai = fit_rigid_procrustes(Z_tr_eigh, normalize_rows(embs["openai_3_large"][tr_idx] - mu_oai), d_proj=128)
    S_eigh_oai = ch_eigh_oai.transform_source(Z_full_eigh[te_idx]) @ ch_eigh_oai.project_target(normalize_rows(embs["openai_3_large"][te_idx] - mu_oai)).T
    rk_eo = np.argsort(-S_eigh_oai, axis=1)
    eigh_oai_t1 = float(np.mean([i == rk_eo[i, 0] for i in range(len(te_idx))]) * 100.0)
    eigh_oai_t10 = float(np.mean([i in rk_eo[i, :10] for i in range(len(te_idx))]) * 100.0)
    eigh_oai_cos = float(np.mean(np.diag(S_eigh_oai)))

    # Haar random orthogonal null vs OpenAI-3-large (50 draws, Regime A)
    rng_null = np.random.default_rng(99)
    n_t1, n_t10, n_cos = [], [], []
    for _ in range(50):
        Q, _ = np.linalg.qr(rng_null.standard_normal((128, 128)))
        Sr = (Z_te_a @ Q) @ H_te_proj_oai.T
        rr = np.argsort(-Sr, axis=1)
        n_t1.append(np.mean([i == rr[i, 0] for i in range(len(te_idx))]) * 100.0)
        n_t10.append(np.mean([i in rr[i, :10] for i in range(len(te_idx))]) * 100.0)
        n_cos.append(np.mean(np.diag(Sr)))

    # =========================================================================
    # REGIME B: Cross-Corpus WikiText-103 50,257-Word Zero-NN Atlas (ZERO corpus TF-IDF!)
    # =========================================================================
    Z_wt50k, wt_meta = compose_wikitext50k_sentences(texts, args.atlas_npz, args.tokenizer_json)
    regB_res: Dict[str, Dict[str, float]] = {}
    regB_lodo: Dict[str, Dict[str, float]] = {}
    for key in ["platonic_centroid"] + [s[0] for s in EMBEDDER_SPECS]:
        regB_res[key] = eval_procrustes_alignment(
            Z_wt50k[tr_idx], Z_wt50k[te_idx], embs[key][tr_idx], embs[key][te_idx], te_domains, d_proj=128
        )
        if key == "platonic_centroid":
            regB_lodo[key] = eval_lodo(Z_wt50k, None, domains, d_proj=128, embs_for_centroid=embs)
        else:
            regB_lodo[key] = eval_lodo(Z_wt50k, embs[key], domains, d_proj=128)

    # Proper Regime B Haar random orthogonal null vs OpenAI-3-large (50 draws on projected Z_wt50k)
    ch_oai_b = fit_rigid_procrustes(Z_wt50k[tr_idx], normalize_rows(embs["openai_3_large"][tr_idx] - mu_oai), d_proj=128)
    Z_te_b_proj = normalize_rows((Z_wt50k[te_idx] - ch_oai_b.z_mu) @ ch_oai_b.Pz)
    H_te_b_proj = ch_oai_b.project_target(normalize_rows(embs["openai_3_large"][te_idx] - mu_oai))
    rng_null_b = np.random.default_rng(101)
    nb_t1, nb_t10, nb_cos = [], [], []
    for _ in range(50):
        Q, _ = np.linalg.qr(rng_null_b.standard_normal((128, 128)))
        Sr = (Z_te_b_proj @ Q) @ H_te_b_proj.T
        rr = np.argsort(-Sr, axis=1)
        nb_t1.append(np.mean([i == rr[i, 0] for i in range(len(te_idx))]) * 100.0)
        nb_t10.append(np.mean([i in rr[i, :10] for i in range(len(te_idx))]) * 100.0)
        nb_cos.append(np.mean(np.diag(Sr)))

    # Clean per-fold LODO for Regime A (strictly train-domains-only TF-IDF + per-fold centroid!)
    regA_lodo: Dict[str, Dict[str, float]] = {}
    dom_list = sorted(set(domains))
    lodo_z_pairs = {}
    lodo_centroids = {}
    for held_dom in dom_list:
        tr_d = np.array([i for i, d in enumerate(domains) if d != held_dom])
        te_d = np.array([i for i, d in enumerate(domains) if d == held_dom])
        Ktr_d, Kcr_d, _ = build_train_only_tfidf_coupling(texts, tr_d, te_d)
        Ztr_d, bath_d = solve_coherence_capital_lohe(Ktr_d, dim=128, p=0.5, steps=250, seed=42)
        Zte_d = insert_online_coherence_capital(Kcr_d, bath_d, query_steps=40)
        lodo_z_pairs[held_dom] = (tr_d, te_d, Ztr_d, Zte_d)
        lodo_centroids[held_dom] = build_platonic_centroid(embs, tr_d, d_chart=128)

    for key in ["platonic_centroid", "openai_3_large", "gemini_001", "bge_large", "e5_large", "bge_base", "bge_small", "mpnet_base"]:
        t1s, t5s, t10s, cosines = [], [], [], []
        for held_dom in dom_list:
            tr_d, te_d, Ztr_d, Zte_d = lodo_z_pairs[held_dom]
            H_fold = lodo_centroids[held_dom] if key == "platonic_centroid" else embs[key]
            mu_h = H_fold[tr_d].mean(axis=0, keepdims=True)
            ch = fit_rigid_procrustes(Ztr_d, normalize_rows(H_fold[tr_d] - mu_h), d_proj=128)
            S = ch.transform_source(Zte_d) @ ch.project_target(normalize_rows(H_fold[te_d] - mu_h)).T
            m = S.shape[0]
            rk = np.argsort(-S, axis=1)
            t1s.append(float(np.mean([i == rk[i, 0] for i in range(m)]) * 100.0))
            t5s.append(float(np.mean([i in rk[i, :5] for i in range(m)]) * 100.0))
            t10s.append(float(np.mean([i in rk[i, :10] for i in range(m)]) * 100.0))
            cosines.append(float(np.mean(np.diag(S))))
        regA_lodo[key] = {
            "lodo_mean_top1": round(float(np.mean(t1s)), 2),
            "lodo_min_top1": round(float(np.min(t1s)), 2),
            "lodo_max_top1": round(float(np.max(t1s)), 2),
            "lodo_mean_top5": round(float(np.mean(t5s)), 2),
            "lodo_mean_top10": round(float(np.mean(t10s)), 2),
            "lodo_mean_cos": round(float(np.mean(cosines)), 4),
        }

    results = {
        "benchmark": "zero_nn_platonic_rotation_7embedders",
        "corpus": "May 2026 Platonic Rotation (2,000 sentences, 10 domains, stratified 1,400 train / 600 unseen test)",
        "embedder_labels": {k: name for k, name, _ in EMBEDDER_SPECS} | {"platonic_centroid": "Equal-Weighted 7-Encoder Spherical Centroid (OpenAI-anchored)"},
        "regime_a_inductive_cc": {
            "description": "Train-only TF-IDF coupling -> Zero-NN Coherence Capital (p=0.5, D=128, 0 eigh, 0 gamma) -> frozen-bath physical settling of 600 unseen sentences",
            "train_solve_s": round(t_solve_a, 3),
            "settle_ms_per_sentence": round(ms_per_sent_a, 4),
            "anchor_drift": anchor_drift_a,
            "pr": round(float(bath_a.pr), 2),
            "gamma_self": round(float(bath_a.gamma_self), 4),
            "embedders": regA_res,
            "lodo": regA_lodo,
        },
        "regime_b_cross_corpus_wt103": {
            "description": "Cross-corpus zero-leakage check: WikiText-103 50,257-word Zero-NN Coherence Capital atlas (never saw corpus.jsonl) -> unweighted token mean pooling -> single rigid O(128) Procrustes rotation",
            "atlas_meta": wt_meta,
            "embedders": regB_res,
            "lodo": regB_lodo,
        },
        "frozen_key_vs_eigh_openai": {
            "frozen_bath_top1": regA_res["openai_3_large"]["top1"],
            "frozen_bath_top10": regA_res["openai_3_large"]["top10"],
            "frozen_bath_cos": regA_res["openai_3_large"]["mean_cos"],
            "frozen_bath_ms_per_sentence": round(ms_per_sent_a, 4),
            "frozen_bath_anchor_drift": anchor_drift_a,
            "recomputed_eigh_top1": round(eigh_oai_t1, 2),
            "recomputed_eigh_top10": round(eigh_oai_t10, 2),
            "recomputed_eigh_cos": round(eigh_oai_cos, 4),
            "recomputed_eigh_frame_cos": round(frame_cos_eigh, 4),
            "recomputed_eigh_total_ms": round(ms_eigh_full, 2),
        },
        "haar_null_openai": {
            "draws": 50,
            "top1": round(float(np.mean(n_t1)), 2),
            "top10": round(float(np.mean(n_t10)), 2),
            "mean_cos": round(float(np.mean(n_cos)), 4),
        },
        "haar_null_openai_regime_b": {
            "draws": 50,
            "top1": round(float(np.mean(nb_t1)), 2),
            "top10": round(float(np.mean(nb_t10)), 2),
            "mean_cos": round(float(np.mean(nb_cos)), 4),
        },
        "bge_within_family_scaling": {
            "inductive_cc_top1": [regA_res["bge_small"]["top1"], regA_res["bge_base"]["top1"], regA_res["bge_large"]["top1"]],
            "inductive_cc_cka": [regA_res["bge_small"]["linear_cka"], regA_res["bge_base"]["linear_cka"], regA_res["bge_large"]["linear_cka"]],
            "wt103_50k_top1": [regB_res["bge_small"]["top1"], regB_res["bge_base"]["top1"], regB_res["bge_large"]["top1"]],
            "wt103_50k_top10": [regB_res["bge_small"]["top10"], regB_res["bge_base"]["top10"], regB_res["bge_large"]["top10"]],
            "wt103_50k_cka": [regB_res["bge_small"]["linear_cka"], regB_res["bge_base"]["linear_cka"], regB_res["bge_large"]["linear_cka"]],
        },
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    sha = hashlib.sha256(args.out_json.read_bytes()).hexdigest()

    make_figure(results, Z_te_rot_oai, H_te_proj_oai, te_domains, args.out_fig)

    print(f"Wrote {args.out_json} (SHA-256: {sha[:16]}...)")
    print(f"Wrote {args.out_fig}")
    print(f"\n=== REGIME A: Inductive Zero-NN CC ({ms_per_sent_a:.2f}ms settling, 0.0 drift) ===")
    print(f"{'Target':24s} | {'T1':>6s} | {'T5':>6s} | {'T10':>6s} | {'WD-T1':>6s} | {'WD-T10':>6s} | {'LODO-T1':>7s} | {'LODO-T10':>8s} | {'CKA':>6s}")
    for k in ["platonic_centroid"] + [s[0] for s in EMBEDDER_SPECS]:
        r = regA_res[k]
        l = regA_lodo[k]
        print(f"{k:24s} | {r['top1']:5.1f}% | {r['top5']:5.1f}% | {r['top10']:5.1f}% | {r['within_domain_top1']:5.1f}% | {r['within_domain_top10']:5.1f}% | {l['lodo_mean_top1']:6.1f}% | {l['lodo_mean_top10']:7.1f}% | {r['linear_cka']:.4f}")

    print("\n=== REGIME B: Cross-Corpus WikiText-103 50K Zero-NN Atlas (ZERO corpus TF-IDF!) ===")
    print(f"GPT-2 vocab lookup: {wt_meta['gpt2_vocab_lookup_pct']}% | Atlas PR_jw={wt_meta['atlas_pr_jw']:.1f}")
    print(f"{'Target':24s} | {'T1':>6s} | {'T5':>6s} | {'T10':>6s} | {'WD-T1':>6s} | {'WD-T10':>6s} | {'LODO-T1':>7s} | {'LODO-T10':>8s} | {'CKA':>6s}")
    for k in ["platonic_centroid"] + [s[0] for s in EMBEDDER_SPECS]:
        r = regB_res[k]
        l = regB_lodo[k]
        print(f"{k:24s} | {r['top1']:5.1f}% | {r['top5']:5.1f}% | {r['top10']:5.1f}% | {r['within_domain_top1']:5.1f}% | {r['within_domain_top10']:5.1f}% | {l['lodo_mean_top1']:6.1f}% | {l['lodo_mean_top10']:7.1f}% | {r['linear_cka']:.4f}")

    print("\n=== FROZEN-KEY R_0 vs RECOMPUTED EIGH (OpenAI-3-large) ===")
    print(json.dumps(results["frozen_key_vs_eigh_openai"], indent=2))
    print("\n=== BGE WITHIN-FAMILY SCALING (small -> base -> large) ===")
    print(json.dumps(results["bge_within_family_scaling"], indent=2))


if __name__ == "__main__":
    main()
