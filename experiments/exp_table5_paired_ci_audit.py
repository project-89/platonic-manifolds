#!/usr/bin/env python3
"""
Table 5 Per-Item Paired Bootstrap 95% CIs, Exact McNemar Tests, Multi-Seed Audit,
Piecewise Log-Log Slope Analysis, and Model-Size Ladder Donor Bundle Builder
=================================================================================
Addresses Fable audit recommendations on Section 6 (Table 5):
  1. Replays the exact strictly nested 2:1 Non-Wiki/WT-103 300M stream across
     T in {1M, 5M, 20M, 50M, 100M, 300M} (plus 199.4M strictly 0%-Wikipedia and
     the 1B-token multi-domain atlas `atlas_v2_1b_multidomain`), saving per-item
     ranks & hit@1 / hit@10 indicators for every held-out item:
       - GPT-2 wte (2,000 held-out words)
       - OpenAI-3-large, Gemini-001, BGE-large, E5-large (600 held-out sentences)
       - 5 frozen 7B-9B LLMs (388 held-out E6 v4 entities x 5 LLMs = 1,940 obs)
  2. Computes:
       - Cluster-bootstrap standard errors & 95% CIs (clustering over the 388
         entities for 5-LLM pooled columns so cross-LLM within-entity correlation
         is properly reflected!)
       - Paired cluster-bootstrap 95% CIs (B = 5,000) & exact McNemar p-values for
         300M vs 1M, 20M vs 1M, 300M vs 20M, and 1B vs 300M
       - Multi-seed audit (5 randomized-SVD seeds + 5 train/test split seeds at
         T in {1M, 20M, 300M})
       - Exact piecewise log-log error slopes d log(1 - acc) / d log(T) documenting
         the concave front-loaded shape quantitatively
  3. Exports `results/model_ladder_donors.npz` (~20 MB) for the Colab Ultra GPU
     Neural Model-Size Ladder (Pythia 70M->6.9B + Qwen2.5 0.5B->7B/14B).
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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.stats import binomtest

sys.modules["torchvision"] = None  # type: ignore[assignment]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = pathlib.Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp_zero_nn_scaling_laws import (
    SCALE_LABELS,
    SCALE_TARGETS,
    V_GPT2,
    accumulate_window5_directed,
    build_interleaved_300m_stream,
    build_normalized_shifted_ppmi,
    make_dim_embedding,
    norm_rows,
    pool_sif,
    sha256_file,
    solve_spectral_and_whitened_twins,
)

WAYFARING_CL = pathlib.Path(
    os.environ.get(
        "WAYFARING_CL_ROOT",
        str(REPO_ROOT.parents[1] / "wayfaring" / "06_intelligence" / "coherence_lattice"),
    )
)
if WAYFARING_CL.exists() and str(WAYFARING_CL) not in sys.path:
    sys.path.insert(0, str(WAYFARING_CL))
E6_CODE_DIR = REPO_ROOT / "experiments" / "zero_nn_platonic_plm"
if str(E6_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(E6_CODE_DIR))

import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0


def eval_procrustes_per_item(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    H_tr: np.ndarray,
    H_te: np.ndarray,
    d_proj: int,
) -> Dict[str, Any]:
    """Identical Procrustes transform to exp_zero_nn_scaling_laws.eval_procrustes_top1_top10,
    additionally returning exact per-item 1-based ranks, hit1, and hit10 vectors."""
    z_mu = Z_tr.mean(axis=0, keepdims=True)
    h_mu = H_tr.mean(axis=0, keepdims=True)
    Ztr = norm_rows(Z_tr.astype(np.float64) - z_mu)
    Zte = norm_rows(Z_te.astype(np.float64) - z_mu)
    Htr = norm_rows(H_tr.astype(np.float64) - h_mu)
    Hte = norm_rows(H_te.astype(np.float64) - h_mu)

    d_p = min(d_proj, Ztr.shape[1], Htr.shape[1], Ztr.shape[0] - 1)
    if Ztr.shape[1] > d_p:
        _, _, Vtz = np.linalg.svd(Ztr, full_matrices=False)
        Ztr = norm_rows(Ztr @ Vtz[:d_p].T)
        Zte = norm_rows(Zte @ Vtz[:d_p].T)
    if Htr.shape[1] > d_p:
        _, _, Vth = np.linalg.svd(Htr, full_matrices=False)
        Htr = norm_rows(Htr @ Vth[:d_p].T)
        Hte = norm_rows(Hte @ Vth[:d_p].T)

    U, _, Vt = np.linalg.svd(Ztr.T @ Htr, full_matrices=False)
    R = U @ Vt
    Zte_rot = Zte @ R
    S = Zte_rot @ Hte.T
    diag = np.diag(S)
    # Exact 1-based rank matching argsort(-S) tie-breaking (strictly greater count + ties before i)
    # Use exact argsort for bit-exact parity with exp_zero_nn_scaling_laws.py!
    rk = np.argsort(-S, axis=1)
    n_te = len(Zte)
    pos_arr = np.empty(n_te, dtype=np.int32)
    for i in range(n_te):
        pos_arr[i] = int(np.where(rk[i] == i)[0][0]) + 1
    hit1 = (pos_arr == 1).astype(np.uint8)
    hit10 = (pos_arr <= 10).astype(np.uint8)
    return {
        "top1": round(float(hit1.mean() * 100.0), 2),
        "top10": round(float(hit10.mean() * 100.0), 2),
        "cos": round(float(diag.mean()), 4),
        "ranks": pos_arr,
        "hit1": hit1,
        "hit10": hit10,
    }


def single_rate_cluster_ci(
    hits_matrix: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bootstrap mean, SE, and 95% CI in percentage points (0..100).
    hits_matrix: shape (n_items,) for single target OR (n_models, n_items) clustered by item!
    """
    arr = np.asarray(hits_matrix, dtype=np.float64)
    if arr.ndim == 1:
        item_scores = arr * 100.0
    else:
        item_scores = arr.mean(axis=0) * 100.0
    n = item_scores.size
    mean_val = float(item_scores.mean())
    se_analytic = float(item_scores.std(ddof=1) / math.sqrt(n))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = item_scores[idx].mean(axis=1)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    return {
        "mean": round(mean_val, 2),
        "se": round(se_analytic, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "n_items": int(n),
    }


def paired_cluster_contrast(
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired cluster bootstrap (resampling items jointly across models if 2D) + exact McNemar test
    (for 1D binary indicators; pooled item-cluster bootstrap p-value for 2D multi-model arrays).
    Returns percentage-point differences (a - b).
    """
    A = np.asarray(hits_a, dtype=np.float64)
    B = np.asarray(hits_b, dtype=np.float64)
    assert A.shape == B.shape
    if A.ndim == 1:
        diff_items = (A - B) * 100.0
        b_only = int(np.sum((A == 0) & (B == 1)))
        a_only = int(np.sum((A == 1) & (B == 0)))
        n_disc = a_only + b_only
        p_mcnemar = float(binomtest(a_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    else:
        diff_items = (A - B).mean(axis=0) * 100.0
        a_only = int(np.sum((A == 1) & (B == 0)))
        b_only = int(np.sum((A == 0) & (B == 1)))
        p_mcnemar = None

    n = diff_items.size
    obs_a = float(A.mean() * 100.0)
    obs_b = float(B.mean() * 100.0)
    obs_diff = float(diff_items.mean())
    se_diff = float(diff_items.std(ddof=1) / math.sqrt(n))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_diffs = diff_items[idx].mean(axis=1)
    lo, hi = float(np.quantile(b_diffs, 0.025)), float(np.quantile(b_diffs, 0.975))
    p_le0 = float((1 + np.sum(b_diffs <= 0.0)) / (n_boot + 1))
    p_ge0 = float((1 + np.sum(b_diffs >= 0.0)) / (n_boot + 1))
    p_boot_two = min(1.0, 2.0 * min(p_le0, p_ge0))

    out: Dict[str, Any] = {
        "a": round(obs_a, 2),
        "b": round(obs_b, 2),
        "diff_pp": round(obs_diff, 2),
        "se_diff_pp": round(se_diff, 2),
        "ci95_pp": [round(lo, 2), round(hi, 2)],
        "p_boot_two": round(p_boot_two, 6),
        "n_clusters": int(n),
        "a_only_obs": a_only,
        "b_only_obs": b_only,
    }
    if p_mcnemar is not None:
        out["p_mcnemar_exact"] = float(f"{p_mcnemar:.3e}")
    return out


def piecewise_loglog_slopes(
    tokens_list: Sequence[int],
    acc_pct_list: Sequence[float],
) -> List[Dict[str, Any]]:
    """Compute local log-log error slope d log(1 - acc) / d log(T) across adjacent intervals."""
    out = []
    for i in range(len(tokens_list) - 1):
        t0, t1 = float(tokens_list[i]), float(tokens_list[i + 1])
        e0 = max(1e-6, 1.0 - acc_pct_list[i] / 100.0)
        e1 = max(1e-6, 1.0 - acc_pct_list[i + 1] / 100.0)
        slope = (math.log(e1) - math.log(e0)) / (math.log(t1) - math.log(t0))
        out.append({
            "interval": f"{int(t0/1e6)}M->{int(t1/1e6)}M",
            "acc_start": round(acc_pct_list[i], 2),
            "acc_end": round(acc_pct_list[i + 1], 2),
            "err_start": round(e0, 4),
            "err_end": round(e1, 4),
            "loglog_error_slope": round(slope, 3),
        })
    return out


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    t_start = time.perf_counter()
    cache_lm = pathlib.Path(
        os.environ.get(
            "LIVING_MIND_CORPUS_CACHE",
            str(pathlib.Path.home() / ".cache" / "living_mind_nonwiki_corpora"),
        )
    )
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
    atlas1b_path = REPO_ROOT / "atlases" / "atlas_v2_1b_multidomain" / "atlas_manifold_v2.npz"

    print("[1/5] Loading GPT-2 wte, 7-embedder corpus, and 5 frozen LLM activations...", flush=True)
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

    toks_unred_rich: List[List[int]] = []
    toks_redacted_rich: List[List[int]] = []
    toks_subject_only: List[List[int]] = []
    for it in items_all:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        ext = wrec.get("extract") or ""
        cats = (wrec.get("categories") or [])[:15]
        links = (wrec.get("links") or [])[:25]
        raw_rich = " ".join([subj, ext] + cats + links)
        toks_unred_rich.append(tok.encode(raw_rich, add_special_tokens=False)[:512])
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
    llm_names = [k[0] for k in LLM_KEYS]

    # Pre-load E6 v4 curated manifolds for donor bundle
    v4_npz = np.load(e6_dir / "zero_nn_manifolds_v4_frozen.npz", allow_pickle=False)

    # Storage for per-item hits across scales (for paired CIs!)
    hits_store: Dict[str, Dict[str, Any]] = {}
    summary_by_scale: Dict[str, Any] = {}
    multiseed_audit: Dict[str, Any] = {}

    # Donor bundle for Phase 2B Colab GPU Model-Size Ladder
    rng_null = np.random.default_rng(20261210)
    ladder_donors: Dict[str, np.ndarray] = {
        "S2K_c_tr": c_tr.astype(np.int32),
        "S2K_c_te": c_te.astype(np.int32),
        "S2K_OpenAI_3_large": norm_rows(H_oai).astype(np.float16),
        "S2K_Gemini_001": norm_rows(H_gem).astype(np.float16),
        "S2K_E5_large": norm_rows(H_e5).astype(np.float16),
        "S2K_BGE_large": norm_rows(H_bge).astype(np.float16),
        "S2K_Haar_random": norm_rows(rng_null.standard_normal((len(c_rows), 256))).astype(np.float16),
        "E6_L3_fc_lohe_g20": v4_npz["Z_L3_fc_lohe_g20"].astype(np.float16),
        "E6_L0_unred_lohe_g10": v4_npz["Z_L0_unred_lohe_g10"].astype(np.float16),
        "E6_Haar_random": v4_npz["Z_NULL_haar_random"].astype(np.float16),
    }

    print("[2/5] Streaming exact 300M interleaved corpus & recording per-item ranks + 5-seed variance...", flush=True)
    stream = build_interleaved_300m_stream(wt_path, nw_path)
    C_acc = sp.csr_matrix((V_GPT2, V_GPT2), dtype=np.float64)
    uni_acc = np.zeros(V_GPT2, dtype=np.float64)
    prev_T = 0
    word_tr_ids = None
    word_te_ids = None
    top_elig = None

    def eval_embedding_full(
        W_768: np.ndarray,
        W_512: np.ndarray,
        W_1024: np.ndarray | None,
        W_256: np.ndarray | None,
        p1: np.ndarray,
        label: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        assert word_tr_ids is not None and word_te_ids is not None
        g768 = eval_procrustes_per_item(W_768[word_tr_ids], W_768[word_te_ids], W_gpt2[word_tr_ids], W_gpt2[word_te_ids], d_proj=768)
        Zc512 = pool_sif(W_512, p1, c_toks, a_sif=1e-4)
        oai = eval_procrustes_per_item(Zc512[c_tr], Zc512[c_te], H_oai[c_tr], H_oai[c_te], d_proj=512)
        gem = eval_procrustes_per_item(Zc512[c_tr], Zc512[c_te], H_gem[c_tr], H_gem[c_te], d_proj=512)
        bge = eval_procrustes_per_item(Zc512[c_tr], Zc512[c_te], H_bge[c_tr], H_bge[c_te], d_proj=512)
        e5 = eval_procrustes_per_item(Zc512[c_tr], Zc512[c_te], H_e5[c_tr], H_e5[c_te], d_proj=512)

        # 5-LLM at D=768 (d_proj=256) and (if provided) D=1024 (d_proj=256) and D=256 (d_proj=256)
        Zu768 = pool_sif(W_768, p1, toks_unred_rich, a_sif=1e-4)
        Zr768 = pool_sif(W_768, p1, toks_redacted_rich, a_sif=1e-4)
        llm_u768 = {ln: eval_procrustes_per_item(Zu768[llm_tr_idx], Zu768[llm_te_idx], Htr, Hte, d_proj=256) for ln, (Htr, Hte) in llm_H.items()}
        llm_r768 = {ln: eval_procrustes_per_item(Zr768[llm_tr_idx], Zr768[llm_te_idx], Htr, Hte, d_proj=256) for ln, (Htr, Hte) in llm_H.items()}

        rec: Dict[str, Any] = {
            "gpt2_D768_t1": single_rate_cluster_ci(g768["hit1"]),
            "gpt2_D768_t10": single_rate_cluster_ci(g768["hit10"]),
            "oai_D512_t1": single_rate_cluster_ci(oai["hit1"]),
            "oai_D512_t10": single_rate_cluster_ci(oai["hit10"]),
            "gem_D512_t10": single_rate_cluster_ci(gem["hit10"]),
            "bge_D512_t10": single_rate_cluster_ci(bge["hit10"]),
            "e5_D512_t10": single_rate_cluster_ci(e5["hit10"]),
            "llm5_unred_D768_t1": single_rate_cluster_ci(np.stack([llm_u768[m]["hit1"] for m in llm_names])),
            "llm5_unred_D768_t10": single_rate_cluster_ci(np.stack([llm_u768[m]["hit10"] for m in llm_names])),
            "llm5_blind_D768_t1": single_rate_cluster_ci(np.stack([llm_r768[m]["hit1"] for m in llm_names])),
            "llm5_blind_D768_t10": single_rate_cluster_ci(np.stack([llm_r768[m]["hit10"] for m in llm_names])),
            "llm5_unred_D768_per_model": {m: {"top1": llm_u768[m]["top1"], "top10": llm_u768[m]["top10"]} for m in llm_names},
            "llm5_blind_D768_per_model": {m: {"top1": llm_r768[m]["top1"], "top10": llm_r768[m]["top10"]} for m in llm_names},
        }
        hits: Dict[str, Any] = {
            "gpt2_D768_h1": g768["hit1"],
            "gpt2_D768_h10": g768["hit10"],
            "oai_D512_h1": oai["hit1"],
            "oai_D512_h10": oai["hit10"],
            "llm5_u768_h1": np.stack([llm_u768[m]["hit1"] for m in llm_names]),
            "llm5_u768_h10": np.stack([llm_u768[m]["hit10"] for m in llm_names]),
            "llm5_r768_h1": np.stack([llm_r768[m]["hit1"] for m in llm_names]),
            "llm5_r768_h10": np.stack([llm_r768[m]["hit10"] for m in llm_names]),
        }

        if W_1024 is not None:
            Zu1024 = pool_sif(W_1024, p1, toks_unred_rich, a_sif=1e-4)
            Zr1024 = pool_sif(W_1024, p1, toks_redacted_rich, a_sif=1e-4)
            llm_u1024 = {ln: eval_procrustes_per_item(Zu1024[llm_tr_idx], Zu1024[llm_te_idx], Htr, Hte, d_proj=256) for ln, (Htr, Hte) in llm_H.items()}
            llm_r1024 = {ln: eval_procrustes_per_item(Zr1024[llm_tr_idx], Zr1024[llm_te_idx], Htr, Hte, d_proj=256) for ln, (Htr, Hte) in llm_H.items()}
            rec["llm5_unred_D1024_t1"] = single_rate_cluster_ci(np.stack([llm_u1024[m]["hit1"] for m in llm_names]))
            rec["llm5_unred_D1024_t10"] = single_rate_cluster_ci(np.stack([llm_u1024[m]["hit10"] for m in llm_names]))
            rec["llm5_blind_D1024_t1"] = single_rate_cluster_ci(np.stack([llm_r1024[m]["hit1"] for m in llm_names]))
            rec["llm5_blind_D1024_t10"] = single_rate_cluster_ci(np.stack([llm_r1024[m]["hit10"] for m in llm_names]))
            hits["llm5_u1024_h1"] = np.stack([llm_u1024[m]["hit1"] for m in llm_names])
            hits["llm5_u1024_h10"] = np.stack([llm_u1024[m]["hit10"] for m in llm_names])
            hits["llm5_r1024_h1"] = np.stack([llm_r1024[m]["hit1"] for m in llm_names])
            hits["llm5_r1024_h10"] = np.stack([llm_r1024[m]["hit10"] for m in llm_names])

        if W_256 is not None:
            Zu256 = pool_sif(W_256, p1, toks_unred_rich, a_sif=1e-4)
            Zr256 = pool_sif(W_256, p1, toks_redacted_rich, a_sif=1e-4)
            llm_u256 = {ln: eval_procrustes_per_item(Zu256[llm_tr_idx], Zu256[llm_te_idx], Htr, Hte, d_proj=256) for ln, (Htr, Hte) in llm_H.items()}
            llm_r256 = {ln: eval_procrustes_per_item(Zr256[llm_tr_idx], Zr256[llm_te_idx], Htr, Hte, d_proj=256) for ln, (Htr, Hte) in llm_H.items()}
            rec["llm5_unred_D256_t1"] = single_rate_cluster_ci(np.stack([llm_u256[m]["hit1"] for m in llm_names]))
            rec["llm5_unred_D256_t10"] = single_rate_cluster_ci(np.stack([llm_u256[m]["hit10"] for m in llm_names]))
            rec["llm5_blind_D256_t1"] = single_rate_cluster_ci(np.stack([llm_r256[m]["hit1"] for m in llm_names]))
            rec["llm5_blind_D256_t10"] = single_rate_cluster_ci(np.stack([llm_r256[m]["hit10"] for m in llm_names]))
            hits["llm5_u256_h1"] = np.stack([llm_u256[m]["hit1"] for m in llm_names])
            hits["llm5_u256_h10"] = np.stack([llm_u256[m]["hit10"] for m in llm_names])
            hits["llm5_r256_h1"] = np.stack([llm_r256[m]["hit1"] for m in llm_names])
            hits["llm5_r256_h10"] = np.stack([llm_r256[m]["hit10"] for m in llm_names])

        print(
            f"  [{label:14s}] GPT2={rec['gpt2_D768_t1']['mean']:5.2f}/{rec['gpt2_D768_t10']['mean']:5.2f}% "
            f"| OAI={rec['oai_D512_t1']['mean']:5.2f}/{rec['oai_D512_t10']['mean']:5.2f}% "
            f"| 5LLM_U768={rec['llm5_unred_D768_t1']['mean']:5.2f}+/-{rec['llm5_unred_D768_t1']['se']:.2f}/"
            f"{rec['llm5_unred_D768_t10']['mean']:5.2f}+/-{rec['llm5_unred_D768_t10']['se']:.2f}% "
            f"| 5LLM_B768={rec['llm5_blind_D768_t1']['mean']:5.2f}+/-{rec['llm5_blind_D768_t1']['se']:.2f}/"
            f"{rec['llm5_blind_D768_t10']['mean']:5.2f}+/-{rec['llm5_blind_D768_t10']['se']:.2f}%",
            flush=True,
        )
        return rec, hits

    for T_target, T_lbl in zip(SCALE_TARGETS, SCALE_LABELS):
        C_delta, uni_delta = accumulate_window5_directed(stream[prev_T:T_target], V=V_GPT2, window=5)
        C_acc = (C_acc + C_delta).tocsr()
        uni_acc += uni_delta
        prev_T = T_target
        del C_delta, uni_delta
        gc.collect()

        M_norm, p1 = build_normalized_shifted_ppmi(C_acc, uni_acc, shift_k=5.0)
        if word_tr_ids is None:
            deg_1m = np.asarray(M_norm.sum(axis=1)).ravel() + np.asarray(M_norm.sum(axis=0)).ravel()
            elig = np.where(deg_1m > 0)[0]
            top_elig = elig[np.argsort(-uni_acc[elig])[:10000]]
            rng_w = np.random.default_rng(777)
            perm_w = rng_w.permutation(top_elig)
            word_tr_ids = np.sort(perm_w[:8000])
            word_te_ids = np.sort(perm_w[8000:10000])

        spec = solve_spectral_and_whitened_twins(M_norm, max_rank=512, seed=42)
        W_256 = make_dim_embedding(spec, D=256, power=0.5)
        W_512 = make_dim_embedding(spec, D=512, power=0.5)
        W_768 = make_dim_embedding(spec, D=768, power=0.5)
        W_1024 = make_dim_embedding(spec, D=1024, power=0.5)

        rec, hits = eval_embedding_full(W_768, W_512, W_1024, W_256, p1, T_lbl)
        summary_by_scale[T_lbl] = rec
        hits_store[T_lbl] = hits

        # Save ladder donors at key scales
        if T_lbl in ("1M", "20M", "300M"):
            ladder_donors[f"S2K_{T_lbl}_D768"] = pool_sif(W_768, p1, c_toks, a_sif=1e-4).astype(np.float16)
        if T_lbl == "300M":
            ladder_donors["E6_300M_D768_unred"] = pool_sif(W_768, p1, toks_unred_rich, a_sif=1e-4).astype(np.float16)
            ladder_donors["E6_300M_D768_red"] = pool_sif(W_768, p1, toks_redacted_rich, a_sif=1e-4).astype(np.float16)
            ladder_donors["E6_300M_D256_unred"] = pool_sif(W_256, p1, toks_unred_rich, a_sif=1e-4).astype(np.float16)
            ladder_donors["E6_300M_D256_red"] = pool_sif(W_256, p1, toks_redacted_rich, a_sif=1e-4).astype(np.float16)
            ladder_donors["E6_300M_D256_subj"] = pool_sif(W_256, p1, toks_subject_only, a_sif=1e-4).astype(np.float16)

        # Multi-seed audit at T in {1M, 20M, 300M}: 5 randomized-SVD seeds + 5 split seeds!
        if T_lbl in ("1M", "20M", "300M"):
            svd_seeds = [42, 101, 202, 303, 404]
            svd_g_t1, svd_g_t10, svd_u_t1, svd_u_t10, svd_r_t1, svd_r_t10 = [], [], [], [], [], []
            for sd in svd_seeds:
                sp_s = spec if sd == 42 else solve_spectral_and_whitened_twins(M_norm, max_rank=512, seed=sd)
                W768_s = make_dim_embedding(sp_s, D=768, power=0.5)
                W1024_s = make_dim_embedding(sp_s, D=1024, power=0.5)
                gs = eval_procrustes_per_item(W768_s[word_tr_ids], W768_s[word_te_ids], W_gpt2[word_tr_ids], W_gpt2[word_te_ids], d_proj=768)
                Zus = pool_sif(W1024_s, p1, toks_unred_rich, a_sif=1e-4)
                Zrs = pool_sif(W1024_s, p1, toks_redacted_rich, a_sif=1e-4)
                lus = [eval_procrustes_per_item(Zus[llm_tr_idx], Zus[llm_te_idx], Htr, Hte, d_proj=256) for _, (Htr, Hte) in llm_H.items()]
                lrs = [eval_procrustes_per_item(Zrs[llm_tr_idx], Zrs[llm_te_idx], Htr, Hte, d_proj=256) for _, (Htr, Hte) in llm_H.items()]
                svd_g_t1.append(gs["top1"])
                svd_g_t10.append(gs["top10"])
                svd_u_t1.append(float(np.mean([x["top1"] for x in lus])))
                svd_u_t10.append(float(np.mean([x["top10"] for x in lus])))
                svd_r_t1.append(float(np.mean([x["top1"] for x in lrs])))
                svd_r_t10.append(float(np.mean([x["top10"] for x in lrs])))

            # 5 split seeds for GPT-2 words, OpenAI sentences, AND 5-LLM pooled 900/388 E6 resplits
            assert top_elig is not None
            split_g_t1, split_g_t10, split_o_t1, split_o_t10 = [], [], [], []
            split_u_t1, split_u_t10, split_r_t1, split_r_t10 = [], [], [], []
            Zc512_base = pool_sif(W_512, p1, c_toks, a_sif=1e-4)
            Zu1024_base = pool_sif(W_1024, p1, toks_unred_rich, a_sif=1e-4)
            Zr1024_base = pool_sif(W_1024, p1, toks_redacted_rich, a_sif=1e-4)
            # Combined 1,288 canonical E6 items (900 train + 388 legacy_test) for 5-seed split check
            all_e6_idx = np.array(llm_tr_idx + llm_te_idx)
            all_e6_pos = np.concatenate([llm_tr_pos, llm_te_pos])
            for sp_seed in [42, 101, 202, 303, 404]:
                # Word split
                pw = np.random.default_rng(777 if sp_seed == 42 else sp_seed).permutation(top_elig)
                wtr, wte = np.sort(pw[:8000]), np.sort(pw[8000:10000])
                gs = eval_procrustes_per_item(W_768[wtr], W_768[wte], W_gpt2[wtr], W_gpt2[wte], d_proj=768)
                split_g_t1.append(gs["top1"])
                split_g_t10.append(gs["top10"])
                # Sentence split
                pc = np.random.default_rng(sp_seed).permutation(len(c_rows))
                ctr_s, cte_s = np.sort(pc[:1400]), np.sort(pc[1400:])
                os_res = eval_procrustes_per_item(Zc512_base[ctr_s], Zc512_base[cte_s], H_oai[ctr_s], H_oai[cte_s], d_proj=512)
                split_o_t1.append(os_res["top1"])
                split_o_t10.append(os_res["top10"])
                # E6 900/388 split (seed 42 = canonical split; other 4 = random 900/388 resplits)
                if sp_seed == 42:
                    tr_i, te_i, tr_p, te_p = llm_tr_idx, llm_te_idx, llm_tr_pos, llm_te_pos
                else:
                    pe = np.random.default_rng(sp_seed).permutation(len(all_e6_idx))
                    tr_i = all_e6_idx[pe[: len(llm_tr_idx)]].tolist()
                    te_i = all_e6_idx[pe[len(llm_tr_idx) :]].tolist()
                    tr_p = all_e6_pos[pe[: len(llm_tr_idx)]]
                    te_p = all_e6_pos[pe[len(llm_tr_idx) :]]
                lus, lrs = [], []
                for _, k in LLM_KEYS:
                    H_full = act[k].astype(np.float64)
                    lus.append(eval_procrustes_per_item(Zu1024_base[tr_i], Zu1024_base[te_i], H_full[tr_p], H_full[te_p], d_proj=256))
                    lrs.append(eval_procrustes_per_item(Zr1024_base[tr_i], Zr1024_base[te_i], H_full[tr_p], H_full[te_p], d_proj=256))
                split_u_t1.append(float(np.mean([x["top1"] for x in lus])))
                split_u_t10.append(float(np.mean([x["top10"] for x in lus])))
                split_r_t1.append(float(np.mean([x["top1"] for x in lrs])))
                split_r_t10.append(float(np.mean([x["top10"] for x in lrs])))

            multiseed_audit[T_lbl] = {
                "svd_5seed": {
                    "seeds": svd_seeds,
                    "gpt2_t1_mean_std": [round(float(np.mean(svd_g_t1)), 2), round(float(np.std(svd_g_t1, ddof=1)), 3)],
                    "gpt2_t10_mean_std": [round(float(np.mean(svd_g_t10)), 2), round(float(np.std(svd_g_t10, ddof=1)), 3)],
                    "llm5_unred_D1024_t1_mean_std": [round(float(np.mean(svd_u_t1)), 2), round(float(np.std(svd_u_t1, ddof=1)), 3)],
                    "llm5_unred_D1024_t10_mean_std": [round(float(np.mean(svd_u_t10)), 2), round(float(np.std(svd_u_t10, ddof=1)), 3)],
                    "llm5_blind_D1024_t1_mean_std": [round(float(np.mean(svd_r_t1)), 2), round(float(np.std(svd_r_t1, ddof=1)), 3)],
                    "llm5_blind_D1024_t10_mean_std": [round(float(np.mean(svd_r_t10)), 2), round(float(np.std(svd_r_t10, ddof=1)), 3)],
                },
                "split_5seed": {
                    "seeds": [42, 101, 202, 303, 404],
                    "gpt2_t1_mean_std": [round(float(np.mean(split_g_t1)), 2), round(float(np.std(split_g_t1, ddof=1)), 2)],
                    "gpt2_t10_mean_std": [round(float(np.mean(split_g_t10)), 2), round(float(np.std(split_g_t10, ddof=1)), 2)],
                    "oai_t1_mean_std": [round(float(np.mean(split_o_t1)), 2), round(float(np.std(split_o_t1, ddof=1)), 2)],
                    "oai_t10_mean_std": [round(float(np.mean(split_o_t10)), 2), round(float(np.std(split_o_t10, ddof=1)), 2)],
                    "llm5_unred_D1024_t1_mean_std": [round(float(np.mean(split_u_t1)), 2), round(float(np.std(split_u_t1, ddof=1)), 2)],
                    "llm5_unred_D1024_t10_mean_std": [round(float(np.mean(split_u_t10)), 2), round(float(np.std(split_u_t10, ddof=1)), 2)],
                    "llm5_blind_D1024_t1_mean_std": [round(float(np.mean(split_r_t1)), 2), round(float(np.std(split_r_t1, ddof=1)), 2)],
                    "llm5_blind_D1024_t10_mean_std": [round(float(np.mean(split_r_t10)), 2), round(float(np.std(split_r_t10, ddof=1)), 2)],
                },
            }
            print(
                f"    [5-seed {T_lbl}] SVD std: GPT2_t1={multiseed_audit[T_lbl]['svd_5seed']['gpt2_t1_mean_std'][1]:.3f} "
                f"5LLM_U_t1={multiseed_audit[T_lbl]['svd_5seed']['llm5_unred_D1024_t1_mean_std'][1]:.3f} | "
                f"Split std: GPT2_t1={multiseed_audit[T_lbl]['split_5seed']['gpt2_t1_mean_std'][1]:.2f} "
                f"5LLM_U_t1={multiseed_audit[T_lbl]['split_5seed']['llm5_unred_D1024_t1_mean_std'][1]:.2f}",
                flush=True,
            )

        del M_norm, spec, W_256, W_512, W_768, W_1024
        gc.collect()

    del stream, C_acc, uni_acc
    gc.collect()

    # [3/5] Strictly 0%-Wikipedia 199.4M manifold (for paired check + ladder donor bundle)
    print("\n[3/5] Computing 199.4M strictly 0%-Wikipedia manifold for paired comparison & ladder donors...", flush=True)
    nw = np.load(nw_path, allow_pickle=False)["train_tokens"].astype(np.int32, copy=False)
    C_nw, uni_nw = accumulate_window5_directed(nw[:199_440_000], V=V_GPT2, window=5)
    del nw
    M_nw, p1_nw = build_normalized_shifted_ppmi(C_nw, uni_nw, shift_k=5.0)
    del C_nw, uni_nw
    spec_nw = solve_spectral_and_whitened_twins(M_nw, max_rank=512, seed=42)
    W_nw_512 = make_dim_embedding(spec_nw, D=512, power=0.5)
    W_nw_768 = make_dim_embedding(spec_nw, D=768, power=0.5)
    W_nw_1024 = make_dim_embedding(spec_nw, D=1024, power=0.5)
    rec_nw, hits_nw = eval_embedding_full(W_nw_768, W_nw_512, W_nw_1024, None, p1_nw, "200M_0pctWiki")
    summary_by_scale["200M_0pctWiki"] = rec_nw
    hits_store["200M_0pctWiki"] = hits_nw
    ladder_donors["S2K_200M_nonwiki_D768"] = pool_sif(W_nw_768, p1_nw, c_toks, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_200M_nonwiki_D768_unred"] = pool_sif(W_nw_768, p1_nw, toks_unred_rich, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_200M_nonwiki_D768_red"] = pool_sif(W_nw_768, p1_nw, toks_redacted_rich, a_sif=1e-4).astype(np.float16)
    del M_nw, spec_nw, W_nw_512, W_nw_768, W_nw_1024
    gc.collect()

    # [4/5] 1B Multi-Domain Atlas (`atlas_v2_1b_multidomain`) — paired vs 300M & exported to ladder donors!
    print("\n[4/5] Evaluating 1B Multi-Domain Atlas (`atlas_v2_1b_multidomain`) & packing ladder donors...", flush=True)
    a1b = np.load(atlas1b_path, allow_pickle=False)
    p1_1b = a1b["p1"].astype(np.float64)
    W_1b_512 = norm_rows(a1b["z_spec_d512"].astype(np.float32))
    W_1b_768 = norm_rows(a1b["z_spec_d768"].astype(np.float32))
    W_1b_cc = norm_rows(a1b["z_cc_d512"].astype(np.float32))
    rec_1b, hits_1b = eval_embedding_full(W_1b_768, W_1b_512, None, None, p1_1b, "1B_MultiDom")
    summary_by_scale["1B_MultiDom"] = rec_1b
    hits_store["1B_MultiDom"] = hits_1b

    ladder_donors["S2K_1B_D768"] = pool_sif(W_1b_768, p1_1b, c_toks, a_sif=1e-4).astype(np.float16)
    ladder_donors["S2K_1B_CC_D512"] = pool_sif(W_1b_cc, p1_1b, c_toks, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_1B_D768_unred"] = pool_sif(W_1b_768, p1_1b, toks_unred_rich, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_1B_D768_red"] = pool_sif(W_1b_768, p1_1b, toks_redacted_rich, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_1B_D768_subj"] = pool_sif(W_1b_768, p1_1b, toks_subject_only, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_1B_CC_D512_unred"] = pool_sif(W_1b_cc, p1_1b, toks_unred_rich, a_sif=1e-4).astype(np.float16)
    ladder_donors["E6_1B_CC_D512_red"] = pool_sif(W_1b_cc, p1_1b, toks_redacted_rich, a_sif=1e-4).astype(np.float16)

    # [5/5] Paired cluster-bootstrap contrasts & piecewise log-log slopes!
    print("\n[5/5] Computing paired bootstrap 95% CIs (B=5,000), exact McNemar p-values, and log-log slopes...", flush=True)
    contrasts: Dict[str, Any] = {}
    pairs_to_test = [
        ("300M_vs_1M", "300M", "1M"),
        ("20M_vs_1M", "20M", "1M"),
        ("300M_vs_20M", "300M", "20M"),
        ("300M_vs_50M", "300M", "50M"),
        ("1B_vs_300M", "1B_MultiDom", "300M"),
        ("200M_0pctWiki_vs_300M", "200M_0pctWiki", "300M"),
    ]
    for cname, ka, kb in pairs_to_test:
        cdict: Dict[str, Any] = {}
        for metric_key in [
            "gpt2_D768_h1",
            "gpt2_D768_h10",
            "oai_D512_h1",
            "oai_D512_h10",
            "llm5_u768_h1",
            "llm5_u768_h10",
            "llm5_r768_h1",
            "llm5_r768_h10",
            "llm5_u1024_h1",
            "llm5_u1024_h10",
            "llm5_r1024_h1",
            "llm5_r1024_h10",
            "llm5_u256_h1",
            "llm5_u256_h10",
            "llm5_r256_h1",
            "llm5_r256_h10",
        ]:
            if metric_key in hits_store[ka] and metric_key in hits_store[kb]:
                cdict[metric_key] = paired_cluster_contrast(hits_store[ka][metric_key], hits_store[kb][metric_key])
        contrasts[cname] = cdict

    slopes = {
        "gpt2_D768_t1": piecewise_loglog_slopes(SCALE_TARGETS, [summary_by_scale[s]["gpt2_D768_t1"]["mean"] for s in SCALE_LABELS]),
        "gpt2_D768_t10": piecewise_loglog_slopes(SCALE_TARGETS, [summary_by_scale[s]["gpt2_D768_t10"]["mean"] for s in SCALE_LABELS]),
        "llm5_unred_D1024_t1": piecewise_loglog_slopes(SCALE_TARGETS, [summary_by_scale[s]["llm5_unred_D1024_t1"]["mean"] for s in SCALE_LABELS]),
        "llm5_unred_D1024_t10": piecewise_loglog_slopes(SCALE_TARGETS, [summary_by_scale[s]["llm5_unred_D1024_t10"]["mean"] for s in SCALE_LABELS]),
        "llm5_blind_D1024_t1": piecewise_loglog_slopes(SCALE_TARGETS, [summary_by_scale[s]["llm5_blind_D1024_t1"]["mean"] for s in SCALE_LABELS]),
        "llm5_blind_D1024_t10": piecewise_loglog_slopes(SCALE_TARGETS, [summary_by_scale[s]["llm5_blind_D1024_t10"]["mean"] for s in SCALE_LABELS]),
    }

    out_obj = {
        "meta": {
            "description": "Table 5 Per-Item Cluster-Bootstrap 95% CIs, Exact McNemar Tests, 5-Seed Variance, and Piecewise Log-Log Slopes",
            "n_boot": 5000,
            "pools": {"gpt2_heldout": 2000, "embedders_heldout": 600, "llm5_heldout_entities": 388, "llm5_total_obs": 1940},
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        },
        "by_scale": summary_by_scale,
        "paired_contrasts": contrasts,
        "multiseed_audit": multiseed_audit,
        "piecewise_loglog_error_slopes": slopes,
    }

    out_json = REPO_ROOT / "results" / "results_table5_paired_ci_audit.json"
    out_npz = REPO_ROOT / "results" / "model_ladder_donors.npz"
    out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    np.savez_compressed(out_npz, **ladder_donors)

    print(f"\nDONE in {time.perf_counter() - t_start:.1f}s!", flush=True)
    print(f"  JSON: {out_json} ({out_json.stat().st_size/1024:.1f} KB, sha256={sha256_file(out_json)[:12]})", flush=True)
    print(f"  NPZ : {out_npz} ({out_npz.stat().st_size/1e6:.2f} MB, {len(ladder_donors)} arrays)", flush=True)
    print("\n=== KEY PAIRED CONTRASTS (300M vs 1M & 300M vs 20M & 1B vs 300M) ===", flush=True)
    for cname in ("300M_vs_1M", "20M_vs_1M", "300M_vs_20M", "1B_vs_300M"):
        print(f"  -- {cname} --", flush=True)
        for mk in ("gpt2_D768_h1", "gpt2_D768_h10", "oai_D512_h1", "llm5_u1024_h1", "llm5_u1024_h10", "llm5_r1024_h1", "llm5_r1024_h10", "llm5_u768_h1", "llm5_r768_h1"):
            if mk in contrasts[cname]:
                c = contrasts[cname][mk]
                print(f"     {mk:16s}: {c['b']:5.2f}% -> {c['a']:5.2f}% | diff={c['diff_pp']:+6.2f} pp (SE={c['se_diff_pp']:.2f}, CI95={c['ci95_pp']}, p_boot={c['p_boot_two']})", flush=True)
    print("\n=== PIECEWISE LOG-LOG ERROR SLOPES (GPT-2 Top-1) ===", flush=True)
    for row in slopes["gpt2_D768_t1"]:
        print(f"  {row['interval']:12s}: {row['acc_start']:5.2f}% -> {row['acc_end']:5.2f}% | slope={row['loglog_error_slope']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
