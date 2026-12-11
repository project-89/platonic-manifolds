#!/usr/bin/env python3
"""
Benchmark Suite for Shared Platonic Manifold Atlases (`ATLAS_ABI_v2`)
=====================================================================
Evaluates any built atlas under `platonic-manifolds/atlases/<atlas_id>/` across:
  1. Platonic Alignment Scaling (zero leakage):
       - GPT-2 wte (2,000 held-out words)
       - OpenAI text-embedding-3-large, Google gemini-embedding-001, E5-large, BGE-large
       - 5 Flagship 7B-9B LLMs (Unredacted, Blindfolded, Subject-Name-Only at d_proj=256 & 192)
       - Both 512D/768D Spectral Diffusion-Nystrom AND Zero-SVD Coherence Capital (D=512)!
  2. Drop-in `living-mind` Dualistic Amari 4-Lag + Wave 30 Inverse-Entropy PoE PPL:
       - Scores sealed Non-Wiki 200M `val_tokens` (20 x 1,100) using exact Wave 14A/14B
         `DualisticLagChart(lag=1..4)` (m-flat Fisher-Rao + e-flat shifted-PPMI)!
  3. `"I"` Neighborhood & Lean-4 Bilingual Geometry Hygiene Audit:
       - Inspects nearest neighbors of first-person concepts (" I", " myself", " wonder",
         " theorem", " proof", " manifold") on the settled sphere to confirm zero RLHF
         assistant-persona contamination and clean English <-> Lean 4 alignment!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

sys.modules["torchvision"] = None  # type: ignore[assignment]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = REPO_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
LIVING_MIND_ROOT = REPO_ROOT.parent / "living-mind"
if str(LIVING_MIND_ROOT) not in sys.path:
    sys.path.insert(0, str(LIVING_MIND_ROOT))
WAYFARING_CL = pathlib.Path(
    os.environ.get(
        "WAYFARING_CL_ROOT",
        str(REPO_ROOT.parents[1] / "wayfaring" / "06_intelligence" / "coherence_lattice"),
    )
)
E6_CODE_DIR = REPO_ROOT / "experiments" / "zero_nn_platonic_plm"
if str(E6_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(E6_CODE_DIR))

from exp_zero_nn_scaling_laws import (
    V_GPT2,
    eval_procrustes_top1_top10,
    norm_rows,
    pool_sif,
)
import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0


def score_dualistic_4lag_val_ppl(
    hd: np.lib.npyio.NpzFile,
    val_tokens: np.ndarray,
    n_docs: int = 20,
    seq_len: int = 401,
) -> Dict:
    """
    Evaluate exact 4-lag Dualistic Amari (m-flat Fisher-Rao + e-flat shifted-PPMI)
    + Wave 30 Inverse-Entropy PoE + monotone tau(H) on sealed Non-Wiki 200M `val_tokens`.
    """
    from living_mind.dualistic_language import DualisticLagChart

    p1 = hd["p1"].astype(np.float64)
    log_p1 = np.log(np.maximum(p1, 1e-12)).astype(np.float32)
    V = p1.size

    # Verify strict living-mind DualisticLagChart constructor compatibility on all 4 lags
    lags = {}
    for lag in (1, 2, 3, 4):
        u_fr = hd[f"u{lag}_fr"].astype(np.float32)
        w_fr = hd[f"w{lag}_fr"].astype(np.float32)
        u_pmi = hd[f"u{lag}_pmi"].astype(np.float32)
        w_pmi = hd[f"w{lag}_pmi"].astype(np.float32)
        # Validate ABI cleanly on small slice / full shape
        _ = DualisticLagChart(
            u_fr=u_fr[:4].astype(np.float64),
            w_fr=w_fr[:4].astype(np.float64),
            u_pmi=u_pmi[:4].astype(np.float64),
            w_pmi=w_pmi[:4].astype(np.float64),
            lag=lag,
        )
        lags[lag] = (u_fr, w_fr, u_pmi, w_pmi)

    # Standard Wave 6A/14B lag weights (strictly fixed, zero tuning on val!)
    a_fr = {1: 0.55, 2: 0.25, 3: 0.12, 4: 0.08}
    b_pmi = {1: 0.65, 2: 0.30, 3: 0.18, 4: 0.12}

    nll_dual_list = []
    nll_unif_list = []
    nll_invh_list = []
    nll_tau_list = []

    n_docs = min(n_docs, val_tokens.shape[0])
    seq_len = min(seq_len, val_tokens.shape[1])

    for d in range(n_docs):
        seq = val_tokens[d, :seq_len].astype(np.int64)
        T = seq.size - 1
        targ = seq[1:]

        # Compute Dualistic Amari m-flat Fisher-Rao ratio & e-flat PMI energy strictly causally
        r_fr = np.ones((T, V), dtype=np.float32)
        e_pmi = np.zeros((T, V), dtype=np.float32)
        for lag in (1, 2, 3, 4):
            if T < lag:
                continue
            u_fr, w_fr, u_pmi, w_pmi = lags[lag]
            src = seq[: T - lag + 1]
            r_fr[lag - 1 :] += a_fr[lag] * (u_fr[src] @ w_fr.T)
            e_pmi[lag - 1 :] += b_pmi[lag] * (u_pmi[src] @ w_pmi.T)

        log_r_fr = np.log(np.maximum(r_fr, 1e-4))
        logits = log_p1[None, :] + 0.55 * log_r_fr + 0.55 * e_pmi
        m = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - m)
        Z = ex.sum(axis=1, keepdims=True)
        log_p_glob = (logits - m) - np.log(Z)
        p_glob = ex / Z
        H_glob = -np.sum(p_glob * log_p_glob, axis=1)

        nll_dual_list.append(float((-log_p_glob[np.arange(T), targ]).mean()))

        # Strictly causal within-document C1 recency ring + Wave 30 InvH PoE + tau(H)
        counts = np.zeros(V, dtype=np.float64)
        u_nll = 0.0
        ih_nll = 0.0
        iht_nll = 0.0
        prev = seq[:-1]
        for t in range(T):
            counts *= 0.992
            counts[prev[t]] += 1.0
            c_tot = counts.sum()
            p_doc = (counts + 0.02 * p1 * (c_tot + 5.0)) / (c_tot + 0.02 * (c_tot + 5.0))
            log_p_doc = np.log(np.maximum(p_doc, 1e-12))
            H_doc = float(-np.sum(p_doc * log_p_doc))

            lg_u = 0.88 * log_p_glob[t] + 0.12 * log_p_doc
            lg_u -= lg_u.max()
            u_nll += float(-(lg_u[targ[t]] - np.log(np.exp(lg_u).sum())))

            inv_g = 1.0 / max(float(H_glob[t]), 0.5)
            inv_d = 0.22 / max(H_doc, 0.5)
            wg = inv_g / (inv_g + inv_d)
            wd = inv_d / (inv_g + inv_d)
            lg_ih = wg * log_p_glob[t] + wd * log_p_doc
            lg_ih -= lg_ih.max()
            ih_nll += float(-(lg_ih[targ[t]] - np.log(np.exp(lg_ih).sum())))

            h_norm = min(max((float(H_glob[t]) - 3.0) / 5.0, 0.0), 1.0)
            tau_h = 1.08 - 0.16 * h_norm
            lg_t = tau_h * lg_ih
            lg_t -= lg_t.max()
            iht_nll += float(-(lg_t[targ[t]] - np.log(np.exp(lg_t).sum())))

        nll_unif_list.append(u_nll / T)
        nll_invh_list.append(ih_nll / T)
        nll_tau_list.append(iht_nll / T)

    return {
        "n_docs": n_docs,
        "n_tokens": n_docs * (seq_len - 1),
        "dualistic_4lag_ppl": round(float(math.exp(np.mean(nll_dual_list))), 2),
        "dualistic_4lag_nll": round(float(np.mean(nll_dual_list)), 4),
        "unif_poe_ppl": round(float(math.exp(np.mean(nll_unif_list))), 2),
        "wave30_invH_poe_ppl": round(float(math.exp(np.mean(nll_invh_list))), 2),
        "wave30_invH_tau_ppl": round(float(math.exp(np.mean(nll_tau_list))), 2),
        "wave30_wins_vs_unif": f"{sum(1 for a, b in zip(nll_tau_list, nll_unif_list) if a < b)}/{n_docs}",
    }


def probe_neighborhoods(Z: np.ndarray, tok, words: List[str], top_k: int = 8) -> Dict[str, List[str]]:
    Zn = norm_rows(Z.astype(np.float32))
    out = {}
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        if not ids:
            continue
        tid = ids[0]
        sims = Zn @ Zn[tid]
        sims[tid] = -2.0
        top = np.argsort(-sims)[:top_k]
        out[w] = [f"{tok.decode([int(i)])!r} ({float(sims[i]):.3f})" for i in top]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-id", type=str, required=True)
    ap.add_argument("--atlas-dir", type=pathlib.Path, default=None, help="Optional explicit atlas directory override")
    args = ap.parse_args()
    t0 = time.perf_counter()

    atlas_dir = args.atlas_dir if args.atlas_dir is not None else (REPO_ROOT / "atlases" / args.atlas_id)
    manifest = json.loads((atlas_dir / "manifest.json").read_text())
    mf = np.load(atlas_dir / "atlas_manifold_v2.npz", allow_pickle=False)
    hd = np.load(atlas_dir / "atlas_highdim_v2.npz", allow_pickle=False)
    p1 = mf["p1"].astype(np.float64)

    cache_lm = pathlib.Path.home() / ".cache" / "living_mind_nonwiki_corpora"
    e6_dir = WAYFARING_CL / "experiments/zero_nn_platonic_plm/cache"
    emb7_dir = WAYFARING_CL / "standalone/platonic_rotation_repo/embeddings"

    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    gpt2_model = AutoModel.from_pretrained("gpt2", local_files_only=True)
    W_gpt2 = gpt2_model.wte.weight.detach().numpy().astype(np.float64)
    del gpt2_model

    # Top 10K active words split (8K train / 2K held-out)
    top10k = np.argsort(-p1)[:10_000]
    rng_w = np.random.default_rng(12345)
    pw = rng_w.permutation(top10k)
    word_tr, word_te = np.sort(pw[:8000]), np.sort(pw[8000:])

    # 7 Embedders corpus (600 held-out sentences)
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
        s_tr_l.extend(p[:140].tolist()); s_te_l.extend(p[140:].tolist())
    s_tr, s_te = np.sort(s_tr_l), np.sort(s_te_l)

    # 5 Flagship LLMs (E6 v4 exact split)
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

    print(f"=== BENCHMARKING ATLAS '{args.atlas_id}' ({manifest['total_tokens']:,} tokens) ===", flush=True)
    geom_results = {}
    for gkey in ("z_spec_d512", "z_spec_d768", "z_spec_d1024", "z_spec_d1536", "z_cc_d512"):
        if gkey not in mf:
            continue
        W_D = mf[gkey].astype(np.float64)
        D = W_D.shape[1]
        gpt2 = eval_procrustes_top1_top10(W_D[word_tr], W_D[word_te], W_gpt2[word_tr], W_gpt2[word_te], d_proj=min(D, 768))
        Z_sent = pool_sif(W_D, p1, c_toks, a_sif=1e-4)
        embs_out = {
            ek: eval_procrustes_top1_top10(Z_sent[s_tr], Z_sent[s_te], H_e[s_tr], H_e[s_te], d_proj=min(D, 512))
            for ek, H_e in emb_targets.items()
        }
        Z_u = pool_sif(W_D, p1, toks_unred, a_sif=1e-4)
        Z_r = pool_sif(W_D, p1, toks_red, a_sif=1e-4)
        Z_s = pool_sif(W_D, p1, toks_subj, a_sif=1e-4)
        llm_out = {}
        d_projs = (256, 192, 512) if D >= 1024 else (256, 192)
        for dp in d_projs:
            d_use = min(D, dp)
            per_m = {}
            for mk, (H_tr, H_te) in llm_H.items():
                per_m[mk] = {
                    "unred": eval_procrustes_top1_top10(Z_u[e_tr], Z_u[e_te], H_tr, H_te, d_proj=d_use),
                    "red": eval_procrustes_top1_top10(Z_r[e_tr], Z_r[e_te], H_tr, H_te, d_proj=d_use),
                    "subj": eval_procrustes_top1_top10(Z_s[e_tr], Z_s[e_te], H_tr, H_te, d_proj=d_use),
                }
            llm_out[f"d_proj_{dp}"] = {
                "unred_t1": round(float(np.mean([v["unred"]["top1"] for v in per_m.values()])), 2),
                "unred_t10": round(float(np.mean([v["unred"]["top10"] for v in per_m.values()])), 2),
                "red_t1": round(float(np.mean([v["red"]["top1"] for v in per_m.values()])), 2),
                "red_t10": round(float(np.mean([v["red"]["top10"] for v in per_m.values()])), 2),
                "subj_t1": round(float(np.mean([v["subj"]["top1"] for v in per_m.values()])), 2),
                "subj_t10": round(float(np.mean([v["subj"]["top10"] for v in per_m.values()])), 2),
                "llama_unred_t1": per_m["llama3_8b"]["unred"]["top1"],
                "llama_unred_t10": per_m["llama3_8b"]["unred"]["top10"],
            }
        geom_results[gkey] = {"D": D, "gpt2": gpt2, "embedders": embs_out, "llm5": llm_out}
        print(
            f"  [{gkey:12s}] GPT-2={gpt2['top1']:5.2f}/{gpt2['top10']:5.2f}% | "
            f"OAI={embs_out['openai_3_large']['top1']:5.2f}/{embs_out['openai_3_large']['top10']:5.2f}% | "
            f"5-LLM d192 U={llm_out['d_proj_192']['unred_t1']:5.2f}/{llm_out['d_proj_192']['unred_t10']:5.2f}% "
            f"d256 U={llm_out['d_proj_256']['unred_t1']:5.2f}/{llm_out['d_proj_256']['unred_t10']:5.2f}% "
            f"R={llm_out['d_proj_256']['red_t1']:5.2f}/{llm_out['d_proj_256']['red_t10']:5.2f}% "
            f"S={llm_out['d_proj_256']['subj_t1']:5.2f}/{llm_out['d_proj_256']['subj_t10']:5.2f}%",
            flush=True,
        )

    # Sealed Non-Wiki 200M Val PPL via Dualistic Amari 4-Lag + Wave 30 InvH PoE
    val_tokens = np.load(cache_lm / "clean_nonwiki_corpus_200m_v1.npz", allow_pickle=False)["val_tokens"]
    ppl_res = score_dualistic_4lag_val_ppl(hd, val_tokens, n_docs=20, seq_len=401)
    print(f"  [Sealed Non-Wiki Val PPL] Dualistic-4Lag={ppl_res['dualistic_4lag_ppl']} | UnifPoE={ppl_res['unif_poe_ppl']} | Wave30-InvH={ppl_res['wave30_invH_poe_ppl']} | Wave30-InvH+tau={ppl_res['wave30_invH_tau_ppl']} ({ppl_res['wave30_wins_vs_unif']})", flush=True)

    # First-person "I" & Lean 4 neighborhood hygiene probe
    probes = probe_neighborhoods(mf["z_spec_d768"], tok, [" I", " myself", " wonder", " remember", " theorem", " manifold", " lemma"])
    print("  [Neighborhood Probes on z_spec_d768]:", flush=True)
    for k, v in probes.items():
        print(f"    {k!r:12s} -> {', '.join(v[:6])}", flush=True)

    receipt = {
        "atlas_id": args.atlas_id,
        "total_tokens": manifest["total_tokens"],
        "domain_mix_tokens": manifest["domain_mix_tokens"],
        "boilerplate_filter_hits": manifest["boilerplate_filter_hits"],
        "geometries": geom_results,
        "sealed_nonwiki_val_ppl": ppl_res,
        "neighborhood_probes": probes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rec_path = atlas_dir / "benchmark_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    manifest["benchmark_receipt"] = {
        "file": "benchmark_receipt.json",
        "sha256": hashlib.sha256(rec_path.read_bytes()).hexdigest(),
        "summary": {
            "z_spec_d768_gpt2_t10": geom_results["z_spec_d768"]["gpt2"]["top10"],
            "z_spec_d768_oai_t10": geom_results["z_spec_d768"]["embedders"]["openai_3_large"]["top10"],
            "z_spec_d768_5llm_d192_u_t10": geom_results["z_spec_d768"]["llm5"]["d_proj_192"]["unred_t10"],
            "z_spec_d768_5llm_d256_u_t10": geom_results["z_spec_d768"]["llm5"]["d_proj_256"]["unred_t10"],
            "z_spec_d1024_5llm_d256_u_t10": geom_results.get("z_spec_d1024", {}).get("llm5", {}).get("d_proj_256", {}).get("unred_t10"),
            "z_spec_d1536_5llm_d256_u_t10": geom_results.get("z_spec_d1536", {}).get("llm5", {}).get("d_proj_256", {}).get("unred_t10"),
            "z_cc_d512_oai_t10": geom_results.get("z_cc_d512", {}).get("embedders", {}).get("openai_3_large", {}).get("top10"),
            "dualistic_4lag_val_ppl": ppl_res["dualistic_4lag_ppl"],
            "wave30_invH_tau_val_ppl": ppl_res["wave30_invH_tau_ppl"],
        },
    }
    (atlas_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== BENCHMARK COMPLETE in {receipt['elapsed_s']}s -> {rec_path} ===", flush=True)


if __name__ == "__main__":
    main()
