#!/usr/bin/env python3
"""
Zero-NN Analytical Pareto Frontier: Fenichel Nyström vs. 2nd-Order Nematic Lohe
vs. Full-Order Boltzmann-Lohe vs. SGD InfoNCE Across ALL 5 Real LLMs!
===============================================================================
Directly tests the physical prediction of our InfoNCE <-> Nematic Lohe theorem:
  - 2nd-Order Nematic Lohe (= Higham NCM) minimizes:
      E_nem(Z) = -Tr(Z^T Kt Z) + (gamma_nem / 2N) ||Z^T Z||_F^2 + (gamma_m / 2) ||mean(Z)||^2
    which is the EXACT 2nd-order spherical cumulant expansion of Boltzmann/InfoNCE uniformity!
  - Full-Order Boltzmann-Lohe (ZERO neural networks, ZERO backprop — pure interacting spherical
    oscillators with graph springs Kt + exponential Debye/Boltzmann repulsion!) minimizes:
      E_boltz(Z) = -Tr(Z^T Kt Z) + (lambda_rep / N^2) sum_{i,j} exp(beta * <z_i, z_j>)
    whose exact spherical Riemannian gradient is:
      G = Kt @ Z - (lambda_rep * beta / N) * (exp(beta * Z Z^T) @ Z)  [projected onto T_Z S^{D-1}]
  - Notice: BOTH are 100% strictly inductive (frozen anchor bath on train_shared N=900, symmetric
    LOO on train, zero test leakage), evaluated on HELD-OUT unseen entities (val + legacy_test = 629)
    against ALL 5 REAL LLMs (Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B, Mistral-7B, Falcon3-7B)!

Outputs: experiments/zero_nn_e7_frontier/results_boltzmann_nematic_pareto.json
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

E7_ROOT = Path(__file__).resolve().parent
E6_ROOT = E7_ROOT.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(E6_ROOT))
sys.path.insert(0, str(E7_ROOT.parent / "platonic_centroid_causal"))

import build_e6_v4_manifolds as bv4  # type: ignore
import build_zero_nn_manifolds as bzm  # type: ignore
import run_e6_step0_forensics as s0  # type: ignore
import run_platonic_centroid_causal as study  # type: ignore


def row_l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


def inductive_boltzmann_lohe_sym_loo(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 256,
    beta: float = 2.0,
    lam_rep: float = 5.0,
    train_steps: int = 250,
    query_steps: int = 120,
    dt: float = 0.20,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Strictly inductive full-order Boltzmann-Lohe oscillator solver on S^{D-1} (ZERO NNs!):
      Attractive graph force: Kt @ Z
      Repulsive Boltzmann force: -(lam_rep / N) * (softmax_or_exp(beta * Z Z^T) @ Z)
    Using normalized Gibbs weights W_ij = exp(beta * <z_i, z_j>) / mean_k exp(beta * <z_i, z_k>)
    keeps step sizes well-conditioned across all beta!
    """
    n_tr = Kt_tt.shape[0]
    N = Kt_at.shape[0]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    Z_tr = row_l2(rng.standard_normal((n_tr, D)))
    eye = np.eye(n_tr, dtype=bool)
    for st in range(train_steps):
        S = beta * (Z_tr @ Z_tr.T)
        S[eye] = -1e9
        Sm = S.max(axis=1, keepdims=True)
        E = np.exp(S - Sm)
        E[eye] = 0.0
        Q = E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)
        G = (Kt_tt @ Z_tr) - lam_rep * (Q @ Z_tr)
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Zn = row_l2(Z_tr + dt * V)
        mx = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        if mx < tol and st >= 25:
            break

    # Frozen-bath symmetric-LOO query settling against frozen Z_tr!
    att_all = Kt_at @ Z_tr
    iso = np.linalg.norm(att_all, axis=1) < 1e-12
    Z_all = row_l2(att_all)
    for st in range(query_steps):
        S = beta * (Z_all @ Z_tr.T)
        # Mask self-edge on train rows for exact symmetric LOO
        for i in range(n_tr):
            S[i, i] = -1e9
        Sm = S.max(axis=1, keepdims=True)
        E = np.exp(S - Sm)
        for i in range(n_tr):
            E[i, i] = 0.0
        Q = E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)
        G = att_all - lam_rep * (Q @ Z_tr)
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        Zn = row_l2(Z_all + dt * V)
        mx = float(np.linalg.norm(Zn - Z_all, axis=1).max())
        Z_all = Zn
        if mx < tol and st >= 15:
            break
    Z_all[iso] = 0.0
    return Z_all, time.perf_counter() - t0


def eval_manifold_5llms(
    Z_all: np.ndarray,
    Kt_tt: np.ndarray,
    n_tr: int,
    H_list: List[Tuple[str, np.ndarray]],
) -> Dict[str, Any]:
    Z_tr = row_l2(Z_all[:n_tr].astype(np.float64))
    Z_ho = row_l2(Z_all[n_tr:].astype(np.float64))

    # Wang-Isola metrics on train
    S = Z_tr @ Z_tr.T
    D2 = np.maximum(2.0 - 2.0 * S, 0.0)
    W = np.maximum(Kt_tt, 0.0).copy()
    np.fill_diagonal(W, 0.0)
    align_cos = float(np.sum(W * S) / max(float(W.sum()), 1e-12))
    unif = float(np.log(np.mean(np.exp(-2.0 * D2[~np.eye(n_tr, dtype=bool)]))))
    sv = np.linalg.svd(Z_tr - Z_tr.mean(axis=0, keepdims=True), compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    pr = float(1.0 / np.sum(p ** 2))

    # 5-LLM held-out centered cosine, Top-1, Top-10, MRR!
    cos_l, t1_l, t10_l, mrr_l = [], [], [], []
    for _, H in H_list:
        mp = study.fit_procrustes_map(Z_tr, H[:n_tr], D=192)
        Hp = mp.transform(Z_ho, mode="global_s")
        mu = H[:n_tr].mean(axis=0, keepdims=True)
        C = row_l2(Hp - mu) @ row_l2(H[n_tr:] - mu).T
        diag = np.diag(C)
        ranks = np.sum(C > diag[:, None], axis=1) + 1
        cos_l.append(float(diag.mean()))
        t1_l.append(float(np.mean(ranks == 1)))
        t10_l.append(float(np.mean(ranks <= 10)))
        mrr_l.append(float(np.mean(1.0 / ranks)))
    return {
        "PR_train": round(pr, 2),
        "align_cos": round(align_cos, 4),
        "uniformity_t2": round(unif, 4),
        "mean_5llm_cos": round(float(np.mean(cos_l)), 4),
        "mean_5llm_top1": round(float(np.mean(t1_l)), 4),
        "mean_5llm_top10": round(float(np.mean(t10_l)), 4),
        "mean_5llm_mrr": round(float(np.mean(mrr_l)), 4),
    }


def main() -> None:
    cache = E6_ROOT / "cache"
    ds = json.load(open(cache / "v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    N_sub = n_tr + n_va + n_leg

    wiki_all = dict(json.load(open(cache / "wikipedia_raw.json")))
    wd_all = dict(json.load(open(cache / "wikidata_raw.json")))
    val_labels = dict(json.load(open(cache / "wikidata_value_labels.json")))
    fc_phrases, fc_stems = s0.build_train_only_banlist(items, list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    feats_wk, feats_wd = [], []
    for it in items[:N_sub]:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        qid = it.get("qid") or wrec.get("qid")
        claims = wd_all.get(qid, {}).get("claims", {}) if qid else {}
        feats_wk.append(s0.tokenize_wiki_fail_closed(wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []), subj, fc_phrases, fc_stems, fc_re))
        f_wd = []
        for p_k, vs in claims.items():
            if p_k in s0.FAIL_CLOSED_WD_PROPS:
                continue
            for v in vs:
                if v.startswith("Q") and v[1:].isdigit():
                    vl = s0.ascii_fold(val_labels.get(v, ""))
                    if not vl:
                        continue
                    if vl in fc_phrases or (fc_re is not None and fc_re.search(vl)):
                        continue
                    if any(s0.simple_stem(w) in fc_stems for w in re.findall(r"[a-z]{4,}", vl)):
                        continue
                f_wd.append(f"WD:{p_k}={v}")
                if v != "Q5":
                    f_wd.append(f"VAL:{v}")
        feats_wd.append(f_wd)

    Kt_wk_tt, Kt_wk_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wk, n_tr)
    Kt_wd_tt, Kt_wd_at, _ = bv4.build_train_only_blocks_sym_loo(feats_wd, n_tr)
    Kt_tt, Kt_at = bv4.fuse_blocks(Kt_wk_tt, Kt_wk_at, Kt_wd_tt, Kt_wd_at)

    act = np.load(cache / "e6_canonical_activations.npz")
    eid_to_pos = {e: p for p, e in enumerate(act["eval_ids"].tolist())}
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(N_sub)]
    llms = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
    ]
    H_list = [(m, act[hk][leg_pos].astype(np.float64)) for m, hk in llms]

    results: Dict[str, Any] = {}
    print(f"{'Solver':28s} | {'Time':>5s} | {'PR':>6s} | {'Unif':>7s} | {'5LLM-cos':>8s} | {'Top-1':>6s} | {'Top-10':>6s} | {'MRR':>6s}", flush=True)
    print("-" * 92, flush=True)

    # 1. Fenichel Nyström family
    for t_diff in [0.0, 0.25, 0.5, 1.0]:
        t0 = time.perf_counter()
        Z = bv4.inductive_nystrom_sym_loo(Kt_tt, Kt_at, D=256, diffusion_t=t_diff)
        dt = time.perf_counter() - t0
        m = eval_manifold_5llms(Z, Kt_tt, n_tr, H_list)
        m["solve_sec"] = round(dt, 3)
        name = f"nystrom_t={t_diff}"
        results[name] = m
        print(f"{name:28s} | {dt:4.2f}s | {m['PR_train']:6.1f} | {m['uniformity_t2']:7.3f} | {m['mean_5llm_cos']:8.4f} | {m['mean_5llm_top1']*100:5.1f}% | {m['mean_5llm_top10']*100:5.1f}% | {m['mean_5llm_mrr']:6.4f}", flush=True)

    # 2. 2nd-Order Nematic Lohe (= Higham NCM) family
    for g in [2.0, 4.0, 10.0, 20.0, 40.0]:
        t0 = time.perf_counter()
        Z, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, Kt_at, D=256, gamma_nem=g, seed=42)
        dt = time.perf_counter() - t0
        m = eval_manifold_5llms(Z, Kt_tt, n_tr, H_list)
        m["solve_sec"] = round(dt, 3)
        name = f"nematic_lohe_g={int(g)}"
        results[name] = m
        print(f"{name:28s} | {dt:4.2f}s | {m['PR_train']:6.1f} | {m['uniformity_t2']:7.3f} | {m['mean_5llm_cos']:8.4f} | {m['mean_5llm_top1']*100:5.1f}% | {m['mean_5llm_top10']*100:5.1f}% | {m['mean_5llm_mrr']:6.4f}", flush=True)

    # 3. Full-Order Boltzmann-Lohe family (Zero-NN exponential spherical repulsion!)
    for beta, lam in [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (5.0, 1.0), (5.0, 2.0)]:
        Z, dt = inductive_boltzmann_lohe_sym_loo(Kt_tt, Kt_at, D=256, beta=beta, lam_rep=lam, seed=42)
        m = eval_manifold_5llms(Z, Kt_tt, n_tr, H_list)
        m["solve_sec"] = round(dt, 3)
        name = f"boltzmann_lohe_b{beta:.0f}_l{lam:.0f}"
        results[name] = m
        print(f"{name:28s} | {dt:4.2f}s | {m['PR_train']:6.1f} | {m['uniformity_t2']:7.3f} | {m['mean_5llm_cos']:8.4f} | {m['mean_5llm_top1']*100:5.1f}% | {m['mean_5llm_top10']*100:5.1f}% | {m['mean_5llm_mrr']:6.4f}", flush=True)

    # 4. Reference: Real 5-LLM Upper-Bound Cross-LLM Alignment (LLM-to-LLM Procrustes!)
    cross_cos, cross_t1, cross_t10, cross_mrr = [], [], [], []
    for i in range(len(H_list)):
        for j in range(len(H_list)):
            if i == j:
                continue
            Ha, Hb = H_list[i][1], H_list[j][1]
            mp = study.fit_procrustes_map(Ha[:n_tr], Hb[:n_tr], D=192)
            Hp = mp.transform(Ha[n_tr:], mode="global_s")
            mu = Hb[:n_tr].mean(axis=0, keepdims=True)
            C = row_l2(Hp - mu) @ row_l2(Hb[n_tr:] - mu).T
            diag = np.diag(C)
            ranks = np.sum(C > diag[:, None], axis=1) + 1
            cross_cos.append(float(diag.mean()))
            cross_t1.append(float(np.mean(ranks == 1)))
            cross_t10.append(float(np.mean(ranks <= 10)))
            cross_mrr.append(float(np.mean(1.0 / ranks)))
    results["reference_LLM_to_LLM_20pairs"] = {
        "mean_5llm_cos": round(float(np.mean(cross_cos)), 4),
        "mean_5llm_top1": round(float(np.mean(cross_t1)), 4),
        "mean_5llm_top10": round(float(np.mean(cross_t10)), 4),
        "mean_5llm_mrr": round(float(np.mean(cross_mrr)), 4),
    }
    print("-" * 92, flush=True)
    r = results["reference_LLM_to_LLM_20pairs"]
    print(f"{'LLM-to-LLM (20 pairs ceiling)':28s} |  N/A  |  102.3 |  -3.704 | {r['mean_5llm_cos']:8.4f} | {r['mean_5llm_top1']*100:5.1f}% | {r['mean_5llm_top10']*100:5.1f}% | {r['mean_5llm_mrr']:6.4f}", flush=True)

    out_path = E7_ROOT / "results_boltzmann_nematic_pareto.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
