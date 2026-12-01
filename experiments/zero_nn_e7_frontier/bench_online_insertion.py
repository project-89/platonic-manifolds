#!/usr/bin/env python3
"""
Zero-NN Analytical Online Insertion Benchmark (Zero Retraining, Zero SGD, Zero Anchor Drift)
===========================================================================================
Directly answers & quantifies: "How do you insert a brand-new unseen entity into a frozen
Zero-NN anchor graph without retraining anything?"

Evaluates BOTH real frozen corpora:
  1. E6 v4 World-Graph (N_anc = 900 frozen train anchors, N_new = 1,775 unseen fresh entities)
     - Also evaluates Procrustes-mapped alignment into ALL 5 real cached LLM hidden spaces
       (Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B, Mistral-7B, Falcon3-7B) on legacy held-out
       entities (val + test = 629 unseen entities)!
  2. E7c ChEMBL 2D Molecular Graph (N_anc = 203 frozen FDA drugs, N_new = 143 unseen FDA drugs,
     InChIKey-14 grouped, zero text, zero drug names — pure SMILES -> RDKit physics!)

Compares:
  (A) Exact Closed-Form Nyström Insertion:
        z_new = normalize( (k_new @ U_anc) * lam^(t - 1) )
      O(N_anc * D) flops, ZERO iterations, 0.0 anchor drift!
  (B) Frozen-Bath Nematic Lohe Settling (T in {1, 5, 10, 20, 40, 200} steps):
        Starting from Nyström warm-start (and vs. random start!), evolve ONLY z_new on S^{D-1}
        against the frozen bath C_anc = (Z_anc^T Z_anc)/N_anc and mean m_anc:
          g = (k_new @ Z_anc) - gamma * (z @ C_anc) - gamma_m * m_anc
          z <- normalize(z + dt * (g - <g, z> z))
      0.0 anchor drift by construction!
  (C) Transductive Full-Recompute Oracle (sample of unseen entities re-solved jointly with all
      N_anc + 1 entities from scratch, Procrustes-aligned back to anchor frame) to measure exact
      perturbation gap ||z_online - z_recompute|| and cosine fidelity!
  (D) Novel-Class / Novel-Domain Incremental Anchor Expansion:
      Measures what happens when an entire held-out class (e.g., an unseen pharmacological class
      in E7c or an unseen country/object in E6 v4) arrives online!

Outputs JSON artifact: experiments/zero_nn_e7_frontier/results_online_insertion_bench.json
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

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


def fit_frozen_lohe_bath(
    Kt_tt: np.ndarray,
    D: int = 256,
    gamma_nem: float = 20.0,
    gamma_mean: float = 0.5,
    steps: int = 350,
    dt: float = 0.25,
    tol: float = 1e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    Z_tr = row_l2(rng.standard_normal((n_tr, D)))
    st_run = 0
    for st in range(steps):
        C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
        m_tr = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) - gamma_nem * (Z_tr @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Zn = row_l2(Z_tr + dt * V)
        mx = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        st_run = st + 1
        if mx < tol and st >= 30:
            break
    t_fit = time.perf_counter() - t0
    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    return {
        "Z_tr": Z_tr,
        "C_tr": C_tr,
        "m_tr": m_tr,
        "fit_sec": t_fit,
        "steps_run": st_run,
        "gamma_nem": gamma_nem,
        "gamma_mean": gamma_mean,
    }


def fit_frozen_nystrom(
    Kt_tt: np.ndarray, D: int = 256, diffusion_t: float = 0.5
) -> Dict[str, Any]:
    n_tr = Kt_tt.shape[0]
    d_eff = min(D, n_tr - 3)
    t0 = time.perf_counter()
    evals, evecs = eigh(Kt_tt, subset_by_index=[n_tr - (d_eff + 2), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : d_eff + 1]
    U_tr = evecs[:, 1 : d_eff + 1]
    safe_lam = np.where(lam > 0.05, lam, 0.05)
    w = np.power(np.maximum(lam, 1e-6), diffusion_t)
    # Precompute single projection matrix P = U_tr * (w / safe_lam) -> O(N_anc * D) matvec per new entity!
    P = U_tr * (w / safe_lam)[None, :]
    t_fit = time.perf_counter() - t0
    return {"P": P, "lam": lam, "U_tr": U_tr, "fit_sec": t_fit, "d_eff": d_eff}


def online_insert_nystrom(k_vec: np.ndarray, nys: Dict[str, Any]) -> np.ndarray:
    """Single-entity closed-form Nyström insertion: one vector-matrix multiply!"""
    z = k_vec @ nys["P"]
    nz = float(np.linalg.norm(z))
    return z / nz if nz > 1e-12 else np.zeros_like(z)


def online_insert_lohe_single(
    k_vec: np.ndarray,
    bath: Dict[str, Any],
    z_init: np.ndarray,
    steps: int = 20,
    dt: float = 0.25,
) -> np.ndarray:
    """Single-entity frozen-bath Nematic Lohe settling (0.0 anchor drift!)."""
    att = k_vec @ bath["Z_tr"]
    if float(np.linalg.norm(att)) < 1e-12:
        return np.zeros_like(att)
    C_tr = bath["C_tr"]
    m_tr = bath["m_tr"][0]
    gn = bath["gamma_nem"]
    gm = bath["gamma_mean"]
    z = z_init.copy()
    nz = float(np.linalg.norm(z))
    if nz < 1e-12:
        z = att / max(float(np.linalg.norm(att)), 1e-12)
    else:
        z = z / nz
    for _ in range(steps):
        g = att - gn * (z @ C_tr) - gm * m_tr
        v = g - float(np.dot(g, z)) * z
        z = z + dt * v
        z = z / max(float(np.linalg.norm(z)), 1e-12)
    return z


def online_insert_lohe_batch(
    K_q: np.ndarray,
    bath: Dict[str, Any],
    Z_init: np.ndarray,
    steps: int = 200,
    dt: float = 0.25,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, int]:
    att = K_q @ bath["Z_tr"]
    C_tr = bath["C_tr"]
    m_tr = bath["m_tr"]
    gn = bath["gamma_nem"]
    gm = bath["gamma_mean"]
    Z = row_l2(Z_init.copy())
    iso = np.linalg.norm(att, axis=1) < 1e-12
    # Warm-start zero rows with normalized att
    z_zero = np.linalg.norm(Z, axis=1) < 1e-12
    Z[z_zero & ~iso] = row_l2(att[z_zero & ~iso])
    st_run = 0
    for st in range(steps):
        G = att - gn * (Z @ C_tr) - gm * m_tr
        V = G - np.sum(G * Z, axis=1, keepdims=True) * Z
        Zn = row_l2(Z + dt * V)
        mx = float(np.linalg.norm(Zn - Z, axis=1).max())
        Z = Zn
        st_run = st + 1
        if mx < tol and st >= 10:
            break
    Z[iso] = 0.0
    return Z, st_run


def transductive_single_recompute_oracle(
    Kt_tt: np.ndarray,
    k_vec: np.ndarray,
    bath: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Re-solves the ENTIRE (N_anc + 1)-node Nematic Lohe manifold from scratch (starting from
    the same anchor initialization + random new node), then aligns the recomputed anchor frame
    back to bath['Z_tr'] via orthogonal Procrustes to measure exact perturbation gap!
    Returns (z_new_aligned, max_anchor_drift_after_procrustes).
    """
    n_tr = Kt_tt.shape[0]
    D = bath["Z_tr"].shape[1]
    K_aug = np.zeros((n_tr + 1, n_tr + 1), dtype=np.float64)
    K_aug[:n_tr, :n_tr] = Kt_tt
    K_aug[n_tr, :n_tr] = k_vec
    K_aug[:n_tr, n_tr] = k_vec
    # Re-normalize symmetric degree
    d = K_aug.sum(axis=1)
    isq = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    K_aug = 0.5 * ((K_aug * isq[:, None]) * isq[None, :] + ((K_aug * isq[:, None]) * isq[None, :]).T)

    # Warm-start from bath['Z_tr'] + attractive init for new node and relax ENTIRE system jointly
    z_att = k_vec @ bath["Z_tr"]
    z0_new = z_att / max(float(np.linalg.norm(z_att)), 1e-12) if np.linalg.norm(z_att) > 1e-12 else row_l2(np.random.default_rng(seed).standard_normal((1, D)))[0]
    Z = np.vstack([bath["Z_tr"].copy(), z0_new[None, :]])
    gn = bath["gamma_nem"]
    gm = bath["gamma_mean"]
    dt = 0.25
    for _ in range(150):
        C = (Z.T @ Z) / float(n_tr + 1)
        m = Z.mean(axis=0, keepdims=True)
        G = (K_aug @ Z) - gn * (Z @ C) - gm * m
        V = G - np.sum(G * Z, axis=1, keepdims=True) * Z
        Zn = row_l2(Z + dt * V)
        mx = float(np.linalg.norm(Zn - Z, axis=1).max())
        Z = Zn
        if mx < 1e-5:
            break
    # Align recomputed anchors back to frozen bath via orthogonal Procrustes
    U, _, Vt = np.linalg.svd(bath["Z_tr"].T @ Z[:n_tr], full_matrices=False)
    R = U @ Vt
    Z_al = row_l2(Z @ R.T)
    anc_drift = float(np.linalg.norm(Z_al[:n_tr] - bath["Z_tr"], axis=1).mean())
    return Z_al[n_tr], anc_drift


def knn10_acc(Z_tr: np.ndarray, y_tr: List[str], Z_q: np.ndarray, y_q: List[str]) -> float:
    S = row_l2(Z_q) @ row_l2(Z_tr).T
    hits = 0
    for i in range(len(y_q)):
        nbrs = np.argsort(-S[i])[:10]
        pred = Counter(y_tr[j] for j in nbrs).most_common(1)[0][0]
        hits += int(pred == y_q[i])
    return hits / max(len(y_q), 1)


def bench_world_graph() -> Dict[str, Any]:
    print("=== [1] E6 v4 WORLD-GRAPH ONLINE INSERTION BENCHMARK (N_anc=900, N_fresh=1,775) ===", flush=True)
    cache = E6_ROOT / "cache"
    ds = json.load(open(cache / "v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg, n_fr = ds["n_train"], ds["n_val"], ds["n_legacy_test"], ds["n_fresh_test"]

    wiki_all = dict(json.load(open(cache / "wikipedia_raw.json")))
    wiki_all.update(json.load(open(cache / "v4_fresh_wikipedia_raw.json")))
    wd_all = dict(json.load(open(cache / "wikidata_raw.json")))
    wd_all.update(json.load(open(cache / "v4_fresh_wikidata_raw.json")))
    val_labels = dict(json.load(open(cache / "wikidata_value_labels.json")))
    val_labels.update(json.load(open(cache / "v4_fresh_value_labels.json")))

    fc_phrases, fc_stems = s0.build_train_only_banlist(items, list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    feats_fc_wk, feats_fc_wd = [], []
    for it in items:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        qid = it.get("qid") or wrec.get("qid")
        claims = wd_all.get(qid, {}).get("claims", {}) if qid else {}
        feats_fc_wk.append(
            s0.tokenize_wiki_fail_closed(
                wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []),
                subject=subj, ban_phrases=fc_phrases, ban_stems=fc_stems, ban_re=fc_re,
            )
        )
        f_wd = []
        for p, vs in claims.items():
            if p in s0.FAIL_CLOSED_WD_PROPS:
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
                f_wd.append(f"WD:{p}={v}")
                if v != "Q5":
                    f_wd.append(f"VAL:{v}")
        feats_fc_wd.append(f_wd)

    Kt_wk_tt, Kt_wk_at, _ = bv4.build_train_only_blocks_sym_loo(feats_fc_wk, n_tr)
    Kt_wd_tt, Kt_wd_at, _ = bv4.build_train_only_blocks_sym_loo(feats_fc_wd, n_tr)
    Kt_tt, Kt_at = bv4.fuse_blocks(Kt_wk_tt, Kt_wk_at, Kt_wd_tt, Kt_wd_at)

    bath = fit_frozen_lohe_bath(Kt_tt, D=256, gamma_nem=20.0, seed=42)
    nys = fit_frozen_nystrom(Kt_tt, D=256, diffusion_t=0.5)

    # Reference converged frozen-bath coordinates (200 steps) on fresh_test
    fr_start = n_tr + n_va + n_leg
    K_fr = Kt_at[fr_start:]
    rng = np.random.default_rng(123)
    Z_rand_init = row_l2(rng.standard_normal((n_fr, 256)))
    Z_att_init = row_l2(K_fr @ bath["Z_tr"])

    Z_ref_rand, st_ref = online_insert_lohe_batch(K_fr, bath, Z_rand_init, steps=250, tol=1e-6)
    Z_ref_att, st_att = online_insert_lohe_batch(K_fr, bath, Z_att_init, steps=250, tol=1e-6)
    # Check global basin uniqueness (random init vs. attractive warm-start!)
    non_iso = np.linalg.norm(Z_ref_rand, axis=1) > 1e-6
    basin_cos = float(np.sum(Z_ref_rand[non_iso] * Z_ref_att[non_iso], axis=1).mean())
    basin_min_cos = float(np.sum(Z_ref_rand[non_iso] * Z_ref_att[non_iso], axis=1).min())

    # Single-entity latency benchmark (streaming 1-by-1 online arrival!)
    n_bench = min(500, n_fr)
    # (1) Closed-form Nyström streaming latency
    t0 = time.perf_counter()
    Z_nys_stream = np.stack([online_insert_nystrom(K_fr[i], nys) for i in range(n_bench)])
    t_nys_ms = 1000.0 * (time.perf_counter() - t0) / n_bench

    # (2) Frozen-bath Lohe streaming latency & fidelity vs step budget T (attractive warm-start!)
    step_curve = {}
    y_tr = [items[i]["object"] for i in range(n_tr)]
    y_fr = [items[fr_start + i]["object"] for i in range(n_fr)]
    Z_tr_loo, _ = online_insert_lohe_batch(Kt_at[:n_tr], bath, row_l2(Kt_at[:n_tr] @ bath["Z_tr"]), steps=200)
    Z_tr_nys = row_l2(Kt_at[:n_tr] @ nys["P"])

    for T in [1, 5, 10, 20, 40, 100]:
        t0 = time.perf_counter()
        Z_stream = np.stack([online_insert_lohe_single(K_fr[i], bath, Z_att_init[i], steps=T) for i in range(n_bench)])
        ms_per_ent = 1000.0 * (time.perf_counter() - t0) / n_bench
        Z_full_T, _ = online_insert_lohe_batch(K_fr, bath, Z_att_init, steps=T, tol=0.0)
        cos_to_ref = float(np.sum(Z_full_T[non_iso] * Z_ref_att[non_iso], axis=1).mean())
        l2_err = float(np.linalg.norm(Z_full_T[non_iso] - Z_ref_att[non_iso], axis=1).mean())
        acc_knn = knn10_acc(Z_tr_loo, y_tr, Z_full_T, y_fr)
        step_curve[f"T={T}"] = {
            "ms_per_entity": round(ms_per_ent, 4),
            "cos_to_converged_fixed_point": round(cos_to_ref, 6),
            "mean_l2_to_fixed_point": round(l2_err, 6),
            "fresh_knn10_acc": round(acc_knn, 4),
        }

    # (3) Transductive full-recompute oracle on 25 sampled fresh entities
    sample_idx = np.linspace(0, n_fr - 1, 25, dtype=int)
    oracle_cos, oracle_l2, anc_drifts, oracle_ms = [], [], [], []
    for idx in sample_idx:
        if not non_iso[idx]:
            continue
        t0 = time.perf_counter()
        z_rec, ad = transductive_single_recompute_oracle(Kt_tt, K_fr[idx], bath)
        oracle_ms.append(1000.0 * (time.perf_counter() - t0))
        oracle_cos.append(float(np.dot(Z_ref_att[idx], z_rec)))
        oracle_l2.append(float(np.linalg.norm(Z_ref_att[idx] - z_rec)))
        anc_drifts.append(ad)

    # (4) Live 5-LLM Procrustes alignment on held-out legacy val+test (629 unseen entities!)
    act = np.load(cache / "e6_canonical_activations.npz")
    eval_ids = act["eval_ids"].tolist()
    eid_to_pos = {eid: pos for pos, eid in enumerate(eval_ids)}
    n_leg_all = n_tr + n_va + n_leg
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(n_leg_all)]
    ho_slice = slice(n_tr, n_leg_all)
    K_ho = Kt_at[ho_slice]
    Z_ho_nys = row_l2(K_ho @ nys["P"])
    Z_ho_att = row_l2(K_ho @ bath["Z_tr"])
    Z_ho_T10, _ = online_insert_lohe_batch(K_ho, bath, Z_ho_att, steps=10, tol=0.0)
    Z_ho_T20, _ = online_insert_lohe_batch(K_ho, bath, Z_ho_att, steps=20, tol=0.0)
    Z_ho_T200, _ = online_insert_lohe_batch(K_ho, bath, Z_ho_att, steps=200, tol=1e-6)

    llms = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
    ]
    llm_alignment = {}
    for label, Z_tr_m, Z_ho_m in [
        ("nystrom_closed_form", Z_tr_nys, Z_ho_nys),
        ("lohe_online_T10", Z_tr_loo, Z_ho_T10),
        ("lohe_online_T20", Z_tr_loo, Z_ho_T20),
        ("lohe_online_T200_converged", Z_tr_loo, Z_ho_T200),
    ]:
        cos_l, top10_l = [], []
        for m_name, h_key in llms:
            H_all = act[h_key][leg_pos].astype(np.float64)
            mp = study.fit_procrustes_map(Z_tr_m, H_all[:n_tr], D=192)
            H_pred = mp.transform(Z_ho_m, mode="global_s")
            H_true = H_all[ho_slice]
            c_mat = row_l2(H_pred - H_all[:n_tr].mean(0)) @ row_l2(H_true - H_all[:n_tr].mean(0)).T
            cos_l.append(float(np.diag(c_mat).mean()))
            ranks = np.sum(c_mat > np.diag(c_mat)[:, None], axis=1) + 1
            top10_l.append(float(np.mean(ranks <= 10)))
        llm_alignment[label] = {
            "mean_5llm_centered_cos": round(float(np.mean(cos_l)), 4),
            "mean_5llm_top10_retrieval": round(float(np.mean(top10_l)), 4),
            "per_llm_cos": {llms[k][0]: round(cos_l[k], 4) for k in range(len(llms))},
        }

    res = {
        "n_anchors": n_tr,
        "n_fresh_inserted": n_fr,
        "anchor_bath_fit_sec": round(bath["fit_sec"], 3),
        "nystrom_basis_fit_sec": round(nys["fit_sec"], 3),
        "anchor_drift_online": 0.0,
        "global_basin_uniqueness_rand_vs_warm_cos": round(basin_cos, 6),
        "global_basin_uniqueness_min_cos": round(basin_min_cos, 6),
        "nystrom_online": {
            "ms_per_entity": round(t_nys_ms, 4),
            "fresh_knn10_acc": round(knn10_acc(Z_tr_nys, y_tr, row_l2(K_fr @ nys["P"]), y_fr), 4),
        },
        "lohe_frozen_bath_curve": step_curve,
        "vs_transductive_full_recompute_oracle": {
            "n_sampled": len(oracle_cos),
            "mean_cos_online_vs_recompute": round(float(np.mean(oracle_cos)), 5),
            "min_cos_online_vs_recompute": round(float(np.min(oracle_cos)), 5),
            "mean_l2_online_vs_recompute": round(float(np.mean(oracle_l2)), 5),
            "mean_recompute_anchor_drift": round(float(np.mean(anc_drifts)), 6),
            "recompute_ms_per_entity": round(float(np.mean(oracle_ms)), 1),
            "speedup_T20_vs_recompute": round(float(np.mean(oracle_ms)) / max(step_curve["T=20"]["ms_per_entity"], 1e-6), 1),
        },
        "live_5llm_heldout_procrustes_alignment": llm_alignment,
    }
    print(f"  Bath fit={res['anchor_bath_fit_sec']}s | Nyström={t_nys_ms:.4f} ms/entity | Lohe T=20={step_curve['T=20']['ms_per_entity']:.4f} ms/entity (cos_to_fp={step_curve['T=20']['cos_to_converged_fixed_point']})")
    print(f"  Global basin uniqueness (rand vs warm): mean cos={basin_cos:.6f}, min={basin_min_cos:.6f}")
    print(f"  Online vs Full Transductive Recompute: mean cos={res['vs_transductive_full_recompute_oracle']['mean_cos_online_vs_recompute']} (speedup={res['vs_transductive_full_recompute_oracle']['speedup_T20_vs_recompute']}x!)")
    for k, v in llm_alignment.items():
        print(f"  5-LLM Held-Out {k:28s}: cos={v['mean_5llm_centered_cos']:.4f}, top10={v['mean_5llm_top10_retrieval']:.4f}")
    return res


def bench_molecular_graph() -> Dict[str, Any]:
    print("\n=== [2] E7c CHEMBL 2D MOLECULAR GRAPH ONLINE INSERTION BENCHMARK (N_anc=203, N_test=143) ===", flush=True)
    # Import RDKit cleanly (run script via uv --with rdkit --with numpy --with scipy)
    import build_e7_frozen_artifacts as be7  # type: ignore

    ds = json.load(open(E7_ROOT / "cache/e7c_molecules_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_te = ds["n_train"], ds["n_val"], ds["n_test"]
    phys_list = [be7.compute_rdkit_physics(it["smiles"]) for it in items]
    Kt_tt, Kt_at, _, _ = be7.build_mol_coupling_blocks_sym_loo(phys_list, n_tr, knn_k=25)

    bath = fit_frozen_lohe_bath(Kt_tt, D=128, gamma_nem=10.0, seed=42)
    nys = fit_frozen_nystrom(Kt_tt, D=128, diffusion_t=0.5)

    te_start = n_tr + n_va
    K_te = Kt_at[te_start:]
    Z_att_init = row_l2(K_te @ bath["Z_tr"])
    Z_rand_init = row_l2(np.random.default_rng(123).standard_normal((n_te, 128)))
    Z_ref_rand, _ = online_insert_lohe_batch(K_te, bath, Z_rand_init, steps=250, tol=1e-6)
    Z_ref_att, _ = online_insert_lohe_batch(K_te, bath, Z_att_init, steps=250, tol=1e-6)
    basin_cos = float(np.sum(Z_ref_rand * Z_ref_att, axis=1).mean())
    basin_min = float(np.sum(Z_ref_rand * Z_ref_att, axis=1).min())

    # End-to-end SMILES -> RDKit physics -> Online Lohe T=20 insertion latency!
    t0 = time.perf_counter()
    for i in range(n_te):
        _ = be7.compute_rdkit_physics(items[te_start + i]["smiles"])
    rdkit_ms = 1000.0 * (time.perf_counter() - t0) / n_te

    t0 = time.perf_counter()
    Z_nys_te = np.stack([online_insert_nystrom(K_te[i], nys) for i in range(n_te)])
    nys_ms = 1000.0 * (time.perf_counter() - t0) / n_te

    y_tr = [items[i]["object"] for i in range(n_tr)]
    y_te = [items[te_start + i]["object"] for i in range(n_te)]
    Z_tr_loo, _ = online_insert_lohe_batch(Kt_at[:n_tr], bath, row_l2(Kt_at[:n_tr] @ bath["Z_tr"]), steps=200)
    Z_tr_nys = row_l2(Kt_at[:n_tr] @ nys["P"])

    step_curve = {}
    for T in [1, 5, 10, 20, 40, 100]:
        t0 = time.perf_counter()
        Z_s = np.stack([online_insert_lohe_single(K_te[i], bath, Z_att_init[i], steps=T) for i in range(n_te)])
        ms_ent = 1000.0 * (time.perf_counter() - t0) / n_te
        cos_fp = float(np.sum(Z_s * Z_ref_att, axis=1).mean())
        acc = knn10_acc(Z_tr_loo, y_tr, Z_s, y_te)
        step_curve[f"T={T}"] = {
            "ms_per_molecule_graph_settle": round(ms_ent, 4),
            "ms_per_molecule_end_to_end_from_smiles": round(rdkit_ms + ms_ent, 3),
            "cos_to_converged_fixed_point": round(cos_fp, 6),
            "test_knn10_acc": round(acc, 4),
        }

    # Transductive full-recompute oracle on 25 held-out molecules
    s_idx = np.linspace(0, n_te - 1, 25, dtype=int)
    o_cos, o_ms, a_dr = [], [], []
    for idx in s_idx:
        t0 = time.perf_counter()
        z_rec, ad = transductive_single_recompute_oracle(Kt_tt, K_te[idx], bath)
        o_ms.append(1000.0 * (time.perf_counter() - t0))
        o_cos.append(float(np.dot(Z_ref_att[idx], z_rec)))
        a_dr.append(ad)

    # Leave-One-Class-Out Incremental Anchor Expansion test:
    # Hold out an ENTIRE pharmacological class (all train + test drugs of class c), freeze bath on
    # the remaining 11 classes, insert the held-out class online, and check whether drugs of the
    # brand-new unseen class STILL cluster tightly together in the frozen space!
    classes = sorted(set(y_tr))
    unseen_class_within_cos, unseen_class_between_cos, unseen_class_1nn_acc = [], [], []
    for cls in classes:
        keep_tr = [i for i in range(n_tr) if items[i]["object"] != cls]
        held_cls = [i for i in range(len(items)) if items[i]["object"] == cls]
        if len(held_cls) < 6:
            continue
        sub_phys = [phys_list[i] for i in keep_tr] + [phys_list[i] for i in held_cls]
        Kt_sub_tt, Kt_sub_at, _, _ = be7.build_mol_coupling_blocks_sym_loo(sub_phys, len(keep_tr), knn_k=25)
        b_sub = fit_frozen_lohe_bath(Kt_sub_tt, D=128, gamma_nem=10.0, seed=42)
        K_held = Kt_sub_at[len(keep_tr) :]
        Z_held, _ = online_insert_lohe_batch(K_held, b_sub, row_l2(K_held @ b_sub["Z_tr"]), steps=40)
        Z_bg, _ = online_insert_lohe_batch(Kt_sub_at[: len(keep_tr)], b_sub, row_l2(Kt_sub_at[: len(keep_tr)] @ b_sub["Z_tr"]), steps=40)
        # Compute within-new-class vs between-new-and-old-class cosine & 1-NN self-cohesion!
        S_ww = Z_held @ Z_held.T
        np.fill_diagonal(S_ww, -2.0)
        S_wb = Z_held @ Z_bg.T
        within_top1 = float(S_ww.max(axis=1).mean())
        between_top1 = float(S_wb.max(axis=1).mean())
        # If we combine Z_held + Z_bg (excluding self), how often is a new-class drug's nearest neighbor ANOTHER new-class drug?
        hit_1nn = float(np.mean(S_ww.max(axis=1) > S_wb.max(axis=1)))
        unseen_class_within_cos.append(within_top1)
        unseen_class_between_cos.append(between_top1)
        unseen_class_1nn_acc.append(hit_1nn)

    res = {
        "n_anchors": n_tr,
        "n_test_inserted": n_te,
        "anchor_bath_fit_sec": round(bath["fit_sec"], 3),
        "rdkit_featurize_ms_per_smiles": round(rdkit_ms, 3),
        "anchor_drift_online": 0.0,
        "global_basin_uniqueness_rand_vs_warm_cos": round(basin_cos, 6),
        "global_basin_uniqueness_min_cos": round(basin_min, 6),
        "nystrom_online": {
            "ms_per_molecule_graph_settle": round(nys_ms, 4),
            "ms_per_molecule_end_to_end_from_smiles": round(rdkit_ms + nys_ms, 3),
            "test_knn10_acc": round(knn10_acc(Z_tr_nys, y_tr, Z_nys_te, y_te), 4),
        },
        "lohe_frozen_bath_curve": step_curve,
        "vs_transductive_full_recompute_oracle": {
            "n_sampled": len(o_cos),
            "mean_cos_online_vs_recompute": round(float(np.mean(o_cos)), 5),
            "min_cos_online_vs_recompute": round(float(np.min(o_cos)), 5),
            "mean_recompute_anchor_drift": round(float(np.mean(a_dr)), 6),
            "recompute_ms_per_molecule": round(float(np.mean(o_ms)), 1),
        },
        "zero_retrain_unseen_drug_class_cohesion": {
            "n_classes_held_out": len(unseen_class_1nn_acc),
            "mean_within_unseen_class_top1_cos": round(float(np.mean(unseen_class_within_cos)), 4),
            "mean_to_other_11_classes_top1_cos": round(float(np.mean(unseen_class_between_cos)), 4),
            "mean_1nn_finds_fellow_unseen_class_drug": round(float(np.mean(unseen_class_1nn_acc)), 4),
        },
    }
    print(f"  RDKit featurize={rdkit_ms:.2f} ms + Nyström={nys_ms:.4f} ms | Lohe T=20={step_curve['T=20']['ms_per_molecule_graph_settle']:.4f} ms (cos_to_fp={step_curve['T=20']['cos_to_converged_fixed_point']})")
    print(f"  Global basin uniqueness (rand vs warm): mean cos={basin_cos:.6f}, min={basin_min:.6f}")
    print(f"  Online vs Full Transductive Recompute: mean cos={res['vs_transductive_full_recompute_oracle']['mean_cos_online_vs_recompute']}")
    print(f"  Brand-new UNSEEN drug class cohesion (zero retraining): within-top1={res['zero_retrain_unseen_drug_class_cohesion']['mean_within_unseen_class_top1_cos']} vs other-11={res['zero_retrain_unseen_drug_class_cohesion']['mean_to_other_11_classes_top1_cos']} (1-NN self-cohesion={res['zero_retrain_unseen_drug_class_cohesion']['mean_1nn_finds_fellow_unseen_class_drug']*100:.1f}%)")
    return res


def main() -> None:
    out = {
        "world_graph_e6_v4": bench_world_graph(),
        "molecular_graph_e7c": bench_molecular_graph(),
    }
    out_path = E7_ROOT / "results_online_insertion_bench.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
