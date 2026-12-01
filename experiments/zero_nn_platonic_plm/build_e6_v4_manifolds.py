#!/usr/bin/env python3
"""
E6 v4 Step 2: Build & SHA-256 Freeze ALL Strictly-Inductive, Fail-Closed Manifolds & Controls
over [train_shared (900) + val_shared (241) + legacy_test (388) + fresh_disjoint (~1750)]!

Zero GPU required. 100% deterministic. 100% Opus-remediated:
  - Vocabulary, IDF, max_df, k-NN graph, banlist, k-means quantizer, AND Nematic Lohe (= Higham NCM)
    bath are fit EXCLUSIVELY on train_shared (900 items)!
  - ZERO val, legacy-test, or fresh-test information enters ANY vocabulary, IDF, banlist, or bath!
  - Symmetric leave-one-out train coordinates (fixes Opus A9b & B-P2-6!).
  - Explicit convergence check + steps_run logged on frozen-bath query settling!
  - Fail-closed 74-property Wikidata redaction (drops ALL unlabeled value QIDs -> 0 unlabeled!).
  - ASCII-folded NFKD + subject stripped from extract/categories/links + train-only + external gazetteer stem redaction!
  - Includes ALL Opus-mandated control arms:
      * L3_failclosed_lohe_ncm_g4 / g10 / g20 (grid selected strictly on val_shared on GPU!)
      * L3_failclosed_nystrom_t05 (strictly inductive symmetric-LOO Fenichel Nyström)
      * L0_unredacted_lohe_ncm_g10 (exact matched-config unredacted upper bound)
      * L4_failclosed_wd_only_lohe_g10 (ZERO TEXT!)
      * CTRL_Z_name_lohe_g10 (character 3-5-grams of subject name ONLY — onomastic control!)
      * CTRL_Z_coarse (9-D domain + entity-type indicator)
      * CTRL_Z_quant (train-fit k-means quantized primary Z per domain — class-level control!)
      * NULL_haar_random (matched-dim Haar random sphere)
  - Runs the independent non-circular leak checker + offline zero-LLM leak meter on fresh_disjoint!
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_train_only_blocks_sym_loo(
    entity_features: List[List[str]],
    n_tr: int,
    min_df: int = 2,
    max_df_frac: float = 0.35,
    knn_k: int = 40,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    100% STRICT TRAIN-ONLY COUPLING BLOCKS (train indices are ALWAYS 0..n_tr-1):
      - Vocabulary & IDF computed exclusively on 0..n_tr-1.
      - Kt_tt: symmetric normalized top-k train-train coupling (n_tr x n_tr).
      - Kt_at: query-to-train normalized coupling (N x n_tr), with self-edge zeroed on 0..n_tr-1
        so train rows get SYMMETRIC leave-one-out couplings just like unseen test rows!
    """
    N = len(entity_features)
    df_tr: Counter[str] = Counter()
    for i in range(n_tr):
        for f in set(entity_features[i]):
            df_tr[f] += 1
    max_df = max(min_df + 1, int(max_df_frac * n_tr))
    kept = [f for f, c in df_tr.items() if min_df <= c <= max_df]
    vocab = {f: idx for idx, f in enumerate(kept)}
    V = len(vocab)

    rows, cols, vals = [], [], []
    for i, fl in enumerate(entity_features):
        tf = Counter(f for f in fl if f in vocab)
        for f, cnt in tf.items():
            w = (1.0 + math.log(cnt)) * math.log((n_tr + 1.0) / (df_tr[f] + 1.0))
            rows.append(i)
            cols.append(vocab[f])
            vals.append(w)

    M = sparse.csr_matrix((vals, (rows, cols)), shape=(N, V), dtype=np.float64)
    rn = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    inv_rn = np.where(rn > 1e-12, 1.0 / np.maximum(rn, 1e-12), 0.0)
    Mn = sparse.diags(inv_rn) @ M
    M_tr = Mn[:n_tr]

    # Train-train symmetric k-NN
    K_tt = np.maximum((M_tr @ M_tr.T).toarray(), 0.0)
    np.fill_diagonal(K_tt, 0.0)
    k_eff = min(knn_k, n_tr - 2)
    mask = np.zeros_like(K_tt, dtype=bool)
    idx = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
    mask[np.arange(n_tr)[:, None], idx] = True
    mask = mask | mask.T
    K_tt_s = np.where(mask, K_tt, 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(np.maximum(deg_tr, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :] + ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :]).T)

    # All-to-train coupling (ZERO non-train to non-train edges; zero self-edge on train -> symmetric LOO!)
    K_at = np.maximum((Mn @ M_tr.T).toarray(), 0.0)
    for i in range(n_tr):
        K_at[i, i] = 0.0
    mask_a = np.zeros_like(K_at, dtype=bool)
    idx_a = np.argpartition(-K_at, kth=k_eff, axis=1)[:, :k_eff]
    mask_a[np.arange(N)[:, None], idx_a] = True
    K_at_s = np.where(mask_a, K_at, 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]

    iso_tr = int((deg_tr < 1e-12).sum())
    iso_non_tr = int((deg_a[n_tr:] < 1e-12).sum())
    return Kt_tt, Kt_at, {"V_train": V, "iso_train": iso_tr, "iso_nontrain": iso_non_tr, "deg_tr_mean": round(float(deg_tr.mean()), 3)}


def fuse_blocks(
    Kt_a_tt: np.ndarray, Kt_a_at: np.ndarray,
    Kt_b_tt: np.ndarray, Kt_b_at: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    Kt_tt = 0.5 * (Kt_a_tt + Kt_b_tt)
    d_tt = Kt_tt.sum(axis=1)
    isq_tt = np.where(d_tt > 1e-12, 1.0 / np.sqrt(np.maximum(d_tt, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((Kt_tt * isq_tt[:, None]) * isq_tt[None, :] + ((Kt_tt * isq_tt[:, None]) * isq_tt[None, :]).T)

    Kt_at = 0.5 * (Kt_a_at + Kt_b_at)
    d_at = Kt_at.sum(axis=1)
    isq_at = np.where(d_at > 1e-12, 1.0 / np.sqrt(np.maximum(d_at, 1e-12)), 0.0)
    Kt_at = (Kt_at * isq_at[:, None]) * isq_tt[None, :]
    return Kt_tt, Kt_at


def inductive_lohe_ncm_sym_loo(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 256,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
    train_steps: int = 350,
    query_steps: int = 200,
    dt: float = 0.25,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Strictly-inductive Nematic Lohe (= Convex Nearest Correlation Matrix) solver with
    SYMMETRIC leave-one-out train coordinates & explicit convergence tracking!
    """
    n_tr = Kt_tt.shape[0]
    N = Kt_at.shape[0]
    rng = np.random.default_rng(seed)

    Z_tr = bzm.row_l2_normalize(rng.standard_normal((n_tr, D)))
    tr_run = 0
    tr_max = 1.0
    for st in range(train_steps):
        C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
        m_tr = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) - gamma_nem * (Z_tr @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Zn = bzm.row_l2_normalize(Z_tr + dt * V)
        tr_max = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        tr_run = st + 1
        if tr_max < tol and st >= 30:
            break

    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    att_all = Kt_at @ Z_tr  # symmetric LOO on 0..n_tr-1, strictly inductive on n_tr..N-1!

    Z_all = bzm.row_l2_normalize(rng.standard_normal((N, D)))
    q_run = 0
    q_max = 1.0
    for st in range(query_steps):
        G = att_all - gamma_nem * (Z_all @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        Zn = bzm.row_l2_normalize(Z_all + dt * V)
        q_max = float(np.linalg.norm(Zn - Z_all, axis=1).max())
        Z_all = Zn
        q_run = st + 1
        if q_max < tol and st >= 20:
            break

    # Explicitly keep symmetric LOO coordinates on train rows (NO overwriting with Z_tr — fixes Opus A9b!)
    # Handle any isolated nodes (zero attractive field) cleanly as zero vectors
    iso_mask = np.linalg.norm(att_all, axis=1) < 1e-12
    Z_all[iso_mask] = 0.0

    svals = np.linalg.svd(Z_tr - Z_tr.mean(axis=0, keepdims=True), compute_uv=False)
    p = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
    pr = float(1.0 / np.sum(p ** 2))
    return Z_all.astype(np.float32), {
        "gamma_nem": gamma_nem,
        "PR_train": round(pr, 2),
        "train_steps": tr_run,
        "train_max_step": round(tr_max, 6),
        "query_steps": q_run,
        "query_max_step": round(q_max, 6),
        "n_isolated_zeroed": int(iso_mask.sum()),
    }


def inductive_nystrom_sym_loo(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 256,
    diffusion_t: float = 0.5,
) -> np.ndarray:
    """Symmetric LOO Nyström (NO train overwrite — train and test live in the identical Nyström chart!)."""
    n_tr = Kt_tt.shape[0]
    d_eff = min(D, n_tr - 3)
    evals, evecs = eigh(Kt_tt, subset_by_index=[n_tr - (d_eff + 2), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : d_eff + 1]
    U_tr = evecs[:, 1 : d_eff + 1]
    safe_lam = np.where(lam > 0.05, lam, 0.05)
    U_all = (Kt_at @ U_tr) / safe_lam[None, :]
    w = np.power(np.maximum(lam, 1e-6), diffusion_t)
    Z = U_all * w[None, :]
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = np.where(norms > 1e-12, Z / np.maximum(norms, 1e-12), 0.0)
    return Z.astype(np.float32)


def fit_apply_domain_kmeans_quantizer(
    Z: np.ndarray,
    items_all: List[Dict[str, Any]],
    n_tr: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Opus Step 0 #6 (`CTRL_Z_quant`): Label-free k-means quantization of Z fit strictly on train_shared
    within each domain, with k = number of distinct train objects in that domain!
    Replaces every point (train & unseen) with its nearest train-fit cluster centroid.
    """
    rng = np.random.default_rng(seed)
    Z64 = Z.astype(np.float64)
    out = np.zeros_like(Z64)
    tr_doms = [items_all[i]["domain"] for i in range(n_tr)]
    dom_centroids: Dict[str, np.ndarray] = {}

    for d in sorted(set(tr_doms)):
        idx = [i for i, dm in enumerate(tr_doms) if dm == d]
        k = len({items_all[i]["object"].strip().lower() for i in idx})
        k = max(1, min(k, len(idx)))
        X = Z64[idx]
        # Deterministic k-means++ init on train_shared
        c_idx = [int(rng.integers(0, len(X)))]
        for _ in range(1, k):
            dists = np.min(np.sum((X[:, None, :] - X[c_idx][None, :, :]) ** 2, axis=2), axis=1)
            probs = dists / max(float(dists.sum()), 1e-12)
            c_idx.append(int(rng.choice(len(X), p=probs) if dists.sum() > 1e-12 else rng.integers(0, len(X))))
        C = X[c_idx].copy()
        for _ in range(25):
            sim = X @ C.T
            assign = np.argmax(sim, axis=1)
            C_new = C.copy()
            for ci in range(k):
                m = assign == ci
                if np.any(m):
                    v = X[m].mean(axis=0)
                    nv = np.linalg.norm(v)
                    C_new[ci] = v / nv if nv > 1e-12 else v
            if np.linalg.norm(C_new - C) < 1e-6:
                C = C_new
                break
            C = C_new
        dom_centroids[d] = C

    # Global fallback centroids
    C_glob = np.vstack(list(dom_centroids.values()))
    for i, it in enumerate(items_all):
        C = dom_centroids.get(it["domain"], C_glob)
        j = int(np.argmax(C @ Z64[i]))
        out[i] = C[j]
    return out.astype(np.float32)


def main() -> None:
    cache = ROOT / "cache"
    clean = json.load(open(ROOT.parent / "platonic_centroid_causal/results/clean_dataset.json"))
    legacy_items = clean["items"]
    id_info = json.load(open(ROOT / "e6_entity_ids.json"))
    fresh_items: List[Dict[str, Any]] = json.load(open(cache / "v4_fresh_disjoint_items.json"))

    # Unified index ordering:
    #   [0 .. n_tr-1]                           = train_shared (900)
    #   [n_tr .. n_tr+n_va-1]                   = val_shared (241)
    #   [n_tr+n_va .. n_tr+n_va+n_leg_te-1]     = legacy_test_shared (388, exploratory ref only!)
    #   [n_tr+n_va+n_leg_te .. N-1]             = fresh_disjoint (~1750, BRAND-NEW CONFIRMATORY!)
    tr_ids = id_info["train_shared"]
    va_ids = id_info["val_shared"]
    leg_te_ids = id_info["test_shared"]

    items_all: List[Dict[str, Any]] = []
    for eid in tr_ids:
        it = dict(legacy_items[eid]); it["v4_split"] = "train"; it["legacy_id"] = eid
        items_all.append(it)
    for eid in va_ids:
        it = dict(legacy_items[eid]); it["v4_split"] = "val"; it["legacy_id"] = eid
        items_all.append(it)
    for eid in leg_te_ids:
        it = dict(legacy_items[eid]); it["v4_split"] = "legacy_test"; it["legacy_id"] = eid
        items_all.append(it)
    for fit in fresh_items:
        it = dict(fit); it["v4_split"] = "fresh_test"; it["legacy_id"] = -1
        items_all.append(it)

    n_tr = len(tr_ids)
    n_va = len(va_ids)
    n_leg = len(leg_te_ids)
    n_fr = len(fresh_items)
    N = len(items_all)
    print(f"E6 v4 unified table: N={N} (train={n_tr}, val={n_va}, legacy_test={n_leg}, FRESH_DISJOINT={n_fr})", flush=True)

    # Load merged raw Wiki/WD caches (read-only)
    wiki_all = dict(json.load(open(cache / "wikipedia_raw.json")))
    wiki_all.update(json.load(open(cache / "v4_fresh_wikipedia_raw.json")))
    wd_all = dict(json.load(open(cache / "wikidata_raw.json")))
    wd_all.update(json.load(open(cache / "v4_fresh_wikidata_raw.json")))
    val_labels = dict(json.load(open(cache / "wikidata_value_labels.json")))
    val_labels.update(json.load(open(cache / "v4_fresh_value_labels.json")))

    # Train-only banlist + external gazetteer (ZERO test/fresh answers used! Fixes Opus B-P1-5!)
    fc_phrases, fc_stems = s0.build_train_only_banlist(legacy_items, tr_ids)
    fc_re = bzm.compile_ban_regex(fc_phrases)

    feats_fc_wk, feats_fc_wd = [], []
    feats_unred_wk, feats_unred_wd = [], []
    feats_name = []

    for it in items_all:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        qid = it.get("qid") or wrec.get("qid")
        claims = wd_all.get(qid, {}).get("claims", {}) if qid else {}

        # L0 unredacted
        feats_unred_wk.append(
            bzm.tokenize_wiki_features(wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []), subj, None, None)
        )
        feats_unred_wd.append([f"WD:{p}={v}" for p, vs in claims.items() for v in vs])

        # L3 fail-closed Wiki + WD (0 unlabeled QIDs, 74 banned WD props, ASCII-folded, subject stripped from cats/links!)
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
        feats_name.append(s0.tokenize_subject_name_ngrams(subj))

    # Build strict train-only symmetric-LOO coupling blocks
    Kt_fc_wd_tt, Kt_fc_wd_at, st_fc_wd = build_train_only_blocks_sym_loo(feats_fc_wd, n_tr)
    Kt_fc_wk_tt, Kt_fc_wk_at, st_fc_wk = build_train_only_blocks_sym_loo(feats_fc_wk, n_tr)
    Kt_fc_tt, Kt_fc_at = fuse_blocks(Kt_fc_wd_tt, Kt_fc_wd_at, Kt_fc_wk_tt, Kt_fc_wk_at)

    Kt_u_wd_tt, Kt_u_wd_at, _ = build_train_only_blocks_sym_loo(feats_unred_wd, n_tr)
    Kt_u_wk_tt, Kt_u_wk_at, _ = build_train_only_blocks_sym_loo(feats_unred_wk, n_tr)
    Kt_u_tt, Kt_u_at = fuse_blocks(Kt_u_wd_tt, Kt_u_wd_at, Kt_u_wk_tt, Kt_u_wk_at)

    Kt_nm_tt, Kt_nm_at, st_nm = build_train_only_blocks_sym_loo(feats_name, n_tr, max_df_frac=0.50)

    print("Train-only v4 graph stats:", {"fc_wd": st_fc_wd, "fc_wk": st_fc_wk, "name": st_nm}, flush=True)

    # Independent non-circular leak check on FRESH_DISJOINT!
    fr_mask = np.zeros(N, dtype=bool)
    fr_mask[n_tr + n_va + n_leg :] = True
    # Wrap items_all indices for leak check
    all_idx_list = list(range(N))
    leak_fresh = s0.non_circular_leak_check(feats_fc_wk, feats_fc_wd, val_labels, items_all, all_idx_list, fr_mask)
    print("Non-circular leak check on FRESH_DISJOINT:", json.dumps(leak_fresh), flush=True)

    # Offline zero-LLM leak meter on FRESH_DISJOINT!
    tr_pos = np.arange(n_tr, dtype=np.int64)
    fr_pos = np.arange(n_tr + n_va + n_leg, N, dtype=np.int64)
    lm_ladder = {
        "L0_unredacted_fused": s0.run_leak_meter([a + b for a, b in zip(feats_unred_wk, feats_unred_wd)], items_all, all_idx_list, tr_pos, fr_pos),
        "L3_failclosed_fused": s0.run_leak_meter([a + b for a, b in zip(feats_fc_wk, feats_fc_wd)], items_all, all_idx_list, tr_pos, fr_pos),
        "L4_failclosed_wd_only": s0.run_leak_meter(feats_fc_wd, items_all, all_idx_list, tr_pos, fr_pos),
        "L5_name_only": s0.run_leak_meter(feats_name, items_all, all_idx_list, tr_pos, fr_pos),
    }
    print("Zero-LLM Leak Meter on FRESH_DISJOINT:")
    for k, v in lm_ladder.items():
        print(f"  {k:<25}: DomMaj={v['dom_maj_acc']:.3f} kNN10={v['knn10_acc']:.3f} kNN10_inD={v['knn10_indom_acc']:.3f} Ridge={v['ridge_acc']:.3f}")

    # Build ALL frozen v4 manifold arrays!
    D = 256
    Z_fc_g4, meta_g4 = inductive_lohe_ncm_sym_loo(Kt_fc_tt, Kt_fc_at, D=D, gamma_nem=4.0, seed=42)
    Z_fc_g10, meta_g10 = inductive_lohe_ncm_sym_loo(Kt_fc_tt, Kt_fc_at, D=D, gamma_nem=10.0, seed=42)
    Z_fc_g20, meta_g20 = inductive_lohe_ncm_sym_loo(Kt_fc_tt, Kt_fc_at, D=D, gamma_nem=20.0, seed=42)
    Z_fc_nyst_t05 = inductive_nystrom_sym_loo(Kt_fc_tt, Kt_fc_at, D=D, diffusion_t=0.5)
    Z_unred_g10, meta_u10 = inductive_lohe_ncm_sym_loo(Kt_u_tt, Kt_u_at, D=D, gamma_nem=10.0, seed=42)
    Z_fc_wd_g10, meta_wd10 = inductive_lohe_ncm_sym_loo(Kt_fc_wd_tt, Kt_fc_wd_at, D=D, gamma_nem=10.0, seed=42)
    Z_name_g10, meta_nm10 = inductive_lohe_ncm_sym_loo(Kt_nm_tt, Kt_nm_at, D=D, gamma_nem=10.0, seed=42)

    # Controls: Z_coarse (9-D) + Z_quant (train-fit domain k-means of each candidate g) + Haar random!
    doms = sorted({it["domain"] for it in items_all})
    ets = sorted({it["entity_type"] for it in items_all})
    Z_coarse = np.zeros((N, len(doms) + len(ets)), dtype=np.float32)
    for i, it in enumerate(items_all):
        Z_coarse[i, doms.index(it["domain"])] = 1.0
        Z_coarse[i, len(doms) + ets.index(it["entity_type"])] = 1.0
    Z_quant_g10 = fit_apply_domain_kmeans_quantizer(Z_fc_g10, items_all, n_tr, seed=42)
    Z_quant_g20 = fit_apply_domain_kmeans_quantizer(Z_fc_g20, items_all, n_tr, seed=42)
    Z_quant_g4 = fit_apply_domain_kmeans_quantizer(Z_fc_g4, items_all, n_tr, seed=42)

    rng = np.random.default_rng(20261126)
    Z_random_null = bzm.row_l2_normalize(rng.standard_normal((N, D))).astype(np.float32)

    # Save frozen dataset & frozen manifolds + compute exact SHA-256 provenance!
    ds_out = cache / "v4_unified_dataset.json"
    with open(ds_out, "w") as f:
        json.dump(
            {
                "n_train": n_tr,
                "n_val": n_va,
                "n_legacy_test": n_leg,
                "n_fresh_test": n_fr,
                "items": items_all,
            },
            f,
        )

    npz_out = cache / "zero_nn_manifolds_v4_frozen.npz"
    np.savez_compressed(
        npz_out,
        Z_L3_fc_lohe_g4=Z_fc_g4,
        Z_L3_fc_lohe_g10=Z_fc_g10,
        Z_L3_fc_lohe_g20=Z_fc_g20,
        Z_L3_fc_nystrom_t05=Z_fc_nyst_t05,
        Z_L0_unred_lohe_g10=Z_unred_g10,
        Z_L4_fc_wd_lohe_g10=Z_fc_wd_g10,
        Z_CTRL_name_lohe_g10=Z_name_g10,
        Z_CTRL_coarse_9d=Z_coarse,
        Z_CTRL_quant_g4=Z_quant_g4,
        Z_CTRL_quant_g10=Z_quant_g10,
        Z_CTRL_quant_g20=Z_quant_g20,
        Z_NULL_haar_random=Z_random_null,
    )

    prov = {
        "v4_dataset_sha256": sha256_file(ds_out),
        "v4_manifolds_npz_sha256": sha256_file(npz_out),
        "counts": {"n_train": n_tr, "n_val": n_va, "n_legacy_test": n_leg, "n_fresh_test": n_fr, "N": N},
        "graph_stats": {"fc_wd": st_fc_wd, "fc_wk": st_fc_wk, "name": st_nm},
        "non_circular_leak_fresh": leak_fresh,
        "leak_meter_fresh_no_llm": lm_ladder,
        "solver_meta": {
            "g4": meta_g4, "g10": meta_g10, "g20": meta_g20,
            "unred_g10": meta_u10, "wd_g10": meta_wd10, "name_g10": meta_nm10,
        },
    }
    meta_out = cache / "v4_frozen_provenance.json"
    with open(meta_out, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"\n=== FROZEN E6 v4 ARTIFACTS READY ===")
    print(f"  Dataset SHA256  : {prov['v4_dataset_sha256']}")
    print(f"  Manifolds SHA256: {prov['v4_manifolds_npz_sha256']} ({npz_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
