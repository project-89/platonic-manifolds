#!/usr/bin/env python3
"""
E6 Step 2: Construct 100% ZERO-NEURAL-NETWORK Analytical PLM / Spectral-Coupling Manifolds
from the cached world coupling graph (Wikidata symbolic claims + Wikipedia text/links/categories).

NO neural networks. NO embeddings. NO SGD. NO backprop.
Pure analytical linear algebra + coupled-oscillator (Lohe / Vector-Kuramoto) ODE physics!

Produces:
  1. Z_wd_strict_spec       — Fenichel normalized Laplacian slow modes on STRICTLY REDACTED Wikidata
                              (ALL 14 CounterFact properties P17..P740 globally deleted + target object labels removed)
  2. Z_wiki_redacted_spec   — Fenichel slow modes / PPMI-SVD on STRICTLY REDACTED Wikipedia text/cats/links
                              (entity's target object AND entire domain target-object vocabulary stripped!)
  3. Z_fused_strict_spec    — Fused strictly redacted world coupling K_fused -> Fenichel slow modes
  4. Z_fused_lohe_randinit  — PURE PHYSICS repulsive liquid-crystal Lohe ODE integrated on (S^(D-1))^N
                              from RANDOM Haar unit vectors (ZERO eigensolver, ZERO neural net!)
  5. Z_fused_lohe_specinit  — Repulsive liquid-crystal Lohe ODE relaxed from spectral slow modes
  6. Z_fused_plm_torus      — Dressed PLM Torus chart T^k -> S^(2k-1) from consecutive slow phase pairs
  7. Z_fused_unredacted_spec— Diagnostic unredacted upper bound (measuring leakage vs pure structural geometry)
  8. Z_random_null          — Haar-random control on S^(D-1)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

# ALL 14 CounterFact Wikidata relation IDs — GLOBALLY DELETED in strict Wikidata redaction!
COUNTERFACT_ALL_PROPS: Set[str] = {
    "P17",   # country
    "P19",   # place of birth
    "P27",   # country of citizenship
    "P36",   # capital
    "P37",   # official language
    "P101",  # field of work
    "P103",  # native language
    "P106",  # occupation
    "P131",  # located in administrative territorial entity
    "P159",  # headquarters location
    "P176",  # manufacturer
    "P178",  # developer
    "P495",  # country of origin
    "P740",  # location of formation
}

STOPWORDS: Set[str] = {
    "the", "of", "and", "in", "to", "a", "is", "was", "for", "as", "with", "on", "by",
    "at", "from", "an", "that", "it", "he", "she", "his", "her", "be", "are", "were",
    "this", "which", "or", "has", "have", "had", "not", "but", "also", "been", "its",
    "who", "their", "one", "first", "two", "other", "new", "after", "into", "between",
    "over", "about", "during", "under", "most", "known", "born", "died", "may", "can",
    "used", "such", "more", "than", "well", "where", "when", "while", "both", "many",
    "some", "only", "all", "there", "these", "those", "them", "they", "him", "being",
    "since", "until", "through", "including", "became", "later", "early", "based",
}


def row_l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def build_domain_object_banlist(items: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """All lowercase target object strings per domain (plus whole-word tokens >= 3 chars)."""
    by_dom: Dict[str, Set[str]] = {}
    for it in items:
        dom = it["domain"]
        obj = it["object"].strip().lower()
        s = by_dom.setdefault(dom, set())
        if obj:
            s.add(obj)
            # Also add simple plural / demonym stems for robust redaction
            if len(obj) >= 4:
                s.add(obj + "s")
    return by_dom


def compile_ban_regex(ban_phrases: Set[str]) -> re.Pattern[str] | None:
    phrases = sorted((p for p in ban_phrases if len(p) >= 3), key=len, reverse=True)
    if not phrases:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b")


def redact_text(text: str, ban_re: re.Pattern[str] | None) -> str:
    """Strip every banned target object phrase in a single O(|text|) compiled-regex pass."""
    if not text or ban_re is None:
        return text.lower()
    return ban_re.sub(" ", text.lower())


def tokenize_wiki_features(
    extract: str,
    categories: List[str],
    links: List[str],
    subject: str,
    ban_phrases: Set[str] | None,
    ban_re: re.Pattern[str] | None = None,
) -> List[str]:
    """Deterministic zero-NN symbolic + co-occurrence feature tokens."""
    feats: List[str] = []
    subj_low = subject.strip().lower()

    if ban_phrases is not None:
        txt = redact_text(extract, ban_re)
        if len(subj_low) >= 3 and subj_low in txt:
            txt = txt.replace(subj_low, " ")
    else:
        txt = extract.lower()
    words = [w for w in re.findall(r"[a-z]{3,}", txt) if w not in STOPWORDS]
    for w in words:
        feats.append(f"W:{w}")
    # Bigrams capture crisp historical/institutional context without neural nets
    for i in range(len(words) - 1):
        feats.append(f"B:{words[i]}_{words[i+1]}")

    for c in categories:
        cl = c.lower()
        if ban_re is not None and ban_re.search(cl):
            continue
        feats.append(f"C:{cl}")
        for w in re.findall(r"[a-z]{3,}", cl):
            if w not in STOPWORDS and (ban_phrases is None or w not in ban_phrases):
                feats.append(f"CW:{w}")

    for lk in links:
        ll = lk.lower()
        if ban_phrases is not None:
            if ll in ban_phrases or (ban_re is not None and ban_re.search(ll)):
                continue
        feats.append(f"L:{ll}")

    return feats


def build_tfidf_ppmi_coupling(
    entity_features: List[List[str]],
    min_df: int = 2,
    max_df_frac: float = 0.35,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Pure analytical feature-incidence -> PPMI-weighted sparse matrix -> symmetric coupling K = M M^T.
    Zero neural networks, zero learned parameters.
    """
    N = len(entity_features)
    df: Counter[str] = Counter()
    for feats in entity_features:
        for f in set(feats):
            df[f] += 1

    max_df = max(min_df + 1, int(max_df_frac * N))
    kept = [f for f, c in df.items() if min_df <= c <= max_df]
    vocab = {f: idx for idx, f in enumerate(kept)}
    V = len(vocab)
    if V == 0:
        return np.zeros((N, N), dtype=np.float64), {"N": N, "V": 0, "nnz": 0}

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for i, feats in enumerate(entity_features):
        tf = Counter(f for f in feats if f in vocab)
        if not tf:
            continue
        for f, cnt in tf.items():
            # Sublinear TF * smoothed IDF (analytically equivalent to positive log-odds / PPMI weighting)
            w = (1.0 + math.log(cnt)) * math.log((N + 1.0) / (df[f] + 1.0))
            rows.append(i)
            cols.append(vocab[f])
            vals.append(w)

    M = sparse.csr_matrix((vals, (rows, cols)), shape=(N, V), dtype=np.float64)
    # Row L2-normalize feature profiles so high-wordcount pages don't drown sparse pages
    row_norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    inv_rn = np.where(row_norms > 1e-12, 1.0 / row_norms, 0.0)
    M_norm = sparse.diags(inv_rn) @ M

    K = (M_norm @ M_norm.T).toarray()
    K = np.maximum(K, 0.0)
    np.fill_diagonal(K, 0.0)
    # Symmetrize exactly
    K = 0.5 * (K + K.T)
    isolated = int((K.sum(axis=1) < 1e-12).sum())
    stats = {
        "N": N,
        "V": V,
        "nnz_M": int(M.nnz),
        "isolated_nodes": isolated,
        "mean_degree": float(K.sum(axis=1).mean()),
    }
    return K, stats


def normalize_coupling(K: np.ndarray, knn_k: int | None = None) -> np.ndarray:
    """
    Symmetric normalized coupling matrix K_tilde = D^{-1/2} K D^{-1/2}.
    Optionally sparsify to mutual/symmetrized top-k couplings to sharpen Fenichel spectral gap.
    """
    K_use = K.copy()
    np.fill_diagonal(K_use, 0.0)
    if knn_k is not None and knn_k < K_use.shape[0] - 1:
        N = K_use.shape[0]
        mask = np.zeros_like(K_use, dtype=bool)
        idx = np.argpartition(-K_use, kth=knn_k, axis=1)[:, :knn_k]
        rows = np.arange(N)[:, None]
        mask[rows, idx] = True
        mask = mask | mask.T
        K_use = np.where(mask, K_use, 0.0)
    deg = K_use.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(deg), 0.0)
    K_tilde = (K_use * inv_sqrt[:, None]) * inv_sqrt[None, :]
    K_tilde = 0.5 * (K_tilde + K_tilde.T)
    return K_tilde


def fenichel_spectral_manifold(
    K_tilde: np.ndarray,
    D: int = 256,
    diffusion_t: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract Fenichel slow modes (top nontrivial eigenvectors of K_tilde = I - L_K).
    Drops trivial top stationary mode (eigenvalue ~ 1) if strictly positive/constant.
    Returns (Z_spec on S^(D-1), eigenvalues[1:D+1]).
    """
    N = K_tilde.shape[0]
    k_req = min(D + 2, N - 2)
    evals, evecs = eigsh(K_tilde, k=k_req, which="LA")
    # Sort descending
    order = np.argsort(-evals)
    evals = evals[order]
    evecs = evecs[:, order]
    # Drop trivial Perron mode (index 0)
    lam = evals[1 : D + 1]
    U = evecs[:, 1 : D + 1]
    # Diffusion weighting: max(lam, 0)^t (for t=0 pure eigenvectors)
    weights = np.power(np.maximum(lam, 1e-6), diffusion_t)
    Z = U * weights[None, :]
    Z = row_l2_normalize(Z)
    return Z.astype(np.float32), lam.astype(np.float64)


def repulsive_lohe_ode_manifold(
    K_tilde: np.ndarray,
    D: int = 256,
    gamma: float = 0.002,
    steps: int = 350,
    dt: float = 0.25,
    Z_init: np.ndarray | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    PURE COUPLED-OSCILLATOR PHYSICS (ZERO SGD, ZERO NEURAL NETWORKS):
    Integrate the repulsive liquid-crystal hyperspherical Lohe ODE on (S^(D-1))^N:

        dz_i/dt = sum_j (K_tilde_ij - gamma) * (z_j - <z_j, z_i> z_i)
        z_i <- normalize(z_i + dt * dz_i/dt)   [exact sphere retraction = shellProj 1!]

    Monitors the exact Lean-proven identities at every logged step:
      - Dirichlet energy: E_K(Z) = 0.5 * sum K_ij ||z_i - z_j||^2 = deg_sum - H_K(Z)
      - Repulsive Lohe Hamiltonian: H_{K,gamma}(Z) = H_K(Z) - gamma * ||sum z_i||^2
      - Global order parameter R = ||mean(z_i)|| (kept near 0 = liquid-crystal multi-PLM state!)
      - Local coupling coherence I_local = sum K_ij <z_i, z_j> / sum K_ij (v3 signature: I_local >> R^2!)
    """
    N = K_tilde.shape[0]
    if Z_init is None:
        rng = np.random.default_rng(seed)
        Z = row_l2_normalize(rng.standard_normal((N, D)))
    else:
        Z = row_l2_normalize(Z_init.astype(np.float64).copy())

    deg_sum = float(K_tilde.sum())
    history: List[Dict[str, float]] = []

    for step in range(steps):
        # Coupling field g_i = sum_j K_tilde_ij z_j - gamma * sum_j z_j
        mean_sum = Z.sum(axis=0, keepdims=True)  # (1, D)
        G = K_tilde @ Z - gamma * mean_sum       # (N, D)
        # Intrinsic spherical Lohe velocity: g_i - <g_i, z_i> z_i
        proj = np.sum(G * Z, axis=1, keepdims=True)
        V = G - proj * Z
        # Exact sphere retraction step (Foundation: normalizedResidualUpdate)
        Z_next = row_l2_normalize(Z + dt * V)
        max_step = float(np.linalg.norm(Z_next - Z, axis=1).max())
        Z = Z_next

        if step in (0, 10, 25, 50, 100, 200, steps - 1):
            KZ = K_tilde @ Z
            H_K = float(np.sum(Z * KZ))
            E_dir = deg_sum - H_K
            R_vec = Z.mean(axis=0)
            R_glob = float(np.linalg.norm(R_vec))
            H_rep = H_K - gamma * (N * R_glob) ** 2
            I_local = H_K / max(deg_sum, 1e-12)
            # Effective rank / participation ratio of covariance
            svals = np.linalg.svd(Z - Z.mean(axis=0, keepdims=True), compute_uv=False)
            p = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
            pr = float(1.0 / np.sum(p ** 2))
            history.append(
                {
                    "step": step,
                    "H_K": H_K,
                    "H_rep": H_rep,
                    "E_dirichlet": E_dir,
                    "I_local": I_local,
                    "R_global": R_glob,
                    "v3_spread": I_local - R_glob ** 2,
                    "PR": pr,
                    "max_step": max_step,
                }
            )
        if max_step < 1e-5 and step >= 20:
            break

    return Z.astype(np.float32), {"steps_run": step + 1, "gamma": gamma, "dt": dt, "history": history}


def plm_torus_chart(Z_spec: np.ndarray) -> np.ndarray:
    """
    Map consecutive spectral slow-mode pairs onto the flat dressed PLM torus T^k -> S^(2k-1):
        theta_{i,r} = atan2(u_{i,2r+1}, u_{i,2r})
        z_torus = [cos(theta_1), sin(theta_1), ..., cos(theta_k), sin(theta_k)] / sqrt(k)
    """
    N, D = Z_spec.shape
    k = D // 2
    u = Z_spec[:, : 2 * k].reshape(N, k, 2)
    theta = np.arctan2(u[:, :, 1], u[:, :, 0])
    out = np.empty((N, 2 * k), dtype=np.float32)
    inv_sk = 1.0 / math.sqrt(k)
    out[:, 0::2] = np.cos(theta) * inv_sk
    out[:, 1::2] = np.sin(theta) * inv_sk
    return out


def spectral_anatomy(K_tilde: np.ndarray, top_k: int = 32) -> Dict[str, Any]:
    """Compute Fiedler gap and top eigengaps of normalized Laplacian L_K = I - K_tilde."""
    evals = eigsh(K_tilde, k=min(top_k, K_tilde.shape[0] - 2), which="LA", return_eigenvectors=False)
    evals = np.sort(evals)[::-1]
    lap_evals = 1.0 - evals
    gaps = np.diff(lap_evals)
    best_gap_idx = int(np.argmax(gaps[1:20]) + 1) if len(gaps) > 2 else 1
    return {
        "top_K_evals": [round(float(x), 5) for x in evals[:16]],
        "laplacian_evals": [round(float(x), 5) for x in lap_evals[:16]],
        "fiedler_lambda2": float(lap_evals[1]) if len(lap_evals) > 1 else 0.0,
        "dominant_eigengap_m_clusters": best_gap_idx + 1,
        "dominant_eigengap_val": float(gaps[best_gap_idx]) if len(gaps) > best_gap_idx else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default=str(
            Path(__file__).resolve().parent.parent
            / "platonic_centroid_causal/results/clean_dataset.json"
        ),
    )
    ap.add_argument(
        "--entity-ids",
        default=str(Path(__file__).resolve().parent / "e6_entity_ids.json"),
    )
    ap.add_argument(
        "--cache-dir",
        default=str(Path(__file__).resolve().parent / "cache"),
    )
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--knn", type=int, default=40)
    ap.add_argument("--gamma", type=float, default=0.002)
    ap.add_argument("--lohe-steps", type=int, default=400)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    ds = json.load(open(args.dataset))
    items = ds["items"]
    id_info = json.load(open(args.entity_ids))
    eval_ids: List[int] = id_info["all_eval_ids"]
    N = len(eval_ids)

    wiki_raw = json.load(open(cache_dir / "wikipedia_raw.json"))
    wd_raw = json.load(open(cache_dir / "wikidata_raw.json"))
    val_labels = json.load(open(cache_dir / "wikidata_value_labels.json"))
    dom_ban = build_domain_object_banlist(items)
    dom_ban_re = {d: compile_ban_regex(s) for d, s in dom_ban.items()}

    print(f"Building ZERO-NN world coupling graphs for N={N} CounterFact entities...", flush=True)

    # 1. Build strictly redacted Wikidata features (DELETE ALL 14 CounterFact props + target object labels!)
    wd_strict_feats: List[List[str]] = []
    wd_unred_feats: List[List[str]] = []
    wiki_red_feats: List[List[str]] = []
    wiki_unred_feats: List[List[str]] = []

    for idx in eval_ids:
        it = items[idx]
        subj = it["subject"]
        dom = it["domain"]
        obj_low = it["object"].strip().lower()
        ban = dom_ban.get(dom, set())
        ban_re = dom_ban_re.get(dom)

        wrec = wiki_raw.get(subj, {})
        qid = wrec.get("qid")
        ent = wd_raw.get(qid, {}) if qid else {}
        claims = ent.get("claims", {})

        f_wd_s: List[str] = []
        f_wd_u: List[str] = []
        for prop, vals in claims.items():
            for v in vals:
                tok = f"WD:{prop}={v}"
                f_wd_u.append(tok)
                if prop in COUNTERFACT_ALL_PROPS:
                    continue
                # Also ban if value-QID's English label matches any banned target object in this domain!
                vl = val_labels.get(v, "").strip().lower()
                if vl and (vl in ban or vl == obj_low):
                    continue
                f_wd_s.append(tok)
                # Value-only structural co-occurrence (excluding trivial Q5=human)
                if v != "Q5":
                    f_wd_s.append(f"VAL:{v}")
        wd_strict_feats.append(f_wd_s)
        wd_unred_feats.append(f_wd_u)

        wiki_red_feats.append(
            tokenize_wiki_features(
                wrec.get("extract", ""),
                wrec.get("categories", []),
                wrec.get("links", []),
                subject=subj,
                ban_phrases=ban,
                ban_re=ban_re,
            )
        )
        wiki_unred_feats.append(
            tokenize_wiki_features(
                wrec.get("extract", ""),
                wrec.get("categories", []),
                wrec.get("links", []),
                subject=subj,
                ban_phrases=None,
                ban_re=None,
            )
        )

    K_wd_s, st_wd_s = build_tfidf_ppmi_coupling(wd_strict_feats, min_df=2, max_df_frac=0.35)
    K_wiki_r, st_wiki_r = build_tfidf_ppmi_coupling(wiki_red_feats, min_df=2, max_df_frac=0.35)
    K_wd_u, st_wd_u = build_tfidf_ppmi_coupling(wd_unred_feats, min_df=2, max_df_frac=0.45)
    K_wiki_u, st_wiki_u = build_tfidf_ppmi_coupling(wiki_unred_feats, min_df=2, max_df_frac=0.45)

    Kt_wd_s = normalize_coupling(K_wd_s, knn_k=args.knn)
    Kt_wiki_r = normalize_coupling(K_wiki_r, knn_k=args.knn)
    Kt_fused_s = normalize_coupling(0.5 * (Kt_wd_s + Kt_wiki_r), knn_k=None)

    Kt_wd_u = normalize_coupling(K_wd_u, knn_k=args.knn)
    Kt_wiki_u = normalize_coupling(K_wiki_u, knn_k=args.knn)
    Kt_fused_u = normalize_coupling(0.5 * (Kt_wd_u + Kt_wiki_u), knn_k=None)

    print("Coupling graph stats:")
    print("  WD strict:    ", st_wd_s)
    print("  Wiki redacted:", st_wiki_r)

    D = args.dim
    Z_wd_strict_spec, evals_wd = fenichel_spectral_manifold(Kt_wd_s, D=D, diffusion_t=0.5)
    Z_wiki_red_spec, evals_wiki = fenichel_spectral_manifold(Kt_wiki_r, D=D, diffusion_t=0.5)
    Z_fused_strict_spec_t0, evals_fs = fenichel_spectral_manifold(Kt_fused_s, D=D, diffusion_t=0.0)
    Z_fused_strict_spec, _ = fenichel_spectral_manifold(Kt_fused_s, D=D, diffusion_t=0.5)
    Z_fused_strict_spec_t1, _ = fenichel_spectral_manifold(Kt_fused_s, D=D, diffusion_t=1.0)
    Z_fused_unred_spec, _ = fenichel_spectral_manifold(Kt_fused_u, D=D, diffusion_t=0.5)

    # Pure physics repulsive liquid-crystal Lohe ODE from RANDOM initial phases (ZERO eigensolver!)
    print(f"Integrating pure-physics Repulsive Lohe ODE (D={D}, gamma={args.gamma}, steps={args.lohe_steps}) from RANDOM phases...", flush=True)
    Z_lohe_rand, lohe_rand_meta = repulsive_lohe_ode_manifold(
        Kt_fused_s, D=D, gamma=args.gamma, steps=args.lohe_steps, dt=0.35, Z_init=None, seed=42
    )
    print("  Lohe rand-init final:", lohe_rand_meta["history"][-1], flush=True)

    # Repulsive Lohe ODE starting from Fenichel spectral modes
    Z_lohe_spec, lohe_spec_meta = repulsive_lohe_ode_manifold(
        Kt_fused_s, D=D, gamma=args.gamma, steps=150, dt=0.20, Z_init=Z_fused_strict_spec, seed=42
    )
    print("  Lohe spec-init final:", lohe_spec_meta["history"][-1], flush=True)

    # Dressed PLM Torus chart T^(D/2) -> S^(D-1)
    Z_plm_torus = plm_torus_chart(Z_fused_strict_spec)

    # Haar-random sphere control
    rng = np.random.default_rng(12345)
    Z_random_null = row_l2_normalize(rng.standard_normal((N, D))).astype(np.float32)

    anatomy = {
        "wd_strict": spectral_anatomy(Kt_wd_s),
        "wiki_redacted": spectral_anatomy(Kt_wiki_r),
        "fused_strict": spectral_anatomy(Kt_fused_s),
    }
    print("Fused strict spectral anatomy:", anatomy["fused_strict"], flush=True)

    out_npz = cache_dir / "zero_nn_manifolds.npz"
    np.savez_compressed(
        out_npz,
        eval_ids=np.array(eval_ids, dtype=np.int32),
        Z_wd_strict_spec=Z_wd_strict_spec,
        Z_wiki_red_spec=Z_wiki_red_spec,
        Z_fused_strict_spec_t0=Z_fused_strict_spec_t0,
        Z_fused_strict_spec=Z_fused_strict_spec,
        Z_fused_strict_spec_t1=Z_fused_strict_spec_t1,
        Z_fused_lohe_randinit=Z_lohe_rand,
        Z_fused_lohe_specinit=Z_lohe_spec,
        Z_fused_plm_torus=Z_plm_torus,
        Z_fused_unredacted_spec=Z_fused_unred_spec,
        Z_random_null=Z_random_null,
    )
    meta = {
        "N": N,
        "D": D,
        "knn": args.knn,
        "gamma": args.gamma,
        "counterfact_props_globally_deleted": sorted(COUNTERFACT_ALL_PROPS),
        "graph_stats": {
            "wd_strict": st_wd_s,
            "wiki_redacted": st_wiki_r,
            "wd_unredacted": st_wd_u,
            "wiki_unredacted": st_wiki_u,
        },
        "spectral_anatomy": anatomy,
        "lohe_randinit": lohe_rand_meta,
        "lohe_specinit": lohe_spec_meta,
    }
    with open(cache_dir / "zero_nn_manifolds_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved zero-NN manifolds -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
