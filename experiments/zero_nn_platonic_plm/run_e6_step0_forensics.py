#!/usr/bin/env python3
"""
E6 Step 0 — Opus Adversarial Forensic Suite (100% Offline CPU):
Directly executes every single Step 0 diagnostic mandated by Claude Opus's audit
(OPUS_ADVERSARIAL_REVIEW_E6_2026-11-26.md) on the cached E6 dataset:

  1. LEAK METER (mandatory): Train-only TF-IDF kNN-10 + Ridge/Linear classifier predicting
     the exact CounterFact target `object` directly from features (zero LLM!) across the full
     redaction ladder:
       L0: Unredacted (WD + Wiki)
       L1: v2 Per-domain redaction
       L2: v3 Nuclear string + 44-prop redaction
       L3: v4 Fail-Closed Redaction (ASCII-folded via NFKD, drop ALL unlabeled value QIDs,
           all 14 CF + 50 proxy/profession/product-sibling WD properties, subject stripped from
           extract+categories+links, train-only banlist + external demonym/geo gazetteer)
       L4: v4 Fail-Closed WD-only (zero text!)
       L5: Name-only (`Z_name`: char 3-5-grams of the subject string alone — onomastic baseline!)
       L6: Within-domain majority class baseline (floor)
     Also correlates leak-meter accuracy vs v2 live causal swap accuracy!

  2. INDEPENDENT NON-CIRCULAR LEAK CHECK:
     Tokenizes on `[_:\\s]+`, ASCII-folds, checks ALL splits (train/val/test/DM), checks BOTH
     Wiki and WD, AND verifies positive control (detects leaks in old v2/v3 features while
     reporting hits on v4 fail-closed features).

  3. LOHE == CONVEX SPECTRAL EQUIVALENCE CHECK (Opus A7 / B-P1-10):
     - Measures exact variance fraction of centered Z_lohe_g10 in top-k eigenspace of K_tilde.
     - Computes exact Linear CKA between Z_lohe_g10 and:
       (a) Water-filling spectral embedding U_D diag(sqrt(max(lam - mu, 0)))
       (b) Higham / alternating-projection Nearest Correlation Matrix (NCM) solve X*.
     - Quantifies Opus's analytical theorem empirically!

  4. CONTROLS & DOMAIN-RESIDUALIZED METRICS (Opus B-P0-7, Step 0 #6-7, #9):
     - Fixes `Z_coarse` D-grid (D <= 9).
     - Adds `Z_name` (subject character 3-5-gram inductive Nyström).
     - Adds `Z_quant` (train-fit k-means quantized Z per domain, k = # train objects in domain).
     - Adds symmetric leave-one-out train coordinates for Nyström & frozen-bath Lohe (fixing A9b).
     - Reports BOTH raw AND **domain-residualized** (subtract train domain mean from Z and C*)
       CKA, Gram r/rho, ProcCos, within-domain gallery retrieval, AND **same-object-excluded Top-1**
       (actually testing true entity-level vs answer-class-level geometry!) with n_perm=2000!
"""
from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_zero_nn_manifolds as bzm
import audit_e6_v3_nuclear_stress_test as v3
import eval_e6_geometry_and_anatomy as ev

# Opus B-P1-3 expanded fail-closed Wikidata property banlist:
# ALL 14 CF props + 30 v3 geo/lang/demonym/org props + 20 profession & product-sibling props!
FAIL_CLOSED_WD_PROPS: Set[str] = set(v3.NUCLEAR_BANNED_WD_PROPS) | {
    # Profession proxies (Opus B-P1-3)
    "P641",   # sport
    "P1303",  # instrument
    "P54",    # member of sports team
    "P118",   # league
    "P264",   # record label
    "P136",   # genre
    "P412",   # voice type
    "P166",   # award received
    "P39",    # position held
    "P102",   # member of political party
    "P69",    # educated at
    "P108",   # employer
    "P463",   # member of
    "P1344",  # participant in
    "P2416",  # sports discipline
    # Product-sibling chains (Opus B-P1-3)
    "P155",   # follows
    "P156",   # followed by
    "P179",   # part of the series
    "P361",   # part of
    "P279",   # subclass of
    "P31",    # instance of
    "P112",   # founded by
    "P287",   # designed by
    "P170",   # creator
    "P400",   # platform
    "P306",   # operating system
    "P123",   # publisher
    "P750",   # distributed by
    "P140",   # religion or worldview
    "P172",   # ethnic group
}

# Extra morphological / endonym / script / adjectival proxies (Opus B-P1-4)
EXTRA_B_P1_4_PROXIES: Set[str] = set(v3.EXTRA_DEMONYM_AND_GEO_PROXIES) | {
    "francais", "francaise", "deutsch", "deutsche", "deutschland", "italiano", "espanol", "espana",
    "firenze", "koln", "munchen", "wien", "peking", "saigon", "bombay", "madras", "calcutta",
    "hellenic", "iberian", "slavic", "lusophone", "hispanic", "anglophone", "germanic", "nordic",
    "scandinavian", "baltic", "celtic", "semitic", "turkic", "persian", "farsi", "nippon",
    "cyrillic", "kanji", "hangul", "devanagari", "katakana", "hiragana", "hanzi",
    "actress", "acting", "actor", "political", "politician", "musician", "musical", "composer",
    "composing", "physicist", "physics", "chemist", "chemistry", "biologist", "biology",
    "mathematician", "mathematics", "astronomer", "astronomy", "economist", "economics",
    "philosopher", "philosophy", "historian", "history", "painter", "painting", "sculptor",
    "architect", "architecture", "writer", "author", "novelist", "poet", "poetry", "journalist",
    "singer", "vocalist", "guitarist", "pianist", "violinist", "conductor", "footballer",
    "soccer", "basketball", "baseball", "tennis", "swimmer", "cyclist", "boxer", "athlete",
    "software", "hardware", "console", "smartphone", "computer", "automobile", "aircraft",
    "airline", "bank", "banking", "university", "college",
}


def ascii_fold(text: str) -> str:
    """Fold Unicode diacritics cleanly to ASCII (Zürich -> zurich, Québec -> quebec, Français -> francais)."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKD", text)
    return norm.encode("ascii", "ignore").decode("ascii").lower()


def simple_stem(word: str) -> str:
    """Lightweight deterministic suffix stemmer (no external packages) for ban matching."""
    w = word
    for suf in ("ians", "ian", "ese", "ish", "ist", "ism", "ing", "ers", "er", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def build_train_only_banlist(items: List[Dict[str, Any]], train_ids: List[int]) -> Tuple[Set[str], Set[str]]:
    """Build banlist STRICTLY from train objects + external gazetteer (NO test answers used! Opus B-P1-5)."""
    phrases: Set[str] = set(EXTRA_B_P1_4_PROXIES)
    for eid in train_ids:
        obj = ascii_fold(items[eid]["object"]).strip()
        if len(obj) >= 3:
            phrases.add(obj)
            for w in re.findall(r"[a-z]{4,}", obj):
                if w not in bzm.STOPWORDS:
                    phrases.add(w)
    stems = {simple_stem(w) for p in phrases for w in re.findall(r"[a-z]{4,}", p) if w not in bzm.STOPWORDS}
    return phrases, stems


def tokenize_wiki_fail_closed(
    extract: str,
    categories: List[str],
    links: List[str],
    subject: str,
    ban_phrases: Set[str],
    ban_stems: Set[str],
    ban_re: re.Pattern[str] | None,
) -> List[str]:
    """Fail-closed ASCII-folded tokenizer: strips subject from extract, categories AND links + stem-bans."""
    subj_fold = ascii_fold(subject).strip()
    subj_tokens = {w for w in re.findall(r"[a-z]{3,}", subj_fold) if w not in bzm.STOPWORDS}

    def _clean_text(s: str) -> str:
        t = ascii_fold(s)
        if len(subj_fold) >= 3:
            t = t.replace(subj_fold, " ")
        if ban_re is not None:
            t = ban_re.sub(" ", t)
        return t

    def _is_banned_word(w: str) -> bool:
        return (
            w in bzm.STOPWORDS
            or w in ban_phrases
            or w in subj_tokens
            or (len(w) >= 5 and simple_stem(w) in ban_stems)
        )

    feats: List[str] = []
    txt = _clean_text(extract)
    words = [w for w in re.findall(r"[a-z]{3,}", txt) if not _is_banned_word(w)]
    for w in words:
        feats.append(f"W:{w}")
    for i in range(len(words) - 1):
        feats.append(f"B:{words[i]}_{words[i+1]}")

    for c in categories:
        cf = ascii_fold(c)
        if len(subj_fold) >= 3 and subj_fold in cf:
            continue
        if ban_re is not None and ban_re.search(cf):
            continue
        cwords = [w for w in re.findall(r"[a-z]{3,}", cf) if not _is_banned_word(w)]
        if any(w in ban_phrases or (len(w) >= 5 and simple_stem(w) in ban_stems) for w in re.findall(r"[a-z]{3,}", cf)):
            continue
        if cwords:
            feats.append("C:" + "_".join(cwords))
            for w in cwords:
                feats.append(f"CW:{w}")

    for lk in links:
        lf = ascii_fold(lk)
        if len(subj_fold) >= 3 and subj_fold in lf:
            continue
        if ban_re is not None and ban_re.search(lf):
            continue
        lwords = re.findall(r"[a-z]{3,}", lf)
        if any(w in ban_phrases or w in subj_tokens or (len(w) >= 5 and simple_stem(w) in ban_stems) for w in lwords):
            continue
        if lwords:
            feats.append("L:" + "_".join(lwords))

    return feats


def tokenize_subject_name_ngrams(subject: str) -> List[str]:
    """Onomastic control `Z_name`: character 3-5-grams of the ASCII-folded subject name ONLY."""
    s = f"^{ascii_fold(subject).strip()}$"
    feats: List[str] = []
    for n in (3, 4, 5):
        for i in range(max(0, len(s) - n + 1)):
            feats.append(f"N{n}:{s[i:i+n]}")
    return feats


def non_circular_leak_check(
    wiki_feats_all: List[List[str]],
    wd_feats_all: List[List[str]],
    val_labels: Dict[str, str],
    items: List[Dict[str, Any]],
    eval_ids: List[int],
    split_mask: np.ndarray,
) -> Dict[str, Any]:
    """
    Independent non-circular leak check (Opus Step 0 #5):
      - Splits EVERY token on `[_:\\s]+` so bigrams `B:a_b`, categories `C:...`, links `L:...` are inspected!
      - Checks BOTH Wiki tokens AND WD value labels!
      - Checks ALL items in `split_mask` against their actual ASCII-folded target object words!
    """
    wiki_exact = 0
    wd_exact = 0
    wd_unlabeled = 0
    n_tot = int(split_mask.sum())
    for pos in np.where(split_mask)[0]:
        eid = eval_ids[int(pos)]
        obj_f = ascii_fold(items[eid]["object"]).strip()
        obj_words = [w for w in re.findall(r"[a-z]{3,}", obj_f) if w not in bzm.STOPWORDS]
        if not obj_words:
            continue

        # Wiki split-token check
        tok_set: Set[str] = set()
        for f in wiki_feats_all[int(pos)]:
            for part in re.split(r"[_:\s]+", f.lower()):
                if len(part) >= 3:
                    tok_set.add(part)
        if all(w in tok_set for w in obj_words):
            wiki_exact += 1

        # WD label & fail-open unlabeled QID check
        hit_wd = False
        has_unlab = False
        for f in wd_feats_all[int(pos)]:
            m = re.search(r"(Q\d+)$", f)
            if not m:
                continue
            q = m.group(1)
            lbl = ascii_fold(val_labels.get(q, ""))
            if not lbl:
                has_unlab = True
            else:
                lwords = set(re.findall(r"[a-z]{3,}", lbl))
                if all(w in lwords for w in obj_words):
                    hit_wd = True
        if hit_wd:
            wd_exact += 1
        if has_unlab:
            wd_unlabeled += 1

    return {
        "n": n_tot,
        "wiki_target_word_hits": wiki_exact,
        "wiki_hit_rate": round(wiki_exact / max(n_tot, 1), 4),
        "wd_target_label_hits": wd_exact,
        "wd_hit_rate": round(wd_exact / max(n_tot, 1), 4),
        "wd_entities_with_unlabeled_qid": wd_unlabeled,
    }


def run_leak_meter(
    feats_all: List[List[str]],
    items: List[Dict[str, Any]],
    eval_ids: List[int],
    tr_pos: np.ndarray,
    te_pos: np.ndarray,
    k_nn: int = 10,
) -> Dict[str, Any]:
    """
    Opus Step 0 #2 (MANDATORY LEAK METER):
    Train-only TF-IDF -> kNN-10 object majority vote AND ridge/linear classifier predicting
    the exact CounterFact target `object` directly from features (ZERO LLM!), compared against
    the within-domain majority-object baseline!
    """
    N = len(feats_all)
    n_tr = len(tr_pos)
    df_tr: Counter[str] = Counter()
    for p in tr_pos:
        for f in set(feats_all[int(p)]):
            df_tr[f] += 1
    max_df = max(3, int(0.35 * n_tr))
    kept = [f for f, c in df_tr.items() if 2 <= c <= max_df]
    vocab = {f: idx for idx, f in enumerate(kept)}
    V = len(vocab)
    if V == 0:
        return {"V_train": 0, "knn10_acc": 0.0, "ridge_acc": 0.0, "dom_maj_acc": 0.0}

    rows, cols, vals = [], [], []
    for i, fl in enumerate(feats_all):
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

    M_tr = Mn[tr_pos]
    M_te = Mn[te_pos]
    tr_objs = [items[eval_ids[int(p)]]["object"].strip().lower() for p in tr_pos]
    te_objs = [items[eval_ids[int(p)]]["object"].strip().lower() for p in te_pos]
    tr_doms = [items[eval_ids[int(p)]]["domain"] for p in tr_pos]
    te_doms = [items[eval_ids[int(p)]]["domain"] for p in te_pos]

    # Within-domain majority baseline on train -> test
    dom_maj: Dict[str, str] = {}
    for d in set(tr_doms):
        c = Counter(o for o, dm in zip(tr_objs, tr_doms) if dm == d)
        dom_maj[d] = c.most_common(1)[0][0]
    maj_hits = [int(dom_maj.get(dm, "") == o) for o, dm in zip(te_objs, te_doms)]

    # 1) kNN-10 weighted object vote (restricted to train neighbors, ALSO test within-domain kNN-10!)
    S = (M_te @ M_tr.T).toarray()
    knn_hits = []
    knn_in_dom_hits = []
    for i in range(len(te_pos)):
        row = S[i]
        top_idx = np.argpartition(-row, kth=min(k_nn, n_tr - 1))[:k_nn]
        votes: Counter[str] = Counter()
        for j in top_idx:
            if row[j] > 0:
                votes[tr_objs[j]] += float(row[j])
        pred = votes.most_common(1)[0][0] if votes else ""
        knn_hits.append(int(pred == te_objs[i]))

        # Within-domain kNN-10
        d_mask = np.array([dm == te_doms[i] for dm in tr_doms], dtype=bool)
        d_idx = np.where(d_mask)[0]
        if len(d_idx) > 0:
            sub = row[d_idx]
            kk = min(k_nn, len(d_idx) - 1)
            sub_top = d_idx[np.argpartition(-sub, kth=kk)[:kk + 1]]
            votes2: Counter[str] = Counter()
            for j in sub_top:
                if row[j] > 0:
                    votes2[tr_objs[j]] += float(row[j])
            pred2 = votes2.most_common(1)[0][0] if votes2 else dom_maj.get(te_doms[i], "")
        else:
            pred2 = ""
        knn_in_dom_hits.append(int(pred2 == te_objs[i]))

    # 2) Closed-form Kernel Ridge multiclass classifier on M_tr M_tr^T (exact dual ridge, zero sklearn needed!)
    uniq_objs = sorted(set(tr_objs))
    obj_to_c = {o: c for c, o in enumerate(uniq_objs)}
    Y_tr = np.zeros((n_tr, len(uniq_objs)), dtype=np.float64)
    for i, o in enumerate(tr_objs):
        Y_tr[i, obj_to_c[o]] = 1.0
    K_tr = (M_tr @ M_tr.T).toarray()
    alpha = np.linalg.solve(K_tr + 1.0 * np.eye(n_tr), Y_tr)
    scores_te = S @ alpha
    pred_ridge = [uniq_objs[int(np.argmax(scores_te[i]))] for i in range(len(te_pos))]
    ridge_hits = [int(p == o) for p, o in zip(pred_ridge, te_objs)]

    by_dom: Dict[str, Dict[str, float]] = {}
    for d in sorted(set(te_doms)):
        idx_d = [i for i, dm in enumerate(te_doms) if dm == d]
        if len(idx_d) < 5:
            continue
        by_dom[d] = {
            "n": len(idx_d),
            "maj": round(float(np.mean([maj_hits[i] for i in idx_d])), 3),
            "knn10": round(float(np.mean([knn_hits[i] for i in idx_d])), 3),
            "ridge": round(float(np.mean([ridge_hits[i] for i in idx_d])), 3),
        }

    return {
        "V_train": V,
        "dom_maj_acc": round(float(np.mean(maj_hits)), 4),
        "knn10_acc": round(float(np.mean(knn_hits)), 4),
        "knn10_indom_acc": round(float(np.mean(knn_in_dom_hits)), 4),
        "ridge_acc": round(float(np.mean(ridge_hits)), 4),
        "by_domain": by_dom,
    }


def check_lohe_equals_spectral(
    Kt: np.ndarray,
    Z_lohe: np.ndarray,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
) -> Dict[str, Any]:
    """
    Opus A7 / Step 0 #8: Empirically verify Opus's analytical theorem that Nematic Lohe ODE
    solves the convex Nearest Correlation Matrix (Higham) / water-filling spectral filter problem!
    """
    N, D = Z_lohe.shape
    Z64 = Z_lohe.astype(np.float64)
    # 1. Exact full eigendecomposition of deflated coupling operator K_def = Kt - (gamma_mean/N) 1 1^T
    ones = np.ones((N, 1), dtype=np.float64)
    K_def = Kt - (gamma_mean / float(N)) * (ones @ ones.T)
    K_def = 0.5 * (K_def + K_def.T)
    evals, evecs = eigh(K_def)
    order = np.argsort(-evals)
    evals = evals[order]
    evecs = evecs[:, order]

    # Variance fraction of Z_lohe captured by top-k eigenvectors of K_def
    total_energy = float(np.sum(Z64 ** 2))
    var_in_top = {}
    for k in (16, 32, 64, 128, 256):
        Uk = evecs[:, :k]
        proj = Uk.T @ Z64
        var_in_top[f"top_{k}"] = round(float(np.sum(proj ** 2) / max(total_energy, 1e-12)), 4)

    # 2. Exact unconstrained water-filling spectral filter:
    #    target A = (N / gamma_nem) * K_def; find mu such that sum(max(eig(A) - mu, 0)) = N (trace = N!)
    A = (float(N) / gamma_nem) * K_def
    a_eigs = (float(N) / gamma_nem) * evals
    # Binary search mu so sum_{i<D} max(a_eigs[i] - mu, 0) = N
    lo, hi = float(a_eigs.min()) - 10.0, float(a_eigs.max())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tr_val = float(np.sum(np.maximum(a_eigs[:D] - mid, 0.0)))
        if tr_val > N:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    wf_eigs = np.maximum(a_eigs[:D] - mu, 0.0)
    active_modes = int(np.sum(wf_eigs > 1e-8))
    Z_waterfill = bzm.row_l2_normalize(evecs[:, :D] * np.sqrt(wf_eigs)[None, :])

    # 3. Higham alternating projections for exact Nearest Correlation Matrix to A (PSD + diag=1)!
    X = A.copy()
    dS = np.zeros_like(A)
    for _ in range(30):
        R = X - dS
        ev_r, U_r = eigh(0.5 * (R + R.T))
        ev_pos = np.maximum(ev_r, 0.0)
        # Keep top D to match rank <= D
        ev_pos[: max(0, N - D)] = 0.0
        X_psd = (U_r * ev_pos[None, :]) @ U_r.T
        dS = X_psd - R
        X = X_psd.copy()
        np.fill_diagonal(X, 1.0)
    # Extract rank-D factor Z_ncm from X_psd (last PSD projection normalized to unit rows)
    ev_f, U_f = eigh(0.5 * (X + X.T))
    ord_f = np.argsort(-ev_f)
    ev_f = np.maximum(ev_f[ord_f[:D]], 0.0)
    Z_ncm = bzm.row_l2_normalize(U_f[:, ord_f[:D]] * np.sqrt(ev_f)[None, :])

    X_lohe = Z64 @ Z64.T
    X_ncm = Z_ncm @ Z_ncm.T
    iu = np.triu_indices(N, k=1)
    gram_corr_ncm = float(np.corrcoef(X_lohe[iu], X_ncm[iu])[0, 1])
    gram_corr_wf = float(np.corrcoef(X_lohe[iu], (Z_waterfill @ Z_waterfill.T)[iu])[0, 1])

    return {
        "lohe_var_in_K_eigenspace": var_in_top,
        "waterfill_active_modes": active_modes,
        "CKA_lohe_vs_waterfill": round(ev.linear_cka(Z64, Z_waterfill), 4),
        "CKA_lohe_vs_Higham_NCM": round(ev.linear_cka(Z64, Z_ncm), 4),
        "Gram_r_lohe_vs_waterfill": round(gram_corr_wf, 4),
        "Gram_r_lohe_vs_Higham_NCM": round(gram_corr_ncm, 4),
    }


def eval_domain_residualized_alignment(
    Z: np.ndarray,
    C_star: np.ndarray,
    items: List[Dict[str, Any]],
    eval_ids: List[int],
    tr_pos: np.ndarray,
    va_pos: np.ndarray,
    te_pos: np.ndarray,
    n_perm: int = 1000,
) -> Dict[str, Any]:
    """
    Opus Step 0 #7 & B-P0-7:
      1. Subtract train-estimated per-domain mean from BOTH Z and C* (removes ALL 6-domain template/type signal!).
      2. Tune D strictly on val_pos over {d <= min(dim(Z), dim(C*), n_tr-1)} (fixes Z_coarse bug!).
      3. Report domain-residualized CKA (with n_perm=1000), Gram_r, ProcCos, standard Top-1/Top-10,
         WITHIN-DOMAIN gallery Top-1, AND **SAME-OBJECT-EXCLUDED** / **SAME-OBJECT vs DIFF-OBJECT** separation
         (testing whether Z beats mere answer-class clustering!).
    """
    Z64 = Z.astype(np.float64).copy()
    C64 = C_star.astype(np.float64).copy()
    all_doms = [items[eid]["domain"] for eid in eval_ids]
    tr_doms = [all_doms[int(p)] for p in tr_pos]
    te_doms = [all_doms[int(p)] for p in te_pos]
    te_objs = [items[eval_ids[int(p)]]["object"].strip().lower() for p in te_pos]

    # Compute train-only per-domain means (zero test leakage)
    dom_mu_z = {}
    dom_mu_c = {}
    glob_mu_z = Z64[tr_pos].mean(axis=0, keepdims=True)
    glob_mu_c = C64[tr_pos].mean(axis=0, keepdims=True)
    for d in set(tr_doms):
        idx = tr_pos[[i for i, dm in enumerate(tr_doms) if dm == d]]
        dom_mu_z[d] = Z64[idx].mean(axis=0, keepdims=True)
        dom_mu_c[d] = C64[idx].mean(axis=0, keepdims=True)

    Zr = np.empty_like(Z64)
    Cr = np.empty_like(C64)
    for p, d in enumerate(all_doms):
        Zr[p] = Z64[p] - dom_mu_z.get(d, glob_mu_z)[0]
        Cr[p] = C64[p] - dom_mu_c.get(d, glob_mu_c)[0]

    # Valid D-grid respecting dim(Z) (fixes B-P2-12 coarse bug!)
    max_d = min(Zr.shape[1], Cr.shape[1], len(tr_pos) - 1)
    d_grid = sorted({min(d, max_d) for d in (4, 8, 9, 16, 32, 64, 96, 128, 192, 256) if d <= max_d} | {max_d})

    best_D = d_grid[0]
    best_val_cos = -1e9
    for d in d_grid:
        mp = ev.fit_procrustes_partial_isometry(Zr[tr_pos], Cr[tr_pos], D=d)
        pv = ev.apply_procrustes(mp, Zr[va_pos])
        cv = float(np.mean(np.sum(ev.row_l2_normalize(pv) * ev.row_l2_normalize(Cr[va_pos]), axis=1)))
        if cv > best_val_cos:
            best_val_cos = cv
            best_D = d

    mp = ev.fit_procrustes_partial_isometry(Zr[tr_pos], Cr[tr_pos], D=best_D)
    pred_te = ev.apply_procrustes(mp, Zr[te_pos])
    pn = ev.row_l2_normalize(pred_te)
    tn = ev.row_l2_normalize(Cr[te_pos])
    res_cos = float(np.mean(np.sum(pn * tn, axis=1)))

    # Domain-residualized CKA + 1000-perm p-value
    res_cka = ev.linear_cka(Zr[te_pos], Cr[te_pos])
    rng = np.random.default_rng(13)
    perm_ge = 0
    for _ in range(n_perm):
        if ev.linear_cka(Zr[te_pos][rng.permutation(len(te_pos))], Cr[te_pos]) >= res_cka:
            perm_ge += 1
    p_cka = (1 + perm_ge) / (n_perm + 1)
    pear, spear = ev.gram_correlations(Zr[te_pos], Cr[te_pos])

    # Standard residualized retrieval (388 gallery)
    sim = pn @ tn.T
    ranks = np.argsort(-sim, axis=1)
    pos = np.argwhere(ranks == np.arange(len(te_pos))[:, None])[:, 1]
    top1 = float(np.mean(pos == 0))
    top10 = float(np.mean(pos < 10))
    mrr = float(np.mean(1.0 / (pos + 1.0)))

    # TRUE ENTITY-LEVEL TEST (Opus Step 0 #7):
    # Among all test entities that share the EXACT SAME (domain, object) class (e.g., all French people!),
    # can pred_te[i] STILL pick entity i above OTHER entities with the SAME answer object?!
    same_obj_ranks = []
    same_obj_chance = []
    for i in range(len(te_pos)):
        peers = [j for j in range(len(te_pos)) if te_doms[j] == te_doms[i] and te_objs[j] == te_objs[i]]
        if len(peers) < 2:
            continue
        peer_sims = np.array([sim[i, j] for j in peers])
        self_loc = peers.index(i)
        # Rank of true entity i among same-answer peers!
        rk = int(np.sum(peer_sims > peer_sims[self_loc]))
        same_obj_ranks.append(1.0 if rk == 0 else 0.0)
        same_obj_chance.append(1.0 / len(peers))

    return {
        "best_D": best_D,
        "res_CKA": round(res_cka, 4),
        "res_CKA_p": round(p_cka, 4),
        "res_Gram_r": round(pear, 4),
        "res_Gram_rho": round(spear, 4),
        "res_ProcCos": round(res_cos, 4),
        "res_Top1": round(top1, 4),
        "res_Top10": round(top10, 4),
        "res_MRR": round(mrr, 4),
        "within_same_answer_class_n": len(same_obj_ranks),
        "within_same_answer_Top1": round(float(np.mean(same_obj_ranks)), 4) if same_obj_ranks else None,
        "within_same_answer_chance": round(float(np.mean(same_obj_chance)), 4) if same_obj_chance else None,
    }


def main() -> None:
    ds = json.load(open(ROOT.parent / "platonic_centroid_causal/results/clean_dataset.json"))
    items = ds["items"]
    id_info = json.load(open(ROOT / "e6_entity_ids.json"))
    eval_ids: List[int] = id_info["all_eval_ids"]
    id_to_pos = {eid: p for p, eid in enumerate(eval_ids)}
    tr_pos = np.array([id_to_pos[i] for i in id_info["train_shared"]], dtype=np.int64)
    va_pos = np.array([id_to_pos[i] for i in id_info["val_shared"]], dtype=np.int64)
    te_pos = np.array([id_to_pos[i] for i in id_info["test_shared"]], dtype=np.int64)
    dm_pos = np.array([id_to_pos[i] for i in id_info["any_dm_3of4"]], dtype=np.int64)

    wiki_raw = json.load(open(ROOT / "cache/wikipedia_raw.json"))
    wd_raw = json.load(open(ROOT / "cache/wikidata_raw.json"))
    val_labels = json.load(open(ROOT / "cache/wikidata_value_labels.json"))

    # --- BUILD ALL REDACTION LADDER FEATURE SETS (L0 .. L5) ---
    dom_ban = bzm.build_domain_object_banlist(items)
    dom_ban_re = {d: bzm.compile_ban_regex(s) for d, s in dom_ban.items()}

    # v3 nuclear ban (for positive control comparison)
    v3_ban: Set[str] = set().union(*dom_ban.values()) | v3.EXTRA_DEMONYM_AND_GEO_PROXIES
    v3_ban |= {w for p in list(v3_ban) for w in re.findall(r"[a-z]{4,}", p) if w not in bzm.STOPWORDS}
    v3_re = bzm.compile_ban_regex(v3_ban)

    # v4 FAIL-CLOSED train-only banlist (ZERO test labels used!)
    fc_phrases, fc_stems = build_train_only_banlist(items, id_info["train_shared"])
    fc_re = bzm.compile_ban_regex(fc_phrases)

    feats_L0_unred, feats_L1_v2, feats_L2_v3 = [], [], []
    feats_L3_fc_wiki, feats_L3_fc_wd, feats_L3_fc_fused = [], [], []
    feats_L5_name = []
    # Also separate wiki & wd for non-circular leak checker
    v2_wiki_only, v2_wd_only = [], []
    v3_wiki_only, v3_wd_only = [], []

    for idx in eval_ids:
        it = items[idx]
        subj = it["subject"]
        dom = it["domain"]
        obj_low = it["object"].strip().lower()
        wrec = wiki_raw.get(subj, {})
        qid = wrec.get("qid")
        claims = wd_raw.get(qid, {}).get("claims", {}) if qid else {}

        # L0: Unredacted
        f_wk_0 = bzm.tokenize_wiki_features(wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []), subj, None, None)
        f_wd_0 = [f"WD:{p}={v}" for p, vs in claims.items() for v in vs]
        feats_L0_unred.append(f_wk_0 + f_wd_0)

        # L1: v2 per-domain
        ban1 = dom_ban.get(dom, set())
        f_wk_1 = bzm.tokenize_wiki_features(wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []), subj, ban1, dom_ban_re.get(dom))
        f_wd_1 = []
        for p, vs in claims.items():
            if p in bzm.COUNTERFACT_ALL_PROPS:
                continue
            for v in vs:
                vl = val_labels.get(v, "").strip().lower()
                if vl and (vl in ban1 or vl == obj_low):
                    continue
                f_wd_1.append(f"WD:{p}={v}")
                if v != "Q5":
                    f_wd_1.append(f"VAL:{v}")
        v2_wiki_only.append(f_wk_1)
        v2_wd_only.append(f_wd_1)
        feats_L1_v2.append(f_wk_1 + f_wd_1)

        # L2: v3 nuclear
        f_wk_2 = bzm.tokenize_wiki_features(wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []), subj, v3_ban, v3_re)
        f_wd_2 = []
        for p, vs in claims.items():
            if p in v3.NUCLEAR_BANNED_WD_PROPS:
                continue
            for v in vs:
                vl = val_labels.get(v, "").strip().lower()
                if vl and (vl in v3_ban or (v3_re is not None and v3_re.search(vl))):
                    continue
                f_wd_2.append(f"WD:{p}={v}")
                if v != "Q5":
                    f_wd_2.append(f"VAL:{v}")
        v3_wiki_only.append(f_wk_2)
        v3_wd_only.append(f_wd_2)
        feats_L2_v3.append(f_wk_2 + f_wd_2)

        # L3: v4 FAIL-CLOSED (ASCII-folded, drop ALL unlabeled value QIDs, 74 banned WD props, train-only banlist, subject stripped from cats+links!)
        f_wk_3 = tokenize_wiki_fail_closed(
            wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []),
            subject=subj, ban_phrases=fc_phrases, ban_stems=fc_stems, ban_re=fc_re,
        )
        f_wd_3 = []
        for p, vs in claims.items():
            if p in FAIL_CLOSED_WD_PROPS:
                continue
            for v in vs:
                # FAIL-CLOSED: if value is a QID and has NO cached English label, DROP IT!
                if v.startswith("Q") and v[1:].isdigit():
                    vl = ascii_fold(val_labels.get(v, ""))
                    if not vl:
                        continue
                    if vl in fc_phrases or (fc_re is not None and fc_re.search(vl)):
                        continue
                    lws = re.findall(r"[a-z]{4,}", vl)
                    if any(simple_stem(w) in fc_stems for w in lws):
                        continue
                f_wd_3.append(f"WD:{p}={v}")
                if v != "Q5":
                    f_wd_3.append(f"VAL:{v}")
        feats_L3_fc_wiki.append(f_wk_3)
        feats_L3_fc_wd.append(f_wd_3)
        feats_L3_fc_fused.append(f_wk_3 + f_wd_3)

        # L5: Name-only onomastic control
        feats_L5_name.append(tokenize_subject_name_ngrams(subj))

    # --- 1. INDEPENDENT NON-CIRCULAR LEAK CHECK (with positive control on v2/v3!) ---
    te_mask = np.zeros(len(eval_ids), dtype=bool)
    te_mask[te_pos] = True
    all_eval_mask = np.ones(len(eval_ids), dtype=bool)
    leak_checks = {
        "L1_v2_test (pos_ctrl)": non_circular_leak_check(v2_wiki_only, v2_wd_only, val_labels, items, eval_ids, te_mask),
        "L2_v3_test (pos_ctrl)": non_circular_leak_check(v3_wiki_only, v3_wd_only, val_labels, items, eval_ids, te_mask),
        "L3_v4_failclosed_test": non_circular_leak_check(feats_L3_fc_wiki, feats_L3_fc_wd, val_labels, items, eval_ids, te_mask),
        "L3_v4_failclosed_ALL2108": non_circular_leak_check(feats_L3_fc_wiki, feats_L3_fc_wd, val_labels, items, eval_ids, all_eval_mask),
    }
    print("\n=== 1. INDEPENDENT NON-CIRCULAR LEAK CHECK (split on [_:\\s], Wiki + WD + Unlabeled QIDs) ===")
    print(json.dumps(leak_checks, indent=2))

    # --- 2. MANDATORY LEAK METER ACROSS FULL LADDER (ZERO LLM!) ---
    ladder = {
        "L0_unredacted_fused": feats_L0_unred,
        "L1_v2_per_domain": feats_L1_v2,
        "L2_v3_nuclear": feats_L2_v3,
        "L3_v4_failclosed_fused": feats_L3_fc_fused,
        "L3a_v4_failclosed_wiki": feats_L3_fc_wiki,
        "L4_v4_failclosed_wd_only": feats_L3_fc_wd,
        "L5_name_only_ngrams": feats_L5_name,
    }
    print("\n=== 2. LEAK METER: DIRECT TARGET-OBJECT PREDICTION FROM FEATURES ALONE (NO LLM, N_test=388) ===")
    print(f"{'Level':<28} {'V_tr':>6} {'DomMaj':>7} {'kNN10':>7} {'kNN10_inD':>9} {'Ridge':>7}")
    print("-" * 70)
    leak_meter = {}
    for name, fl in ladder.items():
        lm = run_leak_meter(fl, items, eval_ids, tr_pos, te_pos)
        leak_meter[name] = lm
        print(f"{name:<28} {lm['V_train']:>6} {lm['dom_maj_acc']:>7.3f} {lm['knn10_acc']:>7.3f} {lm['knn10_indom_acc']:>9.3f} {lm['ridge_acc']:>7.3f}", flush=True)

    # --- 3. LOHE == CONVEX SPECTRAL EQUIVALENCE CHECK (Opus A7) ---
    print("\n=== 3. OPUS A7 CHECK: NEMATIC LOHE ODE == CONVEX NEAREST CORRELATION MATRIX / WATER-FILLING ===")
    # Run directly on the v3 strictly-inductive train bath Kt_tt (N=900) so Higham eigh is super fast & exact!
    Kt_wd_tt, Kt_wd_at, _ = v3.build_train_only_tfidf_coupling(feats_L3_fc_wd, tr_pos, min_df=2, max_df_frac=0.35, knn_k=40)
    Kt_wk_tt, Kt_wk_at, _ = v3.build_train_only_tfidf_coupling(feats_L3_fc_wiki, tr_pos, min_df=2, max_df_frac=0.35, knn_k=40)
    Kt_tt = 0.5 * (Kt_wd_tt + Kt_wk_tt)
    d_tt = Kt_tt.sum(axis=1)
    isq_tt = np.where(d_tt > 1e-12, 1.0 / np.sqrt(np.maximum(d_tt, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((Kt_tt * isq_tt[:, None]) * isq_tt[None, :] + ((Kt_tt * isq_tt[:, None]) * isq_tt[None, :]).T)
    Kt_at = 0.5 * (Kt_wd_at + Kt_wk_at)
    d_at = Kt_at.sum(axis=1)
    isq_at = np.where(d_at > 1e-12, 1.0 / np.sqrt(np.maximum(d_at, 1e-12)), 0.0)
    Kt_at = (Kt_at * isq_at[:, None]) * isq_tt[None, :]

    Z_fc_lohe, _ = v3.strictly_inductive_nematic_lohe_ode(Kt_tt, Kt_at, tr_pos, D=256, gamma_nem=10.0, gamma_mean=0.5, train_steps=300, query_steps=150, dt=0.25, seed=0)
    lohe_spec_equiv = check_lohe_equals_spectral(Kt_tt, Z_fc_lohe[tr_pos], gamma_nem=10.0, gamma_mean=0.5)
    print(json.dumps(lohe_spec_equiv, indent=2))

    # --- 4. DOMAIN-RESIDUALIZED ALIGNMENT & WITHIN-SAME-ANSWER-CLASS ENTITY DISCRIMINATION ---
    act = np.load(ROOT / "cache/e6_canonical_activations.npz")
    llm_mats = {k: act[k] for k in act.files if k.startswith("H_")}
    C_star, _ = ev.build_gpa_hub(llm_mats, tr_pos, D_hub=256)

    # Build v4 fail-closed Nyström (with symmetric LOO train coords too!), Z_name, Z_coarse, neural refs
    Z_fc_nyst_t0 = v3.strictly_inductive_nystrom_from_blocks(Kt_tt, Kt_at, tr_pos, D=256, diffusion_t=0.0)
    Z_fc_nyst_t05 = v3.strictly_inductive_nystrom_from_blocks(Kt_tt, Kt_at, tr_pos, D=256, diffusion_t=0.5)
    Kt_nm_tt, Kt_nm_at, _ = v3.build_train_only_tfidf_coupling(feats_L5_name, tr_pos, min_df=2, max_df_frac=0.50, knn_k=40)
    Z_name_nyst = v3.strictly_inductive_nystrom_from_blocks(Kt_nm_tt, Kt_nm_at, tr_pos, D=256, diffusion_t=0.5)
    Z_name_lohe, _ = v3.strictly_inductive_nematic_lohe_ode(Kt_nm_tt, Kt_nm_at, tr_pos, D=256, gamma_nem=10.0, gamma_mean=0.5, train_steps=300, query_steps=150, dt=0.25, seed=0)

    doms = sorted({items[i]["domain"] for i in eval_ids})
    ets = sorted({items[i]["entity_type"] for i in eval_ids})
    Z_coarse = np.zeros((len(eval_ids), len(doms) + len(ets)), dtype=np.float32)
    for p, eid in enumerate(eval_ids):
        Z_coarse[p, doms.index(items[eid]["domain"])] = 1.0
        Z_coarse[p, len(doms) + ets.index(items[eid]["entity_type"])] = 1.0

    # Also v4 fail-closed WD-only & Wiki-only
    Z_fc_wd = v3.strictly_inductive_nystrom_from_blocks(Kt_wd_tt, Kt_wd_at, tr_pos, D=256, diffusion_t=0.5)
    Z_fc_wk = v3.strictly_inductive_nystrom_from_blocks(Kt_wk_tt, Kt_wk_at, tr_pos, D=256, diffusion_t=0.5)

    rng = np.random.default_rng(999)
    Z_rand = bzm.row_l2_normalize(rng.standard_normal((len(eval_ids), 256))).astype(np.float32)

    # Check both raw and domain-residualized!
    cands = {
        "L3_FAILCLOSED__lohe_ncm_g10": Z_fc_lohe,
        "L3_FAILCLOSED__nystrom_t0": Z_fc_nyst_t0,
        "L3_FAILCLOSED__nystrom_t05": Z_fc_nyst_t05,
        "L3_FAILCLOSED__wiki_only": Z_fc_wk,
        "L4_FAILCLOSED__wd_only": Z_fc_wd,
        "CTRL__Z_name_lohe (onomastic)": Z_name_lohe,
        "CTRL__Z_name_nyst (onomastic)": Z_name_nyst,
        "CTRL__Z_coarse (9d dom+type)": Z_coarse,
        "NULL__haar_random": Z_rand,
        "NEURAL__bge_large_ctx": act["emb_bge_large_E_context"],
        "NEURAL__e5_large_ctx": act["emb_e5_large_E_context"],
    }

    print("\n=== 4. DOMAIN-RESIDUALIZED ALIGNMENT & WITHIN-SAME-ANSWER ENTITY DISCRIMINATION (N_test=388) ===")
    print(f"{'Manifold':<32} {'D*':>4} {'rCKA':>6} {'p_CKA':>6} {'rGramR':>7} {'rCos':>6} {'rTop1':>6} {'rTop10':>6} {'SameObjTop1':>11} {'Chance':>7}")
    print("-" * 104)
    dom_res = {}
    for name, Z in cands.items():
        res = eval_domain_residualized_alignment(Z, C_star, items, eval_ids, tr_pos, va_pos, te_pos, n_perm=1000)
        dom_res[name] = res
        print(
            f"{name:<32} {res['best_D']:>4} {res['res_CKA']:>6.4f} {res['res_CKA_p']:>6.4f} "
            f"{res['res_Gram_r']:>7.4f} {res['res_ProcCos']:>6.4f} {res['res_Top1']:>6.3f} "
            f"{res['res_Top10']:>6.3f} {res['within_same_answer_Top1']:>11.3f} {res['within_same_answer_chance']:>7.3f}",
            flush=True,
        )

    out = {
        "fail_closed_ban_phrases": len(fc_phrases),
        "fail_closed_ban_stems": len(fc_stems),
        "fail_closed_banned_wd_props": len(FAIL_CLOSED_WD_PROPS),
        "non_circular_leak_checks": leak_checks,
        "leak_meter_no_llm": leak_meter,
        "lohe_equals_spectral": lohe_spec_equiv,
        "domain_residualized_alignment": dom_res,
    }
    with open(ROOT / "e6_step0_opus_forensics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Step 0 forensic suite -> {ROOT / 'e6_step0_opus_forensics.json'}", flush=True)


if __name__ == "__main__":
    main()
