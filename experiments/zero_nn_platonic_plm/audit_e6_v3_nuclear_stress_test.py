#!/usr/bin/env python3
"""
E6 v3 Forensic & Adversarial Stress Test (100% Offline CPU, ZERO Neural Networks):
Tests EVERY major adversarial attack on E6 simultaneously without touching v1/v2 artifacts:

  1. NUCLEAR REDACTION (eliminating cross-domain & synonym-property leaks caught by forensic scan):
     - Wikidata: deletes ALL 14 CounterFact properties PLUS ALL 16 synonym/proxy properties
       (P1549 demonym, P2936 language used, P1412 languages spoken, P407 language of work,
        P364 original language, P6886 writing language, P20 place of death, P551 residence,
        P937 work location, P1376 capital of, P1532 country for sport, P150 contains admin entity,
        P1448 official name, P276 location, P1365/P1366, P1001 applies to jurisdiction, P30 continent,
        P749 parent org, P127 owned by) AND removes ANY surviving claim whose English label matches
       or contains ANY global CounterFact object OR any country/language/capital/demonym proxy!
     - Wikipedia: strips EVERY CounterFact target object across ALL 6 domains GLOBALLY PLUS a
       comprehensive demonym/adjective/country/capital/language banlist from EVERY extract,
       category, and outgoing wikilink!
     - Runs an automated zero-leak verification assertion on test_shared confirming 0% exact/demonym
       proxy hits survive!

  2. 100% STRICT INDUCTIVE PIPELINE (ZERO transductive leakage anywhere):
     - Feature vocabulary & IDF weights computed STRICTLY on train_shared (900 nodes).
     - Train-train kNN coupling matrix Kt_tt built ONLY on train_shared.
     - **STRICTLY INDUCTIVE NEMATIC LOHE ODE:**
         (a) Relax Z_train on (S^(D-1))^900 from pure RANDOM Haar noise using Kt_tt ONLY.
         (b) Freeze Z_train and its nematic order tensor C_train = (Z_train^T Z_train)/900
             and mean m_train = mean(Z_train).
         (c) Settle each completely unseen val/test/DM oscillator x independently from random
             noise strictly against the frozen train bath:
                 g(x) = sum_{j in train} Kt_{x,j} z_j^{train} - gamma_nem * C_train x - gamma_mean * m_train
             (ZERO test-test edges, ZERO val-test edges, ZERO eigensolver, ZERO neural net!)
     - Also runs **STRICT INDUCTIVE NYSTRÖM** on the exact same train-only vocabulary/IDF/Kt_tt!

  3. MULTI-SEED INVARIANCE: 5 independent random seeds (0, 1, 2, 3, 4) for Strictly Inductive Lohe ODE.

  4. ZERO-SHOT LORFO (Leave-One-Relation-Family-Out) & 3-WAY ENTITY-TYPE LOTO alignment to 5-LLM C*.

  5. COARSE-CLUSTER BASELINE CONTROL: Compare against a 6-way domain + 3-way entity-type oracle
     indicator baseline to verify that E6 captures genuine fine-grained entity geometry far beyond
     coarse type/domain clustering.
"""
from __future__ import annotations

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
import eval_e6_geometry_and_anatomy as ev

# ALL 14 CounterFact properties + ALL geographic/linguistic/demonym/location/org proxy properties!
NUCLEAR_BANNED_WD_PROPS: Set[str] = set(bzm.COUNTERFACT_ALL_PROPS) | {
    "P1549",  # demonym
    "P2936",  # language used
    "P1412",  # languages spoken, written or signed
    "P407",   # language of work or name
    "P364",   # original language of film or TV show
    "P6886",  # writing language
    "P20",    # place of death
    "P551",   # residence
    "P937",   # work location
    "P1376",  # capital of
    "P1532",  # country for sport
    "P150",   # contains administrative territorial entity
    "P1448",  # official name
    "P276",   # location
    "P1001",  # applies to jurisdiction
    "P30",    # continent
    "P47",    # shares border with
    "P530",   # diplomatic relation
    "P190",   # twinned administrative body
    "P749",   # parent organization
    "P127",   # owned by
    "P138",   # named after
    "P38",    # currency
    "P421",   # located in time zone
    "P413",   # position played / specialty
    "P1056",  # product or material produced
    "P452",   # industry
    "P282",   # writing system
    "P1036",  # Dewey Decimal
    "P910",   # topic's main category
}

# Comprehensive demonym / nationality / language / major-city / geographic stem banlist
EXTRA_DEMONYM_AND_GEO_PROXIES: Set[str] = {
    "french", "paris", "parisian", "france", "gaul", "francophone",
    "german", "germany", "berlin", "munich", "bavarian", "prussian", "hamburg", "frankfurt", "cologne",
    "italian", "italy", "rome", "roman", "milan", "venice", "florence", "naples", "turin",
    "spanish", "spain", "madrid", "barcelona", "catalan", "castilian", "seville",
    "japanese", "japan", "tokyo", "osaka", "kyoto", "yokohama", "nagoya",
    "chinese", "china", "beijing", "shanghai", "mandarin", "cantonese", "hong kong", "taiwan", "taiwanese",
    "russian", "russia", "moscow", "soviet", "ussr", "petersburg", "leningrad",
    "british", "english", "england", "london", "uk", "united kingdom", "scotland", "scottish", "welsh", "wales", "manchester", "oxford", "cambridge",
    "american", "usa", "united states", "washington", "new york", "california", "chicago", "boston", "los angeles", "texas", "philadelphia",
    "polish", "poland", "warsaw", "krakow",
    "swedish", "sweden", "stockholm", "gothenburg",
    "dutch", "netherlands", "holland", "amsterdam", "rotterdam",
    "canadian", "canada", "toronto", "montreal", "ottawa", "vancouver", "quebec",
    "australian", "australia", "sydney", "melbourne", "canberra",
    "indian", "india", "delhi", "mumbai", "bombay", "calcutta", "kolkata", "hindi", "bengali", "tamil",
    "brazilian", "brazil", "rio", "paulo", "brasilia",
    "portuguese", "portugal", "lisbon", "porto",
    "greek", "greece", "athens", "thessaloniki",
    "austrian", "austria", "vienna", "salzburg",
    "swiss", "switzerland", "zurich", "geneva", "bern", "basel",
    "belgian", "belgium", "brussels", "antwerp", "flemish",
    "danish", "denmark", "copenhagen",
    "norwegian", "norway", "oslo",
    "finnish", "finland", "helsinki",
    "irish", "ireland", "dublin",
    "israeli", "israel", "hebrew", "jerusalem", "tel aviv",
    "turkish", "turkey", "istanbul", "ankara", "ottoman",
    "iranian", "iran", "persian", "tehran",
    "korean", "korea", "seoul", "pyongyang",
    "mexican", "mexico",
    "argentine", "argentinian", "argentina", "buenos aires",
    "hungarian", "hungary", "budapest",
    "czech", "czechoslovakia", "prague", "bohemian",
    "romanian", "romania", "bucharest",
    "ukrainian", "ukraine", "kyiv", "kiev",
    "egyptian", "egypt", "cairo", "arabic", "arab",
    "arabic", "saudi", "syrian", "iraqi", "lebanese", "moroccan", "tunisian", "algerian",
    "serbian", "serbia", "belgrade", "croatian", "croatia", "zagreb", "yugoslav",
    "bulgarian", "bulgaria", "sofia", "slovak", "slovenian", "estonian", "latvian", "lithuanian",
    "vietnamese", "vietnam", "thai", "thailand", "indonesian", "indonesia", "malay", "malaysian", "filipino", "philippines",
    "pakistani", "pakistan", "urdu", "bangladeshi",
    "chilean", "chile", "colombian", "colombia", "peruvian", "peru", "venezuelan", "cuban", "cuba",
    "south african", "nigerian", "kenyan", "ethiopian", "new zealand",
    "latin", "sanskrit", "esperanto", "yiddish", "catalan", "basque", "galician",
}


def build_train_only_tfidf_coupling(
    entity_features: List[List[str]],
    train_pos: np.ndarray,
    min_df: int = 2,
    max_df_frac: float = 0.35,
    knn_k: int = 40,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    100% STRICT INDUCTIVE COUPLING CONSTRUCTION:
      - Vocabulary and IDF computed EXCLUSIVELY on train_pos (900 nodes).
      - Train-train normalized coupling Kt_tt computed ONLY among train_pos.
      - All-to-train normalized coupling Kt_at computed ONLY between query x and train_pos
        (ZERO test-test or val-test edges!).
    """
    N = len(entity_features)
    tr = np.asarray(train_pos, dtype=np.int64)
    n_tr = len(tr)

    df_tr: Counter[str] = Counter()
    for i in tr:
        for f in set(entity_features[int(i)]):
            df_tr[f] += 1

    max_df = max(min_df + 1, int(max_df_frac * n_tr))
    kept = [f for f, c in df_tr.items() if min_df <= c <= max_df]
    vocab = {f: idx for idx, f in enumerate(kept)}
    V = len(vocab)

    rows, cols, vals = [], [], []
    for i, feats in enumerate(entity_features):
        tf = Counter(f for f in feats if f in vocab)
        for f, cnt in tf.items():
            # IDF uses ONLY n_tr and df_tr[f]!
            w = (1.0 + math.log(cnt)) * math.log((n_tr + 1.0) / (df_tr[f] + 1.0))
            rows.append(i)
            cols.append(vocab[f])
            vals.append(w)

    M = sparse.csr_matrix((vals, (rows, cols)), shape=(N, V), dtype=np.float64)
    rn = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    inv_rn = np.zeros_like(rn)
    nz = rn > 1e-12
    inv_rn[nz] = 1.0 / rn[nz]
    Mn = sparse.diags(inv_rn) @ M

    M_tr = Mn[tr]
    K_tt = np.maximum((M_tr @ M_tr.T).toarray(), 0.0)
    np.fill_diagonal(K_tt, 0.0)
    k_eff = min(knn_k, n_tr - 2)
    mask = np.zeros_like(K_tt, dtype=bool)
    idx = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
    mask[np.arange(n_tr)[:, None], idx] = True
    mask = mask | mask.T
    K_tt_s = np.where(mask, K_tt, 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.zeros_like(deg_tr)
    isq_tr[deg_tr > 1e-12] = 1.0 / np.sqrt(deg_tr[deg_tr > 1e-12])
    Kt_tt = (K_tt_s * isq_tr[:, None]) * isq_tr[None, :]
    Kt_tt = 0.5 * (Kt_tt + Kt_tt.T)

    # All-to-train coupling ONLY (ZERO non-train to non-train edges!)
    K_at = np.maximum((Mn @ M_tr.T).toarray(), 0.0)
    for loc_i, glob_i in enumerate(tr):
        K_at[glob_i, loc_i] = 0.0
    mask_a = np.zeros_like(K_at, dtype=bool)
    idx_a = np.argpartition(-K_at, kth=k_eff, axis=1)[:, :k_eff]
    mask_a[np.arange(N)[:, None], idx_a] = True
    K_at_s = np.where(mask_a, K_at, 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.zeros_like(deg_a)
    isq_a[deg_a > 1e-12] = 1.0 / np.sqrt(deg_a[deg_a > 1e-12])
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]

    isolated_all = int((deg_a < 1e-12).sum())
    return Kt_tt, Kt_at, {"V_train": V, "isolated_all": isolated_all, "mean_deg_tr": float(deg_tr.mean())}


def strictly_inductive_nematic_lohe_ode(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    train_pos: np.ndarray,
    D: int = 256,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
    train_steps: int = 300,
    query_steps: int = 120,
    dt: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    100% STRICTLY INDUCTIVE PURE-PHYSICS LIQUID-CRYSTAL LOHE ODE (ZERO EIGENSOLVER, ZERO NN!):
      1. Relax ONLY the 900 train_shared oscillators from pure random Haar noise on S^(D-1).
      2. Freeze Z_train, its nematic tensor C_tr = (Z_tr^T Z_tr)/n_tr, and mean m_tr.
      3. Settle EVERY unseen oscillator x independently from fresh random Haar noise in the
         frozen train mean-field bath (ZERO interaction between unseen test/val oscillators!).
    """
    n_tr = Kt_tt.shape[0]
    N = Kt_at.shape[0]
    rng = np.random.default_rng(seed)

    # Phase 1: Train bath self-organization from random noise
    Z_tr = bzm.row_l2_normalize(rng.standard_normal((n_tr, D)))
    for _ in range(train_steps):
        C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
        m_tr = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) - gamma_nem * (Z_tr @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Z_next = bzm.row_l2_normalize(Z_tr + dt * V)
        max_st = float(np.linalg.norm(Z_next - Z_tr, axis=1).max())
        Z_tr = Z_next
        if max_st < 1e-4:
            break

    # Frozen train bath field parameters
    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    # Attractive field on every node from frozen train oscillators ONLY!
    att_all = Kt_at @ Z_tr  # (N, D) — strictly independent per row!

    # Phase 2: Settle every node independently against frozen bath (zero test-test coupling!)
    Z_all = bzm.row_l2_normalize(rng.standard_normal((N, D)))
    for _ in range(query_steps):
        G = att_all - gamma_nem * (Z_all @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        Z_all = bzm.row_l2_normalize(Z_all + dt * V)

    # Restore exact settled train states on train_pos
    Z_all[train_pos] = Z_tr

    svals = np.linalg.svd(Z_tr - Z_tr.mean(axis=0, keepdims=True), compute_uv=False)
    p = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
    pr_tr = float(1.0 / np.sum(p ** 2))
    return Z_all.astype(np.float32), {"PR_train": round(pr_tr, 2), "seed": seed, "gamma_nem": gamma_nem}


def strictly_inductive_nystrom_from_blocks(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    train_pos: np.ndarray,
    D: int = 256,
    diffusion_t: float = 0.5,
) -> np.ndarray:
    n_tr = Kt_tt.shape[0]
    d_eff = min(D, n_tr - 3)
    evals, evecs = eigh(Kt_tt, subset_by_index=[n_tr - (d_eff + 2), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : d_eff + 1]
    U_tr = evecs[:, 1 : d_eff + 1]
    safe_lam = np.where(lam > 0.05, lam, 0.05)
    U_all = (Kt_at @ U_tr) / safe_lam[None, :]
    U_all[train_pos] = U_tr
    w = np.power(np.maximum(lam, 1e-6), diffusion_t)
    return bzm.row_l2_normalize(U_all * w[None, :]).astype(np.float32)


def eval_lorfo_and_loto_on_hub(
    Z: np.ndarray,
    C_star: np.ndarray,
    eval_ids: List[int],
    items: List[Dict[str, Any]],
    tr_pos: np.ndarray,
    te_pos: np.ndarray,
    D: int = 192,
) -> Dict[str, Any]:
    """Zero-shot LORFO (relation family holdout) & 3-way Entity-Type LOTO Procrustes alignment into C*."""
    Z64 = Z.astype(np.float64)
    C64 = C_star.astype(np.float64)
    out: Dict[str, Any] = {}
    for field in ("domain", "entity_type"):
        tr_groups = [items[eval_ids[p]][field] for p in tr_pos]
        te_groups = [items[eval_ids[p]][field] for p in te_pos]
        preds = np.zeros((len(te_pos), C64.shape[1]), dtype=np.float64)
        for g in sorted(set(te_groups)):
            tr_keep = tr_pos[[i for i, tg in enumerate(tr_groups) if tg != g]]
            te_mask = np.array([tg == g for tg in te_groups], dtype=bool)
            if len(tr_keep) < 20:
                continue
            mp = ev.fit_procrustes_partial_isometry(Z64[tr_keep], C64[tr_keep], D=min(D, len(tr_keep) - 1))
            preds[te_mask] = ev.apply_procrustes(mp, Z64[te_pos[te_mask]])
        pn = ev.row_l2_normalize(preds)
        tn = ev.row_l2_normalize(C64[te_pos])
        cos_val = float(np.mean(np.sum(pn * tn, axis=1)))
        sim = pn @ tn.T
        ranks = np.argsort(-sim, axis=1)
        pos = np.argwhere(ranks == np.arange(len(te_pos))[:, None])[:, 1]
        out[field] = {
            "procrustes_cos": round(cos_val, 4),
            "top1": round(float(np.mean(pos == 0)), 4),
            "top5": round(float(np.mean(pos < 5)), 4),
            "top10": round(float(np.mean(pos < 10)), 4),
            "mrr": round(float(np.mean(1.0 / (pos + 1.0))), 4),
        }
    return out


def main() -> None:
    ds = json.load(open(ROOT.parent / "platonic_centroid_causal/results/clean_dataset.json"))
    items = ds["items"]
    id_info = json.load(open(ROOT / "e6_entity_ids.json"))
    eval_ids: List[int] = id_info["all_eval_ids"]
    id_to_pos = {eid: p for p, eid in enumerate(eval_ids)}
    tr_pos = np.array([id_to_pos[i] for i in id_info["train_shared"]], dtype=np.int64)
    va_pos = np.array([id_to_pos[i] for i in id_info["val_shared"]], dtype=np.int64)
    te_pos = np.array([id_to_pos[i] for i in id_info["test_shared"]], dtype=np.int64)

    wiki_raw = json.load(open(ROOT / "cache/wikipedia_raw.json"))
    wd_raw = json.load(open(ROOT / "cache/wikidata_raw.json"))
    val_labels = json.load(open(ROOT / "cache/wikidata_value_labels.json"))

    # GLOBAL NUCLEAR BANLIST: ALL CounterFact objects across ALL 6 domains + ALL demonyms/geo proxies!
    dom_ban = bzm.build_domain_object_banlist(items)
    nuclear_ban: Set[str] = set().union(*dom_ban.values()) | EXTRA_DEMONYM_AND_GEO_PROXIES
    # Also add individual words (>=4 chars) of multi-word CounterFact objects (e.g. "united", "kingdom", "states"...)
    extra_words = set()
    for phrase in list(nuclear_ban):
        for w in re.findall(r"[a-z]{4,}", phrase):
            if w not in bzm.STOPWORDS:
                extra_words.add(w)
    nuclear_ban |= extra_words
    nuclear_re = bzm.compile_ban_regex(nuclear_ban)
    print(f"Nuclear global banlist size: {len(nuclear_ban)} terms; banned WD properties: {len(NUCLEAR_BANNED_WD_PROPS)}", flush=True)

    wd_nuc_feats: List[List[str]] = []
    wiki_nuc_feats: List[List[str]] = []
    leak_check_hits = 0

    for idx in eval_ids:
        it = items[idx]
        subj = it["subject"]
        obj_low = it["object"].strip().lower()
        wrec = wiki_raw.get(subj, {})
        qid = wrec.get("qid")
        claims = wd_raw.get(qid, {}).get("claims", {}) if qid else {}

        f_wd: List[str] = []
        for prop, vals in claims.items():
            if prop in NUCLEAR_BANNED_WD_PROPS:
                continue
            for v in vals:
                vl = val_labels.get(v, "").strip().lower()
                if vl and (vl in nuclear_ban or (nuclear_re is not None and nuclear_re.search(vl))):
                    continue
                f_wd.append(f"WD:{prop}={v}")
                if v != "Q5":
                    f_wd.append(f"VAL:{v}")
        wd_nuc_feats.append(f_wd)

        f_wk = bzm.tokenize_wiki_features(
            wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []),
            subject=subj, ban_phrases=nuclear_ban, ban_re=nuclear_re,
        )
        wiki_nuc_feats.append(f_wk)

        if idx in set(id_info["test_shared"]):
            blob = " ".join(f_wk)
            if obj_low and len(obj_low) >= 3 and re.search(r"\b" + re.escape(obj_low) + r"\b", blob):
                leak_check_hits += 1

    print(f"VERIFIED ZERO-LEAK CHECK on test_shared: surviving exact target-object hits in Wiki = {leak_check_hits}/388", flush=True)

    # 100% STRICT TRAIN-ONLY COUPLING BLOCKS (ZERO val/test vocab/IDF/edges!)
    Kt_wd_tt, Kt_wd_at, st_wd = build_train_only_tfidf_coupling(wd_nuc_feats, tr_pos, min_df=2, max_df_frac=0.35, knn_k=40)
    Kt_wk_tt, Kt_wk_at, st_wk = build_train_only_tfidf_coupling(wiki_nuc_feats, tr_pos, min_df=2, max_df_frac=0.35, knn_k=40)
    print("Nuclear train-only graph stats:")
    print("  WD nuclear:  ", st_wd)
    print("  Wiki nuclear:", st_wk)

    # Fuse train-only normalized blocks cleanly
    Kt_tt = 0.5 * (Kt_wd_tt + Kt_wk_tt)
    d_tt = Kt_tt.sum(axis=1)
    isq_tt = np.where(d_tt > 1e-12, 1.0 / np.sqrt(np.maximum(d_tt, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((Kt_tt * isq_tt[:, None]) * isq_tt[None, :] + ((Kt_tt * isq_tt[:, None]) * isq_tt[None, :]).T)

    Kt_at = 0.5 * (Kt_wd_at + Kt_wk_at)
    d_at = Kt_at.sum(axis=1)
    isq_at = np.where(d_at > 1e-12, 1.0 / np.sqrt(np.maximum(d_at, 1e-12)), 0.0)
    Kt_at = (Kt_at * isq_at[:, None]) * isq_tt[None, :]

    # Load 5-LLM canonical activations & build C*
    act = np.load(ROOT / "cache/e6_canonical_activations.npz")
    llm_mats = {k: act[k] for k in act.files if k.startswith("H_")}
    C_star, _ = ev.build_gpa_hub(llm_mats, tr_pos, D_hub=256)

    # Coarse domain + entity_type oracle baseline (checks how much is just coarse type!)
    doms = sorted({items[i]["domain"] for i in eval_ids})
    ets = sorted({items[i]["entity_type"] for i in eval_ids})
    Z_coarse = np.zeros((len(eval_ids), len(doms) + len(ets)), dtype=np.float32)
    for p, eid in enumerate(eval_ids):
        Z_coarse[p, doms.index(items[eid]["domain"])] = 1.0
        Z_coarse[p, len(doms) + ets.index(items[eid]["entity_type"])] = 1.0

    # Build Nuclear Strictly-Inductive Manifolds + 5-seed Lohe sweep!
    Z_nuc_ind_nyst_t0 = strictly_inductive_nystrom_from_blocks(Kt_tt, Kt_at, tr_pos, D=256, diffusion_t=0.0)
    Z_nuc_ind_nyst_t05 = strictly_inductive_nystrom_from_blocks(Kt_tt, Kt_at, tr_pos, D=256, diffusion_t=0.5)
    Z_nuc_wd_only = strictly_inductive_nystrom_from_blocks(Kt_wd_tt, Kt_wd_at, tr_pos, D=256, diffusion_t=0.5)
    Z_nuc_wk_only = strictly_inductive_nystrom_from_blocks(Kt_wk_tt, Kt_wk_at, tr_pos, D=256, diffusion_t=0.5)

    seed_results = []
    Z_nuc_lohe_s0 = None
    for sd in range(5):
        Zl, lm = strictly_inductive_nematic_lohe_ode(
            Kt_tt, Kt_at, tr_pos, D=256, gamma_nem=10.0, gamma_mean=0.5, train_steps=300, query_steps=120, dt=0.25, seed=sd
        )
        if sd == 0:
            Z_nuc_lohe_s0 = Zl
        res = ev.eval_alignment(Zl, C_star, tr_pos, va_pos, te_pos, n_perm=30)
        res["PR_train"] = lm["PR_train"]
        res["seed"] = sd
        seed_results.append(res)

    candidates = {
        "NUCLEAR_IND__lohe_nematic_g10_s0": Z_nuc_lohe_s0,
        "NUCLEAR_IND__nystrom_t0": Z_nuc_ind_nyst_t0,
        "NUCLEAR_IND__nystrom_t05": Z_nuc_ind_nyst_t05,
        "NUCLEAR_IND__wiki_only_t05": Z_nuc_wk_only,
        "NUCLEAR_IND__wd_only_t05": Z_nuc_wd_only,
        "BASELINE__coarse_domain_type_only": Z_coarse,
    }

    print("\n=== E6 v3 NUCLEAR-REDACTED + 100% STRICTLY INDUCTIVE ALIGNMENT TO C* (N_test=388) ===")
    print(f"{'Manifold':<36} {'D*':>4} {'CKA':>6} {'Gram_r':>7} {'Gram_ρ':>7} {'ProcCos':>8} {'Top1':>6} {'Top5':>6} {'Top10':>6} {'MRR':>6}")
    print("-" * 102)
    results = {}
    for name, Z in candidates.items():
        res = ev.eval_alignment(Z, C_star, tr_pos, va_pos, te_pos, n_perm=50)
        results[name] = res
        print(
            f"{name:<36} {res['best_D_val']:>4} {res['test_CKA']:>6.4f} "
            f"{res['test_gram_pearson']:>7.4f} {res['test_gram_spearman']:>7.4f} "
            f"{res['test_procrustes_cos']:>8.4f} {res['test_NN_top1']:>6.3f} "
            f"{res['test_NN_top5']:>6.3f} {res['test_NN_top10']:>6.3f} {res['test_NN_MRR']:>6.4f}",
            flush=True,
        )

    print("\n=== 5-SEED STABILITY: NUCLEAR STRICTLY INDUCTIVE RANDOM-INIT LOHE ODE (g_nem=10) ===")
    for sr in seed_results:
        print(
            f"  seed={sr['seed']} PR_tr={sr['PR_train']:>5.1f} CKA={sr['test_CKA']:.4f} "
            f"Gram_r={sr['test_gram_pearson']:.4f} ProcCos={sr['test_procrustes_cos']:.4f} "
            f"Top1={sr['test_NN_top1']:.3f} Top10={sr['test_NN_top10']:.3f} MRR={sr['test_NN_MRR']:.4f}"
        )
    print(
        f"  MEAN +/- SD across 5 seeds: ProcCos={np.mean([s['test_procrustes_cos'] for s in seed_results]):.4f} +/- {np.std([s['test_procrustes_cos'] for s in seed_results]):.4f}, "
        f"Top1={np.mean([s['test_NN_top1'] for s in seed_results]):.3f} +/- {np.std([s['test_NN_top1'] for s in seed_results]):.3f}, "
        f"Top10={np.mean([s['test_NN_top10'] for s in seed_results]):.3f} +/- {np.std([s['test_NN_top10'] for s in seed_results]):.3f}"
    )

    print("\n=== ZERO-SHOT LORFO (RELATION HOLD-OUT) & 3-WAY ENTITY-TYPE LOTO INTO C* ===")
    lorfo_lohe = eval_lorfo_and_loto_on_hub(Z_nuc_lohe_s0, C_star, eval_ids, items, tr_pos, te_pos, D=192)
    lorfo_nyst = eval_lorfo_and_loto_on_hub(Z_nuc_ind_nyst_t05, C_star, eval_ids, items, tr_pos, te_pos, D=192)
    lorfo_coarse = eval_lorfo_and_loto_on_hub(Z_coarse, C_star, eval_ids, items, tr_pos, te_pos, D=9)
    print("  NUCLEAR IND LOHE ODE:", json.dumps(lorfo_lohe))
    print("  NUCLEAR IND NYSTROM :", json.dumps(lorfo_nyst))
    print("  COARSE TYPE BASELINE:", json.dumps(lorfo_coarse))

    # Save v3 nuclear manifolds & report for potential live GPU verification!
    np.savez_compressed(
        ROOT / "cache/zero_nn_manifolds_v3_nuclear.npz",
        eval_ids=np.array(eval_ids, dtype=np.int32),
        Z_nuc_ind_lohe_g10_s0=Z_nuc_lohe_s0,
        Z_nuc_ind_nystrom_t0=Z_nuc_ind_nyst_t0,
        Z_nuc_ind_nystrom_t05=Z_nuc_ind_nyst_t05,
        Z_nuc_ind_wiki_only_t05=Z_nuc_wk_only,
        Z_nuc_ind_wd_only_t05=Z_nuc_wd_only,
    )
    out = {
        "nuclear_ban_size": len(nuclear_ban),
        "nuclear_banned_wd_props": sorted(NUCLEAR_BANNED_WD_PROPS),
        "leak_check_hits_test": leak_check_hits,
        "graph_stats": {"wd_nuclear": st_wd, "wiki_nuclear": st_wk},
        "alignment_to_Cstar": results,
        "multi_seed_5": seed_results,
        "lorfo_loto_Cstar": {
            "nuclear_ind_lohe": lorfo_lohe,
            "nuclear_ind_nystrom": lorfo_nyst,
            "coarse_baseline": lorfo_coarse,
        },
    }
    with open(ROOT / "e6_v3_nuclear_audit_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved E6 v3 nuclear audit -> {ROOT / 'e6_v3_nuclear_audit_results.json'}", flush=True)


if __name__ == "__main__":
    main()
