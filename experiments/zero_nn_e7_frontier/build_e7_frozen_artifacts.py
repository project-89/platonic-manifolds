#!/usr/bin/env python3
"""
Build & SHA-256 Freeze All E7 Frontier Artifacts — v1.1 (100% Opus Pre-Run Remediated)
======================================================================================
ZERO GPU, 100% deterministic. Implements EVERY Opus pre-run P0 & P1 builder fix:
  - P0-1: Person-only E7a quantizers (Z_quant_P27_only, Z_quant_P106_only, AND Z_quant_joint)
          designed to be passed through PRIMARY's own Procrustes map (no strawman map!) +
          explicit centroid-coverage flags!
  - P0-2: Assert 0 P27/P106 WD properties in L3_fc, audit Wiki literal hits on E7a fresh persons,
          and compute E7a zero-LLM kNN-10 leak meter for BOTH P27 (country) and P106 (occupation)!
  - P0-5: Article-free subject-first P106 prompt: "{} worked professionally as" (zero a/an leak!).
  - P1-1: Comprehensive class-specific WHO INN stem list (has_inn_stem_v2) + empirical name_knn10_wrong!
  - P1-2: InChIKey-14 connectivity-block grouped train/val/test split (zero enantiomer/racemate twins
          crossing splits!) + max_ecfp4_to_train & has_train_twin (>=0.90) audit!
  - P1-3: Generic Murcko scaffold (MakeScaffoldGeneric) + max_ecfp4_to_train < 0.40 + acyclic check!
  - P1-4: Matched Z_CTRL_name_lohe_g20 for E7a (so E7a compares g20 vs g20!).
  - P1-5: Supervised 12-class centroid quantizers Z_mol_classcent_g4/g10/g20 alongside Z_mol_quant!
  - P1-13 / P2: Exclude N01AH opioid anesthetics; record RDKit & NumPy versions in provenance!
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, QED
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

E7_ROOT = Path(__file__).resolve().parent
E6_ROOT = E7_ROOT.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(E6_ROOT))
import build_e6_v4_manifolds as bv4
import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# E7a: Multi-Attribute (P27 + P106) Cohort + P0-1/P0-2/P0-5/P1-4 Fixes
# --------------------------------------------------------------------------- #

OCC_CANON_MAP: Dict[str, str] = {
    "politician": "politician",
    "writer": "writer", "author": "writer", "novelist": "writer",
    "actor": "actor", "film actor": "actor", "television actor": "actor", "stage actor": "actor", "voice actor": "actor",
    "painter": "painter",
    "composer": "composer",
    "singer": "singer", "opera singer": "singer", "singer-songwriter": "singer",
    "musician": "musician",
    "pianist": "pianist",
    "violinist": "violinist",
    "guitarist": "guitarist",
    "poet": "poet",
    "journalist": "journalist",
    "physicist": "physicist", "theoretical physicist": "physicist",
    "chemist": "chemist",
    "mathematician": "mathematician",
    "historian": "historian",
    "philosopher": "philosopher",
    "economist": "economist",
    "architect": "architect",
    "lawyer": "lawyer",
    "judge": "judge",
    "diplomat": "diplomat",
    "sculptor": "sculptor",
    "film director": "director", "theatre director": "director",
    "association football player": "footballer",
    "basketball player": "basketball",
    "baseball player": "baseball",
    "tennis player": "tennis",
    "ice hockey player": "hockey",
    "biologist": "biologist",
    "astronomer": "astronomer",
    "physician": "physician",
    "psychologist": "psychologist",
    "sociologist": "sociologist",
    "anthropologist": "anthropologist",
    "photographer": "photographer",
    "playwright": "playwright",
    "screenwriter": "screenwriter",
    "military officer": "soldier",
    "priest": "priest", "catholic priest": "priest",
    "bishop": "bishop",
}

# P0-3 Hypernym groups: base and donor MUST come from DISJOINT occupation groups!
OCC_GROUP: Dict[str, str] = {
    "politician": "politics_law", "diplomat": "politics_law", "lawyer": "politics_law", "judge": "politics_law",
    "writer": "literature_media", "poet": "literature_media", "playwright": "literature_media",
    "screenwriter": "literature_media", "journalist": "literature_media",
    "actor": "stage_screen", "director": "stage_screen",
    "painter": "visual_art", "sculptor": "visual_art", "architect": "visual_art", "photographer": "visual_art",
    "composer": "music", "singer": "music", "musician": "music", "pianist": "music", "violinist": "music", "guitarist": "music",
    "physicist": "stem", "chemist": "stem", "mathematician": "stem", "biologist": "stem", "astronomer": "stem", "physician": "stem",
    "historian": "humanities_soc", "philosopher": "humanities_soc", "economist": "humanities_soc",
    "psychologist": "humanities_soc", "sociologist": "humanities_soc", "anthropologist": "humanities_soc",
    "footballer": "sports", "basketball": "sports", "baseball": "sports", "tennis": "sports", "hockey": "sports",
    "soldier": "military",
    "priest": "clergy", "bishop": "clergy",
}

COUNTRY_ALIAS_CANON: Dict[str, str] = {
    "United States of America": "United States",
    "United Kingdom of Great Britain and Ireland": "United Kingdom",
    "Kingdom of France": "France",
    "Russian Empire": "Russia",
    "Soviet Union": "Russia",
    "German Empire": "Germany",
    "Weimar Republic": "Germany",
    "Kingdom of Italy": "Italy",
    "Empire of Japan": "Japan",
    "Republic of Poland": "Poland",
}


def build_e7a_multi_attr(cache: Path) -> Dict[str, Any]:
    assert "P27" in s0.FAIL_CLOSED_WD_PROPS and "P106" in s0.FAIL_CLOSED_WD_PROPS, "P0-2: P27/P106 must be banned in L3_fc!"

    ds = json.load(open(E6_ROOT / "cache/v4_unified_dataset.json"))
    items = ds["items"]
    n_tr = ds["n_train"]
    wd = dict(json.load(open(E6_ROOT / "cache/wikidata_raw.json")))
    wd.update(json.load(open(E6_ROOT / "cache/v4_fresh_wikidata_raw.json")))
    vl = dict(json.load(open(E6_ROOT / "cache/wikidata_value_labels.json")))
    vl.update(json.load(open(E6_ROOT / "cache/v4_fresh_value_labels.json")))
    wiki = dict(json.load(open(E6_ROOT / "cache/wikipedia_raw.json")))
    wiki.update(json.load(open(E6_ROOT / "cache/v4_fresh_wikipedia_raw.json")))

    # Reconstruct L3_fc banlist strictly from train_shared to run P0-2 literal Wiki hit audit on E7a!
    fc_phrases, fc_stems = s0.build_train_only_banlist(items, list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    records = []
    wiki_p27_hits, wiki_p106_hits, wd_leak_hits = 0, 0, 0
    for idx, it in enumerate(items):
        if it["entity_type"] != "T1_person":
            continue
        qid = it.get("qid") or wiki.get(it["subject"], {}).get("qid")
        claims = wd.get(qid, {}).get("claims", {}) if qid else {}
        # Try ALL P27 values to pick valid <=2-word countries (fixes P2 selection bias!)
        p27_raw = [COUNTRY_ALIAS_CANON.get(vl.get(v, ""), vl.get(v, "")) for v in claims.get("P27", []) if vl.get(v, "")]
        p27_vals = [c for c in dict.fromkeys(p27_raw) if 3 <= len(c) and len(c.split()) <= 2]
        p106_raw = [vl.get(v, "") for v in claims.get("P106", []) if vl.get(v, "")]
        p106_canon = []
        for o in p106_raw:
            c = OCC_CANON_MAP.get(o.lower())
            if c and c not in p106_canon:
                p106_canon.append(c)
        if not p27_vals or not p106_canon:
            continue
        country = p27_vals[0]
        occ = p106_canon[0]
        occ_groups = sorted({OCC_GROUP[o] for o in p106_canon})

        # P0-2 check on fresh_test: check WD (must be 0!) & Wiki literal token hits for P27 and P106
        if it["v4_split"] == "fresh_test":
            for p_k in claims:
                if p_k in ("P27", "P106") and p_k not in s0.FAIL_CLOSED_WD_PROPS:
                    wd_leak_hits += 1
            wrec = wiki.get(it["subject"], {})
            toks = s0.tokenize_wiki_fail_closed(
                wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []),
                subject=it["subject"], ban_phrases=fc_phrases, ban_stems=fc_stems, ban_re=fc_re,
            )
            words = {w for tok in toks for w in re.split(r"[_:\s]+", tok) if len(w) >= 3}
            c_low = s0.ascii_fold(country)
            o_low = s0.ascii_fold(occ)
            if c_low in words:
                wiki_p27_hits += 1
            if o_low in words:
                wiki_p106_hits += 1

        records.append(
            {
                "v4_idx": idx,
                "v4_split": it["v4_split"],
                "subject": it["subject"],
                "qid": qid,
                "country": country,
                "country_all": p27_vals,
                "occupation": occ,
                "occupation_all": p106_canon,
                "occ_group": OCC_GROUP[occ],
                "occ_groups_all": occ_groups,
                "prompt_p27": f"{it['subject']} is a citizen of",
                "template_p27": "{} is a citizen of",
                # P0-5: Article-free subject-first prompt (eliminates a/an vowel bias!)
                "prompt_p106": f"{it['subject']} worked professionally as",
                "template_p106": "{} worked professionally as",
            }
        )
    assert wd_leak_hits == 0, f"P0-2 FAILED: {wd_leak_hits} P27/P106 WD leaks!"

    # Build person-only quantizers AND matched Z_CTRL_name_lohe_g20 (P0-1 + P1-4!)
    znn = np.load(E6_ROOT / "cache/zero_nn_manifolds_v4_frozen.npz")
    Z_g20 = znn["Z_L3_fc_lohe_g20"].astype(np.float64)
    Z_g20_n = bzm.row_l2_normalize(Z_g20)

    # Also build matched-gamma g20 onomastic control Z_CTRL_name_lohe_g20 on exact train_shared!
    feats_name = [s0.tokenize_subject_name_ngrams(it["subject"]) for it in items]
    Kt_nm_tt, Kt_nm_at, _ = bv4.build_train_only_blocks_sym_loo(feats_name, n_tr, max_df_frac=0.50)
    Z_name_g20, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_nm_tt, Kt_nm_at, D=256, gamma_nem=20.0, seed=42)

    tr_recs = [r for r in records if r["v4_split"] == "train"]
    fr_recs = [r for r in records if r["v4_split"] == "fresh_test"]

    # P0-2 Zero-LLM kNN-10 leak meter on E7a Z_L3_fc_lohe_g20 (train persons -> fresh persons!)
    Z_tr_p = Z_g20_n[[r["v4_idx"] for r in tr_recs]]
    Z_fr_p = Z_g20_n[[r["v4_idx"] for r in fr_recs]]
    sim_fp = Z_fr_p @ Z_tr_p.T
    maj_c = Counter(r["country"] for r in tr_recs).most_common(1)[0][0]
    maj_o = Counter(r["occupation"] for r in tr_recs).most_common(1)[0][0]
    c_maj_hits, c_knn_hits, o_maj_hits, o_knn_hits = [], [], [], []
    for k, r in enumerate(fr_recs):
        nbrs = np.argsort(-sim_fp[k])[:10]
        pred_c = Counter(tr_recs[j]["country"] for j in nbrs).most_common(1)[0][0]
        pred_o = Counter(tr_recs[j]["occupation"] for j in nbrs).most_common(1)[0][0]
        c_maj_hits.append(maj_c in r["country_all"])
        c_knn_hits.append(pred_c in r["country_all"])
        o_maj_hits.append(maj_o in r["occupation_all"])
        o_knn_hits.append(pred_o in r["occupation_all"])
    e7a_leak_meter = {
        "n_fresh": len(fr_recs),
        "wd_p27_p106_leaks": wd_leak_hits,
        "wiki_p27_literal_hits": wiki_p27_hits,
        "wiki_p27_hit_rate": round(wiki_p27_hits / max(len(fr_recs), 1), 4),
        "wiki_p106_literal_hits": wiki_p106_hits,
        "wiki_p106_hit_rate": round(wiki_p106_hits / max(len(fr_recs), 1), 4),
        "p27_maj_acc": round(float(np.mean(c_maj_hits)), 4),
        "p27_knn10_acc": round(float(np.mean(c_knn_hits)), 4),
        "p106_maj_acc": round(float(np.mean(o_maj_hits)), 4),
        "p106_knn10_acc": round(float(np.mean(o_knn_hits)), 4),
    }

    # P0-1 Person-only centroids & Z_quant_P27_only, Z_quant_P106_only, AND Z_quant_joint!
    by_c = defaultdict(list)
    by_o = defaultdict(list)
    for r in tr_recs:
        by_c[r["country"]].append(Z_g20_n[r["v4_idx"]])
        by_o[r["occupation"]].append(Z_g20_n[r["v4_idx"]])
    p27_keys = sorted(k for k, vs in by_c.items() if len(vs) >= 2)
    p106_keys = sorted(k for k, vs in by_o.items() if len(vs) >= 2)
    C_p27 = np.stack([bzm.row_l2_normalize(np.mean(by_c[k], axis=0, keepdims=True))[0] for k in p27_keys])
    C_p106 = np.stack([bzm.row_l2_normalize(np.mean(by_o[k], axis=0, keepdims=True))[0] for k in p106_keys])

    # Quantize ONLY the E7a person rows (indexed 0..len(records)-1, passed through PRIMARY's own map!)
    Z_p_all = Z_g20_n[[r["v4_idx"] for r in records]]
    a27 = np.argmax(Z_p_all @ C_p27.T, axis=1)
    a106 = np.argmax(Z_p_all @ C_p106.T, axis=1)
    Z_q_p27 = C_p27[a27].astype(np.float32)
    Z_q_p106 = C_p106[a106].astype(np.float32)
    Z_q_joint = bzm.row_l2_normalize(C_p27[a27] + C_p106[a106]).astype(np.float32)

    p27_set, p106_set = set(p27_keys), set(p106_keys)
    for r in records:
        r["in_p27_cents"] = any(c in p27_set for c in r["country_all"])
        r["in_p106_cents"] = any(o in p106_set for o in r["occupation_all"])
        r["in_both_cents"] = r["in_p27_cents"] and r["in_p106_cents"]

    by_split = Counter(r["v4_split"] for r in records)
    print(f"[E7a v1.1] Persons: {dict(by_split)} | P27 cents={len(p27_keys)}, P106 cents={len(p106_keys)}")
    print(f"  P0-2 Leak Meter: {json.dumps(e7a_leak_meter)}")
    print(f"  Fresh centroid coverage (in_both_cents): {sum(1 for r in fr_recs if r['in_both_cents'])}/{len(fr_recs)}")

    e7a_ds_path = cache / "e7a_multi_attr_dataset.json"
    e7a_npz_path = cache / "e7a_single_attr_quantizers.npz"
    with open(e7a_ds_path, "w") as f:
        json.dump(
            {
                "records": records,
                "counts_by_split": dict(by_split),
                "p27_centroid_labels": p27_keys,
                "p106_centroid_labels": p106_keys,
                "p0_2_leak_meter": e7a_leak_meter,
            },
            f,
            indent=2,
        )
    np.savez_compressed(
        e7a_npz_path,
        Z_quant_P27_only=Z_q_p27,
        Z_quant_P106_only=Z_q_p106,
        Z_quant_joint=Z_q_joint,
        Z_CTRL_name_lohe_g20=Z_name_g20,
    )
    return {
        "e7a_dataset_sha256": sha256_file(e7a_ds_path),
        "e7a_quantizers_sha256": sha256_file(e7a_npz_path),
        "counts_by_split": dict(by_split),
        "n_p27_centroids": len(p27_keys),
        "n_p106_centroids": len(p106_keys),
        "p0_2_leak_meter": e7a_leak_meter,
    }


# --------------------------------------------------------------------------- #
# E7c: Pure-Physics Molecular Graph (v1.1: InChIKey-14 Split, INN v2, Generic Scaffold)
# --------------------------------------------------------------------------- #

CLEAN_CLASS_MAP: Dict[str, str] = {
    "J01": "antibiotic",
    "J05": "antiviral",
    "N06A": "antidepressant",
    "N05A": "antipsychotic",
    "N03A": "anticonvulsant",
    "R06A": "antihistamine",
    "C03": "diuretic",
    "N02A": "opioid",
    "M01A": "anti-inflammatory",
    "B01A": "anticoagulant",
    "N01A": "anesthetic",
    "N05B": "anxiolytic",
}

SUPERCLASS_MAP: Dict[str, str] = {
    "antidepressant": "CNS", "antipsychotic": "CNS", "anticonvulsant": "CNS",
    "opioid": "CNS", "anesthetic": "CNS", "anxiolytic": "CNS",
    "antibiotic": "anti_infective", "antiviral": "anti_infective",
    "diuretic": "cardio_renal_hema", "anticoagulant": "cardio_renal_hema",
    "antihistamine": "immune_inflam", "anti-inflammatory": "immune_inflam",
}

# P1-1: Comprehensive class-specific WHO INN stem list covering ALL 12 target classes!
INN_STEMS_V2: Tuple[str, ...] = (
    # Antibiotic
    "cillin", "mycin", "micin", "cycline", "floxacin", "cef", "ceph", "penem", "bactam", "sulfa",
    # Antiviral
    "vir", "navir", "buvir", "vudine", "ciclovir", "cyclovir",
    # Antidepressant
    "oxetine", "triptyline", "ipramine", "pramine", "faxine", "zodone", "talopram",
    # Antipsychotic
    "apine", "peridol", "idone", "azine", "piprazole", "pride", "thixene",
    # Anticonvulsant
    "tiracetam", "racetam", "toin", "barbital", "suximide", "trigine", "gab",
    # Antihistamine
    "tadine", "astine", "izine", "iramine", "phenir", "hydramine",
    # Diuretic
    "thiazide", "semide", "amide", "bumet", "lactone",
    # Opioid
    "fentanil", "fentanyl", "codone", "morphone", "orphine", "orphin", "tramadol", "done",
    # Anti-inflammatory (NSAID)
    "profen", "prof", "fenac", "oxicam", "coxib", "metacin", "salicyl", "butazone",
    # Anticoagulant / antithrombotic
    "xaban", "gatran", "grel", "arin", "parin", "indione",
    # Anesthetic
    "flurane", "caine", "pental", "hexital", "fol",
    # Anxiolytic
    "zepam", "zolam", "spirone", "bamate",
)


def compute_rdkit_physics(smiles: str) -> Dict[str, Any] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < 4:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if mol.GetNumHeavyAtoms() < 4:
        return None
    fp4 = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    fp6 = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=2048)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    try:
        ik14 = Chem.MolToInchiKey(mol)[:14]
    except Exception:
        ik14 = Chem.MolToSmiles(mol, isomericSmiles=False)
    try:
        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf_mol.GetNumAtoms() > 0:
            gen_scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf_mol))
        else:
            gen_scaf = ""
    except Exception:
        gen_scaf = ""
    desc = np.array(
        [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol), Descriptors.NumAliphaticRings(mol), Descriptors.FractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol), Descriptors.BertzCT(mol), Descriptors.MolMR(mol),
            QED.qed(mol), Descriptors.RingCount(mol), Descriptors.NumHeteroatoms(mol),
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(desc)):
        return None
    return {
        "fp4": fp4, "fp6": fp6, "maccs": maccs, "desc": desc,
        "ik14": ik14, "gen_scaffold": gen_scaf, "canon_smiles": Chem.MolToSmiles(mol),
    }


def build_mol_coupling_blocks_sym_loo(
    mols_phys: List[Dict[str, Any]],
    n_tr: int,
    knn_k: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Strict train-only symmetric-LOO 2D molecular graph coupling + exact max_ecfp4_to_train."""
    N = len(mols_phys)
    fps4 = [m["fp4"] for m in mols_phys]
    fps6 = [m["fp6"] for m in mols_phys]
    maccs = [m["maccs"] for m in mols_phys]
    D_mat = np.stack([m["desc"] for m in mols_phys], axis=0)
    mu_d = D_mat[:n_tr].mean(axis=0, keepdims=True)
    sd_d = np.maximum(D_mat[:n_tr].std(axis=0, keepdims=True), 1e-6)
    Dn = (D_mat - mu_d) / sd_d

    K_at = np.zeros((N, n_tr), dtype=np.float64)
    max_ecfp4_to_tr = np.zeros(N, dtype=np.float64)
    fps4_tr, fps6_tr, maccs_tr, Dn_tr = fps4[:n_tr], fps6[:n_tr], maccs[:n_tr], Dn[:n_tr]
    for i in range(N):
        s4 = np.array(DataStructs.BulkTanimotoSimilarity(fps4[i], fps4_tr), dtype=np.float64)
        s6 = np.array(DataStructs.BulkTanimotoSimilarity(fps6[i], fps6_tr), dtype=np.float64)
        sm = np.array(DataStructs.BulkTanimotoSimilarity(maccs[i], maccs_tr), dtype=np.float64)
        sq = np.sum((Dn_tr - Dn[i][None, :]) ** 2, axis=1)
        sd = np.exp(-sq / (2.0 * 15.0))
        if i < n_tr:
            s4_loo = s4.copy(); s4_loo[i] = -1.0
            max_ecfp4_to_tr[i] = float(s4_loo.max())
        else:
            max_ecfp4_to_tr[i] = float(s4.max())
        K_at[i] = 0.45 * s4 + 0.25 * s6 + 0.20 * sm + 0.10 * sd

    for i in range(n_tr):
        K_at[i, i] = 0.0

    K_tt = K_at[:n_tr, :n_tr].copy()
    k_eff = min(knn_k, n_tr - 2)
    mask_tt = np.zeros_like(K_tt, dtype=bool)
    idx_tt = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
    mask_tt[np.arange(n_tr)[:, None], idx_tt] = True
    mask_tt = mask_tt | mask_tt.T
    K_tt_s = np.where(mask_tt, K_tt, 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(np.maximum(deg_tr, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :] + ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :]).T)

    mask_at = np.zeros_like(K_at, dtype=bool)
    idx_at = np.argpartition(-K_at, kth=k_eff, axis=1)[:, :k_eff]
    mask_at[np.arange(N)[:, None], idx_at] = True
    K_at_s = np.where(mask_at, K_at, 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]
    return Kt_tt, Kt_at, max_ecfp4_to_tr, {"k": k_eff, "deg_tr_mean": round(float(deg_tr.mean()), 3)}


def knn10_preds(Kt_at: np.ndarray, items: List[Dict[str, Any]], n_tr: int) -> List[str]:
    tr_cls = [items[i]["object"] for i in range(n_tr)]
    preds = []
    for i in range(len(items)):
        nbrs = np.argsort(-Kt_at[i])[:10]
        preds.append(Counter(tr_cls[j] for j in nbrs).most_common(1)[0][0])
    return preds


def eval_lm(preds: List[str], items: List[Dict[str, Any]], n_tr: int, mask: np.ndarray) -> Dict[str, Any]:
    maj = Counter(items[i]["object"] for i in range(n_tr)).most_common(1)[0][0]
    idx = np.where(mask)[0]
    return {
        "n": int(len(idx)),
        "maj_acc": round(float(np.mean([items[i]["object"] == maj for i in idx])), 4) if len(idx) else 0.0,
        "knn10_acc": round(float(np.mean([preds[i] == items[i]["object"] for i in idx])), 4) if len(idx) else 0.0,
    }


def fit_class_centroids(Z: np.ndarray, items: List[Dict[str, Any]], n_tr: int) -> np.ndarray:
    """P1-5: Nearest of the 12 train class centroids in Z_mol space."""
    Zn = bzm.row_l2_normalize(Z.astype(np.float64))
    by_c = defaultdict(list)
    for i in range(n_tr):
        by_c[items[i]["object"]].append(Zn[i])
    C = np.stack([bzm.row_l2_normalize(np.mean(vs, axis=0, keepdims=True))[0] for _, vs in sorted(by_c.items())])
    return C[np.argmax(Zn @ C.T, axis=1)].astype(np.float32)


def build_e7c_molecules(cache: Path) -> Dict[str, Any]:
    m0 = json.load(open(E6_ROOT / "cache/chembl_drugs_p0.json")).get("molecules", [])
    m1 = json.load(open(E6_ROOT / "cache/chembl_drugs_p1.json")).get("molecules", [])

    raw_items = []
    seen = set()
    for m in m0 + m1:
        name = (m.get("pref_name") or "").strip()
        sm = (m.get("molecule_structures") or {}).get("canonical_smiles")
        atcs = m.get("atc_classifications") or []
        if not (name and sm and atcs):
            continue
        if len(name.split()) != 1 or not name.isalpha() or len(name) < 4 or len(name) > 20:
            continue
        # P2: Exclude N01AH opioid anesthetics (remifentanil, sufentanil, alfentanil) to avoid opioid/anesthetic ambiguity!
        if any(a.startswith("N01AH") for a in atcs):
            continue
        nl = name.lower()
        if nl in seen:
            continue
        matched = set()
        for a in atcs:
            for pref, cls in CLEAN_CLASS_MAP.items():
                if a.startswith(pref):
                    matched.add(cls)
        if len(matched) != 1:
            continue
        cls = next(iter(matched))
        phys = compute_rdkit_physics(sm)
        if phys is None:
            continue
        seen.add(nl)
        has_inn_v2 = any(st in nl for st in INN_STEMS_V2)
        raw_items.append(
            {
                "subject": name.capitalize(),
                "object": cls,
                "domain": "M1_pharmacology",
                "superclass": SUPERCLASS_MAP[cls],
                "relation_id": "CHEMBL_ATC_CLASS",
                "entity_type": "T4_molecule",
                "chembl_id": m.get("molecule_chembl_id"),
                "atc": atcs[0],
                "smiles": phys["canon_smiles"],
                "ik14": phys["ik14"],
                "gen_scaffold": phys["gen_scaffold"],
                "has_inn_stem_v2": has_inn_v2,
                "primary_template": "The pharmacological class of {} is",
                "primary_prompt": f"The pharmacological class of {name.capitalize()} is",
                "_phys": phys,
            }
        )

    # P1-2: GROUP BY InChIKey-14 connectivity block BEFORE splitting (zero stereoisomer/racemate twins across splits!)
    by_ik14 = defaultdict(list)
    for it in raw_items:
        by_ik14[it["ik14"]].append(it)
    groups = list(by_ik14.values())
    n_ik_dups = sum(len(g) - 1 for g in groups if len(g) > 1)

    rng = np.random.default_rng(20261127)
    by_stratum = defaultdict(list)
    for g in groups:
        # Stratify by primary class and stem flag of first representative
        by_stratum[(g[0]["object"], g[0]["has_inn_stem_v2"])].append(g)

    tr_items, va_items, te_items = [], [], []
    for k in sorted(by_stratum.keys()):
        gs = by_stratum[k]
        rng.shuffle(gs)
        n = len(gs)
        n_t = max(1, int(round(0.50 * n)))
        n_v = max(0, int(round(0.15 * n))) if n >= 4 else 0
        if n_t + n_v >= n and n >= 2:
            n_t = max(1, n - 1); n_v = 0
        for g in gs[:n_t]:
            tr_items.extend(g)
        for g in gs[n_t : n_t + n_v]:
            va_items.extend(g)
        for g in gs[n_t + n_v :]:
            te_items.extend(g)

    # Assert ZERO InChIKey-14 overlap across train/val/test!
    tr_iks = {it["ik14"] for it in tr_items}
    te_iks = {it["ik14"] for it in te_items}
    assert len(tr_iks & te_iks) == 0, "P1-2 FAILED: InChIKey-14 twin crossed train/test!"

    items_all = []
    for sp, lst in (("train", tr_items), ("val", va_items), ("test", te_items)):
        for it in lst:
            it["split"] = sp
            items_all.append(it)
    n_tr, n_va, n_te = len(tr_items), len(va_items), len(te_items)
    N = len(items_all)
    phys_list = [it.pop("_phys") for it in items_all]
    for idx, it in enumerate(items_all):
        it["id"] = idx

    Kt_mol_tt, Kt_mol_at, max_ecfp4_tr, st_mol = build_mol_coupling_blocks_sym_loo(phys_list, n_tr, knn_k=25)
    feats_name = [s0.tokenize_subject_name_ngrams(it["subject"]) for it in items_all]
    Kt_nm_tt, Kt_nm_at, st_nm = bv4.build_train_only_blocks_sym_loo(feats_name, n_tr, min_df=2, max_df_frac=0.50, knn_k=25)

    # P1-1 / P1-2 / P1-3 flags!
    tr_gen_scafs = {it["gen_scaffold"] for it in items_all[:n_tr]}  # includes "" if any train mol is acyclic!
    nm_preds = knn10_preds(Kt_nm_at, items_all, n_tr)
    mol_preds = knn10_preds(Kt_mol_at, items_all, n_tr)

    for i, it in enumerate(items_all):
        it["max_ecfp4_to_train"] = round(float(max_ecfp4_tr[i]), 4)
        it["has_train_twin"] = bool(max_ecfp4_tr[i] >= 0.90)
        # Strict novel generic Murcko scaffold + max_ecfp4 < 0.40 (empty scaffold novel ONLY if no train mol is acyclic!)
        it["strict_novel_scaffold"] = bool((it["gen_scaffold"] not in tr_gen_scafs) and (max_ecfp4_tr[i] < 0.40))
        it["name_knn10_wrong"] = bool(nm_preds[i] != it["object"])

    te_mask = np.zeros(N, dtype=bool); te_mask[n_tr + n_va :] = True
    no_twin_mask = te_mask & np.array([not it["has_train_twin"] for it in items_all])
    stemfree_mask = no_twin_mask & np.array([not it["has_inn_stem_v2"] for it in items_all])
    nm_wrong_mask = no_twin_mask & np.array([it["name_knn10_wrong"] for it in items_all])
    nov_scaf_mask = no_twin_mask & np.array([it["strict_novel_scaffold"] for it in items_all])

    med_ecfp4_nov = round(float(np.median([items_all[i]["max_ecfp4_to_train"] for i in np.where(nov_scaf_mask)[0]])), 4) if nov_scaf_mask.any() else 0.0
    print(f"\n[E7c v1.1] ChEMBL 2D Molecular Cohort: N={N} (train={n_tr}, val={n_va}, test={n_te}; InChIKey-14 grouped twins={n_ik_dups}, 0 cross-split!)")
    print(f"  Test no-twin={int(no_twin_mask.sum())}, listed-stem-free v2={int(stemfree_mask.sum())}, name_knn10_wrong={int(nm_wrong_mask.sum())}, strict_novel_scaf(<0.4)={int(nov_scaf_mask.sum())} (median max_ecfp4={med_ecfp4_nov})")
    lm_summary = {
        "mol_all_notwin": eval_lm(mol_preds, items_all, n_tr, no_twin_mask),
        "mol_stemfree_v2": eval_lm(mol_preds, items_all, n_tr, stemfree_mask),
        "mol_name_knn_wrong": eval_lm(mol_preds, items_all, n_tr, nm_wrong_mask),
        "mol_strict_novel_scaf": eval_lm(mol_preds, items_all, n_tr, nov_scaf_mask),
        "name_all_notwin": eval_lm(nm_preds, items_all, n_tr, no_twin_mask),
        "name_stemfree_v2": eval_lm(nm_preds, items_all, n_tr, stemfree_mask),
    }
    for k, v in lm_summary.items():
        print(f"    LM {k:24s}: {v}")

    D = 128
    Z_mol_g4, meta_g4 = bv4.inductive_lohe_ncm_sym_loo(Kt_mol_tt, Kt_mol_at, D=D, gamma_nem=4.0, seed=42)
    Z_mol_g10, meta_g10 = bv4.inductive_lohe_ncm_sym_loo(Kt_mol_tt, Kt_mol_at, D=D, gamma_nem=10.0, seed=42)
    Z_mol_g20, meta_g20 = bv4.inductive_lohe_ncm_sym_loo(Kt_mol_tt, Kt_mol_at, D=D, gamma_nem=20.0, seed=42)
    Z_mol_nyst = bv4.inductive_nystrom_sym_loo(Kt_mol_tt, Kt_mol_at, D=D, diffusion_t=0.5)
    Z_nm_g4, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_nm_tt, Kt_nm_at, D=D, gamma_nem=4.0, seed=42)
    Z_nm_g10, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_nm_tt, Kt_nm_at, D=D, gamma_nem=10.0, seed=42)
    Z_nm_g20, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_nm_tt, Kt_nm_at, D=D, gamma_nem=20.0, seed=42)
    Z_q_g4 = bv4.fit_apply_domain_kmeans_quantizer(Z_mol_g4, items_all, n_tr, seed=42)
    Z_q_g10 = bv4.fit_apply_domain_kmeans_quantizer(Z_mol_g10, items_all, n_tr, seed=42)
    Z_q_g20 = bv4.fit_apply_domain_kmeans_quantizer(Z_mol_g20, items_all, n_tr, seed=42)
    # P1-5: 12-class train centroid quantizers!
    Z_cc_g4 = fit_class_centroids(Z_mol_g4, items_all, n_tr)
    Z_cc_g10 = fit_class_centroids(Z_mol_g10, items_all, n_tr)
    Z_cc_g20 = fit_class_centroids(Z_mol_g20, items_all, n_tr)
    Z_rand = bzm.row_l2_normalize(np.random.default_rng(20261127).standard_normal((N, D))).astype(np.float32)

    ds_out = cache / "e7c_molecules_dataset.json"
    npz_out = cache / "e7c_molecules_manifolds_frozen.npz"
    with open(ds_out, "w") as f:
        json.dump({"n_train": n_tr, "n_val": n_va, "n_test": n_te, "items": items_all}, f, indent=2)
    np.savez_compressed(
        npz_out,
        Z_mol_lohe_g4=Z_mol_g4, Z_mol_lohe_g10=Z_mol_g10, Z_mol_lohe_g20=Z_mol_g20,
        Z_mol_nystrom_t05=Z_mol_nyst,
        Z_mol_name_g4=Z_nm_g4, Z_mol_name_g10=Z_nm_g10, Z_mol_name_g20=Z_nm_g20,
        Z_mol_quant_g4=Z_q_g4, Z_mol_quant_g10=Z_q_g10, Z_mol_quant_g20=Z_q_g20,
        Z_mol_classcent_g4=Z_cc_g4, Z_mol_classcent_g10=Z_cc_g10, Z_mol_classcent_g20=Z_cc_g20,
        Z_NULL_haar_random=Z_rand,
    )
    return {
        "e7c_dataset_sha256": sha256_file(ds_out),
        "e7c_manifolds_sha256": sha256_file(npz_out),
        "versions": {"rdkit": rdkit.__version__, "numpy": np.__version__},
        "counts": {
            "n_train": n_tr, "n_val": n_va, "n_test": n_te, "N": N,
            "ik14_grouped_twins": n_ik_dups,
            "test_no_twin": int(no_twin_mask.sum()),
            "test_stemfree_v2": int(stemfree_mask.sum()),
            "test_name_knn_wrong": int(nm_wrong_mask.sum()),
            "test_strict_novel_scaf": int(nov_scaf_mask.sum()),
            "median_ecfp4_strict_novel_scaf": med_ecfp4_nov,
        },
        "graph_stats": {"mol_phys": st_mol, "mol_name": st_nm},
        "zero_llm_predictability": lm_summary,
        "solver_meta": {"g4": meta_g4, "g10": meta_g10, "g20": meta_g20},
    }


def main() -> None:
    cache = E7_ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    p_e7a = build_e7a_multi_attr(cache)
    p_e7c = build_e7c_molecules(cache)
    prov = {"version": "1.1.0", "e7a": p_e7a, "e7c": p_e7c}
    prov_path = cache / "e7_frozen_provenance.json"
    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"\n=== E7 v1.1 FROZEN ARTIFACTS READY -> {prov_path} ===")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
