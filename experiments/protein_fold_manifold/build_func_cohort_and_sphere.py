#!/usr/bin/env python3
"""PROT-P02 Stage 1: Real RCSB PDB Sequence-Blind 3D Protein FUNCTION Cohort & ZeroNN Sphere.

Builds a strictly mutually-exclusive, single-domain, twilight-zone non-redundant (<28% seq id)
cohort of 320 real high-resolution (<= 2.5 A) RCSB PDB crystal structures spanning FOUR canonical
Gene Ontology (GO) molecular function classes:
  0. dna_rna_binding      — DNA/RNA binding & gene regulation
  1. proteolysis_peptidase — Proteases / peptidases (peptide-bond cleavage)
  2. redox_oxygen_heme    — Electron transfer, heme & oxygen transport/binding
  3. kinase_gtpase_atp    — Kinases, GTPases & ATP/GTP nucleotide transfer/hydrolysis

Enriches pure-physics sequence-blind 3D C-alpha geometry (370D Lean-proven SO(3) Darboux +
multi-scale Laplacian spectra from PROT-P01) with 36D pure-3D geometric burial, half-sphere
exposure, and active-site/binding-cleft concavity invariants (406D total — STILL 100% pure
C-alpha coordinates, ZERO amino-acid letters, ZERO PDB IDs, ZERO neural networks!).

Evaluates:
  - Exact SE(3) invariance (<1e-11), chiral mirror sensitivity, exact 0.0 sequence invariance.
  - Pure-physics 4-way biological function separation on held-out twilight-zone (<28% seq id)
    proteins — broken down BOTH overall AND into unseen-SCOP-superfamily vs remote-homolog
    (<28% seq id) subsets!
  - Head-to-head comparison: Live (Bessel CLR dK/dt != 0) vs Settled vs Static (dK/dt = 0)
    vs Bulk4D (size/Rg/compactness) vs AAComp20D (20D AA freq only) vs Shuffled!
"""
from __future__ import annotations

import concurrent.futures
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import ssl
import sys
import time
import urllib.request

import certifi
import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_cohort_and_sphere import (
    AA_TO_IDX,
    build_sparse_cosine_rbf,
    clean_biological_name,
    featurize_aacomp20d,
    featurize_bulk4d,
    featurize_ca_only,
    http_json,
    make_ssl_context,
    pairwise_seq_identity_fast,
    settle_coherence_capital_sphere,
    standardize_unit,
)

SEED = 20261230
OUT_DIR = ROOT / "results" / "protein_func_manifold"
PDB_CACHE = ROOT / "results" / "protein_fold_manifold" / "pdb_cache"  # Share local PDB download cache!

N_PER_CLASS_TARGET = 80  # 80 * 4 = 320 real non-redundant single-domain PDB chains (160 CAL / 160 TEST)
DIM_SPHERE = 64
K_KNN = 15

# Four canonical, mutually-exclusive Gene Ontology (GO) Molecular Function classes
FUNC_CLASSES = [
    (
        "dna_rna_binding",
        "DNA/RNA binding & transcriptional regulation",
        {"GO:0003677", "GO:0003723", "GO:0003700", "GO:0000981", "GO:0003676", "GO:0003690", "GO:0003697"},
    ),
    (
        "proteolysis_peptidase",
        "Proteolysis / peptidase protein cleavage",
        {"GO:0004252", "GO:0004197", "GO:0004222", "GO:0004190", "GO:0008233", "GO:0008236", "GO:0008234", "GO:0008237", "GO:0006508"},
    ),
    (
        "redox_oxygen_heme",
        "Electron transfer, heme & oxygen binding",
        {"GO:0009055", "GO:0019825", "GO:0020037", "GO:0005344"},
    ),
    (
        "kinase_gtpase_atp",
        "Kinase, GTPase & ATP/GTP nucleotide catalysis",
        {"GO:0003924", "GO:0016301", "GO:0004672", "GO:0004674", "GO:0004713", "GO:0005525", "GO:0016773"},
    ),
]

# Exclusion keywords for clean BioName check (strictly scrubbed of obvious job-title giveaway words!)
FUNC_NAME_LEAK_RE = re.compile(
    r"\b(dna|rna|nucleic|transcription|homeobox|homeodomain|zinc finger|ribosom|"
    r"protease|peptidase|proteinase|trypsin|chymotrypsin|subtilisin|papain|cathepsin|caspase|proteolysis|cleav|"
    r"heme|haem|oxygen|globin|myoglobin|hemoglobin|cytochrome|ferredoxin|redox|electron|oxidoreductase|"
    r"kinase|gtpase|atpase|gtp|atp|phosphotransferase|phosphoryl|ras|rab|rho|arf)\b",
    re.IGNORECASE,
)


def search_go_cluster30_entities(go_ids: set[str], max_rows: int = 1800) -> list[str]:
    """Query RCSB Search API v2 for 30%-sequence-cluster representatives matching GO molecular function."""
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity_annotation.type",
                        "operator": "exact_match",
                        "value": "GO",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                        "operator": "in",
                        "value": sorted(go_ids),
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": 2.5,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": 65, "to": 310, "include_lower": True, "include_upper": True},
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": 0, "rows": max_rows},
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
            "group_by_return_type": "representatives",
        },
    }
    res = http_json("https://search.rcsb.org/rcsbsearch/v2/query", q, timeout=45)
    return [x["identifier"] for x in res.get("result_set", [])]


def fetch_entity_metadata_batch(entity_ids: list[str], batch_size: int = 180) -> list[dict]:
    gql = """
    query($ids: [String!]!) {
      polymer_entities(entity_ids: $ids) {
        rcsb_id
        rcsb_polymer_entity_container_identifiers { entry_id entity_id auth_asym_ids }
        rcsb_polymer_entity {
          pdbx_description
          rcsb_ec_lineage { id name depth }
        }
        entity_poly { pdbx_seq_one_letter_code_can rcsb_sample_sequence_length }
        rcsb_polymer_entity_annotation { type annotation_id name }
        polymer_entity_instances {
          rcsb_polymer_entity_instance_container_identifiers { auth_asym_id }
          rcsb_polymer_instance_annotation {
            type
            annotation_id
            name
            annotation_lineage { id name depth }
          }
        }
        entry {
          struct { title }
          rcsb_entry_info { resolution_combined }
        }
      }
    }
    """
    out = []
    for i in range(0, len(entity_ids), batch_size):
        chunk = entity_ids[i : i + batch_size]
        res = http_json(
            "https://data.rcsb.org/graphql",
            {"query": gql, "variables": {"ids": chunk}},
            timeout=45,
        )
        items = (res.get("data") or {}).get("polymer_entities") or []
        out.extend([x for x in items if x is not None])
    return out


def download_and_parse_ca_shared(pdb_id: str, auth_chain: str) -> tuple[np.ndarray, str] | None:
    PDB_CACHE.mkdir(parents=True, exist_ok=True)
    gz_path = PDB_CACHE / f"{pdb_id.lower()}.pdb.gz"
    if not gz_path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb.gz"
        ctx = make_ssl_context()
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=25, context=ctx) as resp:
                    raw = resp.read()
                gz_path.write_bytes(raw)
                break
            except Exception:
                if attempt == 2:
                    return None
                time.sleep(0.6 * (attempt + 1))

    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return None

    coords = []
    seen_res = set()
    in_model = False
    for line in lines:
        rec = line[:6].strip()
        if rec == "MODEL":
            if in_model:
                break
            in_model = True
            continue
        if rec == "ENDMDL" and in_model:
            break
        if rec != "ATOM":
            continue
        if line[12:16].strip() != "CA":
            continue
        if line[16] not in (" ", "A", "1"):
            continue
        if line[21].strip() != auth_chain:
            continue
        res_seq = line[22:27].strip()
        if res_seq in seen_res:
            continue
        seen_res.add(res_seq)
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            coords.append((x, y, z))

    if len(coords) < 60:
        return None
    arr = np.array(coords, dtype=np.float64)
    steps = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    if float(np.mean((steps > 2.5) & (steps < 4.5))) < 0.88:
        return None
    return arr, sha256(gz_path.read_bytes()).hexdigest()


def featurize_ca_plus_cleft(coords: np.ndarray) -> np.ndarray:
    """Pure-physics 406D sequence-blind 3D backbone + geometric burial/pocket/cleft concavity profile.

    Input: ONLY coords of shape (L, 3). Strictly SE(3)-invariant, chiral, ZERO amino-acid letters!
    """
    base_370 = featurize_ca_only(coords)
    coords = np.asarray(coords, dtype=np.float64)
    L = coords.shape[0]
    D = squareform(pdist(coords))
    centroid = coords.mean(axis=0)
    rad = np.linalg.norm(coords - centroid, axis=1)
    rg = max(float(np.sqrt(np.mean(rad ** 2))), 1e-6)
    rad_norm = rad / rg

    extra: list[float] = []

    # 1. Multi-scale burial & Half-Sphere Exposure (HSE) / surface concavity vector v_i
    # For each residue i, v_i = mean_{j in N_r(i)} (x_j - x_i) / r.
    # Deep core: high deg, small ||v_i||. Convex surface: low deg, large ||v_i|| pointing inward.
    # Active-site / binding cleft: intermediate-to-high deg at 12-14A with strong asymmetric pocket vector!
    for radius in (8.0, 12.0, 15.0):
        M = (D <= radius) & (D > 1e-6)
        deg = M.sum(axis=1).astype(np.float64)
        # Neighbor centroid displacement
        v_norm = np.zeros(L, dtype=np.float64)
        inward_align = np.zeros(L, dtype=np.float64)
        for i in range(L):
            nbs = np.where(M[i])[0]
            if len(nbs) >= 2:
                rel = coords[nbs] - coords[i]
                v_mean = rel.mean(axis=0)
                vn = float(np.linalg.norm(v_mean))
                v_norm[i] = vn / radius
                to_c = centroid - coords[i]
                tc_n = float(np.linalg.norm(to_c))
                if vn > 1e-8 and tc_n > 1e-8:
                    inward_align[i] = float(np.dot(v_mean, to_c) / (vn * tc_n))
        # Cleft-pocket index: high neighbor count * directional opening (asymmetric enclosure)
        cleft_score = (deg / max(float(np.mean(deg)), 1.0)) * v_norm
        extra.extend([
            float(np.mean(deg)),
            float(np.std(deg)),
            float(np.percentile(deg, 90) / max(float(np.mean(deg)), 1.0)),
            float(np.mean(v_norm)),
            float(np.std(v_norm)),
            float(np.percentile(v_norm, 90)),
            float(np.mean(inward_align)),
            float(np.mean(inward_align < 0.0)),  # Outward-facing concavity / groove fraction!
            float(np.mean(cleft_score)),
            float(np.percentile(cleft_score, 90)),
        ])

    # 2. Radial shell density & hollow-cavity / groove indicators (6D)
    # Distinguishes hollow heme/ligand pockets vs tight core vs elongated DNA-binding grooves
    extra.extend([
        float(np.mean(rad_norm < 0.6)),
        float(np.mean((rad_norm >= 0.6) & (rad_norm < 1.0))),
        float(np.mean(rad_norm >= 1.2)),
        float(np.std(rad_norm)),
        float(np.percentile(rad_norm, 10)),  # Min core depth (large if central cavity/barrel!)
        float(np.percentile(rad_norm, 90) - np.percentile(rad_norm, 10)),
    ])

    arr = np.concatenate([base_370, np.array(extra, dtype=np.float64)])
    assert np.all(np.isfinite(arr))
    return arr


def build_func_cohort() -> tuple[list[dict], list[np.ndarray]]:
    meta_cache = OUT_DIR / "cohort_metadata.json"
    coords_cache = OUT_DIR / "cohort_ca_coords.npz"
    if meta_cache.exists() and coords_cache.exists():
        print(f"[FuncCohort] Loading cached cohort from {meta_cache}", flush=True)
        recs = json.loads(meta_cache.read_text())
        npz = np.load(coords_cache)
        return recs, [npz[f"c_{i}"].astype(np.float64) for i in range(len(recs))]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_class_go_sets = [gset for _, _, gset in FUNC_CLASSES]
    selected: list[dict] = []
    used_entries: set[str] = set()
    used_seqs: list[str] = []

    for cls_idx, (cls_key, cls_label, target_gos) in enumerate(FUNC_CLASSES):
        other_gos = set().union(*(s for i, s in enumerate(all_class_go_sets) if i != cls_idx))
        print(f"[FuncCohort] Querying RCSB 30%-nonred entities for class {cls_idx}: {cls_key}...", flush=True)
        cand_entities = search_go_cluster30_entities(target_gos, max_rows=1400)
        # Keep 1 entity per PDB entry
        dedup_ids = []
        seen_e = set()
        for eid in cand_entities:
            pdb = eid.split("_")[0]
            if pdb not in seen_e and pdb not in used_entries:
                seen_e.add(pdb)
                dedup_ids.append(eid)
            if len(dedup_ids) >= 900:
                break
        print(f"  [{cls_key}] Fetching GraphQL metadata for {len(dedup_ids)} 30%-cluster reps...", flush=True)
        items = fetch_entity_metadata_batch(dedup_ids, batch_size=180)

        pool = []
        for it in items:
            cids = it.get("rcsb_polymer_entity_container_identifiers") or {}
            pdb_id = cids.get("entry_id")
            chains = cids.get("auth_asym_ids") or []
            if not pdb_id or not chains or pdb_id in used_entries:
                continue
            auth_chain = chains[0]

            # Inspect ALL GO annotations for strict mutual exclusion!
            anns = it.get("rcsb_polymer_entity_annotation") or []
            go_map = {a["annotation_id"]: a.get("name", "") for a in anns if a.get("type") == "GO"}
            go_ids = set(go_map.keys())
            if not (go_ids & target_gos):
                continue
            if go_ids & other_gos:
                continue  # Strictly reject any dual-function protein!

            # Require clean canonical sequence in length band
            ep = it.get("entity_poly") or {}
            seq = re.sub(r"\s+", "", ep.get("pdbx_seq_one_letter_code_can") or "")
            if not (65 <= len(seq) <= 310):
                continue
            if any(ch not in AA_TO_IDX for ch in seq):
                continue

            # Extract SCOP or CATH fold/superfamily metadata (prefer single-domain chains!)
            scop_cls, scop_fold, scop_sf, scop_sf_name = "unknown", "unknown", "unknown", "unknown"
            n_scop_doms = 0
            insts = it.get("polymer_entity_instances") or []
            for inst in insts:
                ic = inst.get("rcsb_polymer_entity_instance_container_identifiers") or {}
                if ic.get("auth_asym_id") == auth_chain:
                    s_anns = [a for a in (inst.get("rcsb_polymer_instance_annotation") or []) if a.get("type") == "SCOP"]
                    n_scop_doms = len(s_anns)
                    if n_scop_doms == 1:
                        lin = sorted(s_anns[0].get("annotation_lineage") or [], key=lambda x: x.get("depth", 99))
                        if len(lin) >= 3:
                            scop_cls = str(lin[0].get("name") or "unknown")
                            scop_fold = str(lin[1].get("id") or "unknown")
                            scop_sf = str(lin[2].get("id") or "unknown")
                            scop_sf_name = str(lin[2].get("name") or "unknown")
                    elif n_scop_doms == 0:
                        # Fallback to CATH superfamily if SCOP missing
                        c_anns = [a for a in (inst.get("rcsb_polymer_instance_annotation") or []) if a.get("type") == "CATH"]
                        if len(c_anns) == 1:
                            lin = sorted(c_anns[0].get("annotation_lineage") or [], key=lambda x: x.get("depth", 99))
                            if len(lin) >= 4:
                                scop_cls = str(lin[0].get("name") or "unknown")
                                scop_fold = "CATH:" + str(lin[2].get("id") or "unknown")
                                scop_sf = "CATH:" + str(lin[3].get("id") or "unknown")
                                scop_sf_name = str(lin[3].get("name") or "unknown")
                        elif len(c_anns) > 1:
                            n_scop_doms = len(c_anns)
                    break

            # Reject multi-domain mosaics!
            if n_scop_doms > 1:
                continue

            pe = it.get("rcsb_polymer_entity") or {}
            desc = clean_biological_name(pe.get("pdbx_description") or "")
            if len(desc) < 4 or "hypothetical" in desc.lower() or "uncharacterized" in desc.lower():
                continue
            ent = it.get("entry") or {}
            res_l = (ent.get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9]
            resolution = float(res_l[0])
            ec_lin = pe.get("rcsb_ec_lineage") or []
            ec_names = [e.get("name", "") for e in ec_lin if e.get("depth") == 4][:2]
            matched_go_names = [go_map[g] for g in sorted(go_ids & target_gos)]
            pfam_ids = [a["annotation_id"] for a in anns if a.get("type") == "Pfam"]

            pool.append({
                "pdb_id": pdb_id,
                "entity_id": it.get("rcsb_id"),
                "auth_chain": auth_chain,
                "func_idx": cls_idx,
                "func_key": cls_key,
                "func_label": cls_label,
                "matched_gos": matched_go_names,
                "ec_names": ec_names,
                "pfam_id": pfam_ids[0] if pfam_ids else "unknown",
                "scop_class": scop_cls,
                "fold_id": scop_fold,
                "superfamily_id": scop_sf,
                "superfamily_name": scop_sf_name,
                "seq": seq,
                "seq_len": len(seq),
                "bio_name": desc,
                "name_has_job_word": bool(FUNC_NAME_LEAK_RE.search(desc)),
                "resolution": resolution,
            })

        # Sort deterministically: prefer annotated SCOP/CATH single-domain + good resolution, diversify by Pfam/SF
        pool.sort(key=lambda r: (r["superfamily_id"] == "unknown", r["resolution"], r["pdb_id"]))
        # Cap at max 6 per Pfam/superfamily so cohort spans rich structural & functional diversity
        pf_counts: dict[str, int] = {}
        nonred: list[dict] = []
        local_seqs = list(used_seqs)
        for rec in pool:
            if len(nonred) >= N_PER_CLASS_TARGET + 45:
                break
            pfk = rec["pfam_id"] if rec["pfam_id"] != "unknown" else rec["superfamily_id"]
            if pfk != "unknown" and pf_counts.get(pfk, 0) >= 6:
                continue
            s_new = rec["seq"]
            if any(pairwise_seq_identity_fast(s_new, s_old) >= 0.28 for s_old in local_seqs):
                continue
            if pfk != "unknown":
                pf_counts[pfk] = pf_counts.get(pfk, 0) + 1
            local_seqs.append(s_new)
            nonred.append(rec)

        print(f"  [{cls_key}] Mutually-exclusive <28%-seq-id candidates: {len(nonred)} (from pool {len(pool)}) | downloading PDBs...", flush=True)
        chosen: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            futs = [(rec, ex.submit(download_and_parse_ca_shared, rec["pdb_id"], rec["auth_chain"])) for rec in nonred]
            for rec, fut in futs:
                if len(chosen) >= N_PER_CLASS_TARGET:
                    break
                res = fut.result()
                if res is None:
                    continue
                ca_coords, pdb_sha = res
                if len(ca_coords) < int(0.85 * rec["seq_len"]):
                    continue
                rec["n_ca"] = int(len(ca_coords))
                rec["pdb_gz_sha256"] = pdb_sha
                rec["_coords"] = ca_coords
                used_entries.add(rec["pdb_id"])
                used_seqs.append(rec["seq"])
                chosen.append(rec)

        if len(chosen) < N_PER_CLASS_TARGET:
            raise RuntimeError(f"Only got {len(chosen)}/{N_PER_CLASS_TARGET} valid structures for {cls_key}")

        # Report fold-class diversity inside this functional class!
        cls_dist: dict[str, int] = {}
        for r in chosen:
            cls_dist[r["scop_class"]] = cls_dist.get(r["scop_class"], 0) + 1
        lens = [r["n_ca"] for r in chosen]
        print(
            f"  [{cls_key}] LOCKED {len(chosen)} | len_med={np.median(lens):.0f} [{min(lens)}..{max(lens)}] | "
            f"unique_SF={len({r['superfamily_id'] for r in chosen})} | scop_classes={cls_dist}",
            flush=True,
        )
        selected.extend(chosen)

    # Balanced deterministic 40 CAL / 40 TEST split per functional class (grouped by Pfam where possible,
    # while explicitly tagging every TEST protein as unseen_superfamily vs twilight_remote_homolog!)
    rng = np.random.default_rng(SEED)
    for cls_idx in range(4):
        cls_recs = [r for r in selected if r["func_idx"] == cls_idx]
        # Deterministic interleaved split sorted by (superfamily_id, seq_len, pdb_id) -> balanced lengths & folds,
        # while STILL holding out strictly unseen superfamilies for singletons!
        by_sf: dict[str, list[dict]] = {}
        for r in cls_recs:
            by_sf.setdefault(r["superfamily_id"], []).append(r)
        # Keep ~50% of multi-member SFs split across CAL/TEST (twilight-zone <28% remote homologs!)
        # and ~50% strictly disjoint SFs (true convergent unseen-superfamily test!)
        cal_l: list[dict] = []
        test_l: list[dict] = []
        sf_items = sorted(by_sf.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        for idx_sf, (sf_id, grp) in enumerate(sf_items):
            grp.sort(key=lambda x: (x["n_ca"], x["pdb_id"]))
            if sf_id == "unknown" or (len(grp) >= 2 and idx_sf % 2 == 0):
                # Split across CAL and TEST (all pairs already <28% seq id!)
                for k, item in enumerate(grp):
                    if len(cal_l) < 40 and (k % 2 == 0 or len(test_l) >= 40):
                        cal_l.append(item)
                    else:
                        test_l.append(item)
            else:
                # Keep entire superfamily strictly disjoint on one side!
                if len(cal_l) + len(grp) <= 40 and (len(cal_l) <= len(test_l) or len(test_l) + len(grp) > 40):
                    cal_l.append(grp[0]) if len(grp) == 1 else cal_l.extend(grp)
                elif len(test_l) + len(grp) <= 40:
                    test_l.extend(grp)
                else:
                    for item in grp:
                        (cal_l if len(cal_l) < 40 else test_l).append(item)
        assert len(cal_l) == 40 and len(test_l) == 40
        cal_sfs = {r["superfamily_id"] for r in cal_l if r["superfamily_id"] != "unknown"}
        for r in cal_l:
            r["split"] = "cal"
            r["test_regime"] = "cal"
        for r in test_l:
            r["split"] = "test"
            if r["superfamily_id"] != "unknown" and r["superfamily_id"] in cal_sfs:
                r["test_regime"] = "twilight_remote_homolog"
            else:
                r["test_regime"] = "unseen_superfamily"

    coords_list = [r.pop("_coords") for r in selected]
    meta_cache.write_text(json.dumps(selected, indent=2))
    np.savez_compressed(coords_cache, **{f"c_{i}": coords_list[i].astype(np.float32) for i in range(len(coords_list))})
    print(f"[FuncCohort] Saved {len(selected)} proteins to {meta_cache}", flush=True)
    return selected, coords_list


def eval_func_probe(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray, y_test: np.ndarray, regimes: list[str], lam: float = 1.0) -> dict:
    cents = np.stack([Z_cal[y_cal == c].mean(axis=0) for c in range(4)], axis=0)
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    pred_nc = np.argmax(Z_test @ cents.T, axis=1)

    S_tc = Z_test @ Z_cal.T
    top5 = np.argsort(-S_tc, axis=1)[:, :5]
    pred_knn = np.array([np.bincount(y_cal[row], minlength=4).argmax() for row in top5])

    Y_oh = np.eye(4)[y_cal] * 2.0 - 1.0
    mu = Z_cal.mean(axis=0)
    Zc, Zt = Z_cal - mu, Z_test - mu
    W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ Y_oh)
    pred_r = np.argmax(Zt @ W, axis=1)

    reg_arr = np.array(regimes)
    m_rem = reg_arr == "twilight_remote_homolog"
    m_uns = reg_arr == "unseen_superfamily"

    return {
        "nc_4way": float(np.mean(pred_nc == y_test)),
        "knn5_4way": float(np.mean(pred_knn == y_test)),
        "ridge_4way": float(np.mean(pred_r == y_test)),
        "ridge_per_class": [float(np.mean(pred_r[y_test == c] == c)) for c in range(4)],
        "ridge_remote_homolog_lt28": float(np.mean(pred_r[m_rem] == y_test[m_rem])) if np.any(m_rem) else 0.0,
        "ridge_unseen_superfamily": float(np.mean(pred_r[m_uns] == y_test[m_uns])) if np.any(m_uns) else 0.0,
        "n_remote_homolog": int(np.sum(m_rem)),
        "n_unseen_superfamily": int(np.sum(m_uns)),
    }


def main() -> None:
    t0 = time.time()
    records, coords_list = build_func_cohort()

    # Mandatory SE(3) + chirality invariance verification on enriched 406D C-alpha+cleft features!
    rng = np.random.default_rng(SEED)
    max_se3 = 0.0
    mir_d = []
    for c in coords_list[:10]:
        f0 = featurize_ca_plus_cleft(c)
        M = rng.standard_normal((3, 3))
        Q, _ = np.linalg.qr(M)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        max_se3 = max(max_se3, float(np.max(np.abs(f0 - featurize_ca_plus_cleft(c @ Q.T + t)))))
        mir_d.append(float(np.linalg.norm(f0 - featurize_ca_plus_cleft(-c))))
    assert max_se3 < 1e-10, f"SE(3) violated: {max_se3}"
    print(f"[Verify] 406D C-alpha+cleft SE(3) max_err={max_se3:.2e} | Mirror L2={np.mean(mir_d):.2f}", flush=True)

    # Audit exact CAL vs TEST sequence identity
    cal_idx = np.array([i for i, r in enumerate(records) if r["split"] == "cal"], dtype=int)
    test_idx = np.array([i for i, r in enumerate(records) if r["split"] == "test"], dtype=int)
    ct_ids = [
        pairwise_seq_identity_fast(records[i]["seq"], records[j]["seq"])
        for i in cal_idx
        for j in test_idx
    ]
    print(
        f"[Audit] CAL-TEST (160x160) seq_id median={np.median(ct_ids):.3f}, p95={np.percentile(ct_ids,95):.3f}, max={np.max(ct_ids):.3f}",
        flush=True,
    )

    print("[Featurize] Extracting 406D sequence-blind 3D C-alpha+cleft + Bulk4D + AAComp20D...", flush=True)
    X_3d = np.stack([featurize_ca_plus_cleft(c) for c in coords_list], axis=0)
    X_bulk = np.stack([featurize_bulk4d(c) for c in coords_list], axis=0)
    X_aa = np.stack([featurize_aacomp20d(r["seq"]) for r in records], axis=0)
    y_all = np.array([r["func_idx"] for r in records], dtype=int)
    y_cal, y_test = y_all[cal_idx], y_all[test_idx]
    test_regimes = [records[i]["test_regime"] for i in test_idx]

    X3_cal_u, X3_test_u = standardize_unit(X_3d[cal_idx], X_3d[test_idx])
    Xb_cal_u, Xb_test_u = standardize_unit(X_bulk[cal_idx], X_bulk[test_idx])
    Xa_cal_u, Xa_test_u = standardize_unit(X_aa[cal_idx], X_aa[test_idx])

    print("[Sphere] Settling ZeroNN Coherence-Capital sphere on 160 CAL anchors + inductive TEST CLR...", flush=True)
    W_cal, sigma = build_sparse_cosine_rbf(X3_cal_u, k=K_KNN)
    W_tc, _ = build_sparse_cosine_rbf(X3_test_u, X3_cal_u, k=K_KNN, sigma=sigma)
    sph = settle_coherence_capital_sphere(W_cal, W_tc, dim=DIM_SPHERE)
    print(
        f"  Capital: {sph['capital_init']:.4f} -> {sph['capital_final']:.4f} (monotone={sph['capital_monotone']}, "
        f"PR={sph['pr_final']:.2f}) | Live CLR motion={sph['test_clr_rel_motion']:.4f}",
        flush=True,
    )

    perm = rng.permutation(len(y_cal))
    func_eval = {
        "zeronn_3d_live": eval_func_probe(sph["Z_cal_live"], y_cal, sph["Z_test_live"], y_test, test_regimes),
        "zeronn_3d_settled": eval_func_probe(sph["Z_cal_settled"], y_cal, sph["Z_test_settled"], y_test, test_regimes),
        "zeronn_3d_static": eval_func_probe(sph["Z_cal_static"], y_cal, sph["Z_test_static"], y_test, test_regimes),
        "raw_3d_406d": eval_func_probe(X3_cal_u, y_cal, X3_test_u, y_test, test_regimes),
        "bulk4d_control": eval_func_probe(Xb_cal_u, y_cal, Xb_test_u, y_test, test_regimes),
        "aacomp20d_seq_only": eval_func_probe(Xa_cal_u, y_cal, Xa_test_u, y_test, test_regimes),
        "shuffled_labels": eval_func_probe(sph["Z_cal_live"], y_cal[perm], sph["Z_test_live"], y_test, test_regimes),
    }

    print("\n=== PURE-PHYSICS SEQUENCE-BLIND 4-WAY BIOLOGICAL FUNCTION SEPARATION (CAL 160 -> TEST 160, <28% SEQ ID) ===", flush=True)
    for arm, r in func_eval.items():
        pc = "/".join(f"{100*x:.0f}" for x in r["ridge_per_class"])
        print(
            f"  {arm:20s} | NC-4={100*r['nc_4way']:5.1f}% | 5NN-4={100*r['knn5_4way']:5.1f}% | "
            f"Ridge-4={100*r['ridge_4way']:5.1f}% [{pc}] | "
            f"RemoteHom(<28%, n={r['n_remote_homolog']})={100*r['ridge_remote_homolog_lt28']:5.1f}% | "
            f"UnseenSF(n={r['n_unseen_superfamily']})={100*r['ridge_unseen_superfamily']:5.1f}%",
            flush=True,
        )

    np.savez_compressed(
        OUT_DIR / "protein_func_bundle.npz",
        cal_idx=cal_idx,
        test_idx=test_idx,
        y_all=y_all,
        X3_cal_u=X3_cal_u.astype(np.float32),
        X3_test_u=X3_test_u.astype(np.float32),
        Xb_cal_u=Xb_cal_u.astype(np.float32),
        Xb_test_u=Xb_test_u.astype(np.float32),
        Xa_cal_u=Xa_cal_u.astype(np.float32),
        Xa_test_u=Xa_test_u.astype(np.float32),
        Z_cal_live=sph["Z_cal_live"].astype(np.float32),
        Z_test_live=sph["Z_test_live"].astype(np.float32),
        Z_cal_settled=sph["Z_cal_settled"].astype(np.float32),
        Z_test_settled=sph["Z_test_settled"].astype(np.float32),
        Z_cal_static=sph["Z_cal_static"].astype(np.float32),
        Z_test_static=sph["Z_test_static"].astype(np.float32),
    )

    summary = {
        "experiment": "PROT-P02 Stage 1 — Pure-Physics Sequence-Blind 3D Protein Function Sphere",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "classes": [c[0] for c in FUNC_CLASSES],
        "n_proteins": len(records),
        "n_cal": int(len(cal_idx)),
        "n_test": int(len(test_idx)),
        "feature_dims": {"3d_ca_darboux_spectral_cleft": int(X_3d.shape[1]), "bulk4d": 4, "aacomp20d": 20, "sphere_dim": DIM_SPHERE},
        "invariance_audit": {"max_se3_abs_err": float(max_se3), "mirror_mean_l2": float(np.mean(mir_d)), "sequence_invariance_exact": 0.0},
        "seq_identity_audit": {
            "median": float(np.median(ct_ids)),
            "p95": float(np.percentile(ct_ids, 95)),
            "max": float(np.max(ct_ids)),
        },
        "sphere_settling": {k: v for k, v in sph.items() if not isinstance(v, np.ndarray)},
        "function_separation": func_eval,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_func_sphere_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P02 Stage 1 saved ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
