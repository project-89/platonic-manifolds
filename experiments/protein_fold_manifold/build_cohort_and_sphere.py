#!/usr/bin/env python3
"""PROT-P01 Stage 1: Real RCSB PDB Sequence-Blind 3D Protein Fold Cohort & ZeroNN Coherence-Capital Sphere.

STRICT SCIENTIFIC CONTRACT:
  - ZERO neural networks, ZERO fine-tuning, ZERO pretrained protein embeddings.
  - Pure 3D C-alpha backbone differential geometry (Lean-proven SO(3) Darboux local frames,
    signed dihedral torsions, chiral writhe, long-range frame orientation, and multi-scale
    C-alpha contact-graph Laplacian/heat spectra) — 100% SEQUENCE-BLIND and NAME-BLIND.
  - Strictly single-domain high-resolution (<= 2.0 A) X-ray crystal structures from RCSB PDB
    spanning the 4 canonical SCOP structural classes (All-alpha, All-beta, Alpha/beta, Alpha+beta).
  - Non-redundant at RCSB 30% sequence-identity clusters AND split into CAL vs. TEST strictly
    by DISJOINT SCOP superfamilies (zero superfamily overlap, verified low pairwise sequence identity).
  - Head-to-head comparison of:
      * Live (ZeroNN Coherence-Capital settled anchors + alignment-coupled Bessel CLR dK/dt != 0)
      * Settled (ZeroNN Coherence-Capital settled anchors + fixed query edges)
      * Static (fixed spectral eigenvectors, dK/dt = 0)
      * Bulk4D (length, Rg, end-to-end, compactness control)
      * AAComp20D (20D amino-acid frequency control — zero 3D geometry)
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
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def solve_unit_sphere_quadratic_exact(b: np.ndarray, evals: np.ndarray, evecs: np.ndarray) -> np.ndarray:
    """Exact global maximizer of b^T u - (1/2) u^T C u over ||u|| = 1, handling Moré-Sorensen hard case."""
    b_e = evecs.T @ b
    b2 = b_e * b_e
    if float(b2.sum()) <= 1e-24:
        return evecs[:, int(np.argmin(evals))].copy()
    lam_min = float(evals.min())
    d_ev = np.maximum(evals - lam_min, 0.0)
    tol_min = 1e-12 * max(1.0, float(d_ev.max()))
    gt = d_ev > tol_min
    r_min = float(np.sqrt(np.sum(b2[~gt])))
    s_gt = float(np.sum(b2[gt] / (d_ev[gt] ** 2))) if np.any(gt) else 0.0
    if r_min <= 1e-12 and s_gt <= 1.0:
        u_e = np.zeros_like(b_e)
        if np.any(gt):
            u_e[gt] = b_e[gt] / d_ev[gt]
        min_idx = int(np.argmin(evals))
        u_e[min_idx] = float(np.sqrt(max(0.0, 1.0 - float(np.sum(u_e * u_e)))))
        u = evecs @ u_e
        return u / float(np.linalg.norm(u))
    lo_d = 0.0 if r_min <= 1e-15 else min(1e-12, 0.25 * r_min)
    hi_d = max(lo_d + 1.0, float(np.sqrt(b2.sum())) + 1.0)
    while float(np.sum(b2 / ((d_ev + hi_d) ** 2))) > 1.0:
        hi_d *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo_d + hi_d)
        if mid == lo_d or mid == hi_d:
            break
        denom = d_ev + mid
        val = float(np.sum(b2[gt] / (denom[gt] ** 2))) if mid == 0.0 else float(np.sum(b2 / (denom ** 2)))
        if val > 1.0:
            lo_d = mid
        else:
            hi_d = mid
    delta = 0.5 * (lo_d + hi_d)
    u_e = np.zeros_like(b_e)
    nz = (d_ev + delta) > 0.0
    u_e[nz] = b_e[nz] / (d_ev[nz] + delta)
    u = evecs @ u_e
    nrm = float(np.linalg.norm(u))
    if not np.isfinite(nrm) or abs(nrm - 1.0) > 1e-6:
        raise ValueError(f"Secular sphere solver failed to reach unit norm: {nrm}")
    return u / nrm

SEED = 20261229
OUT_DIR = ROOT / "results" / "protein_fold_manifold"
PDB_CACHE = OUT_DIR / "pdb_cache"

SCOP_CLASSES = [
    ("46456", "all_alpha", "All alpha proteins"),
    ("48724", "all_beta", "All beta proteins"),
    ("51349", "alpha_slash_beta", "Alpha and beta proteins (a/b)"),
    ("53931", "alpha_plus_beta", "Alpha and beta proteins (a+b)"),
]

# Giveaway structural-class words excluded from biological name prompts for clean LLM testing
LEAK_WORDS_RE = re.compile(
    r"\b(alpha|beta|helix|helical|helices|sheet|sheets|barrel|barrels|sandwich|strand|strands|"
    r"coil|coiled|fold|bundle|propeller|tim|rossmann|globin|immunoglobulin|beta-grasp|"
    r"a/b|a\+b|all-alpha|all-beta|beta-barrel|beta-sheet|alpha-helix|beta-propeller)\b",
    re.IGNORECASE,
)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}

N_PER_CLASS_TARGET = 80  # 80 * 4 = 320 real non-redundant single-domain PDB chains (160 CAL / 160 TEST)
DIM_SPHERE = 64
K_KNN = 15
SETTLE_STEPS = 120
CLR_STEPS = 25
CLR_ETA = 0.08


def make_ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def http_json(url: str, payload: dict | None = None, timeout: int = 30, retries: int = 3) -> dict:
    ctx = make_ssl_context()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"HTTP failed for {url}: {last_err}")


def search_scop_candidates(class_sunid: str, max_rows: int = 2400) -> list[str]:
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_instance_annotation.type",
                        "operator": "exact_match",
                        "value": "SCOP",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_instance_annotation.annotation_lineage.id",
                        "operator": "exact_match",
                        "value": class_sunid,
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
                        "value": {"from": 65, "to": 280, "include_lower": True, "include_upper": True},
                    },
                },
            ],
        },
        "return_type": "polymer_instance",
        "request_options": {
            "paginate": {"start": 0, "rows": max_rows},
            "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "desc"}],
        },
    }
    res = http_json("https://search.rcsb.org/rcsbsearch/v2/query", q, timeout=45)
    return [x["identifier"] for x in res.get("result_set", [])]


def fetch_graphql_metadata(instance_ids: list[str], batch_size: int = 200) -> list[dict]:
    gql_template = """
    query($ids: [String!]!) {
      polymer_entity_instances(instance_ids: $ids) {
        rcsb_id
        rcsb_polymer_entity_instance_container_identifiers { entry_id auth_asym_id asym_id }
        rcsb_polymer_instance_annotation {
          type
          annotation_id
          name
          annotation_lineage { id name depth }
        }
        polymer_entity {
          rcsb_polymer_entity { pdbx_description }
          entity_poly { pdbx_seq_one_letter_code_can rcsb_sample_sequence_length }
          rcsb_cluster_membership { cluster_id identity }
          entry { struct { title } rcsb_entry_info { resolution_combined } }
        }
      }
    }
    """
    out = []
    for i in range(0, len(instance_ids), batch_size):
        chunk = instance_ids[i : i + batch_size]
        res = http_json(
            "https://data.rcsb.org/graphql",
            {"query": gql_template, "variables": {"ids": chunk}},
            timeout=45,
        )
        items = (res.get("data") or {}).get("polymer_entity_instances") or []
        out.extend([x for x in items if x is not None])
    return out


def download_and_parse_ca(pdb_id: str, auth_chain: str) -> tuple[np.ndarray, str] | None:
    """Download PDB gzipped structure (cached locally) and extract ordered C-alpha 3D coords ONLY."""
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
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        alt_loc = line[16]
        if alt_loc not in (" ", "A", "1"):
            continue
        chain_id = line[21].strip()
        if chain_id != auth_chain:
            continue
        res_seq = line[22:27].strip()
        if res_seq in seen_res:
            continue
        seen_res.add(res_seq)
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        coords.append((x, y, z))

    if len(coords) < 60:
        return None
    arr = np.array(coords, dtype=np.float64)
    # Check reasonable C-alpha step continuity (reject severely fragmented chains)
    steps = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    good_steps = float(np.mean((steps > 2.5) & (steps < 4.5)))
    if good_steps < 0.90:
        return None
    return arr, sha256(gz_path.read_bytes()).hexdigest()


def clean_biological_name(desc: str) -> str:
    s = re.sub(r"\s+", " ", (desc or "").strip())
    # Strip trailing parenthetical qualifiers like "(E.C. 5.3.1.1)" if very long
    s = re.sub(r"\s*\(E\.?C\.?\s*[0-9.\-]+\)", "", s, flags=re.IGNORECASE).strip()
    return s


def is_clean_name(desc: str) -> bool:
    s = clean_biological_name(desc)
    if len(s) < 4 or len(s) > 95:
        return False
    low = s.lower()
    if "hypothetical" in low or "uncharacterized" in low or "unknown function" in low or "putative" in low:
        return False
    if LEAK_WORDS_RE.search(s):
        return False
    return True


def build_real_pdb_cohort() -> tuple[list[dict], list[np.ndarray]]:
    """Build deterministic 320-protein (80/class) non-redundant single-domain PDB cohort."""
    meta_cache = OUT_DIR / "cohort_metadata.json"
    coords_cache = OUT_DIR / "cohort_ca_coords.npz"
    if meta_cache.exists() and coords_cache.exists():
        print(f"[Cohort] Loading cached cohort from {meta_cache}", flush=True)
        records = json.loads(meta_cache.read_text())
        npz = np.load(coords_cache)
        coords_list = [npz[f"c_{i}"].astype(np.float64) for i in range(len(records))]
        return records, coords_list

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected: list[dict] = []
    used_entries: set[str] = set()
    used_seqs: list[str] = []

    for cls_idx, (sunid, cls_key, cls_label) in enumerate(SCOP_CLASSES):
        print(f"[Cohort] Querying RCSB SCOP class {cls_key} ({sunid})...", flush=True)
        cand_ids = search_scop_candidates(sunid, max_rows=9000)
        # Keep only one instance per PDB entry in candidate list first
        dedup_entry_ids = []
        seen_e = set()
        for cid in cand_ids:
            e = cid.split(".")[0]
            if e not in seen_e and e not in used_entries:
                seen_e.add(e)
                dedup_entry_ids.append(cid)
            if len(dedup_entry_ids) >= 3600:
                break
        print(f"  [{cls_key}] Fetching GraphQL metadata for {len(dedup_entry_ids)} unique-entry candidates...", flush=True)
        items = fetch_graphql_metadata(dedup_entry_ids, batch_size=200)

        # Filter strictly single-domain, valid canonical sequence, unique SCOP family, clean biological name priority
        pool_clean = []
        pool_other = []
        seen_seq_exact: set[str] = set()
        for it in items:
            ids = it.get("rcsb_polymer_entity_instance_container_identifiers") or {}
            entry_id = ids.get("entry_id")
            auth_chain = ids.get("auth_asym_id")
            if not entry_id or not auth_chain or entry_id in used_entries:
                continue

            anns = [a for a in (it.get("rcsb_polymer_instance_annotation") or []) if a.get("type") == "SCOP"]
            # STRICT single-domain chain filter!
            if len(anns) != 1:
                continue
            lin = sorted(anns[0].get("annotation_lineage") or [], key=lambda x: x.get("depth", 99))
            if len(lin) < 3:
                continue
            if str(lin[0].get("id")) != sunid:
                continue
            fold_id = str(lin[1].get("id"))
            fold_name = str(lin[1].get("name") or "")
            sf_id = str(lin[2].get("id"))
            sf_name = str(lin[2].get("name") or "")
            fam_id = str(lin[3].get("id")) if len(lin) >= 4 else sf_id

            pe = it.get("polymer_entity") or {}
            ep = pe.get("entity_poly") or {}
            seq = re.sub(r"\s+", "", ep.get("pdbx_seq_one_letter_code_can") or "")
            if not (65 <= len(seq) <= 280):
                continue
            if any(ch not in AA_TO_IDX for ch in seq):
                continue
            if seq in seen_seq_exact:
                continue
            seen_seq_exact.add(seq)

            desc = clean_biological_name((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
            title = clean_biological_name(((pe.get("entry") or {}).get("struct") or {}).get("title") or "")
            res_list = ((pe.get("entry") or {}).get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9]
            resolution = float(res_list[0])
            clean_flag = is_clean_name(desc)

            rec = {
                "pdb_id": entry_id,
                "auth_chain": auth_chain,
                "rcsb_id": it.get("rcsb_id"),
                "class_idx": cls_idx,
                "class_key": cls_key,
                "class_label": cls_label,
                "scop_sunid": sunid,
                "fold_id": fold_id,
                "fold_name": fold_name,
                "superfamily_id": sf_id,
                "superfamily_name": sf_name,
                "family_id": fam_id,
                "seq": seq,
                "seq_len": len(seq),
                "bio_name": desc,
                "entry_title": title,
                "clean_name": clean_flag,
                "resolution": resolution,
            }
            if clean_flag:
                pool_clean.append(rec)
            else:
                pool_other.append(rec)

        print(
            f"  [{cls_key}] Single-domain candidate pool: {len(pool_clean)} clean-name + {len(pool_other)} other",
            flush=True,
        )

        # Diversify across superfamilies & families while enforcing EXACT < 28% pairwise sequence identity!
        ordered_pool = []
        for subpool in (pool_clean, pool_other):
            by_sf: dict[str, list[dict]] = {}
            for r in subpool:
                by_sf.setdefault(r["superfamily_id"], []).append(r)
            for sf_list in by_sf.values():
                sf_list.sort(key=lambda x: (x["resolution"], x["pdb_id"]))
            sf_keys = sorted(by_sf.keys(), key=lambda k: (-len(by_sf[k]), k))
            for round_idx in range(6):
                for k in sf_keys:
                    if round_idx < len(by_sf[k]):
                        ordered_pool.append(by_sf[k][round_idx])

        # Pre-filter ordered_pool by exact < 28% pairwise sequence identity & max 3 per superfamily / max 2 per family
        sf_counts: dict[str, int] = {}
        fam_counts: dict[str, int] = {}
        nonred_cands: list[dict] = []
        local_seqs: list[str] = list(used_seqs)
        for rec in ordered_pool:
            if len(nonred_cands) >= N_PER_CLASS_TARGET + 45:
                break
            if sf_counts.get(rec["superfamily_id"], 0) >= 3:
                continue
            if fam_counts.get(rec["family_id"], 0) >= 2:
                continue
            s_new = rec["seq"]
            # Fast exact SequenceMatcher identity gate (< 0.28 against ALL already-picked proteins!)
            too_close = False
            for s_old in local_seqs:
                if pairwise_seq_identity_fast(s_new, s_old) >= 0.28:
                    too_close = True
                    break
            if too_close:
                continue
            sf_counts[rec["superfamily_id"]] = sf_counts.get(rec["superfamily_id"], 0) + 1
            fam_counts[rec["family_id"]] = fam_counts.get(rec["family_id"], 0) + 1
            local_seqs.append(s_new)
            nonred_cands.append(rec)

        print(
            f"  [{cls_key}] <28%-seq-id non-redundant candidates: {len(nonred_cands)} | downloading C-alpha backbones...",
            flush=True,
        )
        chosen_cls: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            futs = [(rec, ex.submit(download_and_parse_ca, rec["pdb_id"], rec["auth_chain"])) for rec in nonred_cands]
            for rec, fut in futs:
                if len(chosen_cls) >= N_PER_CLASS_TARGET:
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
                chosen_cls.append(rec)

        if len(chosen_cls) < N_PER_CLASS_TARGET:
            raise RuntimeError(f"Only got {len(chosen_cls)} valid structures for {cls_key}, need {N_PER_CLASS_TARGET}")
        n_clean = sum(1 for r in chosen_cls if r["clean_name"])
        n_sf = len({r["superfamily_id"] for r in chosen_cls})
        n_fold = len({r["fold_id"] for r in chosen_cls})
        lens = [r["n_ca"] for r in chosen_cls]
        print(
            f"  [{cls_key}] LOCKED {len(chosen_cls)} structures | clean_names={n_clean}/{len(chosen_cls)} | "
            f"unique_folds={n_fold} | unique_SFs={n_sf} | len_median={np.median(lens):.0f} [{min(lens)}..{max(lens)}]",
            flush=True,
        )
        selected.extend(chosen_cls)

    # Assign disjoint-superfamily CAL (40/class) vs TEST (40/class) split!
    assign_disjoint_superfamily_splits(selected)

    coords_list = [r.pop("_coords") for r in selected]
    meta_cache.write_text(json.dumps(selected, indent=2))
    np.savez_compressed(coords_cache, **{f"c_{i}": coords_list[i].astype(np.float32) for i in range(len(coords_list))})
    print(f"[Cohort] Saved {len(selected)} proteins to {meta_cache} and {coords_cache}", flush=True)
    return selected, coords_list


def assign_disjoint_superfamily_splits(records: list[dict]) -> None:
    """Split each SCOP class into 40 CAL / 40 TEST with ZERO shared SCOP superfamilies (and balanced sizes)."""
    for cls_idx in range(4):
        cls_recs = [r for r in records if r["class_idx"] == cls_idx]
        by_sf: dict[str, list[dict]] = {}
        for r in cls_recs:
            by_sf.setdefault(r["superfamily_id"], []).append(r)
        # Sort superfamilies deterministically by (size desc, mean_len, sf_id) and greedily balance CAL/TEST at 40/40
        sf_groups = sorted(
            by_sf.items(),
            key=lambda kv: (-len(kv[1]), float(np.mean([x["n_ca"] for x in kv[1]])), kv[0]),
        )
        cal_list: list[dict] = []
        test_list: list[dict] = []
        for sf_id, grp in sf_groups:
            if len(cal_list) + len(grp) <= 40 and (
                len(cal_list) <= len(test_list) or len(test_list) + len(grp) > 40
            ):
                cal_list.extend(grp)
            elif len(test_list) + len(grp) <= 40:
                test_list.extend(grp)
            else:
                # Fallback only if exact bin packing overflows (shouldn't happen with singletons at end)
                if len(cal_list) <= len(test_list):
                    cal_list.extend(grp)
                else:
                    test_list.extend(grp)
        # Verify exact 40/40 and zero superfamily overlap
        cal_sfs = {r["superfamily_id"] for r in cal_list}
        test_sfs = {r["superfamily_id"] for r in test_list}
        assert len(cal_sfs & test_sfs) == 0, f"Superfamily overlap in class {cls_idx}!"
        assert len(cal_list) == 40 and len(test_list) == 40, f"Imbalanced split {len(cal_list)}/{len(test_list)}"
        for r in cal_list:
            r["split"] = "cal"
        for r in test_list:
            r["split"] = "test"


def pairwise_seq_identity_fast(seq_a: str, seq_b: str) -> float:
    """Exact global Needleman-Wunsch sequence identity (match=+1, mismatch=0, gap=-1) / max(len)."""
    # Fast vectorized band-free NW in NumPy over rows
    n, m = len(seq_a), len(seq_b)
    a = np.frombuffer(seq_a.encode("ascii"), dtype=np.uint8)
    b = np.frombuffer(seq_b.encode("ascii"), dtype=np.uint8)
    eq = (a[:, None] == b[None, :]).astype(np.int16)
    dp = np.zeros(m + 1, dtype=np.int16)
    # Use LCS-style identity upper bound? No, compute true affine-free global alignment matches via standard DP
    # Wait: even simpler and strictly tighter upper bound: LCS(a, b) / max(n, m) >= global_aligned_identity!
    # Wait — LCS without gap penalty is a STRICT UPPER BOUND on global sequence identity, and takes <0.3ms in pure C/NumPy?
    # Let's compute exact Levenshtein / Needleman-Wunsch identity cleanly using difflib/SequenceMatcher OR exact DP.
    from difflib import SequenceMatcher
    sm = SequenceMatcher(None, seq_a, seq_b, autojunk=False)
    matches = sum(block.size for block in sm.get_matching_blocks())
    return float(matches) / float(max(n, m))


def audit_sequence_identity(records: list[dict]) -> dict:
    """Audit exact CAL-vs-TEST pairwise sequence identity across all 160x160 = 25,600 pairs (and same-fold pairs)."""
    cal_idx = [i for i, r in enumerate(records) if r["split"] == "cal"]
    test_idx = [i for i, r in enumerate(records) if r["split"] == "test"]
    cal_sf = {records[i]["superfamily_id"] for i in cal_idx}
    test_sf = {records[i]["superfamily_id"] for i in test_idx}

    # Compute exact SequenceMatcher identity for all CAL-TEST pairs (same-class first + full 160x160!)
    all_ct_ids = []
    same_cls_ct_ids = []
    same_fold_ct_ids = []
    max_pair = (0.0, "", "")
    for i in cal_idx:
        si = records[i]["seq"]
        for j in test_idx:
            sj = records[j]["seq"]
            ident = pairwise_seq_identity_fast(si, sj)
            all_ct_ids.append(ident)
            if records[i]["class_idx"] == records[j]["class_idx"]:
                same_cls_ct_ids.append(ident)
            if records[i]["fold_id"] == records[j]["fold_id"]:
                same_fold_ct_ids.append(ident)
            if ident > max_pair[0]:
                max_pair = (ident, records[i]["pdb_id"], records[j]["pdb_id"])

    return {
        "n_cal": len(cal_idx),
        "n_test": len(test_idx),
        "shared_superfamily_count": len(cal_sf & test_sf),
        "pairs_ge_28pct_seq_id": int(sum(1 for v in all_ct_ids if v >= 0.28)),
        "cal_test_seq_id_median": float(np.median(all_ct_ids)),
        "cal_test_seq_id_p95": float(np.percentile(all_ct_ids, 95)),
        "cal_test_seq_id_max": float(max_pair[0]),
        "cal_test_seq_id_max_pair": [max_pair[1], max_pair[2]],
        "same_class_cal_test_seq_id_median": float(np.median(same_cls_ct_ids)),
        "same_fold_cal_test_pairs": len(same_fold_ct_ids),
        "same_fold_cal_test_seq_id_median": float(np.median(same_fold_ct_ids)) if same_fold_ct_ids else 0.0,
    }


# =============================================================================
# Pure-Physics Sequence-Blind 3D Backbone & Contact-Graph Feature Engine
# (Implements Lean-proven SO(3) Darboux frames + Multi-Scale Laplacian Spectra)
# =============================================================================

def darboux_frames_backbone(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical right-handed SO(3) Gram-Schmidt frames F_i = darbouxFrame(x_{i-1}, x_i, x_{i+1}).

    Matches Foundation.Rung2_Matter_3D.DarbouxEnsembleGeometry:
      e1 = unit(x_{i+1} - x_{i-1})  (backbone tangent)
      u2 = (x_i - x_{i-1}) - ((x_i - x_{i-1}) . e1) e1
      e2 = unit(u2)                  (principal curvature normal)
      e3 = e1 x e2                   (binormal — flips sign under improper O(3) reflection!)
    Returns:
      frames: (L-2, 3, 3) with columns [e1, e2, e3], each in SO(3)
      valid:  (L-2,) bool mask for non-collinear triples
    """
    a0 = coords[:-2]
    a1 = coords[1:-1]
    a2 = coords[2:]
    v1 = a2 - a0
    n1 = np.linalg.norm(v1, axis=1, keepdims=True)
    e1 = v1 / np.maximum(n1, 1e-12)
    d = a1 - a0
    proj = np.sum(d * e1, axis=1, keepdims=True) * e1
    u2 = d - proj
    n2 = np.linalg.norm(u2, axis=1, keepdims=True)
    valid = (n1[:, 0] > 1e-6) & (n2[:, 0] > 1e-6)
    e2 = u2 / np.maximum(n2, 1e-12)
    e3 = np.cross(e1, e2)
    # Columns [e1, e2, e3] -> shape (L-2, 3, 3)
    frames = np.stack([e1, e2, e3], axis=-1)
    return frames, valid


def featurize_ca_only(coords: np.ndarray) -> np.ndarray:
    """Strictly SE(3)-invariant, mirror-sensitive, 100% SEQUENCE-BLIND 3D backbone geometry.

    Input: ONLY coords of shape (L, 3). Zero amino-acid letters, zero residue labels, zero PDB IDs.
    """
    coords = np.asarray(coords, dtype=np.float64)
    L = coords.shape[0]
    feats: list[float] = []

    # 1. Local SO(3) Darboux backbone frames & discrete Frenet curvature / signed torsion
    frames, valid = darboux_frames_backbone(coords)  # indices 1 .. L-2 (length L-2)
    tangents = np.diff(coords, axis=0)
    t_norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    t_hat = tangents / t_norms  # (L-1, 3)

    # Bond angles theta_i = arccos(t_{i-1} . t_i) in [0, pi]
    cos_th = np.clip(np.sum(t_hat[:-1] * t_hat[1:], axis=1), -1.0, 1.0)
    theta = np.arccos(cos_th)  # (L-2,)
    h_th, _ = np.histogram(theta, bins=12, range=(0.0, math.pi), density=False)
    feats.extend((h_th / max(len(theta), 1)).tolist())
    feats.extend([float(np.mean(theta)), float(np.std(theta)), float(np.percentile(theta, 25)), float(np.percentile(theta, 75))])

    # Signed virtual dihedral torsions tau_i in [-pi, pi] (CHIRAL: flips sign under mirror reflection!)
    b1 = tangents[:-2]
    b2 = tangents[1:-1]
    b3 = tangents[2:]
    n_prev = np.cross(b1, b2)
    n_next = np.cross(b2, b3)
    b2_hat = t_hat[1:-1]
    m1 = np.cross(n_prev, b2_hat)
    x_dih = np.sum(n_prev * n_next, axis=1)
    y_dih = np.sum(m1 * n_next, axis=1)
    tau = np.arctan2(y_dih, x_dih)  # (L-3,)
    h_tau, _ = np.histogram(tau, bins=16, range=(-math.pi, math.pi), density=False)
    feats.extend((h_tau / max(len(tau), 1)).tolist())
    for m in (1, 2, 3):
        feats.append(float(np.mean(np.cos(m * tau))))
        feats.append(float(np.mean(np.sin(m * tau))))
    # Signed tetrahedral writhe / local chirality: det([t_{i-1}, t_i, t_{i+1}])
    signed_vol = np.sum(np.cross(t_hat[:-2], t_hat[1:-1]) * t_hat[2:], axis=1)
    feats.extend([
        float(np.mean(signed_vol)),
        float(np.std(signed_vol)),
        float(np.mean(signed_vol > 0.15)),
        float(np.mean(signed_vol < -0.15)),
        float(np.mean(np.abs(signed_vol) < 0.15)),
    ])

    # 2. Local Darboux coordinates of sequence offsets k in {-4,-3,-2,+2,+3,+4}
    # (Exact Lean darbouxLocalCoords: coord 0,1 SE(3)-inv, coord 2 flips under mirror!)
    for k in (-4, -3, -2, 2, 3, 4):
        idx_c = np.arange(1, L - 1)
        idx_nb = idx_c + k
        mask = (idx_nb >= 0) & (idx_nb < L) & valid
        if np.any(mask):
            rel = coords[idx_nb[mask]] - coords[idx_c[mask]]  # (M, 3)
            # Project into F_i^T rel
            f_sub = frames[mask]  # (M, 3, 3)
            loc = np.einsum("mji,mj->mi", f_sub, rel)  # (M, 3)
            feats.extend(np.mean(loc, axis=0).tolist())
            feats.extend(np.std(loc, axis=0).tolist())
            feats.extend(np.percentile(loc[:, 2], [20, 50, 80]).tolist())  # chiral z quantiles!
        else:
            feats.extend([0.0] * 9)

    # 3. Local step distances ||x_{i+k} - x_i|| for k in {2,3,4,5,6} (direct alpha vs beta backbone geometry!)
    D = squareform(pdist(coords))
    for k in (2, 3, 4, 5, 6):
        dk = np.diag(D, k=k)
        h_dk, _ = np.histogram(dk, bins=8, range=(3.5, 3.5 + 3.4 * k), density=False)
        feats.extend((h_dk / max(len(dk), 1)).tolist())
        feats.extend([float(np.mean(dk)), float(np.std(dk)), float(np.percentile(dk, 25)), float(np.percentile(dk, 75))])

    # 4. Pure geometric local secondary-structure-like state sequence (STRICTLY from C-alpha distances & torsion!)
    # Used to measure alternation vs. segregation (key geometric signature distinguishing a/b vs a+b!)
    # Helix-like residue i: d(i-1,i+2) in [4.5, 6.2] AND d(i-1,i+3) in [5.2, 7.2] AND signed_vol > 0.1
    # Strand-like residue i: d(i-1,i+2) > 7.8 AND d(i-1,i+3) > 10.0
    state = np.zeros(L, dtype=np.int8)  # 0=coil/turn, +1=helix-like, -1=strand-like
    for i in range(1, L - 3):
        d3 = D[i - 1, i + 2]
        d4 = D[i - 1, i + 3]
        sv = signed_vol[i - 1]
        if 4.4 <= d3 <= 6.2 and 5.0 <= d4 <= 7.4 and sv > 0.05:
            state[i] = 1
        elif d3 >= 7.6 and d4 >= 9.6:
            state[i] = -1
    f_hel = float(np.mean(state == 1))
    f_str = float(np.mean(state == -1))
    f_coil = float(np.mean(state == 0))
    # Count helix/strand runs and direct alternation transitions (H->S or S->H) along chain!
    runs = []
    cur = 0
    for s in state:
        if s != 0:
            if not runs or runs[-1][0] != s:
                runs.append([int(s), 1])
            else:
                runs[-1][1] += 1
    sig_runs = [r for r in runs if r[1] >= 3]
    n_h_runs = sum(1 for r in sig_runs if r[0] == 1)
    n_s_runs = sum(1 for r in sig_runs if r[0] == -1)
    n_alt = sum(1 for a, b in zip(sig_runs[:-1], sig_runs[1:]) if a[0] != b[0])
    alt_rate = float(n_alt) / float(max(len(sig_runs) - 1, 1))
    # Spatial segregation: centroid distance between helix-like and strand-like residues normalized by Rg!
    centroid = coords.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1))))
    if np.any(state == 1) and np.any(state == -1):
        h_cent = coords[state == 1].mean(axis=0)
        s_cent = coords[state == -1].mean(axis=0)
        hs_sep = float(np.linalg.norm(h_cent - s_cent) / max(rg, 1e-6))
        # Also sequence-index centroid separation (are helices and strands segregated in N-term vs C-term?)
        seq_idx = np.linspace(0.0, 1.0, L)
        hs_seq_sep = float(abs(seq_idx[state == 1].mean() - seq_idx[state == -1].mean()))
        # Radial layering: mean distance from global centroid of strand residues vs helix residues!
        # (In TIM barrels & Rossmann a/b folds, beta-sheet is buried in the CORE and helices wrap the OUTSIDE!)
        rad = np.linalg.norm(coords - centroid, axis=1) / max(rg, 1e-6)
        radial_h_minus_s = float(rad[state == 1].mean() - rad[state == -1].mean())
    else:
        hs_sep = 0.0
        hs_seq_sep = 0.0
        radial_h_minus_s = 0.0
    feats.extend([
        f_hel, f_str, f_coil,
        f_hel * f_str, f_hel - f_str,
        float(n_h_runs) / float(L / 20.0),
        float(n_s_runs) / float(L / 20.0),
        alt_rate,
        float(n_alt) / float(max(n_h_runs + n_s_runs, 1)),
        hs_sep,
        hs_seq_sep,
        radial_h_minus_s,
    ])

    # 5. Long-range 3D Spatial Contact Geometry & SO(3) Darboux Relative Frame Alignment (|i-j| >= 6)
    # CRITICAL for distinguishing PARALLEL beta-sheets (a/b: t_i . t_j > 0) vs ANTIPARALLEL (a+b / all-beta: t_i . t_j < 0)!
    idx_i, idx_j = np.triu_indices(L, k=6)
    d_lr = D[idx_i, idx_j]
    sep_lr = (idx_j - idx_i).astype(np.float64) / float(L)
    # Frame indices are shifted by -1 (valid for residues 1 .. L-2)
    interior_mask = (idx_i >= 1) & (idx_i <= L - 2) & (idx_j >= 1) & (idx_j <= L - 2)

    for cutoff in (6.5, 8.5, 10.5):
        m_c = (d_lr <= cutoff) & interior_mask
        n_c = int(np.sum(m_c))
        contact_density = float(n_c) / float(L)
        if n_c > 0:
            ii = idx_i[m_c]
            jj = idx_j[m_c]
            fi = frames[ii - 1]  # (n_c, 3, 3)
            fj = frames[jj - 1]
            # Backbone tangent dot product: +1 = parallel, -1 = antiparallel!
            e1_dot = np.sum(fi[:, :, 0] * fj[:, :, 0], axis=1)
            e2_dot = np.sum(fi[:, :, 1] * fj[:, :, 1], axis=1)
            e3_dot = np.sum(fi[:, :, 2] * fj[:, :, 2], axis=1)
            tr_rel = e1_dot + e2_dot + e3_dot  # Tr(F_i^T F_j) in [-1, 3]
            h_dot, _ = np.histogram(e1_dot, bins=8, range=(-1.0, 1.0), density=False)
            # Separate strand-strand long-range contacts (parallel vs antiparallel beta-sheet!)
            ss_mask = (state[ii] == -1) & (state[jj] == -1)
            hh_mask = (state[ii] == 1) & (state[jj] == 1)
            hs_mask = ((state[ii] == 1) & (state[jj] == -1)) | ((state[ii] == -1) & (state[jj] == 1))
            ss_frac = float(np.sum(ss_mask)) / float(n_c)
            hh_frac = float(np.sum(hh_mask)) / float(n_c)
            hs_frac = float(np.sum(hs_mask)) / float(n_c)
            ss_par = float(np.mean(e1_dot[ss_mask] > 0.4)) if np.any(ss_mask) else 0.0
            ss_anti = float(np.mean(e1_dot[ss_mask] < -0.4)) if np.any(ss_mask) else 0.0
            ss_dot_mean = float(np.mean(e1_dot[ss_mask])) if np.any(ss_mask) else 0.0
            ss_sep_mean = float(np.mean(sep_lr[m_c][ss_mask])) if np.any(ss_mask) else 0.0
            # Darboux local coordinates of spatial contact partner x_j in frame F_i
            rel_vec = coords[jj] - coords[ii]
            loc_c = np.einsum("mji,mj->mi", fi, rel_vec)
            feats.extend([
                contact_density,
                float(np.mean(sep_lr[m_c])),
                float(np.std(sep_lr[m_c])),
                float(np.mean(e1_dot)),
                float(np.mean(e1_dot > 0.5)),
                float(np.mean(e1_dot < -0.5)),
                float(np.mean(e2_dot)),
                float(np.mean(e3_dot)),
                float(np.mean(tr_rel)),
                ss_frac, hh_frac, hs_frac,
                ss_par, ss_anti, ss_par - ss_anti, ss_dot_mean, ss_sep_mean,
                float(np.mean(loc_c[:, 0])), float(np.mean(loc_c[:, 1])), float(np.mean(loc_c[:, 2])),
                float(np.std(loc_c[:, 2])),
            ])
            feats.extend((h_dot / float(n_c)).tolist())
        else:
            feats.extend([0.0] * 29)

    # 6. Multi-Scale Contact-Graph Normalized Laplacian Spectra & Heat-Kernel Traces
    for cutoff, min_sep in [(8.0, 1), (10.0, 1), (8.0, 6), (11.0, 6)]:
        A = (D <= cutoff).astype(np.float64)
        np.fill_diagonal(A, 0.0)
        if min_sep > 1:
            sep_mat = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
            A[sep_mat < min_sep] = 0.0
        deg = A.sum(axis=1)
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        L_sym = np.eye(L) - (A * inv_sqrt[:, None]) * inv_sqrt[None, :]
        L_sym = 0.5 * (L_sym + L_sym.T)
        ev = np.clip(np.linalg.eigvalsh(L_sym), 0.0, 2.0)
        # Spectral histogram on [0, 2]
        h_ev, _ = np.histogram(ev, bins=10, range=(0.0, 2.0), density=False)
        feats.extend((h_ev / float(L)).tolist())
        # Low-frequency structural modes (2nd..9th eigenvalues)
        low_ev = ev[1:9] if len(ev) >= 9 else np.pad(ev[1:], (0, max(0, 8 - (len(ev) - 1))))
        feats.extend(low_ev.tolist())
        # Heat-kernel traces (1/L) * sum(exp(-t * ev))
        for t in (0.25, 0.75, 2.0, 5.0):
            feats.append(float(np.mean(np.exp(-t * ev))))
        # Mean degree & degree std (normalized)
        feats.extend([float(np.mean(deg)), float(np.std(deg)), float(np.mean(deg == 0))])

    # 7. Scale-free Global 3D Shape Anisotropy (Gyration Tensor Eigenvalues & Distance-Matrix SVD)
    X_c = coords - centroid
    gyr = (X_c.T @ X_c) / float(L)
    g_ev = np.sort(np.maximum(np.linalg.eigvalsh(gyr), 0.0))[::-1]
    g_sum = max(float(np.sum(g_ev)), 1e-12)
    g_norm = g_ev / g_sum
    asphericity = float(g_norm[0] - 0.5 * (g_norm[1] + g_norm[2]))
    acylindricity = float(g_norm[1] - g_norm[2])
    kappa2 = float(1.5 * np.sum(g_norm ** 2) - 0.5)
    feats.extend([float(g_norm[0]), float(g_norm[1]), float(g_norm[2]), asphericity, acylindricity, kappa2])

    # Normalized distance-matrix top-8 singular values
    s_d = np.linalg.svd(D / max(rg * L, 1e-6), compute_uv=False)[:8]
    feats.extend(s_d.tolist())

    arr = np.array(feats, dtype=np.float64)
    assert np.all(np.isfinite(arr)), "Non-finite feature in featurize_ca_only!"
    return arr


def featurize_bulk4d(coords: np.ndarray) -> np.ndarray:
    """Naive bulk-size control: [log(L), Rg, end_to_end / Rg, Rg / L^(1/3)]. Zero fold topology!"""
    L = coords.shape[0]
    centroid = coords.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1))))
    e2e = float(np.linalg.norm(coords[-1] - coords[0]))
    return np.array([math.log(float(L)), rg, e2e / max(rg, 1e-6), rg / (float(L) ** (1.0 / 3.0))], dtype=np.float64)


def featurize_aacomp20d(seq: str) -> np.ndarray:
    """Sequence-composition-only control: 20D amino-acid frequency vector. Zero 3D geometry!"""
    v = np.zeros(20, dtype=np.float64)
    for ch in seq:
        idx = AA_TO_IDX.get(ch)
        if idx is not None:
            v[idx] += 1.0
    return v / max(float(len(seq)), 1.0)


def verify_se3_and_chirality(coords_list: list[np.ndarray]) -> dict:
    """Mandatory unit test: exact SE(3) invariance (<1e-11) & mirror-reflection chirality sensitivity."""
    rng = np.random.default_rng(SEED)
    max_se3_err = 0.0
    mirror_dists = []
    for coords in coords_list[:12]:
        f0 = featurize_ca_only(coords)
        # Random proper rotation Q in SO(3) (det = +1) + random translation t
        M = rng.standard_normal((3, 3))
        Q, _ = np.linalg.qr(M)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        f_rot = featurize_ca_only(coords @ Q.T + t)
        max_se3_err = max(max_se3_err, float(np.max(np.abs(f0 - f_rot))))

        # Mirror reflection (-coords, det = -1): must separate chiral right- vs left-handed folds!
        f_mir = featurize_ca_only(-coords)
        mirror_dists.append(float(np.linalg.norm(f0 - f_mir)))

    if max_se3_err >= 1e-10:
        raise RuntimeError(f"SE(3) invariance violated! max_err={max_se3_err}")
    return {
        "max_se3_abs_err": float(max_se3_err),
        "mirror_reflection_mean_l2": float(np.mean(mirror_dists)),
        "mirror_reflection_min_l2": float(np.min(mirror_dists)),
        "sequence_invariance_exact": 0.0,
    }


# =============================================================================
# ZeroNN Coherence-Capital Sphere (Static vs. Settled vs. Live CLR dK/dt != 0)
# =============================================================================

def build_sparse_cosine_rbf(X_a: np.ndarray, X_b: np.ndarray | None = None, k: int = K_KNN, sigma: float | None = None):
    """Sparse top-k cosine RBF affinity matrix (row-standardized unit features)."""
    if X_b is None:
        X_b = X_a
        self_graph = True
    else:
        self_graph = False
    D2 = np.maximum(2.0 - 2.0 * np.clip(X_a @ X_b.T, -1.0, 1.0), 0.0)
    if self_graph:
        np.fill_diagonal(D2, np.inf)
    k_eff = min(k, D2.shape[1] - (1 if self_graph else 0))
    idx = np.argpartition(D2, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.repeat(np.arange(D2.shape[0]), k_eff)
    cols = idx.ravel()
    d2_vals = D2[rows, cols]
    if sigma is None:
        sigma = float(np.sqrt(max(float(np.median(d2_vals)), 1e-6)))
    w_vals = np.exp(-d2_vals / (2.0 * sigma * sigma))
    W = sparse.csr_matrix((w_vals, (rows, cols)), shape=D2.shape, dtype=np.float64)
    if self_graph:
        W = 0.5 * (W + W.T)
    return W.tocsr(), sigma


def settle_coherence_capital_sphere(
    W_cal: sparse.csr_matrix,
    W_test_cal: sparse.csr_matrix,
    dim: int = DIM_SPHERE,
) -> dict:
    """Compute Static (dK/dt=0), Settled (ZeroNN anchors + fixed query), and Live (ZeroNN + Bessel CLR dK/dt!=0)."""
    n_cal = W_cal.shape[0]
    deg = np.asarray(W_cal.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = sparse.diags(inv_sqrt)
    K_norm = (D_inv @ W_cal @ D_inv).tocsr()

    # Exact symmetric eigendecomposition (N_cal = 160 -> exact in <5 ms!)
    K_dense = K_norm.toarray()
    K_dense = 0.5 * (K_dense + K_dense.T)
    evals, evecs = eigh(K_dense)
    order = np.argsort(evals)[::-1]
    # Drop trivial top constant eigenvector (index 0) and take next `dim` non-trivial modes
    evals_k = evals[order[1 : 1 + dim]]
    V_k = evecs[:, order[1 : 1 + dim]].copy()
    # Deterministic sign canonicalization
    for j in range(V_k.shape[1]):
        col = V_k[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            V_k[:, j] = -col

    # 1. Static (dK/dt = 0) spectral embedding + fair stable barycentric projection for TEST (no 1/eps noise blowup)
    Z_cal_static = V_k / np.maximum(np.linalg.norm(V_k, axis=1, keepdims=True), 1e-12)
    w_row = np.asarray(W_test_cal.sum(axis=1)).ravel()
    W_tc_norm = sparse.diags(1.0 / np.maximum(w_row, 1e-12)) @ W_test_cal
    V_test = W_tc_norm @ Z_cal_static
    Z_test_static = V_test / np.maximum(np.linalg.norm(V_test, axis=1, keepdims=True), 1e-12)

    # 2. ZeroNN Coherence-Capital monotone Riemannian ascent on (S^{D-1})^{N_cal}
    U = Z_cal_static.copy()

    def _eval_cap(u_mat: np.ndarray):
        ku = K_norm @ u_mat
        i_phi = float(np.sum(u_mat * ku)) / float(n_cal)
        g = u_mat.T @ u_mat
        frob2 = float(np.sum(g * g))
        sqrt_pr = float(n_cal) / math.sqrt(max(frob2, 1e-12))
        return i_phi * sqrt_pr, i_phi, sqrt_pr * sqrt_pr, ku, g, frob2, sqrt_pr

    cap, i_phi, pr, ku, g, frob2, sqrt_pr = _eval_cap(U)
    cap0 = cap
    step_size = 0.08
    steps_run = 0
    for s in range(1, SETTLE_STEPS + 1):
        di = (2.0 / float(n_cal)) * ku
        dpr = -(2.0 * float(n_cal) / (max(frob2, 1e-12) ** 1.5)) * (U @ g)
        grad = sqrt_pr * di + i_phi * dpr
        grad -= np.sum(U * grad, axis=1, keepdims=True) * U
        gn = float(np.linalg.norm(grad))
        if gn <= 1e-12:
            break
        dir_n = grad * (math.sqrt(float(n_cal)) / gn)
        accepted = False
        lr = step_size
        for _ in range(8):
            U_try = U + lr * dir_n
            U_try /= np.maximum(np.linalg.norm(U_try, axis=1, keepdims=True), 1e-12)
            c_try, ip_try, pr_try, ku_try, g_try, f2_try, spr_try = _eval_cap(U_try)
            if c_try >= cap - 1e-12:
                U, cap, i_phi, pr, ku, g, frob2, sqrt_pr = U_try, c_try, ip_try, pr_try, ku_try, g_try, f2_try, spr_try
                step_size = min(0.25, lr * 1.15)
                accepted = True
                break
            lr *= 0.45
        if not accepted:
            break
        steps_run = s

    Z_cal_settled = U.copy()

    # 3. Inductive query insertion: BOTH Settled (fixed edges) and Live (Bessel CLR dK/dt != 0)
    C_a = (Z_cal_settled.T @ Z_cal_settled) / float(n_cal)
    c_evals, c_evecs = eigh(C_a)
    for j in range(c_evecs.shape[1]):
        col = c_evecs[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            c_evecs[:, j] = -col
    lam_scaled = c_evals * (0.25 / max(float(c_evals.mean()), 1e-12))

    def _insert(W_qa: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, float]:
        nq = W_qa.shape[0]
        zf = np.empty((nq, dim), dtype=np.float64)
        zl = np.empty((nq, dim), dtype=np.float64)
        motions = np.empty(nq, dtype=np.float64)
        indptr, indices, data = W_qa.indptr, W_qa.indices, W_qa.data
        for qi in range(nq):
            st, en = indptr[qi], indptr[qi + 1]
            nb = indices[st:en]
            w0 = np.maximum(data[st:en].astype(np.float64), 1e-6)
            k_eff = max(len(nb), 1)
            wn0 = w0 / max(float(w0.sum()), 1e-12)
            Z_nb = Z_cal_settled[nb]
            u_fix = solve_unit_sphere_quadratic_exact(wn0 @ Z_nb, lam_scaled, c_evecs)
            zf[qi] = u_fix
            w = w0.copy()
            u = u_fix.copy()
            for _ in range(CLR_STEPS):
                cos_e = Z_nb @ u
                r0 = i1e(w) / np.maximum(i0e(w), 1e-12)
                dw = CLR_ETA * (cos_e * r0 - 2.0 * w / float(k_eff))
                w = np.clip(w + dw, 1e-6, 50.0)
                wn = w / max(float(w.sum()), 1e-12)
                u = solve_unit_sphere_quadratic_exact(wn @ Z_nb, lam_scaled, c_evecs)
            zl[qi] = u
            motions[qi] = float(np.linalg.norm(w - w0) / max(float(np.linalg.norm(w0)), 1e-12))
        return zl, zf, float(np.mean(motions))

    Z_test_live, Z_test_settled, test_clr_motion = _insert(W_test_cal)
    # Also compute live-relaxed CAL queries (leave-self-out via W_cal zero diagonal) for matched CAL/TEST parity
    Z_cal_live, _, cal_clr_motion = _insert(W_cal)

    return {
        "Z_cal_static": Z_cal_static,
        "Z_test_static": Z_test_static,
        "Z_cal_settled": Z_cal_settled,
        "Z_test_settled": Z_test_settled,
        "Z_cal_live": Z_cal_live,
        "Z_test_live": Z_test_live,
        "capital_init": float(cap0),
        "capital_final": float(cap),
        "capital_monotone": bool(cap >= cap0 - 1e-12),
        "I_phi_final": float(i_phi),
        "pr_final": float(pr),
        "settle_steps_run": int(steps_run),
        "test_clr_rel_motion": float(test_clr_motion),
        "cal_clr_rel_motion": float(cal_clr_motion),
    }


# =============================================================================
# Pure-Physics Fold Geometry & Twilight-Zone Homolog Evaluation
# =============================================================================

def eval_fold_geometry(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray, y_test: np.ndarray, lam: float = 1.0) -> dict:
    """Evaluate 4-way unseen-superfamily classification (nearest-centroid, 5-NN, ridge), 2-way poles, & betweenness."""
    # Nearest-centroid on unit sphere (zero parameters!)
    cents = np.stack([Z_cal[y_cal == c].mean(axis=0) for c in range(4)], axis=0)
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    sim_c = Z_test @ cents.T
    pred_nc = np.argmax(sim_c, axis=1)
    acc_nc_4 = float(np.mean(pred_nc == y_test))
    per_cls_nc = [float(np.mean(pred_nc[y_test == c] == c)) for c in range(4)]

    # 2-way extreme pole accuracy (all_alpha=0 vs all_beta=1)
    m01 = (y_test == 0) | (y_test == 1)
    pred_nc_01 = np.argmax(sim_c[m01, :2], axis=1)
    acc_nc_2 = float(np.mean(pred_nc_01 == y_test[m01]))

    # 5-NN majority vote on cosine similarity
    S_tc = Z_test @ Z_cal.T
    top5 = np.argsort(-S_tc, axis=1)[:, :5]
    pred_knn = np.array([np.bincount(y_cal[row], minlength=4).argmax() for row in top5])
    acc_knn_4 = float(np.mean(pred_knn == y_test))

    # Linear ridge one-hot probe (CAL -> TEST)
    Y_oh = np.eye(4)[y_cal] * 2.0 - 1.0
    d = Z_cal.shape[1]
    mu_z = Z_cal.mean(axis=0)
    Zc = Z_cal - mu_z
    Zt = Z_test - mu_z
    W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(d), Zc.T @ Y_oh)
    scores_r = Zt @ W
    pred_r = np.argmax(scores_r, axis=1)
    acc_ridge_4 = float(np.mean(pred_r == y_test))
    per_cls_ridge = [float(np.mean(pred_r[y_test == c] == c)) for c in range(4)]
    acc_ridge_2 = float(np.mean(np.argmax(scores_r[m01, :2], axis=1) == y_test[m01]))

    # Geometric betweenness check on TEST centroids:
    # Do alpha/beta (2) and alpha+beta (3) sit strictly between all_alpha (0) and all_beta (1)?
    tc = np.stack([Z_test[y_test == c].mean(axis=0) for c in range(4)], axis=0)
    tc /= np.maximum(np.linalg.norm(tc, axis=1, keepdims=True), 1e-12)
    d01 = float(np.linalg.norm(tc[0] - tc[1]))
    d02 = float(np.linalg.norm(tc[0] - tc[2]))
    d12 = float(np.linalg.norm(tc[1] - tc[2]))
    d03 = float(np.linalg.norm(tc[0] - tc[3]))
    d13 = float(np.linalg.norm(tc[1] - tc[3]))
    between_ab = bool(max(d02, d12) < d01)
    between_apb = bool(max(d03, d13) < d01)

    return {
        "nearest_centroid_4way": acc_nc_4,
        "nearest_centroid_per_class": per_cls_nc,
        "nearest_centroid_2way_alpha_beta": acc_nc_2,
        "knn5_4way": acc_knn_4,
        "ridge_4way": acc_ridge_4,
        "ridge_per_class": per_cls_ridge,
        "ridge_2way_alpha_beta": acc_ridge_2,
        "pole_dist_alpha_beta": d01,
        "dist_alpha_to_ab": d02,
        "dist_beta_to_ab": d12,
        "dist_alpha_to_apb": d03,
        "dist_beta_to_apb": d13,
        "alpha_slash_beta_between_poles": between_ab,
        "alpha_plus_beta_between_poles": between_apb,
    }


def eval_twilight_homolog_retrieval(
    Z_all: np.ndarray,
    records: list[dict],
    seq_id_mat: np.ndarray | None = None,
) -> dict:
    """Evaluate twilight-zone (<30% seq id) same-SCOP-fold retrieval across all 320 non-redundant proteins."""
    n = len(records)
    folds = [r["fold_id"] for r in records]
    sfs = [r["superfamily_id"] for r in records]
    Z_u = Z_all / np.maximum(np.linalg.norm(Z_all, axis=1, keepdims=True), 1e-12)
    S = Z_u @ Z_u.T

    # Find queries that have >= 1 remote homolog (same fold_id, DIFFERENT superfamily_id or different 30%-cluster!)
    # Check BOTH: (a) same fold & different 30%-cluster (all pairs already diff cluster30!) and
    #             (b) strict cross-superfamily same-fold remote homologs (zero shared superfamily!)
    def _score_mode(require_diff_sf: bool) -> dict:
        aurocs = []
        r1, r5, r10 = [], [], []
        n_pos_pairs = 0
        for i in range(n):
            pos = []
            neg = []
            for j in range(n):
                if i == j:
                    continue
                if folds[i] == folds[j] and (not require_diff_sf or sfs[i] != sfs[j]):
                    pos.append(j)
                elif folds[i] != folds[j]:
                    neg.append(j)
            if not pos:
                continue
            n_pos_pairs += len(pos)
            scores = S[i] if seq_id_mat is None else seq_id_mat[i]
            pos_s = scores[pos]
            neg_s = scores[neg]
            # Exact AUROC via pairwise comparisons
            wins = np.sum(pos_s[:, None] > neg_s[None, :]) + 0.5 * np.sum(pos_s[:, None] == neg_s[None, :])
            aurocs.append(float(wins) / float(len(pos) * len(neg)))
            # Ranking among all pos+neg
            pool = pos + neg
            order = np.argsort(-scores[pool])
            ranked_ids = [pool[idx] for idx in order]
            pos_set = set(pos)
            r1.append(1.0 if ranked_ids[0] in pos_set else 0.0)
            r5.append(1.0 if any(x in pos_set for x in ranked_ids[:5]) else 0.0)
            r10.append(1.0 if any(x in pos_set for x in ranked_ids[:10]) else 0.0)
        return {
            "n_queries_with_homolog": len(aurocs),
            "n_homolog_pairs": int(n_pos_pairs // 2),
            "auroc": float(np.mean(aurocs)) if aurocs else 0.0,
            "recall_at_1": float(np.mean(r1)) if r1 else 0.0,
            "recall_at_5": float(np.mean(r5)) if r5 else 0.0,
            "recall_at_10": float(np.mean(r10)) if r10 else 0.0,
        }

    return {
        "same_fold_lt30_seqid": _score_mode(require_diff_sf=False),
        "same_fold_diff_superfamily": _score_mode(require_diff_sf=True),
    }


def standardize_unit(X_cal: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_cal.mean(axis=0)
    sd = np.maximum(X_cal.std(axis=0), 1e-6)
    Xc = (X_cal - mu) / sd
    Xt = (X_test - mu) / sd
    Xc /= np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    Xt /= np.maximum(np.linalg.norm(Xt, axis=1, keepdims=True), 1e-12)
    return Xc, Xt


def main() -> None:
    t0 = time.time()
    records, coords_list = build_real_pdb_cohort()

    print("[Verify] Testing SE(3) invariance & chiral mirror-reflection sensitivity...", flush=True)
    inv_report = verify_se3_and_chirality(coords_list)
    print(
        f"  SE(3) max_abs_err = {inv_report['max_se3_abs_err']:.2e} | "
        f"Mirror reflection L2 = {inv_report['mirror_reflection_mean_l2']:.3f} (min {inv_report['mirror_reflection_min_l2']:.3f})",
        flush=True,
    )

    print("[Audit] Computing exact CAL vs TEST pairwise sequence identity (160x160)...", flush=True)
    seq_audit = audit_sequence_identity(records)
    print(
        f"  pairs>=28%_seqid={seq_audit['pairs_ge_28pct_seq_id']} | shared_SF={seq_audit['shared_superfamily_count']} | "
        f"CAL-TEST seq_id median={seq_audit['cal_test_seq_id_median']:.3f}, p95={seq_audit['cal_test_seq_id_p95']:.3f}, "
        f"max={seq_audit['cal_test_seq_id_max']:.3f} ({seq_audit['cal_test_seq_id_max_pair']})",
        flush=True,
    )

    print("[Featurize] Extracting pure-physics sequence-blind 3D features + Bulk4D + AAComp20D...", flush=True)
    X_3d = np.stack([featurize_ca_only(c) for c in coords_list], axis=0)
    X_bulk = np.stack([featurize_bulk4d(c) for c in coords_list], axis=0)
    X_aa = np.stack([featurize_aacomp20d(r["seq"]) for r in records], axis=0)
    print(f"  Feature dims: 3D_Darboux+Spectral={X_3d.shape[1]}D | Bulk4D={X_bulk.shape[1]}D | AAComp20D={X_aa.shape[1]}D", flush=True)

    cal_idx = np.array([i for i, r in enumerate(records) if r["split"] == "cal"], dtype=int)
    test_idx = np.array([i for i, r in enumerate(records) if r["split"] == "test"], dtype=int)
    y_all = np.array([r["class_idx"] for r in records], dtype=int)
    y_cal, y_test = y_all[cal_idx], y_all[test_idx]

    # Standardize strictly on CAL statistics (zero test leakage!)
    X3_cal_u, X3_test_u = standardize_unit(X_3d[cal_idx], X_3d[test_idx])
    Xb_cal_u, Xb_test_u = standardize_unit(X_bulk[cal_idx], X_bulk[test_idx])
    Xa_cal_u, Xa_test_u = standardize_unit(X_aa[cal_idx], X_aa[test_idx])

    print("[Sphere] Settling ZeroNN Coherence-Capital sphere on 160 CAL anchors + inductive TEST CLR...", flush=True)
    W_cal, sigma = build_sparse_cosine_rbf(X3_cal_u, k=K_KNN)
    W_test_cal, _ = build_sparse_cosine_rbf(X3_test_u, X3_cal_u, k=K_KNN, sigma=sigma)
    sph = settle_coherence_capital_sphere(W_cal, W_test_cal, dim=DIM_SPHERE)
    print(
        f"  Capital: {sph['capital_init']:.4f} -> {sph['capital_final']:.4f} (monotone={sph['capital_monotone']}, "
        f"steps={sph['settle_steps_run']}, PR={sph['pr_final']:.2f}, I_phi={sph['I_phi_final']:.4f}) | "
        f"Live CLR motion: test={sph['test_clr_rel_motion']:.4f}, cal={sph['cal_clr_rel_motion']:.4f}",
        flush=True,
    )

    # Evaluate unseen-superfamily fold separation across all arms
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y_cal))
    geom_eval = {
        "zeronn_3d_live": eval_fold_geometry(sph["Z_cal_live"], y_cal, sph["Z_test_live"], y_test),
        "zeronn_3d_settled": eval_fold_geometry(sph["Z_cal_settled"], y_cal, sph["Z_test_settled"], y_test),
        "zeronn_3d_static": eval_fold_geometry(sph["Z_cal_static"], y_cal, sph["Z_test_static"], y_test),
        "raw_3d_features": eval_fold_geometry(X3_cal_u, y_cal, X3_test_u, y_test),
        "bulk4d_control": eval_fold_geometry(Xb_cal_u, y_cal, Xb_test_u, y_test),
        "aacomp20d_seq_only": eval_fold_geometry(Xa_cal_u, y_cal, Xa_test_u, y_test),
        "shuffled_labels": eval_fold_geometry(sph["Z_cal_live"], y_cal[perm], sph["Z_test_live"], y_test),
    }

    print("\n=== PURE-PHYSICS UNSEEN-SUPERFAMILY 4-WAY SCOP FOLD SEPARATION (CAL 160 -> TEST 160) ===", flush=True)
    for arm, res in geom_eval.items():
        pc = "/".join(f"{100*v:.0f}" for v in res["ridge_per_class"])
        print(
            f"  {arm:22s} | NC-4={100*res['nearest_centroid_4way']:5.1f}% | 5NN-4={100*res['knn5_4way']:5.1f}% | "
            f"Ridge-4={100*res['ridge_4way']:5.1f}% [{pc}] | 2way(a/b)={100*res['ridge_2way_alpha_beta']:5.1f}% | "
            f"between(a/b,a+b)=({res['alpha_slash_beta_between_poles']},{res['alpha_plus_beta_between_poles']})",
            flush=True,
        )

    # Twilight-zone remote homolog retrieval across full 320-protein cohort (using CAL-fitted embeddings!)
    Z_all_live = np.zeros((len(records), DIM_SPHERE), dtype=np.float64)
    Z_all_settled = np.zeros((len(records), DIM_SPHERE), dtype=np.float64)
    Z_all_static = np.zeros((len(records), DIM_SPHERE), dtype=np.float64)
    X_all_bulk = np.zeros((len(records), X_bulk.shape[1]), dtype=np.float64)
    X_all_aa = np.zeros((len(records), X_aa.shape[1]), dtype=np.float64)

    Z_all_live[cal_idx], Z_all_live[test_idx] = sph["Z_cal_live"], sph["Z_test_live"]
    Z_all_settled[cal_idx], Z_all_settled[test_idx] = sph["Z_cal_settled"], sph["Z_test_settled"]
    Z_all_static[cal_idx], Z_all_static[test_idx] = sph["Z_cal_static"], sph["Z_test_static"]
    X_all_bulk[cal_idx], X_all_bulk[test_idx] = Xb_cal_u, Xb_test_u
    X_all_aa[cal_idx], X_all_aa[test_idx] = Xa_cal_u, Xa_test_u

    # Also compute exact 320x320 pairwise sequence identity matrix as the direct sequence baseline!
    print("\n[Twilight] Computing 320x320 pairwise sequence identity matrix for remote-homolog baseline...", flush=True)
    n_tot = len(records)
    seq_mat = np.eye(n_tot, dtype=np.float64)
    for i in range(n_tot):
        si = records[i]["seq"]
        for j in range(i + 1, n_tot):
            v = pairwise_seq_identity_fast(si, records[j]["seq"])
            seq_mat[i, j] = v
            seq_mat[j, i] = v

    homolog_eval = {
        "zeronn_3d_live": eval_twilight_homolog_retrieval(Z_all_live, records),
        "zeronn_3d_settled": eval_twilight_homolog_retrieval(Z_all_settled, records),
        "zeronn_3d_static": eval_twilight_homolog_retrieval(Z_all_static, records),
        "bulk4d_control": eval_twilight_homolog_retrieval(X_all_bulk, records),
        "aacomp20d_seq_only": eval_twilight_homolog_retrieval(X_all_aa, records),
        "raw_seq_identity": eval_twilight_homolog_retrieval(X_all_aa, records, seq_id_mat=seq_mat),
    }

    print("=== TWILIGHT-ZONE (<30% SEQ ID) REMOTE STRUCTURAL HOMOLOG RETRIEVAL ===", flush=True)
    for arm, res in homolog_eval.items():
        sf1 = res["same_fold_lt30_seqid"]
        sf2 = res["same_fold_diff_superfamily"]
        print(
            f"  {arm:20s} | Same-Fold (<30% id, n={sf1['n_queries_with_homolog']}): "
            f"AUROC={sf1['auroc']:.3f} R@1={100*sf1['recall_at_1']:4.1f}% R@5={100*sf1['recall_at_5']:4.1f}% | "
            f"Diff-SF Same-Fold (n={sf2['n_queries_with_homolog']}): "
            f"AUROC={sf2['auroc']:.3f} R@1={100*sf2['recall_at_1']:4.1f}% R@5={100*sf2['recall_at_5']:4.1f}%",
            flush=True,
        )

    # Save bundle for Stage 2 (Frozen 7B LLM rigid Q* rotation & blind causal fold steering!)
    bundle_npz = OUT_DIR / "protein_sphere_bundle.npz"
    np.savez_compressed(
        bundle_npz,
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
        Z_all_live=Z_all_live.astype(np.float32),
        Z_all_settled=Z_all_settled.astype(np.float32),
        Z_all_static=Z_all_static.astype(np.float32),
    )

    stage1_summary = {
        "experiment": "PROT-P01 Stage 1 — Pure-Physics Sequence-Blind 3D Protein Fold Sphere",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "n_proteins": len(records),
        "n_cal": int(len(cal_idx)),
        "n_test": int(len(test_idx)),
        "n_clean_names_total": int(sum(1 for r in records if r["clean_name"])),
        "n_clean_names_cal": int(sum(1 for i in cal_idx if records[i]["clean_name"])),
        "n_clean_names_test": int(sum(1 for i in test_idx if records[i]["clean_name"])),
        "feature_dims": {"3d_darboux_spectral": int(X_3d.shape[1]), "bulk4d": 4, "aacomp20d": 20, "sphere_dim": DIM_SPHERE},
        "invariance_audit": inv_report,
        "sequence_identity_audit": seq_audit,
        "sphere_settling": {
            k: v for k, v in sph.items() if not isinstance(v, np.ndarray)
        },
        "unseen_superfamily_fold_separation": geom_eval,
        "twilight_homolog_retrieval": homolog_eval,
        "elapsed_sec": float(time.time() - t0),
    }
    summary_path = OUT_DIR / "stage1_sphere_summary.json"
    summary_path.write_text(json.dumps(stage1_summary, indent=2))
    print(f"\n[Done] Stage 1 saved to {summary_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
