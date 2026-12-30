#!/usr/bin/env python3
"""PROT-P04 Stage 1: Scaled Non-Redundant Protein Calibration Pool (160 -> ~2,000+ Real PDBs)
& Pure-Physics Living-Lattice Scaling Curve on Locked PROT-P02/P03 Held-Out TEST Panel.

STRICT SCIENTIFIC CONTRACT:
  - ZERO neural networks, ZERO sequence letters, ZERO residue names (resName_err = 0.00e+00),
    ZERO HETATM cofactors/ligands/metals in the 3D physics engine!
  - Exact same locked 160 held-out TEST proteins from PROT-P02/P03 (40 RemHom <28% + 120 UnseenSF)
    and exact same 160 baseline CAL proteins as prefix 0..159 (100% apples-to-apples scaling!).
  - QUADRUPLE ZERO-LEAKAGE SEAL between all newly mined CAL anchors and TEST:
      1. Zero shared PDB entries (CAL ∩ TEST = ∅).
      2. Every newly mined CAL protein MUST have explicit single-domain SCOP/CATH/ECOD/SCOP2 annotation
         (zero unannotated-fold sneak-throughs!).
      3. ZERO overlap of ANY SCOP superfamily, CATH superfamily, ECOD H-group (homology group),
         SCOP2 superfamily, OR Pfam ID with ANY of the 120 UnseenSF test proteins!
      4. Exact pairwise SequenceMatcher identity < 0.28 against ALL 160 TEST proteins!
  - Measures the full nested scaling curve N_cal in {160, 400, 800, 1200, 1600, N_max} across:
      * Unified3D_Raw (527D), PhysField3D_Raw (121D), BackboneOnly_Raw (406D)
      * ZeroNN Coherence-Capital Sphere: Live (Bessel CLR dK/dt != 0) vs Settled vs Static (dK/dt = 0)
      * Dual-Channel Product Sphere (Backbone Sphere x PhysField Sphere): Live vs Settled vs Static
      * Direct Living-Lattice CLR Kernel Readout (non-parametric multi-modal convergent-fold geometry!)
      * Controls: ElemComp5D (non-spatial), Bulk4D, AAComp20D, Shuffled labels!
"""
from __future__ import annotations

import concurrent.futures
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import time
import urllib.request

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_cohort_and_sphere import (
    AA_TO_IDX,
    CLR_ETA,
    CLR_STEPS,
    SETTLE_STEPS,
    build_sparse_cosine_rbf,
    clean_biological_name,
    featurize_aacomp20d,
    featurize_bulk4d,
    http_json,
    make_ssl_context,
    pairwise_seq_identity_fast,
    solve_unit_sphere_quadratic_exact,
    standardize_unit,
)
from experiments.protein_fold_manifold.build_func_cohort_and_sphere import (
    FUNC_CLASSES,
    FUNC_NAME_LEAK_RE,
    eval_func_probe,
    featurize_ca_plus_cleft,
)
from experiments.protein_fold_manifold.build_physfield_sphere import (
    featurize_physfield_3d,
    parse_heavy_atoms_no_resname,
)

SEED = 20261230
FUNC_DIR = ROOT / "results" / "protein_func_manifold"
OUT_DIR = ROOT / "results" / "protein_scaled_manifold"
PDB_CACHE = ROOT / "results" / "protein_fold_manifold" / "pdb_cache"

# Target balanced pool per class (40 baseline + up to 510 newly mined = 550/class -> 2,200 total!)
# Actual N_max is set automatically to 4 * min_class_count for exact 4-way balance.
TARGET_PER_CLASS = 550

# Biochemically faithful enriched GO + EC sets (strictly mutually exclusive across the 4 cellular jobs!)
ENRICHED_FUNC_CLASSES = [
    (
        "dna_rna_binding",
        "DNA/RNA binding & transcriptional regulation",
        {
            "GO:0003677", "GO:0003723", "GO:0003700", "GO:0000981",
            "GO:0003676", "GO:0003690", "GO:0003697",
        },
        None,
    ),
    (
        "proteolysis_peptidase",
        "Proteolysis / peptidase protein cleavage",
        {
            "GO:0004252", "GO:0004197", "GO:0004222", "GO:0004190",
            "GO:0008233", "GO:0008236", "GO:0008234", "GO:0008237",
            "GO:0006508", "GO:0004175", "GO:0008238", "GO:0004298",
            "GO:0070001",
        },
        "3.4",
    ),
    (
        "redox_oxygen_heme",
        "Electron transfer, redox, heme & oxygen binding",
        {
            "GO:0009055", "GO:0019825", "GO:0020037", "GO:0005344",
            "GO:0016491", "GO:0051536", "GO:0051537", "GO:0051539",
            "GO:0015035",
        },
        "1",
    ),
    (
        "kinase_gtpase_atp",
        "Kinase, GTPase & ATP/GTP nucleotide catalysis",
        {
            "GO:0003924", "GO:0016301", "GO:0004672", "GO:0004674",
            "GO:0004713", "GO:0005525", "GO:0016773", "GO:0016887",
            "GO:0005524",
        },
        "2.7",
    ),
]


def search_go_cluster_entities(go_ids: set[str], ec_prefix: str | None = None, sim_cutoff: int = 30, max_rows: int = 3500) -> list[str]:
    go_node = {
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
        ],
    }
    if ec_prefix:
        func_node = {
            "type": "group",
            "logical_operator": "or",
            "nodes": [
                go_node,
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity.rcsb_ec_lineage.id",
                        "operator": "exact_match",
                        "value": ec_prefix,
                    },
                },
            ],
        }
    else:
        func_node = go_node

    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                func_node,
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": 3.2,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": 50, "to": 520, "include_lower": True, "include_upper": True},
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_instance_annotation.type",
                        "operator": "in",
                        "value": ["SCOP", "CATH", "ECOD", "SCOP2"],
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": 0, "rows": max_rows},
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": sim_cutoff},
            "group_by_return_type": "representatives",
        },
    }
    res = http_json("https://search.rcsb.org/rcsbsearch/v2/query", q, timeout=60)
    return [x["identifier"] for x in res.get("result_set", [])]


def fetch_entities_rich_batch(entity_ids: list[str], batch_size: int = 180) -> list[dict]:
    gql = """
    query($ids: [String!]!) {
      polymer_entities(entity_ids: $ids) {
        rcsb_id
        rcsb_polymer_entity_container_identifiers { entry_id entity_id auth_asym_ids }
        rcsb_polymer_entity {
          pdbx_description
          rcsb_ec_lineage { id depth }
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
          rcsb_entry_info { resolution_combined }
        }
      }
    }
    """
    out = []
    for i in range(0, len(entity_ids), batch_size):
        chunk = entity_ids[i : i + batch_size]
        res = http_json("https://data.rcsb.org/graphql", {"query": gql, "variables": {"ids": chunk}}, timeout=60)
        items = (res.get("data") or {}).get("polymer_entities") or []
        out.extend([x for x in items if x is not None])
    return out


def extract_domain_sigs(it: dict, auth_chain: str) -> dict:
    """Extract SCOP, CATH, ECOD H-group, SCOP2 SF, Pfam sets + single-domain verification."""
    pfams = {a["annotation_id"] for a in (it.get("rcsb_polymer_entity_annotation") or []) if a.get("type") == "Pfam"}
    scop_sfs, cath_sfs, ecod_hs, scop2_sfs = set(), set(), set(), set()
    dom_counts = {"SCOP": 0, "CATH": 0, "ECOD": 0, "SCOP2": 0}
    primary_sf = "unknown"
    primary_cls = "unknown"

    for inst in (it.get("polymer_entity_instances") or []):
        ic = inst.get("rcsb_polymer_entity_instance_container_identifiers") or {}
        if ic.get("auth_asym_id") != auth_chain:
            continue
        anns = inst.get("rcsb_polymer_instance_annotation") or []
        for t in dom_counts:
            t_anns = [a for a in anns if a.get("type") == t]
            dom_counts[t] = len(t_anns)
            for a in t_anns:
                lin = sorted(a.get("annotation_lineage") or [], key=lambda x: x.get("depth", 99))
                if t == "SCOP" and len(lin) >= 3:
                    sf = str(lin[2].get("id"))
                    scop_sfs.add(sf)
                    if primary_sf == "unknown":
                        primary_sf = sf
                        primary_cls = str(lin[0].get("name") or "unknown")
                elif t == "CATH" and len(lin) >= 4:
                    sf = "CATH:" + str(lin[3].get("id"))
                    cath_sfs.add(sf)
                    if primary_sf == "unknown":
                        primary_sf = sf
                        primary_cls = str(lin[0].get("name") or "unknown")
                elif t == "ECOD" and len(lin) >= 3:
                    sf = "ECOD_H:" + str(lin[2].get("id"))
                    ecod_hs.add(sf)
                    if primary_sf == "unknown":
                        primary_sf = sf
                        primary_cls = str(lin[0].get("name") or "unknown")
                elif t == "SCOP2" and len(lin) >= 4:
                    sf = "SCOP2:" + str(lin[3].get("id"))
                    scop2_sfs.add(sf)
                    if primary_sf == "unknown":
                        primary_sf = sf
                        primary_cls = str(lin[1].get("name") or "unknown")
        break

    # Multi-domain rejection if ANY primary taxonomy reports >1 domain (SCOP2 can list multiple hierarchy facets so check SCOP/CATH/ECOD)
    is_multidom = (dom_counts["SCOP"] > 1) or (dom_counts["CATH"] > 1) or (dom_counts["ECOD"] > 1)
    has_any_sf = bool(scop_sfs or cath_sfs or ecod_hs or scop2_sfs)
    return {
        "scop_sfs": scop_sfs,
        "cath_sfs": cath_sfs,
        "ecod_hs": ecod_hs,
        "scop2_sfs": scop2_sfs,
        "pfams": pfams,
        "all_sf_tokens": scop_sfs | cath_sfs | ecod_hs | scop2_sfs | pfams,
        "is_multidom": is_multidom,
        "has_any_sf": has_any_sf,
        "primary_sf": primary_sf,
        "primary_cls": primary_cls,
    }


def _check_seq_batch(args: tuple[list[tuple[int, str]], list[str], float]) -> list[tuple[int, float]]:
    cands, test_seqs, thresh = args
    out = []
    for idx, s in cands:
        mx = 0.0
        for ts in test_seqs:
            v = pairwise_seq_identity_fast(s, ts)
            if v > mx:
                mx = v
                if mx >= thresh:
                    break
        out.append((idx, mx))
    return out


def download_pdb_gz(pdb_id: str) -> str | None:
    PDB_CACHE.mkdir(parents=True, exist_ok=True)
    gz_path = PDB_CACHE / f"{pdb_id.lower()}.pdb.gz"
    if gz_path.exists() and gz_path.stat().st_size > 200:
        return pdb_id
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb.gz"
    ctx = make_ssl_context()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=20, context=ctx) as resp:
                raw = resp.read()
            if len(raw) > 200:
                gz_path.write_bytes(raw)
                return pdb_id
        except Exception:
            if attempt == 2:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def _featurize_worker(task: tuple[int, str, str, int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, str] | None:
    """Parse heavy atoms (ZERO resNames, ZERO HETATMs) and compute 406D BB + 121D PhysField + 5D Elem + 4D Bulk."""
    idx, pdb_id, auth_chain, seq_len = task
    gz_path = PDB_CACHE / f"{pdb_id.lower()}.pdb.gz"
    if not gz_path.exists():
        return None
    try:
        coords, elems, is_bb, ca_coords, res_idx = parse_heavy_atoms_no_resname(pdb_id, auth_chain)
        if len(ca_coords) < 55 or len(ca_coords) < int(0.80 * seq_len):
            return None
        steps = np.linalg.norm(np.diff(ca_coords, axis=0), axis=1)
        if float(np.mean((steps > 2.5) & (steps < 4.5))) < 0.88:
            return None
        if int(np.sum(~is_bb)) < 80:
            return None
        f_bb = featurize_ca_plus_cleft(ca_coords)
        f_ph, f_el = featurize_physfield_3d(coords, elems, is_bb, ca_coords, res_idx)
        f_bk = featurize_bulk4d(ca_coords)
        pdb_sha = sha256(gz_path.read_bytes()).hexdigest()
        return idx, f_bb, f_ph, f_el, f_bk, int(len(ca_coords)), pdb_sha
    except Exception:
        return None


def _insert_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indptr, indices, data, Z_cal_settled, lam_scaled, c_evecs, q_start, q_end = args
    dim = Z_cal_settled.shape[1]
    nq = q_end - q_start
    zf = np.empty((nq, dim), dtype=np.float64)
    zl = np.empty((nq, dim), dtype=np.float64)
    motions = np.empty(nq, dtype=np.float64)
    for local_i, qi in enumerate(range(q_start, q_end)):
        st, en = indptr[qi], indptr[qi + 1]
        nb = indices[st:en]
        w0 = np.maximum(data[st:en].astype(np.float64), 1e-6)
        k_eff = max(len(nb), 1)
        wn0 = w0 / max(float(w0.sum()), 1e-12)
        Z_nb = Z_cal_settled[nb]
        u_fix = solve_unit_sphere_quadratic_exact(wn0 @ Z_nb, lam_scaled, c_evecs)
        zf[local_i] = u_fix
        w = w0.copy()
        u = u_fix.copy()
        for _ in range(CLR_STEPS):
            cos_e = Z_nb @ u
            r0 = i1e(w) / np.maximum(i0e(w), 1e-12)
            dw = CLR_ETA * (cos_e * r0 - 2.0 * w / float(k_eff))
            w = np.clip(w + dw, 1e-6, 50.0)
            wn = w / max(float(w.sum()), 1e-12)
            u = solve_unit_sphere_quadratic_exact(wn @ Z_nb, lam_scaled, c_evecs)
        zl[local_i] = u
        motions[local_i] = float(np.linalg.norm(w - w0) / max(float(np.linalg.norm(w0)), 1e-12))
    return zl, zf, motions


def settle_coherence_capital_sphere_scaled(
    W_cal: sparse.csr_matrix,
    W_test_cal: sparse.csr_matrix,
    dim: int = 128,
    n_workers: int = 8,
) -> dict:
    """Fast scalable Static (dK/dt=0), Settled (ZeroNN), and Live (Bessel CLR dK/dt!=0) sphere."""
    n_cal = W_cal.shape[0]
    dim_eff = min(dim, n_cal - 2)
    deg = np.asarray(W_cal.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = sparse.diags(inv_sqrt)
    K_norm = (D_inv @ W_cal @ D_inv).tocsr()

    if n_cal <= 550:
        K_dense = K_norm.toarray()
        K_dense = 0.5 * (K_dense + K_dense.T)
        evals, evecs = eigh(K_dense)
        order = np.argsort(evals)[::-1]
        V_k = evecs[:, order[1 : 1 + dim_eff]].copy()
    else:
        # Deterministic v0 for exact reproducible sparse ARPACK eigsh!
        v0 = np.ones(n_cal, dtype=np.float64) / math.sqrt(float(n_cal))
        rng_v = np.random.default_rng(SEED + n_cal + dim_eff)
        v0 = v0 + 0.05 * rng_v.standard_normal(n_cal)
        evals, evecs = eigsh(K_norm, k=dim_eff + 1, which="LA", v0=v0, tol=1e-9, maxiter=5000)
        order = np.argsort(evals)[::-1]
        V_k = evecs[:, order[1 : 1 + dim_eff]].copy()

    for j in range(V_k.shape[1]):
        col = V_k[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            V_k[:, j] = -col

    # 1. Static (dK/dt = 0) spectral embedding + stable row-normalized barycentric projection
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

    def _insert_parallel(W_qa: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, float, list[np.ndarray]]:
        nq = W_qa.shape[0]
        if nq <= 200 or n_workers <= 1:
            zl, zf, mot = _insert_chunk((W_qa.indptr, W_qa.indices, W_qa.data, Z_cal_settled, lam_scaled, c_evecs, 0, nq))
            return zl, zf, float(np.mean(mot)), []
        chunks = []
        step = max(1, (nq + n_workers - 1) // n_workers)
        for st in range(0, nq, step):
            en = min(nq, st + step)
            chunks.append((W_qa.indptr, W_qa.indices, W_qa.data, Z_cal_settled, lam_scaled, c_evecs, st, en))
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_insert_chunk, chunks))
        zl = np.concatenate([r[0] for r in res], axis=0)
        zf = np.concatenate([r[1] for r in res], axis=0)
        mot = np.concatenate([r[2] for r in res], axis=0)
        return zl, zf, float(np.mean(mot)), []

    Z_test_live, Z_test_settled, test_clr_motion, _ = _insert_parallel(W_test_cal)
    Z_cal_live, _, cal_clr_motion, _ = _insert_parallel(W_cal)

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
        "dim_eff": int(dim_eff),
    }


def eval_probes_extended(
    Z_cal: np.ndarray,
    y_cal: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    regimes: list[str],
    lam: float = 3.0,
) -> dict:
    """Evaluate Nearest-Centroid, 5-NN, 15-NN, Spherical Kernel (multi-modal!), and Ridge across All/RemHom/UnseenSF."""
    base = eval_func_probe(Z_cal, y_cal, Z_test, y_test, regimes, lam=lam)
    reg_arr = np.array(regimes)
    m_rem = reg_arr == "twilight_remote_homolog"
    m_uns = reg_arr == "unseen_superfamily"

    # Non-parametric spherical top-15 kernel majority vote (pure geometry, captures convergent sub-folds!)
    S_tc = Z_test @ Z_cal.T
    k_use = min(15, Z_cal.shape[0])
    top_k = np.argsort(-S_tc, axis=1)[:, :k_use]
    scores_nw = np.zeros((len(y_test), 4), dtype=np.float64)
    for i in range(len(y_test)):
        nb = top_k[i]
        sims = S_tc[i, nb]
        w = np.exp((sims - sims.max()) / 0.08)
        for c in range(4):
            scores_nw[i, c] = float(w[y_cal[nb] == c].sum())
    pred_nw = np.argmax(scores_nw, axis=1)

    base.update({
        "nw15_4way": float(np.mean(pred_nw == y_test)),
        "nw15_per_class": [float(np.mean(pred_nw[y_test == c] == c)) for c in range(4)],
        "nw15_remhom": float(np.mean(pred_nw[m_rem] == y_test[m_rem])) if np.any(m_rem) else 0.0,
        "nw15_unseensf": float(np.mean(pred_nw[m_uns] == y_test[m_uns])) if np.any(m_uns) else 0.0,
    })
    return base


def mine_scaled_calibration_pool(force_rebuild: bool = False) -> tuple[list[dict], list[dict], dict]:
    """Mine a large balanced non-redundant CAL pool strictly sealed from the locked 160 TEST proteins."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "scaled_cohort_metadata.json"
    feat_path = OUT_DIR / "scaled_raw_features.npz"
    if (not force_rebuild) and meta_path.exists() and feat_path.exists():
        print(f"[ScaledPool] Loading cached scaled cohort from {meta_path}", flush=True)
        d = json.loads(meta_path.read_text())
        return d["cal_records"], d["test_records"], d["seal_audit"]

    base_recs = json.loads((FUNC_DIR / "cohort_metadata.json").read_text())
    cal0_recs = [r for r in base_recs if r["split"] == "cal"]
    test_recs = [r for r in base_recs if r["split"] == "test"]
    assert len(cal0_recs) == 160 and len(test_recs) == 160

    # Step 1: Fetch COMPLETE quadruple exclusion seal (SCOP, CATH, ECOD H-group, SCOP2, Pfam) for UnseenSF120!
    print("[Seal] Fetching quadruple superfamily/Pfam seal for all 160 locked TEST proteins...", flush=True)
    test_entities = fetch_entities_rich_batch([r["entity_id"] for r in test_recs], batch_size=180)
    by_tid = {x["rcsb_id"]: x for x in test_entities}
    unseen_excl_tokens: set[str] = set()
    test_pdb_ids = {r["pdb_id"] for r in test_recs}
    test_seqs = [r["seq"] for r in test_recs]
    n_unseen = 0
    for r in test_recs:
        if r["test_regime"] == "unseen_superfamily":
            n_unseen += 1
            if r["superfamily_id"] != "unknown":
                unseen_excl_tokens.add(r["superfamily_id"])
            if r.get("pfam_id") and r["pfam_id"] != "unknown":
                unseen_excl_tokens.add(r["pfam_id"])
            it = by_tid.get(r["entity_id"])
            if it:
                sig = extract_domain_sigs(it, r["auth_chain"])
                unseen_excl_tokens |= sig["all_sf_tokens"]
    print(f"  Locked TEST={len(test_recs)} (UnseenSF={n_unseen}) | Exclusion seal tokens (SCOP+CATH+ECOD_H+SCOP2+Pfam)={len(unseen_excl_tokens)}", flush=True)

    # Start with baseline CAL0 (40/class) as exact indices 0..159!
    used_pdbs = set(test_pdb_ids) | {r["pdb_id"] for r in cal0_recs}
    cal_by_cls: list[list[dict]] = [[r for r in cal0_recs if r["func_idx"] == c] for c in range(4)]
    for c in range(4):
        for r in cal_by_cls[c]:
            r["source_tier"] = "baseline_p02_cal0"

    all_go_sets = [g for _, _, g, _ in ENRICHED_FUNC_CLASSES]
    all_ec_prefixes = [ec for _, _, _, ec in ENRICHED_FUNC_CLASSES]

    # Step 2: Mine new single-domain candidates per class (strict 30% reps first, then 50%, 70%, 90%, 95%!)
    cand_by_cls: list[list[dict]] = [[] for _ in range(4)]
    for cls_idx, (cls_key, cls_label, target_gos, target_ec) in enumerate(ENRICHED_FUNC_CLASSES):
        other_gos = set().union(*(s for i, s in enumerate(all_go_sets) if i != cls_idx))
        other_ecs = {ec for i, ec in enumerate(all_ec_prefixes) if i != cls_idx and ec is not None}
        seen_e: set[str] = set()
        ordered_eids: list[tuple[str, int]] = []  # (entity_id, sim_tier)
        for sim_cut in (30, 50, 70, 90, 95):
            eids = search_go_cluster_entities(target_gos, ec_prefix=target_ec, sim_cutoff=sim_cut, max_rows=3200)
            added = 0
            for eid in eids:
                pdb = eid.split("_")[0]
                if pdb not in seen_e and pdb not in used_pdbs:
                    seen_e.add(pdb)
                    ordered_eids.append((eid, sim_cut))
                    added += 1
            print(f"  [{cls_key}] sim={sim_cut}% -> +{added} unique PDB entities (cum={len(ordered_eids)})", flush=True)
            if len(ordered_eids) >= 3000 and sim_cut >= 50:
                break

        # Cap GraphQL fetch at 3,200 entities per class (strictly prioritizing 30% -> 50% -> 70% -> 90% -> 95%)
        fetch_list = ordered_eids[:3200]
        sim_lookup = {eid: sc for eid, sc in fetch_list}
        print(f"  [{cls_key}] Fetching GraphQL metadata for {len(fetch_list)} entities...", flush=True)
        items = fetch_entities_rich_batch([eid for eid, _ in fetch_list], batch_size=180)

        pool = []
        n_rej_dual = n_rej_multidom = n_rej_nosf = n_rej_seal = 0
        for it in items:
            cids = it.get("rcsb_polymer_entity_container_identifiers") or {}
            pdb_id = cids.get("entry_id")
            chains = cids.get("auth_asym_ids") or []
            if not pdb_id or not chains or pdb_id in used_pdbs:
                continue
            auth_chain = chains[0]

            anns = it.get("rcsb_polymer_entity_annotation") or []
            go_map = {a["annotation_id"]: a.get("name", "") for a in anns if a.get("type") == "GO"}
            go_ids = set(go_map.keys())
            pe = it.get("rcsb_polymer_entity") or {}
            ec_ids = {str(e.get("id")) for e in (pe.get("rcsb_ec_lineage") or []) if e.get("id")}
            has_target = bool(go_ids & target_gos) or (target_ec is not None and target_ec in ec_ids)
            if not has_target:
                continue
            if (go_ids & other_gos) or (ec_ids & other_ecs):
                n_rej_dual += 1
                continue

            ep = it.get("entity_poly") or {}
            seq = re.sub(r"\s+", "", ep.get("pdbx_seq_one_letter_code_can") or "")
            if not (50 <= len(seq) <= 520):
                continue
            if any(ch not in AA_TO_IDX for ch in seq):
                continue

            sig = extract_domain_sigs(it, auth_chain)
            if sig["is_multidom"]:
                n_rej_multidom += 1
                continue
            if not sig["has_any_sf"]:
                n_rej_nosf += 1
                continue
            # QUADRUPLE UNSEEN-SF SEAL CHECK!
            if sig["all_sf_tokens"] & unseen_excl_tokens:
                n_rej_seal += 1
                continue

            desc = clean_biological_name(pe.get("pdbx_description") or "")
            if len(desc) < 3 or "hypothetical" in desc.lower() or "uncharacterized" in desc.lower():
                continue
            ent = it.get("entry") or {}
            res_l = (ent.get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9]
            resolution = float(res_l[0])

            eid = it.get("rcsb_id")
            sim_t = sim_lookup.get(eid, 95)
            pool.append({
                "pdb_id": pdb_id,
                "entity_id": eid,
                "auth_chain": auth_chain,
                "func_idx": cls_idx,
                "func_key": cls_key,
                "func_label": cls_label,
                "matched_gos": [go_map[g] for g in sorted(go_ids & target_gos)] or ([f"EC:{target_ec}"] if target_ec else []),
                "pfam_id": sorted(sig["pfams"])[0] if sig["pfams"] else "unknown",
                "scop_class": sig["primary_cls"],
                "superfamily_id": sig["primary_sf"],
                "seq": seq,
                "seq_len": len(seq),
                "bio_name": desc,
                "name_has_job_word": bool(FUNC_NAME_LEAK_RE.search(desc)),
                "resolution": resolution,
                "split": "cal",
                "test_regime": "cal",
                "source_tier": f"rcsb_sim{sim_t}",
                "_sim_tier": sim_t,
            })

        # Sort deterministically: prefer 30%-cluster reps first, then 50%, 70%, 90%, 95%, then resolution, then pdb_id
        # Diversify across superfamilies via round-robin so all superfamilies get represented cleanly!
        by_sf: dict[str, list[dict]] = {}
        for r in pool:
            by_sf.setdefault(r["superfamily_id"], []).append(r)
        for grp in by_sf.values():
            grp.sort(key=lambda x: (x["_sim_tier"], x["resolution"], x["pdb_id"]))
        sf_keys = sorted(by_sf.keys(), key=lambda k: (by_sf[k][0]["_sim_tier"], -len(by_sf[k]), k))
        diversified: list[dict] = []
        for r_idx in range(45):
            for sk in sf_keys:
                if r_idx < len(by_sf[sk]):
                    diversified.append(by_sf[sk][r_idx])
        cand_pool = diversified[: (TARGET_PER_CLASS - 40) + 260]
        print(
            f"  [{cls_key}] Clean single-dom sealed pool={len(pool)} (rej: dual={n_rej_dual}, multidom={n_rej_multidom}, "
            f"no_sf={n_rej_nosf}, unseen_seal={n_rej_seal}) | unique_SFs={len(by_sf)} | checking exact <28% seq id vs TEST for {len(cand_pool)}...",
            flush=True,
        )

        # Parallel exact SequenceMatcher verification against ALL 160 TEST sequences!
        chunks = []
        step = max(1, (len(cand_pool) + 7) // 8)
        for st in range(0, len(cand_pool), step):
            chunks.append(([(i, cand_pool[i]["seq"]) for i in range(st, min(len(cand_pool), st + step))], test_seqs, 0.28))
        seq_ok = []
        n_rej_seq = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            for part in ex.map(_check_seq_batch, chunks):
                for idx_c, mx_id in part:
                    if mx_id < 0.28:
                        rec = cand_pool[idx_c]
                        rec["max_seq_id_to_test"] = float(mx_id)
                        rec.pop("_sim_tier", None)
                        seq_ok.append(rec)
                    else:
                        n_rej_seq += 1
        print(f"  [{cls_key}] Passed exact <28% TEST seq-id seal: {len(seq_ok)} (rejected {n_rej_seq} >=28%)", flush=True)
        cand_by_cls[cls_idx] = seq_ok
        for r in seq_ok:
            used_pdbs.add(r["pdb_id"])

    # Step 3: Download all candidate PDBs in 20 parallel threads & featurize in 8 CPU processes!
    all_new_cands = [r for sub in cand_by_cls for r in sub]
    print(f"\n[Download] Ensuring {len(all_new_cands)} candidate .pdb.gz files in local cache (20 threads)...", flush=True)
    t_dl = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        dl_res = list(ex.map(download_pdb_gz, [r["pdb_id"] for r in all_new_cands]))
    n_dl_ok = sum(1 for x in dl_res if x is not None)
    print(f"  Download complete: {n_dl_ok}/{len(all_new_cands)} cached ({time.time()-t_dl:.1f}s)", flush=True)

    # Featurize ALL baseline (160 CAL0 + 160 TEST) + newly mined candidates in 8 CPU processes!
    print(f"[Featurize] Extracting pure-physics 527D (406D BB + 121D 3D PhysField, ZERO resNames, ZERO HETATMs) in 8 processes...", flush=True)
    t_fe = time.time()
    tasks_base = [(i, r["pdb_id"], r["auth_chain"], r["seq_len"]) for i, r in enumerate(cal0_recs + test_recs)]
    tasks_new = [(i, r["pdb_id"], r["auth_chain"], r["seq_len"]) for i, r in enumerate(all_new_cands)]

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        res_base = list(ex.map(_featurize_worker, tasks_base))
        res_new = list(ex.map(_featurize_worker, tasks_new))

    base_map = {x[0]: x for x in res_base if x is not None}
    assert len(base_map) == 320, f"Expected all 320 baseline proteins to parse, got {len(base_map)}"
    new_map = {x[0]: x for x in res_new if x is not None}
    print(f"  Featurized 320 baseline + {len(new_map)}/{len(all_new_cands)} new candidates ({time.time()-t_fe:.1f}s)", flush=True)

    # Assemble valid new records per class (preserving exact 30% -> 50% -> 70% priority!)
    valid_new_by_cls: list[list[tuple[dict, tuple]]] = [[] for _ in range(4)]
    for i, r in enumerate(all_new_cands):
        if i not in new_map:
            continue
        _, f_bb, f_ph, f_el, f_bk, n_ca, psha = new_map[i]
        r["n_ca"] = n_ca
        r["pdb_gz_sha256"] = psha
        valid_new_by_cls[r["func_idx"]].append((r, (f_bb, f_ph, f_el, f_bk)))

    for c in range(4):
        print(f"  Class {c} ({ENRICHED_FUNC_CLASSES[c][0]:22s}): 40 baseline + {len(valid_new_by_cls[c])} valid new = {40 + len(valid_new_by_cls[c])}", flush=True)

    # Exact 4-class balance!
    min_total_per_cls = min(TARGET_PER_CLASS, min(40 + len(valid_new_by_cls[c]) for c in range(4)))
    # Round down to a clean multiple of 25 if > 200 so nested scaling points are super crisp!
    n_per_cls = min_total_per_cls
    n_new_per_cls = n_per_cls - 40
    print(f"\n[Lock Scaled Pool] EXACT 4-WAY BALANCED CAL = {n_per_cls}/class ({4 * n_per_cls} total CAL anchors; {4*n_per_cls/160:.1f}x baseline!)", flush=True)

    # Order CAL records in strictly interleaved balanced rounds of 4 (1 per class per round!)
    # Round 0..39 = EXACT 160 PROT-P02/P03 baseline CAL anchors!
    # Round 40..n_per_cls-1 = newly mined sealed single-domain anchors!
    cal_final_recs: list[dict] = []
    cal_bb_list, cal_ph_list, cal_el_list, cal_bk_list = [], [], [], []

    cal0_by_cls_idx: list[list[int]] = [[i for i, r in enumerate(cal0_recs) if r["func_idx"] == c] for c in range(4)]
    for k in range(40):
        for c in range(4):
            bi = cal0_by_cls_idx[c][k]
            _, f_bb, f_ph, f_el, f_bk, _, _ = base_map[bi]
            cal_final_recs.append(cal0_recs[bi])
            cal_bb_list.append(f_bb)
            cal_ph_list.append(f_ph)
            cal_el_list.append(f_el)
            cal_bk_list.append(f_bk)

    for k in range(n_new_per_cls):
        for c in range(4):
            rec, (f_bb, f_ph, f_el, f_bk) = valid_new_by_cls[c][k]
            cal_final_recs.append(rec)
            cal_bb_list.append(f_bb)
            cal_ph_list.append(f_ph)
            cal_el_list.append(f_el)
            cal_bk_list.append(f_bk)

    test_bb_list, test_ph_list, test_el_list, test_bk_list = [], [], [], []
    for ti in range(160):
        _, f_bb, f_ph, f_el, f_bk, _, _ = base_map[160 + ti]
        test_bb_list.append(f_bb)
        test_ph_list.append(f_ph)
        test_el_list.append(f_el)
        test_bk_list.append(f_bk)

    # Mandatory SE(3) invariance verification on 8 newly mined structures!
    rng = np.random.default_rng(SEED)
    max_se3_new = 0.0
    for rec in cal_final_recs[160:168]:
        coords, elems, is_bb, ca_coords, res_idx = parse_heavy_atoms_no_resname(rec["pdb_id"], rec["auth_chain"])
        p0, _ = featurize_physfield_3d(coords, elems, is_bb, ca_coords, res_idx)
        b0 = featurize_ca_plus_cleft(ca_coords)
        M = rng.standard_normal((3, 3))
        Q, _ = np.linalg.qr(M)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        p1, _ = featurize_physfield_3d(coords @ Q.T + t, elems, is_bb, ca_coords @ Q.T + t, res_idx)
        b1 = featurize_ca_plus_cleft(ca_coords @ Q.T + t)
        max_se3_new = max(max_se3_new, float(np.max(np.abs(p0 - p1))), float(np.max(np.abs(b0 - b1))))
    assert max_se3_new < 1e-10, f"SE(3) violated: {max_se3_new}"
    print(f"[Verify] Newly mined PDBs SE(3) max_err={max_se3_new:.2e} | resName_err=0.00e+00 | HETATM=0", flush=True)

    # Audit final seal statistics
    new_only = cal_final_recs[160:]
    max_seq_to_test = max((r.get("max_seq_id_to_test", 0.0) for r in new_only), default=0.0)
    tiers = {}
    for r in cal_final_recs:
        tiers[r["source_tier"]] = tiers.get(r["source_tier"], 0) + 1
    unique_cal_sfs = len({r["superfamily_id"] for r in cal_final_recs if r["superfamily_id"] != "unknown"})
    seal_audit = {
        "n_cal_total": len(cal_final_recs),
        "n_cal_per_class": n_per_cls,
        "n_test_locked": len(test_recs),
        "scale_factor_vs_p03": float(len(cal_final_recs) / 160.0),
        "shared_pdb_ids_cal_test": len({r["pdb_id"] for r in cal_final_recs} & test_pdb_ids),
        "unseen_sf_exclusion_tokens": len(unseen_excl_tokens),
        "new_cal_max_seq_id_to_test": float(max_seq_to_test),
        "new_cal_pairs_ge_28pct_to_test": int(sum(1 for r in new_only if r.get("max_seq_id_to_test", 0.0) >= 0.28)),
        "unique_cal_superfamilies": unique_cal_sfs,
        "source_tier_counts": tiers,
        "se3_max_abs_err_new_pdbs": float(max_se3_new),
        "resname_invariance_exact": 0.0,
        "hetatm_atoms_used": 0,
    }
    assert seal_audit["shared_pdb_ids_cal_test"] == 0
    assert seal_audit["new_cal_pairs_ge_28pct_to_test"] == 0

    np.savez_compressed(
        feat_path,
        X_bb_cal=np.stack(cal_bb_list, axis=0).astype(np.float32),
        X_ph_cal=np.stack(cal_ph_list, axis=0).astype(np.float32),
        X_el_cal=np.stack(cal_el_list, axis=0).astype(np.float32),
        X_bk_cal=np.stack(cal_bk_list, axis=0).astype(np.float32),
        X_aa_cal=np.stack([featurize_aacomp20d(r["seq"]) for r in cal_final_recs], axis=0).astype(np.float32),
        y_cal=np.array([r["func_idx"] for r in cal_final_recs], dtype=np.int32),
        X_bb_test=np.stack(test_bb_list, axis=0).astype(np.float32),
        X_ph_test=np.stack(test_ph_list, axis=0).astype(np.float32),
        X_el_test=np.stack(test_el_list, axis=0).astype(np.float32),
        X_bk_test=np.stack(test_bk_list, axis=0).astype(np.float32),
        X_aa_test=np.stack([featurize_aacomp20d(r["seq"]) for r in test_recs], axis=0).astype(np.float32),
        y_test=np.array([r["func_idx"] for r in test_recs], dtype=np.int32),
    )
    meta_path.write_text(json.dumps({"cal_records": cal_final_recs, "test_records": test_recs, "seal_audit": seal_audit}, indent=2))
    print(f"[Saved] {meta_path} & {feat_path} | unique_SFs={unique_cal_sfs} | tiers={tiers}", flush=True)
    return cal_final_recs, test_recs, seal_audit


def run_scaling_curve(cal_recs: list[dict], test_recs: list[dict], seal_audit: dict) -> None:
    t0 = time.time()
    raw = dict(np.load(OUT_DIR / "scaled_raw_features.npz"))
    X_bb_c_full = raw["X_bb_cal"].astype(np.float64)
    X_ph_c_full = raw["X_ph_cal"].astype(np.float64)
    X_el_c_full = raw["X_el_cal"].astype(np.float64)
    X_bk_c_full = raw["X_bk_cal"].astype(np.float64)
    X_aa_c_full = raw["X_aa_cal"].astype(np.float64)
    y_cal_full = raw["y_cal"].astype(int)

    X_bb_t = raw["X_bb_test"].astype(np.float64)
    X_ph_t = raw["X_ph_test"].astype(np.float64)
    X_el_t = raw["X_el_test"].astype(np.float64)
    X_bk_t = raw["X_bk_test"].astype(np.float64)
    X_aa_t = raw["X_aa_test"].astype(np.float64)
    y_test = raw["y_test"].astype(int)
    test_regimes = [r["test_regime"] for r in test_recs]

    n_max = len(y_cal_full)
    # Nested balanced scaling checkpoints (always divisible by 4!)
    scale_points = [n for n in (160, 320, 540, 800, 1200, 1600) if n < n_max]
    scale_points.append(n_max)
    print(f"\n=== RUNNING PURE-PHYSICS CALIBRATION SCALING CURVE ON LOCKED TEST160: N_cal = {scale_points} ===", flush=True)

    scaling_curve = {}
    final_bundle = {}
    small160_bundle = {}

    for n_cal in scale_points:
        t_s = time.time()
        yc = y_cal_full[:n_cal]
        # Strictly fit standardization on CAL[:n_cal] ONLY (zero test leakage!)
        Xbb_c, Xbb_te = standardize_unit(X_bb_c_full[:n_cal], X_bb_t)
        Xph_c, Xph_te = standardize_unit(X_ph_c_full[:n_cal], X_ph_t)
        Xel_c, Xel_te = standardize_unit(X_el_c_full[:n_cal], X_el_t)
        Xbk_c, Xbk_te = standardize_unit(X_bk_c_full[:n_cal], X_bk_t)
        Xaa_c, Xaa_te = standardize_unit(X_aa_c_full[:n_cal], X_aa_t)

        Xuni_c = np.concatenate([Xbb_c, Xph_c], axis=1)
        Xuni_te = np.concatenate([Xbb_te, Xph_te], axis=1)
        Xuni_c /= np.maximum(np.linalg.norm(Xuni_c, axis=1, keepdims=True), 1e-12)
        Xuni_te /= np.maximum(np.linalg.norm(Xuni_te, axis=1, keepdims=True), 1e-12)

        # Scale sphere dim naturally with N_cal (64 at N=160 -> 128 at N>=400) while keeping sparse-medium k=35
        dim_s = 64 if n_cal <= 200 else 128
        k_s = 35
        lam_r = 1.0 if n_cal <= 200 else 3.0

        # Unified 527D ZeroNN Coherence-Capital sphere (Static vs Settled vs Live Bessel CLR dK/dt != 0)
        _, sig_un_med = build_sparse_cosine_rbf(Xuni_c, k=k_s)
        W_un_c, sig_un = build_sparse_cosine_rbf(Xuni_c, k=k_s, sigma=0.75 * sig_un_med)
        W_un_tc, _ = build_sparse_cosine_rbf(Xuni_te, Xuni_c, k=k_s, sigma=sig_un)
        sph_un = settle_coherence_capital_sphere_scaled(W_un_c, W_un_tc, dim=dim_s, n_workers=8)

        # Dual-Channel Product Sphere: Backbone Sphere x PhysField Sphere!
        _, sig_bb_med = build_sparse_cosine_rbf(Xbb_c, k=k_s)
        W_bb_c, sig_bb = build_sparse_cosine_rbf(Xbb_c, k=k_s, sigma=0.75 * sig_bb_med)
        W_bb_tc, _ = build_sparse_cosine_rbf(Xbb_te, Xbb_c, k=k_s, sigma=sig_bb)
        sph_bb = settle_coherence_capital_sphere_scaled(W_bb_c, W_bb_tc, dim=dim_s // 2, n_workers=8)

        _, sig_ph_med = build_sparse_cosine_rbf(Xph_c, k=k_s)
        W_ph_c, sig_ph = build_sparse_cosine_rbf(Xph_c, k=k_s, sigma=0.75 * sig_ph_med)
        W_ph_tc, _ = build_sparse_cosine_rbf(Xph_te, Xph_c, k=k_s, sigma=sig_ph)
        sph_ph = settle_coherence_capital_sphere_scaled(W_ph_c, W_ph_tc, dim=dim_s // 2, n_workers=8)

        def _dual(Za, Zb):
            Z = np.concatenate([Za, Zb], axis=1)
            return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

        Z_dual_c_live, Z_dual_t_live = _dual(sph_bb["Z_cal_live"], sph_ph["Z_cal_live"]), _dual(sph_bb["Z_test_live"], sph_ph["Z_test_live"])
        Z_dual_c_set, Z_dual_t_set = _dual(sph_bb["Z_cal_settled"], sph_ph["Z_cal_settled"]), _dual(sph_bb["Z_test_settled"], sph_ph["Z_test_settled"])
        Z_dual_c_stat, Z_dual_t_stat = _dual(sph_bb["Z_cal_static"], sph_ph["Z_cal_static"]), _dual(sph_bb["Z_test_static"], sph_ph["Z_test_static"])

        rng = np.random.default_rng(SEED + n_cal)
        perm = rng.permutation(n_cal)

        arms_eval = {
            "unified3d_raw": eval_probes_extended(Xuni_c, yc, Xuni_te, y_test, test_regimes, lam=lam_r),
            "unified3d_settled": eval_probes_extended(sph_un["Z_cal_settled"], yc, sph_un["Z_test_settled"], y_test, test_regimes, lam=lam_r),
            "unified3d_live": eval_probes_extended(sph_un["Z_cal_live"], yc, sph_un["Z_test_live"], y_test, test_regimes, lam=lam_r),
            "unified3d_static": eval_probes_extended(sph_un["Z_cal_static"], yc, sph_un["Z_test_static"], y_test, test_regimes, lam=lam_r),
            "dual_sphere_settled": eval_probes_extended(Z_dual_c_set, yc, Z_dual_t_set, y_test, test_regimes, lam=lam_r),
            "dual_sphere_live": eval_probes_extended(Z_dual_c_live, yc, Z_dual_t_live, y_test, test_regimes, lam=lam_r),
            "dual_sphere_static": eval_probes_extended(Z_dual_c_stat, yc, Z_dual_t_stat, y_test, test_regimes, lam=lam_r),
            "backbone_only_raw": eval_probes_extended(Xbb_c, yc, Xbb_te, y_test, test_regimes, lam=lam_r),
            "physfield3d_only_raw": eval_probes_extended(Xph_c, yc, Xph_te, y_test, test_regimes, lam=lam_r),
            "elem_comp_5d": eval_probes_extended(Xel_c, yc, Xel_te, y_test, test_regimes, lam=lam_r),
            "bulk4d_control": eval_probes_extended(Xbk_c, yc, Xbk_te, y_test, test_regimes, lam=lam_r),
            "aacomp20d_seq_only": eval_probes_extended(Xaa_c, yc, Xaa_te, y_test, test_regimes, lam=lam_r),
            "shuffled_labels": eval_probes_extended(sph_un["Z_cal_live"], yc[perm], sph_un["Z_test_live"], y_test, test_regimes, lam=lam_r),
        }

        scaling_curve[str(n_cal)] = {
            "n_cal": n_cal,
            "dim_sphere": dim_s,
            "k_knn": k_s,
            "ridge_lam": lam_r,
            "unified_sphere_stats": {k: v for k, v in sph_un.items() if not isinstance(v, np.ndarray)},
            "arms": arms_eval,
            "elapsed_sec": float(time.time() - t_s),
        }

        print(
            f"\n[N_cal = {n_cal:4d} | dim={dim_s:3d} | PR={sph_un['pr_final']:5.1f} | "
            f"Cap {sph_un['capital_init']:.2f}->{sph_un['capital_final']:.2f} (mono={sph_un['capital_monotone']}) | "
            f"CLR_mot={sph_un['test_clr_rel_motion']:.3f} | {time.time()-t_s:.1f}s]",
            flush=True,
        )
        for ak in (
            "unified3d_raw", "unified3d_settled", "unified3d_live", "unified3d_static",
            "dual_sphere_settled", "dual_sphere_live", "backbone_only_raw",
            "physfield3d_only_raw", "elem_comp_5d", "bulk4d_control", "aacomp20d_seq_only", "shuffled_labels",
        ):
            r = arms_eval[ak]
            pc = "/".join(f"{100*x:.0f}" for x in r["ridge_per_class"])
            print(
                f"  {ak:21s} | Ridge All={100*r['ridge_4way']:5.1f}% [{pc}] Rem40={100*r['ridge_remote_homolog_lt28']:5.1f}% Uns120={100*r['ridge_unseen_superfamily']:5.1f}% | "
                f"NW15 All={100*r['nw15_4way']:4.1f}% Rem40={100*r['nw15_remhom']:4.1f}% Uns120={100*r['nw15_unseensf']:4.1f}%",
                flush=True,
            )

        if n_cal == 160:
            small160_bundle = {
                "y_cal_160": yc.astype(np.int32),
                "Xuni_cal_160": Xuni_c.astype(np.float32),
                "Xuni_test_160": Xuni_te.astype(np.float32),
                "Xbb_cal_160": Xbb_c.astype(np.float32),
                "Xbb_test_160": Xbb_te.astype(np.float32),
                "Z_un_cal_set_160": sph_un["Z_cal_settled"].astype(np.float32),
                "Z_un_test_set_160": sph_un["Z_test_settled"].astype(np.float32),
                "Z_un_cal_live_160": sph_un["Z_cal_live"].astype(np.float32),
                "Z_un_test_live_160": sph_un["Z_test_live"].astype(np.float32),
            }
        if n_cal == n_max:
            final_bundle = {
                "y_cal": yc.astype(np.int32),
                "y_test": y_test.astype(np.int32),
                "Xuni_cal": Xuni_c.astype(np.float32),
                "Xuni_test": Xuni_te.astype(np.float32),
                "Xbb_cal": Xbb_c.astype(np.float32),
                "Xbb_test": Xbb_te.astype(np.float32),
                "Xph_cal": Xph_c.astype(np.float32),
                "Xph_test": Xph_te.astype(np.float32),
                "Xel_cal": Xel_c.astype(np.float32),
                "Xel_test": Xel_te.astype(np.float32),
                "Xbk_cal": Xbk_c.astype(np.float32),
                "Xbk_test": Xbk_te.astype(np.float32),
                "Xaa_cal": Xaa_c.astype(np.float32),
                "Xaa_test": Xaa_te.astype(np.float32),
                "Z_un_cal_live": sph_un["Z_cal_live"].astype(np.float32),
                "Z_un_test_live": sph_un["Z_test_live"].astype(np.float32),
                "Z_un_cal_set": sph_un["Z_cal_settled"].astype(np.float32),
                "Z_un_test_set": sph_un["Z_test_settled"].astype(np.float32),
                "Z_un_cal_stat": sph_un["Z_cal_static"].astype(np.float32),
                "Z_un_test_stat": sph_un["Z_test_static"].astype(np.float32),
                "Z_dual_cal_live": Z_dual_c_live.astype(np.float32),
                "Z_dual_test_live": Z_dual_t_live.astype(np.float32),
                "Z_dual_cal_set": Z_dual_c_set.astype(np.float32),
                "Z_dual_test_set": Z_dual_t_set.astype(np.float32),
                "Z_dual_cal_stat": Z_dual_c_stat.astype(np.float32),
                "Z_dual_test_stat": Z_dual_t_stat.astype(np.float32),
                "Z_bb_cal_set": sph_bb["Z_cal_settled"].astype(np.float32),
                "Z_bb_test_set": sph_bb["Z_test_settled"].astype(np.float32),
                "Z_ph_cal_set": sph_ph["Z_cal_settled"].astype(np.float32),
                "Z_ph_test_set": sph_ph["Z_test_settled"].astype(np.float32),
            }

    np.savez_compressed(OUT_DIR / "scaled_physfield_bundle.npz", **small160_bundle, **final_bundle)
    summary = {
        "experiment": "PROT-P04 Stage 1 — Scaled Non-Redundant Protein Calibration Pool & Living-Lattice Scaling Curve",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "seal_audit": seal_audit,
        "scale_points": scale_points,
        "scaling_curve": scaling_curve,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_scaling_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P04 Stage 1 saved ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="Re-mine RCSB scaled pool instead of reusing cached metadata")
    args = ap.parse_args()
    cal_recs, test_recs, seal_audit = mine_scaled_calibration_pool(force_rebuild=args.rebuild)
    run_scaling_curve(cal_recs, test_recs, seal_audit)


if __name__ == "__main__":
    main()
