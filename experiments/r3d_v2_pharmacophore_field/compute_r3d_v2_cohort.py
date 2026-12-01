#!/usr/bin/env python3
"""
Compute Frozen R3D v2 Features, Exact 1,011x1,011 3D Gaussian Field Overlap Kernels
(MPS Accelerated), and Three Strict Novel-Scaffold Benchmark Tiers
===================================================================================
Requires 8/8 PASS on `results_r3d_v2_gates_T1_T8.json` before running.
Outputs:
  cache/r3d_v2_features_and_kernels.npz
  cache/r3d_v2_cohorts.json          (Tier 1 ATC-2, Tier 2 ATC-3, Tier 3 ChEMBL Target)
  cache/r3d_v2_provenance.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem

HERE = Path(__file__).resolve().parent
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R3D_V1_DIR))

import protonation_engine_v1_1 as pe11
import r3d_v2_physics as v2p

CACHE_DIR = HERE / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _worker_mol(args: Tuple[int, str, List[List[float]], List[int], List[float]]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    idx, smiles, coords_l, z_l, q_l = args
    mp, _ = pe11.protonate_molecule_zero_nn(smiles, target_ph=7.4)
    mh = Chem.AddHs(mp)
    zs = [a.GetAtomicNum() for a in mh.GetAtoms()]
    assert zs == z_l, f"Atom order mismatch on idx={idx}"
    out = v2p.compute_single_molecule_v2(
        mh,
        np.array(coords_l, dtype=np.float64),
        np.array(z_l, dtype=np.int64),
        np.array(q_l, dtype=np.float64),
    )
    out["idx"] = idx
    return out


def build_three_cohorts(cohort_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build exact Tier 1 (ATC-2), Tier 2 (ATC-3 >=10), and Tier 3 (ChEMBL single target >=8)."""
    # Tier 1: exact R3D v1.1 27 WHO ATC-2 classes
    t1_classes = sorted({it["object"] for it in cohort_items})
    t1_c2i = {c: i for i, c in enumerate(t1_classes)}
    tier1 = {
        "name": "Tier1_ATC2_N1011",
        "indices": [int(it["id"]) for it in cohort_items],
        "classes": t1_classes,
        "y": [t1_c2i[it["object"]] for it in cohort_items],
        "clusters": [int(it["cluster_id"]) for it in cohort_items],
    }

    # Tier 2: unambiguous single WHO ATC-3 (4-char prefix) classes with >= 10 drugs
    atc3_single: List[Tuple[int, str]] = []
    atc3_cnt = Counter()
    for it in cohort_items:
        c3 = sorted({a[:4] for a in (it.get("atc_all") or []) if isinstance(a, str) and len(a) >= 4})
        if len(c3) == 1:
            atc3_single.append((int(it["id"]), c3[0]))
            atc3_cnt[c3[0]] += 1
    t2_classes = sorted([k for k, v in atc3_cnt.items() if v >= 10])
    t2_c2i = {c: i for i, c in enumerate(t2_classes)}
    t2_rows = [(idx, cls) for idx, cls in atc3_single if cls in t2_c2i]
    tier2 = {
        "name": "Tier2_ATC3_Mechanism",
        "indices": [idx for idx, _ in t2_rows],
        "classes": t2_classes,
        "y": [t2_c2i[cls] for _, cls in t2_rows],
        "clusters": [int(cohort_items[idx]["cluster_id"]) for idx, _ in t2_rows],
    }

    # Tier 3: unambiguous single ChEMBL molecular target_chembl_id (molecular_mechanism==1, excl Unknown, >=8 drugs)
    mechs = []
    mech_files = sorted(glob.glob(str(CACHE_DIR / "chembl_mech_*.json")))
    assert len(mech_files) >= 8, f"Missing ChEMBL mechanism pages: found {len(mech_files)}"
    for mf in mech_files:
        mechs.extend(json.loads(Path(mf).read_text()).get("mechanisms", []))
    by_mol_tid: Dict[str, set] = defaultdict(set)
    tid_to_moa: Dict[str, Counter] = defaultdict(Counter)
    for r in mechs:
        if r.get("molecular_mechanism") != 1:
            continue
        mid = r.get("parent_molecule_chembl_id") or r.get("molecule_chembl_id")
        tid = r.get("target_chembl_id")
        moa = r.get("mechanism_of_action")
        if mid and tid and moa and moa.lower() != "unknown":
            by_mol_tid[mid].add(tid)
            tid_to_moa[tid][moa] += 1

    tid_single: List[Tuple[int, str]] = []
    tid_cnt = Counter()
    for it in cohort_items:
        tids = by_mol_tid.get(it["chembl_id"], set())
        if len(tids) == 1:
            t = next(iter(tids))
            tid_single.append((int(it["id"]), t))
            tid_cnt[t] += 1
    t3_tids = sorted([k for k, v in tid_cnt.items() if v >= 8])
    t3_c2i = {c: i for i, c in enumerate(t3_tids)}
    t3_rows = [(idx, tid) for idx, tid in tid_single if tid in t3_c2i]
    tier3 = {
        "name": "Tier3_ChEMBL_SingleTarget",
        "indices": [idx for idx, _ in t3_rows],
        "classes": t3_tids,
        "class_names": [tid_to_moa[t].most_common(1)[0][0] for t in t3_tids],
        "y": [t3_c2i[tid] for _, tid in t3_rows],
        "clusters": [int(cohort_items[idx]["cluster_id"]) for idx, _ in t3_rows],
    }

    return {"tier1_atc2": tier1, "tier2_atc3": tier2, "tier3_target": tier3}


def main() -> None:
    t0 = time.time()
    gates_p = HERE / "results_r3d_v2_gates_T1_T8.json"
    gates = json.loads(gates_p.read_text())
    assert gates["all_pass"], "R3D v2 CI gates did not pass!"
    assert sha256_file(HERE / "r3d_v2_physics.py") == gates["code_hashes"]["r3d_v2_physics_sha256"], "r3d_v2_physics.py changed after gates!"
    assert sha256_file(HERE / "PREREGISTRATION_R3D_v2.md") == gates["code_hashes"]["prereg_v2_sha256"], "PREREGISTRATION_R3D_v2.md changed!"

    cohort_p = R3D_V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json"
    bc_p = R3D_V1_DIR / "cache" / "r3d_v1_1_best_conformers.json"
    cohort = json.loads(cohort_p.read_text())["items"]
    bc = json.loads(bc_p.read_text())
    N = len(cohort)
    assert N == len(bc) == 1011

    print(f"[R3D v2] Computing per-molecule 3D pharmacophores, 2D-topo controls, TDA & USRCAT-ES for N={N}...", flush=True)
    jobs = [(i, cohort[i]["smiles"], bc[i]["coords"], bc[i]["Z"], bc[i]["charges"]) for i in range(N)]
    clouds: List[Dict[str, Any]] = [None] * N  # type: ignore
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker_mol, jobs, chunksize=16):
            clouds[res["idx"]] = res
    t_mol = time.time() - t0
    print(f"[R3D v2] Per-molecule features done in {t_mol:.1f}s!", flush=True)

    P3D_3D = np.stack([c["P3D_3D"] for c in clouds], axis=0).astype(np.float32)
    P3D_3D_matched = np.stack([c["P3D_3D_matched"] for c in clouds], axis=0).astype(np.float32)
    P3D_2D_topo = np.stack([c["P3D_2D_topo"] for c in clouds], axis=0).astype(np.float32)
    TDA_3D = np.stack([c["TDA_3D"] for c in clouds], axis=0).astype(np.float32)
    USRCAT_ES_3D = np.stack([c["USRCAT_ES_3D"] for c in clouds], axis=0).astype(np.float32)

    # Exact Mercer Ruzicka kernels (0.1s!)
    print("[R3D v2] Computing exact Mercer Ruzicka kernels (P3D_3D, P3D_3D_matched, P3D_2D_topo)...", flush=True)
    K_P3D_3D = v2p.ruzicka_kernel(P3D_3D).astype(np.float32)
    K_P3D_3D_matched = v2p.ruzicka_kernel(P3D_3D_matched).astype(np.float32)
    K_P3D_2D_topo = v2p.ruzicka_kernel(P3D_2D_topo).astype(np.float32)

    # Exact 1,011 x 1,011 x 4 analytical 3D Gaussian Shape + ESP + Color overlap on Apple Silicon MPS!
    t_r0 = time.time()
    print("[R3D v2] Computing exact 1,011x1,011x4 3D Gaussian Shape+ESP+Color overlaps on MPS...", flush=True)
    rocs = v2p.compute_rocs_esp_color_matrices(clouds, chunk_size=16, use_mps=True)
    t_rocs = time.time() - t_r0
    print(f"[R3D v2] ROCS Shape+ESP+Color 1,011x1,011 done in {t_rocs:.1f}s!", flush=True)

    # Save features & kernels
    npz_p = CACHE_DIR / "r3d_v2_features_and_kernels.npz"
    np.savez_compressed(
        npz_p,
        P3D_3D=P3D_3D,
        P3D_3D_matched=P3D_3D_matched,
        P3D_2D_topo=P3D_2D_topo,
        TDA_3D=TDA_3D,
        USRCAT_ES_3D=USRCAT_ES_3D,
        K_P3D_3D=K_P3D_3D,
        K_P3D_3D_matched=K_P3D_3D_matched,
        K_P3D_2D_topo=K_P3D_2D_topo,
        K_ROCS_Shape=rocs["K_ROCS_Shape"].astype(np.float32),
        K_ROCS_ESP=rocs["K_ROCS_ESP"].astype(np.float32),
        K_ROCS_Color=rocs["K_ROCS_Color"].astype(np.float32),
        K_ROCS_Combo=rocs["K_ROCS_Combo"].astype(np.float32),
    )

    cohorts = build_three_cohorts(cohort)
    cohorts_p = CACHE_DIR / "r3d_v2_cohorts.json"
    cohorts_p.write_text(json.dumps(cohorts, indent=2) + "\n")

    prov = {
        "version": "r3d_v2_cohort_2.0.0",
        "elapsed_s": round(time.time() - t0, 1),
        "mol_elapsed_s": round(t_mol, 1),
        "rocs_mps_elapsed_s": round(t_rocs, 1),
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).",
        "code_hashes": {
            "prereg_v2_sha256": sha256_file(HERE / "PREREGISTRATION_R3D_v2.md"),
            "r3d_v2_physics_sha256": sha256_file(HERE / "r3d_v2_physics.py"),
            "compute_r3d_v2_cohort_sha256": sha256_file(Path(__file__).resolve()),
            "gates_v2_sha256": sha256_file(gates_p),
        },
        "artifact_hashes": {
            "v1_1_cohort_sha256": sha256_file(cohort_p),
            "v1_1_best_conformers_sha256": sha256_file(bc_p),
            "r3d_v2_features_and_kernels_sha256": sha256_file(npz_p),
            "r3d_v2_cohorts_sha256": sha256_file(cohorts_p),
        },
        "tier_summary": {
            k: {
                "N": len(v["indices"]),
                "n_classes": len(v["classes"]),
                "n_clusters": len(set(v["clusters"])),
                "chance_bal_acc": round(1.0 / len(v["classes"]), 4),
            }
            for k, v in cohorts.items()
        },
    }
    (CACHE_DIR / "r3d_v2_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print("[R3D v2 Cohort DONE] Tiers:", json.dumps(prov["tier_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
