#!/usr/bin/env python3
"""
Compute Clean-Room Zero-NN R3D v0 3D Electron-Density & Electrostatic Spectra
for all 408 Frozen FDA Drugs in E7c (ChEMBL / WHO ATC Cohort).

Data attribution: Data from the ChEMBL Database
(https://chembl.gitbook.io/chembl-interface-documentation/about).

Runs across 8 CPU worker processes with per-molecule single-threaded seeded
ETKDGv3 + MMFF94s(eps=78.4) Boltzmann conformers -> bitwise deterministic!
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import rdkit
import scipy

from r3d_physics import (
    FEATURE_NAMES,
    K_GRID,
    compute_molecule_r3d,
    protonate_smiles_batch_ph74,
    standardize_smiles_rdkit,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
E7C_DATASET_PATH = REPO_ROOT / "experiments" / "zero_nn_e7_frontier" / "cache" / "e7c_molecules_dataset.json"
CACHE_DIR = HERE / "cache"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker(args: Tuple[int, str, str, str]) -> Tuple[int, Dict[str, Any]]:
    idx, subject, orig_smi, ph74_smi = args
    t0 = time.time()
    out = compute_molecule_r3d(
        orig_smi,
        ph74_smiles=ph74_smi,
        seed=42,
        n_confs_small=32,
        n_confs_flex=64,
        rmsd_prune_a=0.5,
        lebedev_deg=29,
        protonate_ph74=True,
    )
    out["idx"] = idx
    out["subject"] = subject
    out["elapsed_s"] = round(time.time() - t0, 3)
    return idx, out


def main() -> None:
    t_start = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ds = json.loads(E7C_DATASET_PATH.read_text())
    items = ds["items"]
    N = len(items)
    print(f"[R3D v0] Loaded {N} frozen E7c FDA drugs from {E7C_DATASET_PATH.name}")

    # Step 1: RDKit MolStandardize + batch rule-based pH 7.4 protonation
    t0 = time.time()
    from rdkit import Chem

    std_smiles: List[str] = []
    for x in items:
        m = standardize_smiles_rdkit(x["smiles"])
        std_smiles.append(Chem.MolToSmiles(m, isomericSmiles=True))
    ph74_smiles = protonate_smiles_batch_ph74(std_smiles, ph=7.4)
    print(f"[R3D v0] Standardized + pH 7.4 protonated {N} drugs in {time.time() - t0:.2f}s")

    # Step 2: Parallel bitwise-deterministic per-molecule Boltzmann conformers + R3D spectra
    # Schedule largest molecules first AND checkpoint each molecule to disk!
    per_mol_dir = CACHE_DIR / "per_mol"
    per_mol_dir.mkdir(parents=True, exist_ok=True)

    mol_sizes = [Chem.MolFromSmiles(ph74_smiles[i]).GetNumHeavyAtoms() for i in range(N)]
    order = sorted(range(N), key=lambda i: (-mol_sizes[i], i))
    n_workers = min(8, os.cpu_count() or 4)

    results: List[Dict[str, Any]] = [None] * N  # type: ignore[list-item]
    pending_jobs = []
    for i in order:
        ckpt = per_mol_dir / f"mol_{i:03d}.json"
        if ckpt.exists():
            d = json.loads(ckpt.read_text())
            for ak in (
                "P_rho_raw", "D1", "D2", "D3", "D4", "R3D_full", "R3D_std",
                "R3D_D1D2", "R3D_D2D3", "R3D_charge_ablated", "R3D_geom_ablated",
                "S_nuisance", "best_coords", "charges",
            ):
                d[ak] = np.asarray(d[ak], dtype=np.float64)
            d["Z"] = np.asarray(d["Z"], dtype=np.int64)
            results[i] = d
        else:
            pending_jobs.append((i, items[i]["subject"], items[i]["smiles"], ph74_smiles[i]))

    done = N - len(pending_jobs)
    print(f"[R3D v0] Loaded {done}/{N} cached drugs; computing {len(pending_jobs)} remaining across {n_workers} workers (largest-first)...", flush=True)

    if pending_jobs:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_worker, j): j for j in pending_jobs}
            for fut in as_completed(futs):
                idx, res = fut.result()
                results[idx] = res
                # Atomic per-molecule checkpoint
                ckpt = per_mol_dir / f"mol_{idx:03d}.json"
                ser = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}
                ckpt.write_text(json.dumps(ser))
                done += 1
                if done % 50 == 0 or done >= N - 5 or res["elapsed_s"] >= 15.0:
                    elapsed = time.time() - t_start
                    print(
                        f"  Progress: {done:3d}/{N} ({elapsed:.1f}s) | last={res['subject']} (confs={res['n_confs_kept']}, Q={res['Q_tot']:+d}, {res['elapsed_s']:.2f}s)",
                        flush=True,
                    )

    # Assemble frozen arrays
    arrays = {
        "K_GRID": K_GRID,
        "P_rho_raw": np.stack([r["P_rho_raw"] for r in results], axis=0),
        "D1": np.stack([r["D1"] for r in results], axis=0),
        "D2": np.stack([r["D2"] for r in results], axis=0),
        "D3": np.stack([r["D3"] for r in results], axis=0),
        "D4": np.stack([r["D4"] for r in results], axis=0),
        "R3D_full": np.stack([r["R3D_full"] for r in results], axis=0),
        "R3D_std": np.stack([r["R3D_std"] for r in results], axis=0),
        "R3D_D1D2": np.stack([r["R3D_D1D2"] for r in results], axis=0),
        "R3D_D2D3": np.stack([r["R3D_D2D3"] for r in results], axis=0),
        "R3D_charge_ablated": np.stack([r["R3D_charge_ablated"] for r in results], axis=0),
        "R3D_geom_ablated": np.stack([r["R3D_geom_ablated"] for r in results], axis=0),
        "S_nuisance": np.stack([r["S_nuisance"] for r in results], axis=0),
        "Q_tot": np.array([r["Q_tot"] for r in results], dtype=np.int64),
    }

    # Finite sanity check
    for k, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values detected in {k}!")

    npz_path = CACHE_DIR / "e7c_r3d_v0_spectra.npz"
    np.savez_compressed(npz_path, **arrays)

    # Save best lowest-energy conformer geometries for optional Tier B PySCF DFT validation
    best_geoms = [
        {
            "idx": i,
            "subject": items[i]["subject"],
            "object": items[i]["object"],
            "chembl_id": items[i]["chembl_id"],
            "Q_tot": int(results[i]["Q_tot"]),
            "Z": results[i]["Z"].tolist(),
            "charges_mmff94s": np.round(results[i]["charges"], 6).tolist(),
            "coords_A": np.round(results[i]["best_coords"], 6).tolist(),
        }
        for i in range(N)
    ]
    geoms_path = CACHE_DIR / "e7c_r3d_v0_best_conformers.json"
    geoms_path.write_text(json.dumps(best_geoms))

    # Provenance summary
    n_strict = sum(1 for r in results if r["strict_converged"])
    n_rand = sum(1 for r in results if r["used_random_coords"])
    n_charged = sum(1 for r in results if r["Q_tot"] != 0)
    mean_kept = float(np.mean([r["n_confs_kept"] for r in results]))
    prov = {
        "pipeline": "R3D v0 (Zero-NN Analytically E(3)-Invariant 3D Electron-Density & Electrostatic Spectra)",
        "n_molecules": N,
        "dataset_source": str(E7C_DATASET_PATH),
        "dataset_sha256": _sha256_file(E7C_DATASET_PATH),
        "spectra_npz": str(npz_path),
        "spectra_npz_sha256": _sha256_file(npz_path),
        "feature_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "feature_names": FEATURE_NAMES,
        "settings": {
            "seed": 42,
            "ph": 7.4,
            "protonation": "OpenBabel rule-based SMARTS/pKa (-p 7.4)",
            "conformer_gen": "RDKit ETKDGv3 (32 confs; 64 if n_rot > 8)",
            "force_field": "MMFF94s with implicit water dielectric eps=78.4",
            "rmsd_prune_A": 0.5,
            "boltzmann_T_K": 298.15,
            "boltzmann_window_kcal": 3.0,
            "lebedev_degree": 29,
            "lebedev_points_per_atom": 302,
            "debye_kappa_inv_A": 7.85,
            "topo_bond_scale_A": 1.45,
        },
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "rdkit": rdkit.__version__,
        },
        "qc_stats": {
            "strict_mmff94s_converged": n_strict,
            "used_random_coords_fallback": n_rand,
            "nonzero_formal_charge_pH74": n_charged,
            "mean_boltzmann_conformers_kept": round(mean_kept, 3),
            "total_elapsed_s": round(time.time() - t_start, 2),
        },
        "per_molecule": [
            {
                "idx": i,
                "subject": items[i]["subject"],
                "object": items[i]["object"],
                "std_smiles": results[i]["std_smiles"],
                "ph74_smiles": results[i]["ph74_smiles"],
                "Q_tot": int(results[i]["Q_tot"]),
                "n_confs_generated": int(results[i]["n_confs_generated"]),
                "n_confs_converged": int(results[i]["n_confs_converged"]),
                "n_confs_kept": int(results[i]["n_confs_kept"]),
                "strict_converged": bool(results[i]["strict_converged"]),
                "used_random_coords": bool(results[i]["used_random_coords"]),
                "elapsed_s": results[i]["elapsed_s"],
            }
            for i in range(N)
        ],
    }
    prov_path = CACHE_DIR / "e7c_r3d_v0_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2))
    print("=" * 72)
    print(f"[R3D v0] DONE! {N}/{N} drugs finite | strict_converged={n_strict}/{N} | charged_pH7.4={n_charged}/{N} | mean_confs={mean_kept:.2f} | {prov['qc_stats']['total_elapsed_s']}s")
    print(f"  Saved: {npz_path} (sha256={prov['spectra_npz_sha256'][:16]}...)")


if __name__ == "__main__":
    main()
