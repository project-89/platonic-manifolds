#!/usr/bin/env python3
"""
Compute R3D v3 Physiological Boltzmann Ensembles, Descriptors & Darboux Kernels
================================================================================
Generates and caches all deterministic zero-NN 3D descriptors, exact SE(3)-invariant
local Darboux-frame molecular field kernels (strictly PSD Haussler R-convolution +
best-pose local alignment), and cohort-wide production Mercer PSD verification
(`V3-T4`) on BOTH frozen strict novel-scaffold cohorts:
  - Cohort A: Canonical FDA Multi-Tier Cohort (`N = 1,011`, `469` clusters)
  - Cohort B: Expanded ChEMBL `SINGLE PROTEIN` Bioisostere Cohort (`N = 597`, `28` targets)

Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "r3d_v2_pharmacophore_field"
V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V1_DIR))

import r3d_v1_1_physics as v1_1p
import r3d_v2_physics as v2p
import r3d_v3_physics as v3p
from bench_r3d_v1 import compute_2d_features_v1

CACHE = HERE / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _worker_v3(args: Tuple[int, str, bool]) -> Tuple[int, Dict[str, Any]]:
    idx, smiles, need_v1_1 = args
    ens = v3p.embed_boltzmann_ensemble_v3(smiles, seed=42)
    res = v3p.compute_single_molecule_v3(
        ens["mol_h"],
        ens["coords_list"],
        ens["weights"],
        ens["Z"],
        ens["charges"],
        is_achiral_or_racemate=ens["is_achiral_or_racemate"],
    )
    out: Dict[str, Any] = {
        "P3D_3D_ens_matched": res["P3D_3D_ens_matched"],
        "P3D_3D_single_matched": res["P3D_3D_single_matched"],
        "P3D_3D_flex": res["P3D_3D_flex"],
        "P3D_4pt_chiral": res["P3D_4pt_chiral"],
        "P3D_2D_topo": res["P3D_2D_topo"],
        "D_pharm_2d": res["D_pharm_2d"],
        "pharm_fam_ids": res["pharm_fam_ids"],
        "median_d3d_over_d2d": res["median_d3d_over_d2d"],
        "n_confs_kept": res["n_confs_kept"],
        "darboux_frames": res["darboux_frames"],
        "eff_n_confs": float(1.0 / np.sum(ens["weights"] ** 2)),
        "is_achiral_or_racemate": bool(ens["is_achiral_or_racemate"]),
    }
    if need_v1_1:
        v1r = v1_1p.compute_molecule_r3d_v1_1(smiles, target_ph=7.4, seed=42)
        out["R3D_v1_plusQ"] = v1r["R3D_v1_plusQ"].astype(np.float64)
        out["S_2D"] = v1r["S_2D"].astype(np.float64)
        out["C_charge"] = v1r["C_charge"].astype(np.float64)
        out["GEOM_v2b"] = v1r["GEOM_v2b"].astype(np.float64)
    return idx, out


def full_rbf_unit_diag(X: np.ndarray, zscore: bool = True, nonzero_median: bool = False) -> np.ndarray:
    if zscore:
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd[sd < 1e-12] = 1.0
        Xn = (X - mu) / sd
    else:
        Xn = X
    d2 = cdist(Xn, Xn, metric="sqeuclidean")
    iu, ju = np.triu_indices(len(Xn), k=1)
    vals = d2[iu, ju]
    if nonzero_median:
        nz = vals[vals > 1e-12]
        med = float(np.median(nz)) if len(nz) > 0 else 1.0
    else:
        med = float(np.median(vals))
    bw = max(med, 1e-6)
    K = np.exp(-d2 / (2.0 * bw))
    K = 0.5 * (K + K.T)
    np.fill_diagonal(K, 1.0)
    return K


def full_2d_e7c_unit_diag(items: List[Dict[str, Any]]) -> np.ndarray:
    f2 = compute_2d_features_v1(items)
    D = f2["RDKit15"]
    mu = D.mean(axis=0, keepdims=True)
    sd = np.maximum(D.std(axis=0, keepdims=True), 1e-6)
    Dn = (D - mu) / sd
    sd_k = np.exp(-cdist(Dn, Dn, "sqeuclidean") / (2.0 * 15.0))
    K = 0.45 * f2["T4"] + 0.25 * f2["T6"] + 0.20 * f2["TM"] + 0.10 * sd_k
    K = 0.5 * (K + K.T)
    np.fill_diagonal(K, 1.0)
    return K


def process_cohort(
    tag: str,
    items: List[Dict[str, Any]],
    need_v1_1: bool,
    v1_npz_override: Dict[str, np.ndarray] | None,
    n_workers: int,
    v1_ik_lookup: Dict[str, int] | None = None,
    v1_ref_npz: Dict[str, np.ndarray] | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    N = len(items)
    phys_hash = sha256_file(HERE / "r3d_v3_physics.py")
    ckpt_p = CACHE / f"r3d_v3_{tag}_raw_checkpoint.pkl"

    results: List[Dict[str, Any]] | None = None
    if ckpt_p.exists():
        try:
            ck = pickle.loads(ckpt_p.read_bytes())
            if ck.get("N") == N and ck.get("phys_hash") == phys_hash:
                results = ck["results"]
                print(f"\n=== [{tag}] Loaded valid raw checkpoint ({N} molecules) ===", flush=True)
        except Exception:
            results = None

    if results is None:
        print(f"\n=== [{tag}] Processing N={N} molecules (need_v1_1={need_v1_1}, workers={n_workers}) ===", flush=True)
        results = [None] * N  # type: ignore
        tasks = []
        n_reused = 0
        for i, it in enumerate(items):
            ik = it.get("ik27") or it.get("inchikey")
            reuse_idx = v1_ik_lookup.get(ik) if (need_v1_1 and v1_ik_lookup and ik) else None
            tasks.append((i, it["smiles"], bool(need_v1_1 and reuse_idx is None)))
            if reuse_idx is not None:
                n_reused += 1
        if need_v1_1:
            print(f"  [{tag}] Exact ik27 match reusing v1.1 spectra: {n_reused}/{N}; computing fresh v1.1 for {N - n_reused}", flush=True)

        done = 0
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
            futs = [ex.submit(_worker_v3, t) for t in tasks]
            for fut in as_completed(futs):
                idx, out = fut.result()
                if need_v1_1 and "R3D_v1_plusQ" not in out:
                    assert v1_ik_lookup is not None and v1_ref_npz is not None
                    ik = items[idx].get("ik27") or items[idx].get("inchikey")
                    ai = v1_ik_lookup[ik]
                    out["R3D_v1_plusQ"] = v1_ref_npz["R3D_v1_plusQ"][ai].astype(np.float64)
                    out["S_2D"] = v1_ref_npz["S_2D"][ai].astype(np.float64)
                    out["C_charge"] = v1_ref_npz["C_charge"][ai].astype(np.float64)
                    out["GEOM_v2b"] = v1_ref_npz["GEOM_v2b"][ai].astype(np.float64)
                results[idx] = out
                done += 1
                if done % 100 == 0 or done == N:
                    print(f"  [{tag}] {done}/{N} embedded ({time.time() - t0:.1f}s)", flush=True)

        # Save raw checkpoint immediately so CPU embedding work is never lost!
        with open(ckpt_p, "wb") as f:
            pickle.dump({"N": N, "phys_hash": phys_hash, "results": results}, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [{tag}] Saved raw checkpoint -> {ckpt_p.name}", flush=True)

    t_emb = time.time() - t0
    P3D_3D_ens = np.stack([r["P3D_3D_ens_matched"] for r in results], axis=0).astype(np.float64)
    P3D_3D_single = np.stack([r["P3D_3D_single_matched"] for r in results], axis=0).astype(np.float64)
    P3D_3D_flex = np.stack([r["P3D_3D_flex"] for r in results], axis=0).astype(np.float64)
    P3D_4pt_chiral = np.stack([r["P3D_4pt_chiral"] for r in results], axis=0).astype(np.float64)
    P3D_2D_topo = np.stack([r["P3D_2D_topo"] for r in results], axis=0).astype(np.float64)
    median_ratios = np.array([r["median_d3d_over_d2d"] for r in results], dtype=np.float64)
    n_confs_kept = np.array([r["n_confs_kept"] for r in results], dtype=np.int32)
    eff_n_confs = np.array([r["eff_n_confs"] for r in results], dtype=np.float64)
    is_achiral = np.array([r["is_achiral_or_racemate"] for r in results], dtype=bool)
    frames_list = [r["darboux_frames"] for r in results]
    total_frames = sum(len(fl) for fl in frames_list)

    print(
        f"  [{tag}] Descriptors ready in {t_emb:.1f}s | mean_confs={n_confs_kept.mean():.2f} "
        f"(eff={eff_n_confs.mean():.2f}) | total_darboux_frames={total_frames:,} "
        f"| chiral_nonzero={(np.linalg.norm(P3D_4pt_chiral, axis=1) > 1e-8).sum()}/{N}",
        flush=True,
    )

    # Exact Mercer Ruzicka kernels for pharmacophore spectra
    t_k0 = time.time()
    K_P3D_3D_ens = v2p.ruzicka_kernel(P3D_3D_ens)
    K_P3D_3D_single = v2p.ruzicka_kernel(P3D_3D_single)
    K_P3D_3D_flex = v2p.ruzicka_kernel(P3D_3D_flex)
    K_P3D_2D_topo = v2p.ruzicka_kernel(P3D_2D_topo)
    print(f"  [{tag}] Ruzicka kernels computed in {time.time() - t_k0:.1f}s", flush=True)

    # Apple Silicon MPS Darboux-frame 3D molecular field convolution & local alignment kernels (checkpointed!)
    darb_ckpt = CACHE / f"r3d_v3_{tag}_darboux_checkpoint.npz"
    if darb_ckpt.exists():
        dz = np.load(darb_ckpt)
        if dz["K_Darboux_Field_PSD"].shape == (N, N):
            darboux_k = {k: dz[k].astype(np.float64) for k in dz.files}
            t_darboux = 0.0
            print(f"  [{tag}] Loaded valid Darboux checkpoint -> {darb_ckpt.name}", flush=True)
        else:
            darboux_k = None  # type: ignore
    else:
        darboux_k = None  # type: ignore

    if darboux_k is None:
        t_d0 = time.time()
        darboux_k = v3p.compute_darboux_field_kernels(frames_list, use_mps=True, chunk_size=64, verbose=True)
        t_darboux = time.time() - t_d0
        np.savez_compressed(darb_ckpt, **{k: v.astype(np.float64) for k, v in darboux_k.items()})
        print(f"  [{tag}] Darboux MPS kernels computed in {t_darboux:.1f}s & checkpointed", flush=True)

    # Real Cohort-Wide Production Mercer PSD Audit (V3-T4!)
    if need_v1_1:
        X_v1q = np.stack([r["R3D_v1_plusQ"] for r in results], axis=0).astype(np.float64)
        X_s2d = np.stack([r["S_2D"] for r in results], axis=0).astype(np.float64)
        X_cq = np.stack([r["C_charge"] for r in results], axis=0).astype(np.float64)
        X_g2b = np.stack([r["GEOM_v2b"] for r in results], axis=0).astype(np.float64)
    else:
        assert v1_npz_override is not None
        X_v1q = v1_npz_override["R3D_v1_plusQ"].astype(np.float64)
        X_s2d = v1_npz_override["S_2D"].astype(np.float64)
        X_cq = v1_npz_override["C_charge"].astype(np.float64)
        X_g2b = v1_npz_override["GEOM_v2b"].astype(np.float64)

    K_4pt_full = full_rbf_unit_diag(P3D_4pt_chiral, zscore=False, nonzero_median=True)
    K_flex_chiral_full = 0.70 * K_P3D_3D_flex + 0.30 * K_4pt_full
    K_v1q_full = full_rbf_unit_diag(X_v1q, zscore=True, nonzero_median=False)
    K_R3D_v3_strict_PSD_full = (
        0.35 * darboux_k["K_Darboux_Field_PSD"]
        + 0.35 * K_P3D_3D_ens
        + 0.10 * K_flex_chiral_full
        + 0.20 * K_v1q_full
    )
    K_2D_full = full_2d_e7c_unit_diag(items)
    K_pure_schur_strict_PSD = K_2D_full * K_R3D_v3_strict_PSD_full

    mps_fp32_channels = {
        "K_Darboux_Shape_PSD",
        "K_Darboux_ESP_PSD",
        "K_Darboux_Color_PSD",
        "K_Darboux_Field_PSD",
    }
    psd_audit = {}
    min_evec_field_psd = None
    for kname, Kmat in [
        ("K_Darboux_Shape_PSD", darboux_k["K_Darboux_Shape_PSD"]),
        ("K_Darboux_ESP_PSD", darboux_k["K_Darboux_ESP_PSD"]),
        ("K_Darboux_Color_PSD", darboux_k["K_Darboux_Color_PSD"]),
        ("K_Darboux_Field_PSD", darboux_k["K_Darboux_Field_PSD"]),
        ("K_Darboux_Field_Max", darboux_k["K_Darboux_Field_Max"]),
        ("K_P3D_3D_ens", K_P3D_3D_ens),
        ("K_P3D_3D_flex", K_P3D_3D_flex),
        ("K_P3D_2D_topo", K_P3D_2D_topo),
        ("K_4pt_chiral_RBF", K_4pt_full),
        ("K_2D_E7c_full", K_2D_full),
        ("K_R3D_v3_strict_PSD_full", K_R3D_v3_strict_PSD_full),
        ("K_PURE_SCHUR_2D_x_R3D_v3_strict_PSD", K_pure_schur_strict_PSD),
    ]:
        Ks = 0.5 * (Kmat + Kmat.T)
        ev, evec = np.linalg.eigh(Ks)
        if kname == "K_Darboux_Field_PSD":
            min_evec_field_psd = evec[:, 0]
        tol = -1e-6 if kname in mps_fp32_channels else -1e-9
        psd_audit[kname] = {
            "min_eig": float(ev[0]),
            "max_eig": float(ev[-1]),
            "n_neg_lt_m1e9": int(np.sum(ev < -1e-9)),
            "n_neg_lt_m1e6": int(np.sum(ev < -1e-6)),
            "precision_mode": "fp32_mps" if kname in mps_fp32_channels else "fp64_or_combo",
            "tol_used": float(tol),
            "strict_psd_fp64_tol_pass": bool(ev[0] >= -1e-9),
            "strict_psd_pass": bool(ev[0] >= tol),
        }

    # Exact FP64 CPU verification on the top-16 support molecules of the minimum eigenvector of K_Darboux_Field_PSD!
    assert min_evec_field_psd is not None
    top16_idx = sorted(int(i) for i in np.argsort(np.abs(min_evec_field_psd))[-16:])
    fp64_minor_k = v3p.compute_darboux_field_kernels([frames_list[i] for i in top16_idx], use_mps=False, chunk_size=64)
    fp64_minor_audit = {}
    for ch in ("K_Darboux_Shape_PSD", "K_Darboux_ESP_PSD", "K_Darboux_Color_PSD", "K_Darboux_Field_PSD"):
        ev_m = np.linalg.eigvalsh(0.5 * (fp64_minor_k[ch] + fp64_minor_k[ch].T))
        fp64_minor_audit[ch] = {
            "min_eig_fp64_top16_minor": float(ev_m[0]),
            "pass_fp64_1e12": bool(ev_m[0] >= -1e-12),
        }
    fp64_minor_all_pass = all(v["pass_fp64_1e12"] for v in fp64_minor_audit.values())
    print(f"  [{tag}] Exact FP64 CPU Top-16 Min-Eigenvector Minor Audit: all_pass={fp64_minor_all_pass}", flush=True)
    for ch, v in fp64_minor_audit.items():
        print(f"    {ch:38s} (FP64 minor): min_eig={v['min_eig_fp64_top16_minor']:+.3e} pass={v['pass_fp64_1e12']}", flush=True)

    must_pass = [
        "K_Darboux_Shape_PSD",
        "K_Darboux_ESP_PSD",
        "K_Darboux_Color_PSD",
        "K_Darboux_Field_PSD",
        "K_P3D_3D_ens",
        "K_P3D_3D_flex",
        "K_P3D_2D_topo",
        "K_4pt_chiral_RBF",
        "K_2D_E7c_full",
        "K_R3D_v3_strict_PSD_full",
        "K_PURE_SCHUR_2D_x_R3D_v3_strict_PSD",
    ]
    v3_t4_pass = all(psd_audit[k]["strict_psd_pass"] for k in must_pass) and fp64_minor_all_pass
    print(f"  [{tag}] Production {N}x{N} PSD Audit (V3-T4): all_strict_psd_pass={v3_t4_pass}", flush=True)
    for k, v in psd_audit.items():
        print(f"    {k:38s}: min_eig={v['min_eig']:+.3e}  strict_psd={v['strict_psd_pass']} (tol={v['tol_used']:.0e})", flush=True)
    assert v3_t4_pass, f"Cohort {tag} failed strict Mercer PSD gate V3-T4!"

    # Save compact .npz and 2D distance pickle
    save_dict: Dict[str, Any] = {
        "P3D_3D_ens_matched": P3D_3D_ens.astype(np.float32),
        "P3D_3D_single_matched": P3D_3D_single.astype(np.float32),
        "P3D_3D_flex": P3D_3D_flex.astype(np.float32),
        "P3D_4pt_chiral": P3D_4pt_chiral.astype(np.float32),
        "P3D_2D_topo": P3D_2D_topo.astype(np.float32),
        "K_P3D_3D_ens": K_P3D_3D_ens.astype(np.float32),
        "K_P3D_3D_single": K_P3D_3D_single.astype(np.float32),
        "K_P3D_3D_flex": K_P3D_3D_flex.astype(np.float32),
        "K_P3D_2D_topo": K_P3D_2D_topo.astype(np.float32),
        "K_Darboux_Shape_PSD": darboux_k["K_Darboux_Shape_PSD"].astype(np.float32),
        "K_Darboux_ESP_PSD": darboux_k["K_Darboux_ESP_PSD"].astype(np.float32),
        "K_Darboux_Color_PSD": darboux_k["K_Darboux_Color_PSD"].astype(np.float32),
        "K_Darboux_Field_PSD": darboux_k["K_Darboux_Field_PSD"].astype(np.float32),
        "K_Darboux_Field_Max": darboux_k["K_Darboux_Field_Max"].astype(np.float32),
        "median_d3d_over_d2d": median_ratios.astype(np.float32),
        "n_confs_kept": n_confs_kept,
        "eff_n_confs": eff_n_confs.astype(np.float32),
        "is_achiral_or_racemate": is_achiral,
    }
    if need_v1_1:
        save_dict["R3D_v1_plusQ"] = X_v1q.astype(np.float32)
        save_dict["S_2D"] = X_s2d.astype(np.float32)
        save_dict["C_charge"] = X_cq.astype(np.float32)
        save_dict["GEOM_v2b"] = X_g2b.astype(np.float32)

    npz_p = CACHE / f"r3d_v3_{tag}.npz"
    np.savez_compressed(npz_p, **save_dict)

    dist_p = CACHE / f"r3d_v3_{tag}_2d_dist.pkl"
    with open(dist_p, "wb") as f:
        pickle.dump(
            {
                "D_pharm_2d": [r["D_pharm_2d"] for r in results],
                "pharm_fam_ids": [r["pharm_fam_ids"] for r in results],
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    return {
        "N": N,
        "embed_time_s": round(t_emb, 1),
        "darboux_mps_time_s": round(t_darboux, 1),
        "total_time_s": round(time.time() - t0, 1),
        "mean_confs_kept": round(float(n_confs_kept.mean()), 3),
        "median_confs_kept": float(np.median(n_confs_kept)),
        "mean_eff_n_confs": round(float(eff_n_confs.mean()), 3),
        "total_darboux_frames": int(total_frames),
        "median_d3d_over_d2d_global": round(float(np.median(median_ratios)), 4),
        "n_chiral_4pt_nonzero": int((np.linalg.norm(P3D_4pt_chiral, axis=1) > 1e-8).sum()),
        "v3_t4_production_psd_pass": bool(v3_t4_pass),
        "psd_audit": psd_audit,
        "fp64_top16_minor_audit": fp64_minor_audit,
        "fp64_top16_minor_indices": top16_idx,
        "npz_sha256": sha256_file(npz_p),
        "dist_pkl_sha256": sha256_file(dist_p),
    }


def main() -> None:
    t_all = time.time()
    n_workers = min(10, os.cpu_count() or 8)

    # Verify CI gates passed on exact current r3d_v3_physics.py before running cohorts!
    gates = json.loads((HERE / "results_r3d_v3_gates_T1_T8.json").read_text())
    assert gates["all_pass"] is True, "CI gates must ALL PASS before computing cohorts!"
    assert gates["code_hashes"]["r3d_v3_physics_sha256"] == sha256_file(HERE / "r3d_v3_physics.py"), (
        "r3d_v3_physics.py changed since CI gates ran — re-run verify_r3d_v3_gates.py!"
    )

    cohort_a = json.loads((V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())["items"]
    spec_v1_a = dict(np.load(V1_DIR / "cache" / "r3d_v1_1_spectra.npz"))
    a_ik_lookup = {it["inchikey"]: i for i, it in enumerate(cohort_a) if "inchikey" in it}
    cohort_b = json.loads((CACHE / "r3d_v3_single_protein_cohort.json").read_text())["items"]

    prov_b = process_cohort(
        "cohort_b", cohort_b, need_v1_1=True, v1_npz_override=None,
        n_workers=n_workers, v1_ik_lookup=a_ik_lookup, v1_ref_npz=spec_v1_a,
    )
    prov_a = process_cohort(
        "cohort_a", cohort_a, need_v1_1=False, v1_npz_override=spec_v1_a,
        n_workers=n_workers,
    )

    prov = {
        "version": "r3d_v3_cohorts_3.0.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "code_hashes": {
            "prereg_v3_sha256": sha256_file(HERE / "PREREGISTRATION_R3D_v3.md"),
            "r3d_v3_physics_sha256": sha256_file(HERE / "r3d_v3_physics.py"),
            "verify_r3d_v3_gates_sha256": sha256_file(HERE / "verify_r3d_v3_gates.py"),
            "compute_r3d_v3_cohorts_sha256": sha256_file(Path(__file__)),
            "results_r3d_v3_gates_T1_T8_sha256": sha256_file(HERE / "results_r3d_v3_gates_T1_T8.json"),
        },
        "cohort_a": prov_a,
        "cohort_b": prov_b,
    }
    out_p = CACHE / "r3d_v3_provenance.json"
    out_p.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"\n[DONE] Saved provenance -> {out_p} (total {prov['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
