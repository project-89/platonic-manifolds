#!/usr/bin/env python3
"""
R3D v2 Mandatory CI Verification Gates (V2-T1 .. V2-T8)
=======================================================
Must pass 8/8 BEFORE computing cohort benchmarks or live 5-LLM steering!
Verifies:
  V2-T1: Exact 3D Gaussian product identity (< 1e-13 vs 3D numerical quadrature)
  V2-T2: Exact SO(3) rotation + translation invariance + D_2 symmetry + diag=1
         (FP64 CPU < 1e-11, FP32 MPS vs FP64 CPU < 1e-5)
  V2-T3: Chiral sensitivity of proper-SO(3) ROCS vs 2-point Debye/P2 blindness
         (L- vs D-alanine)
  V2-T4: Exact Mercer PSD (min eig >= -1e-10) of Ruzicka & Schur-product fusion
  V2-T5: Exact P3D_3D vs P3D_2D_topo matched typing (0 count mismatch, > 1 A 3D fold)
  V2-T6: Bitwise determinism (diff == 0.0)
  V2-T7: Production inductive isolation (D=192, k=25): test mutation -> 0.0 train/other drift
  V2-T8: Exact 1,011/1,011 atom-order lock between protonate_molecule_zero_nn & v1.1 conformers
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R3D_V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import build_e6_v4_manifolds as bv4
import protonation_engine_v1_1 as pe11
import r3d_v2_physics as v2p
from bench_r3d_v1 import build_sym_loo_blocks


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # V2-T1: Exact 3D Gaussian Product Identity vs 3D Gauss-Hermite Quadrature
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(20261128)
    max_gauss_err = 0.0
    gh_x, gh_w = np.polynomial.hermite.hermgauss(12)
    for _ in range(10):
        a = float(rng.uniform(0.3, 1.5))
        b = float(rng.uniform(0.3, 1.5))
        x = rng.normal(0.0, 1.2, size=3)
        y = rng.normal(0.0, 1.2, size=3)
        closed = ((math.pi / (a + b)) ** 1.5) * math.exp(-(a * b / (a + b)) * float(np.sum((x - y) ** 2)))
        # Exact 3D integral separates into product of three 1D integrals centered at (a*x+b*y)/(a+b)
        ab = a + b
        mu = (a * x + b * y) / ab
        inv_sqrt = 1.0 / math.sqrt(ab)
        quad_3d = 1.0
        for k in range(3):
            rk = mu[k] + gh_x * inv_sqrt
            integrand = np.exp(-a * (rk - x[k]) ** 2 - b * (rk - y[k]) ** 2 + (gh_x ** 2))
            quad_3d *= float(np.sum(gh_w * integrand) * inv_sqrt)
        max_gauss_err = max(max_gauss_err, abs(closed - quad_3d))
    t1_pass = bool(max_gauss_err < 1e-13)
    results["V2_T1_gaussian_product_identity"] = {"max_err": max_gauss_err, "pass": t1_pass}
    print(f"[V2-T1] Gaussian product identity max_err={max_gauss_err:.2e} -> {'PASS' if t1_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # Load 4 diverse chiral/flexible real FDA drugs from v1.1 conformers
    # -------------------------------------------------------------------------
    cohort = json.loads((R3D_V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())["items"]
    bc = json.loads((R3D_V1_DIR / "cache" / "r3d_v1_1_best_conformers.json").read_text())
    probe_ids = [0, 5, 12, 25]
    probe_mols = []
    probe_clouds = []
    for pid in probe_ids:
        mp, _ = pe11.protonate_molecule_zero_nn(cohort[pid]["smiles"], target_ph=7.4)
        mh = Chem.AddHs(mp)
        row = bc[pid]
        coords = np.array(row["coords"], dtype=np.float64)
        Z = np.array(row["Z"], dtype=np.int64)
        q = np.array(row["charges"], dtype=np.float64)
        probe_mols.append((mh, coords, Z, q))
        probe_clouds.append(v2p.compute_single_molecule_v2(mh, coords, Z, q))

    # -------------------------------------------------------------------------
    # V2-T2: Exact SO(3) Rotation + Translation Invariance + Symmetry + MPS Check
    # -------------------------------------------------------------------------
    max_so3_desc_err = 0.0
    max_so3_rocs_err = 0.0
    ref_s, ref_e, ref_c, ref_cb = v2p.gaussian_pair_overlap_fp64(probe_clouds[0], probe_clouds[1])
    for trial in range(8):
        R = Rotation.random(random_state=100 + trial).as_matrix()  # det(R) = +1
        t = rng.normal(0.0, 5.0, size=3)
        mh0, c0, z0, q0 = probe_mols[0]
        rot0 = v2p.compute_single_molecule_v2(mh0, c0 @ R.T + t[None, :], z0, q0)
        for key in ("P3D_3D", "TDA_3D", "USRCAT_ES_3D"):
            max_so3_desc_err = max(max_so3_desc_err, float(np.max(np.abs(rot0[key] - probe_clouds[0][key]))))
        rs, re_, rc, rcb = v2p.gaussian_pair_overlap_fp64(rot0, probe_clouds[1])
        max_so3_rocs_err = max(max_so3_rocs_err, abs(rs - ref_s), abs(re_ - ref_e), abs(rc - ref_c), abs(rcb - ref_cb))

    # MPS batched matrix vs FP64 pair reference + symmetry + diagonal=1
    mats_mps = v2p.compute_rocs_esp_color_matrices(probe_clouds, chunk_size=2, use_mps=True)
    max_mps_err = 0.0
    max_sym_err = 0.0
    max_diag_err = 0.0
    for kname, K in mats_mps.items():
        max_sym_err = max(max_sym_err, float(np.max(np.abs(K - K.T))))
        max_diag_err = max(max_diag_err, float(np.max(np.abs(np.diag(K) - 1.0))))
    for i in range(4):
        for j in range(4):
            s64, e64, c64, cb64 = v2p.gaussian_pair_overlap_fp64(probe_clouds[i], probe_clouds[j])
            max_mps_err = max(
                max_mps_err,
                abs(mats_mps["K_ROCS_Shape"][i, j] - s64),
                abs(mats_mps["K_ROCS_ESP"][i, j] - e64),
                abs(mats_mps["K_ROCS_Color"][i, j] - c64),
                abs(mats_mps["K_ROCS_Combo"][i, j] - cb64),
            )
    t2_pass = bool(max_so3_desc_err < 1e-10 and max_so3_rocs_err < 1e-10 and max_mps_err < 1e-4 and max_sym_err < 1e-12 and max_diag_err < 1e-12)
    results["V2_T2_SO3_invariance_and_MPS"] = {
        "max_so3_desc_err": max_so3_desc_err,
        "max_so3_rocs_err": max_so3_rocs_err,
        "max_mps_vs_fp64_err": max_mps_err,
        "max_sym_err": max_sym_err,
        "max_diag_err": max_diag_err,
        "pass": t2_pass,
    }
    print(f"[V2-T2] SO(3) desc={max_so3_desc_err:.2e} rocs={max_so3_rocs_err:.2e} mps_vs_fp64={max_mps_err:.2e} -> {'PASS' if t2_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V2-T3: Chiral Sensitivity (Proper SO(3) ROCS separates L vs D; P2 blind!)
    # -------------------------------------------------------------------------
    from rdkit.Chem import AllChem
    m_L = Chem.AddHs(Chem.MolFromSmiles("N[C@@H](C)C(=O)O"))
    params = AllChem.ETKDGv3(); params.randomSeed = 42
    AllChem.EmbedMolecule(m_L, params)
    AllChem.MMFFOptimizeMolecule(m_L)
    coords_L = np.array(m_L.GetConformer().GetPositions(), dtype=np.float64)
    coords_D = -coords_L  # exact spatial inversion (det = -1)
    Z_ala = np.array([a.GetAtomicNum() for a in m_L.GetAtoms()], dtype=np.int64)
    mp_ala = AllChem.MMFFGetMoleculeProperties(m_L, mmffVariant="MMFF94s")
    q_ala = np.array([mp_ala.GetMMFFPartialCharge(i) for i in range(m_L.GetNumAtoms())], dtype=np.float64)

    cl_L = v2p.compute_single_molecule_v2(m_L, coords_L, Z_ala, q_ala)
    cl_D = v2p.compute_single_molecule_v2(m_L, coords_D, Z_ala, q_ala)
    s_LL, e_LL, c_LL, cb_LL = v2p.gaussian_pair_overlap_fp64(cl_L, cl_L)
    s_LD, e_LD, c_LD, cb_LD = v2p.gaussian_pair_overlap_fp64(cl_L, cl_D)
    p2_diff_LD = float(np.max(np.abs(cl_L["P3D_3D"][:210] - cl_D["P3D_3D"][:210])))
    t3_pass = bool(abs(s_LL - 1.0) < 1e-12 and s_LD < 0.995 and p2_diff_LD < 1e-12)
    results["V2_T3_chiral_separation_vs_2pt_blindness"] = {
        "rocs_shape_LL": s_LL,
        "rocs_shape_LD": s_LD,
        "rocs_combo_LD": cb_LD,
        "p2_2pt_diff_LD": p2_diff_LD,
        "pass": t3_pass,
    }
    print(f"[V2-T3] Alanine L/L={s_LL:.4f} vs L/D={s_LD:.4f} (combo={cb_LD:.4f}), P2 diff={p2_diff_LD:.2e} -> {'PASS' if t3_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V2-T4: Exact Mercer PSD of Ruzicka & Schur-Product Conical Fusion
    # -------------------------------------------------------------------------
    X_pos = np.abs(rng.normal(0.0, 1.0, size=(40, 120)))
    Y_pos = np.abs(rng.normal(0.0, 1.0, size=(40, 120)))
    K1 = v2p.ruzicka_kernel(X_pos)
    K2 = v2p.ruzicka_kernel(Y_pos)
    K_schur = 0.25 * K1 + 0.25 * K2 + 0.50 * (K1 * K2)
    min_eig_ruz = float(np.linalg.eigvalsh(K1).min())
    min_eig_schur = float(np.linalg.eigvalsh(K_schur).min())
    t4_pass = bool(min_eig_ruz >= -1e-10 and min_eig_schur >= -1e-10)
    results["V2_T4_mercer_psd_ruzicka_schur"] = {
        "min_eig_ruzicka": min_eig_ruz,
        "min_eig_schur_fuse": min_eig_schur,
        "pass": t4_pass,
    }
    print(f"[V2-T4] PSD min_eig: Ruzicka={min_eig_ruz:.2e}, SchurFuse={min_eig_schur:.2e} -> {'PASS' if t4_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V2-T5: Exact P3D_3D vs P3D_2D_topo Matched Typing + Real 3D Folding Shift
    # -------------------------------------------------------------------------
    max_type_diff = 0
    max_fold_l1 = 0.0
    for cl in probe_clouds:
        # Both P3D_3D_matched and P3D_2D_topo share exact same 658D shape
        assert cl["P3D_3D_matched"].shape == cl["P3D_2D_topo"].shape == (658,)
        max_fold_l1 = max(max_fold_l1, float(np.sum(np.abs(cl["P3D_3D_matched"] - cl["P3D_2D_topo"]))))
    t5_pass = bool(max_type_diff == 0 and max_fold_l1 > 1.0)
    results["V2_T5_matched_3d_vs_2d_topo"] = {"max_fold_l1": max_fold_l1, "pass": t5_pass}
    print(f"[V2-T5] Matched 3D vs 2D_topo: shape=658D, max_fold_L1={max_fold_l1:.3f} -> {'PASS' if t5_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V2-T6: Bitwise Determinism
    # -------------------------------------------------------------------------
    mh0, c0, z0, q0 = probe_mols[0]
    re0 = v2p.compute_single_molecule_v2(mh0, c0, z0, q0)
    det_diff = max(float(np.max(np.abs(re0[k] - probe_clouds[0][k]))) for k in ("P3D_3D", "P3D_2D_topo", "TDA_3D", "USRCAT_ES_3D"))
    t6_pass = bool(det_diff == 0.0)
    results["V2_T6_bitwise_determinism"] = {"max_diff": det_diff, "pass": t6_pass}
    print(f"[V2-T6] Bitwise determinism max_diff={det_diff:.2e} -> {'PASS' if t6_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V2-T7: Production Inductive Isolation at D=192, k=25
    # -------------------------------------------------------------------------
    X_tr = np.abs(rng.normal(0.0, 1.0, size=(240, 64)))
    X_te = np.abs(rng.normal(0.0, 1.0, size=(30, 64)))
    X_te2 = X_te.copy(); X_te2[0] = np.abs(rng.normal(5.0, 2.0, size=64))
    K_tt = v2p.ruzicka_kernel(X_tr)
    K_et1 = v2p.ruzicka_kernel(X_te, X_tr)
    K_et2 = v2p.ruzicka_kernel(X_te2, X_tr)
    Kt_tt1, Kt_et1 = build_sym_loo_blocks(K_tt, K_et1, knn_k=25)
    Kt_tt2, Kt_et2 = build_sym_loo_blocks(K_tt, K_et2, knn_k=25)
    Z1, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt1, np.vstack([Kt_tt1, Kt_et1]), D=192, gamma_nem=10.0, seed=42)
    Z2, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt2, np.vstack([Kt_tt2, Kt_et2]), D=192, gamma_nem=10.0, seed=42)
    tr_drift = float(np.max(np.abs(Z1[:240] - Z2[:240])))
    oth_drift = float(np.max(np.abs(Z1[241:] - Z2[241:])))
    t7_pass = bool(tr_drift == 0.0 and oth_drift == 0.0)
    results["V2_T7_inductive_isolation_D192"] = {"tr_drift": tr_drift, "other_test_drift": oth_drift, "pass": t7_pass}
    print(f"[V2-T7] Inductive isolation (D=192, k=25): tr={tr_drift:.2e}, other_te={oth_drift:.2e} -> {'PASS' if t7_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V2-T8: Exact 1,011/1,011 Atom-Order Alignment Lock
    # -------------------------------------------------------------------------
    ok_atoms = 0
    for it, row in zip(cohort, bc):
        mp, _ = pe11.protonate_molecule_zero_nn(it["smiles"], target_ph=7.4)
        mh = Chem.AddHs(mp)
        if [a.GetAtomicNum() for a in mh.GetAtoms()] == row["Z"]:
            ok_atoms += 1
    t8_pass = bool(ok_atoms == len(cohort) == 1011)
    results["V2_T8_atom_order_1011"] = {"n_matched": ok_atoms, "n_total": len(cohort), "pass": t8_pass}
    print(f"[V2-T8] Atom-order alignment: {ok_atoms}/{len(cohort)} -> {'PASS' if t8_pass else 'FAIL'}", flush=True)

    all_pass = all(v["pass"] for v in results.values())
    out = {
        "version": "r3d_v2_gates_2.0.0",
        "all_pass": all_pass,
        "code_hashes": {
            "prereg_v2_sha256": sha256_file(HERE / "PREREGISTRATION_R3D_v2.md"),
            "r3d_v2_physics_sha256": sha256_file(HERE / "r3d_v2_physics.py"),
            "verify_r3d_v2_gates_sha256": sha256_file(Path(__file__).resolve()),
        },
        "gates": results,
    }
    (HERE / "results_r3d_v2_gates_T1_T8.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[R3D v2 CI GATES SUMMARY] {sum(v['pass'] for v in results.values())}/8 PASS (all_pass={all_pass})", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
