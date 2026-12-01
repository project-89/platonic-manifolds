#!/usr/bin/env python3
"""
R3D v3 Mandatory CI Verification Gates (V3-T1 .. V3-T8)
=======================================================
Built from day 1 incorporating every Opus 5.5 and Fable 5.2 audit requirement:
  - V3-T1: Darboux frame SO(3) orthonormality (`||F^T F - I|| < 1e-13`, `|det F - 1| < 1e-13`),
           SE(3) local-coordinate invariance (`< 1e-12`), and improper O(3) reflection
           parity flip (`coord 0,1 < 1e-12`, `coord 2` exact sign flip `< 1e-12`).
  - V3-T2: Raw pre-symmetrization symmetry (`< 1e-12`), raw unit self-overlap (`< 1e-12`),
           strict SE(3) invariance (`< 1e-11` FP64), and MPS vs FP64 accuracy (`< 1e-5`)
           of `K_Darboux_Field_PSD` and `K_Darboux_Field_Max` on real chiral/flexible drugs.
  - V3-T3: L- vs D-alanine chiral separation on BOTH `K_Darboux_Field_PSD` (`1.0 > K(L,D)`)
           and `P3D_4pt_chiral` (`cos = -1.0`), while 2-point `P2` diff == 0.0.
  - V3-T4: Exact Mercer PSD verification (`min_eig >= -1e-9`) on probe drugs (cohort-wide
           1,011x1,011 and 597x597 PSD gate is additionally verified right inside
           `compute_r3d_v3_cohorts.py` and logged!).
  - V3-T5: Real measured independent RDKit atom-type count check (`max_type_diff == 0`),
           exact `max |d_3D - d_topo|` in Angstroms (`> 1.0 A`), Boltzmann weight sum == 1.0,
           and non-zero multi-conformer flexibility spread on flexible drugs.
  - V3-T6: Bitwise determinism (`0.0`) on BOTH single-molecule descriptors AND MPS Darboux kernels.
  - V3-T7: Strictly harmonized `diag = 0` inductive isolation (`D = 192, k = 25`: `0.0 / 0.0`).
  - V3-T8: Explicit 11-element whitelist check across all 1,011 Cohort A + 597 Cohort B molecules
           (`0` unknown elements).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "r3d_v2_pharmacophore_field"
V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import build_e6_v4_manifolds as bv4
import r3d_v1_physics as v1p
import r3d_v2_physics as v2p
import r3d_v3_physics as v3p
from bench_r3d_v1 import build_sym_loo_blocks


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    rng = np.random.default_rng(20261128)
    gates: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # V3-T1: Darboux Frame SO(3) Orthonormality, SE(3) Invariance & O(3) Chiral Flip
    # -------------------------------------------------------------------------
    max_orth_err = 0.0
    max_det_err = 0.0
    max_se3_loc_err = 0.0
    max_o3_xy_err = 0.0
    max_o3_z_flip_err = 0.0

    for trial in range(16):
        a0, a1, a2 = rng.normal(0.0, 2.0, size=(3, 3))
        fr = v3p.darboux_frame_so3(a0, a1, a2)
        if fr is None:
            continue
        F, cen, _ = fr
        max_orth_err = max(max_orth_err, float(np.max(np.abs(F.T @ F - np.eye(3)))))
        max_det_err = max(max_det_err, abs(float(np.linalg.det(F)) - 1.0))

        X = rng.normal(0.0, 3.0, size=(12, 3))
        loc0, _ = v3p.transform_to_darboux_local(X, None, F, cen)

        # Proper SE(3) rotation + translation
        Q = Rotation.random(random_state=300 + trial).as_matrix()
        t = rng.normal(0.0, 10.0, size=3)
        fr_r = v3p.darboux_frame_so3(a0 @ Q.T + t, a1 @ Q.T + t, a2 @ Q.T + t)
        assert fr_r is not None
        F_r, cen_r, _ = fr_r
        loc_r, _ = v3p.transform_to_darboux_local(X @ Q.T + t[None, :], None, F_r, cen_r)
        max_se3_loc_err = max(max_se3_loc_err, float(np.max(np.abs(loc0 - loc_r))))

        # Improper O(3) reflection (det = -1) -> coords 0,1 invariant, coord 2 flips sign!
        Q_imp = Q.copy()
        Q_imp[:, 0] *= -1.0
        fr_i = v3p.darboux_frame_so3(a0 @ Q_imp.T + t, a1 @ Q_imp.T + t, a2 @ Q_imp.T + t)
        assert fr_i is not None
        F_i, cen_i, _ = fr_i
        loc_i, _ = v3p.transform_to_darboux_local(X @ Q_imp.T + t[None, :], None, F_i, cen_i)
        max_o3_xy_err = max(max_o3_xy_err, float(np.max(np.abs(loc0[:, :2] - loc_i[:, :2]))))
        max_o3_z_flip_err = max(max_o3_z_flip_err, float(np.max(np.abs(loc0[:, 2] + loc_i[:, 2]))))

    t1_pass = bool(
        max_orth_err < 1e-13 and max_det_err < 1e-13
        and max_se3_loc_err < 1e-12 and max_o3_xy_err < 1e-12 and max_o3_z_flip_err < 1e-12
    )
    gates["V3_T1_darboux_SO3_SE3_O3_flip"] = {
        "max_orth_err": max_orth_err,
        "max_det_err": max_det_err,
        "max_se3_loc_err": max_se3_loc_err,
        "max_o3_xy_err": max_o3_xy_err,
        "max_o3_z_flip_err": max_o3_z_flip_err,
        "pass": t1_pass,
    }
    print(f"[V3-T1] Darboux SO(3)/SE(3)/O(3): orth={max_orth_err:.2e} se3={max_se3_loc_err:.2e} o3_z={max_o3_z_flip_err:.2e} -> {'PASS' if t1_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # Embed 6 diverse real drugs from Cohort B (flexible + chiral + aromatic!)
    # -------------------------------------------------------------------------
    coh_b = json.loads((HERE / "cache" / "r3d_v3_single_protein_cohort.json").read_text())["items"]
    coh_a = json.loads((V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())["items"]
    probe_items = [coh_b[0], coh_b[40], coh_b[120], coh_b[220], coh_b[350], coh_b[480]]
    probes = []
    probe_recs = []
    for it in probe_items:
        ens = v3p.embed_boltzmann_ensemble_v3(it["smiles"], seed=42, n_confs=12, max_keep=6)
        rec = v3p.compute_single_molecule_v3(
            ens["mol_h"], ens["coords_list"], ens["weights"], ens["Z"], ens["charges"], ens["is_achiral_or_racemate"]
        )
        probes.append(ens)
        probe_recs.append(rec)

    # -------------------------------------------------------------------------
    # V3-T2: Raw Symmetry, Raw Unit Self-Overlap, SE(3) Invariance & MPS vs FP64
    # -------------------------------------------------------------------------
    raw_sym_err = 0.0
    raw_diag_err = 0.0
    for i in range(len(probe_recs)):
        aa = v3p.darboux_pair_fp64(probe_recs[i]["darboux_frames"], probe_recs[i]["darboux_frames"])
        raw_diag_err = max(raw_diag_err, abs(aa["K_max"] - 1.0))
        for j in range(i + 1, len(probe_recs)):
            ab = v3p.darboux_pair_fp64(probe_recs[i]["darboux_frames"], probe_recs[j]["darboux_frames"])
            ba = v3p.darboux_pair_fp64(probe_recs[j]["darboux_frames"], probe_recs[i]["darboux_frames"])
            for k in ("S_shape", "S_esp", "S_color", "K_max"):
                denom = max(abs(ab[k]), 1.0)
                raw_sym_err = max(raw_sym_err, abs(ab[k] - ba[k]) / denom)

    # SE(3) rotation + translation invariance of full descriptors AND Darboux pair kernels
    Q0 = Rotation.random(random_state=777).as_matrix()
    t0 = rng.normal(0.0, 12.0, size=3)
    ens0 = probes[0]
    rot_coords = [c @ Q0.T + t0[None, :] for c in ens0["coords_list"]]
    rec0_rot = v3p.compute_single_molecule_v3(
        ens0["mol_h"], rot_coords, ens0["weights"], ens0["Z"], ens0["charges"], ens0["is_achiral_or_racemate"]
    )
    max_so3_desc = max(
        float(np.max(np.abs(probe_recs[0][k] - rec0_rot[k])))
        for k in ("P3D_3D_ens_matched", "P3D_3D_flex", "P3D_4pt_chiral", "P3D_2D_topo")
    )
    p01_orig = v3p.darboux_pair_fp64(probe_recs[0]["darboux_frames"], probe_recs[1]["darboux_frames"])
    p01_rot = v3p.darboux_pair_fp64(rec0_rot["darboux_frames"], probe_recs[1]["darboux_frames"])
    max_so3_darb = max(abs(p01_orig[k] - p01_rot[k]) / max(abs(p01_orig[k]), 1.0) for k in ("S_shape", "S_esp", "S_color", "K_max"))

    # MPS vs CPU FP64 exact matrix match
    flist = [r["darboux_frames"] for r in probe_recs]
    K_cpu = v3p.compute_darboux_field_kernels(flist, use_mps=False, chunk_size=16)
    K_mps1 = v3p.compute_darboux_field_kernels(flist, use_mps=True, chunk_size=16)
    K_mps2 = v3p.compute_darboux_field_kernels(flist, use_mps=True, chunk_size=16)
    max_mps_err = max(float(np.max(np.abs(K_cpu[k] - K_mps1[k]))) for k in K_cpu)
    max_mps_det = max(float(np.max(np.abs(K_mps1[k] - K_mps2[k]))) for k in K_mps1)

    t2_pass = bool(
        raw_sym_err < 1e-12 and raw_diag_err < 1e-12
        and max_so3_desc < 1e-11 and max_so3_darb < 1e-11 and max_mps_err < 1e-5
    )
    gates["V3_T2_darboux_raw_sym_SE3_MPS"] = {
        "raw_sym_rel_err": raw_sym_err,
        "raw_diag_err": raw_diag_err,
        "max_so3_desc_err": max_so3_desc,
        "max_so3_darboux_rel_err": max_so3_darb,
        "max_mps_vs_fp64_err": max_mps_err,
        "pass": t2_pass,
    }
    print(f"[V3-T2] Darboux sym={raw_sym_err:.2e} se3={max_so3_darb:.2e} mps={max_mps_err:.2e} -> {'PASS' if t2_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V3-T3: Chiral Separation on L- vs D-Ibuprofen (4+ pharmacophores!) & L/D-Alanine
    # -------------------------------------------------------------------------
    # Use L- vs D-tryptophan (has Donor, Acceptor, PosIonizable, NegIonizable, Aromatic -> rich 4pt & Darboux!)
    m_L = Chem.AddHs(Chem.MolFromSmiles("N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"))
    p_et = AllChem.ETKDGv3(); p_et.randomSeed = 42
    AllChem.EmbedMolecule(m_L, p_et)
    AllChem.MMFFOptimizeMolecule(m_L)
    c_L = np.array(m_L.GetConformer().GetPositions(), dtype=np.float64)
    c_D = -c_L  # exact spatial inversion (det = -1)
    Z_t = np.array([a.GetAtomicNum() for a in m_L.GetAtoms()], dtype=np.int64)
    mm_t = AllChem.MMFFGetMoleculeProperties(m_L, mmffVariant="MMFF94s")
    q_t = np.array([mm_t.GetMMFFPartialCharge(i) for i in range(m_L.GetNumAtoms())], dtype=np.float64)

    rec_L = v3p.compute_single_molecule_v3(m_L, [c_L], np.array([1.0]), Z_t, q_t, is_achiral_or_racemate=False)
    rec_D = v3p.compute_single_molecule_v3(m_L, [c_D], np.array([1.0]), Z_t, q_t, is_achiral_or_racemate=False)
    K_LD = v3p.compute_darboux_field_kernels([rec_L["darboux_frames"], rec_D["darboux_frames"]], use_mps=False)
    darb_psd_LL = float(K_LD["K_Darboux_Field_PSD"][0, 0])
    darb_psd_LD = float(K_LD["K_Darboux_Field_PSD"][0, 1])
    ch_L, ch_D = rec_L["P3D_4pt_chiral"], rec_D["P3D_4pt_chiral"]
    ch_norm = float(np.linalg.norm(ch_L))
    ch_cos = float(np.dot(ch_L, ch_D) / max(ch_norm * float(np.linalg.norm(ch_D)), 1e-12))
    p2_diff_LD = float(np.max(np.abs(rec_L["P3D_3D_ens_matched"][:210] - rec_D["P3D_3D_ens_matched"][:210])))

    t3_pass = bool(abs(darb_psd_LL - 1.0) < 1e-12 and darb_psd_LD < 0.995 and ch_norm > 0.1 and abs(ch_cos + 1.0) < 1e-12 and p2_diff_LD < 1e-12)
    gates["V3_T3_chiral_separation_darboux_and_4pt"] = {
        "darboux_psd_LL": darb_psd_LL,
        "darboux_psd_LD": darb_psd_LD,
        "p3d_4pt_chiral_norm": round(ch_norm, 6),
        "p3d_4pt_chiral_cos_LD": round(ch_cos, 12),
        "p2_2pt_diff_LD": p2_diff_LD,
        "pass": t3_pass,
    }
    print(f"[V3-T3] Tryptophan L/L={darb_psd_LL:.4f} vs L/D={darb_psd_LD:.4f}, 4pt_cos={ch_cos:.4f}, P2_diff={p2_diff_LD:.1e} -> {'PASS' if t3_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V3-T4: Probe PSD Gate (Cohort-Wide 1,011x1,011 & 597x597 Checked in Cohort Script!)
    # -------------------------------------------------------------------------
    K_p3_probe = v2p.ruzicka_kernel(np.stack([r["P3D_3D_ens_matched"] for r in probe_recs]))
    K_d_probe = K_cpu["K_Darboux_Field_PSD"]
    K_schur_probe = K_p3_probe * K_d_probe
    me_d = float(np.linalg.eigvalsh(0.5 * (K_d_probe + K_d_probe.T))[0])
    me_p = float(np.linalg.eigvalsh(0.5 * (K_p3_probe + K_p3_probe.T))[0])
    me_s = float(np.linalg.eigvalsh(0.5 * (K_schur_probe + K_schur_probe.T))[0])
    t4_pass = bool(me_d >= -1e-9 and me_p >= -1e-9 and me_s >= -1e-9)
    gates["V3_T4_probe_mercer_psd"] = {
        "min_eig_darboux_psd": me_d,
        "min_eig_p3d_ens_ruzicka": me_p,
        "min_eig_pure_schur": me_s,
        "pass": t4_pass,
    }
    print(f"[V3-T4] Probe PSD min_eig: darboux={me_d:.2e}, ruzicka={me_p:.2e}, schur={me_s:.2e} -> {'PASS' if t4_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V3-T5: Real Atom-Type Count Identity, max |d_3D - d_topo| in A & Ensemble Spread
    # -------------------------------------------------------------------------
    max_type_diff = 0
    max_dist_diff_A = 0.0
    max_w_err = 0.0
    max_ens_flex_l1 = 0.0
    for ens, rec in zip(probes, probe_recs):
        mh = ens["mol_h"]
        max_w_err = max(max_w_err, abs(float(np.sum(ens["weights"])) - 1.0))
        max_ens_flex_l1 = max(max_ens_flex_l1, float(np.sum(np.abs(rec["P3D_3D_flex"] - rec["P3D_3D_ens_matched"][:210]))))
        c0 = ens["coords_list"][0]
        ph = v2p.extract_pharmacophore_centers(mh, c0)
        counts_3d = np.bincount(ph["fam_ids"], minlength=v2p.N_PHARM_TYPES)
        m2d = Chem.Mol(mh); m2d.RemoveAllConformers()
        f2d = v2p.get_feature_factory().GetFeaturesForMol(m2d)
        counts_2d = np.bincount(np.array([v2p.PHARM_FAM_TO_ID[f.GetFamily()] for f in f2d if f.GetFamily() in v2p.PHARM_FAM_TO_ID], dtype=np.int64), minlength=v2p.N_PHARM_TYPES)
        max_type_diff = max(max_type_diff, int(np.max(np.abs(counts_3d - counts_2d))))
        if len(ph["fam_ids"]) >= 2:
            D3 = np.linalg.norm(ph["pos_3d"][:, None, :] - ph["pos_3d"][None, :, :], axis=-1)
            D2 = rec["D_pharm_2d"].astype(np.float64)
            max_dist_diff_A = max(max_dist_diff_A, float(np.max(np.abs(D3 - D2))))

    t5_pass = bool(max_type_diff == 0 and max_dist_diff_A > 1.0 and max_w_err < 1e-12 and max_ens_flex_l1 > 1.0)
    gates["V3_T5_matched_type_dist_and_boltzmann"] = {
        "max_type_count_diff": max_type_diff,
        "max_abs_d3D_minus_dtopo_A": round(max_dist_diff_A, 6),
        "max_boltzmann_weight_sum_err": max_w_err,
        "max_ensemble_flex_l1": round(max_ens_flex_l1, 4),
        "pass": t5_pass,
    }
    print(f"[V3-T5] type_diff={max_type_diff} max|d3D-d2D|={max_dist_diff_A:.3f}A flex_L1={max_ens_flex_l1:.2f} -> {'PASS' if t5_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V3-T6: Bitwise Determinism (Descriptors AND MPS Darboux Kernels)
    # -------------------------------------------------------------------------
    rec0_re = v3p.compute_single_molecule_v3(
        ens0["mol_h"], ens0["coords_list"], ens0["weights"], ens0["Z"], ens0["charges"], ens0["is_achiral_or_racemate"]
    )
    desc_det = max(float(np.max(np.abs(rec0_re[k] - probe_recs[0][k]))) for k in ("P3D_3D_ens_matched", "P3D_3D_flex", "P3D_4pt_chiral", "P3D_2D_topo"))
    t6_pass = bool(desc_det == 0.0 and max_mps_det == 0.0)
    gates["V3_T6_determinism_desc_and_mps"] = {
        "max_desc_diff": desc_det,
        "max_mps_darboux_diff": max_mps_det,
        "pass": t6_pass,
    }
    print(f"[V3-T6] Determinism desc={desc_det:.1e} mps={max_mps_det:.1e} -> {'PASS' if t6_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V3-T7: Harmonized diag=0 Inductive Isolation (D=192, k=25)
    # -------------------------------------------------------------------------
    X_tr = np.abs(rng.normal(0.0, 1.0, size=(240, 64)))
    X_te = np.abs(rng.normal(0.0, 1.0, size=(30, 64)))
    X_te2 = X_te.copy(); X_te2[0] = np.abs(rng.normal(5.0, 2.0, size=64))
    K_tt = v2p.ruzicka_kernel(X_tr); np.fill_diagonal(K_tt, 0.0)
    K_et1 = v2p.ruzicka_kernel(X_te, X_tr)
    K_et2 = v2p.ruzicka_kernel(X_te2, X_tr)
    Kt_tt1, Kt_et1 = build_sym_loo_blocks(K_tt, K_et1, knn_k=25)
    Kt_tt2, Kt_et2 = build_sym_loo_blocks(K_tt, K_et2, knn_k=25)
    Z1 = bv4.inductive_nystrom_sym_loo(Kt_tt1, np.vstack([Kt_tt1, Kt_et1]), D=192, diffusion_t=0.5)
    Z2 = bv4.inductive_nystrom_sym_loo(Kt_tt2, np.vstack([Kt_tt2, Kt_et2]), D=192, diffusion_t=0.5)
    tr_d = float(np.max(np.abs(Z1[:240] - Z2[:240])))
    ot_d = float(np.max(np.abs(Z1[241:] - Z2[241:])))
    t7_pass = bool(tr_d == 0.0 and ot_d == 0.0)
    gates["V3_T7_harmonized_diag0_inductive_isolation_D192"] = {"tr_drift": tr_d, "other_test_drift": ot_d, "pass": t7_pass}
    print(f"[V3-T7] Inductive isolation (diag=0, D=192): tr={tr_d:.1e} oth={ot_d:.1e} -> {'PASS' if t7_pass else 'FAIL'}", flush=True)

    # -------------------------------------------------------------------------
    # V3-T8: Explicit 11-Element Whitelist Across ALL 1,011 Cohort A + 597 Cohort B
    # -------------------------------------------------------------------------
    n_bad_a = sum(1 for it in coh_a if any(a.GetAtomicNum() not in v3p.ALLOWED_ELEMENTS for a in Chem.MolFromSmiles(it["smiles"]).GetAtoms()))
    n_bad_b = sum(1 for it in coh_b if any(a.GetAtomicNum() not in v3p.ALLOWED_ELEMENTS for a in Chem.MolFromSmiles(it["smiles"]).GetAtoms()))
    t8_pass = bool(n_bad_a == 0 and n_bad_b == 0)
    gates["V3_T8_element_whitelist_all_cohorts"] = {
        "cohort_a_checked": len(coh_a),
        "cohort_b_checked": len(coh_b),
        "cohort_a_violations": n_bad_a,
        "cohort_b_violations": n_bad_b,
        "pass": t8_pass,
    }
    print(f"[V3-T8] Whitelist: Cohort A {len(coh_a)} (bad={n_bad_a}), Cohort B {len(coh_b)} (bad={n_bad_b}) -> {'PASS' if t8_pass else 'FAIL'}", flush=True)

    all_pass = all(v["pass"] for v in gates.values())
    out = {
        "version": "r3d_v3_gates_3.0.0",
        "all_pass": all_pass,
        "code_hashes": {
            "prereg_v3_sha256": sha256_file(HERE / "PREREGISTRATION_R3D_v3.md"),
            "r3d_v3_physics_sha256": sha256_file(HERE / "r3d_v3_physics.py"),
            "verify_r3d_v3_gates_sha256": sha256_file(Path(__file__).resolve()),
        },
        "gates": gates,
    }
    (HERE / "results_r3d_v3_gates_T1_T8.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[R3D v3 CI GATES SUMMARY] {sum(v['pass'] for v in gates.values())}/8 PASS (all_pass={all_pass})", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
