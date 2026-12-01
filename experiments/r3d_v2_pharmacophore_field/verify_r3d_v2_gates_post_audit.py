#!/usr/bin/env python3
"""
Post-Audit Mandatory Gate Verification for R3D v2 (Remediating Opus P0-1, P1-12, P2-9..12)
===========================================================================================
Preserves `verify_r3d_v2_gates.py` and `results_r3d_v2_gates_T1_T8.json` untouched on disk!
Executes every single measurement required by the Opus R3D v2 adversarial audit:
  - V2-T1 (P2-12): Independent unshifted 3D uniform Cartesian quadrature directly testing
    production `r2p.gaussian_pair_overlap_fp64` (no product-center coordinate shift!).
  - V2-T2 (P2-10): Raw pre-symmetrization symmetry `|K_raw(A,B) - K_raw(B,A)|` and raw
    unit self-overlap `|K_raw(A,A) - 1|` via `gaussian_pair_overlap_fp64`, plus strict
    prereg SO(3) thresholds (`< 1e-11` CPU FP64, `< 1e-5` MPS).
  - V2-T4 (P1-12): EXACT eigenvalue spectra (`min_eig`) on the REAL 1,011 x 1,011 production
    matrices (`K_P3D_3D`, `K_P3D_2D_topo`, `K_ROCS_Shape`, `K_ROCS_ESP`, `K_ROCS_Color`,
    `K_ROCS_Combo`, `K_2D_E7c`, `K_R3D_v2_full`, pure Schur, and ALL 8 conical grid points)
    under BOTH unit-diagonal AND zero-diagonal (LOO) conventions!
  - V2-T5 (P0-1): REAL independent pharmacophore atom-type count comparison between `P3D_3D`
    and `P3D_2D_topo` (`max_type_diff`) AND exact `max |d_3D - d_topo|` in Angstroms across
    all typed feature pairs (`> 1.0 A`, per PREREGISTRATION_R3D_v2.md Section 3).
  - V2-T6 (P2-9): Determinism across repeated calls of BOTH single-molecule descriptors AND
    Apple Silicon MPS `compute_rocs_esp_color_matrices`.
  - V2-T8 (P2-11): Exact 1,011/1,011 verification of atomic numbers `Z`, finite non-degenerate
    3D coordinates `coords` (including covalent bond-length consistency against RDKit bonds!),
    AND exact MMFF94s partial-charge vector `charges` match against `r3d_v1_1_best_conformers.json`.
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
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R3D_V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import r3d_v1_physics as v1p
import r3d_v1_1_physics as v1_1p
import r3d_v2_physics as r2p
from bench_r3d_v1 import compute_2d_features_v1, kernel_2d_e7c_train_only, rbf_kernel_train_only
from protonation_engine_v1_1 import protonate_molecule_zero_nn

SCHUR_GRID = (
    (0.00, 0.25), (0.00, 0.50), (0.00, 0.75), (0.15, 0.35),
    (0.25, 0.25), (0.25, 0.50), (0.35, 0.15), (0.50, 0.00),
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def min_eig_sym(M: np.ndarray) -> float:
    A = 0.5 * (M + M.T)
    return float(np.linalg.eigvalsh(A)[0])


def main() -> None:
    cohort = json.loads((R3D_V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())
    best_confs = json.loads((R3D_V1_DIR / "cache" / "r3d_v1_1_best_conformers.json").read_text())
    items = cohort["items"]
    v2_data = np.load(HERE / "cache" / "r3d_v2_features_and_kernels.npz")
    spec_v1 = np.load(R3D_V1_DIR / "cache" / "r3d_v1_1_spectra.npz")

    out: Dict[str, Any] = {
        "version": "r3d_v2_gates_post_audit_2.1.0",
        "code_hashes": {
            "prereg_v2_sha256": sha256_file(HERE / "PREREGISTRATION_R3D_v2.md"),
            "r3d_v2_physics_sha256": sha256_file(HERE / "r3d_v2_physics.py"),
            "post_audit_gates_script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "gates": {},
    }

    # -------------------------------------------------------------------------
    # V2-T1 (P2-12): Independent UNSHIFTED uniform 3D Cartesian quadrature directly
    # testing production `r2p.gaussian_pair_overlap_fp64` on a synthetic 2-atom cloud!
    # -------------------------------------------------------------------------
    grid_1d = np.linspace(-7.0, 7.0, 81)
    dx = float(grid_1d[1] - grid_1d[0])
    GX, GY, GZ = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)

    x_a = np.array([[-0.6, 0.2, -0.3], [0.7, -0.4, 0.5]], dtype=np.float64)
    x_b = np.array([[-0.2, 0.5, 0.1], [0.9, -0.1, -0.4]], dtype=np.float64)
    a_a = np.array([0.85, 1.10], dtype=np.float64)
    a_b = np.array([0.95, 0.75], dtype=np.float64)
    q_a = np.array([0.45, -0.35], dtype=np.float64)
    q_b = np.array([-0.25, 0.55], dtype=np.float64)

    def _eval_field(x: np.ndarray, alpha: np.ndarray, w: np.ndarray) -> np.ndarray:
        val = np.zeros(len(pts), dtype=np.float64)
        for i in range(len(x)):
            d2 = np.sum((pts - x[i]) ** 2, axis=1)
            val += w[i] * np.exp(-alpha[i] * d2)
        return val

    fa_s = _eval_field(x_a, a_a, np.full(2, 2.7))
    fb_s = _eval_field(x_b, a_b, np.full(2, 2.7))
    num_Iaa_s = float(np.sum(fa_s * fa_s) * (dx ** 3))
    num_Ibb_s = float(np.sum(fb_s * fb_s) * (dx ** 3))
    num_Iab_s = float(np.sum(fa_s * fb_s) * (dx ** 3))
    # Also evaluate best over 4 proper SO(3) flips via quadrature for exact production comparison
    gamma = r2p.ESP_GAMMA
    fa_e = _eval_field(x_a, np.full(2, gamma), q_a)
    num_Iaa_e = float(np.sum(fa_e * fa_e) * (dx ** 3))
    fb_e_id = _eval_field(x_b, np.full(2, gamma), q_b)
    num_Ibb_e = float(np.sum(fb_e_id * fb_e_id) * (dx ** 3))

    # Non-empty typed pharmacophore centers (Donor + Aromatic with unit plane normals!)
    # so V2-T1 tests Shape + ESP + non-trivial Color + Combo on the independent unshifted 3D grid!
    p_a = np.array([[-0.5, 0.1, 0.2], [0.6, -0.3, -0.1]], dtype=np.float64)
    p_b = np.array([[-0.3, 0.4, 0.0], [0.5, -0.2, 0.3]], dtype=np.float64)
    t_a = np.array([r2p.PHARM_FAM_TO_ID["Donor"], r2p.AROMATIC_TYPE_ID], dtype=np.int64)
    t_b = np.array([r2p.PHARM_FAM_TO_ID["Donor"], r2p.AROMATIC_TYPE_ID], dtype=np.int64)
    n_a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n_b = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.8]], dtype=np.float64)

    # Build minimal cloud dicts matching gaussian_pair_overlap_fp64's exact schema
    ca_syn = {
        "heavy_pos": x_a, "heavy_alpha": a_a, "all_pos": x_a, "all_q": q_a,
        "pharm_pos": p_a, "pharm_type": t_a, "pharm_nrm": n_a,
    }
    cb_syn = {
        "heavy_pos": x_b, "heavy_alpha": a_b, "all_pos": x_b, "all_q": q_b,
        "pharm_pos": p_b, "pharm_type": t_b, "pharm_nrm": n_b,
    }
    s_prod, e_prod, c_prod, cb_prod = r2p.gaussian_pair_overlap_fp64(ca_syn, cb_syn)

    # Exact color overlap on independent unshifted 3D grid:
    # Note production `_color_I` drops the constant `(pi/(2*kappa))^1.5` factor which cancels identically in Tanimoto,
    # so integrating normalized 3D Gaussians `g_i(r) = (2*kappa/pi)^{3/4} exp(-2*kappa ||r - p_i||^2)` matches `exp(-kappa d^2)`!
    # For aromatic pairs, weight by `0.5*(1 + (n_i . n_j)^2)` per PREREGISTRATION Section 1.1.
    c_alpha = 2.0 * r2p.COLOR_KAPPA
    c_norm = (2.0 * c_alpha / math.pi) ** 0.75

    def _color_overlap_grid(pa, ta, na, pb, tb, nb) -> float:
        tot = 0.0
        for i in range(len(ta)):
            gi = c_norm * np.exp(-c_alpha * np.sum((pts - pa[i]) ** 2, axis=1))
            for j in range(len(tb)):
                if ta[i] != tb[j]:
                    continue
                gj = c_norm * np.exp(-c_alpha * np.sum((pts - pb[j]) ** 2, axis=1))
                w_ori = 0.5 * (1.0 + float(np.dot(na[i], nb[j])) ** 2) if ta[i] == r2p.AROMATIC_TYPE_ID else 1.0
                tot += w_ori * float(np.sum(gi * gj) * (dx ** 3))
        return tot

    num_Iaa_c = _color_overlap_grid(p_a, t_a, n_a, p_a, t_a, n_a)
    num_Ibb_c = _color_overlap_grid(p_b, t_b, n_b, p_b, t_b, n_b)

    # Compute exact quadrature across the 4 proper SO(3) flips on unshifted grid
    flips = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    best_s_num, best_e_num, best_c_num, best_cb_num = -1.0, -1.0, -1.0, -1.0
    for fl in flips:
        xb_f = x_b * fl[None, :]
        pb_f = p_b * fl[None, :]
        nb_f = n_b * fl[None, :]
        fbs = _eval_field(xb_f, a_b, np.full(2, 2.7))
        fbe = _eval_field(xb_f, np.full(2, gamma), q_b)
        Iab_s = float(np.sum(fa_s * fbs) * (dx ** 3))
        Iab_e = float(np.sum(fa_e * fbe) * (dx ** 3))
        Iab_c = _color_overlap_grid(p_a, t_a, n_a, pb_f, t_b, nb_f)
        ts = Iab_s / (num_Iaa_s + num_Ibb_s - Iab_s)
        se = 0.5 * (1.0 + 2.0 * Iab_e / (num_Iaa_e + num_Ibb_e))
        tc = Iab_c / (num_Iaa_c + num_Ibb_c - Iab_c)
        best_s_num = max(best_s_num, ts)
        best_e_num = max(best_e_num, se)
        best_c_num = max(best_c_num, tc)
        best_cb_num = max(best_cb_num, 0.30 * ts + 0.30 * se + 0.40 * tc)

    err_s = abs(s_prod - best_s_num)
    err_e = abs(e_prod - best_e_num)
    err_c = abs(c_prod - best_c_num)
    err_cb = abs(cb_prod - best_cb_num)
    out["gates"]["V2_T1_independent_unshifted_quadrature"] = {
        "abs_err_prod_shape_vs_uniform_grid": err_s,
        "abs_err_prod_esp_vs_uniform_grid": err_e,
        "abs_err_prod_color_vs_uniform_grid": err_c,
        "abs_err_prod_combo_vs_uniform_grid": err_cb,
        "grid_spacing_A": dx,
        "pass": bool(err_s < 1e-8 and err_e < 1e-8 and err_c < 1e-8 and err_cb < 1e-8),
    }

    # -------------------------------------------------------------------------
    # Load 6 diverse probe drugs
    # -------------------------------------------------------------------------
    probe_ids = [0, 5, 12, 25, 42, 88]
    probe_mols = []
    probe_clouds = []
    for idx in probe_ids:
        it = items[idx]
        row = best_confs[idx]
        mp, _ = protonate_molecule_zero_nn(it["smiles"], target_ph=7.4)
        mh = Chem.AddHs(mp)
        coords = np.asarray(row["coords"], dtype=np.float64)
        Z = np.asarray(row["Z"], dtype=np.int64)
        q = np.asarray(row["charges"], dtype=np.float64)
        probe_mols.append((mh, coords, Z, q))
        probe_clouds.append(r2p.compute_single_molecule_v2(mh, coords, Z, q))

    # -------------------------------------------------------------------------
    # V2-T2 (P2-10): Raw pre-symmetrization symmetry + unit self-overlap + strict prereg SO(3)
    # -------------------------------------------------------------------------
    raw_sym_err = 0.0
    for i in range(len(probe_clouds)):
        for j in range(i + 1, len(probe_clouds)):
            ab = r2p.gaussian_pair_overlap_fp64(probe_clouds[i], probe_clouds[j])
            ba = r2p.gaussian_pair_overlap_fp64(probe_clouds[j], probe_clouds[i])
            raw_sym_err = max(raw_sym_err, max(abs(x - y) for x, y in zip(ab, ba)))

    raw_diag_err = 0.0
    for ca in probe_clouds:
        aa = r2p.gaussian_pair_overlap_fp64(ca, ca)
        raw_diag_err = max(raw_diag_err, max(abs(x - 1.0) for x in aa))

    rng = np.random.default_rng(20261128)
    max_so3_desc = 0.0
    max_so3_rocs = 0.0
    ref_01 = r2p.gaussian_pair_overlap_fp64(probe_clouds[0], probe_clouds[1])
    mh0, c0, z0, q0 = probe_mols[0]
    for trial in range(8):
        R = Rotation.random(random_state=100 + trial).as_matrix()
        t = rng.normal(0.0, 5.0, size=3)
        rot0 = r2p.compute_single_molecule_v2(mh0, c0 @ R.T + t[None, :], z0, q0)
        for key in ("P3D_3D", "P3D_3D_matched", "P3D_2D_topo", "TDA_3D", "USRCAT_ES_3D"):
            max_so3_desc = max(max_so3_desc, float(np.max(np.abs(rot0[key] - probe_clouds[0][key]))))
        r01 = r2p.gaussian_pair_overlap_fp64(rot0, probe_clouds[1])
        max_so3_rocs = max(max_so3_rocs, max(abs(x - y) for x, y in zip(r01, ref_01)))

    mats_mps_1 = r2p.compute_rocs_esp_color_matrices(probe_clouds, chunk_size=3, use_mps=True)
    mats_mps_2 = r2p.compute_rocs_esp_color_matrices(probe_clouds, chunk_size=3, use_mps=True)
    max_mps_vs_fp64 = 0.0
    for i in range(len(probe_clouds)):
        for j in range(len(probe_clouds)):
            s64, e64, c64, cb64 = r2p.gaussian_pair_overlap_fp64(probe_clouds[i], probe_clouds[j])
            max_mps_vs_fp64 = max(
                max_mps_vs_fp64,
                abs(mats_mps_1["K_ROCS_Shape"][i, j] - s64),
                abs(mats_mps_1["K_ROCS_ESP"][i, j] - e64),
                abs(mats_mps_1["K_ROCS_Color"][i, j] - c64),
                abs(mats_mps_1["K_ROCS_Combo"][i, j] - cb64),
            )
    max_mps_det = max(float(np.max(np.abs(mats_mps_1[k] - mats_mps_2[k]))) for k in mats_mps_1)

    out["gates"]["V2_T2_raw_sym_diag_and_strict_SO3"] = {
        "raw_pre_symmetrization_err": raw_sym_err,
        "raw_pre_fill_diag_err": raw_diag_err,
        "max_so3_desc_err_fp64": max_so3_desc,
        "max_so3_rocs_err_fp64": max_so3_rocs,
        "max_mps_vs_fp64_err": max_mps_vs_fp64,
        "pass": bool(raw_sym_err < 1e-13 and raw_diag_err < 1e-13 and max_so3_desc < 1e-11 and max_so3_rocs < 1e-11 and max_mps_vs_fp64 < 1e-5),
    }

    # -------------------------------------------------------------------------
    # V2-T4 (P1-12): REAL 1,011 x 1,011 PRODUCTION KERNEL EIGENVALUE AUDIT!
    # -------------------------------------------------------------------------
    N = len(items)
    feat2d = compute_2d_features_v1(items)
    all_idx = np.arange(N)
    K2_loo, _ = kernel_2d_e7c_train_only(feat2d, all_idx, all_idx[:1])
    K2_unit = K2_loo.copy(); np.fill_diagonal(K2_unit, 1.0)

    X_tu = np.hstack([v2_data["TDA_3D"], v2_data["USRCAT_ES_3D"]]).astype(np.float64)
    K_tu_loo, _ = rbf_kernel_train_only(X_tu, X_tu[:1], zscore=True)
    K_tu_unit = K_tu_loo.copy(); np.fill_diagonal(K_tu_unit, 1.0)
    K_v1_loo, _ = rbf_kernel_train_only(spec_v1["R3D_v1_plusQ"].astype(np.float64), spec_v1["R3D_v1_plusQ"][:1].astype(np.float64), zscore=True)
    K_v1_unit = K_v1_loo.copy(); np.fill_diagonal(K_v1_unit, 1.0)

    K_rocs_shape = v2_data["K_ROCS_Shape"].astype(np.float64)
    K_rocs_esp = v2_data["K_ROCS_ESP"].astype(np.float64)
    K_rocs_color = v2_data["K_ROCS_Color"].astype(np.float64)
    K_rocs_combo = v2_data["K_ROCS_Combo"].astype(np.float64)
    K_p3d_3d = v2_data["K_P3D_3D"].astype(np.float64)
    K_p3d_2d = v2_data["K_P3D_2D_topo"].astype(np.float64)

    K_v2_unit = 0.30 * K_rocs_combo + 0.30 * K_p3d_3d + 0.15 * K_tu_unit + 0.25 * K_v1_unit
    K_v2_prod_mixed = 0.30 * K_rocs_combo + 0.30 * K_p3d_3d + 0.15 * K_tu_loo + 0.25 * K_v1_loo

    psd_audit: Dict[str, Any] = {
        "K_P3D_3D_Ruzicka_1011_unit_diag": round(min_eig_sym(K_p3d_3d), 6),
        "K_P3D_2D_topo_Ruzicka_1011_unit_diag": round(min_eig_sym(K_p3d_2d), 6),
        "K_TDA_USRCAT_RBF_1011_unit_diag": round(min_eig_sym(K_tu_unit), 6),
        "K_R3D_v1_plusQ_RBF_1011_unit_diag": round(min_eig_sym(K_v1_unit), 6),
        "K_2D_E7c_1011_unit_diag": round(min_eig_sym(K2_unit), 6),
        "K_ROCS_Shape_4flip_max_1011_unit_diag": round(min_eig_sym(K_rocs_shape), 6),
        "K_ROCS_ESP_4flip_max_1011_unit_diag": round(min_eig_sym(K_rocs_esp), 6),
        "K_ROCS_Color_4flip_max_1011_unit_diag": round(min_eig_sym(K_rocs_color), 6),
        "K_ROCS_Combo_4flip_max_1011_unit_diag": round(min_eig_sym(K_rocs_combo), 6),
        "K_R3D_v2_full_1011_unit_diag": round(min_eig_sym(K_v2_unit), 6),
        "K_PURE_SCHUR_2D_x_P3D_3D_1011_unit_diag": round(min_eig_sym(K2_unit * K_p3d_3d), 6),
        "K_PURE_SCHUR_2D_x_R3D_v1_1011_unit_diag": round(min_eig_sym(K2_unit * K_v1_unit), 6),
        "K_PURE_SCHUR_2D_x_R3D_v2_1011_unit_diag": round(min_eig_sym(K2_unit * K_v2_unit), 6),
        "K_2D_E7c_1011_zero_diag_LOO": round(min_eig_sym(K2_loo), 6),
        "K_R3D_v2_full_1011_mixed_diag_prod": round(min_eig_sym(K_v2_prod_mixed), 6),
        "grid_8pt_unit_diag_2D_x_R3Dv2_min_eigs": {
            f"wa={wa:.2f}_ws={ws:.2f}": round(min_eig_sym((1 - wa - ws) * K2_unit + wa * K_v2_unit + ws * (K2_unit * K_v2_unit)), 6)
            for wa, ws in SCHUR_GRID
        },
        "grid_8pt_psd_only_2D_x_P3D_min_eigs": {
            f"wa={wa:.2f}_ws={ws:.2f}": round(min_eig_sym((1 - wa - ws) * K2_unit + wa * K_p3d_3d + ws * (K2_unit * K_p3d_3d)), 6)
            for wa, ws in SCHUR_GRID
        },
    }
    out["gates"]["V2_T4_real_1011_production_psd_audit"] = {
        **psd_audit,
        "mercer_components_strictly_psd": bool(
            psd_audit["K_P3D_3D_Ruzicka_1011_unit_diag"] >= -1e-9
            and psd_audit["K_P3D_2D_topo_Ruzicka_1011_unit_diag"] >= -1e-9
            and psd_audit["K_2D_E7c_1011_unit_diag"] >= -1e-9
            and psd_audit["K_PURE_SCHUR_2D_x_P3D_3D_1011_unit_diag"] >= -1e-9
            and psd_audit["K_PURE_SCHUR_2D_x_R3D_v1_1011_unit_diag"] >= -1e-9
        ),
        "rocs_combo_4flip_max_is_psd": bool(psd_audit["K_ROCS_Combo_4flip_max_1011_unit_diag"] >= -1e-9),
        "pure_schur_2D_x_R3D_v2_unit_diag_is_psd": bool(psd_audit["K_PURE_SCHUR_2D_x_R3D_v2_1011_unit_diag"] >= -1e-9),
    }

    # -------------------------------------------------------------------------
    # V2-T5 (P0-1): REAL independent atom-type check AND exact max |d_3D - d_topo| in Angstroms!
    # -------------------------------------------------------------------------
    max_type_diff = 0
    max_dist_diff_A = 0.0
    max_fold_l1 = 0.0
    n_pairs_checked = 0
    for mh, coords, Z, q in probe_mols:
        pharm = r2p.extract_pharmacophore_centers(mh, coords)
        fam_ids = pharm["fam_ids"]
        atom_id_sets = pharm["atom_id_sets"]
        xyz = pharm["pos_3d"]
        counts_3d = np.bincount(fam_ids, minlength=r2p.N_PHARM_TYPES)

        # Independent extraction on coordinate-stripped 2D copy of mh
        mol_2d_copy = Chem.Mol(mh)
        mol_2d_copy.RemoveAllConformers()
        feats_2d = r2p.get_feature_factory().GetFeaturesForMol(mol_2d_copy)
        fam_2d_list = [r2p.PHARM_FAM_TO_ID[f.GetFamily()] for f in feats_2d if f.GetFamily() in r2p.PHARM_FAM_TO_ID]
        counts_2d = np.bincount(np.array(fam_2d_list, dtype=np.int64), minlength=r2p.N_PHARM_TYPES)
        max_type_diff = max(max_type_diff, int(np.max(np.abs(counts_3d - counts_2d))))

        _, D_atom_2d = v1p.build_bond_length_graph_matrix(mh)
        M = len(fam_ids)
        D3 = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        for i in range(M):
            ai = list(atom_id_sets[i])
            for j in range(i + 1, M):
                aj = list(atom_id_sets[j])
                d_ij = float(np.mean(D_atom_2d[np.ix_(ai, aj)]))
                max_dist_diff_A = max(max_dist_diff_A, abs(float(D3[i, j]) - d_ij))
                n_pairs_checked += 1

        cl = r2p.compute_single_molecule_v2(mh, coords, Z, q)
        max_fold_l1 = max(max_fold_l1, float(np.sum(np.abs(cl["P3D_3D_matched"] - cl["P3D_2D_topo"]))))

    out["gates"]["V2_T5_matched_3d_vs_2d_topo_measured"] = {
        "max_type_count_diff_independent_rdkit": max_type_diff,
        "max_abs_d3D_minus_dtopo_A": round(max_dist_diff_A, 6),
        "n_feature_pairs_checked": n_pairs_checked,
        "max_fold_l1": round(max_fold_l1, 6),
        "pass": bool(max_type_diff == 0 and max_dist_diff_A > 1.0),
    }

    # -------------------------------------------------------------------------
    # V2-T6 (P2-9): Determinism of BOTH descriptors AND MPS ROCS matrix!
    # -------------------------------------------------------------------------
    cl_a = r2p.compute_single_molecule_v2(mh0, c0, z0, q0)
    cl_b = r2p.compute_single_molecule_v2(mh0, c0, z0, q0)
    desc_det_diff = max(float(np.max(np.abs(cl_a[k] - cl_b[k]))) for k in ("P3D_3D", "P3D_2D_topo", "TDA_3D", "USRCAT_ES_3D"))
    out["gates"]["V2_T6_determinism_desc_and_mps"] = {
        "max_desc_diff": desc_det_diff,
        "max_mps_rocs_diff": max_mps_det,
        "pass": bool(desc_det_diff == 0.0 and max_mps_det == 0.0),
    }

    # -------------------------------------------------------------------------
    # V2-T8 (P2-11): Full 1,011/1,011 Z + coords (bond-length geometry!) + MMFF94s charges!
    # -------------------------------------------------------------------------
    n_z_ok = 0
    n_bond_ok = 0
    n_q_ok = 0
    max_q_err = 0.0
    max_bond_len = 0.0
    min_bond_len = 99.0
    for it, row in zip(items, best_confs):
        mp_mol, _ = protonate_molecule_zero_nn(it["smiles"], target_ph=7.4)
        mh = Chem.AddHs(mp_mol)
        z_mol = [a.GetAtomicNum() for a in mh.GetAtoms()]
        coords = np.asarray(row["coords"], dtype=np.float64)
        q_saved = np.asarray(row["charges"], dtype=np.float64)
        if z_mol == row["Z"] and coords.shape == (len(z_mol), 3) and np.all(np.isfinite(coords)):
            n_z_ok += 1
        bond_lens = [
            float(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()]))
            for b in mh.GetBonds()
        ]
        if bond_lens:
            bmin, bmax = min(bond_lens), max(bond_lens)
            min_bond_len = min(min_bond_len, bmin)
            max_bond_len = max(max_bond_len, bmax)
            if 0.70 <= bmin and bmax <= 2.60:
                n_bond_ok += 1
        mmff_p = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant="MMFF94s")
        if mmff_p is not None:
            q_raw = np.array([mmff_p.GetMMFFPartialCharge(i) for i in range(mh.GetNumAtoms())], dtype=np.float64)
            q_live = v1_1p.symmetrize_enolate_charges(mh, q_raw)
            q_err = float(np.max(np.abs(q_live - q_saved)))
            max_q_err = max(max_q_err, q_err)
            if q_err < 1e-6:
                n_q_ok += 1

    out["gates"]["V2_T8_full_Z_coords_bonds_charges_1011"] = {
        "n_total": N,
        "n_Z_and_shape_matched": n_z_ok,
        "n_covalent_bond_geometry_matched": n_bond_ok,
        "n_MMFF94s_charges_matched": n_q_ok,
        "min_covalent_bond_A": round(min_bond_len, 4),
        "max_covalent_bond_A": round(max_bond_len, 4),
        "max_charge_abs_err": max_q_err,
        "pass": bool(n_z_ok == N and n_bond_ok == N and n_q_ok == N),
    }

    out["all_remediated_gates_pass"] = all(
        out["gates"][k]["pass"]
        for k in (
            "V2_T1_independent_unshifted_quadrature",
            "V2_T2_raw_sym_diag_and_strict_SO3",
            "V2_T5_matched_3d_vs_2d_topo_measured",
            "V2_T6_determinism_desc_and_mps",
            "V2_T8_full_Z_coords_bonds_charges_1011",
        )
    )
    out_p = HERE / "results_r3d_v2_gates_post_audit.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
