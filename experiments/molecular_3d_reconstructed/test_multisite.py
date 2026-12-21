"""Deterministic unit test suite for M3D-24 (multisite01).

Uses explicit `require()` checks (ZERO bare `assert`s) so every check executes
identically under BOTH `python3 -B` and `python3 -B -O`!
"""
from __future__ import annotations

import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .adapter import require
from .multisite_analyze import _component_permute_Y, _is_mirror_enantiomer_pair
from .multisite_cohort import (
    assign_exact_cip,
    check_tuple_orbit_nonexchangeable,
    classify_multisite_smiles,
    verify_multisite_inputs,
)
from .multisite_physics import (
    CERT_BUDGET_TOL,
    REL_FLOOR_EPS,
    canonicalize_core_tuples,
    compute_equal_component_variances,
    extract_multisite_conformer_features,
    extract_multisite_molecule_features,
    extract_split_chiral_clifford,
    grouped_projected_press_and_grad,
    holm_bonferroni,
    integrate_certified_clr,
    predict_from_state,
    solve_static_joint_opt,
    weighted_stratified_signflip_and_boot,
)
from .ring3d_physics import build_stereo_blind_graph_2d, extract_stereo_blind_cores
from .stereo3d_cohort import _reflect_mol_x


def _embed_one(smi: str, seed: int = 42) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cid = AllChem.EmbedMolecule(mol, params)
    require(cid >= 0, f"Embed failed for {smi}")
    AllChem.MMFFOptimizeMolecule(mol, confId=cid, maxIters=500)
    return mol


def test_1_commit1_inputs_and_cip() -> None:
    entries, sources = verify_multisite_inputs()
    require(len(entries) == 15, f"Expected 15 manifest entries, got {len(entries)}")
    require(len(sources["evaluation_shards_3d_untouched"]) == 39, "Expected 39 untouched shards")
    # Verify exact rdCIPLabeler on an RC molecule and AC molecule
    rc_smi = "C[C@H]1CCC[C@H]1[C@@H](F)CO"
    ch, _ = assign_exact_cip(Chem.MolFromSmiles(rc_smi))
    require(len(ch) == 3, f"Expected 3 CIP centers on RC example, got {ch}")
    cls_rc = classify_multisite_smiles(rc_smi)
    require(cls_rc is not None and cls_rc[0] == "RC", f"Expected RC classification, got {cls_rc}")
    ac_smi = "C/C=C/C[C@@H](F)CO"
    cls_ac = classify_multisite_smiles(ac_smi)
    require(cls_ac is not None and cls_ac[0] == "AC", f"Expected AC classification, got {cls_ac}")
    print("[PASS] test_1_commit1_inputs_and_cip")


def test_2_split_clifford_symmetry_and_ac_zero_ring() -> None:
    # RC molecule has BOTH ring and acyclic chiral centers -> reflection flips BOTH odd channels, preserves even!
    rc_mol = _embed_one("C[C@H]1CCC[C@H]1[C@@H](F)CO", seed=101)
    rc_ref = _reflect_mol_x(rc_mol, [0])
    f_x = extract_multisite_conformer_features(rc_mol, 0)
    f_jx = extract_multisite_conformer_features(rc_ref, 0)
    for ch_e in ("NB_Ring", "Global_Spec3D", "Metric_3D2D"):
        err = float(np.max(np.abs(f_x[ch_e] - f_jx[ch_e])))
        require(err <= 1e-12, f"Even symmetry violated on {ch_e}: {err}")
    for ch_o in ("Chiral_Acyclic", "Chiral_Ring", "Chiral_All"):
        err = float(np.max(np.abs(f_x[ch_o] + f_jx[ch_o])))
        require(err <= 1e-12, f"Odd antisymmetry violated on {ch_o}: {err}")
    # Additive identity: Chiral_All == Chiral_Acyclic + Chiral_Ring
    add_err = float(np.max(np.abs(f_x["Chiral_All"] - (f_x["Chiral_Acyclic"] + f_x["Chiral_Ring"]))))
    require(add_err <= 1e-14, f"Chiral_All != Acyclic + Ring: {add_err}")
    require(float(np.linalg.norm(f_x["Chiral_Acyclic"])) > 1e-3, "Expected nonzero Chiral_Acyclic on RC")
    require(float(np.linalg.norm(f_x["Chiral_Ring"])) > 1e-3, "Expected nonzero Chiral_Ring on RC")

    # AC molecule has ZERO ring chiral centers -> Chiral_Ring == 0 and Chiral_All == Chiral_Acyclic identically!
    ac_mol = _embed_one("C/C=C/C[C@@H](F)CO", seed=102)
    ch_ac = extract_split_chiral_clifford(ac_mol, 0)
    require(float(np.max(np.abs(ch_ac["Chiral_Ring"]))) == 0.0, "Expected exact 0 Chiral_Ring on AC")
    require(float(np.max(np.abs(ch_ac["Chiral_All"] - ch_ac["Chiral_Acyclic"]))) == 0.0, "Expected Chiral_All == Chiral_Acyclic on AC")
    # Also exercise full molecule-level extractor (including Blind_2D 4-tuple unpacking!)
    fm_x = extract_multisite_molecule_features(rc_mol, [0])
    fm_jx = extract_multisite_molecule_features(rc_ref, [0])
    for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo"):
        require(float(np.max(np.abs(fm_x[bk].astype(np.float64) - fm_jx[bk].astype(np.float64)))) == 0.0, f"Blind_2D mismatch on {bk}")
    print("[PASS] test_2_split_clifford_symmetry_and_ac_zero_ring")


def test_3_block_schur_gradient_scale_invariance_and_euler() -> None:
    rng = np.random.default_rng(77)
    N, G, M, D = 24, 12, 4, 2
    groups = np.repeat(np.arange(G), 2)
    K_list = []
    for _ in range(M):
        Z = rng.normal(size=(N, 5))
        K = Z @ Z.T + 0.05 * np.eye(N)
        K /= float(np.mean(np.diag(K)))
        K_list.append(0.5 * (K + K.T))
    Y = rng.choice(np.array([-1.0, 1.0]), size=(N, D))
    v_sc = compute_equal_component_variances(Y, groups)
    a = np.array([1.0] + [1.0 / M] * M, dtype=np.float64)
    x = np.array([0.45, 2.2, 0.8, 1.7, 1.5], dtype=np.float64)
    x[1:] *= (2.0 - x[0]) / float(np.sum(a[1:] * x[1:]))
    eta = 1.0 / G

    _, L_ref, _, _, _, _ = grouped_projected_press_and_grad(K_list, np.ones(M + 1), a, Y, groups, v_sc, mode="log_rel")
    F, L, _, c_tot, c_pred, _ = grouped_projected_press_and_grad(
        K_list, x, a, Y, groups, v_sc, L_ref=L_ref, eps_rel=REL_FLOOR_EPS, eta_rich=eta, mode="log_rel"
    )
    # 1. Exact finite-difference gradient check (< 1e-8)
    h = 1e-6
    for j in range(M + 1):
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        Fp, _, _, _, _, _ = grouped_projected_press_and_grad(K_list, xp, a, Y, groups, v_sc, L_ref=L_ref, eta_rich=eta, mode="log_rel")
        Fm, _, _, _, _, _ = grouped_projected_press_and_grad(K_list, xm, a, Y, groups, v_sc, L_ref=L_ref, eta_rich=eta, mode="log_rel")
        fd = (Fp - Fm) / (2.0 * h)
        an = float(a[j] * c_tot[j])
        require(abs(fd - an) <= 1e-8 * max(1.0, abs(an)), f"Gradient mismatch at j={j}: fd={fd}, an={an}")

    # 2. Exact Lean Theorem 7 Euler identities: sum a x c_pred == 0 and sum a x c_tot == 2 * eta
    euler_pred = float(np.sum(a * x * c_pred))
    euler_tot = float(np.sum(a * x * c_tot))
    require(abs(euler_pred) <= 1e-11, f"Euler pred identity failed: {euler_pred}")
    require(abs(euler_tot - 2.0 * eta) <= 1e-11, f"Euler tot identity failed: {euler_tot} vs {2.0*eta}")

    # 3. Exact Lean Theorem 2 Scale Invariance under (Y -> 3.7 * Y) and (x -> 2.3 * x) on L(x)
    _, L_s, _, _, _, _ = grouped_projected_press_and_grad(K_list, 2.3 * x, a, Y, groups, v_sc, L_ref=L_ref, eta_rich=0.0, mode="log_rel")
    require(abs(L_s - L) <= 1e-12, f"0-homogeneity of L(x) violated: {L_s} vs {L}")
    Y3 = 3.7 * Y
    v3 = compute_equal_component_variances(Y3, groups)
    _, Lref3, _, _, _, _ = grouped_projected_press_and_grad(K_list, np.ones(M + 1), a, Y3, groups, v3, mode="log_rel")
    F3, _, _, c3, _, _ = grouped_projected_press_and_grad(K_list, x, a, Y3, groups, v3, L_ref=Lref3, eta_rich=eta, mode="log_rel")
    require(abs(F3 - F) <= 1e-12 and float(np.max(np.abs(c3 - c_tot))) <= 1e-11, "Scale invariance violated!")
    print("[PASS] test_3_block_schur_gradient_scale_invariance_and_euler")


def test_4_certified_clr_discovery_and_switching() -> None:
    rng = np.random.default_rng(2026)
    G = 24
    N = 2 * G
    groups = np.repeat(np.arange(G), 2)
    y0 = np.tile([1.0, -1.0], G)
    y1 = np.repeat(rng.choice([-1.0, 1.0], size=G), 2)
    # Make half pairs flip axis 0, half flip axis 1
    y0[G:] = np.repeat(rng.choice([-1.0, 1.0], size=G // 2), 2)
    y1[G:] = np.tile([1.0, -1.0], G // 2)
    Y = np.column_stack([y0, y1])

    # Channel 0: pure noise, Channel 1: signal for axis 0, Channel 2: signal for axis 1, Channel 3: noise
    def _rbf(Z):
        d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
        return np.exp(-d2 / max(float(np.median(d2[d2 > 1e-12])), 1e-6))

    K0 = _rbf(rng.normal(size=(N, 6)))
    K1 = _rbf((y0 + 0.45 * rng.normal(size=N))[:, None])
    K2 = _rbf((y1 + 0.45 * rng.normal(size=N))[:, None])
    K3 = _rbf(rng.normal(size=(N, 6)))
    K_list = [K0, K1, K2, K3]

    tr = integrate_certified_clr(K_list, Y, groups, mode="log_rel", T=64.0, steps=128, run_refinement=True)
    require(bool(tr["certified"]), f"Primary synthetic CLR failed certification: {tr['failed_reason']}")
    require(tr["max_budget_err"] <= CERT_BUDGET_TOL, f"Budget error too high: {tr['max_budget_err']}")
    require(tr["F_end"] > tr["F_start"] + 0.3, f"Capital did not ascend strongly: {tr['F_start']} -> {tr['F_end']}")
    # Should concentrate weight onto the two true signal channels (1 & 2) vs noise (0 & 3)!
    p_end = tr["p_end"]
    require(p_end[1] + p_end[2] > 0.70, f"Failed to discover sparse 2-site support: {p_end}")

    # Test static_joint_opt agrees closely
    opt = solve_static_joint_opt(K_list, Y, groups)
    require(bool(opt["success"]) and opt["F_end"] >= tr["F_end"] - 1e-3, "static_joint_opt sanity check failed")

    # Test switching Env 0 -> Env 1 with exact t=0 parity!
    tr0 = integrate_certified_clr(K_list, Y[:, 0:1], groups, mode="log_rel", T=64.0, steps=128, run_refinement=True)
    cps = [0.0, 32.0, 64.0, 128.0]
    tr_sw = integrate_certified_clr(K_list, Y[:, 1:2], groups, x_start=tr0["_x_end_arr"], mode="log_rel", T=128.0, steps=256, checkpoint_times=cps, run_refinement=True)
    require(bool(tr_sw["certified"]), f"Switching trajectory failed certification: {tr_sw['failed_reason']}")
    require(tr0["p_end"][1] > 0.60 and tr_sw["p_end"][2] > 0.60, f"Switch failed to flip attractors: {tr0['p_end']} -> {tr_sw['p_end']}")
    # Exact t=0 state match!
    require(float(np.max(np.abs(tr_sw["_cp_states"][0.0] - tr0["_x_end_arr"]))) == 0.0, "Switch t=0 state mismatch!")

    # P0-3 & P1-1 regression: frozen_total over T=128 MUST terminate cleanly (zero hang!),
    # and run_refinement=False MUST report certified=False!
    tr_ft = integrate_certified_clr(K_list, Y, groups, mode="log_rel", shadow="frozen_total", T=128.0, steps=256, run_refinement=True)
    require(bool(tr_ft["certified"]) or (bool(tr_ft["boundary_exit"]) and bool(tr_ft["interior_valid"])), f"frozen_total invalid exit: {tr_ft['failed_reason']}")
    tr_noref = integrate_certified_clr(K_list, Y, groups, mode="log_rel", T=16.0, steps=32, run_refinement=False)
    require((not bool(tr_noref["certified"])) and bool(tr_noref["nominal_ok"]), "run_refinement=False must NOT report certified=True!")

    # P1-2 regression: component-permuted sham preserves exact variances & flip counts!
    Y_sh = _component_permute_Y(Y, groups, seed=42)
    v_orig = compute_equal_component_variances(Y, groups)
    v_sh = compute_equal_component_variances(Y_sh, groups)
    require(float(np.max(np.abs(v_orig - v_sh))) <= 1e-12, f"Sham permutation changed variance: {v_orig} vs {v_sh}")
    flips_orig = sum(1 for g in range(G) if Y[2 * g, 0] != Y[2 * g + 1, 0])
    flips_sh = sum(1 for g in range(G) if Y_sh[2 * g, 0] != Y_sh[2 * g + 1, 0])
    require(flips_orig == flips_sh, f"Sham permutation changed flip counts: {flips_orig} vs {flips_sh}")
    print("[PASS] test_4_certified_clr_discovery_and_switching")


def test_5_mm_homo_automorphism_and_atom_renumbering_invariance() -> None:
    # 1. Symmetric exchangeable di-alkene: C/C=C/CC/C=C/C -> MUST be flagged exchangeable (False)!
    sym_mol = Chem.MolFromSmiles("C/C=C/CC/C=C/C")
    sym_flat = Chem.Mol(sym_mol)
    Chem.RemoveStereochemistry(sym_flat)
    ci_sym = extract_stereo_blind_cores(build_stereo_blind_graph_2d(sym_mol))
    non_exch_sym, _ = check_tuple_orbit_nonexchangeable(sym_flat, ci_sym["tuples"])
    require(not non_exch_sym, "Symmetric di-alkene MUST be rejected as exchangeable orbit!")

    # 2. Asymmetric non-exchangeable di-alkene: FC/C=C/CC/C=C/C -> MUST pass non-exchangeable (True)!
    asym_smi = "FC/C=C/CC/C=C/C"
    asym_mol = _embed_one(asym_smi, seed=303)
    asym_nh = Chem.RemoveHs(asym_mol)
    asym_flat = Chem.Mol(asym_nh)
    Chem.RemoveStereochemistry(asym_flat)
    ci_asym = canonicalize_core_tuples(asym_nh, extract_stereo_blind_cores(build_stereo_blind_graph_2d(asym_nh)))
    non_exch_asym, _ = check_tuple_orbit_nonexchangeable(asym_flat, ci_asym["tuples"])
    require(non_exch_asym, "Asymmetric di-alkene MUST pass non-exchangeable orbit check!")

    # 3. Random atom renumbering of the 3D conformer MUST yield BIT-IDENTICAL tuple2_nb[0] & tuple2_nb[1]!
    f_orig = extract_multisite_conformer_features(asym_mol, 0)
    rng = np.random.default_rng(999)
    for trial in range(5):
        perm = rng.permutation(asym_mol.GetNumAtoms()).tolist()
        m_perm = Chem.RenumberAtoms(asym_mol, perm)
        f_perm = extract_multisite_conformer_features(m_perm, 0)
        err = float(np.max(np.abs(f_orig["tuple2_nb"] - f_perm["tuple2_nb"])))
        require(err <= 1e-12, f"tuple2_nb NOT atom-renumbering invariant on trial {trial}: err={err}")
    print("[PASS] test_5_mm_homo_automorphism_and_atom_renumbering_invariance")


def test_6_stratified_signflip_and_holm() -> None:
    rng = np.random.default_rng(123)
    g1 = np.arange(50)
    g2 = np.arange(100, 160)
    d1 = 0.35 + 0.1 * rng.normal(size=50)
    d2 = 0.25 + 0.1 * rng.normal(size=60)
    res = weighted_stratified_signflip_and_boot([(d1, g1, 0.5), (d2, g2, 0.5)], threshold_delta=0.0, n_perm=999, seed=7)
    exp_obs = 0.5 * float(np.mean(d1)) + 0.5 * float(np.mean(d2))
    require(abs(res["obs"] - exp_obs) <= 1e-12, "Weighted stratified obs mismatch")
    require(res["p_value"] < 0.01 and res["ci95"][0] > 0.0, f"Expected strong positive detection: {res}")

    adj = holm_bonferroni({"G1": 0.001, "G2": 0.012, "G3": 1.0, "G4": 0.02, "G5": 0.005, "G6": 0.03})
    require(abs(adj["G1"] - 0.006) <= 1e-12, f"Holm G1 wrong: {adj}")
    require(abs(adj["G5"] - 0.025) <= 1e-12, f"Holm G5 wrong: {adj}")
    require(abs(adj["G2"] - 0.048) <= 1e-12, f"Holm G2 wrong: {adj}")
    require(abs(adj["G4"] - 0.060) <= 1e-12, f"Holm G4 wrong: {adj}")
    print("[PASS] test_6_stratified_signflip_and_holm")


def test_7_reflection_projection_identity() -> None:
    # Verify exact reflection parity projection splits any predictor cleanly into odd f^- and even f^+!
    rng = np.random.default_rng(55)
    f_x = rng.normal(size=40)
    f_jx = rng.normal(size=40)
    f_even = 0.5 * (f_x + f_jx)
    f_odd = 0.5 * (f_x - f_jx)
    require(float(np.max(np.abs((f_even + f_odd) - f_x))) <= 1e-15, "Decomposition f_even + f_odd != f_x")
    # Reflecting X <-> JX leaves f_even invariant and flips f_odd!
    f_even_swap = 0.5 * (f_jx + f_x)
    f_odd_swap = 0.5 * (f_jx - f_x)
    require(float(np.max(np.abs(f_even - f_even_swap))) <= 1e-15, "f_even not reflection-even")
    require(float(np.max(np.abs(f_odd + f_odd_swap))) <= 1e-15, "f_odd not reflection-odd")

    # P1-3 regression: enantiomer vs genuine diastereomer detection
    require(_is_mirror_enantiomer_pair("C[C@H]1CC[C@H](C)CC1", "C[C@@H]1CC[C@@H](C)CC1"), "Enantiomer pair missed!")
    require(not _is_mirror_enantiomer_pair("C[C@H]1CCC[C@H]1[C@@H](F)CO", "C[C@H]1CCC[C@H]1[C@H](F)CO"), "Diastereomer falsely flagged as enantiomer!")
    print("[PASS] test_7_reflection_projection_identity")


def main() -> None:
    test_1_commit1_inputs_and_cip()
    test_2_split_clifford_symmetry_and_ac_zero_ring()
    test_3_block_schur_gradient_scale_invariance_and_euler()
    test_4_certified_clr_discovery_and_switching()
    test_5_mm_homo_automorphism_and_atom_renumbering_invariance()
    test_6_stratified_signflip_and_holm()
    test_7_reflection_projection_identity()
    print("ALL 7 M3D-24 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
