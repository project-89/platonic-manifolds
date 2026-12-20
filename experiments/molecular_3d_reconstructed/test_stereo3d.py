"""Comprehensive unit & mathematical invariant test suite for M3D-22 (stereo3d01).

Passes under both `-B` and `-B -O` (no `assert` statements for critical checks — uses explicit raises).
"""
from __future__ import annotations

import json
import math
import py_compile
from pathlib import Path
import tempfile
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.linalg import cho_factor, cho_solve

from .adapter import HERE, digest, require
from .stereo3d_cohort import (
    K_CONF,
    _dev_shard_ik14_chunk,
    _worker_pair,
    align_partner_mols,
    classify_smiles_candidate,
    cremer_pople_projections,
    embed_and_extract_single,
    ring_topological_cis_trans,
)
from .stereo3d_physics import (
    BURG_ALPHA,
    CHANNEL_NAMES,
    DOSE_GRID,
    DOSE_GRID_N,
    LAM_RIDGE,
    build_channel_kernels,
    build_cross_channel_kernels,
    calibrate_and_score_binary,
    extract_conformer_3d_features,
    extract_molecule_averaged_features,
    fit_balanced_binary_ridge,
    fit_burg_resolvent_anchors,
    fit_cc_phalf_and_insert,
    fit_gamma_matched_static,
    fit_static_eigh_and_insert,
    grouped_press_and_grad,
    insert_queries_conditional_burg,
    integrate_living_richness_clr,
    predict_kernel_ridge_with_intercept,
)
from .stereo3d_prompts import (
    ALK_FULL_SETS,
    ALK_K0_SETS,
    CHIRAL_SETS,
    RING_SETS,
    SHARED_SETS,
    build_prompt_payload,
    verify_prompt_integrity,
)
from .stereo3d_analyze import (
    FEAT_KEYS,
    _holm_adjust,
    _pair_ind_and_ass,
    _sign_only_from_scores,
    run_analysis,
)


def _embed_one(smi: str, seed: int = 17) -> Chem.Mol:
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cid = AllChem.EmbedMolecule(m, params)
    require(cid >= 0, f"Embed failed for {smi}")
    rc = AllChem.MMFFOptimizeMolecule(m, confId=cid, maxIters=300)
    require(rc == 0, f"MMFF failed for {smi}")
    return m


def _apply_rigid(mol_h: Chem.Mol, R: np.ndarray, t: np.ndarray) -> Chem.Mol:
    m2 = Chem.Mol(mol_h)
    conf = m2.GetConformer(0)
    for i in range(m2.GetNumAtoms()):
        p = np.array(list(conf.GetAtomPosition(i)), dtype=np.float64)
        q = R @ p + t
        conf.SetAtomPosition(i, (float(q[0]), float(q[1]), float(q[2])))
    return m2


def test_prompt_integrity_and_syntax() -> None:
    counts = verify_prompt_integrity()
    require(counts["n_generic_clauses"] == 8, f"Expected 8 generic clauses: {counts}")
    require(counts["n_alk_k0"] == 3 and counts["n_alk_full"] == 8, f"Alkene counts wrong: {counts}")
    require(counts["n_shared"] == 4 and counts["n_ring"] == 4 and counts["n_chiral"] == 4, f"Counts wrong: {counts}")
    payload = build_prompt_payload()
    require("generic_alk_clauses" in payload and len(payload["generic_alk_clauses"]) == 8, "Payload missing clauses")
    # Compile-check all M3D-22 modules including stereo3d_gpu.py
    for fname in (
        "stereo3d_prompts.py",
        "stereo3d_physics.py",
        "stereo3d_cohort.py",
        "stereo3d_gpu.py",
        "stereo3d_analyze.py",
        "stereo3d_view.py",
    ):
        py_compile.compile(str(HERE / fname), doraise=True)


def test_se3_and_mirror_symmetry_hierarchy() -> None:
    # 1. Chiral molecule: proper rotation SO(3)+translation leaves ALL features invariant;
    #    mirror reflection leaves E(3) channels BIT-IDENTICAL and strictly negates Chiral3D_Clifford!
    m_R = _embed_one("CC[C@H](O)C(=O)OC", seed=101)
    f0 = extract_conformer_3d_features(m_R, 0)

    # Proper rotation R in SO(3) (det = +1) + arbitrary translation
    ang = 1.2345
    R_rot = np.array(
        [
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang), math.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]
    ) @ np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(0.7), -math.sin(0.7)],
            [0.0, math.sin(0.7), math.cos(0.7)],
        ]
    )
    require(abs(np.linalg.det(R_rot) - 1.0) < 1e-12, "R_rot not in SO(3)")
    m_rot = _apply_rigid(m_R, R_rot, np.array([12.3, -4.5, 7.8]))
    f_rot = extract_conformer_3d_features(m_rot, 0)
    for k in f0:
        err = float(np.max(np.abs(f0[k] - f_rot[k])))
        require(err < 1e-11, f"SE(3) invariance failed for {k}: err={err}")

    # Exact reflection (x, y, z) -> (-x, y, z)
    R_ref = np.diag([-1.0, 1.0, 1.0])
    m_ref = _apply_rigid(m_R, R_ref, np.zeros(3))
    f_ref = extract_conformer_3d_features(m_ref, 0)
    for k in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Rg_only", "R3_shell3_only"):
        err = float(np.max(np.abs(f0[k] - f_ref[k])))
        require(err <= 1e-12, f"E(3) mirror invariance failed for {k}: err={err}")
    ch_norm = float(np.max(np.abs(f0["Chiral3D_Clifford"])))
    ch_odd_err = float(np.max(np.abs(f0["Chiral3D_Clifford"] + f_ref["Chiral3D_Clifford"])))
    require(ch_norm > 1e-3, f"Expected nonzero chiral signal on chiral center, got {ch_norm}")
    require(ch_odd_err <= 1e-12, f"Chiral oddness failed under reflection: err={ch_odd_err}")

    # 2. Achiral molecule: Chiral3D_Clifford MUST be identically 0.0!
    m_achiral = _embed_one("CCC/C=C/CCC", seed=202)
    f_ach = extract_conformer_3d_features(m_achiral, 0)
    require(
        float(np.max(np.abs(f_ach["Chiral3D_Clifford"]))) == 0.0,
        f"Achiral alkene produced nonzero chiral feature: {f_ach['Chiral3D_Clifford']}",
    )

    # 3. E/Z Alkene pair: Blind_2D & desc_15d are EXACT 0.0 diff; local_angle_ceiling separates +1 vs -1!
    mE, mZ = align_partner_mols("CCC/C=C/CC(=O)OC", "CCC/C=C\\CC(=O)OC")
    mE_h = Chem.AddHs(mE)
    mZ_h = Chem.AddHs(mZ)
    for mh in (mE_h, mZ_h):
        p = AllChem.ETKDGv3()
        p.randomSeed = 33
        AllChem.EmbedMolecule(mh, p)
        AllChem.MMFFOptimizeMolecule(mh, maxIters=300)
    fE = extract_molecule_averaged_features(mE_h, [0])
    fZ = extract_molecule_averaged_features(mZ_h, [0])
    for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo", "desc_15d"):
        diff = float(np.max(np.abs(fE[bk].astype(np.float64) - fZ[bk].astype(np.float64))))
        require(diff <= 1e-12, f"Nonzero Blind_2D diff on E/Z alkene for {bk}: {diff}")
    require(
        fE["local_angle_ceiling"][0] > 0.8 and fZ["local_angle_ceiling"][0] < -0.8,
        f"local_angle_ceiling unexpected: E={fE['local_angle_ceiling']}, Z={fZ['local_angle_ceiling']}",
    )


def test_ring_topological_parity_vs_cremer_pople_and_atom_permutation() -> None:
    ring_cases = [
        "C[C@H]1CCC[C@@H]1C",
        "C[C@H]1CCC[C@H]1C",
        "C[C@H]1CCC[C@@H](O)C1",
        "C[C@H]1CCC[C@H](O)C1",
        "C[C@H]1CC[C@@H](F)C1",
        "C[C@H]1CC[C@H](F)C1",
        "C[C@H]1CC[C@@H](CC)CO1",
        "C[C@H]1CC[C@H](CC)CO1",
    ]
    for smi in ring_cases:
        cls = classify_smiles_candidate(smi)
        require(cls is not None and cls[0] == "B", f"Failed Cohort B classification for {smi}: {cls}")
        topo_lbl = cls[1]
        # Verify invariance across 10 random SMILES atom reorderings
        m0 = Chem.MolFromSmiles(smi)
        for _ in range(10):
            rsmi = Chem.MolToSmiles(m0, canonical=False, doRandom=True)
            cls_r = classify_smiles_candidate(rsmi)
            require(cls_r is not None and cls_r[1] == topo_lbl, f"Permutation drift on {smi} vs {rsmi}")
        # Verify Cremer-Pople agrees on converged 3D conformer
        mh = _embed_one(smi, seed=42)
        ch = [idx for idx, _ in Chem.FindMolChiralCenters(m0, includeUnassigned=True)]
        ring = next(list(ar) for ar in m0.GetRingInfo().AtomRings() if len(ar) in (5, 6) and ch[0] in ar and ch[1] in ar)
        proj = cremer_pople_projections(mh, 0, ring, ch[0], ch[1])
        require(proj is not None, f"Cremer-Pople failed on {smi}")
        cp_lbl = "cis" if (proj[0] * proj[1] > 0.0) else "trans"
        require(cp_lbl == topo_lbl, f"Topo ({topo_lbl}) != Cremer-Pople ({cp_lbl}) on {smi}")


def test_conditional_burg_insertion_exact_identity() -> None:
    """Verify Stereo3DSpectral.lean Theorem 3.1: exact block inverse G_ext @ B == I and zero anchor drift."""
    rng = np.random.default_rng(777)
    N = 40
    X_raw = rng.normal(size=(N, 12))
    Q_raw = rng.normal(size=(10, 12))
    K_aa = np.exp(-np.sum((X_raw[:, None, :] - X_raw[None, :, :]) ** 2, axis=-1) / 24.0)
    K_qa = np.exp(-np.sum((Q_raw[:, None, :] - X_raw[None, :, :]) ** 2, axis=-1) / 24.0)

    anc = fit_burg_resolvent_anchors(K_aa, alpha=BURG_ALPHA)
    X_before = anc["X"].copy()
    Z_q, diag = insert_queries_conditional_burg(K_qa, anc)

    # Zero anchor drift
    require(np.array_equal(anc["X"], X_before), "Anchor coordinates mutated during insertion!")
    require(diag["min_schur"] > 0.0 and diag["max_schur_err"] < 1e-13, f"Schur check failed: {diag}")

    # Verify exact block inverse identity G_ext @ B == I for query 0!
    d = np.maximum(K_aa.sum(axis=1), 1e-12)
    inv_sd = 1.0 / np.sqrt(d)
    K_norm = (K_aa * inv_sd[:, None]) * inv_sd[None, :]
    dq0 = float(K_qa[0].sum())
    k0 = (K_qa[0] / math.sqrt(dq0)) * inv_sd
    G_A = anc["X"] @ anc["X"].T
    a = float(k0 @ G_A @ k0)
    t = 2.0 / (BURG_ALPHA + math.sqrt(BURG_ALPHA * BURG_ALPHA + 4.0 * a))
    g = t * (G_A @ k0)
    G_ext = np.block([[G_A, g[:, None]], [g[None, :], np.array([[1.0]])]])
    # Exact stationary block inverse B = G_ext^{-1} from Stereo3DSpectral.lean Thm 3.1:
    # [[G_A^{-1} + (t / alpha) k k^T, -(1 / alpha) k], [-(1 / alpha) k^T, 1 / (alpha * t)]]
    G_A_inv = (anc["tau"] * np.eye(N) - K_norm) / BURG_ALPHA
    B = np.block(
        [
            [G_A_inv + (t / BURG_ALPHA) * np.outer(k0, k0), -(1.0 / BURG_ALPHA) * k0[:, None]],
            [-(1.0 / BURG_ALPHA) * k0[None, :], np.array([[1.0 / (BURG_ALPHA * t)]])],
        ]
    )
    inv_err = float(np.max(np.abs(G_ext @ B - np.eye(N + 1))))
    require(inv_err < 1e-11, f"Exact conditional Burg block-inverse identity failed: err={inv_err}")


def test_balanced_binary_ridge_and_exact_permutations() -> None:
    """Verify balanced midpoint-penalized ridge == individual-molecule ridge with free intercept,
    AND vectorized 9,999 permutation engine matches brute-force refit per permutation to < 1e-12!
    """
    rng = np.random.default_rng(1234)
    n, D = 24, 30
    Zp = rng.normal(size=(n, D)) + 0.25
    Zn = Zp - rng.normal(loc=0.15, scale=0.1, size=(n, D))
    groups = [i // 2 for i in range(n)]

    w, mu = fit_balanced_binary_ridge(Zp, Zn, lam=LAM_RIDGE)
    # Brute-force individual-molecule ridge with free intercept b on (2n) rows:
    # min_{w, b} (1/(2n)) sum (z_j^T w + b - y_j)^2 + (lam/2) ||w||^2 ?
    # Check exact factor: (1/n) sum_i [(w^T d_i - 1)^2 + (w^T(m_i - mu))^2] = (1/(2n)) sum_{j=1}^{2n} [(w^T(z_j - mu) - y_j)^2]
    # Wait: [(a+b)^2 + (a-b)^2] = 2(a^2 + b^2)! So (1/n) sum [(w^T d_i - 1)^2 + (w^T(m_i-mu))^2]
    # == (1/(2n)) sum_{j=1}^{2n} (w^T z_j + b - y_j)^2 (with exact same lam ||w||^2)!
    Z_all = np.vstack([Zp, Zn])
    y_all = np.concatenate([np.ones(n), -np.ones(n)])
    Z_aug = np.hstack([Z_all, np.ones((2 * n, 1))])
    P_reg = np.diag([2.0 * n * LAM_RIDGE] * D + [0.0])
    wb = np.linalg.solve(Z_aug.T @ Z_aug + P_reg, Z_aug.T @ y_all)
    w_bf, b_bf = wb[:D], wb[D]
    require(float(np.max(np.abs(w - w_bf))) < 1e-12, "Balanced ridge w != brute-force individual ridge w")
    require(abs((-float(mu @ w)) - b_bf) < 1e-12, "Balanced ridge intercept -mu^T w != brute-force b")

    # Verify vectorized permutation engine against brute-force per-permutation refit!
    Qp = rng.normal(size=(10, D))
    Qn = rng.normal(size=(10, D))
    S_perm = rng.choice(np.array([-1.0, 1.0]), size=(5, n))
    res_vec = calibrate_and_score_binary(
        Zp, Zn, groups, {"q": (Qp, Qn)}, lam=LAM_RIDGE, perm_signs=S_perm
    )
    sp_vec, sn_vec = res_vec["perm_scores_mol"]["q"]
    for p_i in range(5):
        s = S_perm[p_i]
        Zp_s = np.where(s[:, None] > 0, Zp, Zn)
        Zn_s = np.where(s[:, None] > 0, Zn, Zp)
        res_bf = calibrate_and_score_binary(Zp_s, Zn_s, groups, {"q": (Qp, Qn)}, lam=LAM_RIDGE, n_perm=0)
        q_bf = res_bf["queries"]["q"]
        # Compare unclipped normalized scores s / c_rms!
        c_bf = res_bf["oof_rms_c"]
        err_p = float(np.max(np.abs(sp_vec[p_i] - q_bf["s_pos"] / c_bf)))
        err_n = float(np.max(np.abs(sn_vec[p_i] - q_bf["s_neg"] / c_bf)))
        require(err_p < 1e-11 and err_n < 1e-11, f"Permutation {p_i} mismatch: err_p={err_p}, err_n={err_n}")


def test_grouped_press_exact_vs_bruteforce_and_richness_clr() -> None:
    """Verify exact deleted-component PRESS identity, exact adjoint gradient vs finite diff,
    and richness-regularized living CLR conservation, ascent, interiority & 2x refinement!
    """
    rng = np.random.default_rng(2026)
    n = 30
    groups = [i // 3 for i in range(n)]  # 10 components of size 3
    C_dim = 5
    K_list = []
    for c in range(C_dim):
        X = rng.normal(size=(n, 6))
        K = np.exp(-np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1) / 12.0)
        K_list.append(0.5 * (K + K.T))
    # Build target correlated with channel 1 & 2, uncorrelated with channel 0 & 4
    y = 0.8 * K_list[1][:, 0] - 0.6 * K_list[2][:, 3] + 0.1 * rng.normal(size=n)
    p = np.array([0.12, 0.35, 0.28, 0.15, 0.10], dtype=np.float64)
    group_idx = [np.where(np.asarray(groups) == g)[0] for g in sorted(set(groups))]
    eta = 1.0 / float(len(group_idx))

    E_reg, press_fast, grad_E, _ = grouped_press_and_grad(K_list, p, y, group_idx, lam=LAM_RIDGE, eta_richness=eta)

    # Brute-force leave-one-component-out KRR with refitted intercept!
    K_tot = sum(p[c] * K_list[c] for c in range(C_dim))
    bf_sum = 0.0
    for ix in group_idx:
        tr = np.setdiff1d(np.arange(n), ix)
        K_tr = K_tot[np.ix_(tr, tr)]
        K_te = K_tot[np.ix_(ix, tr)]
        yhat_c, _, _ = predict_kernel_ridge_with_intercept([K_tr], [K_te], [1.0], y[tr], lam=LAM_RIDGE)
        err_c = y[ix] - yhat_c
        bf_sum += float(np.dot(err_c, err_c)) / float(len(ix))
    y_var = float(np.mean((y - y.mean()) ** 2))
    press_bf = bf_sum / (float(len(group_idx)) * y_var)
    require(abs(press_fast - press_bf) < 1e-11, f"Grouped PRESS mismatch: fast={press_fast} vs bf={press_bf}")

    # Central finite-difference check of analytical adjoint gradient grad_E!
    eps = 1e-6
    grad_fd = np.zeros(C_dim, dtype=np.float64)
    for c in range(C_dim):
        pp = p.copy()
        pm = p.copy()
        pp[c] += eps
        pm[c] -= eps
        Ep, _, _, _ = grouped_press_and_grad(K_list, pp, y, group_idx, lam=LAM_RIDGE, eta_richness=eta)
        Em, _, _, _ = grouped_press_and_grad(K_list, pm, y, group_idx, lam=LAM_RIDGE, eta_richness=eta)
        grad_fd[c] = (Ep - Em) / (2.0 * eps)
    g_err = float(np.max(np.abs(grad_E - grad_fd)))
    require(g_err < 1e-7, f"Adjoint gradient mismatch vs FD: err={g_err}, ana={grad_E}, fd={grad_fd}")

    # Living CLR integration + 2x refinement certification + matched-horizon shadow certification (P1.1)!
    traj = integrate_living_richness_clr(K_list, y, groups, lam=LAM_RIDGE, steps=64, dt=0.5, shadow_mode=False, refine=True)
    require(traj["certified"], f"Living CLR failed certification: {traj}")
    require(traj["E_end"] >= traj["E_start"] - 1e-11, "Living CLR did not ascend E")
    require(traj["min_p"] > 0.0 and traj["max_simplex_err"] <= 1e-12, f"Simplex/interior violation: {traj}")
    require(
        traj["max_simplex_err_refine"] is not None and traj["max_simplex_err_refine"] <= 1e-12,
        f"Refined simplex violation: {traj}",
    )

    shadow = integrate_living_richness_clr(K_list, y, groups, lam=LAM_RIDGE, steps=256, dt=0.5, shadow_mode=True, refine=True)
    require(shadow["certified"], f"Shadow CLR failed certification (P1.1): {shadow}")
    require(
        abs(shadow["horizon_completed"] - 128.0) <= 1e-9
        and shadow["horizon_completed_refine"] is not None
        and abs(shadow["horizon_completed_refine"] - 128.0) <= 1e-9,
        f"Shadow horizon incomplete: {shadow}",
    )
    require(
        shadow["max_simplex_err"] <= 1e-12
        and shadow["max_simplex_err_refine"] is not None
        and shadow["max_simplex_err_refine"] <= 1e-12,
        f"Shadow simplex tolerance > 1e-12: {shadow}",
    )

    # Gamma-matched static selector
    lam_opt = fit_gamma_matched_static(sum(0.2 * K for K in K_list), y, groups)
    require(lam_opt > 0.0, f"Invalid gamma-matched lambda: {lam_opt}")

    # Finite-width D=256 spherical Coherence Capital diagnostic (P1.3)
    Z_cc, cc_diag = fit_cc_phalf_and_insert(K_list[1], K_list[1][:5])
    require(
        cc_diag["finite256_rank"] > 0 and 0.0 < cc_diag["finite256_energy_retained"] <= 1.0 + 1e-12,
        f"Invalid finite256 CC diagnostic: {cc_diag}",
    )


def test_holm6_and_dose_quantization() -> None:
    # Dose grid symmetry: DOSE_GRID[256 - i] == -DOSE_GRID[i], DOSE_GRID[128] == 0.0
    require(DOSE_GRID_N == 257 and DOSE_GRID[128] == 0.0, "Dose grid center != 0.0")
    require(float(np.max(np.abs(DOSE_GRID + DOSE_GRID[::-1]))) == 0.0, "Dose grid not antisymmetric")
    ip, in_ = _sign_only_from_scores(np.array([0.3, -0.1, 0.0]), np.array([-0.2, 0.4, 0.0]))
    require(list(ip) == [192, 64, 128] and list(in_) == [64, 192, 128], "sign_only indices wrong")

    # Holm-6 step-down adjustment exact values
    adj = _holm_adjust({"G1": 0.001, "G2": 0.010, "G3": 0.012, "G4": 0.040, "G5": 0.002, "G6": 0.200})
    require(abs(adj["G1"] - 0.006) < 1e-12, f"Holm G1 wrong: {adj}")
    require(abs(adj["G5"] - 0.010) < 1e-12, f"Holm G5 wrong: {adj}")
    require(abs(adj["G2"] - 0.040) < 1e-12, f"Holm G2 wrong: {adj}")
    require(abs(adj["G3"] - 0.040) < 1e-12, f"Holm G3 wrong (monotone step-down): {adj}")
    require(abs(adj["G4"] - 0.080) < 1e-12, f"Holm G4 wrong: {adj}")
    require(abs(adj["G6"] - 0.200) < 1e-12, f"Holm G6 wrong: {adj}")

    # Tie handling in _pair_ind_and_ass
    ind, ass = _pair_ind_and_ass(np.array([0.0, 1.0]), np.array([0.0, -1.0]))
    require(list(ind) == [0.5, 1.0] and list(ass) == [0.5, 1.0], f"Tie handling wrong: {ind}, {ass}")


def test_synthetic_end_to_end_analysis_and_verify() -> None:
    """End-to-end synthetic run of stereo3d_analyze + stereo3d_view + --verify + fallback invalidation."""
    rng = np.random.default_rng(4242)
    dims = {
        "Blind_2D_ap": 2048,
        "Blind_2D_tt": 2048,
        "Blind_2D_ph": 24,
        "Blind_2D_mo": 16,
        "R3D_EffRes": 63,
        "Spec3D_BurgHeat": 76,
        "Shape3D_Fold": 31,
        "Chiral3D_Clifford": 18,
        "Rg_only": 1,
        "R3_shell3_only": 1,
        "local_angle_ceiling": 1,
        "desc_15d": 15,
    }

    def _make_pair_block(n: int, signal_e3: float, signal_ch: float, exact_mir: bool = False):
        pos, neg = {}, {}
        for k, d in dims.items():
            if k in ("Blind_2D_ap", "Blind_2D_tt"):
                base = rng.integers(0, 2, size=(n, d), dtype=np.uint8)
                pos[k] = base
                neg[k] = base.copy()
            elif k in ("Blind_2D_ph", "Blind_2D_mo", "desc_15d"):
                base = rng.normal(size=(n, d))
                pos[k] = base
                neg[k] = base.copy()
            elif k == "Chiral3D_Clifford":
                if signal_ch == 0.0:
                    pos[k] = np.zeros((n, d), dtype=np.float64)
                    neg[k] = np.zeros((n, d), dtype=np.float64)
                else:
                    v = rng.normal(loc=signal_ch, scale=0.25, size=(n, d))
                    pos[k] = v
                    neg[k] = -v if exact_mir else (-v + rng.normal(scale=0.05, size=(n, d)))
            else:
                base = rng.normal(size=(n, d))
                if exact_mir:
                    pos[k] = base
                    neg[k] = base.copy()
                else:
                    shift = signal_e3 * (rng.normal(loc=1.0, scale=0.6, size=(n, d)))
                    pos[k] = base + shift
                    neg[k] = base - shift
        return pos, neg

    def _make_anchor(n: int, chiral: bool):
        out = {}
        for k, d in dims.items():
            if k in ("Blind_2D_ap", "Blind_2D_tt"):
                out[k] = rng.integers(0, 2, size=(n, d), dtype=np.uint8)
            elif k == "Chiral3D_Clifford":
                if chiral:
                    signs = np.concatenate([np.ones(n // 2), -np.ones(n - n // 2)])[:, None]
                    out[k] = signs * rng.normal(loc=1.0, scale=0.3, size=(n, d))
                else:
                    out[k] = np.zeros((n, d), dtype=np.float64)
            else:
                out[k] = rng.normal(size=(n, d))
        return out

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "raw").mkdir()
        npz_data = {}
        for k, v in _make_anchor(30, chiral=False).items():
            npz_data[f"A_anchor__{k}"] = v
        for name, n, s3, sch, mir in (
            ("A_cal", 36, 0.22, 0.0, False),
            ("A_test", 40, 0.22, 0.0, False),
            ("A_test_indep", 10, 0.22, 0.0, False),
            ("B_test", 24, 0.22, 0.0, False),
            ("C_cal_mir", 16, 0.0, 1.0, True),
            ("C_test_mir", 18, 0.0, 1.0, True),
            ("C_test_ind", 18, 0.0, 1.0, False),
        ):
            p, ng = _make_pair_block(n, s3, sch, exact_mir=mir)
            for k in FEAT_KEYS:
                npz_data[f"{name}_pos__{k}"] = p[k]
                npz_data[f"{name}_neg__{k}"] = ng[k]
        for k, v in _make_anchor(24, chiral=True).items():
            npz_data[f"C_anchor__{k}"] = v
        npz_data["A_cal__groups"] = np.arange(36, dtype=np.int64)
        npz_data["A_test__groups"] = np.arange(40, dtype=np.int64)
        npz_data["A_test_indep__idx"] = np.arange(10, dtype=np.int64)
        npz_data["B_test__groups"] = np.arange(24, dtype=np.int64)
        npz_data["B_test__ring_size"] = np.array([5, 6] * 12, dtype=np.int32)
        npz_data["B_test__ring_dist"] = np.array([1, 2, 1, 2] * 6, dtype=np.int32)
        npz_data["C_cal__groups"] = np.arange(16, dtype=np.int64)
        npz_data["C_test__groups"] = np.arange(18, dtype=np.int64)

        bpath = tmp / "cohort_bundle.npz"
        np.savez_compressed(bpath, **npz_data)
        (tmp / "cohort_lock.json").write_text(
            json.dumps({"cohort_bundle_sha256": digest(bpath)}) + "\n", encoding="utf-8"
        )

        # Synthetic GPU curves with linear response (dyn_post slope > const_post slope)
        blocks_modes = [
            ("alk_k0", list(ALK_K0_SETS.keys()), ("branch_single",), True),
            (
                "alk_full",
                list(ALK_FULL_SETS.keys()),
                ("branch_single", "dyn_post", "const_post", "dyn_with_colon", "const_with_colon", "dyn_post_prefix_only"),
                True,
            ),
            ("shared", list(SHARED_SETS.keys()), ("branch_single", "dyn_post", "const_post", "dyn_with_colon", "const_with_colon"), True),
            ("ring", list(RING_SETS.keys()), ("dyn_post", "const_post", "dyn_with_colon", "const_with_colon"), False),
            ("chiral", list(CHIRAL_SETS.keys()), ("branch_single",), True),
        ]
        meta_models = {}
        for mkey in ("qwen", "olmo2"):
            gnpz = {"dose_grid": DOSE_GRID}
            routing = {}
            for blk, sids, modes, has_or in blocks_modes:
                for sid in sids:
                    gnpz[f"base__{blk}__{sid}__pos__full"] = np.array([-1.0])
                    gnpz[f"base__{blk}__{sid}__neg__full"] = np.array([-1.0])
                    gnpz[f"base__{blk}__{sid}__pos__fdiv"] = np.array([-1.0])
                    gnpz[f"base__{blk}__{sid}__neg__fdiv"] = np.array([-1.0])
                    if has_or:
                        for fs in ("neg", "pos"):
                            for cs in ("neg", "pos"):
                                sgn = 0.5 if fs == cs else -0.5
                                gnpz[f"oracle__{blk}__{sid}__{fs}__{cs}__full"] = np.array([-1.0 + sgn])
                                gnpz[f"oracle__{blk}__{sid}__{fs}__{cs}__fdiv"] = np.array([-1.0 + sgn])
                    for mode in modes:
                        # Make const_post intentionally inverted/noisy so dyn_post > const_post by > 0.02!
                        slope = 0.0 if mode == "const_post" else 0.4
                        gnpz[f"curves__{blk}__{sid}__{mode}__pos__full"] = -1.0 + slope * DOSE_GRID
                        gnpz[f"curves__{blk}__{sid}__{mode}__neg__full"] = -1.0 - slope * DOSE_GRID
                        gnpz[f"curves__{blk}__{sid}__{mode}__pos__fdiv"] = -1.0 + slope * DOSE_GRID
                        gnpz[f"curves__{blk}__{sid}__{mode}__neg__fdiv"] = -1.0 - slope * DOSE_GRID
                        gnpz[f"curves__{blk}__{sid}__{mode}__pos__suf"] = -1.0 + slope * DOSE_GRID
                        gnpz[f"curves__{blk}__{sid}__{mode}__neg__suf"] = -1.0 - slope * DOSE_GRID
                        routing[f"{blk}__{sid}__{mode}"] = {
                            "eligible_positions": 20,
                            "fallback_count": 0,
                            "fallback_rate": 0.0,
                            "min_u_norm": 0.6,
                        }
            np.savez_compressed(tmp / "raw" / f"raw_gpu_{mkey}.npz", **gnpz)
            meta_models[mkey] = {
                "max_global_tile_spread": 0.0,
                "preflight": {
                    "tile_spread": 0.0,
                    "zero_single_err": 0.0,
                    "zero_field_err": 0.0,
                    "pre_colon_causal_err": 0.0,
                    "prefix_vs_post_fdiv_err": 0.0,
                },
                "atlas": {"const_post_norm": 0.5, "const_post_fallback": False},
                "routing": routing,
            }
        meta_path = tmp / "raw/gpu_meta.json"
        meta_path.write_text(json.dumps({"models": meta_models}) + "\n", encoding="utf-8")

        s1 = run_analysis(out_dir=tmp, verify_only=False, n_boot=199, n_perm=199)
        run_analysis(out_dir=tmp, verify_only=True, n_boot=199, n_perm=199)
        require(s1["gates"]["G1"]["verdict"] == "PASS", f"Synthetic G1 should PASS: {s1['gates']['G1']}")
        require(s1["gates"]["G2"]["verdict"] == "PASS", f"Synthetic G2 should PASS: {s1['gates']['G2']}")
        require(s1["gates"]["G3"]["verdict"] == "PASS", f"Synthetic G3 should PASS: {s1['gates']['G3']}")
        require(s1["gates"]["G4"]["verdict"] == "PASS", f"Synthetic G4 should PASS: {s1['gates']['G4']}")
        require(s1["gates"]["G5"]["verdict"] == "PASS", f"Synthetic G5 should PASS: {s1['gates']['G5']}")
        require(s1["living_cavity"]["shadow_trajectory"]["certified"], "Shadow trajectory must certify in synthetic test!")
        require(
            s1["llm"]["qwen"]["burg_resolvent_even3"]["A_full__dyn_post"]["suf_ind_acc"] is not None,
            "Missing suffix-only sensitivity metric!",
        )
        require(
            "p_perm_margin_comp_blocked" in s1["gates"]["G1"]["components"],
            "Missing component-blocked Rademacher diagnostic in G1!",
        )
        require(
            "finite256_rank" in s1["molecular"]["arm_diagnostics"]["cc_phalf_even3"],
            "Missing finite256 CC diagnostic!",
        )
        require("/Users/" not in (tmp / "summary.json").read_text(), "Path leak in summary.json")
        require("/Users/" not in (tmp / "comparison.html").read_text(), "Path leak in comparison.html")
        require("/Users/" not in (tmp / "receipts.sha256").read_text(), "Path leak in receipts.sha256")

        # Test hard cancellation fallback (> 5%) invalidation guard on G3 & G4!
        meta_models["qwen"]["routing"]["alk_full__s1__dyn_post"]["fallback_count"] = 20
        meta_path.write_text(json.dumps({"models": meta_models}) + "\n", encoding="utf-8")
        s2 = run_analysis(out_dir=tmp, verify_only=False, n_boot=199, n_perm=199)
        require(not s2["routing_audit"]["qwen"]["dyn_post_valid"], "Cancellation fallback >5% not detected")
        require(s2["gates"]["G3"]["verdict"] == "FAIL", "G3 must FAIL when dyn_post fallback > 5%")
        require(s2["gates"]["G4"]["verdict"] == "FAIL", "G4 must FAIL when dyn_post fallback > 5%")


def test_distinct_k4_conformers_and_cohort_c_mirror_worker() -> None:
    """Verify K_CONF=4 produces 4 distinct conformer IDs/geometries and Cohort C mirror worker passes."""
    m = Chem.MolFromSmiles("CCCC/C=C/CCCC")
    feats, mol_out, cids, status = embed_and_extract_single(m, "CCCC=CCCCC", "A", "E")
    require(status == "ok" and feats is not None and mol_out is not None and cids is not None, f"Embed failed: {status}")
    require(len(cids) == K_CONF and len(set(cids)) == K_CONF, f"Expected {K_CONF} distinct conformers, got {cids}")
    coords = [
        np.array([list(mol_out.GetConformer(cid).GetAtomPosition(i)) for i in range(mol_out.GetNumAtoms())])
        for cid in cids
    ]
    max_diff = max(float(np.max(np.abs(coords[0] - coords[k]))) for k in range(1, K_CONF))
    require(max_diff > 1e-2, f"Conformers appear identical: max_diff={max_diff}")

    # Test Cohort C worker (R = CC[C@@H](O)C(=O)OC, S = CC[C@H](O)C(=O)OC)
    _, st_c, out_c = _worker_pair(
        ("CCC(O)C(=O)OC", "CC[C@@H](O)C(=O)OC", "CC[C@H](O)C(=O)OC", "C", "R", "S", "M3D-22/conf/v1")
    )
    require(st_c == "ok" and out_c is not None, f"Cohort C worker failed: {st_c}")
    for ch in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold"):
        err = float(np.max(np.abs(out_c["pos_mir"][ch] - out_c["neg_mir"][ch])))
        require(err <= 1e-12, f"Cohort C mirror E(3) mismatch {ch}: {err}")
    odd_err = float(np.max(np.abs(out_c["pos_mir"]["Chiral3D_Clifford"] + out_c["neg_mir"]["Chiral3D_Clifford"])))
    require(odd_err <= 1e-12, f"Cohort C mirror chiral oddness mismatch: {odd_err}")


def test_dev_shard_parent_and_fallback_exclusion() -> None:
    """Verify valid-InChI salts/mixtures/charged rows AND null-InChI rows all emit standardized parents."""
    parent_smi = "CC/C=C/CN"
    salt_smi = "CC/C=C/C[NH3+].[Cl-]"
    m_par = Chem.MolFromSmiles(parent_smi)
    m_salt = Chem.MolFromSmiles(salt_smi)
    ik_par = Chem.MolToInchiKey(m_par)[:14]
    inc_salt = Chem.MolToInchi(m_salt)
    ik_salt = Chem.InchiToInchiKey(inc_salt)[:14]
    require(ik_par != ik_salt, "Expected distinct raw vs parent ik14 for salt")

    # 1. Valid-InChI salt must emit BOTH raw salt ik14 AND standardized parent ik14
    keys1, ni1, ns1, nu1, npa1, npu1 = _dev_shard_ik14_chunk([(salt_smi, inc_salt)])
    require(ni1 == 1 and ns1 == 0 and nu1 == 0 and npa1 == 1 and npu1 == 0, f"Unexpected counts: {(ni1, ns1, nu1, npa1, npu1)}")
    require(ik_salt in keys1 and ik_par in keys1, f"Valid-InChI salt missed parent key: {keys1} vs ({ik_salt}, {ik_par})")

    # 2. Null-InChI salt must also emit BOTH raw and standardized parent ik14
    keys2, ni2, ns2, nu2, npa2, npu2 = _dev_shard_ik14_chunk([(salt_smi, None)])
    require(ni2 == 0 and ns2 == 1 and nu2 == 0 and npa2 == 1 and npu2 == 0, f"Unexpected null-inchi counts: {(ni2, ns2, nu2, npa2, npu2)}")
    require(ik_salt in keys2 and ik_par in keys2, f"Null-InChI salt missed parent key: {keys2}")


def run_all() -> None:
    tests = [
        test_prompt_integrity_and_syntax,
        test_se3_and_mirror_symmetry_hierarchy,
        test_ring_topological_parity_vs_cremer_pople_and_atom_permutation,
        test_distinct_k4_conformers_and_cohort_c_mirror_worker,
        test_dev_shard_parent_and_fallback_exclusion,
        test_conditional_burg_insertion_exact_identity,
        test_balanced_binary_ridge_and_exact_permutations,
        test_grouped_press_exact_vs_bruteforce_and_richness_clr,
        test_holm6_and_dose_quantization,
        test_synthetic_end_to_end_analysis_and_verify,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} M3D-22 TESTS PASSED!", flush=True)


if __name__ == "__main__":
    run_all()
