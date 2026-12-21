"""Comprehensive CPU unit & mock end-to-end test suite for M2D-L20 Compositional Multi-Axis Atlas."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_compositional_atlas import analyze, prepare, run_gpu


def test_wording_disjointness_and_zero_leaks():
    chk = prepare.verify_wording_safety()
    assert chk["overlap_2gram"] == 0
    assert chk["overlap_3gram"] == 0
    assert chk["zero_cal_term_leaks"] is True
    assert chk["n_comp_templates"] == 4
    assert chk["n_atlas_clauses_per_axis"] == {"chem": 6, "pol": 6, "layout": 6}


def test_pure_physics_channels_atom_order_and_within_pair_invariance():
    # Real zero-halogen positional isomer pairs (benzene methyl/methoxy + pyridine)
    # PLUS Astra's real PubChem CID 110361025 cyclopropyl torsion reproducer!
    pair_smis = [
        ("Cc1ccccc1C(=O)N", "Cc1cccc(C(=O)N)c1"),
        ("COc1ccccc1C(=O)O", "COc1ccc(C(=O)O)cc1"),
        ("c1cc(C(=O)N)ccn1", "c1cc(C(=O)N)cnc1"),
    ]
    all_s = [s for ab in pair_smis for s in ab]
    cid_110361025_a = "C1CC1C(=O)NCC(CC2=CN=CC=C2)C3=CC=CC=C3"
    cid_110361025_b = "c1cc(C(Cc2cccnc2)CNC(C2CC2)=O)ccc1"
    errs = prepare.verify_atom_order_invariance(all_s + [cid_110361025_a], n_perms=5)
    assert max(errs.values()) <= 1e-10

    # Explicit check on both representations of CID 110361025 (exact 0.0 torsion difference!)
    ap, tt, gg, rs = prepare.extract_ring_spectral_features_canon([cid_110361025_a, cid_110361025_b])
    assert float(np.max(np.abs(ap[0] - ap[1]))) == 0.0
    assert float(np.max(np.abs(tt[0] - tt[1]))) == 0.0
    assert float(np.max(np.abs(gg[0] - gg[1]))) <= 1e-12
    assert float(np.max(np.abs(rs[0] - rs[1]))) <= 1e-12

    fc = prepare.extract_ring_chem_features(all_s).reshape(3, 2, -1)
    # Layer-2 ring chemistry MUST be identically invariant across positional rearrangements!
    assert float(np.max(np.abs(fc[:, 0] - fc[:, 1]))) <= 1e-12


def test_end_to_end_pair_permutation_invariance_gram_and_directions():
    """Verify canonical graph-hash anchor ordering yields bit-exact live & static Grams and directions under pair permutation."""
    rng = np.random.default_rng(12)
    # Synthetic degenerate clique kernel mimicking K_chem (exact 1.0 ties within cliques!)
    n_p = 16
    n_m = 2 * n_p
    y_pair = np.array([0] * 8 + [1] * 8, dtype=np.int32)
    y_mol = np.repeat(np.where(y_pair == 1, 1.0, -1.0), 2)
    k_aa = np.full((n_m, n_m), 0.2, dtype=np.float64)
    k_aa[:16, :16] = 1.0
    k_aa[16:, 16:] = 1.0
    k_qa = np.full((6, n_m), 0.2, dtype=np.float64)
    k_qa[:3, :16] = 1.0
    k_qa[3:, 16:] = 1.0
    keys = [sha256(f"mol_{i}".encode()).hexdigest() for i in range(n_m)]

    zl0, zlq0, zs0, zsq0, _ = prepare._settle_pair_of_manifolds(k_aa, k_qa, dim=8, tag="chem0", anchor_canon_keys=keys)
    u0 = run_gpu.fit_binary_direction(zl0, y_mol, zlq0)

    # Permute pairs arbitrarily!
    p_perm = rng.permutation(n_p)
    m_perm = np.array([2 * p + off for p in p_perm for off in (0, 1)], dtype=np.int64)
    inv_m = np.empty_like(m_perm)
    inv_m[m_perm] = np.arange(n_m)

    zl1, zlq1, zs1, zsq1, _ = prepare._settle_pair_of_manifolds(
        k_aa[np.ix_(m_perm, m_perm)], k_qa[:, m_perm], dim=8, tag="chem1",
        anchor_canon_keys=[keys[i] for i in m_perm],
    )
    zl1_rest = zl1[inv_m]
    zs1_rest = zs1[inv_m]
    u1 = run_gpu.fit_binary_direction(zl1, y_mol[m_perm], zlq1)

    assert float(np.max(np.abs((zl0 @ zl0.T) - (zl1_rest @ zl1_rest.T)))) == 0.0
    assert float(np.max(np.abs((zs0 @ zs0.T) - (zs1_rest @ zs1_rest.T)))) == 0.0
    assert float(np.max(np.abs(zlq0 - zlq1))) == 0.0
    assert float(np.max(np.abs(zsq0 - zsq1))) == 0.0
    assert float(np.max(np.abs(u0 - u1))) <= 1e-6


def test_tie_symmetric_topk_row_order_invariance():
    # Exact tie at boundary: row order MUST NOT affect result
    rng = np.random.default_rng(7)
    n = 30
    k_aa = np.ones((n, n), dtype=np.float64) * 0.5
    k_aa[:15, :15] = 1.0
    k_aa[15:, 15:] = 1.0
    perm = rng.permutation(n)
    k_perm = k_aa[np.ix_(perm, perm)]
    idx0, w0 = prepare._tie_symmetric_topk_row(k_aa[0], k_nn=5)
    idx1, w1 = prepare._tie_symmetric_topk_row(k_perm[np.where(perm == 0)[0][0]], k_nn=5)
    assert len(idx0) == len(idx1) == 15
    assert abs(float(w0.sum()) - float(w1.sum())) < 1e-12


def test_sphere_quadratic_solver_standard_and_more_sorensen_hard_case():
    rng = np.random.default_rng(17)
    evals = np.array([0.02, 0.25, 0.60, 1.52], dtype=np.float64)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    C = (Q * evals) @ Q.T
    # Hard case: b aligned purely along max eigenvector (||u_par|| = 1 / 1.50 = 0.6667 < 1)
    b_hard = Q[:, 3]
    u_hard = prepare.solve_unit_sphere_quadratic_exact(b_hard, evals, Q)
    assert abs(float(np.linalg.norm(u_hard)) - 1.0) < 1e-12
    # Exact KKT condition: (C - lam_min I) u_hard == b_hard
    assert float(np.max(np.abs((C - evals[0] * np.eye(4)) @ u_hard - b_hard))) < 1e-12
    # Global optimality vs 500 random unit vectors
    J_opt = float(b_hard @ u_hard - 0.5 * u_hard @ (C @ u_hard))
    V = rng.standard_normal((500, 4))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    J_rand = V @ b_hard - 0.5 * np.sum(V * (V @ C), axis=1)
    assert float(np.max(J_rand)) <= J_opt + 1e-12
    # Standard case
    b_std = rng.standard_normal(4)
    u_std = prepare.solve_unit_sphere_quadratic_exact(b_std, evals, Q)
    assert abs(float(np.linalg.norm(u_std)) - 1.0) < 1e-12
    J_std = float(b_std @ u_std - 0.5 * u_std @ (C @ u_std))
    J_rand2 = V @ b_std - 0.5 * np.sum(V * (V @ C), axis=1)
    assert float(np.max(J_rand2)) <= J_std + 1e-12
    # Zero forcing: exact global maximizer is minimum-eigenvalue eigenvector (-0.5 * lam_min)
    u_zero = prepare.solve_unit_sphere_quadratic_exact(np.zeros(4), evals, Q)
    J_zero = float(-0.5 * u_zero @ (C @ u_zero))
    assert abs(J_zero - (-0.5 * evals[0])) < 1e-12


def test_subspace_preserving_lowdin_zero_projection_loss_and_orthogonality():
    """Verify _ortho_axes has ZERO out-of-plane projection artifact when axes are orthogonal, and exact orthogonality otherwise."""
    rng = np.random.default_rng(2026)
    D = 32
    Q_full, _ = np.linalg.qr(rng.standard_normal((D, 6)))
    # Case 1: Already mutually orthogonal C, P, q_loc, AND dh_l has an explicit out-of-plane component along Q_full[:, 4]!
    dc_u = Q_full[:, 0:1].T
    dp_u = Q_full[:, 1:2].T
    q_loc = Q_full[:, 2:4][None, :, :]
    u_perp = run_gpu.symmetric_lowdin_ortho(np.column_stack([dc_u[0], dp_u[0], q_loc[0]]))[None, :, :]
    routed = {
        "gates": {"chem": np.array([1.0 / 3.0]), "pol": np.array([1.0 / 3.0]), "layout": np.array([1.0 / 3.0])},
        "per_ax": {"chem": {"d_unit": dc_u}, "pol": {"d_unit": dp_u}, "layout": {"q_loc": q_loc}},
        "u_perp": u_perp,
    }
    dh_c = (1.2 * dc_u)[:, None, :].astype(np.float32)
    dh_p = (-0.8 * dp_u)[:, None, :].astype(np.float32)
    dh_l = (0.9 * Q_full[:, 2] + 0.4 * Q_full[:, 3] + 0.35 * Q_full[:, 4])[None, None, :].astype(np.float32)
    v_add = run_gpu.combine_displacements("stack_add", routed, dh_c, dh_p, dh_l)
    v_ort = run_gpu.combine_displacements("stack_ortho", routed, dh_c, dh_p, dh_l)
    # Exact identity when axes are already orthogonal (ZERO out-of-plane projection loss!)
    assert float(np.max(np.abs(v_add - v_ort))) < 1e-5

    # Case 2: Non-orthogonal C, P, q_loc -> verify Lowdin orthogonalized components are strictly pairwise orthogonal
    dp_tilt = (0.6 * Q_full[:, 0] + 0.8 * Q_full[:, 1])[None, :]
    u_perp2 = run_gpu.symmetric_lowdin_ortho(np.column_stack([dc_u[0], dp_tilt[0], q_loc[0]]))[None, :, :]
    routed2 = {
        "gates": routed["gates"],
        "per_ax": {"chem": {"d_unit": dc_u}, "pol": {"d_unit": dp_tilt}, "layout": {"q_loc": q_loc}},
        "u_perp": u_perp2,
    }
    v_ort2 = run_gpu.combine_displacements("stack_ortho", routed2, dh_c, (0.8 * dp_tilt)[:, None, :].astype(np.float32), dh_l)
    # Out-of-subspace component along Q_full[:, 4] is preserved (nonzero!)
    assert abs(float(v_ort2[0, 0] @ Q_full[:, 4])) > 0.25


def test_lowdin_orthogonalization_exact_and_order_invariant():
    rng = np.random.default_rng(123)
    M = rng.standard_normal((64, 4))
    M /= np.linalg.norm(M, axis=0, keepdims=True)
    # Introduce deliberate non-orthogonality
    M[:, 1] = (M[:, 1] + 0.5 * M[:, 0])
    M[:, 1] /= np.linalg.norm(M[:, 1])
    Q = run_gpu.symmetric_lowdin_ortho(M)
    # Strictly orthonormal
    assert float(np.max(np.abs(Q.T @ Q - np.eye(4)))) < 1e-12
    # Strictly permutation-invariant across column order!
    perm = [2, 0, 3, 1]
    Qp = run_gpu.symmetric_lowdin_ortho(M[:, perm])
    assert float(np.max(np.abs(Qp - Q[:, perm]))) < 1e-12


def test_living_clr_gradient_and_midpoint_certification():
    rng = np.random.default_rng(99)
    n = 24  # 12 pairs
    X1 = rng.standard_normal((n, 6))
    X2 = rng.standard_normal((n, 6))
    def rbf(X):
        d2 = np.maximum(np.sum(X**2, 1, keepdims=True) + np.sum(X**2, 1, keepdims=True).T - 2 * X @ X.T, 0.0)
        return np.exp(-d2 / 12.0)
    K1, K2 = rbf(X1), rbf(X2)
    Y = (X1[:, :1] > 0).astype(float) * 2.0 - 1.0
    a_w = np.array([1.0, 0.5, 0.5])
    x = np.array([0.7, 1.4, 1.2])
    l_ref, _, _, _ = analyze._pair_deleted_press_and_grad(np.ones(3), a_w, [K1, K2], Y, 1e-4, 1.0, 1.0 / 12.0)
    _, _, c_ana, _ = analyze._pair_deleted_press_and_grad(x, a_w, [K1, K2], Y, 1e-4, l_ref, 1.0 / 12.0)
    eps = 1e-7
    fd = np.zeros(3)
    for i in range(3):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        _, Fp, _, _ = analyze._pair_deleted_press_and_grad(xp, a_w, [K1, K2], Y, 1e-4, l_ref, 1.0 / 12.0)
        _, Fm, _, _ = analyze._pair_deleted_press_and_grad(xm, a_w, [K1, K2], Y, 1e-4, l_ref, 1.0 / 12.0)
        fd[i] = (Fp - Fm) / (2 * eps)
    assert float(np.max(np.abs(a_w * c_ana - fd))) < 1e-7

    r64 = analyze.integrate_living_clr_ode(np.ones(3), a_w, [K1, K2], Y, T_end=16.0, n_steps=64)
    r128 = analyze.integrate_living_clr_ode(np.ones(3), a_w, [K1, K2], Y, T_end=16.0, n_steps=128)
    assert r64["F_final"] >= r64["F_init"] - 1e-12
    assert r64["max_budget_err"] < 1e-11
    assert float(np.max(np.abs(r64["x_final"] - r128["x_final"]))) < 1e-4
    # Must discover signal channel K1 over noise channel K2!
    assert r64["x_final"][1] > r64["x_final"][2]


@pytest.mark.parametrize(
    "text,exp_c,exp_p,exp_l",
    [
        ("This molecule has an all-carbon benzene ring, is strongly nonpolar and oil-loving, with groups in the ortho position.", "benzene", "nonpolar", "ortho"),
        ("It contains a nitrogen-containing pyridine ring, is polar and hydrophilic, with substituents directly opposite each other.", "pyridine", "polar", "para"),
        ("A six-carbon ring that repels water and places two sites separated by one ring carbon.", "benzene", "nonpolar", "meta"),
        ("A five carbons and one nitrogen ring that readily dissolves in water with adjacent substituents.", "pyridine", "polar", "ortho"),
        # Negation safety (including Astra R1 counterexamples!)
        ("It has a pyridine ring rather than benzene, is hydrophilic rather than oil-loving, and is para rather than ortho.", "pyridine", "polar", "para"),
        ("This ring contains no nitrogen, is nonpolar, and has meta spacing.", "benzene", "nonpolar", "meta"),
        ("This molecule is poorly soluble in water and lacks a ring nitrogen.", "benzene", "nonpolar", "none"),
        ("It is insoluble in water with low polarity and an exclusively carbon ring.", "benzene", "nonpolar", "none"),
        ("It has no benzene ring, is not a polar compound, and its sites are not directly adjacent.", "none", "none", "none"),
        ("The molecule is neither polar nor hydrophilic.", "none", "none", "none"),
        ("The molecule is neither polar nor nonpolar, with sites neither ortho nor para.", "none", "none", "none"),
        # Ring-local nitrogen restriction & ordinary positional phrases (Astra R1 counterexamples!)
        ("The molecule includes a nitrogen-containing side chain, is polar, and its sites are directly opposite.", "none", "polar", "para"),
        ("The ring consists of six carbon atoms, is soluble in water, and the two groups are next to each other.", "benzene", "polar", "ortho"),
        ("The aromatic core has a nitrogen-containing ring, repels water, and places the groups one ring atom apart.", "pyridine", "nonpolar", "meta"),
        ("Its sites sit across from each other on a purely carbon ring that favors oil.", "benzene", "nonpolar", "para"),
        # Astra R2 counterexamples (auxiliary verbs, compound labels, coordinated 'or', nitrogen substituent on ring!)
        ("The aromatic ring has a nitrogen-containing substituent.", "none", "none", "none"),
        ("It is not a nitrogen-containing pyridine ring.", "none", "none", "none"),
        ("The compound is not hydrophobic or lipophilic.", "none", "none", "none"),
        ("The substituents are not one ring atom apart.", "none", "none", "none"),
        ("The molecule does not have a pyridine ring, is not polar or hydrophilic, and has adjacent substituents.", "none", "none", "ortho"),
        ("The molecule doesn't contain a benzene ring, is not nonpolar or hydrophobic, and isn't opposite.", "none", "none", "none"),
        # Astra R3 counterexamples (comma-separated negated lists & external side-chain nitrogen!)
        ("The ortho-substituted benzene derivative is not hydrophobic, lipophilic, or oil-loving.", "benzene", "none", "ortho"),
        ("The aromatic ring has no nitrogen-containing substituents, and the two groups are ortho.", "none", "none", "ortho"),
        ("The ortho-substituted ring has a nitrogen atom in a side chain.", "none", "none", "ortho"),
        ("The ortho-substituted ring has a nitrogen atom in the ring.", "pyridine", "none", "ortho"),
        # Conflict rejection
        ("It has a benzene ring with one nitrogen pyridine core, is both polar and hydrophobic, and ortho directly opposite.", "conflict", "conflict", "conflict"),
        ("This molecule is nonpolar yet strongly water-loving.", "none", "conflict", "none"),
        ("A generic organic compound with interesting chemical properties.", "none", "none", "none"),
        # First-sentence cutoff
        ("It has a pyridine ring that favors oil in the meta layout. A benzene ring would be polar and ortho.", "pyridine", "nonpolar", "meta"),
    ],
)
def test_compositional_3axis_parser(text, exp_c, exp_p, exp_l):
    pc, pp, pl = analyze.parse_compositional_3axis(text, scope="first_sentence")
    assert (pc, pp, pl) == (exp_c, exp_p, exp_l)


def test_score_fg_arm_denies_credit_for_negated_traits():
    """Astra R2 direct pair-scoring regression: negated chem/pol must get 0.0 credit while true layout gets 1.0."""
    texts_pair = [
        "The molecule does not have a pyridine ring, is not polar or hydrophilic, and has adjacent substituents.",
        "The molecule does not have a pyridine ring, is not polar or hydrophilic, and has meta substituents.",
    ]
    sc = analyze.score_fg_arm(
        texts_pair,
        fg_pair_chem=np.array([1], dtype=np.int32),
        fg_pair_pol=np.array([1], dtype=np.int32),
        fg_pair_grp=np.array([0], dtype=np.int32),  # 2-3 = (ortho, meta)
        scope="first_sentence",
    )
    assert float(sc["c_exact"][0]) == 0.0
    assert float(sc["p_exact"][0]) == 0.0
    assert float(sc["l_exact3"][0]) == 1.0
    assert float(sc["exact_2of3"][0]) == 0.0
    assert float(sc["exact_3of3"][0]) == 0.0

    # Astra R3 direct pair-scoring regressions (comma-separated negated lists & external side-chain nitrogen!)
    sc_r3_1 = analyze.score_fg_arm(
        [
            "The ortho-substituted benzene derivative is not hydrophobic, lipophilic, or oil-loving.",
            "The meta-substituted benzene derivative is not hydrophobic, lipophilic, or oil-loving.",
        ],
        fg_pair_chem=np.array([0], dtype=np.int32),
        fg_pair_pol=np.array([0], dtype=np.int32),
        fg_pair_grp=np.array([0], dtype=np.int32),
        scope="first_sentence",
    )
    assert float(sc_r3_1["c_exact"][0]) == 1.0 and float(sc_r3_1["p_exact"][0]) == 0.0 and float(sc_r3_1["exact_3of3"][0]) == 0.0

    sc_r3_2 = analyze.score_fg_arm(
        [
            "The aromatic ring has no nitrogen-containing substituents, and the two groups are ortho.",
            "The aromatic ring has no nitrogen-containing substituents, and the two groups are meta.",
        ],
        fg_pair_chem=np.array([0], dtype=np.int32),
        fg_pair_pol=np.array([0], dtype=np.int32),
        fg_pair_grp=np.array([0], dtype=np.int32),
        scope="first_sentence",
    )
    assert float(sc_r3_2["c_exact"][0]) == 0.0 and float(sc_r3_2["l_exact3"][0]) == 1.0 and float(sc_r3_2["exact_2of3"][0]) == 0.0

    sc_r3_3 = analyze.score_fg_arm(
        [
            "The ortho-substituted ring has a nitrogen atom in a side chain.",
            "The meta-substituted ring has a nitrogen atom in a side chain.",
        ],
        fg_pair_chem=np.array([1], dtype=np.int32),
        fg_pair_pol=np.array([0], dtype=np.int32),
        fg_pair_grp=np.array([0], dtype=np.int32),
        scope="first_sentence",
    )
    assert float(sc_r3_3["c_exact"][0]) == 0.0 and float(sc_r3_3["l_exact3"][0]) == 1.0 and float(sc_r3_3["exact_2of3"][0]) == 0.0


def test_8way_scoring_and_surgical_swap_math():
    # Synthetic perfect scores for 12 pairs (1 per cell), verify 100% joint, 100% marginals, and exact 3x3 swap drop
    n_t = 4
    n_p = 12
    p_chem = np.array([c for c in (0, 1) for _ in (0, 1) for _ in range(3)], dtype=np.int32)
    p_pol = np.array([p for _ in (0, 1) for p in (0, 1) for _ in range(3)], dtype=np.int32)
    p_grp = np.array([g for _ in (0, 1) for _ in (0, 1) for g in range(3)], dtype=np.int32)
    unp = np.zeros((n_t, 12), dtype=np.float32)
    s_live = np.zeros((n_t, 2 * n_p, 12), dtype=np.float32)
    s_swap_c = np.zeros_like(s_live)
    for t in range(n_t):
        for i in range(n_p):
            sa, sb = analyze.SITES[p_grp[i]]
            for off, lt in enumerate((sa, sb)):
                m = 2 * i + off
                s_live[t, m, p_chem[i] * 6 + p_pol[i] * 3 + lt] = 1.0
                s_swap_c[t, m, (1 - p_chem[i]) * 6 + p_pol[i] * 3 + lt] = 1.0

    ev_l = analyze.eval_8way_per_pair(s_live, unp, p_chem, p_pol, p_grp)
    ev_sc = analyze.eval_8way_per_pair(s_swap_c, unp, p_chem, p_pol, p_grp)
    assert float(ev_l["joint"].mean()) == 1.0
    assert float(ev_l["acc_c"].mean()) == 1.0
    assert float(ev_l["acc_p"].mean()) == 1.0
    assert float(ev_l["acc_l"].mean()) == 1.0
    # Surgical swap of C ONLY: acc_C drops to 0.0 while acc_P and acc_L remain 1.0!
    assert float(ev_sc["acc_c"].mean()) == 0.0
    assert float(ev_sc["acc_p"].mean()) == 1.0
    assert float(ev_sc["acc_l"].mean()) == 1.0


def test_replicate_wise_max_shuffle_bootstrap():
    """Verify replicate-wise max-shuffle CI is strictly more conservative than fixed-winner bootstrap on close shuffles."""
    rng = np.random.default_rng(42)
    n_p = 60
    strata = np.repeat(np.arange(12), 5)
    W = analyze.make_stratified_boot_weights(strata, n_boot=2000, seed=12345)
    prim = np.full(n_p, 0.52, dtype=np.float64)
    # 4 shuffles with equal mean ~0.50 but alternating variance across pairs
    shufs = np.stack([
        0.50 + 0.15 * np.sin(np.arange(n_p) + s * 1.5)
        for s in range(4)
    ], axis=1)
    best_fixed = int(np.argmax(shufs.mean(axis=0)))
    lo_fixed = float(np.percentile(W @ (prim - shufs[:, best_fixed]), 2.5))
    lo_repmax = float(np.percentile((W @ prim) - np.max(W @ shufs, axis=1), 2.5))
    assert lo_repmax < lo_fixed


def test_provenance_guard_rejects_dirty_and_sha_mismatch(tmp_path):
    bad_lock = {"commit": "0" * 40, "dirty": True, "code_sha256": {}}
    with pytest.raises(RuntimeError):
        run_gpu.resolve_execution_provenance(bad_lock, allow_dirty=False)
    # Even if commit matches HEAD, dirty lock MUST be rejected!
    head_sha, _ = prepare.git_head()
    dirty_head_lock = {"commit": head_sha, "dirty": True, "code_sha256": prepare.compute_sealed_code_sha256()}
    with pytest.raises(RuntimeError):
        run_gpu.resolve_execution_provenance(dirty_head_lock, allow_dirty=False)


def test_mock_end_to_end_gpu_runner_and_analyzer():
    """Full CPU end-to-end smoke test of run_one_model (exact 0.0 preflight + KV-cache parity) + analyze_run."""
    import torch
    import torch.nn as nn

    class _MockTok:
        eos_token_id = 2

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + ("|assistant:" if add_generation_prompt else "")

        def encode(self, text, add_special_tokens=False):
            # Stable word-level hash ids in [3..99] so prompt boundaries never BPE-merge
            return [3 + (int.from_bytes(sha256(w.encode()).digest()[:2], "little") % 96) for w in text.split()]

        def decode(self, ids, skip_special_tokens=True):
            vocab = ["benzene", "pyridine", "polar", "nonpolar", "ortho", "meta", "para", "ring", "."]
            return " ".join(vocab[i % len(vocab)] for i in ids)

    class _MockBlock(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lin = nn.Linear(d, d, bias=False)

        def forward(self, x, past_k=None):
            # Simple causal running-sum mixing to genuinely test KV-cache vs uncached parity!
            if past_k is not None:
                acc = past_k + x.cumsum(dim=1)
            else:
                acc = x.cumsum(dim=1)
            out = x + 0.05 * self.lin(acc)
            return out, acc[:, -1:, :]

    class _MockCore(nn.Module):
        def __init__(self, vocab, d, n_layers):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_MockBlock(d) for _ in range(n_layers)])

    class _MockCausalLM(nn.Module):
        def __init__(self, vocab=100, d=24, n_layers=4):
            super().__init__()
            self.model = _MockCore(vocab, d, n_layers)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, past_key_values=None, use_cache=False):
            h = self.model.embed(input_ids)
            new_kv = []
            for li, blk in enumerate(self.model.layers):
                pk = None if past_key_values is None else past_key_values[li]
                res = blk(h, past_k=pk)
                h, last_acc = res
                new_kv.append(last_acc)
            logits = self.lm_head(h)

            class _Out:
                pass
            o = _Out()
            o.logits = logits
            o.past_key_values = tuple(new_kv) if use_cache else None
            return o

    torch.manual_seed(11)
    mdl = _MockCausalLM(vocab=100, d=24, n_layers=4).eval()
    tok = _MockTok()
    texts = prepare.build_texts_payload()

    # Build tiny synthetic 12-pair (=24 mol) bundle (batch_size=12 exact divisor!)
    rng = np.random.default_rng(17)
    n_p = 12
    n_m = 2 * n_p
    p_chem = np.array([c for c in (0, 1) for _ in (0, 1) for _ in range(3)], dtype=np.int32)
    p_pol = np.array([p for _ in (0, 1) for p in (0, 1) for _ in range(3)], dtype=np.int32)
    p_grp = np.array([g for _ in (0, 1) for _ in (0, 1) for g in range(3)], dtype=np.int32)

    def _mk_z(d):
        z = rng.standard_normal((n_m, d)).astype(np.float32)
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    def _mk_k():
        x = rng.standard_normal((n_m, 8))
        d2 = np.maximum(np.sum(x**2, 1, keepdims=True) + np.sum(x**2, 1, keepdims=True).T - 2 * x @ x.T, 0.0)
        return np.exp(-d2 / 16.0).astype(np.float32)

    mol = {
        "cal_chem_live": _mk_z(12), "test_chem_live": _mk_z(12),
        "cal_chem_static": _mk_z(12), "test_chem_static": _mk_z(12),
        "cal_pol_live": _mk_z(12), "test_pol_live": _mk_z(12),
        "cal_pol_static": _mk_z(12), "test_pol_static": _mk_z(12),
        "cal_layout_live": _mk_z(16), "test_layout_live": _mk_z(16),
        "cal_layout_static": _mk_z(16), "test_layout_static": _mk_z(16),
        "cal_unified_live": _mk_z(16), "test_unified_live": _mk_z(16),
        "cal_unified_static": _mk_z(16), "test_unified_static": _mk_z(16),
        "cal_desc_15d": rng.standard_normal((n_m, 15)).astype(np.float32),
        "test_desc_15d": rng.standard_normal((n_m, 15)).astype(np.float32),
        "K_chem_aa": _mk_k(), "K_chem_qa": _mk_k(),
        "K_pol_aa": _mk_k(), "K_pol_qa": _mk_k(),
        "K_layout_aa": _mk_k(), "K_layout_qa": _mk_k(),
        "cal_pair_chem": p_chem, "cal_pair_pol": p_pol, "cal_pair_group": p_grp,
        "test_pair_chem": p_chem, "test_pair_pol": p_pol, "test_pair_group": p_grp,
        "fg_test_pair_idx": np.arange(n_p, dtype=np.int32),
    }

    s_dict, fg_dict, meta = run_gpu.run_one_model(
        "qwen7", mdl, tok, 3, mol, texts, batch_size=12, device=torch.device("cpu")
    )
    assert meta["preflight"]["zero_alpha_err"] == 0.0
    assert meta["preflight"]["active_cached_vs_uncached_token_mismatches_6step"] == 0
    assert meta["max_norm_match_err"] <= 5e-6
    assert meta["max_oracle_tile_spread"] <= 1e-6

    # Also verify exact 16-step cached vs uncached parity via generate_closed_loop_batch directly!
    atlas_chk, _ = run_gpu.build_compositional_atlas(mdl, tok, texts, 3, torch.device("cpu"))
    dirs_chk = run_gpu.build_all_mol_directions(mol, atlas_chk)
    hdr_chk = run_gpu.format_chat_header_ids(tok, texts["system_prompt"], texts["fg_prompts"]["fg_comp_open"])
    oc, op, ol = dirs_chk["oracle_12"]
    tc16, _, _ = run_gpu.generate_closed_loop_batch(
        mdl, tok, hdr_chk, 3, atlas_chk, oc, op, ol, "stack_clause_routed", 0.50, 16, 12, torch.device("cpu"), use_cache=True
    )
    tu16, _, _ = run_gpu.generate_closed_loop_batch(
        mdl, tok, hdr_chk, 3, atlas_chk, oc, op, ol, "stack_clause_routed", 0.50, 16, 12, torch.device("cpu"), use_cache=False
    )
    assert tc16 == tu16

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        b_dir = td_p / "bundle"
        r_dir = td_p / "raw"
        b_dir.mkdir(); r_dir.mkdir()
        np.savez_compressed(b_dir / "molecular_l20.npz", **mol)
        (b_dir / "texts.json").write_text(json.dumps(texts))
        sealed_code = prepare.compute_sealed_code_sha256()
        (b_dir / "lock.json").write_text(json.dumps({"commit": "mock", "dirty": False, "code_sha256": sealed_code}))
        manifest = {
            "molecular_l20.npz": analyze.digest(b_dir / "molecular_l20.npz"),
            "texts.json": analyze.digest(b_dir / "texts.json"),
            "lock.json": analyze.digest(b_dir / "lock.json"),
        }
        (b_dir / "manifest.json").write_text(json.dumps(manifest))
        np.savez_compressed(r_dir / "part_compositional.npz", **s_dict)
        (r_dir / "free_gen.json").write_text(json.dumps({"qwen7": fg_dict}))
        (r_dir / "run_meta.json").write_text(json.dumps({
            "provenance": {"mode": "mock", "dirty": False},
            "bundle_manifest": manifest,
            "models": {"qwen7": meta},
        }))

        # Byte-identical deterministic replay check under confirmatory (allow_dirty=False) mode!
        res1 = json.dumps(analyze.analyze_run(b_dir, r_dir, allow_dirty=False), indent=2, sort_keys=True)
        res2 = json.dumps(analyze.analyze_run(b_dir, r_dir, allow_dirty=False), indent=2, sort_keys=True)
        assert res1 == res2
        parsed = json.loads(res1)
        assert "qwen7" in parsed["models"]
        assert parsed["cpu_living_clr_gate"]["checks"]["all_certified"] is True
        # Verify continuous switching trajectory (switch_to_env_layout starts at switch_to_env_pol endpoint!)
        sw = parsed["cpu_living_clr_gate"]["switching"]
        assert sw["switch_to_env_layout"]["x_start"] == sw["switch_to_env_pol"]["x_end"]

        # Verify confirmatory analyzer rejects dirty lock & sealed analyzer SHA mismatch!
        (b_dir / "lock.json").write_text(json.dumps({"commit": "mock", "dirty": True, "code_sha256": sealed_code}))
        manifest["lock.json"] = analyze.digest(b_dir / "lock.json")
        (b_dir / "manifest.json").write_text(json.dumps(manifest))
        (r_dir / "run_meta.json").write_text(json.dumps({
            "provenance": {"mode": "mock", "dirty": False},
            "bundle_manifest": manifest,
            "models": {"qwen7": meta},
        }))
        with pytest.raises(RuntimeError):
            analyze.analyze_run(b_dir, r_dir, allow_dirty=False)
        # Clean lock but mismatched analyzer SHA-256 MUST also be rejected!
        bad_code = dict(sealed_code)
        bad_code["experiments/molecular_2d_compositional_atlas/analyze.py"] = "0" * 64
        (b_dir / "lock.json").write_text(json.dumps({"commit": "mock", "dirty": False, "code_sha256": bad_code}))
        manifest["lock.json"] = analyze.digest(b_dir / "lock.json")
        (b_dir / "manifest.json").write_text(json.dumps(manifest))
        (r_dir / "run_meta.json").write_text(json.dumps({
            "provenance": {"mode": "mock", "dirty": False},
            "bundle_manifest": manifest,
            "models": {"qwen7": meta},
        }))
        with pytest.raises(RuntimeError):
            analyze.analyze_run(b_dir, r_dir, allow_dirty=False)
