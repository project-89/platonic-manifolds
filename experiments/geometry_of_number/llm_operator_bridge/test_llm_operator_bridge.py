"""Offline unit test suite for Experiment R-J3 (runs cleanly under both `-B` and `-B -O`)."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_prime_microscope.extract import CONFIRMATORY_INTEGERS
from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    build_decimal_basis,
    build_extended_basis,
    prepare_train_test_spheres,
    residualize,
    unit_rows,
)
from experiments.geometry_of_number.llm_prime_microscope.physics import cayley_so
from experiments.geometry_of_number.llm_operator_bridge.operators import (
    build_decimal_pair10_basis,
    build_vertex_disjoint_weyl_split,
    eval_cross_model_operator_conjugation,
    eval_gate3_freedman_lane,
    eval_single_model_operator_geometry,
    fit_model_operators,
    rel_commutator_norm,
    so_commutant_min_sv,
)
from experiments.geometry_of_number.llm_operator_bridge.physics import (
    MATCHED_K_INIT,
    audit_joint_first_laws_and_equivariance,
    eval_joint_F_and_rate,
    integrate_joint_trajectory,
    run_joint_bridge_arm,
)
from experiments.geometry_of_number.llm_operator_bridge.run import (
    BUNDLE_FILES,
    write_deterministic_npz,
)
from experiments.geometry_of_number.llm_operator_bridge.score import holm_adjust, score_rj3


class TestRJ3OperatorBridge(unittest.TestCase):
    def test_q_dec_pair10_exact_mod4_annihilation_and_mod8_escape(self) -> None:
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        tl = np.full(len(ns), 7, dtype=np.int64)
        Q_dec = build_decimal_basis(ns, tl)
        Q_ext = build_extended_basis(ns, tl)
        Q_p10 = build_decimal_pair10_basis(ns, tl)

        self.assertEqual(Q_p10.shape, (799, 120))
        ortho_err = float(np.max(np.abs(Q_p10.T @ Q_p10 - np.eye(Q_p10.shape[1]))))
        self.assertLessEqual(ortho_err, 1e-13)
        self.assertLessEqual(float(np.max(np.abs(residualize(Q_dec, Q_p10)))), 1e-13)
        self.assertLessEqual(float(np.max(np.abs(residualize(Q_ext, Q_p10)))), 1e-13)

        v_n2 = (ns.astype(np.float64) ** 2)[:, None]
        self.assertLessEqual(float(np.linalg.norm(residualize(v_n2, Q_p10)) / np.linalg.norm(v_n2)), 1e-13)

        for r in range(4):
            v = ((ns % 4) == r).astype(np.float64)[:, None]
            self.assertLessEqual(float(np.linalg.norm(residualize(v, Q_p10)) / np.linalg.norm(v)), 1e-13)

        v_mod8 = ((ns % 8) == 0).astype(np.float64)[:, None]
        self.assertGreater(float(np.linalg.norm(residualize(v_mod8, Q_p10)) / np.linalg.norm(v_mod8)), 0.50)

        v_mod7 = ((ns % 7) == 0).astype(np.float64)[:, None]
        self.assertGreater(float(np.linalg.norm(residualize(v_mod7, Q_p10)) / np.linalg.norm(v_mod7)), 0.50)

    def test_vertex_disjoint_weyl_split_and_50_disjoint_pentuples(self) -> None:
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        tr_idx, te_idx, pents = build_vertex_disjoint_weyl_split(ns)
        self.assertEqual(len(tr_idx), 500)
        self.assertEqual(len(te_idx), 299)
        self.assertEqual(len(set(tr_idx.tolist()) & set(te_idx.tolist())), 0)
        self.assertEqual(len(pents), 99)

        te_ns = ns[te_idx]
        tr_set = set(ns[tr_idx].tolist())
        disj_verts = []
        for p in pents:
            n0 = int(te_ns[p[0]])
            verts = [int(te_ns[idx]) for idx in p]
            self.assertEqual(verts, [n0, n0 + 1, 2 * n0, 2 * n0 + 1, 2 * n0 + 2])
            self.assertEqual(len(set(verts) & tr_set), 0)
            if n0 % 2 == 0:
                disj_verts.extend(verts)
        # 50 even pentuples x 5 vertices = 250 strictly pairwise-distinct integers!
        self.assertEqual(len(disj_verts), 250)
        self.assertEqual(len(set(disj_verts)), 250)

    def test_exact_weyl_matrix_algebra_and_so_commutant_collapse_z11(self) -> None:
        q = 11
        S = np.zeros((q, q), dtype=np.float64)
        M2 = np.zeros((q, q), dtype=np.float64)
        for x in range(q):
            S[x, (x + 1) % q] = 1.0
            M2[x, (2 * x) % q] = 1.0
        # Project onto centered (q-1)-dim hyperplane 1^perp
        ones = np.ones((q, 1), dtype=np.float64) / np.sqrt(q)
        Q_all, _ = np.linalg.qr(np.hstack([ones, np.eye(q)[:, 1:]]))
        B = Q_all[:, 1:]  # q x (q-1), orthonormal
        Sc = B.T @ S @ B
        S2c = Sc @ Sc
        M2c = B.T @ M2 @ B

        # Exact row-vector Weyl law: S M2 = M2 S^2
        self.assertLessEqual(float(np.linalg.norm(Sc @ M2c - M2c @ Sc @ Sc)), 1e-13)
        self.assertLessEqual(rel_commutator_norm(Sc, S2c), 1e-13)
        self.assertGreater(rel_commutator_norm(Sc, M2c), 0.30)

        sv_single, _ = so_commutant_min_sv([Sc])
        sv_comm, _ = so_commutant_min_sv([Sc, S2c])
        sv_weyl, _ = so_commutant_min_sv([Sc, M2c])
        self.assertLessEqual(sv_single, 1e-12)
        self.assertLessEqual(sv_comm, 1e-12)
        self.assertGreater(sv_weyl, 0.50)

    def test_finite_difference_gradient_joint_and_conjugation(self) -> None:
        rng = np.random.default_rng(42)
        M, D = 24, 6
        ZA = unit_rows(rng.normal(size=(M, D)))
        ZB = unit_rows(rng.normal(size=(M, D)))
        ops_A = [rng.normal(size=(D, D)), rng.normal(size=(D, D))]
        ops_B = [rng.normal(size=(D, D)), rng.normal(size=(D, D))]
        ZA_ops = [unit_rows(ZA @ A) for A in ops_A]
        ZB_ops = [unit_rows(ZB @ B) for B in ops_B]
        op_norms = [float(np.linalg.norm(A) * np.linalg.norm(B)) for A, B in zip(ops_A, ops_B)]

        X = rng.normal(size=(D, D))
        R = cayley_so(0.3 * (X - X.T))
        K = rng.uniform(0.3, 1.5, size=M)
        F0, rate0, xi, dK, _ = eval_joint_F_and_rate(
            ZA, ZB, R, K, ZA_ops, ZB_ops, ops_A, ops_B, op_norms,
            w_op=0.35, lam_conj=0.25, r_clr=10.0, eta_R=2.5, eta_K=0.8,
            living_K=True, compute_F=True,
        )
        # Central finite-difference along exact velocity (dR/dt = eta_R R xi, dK/dt = dK)
        eps = 1e-6
        Rp = R @ cayley_so(eps * 2.5 * xi)
        Rm = R @ cayley_so(-eps * 2.5 * xi)
        Kp = K + eps * dK
        Km = K - eps * dK
        Fp, _, _, _, _ = eval_joint_F_and_rate(
            ZA, ZB, Rp, Kp, ZA_ops, ZB_ops, ops_A, ops_B, op_norms,
            w_op=0.35, lam_conj=0.25, r_clr=10.0, eta_R=2.5, eta_K=0.8,
            living_K=True, compute_F=True,
        )
        Fm, _, _, _, _ = eval_joint_F_and_rate(
            ZA, ZB, Rm, Km, ZA_ops, ZB_ops, ops_A, ops_B, op_norms,
            w_op=0.35, lam_conj=0.25, r_clr=10.0, eta_R=2.5, eta_K=0.8,
            living_K=True, compute_F=True,
        )
        fd_rate = (Fp - Fm) / (2.0 * eps)
        self.assertLessEqual(abs(fd_rate - rate0), 1e-7)
        self.assertGreater(rate0, 0.0)
        self.assertTrue(np.isfinite(F0))

    def test_fast_vs_full_trajectory_bit_exact_identical(self) -> None:
        rng = np.random.default_rng(7)
        M, D = 20, 6
        ZA = unit_rows(rng.normal(size=(M, D)))
        ZB = unit_rows(rng.normal(size=(M, D)))
        ops_A = [rng.normal(size=(D, D))]
        ops_B = [rng.normal(size=(D, D))]
        ZA_ops = [unit_rows(ZA @ ops_A[0])]
        ZB_ops = [unit_rows(ZB @ ops_B[0])]
        R0 = np.eye(D)
        K0 = np.full(M, MATCHED_K_INIT)

        t_fast = integrate_joint_trajectory(
            ZA, ZB, R0, K0, ZA_ops, ZB_ops, ops_A, ops_B,
            w_op=0.35, lam_conj=0.25, living_K=True, r_clr=10.0,
            T_end=2.0, dt=0.02, record_lyapunov=False,
        )
        t_full = integrate_joint_trajectory(
            ZA, ZB, R0, K0, ZA_ops, ZB_ops, ops_A, ops_B,
            w_op=0.35, lam_conj=0.25, living_K=True, r_clr=10.0,
            T_end=2.0, dt=0.02, record_lyapunov=True,
        )
        self.assertTrue(np.array_equal(t_fast["R"], t_full["R"]))
        self.assertTrue(np.array_equal(t_fast["K"], t_full["K"]))
        self.assertEqual(t_fast["F_end"], t_full["F_end"])

    def test_rk2_simpson_and_two_path_equivariance_live_and_frozen(self) -> None:
        rng = np.random.default_rng(99)
        M, D = 30, 6
        ZA = unit_rows(rng.normal(size=(M, D)))
        Q_true, _ = np.linalg.qr(rng.normal(size=(D, D)))
        ZB = unit_rows(ZA @ Q_true + 0.15 * rng.normal(size=(M, D)))
        ops_A = [rng.normal(size=(D, D)), rng.normal(size=(D, D))]
        ops_B = [Q_true.T @ A @ Q_true + 0.05 * rng.normal(size=(D, D)) for A in ops_A]
        ZA_ops = [unit_rows(ZA @ A) for A in ops_A]
        ZB_ops = [unit_rows(ZB @ B) for B in ops_B]

        aud = audit_joint_first_laws_and_equivariance(
            ZA, ZB, ZA_ops, ZB_ops, ops_A, ops_B,
            w_op=0.35, lam_conj=0.25, r_clr=10.0, seed=123,
            K_init=MATCHED_K_INIT, T_end=8.0, dt=0.02,
        )
        for arm in ("live", "frozen"):
            a = aud[arm]
            self.assertEqual(a["work_auto"], 0.0)
            self.assertTrue(0.20 <= a["refine_ratio"] <= 0.30, f"{arm} refine={a['refine_ratio']}")
            self.assertLessEqual(a["simpson_balance_err"], 1e-5)
            self.assertGreaterEqual(a["min_dF"], -1e-12)
            self.assertGreater(a["min_K"], 0.0)
            self.assertLessEqual(a["max_ortho_err"], 1e-12)
            self.assertLessEqual(a["max_det_err"], 1e-12)
        for det_tag in ("det_plus1", "det_minus1"):
            e = aud["two_path_equivariance"][det_tag]
            self.assertLessEqual(e["max_R_err"], 1e-12)
            self.assertLessEqual(e["max_K_err"], 1e-12)
            self.assertLessEqual(e["F_end_err"], 1e-12)

    def test_zero_leakage_operator_train_only(self) -> None:
        rng = np.random.default_rng(11)
        ns = np.arange(201, 401, dtype=np.int64)
        XA = rng.normal(size=(200, 32))
        XB = rng.normal(size=(200, 32))
        Q = build_decimal_basis(ns)
        tr = np.arange(0, 120)
        te = np.arange(120, 200)
        ZA1, _, ZB1, _ = prepare_train_test_spheres(XA, XB, tr, te, 8, Q, Q)
        ops1, _ = fit_model_operators(ZA1, ns[tr], ("+1", "+10"), lam=1.0)

        XA2, XB2 = XA.copy(), XB.copy()
        XA2[te] = XA2[te] * 1000.0 + 42.0
        XB2[te] = XB2[te] * -500.0 - 9.0
        ZA2, _, ZB2, _ = prepare_train_test_spheres(XA2, XB2, tr, te, 8, Q, Q)
        ops2, _ = fit_model_operators(ZA2, ns[tr], ("+1", "+10"), lam=1.0)

        self.assertEqual(float(np.max(np.abs(ZA1 - ZA2))), 0.0)
        self.assertEqual(float(np.max(np.abs(ZB1 - ZB2))), 0.0)
        for k in ("+1", "+10"):
            self.assertEqual(float(np.max(np.abs(ops1[k] - ops2[k]))), 0.0)

    def test_living_operator_bridge_beats_controls_synthetic(self) -> None:
        rng = np.random.default_rng(314)
        M_tr, M_te, D = 80, 40, 8
        ZA_tr = unit_rows(rng.normal(size=(M_tr, D)))
        ZA_te = unit_rows(rng.normal(size=(M_te, D)))
        Q_true, _ = np.linalg.qr(rng.normal(size=(D, D)))
        ZB_tr = unit_rows(ZA_tr @ Q_true + 0.12 * rng.normal(size=(M_tr, D)))
        ZB_te = unit_rows(ZA_te @ Q_true + 0.12 * rng.normal(size=(M_te, D)))
        ops_A = [np.linalg.qr(rng.normal(size=(D, D)))[0] for _ in range(2)]
        ops_B = [Q_true.T @ A @ Q_true for A in ops_A]

        # 40% random derangement corruption
        lie = np.arange(0, 32)
        pl = rng.permutation(lie)
        while np.any(pl == lie):
            pl = rng.permutation(lie)
        ZB_cor = ZB_tr.copy()
        ZB_cor[lie] = ZB_tr[pl]
        is_true = np.ones(M_tr, dtype=bool)
        is_true[lie] = False
        ZA_ops = [unit_rows(ZA_tr @ A) for A in ops_A]
        ZB_ops = [unit_rows(ZB_cor @ B) for B in ops_B]

        r_proc = run_joint_bridge_arm(ZA_tr, ZB_cor, ZA_te, ZB_te, is_true, ZA_ops, ZB_ops, ops_A, ops_B, "procrustes_point", 10.0, 1, T_end=16.0)
        r_frz = run_joint_bridge_arm(ZA_tr, ZB_cor, ZA_te, ZB_te, is_true, ZA_ops, ZB_ops, ops_A, ops_B, "frozen_op_bridge", 10.0, 1, T_end=16.0)
        r_br = run_joint_bridge_arm(ZA_tr, ZB_cor, ZA_te, ZB_te, is_true, ZA_ops, ZB_ops, ops_A, ops_B, "live_op_bridge", 10.0, 1, T_end=16.0)
        r_cj = run_joint_bridge_arm(ZA_tr, ZB_cor, ZA_te, ZB_te, is_true, ZA_ops, ZB_ops, ops_A, ops_B, "live_conj_only", 10.0, 1, T_end=16.0)

        self.assertGreater(r_br["held_cos"], r_proc["held_cos"] + 0.02)
        self.assertGreater(r_br["held_cos"], r_frz["held_cos"] + 0.01)
        self.assertGreater(r_cj["held_cos"], r_proc["held_cos"] + 0.02)
        self.assertGreater(r_br["K_ratio"], 10.0)
        self.assertGreater(r_br["lie_auc"], 0.98)

    def test_holm_adjust_and_deterministic_npz(self) -> None:
        adj = holm_adjust([0.001, 0.04, 0.02, 0.5])
        self.assertAlmostEqual(adj[0], 0.004, places=12)
        self.assertAlmostEqual(adj[2], 0.06, places=12)
        self.assertAlmostEqual(adj[1], 0.08, places=12)
        self.assertAlmostEqual(adj[3], 0.5, places=12)

        arrs = {"b": np.arange(5, dtype=np.float64), "a": np.ones((2, 3), dtype=np.int32)}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "one.npz"
            p2 = Path(tmp) / "two.npz"
            write_deterministic_npz(p1, arrs)
            write_deterministic_npz(p2, arrs)
            self.assertEqual(hashlib.sha256(p1.read_bytes()).hexdigest(), hashlib.sha256(p2.read_bytes()).hexdigest())

    def test_bundle_files_exist_and_zero_path_leaks(self) -> None:
        forbidden = ("/" + "Users/", "/" + "Volumes/", "/" + "home/", "/" + "private/tmp/")
        for rel in BUNDLE_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing bundle file: {rel}")
            if p.suffix in (".py", ".md", ".lean", ".json"):
                txt = p.read_text(encoding="utf-8")
                for bad in forbidden:
                    self.assertNotIn(bad, txt, f"Path leak {bad!r} found in {rel}")

    def test_p0_1_conjugation_einsum_matches_explicit_and_ar1_null_calibrated(self) -> None:
        """Regression test for Codex R1 P0-1: exact Q^T A Q contraction & AR(1) null calibration."""
        rng = np.random.default_rng(89)
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        N, D = len(ns), 16
        # Independent AR(1) Gaussian sequences (phi=0.85, zero cross-sequence arithmetic coupling)
        XA = np.zeros((N, D), dtype=np.float64)
        XB = np.zeros((N, D), dtype=np.float64)
        XA[0] = rng.normal(size=D)
        XB[0] = rng.normal(size=D)
        for i in range(1, N):
            XA[i] = 0.85 * XA[i - 1] + np.sqrt(1.0 - 0.85**2) * rng.normal(size=D)
            XB[i] = 0.85 * XB[i - 1] + np.sqrt(1.0 - 0.85**2) * rng.normal(size=D)
        perm = np.random.default_rng(2500).permutation(N)
        tr_idx, te_idx = np.sort(perm[:480]), np.sort(perm[480:])
        res = eval_cross_model_operator_conjugation(
            XA, XB, ns, tr_idx, te_idx, k=16, lam=1.0, op_names=("+1", "x2"), n_shuf=200, seed=2600
        )
        # Under independent AR(1) sequences, Q^T A_+1 Q aligns trivially with B_+1 (~0.97)
        # AND random Q_b^T A_+1 Q_b also achieves ~0.97, so p_conj_perm MUST NOT be significant!
        self.assertGreater(res["operators"]["+1"]["conj_shuf_mean"], 0.80)
        self.assertGreater(res["operators"]["+1"]["p_conj_perm"], 0.05)

        # Direct algebraic check of einsum("bji,jk,bkl,il->b") vs explicit Q^T A Q
        Q_batch = np.stack([np.linalg.qr(rng.normal(size=(6, 6)))[0] for _ in range(5)], axis=0)
        A = rng.normal(size=(6, 6))
        B = rng.normal(size=(6, 6))
        fast = np.einsum("bji,jk,bkl,il->b", Q_batch, A, Q_batch, B)
        exact = np.array([float(np.sum((Q_batch[b].T @ A @ Q_batch[b]) * B)) for b in range(5)])
        self.assertLessEqual(float(np.max(np.abs(fast - exact))), 1e-13)

    def test_p0_2_gate3_freedman_lane_calibrated_on_noise_and_pure_spelling(self) -> None:
        """Regression test for Codex R1 P0-2: Freedman-Lane null does not reject pure noise or pure spelling."""
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        N = len(ns)
        Q = build_decimal_pair10_basis(ns, np.full(N, 7, dtype=np.int64))

        # Pure Gaussian noise (previously gave p=0.0002 on mult-7 and mult-13!)
        X_noise = np.random.default_rng(0).normal(size=(N, 128))
        res_n = eval_gate3_freedman_lane(X_noise, Q, ns, n_perm=150, seed=3000)
        self.assertFalse(res_n["zero_signal_annihilated"])
        self.assertGreater(res_n["subharmonic"]["7"]["p_perm"], 0.05)
        self.assertGreater(res_n["subharmonic"]["13"]["p_perm"], 0.05)

        # Pure decimal-pair signal (zero residual -> exact zero-signal annihilation!)
        X_pure_spell = Q @ np.random.default_rng(1).normal(size=(Q.shape[1], 64))
        res_s = eval_gate3_freedman_lane(X_pure_spell, Q, ns, n_perm=50, seed=3001)
        self.assertTrue(res_s["zero_signal_annihilated"])
        self.assertEqual(res_s["cop30"]["auroc_nonsq"], 0.5)
        self.assertEqual(res_s["cop30"]["p_auroc_nonsq"], 1.0)

        # Strong decimal spelling + Gaussian noise (10 * Q W + eps) -> calibrated!
        r2 = np.random.default_rng(102)
        X_sp_n = 10.0 * (Q @ r2.normal(size=(Q.shape[1], 128))) + r2.normal(size=(N, 128))
        res_sn = eval_gate3_freedman_lane(X_sp_n, Q, ns, n_perm=150, seed=3002)
        self.assertGreater(res_sn["subharmonic"]["7"]["p_perm"], 0.05)
        self.assertGreater(res_sn["cop30"]["p_auroc_nonsq"], 0.05)

    def test_p1_1_and_p1_2_gate2_whole_vertex_refit_null_calibrated_on_seed81(self) -> None:
        """Regression test for Codex R1 P1-1 & P1-2: whole-vertex refitting null on noise seed 81."""
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        X_noise = np.random.default_rng(81).normal(size=(len(ns), 64))
        res = eval_single_model_operator_geometry(X_noise, ns, k=16, lam=1.0, n_perm=200, seed=2000)
        # Previously Gaussian seed 81 gave p = 1/2001 under fixed-operator sign-flip!
        self.assertGreater(res["weyl"]["ridge"]["p_weyl_vs_naive"], 0.05)
        self.assertGreater(res["held_ops"]["+1"]["p_perm"], 0.05)

    def test_p1_3_and_p1_4_scorer_holm24_and_joint_pair_conjunction(self) -> None:
        """Regression test for Codex R1 P1-3 (Holm-24) and P1-4 (per-pair joint wins in Gate 4)."""
        # Verify Holm-24 strictly penalizes 24 tests vs Holm-6
        p24 = [0.001] + [0.5] * 23
        h24 = holm_adjust(p24)
        self.assertAlmostEqual(h24[0], 0.024, places=12)  # fails 0.01 under Holm-24 (would have passed Holm-6!)

        # Verify Gate 4 per-pair conjunction rejects marginal-only 3/4 wins that coincide on only 1 pair!
        def make_arm(cos, auc, riv, krat):
            return {
                "held_cos": cos, "held_top1": 0.1, "held_top5": 0.3,
                "lie_auc": auc, "align_lie_auc": auc, "rival_gt_4_over_r": riv,
                "true_gt_4_over_r": 0.9, "K_true_mean": krat, "K_lie_mean": 1.0,
                "K_ratio": krat, "F_end": 1.0,
            }
        # 4 pairs where each of (riv, krat, auc) wins on 3/4 pairs marginally,
        # but ONLY pair 0 wins all 3 jointly!
        pair_keys = ["p0", "p1", "p2", "p3"]
        pairs_bad = {}
        # (br_riv < pt_riv, br_krat > pt_krat, br_auc > pt_auc) patterns:
        # p0: (T, T, T), p1: (F, T, T), p2: (T, F, T), p3: (T, T, F)
        patterns = [(0.10, 10.0, 0.96), (0.30, 10.0, 0.96), (0.10, 6.0, 0.96), (0.10, 10.0, 0.90)]
        for pk, (br_riv, br_kr, br_auc) in zip(pair_keys, patterns):
            pairs_bad[pk] = {
                "arm_means": {
                    "procrustes_point": make_arm(0.40, 0.80, 0.30, 1.0),
                    "frozen_op_bridge": make_arm(0.42, 0.85, 0.25, 1.0),
                    "live_point": make_arm(0.45, 0.93, 0.20, 8.0),
                    "live_conj_only": make_arm(0.46, 0.94, 0.18, 9.0),
                    "live_op_bridge": make_arm(0.47, br_auc, br_riv, br_kr),
                },
                "ci95_bridge_minus_proc": [0.05, 0.09],
                "ci95_conj_minus_proc": [0.04, 0.08],
            }
        # Build minimal valid raw dict to invoke score_rj3
        mtags = ["olmo2_7b_base", "qwen25_7b_base", "llama31_8b_base", "mistral_7b_v03", "falcon3_7b_base", "gemma2_9b_base"]
        sm_entry = {
            "held_ops": {"+1": {"ridge_held_cos": 0.9, "p_perm": 0.0005, "carry_ridge_cos": 0.8, "noncarry_ridge_cos": 0.8},
                         "x2": {"ridge_held_cos": 0.8, "p_perm": 0.0005}},
            "weyl": {"ridge": {"cos_weyl_identity": 0.9, "cos_naive_comm": 0.5, "weyl_minus_naive": 0.4,
                               "weyl_minus_naive_disjoint": 0.4, "p_weyl_vs_naive": 0.0005,
                               "hit_2np2_cos": 0.8, "hit_2np1_cos": 0.4, "target_2np2_minus_2np1": 0.4,
                               "target_2np2_minus_2np1_disjoint": 0.4, "p_target_2np2_vs_2np1": 0.0005}},
            "weyl_vs_comm_norm_ratio": 2.5, "so_weyl_vs_comm_ratio": 2.5,
            "commutator_ridge": {}, "so_commutant_min_sv": {},
        }
        g3_entry = {
            "rel_residual_norm": 0.5,
            "subharmonic": {m: {"diff": 0.0 if m == "4" else 0.1, "p_perm": 0.5 if m == "4" else 0.0003}
                            for m in ("4", "7", "8", "11", "12", "13")},
            "cop30": {"auroc_all": 0.8, "auroc_nonsq": 0.8, "p_auroc_nonsq": 0.0003,
                      "infonce_dens_diff_c_minus_p": 0.0, "p_iso_two_sided": 0.5},
        }
        ode_arm = {"work_auto": 0.0, "external_interventions": 0.0, "refine_ratio": 0.25,
                   "simpson_balance_err": 1e-7, "min_dF": 0.0, "F_start": 0.1, "F_end": 0.5,
                   "min_K": 0.01, "max_ortho_err": 1e-15, "max_det_err": 1e-15}
        raw_stub = {
            "gate1": {
                "lean_proof": {"verified": True, "declaration_count": 13, "sorry_count": 0},
                "custody": {"n_models": 6, "all_finite": True, "all_tokenizer_verified": True,
                            "min_integer": 201, "dev_max_integer": 200, "n_integers": 799,
                            "rj2_four_sha256_match": True},
                "leakage_audit": {"max_abs_diff_under_test_perturbation": 0.0},
                "q_dec_pair10_audit": {"max_ortho_err": 1e-15, "mod4_rel_residual": 1e-15,
                                       "q_dec_max_proj": 1e-15, "mod8_rel_residual": 0.7},
                "ode_first_laws": {
                    "live": ode_arm, "frozen": ode_arm,
                    "two_path_equivariance": {
                        "det_plus1": {"max_R_err": 1e-15, "max_K_err": 1e-15, "F_end_err": 1e-15},
                        "det_minus1": {"max_R_err": 1e-15, "max_K_err": 1e-15, "F_end_err": 1e-15},
                    },
                },
            },
            "gate2": {
                "model_tags": mtags,
                "pair_keys": ["a__vs__b"],
                "single_model_raw_p_integer": {t: sm_entry for t in mtags},
                "single_model_raw_p_number": {t: sm_entry for t in mtags},
                "cross_model_conjugation": {
                    c: {"a__vs__b": {"point_held_cos": 0.5, "operators": {
                        "+1": {"conj_cos": 0.5, "p_conj_perm": 0.0005, "held_transport_cos": 0.5},
                        "x2": {"conj_cos": 0.5, "p_conj_perm": 0.0005, "held_transport_cos": 0.5},
                    }}} for c in ("raw", "dec_orth", "dec2_orth")
                },
            },
            "gate3": {
                "model_tags": mtags,
                "models_f050_pair10": {t: g3_entry for t in mtags},
                "layer0_digit_zero_controls": {
                    t: {"zero_signal_annihilated": True, "auroc_nonsq": 0.5, "p_auroc_nonsq": 1.0}
                    for t in ("qwen25_7b_base", "mistral_7b_v03", "falcon3_7b_base", "gemma2_9b_base")
                },
            },
            "gate4": {
                "pair_keys": pair_keys,
                "regimes": {
                    reg: {
                        "pairs": pairs_bad,
                        "aggregate_ci95_bridge_minus_proc": [0.05, 0.09],
                        "aggregate_ci95_conj_minus_proc": [0.04, 0.08],
                    } for reg in ("mirror", "random_derange")
                },
            },
        }
        _, verdict = score_rj3(raw_stub)
        g4_map = {c["name"]: c for c in verdict["gates"]["gate4_living_operator_bridge"]["checks"]}
        # Marginal wins are 3/4 on each metric, yet joint wins are ONLY 1/4 -> MUST FAIL!
        self.assertFalse(g4_map["mirror_operator_rival_cauterization"]["pass"])
        self.assertEqual(g4_map["mirror_operator_rival_cauterization"]["value"]["joint_wins"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
