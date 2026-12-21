"""Unit and physics regression tests for Experiment R-J2 (Platonic Prime Microscope).

Runs cleanly offline on synthetic data (zero LLM downloads, zero touching confirmatory 201..999).
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from experiments.geometry_of_number.llm_prime_microscope.extract import (
    CONFIRMATORY_INTEGERS,
    CONFIRMATORY_MODELS,
    DEV_MAX_INTEGER,
)
from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    build_decimal_basis,
    build_extended_basis,
    center_and_unit,
    coprime30_wave_sieve_eval,
    eval_procrustes_split,
    is_prime,
    loo_centroid_auroc_from_gram,
    prepare_train_test_spheres,
    residualize,
    residualize_and_unit,
    subharmonic_mult_clustering,
)
from experiments.geometry_of_number.llm_prime_microscope.physics import (
    audit_living_ode_first_laws,
    cayley_so,
    run_living_platonic_arm,
)
from experiments.geometry_of_number.llm_prime_microscope.score import (
    bootstrap_auc_diff_ci,
    exact_sign_test_greater,
    holm_adjust,
    make_mirror_pair_clusters,
)


class TestLLMPrimeMicroscope(unittest.TestCase):
    def test_confirmatory_domain_and_cop30_counts_and_ranks(self):
        self.assertEqual(len(CONFIRMATORY_INTEGERS), 799)
        self.assertEqual(min(CONFIRMATORY_INTEGERS), 201)
        self.assertEqual(max(CONFIRMATORY_INTEGERS), 999)
        self.assertGreater(min(CONFIRMATORY_INTEGERS), DEV_MAX_INTEGER)
        self.assertEqual(len(CONFIRMATORY_MODELS), 4)
        for spec in CONFIRMATORY_MODELS:
            self.assertEqual(len(spec["revision"]), 40)

        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        Q_dec = build_decimal_basis(ns, np.full(len(ns), 5))
        Q_ext = build_extended_basis(ns, np.full(len(ns), 5))
        self.assertEqual(Q_dec.shape[1], 37)
        self.assertEqual(Q_ext.shape[1], 41)

        rng = np.random.default_rng(10)
        Xu = center_and_unit(rng.normal(size=(len(ns), 16)))
        cop = coprime30_wave_sieve_eval(Xu, ns, n_perm=0)
        self.assertEqual(cop["n_cop30_total"], 212)
        self.assertEqual(cop["n_cop30_primes"], 122)
        self.assertEqual(cop["n_cop30_composites"], 90)
        self.assertEqual(cop["n_cop30_squares"], 5)
        self.assertEqual(cop["n_cop30_nonsq_composites"], 85)

    def test_decimal_confound_annihilation_exact(self):
        ns = np.arange(201, 401, dtype=np.int64)
        Q_dec = build_decimal_basis(ns)
        Q_ext = build_extended_basis(ns)
        rng = np.random.default_rng(1)
        X = rng.normal(size=(len(ns), 64))
        Xp = residualize(X, Q_dec)
        self.assertLessEqual(float(np.max(np.abs(Q_dec.T @ Xp))), 1e-12)
        Xp_ext = residualize(X, Q_ext)
        self.assertLessEqual(float(np.max(np.abs(Q_ext.T @ Xp_ext))), 1e-12)

    def test_layer0_last_digit_annihilated_zero_signal_rule(self):
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        tok_lens = np.full(len(ns), 7)
        Q_dec = build_decimal_basis(ns, tok_lens)
        Q_ext = build_extended_basis(ns, tok_lens)
        # Verify Q_ext is orthonormal to ~1e-14 and algebraically spans n^2 AND digit diffs
        self.assertLessEqual(float(np.max(np.abs(Q_ext.T @ Q_ext - np.eye(Q_ext.shape[1])))), 1e-13)
        nf = ns.astype(np.float64)
        n2_res = residualize((nf ** 2)[:, None], Q_ext)
        self.assertLessEqual(float(np.linalg.norm(n2_res) / np.linalg.norm(nf ** 2)), 1e-13)

        rng = np.random.default_rng(11)
        for width in (64, 3584):
            digit_embs = rng.normal(size=(10, width))
            X0 = digit_embs[ns % 10]
            for Q_basis in (Q_dec, Q_ext):
                X0_u, rel_norm, is_ann = residualize_and_unit(X0, Q_basis)
                self.assertTrue(is_ann)
                self.assertLessEqual(rel_norm, 1e-12)
                self.assertEqual(float(np.linalg.norm(X0_u)), 0.0)

                cop = coprime30_wave_sieve_eval(X0_u, ns, n_perm=99, seed=12, zero_signal_annihilated=is_ann)
                self.assertTrue(cop["zero_signal_annihilated"])
                self.assertEqual(cop["auroc_all"], 0.5)
                self.assertEqual(cop["auroc_nonsq"], 0.5)
                self.assertEqual(cop["p_auroc_all"], 1.0)
                self.assertEqual(cop["p_auroc_nonsq"], 1.0)
                self.assertEqual(cop["p_iso_primes_lower"], 1.0)

        sub = subharmonic_mult_clustering(X0_u, ns, moduli=(4, 7), n_perm=99, seed=13)
        self.assertTrue(sub["7"]["zero_signal_annihilated"])
        self.assertEqual(sub["7"]["diff"], 0.0)
        self.assertEqual(sub["7"]["p_perm"], 1.0)

    def test_gram_loo_matches_naive_and_permutation_calibrated(self):
        rng = np.random.default_rng(251)
        X = rng.normal(size=(212, 64))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        mask = np.zeros(212, dtype=bool)
        mask[:122] = True
        sc_fast, auc_fast, _ = loo_centroid_auroc_from_gram(X @ X.T, mask)

        p_idx = np.nonzero(mask)[0]
        c_idx = np.nonzero(~mask)[0]
        sc_naive = np.empty(212, dtype=np.float64)
        for i in range(212):
            mp = X[p_idx[p_idx != i]].mean(axis=0)
            mp /= max(float(np.linalg.norm(mp)), 1e-12)
            mc = X[c_idx[c_idx != i]].mean(axis=0)
            mc /= max(float(np.linalg.norm(mc)), 1e-12)
            sc_naive[i] = float(X[i] @ mp - X[i] @ mc)
        self.assertLessEqual(float(np.max(np.abs(sc_fast - sc_naive))), 1e-14)
        self.assertGreaterEqual(auc_fast, 0.0)
        self.assertLessEqual(auc_fast, 1.0)

        # Verify null calibration: under Gaussian null, empirical rejection at alpha=0.05 stays near 5%
        ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
        rej = 0
        n_trials = 60
        for t in range(n_trials):
            Xt = center_and_unit(rng.normal(size=(len(ns), 32)))
            res = coprime30_wave_sieve_eval(Xt, ns, n_perm=199, seed=500 + t)
            if res["p_auroc_all"] <= 0.05:
                rej += 1
        self.assertLessEqual(rej, 10)  # Well below 2x-inflated Mann-Whitney rate

    def test_train_only_zero_held_out_leakage(self):
        ns = np.arange(201, 361, dtype=np.int64)
        Q_dec = build_decimal_basis(ns)
        rng = np.random.default_rng(2)
        XA = rng.normal(size=(len(ns), 40))
        XB = rng.normal(size=(len(ns), 40))
        tr = np.arange(0, 100)
        te = np.arange(100, 160)
        ZA1, _, ZB1, _ = prepare_train_test_spheres(XA, XB, tr, te, k=8, Q_dec_A=Q_dec, Q_dec_B=Q_dec)
        XA2 = XA.copy()
        XB2 = XB.copy()
        XA2[te] += 999.0 * rng.normal(size=XA2[te].shape)
        XB2[te] += 999.0 * rng.normal(size=XB2[te].shape)
        ZA2, _, ZB2, _ = prepare_train_test_spheres(XA2, XB2, tr, te, k=8, Q_dec_A=Q_dec, Q_dec_B=Q_dec)
        self.assertEqual(float(np.max(np.abs(ZA1 - ZA2))), 0.0)
        self.assertEqual(float(np.max(np.abs(ZB1 - ZB2))), 0.0)

    def test_procrustes_exact_recovery_and_design_aware_shuffle(self):
        rng = np.random.default_rng(3)
        N, D = 120, 12
        U = rng.normal(size=(N, D))
        A = rng.normal(size=(D, D))
        R_true = cayley_so(0.5 * (A - A.T))
        V = U @ R_true
        tr = np.arange(0, 60)
        te = np.arange(60, 120)
        res = eval_procrustes_split(U, V, tr, te, k=D, shuf_seed=99, n_shuf=199)
        self.assertGreater(res["cos_held"], 0.999999)
        self.assertEqual(res["top1_held"], 1.0)
        self.assertAlmostEqual(res["p_shuf_perm"], 1.0 / 200.0, places=15)
        self.assertLessEqual(res["ortho_err"], 1e-12)
        self.assertLessEqual(res["gram_inv_err"], 1e-12)

    def test_living_ode_first_laws_and_rk2_second_order(self):
        rng = np.random.default_rng(4)
        M, D = 80, 8
        ZA = rng.normal(size=(M, D))
        ZA /= np.linalg.norm(ZA, axis=1, keepdims=True)
        A = rng.normal(0.0, 0.4, size=(D, D))
        R_true = cayley_so(0.5 * (A - A.T))
        ZB = ZA @ R_true + 0.15 * rng.normal(size=(M, D))
        ZB /= np.linalg.norm(ZB, axis=1, keepdims=True)
        aud = audit_living_ode_first_laws(ZA, ZB, r_clr=10.0, seed=5, T_end=8.0, dt=0.02)
        self.assertEqual(aud["work_auto"], 0.0)
        self.assertEqual(aud["external_interventions"], 0.0)
        self.assertLessEqual(aud["max_ortho_err"], 1e-12)
        self.assertLessEqual(aud["max_det_err"], 1e-12)
        self.assertGreater(aud["min_K"], 0.0)
        self.assertLessEqual(aud["balance_err"], 1e-6)
        self.assertGreaterEqual(aud["min_dF"], -1e-9)
        self.assertLessEqual(aud["refine_ratio"], 0.27)
        self.assertGreaterEqual(aud["refine_ratio"], 0.23)

    def test_living_clr_beats_procrustes_under_corruption(self):
        rng = np.random.default_rng(6)
        M, D = 120, 8
        ZA_all = rng.normal(size=(2 * M, D))
        ZA_all /= np.linalg.norm(ZA_all, axis=1, keepdims=True)
        A = rng.normal(0.0, 0.5, size=(D, D))
        R_true = cayley_so(0.5 * (A - A.T))
        ZB_all = ZA_all @ R_true + 0.25 * rng.normal(size=(2 * M, D))
        ZB_all /= np.linalg.norm(ZB_all, axis=1, keepdims=True)

        ZA_tr, ZA_te = ZA_all[:M], ZA_all[M:]
        ZB_tr, ZB_te = ZB_all[:M].copy(), ZB_all[M:]
        A_riv = rng.normal(0.0, 1.5, size=(D, D))
        R_riv = cayley_so(0.5 * (A_riv - A_riv.T))
        n_lie = int(round(0.40 * M))
        ZB_tr[:n_lie] = ZA_tr[:n_lie] @ R_riv
        is_true = np.ones(M, dtype=bool)
        is_true[:n_lie] = False

        res_live = run_living_platonic_arm(ZA_tr, ZB_tr, ZA_te, ZB_te, is_true, mode="live", r_clr=10.0, seed=7)
        res_proc = run_living_platonic_arm(ZA_tr, ZB_tr, ZA_te, ZB_te, is_true, mode="procrustes_closed", r_clr=10.0, seed=7)
        self.assertGreater(res_live["held_cos"], res_proc["held_cos"] + 0.05)
        self.assertGreater(res_live["lie_auc"], 0.95)
        self.assertGreater(res_live["align_lie_auc"], 0.95)
        self.assertGreater(res_live["K_ratio"], 5.0)

    def test_wave_sieve_and_cop30_synthetic_signal(self):
        ns = np.arange(201, 401, dtype=np.int64)
        rng = np.random.default_rng(8)
        X = rng.normal(0.0, 0.3, size=(len(ns), 16))
        X[:, 0] += 1.5 * ((ns % 7) == 0).astype(float)
        X[:, 1] += np.array([1.2 if is_prime(int(n)) else -1.2 for n in ns])
        Xu = center_and_unit(X)
        sub = subharmonic_mult_clustering(Xu, ns, moduli=(7, 11), n_perm=200, seed=9)
        self.assertGreater(sub["7"]["diff"], 0.15)
        self.assertLess(sub["7"]["p_perm"], 0.02)
        cop = coprime30_wave_sieve_eval(Xu, ns, n_perm=199, seed=10)
        self.assertGreater(cop["auroc_all"], 0.95)
        self.assertGreater(cop["auroc_nonsq"], 0.95)
        self.assertLess(cop["p_auroc_all"], 0.02)
        self.assertLess(cop["p_auroc_nonsq"], 0.02)

    def test_exact_sign_holm_and_mirror_clustered_bootstrap(self):
        st = exact_sign_test_greater([1.0] * 19 + [-1.0])
        expected = (math.comb(20, 19) + math.comb(20, 20)) / (1 << 20)
        self.assertAlmostEqual(st["p_sign"], expected, places=15)
        adj = holm_adjust([0.001, 0.04, 0.02])
        self.assertAlmostEqual(adj[0], 0.003, places=15)
        self.assertAlmostEqual(adj[2], 0.04, places=15)
        self.assertAlmostEqual(adj[1], 0.04, places=15)

        clusters = make_mirror_pair_clusters(20)
        self.assertEqual(len(clusters), 10)
        sa = [1.0] * 10 + [0.0] * 10
        sb = [0.5] * 20
        is_true = [True] * 10 + [False] * 10
        auc_ci = bootstrap_auc_diff_ci(sa, sb, is_true, seed=1, n_boot=300, clusters=clusters)
        self.assertEqual(auc_ci["bootstrap_scheme"], "mirror_pair_clustered")
        self.assertGreater(auc_ci["auc_diff"], 0.4)


if __name__ == "__main__":
    unittest.main()
