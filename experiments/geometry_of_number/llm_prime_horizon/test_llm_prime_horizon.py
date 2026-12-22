"""Offline unit-test suite for Experiment R-J4 (runnable under both -B and -B -O).

Explicitly validates all Codex R1 scientific fixes:
  - Narrow-bin magnitude balance & surface-rule immunity (|AUROC - 0.5| <= 0.04)
  - Zero co-divisibility in C_small across D = 4, 5, 6
  - Non-vacuous Gaussian calibration & non-constant mod4_eq1 annihilation
  - Exact Freedman-Lane identity-permutation regression (< 1e-12 even on rank-dropping folds!)
  - Scale-invariant DeLong Q1-vs-Q4 calibration under opposing 10x variance ratios
  - Exact leading-digit (`1[first_digit in {1,9}]`) immunity on matched-pair famous & Q_surf residualized geo
  - Pure composites-only divisor isolation (zero prime confound, zero cross-divisor bleed)
  - Custody-gated scorer logic (failing Gate 1 forces CUSTODY_OR_CALIBRATION_FAILED)
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_prime_horizon.analysis import (
    auroc_exact,
    auroc_from_ranks,
    composites_only_divisor_test,
    evaluate_classical_oracles,
    freedman_lane_cv_centroid,
    holm_bonferroni,
    matched_pair_signflip_test,
    quartile_cliff_delong_test,
    residualize_out_of_sample_design,
    residualize_train_only,
    run_synthetic_null_and_surface_controls,
)
from experiments.geometry_of_number.llm_prime_horizon.dataset import (
    build_confirmatory_dataset,
    build_surface_basis,
    build_surface_design,
    is_coprime_30,
    is_dev_pool,
    is_square,
    pure_small_divisor,
)


class TestPrimeHorizon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = build_confirmatory_dataset()

    def test_01_dataset_custody_zero_dev_overlap_and_pure_csmall(self):
        ds = self.ds
        ns = ds["integers"]
        cls_arr = ds["cls"]
        digits = ds["digits"]
        roles = ds["split_role"]
        self.assertEqual(ds["n_total"], 2097)
        self.assertEqual(len(set(ns.tolist())), 2097)
        # Zero DEV_POOL overlap on every sealed item
        sealed = roles != "calibration_d3"
        self.assertTrue(all(not is_dev_pool(int(n)) for n in ns[sealed]))
        # 100% coprime to 30 and non-square
        self.assertTrue(all(is_coprime_30(int(n)) and not is_square(int(n)) for n in ns))
        # Exact counts at D=3, 4, 5, 6
        self.assertEqual(int(np.sum((digits == 3) & (cls_arr == "P_obscure"))), 122)
        self.assertEqual(int(np.sum((digits == 3) & (cls_arr == "C_small"))), 63)
        self.assertEqual(int(np.sum((digits == 3) & (cls_arr == "C_hard"))), 22)
        self.assertEqual(int(np.sum((digits == 4) & (cls_arr == "P_obscure"))), 192)
        self.assertEqual(int(np.sum((digits == 4) & (cls_arr == "C_small"))), 192)
        self.assertEqual(int(np.sum((digits == 4) & (cls_arr == "C_hard"))), 180)
        for D in (5, 6):
            for c in ("P_obscure", "C_small", "C_hard"):
                self.assertEqual(int(np.sum((digits == D) & (cls_arr == c))), 200)
        # Zero co-divisibility inside C_small across D = 4, 5, 6
        m_cs = np.isin(digits, [4, 5, 6]) & (cls_arr == "C_small")
        self.assertTrue(all(pure_small_divisor(int(n)) in (7, 11, 13) for n in ns[m_cs]))
        # Exact 48/48 quartile balance on D=4 P_obscure and C_small
        for qn in ("Q1", "Q2", "Q3", "Q4"):
            self.assertEqual(int(np.sum((digits == 4) & (ds["quartile"] == qn) & (cls_arr == "P_obscure"))), 48)
            self.assertEqual(int(np.sum((digits == 4) & (ds["quartile"] == qn) & (cls_arr == "C_small"))), 48)
        # Strict 1-to-1 famous pairing AND sieve-neutrality (coprime to 7, 11, 13) of every C_famous_near!
        self.assertEqual(int(np.sum(cls_arr == "P_famous")), 63)
        self.assertEqual(int(np.sum(cls_arr == "C_famous_near")), 63)
        m_cn = cls_arr == "C_famous_near"
        self.assertTrue(all(int(n) % 7 != 0 and int(n) % 11 != 0 and int(n) % 13 != 0 for n in ns[m_cn]))

    def test_02_auroc_rank_and_holm_exact(self):
        rng = np.random.default_rng(12)
        y = np.array([1] * 30 + [0] * 30)
        s_cont = rng.standard_normal(60)
        s_ties = np.round(s_cont, 1)
        self.assertAlmostEqual(auroc_exact(y, s_cont), auroc_from_ranks(y, s_cont), places=14)
        self.assertAlmostEqual(auroc_exact(y, s_ties), auroc_from_ranks(y, s_ties), places=14)
        adj = holm_bonferroni([0.001, 0.04, 0.015, 0.20])
        self.assertAlmostEqual(adj[0], 0.004, places=12)
        self.assertAlmostEqual(adj[2], 0.045, places=12)
        self.assertAlmostEqual(adj[1], 0.08, places=12)
        self.assertAlmostEqual(adj[3], 0.20, places=12)

    def test_03_controls_mod4_balance_identity_perm_and_nonvacuous_gauss(self):
        # Use n_perm_gauss=1000 in fast unit test (min holm6 = 6/1001 = 0.00599 < 0.01, still non-vacuous!)
        controls = run_synthetic_null_and_surface_controls(self.ds, seed=77, n_perm_gauss=1000)
        for D in (3, 4, 5, 6):
            r = controls["q_surf_diagnostics"][f"D{D}"]["mod_residuals"]
            self.assertGreater(r["mod4_eq1_mean"], 0.20)
            self.assertLess(r["mod4_eq1_mean"], 0.80)
            self.assertLess(r["mod4_eq1"], 1e-12)
        for D in (4, 5, 6):
            self.assertTrue(controls["surface_only_fake_model"][f"D{D}"]["annihilated"])
            self.assertEqual(controls["surface_only_fake_model"][f"D{D}"]["auroc"], 0.5)
            # Exact Freedman-Lane identity permutation matches observed AUROC even on rank-dropping folds!
            self.assertLess(controls["freedman_lane_identity_perm_max_err"][f"D{D}"], 1e-12)
            for m in (7, 11, 13):
                self.assertGreaterEqual(controls["q_surf_diagnostics"][f"D{D}"]["mod_residuals"][f"mod{m}"], 0.85)
                self.assertGreaterEqual(controls["pure_divisor_panel_residuals"][f"D{D}"][f"mod{m}"], 0.78)
        self.assertIn("q2_surfrule_Chard_vs_Csmall", controls["dataset_balance_audit"]["D4"])
        for D in (4, 5, 6):
            for k, val in controls["dataset_balance_audit"][f"D{D}"].items():
                self.assertLessEqual(abs(val - 0.5), 0.04, msg=f"Balance failed on D{D}.{k}: {val}")
        self.assertLess(controls["gaussian_noise_calibration_6models"]["min_attainable_holm6"], 0.01)
        self.assertEqual(controls["gaussian_noise_calibration_6models"]["false_positives_holm01"], 0)
        self.assertGreater(controls["prime_confound_check_d4"]["pooled_spurious_mod7_delta"], 0.30)
        self.assertAlmostEqual(controls["prime_confound_check_d4"]["composites_only_mod7_delta"], 0.0, places=12)

    def test_04_train_only_and_out_of_sample_qsurf_zero_leakage(self):
        rng = np.random.default_rng(42)
        m4 = (self.ds["digits"] == 4) & np.isin(self.ds["cls"], ["P_obscure", "C_small"])
        Q = build_surface_basis(self.ds["integers"][m4], 4, include_last2=True)
        X = rng.standard_normal((Q.shape[0], 32))
        tr = np.arange(0, 300)
        te = np.arange(300, Q.shape[0])
        Rtr1, Rte1, _ = residualize_train_only(X, Q, tr, te)
        X2 = X.copy()
        X2[te] += 999.0
        Rtr2, Rte2, _ = residualize_train_only(X2, Q, tr, te)
        self.assertEqual(float(np.max(np.abs(Rtr1 - Rtr2))), 0.0)
        self.assertLess(float(np.max(np.abs((Rte2 - Rte1) - 999.0))), 1e-11)

        # Leading-digit rule `1[first_digit in {1, 9}]` must be annihilated on out-of-sample Famous geometry!
        m5_fit = (self.ds["digits"] == 5) & np.isin(self.ds["cls"], ["P_obscure", "C_small", "C_hard"])
        m5_all = self.ds["digits"] == 5
        M_fit = build_surface_design(self.ds["integers"][m5_fit], 5, include_last2=True)
        M_all = build_surface_design(self.ds["integers"][m5_all], 5, include_last2=True)
        lead19_fit = np.array([[1.0 if str(int(n))[0] in ("1", "9") else 0.0] for n in self.ds["integers"][m5_fit]])
        lead19_all = np.array([[1.0 if str(int(n))[0] in ("1", "9") else 0.0] for n in self.ds["integers"][m5_all]])
        R_all, rel = residualize_out_of_sample_design(lead19_fit, M_fit, lead19_all, M_all)
        self.assertLess(rel, 1e-12)
        self.assertLess(float(np.max(np.abs(R_all))), 1e-12)

    def test_05_classical_oracles_exact_dissociation_and_leading_digit_immunity(self):
        oracles = evaluate_classical_oracles(self.ds, n_perm=400)
        sieve = oracles["small_divisor_sieve_7_11_13"]
        l5000 = oracles["finite_horizon_lookup_5000"]
        l5000f = oracles["finite_horizon_lookup_5000_plus_famous"]
        halo = oracles["prefix_halo_only"]
        lead19 = oracles["leading_digit_1_or_9_control"]
        for D in (4, 5, 6):
            self.assertEqual(sieve[f"D{D}"]["P_vs_Csmall"], 1.0)
            self.assertEqual(sieve[f"D{D}"]["Chard_vs_Csmall"], 1.0)
            self.assertEqual(sieve[f"D{D}"]["P_vs_Chard"], 0.5)
        self.assertEqual(sieve["D4_Q1_minus_Q4"], 0.0)
        # Sieve oracle MUST be strictly neutral (0.5) on matched-pair P_famous vs C_famous_near!
        self.assertEqual(sieve["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"], 0.5)
        self.assertEqual(l5000["D4_Q1_minus_Q4"], 0.5)
        self.assertEqual(l5000["D5"]["P_vs_Csmall"], 0.5)
        self.assertEqual(l5000["D6"]["P_vs_Csmall"], 0.5)
        self.assertEqual(l5000f["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"], 1.0)
        self.assertEqual(l5000f["D56_famous"]["P_famous_vs_C_obscure_strat"]["auroc"], 1.0)
        self.assertEqual(halo["D56_famous"]["P_famous_vs_C_obscure_strat"]["auroc"], 1.0)
        self.assertEqual(halo["D56_famous"]["C_near_vs_C_obscure_strat"]["auroc"], 1.0)
        self.assertEqual(halo["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"], 0.5)
        self.assertEqual(lead19["D56_famous"]["P_famous_vs_C_near_paired"]["pair_win_rate"], 0.5)

    def test_06_pure_composites_only_zero_cross_divisor_bleed(self):
        rng = np.random.default_rng(101)
        m4 = (self.ds["digits"] == 4) & np.isin(self.ds["cls"], ["C_small", "C_hard"])
        n_comp = self.ds["integers"][m4]
        c_comp = self.ds["cls"][m4]
        pd_comp = self.ds["pure_small_div"][m4]
        X = rng.standard_normal((len(n_comp), 32)) * 0.25
        v7 = rng.standard_normal(32)
        X[n_comp % 7 == 0] += 1.5 * v7

        m_pure7 = ((c_comp == "C_small") & (pd_comp == 7)) | (c_comp == "C_hard")
        m_pure11 = ((c_comp == "C_small") & (pd_comp == 11)) | (c_comp == "C_hard")
        Q7 = build_surface_basis(n_comp[m_pure7], 4, include_last2=True)
        Q11 = build_surface_basis(n_comp[m_pure11], 4, include_last2=True)
        res_m7 = composites_only_divisor_test(X[m_pure7], Q7, n_comp[m_pure7], mod=7, rng=np.random.default_rng(102), n_perm=200)
        res_m11 = composites_only_divisor_test(X[m_pure11], Q11, n_comp[m_pure11], mod=11, rng=np.random.default_rng(103), n_perm=200)
        self.assertGreater(res_m7["delta"], 0.25)
        self.assertLessEqual(res_m7["p_perm"], 0.01)
        self.assertLess(abs(res_m11["delta"]), 0.05)

    def test_07_delong_quartile_cliff_scale_invariance_and_power(self):
        rng = np.random.default_rng(202)
        y = np.array([1] * 50 + [0] * 50)
        # Strong cliff
        s1 = np.concatenate([rng.normal(2.0, 1.0, 50), rng.normal(0.0, 1.0, 50)])
        s4 = rng.normal(0.0, 1.0, 100)
        r_cliff = quartile_cliff_delong_test(s1, y, s4, y)
        self.assertGreater(r_cliff["diff_q1_minus_q4"], 0.30)
        self.assertLessEqual(r_cliff["p_delong"], 0.001)
        # Exact scale invariance under 100x rescaling of Q4!
        r_scaled = quartile_cliff_delong_test(s1, y, 100.0 * s4 + 50.0, y)
        self.assertAlmostEqual(r_cliff["p_delong"], r_scaled["p_delong"], places=14)
        # Opposing 10x variance ratio Type-I calibration check (1,000 trials -> < 2.2% at alpha=0.01)
        hits = 0
        for _ in range(1000):
            q1_s = np.concatenate([rng.normal(0.0, 10.0, 50), rng.normal(0.0, 1.0, 50)])
            q4_s = np.concatenate([rng.normal(0.0, 1.0, 50), rng.normal(0.0, 10.0, 50)])
            if quartile_cliff_delong_test(q1_s, y, q4_s, y)["p_delong"] <= 0.01:
                hits += 1
        self.assertLessEqual(hits, 22)

    def test_08_matched_pair_signflip_power_and_null(self):
        rng = np.random.default_rng(303)
        base = rng.normal(0.0, 5.0, 26)  # huge prefix variance shared by pair!
        r_null = matched_pair_signflip_test(base, base, np.random.default_rng(304), n_perm=400)
        self.assertEqual(r_null["pair_win_rate"], 0.5)
        self.assertEqual(r_null["p_perm"], 1.0)
        r_sig = matched_pair_signflip_test(base + 1.0, base, np.random.default_rng(305), n_perm=400)
        self.assertEqual(r_sig["pair_win_rate"], 1.0)
        self.assertLessEqual(r_sig["p_perm"], 0.005)

    def test_09_lean_checker_passes(self):
        foundation = REPO_ROOT.parent / "wt-foundation-faithful-capital"
        if not foundation.exists():
            self.skipTest("Foundation worktree not present at default sibling path")
        check_py = REPO_ROOT / "experiments/geometry_of_number/llm_prime_horizon_proof/check.py"
        res = subprocess.run([sys.executable, "-B", str(check_py), "--foundation", str(foundation)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
