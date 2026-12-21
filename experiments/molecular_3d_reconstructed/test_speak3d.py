"""Comprehensive unit tests for M3D-25 (speak3d01) physics, paired-loss CLR gradient,
non-degenerate correspondence controls, exact binary free-gen identities, and Holm-6 inference.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from rdkit import Chem

from .ring3d_physics import bernoulli_kl_upper_pvalue
from .speak3d_cohort import classify_cohort_c_exact
from .speak3d_physics import (
    binary_free_gen_pair_scores,
    calibrate_linear_ridge,
    calibrate_scalar_zero_intercept,
    compute_all_molecular_doses,
    holm_bonferroni,
    integrate_paired_living_clr,
    make_molecule_reassignments,
    make_sign_only_and_mag_shuf,
    paired_press_capital_and_grad,
)


class TestSpeak3DPhysics(unittest.TestCase):
    def test_paired_press_analytic_gradient_matches_finite_diff(self) -> None:
        rng = np.random.default_rng(42)
        N = 16  # 8 pairs
        y = np.tile(np.array([-1.0, 1.0]), N // 2)
        K_list = []
        for _ in range(3):
            A = rng.normal(size=(N, 6))
            K = (A @ A.T) / 6.0
            K_list.append(0.5 * (K + K.T))
        a = np.array([1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        x = np.array([0.85, 1.35, 0.90, 1.20])

        F0, L0, c_tot, c_pred, _ = paired_press_capital_and_grad(K_list, y, x, a, L_ref=0.5, eta_rich=0.02)
        eps = 1e-6
        fd_tot = np.zeros_like(x)
        for j in range(len(x)):
            xp = x.copy(); xp[j] += eps
            xm = x.copy(); xm[j] -= eps
            Fp, _, _, _, _ = paired_press_capital_and_grad(K_list, y, xp, a, L_ref=0.5, eta_rich=0.02)
            Fm, _, _, _, _ = paired_press_capital_and_grad(K_list, y, xm, a, L_ref=0.5, eta_rich=0.02)
            fd_tot[j] = (Fp - Fm) / (2.0 * eps) / a[j]
        max_err = float(np.max(np.abs(c_tot - fd_tot)))
        self.assertLess(max_err, 1e-7, f"Paired-PRESS gradient mismatch: {max_err}")

    def test_living_clr_conserves_budget_and_ascends(self) -> None:
        rng = np.random.default_rng(123)
        N = 20
        y = np.tile(np.array([-1.0, 1.0]), N // 2)
        # Channel 0 is strong signal; channels 1,2 are noise
        sig = y + 0.1 * rng.normal(size=N)
        K0 = np.outer(sig, sig)
        K1 = rng.normal(size=(N, 5)); K1 = (K1 @ K1.T) / 5.0
        K2 = rng.normal(size=(N, 5)); K2 = (K2 @ K2.T) / 5.0
        res = integrate_paired_living_clr([K0, K1, K2], y, horizon=32.0, n_steps=64)
        self.assertLess(res["max_budget_err"], 1e-11)
        self.assertGreater(res["min_amp"], 1e-6)
        self.assertGreater(res["F_final"], res["F_init"])
        self.assertLess(res["L_final"], res["L_init"])
        self.assertGreater(res["weights_simplex"][0], 0.5)

    def test_positive_scale_rms_cancel_and_odd_mirror_symmetry(self) -> None:
        xc = np.array([-1.2, 1.4, -0.8, 0.9, -1.5, 1.1])
        yc = np.tile([-1.0, 1.0], 3)
        xq = np.array([-0.7, 1.6, -2.5, 0.3])
        r1 = calibrate_scalar_zero_intercept(xc, yc, xq)
        r2 = calibrate_scalar_zero_intercept(3.7 * xc, yc, 3.7 * xq)
        self.assertLess(float(np.max(np.abs(r1["dose"] - r2["dose"]))), 1e-12)

        # Odd reflection symmetry with center=False
        rng = np.random.default_rng(7)
        Xc = rng.normal(size=(10, 4))
        Xc = np.vstack([Xc, -Xc])
        yc2 = np.concatenate([-np.ones(10), np.ones(10)])
        Xq = rng.normal(size=(6, 4))
        Xq_pair = np.empty((12, 4))
        Xq_pair[0::2] = Xq
        Xq_pair[1::2] = -Xq
        rc = calibrate_linear_ridge(Xc, yc2, Xq_pair, center=False)
        self.assertLess(float(np.max(np.abs(rc["dose"][0::2] + rc["dose"][1::2]))), 1e-12)

    def test_reassignments_break_pairing_and_preserve_marginal(self) -> None:
        rng = np.random.default_rng(99)
        d = np.empty(360)
        d[0::2] = -rng.uniform(0.5, 1.5, size=180)
        d[1::2] = +rng.uniform(0.5, 1.5, size=180)
        cells = np.repeat(np.arange(5, dtype=np.int32), 36)
        reass = make_molecule_reassignments(d, tag="test", n_replicates=4, cell_ids_per_pair=cells)
        for r in reass:
            self.assertLess(float(np.max(np.abs(np.sort(r) - np.sort(d)))), 1e-12)
            # Must NOT preserve 100% negative/positive ordering!
            pair_match = float(np.mean((r[0::2] < 0) & (r[1::2] > 0)))
            self.assertLess(pair_match, 0.50)

        sgn, mshuf = make_sign_only_and_mag_shuf(d, tag="test")
        self.assertTrue(np.all(np.sign(mshuf) == sgn))
        self.assertGreater(float(np.max(np.abs(mshuf - d))), 0.05)

    def test_binary_pair_disc_identity_and_bernoulli_kl_and_holm6(self) -> None:
        neg = ["negative", "negative", "positive", "none", "conflict"]
        pos = ["positive", "conflict", "negative", "positive", "conflict"]
        s = binary_free_gen_pair_scores(neg, pos)
        rhs = s["exact_acc"] + 0.5 * (1.0 - s["parsed_cov"])
        self.assertLess(float(np.max(np.abs(s["pair_disc"] - rhs))), 1e-12)
        self.assertAlmostEqual(float(s["pair_disc"][1]), 0.75)
        self.assertAlmostEqual(float(s["both_correct"][1]), 0.0)

        # Match Astra Stage-1 exact Bernoulli-KL feasibility check at N=180
        p110 = bernoulli_kl_upper_pvalue(110.0 / 180.0, 0.50, 180)
        p111 = bernoulli_kl_upper_pvalue(111.0 / 180.0, 0.50, 180)
        self.assertAlmostEqual(p110, 0.01131, places=4)
        self.assertAlmostEqual(p111, 0.00712, places=4)

        hm = holm_bonferroni({"G1": 0.001, "G2": 0.002, "G3": 0.01, "G4": 0.02, "G5": 0.03, "G6": 1.0})
        self.assertAlmostEqual(hm["G1"], 0.006)
        self.assertAlmostEqual(hm["G6"], 1.0)

    def test_cohort_c_exact_rdcip_4coord_and_single_stereo(self) -> None:
        # 1. All 3 pyramidal 3-coordinate sulfoxides flagged in R1 MUST be rejected!
        for smi in (
            "Cc1nc(C)c(C[S@@](=O)c2ccc3ccccc3n2)s1",
            "Cc1cccn2cc(C[S@@](=O)Cc3nsc(N(C)C)n3)nc12",
            "CC(C)(C#N)CC[S@@](=O)c1ccc(C(F)(F)F)cn1",
        ):
            self.assertIsNone(classify_cohort_c_exact(Chem.MolFromSmiles(smi)), f"Should reject 3-coord sulfoxide: {smi}")

        # 2. Multi-stereogenic XODQDHCSIWMHFA (2 unspecified cyclohexane sites) MUST be rejected!
        self.assertIsNone(
            classify_cohort_c_exact(Chem.MolFromSmiles("C[C@H]1CSc2ccccc2CN1C(=O)C1CCC(O)CC1")),
            "Should reject multi-stereogenic XODQDHCSIWMHFA",
        )

        # 3. Genuine 4-coordinate FMHLUVLEYQIBHA MUST get exact rdCIPLabeler R/S labels!
        r_res = classify_cohort_c_exact(Chem.MolFromSmiles("CCO[C@H]1CN(C(=O)C2CCC2)Cc2cccn2C1"))
        s_res = classify_cohort_c_exact(Chem.MolFromSmiles("CCO[C@@H]1CN(C(=O)C2CCC2)Cc2cccn2C1"))
        self.assertIsNotNone(r_res)
        self.assertIsNotNone(s_res)
        self.assertEqual(r_res[0], "R")
        self.assertEqual(s_res[0], "S")

    def test_outcome_blind_dose_export_never_reads_test_labels_and_matches_lambda(self) -> None:
        rng = np.random.default_rng(77)
        n_cal, n_test = 16, 20
        y_cal = np.tile(np.array([-1.0, 1.0]), n_cal // 2)
        y_test = np.tile(np.array([-1.0, 1.0]), n_test // 2)

        def _mk_split(n: int, yv: np.ndarray):
            b2d = np.repeat(rng.normal(size=(n // 2, 4)), 2, axis=0)
            g3 = rng.normal(size=(n, 5))
            mr = rng.normal(size=(n, 3))
            nb = (yv + 0.2 * rng.normal(size=n))[:, None]
            lp = (yv + 0.3 * rng.normal(size=n))[:, None]
            ch = rng.normal(size=(n, 6))
            return {
                "Blind_2D": b2d, "Global_Spec3D": g3, "Metric3D_2D_Ratio": mr,
                "NormalBundle_Resolvent": nb, "local_plane_angle_baseline": lp, "Chiral3D_Clifford": ch,
            }

        bundle: dict = {}
        for pref, n, yv in (("A_cal", n_cal, y_cal), ("B_test", n_test, y_test), ("C_cal", n_cal, y_cal), ("C_test", n_test, y_test)):
            sp = _mk_split(n, yv)
            for k, v in sp.items():
                bundle[f"{pref}__{k}"] = v
            bundle[f"{pref}__y"] = yv
        bundle["B_test__cell_id"] = np.zeros(n_test // 2, dtype=np.int32)
        # Exact mirror split for C_test
        for k in ("Blind_2D", "Global_Spec3D", "Metric3D_2D_Ratio", "NormalBundle_Resolvent", "local_plane_angle_baseline"):
            neg_rows = bundle[f"C_test__{k}"][0::2]
            m_arr = np.empty_like(bundle[f"C_test__{k}"])
            m_arr[0::2] = neg_rows
            m_arr[1::2] = neg_rows
            bundle[f"C_test_mirror__{k}"] = m_arr
        neg_ch = bundle["C_test__Chiral3D_Clifford"][0::2]
        m_ch = np.empty_like(bundle["C_test__Chiral3D_Clifford"])
        m_ch[0::2] = neg_ch
        m_ch[1::2] = -neg_ch
        bundle["C_test_mirror__Chiral3D_Clifford"] = m_ch

        bundle_blind = {k: v for k, v in bundle.items() if k not in ("B_test__y", "C_test__y")}
        res_blind = compute_all_molecular_doses(bundle_blind, compute_test_metrics=False)
        res_full = compute_all_molecular_doses(bundle, compute_test_metrics=True)

        for k in res_blind["ring_doses"]:
            self.assertLess(float(np.max(np.abs(res_blind["ring_doses"][k] - res_full["ring_doses"][k]))), 1e-12)
        self.assertNotIn("test_mse", res_blind["ring_living"]["arms"]["living_clr"])
        self.assertIn("test_mse", res_full["ring_living"]["arms"]["living_clr"])

        # Exact lambda matching check between living_clr and static_live_lambda_matched
        lv_r = res_blind["ring_living"]["arms"]["living_clr"]
        sm_r = res_blind["ring_living"]["arms"]["static_live_lambda_matched"]
        self.assertAlmostEqual(lv_r["lam_eff"], sm_r["lam_eff"], places=12)
        self.assertTrue(np.allclose(sm_r["weights_simplex"], np.full(4, 0.25), atol=1e-12))


if __name__ == "__main__":
    unittest.main()
