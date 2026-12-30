"""Unit tests for Experiment R-J18 (`large_emergent_2d_sheet`)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (
    K_STAR,
    R_EFF,
    R_U1,
    R_U1_ive,
    alpha_from_screening_ratio,
    clr_drift_u1,
    eval_tile_all_readouts,
    evaluate_g3b_world,
    exact_2d_lr_conductance,
    fourier_2d_trace_drop,
    screening_mu_from_alpha,
    _weyl_2d_conductance_pcg,
)
from score import compute_auroc, exact_sign_test_greater, holm_adjust
from worlds import assert_disjoint_splits


class TestLargeEmergent2DSheet(unittest.TestCase):
    def test_splits_disjoint(self) -> None:
        assert_disjoint_splits()

    def test_gauss_cf_exact_and_r5_equilibrium(self) -> None:
        ks = np.linspace(0.0, 3.0, 5001)
        self.assertLessEqual(float(np.max(np.abs(R_U1(ks) - R_U1_ive(ks)))), 2e-15)
        ks_hi = np.linspace(3.1, 10.0, 500)
        self.assertLessEqual(float(np.max(np.abs(R_U1(ks_hi) - R_U1_ive(ks_hi)))), 1e-15)
        self.assertLessEqual(abs(float(clr_drift_u1(K_STAR, 1.0, R_EFF))), 1e-14)
        self.assertLess(float(clr_drift_u1(K_STAR, math.cos(13.0 / 20.0), R_EFF)), 0.0)
        self.assertLess(float(clr_drift_u1(K_STAR, math.cos(math.pi / 4.0), R_EFF)), 0.0)

    def test_g3b_coarse_win_and_zoomed_parity(self) -> None:
        task = {"gate": "G3B", "L": 32, "M": 8, "rep": 0, "seed": 990001}
        row, arrs = evaluate_g3b_world(task)
        row2, arrs2 = evaluate_g3b_world(task)
        self.assertEqual(row, row2)
        for k in arrs:
            self.assertTrue(np.array_equal(arrs[k], arrs2[k]))
        self.assertLess(row["err_schur_coarse"], 0.15)
        self.assertGreater(row["err_improvement_ratio_coarse"], 1000.0)
        self.assertLess(row["err_schur_zoomed"], 0.01)
        self.assertLess(row["err_rigid_zoomed"], 0.01)

    def test_2d_conductance_and_fourier_identities(self) -> None:
        b = 16
        Kh = np.full((b, b - 1), K_STAR)
        Kv = np.full((b, b), K_STAR)
        g_hom = b * K_STAR / (b - 1)
        self.assertAlmostEqual(exact_2d_lr_conductance(Kh, Kv, periodic_y=True), g_hom, places=12)
        self.assertAlmostEqual(fourier_2d_trace_drop(Kh, Kv, periodic_y=True), 0.0, places=13)
        # Spanning seam exact gain check (Theorem 5)
        Ks = 0.05 * K_STAR
        Kh_cut = Kh.copy()
        Kh_cut[:, 7] = Ks
        m = eval_tile_all_readouts(Kh_cut, Kv, 0, b, 0, b, periodic_y=True)
        pred_gain = (b - 1) / (1.0 + (b - 2) * (Ks / K_STAR))
        self.assertAlmostEqual(m["abs_schur"] / m["abs_rigid"], pred_gain, places=10)

    def test_2d_weyl_pcg_matches_zero_alpha_and_inv_L2_bound(self) -> None:
        L = 16
        Kh = np.full((L, L - 1), K_STAR)
        Kv = np.full((L, L), K_STAR)
        g0 = _weyl_2d_conductance_pcg(L, Kh, Kv, 0.0)
        self.assertAlmostEqual(g0, L * K_STAR / (L - 1), places=10)
        for L_c in (16, 256):
            for u in (0.5, 2.0, 6.0):
                a = alpha_from_screening_ratio(L_c, u)
                self.assertGreater(a, 0.0)
                self.assertLessEqual(a, (u * u) / (2.0 * L_c * L_c) + 1e-15)
                self.assertAlmostEqual(L_c * screening_mu_from_alpha(a), u, places=12)

    def test_statistics_auroc_and_holm(self) -> None:
        self.assertEqual(compute_auroc([2.0, 3.0], [0.0, 1.0]), 1.0)
        self.assertEqual(compute_auroc([0.0, 1.0], [2.0, 3.0]), 0.0)
        st = exact_sign_test_greater([2.0] * 10, [1.0] * 10)
        self.assertEqual(st["wins"], 10)
        self.assertAlmostEqual(st["p_raw"], 1.0 / 1024.0, places=15)
        adj = holm_adjust({"a": {"p_raw": 0.01}, "b": {"p_raw": 0.04}})
        self.assertAlmostEqual(adj["a"]["p_holm"], 0.02, places=15)
        self.assertAlmostEqual(adj["b"]["p_holm"], 0.04, places=15)


if __name__ == "__main__":
    unittest.main()
