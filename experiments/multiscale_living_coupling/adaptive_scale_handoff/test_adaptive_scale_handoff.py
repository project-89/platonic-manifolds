"""Unit tests for Experiment MS-1 (adaptive_scale_handoff)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.adaptive_scale_handoff.physics import (
    _build_kirchhoff_harmonic_lift_operator,
    _build_rewired_2d_graph,
    _init_periodic_vortex_pair,
    _plaquette_winding_2d,
    adjusted_rand_index,
    kirchhoff_conductance,
    log_i0,
    r_u1,
    run_gate1_ode_trajectory,
    run_gate1_spot_checks,
    solve_clr_equilibrium,
    wrap_angle,
)
from experiments.multiscale_living_coupling.adaptive_scale_handoff.worlds import (
    Gate1OdeSpec,
    verify_split_disjointness,
)


class TestAdaptiveScaleHandoff(unittest.TestCase):
    def test_split_disjointness(self) -> None:
        info = verify_split_disjointness()
        self.assertEqual(info["overlap"], 0)
        self.assertEqual(info["dev_total_seeds"], 27)
        self.assertEqual(info["sealed_total_seeds"], 69)

    def test_bessel_clr_and_kirchhoff(self) -> None:
        k_star = solve_clr_equilibrium(1.0, 6.5)
        self.assertGreater(k_star, 2.0)
        resid = abs(float(r_u1(k_star) - 2.0 * k_star / 6.5))
        self.assertLess(resid, 1e-12)
        self.assertAlmostEqual(float(kirchhoff_conductance(k_star, k_star, 4.0)), k_star / 4.0, places=12)
        self.assertGreater(float(log_i0(k_star)), 0.0)

    def test_kirchhoff_lift_operator_constant_and_linear_reproduction(self) -> None:
        op, g_zero = _build_kirchhoff_harmonic_lift_operator(4)
        # Constant boundary -> exact constant interior; Lagrange profile has unit mean
        ones = np.ones(16, dtype=np.float64)
        self.assertLess(float(np.max(np.abs(op @ ones - 1.0))), 1e-14)
        self.assertAlmostEqual(float(np.mean(g_zero)), 1.0, places=14)
        # Exact linear ramp phi(x, y) = 0.2 * (x + 1) reproduces interior exactly!
        p_l = np.zeros(4)
        p_r = np.full(4, 0.2 * 5.0)
        xs = np.arange(4, dtype=np.float64)
        p_u = 0.2 * (xs + 1.0)
        p_d = 0.2 * (xs + 1.0)
        bdry = np.concatenate([p_l, p_r, p_u, p_d])
        interior = (op @ bdry).reshape(4, 4)
        expected = np.tile(0.2 * (xs + 1.0)[None, :], (4, 1))
        self.assertLess(float(np.max(np.abs(interior - expected))), 1e-14)
        # Curved boundary: constrained Lagrange-Kirchhoff lift preserves exact mean == th_center
        # and strictly beats rigid constant lift on discrete 2D XY energy!
        th_c = 0.35
        bdry_curved = np.concatenate([np.full(4, 1.15), np.full(4, 0.05), np.linspace(0.95, 0.10, 4), np.linspace(0.95, 0.10, 4)])
        rel_h = op @ wrap_angle(bdry_curved - th_c)
        patch_k = th_c + (rel_h - float(np.mean(rel_h)) * g_zero).reshape(4, 4)
        patch_r = np.full((4, 4), th_c, dtype=np.float64)
        self.assertAlmostEqual(float(np.mean(patch_k)), th_c, places=14)
        def _xy_e(p: np.ndarray) -> float:
            return float(
                np.sum(1.0 - np.cos(p[:, 1:] - p[:, :-1]))
                + np.sum(1.0 - np.cos(p[1:, :] - p[:-1, :]))
                + np.sum(1.0 - np.cos(p[:, 0] - bdry_curved[0:4]))
                + np.sum(1.0 - np.cos(bdry_curved[4:8] - p[:, -1]))
                + np.sum(1.0 - np.cos(p[0, :] - bdry_curved[8:12]))
                + np.sum(1.0 - np.cos(bdry_curved[12:16] - p[-1, :]))
            )
        self.assertLess(_xy_e(patch_k), _xy_e(patch_r) - 0.10)

    def test_vortex_pair_exact_winding_and_ari(self) -> None:
        th = _init_periodic_vortex_pair(32, 6.5, 7.5, sep_y=14.0)
        w = _plaquette_winding_2d(th)
        self.assertEqual(int(np.sum(w == 1)), 1)
        self.assertEqual(int(np.sum(w == -1)), 1)
        self.assertEqual(int(np.sum(w)), 0)
        # Exact periodic FFT Poisson solve has zero artificial seam cliff at x=31->0 or y=31->0
        self.assertLess(float(np.max(np.abs(wrap_angle(th[:, 0] - th[:, -1])))), 0.25)
        self.assertLess(float(np.max(np.abs(wrap_angle(th[0, :] - th[-1, :])))), 0.25)
        self.assertAlmostEqual(adjusted_rand_index(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])), 1.0, places=12)
        self.assertAlmostEqual(float(wrap_angle(3.0 * math.pi)), math.pi, places=12)

    def test_gate1_spot_checks_and_ode(self) -> None:
        spot = run_gate1_spot_checks()
        self.assertLessEqual(spot["kirch_pyth_err"], 1e-13)
        self.assertLessEqual(spot["winding_cons_err"], 1e-13)
        self.assertLessEqual(spot["merge_var_err"], 1e-13)
        self.assertLessEqual(spot["perm_energy_err"], 1e-12)
        self.assertLessEqual(spot["sw_horizon_err"], 1e-13)
        self.assertLessEqual(spot["dwell_exact_err"], 1e-3)
        self.assertGreater(spot["dwell_margin"], 0.05)
        self.assertGreaterEqual(spot["shadow_env_slack"], -1e-12)
        self.assertGreater(spot["shadow_basin_slack"], 0.05)
        self.assertLessEqual(spot["maxwell_step_err"], 1e-14)
        self.assertGreater(spot["maxwell_hierarchy_ratio"], 5.0)
        self.assertLess(spot["drift_below_small_k"], 0.0)
        self.assertGreater(spot["drift_above_small_k"], 0.0)
        self.assertGreater(spot["k_eq_above"], 0.1)
        # Rewiring preserves exact edge count 2 * L^2 = 1152 across all p
        for p in (0.0, 0.25, 0.60, 1.0):
            eu, ev, _ = _build_rewired_2d_graph(24, p, np.random.default_rng(12345))
            self.assertEqual(eu.size, 2 * 24 * 24)
            self.assertEqual(len(set(zip(eu.tolist(), ev.tolist()))), 2 * 24 * 24)
        ode = run_gate1_ode_trajectory(Gate1OdeSpec("ut_L4", 3100999, 4))
        self.assertEqual(ode["work_auto"], 0.0)
        self.assertGreater(ode["k_min"], 0.0)
        self.assertGreaterEqual(ode["min_df"], 0.0)
        self.assertLessEqual(ode["bal_prod"], 5e-3)
        self.assertLessEqual(ode["refine_th"], 0.30)
        self.assertEqual(ode["restore_diff"], 0.0)

    def test_lean_receipt_verification(self) -> None:
        foundation = REPO_ROOT.parent.parent / "coherence-lattice" / "foundation"
        if not foundation.exists():
            foundation = REPO_ROOT / ".." / "foundation"
        check_py = (
            REPO_ROOT
            / "experiments"
            / "multiscale_living_coupling"
            / "adaptive_scale_handoff_proof"
            / "check.py"
        )
        res = subprocess.run(
            [sys.executable, "-B", str(check_py), "--foundation", str(foundation)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout)
        self.assertIn("VERIFIED 12 declarations, 0 sorry, standard axioms only", res.stdout)


if __name__ == "__main__":
    unittest.main()
