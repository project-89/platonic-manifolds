"""Unit tests for Experiment R-J20 (opposite_world_expander_decloaking)."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
from scipy.special import ive

from experiments.geometry_of_number.opposite_world_expander_decloaking.physics import (
    K_STAR,
    R_u1_cf,
    active_topology_stats,
    clr_cost,
    compute_auroc,
    deg_balanced_free_capital,
    evolve_deg_balanced_rk2,
    evolve_so_cayley_euler,
    evolve_so_rk2,
    mat_alignments,
    mat_free_capital,
    oracle_best_f1,
    signed_perm_group_b3_second_moment,
    static_spectral_baselines_so,
    triangle_holonomy_baseline,
)
from experiments.geometry_of_number.opposite_world_expander_decloaking.score import (
    _check_g3a_clutter_monotone,
    verify_lean_proof_receipt,
)
from experiments.geometry_of_number.opposite_world_expander_decloaking.worlds import (
    R_EFF,
    build_buried_nnn_sheet_in_expander,
    make_dense_sbm,
    rand_so2_block_batch,
    rand_so_batch,
    verify_split_disjointness,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestOppositeWorldExpanderDecloaking(unittest.TestCase):
    def test_01_gauss_cf_and_k_star(self) -> None:
        ks = np.linspace(0.0, 6.0, 1001)
        err = float(np.max(np.abs(R_u1_cf(ks) - ive(1, ks) / np.maximum(ive(0, ks), 1e-300))))
        self.assertLessEqual(err, 1e-14)
        self.assertAlmostEqual(K_STAR, 1.474269969456858, places=10)
        self.assertLess(abs(R_u1_cf(K_STAR) - 2.0 * K_STAR / R_EFF), 1e-14)

    def test_02_split_disjointness_and_lean_receipt(self) -> None:
        info = verify_split_disjointness()
        self.assertGreater(info["dev_task_count"], 30)
        self.assertGreater(info["confirm_task_count"], 100)
        self.assertTrue(verify_lean_proof_receipt(REPO_ROOT))

    def test_03_thm3_hessian_and_thm4_pruning_advantage(self) -> None:
        rng = np.random.default_rng(42)
        N = 32
        src, dst, _ = make_dense_sbm(N, 8.0, 2.0, seed=42, het=True)
        d = np.bincount(np.concatenate([src, dst]), minlength=N).astype(np.float64)
        v = rng.standard_normal(N)
        v -= np.dot(d, v) / np.sum(d)
        gamma = 0.36 * K_STAR
        K = np.full(len(src), K_STAR)
        eps = 1e-4
        f0 = deg_balanced_free_capital(src, dst, d, gamma, np.zeros(N), K)
        fp = deg_balanced_free_capital(src, dst, d, gamma, eps * v, K)
        fm = deg_balanced_free_capital(src, dst, d, gamma, -eps * v, K)
        sec_num = (fp - 2.0 * f0 + fm) / (eps * eps)
        sec_ana = float(gamma * np.dot(d, v ** 2) - K_STAR * np.sum((v[src] - v[dst]) ** 2))
        self.assertLess(abs(sec_num - sec_ana) / max(abs(sec_ana), 1.0), 1e-6)
        # Theorem 4 pruning ratio > 9x (numerically ~15.04x at eps = K*/1000)
        e_k = K_STAR / 1000.0
        dF_liv = (K_STAR - float(clr_cost(K_STAR))) - (-e_k - float(clr_cost(e_k)))
        self.assertGreater(2.0 * K_STAR / dF_liv, 9.0)

    def test_04_thm5_so8_gauge_invariance_and_rk2_ascent(self) -> None:
        rng = np.random.default_rng(77)
        src, dst, R, _, _, _, _ = build_buried_nnn_sheet_in_expander(4, 4, 8, seed=77, has_seam=True)
        U = rand_so_batch(rng, 16, 8)
        g_loc = rand_so_batch(rng, 16, 8)
        K = rng.uniform(0.6, 1.4, size=len(src))
        c1 = mat_alignments(src, dst, R, U)
        c2 = mat_alignments(src, dst, g_loc[src] @ R @ np.swapaxes(g_loc[dst], 1, 2), g_loc @ U)
        self.assertLess(float(np.max(np.abs(c1 - c2))), 1e-14)
        self.assertLess(
            abs(mat_free_capital(src, dst, R, U, K) - mat_free_capital(src, dst, g_loc[src] @ R @ np.swapaxes(g_loc[dst], 1, 2), g_loc @ U, K)),
            1e-12,
        )
        res = evolve_so_rk2(src, dst, R, U, K, T=0.8, dt=0.005, eta_U=4.0, eta_K=0.5)
        self.assertEqual(res["mono_violations"], 0)
        self.assertGreater(res["dF"], 0.0)
        self.assertLess(res["bal_err"], 1e-5)
        self.assertLess(res["max_orth_err"], 1e-13)

    def test_05_thm7_b3_second_moment_and_u1_rk2_ascent(self) -> None:
        self.assertLess(abs(signed_perm_group_b3_second_moment() - 1.0 / 9.0), 1e-15)
        rng = np.random.default_rng(91)
        src, dst, _ = make_dense_sbm(32, 8.0, 2.0, seed=91, het=False)
        phi0 = rng.uniform(-np.pi, np.pi, size=32)
        K0 = rng.uniform(0.6, 1.4, size=len(src))
        res = evolve_deg_balanced_rk2(src, dst, 32, phi0, K0, 0.36 * K_STAR, T=1.0, dt=0.005, eta_th=0.5, eta_K=0.5)
        self.assertEqual(res["mono_violations"], 0)
        self.assertGreater(res["dF"], 0.0)
        self.assertLess(res["bal_err"], 1e-5)

    def test_06_deterministic_repeat_invariance_so8_and_spectral(self) -> None:
        src, dst, R, kind, _, _, _ = build_buried_nnn_sheet_in_expander(6, 6, 4, seed=123, has_seam=True)
        U0 = rand_so_batch(np.random.default_rng(124), 36, 4)
        K0 = np.full(len(src), K_STAR)
        r1 = evolve_so_cayley_euler(src, dst, R, U0, K0, True, T=2.0, dt=0.05, eta_U=4.0, eta_K=1.0)
        r2 = evolve_so_cayley_euler(src, dst, R, U0, K0, True, T=2.0, dt=0.05, eta_U=4.0, eta_K=1.0)
        self.assertTrue(np.array_equal(r1["K"], r2["K"]))
        self.assertTrue(np.array_equal(r1["U"], r2["U"]))
        s1 = static_spectral_baselines_so(src, dst, R, 36, 4, proj_ranks=(4, 8, 16))
        s2 = static_spectral_baselines_so(src, dst, R, 36, 4, proj_ranks=(4, 8, 16))
        for k in s1:
            self.assertTrue(np.array_equal(s1[k], s2[k]))
        # Triangle holonomy baseline solves noise-free flat sheet exactly; SO(2)^4 matrices commute
        tri = triangle_holonomy_baseline(src, dst, R, 36, 4)
        self.assertAlmostEqual(oracle_best_f1(tri, (kind == 0).astype(np.int64)), 1.0)
        ab = rand_so2_block_batch(np.random.default_rng(125), 2, 8)
        self.assertLess(float(np.max(np.abs(ab[0] @ ab[1] - ab[1] @ ab[0]))), 1e-14)

    def test_07_readouts_auroc_oracle_f1_and_triangles(self) -> None:
        # 4-clique has 6 edges, mean deg = 3, 4 triangles
        src = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
        dst = np.array([1, 2, 3, 2, 3, 3], dtype=np.int64)
        n_act, mdeg, n_tri = active_topology_stats(src, dst, np.ones(6), 4, thr=0.5)
        self.assertEqual(n_act, 6)
        self.assertAlmostEqual(mdeg, 3.0)
        self.assertEqual(n_tri, 4)
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(compute_auroc(scores, labels), 1.0)
        self.assertAlmostEqual(oracle_best_f1(scores, labels), 1.0)
        # Gate 3A monotonicity: allows exact 0.0 floor tie at D=6 and D=8, rejects inversions
        self.assertTrue(_check_g3a_clutter_monotone([0.40, 0.11, 0.01, 0.0, 0.0]))
        self.assertFalse(_check_g3a_clutter_monotone([0.40, 0.11, 0.01, 0.0, 0.001]))
        self.assertFalse(_check_g3a_clutter_monotone([0.40, 0.11, 0.01, 0.01, 0.0]))


if __name__ == "__main__":
    unittest.main()
