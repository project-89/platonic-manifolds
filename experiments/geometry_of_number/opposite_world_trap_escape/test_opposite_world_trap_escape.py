"""Deterministic unit tests for Experiment R-J21 (physics, worlds, scoring, and provenance)."""
from __future__ import annotations

import unittest
import numpy as np

from .physics import (
    K_STAR,
    R_u1_cf,
    active_topology_stats,
    compute_auroc,
    detachment_and_cluster_stats,
    effective_conductance,
    evolve_so_living_pulse,
    evolve_so_naive_reference,
    evolve_so_rk2,
    oracle_best_f1,
)
from .run import PRE_RUN_BUNDLE_FILES, compute_pre_run_bundle_sha256
from .score import (
    exact_mcnemar_greater_p,
    exact_paired_sign_flip_p,
    exact_sign_test_p,
    exact_two_sample_perm_less_p,
    holm_bonferroni,
)
from .worlds import (
    CONF_SEED_HI,
    CONF_SEED_LO,
    DEV_SEED_HI,
    DEV_SEED_LO,
    D_SO,
    ETA_K,
    L_2D,
    LX_3D,
    LY_3D,
    LZ_3D,
    R_EFF,
    build_buried_2d_nnn_cylinder,
    build_buried_3d_bipartite_cubic,
    build_task_list,
    rand_so_batch,
)


class TestRJ21OppositeWorldTrapEscape(unittest.TestCase):
    def test_seed_disjointness_and_task_counts(self) -> None:
        self.assertLess(DEV_SEED_HI, CONF_SEED_LO)
        smoke = build_task_list("smoke")
        conf = build_task_list("confirm")
        self.assertEqual(len(smoke), 22)
        self.assertEqual(len(conf), 78)
        for t in smoke:
            self.assertTrue(DEV_SEED_LO <= t.seed <= DEV_SEED_HI)
        for t in conf:
            self.assertTrue(CONF_SEED_LO <= t.seed <= CONF_SEED_HI)
        self.assertEqual(len({(t.subgate, t.seed) for t in conf}), len(conf))

    def test_bipartite_3d_cubic_zero_triangles_and_conductance(self) -> None:
        g = build_buried_3d_bipartite_cubic(LX_3D, LY_3D, LZ_3D, 0, D_SO, 910_001, has_seam=False)
        n_act, _, n_tri, n_cyc = active_topology_stats(g["src"], g["dst"], np.ones(len(g["src"])), g["N"])
        self.assertEqual(n_tri, 0)
        self.assertEqual(n_act, 736)  # 7*32 x-edges + 256 y-edges + 256 z-edges
        self.assertEqual(n_cyc, 736 - 256 + 1)  # connected: beta_1 = E - N + 1
        g_hom = effective_conductance(
            g["src"], g["dst"], np.full(len(g["src"]), K_STAR), g["N"], g["rim_left"], g["rim_right"]
        )
        self.assertLess(abs(g_hom - (32.0 / 7.0) * K_STAR) / g_hom, 1e-12)

    def test_2d_nnn_degrees_and_conductance(self) -> None:
        g = build_buried_2d_nnn_cylinder(L_2D, 0, D_SO, 910_002, has_seam=True)
        sh = g["kind"] == 0
        deg = np.bincount(np.concatenate([g["src"][sh], g["dst"][sh]]), minlength=g["N"])
        self.assertEqual(int(np.min(deg)), 5)
        self.assertEqual(int(np.max(deg)), 8)
        self.assertEqual(int(np.sum(deg == 5)), 64)  # 4 columns: x in {0, 7, 8, 15}
        self.assertEqual(int(np.sum(deg == 8)), 192)
        g_no_seam = build_buried_2d_nnn_cylinder(L_2D, 0, D_SO, 910_002, has_seam=False)
        g_rim = effective_conductance(
            g_no_seam["src"], g_no_seam["dst"], np.full(len(g_no_seam["src"]), K_STAR),
            g_no_seam["N"], g_no_seam["rim_left"], g_no_seam["rim_right"],
        )
        g_int = effective_conductance(
            g_no_seam["src"], g_no_seam["dst"], np.full(len(g_no_seam["src"]), K_STAR),
            g_no_seam["N"], g_no_seam["int_left"], g_no_seam["int_right"],
        )
        self.assertLess(abs(g_rim - (48.0 / 15.0) * K_STAR) / g_rim, 1e-12)
        self.assertLess(abs(g_int - (48.0 / 9.0) * K_STAR) / g_int, 1e-12)

    def test_production_kernels_match_naive_and_rk2_ascent_monotone(self) -> None:
        # Test D=8 Numba kernel AND D=4 CSR fallback against naive np.add.at reference
        for D_t in (4, 8):
            g = build_buried_2d_nnn_cylinder(8, 8, D_t, 910_003 + D_t, has_seam=True)
            rng = np.random.default_rng(910_004 + D_t)
            U0 = rand_so_batch(rng, g["N"], D_t)
            K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
            r_prod = evolve_so_living_pulse(g["src"], g["dst"], g["R"], U0, K0, 1.0, 0.0, 0.025, float(D_t), ETA_K, beta_pulse=0.0)
            r_ref = evolve_so_naive_reference(g["src"], g["dst"], g["R"], U0, K0, 1.0, 0.025, float(D_t), ETA_K, R_EFF)
            self.assertLess(float(np.max(np.abs(r_prod["U"] - r_ref["U"]))), 1e-13)
            self.assertLess(float(np.max(np.abs(r_prod["K"] - r_ref["K"]))), 1e-13)

        g = build_buried_2d_nnn_cylinder(8, 8, 4, 910_003, has_seam=True)
        rng = np.random.default_rng(910_004)
        U0 = rand_so_batch(rng, g["N"], 4)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        rk = evolve_so_rk2(g["src"], g["dst"], g["R"], U0, K0, 1.0, 0.002, 4.0, ETA_K, R_EFF)
        self.assertEqual(rk["mono_violations"], 0)
        self.assertLess(rk["bal_err"], 1e-5)
        self.assertLess(rk["max_orth_err"], 1e-12)

    def test_multi_site_cluster_detachment_detector(self) -> None:
        g = build_buried_2d_nnn_cylinder(8, 0, 4, 910_005, has_seam=False)
        K_rel = np.ones(len(g["src"]), dtype=np.float64)
        # Detach a 2-vertex cluster {0, 1} by killing every sheet edge touching {0, 1} except (0, 1) itself
        pair_u, pair_v = int(g["src"][0]), int(g["dst"][0])
        for idx in range(len(g["src"])):
            u, v = int(g["src"][idx]), int(g["dst"][idx])
            touches = (u in (pair_u, pair_v)) or (v in (pair_u, pair_v))
            is_internal = (u == pair_u and v == pair_v) or (u == pair_v and v == pair_u)
            if touches and not is_internal:
                K_rel[idx] = 0.0
        stats = detachment_and_cluster_stats(
            g["src"], g["dst"], g["kind"], K_rel, g["N"], int_ports=np.array([pair_u], dtype=np.int64)
        )
        self.assertEqual(stats["n_fully_detached"], 0)  # Both keep their 1 mutual sheet edge!
        self.assertEqual(stats["n_detached_clusters"], 1)  # Caught as a 2-vertex detached cluster!
        self.assertEqual(stats["n_detached_cluster_verts"], 2)
        self.assertEqual(stats["max_detached_cluster_size"], 2)
        self.assertEqual(stats["n_int_port_detached"], 1)

    def test_exact_statistical_primitives_and_holm(self) -> None:
        self.assertAlmostEqual(exact_paired_sign_flip_p([1.0] * 10), 1.0 / 1024.0, places=15)
        self.assertAlmostEqual(exact_paired_sign_flip_p([0.0] * 6), 1.0, places=15)
        # Large-magnitude rounding test (P1-2 regression guard: must NEVER return 0.0)
        rng = np.random.default_rng(910_999)
        for _ in range(100):
            d8 = rng.uniform(10.0, 40.0, size=8)
            self.assertAlmostEqual(exact_paired_sign_flip_p(d8), 1.0 / 256.0, places=15)
            d10 = rng.uniform(10.0, 40.0, size=10)
            self.assertAlmostEqual(exact_paired_sign_flip_p(d10), 1.0 / 1024.0, places=15)
        self.assertAlmostEqual(exact_sign_test_p(10, 10), 1.0 / 1024.0, places=15)
        self.assertAlmostEqual(exact_mcnemar_greater_p(8, 0), 1.0 / 256.0, places=15)
        self.assertAlmostEqual(exact_two_sample_perm_less_p([0.0, 0.1], [1.0, 2.0]), 1.0 / 6.0, places=15)
        adj = holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03, places=15)
        self.assertAlmostEqual(adj["b"], 0.04, places=15)
        self.assertAlmostEqual(adj["c"], 0.04, places=15)  # monotone step-down

    def test_antipodal_hessian_sign_flip_and_bundle_manifest(self) -> None:
        self.assertLess(abs(float(R_u1_cf(K_STAR)) - 2.0 * K_STAR / R_EFF), 1e-13)
        self.assertEqual(len(PRE_RUN_BUNDLE_FILES), 11)
        sha, files = compute_pre_run_bundle_sha256()
        self.assertEqual(len(sha), 64)
        self.assertEqual(len(files), 11)
        # Verify exact classification helpers
        y = np.array([1, 1, 0, 0], dtype=np.int64)
        s = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        self.assertAlmostEqual(compute_auroc(s, y), 1.0, places=15)
        self.assertAlmostEqual(oracle_best_f1(s, y), 1.0, places=15)


if __name__ == "__main__":
    unittest.main()
