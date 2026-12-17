"""Unit, symmetry, monotonicity, parity, and anti-leakage tests for M3D-16."""

import unittest
import numpy as np
from scipy.spatial.distance import cdist

from experiments.molecular_2d_alignment.align import frame, project, rotate
from zero_nn.coherence_capital import solve_coherence_capital_lohe

from .adapter import FormFactors, K_GRID
from .living3d_physics import (build_k0, evolve_molecule, free_capital,
                               interaction_block, sinc_tensor)
from .living3d_summary import holm_adjust, paired_stat
from .living3d_transfer import (evolve_query_clr, kpca_frame, rank_matched_edges,
                                schur_kernels)


def _synthetic_molecule():
    """Asymmetric 7-atom 3D molecule with realistic distances, charges, and bonds."""
    z = np.array([6, 6, 7, 8, 1, 1, 1], dtype=int)
    xyz = np.array([
        [0.00, 0.00, 0.00],
        [1.48, 0.12, 0.05],
        [2.20, 1.28, -0.30],
        [1.92, -1.05, 0.45],
        [-0.45, 0.95, 0.25],
        [-0.38, -0.82, -0.60],
        [2.95, 1.40, 0.35],
    ], dtype=np.float64)
    q = np.array([-0.15, 0.42, -0.58, -0.52, 0.21, 0.22, 0.40], dtype=np.float64)
    bo = np.zeros((7, 7), dtype=np.float64)
    for i, j, order in ((0, 1, 1.0), (1, 2, 1.5), (1, 3, 2.0), (0, 4, 1.0), (0, 5, 1.0), (2, 6, 1.0)):
        bo[i, j] = bo[j, i] = order
    # Shortest-path hop matrix
    hops = np.full((7, 7), 99, dtype=int)
    np.fill_diagonal(hops, 0)
    hops[bo > 0] = 1
    for k in range(7):
        hops = np.minimum(hops, hops[:, k:k+1] + hops[k:k+1, :])
    return z, xyz, q, hops, bo


class TestLiving3DPhysics(unittest.TestCase):
    def test_e3_and_permutation_invariance(self):
        z, xyz, q, hops, bo = _synthetic_molecule()
        table = FormFactors()
        fk, f0 = table.atomic_form_factors(z, arm="living")
        dist = cdist(xyz, xyz)
        k0, e_int = build_k0(z, dist, q, hops, bo, use_charge=True)
        res = evolve_molecule(k0, mode="live", track_capital=True)
        vec = interaction_block(res["K"], res["G"], fk, f0, q, sinc_tensor(dist), e_int)

        # 1. Exact free-capital monotonicity at every discrete midpoint step
        dfs = np.diff(res["capital_trace"])
        self.assertTrue(np.all(dfs >= -1e-12), f"Non-monotone dF: {dfs.min()}")
        self.assertGreater(res["min_k_pos"], 0.0)
        # 2. Living must genuinely diverge from frozen and static
        froz = evolve_molecule(k0, mode="frozen")
        gain = evolve_molecule(k0, mode="gain", gain_ratios=res["ratios"])
        self.assertGreater(np.linalg.norm(res["K"] - k0), 1e-2)
        self.assertGreater(np.linalg.norm(res["K"] - gain["K"]), 1e-2)
        self.assertGreater(np.linalg.norm(res["G"] - froz["G"]), 1e-4)

        # 3. Exact E(3) rigid rotation + translation invariance
        rot = np.array([[-1., 2., 2.], [2., -1., 2.], [2., 2., -1.]]) / 3.0
        xyz_rot = xyz @ rot.T + np.array([3.5, -2.1, 7.2])
        dist_rot = cdist(xyz_rot, xyz_rot)
        k0_rot, e_rot = build_k0(z, dist_rot, q, hops, bo, use_charge=True)
        res_rot = evolve_molecule(k0_rot, mode="live")
        vec_rot = interaction_block(res_rot["K"], res_rot["G"], fk, f0, q, sinc_tensor(dist_rot), e_rot)
        self.assertLess(np.max(np.abs(vec - vec_rot)), 1e-12)

        # 4. Exact atom-permutation equivariance of (U, K, G) and invariance of 49D spectrum
        perm = np.array([3, 6, 0, 4, 2, 1, 5])
        z_p, xyz_p, q_p = z[perm], xyz[perm], q[perm]
        hops_p, bo_p = hops[np.ix_(perm, perm)], bo[np.ix_(perm, perm)]
        dist_p = cdist(xyz_p, xyz_p)
        fk_p, f0_p = table.atomic_form_factors(z_p, arm="living")
        k0_p, e_p = build_k0(z_p, dist_p, q_p, hops_p, bo_p, use_charge=True)
        res_p = evolve_molecule(k0_p, mode="live")
        vec_p = interaction_block(res_p["K"], res_p["G"], fk_p, f0_p, q_p, sinc_tensor(dist_p), e_p)
        self.assertLess(np.max(np.abs(res_p["K"] - res["K"][np.ix_(perm, perm)])), 1e-12)
        self.assertLess(np.max(np.abs(res_p["G"] - res["G"][np.ix_(perm, perm)])), 1e-12)
        self.assertLess(np.max(np.abs(vec - vec_p)), 1e-12)

    def test_non_euclidean_metric_never_clips(self):
        z, _, q, hops, bo = _synthetic_molecule()
        table = FormFactors()
        fk, f0 = table.atomic_form_factors(z, arm="living")
        # Deliberately non-Euclidean symmetric distance matrix violating triangle inequality
        d_bad = np.array([
            [0.0, 1.4, 2.8, 2.8, 1.0, 1.0, 4.0],
            [1.4, 0.0, 1.3, 1.2, 2.4, 2.4, 2.3],
            [2.8, 1.3, 0.0, 2.5, 3.8, 3.8, 1.0],
            [2.8, 1.2, 2.5, 0.0, 3.8, 3.8, 3.5],
            [1.0, 2.4, 3.8, 3.8, 0.0, 2.0, 5.0],
            [1.0, 2.4, 3.8, 3.8, 2.0, 0.0, 5.0],
            [4.0, 2.3, 1.0, 3.5, 5.0, 5.0, 0.0],
        ], dtype=np.float64)
        k0, e_int = build_k0(z, d_bad, q, hops, bo, use_charge=True)
        res = evolve_molecule(k0, mode="live")
        vec = interaction_block(res["K"], res["G"], fk, f0, q, sinc_tensor(d_bad), e_int)
        self.assertEqual(vec.shape, (49,))
        self.assertTrue(np.isfinite(vec).all())


class TestLiving3DTransferAndControls(unittest.TestCase):
    def test_kpca_matches_linear_pca_procrustes(self):
        rng = np.random.default_rng(123)
        z_tr = rng.standard_normal((40, 16))
        z_tr /= np.linalg.norm(z_tr, axis=1, keepdims=True)
        z_te = rng.standard_normal((12, 16))
        z_te /= np.linalg.norm(z_te, axis=1, keepdims=True)
        target_tr = rng.standard_normal((40, 12))
        target_tr /= np.linalg.norm(target_tr, axis=1, keepdims=True)

        a_lin, b_lin = frame(project(z_tr, z_te), 12)
        a_k, b_k, rank = kpca_frame(z_tr @ z_tr.T, z_te @ z_tr.T, width=12)
        self.assertEqual(rank, 16)
        pred_lin = b_lin @ rotate(a_lin, target_tr)
        pred_k = b_k @ rotate(a_k, target_tr)
        self.assertLess(np.max(np.abs(pred_lin - pred_k)), 1e-10)

    def test_schur_psd_and_query_isolation(self):
        rng = np.random.default_rng(456)
        z_tr = rng.standard_normal((30, 12))
        z_tr /= np.linalg.norm(z_tr, axis=1, keepdims=True)
        z_te = rng.standard_normal((8, 12))
        z_te /= np.linalg.norm(z_te, axis=1, keepdims=True)
        b_all = rng.standard_normal((38, 10))
        b_all /= np.linalg.norm(b_all, axis=1, keepdims=True)
        k_tt, k_qt = schur_kernels(z_tr, z_te, b_all)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(k_tt).min()), -1e-12)
        a1, b1, _ = kpca_frame(k_tt, k_qt, width=10)
        # Mutating held-out query 0 must not alter training frame or queries 1..7
        b_mut = b_all.copy()
        b_mut[30] = -b_mut[30]
        k_tt2, k_qt2 = schur_kernels(z_tr, z_te, b_mut)
        a2, b2, _ = kpca_frame(k_tt2, k_qt2, width=10)
        self.assertLess(np.max(np.abs(a1 - a2)), 1e-13)
        self.assertLess(np.max(np.abs(b1[1:] - b2[1:])), 1e-13)

    def test_rank_matched_sharpening_conservation(self):
        x0 = np.array([[0.9, 0.7, 0.5, 0.2, 0.0, 0.0],
                       [0.1, 0.0, 0.8, 0.4, 0.6, 0.0]])
        x_live = np.array([[1.2, 3.8, 0.4, 2.5, 0.0, 0.0],
                           [0.5, 0.0, 4.1, 1.3, 2.2, 0.0]])
        mask = x0 > 0
        x_rm = rank_matched_edges(x0, x_live, mask)
        for i in range(len(x0)):
            self.assertTrue(np.allclose(np.sort(x_rm[i]), np.sort(x_live[i])))
            self.assertAlmostEqual(float(x_rm[i].sum()), float(x_live[i].sum()), places=12)
            self.assertAlmostEqual(float(np.sum(x_rm[i] ** 2)), float(np.sum(x_live[i] ** 2)), places=12)
        # Row 0 had rank swaps so x_rm[0] != x_live[0]; row 1 preserved ranks so x_rm[1] == x_live[1]
        self.assertGreater(np.linalg.norm(x_rm[0] - x_live[0]), 1.0)
        self.assertLess(np.linalg.norm(x_rm[1] - x_live[1]), 1e-12)

    def test_query_clr_and_holm_statistics(self):
        rng = np.random.default_rng(789)
        raw = rng.uniform(0.1, 1.0, size=(35, 35))
        raw = 0.5 * (raw + raw.T)
        np.fill_diagonal(raw, 0.0)
        d = 1.0 / np.sqrt(raw.sum(1))
        kt = raw * d[:, None] * d[None, :]
        _, bath = solve_coherence_capital_lohe(kt, dim=8, p=0.5, steps=50, seed=7)
        q_raw = rng.uniform(0.05, 0.9, size=(5, 35))
        # Keep top-25 support per query
        mask = np.zeros_like(q_raw, dtype=bool)
        idx = np.argpartition(-q_raw, 25, axis=1)[:, :25]
        mask[np.arange(5)[:, None], idx] = True
        q_sparse = np.where(mask, q_raw, 0.0)
        q_sparse /= q_sparse.sum(1, keepdims=True)
        a = 2.0 / float(np.median(q_sparse[mask]))
        x_live, diag = evolve_query_clr(q_sparse, bath, a, mode="live", steps=8)
        x_lin, _ = evolve_query_clr(q_sparse, bath, a, mode="linear_clr", steps=8)
        self.assertGreater(diag["nonlin_med"], 0.05)
        self.assertGreater(np.linalg.norm(x_live - x_lin), 1e-2)

        # Holm-4 adjustment check
        adj = holm_adjust({"A1": 0.01, "A2": 0.04, "B1": 0.02, "B2": 0.50})
        self.assertAlmostEqual(adj["A1"], 0.04)
        self.assertAlmostEqual(adj["B1"], 0.06)
        self.assertAlmostEqual(adj["A2"], 0.08)
        self.assertAlmostEqual(adj["B2"], 0.50)

        # Synthetic positive difference must have p < 0.01 and positive CI
        diff = np.full((3, 40), 0.25)
        wt = np.full(40, 1.0 / 40.0)
        idx_g = np.arange(40) // 2
        mult = np.random.default_rng(1).multinomial(20, np.full(20, 1/20), size=500).astype(float)
        flips = np.where(np.random.default_rng(2).integers(0, 2, size=(1000, 20)) == 1, 1.0, -1.0)
        st = paired_stat(diff, wt, idx_g, mult, flips)
        self.assertAlmostEqual(st["delta"], 0.25)
        self.assertGreater(st["interval"][0], 0.0)
        self.assertLess(st["p_1sided"], 0.005)


if __name__ == "__main__":
    unittest.main()
