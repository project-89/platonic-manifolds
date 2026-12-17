"""Unit, symmetry, tie-equivariance, parity, and anti-leakage tests for M3D-17."""

import unittest
import numpy as np
from scipy.spatial.distance import cdist

from .adapter import FormFactors, K_GRID, debye_density
from .coverage import v1
from .living3d_physics import build_k0, evolve_molecule, sinc_tensor
from .living3d_summary import holm_adjust, paired_stat
from .schur3d_physics import (
    ALL_ARMS,
    YUKAWA_LAM,
    YUKAWA_R_MOL,
    build_k0_yukawa,
    coherence_matrix,
    frozen_rank_weight_matrix,
    mean_coherence_matrix,
    pair_diagnostics,
    per_atom_screened_energy,
    signed_log,
    weighted_debye_components,
)
from .schur3d_transfer import residualize_all
from .test_living3d import _synthetic_molecule


def _symmetric_molecule():
    """Highly symmetric 6-atom molecule forcing exact ties in frozen pairwise alignments."""
    z = np.array([6, 6, 1, 1, 1, 1], dtype=int)
    xyz = np.array([
        [-0.75, 0.0, 0.0],
        [+0.75, 0.0, 0.0],
        [-1.30, +0.95, 0.0],
        [-1.30, -0.95, 0.0],
        [+1.30, +0.95, 0.0],
        [+1.30, -0.95, 0.0],
    ], dtype=np.float64)
    q = np.array([-0.20, -0.20, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)
    bo = np.zeros((6, 6), dtype=np.float64)
    for i, j, order in ((0, 1, 2.0), (0, 2, 1.0), (0, 3, 1.0), (1, 4, 1.0), (1, 5, 1.0)):
        bo[i, j] = bo[j, i] = order
    hops = np.full((6, 6), 99, dtype=int)
    np.fill_diagonal(hops, 0)
    hops[bo > 0] = 1
    for k in range(6):
        hops = np.minimum(hops, hops[:, k:k + 1] + hops[k:k + 1, :])
    return z, xyz, q, hops, bo


class TestSchur3DPhysics(unittest.TestCase):
    def test_signed_log_positivity_monotonicity_and_error_bound(self):
        z_tot = 120.0
        s = 1.0 / (z_tot ** 2)
        grid = np.array([-1.0, -1e-2, -1e-6, 0.0, 1e-8, 1e-5, 1e-3, 0.1, 0.9], dtype=np.float64)
        vals = signed_log(grid, z_tot)
        self.assertTrue(np.isfinite(vals).all())
        self.assertTrue(np.all(np.diff(vals) > 0.0))
        # Exact identity log((P + sqrt(P^2 + 4s^2)) / 2) and positive error bound 0 <= T_s - log P <= s^2/P^2
        for p in grid[grid > 0]:
            t_p = float(signed_log(p, z_tot))
            arg = 0.5 * (p + np.sqrt(p * p + 4.0 * s * s))
            self.assertAlmostEqual(t_p, float(np.log(arg)), places=12)
            err = t_p - float(np.log(p))
            self.assertGreaterEqual(err, -1e-15)
            self.assertLessEqual(err, (s * s) / (p * p) + 1e-15)

    def test_uniform_debye_parity_and_coherence_psd(self):
        z, xyz, q, hops, bo = _synthetic_molecule()
        table = FormFactors()
        fk, f0 = table.atomic_form_factors(z, arm="living")
        dist = cdist(xyz, xyz)
        u_scr = per_atom_screened_energy(dist, q, hops)
        comp = weighted_debye_components(np.ones((len(z), len(z))), fk, f0, q, sinc_tensor(dist), u_scr)

        # Direct parity against legacy r3d_v1_physics Debye blocks (wk95_free) & adapter living
        fk_w, f0_w = table.atomic_form_factors(z, arm="wk95_free")
        comp_w = weighted_debye_components(np.ones((len(z), len(z))), fk_w, f0_w, q, sinc_tensor(dist), u_scr)
        leg = v1.compute_debye_blocks_v1(dist, z, q, topo_hops=hops, free_atom_h=True)
        self.assertLess(np.max(np.abs(comp_w["p_raw"] - leg["P_rho_raw"])), 1e-12)
        self.assertLess(np.max(np.abs(np.log(np.maximum(comp_w["p_raw"], 1e-12)) - leg["D1_log"])), 1e-12)
        self.assertLess(np.max(np.abs(comp_w["d2"] - leg["D2"])), 1e-12)
        self.assertFalse(leg["clipped_neg_P_rho"])
        ref_liv = debye_density(dist, fk, f0)
        self.assertLess(np.max(np.abs(comp["p_raw"] - ref_liv["P_rho_raw"])), 1e-12)

        # Full coherence matrix W = (J + G)/2 must be exact PSD with unit diagonal
        k0, _ = build_k0(z, dist, q, hops, bo, use_charge=True)
        live = evolve_molecule(k0, mode="live")
        w_live = coherence_matrix(live["G"])
        self.assertGreaterEqual(float(np.linalg.eigvalsh(w_live).min()), -1e-12)
        self.assertTrue(np.allclose(np.diag(w_live), 1.0))

    def test_e3_and_permutation_invariance_with_exact_ties(self):
        z, xyz, q, hops, bo = _symmetric_molecule()
        table = FormFactors()
        fk, f0 = table.atomic_form_factors(z, arm="living")
        dist = cdist(xyz, xyz)
        sinc_d = sinc_tensor(dist)
        u_scr = per_atom_screened_energy(dist, q, hops)

        def compute_blocks(z_i, xyz_i, q_i, hops_i, bo_i):
            fk_i, f0_i = table.atomic_form_factors(z_i, arm="living")
            d_i = cdist(xyz_i, xyz_i)
            s_i = sinc_tensor(d_i)
            u_i = per_atom_screened_energy(d_i, q_i, hops_i)
            k0_i, _ = build_k0(z_i, d_i, q_i, hops_i, bo_i, use_charge=True)
            yk0_i = build_k0_yukawa(z_i, d_i, q_i, hops_i, bo_i)
            live_i = evolve_molecule(k0_i, mode="live", track_capital=True)
            froz_i = evolve_molecule(k0_i, mode="frozen")
            ylive_i = evolve_molecule(yk0_i, mode="live", r_mol=YUKAWA_R_MOL, lam=YUKAWA_LAM,
                                      track_capital=True)
            w_live = coherence_matrix(live_i["G"])
            w_mean, m_val = mean_coherence_matrix(live_i["G"])
            w_fr, tie_frac = frozen_rank_weight_matrix(live_i["G"], froz_i["G"])
            w_y = coherence_matrix(ylive_i["G"])
            return {
                "live": weighted_debye_components(w_live, fk_i, f0_i, q_i, s_i, u_i)["safe"],
                "mean": weighted_debye_components(w_mean, fk_i, f0_i, q_i, s_i, u_i)["safe"],
                "frozrank": weighted_debye_components(w_fr, fk_i, f0_i, q_i, s_i, u_i)["safe"],
                "yukawa": weighted_debye_components(w_y, fk_i, f0_i, q_i, s_i, u_i)["safe"],
                "w_live": w_live,
                "w_mean": w_mean,
                "w_fr": w_fr,
                "tie_frac": tie_frac,
                "m_val": m_val,
                "dfs_y": np.diff(ylive_i["capital_trace"]),
            }

        base = compute_blocks(z, xyz, q, hops, bo)
        self.assertGreater(base["tie_frac"], 0.5, "Symmetric molecule must trigger frozen alignment ties")
        self.assertTrue(np.all(base["dfs_y"] >= -1e-12), "Yukawa free capital must be monotone")
        # Exact off-diagonal mean preservation for both mean-only and frozen-rank controls
        iu, ju = np.triu_indices(len(z), k=1)
        self.assertAlmostEqual(float(base["w_mean"][iu, ju].mean()),
                               float(base["w_live"][iu, ju].mean()), places=12)
        self.assertAlmostEqual(float(base["w_fr"][iu, ju].mean()),
                               float(base["w_live"][iu, ju].mean()), places=12)

        # Rigid E(3) transformation
        rot = np.array([[-1.0, 2.0, 2.0], [2.0, -1.0, 2.0], [2.0, 2.0, -1.0]]) / 3.0
        xyz_rot = xyz @ rot.T + np.array([-4.2, 1.7, 9.1])
        r_blk = compute_blocks(z, xyz_rot, q, hops, bo)
        for key in ("live", "mean", "frozrank", "yukawa"):
            self.assertLess(np.max(np.abs(base[key] - r_blk[key])), 1e-12)

        # Atom permutation under exact ties must preserve frozen-rank spectrum identically
        perm = np.array([5, 2, 1, 4, 0, 3])
        p_blk = compute_blocks(z[perm], xyz[perm], q[perm],
                               hops[np.ix_(perm, perm)], bo[np.ix_(perm, perm)])
        for key in ("live", "mean", "frozrank", "yukawa"):
            self.assertLess(np.max(np.abs(base[key] - p_blk[key])), 1e-12)
        self.assertLess(np.max(np.abs(p_blk["w_fr"] - base["w_fr"][np.ix_(perm, perm)])), 1e-12)

    def test_consensus_decomposition_and_residualizer_isolation(self):
        z, xyz, q, hops, bo = _synthetic_molecule()
        table = FormFactors()
        fk, f0 = table.atomic_form_factors(z, arm="living")
        dist = cdist(xyz, xyz)
        sinc_d = sinc_tensor(dist)
        k0, _ = build_k0(z, dist, q, hops, bo, use_charge=True)
        live = evolve_molecule(k0, mode="live")
        w_live = coherence_matrix(live["G"])
        w_mean, _ = mean_coherence_matrix(live["G"])
        # Exact consensus decomposition: uniform off-diagonal weights yield zero pair-covariance ratio
        diag_mean = pair_diagnostics(w_mean, w_mean, fk, q, sinc_d, dist)
        self.assertLess(diag_mean["cov_ratio_f"], 1e-12)
        self.assertLess(diag_mean["cov_ratio_q"], 1e-12)
        diag_live = pair_diagnostics(w_live, w_live, fk, q, sinc_d, dist)
        self.assertGreater(diag_live["cov_ratio_f"], 0.0)

        # Reference-only residualization isolation: mutating a held-out query cannot alter train or other queries
        rng = np.random.default_rng(2026)
        n = 50
        feats = {}
        for arm in ALL_ARMS:
            dim = 24 if arm.startswith("d1_") else 25 if arm.startswith("d2_") else 49
            feats[arm] = rng.standard_normal((n, dim))
        nuisance = rng.uniform(1.0, 50.0, size=(n, 9))
        tr = np.arange(0, 35)
        te = np.arange(35, 50)
        b1 = residualize_all(feats, nuisance, tr, te, seed=99)

        feats_mut = {k: v.copy() for k, v in feats.items()}
        for arm in ALL_ARMS:
            feats_mut[arm][35] += 100.0
        nuis_mut = nuisance.copy()
        nuis_mut[35] *= 5.0
        b2 = residualize_all(feats_mut, nuis_mut, tr, te, seed=99)
        for key in (*ALL_ARMS, "safe_sham"):
            self.assertLess(np.max(np.abs(b1[key][:35] - b2[key][:35])), 1e-13)
            self.assertLess(np.max(np.abs(b1[key][36:] - b2[key][36:])), 1e-13)

    def test_gate_decision_intersection_union_and_holm4(self):
        from .schur3d_summary import DECISIONS, GATE_A_COMPARATORS, GATE_B_COMPARATORS
        self.assertEqual(set(DECISIONS), {"A1", "A2", "B1", "B2"})
        self.assertEqual(len(GATE_A_COMPARATORS), 3)
        self.assertEqual(len(GATE_B_COMPARATORS), 8)
        # Intersection-union composite p = max_c p_c; Holm-4 adjusts across the 4 gates
        raw = {"A1": 0.005, "A2": 0.010, "B1": 0.020, "B2": 0.500}
        adj = holm_adjust(raw)
        self.assertAlmostEqual(adj["A1"], 0.020)
        self.assertAlmostEqual(adj["A2"], 0.030)
        self.assertAlmostEqual(adj["B1"], 0.040)
        self.assertAlmostEqual(adj["B2"], 0.500)
        # Strict subset weights sum to 1 and produce exact paired_stat without division by zero
        diff = np.full((3, 120), 0.15)
        strict_mask = np.zeros(120, dtype=bool)
        strict_mask[:60] = True
        wt = strict_mask.astype(float) / strict_mask.sum()
        idx_g = np.arange(120) // 2
        mult = np.random.default_rng(11).multinomial(60, np.full(60, 1.0 / 60.0), size=500).astype(float)
        flips = np.where(np.random.default_rng(12).integers(0, 2, size=(1000, 60)) == 1, 1.0, -1.0)
        st = paired_stat(diff, wt, idx_g, mult, flips)
        self.assertAlmostEqual(st["delta"], 0.15)
        self.assertGreater(st["interval"][0], 0.0)
        self.assertLess(st["p_1sided"], 0.02)


if __name__ == "__main__":
    unittest.main()
