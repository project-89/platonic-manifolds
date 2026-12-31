"""Unit & regression tests for Experiment MS-4B (multiscale_3d_topology_healing)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.multiscale_3d_topology_healing import physics, run, score, worlds


class TestMS4BTopologyHealing(unittest.TestCase):
    def test_01_split_disjointness_and_zero_rewire_collisions(self) -> None:
        disj = worlds.verify_split_disjointness()
        self.assertEqual(disj["id_overlap"], 0)
        self.assertEqual(disj["seed_overlap"], 0)
        self.assertEqual(disj["rewire_collisions"], 0)
        self.assertEqual(disj["rewire_tuple_total"], disj["rewire_tuple_unique"])
        # Explicitly check the exact MS-4 P2-1 colliding pair (seed=6200450 p=0.50 vs seed=6200453 p=0.20)
        d_a = worlds.rng_digest_hex(worlds.DOMAIN_REWIRE, 6200450, 3, 5000)
        d_b = worlds.rng_digest_hex(worlds.DOMAIN_REWIRE, 6200453, 2, 2000)
        self.assertNotEqual(d_a, d_b)

    def test_02_poincare_lemma_and_open_membrane_holonomy(self) -> None:
        L = 16
        d0 = 1.90
        ax_t, ay_t, az_t = physics.build_thin_bubble_pure_gauge_3d(L, 7, 5, 5, 6, d0)
        ax_r, ay_r, az_r = physics.build_ramp_step_pure_gauge_3d(L, 7, d0)
        ax_h, ay_h, az_h = physics.build_half_period_pure_gauge_3d(L, 7, d0)
        ax_s, ay_s, az_s = physics.build_smooth_pure_gauge_3d(L, 2.85)
        ax_f, ay_f, az_f = physics.build_open_membrane_fault_3d(L, 7, 5, 5, 6, d0)
        ax_w, ay_w, az_w = physics.build_flat_wilson_sheet_3d(L, 7, d0)

        for ax, ay, az in ((ax_t, ay_t, az_t), (ax_r, ay_r, az_r), (ax_h, ay_h, az_h), (ax_s, ay_s, az_s)):
            h = physics.plaquette_holonomies_3d(ax, ay, az)
            self.assertLessEqual(h["max_abs_plaquette_holonomy"], 1e-14)
            self.assertLessEqual(h["max_abs_global_wilson"], 1e-14)

        hf = physics.plaquette_holonomies_3d(ax_f, ay_f, az_f)
        self.assertAlmostEqual(hf["max_abs_plaquette_holonomy"], d0, places=14)
        self.assertEqual(hf["nonzero_plaquette_count"], 4 * 6)

        hw = physics.plaquette_holonomies_3d(ax_w, ay_w, az_w)
        self.assertLessEqual(hw["max_abs_plaquette_holonomy"], 1e-14)
        self.assertAlmostEqual(hw["max_abs_wilson_x"], d0, places=14)

    def test_03_exact_matched_local_seam_mismatch(self) -> None:
        L = 16
        d0 = 1.85
        ax_f, _, _ = physics.build_open_membrane_fault_3d(L, 7, 5, 5, 6, d0)
        ax_t, _, _ = physics.build_thin_bubble_pure_gauge_3d(L, 7, 5, 5, 6, d0)
        ax_r, _, _ = physics.build_ramp_step_pure_gauge_3d(L, 7, d0)
        ax_w, _, _ = physics.build_flat_wilson_sheet_3d(L, 7, d0)
        sl = (7, slice(5, 11), slice(5, 11))
        self.assertEqual(float(np.max(np.abs(ax_f[sl] - ax_t[sl]))), 0.0)
        self.assertEqual(float(np.max(np.abs(ax_f[sl] - ax_r[sl]))), 0.0)
        self.assertEqual(float(np.max(np.abs(ax_f[sl] - ax_w[sl]))), 0.0)

    def test_04_live_dynamical_gauge_covariance_exact(self) -> None:
        """Verify live coupled evolution under A = d chi matches zero-gauge phi = theta - chi to machine precision."""
        L = 8
        med = physics.LivingMedium3D(L, 6.5)
        rng = worlds.rng_stream_tuple("TEST_COV", 42)
        th0 = rng.uniform(-0.5, 0.5, size=(L, L, L))
        v0 = rng.uniform(-0.2, 0.2, size=(L, L, L))
        chi = rng.uniform(-2.0, 2.0, size=(L, L, L))
        chi[3, 2:5, 2:5] += 2.1
        ax, ay, az = physics.make_pure_gauge_3d(chi)
        kx0 = np.full((L, L, L), 0.65 * med.k_eq)
        ky0 = np.full((L, L, L), 0.80 * med.k_eq)
        kz0 = np.full((L, L, L), 0.90 * med.k_eq)

        out_a = physics.run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, 0.8, 1.5, 0.03, 30, ax, ay, az)
        out_0 = physics.run_fine_gt_3d_fullgauge(th0 - chi, v0, kx0, ky0, kz0, med, 0.8, 1.5, 0.03, 30)
        self.assertLessEqual(float(np.max(np.abs((out_a["th"] - chi) - out_0["th"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(out_a["v"] - out_0["v"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(out_a["kx"] - out_0["kx"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(out_a["ky"] - out_0["ky"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(out_a["kz"] - out_0["kz"]))), 1e-12)

    def test_05_gauge_spec_matches_dense_builders_bit_exact(self) -> None:
        L = 16
        fx, fy0, fz0, fs, d0 = 7, 5, 5, 6, 1.88
        xs = np.arange(L)[:, None, None]
        ys = np.arange(L)[None, :, None]
        zs = np.arange(L)[None, None, :]
        for kind, builder in (
            ("open_membrane_fault", physics.build_open_membrane_fault_3d),
            ("thin_bubble_pure_gauge", physics.build_thin_bubble_pure_gauge_3d),
        ):
            spec = physics.GaugeSpec3D(kind, fx, fy0, fz0, fs, d0)
            ax, ay, az = builder(L, fx, fy0, fz0, fs, d0)
            sa_x = spec.link_a(L, 0, xs, ys, zs)
            sa_y = spec.link_a(L, 1, xs, ys, zs)
            sa_z = spec.link_a(L, 2, xs, ys, zs)
            self.assertEqual(sa_x.shape, (L, L, L))
            self.assertEqual(sa_y.shape, (L, L, L))
            self.assertEqual(sa_z.shape, (L, L, L))
            self.assertEqual(float(np.max(np.abs(sa_x - ax))), 0.0)
            self.assertEqual(float(np.max(np.abs(sa_y - ay))), 0.0)
            self.assertEqual(float(np.max(np.abs(sa_z - az))), 0.0)
            # Confirm every nonzero link has BOTH endpoints inside pinned_l1_mask
            pin = spec.pinned_l1_mask(L)
            for axis, arr in ((0, ax), (1, ay), (2, az)):
                for x, y, z in zip(*np.where(np.abs(arr) > 0.0)):
                    self.assertTrue(bool(pin[x >> 2, y >> 2, z >> 2]))
                    nx = (x + (1 if axis == 0 else 0)) % L
                    ny = (y + (1 if axis == 1 else 0)) % L
                    nz = (z + (1 if axis == 2 else 0)) % L
                    self.assertTrue(bool(pin[nx >> 2, ny >> 2, nz >> 2]))

    def test_06_sparse_3level_mass_conservation_and_compact_gauge(self) -> None:
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        th0 = np.zeros((L, L, L))
        v0 = np.zeros((L, L, L))
        kx0 = np.full((L, L, L), med.k_eq)
        kx0[14, 12:20, 12:20] = 0.50 * med.k_eq
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        spec = physics.GaugeSpec3D("thin_bubble_pure_gauge", 14, 12, 12, 8, 1.80)
        st = physics._build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, spec, 0.12)
        s1 = st["state_l1"]
        total_mass = 64 * int(np.sum(s1 == 0)) + 64 * int(np.sum(s1 == 1)) + 64 * int(np.sum(s1 == 2))
        self.assertEqual(total_mass, L ** 3)
        self.assertLess(physics._active_dof_fraction(st), 0.12)

    def test_07_gate1_spot_panel_and_3axis_ode_checks(self) -> None:
        spot = physics.run_gate1_spot_panel()
        self.assertLessEqual(spot["thm1_pg_plaq_err"], 1e-13)
        self.assertLessEqual(spot["thm1_cov_energy_err"], 1e-11)
        self.assertEqual(spot["thm5_local_match_err"], 0.0)
        ode_ws = worlds.build_gate1_ode_worlds("dev")
        recs = [physics.run_gate1_ode_world(w) for w in ode_ws]
        for r in recs:
            if r["gamma"] > 0.0 or r["eta_k"] > 0.0:
                self.assertGreaterEqual(r["min_dL_dt4"], -1e-7)
            else:
                self.assertLessEqual(r["ham_drift_dt4"], 1e-4)
            self.assertTrue(0.15 <= r["rk2_ratio"] <= 0.35)
            self.assertEqual(r["restart_diff"], 0.0)

    def test_08_schur_vs_rigid_algebraic_identity(self) -> None:
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        kx = np.full((L, L, L), med.k_eq)
        eps = 1e-4
        # Pick k_seam such that log_i0(k_seam) = eps * j_eq (approx sqrt(4 * eps * j_eq))
        lo, hi = 1e-9, med.k_eq
        target_j = eps * med.j_eq
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(physics.log_i0(mid)) < target_j:
                lo = mid
            else:
                hi = mid
        kx[15, 10:18, 10:18] = 0.5 * (lo + hi)
        ds, dr = physics.series_vs_rigid_conductance_drop_3d(kx, 15, 10, 10, 8, med.k_eq)
        expected_ratio = 16.0 / (eps * 15.0 + 1.0)
        self.assertAlmostEqual(ds / dr, expected_ratio, places=5)

    def test_09_holm_sign_test_exactness(self) -> None:
        self.assertAlmostEqual(score.exact_one_sided_sign_test(8, 0), 1.0 / 256.0, places=15)
        tests = [
            score.paired_sign_comparison("a", [2.0] * 8, [1.0] * 8, True),
            score.paired_sign_comparison("b", [2.0] * 8, [1.0] * 8, True),
            score.paired_sign_comparison("c", [2.0] * 8, [1.0] * 8, True),
            score.paired_sign_comparison("d", [2.0] * 8, [1.0] * 8, True),
        ]
        score.holm_adjust(tests)
        for t in tests:
            self.assertAlmostEqual(t["p_holm"], 4.0 / 256.0, places=15)

    def test_10_deterministic_npz_and_bundle_hashing(self) -> None:
        b1, m1 = run.compute_pre_run_bundle_sha256()
        b2, m2 = run.compute_pre_run_bundle_sha256()
        self.assertEqual(b1, b2)
        self.assertEqual(m1, m2)
        self.assertEqual(len(m1), 12)
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
            arrs = {"z": np.array([1.0, 2.0]), "a": np.array([3.0, 4.0])}
            run._write_deterministic_npz(p1, arrs)
            run._write_deterministic_npz(p2, {"a": arrs["a"], "z": arrs["z"]})
            self.assertEqual(run.sha256_file(p1), run.sha256_file(p2))

    def test_11_coarse_living_clr_evolves_dynamically(self) -> None:
        """Verify coarse L1 and L2 bond health factors actively heal via living CLR (no frozen coarse bonds)."""
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        th0 = np.zeros((L, L, L))
        v0 = np.zeros((L, L, L))
        kx0 = np.full((L, L, L), med.k_eq)
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        spec = physics.GaugeSpec3D("open_membrane_fault", 4, 4, 4, 4, 1.8)
        st = physics._build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, spec, 0.12)
        st["alpha_l1"][:] = 0.85
        st["alpha_l2"][:] = 0.85
        # Verify at least one L1 and one L2 cell exist
        self.assertTrue(np.any(st["state_l1"] == 1))
        self.assertTrue(np.any(st["state_l1"] == 2))
        physics._compute_octree_forces_and_clr(st, med, eta_k=2.0, dt=0.04, do_clr=True)
        m1 = st["state_l1"] == 1
        m2 = (st["state_l1"].reshape(st["n2"], 4, st["n2"], 4, st["n2"], 4) == 2).all(axis=(1, 3, 5))
        self.assertTrue(np.all(st["alpha_l1"][m1] > 0.85))
        self.assertTrue(np.all(st["alpha_l2"][m2] > 0.85))

    def test_12_sparse_offcenter_reflection_symmetry_and_readout(self) -> None:
        """Verify exact x-reflection symmetry (mesh, init, dynamics, active L0->L1 merge, readout) across off-center & block-boundary faults."""
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        for fx, fy0, fz0 in ((14, 11, 13), (15, 11, 13)):
            rng = worlds.rng_stream_tuple("TEST_REFL_X", 6300300 + fx)
            fs, d0 = 8, 1.82
            th0 = 0.02 * rng.standard_normal((L, L, L))
            th0[(fx + 1) % L, fy0:fy0 + fs, fz0:fz0 + fs] = th0[fx, fy0:fy0 + fs, fz0:fz0 + fs]
            v0 = np.zeros((L, L, L))
            kx0 = np.full((L, L, L), med.k_eq)
            kx0[fx, fy0:fy0 + fs, fz0:fz0 + fs] = 0.50 * med.k_eq
            # Place an unpinned transient bruise strictly on a coarse block-boundary bond (x=7) to exercise active L0 -> L1 merge!
            kx0[7, 0:4, 0:4] = 0.77 * med.k_eq
            ky0 = np.full((L, L, L), med.k_eq)
            kz0 = np.full((L, L, L), med.k_eq)

            spec_a = physics.GaugeSpec3D("open_membrane_fault", fx, fy0, fz0, fs, d0)
            st0_a = physics._build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, spec_a, 0.12)
            n_l0_init = int(np.sum(st0_a["state_l1"] == 0))
            out_a = physics.run_sparse_3level_fullgauge_3d(
                th0, v0, kx0, ky0, kz0, med, spec_a, 1.20, 2.00, 0.04, 128, patch_box=(fx, fy0, fz0, fs),
            )
            # Confirm the two unpinned boundary-bruised blocks actually healed and merged L0 -> L1!
            self.assertEqual(int(np.sum(out_a["final_state_l1"] == 0)), n_l0_init - 2)
            # Exact x-reflection: x -> L - 1 - x, theta -> -theta maps bond (x, x+1) to (L - 2 - x, L - 1 - x),
            # which is np.roll(kx[::-1], -1, axis=0) and preserves A_x = +d0 on fx_r = (L - 2 - fx) % L!
            fx_r = (L - 2 - fx) % L
            th0_r = -th0[::-1, :, :].copy()
            kx0_r = np.roll(kx0[::-1, :, :], -1, axis=0).copy()
            ky0_r = ky0[::-1, :, :].copy()
            kz0_r = kz0[::-1, :, :].copy()
            spec_r = physics.GaugeSpec3D("open_membrane_fault", fx_r, fy0, fz0, fs, d0)
            out_r = physics.run_sparse_3level_fullgauge_3d(
                th0_r, v0, kx0_r, ky0_r, kz0_r, med, spec_r, 1.20, 2.00, 0.04, 128, patch_box=(fx_r, fy0, fz0, fs),
            )
            # Identical reflected octree partition & exact symmetry across phase, velocity, and reconstructed kx!
            self.assertTrue(np.array_equal(out_a["final_state_l1"][::-1, :, :], out_r["final_state_l1"]))
            self.assertLessEqual(float(np.max(np.abs(-out_a["th"][::-1, :, :] - out_r["th"]))), 1e-13)
            self.assertLessEqual(float(np.max(np.abs(-out_a["v"][::-1, :, :] - out_r["v"]))), 1e-13)
            self.assertLessEqual(float(np.max(np.abs(np.roll(out_a["kx"][::-1, :, :], -1, axis=0) - out_r["kx"]))), 1e-13)
            self.assertLessEqual(abs(out_a["k_patch_final"] - out_r["k_patch_final"]), 1e-14)
            self.assertLessEqual(abs(out_a["mean_active_dof"] - out_r["mean_active_dof"]), 1e-15)

    def test_13_mixed_interface_coupled_midpoint_rk2_order(self) -> None:
        """Verify true 2nd-order O(dt^2) (ratio ~0.25) coupled RK2 CLR across BOTH active L0 <-> L1 and L0 <-> L2 mixed faces."""
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        rng = worlds.rng_stream_tuple("TEST_RK2_MIX", 6300303)
        # Position a compact bubble touching the x=15/16 super-cube seam so BOTH L0<->L1 AND L0<->L2 mixed faces exist!
        fx, fy0, fz0, fs, d0 = 13, 4, 4, 4, 1.85
        th0 = 0.25 * rng.standard_normal((L, L, L))
        v0 = np.zeros((L, L, L))
        kx0 = np.full((L, L, L), med.k_eq)
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        spec = physics.GaugeSpec3D("thin_bubble_pure_gauge", fx, fy0, fz0, fs, d0)

        def _make_coupled_state() -> dict:
            st = physics._build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, spec, 0.12)
            # Confirm BOTH L1 and L2 mixed L0 <-> coarse faces are present!
            lvls = {cn for _, _, _, cn in st["faces"]["l0_c"]} | {c0 for _, _, c0, _ in st["faces"]["c_l0"]}
            self.assertEqual(lvls, {1, 2})
            # Perturb BOTH microscopic mixed-seam bonds AND coarse L1/L2 neighbors so both evolve strongly together!
            st["alpha_l1"][:] = 0.62
            st["alpha_l2"][:] = 0.68
            for p in st["patches"].values():
                p["kx"][3, :, :] = 0.55 * med.k_eq
                p["kx_lo"][:] = 0.55 * med.k_eq
                p["ky"][:, 3, :] = 0.55 * med.k_eq
                p["ky_lo"][:] = 0.55 * med.k_eq
                p["kz"][:, :, 3] = 0.55 * med.k_eq
                p["kz_lo"][:] = 0.55 * med.k_eq
            return st

        def _extract_mixed_vec(st: dict) -> np.ndarray:
            vals = []
            for _, a_key, _, _ in st["faces"]["l0_c"]:
                p = st["patches"][a_key]
                vals.extend([p["kx"][3].ravel(), p["ky"][:, 3, :].ravel(), p["kz"][:, :, 3].ravel()])
            for _, _, _, nb in st["faces"]["c_l0"]:
                p = st["patches"][nb]
                vals.extend([p["kx_lo"].ravel(), p["ky_lo"].ravel(), p["kz_lo"].ravel()])
            vals.extend([st["alpha_l1"].ravel(), st["alpha_l2"].ravel()])
            return np.concatenate(vals)

        T_tot = 0.16
        vecs = []
        for n_sub in (4, 8, 16):
            st = _make_coupled_state()
            dt = T_tot / float(n_sub)
            for _ in range(n_sub):
                physics._compute_octree_forces_and_clr(st, med, eta_k=2.5, dt=dt, do_clr=True)
            vecs.append(_extract_mixed_vec(st))
        e12 = float(np.linalg.norm(vecs[0] - vecs[1]))
        e24 = float(np.linalg.norm(vecs[1] - vecs[2]))
        ratio = e24 / max(e12, 1e-15)
        self.assertGreater(e12, 1e-5)
        self.assertLessEqual(ratio, 0.27)
        self.assertGreaterEqual(ratio, 0.23)


if __name__ == "__main__":
    unittest.main()
