"""Comprehensive unit & regression test suite for Experiment MS-5 (14 tests)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.multiscale_3d_dynamic_remesh import physics, run, score, worlds


class TestMS5DynamicRemesh(unittest.TestCase):
    def test_01_split_disjointness_and_rewire_collision_free(self) -> None:
        disj = worlds.verify_split_disjointness()
        self.assertEqual(disj["id_overlap"], 0)
        self.assertEqual(disj["seed_overlap"], 0)
        self.assertEqual(disj["rewire_collisions"], 0)
        self.assertEqual(disj["dev_count"], 32)
        self.assertEqual(disj["sealed_count"], 32)
        self.assertEqual(disj["rewire_tuple_total"], 32)
        self.assertEqual(disj["rewire_tuple_unique"], 32)
        self.assertEqual(disj["rewire_seed_unique"], 32)

    def test_02_locked_bundle_12_files_hash(self) -> None:
        sha, files = run.compute_pre_run_bundle_sha256()
        self.assertEqual(len(sha), 64)
        self.assertEqual(len(files), 12)

    def test_03_bessel_quadratic_bound_and_equilibrium(self) -> None:
        med = physics.LivingMedium3D(16, 6.5)
        self.assertAlmostEqual(float(physics.bessel_r1(med.k_eq)), 2.0 * med.k_eq / 6.5, places=12)
        for k in (0.01, 0.2, 1.0, med.k_eq, 6.0):
            self.assertLess(float(physics.log_i0(k)), 0.25 * (k ** 2))

    def test_04_return_d_pure_gauge_vs_flat_wilson_ball_agreement(self) -> None:
        L, fx, d0 = 16, 7, 1.84
        ax_w, ay_w, az_w = physics.build_flat_wilson_sheet_3d(L, fx, d0)
        hol_w = physics.plaquette_holonomies_3d(ax_w, ay_w, az_w)
        self.assertLessEqual(hol_w["max_abs_plaquette_holonomy"], 1e-15)
        self.assertAlmostEqual(hol_w["max_abs_wilson_x"], d0, places=14)
        for D in (1, 2, 4, 6, 8):
            ax_d, ay_d, az_d = physics.build_return_d_pure_gauge_3d(L, fx, D, d0)
            hol_d = physics.plaquette_holonomies_3d(ax_d, ay_d, az_d)
            self.assertLessEqual(hol_d["max_abs_plaquette_holonomy"], 1e-15)
            self.assertLessEqual(hol_d["max_abs_global_wilson"], 1e-14)
            # Symmetric ball of radius D - 1 around fx agrees identically!
            for off in range(-(D - 1), D):
                x = (fx + off) % L
                self.assertAlmostEqual(float(ax_d[x, 0, 0]), float(ax_w[x, 0, 0]), places=15)
            self.assertAlmostEqual(float(ax_d[(fx + D) % L, 0, 0]), -d0, places=15)

    def test_05_sub_lightcone_exact_zero_discrepancy_and_antipodal_incoming_force(self) -> None:
        L, fx, d0 = 16, 7, 1.84
        med = physics.LivingMedium3D(L, 6.5)
        rng = worlds.rng_stream_tuple("TEST_SUBCONE", 1)
        th0 = 0.02 * rng.standard_normal((L, L, L))
        th0[(fx + 1) % L, :, :] = th0[fx, :, :]
        v0 = np.zeros((L, L, L))
        kx0 = np.full((L, L, L), med.k_eq)
        kx0[fx, :, :] = 0.50 * med.k_eq
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        ax_w, ay_w, az_w = physics.build_flat_wilson_sheet_3d(L, fx, d0)
        ax_6, ay_6, az_6 = physics.build_return_d_pure_gauge_3d(L, fx, 6, d0)
        ax_8, ay_8, az_8 = physics.build_return_d_pure_gauge_3d(L, fx, 8, d0)
        acc_w = physics._initial_accel_3d(th0, kx0, ky0, kz0, ax_w, ay_w, az_w)
        acc_6 = physics._initial_accel_3d(th0, kx0, ky0, kz0, ax_6, ay_6, az_6)
        acc_8 = physics._initial_accel_3d(th0, kx0, ky0, kz0, ax_8, ay_8, az_8)
        # Strict-interior D=6: full symmetric radius 5 has exact 0.0 initial acceleration difference
        for off in range(-5, 6):
            self.assertLessEqual(float(np.max(np.abs(acc_6[(fx + off) % L] - acc_w[(fx + off) % L]))), 1e-15)
        # Antipodal D=8 (2D == L): radius 6 has exact 0.0 accel difference, while incoming endpoint fx - 7 feels an immediate jump!
        for off in range(-6, 7):
            self.assertLessEqual(float(np.max(np.abs(acc_8[(fx + off) % L] - acc_w[(fx + off) % L]))), 1e-15)
        self.assertGreater(float(np.max(np.abs(acc_8[(fx - 7) % L] - acc_w[(fx - 7) % L]))), 0.5)
        steps = tuple(range(1, 10))
        ow = physics.run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, 1.20, 0.65, 0.04, 9, ax_w, ay_w, az_w, (fx, 0, 0, L), steps)
        o6 = physics.run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, 1.20, 0.65, 0.04, 9, ax_6, ay_6, az_6, (fx, 0, 0, L), steps)
        for s in range(1, 6):
            self.assertLessEqual(abs(o6["patch_hist"][s] - ow["patch_hist"][s]), 1e-15)

    def test_06_gate1_spot_panel_10_theorems(self) -> None:
        spot = physics.run_gate1_spot_panel()
        self.assertLessEqual(spot["thm1_shadow_rel_err"], 1e-12)
        self.assertTrue(spot["thm1_1step_exceed_ok"])
        self.assertTrue(spot["thm2_rel_bound_ok"])
        self.assertLessEqual(spot["thm2_quarter_err"], 1e-15)
        self.assertTrue(spot["thm3_silence_ok"])
        self.assertTrue(spot["thm4_pigeonhole_ok"])
        self.assertLessEqual(spot["thm4_mom_err"], 1e-12)
        self.assertLessEqual(spot["thm4_ke_id_err"], 1e-12)
        self.assertTrue(spot["thm4_ke_pos_ok"])
        self.assertGreater(spot["thm5_bessel_min_margin"], 0.0)
        self.assertTrue(spot["thm5_horizon_imposs_ok"])
        self.assertTrue(spot["thm5_collapse_ok"])
        self.assertTrue(spot["thm6_window_ok"])
        self.assertLessEqual(spot["thm7_shrinking_cone_err"], 1e-15)
        self.assertLessEqual(spot["thm7_8_ball_err"], 1e-15)
        self.assertLessEqual(spot["thm8_wilson_err"], 1e-12)
        self.assertLessEqual(spot["thm9_dof_id_err"], 1e-15)
        self.assertTrue(spot["thm9_mono_ok"])
        self.assertLessEqual(spot["thm10_wall_err"], 1e-15)
        self.assertTrue(spot["thm10_bridge_ok"])

    def test_07_gate1_relative_hamiltonian_and_o_dt2(self) -> None:
        w = {"world_id": "test_ham", "subfamily": "hamiltonian_test", "split": "dev",
             "seed": 6600102, "r_eff": 16.0, "gamma": 0.0, "eta_k": 0.0, "dt_base": 0.010, "n_steps_base": 48}
        res = physics.run_gate1_ode_world(w)
        self.assertLessEqual(res["rel_ham_drift_dt4"], 1e-5)
        self.assertLessEqual(res["rel_bal_err_dt4"], 1e-5)
        self.assertGreaterEqual(res["bal_ratio_14"], 15.0)
        self.assertLessEqual(res["bal_ratio_14"], 17.0)
        self.assertGreaterEqual(res["rk2_ratio"], 0.20)
        self.assertLessEqual(res["rk2_ratio"], 0.30)
        self.assertEqual(res["restart_diff"], 0.0)

    def test_08_holm_and_sign_test_exact(self) -> None:
        self.assertAlmostEqual(score.exact_one_sided_sign_test(8, 0), 1.0 / 256.0, places=15)
        tests = [
            score.paired_sign_comparison("t1", [2.0] * 8, [1.0] * 8, True),
            score.paired_sign_comparison("t2", [3.0] * 8, [1.0] * 8, True),
        ]
        score.holm_adjust(tests)
        self.assertAlmostEqual(tests[0]["p_holm"], 2.0 / 256.0, places=15)
        self.assertAlmostEqual(tests[1]["p_holm"], 2.0 / 256.0, places=15)

    def test_09_gauge_spec_link_broadcast_and_pinned(self) -> None:
        spec = physics.GaugeSpec3D("thin_bubble_pure_gauge", 12, 10, 10, 4, 1.7)
        xs = np.arange(4)[:, None, None]
        ys = np.arange(4)[None, :, None]
        zs = np.arange(4)[None, None, :]
        ax = spec.link_a(16, 0, xs, ys, zs)
        self.assertEqual(ax.shape, (4, 4, 4))
        self.assertEqual(int(np.sum(physics.GaugeSpec3D("none").pinned_l1_mask(32))), 0)

    def test_10_coarse_l1_and_l2_living_clr(self) -> None:
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        th0 = np.zeros((L, L, L))
        v0 = np.zeros((L, L, L))
        kx0 = np.full((L, L, L), med.k_eq)
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        spec = physics.GaugeSpec3D("open_membrane_fault", 4, 4, 4, 4, 1.8)
        st = physics._build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, spec, 0.12, pin_gauge=True)
        st["alpha_l1"][:] = 0.85
        st["alpha_l2"][:] = 0.85
        self.assertTrue(np.any(st["state_l1"] == 1))
        self.assertTrue(np.any(st["state_l1"] == 2))
        physics._compute_octree_forces_and_clr(st, med, eta_k=2.0, dt=0.04, do_clr=True)
        m1 = st["state_l1"] == 1
        m2 = (st["state_l1"].reshape(st["n2"], 4, st["n2"], 4, st["n2"], 4) == 2).all(axis=(1, 3, 5))
        self.assertTrue(np.all(st["alpha_l1"][m1] > 0.85))
        self.assertTrue(np.all(st["alpha_l2"][m2] > 0.85))

    def test_11_deterministic_npz_zero_nan(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.npz"
            run._write_deterministic_npz(p, {"a": np.zeros((4, 4)), "b": np.ones((2, 2))})
            h1 = run.sha256_file(p)
            run._write_deterministic_npz(p, {"b": np.ones((2, 2)), "a": np.zeros((4, 4))})
            h2 = run.sha256_file(p)
            self.assertEqual(h1, h2)

    def test_12_deferred_4way_remesh_exact_reflection_symmetry(self) -> None:
        """Verify exact x-reflection symmetry across live L2->L1, L1->L0, L0->L1, AND hysteresis L1->L2 transitions!"""
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        c_wave = math.sqrt(med.j_eq)
        xs = np.arange(L, dtype=np.float64)[:, None, None]
        ys = np.arange(L, dtype=np.float64)[None, :, None]
        zs = np.arange(L, dtype=np.float64)[None, None, :]
        dx = ((xs - 9.0 + L / 2.0) % L) - L / 2.0
        dy = ((ys - 8.0 + L / 2.0) % L) - L / 2.0
        dz = ((zs - 8.0 + L / 2.0) % L) - L / 2.0
        env = np.exp(-0.5 * ((dx / 2.6) ** 2 + (dy / 4.4) ** 2 + (dz / 4.4) ** 2))
        th0 = 2.10 * env
        v0 = c_wave * (dx / (2.6 ** 2)) * th0
        kx0 = np.full((L, L, L), med.k_eq)
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        spec = physics.GaugeSpec3D("none")

        out_a = physics.run_sparse_3level_dynamic_3d(
            th0, v0, kx0, ky0, kz0, med, spec, 0.35, 1.0, 0.04, 320,
            do_adapt=True, pin_gauge=False, init_grad_split=0.16,
            grad_split_l2=0.12, grad_merge_l2=0.04, grad_split_l1=0.05, grad_merge_l1=0.02,
        )
        # Confirm ALL 4 transition types actually fired during the symmetry test!
        self.assertGreaterEqual(out_a["splits_l2_l1"], 1)
        self.assertGreaterEqual(out_a["splits_l1_l0"], 10)
        self.assertGreaterEqual(out_a["merges_l0_l1"], 20)
        self.assertGreaterEqual(out_a["merges_l1_l2"], 1)
        self.assertEqual(out_a["l0_ledger_err"], 0)
        self.assertEqual(out_a["l2_ledger_err"], 0)

        # Exact x-reflection: x -> L - 1 - x, theta -> -theta, v -> -v, kx -> roll(kx[::-1], -1, axis=0)
        out_r = physics.run_sparse_3level_dynamic_3d(
            -th0[::-1, :, :].copy(), -v0[::-1, :, :].copy(),
            np.roll(kx0[::-1, :, :], -1, axis=0).copy(), ky0[::-1, :, :].copy(), kz0[::-1, :, :].copy(),
            med, spec, 0.35, 1.0, 0.04, 320,
            do_adapt=True, pin_gauge=False, init_grad_split=0.16,
            grad_split_l2=0.12, grad_merge_l2=0.04, grad_split_l1=0.05, grad_merge_l1=0.02,
        )
        self.assertTrue(np.array_equal(out_a["final_state_l1"][::-1, :, :], out_r["final_state_l1"]))
        self.assertEqual(out_a["splits_l2_l1"], out_r["splits_l2_l1"])
        self.assertEqual(out_a["splits_l1_l0"], out_r["splits_l1_l0"])
        self.assertEqual(out_a["merges_l0_l1"], out_r["merges_l0_l1"])
        self.assertEqual(out_a["merges_l1_l2"], out_r["merges_l1_l2"])
        self.assertLessEqual(float(np.max(np.abs(-out_a["th"][::-1, :, :] - out_r["th"]))), 1e-13)
        self.assertLessEqual(float(np.max(np.abs(-out_a["v"][::-1, :, :] - out_r["v"]))), 1e-13)
        self.assertLessEqual(float(np.max(np.abs(np.roll(out_a["kx"][::-1, :, :], -1, axis=0) - out_r["kx"]))), 1e-13)

    def test_13_mixed_interface_coupled_midpoint_rk2_l1_and_l2(self) -> None:
        """Verify true O(dt^2) coupled midpoint RK2 across BOTH active L0 <-> L1 and L0 <-> L2 mixed faces."""
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        rng = worlds.rng_stream_tuple("TEST_RK2_MIX_MS5", 1)
        fx, fy0, fz0, fs, d0 = 13, 4, 4, 4, 1.85
        th0 = 0.25 * rng.standard_normal((L, L, L))
        v0 = np.zeros((L, L, L))
        kx0 = np.full((L, L, L), med.k_eq)
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        spec = physics.GaugeSpec3D("thin_bubble_pure_gauge", fx, fy0, fz0, fs, d0)

        def _make_state() -> dict:
            st = physics._build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, spec, 0.12, pin_gauge=True)
            lvls = {cn for _, _, _, cn in st["faces"]["l0_c"]} | {c0 for _, _, c0, _ in st["faces"]["c_l0"]}
            self.assertEqual(lvls, {1, 2})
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

        def _vec(st: dict) -> np.ndarray:
            vals = []
            for _, a_key, _, _ in st["faces"]["l0_c"]:
                p = st["patches"][a_key]
                vals.extend([p["kx"][3].ravel(), p["ky"][:, 3, :].ravel(), p["kz"][:, :, 3].ravel()])
            for _, _, _, nb in st["faces"]["c_l0"]:
                p = st["patches"][nb]
                vals.extend([p["kx_lo"].ravel(), p["ky_lo"].ravel(), p["kz_lo"].ravel()])
            vals.extend([st["alpha_l1"].ravel(), st["alpha_l2"].ravel()])
            return np.concatenate(vals)

        vecs = []
        for n_sub in (4, 8, 16):
            st = _make_state()
            dt = 0.16 / float(n_sub)
            for _ in range(n_sub):
                physics._compute_octree_forces_and_clr(st, med, eta_k=2.5, dt=dt, do_clr=True)
            vecs.append(_vec(st))
        e12 = float(np.linalg.norm(vecs[0] - vecs[1]))
        e24 = float(np.linalg.norm(vecs[1] - vecs[2]))
        ratio = e24 / max(e12, 1e-15)
        self.assertGreater(e12, 1e-5)
        self.assertGreaterEqual(ratio, 0.23)
        self.assertLessEqual(ratio, 0.27)

    def test_14_merge_momentum_conservation_and_hysteresis_no_bounce(self) -> None:
        """Verify zero same-call L2<->L1 bounce, exact ledger reconciliation, & exact merge momentum/KE laws."""
        L = 32
        med = physics.LivingMedium3D(L, 6.5)
        c_wave = math.sqrt(med.j_eq)
        xs = np.arange(L, dtype=np.float64)[:, None, None]
        ys = np.arange(L, dtype=np.float64)[None, :, None]
        zs = np.arange(L, dtype=np.float64)[None, None, :]
        dx = ((xs - 9.0 + L / 2.0) % L) - L / 2.0
        dy = ((ys - 8.0 + L / 2.0) % L) - L / 2.0
        dz = ((zs - 8.0 + L / 2.0) % L) - L / 2.0
        env = np.exp(-0.5 * ((dx / 2.6) ** 2 + (dy / 4.4) ** 2 + (dz / 4.4) ** 2))
        th0 = 2.10 * env
        v0 = c_wave * (dx / (2.6 ** 2)) * th0
        kx0 = np.full((L, L, L), med.k_eq)
        ky0 = np.full((L, L, L), med.k_eq)
        kz0 = np.full((L, L, L), med.k_eq)
        out = physics.run_sparse_3level_dynamic_3d(
            th0, v0, kx0, ky0, kz0, med, physics.GaugeSpec3D("none"), 0.35, 1.0, 0.04, 480,
            do_adapt=True, pin_gauge=False, init_grad_split=0.16,
            grad_split_l2=0.12, grad_merge_l2=0.04, grad_split_l1=0.05, grad_merge_l1=0.02,
        )
        self.assertEqual(out["l0_ledger_err"], 0)
        self.assertEqual(out["l2_ledger_err"], 0)
        # Hysteresis eliminates L2<->L1 chattering (expect <= 10 super-cube splits, not 40!)
        self.assertLessEqual(out["splits_l2_l1"], 10)
        self.assertGreaterEqual(out["splits_l2_l1"], 1)
        self.assertLessEqual(out["max_merge_mom_err"], 1e-13)
        self.assertLessEqual(out["max_merge_ke_id_err"], 1e-13)
        self.assertLessEqual(out["max_merge_delta_ke"], 1e-13)
        self.assertGreater(out["total_merge_ke_dissipated"], 0.0)


if __name__ == "__main__":
    unittest.main()
