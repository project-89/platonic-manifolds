"""Comprehensive live unit & regression test suite for Experiment MS-6 (12 tests)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tracemalloc
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.multiscale_3d_dynamic_remesh.physics import (
    GaugeSpec3D,
    LivingMedium3D,
    run_fine_gt_3d_fullgauge,
    run_sparse_3level_dynamic_3d,
    wrap_angle,
)
from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.physics import (
    analytic_packed_bytes,
    build_dense_packet_init,
    build_equal_work_corridor_state,
    build_equal_work_halo_state,
    build_soa_analytic_packets,
    dense_state_bytes,
    expand_soa_to_dense,
    recursive_nbytes,
    run_dense_fsal,
    run_gate1_spot_panel,
    run_soa_fsal,
    soa_forces_or_clr,
)
from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.run import (
    LOCKED_BUNDLE_FILES,
    compute_bundle_manifest,
)
from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.score import (
    exact_onesided_sign_p,
    holm_adjust,
)
from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.worlds import (
    build_all_worlds,
    verify_split_disjointness,
)


class TestMS6EqualWorkScaling(unittest.TestCase):
    def test_01_split_disjointness_schedule_only(self) -> None:
        d = verify_split_disjointness()
        self.assertEqual(d["dev_count"], 28)
        self.assertEqual(d["sealed_count"], 28)
        self.assertEqual(d["id_overlap"], 0)
        self.assertEqual(d["seed_overlap"], 0)
        dev_w = build_all_worlds("dev")
        self.assertEqual(len(dev_w), 28)

    def test_02_locked_bundle_12_files(self) -> None:
        self.assertEqual(len(LOCKED_BUNDLE_FILES), 12)
        agg, files = compute_bundle_manifest()
        self.assertEqual(len(agg), 64)
        self.assertEqual(len(files), 12)
        for rel, h in files.items():
            self.assertEqual(len(h), 64, rel)

    def test_03_zero_l3_analytic_init_matches_dense_init(self) -> None:
        L = 32
        med = LivingMedium3D(L, 12.0)
        pkts = [{"x0": 9.3, "y0": 15.7, "z0": 16.2, "sigma_x": 2.5, "sigma_yz": 4.1, "amp": 2.0, "dir_sign": 1.0}]
        th0, v0, kx0, ky0, kz0 = build_dense_packet_init(L, pkts, med)
        st = build_soa_analytic_packets(L, pkts, med, init_grad_split=0.16)
        # Exact coarse averages match dense reshape means to ~1e-15!
        self.assertLessEqual(float(np.max(np.abs(st["th_l1"] - th0.reshape(8, 4, 8, 4, 8, 4).mean((1, 3, 5))))), 1e-14)
        self.assertLessEqual(float(np.max(np.abs(st["v_l1"] - v0.reshape(8, 4, 8, 4, 8, 4).mean((1, 3, 5))))), 1e-14)
        self.assertLessEqual(float(np.max(np.abs(st["th_l2"] - th0.reshape(2, 16, 2, 16, 2, 16).mean((1, 3, 5))))), 1e-14)
        self.assertLessEqual(float(np.max(np.abs(st["v_l2"] - v0.reshape(2, 16, 2, 16, 2, 16).mean((1, 3, 5))))), 1e-14)
        for i, (bx, by, bz) in enumerate(st["slot_coords"]):
            x0, y0, z0 = 4 * int(bx), 4 * int(by), 4 * int(bz)
            self.assertEqual(float(np.max(np.abs(st["th_p"][i] - th0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4]))), 0.0)

    def test_04_single_byte_persistent_memory_identity(self) -> None:
        """Verify Lean 4 Theorem 4 `analytic_packed_bytes(st) == recursive_nbytes(st)` to 0 bytes across live remeshing."""
        L = 32
        med = LivingMedium3D(L, 12.0)
        pkts = [{"x0": 8.5, "y0": 16.0, "z0": 16.0, "sigma_x": 2.5, "sigma_yz": 4.2, "amp": 2.05, "dir_sign": 1.0}]
        st = build_soa_analytic_packets(L, pkts, med, init_grad_split=0.16)
        self.assertEqual(analytic_packed_bytes(st), recursive_nbytes(st))
        res = run_soa_fsal(st, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=160, adapt_every=8, audit_bytes=True)
        self.assertEqual(res["max_byte_audit_err"], 0)
        self.assertEqual(analytic_packed_bytes(st), recursive_nbytes(st))
        self.assertGreater(res["splits_l1_l0"], 0)
        self.assertGreater(res["merges_l0_l1"], 0)

    def test_05_fsal_dense_exact_invariance(self) -> None:
        L = 16
        med = LivingMedium3D(L, 12.0)
        pkts = [{"x0": 5.0, "y0": 8.0, "z0": 8.0, "sigma_x": 2.2, "sigma_yz": 3.4, "amp": 1.8, "dir_sign": 1.0}]
        th0, v0, kx0, ky0, kz0 = build_dense_packet_init(L, pkts, med)
        r_ref = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma=0.45, eta_k=0.80, dt=0.04, n_steps=60)
        r_fsal = run_dense_fsal(th0.copy(), v0.copy(), kx0.copy(), ky0.copy(), kz0.copy(), med, gamma=0.45, eta_k=0.80, dt=0.04, n_steps=60, copy_inputs=False)
        self.assertLessEqual(float(np.max(np.abs(r_ref["th"] - r_fsal["th"]))), 1e-14)
        self.assertLessEqual(float(np.max(np.abs(r_ref["kx"] - r_fsal["kx"]))), 1e-14)

    def test_06_soa_matches_ms5_dict_octree_across_live_remesh(self) -> None:
        L = 32
        med = LivingMedium3D(L, 12.0)
        pkts = [{"x0": 8.5, "y0": 16.0, "z0": 16.0, "sigma_x": 2.5, "sigma_yz": 4.2, "amp": 2.0, "dir_sign": 1.0}]
        th0, v0, kx0, ky0, kz0 = build_dense_packet_init(L, pkts, med)
        ref = run_sparse_3level_dynamic_3d(
            th0, v0, kx0, ky0, kz0, med, GaugeSpec3D("none"),
            gamma=0.45, eta_k=0.80, dt=0.04, n_steps=96, do_adapt=True, pin_gauge=False,
        )
        st = build_soa_analytic_packets(L, pkts, med, init_grad_split=0.16)
        soa = run_soa_fsal(st, med, gamma=0.45, eta_k=0.80, dt=0.04, n_steps=96, adapt_every=8, audit_bytes=True)
        th_s, _, kx_s = expand_soa_to_dense(st, med)
        self.assertLessEqual(float(np.max(np.abs(th_s - ref["th"]))), 1e-13)
        self.assertLessEqual(float(np.max(np.abs(kx_s - ref["kx"]))), 1e-13)
        self.assertEqual(soa["splits_l2_l1"], ref["splits_l2_l1"])
        self.assertEqual(soa["splits_l1_l0"], ref["splits_l1_l0"])
        self.assertEqual(soa["merges_l0_l1"], ref["merges_l0_l1"])
        self.assertEqual(soa["merges_l1_l2"], ref["merges_l1_l2"])

    def test_07_exact_reflection_symmetry_and_momentum(self) -> None:
        L = 32
        med = LivingMedium3D(L, 12.0)
        p1 = [{"x0": 9.2, "y0": 15.5, "z0": 16.5, "sigma_x": 2.5, "sigma_yz": 4.1, "amp": 2.0, "dir_sign": 1.0}]
        p2 = [{"x0": (L - 1.0 - 9.2) % L, "y0": 15.5, "z0": 16.5, "sigma_x": 2.5, "sigma_yz": 4.1, "amp": 2.0, "dir_sign": -1.0}]
        st1 = build_soa_analytic_packets(L, p1, med, init_grad_split=0.16)
        st2 = build_soa_analytic_packets(L, p2, med, init_grad_split=0.16)
        r1 = run_soa_fsal(st1, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=80, adapt_every=8, audit_bytes=True)
        r2 = run_soa_fsal(st2, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=80, adapt_every=8, audit_bytes=True)
        th1, _, _ = expand_soa_to_dense(st1, med)
        th2, _, _ = expand_soa_to_dense(st2, med)
        self.assertLessEqual(float(np.max(np.abs(th2[::-1, :, :] - th1))), 1e-13)
        self.assertLessEqual(r1["max_force_mom_err"], 1e-11)
        self.assertEqual(r1["l0_ledger_err"], 0)
        self.assertEqual(r1["l2_ledger_err"], 0)
        self.assertEqual(r1["splits_l1_l0"], r2["splits_l1_l0"])
        self.assertEqual(r1["merges_l0_l1"], r2["merges_l0_l1"])

    def test_08_merge_momentum_and_variance_ke_dissipation(self) -> None:
        L = 32
        med = LivingMedium3D(L, 12.0)
        pkts = [{"x0": 8.5, "y0": 16.0, "z0": 16.0, "sigma_x": 2.5, "sigma_yz": 4.1, "amp": 2.0, "dir_sign": 1.0}]
        st = build_soa_analytic_packets(L, pkts, med, init_grad_split=0.16)
        res = run_soa_fsal(st, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=200, adapt_every=8, audit_bytes=True)
        self.assertGreater(res["merges_l0_l1"], 10)
        self.assertLessEqual(res["max_merge_mom_err"], 1e-13)
        self.assertLessEqual(res["max_merge_ke_id_err"], 1e-13)
        self.assertLessEqual(res["max_merge_delta_ke"], 1e-13)
        self.assertGreater(res["total_merge_ke_dissipated"], 0.0)

    def test_09_equal_work_controls_strictly_dominate_budgets(self) -> None:
        L = 32
        med = LivingMedium3D(L, 12.0)
        world = {"side_l": L, "dt": 0.04, "n_steps": 80}
        pkts = [{"x0": 8.0, "y0": 16.0, "z0": 16.0, "sigma_x": 2.4, "sigma_yz": 3.8, "amp": 2.0, "dir_sign": 1.0}]
        st_ad = build_soa_analytic_packets(L, pkts, med, init_grad_split=0.16)
        res_ad = run_soa_fsal(st_ad, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=80, adapt_every=8, track_union=True)
        st_h, _ = build_equal_work_halo_state(world, pkts, med, res_ad)
        res_h = run_soa_fsal(st_h, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=80, adapt_every=0)
        st_c, _ = build_equal_work_corridor_state(world, pkts, med, res_ad)
        res_c = run_soa_fsal(st_c, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=80, adapt_every=0)
        self.assertGreaterEqual(res_h["force_edge_work"], res_ad["force_edge_work"])
        self.assertGreaterEqual(res_h["clr_edge_work"], res_ad["clr_edge_work"])
        self.assertGreaterEqual(res_h["edge_work"], res_ad["edge_work"])
        self.assertGreaterEqual(res_h["pbytes_peak"], res_ad["pbytes_mean"])
        self.assertGreaterEqual(res_c["force_edge_work"], res_ad["force_edge_work"])
        self.assertGreaterEqual(res_c["clr_edge_work"], res_ad["clr_edge_work"])
        self.assertGreaterEqual(res_c["edge_work"], res_ad["edge_work"])
        self.assertGreaterEqual(res_c["pbytes_peak"], res_ad["pbytes_mean"])
        # Verify adaptive force_eval_count exceeds static (n_steps + 1) due to remesh refreshes!
        self.assertGreater(res_ad["force_eval_count"], 81)
        self.assertEqual(res_h["force_eval_count"], 81)
        self.assertEqual(res_h["clr_eval_count"], 80)

    def test_10_spot_panel_8_lean_theorems(self) -> None:
        sp = run_gate1_spot_panel()
        self.assertLessEqual(sp["thm1_fsal_err"], 1e-14)
        self.assertTrue(sp["thm2_envelope_ok"])
        self.assertTrue(sp["thm3_deficit_ok"])
        self.assertLessEqual(sp["thm4_byte_id_err"], 1e-15)
        self.assertTrue(sp["thm5_cubic_ok"])
        self.assertLess(sp["thm5_coarse_floor"], 0.015)
        self.assertTrue(sp["thm6_speedup_ok"])
        self.assertLessEqual(sp["thm7_scatter_mom_err"], 1e-14)
        self.assertTrue(sp["thm8_bridge_ok"])

    def test_11_holm_and_sign_test_exact(self) -> None:
        self.assertAlmostEqual(exact_onesided_sign_p(8, 0), 1.0 / 256.0, places=15)
        self.assertAlmostEqual(exact_onesided_sign_p(8, 0) * 4.0, 0.015625, places=15)
        self.assertEqual(holm_adjust([1.0 / 256.0] * 4), [0.015625] * 4)

    def test_12_zero_l3_sparse_tracemalloc_below_dense(self) -> None:
        """Verify zero-L^3 analytic sparse lifecycle genuinely keeps tracemalloc peak far below dense L^3!"""
        L = 48
        med = LivingMedium3D(L, 12.0)
        pkts = [{"x0": 9.0, "y0": 24.0, "z0": 24.0, "sigma_x": 2.5, "sigma_yz": 4.0, "amp": 2.0, "dir_sign": 1.0}]
        tracemalloc.start()
        st = build_soa_analytic_packets(L, pkts, med, init_grad_split=0.16)
        _ = run_soa_fsal(st, med, gamma=0.50, eta_k=0.80, dt=0.04, n_steps=16, adapt_every=8, audit_bytes=False)
        _, peak_sp = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # Dense state alone is 40 * 48^3 = 4.42 MB (peak with temporaries > 20 MB); sparse full lifecycle must be < 2 MB!
        self.assertLess(peak_sp, 0.5 * dense_state_bytes(L))


if __name__ == "__main__":
    unittest.main()
