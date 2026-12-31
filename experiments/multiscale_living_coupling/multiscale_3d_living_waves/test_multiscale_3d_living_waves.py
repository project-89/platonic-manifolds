"""Unit and structural integrity tests for Experiment MS-4 (3D Volumetric Living Waves)."""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import unittest
import numpy as np

from experiments.multiscale_living_coupling.multiscale_3d_living_waves import physics, run, score, worlds


class TestMS4Multiscale3DLivingWaves(unittest.TestCase):
    def test_01_split_disjointness_and_seed_bounds(self) -> None:
        d = worlds.verify_split_disjointness()
        self.assertEqual(d["overlap_count"], 0)
        self.assertGreaterEqual(d["dev_min"], worlds.DEV_SEED_LO)
        self.assertLessEqual(d["dev_max"], worlds.DEV_SEED_HI)
        self.assertGreaterEqual(d["sealed_min"], worlds.SEALED_SEED_LO)
        self.assertLessEqual(d["sealed_max"], worlds.SEALED_SEED_HI)

    def test_02_formal_spot_panel_machine_precision(self) -> None:
        s = physics.run_gate1_spot_panel()
        self.assertLessEqual(s["thm1_ramp_err"], 1e-12)
        self.assertLessEqual(s["thm1_micro_err"], 1e-12)
        self.assertEqual(s["thm2_mass_err"], 0.0)
        self.assertTrue(s["thm2_bounds_ok"])
        self.assertLessEqual(s["thm3_pyth_err"], 1e-10)
        self.assertTrue(s["thm3_strict_compound"])
        self.assertEqual(s["thm4_eqnorm_err"], 0.0)
        self.assertGreater(s["thm4_scalar_err"], 1.0)
        self.assertLessEqual(s["thm4_scalar_id_err"], 1e-12)
        self.assertLessEqual(s["thm5_pyth_err"], 1e-12)
        self.assertLessEqual(s["thm5_mean_err"], 1e-13)
        self.assertLessEqual(s["thm6_nyq_err"], 1e-12)
        self.assertLessEqual(s["thm7_fresnel_err"], 1e-12)
        self.assertTrue(s["thm8_ok"])

    def test_03_zero_omission_persistent_memory_accounting(self) -> None:
        """Verify 0-byte discrepancy across BOTH SparseOctreeState3D AND the ENTIRE live stepping frame!"""
        L = 32
        rng = worlds.rng_stream(6_050_001, worlds.DOMAIN_SIM_INIT)
        for kind, rf, rs in (("uniform", 14.5, 14.5), ("spherical_lens", 22.0, 12.5)):
            med = physics.LivingMedium3D(L, kind, rf, rs, lens_cx=16.0, lens_cy=16.0, lens_cz=16.0, lens_r=5.5)
            th0, v0 = physics.init_wave_packet_3d(L, 10.0, 16.0, 16.0, 1.3, 3.2, 4.0, 0.36, 0.1, 0.0, med.j_eq_fast)
            kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.03)
            discrepancies = []
            frame_unaccounted = []

            def _collect_arrays(obj, seen_ids, seen_ptrs):
                oid = id(obj)
                if oid in seen_ids:
                    return 0
                seen_ids.add(oid)
                if isinstance(obj, np.ndarray):
                    ptr = obj.__array_interface__["data"][0]
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        return int(obj.nbytes)
                    return 0
                if isinstance(obj, physics.SparseOctreeState3D):
                    return sum(_collect_arrays(v, seen_ids, seen_ptrs) for v in vars(obj).values())
                if isinstance(obj, dict):
                    return sum(_collect_arrays(v, seen_ids, seen_ptrs) for v in obj.values())
                if isinstance(obj, (list, tuple)):
                    return sum(_collect_arrays(v, seen_ids, seen_ptrs) for v in obj)
                return 0

            def _audit_frame(step: int, st: physics.SparseOctreeState3D) -> None:
                direct_sum = 0
                state_ptrs = set()
                for name, val in vars(st).items():
                    if isinstance(val, np.ndarray):
                        # Verify NO dense LxLxL array exists inside sparse state!
                        self.assertLess(val.size, L * L * L, f"Dense L^3 array {name} leaked into sparse state!")
                        direct_sum += int(val.nbytes)
                        state_ptrs.add(val.__array_interface__["data"][0])
                discrepancies.append(abs(st.persistent_nbytes() - direct_sum))
                # Inspect the ACTUAL live stepping frame `_evolve_sparse_3d` for ANY stray/unaccounted arrays!
                caller = inspect.currentframe().f_back
                assert caller is not None
                extra_bytes = 0
                seen_ids = {id(st)}
                for lname, lval in caller.f_locals.items():
                    if lname in ("state", "inspect_live_state_fn", "sample_cb"):
                        continue
                    extra_bytes += _collect_arrays(lval, seen_ids, state_ptrs)
                frame_unaccounted.append(extra_bytes)
                # Verify exact 3D mass conservation on every frame!
                tot_mass = float(np.sum(physics.CELL_MASS_BY_LVL[st.lvl]))
                self.assertEqual(tot_mass, float(L ** 3))

            physics.run_sparse_3level_living_3d(
                th0, v0, kx0, ky0, kz0, med, 0.015, 0.30, 0.050, 24,
                "kirchhoff_3lvl_kn", record_schedule=False, inspect_live_state_fn=_audit_frame,
            )
            self.assertEqual(len(discrepancies), 24)
            self.assertEqual(max(discrepancies), 0)
            self.assertEqual(max(frame_unaccounted), 0)

    def test_04_exact_3d_momentum_conservation_on_splits_and_merges(self) -> None:
        """Verify exact 3D total momentum conservation across L2<->L1<->L0 transitions (Lean Thm 3)."""
        L = 32
        med = physics.LivingMedium3D(L, "uniform", 14.5, 14.5)
        rng = worlds.rng_stream(6_050_002, worlds.DOMAIN_SIM_INIT)
        th0, v0 = physics.init_wave_packet_3d(L, 12.0, 16.0, 16.0, 1.2, 3.5, 4.0, 0.35, 0.15, -0.1, med.j_eq_fast)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.0)
        p0 = float(np.sum(v0))
        mom_drifts = []

        def _check_mom(step: int, st: physics.SparseOctreeState3D) -> None:
            p_now = float(np.sum(physics.CELL_MASS_BY_LVL[st.lvl] * st.v))
            mom_drifts.append(abs(p_now - p0))

        # Undamped (gamma=0): momentum must stay conserved to machine precision across splits & merges!
        physics.run_sparse_3level_living_3d(
            th0, v0, kx0, ky0, kz0, med, 0.0, 0.30, 0.040, 24,
            "kirchhoff_3lvl_kn", inspect_live_state_fn=_check_mom,
        )
        self.assertLessEqual(max(mom_drifts), 1e-10)

    def test_05_equilibrium_normalized_bond_projection_zero_resting_error(self) -> None:
        """Verify Lean Thm 4: splitting a resting coarse lens-rim block preserves exact K_eq(e) with 0 error."""
        L = 32
        med = physics.LivingMedium3D(L, "spherical_lens", 22.0, 10.5, lens_cx=16.0, lens_cy=16.0, lens_cz=16.0, lens_r=5.5)
        rng = worlds.rng_stream(6_050_003, worlds.DOMAIN_SIM_INIT)
        th0 = np.zeros((L, L, L), dtype=np.float64)
        v0 = np.zeros((L, L, L), dtype=np.float64)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.0)  # exact resting K_eq!
        n2, n1 = L // 16, L // 4
        sl2_c = np.full((n2, n2, n2), 2, dtype=np.int8)
        sl1_c = np.full((n1, n1, n1), 2, dtype=np.int8)
        sl2_f = np.ones((n2, n2, n2), dtype=np.int8)
        sl1_f = np.zeros((n1, n1, n1), dtype=np.int8)
        sched = [(0, sl2_c, sl1_c), (2, sl2_f, sl1_f)]
        o_eq = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.01, 0.0, 0.04, 4, "kirchhoff_3lvl_kn", forced_schedule=sched)
        o_sc = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.01, 0.0, 0.04, 4, "kirchhoff_3lvl_legacy_scalar", forced_schedule=sched)
        err_eq = float(np.max(np.abs(o_eq["kx"] - kx0)))
        err_sc = float(np.max(np.abs(o_sc["kx"] - kx0)))
        self.assertLessEqual(err_eq, 1e-12)
        self.assertGreater(err_sc, 1.0)

    def test_06_kinetic_neutrality_exact_vs_fullv_injection(self) -> None:
        L = 32
        med = physics.LivingMedium3D(L, "uniform", 14.5, 14.5)
        rng = worlds.rng_stream(6_050_004, worlds.DOMAIN_SIM_INIT)
        th0, v0 = physics.init_wave_packet_3d(L, 12.0, 16.0, 16.0, 1.3, 3.2, 3.8, 0.36, 0.1, 0.0, med.j_eq_fast)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.02)
        o_kn = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.015, 0.30, 0.050, 24, "kirchhoff_3lvl_kn", record_schedule=True)
        o_fv = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.015, 0.30, 0.050, 24, "kirchhoff_3lvl_fullv", forced_schedule=o_kn["schedule"])
        self.assertLessEqual(abs(o_kn["sum_split_dT_kin"]), 1e-12)
        self.assertGreater(o_fv["sum_split_dT_kin"], 0.1)

    def test_07_one_level_face_grading_invariant(self) -> None:
        """Verify one-level face grading (|lvl_src - lvl_dst| <= 1, width ratio 4:1 at b = 4) on every frame."""
        L = 32
        med = physics.LivingMedium3D(L, "uniform", 14.5, 14.5)
        rng = worlds.rng_stream(6_050_005, worlds.DOMAIN_SIM_INIT)
        th0, v0 = physics.init_wave_packet_3d(L, 10.0, 16.0, 16.0, 1.3, 3.0, 3.6, 0.38, 0.2, 0.1, med.j_eq_fast)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.02)

        def _check_gr(step: int, st: physics.SparseOctreeState3D) -> None:
            # No active edge may ever connect L0 directly to L2 (|lvl_src - lvl_dst| <= 1)!
            diff_lvl = np.abs(st.lvl[st.src].astype(np.int32) - st.lvl[st.dst].astype(np.int32))
            self.assertLessEqual(int(np.max(diff_lvl)), 1)

        physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.015, 0.30, 0.050, 28, "kirchhoff_3lvl_kn", inspect_live_state_fn=_check_gr)

    def test_08_determinism_and_no_absolute_path_leaks(self) -> None:
        L = 32
        med = physics.LivingMedium3D(L, "uniform", 14.5, 14.5)
        rng = worlds.rng_stream(6_050_006, worlds.DOMAIN_SIM_INIT)
        th0, v0 = physics.init_wave_packet_3d(L, 12.0, 16.0, 16.0, 1.2, 3.2, 3.8, 0.35, 0.1, 0.0, med.j_eq_fast)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.02)
        o1 = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.015, 0.30, 0.050, 16, "kirchhoff_3lvl_kn")
        o2 = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.015, 0.30, 0.050, 16, "kirchhoff_3lvl_kn")
        self.assertTrue(np.array_equal(o1["th"], o2["th"]))
        self.assertTrue(np.array_equal(o1["kx"], o2["kx"]))
        # Path-leak guard over locked bundle files
        bad_u = "/" + "Users/"
        bad_h = "/" + "home/"
        for rel in run.LOCKED_BUNDLE_RELPATHS:
            p = run.REPO_ROOT / rel
            if p.exists():
                txt = p.read_text(encoding="utf-8")
                self.assertNotIn(bad_u, txt, f"Absolute path leak in {rel}")
                self.assertNotIn(bad_h, txt, f"Absolute path leak in {rel}")

    def test_09_merge_last_l0_patch_and_resplit(self) -> None:
        """Regression for P1-2: merging the final active L0 patch (n_p -> 0) and re-splitting must not crash."""
        L = 32
        med = physics.LivingMedium3D(L, "uniform", 14.5, 14.5)
        th0 = np.zeros((L, L, L), dtype=np.float64)
        v0 = np.zeros((L, L, L), dtype=np.float64)
        v0[5, 5, 5] = 0.17  # exact Astra R1 reproducer triggering single L0 patch -> merge to n_p=0!
        kx0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)
        for mode in ("kirchhoff_3lvl_kn", "kirchhoff_3lvl_legacy_scalar"):
            saw_zero_l0 = [False]

            def _watch(step: int, st: physics.SparseOctreeState3D) -> None:
                if st.n_l0_patches == 0:
                    saw_zero_l0[0] = True

            out = physics.run_sparse_3level_living_3d(
                th0, v0, kx0, kx0, kx0, med, 20.0, 0.25, 0.030, 16, mode,
                min_dwell=1, inspect_live_state_fn=_watch,
            )
            self.assertTrue(saw_zero_l0[0], f"Expected n_l0_patches == 0 during {mode}")
            self.assertTrue(np.all(np.isfinite(out["th"])))
            # Forced 0 -> 1 -> 0 -> 1 round-trip re-split test
            n2, n1 = L // 16, L // 4
            sl2 = np.ones((n2, n2, n2), dtype=np.int8)
            sl1_c = np.ones((n1, n1, n1), dtype=np.int8)
            sl1_p = sl1_c.copy(); sl1_p[1, 1, 1] = 0
            sched = [(0, sl2, sl1_p), (2, sl2, sl1_c), (4, sl2, sl1_p)]
            out_rt = physics.run_sparse_3level_living_3d(th0, v0, kx0, kx0, kx0, med, 0.1, 0.25, 0.030, 6, mode, forced_schedule=sched)
            self.assertTrue(np.all(np.isfinite(out_rt["kx"])))

    def test_10_second_order_coupled_convergence(self) -> None:
        """Regression for P1-5: verify O(dt^2) (~0.25) convergence jointly in theta, v, AND living bonds K."""
        L = 16
        med = physics.LivingMedium3D(L, "slab", 22.0, 7.5, interface_x=8)
        rng = worlds.rng_stream(6_050_010, worlds.DOMAIN_SIM_INIT)
        th0, v0 = physics.init_wave_packet_3d(L, 5.0, 8.0, 8.0, 0.85, 2.8, 3.0, 0.45, 0.15, -0.10, med.j_eq_fast)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.06)
        t_tot = 0.24
        # 1. Production dense solver
        r1 = physics.run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, 0.20, 0.35, 0.020, int(round(t_tot / 0.020)))
        r2 = physics.run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, 0.20, 0.35, 0.010, int(round(t_tot / 0.010)))
        r4 = physics.run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, 0.20, 0.35, 0.005, int(round(t_tot / 0.005)))
        for key in ("th", "v", "kx"):
            e12 = float(np.sqrt(np.mean((r1[key] - r2[key]) ** 2)))
            e24 = float(np.sqrt(np.mean((r2[key] - r4[key]) ** 2)))
            ratio = e24 / max(e12, 1e-15)
            self.assertGreaterEqual(ratio, 0.18, f"Dense {key} ratio={ratio}")
            self.assertLessEqual(ratio, 0.32, f"Dense {key} ratio={ratio}")
        # 2. Production sparse solver on fixed mixed-level octree
        n2, n1 = L // 16, L // 4
        sl2 = np.ones((n2, n2, n2), dtype=np.int8)
        sl1 = np.ones((n1, n1, n1), dtype=np.int8); sl1[1:2, 1:3, 1:3] = 0
        sched = [(0, sl2, sl1)]
        s1 = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.20, 0.35, 0.020, int(round(t_tot / 0.020)), "kirchhoff_3lvl_kn", forced_schedule=sched)
        s2 = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.20, 0.35, 0.010, int(round(t_tot / 0.010)), "kirchhoff_3lvl_kn", forced_schedule=sched)
        s4 = physics.run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, 0.20, 0.35, 0.005, int(round(t_tot / 0.005)), "kirchhoff_3lvl_kn", forced_schedule=sched)
        for key in ("th", "v", "kx"):
            e12 = float(np.sqrt(np.mean((s1[key] - s2[key]) ** 2)))
            e24 = float(np.sqrt(np.mean((s2[key] - s4[key]) ** 2)))
            ratio = e24 / max(e12, 1e-15)
            self.assertGreaterEqual(ratio, 0.18, f"Sparse {key} ratio={ratio}")
            self.assertLessEqual(ratio, 0.32, f"Sparse {key} ratio={ratio}")

    def test_11_initial_l0_l1_seam_symmetry(self) -> None:
        """Regression for P1-A: initial L0-L1 seams in legacy_scalar use actual L0 internal bond averages (no k_eq_fast bias)."""
        L = 32
        med = physics.LivingMedium3D(L, "spherical_lens", 22.0, 12.5, lens_cx=16.0, lens_cy=16.0, lens_cz=16.0, lens_r=9.0)
        rng = worlds.rng_stream(6_050_011, worlds.DOMAIN_SIM_INIT)
        th0 = np.zeros((L, L, L), dtype=np.float64)
        v0 = np.zeros((L, L, L), dtype=np.float64)
        kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.03)
        n2, n1 = L // 16, L // 4
        sl2 = np.ones((n2, n2, n2), dtype=np.int8)
        sl1 = np.ones((n1, n1, n1), dtype=np.int8)
        # Put one L0 patch strictly inside the slow lens core adjacent to slow L1 neighbors!
        sl1[4, 4, 4] = 0
        st, _ = physics._build_initial_sparse_state_3d(
            th0, v0, kx0, ky0, kz0, med, "kirchhoff_3lvl_legacy_scalar",
            0.085, 0.025, 0.16, 0.055, use_eq_norm_bonds=False, forced_schedule_0=(sl2, sl1),
        )
        # Every L0-L1 seam touching slow patch (4,4,4) must match actual slow patch average (~5.7), NEVER k_eq_fast (~10.5)!
        is_mixed = ((st.lvl[st.src] == 0) & (st.lvl[st.dst] == 1)) | ((st.lvl[st.src] == 1) & (st.lvl[st.dst] == 0))
        self.assertTrue(np.any(is_mixed))
        k_mixed = st.k_edge[is_mixed]
        # True internal bond mean of (4,4,4) is near k_eq_slow (~5.75), well below (k_eq_slow + k_eq_fast)/2 (~8.1)
        self.assertLess(float(np.max(k_mixed)), med.k_eq_slow + 0.5)
        self.assertGreater(float(np.min(k_mixed)), med.k_eq_slow - 0.5)

    def test_12_gate4a_block_boundary_fault_preserves_pre_bruise(self) -> None:
        """Regression for P1-B: DEV world g4_seam3d_6100403 (fx=15 crossing L1 boundary) keeps exact 0.50 K* pre-bruise at t=0..8."""
        w_list = [w for w in worlds.build_gate4_seam_and_horizon_worlds("dev") if w["world_id"] == "g4_seam3d_6100403"]
        self.assertEqual(len(w_list), 1)
        w = w_list[0]
        L = int(w["side_l"])
        fx, fy0, fz0, fs = int(w["fault_x"]), int(w["fault_y0"]), int(w["fault_z0"]), int(w["fault_size"])
        self.assertEqual(fx % 4, 3)  # strictly on an L1 block boundary!
        med = physics.LivingMedium3D(L, "uniform", float(w["r_eff"]), float(w["r_eff"]))
        rng = worlds.rng_stream(int(w["seed"]), worlds.DOMAIN_SIM_INIT)
        th0 = 0.02 * rng.standard_normal((L, L, L))
        v0 = np.zeros((L, L, L), dtype=np.float64)
        kx0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)
        kx0[fx, fy0:fy0 + fs, fz0:fz0 + fs] = float(w["pre_bruise_ratio"]) * med.k_eq_fast
        ky0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)
        kz0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)
        fspec = physics.FaultSpec3D(fx=fx, fy0=fy0, fz0=fz0, fs=fs, twist=float(w["fault_twist"]))

        # Check t=0 state directly: BOTH sides of fx=15 must be L0 and mean fault K/K* == 0.500000!
        st0, _ = physics._build_initial_sparse_state_3d(
            th0, v0, kx0, ky0, kz0, med, "kirchhoff_3lvl_kn",
            0.14, 0.04, 0.16, 0.055, use_eq_norm_bonds=True, bruise_split=0.12, fault_spec=fspec,
        )
        _, _, kx_rec0, _, _ = physics._reconstruct_fine_field_3d(st0, med, True)
        mean_k0 = float(np.mean(kx_rec0[fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq_fast
        self.assertAlmostEqual(mean_k0, 0.50, places=12)

        # Check live stepping across step 1..8 (crossing adapt_every=4): fault K/K* must tear monotonically below 0.50!
        trace_k = []

        def _watch(step: int, st: physics.SparseOctreeState3D) -> None:
            _, _, kxr, _, _ = physics._reconstruct_fine_field_3d(st, med, True)
            trace_k.append(float(np.mean(kxr[fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq_fast)

        physics.run_sparse_3level_living_3d(
            th0, v0, kx0, ky0, kz0, med, float(w["gamma"]), float(w["eta_k"]), float(w["dt"]), 8,
            mode="kirchhoff_3lvl_kn", fault_spec=fspec,
            grad_split_l1=0.14, grad_merge_l1=0.04, grad_split_l2=0.04, grad_merge_l2=0.015,
            bruise_split=0.12, bruise_merge=0.04, inspect_live_state_fn=_watch,
        )
        self.assertEqual(len(trace_k), 8)
        self.assertLess(trace_k[0], 0.50)
        for i in range(1, len(trace_k)):
            self.assertLess(trace_k[i], trace_k[i - 1], f"Non-monotonic fault reset at step {i+1}: {trace_k}")


if __name__ == "__main__":
    unittest.main()
