"""Deterministic unit test suite for Experiment MS-3 (runs identically under python3 -B and -B -O)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.recursive_multilevel_handoff import physics, score, worlds


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_split_and_stream_disjointness_rng_free() -> None:
    orig_rng = np.random.default_rng
    orig_ss = np.random.SeedSequence

    def _forbid(*args, **kwargs):
        raise RuntimeError("RNG constructor called during RNG-free split disjointness check!")

    np.random.default_rng = _forbid  # type: ignore[assignment]
    np.random.SeedSequence = _forbid  # type: ignore[assignment]
    try:
        disj = worlds.verify_split_disjointness()
    finally:
        np.random.default_rng = orig_rng  # type: ignore[assignment]
        np.random.SeedSequence = orig_ss  # type: ignore[assignment]

    check(disj["dev_count"] == 27, f"expected 27 DEV worlds, got {disj['dev_count']}")
    check(disj["sealed_count"] == 47, f"expected 47 SEALED worlds, got {disj['sealed_count']}")
    check(disj["overlap_count"] == 0, "DEV/SEALED seed overlap")
    check(disj["dev_stream_count"] == 51, f"expected 51 DEV streams, got {disj['dev_stream_count']}")
    check(disj["sealed_stream_count"] == 91, f"expected 91 SEALED streams, got {disj['sealed_stream_count']}")
    check(disj["stream_overlap_count"] == 0, "DEV/SEALED stream overlap")
    check(5100701 in worlds.SPOT_AND_TEST_SEEDS and 5100705 in worlds.SPOT_AND_TEST_SEEDS, "bench seeds missing from guard")


def test_gate1_spot_panel_and_tree_ode() -> None:
    spot = physics.run_gate1_spot_panel()
    check(spot["law1_ramp_flux_err"] <= 1e-13, f"law1 ramp err {spot['law1_ramp_flux_err']}")
    check(spot["law1_het_flux_err"] <= 1e-13, f"law1 het err {spot['law1_het_flux_err']}")
    check(spot["law2_tree_mom_err"] <= 1e-12, f"law2 mom err {spot['law2_tree_mom_err']}")
    check(spot["law3_rec_mom_err"] <= 1e-12 and spot["law3_pyth_err"] <= 1e-12 and spot["law3_compound_ok"], "law3 fail")
    check(spot["law4_kkt_err"] <= 1e-13 and spot["law5_rec_err"] <= 1e-13 and spot["law5_unif_gap_err"] <= 1e-13, "law4/5 fail")
    check(spot["law5_2d_ordered"] is True, "law5 2d ordering failed")
    check(spot["law6_n_ba"] > 2.0 and spot["law6_fresnel_err"] <= 1e-14, "law6 fail")
    check(spot["law7_het_lyap_err"] <= 1e-9, f"law7 lyap err {spot['law7_het_lyap_err']}")
    check(spot["law8_tree_mass_dof_ok"] is True and spot["law9_het_bruising_ok"] is True, "law8/9 fail")
    check(spot["law10_mod92_err"] <= 1e-14, f"law10 err {spot['law10_mod92_err']}")

    for ode_w in worlds.build_gate1_worlds("dev"):
        ode = physics.run_gate1_ode_world(ode_w)
        check(ode["n_fast_edges"] > 0 and ode["n_slow_edges"] > 0, f"ODE graph not heterogeneous: {ode}")
        check(ode["symp_max_mom_drift"] <= 1e-11, f"symp mom drift {ode['symp_max_mom_drift']}")
        check(0.20 <= ode["symp_refine_ratio"] <= 0.30, f"symp refine {ode['symp_refine_ratio']}")
        check(0.20 <= ode["liv_refine_ratio"] <= 0.30, f"liv refine {ode['liv_refine_ratio']}")
        check(ode["liv_min_dL"] >= -1e-12 and ode["liv_min_k"] > 0.5, "living Lyapunov/K fail")
        check(ode["liv_f_pos_steps"] >= 10 and ode["liv_f_neg_steps"] >= 10, "F oscillation fail")
        check(ode["restore_diff"] == 0.0, f"restore diff {ode['restore_diff']}")


def test_multilevel_tree_exact_momentum_conservation() -> None:
    L = 64
    med = physics.LivingMedium(L, "slab", 22.0, 7.5, interface_x=34)
    rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
    th0, v0 = physics.init_wave_packet_unidirectional(L, 22.0, 32.0, 1.15, 4.0, 4.8, 0.36, 0.08, med.j_eq_fast, 1.0)
    # Add nonzero net drift velocity so momentum is strictly nontrivial
    v0 = v0 + 0.12
    kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.04)
    p0 = float(np.sum(v0))
    # Undamped mixed L0/L1/L2 living tree (static_init_mask exercises all 3 levels with Newton's 3rd law)
    out = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.0, 0.30, 0.04, 48, "static_init_mask"
    )
    check(out["invariants_ok"] is True, "tree invariants violated")
    check(out["final_counts"]["l0"] > 0 and out["final_counts"]["l1"] > 0 and out["final_counts"]["l2"] > 0,
          f"expected all 3 levels active, got {out['final_counts']}")
    p1 = float(np.sum(out["v"]))
    check(abs(p1 - p0) <= 1e-11, f"multi-level tree momentum drift {abs(p1 - p0)}")


def test_weighted_heterogeneous_4x4_kirchhoff_optimality() -> None:
    ja, jb = 8.40, 1.65
    jm = 0.5 * (ja + jb)
    jx_in = np.array([[ja, jm, jb]] * 4, dtype=np.float64)
    jy_in = np.array([[ja, ja, jb, jb]] * 3, dtype=np.float64)
    jx_l, jx_r = np.full(4, ja), np.full(4, jb)
    jy_u, jy_d = np.array([ja, ja, jb, jb]), np.array([ja, ja, jb, jb])
    bl = np.array([-0.42, -0.36, -0.30, -0.25], dtype=np.float64)
    br = np.array([0.48, 0.54, 0.60, 0.52], dtype=np.float64)
    bu = np.array([-0.28, -0.10, 0.22, 0.44], dtype=np.float64)
    bd = np.array([-0.20, -0.02, 0.28, 0.46], dtype=np.float64)
    center = 0.11

    p_w = physics.weighted_kirchhoff_lift_4x4(center, bl, br, bu, bd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False, True)
    p_u = physics.weighted_kirchhoff_lift_4x4(center, bl, br, bu, bd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False, False)
    p_r = np.full((4, 4), center, dtype=np.float64)

    kkt = physics.weighted_kkt_residual_4x4(center, p_w, bl, br, bu, bd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False)
    check(kkt <= 1e-13, f"weighted KKT residual too large: {kkt}")
    check(abs(float(np.mean(p_w)) - center) <= 1e-14, "weighted lift failed mean conservation")
    check(abs(float(np.mean(p_u)) - center) <= 1e-14, "unweighted lift failed mean conservation")

    def _quad_e(patch: np.ndarray) -> float:
        return (
            0.5 * float(np.sum(jx_in * (patch[:, 1:] - patch[:, :-1]) ** 2))
            + 0.5 * float(np.sum(jy_in * (patch[1:, :] - patch[:-1, :]) ** 2))
            + 0.5 * float(np.sum(jx_l * (patch[:, 0] - bl) ** 2))
            + 0.5 * float(np.sum(jx_r * (br - patch[:, -1]) ** 2))
            + 0.5 * float(np.sum(jy_u * (patch[0, :] - bu) ** 2))
            + 0.5 * float(np.sum(jy_d * (bd - patch[-1, :]) ** 2))
        )

    ew, eu, er = _quad_e(p_w), _quad_e(p_u), _quad_e(p_r)
    check(ew < eu < er, f"expected E_w < E_u < E_r, got {ew:.6f}, {eu:.6f}, {er:.6f}")
    # Random zero-mean perturbations must strictly increase quadratic heterogeneous energy
    rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
    for _ in range(10):
        eta = rng.normal(0.0, 0.05, (4, 4))
        eta -= float(np.mean(eta))
        check(_quad_e(p_w + eta) > ew, "weighted Kirchhoff lift failed strict global optimality")


def test_equal_dof_forced_tree_trace_and_2stage_kinetic_injection() -> None:
    L = 128
    med = physics.LivingMedium(L, "uniform", 14.5, 14.5)
    rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
    th0, v0 = physics.init_wave_packet_unidirectional(L, 28.0, 64.0, 1.35, 4.6, 5.8, 0.38, 0.04, med.j_eq_fast, 1.0)
    kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.04)

    kn = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.015, 0.30, 0.05, 140, "kirchhoff_3lvl_kn", record_tree_trace=True
    )
    kfm = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.015, 0.30, 0.05, 140, "kirchhoff_3lvl_full_mm", forced_tree_trace=kn["tree_trace"]
    )
    rm = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.015, 0.30, 0.05, 140, "rigid_3lvl_mm", forced_tree_trace=kn["tree_trace"]
    )
    for other_name, other in (("full_mm", kfm), ("rigid_mm", rm)):
        for key in (
            "mean_active_dof",
            "peak_active_dof",
            "final_active_dof",
            "mean_state_bytes",
            "bond_evals",
            "n_splits_l2_l1",
            "n_splits_l1_l0",
            "n_merges_l0_l1",
            "n_merges_l1_l2",
        ):
            check(kn[key] == other[key], f"equal-DOF mismatch on {key} ({other_name}): {kn[key]} vs {other[key]}")
    check(kn["n_splits_l2_l1"] > 0 and kn["n_splits_l1_l0"] > 0, "expected active 2-stage splits")
    check(kn["max_split_kin_jump_l2_l1"] <= 1e-12, f"kn L2->L1 kin jump {kn['max_split_kin_jump_l2_l1']}")
    check(kn["max_split_kin_jump_l1_l0"] <= 1e-12, f"kn L1->L0 kin jump {kn['max_split_kin_jump_l1_l0']}")
    check(kfm["mean_split_kin_jump_l2_l1"] > 0.0, f"full_mm L2->L1 kin jump not >0: {kfm['mean_split_kin_jump_l2_l1']}")
    check(kfm["mean_split_kin_jump_l1_l0"] > 0.0, f"full_mm L1->L0 kin jump not >0: {kfm['mean_split_kin_jump_l1_l0']}")


def test_tree_trace_lifecycle_and_dwell_exact_accounting() -> None:
    L = 128
    med = physics.LivingMedium(L, "uniform", 14.5, 14.5)
    rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
    th0, v0 = physics.init_wave_packet_unidirectional(L, 28.0, 64.0, 1.35, 4.6, 5.8, 0.38, 0.04, med.j_eq_fast, 1.0)
    kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.04)
    out = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.015, 0.30, 0.05, 180, "kirchhoff_3lvl_kn", record_tree_trace=True
    )
    trace = out["tree_trace"]
    s2_prev, s1_prev = trace[-1]
    n2, n1 = L // 16, L // 4
    last_l2 = np.full((n2, n2), -1, dtype=np.int64)
    last_l1 = np.full((n1, n1), -1, dtype=np.int64)
    ever_l2 = (s2_prev == 0).copy()
    was_21 = np.zeros((n2, n2), dtype=bool)
    was_20 = np.zeros((n2, n2), dtype=bool)
    cfc2 = np.zeros((n2, n2), dtype=bool)
    full_rec = np.zeros((n2, n2), dtype=bool)
    ever_l1c = (s1_prev != 2).copy()
    was_10 = np.zeros((n1, n1), dtype=bool)
    cfc1 = np.zeros((n1, n1), dtype=bool)

    sp21 = sp10 = mg01 = mg12 = 0
    dwells = []
    for step in sorted(k for k in trace.keys() if k >= 0):
        s2, s1 = trace[step]
        ok, _, _, _ = physics.verify_tree_invariants(s2, s1, L)
        check(ok, f"trace invariant failed at step {step}")
        # L2 -> L1 splits
        l2_sp = (s2_prev == 0) & (s2 == 1)
        for y2, x2 in zip(*np.nonzero(l2_sp)):
            dwells.append(int(step - last_l2[y2, x2]))
            last_l2[y2, x2] = step
            sp21 += 1
            if ever_l2[y2, x2]:
                was_21[y2, x2] = True
            last_l1[y2 * 4 : (y2 + 1) * 4, x2 * 4 : (x2 + 1) * 4] = step
            ever_l1c[y2 * 4 : (y2 + 1) * 4, x2 * 4 : (x2 + 1) * 4] = True
        # L1 -> L0 splits
        l1_sp = (s1_prev == 1) & (s1 == 2)
        for y1, x1 in zip(*np.nonzero(l1_sp)):
            dwells.append(int(step - last_l1[y1, x1]))
            last_l1[y1, x1] = step
            sp10 += 1
            if ever_l1c[y1, x1]:
                was_10[y1, x1] = True
            if was_21[y1 // 4, x1 // 4]:
                was_20[y1 // 4, x1 // 4] = True
        # L0 -> L1 merges
        l0_mg = (s1_prev == 2) & (s1 != 2)
        for y1, x1 in zip(*np.nonzero(l0_mg)):
            dwells.append(int(step - last_l1[y1, x1]))
            last_l1[y1, x1] = step
            mg01 += 1
            ever_l1c[y1, x1] = True
            if was_10[y1, x1]:
                cfc1[y1, x1] = True
        # L1 -> L2 merges
        l2_mg = (s2_prev == 1) & (s2 == 0)
        for y2, x2 in zip(*np.nonzero(l2_mg)):
            dwells.append(int(step - last_l2[y2, x2]))
            last_l2[y2, x2] = step
            mg12 += 1
            ever_l2[y2, x2] = True
            if was_21[y2, x2]:
                cfc2[y2, x2] = True
            if was_20[y2, x2]:
                full_rec[y2, x2] = True
        s2_prev, s1_prev = s2, s1

    check(sp21 == out["n_splits_l2_l1"], f"sp21 mismatch {sp21} vs {out['n_splits_l2_l1']}")
    check(sp10 == out["n_splits_l1_l0"], f"sp10 mismatch {sp10} vs {out['n_splits_l1_l0']}")
    check(mg01 == out["n_merges_l0_l1"], f"mg01 mismatch {mg01} vs {out['n_merges_l0_l1']}")
    check(mg12 == out["n_merges_l1_l2"], f"mg12 mismatch {mg12} vs {out['n_merges_l1_l2']}")
    check(int(np.sum(cfc2)) == out["cfc_l2_blocks"], "cfc_l2 mismatch")
    check(int(np.sum(cfc1)) == out["cfc_l1_blocks"], "cfc_l1 mismatch")
    check(int(np.sum(was_20)) == out["deep_l2_to_l0_blocks"], "deep_l2_to_l0 mismatch")
    check(int(np.sum(full_rec)) == out["full_recursive_cycles"], "full_rec mismatch")
    check(min(dwells) == out["min_dwell"] and out["min_dwell"] >= 8, f"dwell mismatch {min(dwells)} vs {out['min_dwell']}")


def test_final_step_l0_l1_and_l1_l2_merge_projection_and_dof() -> None:
    """Force BOTH an L0->L1 merge and an L1->L2 merge on the exact final step and verify zero stale bonds/DOF."""
    L = 64
    n2, n1 = L // 16, L // 4  # 4x4 L2 grid, 16x16 L1 grid
    med = physics.LivingMedium(L, "uniform", 14.5, 14.5)
    rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
    th0, v0 = physics.init_wave_packet_unidirectional(L, 16.0, 16.0, 0.9, 4.0, 4.0, 0.32, 0.05, med.j_eq_fast, 1.0)
    kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.05)

    # Initial valid 2:1-balanced tree: L2 super-block (0,0) and (2,2) are L1; (0,0)'s inner L1 block (1,1) is L0
    s2_init = np.zeros((n2, n2), dtype=np.uint8)
    s2_init[0, 0] = 1
    s2_init[2, 2] = 1
    s1_init = np.zeros((n1, n1), dtype=np.uint8)
    s1_init[0:4, 0:4] = 1
    s1_init[8:12, 8:12] = 1
    s1_init[1, 1] = 2  # interior to (0,0), so 2:1 balanced!
    ok0, _, _, _ = physics.verify_tree_invariants(s2_init, s1_init, L)
    check(ok0, "synthetic initial tree invalid")

    # On final step (step = 7, n_steps = 8): merge L0 block (1,1) -> L1 AND merge L1 super-block (2,2) -> L2!
    s2_final = s2_init.copy()
    s1_final = s1_init.copy()
    s1_final[1, 1] = 1
    s2_final[2, 2] = 0
    s1_final[8:12, 8:12] = 0
    ok1, c0, c1, c2 = physics.verify_tree_invariants(s2_final, s1_final, L)
    check(ok1, "synthetic final tree invalid")

    forced = {-1: (s2_init, s1_init), 3: (s2_init, s1_init), 7: (s2_final, s1_final)}
    out = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 8, "kirchhoff_3lvl_kn", forced_tree_trace=forced
    )
    check(out["invariants_ok"] is True, "invariants failed on final-step merge")
    check(out["n_merges_l0_l1"] == 1 and out["n_merges_l1_l2"] == 1, "expected 1 L0->L1 and 1 L1->L2 merge")
    # Merged L0 block (1,1) occupies fine [4:8, 4:8]: phase, velocity, and interior kx/ky must be uniform!
    check(float(np.ptp(out["th"][4:8, 4:8])) == 0.0, "stale non-uniform theta after final-step L0->L1 merge")
    check(float(np.ptp(out["v"][4:8, 4:8])) == 0.0, "stale non-uniform v after final-step L0->L1 merge")
    check(float(np.ptp(out["kx"][4:8, 4:7])) == 0.0, "stale interior kx after final-step L0->L1 merge")
    check(float(np.ptp(out["ky"][4:7, 4:8])) == 0.0, "stale interior ky after final-step L0->L1 merge")
    # Merged L2 super-block (2,2) occupies fine [32:48, 32:48]: phase, velocity, and interior kx/ky must be uniform!
    check(float(np.ptp(out["th"][32:48, 32:48])) == 0.0, "stale theta after final-step L1->L2 merge")
    check(float(np.ptp(out["v"][32:48, 32:48])) == 0.0, "stale v after final-step L1->L2 merge")
    check(float(np.ptp(out["kx"][32:48, 32:47])) == 0.0, "stale interior kx after final-step L1->L2 merge")
    check(float(np.ptp(out["ky"][32:47, 32:48])) == 0.0, "stale interior ky after final-step L1->L2 merge")
    # Exact post-merge final DOF & bytes strictly less than integration-time mean!
    expected_final_dof = float(c0 + c1 + c2) / float(L * L)
    check(abs(out["final_active_dof"] - expected_final_dof) <= 1e-15, "final_active_dof mismatch")
    check(out["final_active_dof"] < out["mean_active_dof"], "final_active_dof did not reflect final-step merges")
    check(out["final_state_bytes"] < out["mean_state_bytes"], "final_state_bytes did not reflect final-step merges")


def test_2to1_graded_tree_balance_and_mass_invariant() -> None:
    L, n2, n1 = 64, 4, 16
    s2 = np.zeros((n2, n2), dtype=np.uint8)
    s1 = np.zeros((n1, n1), dtype=np.uint8)
    s2[0, 0] = 1
    s1[0:4, 0:4] = 1
    s1[0, 0] = 2  # on border of (0,0), adjacent to L2 leaves (0,3) and (3,0) -> violates 2:1 balance!
    ok_bad, _, _, _ = physics.verify_tree_invariants(s2, s1, L)
    check(not ok_bad, "verify_tree_invariants failed to catch 2:1 balance violation")
    physics._enforce_2to1_balance(s2, s1)
    ok_fixed, c0, c1, c2 = physics.verify_tree_invariants(s2, s1, L)
    check(ok_fixed and (c0 + 16 * c1 + 256 * c2 == L * L), "_enforce_2to1_balance failed to repair tree")


def test_simultaneous_heterogeneous_split_order_and_seam_consistency() -> None:
    """Verify traversal-order invariance AND exact post-rebuild seam consistency on simultaneous heterogeneous splits."""
    L = 64
    n2, n1 = L // 16, L // 4  # 4x4 L2, 16x16 L1; slab interface at x = 34 straddles L1 col x1 = 8 ([32..36))
    med = physics.LivingMedium(L, "slab", 22.0, 7.5, interface_x=34)
    rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
    th0, v0 = physics.init_wave_packet_unidirectional(L, 28.0, 32.0, 1.25, 4.4, 5.2, 0.32, 0.12, med.j_eq_fast, 1.0)
    kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.05)

    # 1. Adaptive heterogeneous slab run: forward vs reverse simultaneous batch traversal order must match bit-for-bit!
    fwd = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 64, "weighted_kirchhoff_kn", reverse_split_order=False
    )
    rev = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 64, "weighted_kirchhoff_kn", reverse_split_order=True
    )
    check(fwd["n_splits_l1_l0"] > 0, "expected active L1->L0 splits on heterogeneous slab")
    check(float(np.max(np.abs(fwd["th"] - rev["th"]))) == 0.0, "theta depends on split traversal order!")
    check(float(np.max(np.abs(fwd["v"] - rev["v"]))) == 0.0, "velocity depends on split traversal order!")
    check(float(np.max(np.abs(fwd["kx"] - rev["kx"]))) == 0.0, "kx depends on split traversal order!")
    check(float(np.max(np.abs(fwd["ky"] - rev["ky"]))) == 0.0, "ky depends on split traversal order!")

    # 2. Force an interface-straddling L1 block (8, 8) to split on the FINAL step NEXT TO already-refined (8, 7) and
    #    simultaneously with adjacent (8, 9), then verify weighted KKT stationarity directly against post-rebuild fine seams!
    s2_0 = np.ones((n2, n2), dtype=np.uint8)
    s1_0 = np.ones((n1, n1), dtype=np.uint8)
    s1_0[8, 7] = 2  # already-refined neighbor on left of (8, 8) -> live width-1 seams exist!
    s1_1 = s1_0.copy()
    s1_1[8, 8] = 2  # straddles interface_x = 34
    s1_1[8, 9] = 2  # simultaneous neighbor split on right!
    forced = {-1: (s2_0, s1_0), 3: (s2_0, s1_0), 7: (s2_0, s1_1)}
    out_pre = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 8, "weighted_kirchhoff_kn",
        forced_tree_trace={-1: (s2_0, s1_0), 3: (s2_0, s1_0), 7: (s2_0, s1_0)}
    )
    out_sp = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 8, "weighted_kirchhoff_kn", forced_tree_trace=forced
    )
    out_sp_rev = physics.run_sparse_3level_living(
        th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 8, "weighted_kirchhoff_kn",
        forced_tree_trace=forced, reverse_split_order=True
    )
    check(float(np.max(np.abs(out_sp["th"] - out_sp_rev["th"]))) == 0.0, "forced simultaneous split order mismatch")
    # Recompute exact KKT residual of newly split block (8, 8) ([32:36, 32:36]) using ACTUAL post-rebuild fine seams in out_sp!
    y0, x0 = 32, 32
    patch = out_sp["th"][y0 : y0 + 4, x0 : x0 + 4]
    center = float(out_pre["th"][y0, x0])
    jx_in = physics.log_i0(out_sp["kx"][y0 : y0 + 4, x0 : x0 + 3])
    jy_in = physics.log_i0(out_sp["ky"][y0 : y0 + 3, x0 : x0 + 4])
    jx_l = physics.log_i0(out_sp["kx"][y0 : y0 + 4, x0 - 1])
    jx_r = physics.log_i0(out_sp["kx"][y0 : y0 + 4, x0 + 3])
    jy_u = physics.log_i0(out_sp["ky"][y0 - 1, x0 : x0 + 4])
    jy_d = physics.log_i0(out_sp["ky"][y0 + 3, x0 : x0 + 4])
    # Left neighbor (8,7) was already refined (exact fine column); right/up/down were coarse L1 neighbors with Kirchhoff ghost!
    bl = out_pre["th"][y0 : y0 + 4, x0 - 1]
    # Recompute exact Kirchhoff ghost for right (8,9), up (7,8), down (9,8) from out_pre
    jp_x = float(physics.log_i0(out_pre["kx"][y0, x0]))
    jp_y = float(physics.log_i0(out_pre["ky"][y0, x0]))
    def _ghost_l1(is_y: bool, ny1: int, nx1: int, seam_k: float) -> np.ndarray:
        tc_q = float(out_pre["th"][ny1 * 4, nx1 * 4])
        jq = float(physics.log_i0(out_pre["ky" if is_y else "kx"][ny1 * 4, nx1 * 4]))
        jp = jp_y if is_y else jp_x
        js = float(physics.log_i0(seam_k))
        fc = (1.5 / jp + 1.0 / js) / (1.5 / jp + 1.0 / js + 1.5 / jq)
        c0 = center + fc * float(physics.wrap_angle(tc_q - center))
        off_t = (np.arange(4, dtype=np.float64) - 1.5) / 4.0
        if not is_y:
            tp = float(out_pre["th"][((ny1 + 1) % n1) * 4, nx1 * 4])
            tm = float(out_pre["th"][((ny1 - 1) % n1) * 4, nx1 * 4])
            sl = 0.5 * (float(physics.wrap_angle(tp - tc_q)) - float(physics.wrap_angle(tm - tc_q)))
        else:
            tp = float(out_pre["th"][ny1 * 4, ((nx1 + 1) % n1) * 4])
            tm = float(out_pre["th"][ny1 * 4, ((nx1 - 1) % n1) * 4])
            sl = 0.5 * (float(physics.wrap_angle(tp - tc_q)) - float(physics.wrap_angle(tm - tc_q)))
        return c0 + off_t * sl
    br = _ghost_l1(False, 8, 9, float(out_pre["kx"][y0, x0 + 3]))
    bu = _ghost_l1(True, 7, 8, float(out_pre["ky"][y0 - 1, x0]))
    bd = _ghost_l1(True, 9, 8, float(out_pre["ky"][y0 + 3, x0]))
    kkt_post = physics.weighted_kkt_residual_4x4(center, patch, bl, br, bu, bd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, True)
    check(kkt_post <= 1e-13, f"post-rebuild physical seam KKT residual too large: {kkt_post}")


def test_zero_omission_persistent_frame_memory_accounting() -> None:
    """Verify via live stack-frame introspection that ZERO persistent NumPy arrays are omitted in either solver."""
    import inspect

    def _sum_frame_ndarrays(f_locals: dict, exclude_keys: tuple[str, ...]) -> int:
        seen: set[int] = set()
        total = 0

        def _walk(obj) -> None:
            nonlocal total
            if isinstance(obj, np.ndarray):
                oid = id(obj)
                if oid not in seen:
                    seen.add(oid)
                    total += int(obj.nbytes)
            elif isinstance(obj, dict):
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _walk(v)

        for k, v in f_locals.items():
            if k in exclude_keys:
                continue
            _walk(v)
        return total

    for kind in ("uniform", "slab"):
        L = 64
        med = physics.LivingMedium(L, kind, 22.0 if kind == "slab" else 14.5, 7.5 if kind == "slab" else 14.5, interface_x=34 if kind == "slab" else -1)
        rng = worlds.rng_stream(5100777, worlds.DOMAIN_SIM_INIT)
        th0, v0 = physics.init_wave_packet_unidirectional(L, 24.0, 32.0, 1.25, 4.2, 5.0, 0.30, 0.08, med.j_eq_fast, 1.0)
        kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.04)

        # 1. Inspect run_sparse_3level_living frame mid-stepping (after transition steps have executed!)
        sparse_diffs: list[int] = []
        orig_log_i0 = physics.log_i0

        def _spy_sparse(k):
            fr = inspect.currentframe()
            in_step = False
            while fr is not None:
                if fr.f_code.co_name == "_step_sparse_once":
                    in_step = True
                if fr.f_code.co_name == "run_sparse_3level_living":
                    # Check frame during physics stepping (after _run_transition_step & init have returned)
                    fl = fr.f_locals
                    if in_step and fl.get("state_bytes_trace") and ("th0" not in fl):
                        actual = _sum_frame_ndarrays(fl, ("tree_trace", "forced_tree_trace", "gt_snapshots"))
                        reported = int(fl["_current_state_bytes"]())
                        sparse_diffs.append(actual - reported)
                    break
                fr = fr.f_back
            return orig_log_i0(k)

        physics.log_i0 = _spy_sparse  # type: ignore[assignment]
        try:
            out_s = physics.run_sparse_3level_living(
                th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 16, "weighted_kirchhoff_kn", record_tree_trace=False
            )
        finally:
            physics.log_i0 = orig_log_i0  # type: ignore[assignment]
        check(len(sparse_diffs) > 0, f"failed to sample sparse stepping frame ({kind})")
        check(max(abs(d) for d in sparse_diffs) == 0, f"sparse frame uncounted bytes ({kind}): {sparse_diffs[:5]}")
        check(out_s["invariants_ok"] is True, f"sparse invariants failed ({kind})")

        # 2. Inspect run_fine_gt_2d frame mid-stepping
        fine_diffs: list[int] = []

        def _spy_fine(k):
            fr = inspect.currentframe()
            while fr is not None:
                if fr.f_code.co_name == "run_fine_gt_2d":
                    fl = fr.f_locals
                    if ("th0" not in fl) and ("state_bytes" in fl):
                        actual = _sum_frame_ndarrays(fl, ("snaps",))
                        reported = int(fl["state_bytes"])
                        fine_diffs.append(actual - reported)
                    break
                fr = fr.f_back
            return orig_log_i0(k)

        physics.log_i0 = _spy_fine  # type: ignore[assignment]
        try:
            physics.run_fine_gt_2d(th0, v0, kx0, ky0, med, 1.0, 0.02, 0.30, 0.04, 12, record_snapshots=False)
        finally:
            physics.log_i0 = orig_log_i0  # type: ignore[assignment]
        check(len(fine_diffs) > 0, f"failed to sample fine stepping frame ({kind})")
        check(max(abs(d) for d in fine_diffs) == 0, f"fine frame uncounted bytes ({kind}): {fine_diffs[:5]}")


def test_holm_bonferroni_and_sign_test_exact() -> None:
    check(abs(score.exact_sign_test_one_sided(8, 0) - 1.0 / 256.0) <= 1e-15, "8W/0L sign test error")
    check(abs(score.exact_sign_test_one_sided(12, 0) - 1.0 / 4096.0) <= 1e-15, "12W/0L sign test error")
    check(abs(score.exact_sign_test_one_sided(16, 0) - 1.0 / 65536.0) <= 1e-15, "16W/0L sign test error")
    adj = score.holm_bonferroni({"a": 0.004, "b": 0.004, "c": 0.015, "d": 0.04, "e": 0.2})
    check(abs(adj["a"] - 0.020) <= 1e-15 and abs(adj["b"] - 0.020) <= 1e-15, f"Holm step-down error: {adj}")
    check(adj["c"] >= adj["b"] and adj["d"] >= adj["c"] and adj["e"] >= adj["d"], "Holm monotonicity violated")


def main() -> None:
    tests = [
        test_split_and_stream_disjointness_rng_free,
        test_gate1_spot_panel_and_tree_ode,
        test_multilevel_tree_exact_momentum_conservation,
        test_weighted_heterogeneous_4x4_kirchhoff_optimality,
        test_equal_dof_forced_tree_trace_and_2stage_kinetic_injection,
        test_tree_trace_lifecycle_and_dwell_exact_accounting,
        test_final_step_l0_l1_and_l1_l2_merge_projection_and_dof,
        test_2to1_graded_tree_balance_and_mass_invariant,
        test_simultaneous_heterogeneous_split_order_and_seam_consistency,
        test_zero_omission_persistent_frame_memory_accounting,
        test_holm_bonferroni_and_sign_test_exact,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
