"""Deterministic unit tests for Experiment MS-2 (inertial_wave_handoff).

Uses explicit runtime `check()` guards instead of `assert` so all assertions execute identically
under both `python3 -B` and `python3 -B -O`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.inertial_wave_handoff import physics, score, worlds


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_split_disjointness_and_counts() -> None:
    d = worlds.verify_split_disjointness()
    check(d["overlap_count"] == 0, f"overlap: {d}")
    check(d["stream_overlap_count"] == 0, f"stream_overlap: {d}")
    check(d["retired_overlap_count"] == 0, f"retired_overlap: {d}")
    check(d["retired_sealed_seeds_count"] == 8, f"retired_count: {d}")
    check(d["dev_count"] == 3 + 8 + 8 + 8, f"dev_count: {d}")
    check(d["sealed_count"] == 3 + 16 + 24 + 18, f"sealed_count: {d}")
    # RNG-free verification of all derived (seed, domain) stream identities & retired seed exclusion
    dev_s = worlds.stream_identities_for_split("dev")
    sealed_s = worlds.stream_identities_for_split("sealed")
    check(len(dev_s) == 3 * 1 + 8 * 3 + 8 * 2 + 8 * 2, f"dev_streams={len(dev_s)}")
    check(len(sealed_s) == 3 * 1 + 16 * 3 + 24 * 2 + 18 * 2, f"sealed_streams={len(sealed_s)}")
    check(len(set(dev_s) & set(sealed_s)) == 0, "DEV/SEALED derived stream collision!")
    retired = set(worlds.RETIRED_SEALED_SEEDS)
    check(retired == set(range(4200101, 4200109)), f"unexpected retired set: {retired}")
    check(len({s for s, _ in sealed_s} & retired) == 0, "retired seed found in SEALED streams!")
    check(len({s for s, _ in dev_s} & retired) == 0, "retired seed found in DEV streams!")


def test_gate1_spot_panel_and_ode_invariants() -> None:
    sp = physics.run_gate1_spot_panel()
    check(sp["law1_lyap_err"] <= 1e-10, f"law1_lyap_err={sp['law1_lyap_err']}")
    check(sp["law2_mom_err"] <= 1e-13 and sp["law2_pyth_err"] <= 1e-13, f"law2={sp}")
    check(
        sp["law3_hierarchy_ok"] is True
        and sp["law3_sum_sq_err"] <= 1e-13
        and sp["law3_rec_max_err"] <= 1e-13
        and sp["law3_e_kirch_full"] <= 1e-26,
        f"law3={sp}",
    )
    check(sp["law4_env_err"] <= 1e-13, f"law4={sp['law4_env_err']}")
    check(sp["law5_para_erasure"] < 1e-12 and abs(sp["law5_under_ratio"] - 1.0) <= 5e-2, f"law5={sp}")
    check(
        sp["law6_drift_living"] < 0.0 and sp["law6_bruising_margin"] >= -1e-15 and sp["law6_drift_frozen"] == 0.0,
        f"law6={sp}",
    )
    check(sp["law7_mom_balance_err"] <= 1e-14, f"law7={sp['law7_mom_balance_err']}")
    check(sp["law8_pure_vel_defect"] > 0.0, f"law8={sp['law8_pure_vel_defect']}")
    check(sp["law9_quad_err"] <= 1e-14 and sp["law9_xy_gap"] > 0.0, f"law9={sp}")
    check(sp["law10_kirch_err"] <= 1e-14 and sp["law10_maxwell_ordered"] is True, f"law10={sp}")

    w = worlds.build_gate1_worlds("dev")[0]
    r = physics.run_gate1_ode_world(w)
    check(r["symp_max_mom_drift"] <= 1e-12, f"symp_mom={r['symp_max_mom_drift']}")
    check(0.20 <= r["symp_refine_ratio"] <= 0.30, f"symp_ref={r['symp_refine_ratio']}")
    check(0.20 <= r["liv_refine_ratio"] <= 0.30, f"liv_ref={r['liv_refine_ratio']}")
    check(r["liv_min_dL"] >= -1e-12, f"min_dL={r['liv_min_dL']}")
    check(r["liv_f_neg_steps"] > 0 and r["liv_f_pos_steps"] > 0, f"f_osc={r}")
    check(r["restore_diff"] == 0.0, f"restore_diff={r['restore_diff']}")


def test_mixed_cf_interface_exact_momentum_conservation() -> None:
    """Verify exact discrete Newton's 3rd law momentum conservation across mixed Coarse/Fine seams
    when h1_pin = 0, tau_drive = 0, gamma = 0 (Lean Theorem 7 numerical verification!)."""
    rng = np.random.default_rng(4100777)
    side_l, b = 32, 4
    r_eff = 14.5
    k_eq = physics.find_u1_clr_equilibrium(r_eff, 1.0)
    j_eq = physics.log_i0(k_eq)
    th0, v0 = physics._init_wave_packet_unidirectional(side_l, 10.0, 16.0, 1.1, 2.4, 3.4, 0.38, 0.05, j_eq, 1.0)
    kx0, ky0 = physics._init_living_bonds(rng, th0, 0.0, r_eff, 0.05)
    out = physics.run_inertial_hybrid_2d(
        th0, v0, kx0, ky0, b, 1.0, 0.0, r_eff, 0.25, 0.0, 0.0, 0.0, 0.04, 80, "kirchhoff_kinetic_neutral", is_wave_packet=True
    )
    p0 = float(np.sum(v0))
    p1 = float(np.sum(out["v"]))
    check(abs(p1 - p0) <= 1e-11, f"Mixed CF momentum drift too large: {abs(p1 - p0)}")


def test_equal_dof_matched_mask_and_kinetic_neutrality() -> None:
    """Verify forced_mask_trace enforces bit-exact equal DOF for both rigid_matched_mask and
    kirchhoff_full_matched_mask, and verify exact kinetic neutrality Delta T_kin == 0 for
    kirchhoff_kinetic_neutral vs positive kinetic injection Delta T_kin > 0 for kirchhoff_full."""
    w = worlds.build_gate4_worlds("dev")[0]
    rec, _ = physics.run_gate4_world(w)
    kn = rec["modes"]["kirchhoff_kinetic_neutral"]
    rm = rec["modes"]["rigid_matched_mask"]
    kfm = rec["modes"]["kirchhoff_full_matched_mask"]
    for name, other in (("rigid_matched_mask", rm), ("kirchhoff_full_matched_mask", kfm)):
        check(abs(kn["mean_active_dof"] - other["mean_active_dof"]) <= 1e-15, f"{name} mean_dof mismatch")
        check(abs(kn["peak_active_dof"] - other["peak_active_dof"]) <= 1e-15, f"{name} peak_dof mismatch")
        check(abs(kn["final_active_dof"] - other["final_active_dof"]) <= 1e-15, f"{name} final_dof mismatch")
        check(kn["n_splits"] == other["n_splits"], f"{name} n_splits mismatch")
        check(kn["n_merges"] == other["n_merges"], f"{name} n_merges mismatch")
        check(kn["cfc_blocks"] == other["cfc_blocks"], f"{name} cfc_blocks mismatch")
    check(kn["max_split_kin_jump"] <= 1e-12, f"kn max_split_kin_jump={kn['max_split_kin_jump']}")
    check(rm["max_split_kin_jump"] <= 1e-12, f"rm max_split_kin_jump={rm['max_split_kin_jump']}")
    check(kfm["mean_split_kin_jump"] > 0.0, f"kfm mean_split_kin_jump={kfm['mean_split_kin_jump']}")


def test_cfc_and_dwell_exact_trace_accounting() -> None:
    """Independently reconstruct Coarse->Fine->Coarse completed cycles (including F->C->F->C!)
    and minimum dwell times directly from mask_trace, verifying exact match with simulator telemetry."""
    w = worlds.build_gate4_worlds("dev")[0]
    r_eff = float(w["r_eff"])
    j_eq = physics.log_i0(physics.find_u1_clr_equilibrium(r_eff, 1.0))
    rng = worlds.rng_stream(int(w["seed"]), worlds.DOMAIN_SIM_INIT)
    th0, v0 = physics._init_wave_packet_unidirectional(
        32, w["x0"], w["y0"], w["amp"], w["sigma_x"], w["sigma_y"], w["kx0"], w["ky0"], j_eq, 1.0
    )
    kx0, ky0 = physics._init_living_bonds(rng, th0, 0.0, r_eff, w["k_pert"])
    out = physics.run_inertial_hybrid_2d(
        th0, v0, kx0, ky0, 4, 1.0, w["gamma"], r_eff, w["eta_k"], 0.0, 0.0, 0.0,
        w["dt"], w["n_steps"], "kirchhoff_kinetic_neutral", is_wave_packet=True, record_mask_trace=True
    )
    mtr = out["mask_trace"]
    steps = sorted(mtr.keys())
    check(steps[0] == -1, "mask_trace must start at step -1")
    prev = mtr[-1]
    m_side = prev.shape[0]
    # Independent state machine per block:
    # 0 = never coarse yet (started fine), 1 = seen coarse, 2 = seen coarse->fine, 3 = completed C->F->C
    state = np.where(~prev, 1, 0)
    last_sw = np.full((m_side, m_side), -1, dtype=np.int64)
    dwells = []
    for s in steps[1:]:
        cur = mtr[s]
        for by in range(m_side):
            for bx in range(m_side):
                if cur[by, bx] != prev[by, bx]:
                    dwells.append(int(s - last_sw[by, bx]))
                    last_sw[by, bx] = s
                    if cur[by, bx]:  # split C -> F
                        if state[by, bx] == 1:
                            state[by, bx] = 2
                    else:  # merge F -> C
                        if state[by, bx] == 0:
                            state[by, bx] = 1
                        elif state[by, bx] == 2:
                            state[by, bx] = 3
        prev = cur
    rec_cfc = int(np.sum(state == 3))
    rec_min_dwell = int(min(dwells)) if dwells else int(w["n_steps"])
    check(rec_cfc == out["cfc_blocks"], f"CFC mismatch: trace={rec_cfc} vs sim={out['cfc_blocks']}")
    check(rec_min_dwell == out["min_dwell"], f"min_dwell mismatch: trace={rec_min_dwell} vs sim={out['min_dwell']}")
    check(rec_min_dwell >= 8, f"Initial/subsequent dwell violated min_dwell=8: got {rec_min_dwell}")


def test_final_step_merge_bond_projection_and_dof() -> None:
    """Verify that a merge occurring on the VERY LAST step projects coarse interior bonds and
    coarse-coarse seam bonds onto returned kx/ky and updates final_active_dof from returned is_fine
    while preserving integration-time mean_active_dof."""
    side_l, b, m_side = 32, 4, 8
    r_eff = 14.5
    k_eq = physics.find_u1_clr_equilibrium(r_eff, 1.0)
    rng = np.random.default_rng(4100777)
    th0 = np.zeros((side_l, side_l), dtype=np.float64)
    v0 = np.zeros((side_l, side_l), dtype=np.float64)
    # Distinct heterogeneous fine bonds so pre-merge fine bonds differ sharply from block means
    kx0 = k_eq + rng.uniform(-0.8, 0.8, size=(side_l, side_l))
    ky0 = k_eq + rng.uniform(-0.8, 0.8, size=(side_l, side_l))

    init_mask = np.zeros((m_side, m_side), dtype=bool)
    init_mask[2, 2] = True
    init_mask[2, 3] = True
    init_mask[3, 2] = True
    final_mask = np.zeros((m_side, m_side), dtype=bool)
    # n_steps = 8, split_interval = 4 => checks at step 3 (keep fine) and step 7 (final-step merge!)
    forced = {-1: init_mask.copy(), 3: init_mask.copy(), 7: final_mask.copy()}
    out = physics.run_inertial_hybrid_2d(
        th0, v0, kx0, ky0, b, 1.0, 0.1, r_eff, 0.0, 0.0, 0.0, 0.0,
        0.05, 8, "kirchhoff_kinetic_neutral", is_wave_packet=True, forced_mask_trace=forced
    )
    check(not np.any(out["is_fine"]), "All blocks must be coarse after final-step merge")
    expected_final_dof = float(m_side * m_side) / float(side_l * side_l)
    expected_mean_dof = float(3 * b * b + (m_side * m_side - 3)) / float(side_l * side_l)
    check(abs(out["final_active_dof"] - expected_final_dof) <= 1e-15, f"final_dof={out['final_active_dof']}")
    check(abs(out["mean_active_dof"] - expected_mean_dof) <= 1e-15, f"mean_dof={out['mean_active_dof']}")
    # Interior coarse bonds inside merged blocks (2,2), (2,3), (3,2) must equal their pre-merge means (eta_k = 0)
    for by, bx in ((2, 2), (2, 3), (3, 2)):
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        exp_kxi = float(np.mean(kx0[ys, bx * b : (bx + 1) * b - 1]))
        exp_kyi = float(np.mean(ky0[by * b : (by + 1) * b - 1, xs]))
        check(
            float(np.max(np.abs(out["kx"][ys, bx * b : (bx + 1) * b - 1] - exp_kxi))) <= 1e-14,
            f"Stale interior kx in block ({by},{bx})",
        )
        check(
            float(np.max(np.abs(out["ky"][by * b : (by + 1) * b - 1, xs] - exp_kyi))) <= 1e-14,
            f"Stale interior ky in block ({by},{bx})",
        )
    # Coarse-coarse seams between newly merged adjacent blocks (2,2)-(2,3) and (2,2)-(3,2) must equal seam mean
    exp_kxb = float(np.mean(kx0[2 * b : 3 * b, 3 * b - 1]))
    exp_kyb = float(np.mean(ky0[3 * b - 1, 2 * b : 3 * b]))
    check(
        float(np.max(np.abs(out["kx"][2 * b : 3 * b, 3 * b - 1] - exp_kxb))) <= 1e-14,
        "Stale horizontal coarse-coarse seam kx after final-step merge",
    )
    check(
        float(np.max(np.abs(out["ky"][3 * b - 1, 2 * b : 3 * b] - exp_kyb))) <= 1e-14,
        "Stale vertical coarse-coarse seam ky after final-step merge",
    )


def test_unidirectional_wave_packet_moves_forward() -> None:
    """Verify 2D FFT positive-branch initializer moves cleanly in +x without backward echo."""
    r_eff = 14.5
    j_eq = physics.log_i0(physics.find_u1_clr_equilibrium(r_eff, 1.0))
    th0, v0 = physics._init_wave_packet_unidirectional(32, 8.0, 16.0, 1.2, 2.3, 3.5, 0.40, 0.0, j_eq, 1.0)
    kx0 = np.full((32, 32), physics.find_u1_clr_equilibrium(r_eff, 1.0))
    ky0 = kx0.copy()
    gt = physics.run_inertial_hybrid_2d(
        th0, v0, kx0, ky0, 4, 1.0, 0.015, r_eff, 0.30, 0.0, 0.0, 0.0, 0.05, 160, "fine_gt", is_wave_packet=True
    )
    _, cx0 = physics._estimate_packet_center(th0, v0, j_eq, 1.0)
    _, cx1 = physics._estimate_packet_center(gt["th"], gt["v"], j_eq, 1.0)
    dx_fwd = (cx1 - cx0) % 32.0
    check(4.0 <= dx_fwd <= 16.0, f"Unexpected wave packet forward travel: {dx_fwd}")


def test_holm_bonferroni_and_sign_test_exact() -> None:
    check(abs(score.exact_sign_test_one_sided(8, 0) - 1.0 / 256.0) <= 1e-15, "sign test 8/0")
    check(abs(score.exact_sign_test_one_sided(6, 0) - 1.0 / 64.0) <= 1e-15, "sign test 6/0")
    adj = score.holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.04})
    check(abs(adj["a"] - 0.03) <= 1e-15 and abs(adj["b"] - 0.04) <= 1e-15 and abs(adj["c"] - 0.04) <= 1e-15, f"holm={adj}")


def main() -> None:
    tests = [
        test_split_disjointness_and_counts,
        test_gate1_spot_panel_and_ode_invariants,
        test_mixed_cf_interface_exact_momentum_conservation,
        test_equal_dof_matched_mask_and_kinetic_neutrality,
        test_cfc_and_dwell_exact_trace_accounting,
        test_final_step_merge_bond_projection_and_dof,
        test_unidirectional_wave_packet_moves_forward,
        test_holm_bonferroni_and_sign_test_exact,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
