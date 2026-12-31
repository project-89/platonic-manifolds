"""Unit, causal-control, and bit-exact repeat-determinism tests for Experiment R-J19 (no bare assert)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (
    DELTA_PHI_SUB,
    DELTA_PHI_SUPER,
    K_STAR,
    R_U1,
    R_U1_ive,
    alpha_from_screening_ratio,
    build_weyl_shortcut_pool,
    evolve_2d_bridge_sheet,
    generate_connected_scrambled_graph,
    laplacian_fiedler_deterministic,
    lean_separatrix_bounds,
    open_2d_lr_conductance,
    periodic_2d_lr_conductance,
    run_ode_gate1,
    total_graph_lr_conductance,
    verify_spot_checks_gate1,
)
from score import holm_bonferroni
from worlds import TaskSpec, assert_disjoint_splits
from physics import evaluate_task


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_disjoint_splits_and_unique_ids() -> None:
    info = assert_disjoint_splits()
    require(info["dev_task_count"] > 0 and info["confirm_task_count"] > info["dev_task_count"], f"Bad split counts: {info}")


def test_gauss_cf_and_lean_bounds() -> None:
    ks = np.linspace(0.0, 3.0, 2000)
    err = float(np.max(np.abs(R_U1(ks) - R_U1_ive(ks))))
    require(err <= 1e-14, f"Gauss CF error too large: {err}")
    b = lean_separatrix_bounds()
    require(0.20 < b["d_cross_lower"] < 0.30, f"Unexpected d_cross_lower: {b}")
    require(b["d_cross_lower"] < b["d_cross_upper"], f"Bad Lean bracket: {b}")
    require(b["cos_subcrit_045"] > 0.80, f"Expected cos(0.45) > 0.8: {b}")


def test_pcg_vs_direct_lu_and_open_conductance() -> None:
    L = 16
    Kh = np.full((L, L - 1), K_STAR)
    Kv_open = np.full((L - 1, L), K_STAR)
    g_open = open_2d_lr_conductance(Kh, Kv_open)
    g_hom = L * K_STAR / float(L - 1)
    require(abs(g_open - g_hom) / g_hom < 1e-12, f"Homogeneous open conductance mismatch: {g_open} vs {g_hom}")

    sc_u, sc_v = build_weyl_shortcut_pool(L)
    sel = np.arange(0, 40)
    Kv_per = np.full((L, L), K_STAR)
    K_sc = np.full(len(sel), 0.3 * K_STAR)
    g_pcg = total_graph_lr_conductance(L, Kh, Kv_per, sc_u[sel], sc_v[sel], K_sc, force_direct=False)
    g_lu = total_graph_lr_conductance(L, Kh, Kv_per, sc_u[sel], sc_v[sel], K_sc, force_direct=True)
    require(abs(g_pcg - g_lu) / g_lu < 1e-10, f"PCG vs LU mismatch: {g_pcg} vs {g_lu}")

    empty = np.empty(0, dtype=np.int64)
    g_per_lu = periodic_2d_lr_conductance(Kh, Kv_per)
    g_per_ref = total_graph_lr_conductance(L, Kh, Kv_per, empty, empty, np.empty(0, dtype=np.float64), force_direct=True)
    require(abs(g_per_lu - g_per_ref) / g_per_ref < 1e-12, f"Periodic LU mismatch: {g_per_lu} vs {g_per_ref}")


def test_gate1_monotone_ascent_both_topologies() -> None:
    for kind, sz, sd in (("2d_weyl", 12, 710_901), ("scrambled", 48, 710_902)):
        r = run_ode_gate1(kind, sz, sd)
        require(r["dF_qtr"] > 0.0, f"{kind}: expected dF > 0, got {r}")
        require(r["mono_violations_qtr"] == 0, f"{kind}: monotonicity violated: {r}")
        require(r["work_auto"] == 0.0, f"{kind}: nonzero work_auto")
        require(r["bal_qtr"] <= 1e-3 and r["rk2_ratio"] <= 0.15, f"{kind}: RK2 balance/order failed: {r}")


def test_living_bridge_causal_separation_and_bit_exact_repeat() -> None:
    L = 32
    sc_u_all, sc_v_all = build_weyl_shortcut_pool(L)
    rng = np.random.default_rng(710_910)
    sel = rng.permutation(len(sc_u_all))[:200]  # deg ~ 0.39
    su, sv = sc_u_all[sel], sc_v_all[sel]

    r_sup1 = evolve_2d_bridge_sheet(L, su, sv, delta_phi=DELTA_PHI_SUPER, living_sc=True, T=45.0, seed=710_911)
    r_sup2 = evolve_2d_bridge_sheet(L, su, sv, delta_phi=DELTA_PHI_SUPER, living_sc=True, T=45.0, seed=710_911)
    require(r_sup1 == r_sup2, f"Non-deterministic 2D bridge evolution: {r_sup1} != {r_sup2}")
    require(r_sup1["g_rel"] < 0.01 and r_sup1["cross_k_rel"] < 0.01 and r_sup1["intra_k_rel"] > 0.95, f"Expected clean uncloaking: {r_sup1}")

    r_dec = evolve_2d_bridge_sheet(L, su, sv, delta_phi=DELTA_PHI_SUB, living_sc=True, weaken_wall=0.35, T=45.0, seed=710_911)
    require(r_dec["wall_k_rel"] > 0.95 and r_dec["cross_k_rel"] > 0.98, f"Expected decoy healing: {r_dec}")

    r_frz = evolve_2d_bridge_sheet(L, su, sv, delta_phi=DELTA_PHI_SUPER, living_sc=False, T=45.0, seed=710_911)
    require(r_frz["g_rel"] > 5.0, f"Expected frozen shortcuts to cloak: {r_frz}")


def test_gate3_scrambled_determinism_and_rayleigh() -> None:
    t = TaskSpec(
        gate="gate3",
        world_id="unit_g3_mod",
        seed=710_920,
        params={"N": 128, "regime": "mod_low", "d_avg": 10.0, "d_out": 0.25, "delta_phi": DELTA_PHI_SUPER, "init_mode": "fiedler", "rep": 0},
    )
    row1, _ = evaluate_task(t)
    row2, _ = evaluate_task(t)
    require(row1 == row2, f"Non-deterministic Gate 3 evaluation: {row1} != {row2}")
    require(row1["rayleigh_ok"], f"Rayleigh bound failed: {row1}")
    require(row1["cleaved"] and row1["cross_k"] < 0.02 and row1["intra_k"] > 0.98, f"Expected modular cleavage: {row1}")

    t_rand = TaskSpec(
        gate="gate3",
        world_id="unit_g3_rand",
        seed=710_920,
        params={"N": 128, "regime": "mod_low_rand_init", "d_avg": 10.0, "d_out": 0.25, "delta_phi": DELTA_PHI_SUPER, "init_mode": "random_balanced", "rep": 0},
    )
    row_rand, _ = evaluate_task(t_rand)
    require((not row_rand["cleaved"]) and row_rand["cross_k"] > 0.95, f"Expected random-init zero cleavage: {row_rand}")

    t_er = TaskSpec(
        gate="gate3",
        world_id="unit_g3_er",
        seed=710_921,
        params={"N": 128, "regime": "er_null", "d_avg": 10.0, "d_out": 5.0, "delta_phi": DELTA_PHI_SUPER, "init_mode": "fiedler", "rep": 0},
    )
    row_er, _ = evaluate_task(t_er)
    require((not row_er["cleaved"]) and row_er["cross_k"] > 0.95, f"Expected ER null zero false cleavage: {row_er}")


def test_holm_bonferroni_exactness() -> None:
    p = {"a": 0.001, "b": 0.02, "c": 0.04}
    h = holm_bonferroni(p)
    require(abs(h["a"] - 0.003) < 1e-12 and abs(h["b"] - 0.04) < 1e-12 and abs(h["c"] - 0.04) < 1e-12, f"Bad Holm: {h}")


def main() -> None:
    tests = [
        test_disjoint_splits_and_unique_ids,
        test_gauss_cf_and_lean_bounds,
        test_pcg_vs_direct_lu_and_open_conductance,
        test_gate1_monotone_ascent_both_topologies,
        test_living_bridge_causal_separation_and_bit_exact_repeat,
        test_gate3_scrambled_determinism_and_rayleigh,
        test_holm_bonferroni_exactness,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} R-J19 UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
