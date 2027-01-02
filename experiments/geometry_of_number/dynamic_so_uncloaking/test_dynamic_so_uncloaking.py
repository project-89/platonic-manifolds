"""Unit tests for Experiment R-J23 (strictly DEV seeds only — zero sealed-band access)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from .physics import (
    K_STAR,
    R_u1_cf,
    compiler_and_runtime_provenance,
    count_short_cycles_and_girth,
    evolve_so_living_stage,
    evolve_so_naive_reference,
    hex6_holonomy_baseline,
    hex6_holonomy_reference,
    solve_K_star,
)
from .run import PROOF_DIR, PRE_RUN_BUNDLE_FILES, REPO_ROOT
from .score import exact_paired_sign_flip_p, exact_sign_test_p, holm_bonferroni
from .worlds import (
    CONF_SEED_HI,
    CONF_SEED_LO,
    DEV_SEED_HI,
    DEV_SEED_LO,
    DT_PROD,
    ETA_K,
    R_EFF_BASE,
    R_EFF_HIGH_NOISE,
    build_buried_3d_cubic,
    build_buried_diamond_111,
    build_nonstationary_3d_cubic,
    build_symplectic_w4_cracked,
    build_symplectic_w5_intact,
    build_tasks,
    derived_rng,
    rand_so_batch,
    symplectic_w4_base,
    symplectic_w5_base,
)


def test_seed_splits_disjoint_and_stream_id_guard() -> None:
    smoke = build_tasks("smoke")
    conf = build_tasks("confirm")
    smoke_seeds = {t.seed for t in smoke}
    conf_seeds = {t.seed for t in conf}
    assert len(smoke_seeds) == len(smoke)
    assert len(conf_seeds) == len(conf)
    assert smoke_seeds.isdisjoint(conf_seeds)
    assert all(DEV_SEED_LO <= s <= DEV_SEED_HI for s in smoke_seeds)
    assert all(CONF_SEED_LO <= s <= CONF_SEED_HI for s in conf_seeds)
    assert DEV_SEED_HI < CONF_SEED_LO
    # Ensure stream_id < 1 is rejected (strictly DEV seed used!)
    with pytest.raises(ValueError):
        derived_rng(DEV_SEED_LO, 0)
    with pytest.raises(ValueError):
        derived_rng(DEV_SEED_LO, -5)
    # Distinct positive stream IDs on DEV seed yield distinct streams
    r1 = derived_rng(DEV_SEED_LO + 7, 1).standard_normal(8)
    r2 = derived_rng(DEV_SEED_LO + 7, 2).standard_normal(8)
    assert not np.allclose(r1, r2)


def test_symplectic_w4_and_w5_exact_girth_eight() -> None:
    n4, e4 = symplectic_w4_base()
    assert n4 == 170 and len(e4) == 425
    c4 = count_short_cycles_and_girth(
        np.array([e[0] for e in e4], dtype=np.int64),
        np.array([e[1] for e in e4], dtype=np.int64),
        n4,
    )
    assert c4["girth"] == 8 and c4["n3"] == 0 and c4["n4"] == 0 and c4["tr_a5"] == 0 and c4["is_bipartite"]

    n5, e5 = symplectic_w5_base()
    assert n5 == 312 and len(e5) == 936
    c5 = count_short_cycles_and_girth(
        np.array([e[0] for e in e5], dtype=np.int64),
        np.array([e[1] for e in e5], dtype=np.int64),
        n5,
    )
    assert c5["girth"] == 8 and c5["n3"] == 0 and c5["n4"] == 0 and c5["tr_a5"] == 0 and c5["is_bipartite"]

    # Cracked 2 x W(4) signal graph inherits exact girth = 8
    g = build_symplectic_w4_cracked(6, 8, DEV_SEED_LO + 101, has_seam=True, noise_sigma=0.20)
    sig = g["kind"] == 0
    cs = count_short_cycles_and_girth(g["src"][sig], g["dst"][sig], g["N"])
    assert g["N"] == 340 and cs["girth"] == 8


def test_nonstationary_graph_edge_alignment_and_stationary_control() -> None:
    g_dyn = build_nonstationary_3d_cubic(8, 8, 4, 6, 8, DEV_SEED_LO + 201, noise_sigma=0.25, stationary_control=False)
    assert g_dyn["R1"].shape == g_dyn["R2"].shape
    # Persistent bulk (kind==0) and clutter (kind==3) are identical between R1 and R2
    assert np.array_equal(g_dyn["R1"][g_dyn["kind"] == 0], g_dyn["R2"][g_dyn["kind"] == 0])
    assert np.array_equal(g_dyn["R1"][g_dyn["kind"] == 3], g_dyn["R2"][g_dyn["kind"] == 3])
    # Crack A (kind==1) and Crack B (kind==2) actually change between R1 and R2
    assert not np.allclose(g_dyn["R1"][g_dyn["kind"] == 1], g_dyn["R2"][g_dyn["kind"] == 1])
    assert not np.allclose(g_dyn["R1"][g_dyn["kind"] == 2], g_dyn["R2"][g_dyn["kind"] == 2])

    g_stat = build_nonstationary_3d_cubic(8, 8, 4, 6, 8, DEV_SEED_LO + 202, noise_sigma=0.25, stationary_control=True)
    assert np.array_equal(g_stat["R1"], g_stat["R2"])


def test_cpp_kernel_and_hex6_parity_and_chunk_invariance() -> None:
    prov = compiler_and_runtime_provenance()
    assert prov["cxx_compiler"] and prov["cxx_version"]
    for D in (8, 16):
        g = build_buried_3d_cubic(4, 3, 2, 4, D, DEV_SEED_LO + 300 + D, has_seam=True, noise_sigma=0.20)
        U0 = rand_so_batch(derived_rng(DEV_SEED_LO + 300 + D, 50), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        ref = evolve_so_naive_reference(g["src"], g["dst"], g["R"], U0, K0, 0.5, DT_PROD, float(D), ETA_K, R_EFF_BASE)
        c1 = evolve_so_living_stage(g["src"], g["dst"], g["R"], U0, K0, 0.5, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=1)
        c4 = evolve_so_living_stage(g["src"], g["dst"], g["R"], U0, K0, 0.5, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=4)
        assert float(np.max(np.abs(c1["U"] - ref["U"]))) <= 1e-13
        assert float(np.max(np.abs(c1["K"] - ref["K"]))) <= 1e-13
        assert float(np.max(np.abs(c1["U"] - c4["U"]))) == 0.0
        assert float(np.max(np.abs(c1["K"] - c4["K"]))) == 0.0

    gd = build_buried_diamond_111(4, 3, 3, 2, 8, DEV_SEED_LO + 350, has_seam=True, noise_sigma=0.15)
    h_ref = hex6_holonomy_reference(gd["src"], gd["dst"], gd["R"], gd["N"], 8)
    h_c1 = hex6_holonomy_baseline(gd["src"], gd["dst"], gd["R"], gd["N"], 8, n_chunks=1)
    h_c4 = hex6_holonomy_baseline(gd["src"], gd["dst"], gd["R"], gd["N"], 8, n_chunks=4)
    assert float(np.max(np.abs(h_c1 - h_ref))) <= 1e-13
    assert float(np.max(np.abs(h_c1 - h_c4))) == 0.0


def test_statistical_helpers_and_kstar_and_lean_receipt() -> None:
    k5 = solve_K_star(R_EFF_BASE)
    k7 = solve_K_star(R_EFF_HIGH_NOISE)
    assert abs(R_u1_cf(k5) - 2.0 * k5 / R_EFF_BASE) <= 1e-13
    assert abs(R_u1_cf(k7) - 2.0 * k7 / R_EFF_HIGH_NOISE) <= 1e-13
    assert exact_paired_sign_flip_p([0.1] * 8) == pytest.approx(1.0 / 256.0)
    assert exact_sign_test_p(10, 10) == pytest.approx(1.0 / 1024.0)
    adj = holm_bonferroni({"a": 0.004, "b": 0.004, "c": 0.02})
    assert adj["a"] == pytest.approx(0.012)
    assert adj["b"] == pytest.approx(0.012)
    assert adj["c"] == pytest.approx(0.02)

    receipt = json.loads((PROOF_DIR / "receipt.json").read_text())
    assert receipt["tier"] == "PROVEN (Lean 4)"
    assert len(receipt["dependencies"]) == 6
    for rel in PRE_RUN_BUNDLE_FILES:
        assert (REPO_ROOT / rel).exists(), f"Missing locked bundle file {rel}"
