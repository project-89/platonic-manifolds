"""Unit tests for Experiment R-J22 (run under both python3 -B -O and python3 -B)."""
from __future__ import annotations

import numpy as np
import pytest

from .physics import (
    K_STAR,
    R_EFF,
    active_topology_stats,
    compute_auroc,
    count_short_cycles,
    detachment_and_cluster_stats,
    effective_conductance,
    evolve_so_living_pulse,
    evolve_so_naive_reference,
    evolve_so_rk2,
    hex6_holonomy_baseline,
    oracle_best_f1,
    square_holonomy_baseline,
    triangle_holonomy_baseline,
)
from .run import (
    G_HOM_2D_RIM,
    G_HOM_DIA100_INT,
    G_HOM_DIA100_RIM,
    G_HOM_DIA111_INT,
    G_HOM_DIA111_RIM,
    PRE_RUN_BUNDLE_FILES,
    REPO_ROOT,
    compute_pre_run_bundle_sha256,
    g_hom_3d_rim,
)
from .score import (
    exact_paired_sign_flip_p,
    exact_sign_test_p,
    exact_two_sample_perm_less_p,
    holm_bonferroni,
)
from .worlds import (
    CONF_SEED_HI,
    CONF_SEED_LO,
    DERIVED_SEED_SCHEME,
    DEV_SEED_HI,
    DEV_SEED_LO,
    build_buried_3d_cubic,
    build_buried_diamond_100,
    build_buried_diamond_111,
    build_heterogeneous_atlas,
    build_task_list,
    derived_rng,
    rand_so_batch,
)


def test_seed_splits_disjoint_and_exact_counts() -> None:
    assert DEV_SEED_HI < CONF_SEED_LO
    assert CONF_SEED_LO >= 1_110_000
    smoke = build_task_list("smoke")
    conf = build_task_list("confirm")
    assert len(smoke) == 29
    assert len(conf) == 112
    assert all(DEV_SEED_LO <= t.seed <= DEV_SEED_HI for t in smoke)
    assert all(CONF_SEED_LO <= t.seed <= CONF_SEED_HI for t in conf)
    assert len({(t.subgate, t.seed) for t in smoke}) == len(smoke)
    assert len({(t.subgate, t.seed) for t in conf}) == len(conf)
    # Derived SeedSequence streams are deterministic and independent across stream_ids (strictly DEV seed!)
    a1 = derived_rng(1_019_999, 108).standard_normal(8)
    a2 = derived_rng(1_019_999, 108).standard_normal(8)
    b1 = derived_rng(1_019_999, 116).standard_normal(8)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, b1)
    assert DERIVED_SEED_SCHEME == "SeedSequence([seed, stream_id])"


def test_girth6_diamond_111_and_100_exact_short_cycles_and_ghom() -> None:
    g111 = build_buried_diamond_111(8, 4, 4, 0, 8, 1_019_001, has_seam=False)
    cyc111 = count_short_cycles(g111["src"], g111["dst"], g111["N"])
    assert g111["N"] == 256
    assert cyc111 == {"n3": 0, "n4": 0, "tr_a5": 0, "is_bipartite": True}
    deg111 = np.bincount(np.concatenate([g111["src"], g111["dst"]]), minlength=256)
    assert int(np.max(deg111)) == 4 and int(np.min(deg111)) == 3
    gh_r = effective_conductance(g111["src"], g111["dst"], np.full(len(g111["src"]), K_STAR), 256, g111["rim_left"], g111["rim_right"])
    gh_i = effective_conductance(g111["src"], g111["dst"], np.full(len(g111["src"]), K_STAR), 256, g111["int_left"], g111["int_right"])
    assert abs(gh_r - G_HOM_DIA111_RIM) / G_HOM_DIA111_RIM <= 1e-12
    assert abs(gh_i - G_HOM_DIA111_INT) / G_HOM_DIA111_INT <= 1e-12

    g100 = build_buried_diamond_100(4, 4, 2, 0, 8, 1_019_002, has_seam=False)
    cyc100 = count_short_cycles(g100["src"], g100["dst"], g100["N"])
    assert g100["N"] == 256
    assert cyc100 == {"n3": 0, "n4": 0, "tr_a5": 0, "is_bipartite": True}
    gh100_r = effective_conductance(g100["src"], g100["dst"], np.full(len(g100["src"]), K_STAR), 256, g100["rim_left"], g100["rim_right"])
    gh100_i = effective_conductance(g100["src"], g100["dst"], np.full(len(g100["src"]), K_STAR), 256, g100["int_left"], g100["int_right"])
    assert abs(gh100_r - G_HOM_DIA100_RIM) / G_HOM_DIA100_RIM <= 1e-12
    assert abs(gh100_i - G_HOM_DIA100_INT) / G_HOM_DIA100_INT <= 1e-12


def test_square_holonomy_detects_3d_cubic_but_is_blind_on_girth6_diamond() -> None:
    # On clean zero-clutter 3D cubic, every edge lies in a flat square -> square_holonomy == 1.0
    g3 = build_buried_3d_cubic(4, 4, 4, 0, 8, 1_019_003, has_seam=False)
    sq3 = square_holonomy_baseline(g3["src"], g3["dst"], g3["R"], g3["N"], 8)
    assert float(np.min(sq3)) > 0.999999
    # On clean zero-clutter Dia111 (girth 6), ZERO 3/4-cycles exist -> -1.0, while hex6 == 1.0!
    gd = build_buried_diamond_111(8, 4, 4, 0, 8, 1_019_004, has_seam=False)
    sqd = square_holonomy_baseline(gd["src"], gd["dst"], gd["R"], gd["N"], 8)
    trd = triangle_holonomy_baseline(gd["src"], gd["dst"], gd["R"], gd["N"], 8)
    hxd = hex6_holonomy_baseline(gd["src"], gd["dst"], gd["R"], gd["N"], 8)
    assert float(np.max(sqd)) == -1.0
    assert float(np.max(trd)) == -1.0
    assert float(np.min(hxd)) > 0.999999


def test_cpp_kernel_exact_parity_and_chunk_bit_invariance() -> None:
    rng = np.random.default_rng(1_019_010)
    for D in (8, 16, 20):
        g = build_buried_3d_cubic(4, 4, 4, 8, D, 1_019_010 + D, has_seam=True)
        U0 = rand_so_batch(rng, g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        ref = evolve_so_naive_reference(g["src"], g["dst"], g["R"], U0, K0, 0.25, 0.025, float(D), 0.30, R_EFF)
        c1 = evolve_so_living_pulse(g["src"], g["dst"], g["R"], U0, K0, 0.25, 0.0, 0.025, float(D), 0.30, beta_pulse=0.0, n_chunks=1)
        c8 = evolve_so_living_pulse(g["src"], g["dst"], g["R"], U0, K0, 0.25, 0.0, 0.025, float(D), 0.30, beta_pulse=0.0, n_chunks=8)
        assert float(np.max(np.abs(c1["U"] - ref["U"]))) <= 1e-13
        assert float(np.max(np.abs(c1["K"] - ref["K"]))) <= 1e-13
        assert float(np.max(np.abs(c1["U"] - c8["U"]))) == 0.0
        assert float(np.max(np.abs(c1["K"] - c8["K"]))) == 0.0


def test_rk2_free_capital_ascent_and_hetero_atlas_structure() -> None:
    g = build_buried_3d_cubic(4, 4, 4, 8, 8, 1_019_020, has_seam=True)
    rng = np.random.default_rng(1_019_021)
    U0 = rand_so_batch(rng, g["N"], 8)
    K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
    rk = evolve_so_rk2(g["src"], g["dst"], g["R"], U0, K0, 1.0, 0.0025, 8.0, 0.30, R_EFF)
    assert rk["mono_violations"] == 0
    assert rk["bal_err"] <= 1e-5
    assert rk["max_orth_err"] <= 1e-12

    gh = build_heterogeneous_atlas(2, 16, 2, 8, 8, 4, 12, 8, 1_019_022, has_seam=True)
    assert gh["N"] == 1024
    assert int(np.sum(gh["sub"] == 10)) > 0
    assert int(np.sum(gh["sub"] == 20)) > 0
    assert int(np.sum(gh["kind"] == 1)) == 2 * 48 + 2 * 32


def test_exact_statistical_primitives_and_bundle_manifest() -> None:
    assert abs(exact_paired_sign_flip_p([1.0] * 8) - 1.0 / 256.0) < 1e-15
    assert abs(exact_sign_test_p(56, 56) - 2.0 ** (-56)) < 1e-20
    assert abs(exact_two_sample_perm_less_p([0.0] * 8, [1.0] * 4) - 1.0 / 495.0) < 1e-15
    adj = holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.04})
    assert abs(adj["a"] - 0.03) < 1e-15 and abs(adj["b"] - 0.04) < 1e-15 and abs(adj["c"] - 0.04) < 1e-15

    digest, files = compute_pre_run_bundle_sha256()
    assert len(digest) == 64
    assert len(files) == 12
    assert set(files.keys()) == set(PRE_RUN_BUNDLE_FILES)
    forbidden_prefix = "/" + "Users/"
    for rel in PRE_RUN_BUNDLE_FILES:
        text = (REPO_ROOT / rel).read_text(errors="ignore")
        assert forbidden_prefix not in text, f"Absolute workstation path leaked in {rel}"
