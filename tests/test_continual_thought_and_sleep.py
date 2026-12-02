"""Unit tests for zero_nn.continual_thought_and_sleep (zero_nn v0.16.0)."""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

import zero_nn
from zero_nn.continual_thought_and_sleep import (
    PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS,
    PureNumPyCSC,
    c0_lit_only_pure_np,
    compute_physical_speech_certainty_drive,
    evolve_pure_np_tier1_bank,
    exact_binary_auroc,
    kuramoto_meta_sync_pure_np,
    pure_np_sparse_memory_stats,
    recruit_pure_np_csc_tier2_bridges,
    run_continual_inner_monologue,
    run_sleep_consolidation_cycle,
    sleep_npd_cross_day_reawakening,
    sleep_replay_bind_tier2_j22,
    sleep_tier2_noncircular_meta_weights,
    voluntary_mouth_gate_ode,
)


def _find_sibling_repo_roots() -> tuple[Path | None, Path | None]:
    pm_root = Path(__file__).resolve().parents[1]
    lattice_root = pm_root.parent
    d437_dir = (
        lattice_root
        / "foundation"
        / "experiments"
        / "lm_core"
        / "organism"
        / "studies"
        / "d437_stage_s6_wave20_true_online_living_mind"
    )
    clr_dir = lattice_root / "coherence-compression" / "clr_runtime"
    return (d437_dir if (d437_dir / "d437_body.py").is_file() else None), (
        clr_dir if (clr_dir / "foldcore_archive" / "foldcore_vault.py").is_file() else None
    )


def test_version_0160_and_strict_pure_numpy_imports() -> None:
    """zero_nn v0.16.0 continual_thought_and_sleep must be 100% pure stdlib + NumPy ONLY."""
    parts = tuple(int(x) for x in zero_nn.__version__.split(".")[:3])
    assert parts >= (0, 16, 0)
    mod_path = Path(inspect.getsourcefile(c0_lit_only_pure_np))  # type: ignore[arg-type]
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    banned_imports = {
        "scipy",
        "torch",
        "mlx",
        "transformers",
        "sklearn",
        "tensorflow",
        "jax",
        "keras",
        "pickle",
        "dill",
        "shelve",
        "marshal",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_imports, f"Banned import `{alias.name}`"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned_imports, f"Banned import `{node.module}`"
        elif isinstance(node, ast.Assert):
            raise AssertionError(f"Bare `assert` found in production module at line {node.lineno}")


def test_physical_thought_sleep_strict_zero_argmax_ast() -> None:
    """All 12 physical functions AND PureNumPyCSC must have literal ZERO argmax/sort calls."""
    mod_path = Path(inspect.getsourcefile(c0_lit_only_pure_np))  # type: ignore[arg-type]
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    fn_nodes = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    cls_nodes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    banned_names = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted", "sort"}

    assert len(PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS) == 12
    targets: list[tuple[str, ast.AST]] = [("PureNumPyCSC", cls_nodes["PureNumPyCSC"])]
    for fn_name in PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS:
        assert fn_name in fn_nodes, f"Missing physical function {fn_name}"
        targets.append((fn_name, fn_nodes[fn_name]))

    for label, node in targets:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                assert sub.id not in banned_names, f"Forbidden `{sub.id}` in {label}"
            elif isinstance(sub, ast.Attribute):
                assert sub.attr not in banned_names, f"Forbidden `.{sub.attr}` in {label}"
            elif isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Name) and fn.id in {"max", "min"}:
                    assert not any(kw.arg == "key" for kw in sub.keywords), f"Forbidden `{fn.id}(key=)` in {label}"


def test_pure_numpy_csc_exact_parity_and_edge_cases() -> None:
    """PureNumPyCSC matches dense matvec/rmatvec to <1e-13 and handles all-zero / sparse columns."""
    rng = np.random.default_rng(1601)
    dense = rng.standard_normal((128, 32))
    dense[np.abs(dense) < 1.8] = 0.0
    dense[:, 0] = 0.0
    dense[:, 15] = 0.0
    dense[:, -1] = 0.0

    csc = PureNumPyCSC(dense)
    x = rng.standard_normal(128)
    y = rng.standard_normal(32)

    np.testing.assert_allclose(csc.rmatvec(x), x @ dense, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(csc.matvec(y), dense @ y, atol=1e-13, rtol=1e-12)
    assert csc.nnz == int(np.count_nonzero(dense))
    assert csc.nbytes() == int(csc.data.nbytes + csc.indices.nbytes + csc.indptr.nbytes)

    # Mixed-scale cross-column cancellation stress test (1e12 col 0, empty col 1, 1e-4 col 2)
    ms = np.zeros((8, 4), dtype=np.float64)
    ms[0, 0] = 1e12
    ms[3, 0] = -1e12
    ms[2, 2] = 1e-4
    ms[5, 2] = 2.5e-4
    ms[7, 3] = 3.0
    ms_csc = PureNumPyCSC(ms)
    xm = np.ones(8, dtype=np.float64)
    np.testing.assert_allclose(ms_csc.rmatvec(xm), xm @ ms, atol=1e-16, rtol=1e-15)

    # All-zero matrix edge case
    zero_csc = PureNumPyCSC(np.zeros((16, 8), dtype=np.float64))
    assert zero_csc.nnz == 0
    assert zero_csc.density() == 0.0
    np.testing.assert_allclose(zero_csc.rmatvec(np.ones(16)), np.zeros(8), atol=0.0)
    np.testing.assert_allclose(zero_csc.matvec(np.ones(8)), np.zeros(16), atol=0.0)

    # Exact binary AUROC sanity
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    assert exact_binary_auroc(scores, labels) == 1.0
    assert exact_binary_auroc(scores, 1 - labels) == 0.0
    assert exact_binary_auroc(np.ones(4), labels) == 0.5


def test_voluntary_mouth_gate_ode_and_sleep_npd_pure_numpy() -> None:
    """Voluntary Mouth ODE opens cleanly on sharp 1-lit certainty and shuts on 0-lit / multi-lit conflict."""
    rng = np.random.default_rng(1602)
    d_grounded = compute_physical_speech_certainty_drive(n_lit=1, lit_power_sum=2.0, t_stop=55)
    d_conflict = compute_physical_speech_certainty_drive(n_lit=2, lit_power_sum=2.0, t_stop=55)
    d_ood = compute_physical_speech_certainty_drive(n_lit=0, lit_power_sum=0.0, t_stop=180)
    assert d_grounded > 0.8
    assert d_conflict == 0.0
    assert d_ood == 0.0

    spoke_g, p_g = voluntary_mouth_gate_ode(d_grounded, rng=rng)
    spoke_c, p_c = voluntary_mouth_gate_ode(d_conflict, rng=rng)
    spoke_o, p_o = voluntary_mouth_gate_ode(d_ood, rng=rng)
    assert spoke_g is True and p_g >= 0.25
    assert spoke_c is False and p_c < 0.05
    assert spoke_o is False and p_o < 0.05

    # Pure-NumPy Sparse CSC Tier-2 NPD cross-day binding smoke test
    dim = 32
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    b_day1 = q_mat[:, :16]
    b_day4 = q_mat[:, 16:]
    n_themes = 6
    p1 = rng.standard_normal((n_themes, 16))
    p1 /= np.linalg.norm(p1, axis=1, keepdims=True)
    p4 = rng.standard_normal((n_themes, 16))
    p4 /= np.linalg.norm(p4, axis=1, keepdims=True)
    d1_keys = (b_day1 @ p1.T).T
    d4_keys = (b_day4 @ p4.T).T

    evs = np.zeros((480, dim), dtype=np.float64)
    for t in range(480):
        arr = d1_keys if (t % 2 == 0) else d4_keys
        v = arr[(t // 2) % n_themes] + 0.02 * rng.standard_normal(dim)
        evs[t] = v / np.linalg.norm(v)

    k_init = rng.standard_normal((512, dim))
    k_init /= np.linalg.norm(k_init, axis=1, keepdims=True)
    k_spec, _, mean_lit = evolve_pure_np_tier1_bank(k_init, evs, rng=rng)
    assert mean_lit >= 1.0

    b_csc, ak2 = recruit_pure_np_csc_tier2_bridges(k_spec, evs[:240], k2_slots=48, rng=rng)
    assert ak2 >= 8
    chords = d1_keys + d4_keys
    chords /= np.linalg.norm(chords, axis=1, keepdims=True)
    j_22, _ = sleep_replay_bind_tier2_j22(k_spec, b_csc, chords, rng=rng)
    stats = pure_np_sparse_memory_stats(b_csc, j_22)
    assert stats["memory_compression_ratio"] > 10.0

    cos_vals = []
    rm_vals = []
    for e in range(n_themes):
        out = sleep_npd_cross_day_reawakening(k_spec, b_csc, j_22, d4_keys[e], rng=rng)
        cos_vals.append(float(np.dot(out["q_cold_reawakened"], d1_keys[e])))
        w_m = sleep_tier2_noncircular_meta_weights(k_spec, b_csc, chords[e], rng=rng)
        rm_vals.append(kuramoto_meta_sync_pure_np(j_22, w_m, rng=rng)[0])
    assert float(np.mean(cos_vals)) > 0.70
    assert float(np.mean(rm_vals)) > 0.90


def test_live_three_track_docking_s6_and_foldcore_v022() -> None:
    """Live read-only 3-track integration test across zero_nn x LivingMindS6Body x FoldCoreArchive v0.2.2."""
    d437_dir, clr_dir = _find_sibling_repo_roots()
    if d437_dir is None or clr_dir is None:
        pytest.skip("Sibling foundation / coherence-compression repos not present in this checkout")

    for p in (str(d437_dir), str(clr_dir.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import d437_body  # type: ignore[import-not-found]
    from clr_runtime.foldcore_archive import (  # type: ignore[import-not-found]
        FoldCoreArchive,
        FoldCoreArchiveConfig,
        LivingMindArchiveAdapter,
    )

    rng = np.random.default_rng(1603)
    dim = 64
    cfg = d437_body.S6BodyConfig(dim=dim, n_fast_registers=64, n_outer_registers=16)
    body = d437_body.LivingMindS6Body(cfg, seed_tag=1603)

    # 1. Free-running inner monologue chain (13 steps) verifying full SO(12) evolution & 0.0 I_outer drift
    chain = rng.standard_normal((14, dim))
    chain /= np.linalg.norm(chain, axis=1, keepdims=True)
    for t in range(13):
        body.present_and_learn(chain[t], chain[t + 1], commit_broadcast=0.0, rng_use=rng)
    mono = run_continual_inner_monologue(body, chain[0], n_free_steps=13, internal_jitter_deg=6.0, self_dim=12, rng=rng)
    assert mono["max_outer_drift"] == 0.0
    assert mono["max_self_norm_err"] < 1e-12
    assert mono["n_1lit_steps"] == 13
    # Verify non-degenerate SO(12) self-loop: every step moves and all 12 coordinates become nonzero
    st = mono["self_trajectory"]
    assert np.all(np.abs(st[-1]) > 1e-9), "SO(12) self_trajectory failed to populate all 12 coordinates"
    step_deltas = np.linalg.norm(np.diff(st, axis=0), axis=1)
    assert np.all(step_deltas > 1e-3), "SO(12) self_trajectory had degenerate no-op step"
    cos_chain = [float(np.dot(mono["trajectory"][t], chain[t + 1])) for t in range(13)]
    assert float(np.mean(cos_chain)) > 0.95

    # OOD 0-lit silence abstention
    ood_q = rng.standard_normal(dim)
    ood_q /= np.linalg.norm(ood_q)
    mono_ood = run_continual_inner_monologue(body, ood_q, n_free_steps=3, internal_jitter_deg=0.0, rng=rng)
    assert mono_ood["n_0lit_steps"] == 3

    # 2. Direct Sleep Consolidation cycle onto real FoldCoreArchive v0.2.2 with 0.0 I_outer drift
    body2 = d437_body.LivingMindS6Body(
        d437_body.S6BodyConfig(dim=dim, n_fast_registers=96, n_outer_registers=16),
        seed_tag=1604,
    )
    # Pre-commit 2 slow I_outer facts to ensure non-trivial 0.0 I_outer drift check across sleep!
    for _ in range(2):
        ok = rng.standard_normal(dim)
        ok /= np.linalg.norm(ok)
        ov = rng.standard_normal(dim)
        ov /= np.linalg.norm(ov)
        body2.present_and_learn(ok, ov, commit_broadcast=1.0, rng_use=rng)
    assert body2.n_in_use_outer() >= 1
    arch = FoldCoreArchive(FoldCoreArchiveConfig(dim=dim, radar_mode="centered_only", seed=1604))
    adapter = LivingMindArchiveAdapter(body=body2, archive=arch, paging_slots=32, page_size=16)

    day_k = rng.standard_normal((24, dim))
    day_k /= np.linalg.norm(day_k, axis=1, keepdims=True)
    day_v = rng.standard_normal((24, dim))
    day_v /= np.linalg.norm(day_v, axis=1, keepdims=True)

    cyc = run_sleep_consolidation_cycle(
        body2, adapter, day_k, day_v, reset_episode_seed=1605, rng_use=rng
    )
    assert cyc["pages_folded_this_night"] == 2
    assert cyc["total_cold_pages"] == 2
    assert cyc["cycle_outer_drift"] == 0.0
    assert cyc["max_outer_drift_during_paging"] == 0.0
    assert cyc["max_wire_live_om_drift_during_paging"] == 0.0
    assert body2.n_in_use_fast() == 0

    # Recall folded Day-1 fact directly from Cold FoldCoreArchive after waking fast reset!
    rec = adapter.query_two_tier_recall(day_k[0], top_k_pages=2, check_hot_first=True, rng_use=rng)
    assert rec["source"] == "cold_unfold"
    y_out = np.asarray(rec["y_out"], dtype=np.float64).ravel()
    assert float(np.dot(y_out, day_v[0]) / max(float(np.linalg.norm(y_out)), 1e-12)) > 0.95
