"""Unit tests for zero_nn.spontaneous_organogenesis (zero_nn v0.14.0)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import zero_nn
from zero_nn.spontaneous_organogenesis import (
    PHYSICAL_ZERO_ARGMAX_FUNCTIONS,
    adjusted_rand_index,
    build_scrambled_multi_organ_world,
    c0_resonant_stuart_landau_ode,
    discover_spontaneous_organs,
    discover_stream_operators_procrustes,
    evolve_blank_oscillator_bank,
    fit_static_pca_split,
    generate_scrambled_organ_stream,
    grassmann_subspace_alignment,
    grow_cross_organ_coupling,
    kuramoto_meta_oscillator_sync,
    matched_organ_subspace_score,
    naive_axis_split,
    organ_specialization_metrics,
    permute_symmetric_coupling,
    project_operator_to_organ,
    random_orthogonal_split,
    sample_haar_so,
    sympathetic_reawakening_cascade,
)


def test_version_and_zero_ml_imports() -> None:
    parts = tuple(int(x) for x in zero_nn.__version__.split(".")[:3])
    assert parts >= (0, 14, 0)
    mod_path = Path(inspect.getsourcefile(discover_spontaneous_organs))  # type: ignore[arg-type]
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    banned = {"torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned


def test_physical_dynamics_strict_zero_argmax_ast() -> None:
    """Every function in PHYSICAL_ZERO_ARGMAX_FUNCTIONS must contain ZERO sorting/argmax calls."""
    mod_path = Path(inspect.getsourcefile(c0_resonant_stuart_landau_ode))  # type: ignore[arg-type]
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    fn_nodes = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    banned_names = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted", "sort"}
    for fn_name in PHYSICAL_ZERO_ARGMAX_FUNCTIONS:
        assert fn_name in fn_nodes, f"Missing physical function {fn_name}"
        for sub in ast.walk(fn_nodes[fn_name]):
            if isinstance(sub, ast.Name):
                assert sub.id not in banned_names, f"Forbidden `{sub.id}` in {fn_name}"
            elif isinstance(sub, ast.Attribute):
                assert sub.attr not in banned_names, f"Forbidden `.{sub.attr}` in {fn_name}"
            elif isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Name) and fn.id in {"max", "min"}:
                    assert not any(kw.arg == "key" for kw in sub.keywords), f"Forbidden `{fn.id}(key=)` in {fn_name}"


def test_sample_haar_so_properties() -> None:
    rng = np.random.default_rng(1401)
    for dim in (1, 4, 12, 24):
        q = sample_haar_so(dim, rng)
        assert q.shape == (dim, dim)
        np.testing.assert_allclose(q.T @ q, np.eye(dim), atol=1e-12)
        assert abs(float(np.linalg.det(q)) - 1.0) < 1e-12
    with pytest.raises(ValueError):
        sample_haar_so(0, rng)


def test_spontaneous_organogenesis_u_mix_invariance() -> None:
    """Operator-Commutant Organogenesis must be strictly invariant to dense U_rot in SO(D)."""
    rng = np.random.default_rng(1402)
    world = build_scrambled_multi_organ_world((8, 6, 4), n_ops_per_organ=4, n_fillers=3, rng=rng)
    res1 = discover_spontaneous_organs(world.operators)

    u_rot = sample_haar_so(world.dim, rng)
    rotated_ops = [u_rot @ r @ u_rot.T for r in world.operators]
    res2 = discover_spontaneous_organs(rotated_ops)

    assert res1.k_hat == 3
    assert res2.k_hat == 3
    assert sorted(res1.discovered_dims) == [4, 6, 8]
    assert sorted(res2.discovered_dims) == [4, 6, 8]
    np.testing.assert_allclose(res1.affinity_matrix, res2.affinity_matrix, atol=1e-11)
    np.testing.assert_allclose(res1.laplacian_eigenvalues, res2.laplacian_eigenvalues, atol=1e-11)
    rotated_true = tuple(u_rot @ v for v in world.true_bases)
    score2 = matched_organ_subspace_score(res2.discovered_bases, rotated_true)
    assert score2["mean_grassmann"] > 0.999999
    assert score2["mean_cross_leakage"] < 1e-12


def test_spontaneous_organogenesis_noisy_stream_beats_pca_and_naive() -> None:
    rng = np.random.default_rng(1403)
    world = build_scrambled_multi_organ_world((10, 8, 6), n_ops_per_organ=4, n_fillers=4, rng=rng)
    stream = generate_scrambled_organ_stream(world, n_steps=2400, filler_prob=0.40, noise_std=0.03, rng=rng)

    # Confirm per-organ mean coordinate variance is balanced across all 3 hidden organs
    # (exact anti-PCA stress test: Static PCA cannot separate organs by variance!)
    cov = np.cov(stream["states_obs"], rowvar=False)
    organ_vars = [
        float(np.trace(vb.T @ cov @ vb) / vb.shape[1]) for vb in world.true_bases
    ]
    assert max(organ_vars) / min(organ_vars) < 1.25

    ops_hat = discover_stream_operators_procrustes(stream["x_pre_by_tok"], stream["x_post_by_tok"], world.dim)
    res = discover_spontaneous_organs(ops_hat)

    assert res.k_hat == 3
    assert len(res.active_token_indices) == 12
    assert len(res.filler_token_indices) == 4
    assert sorted(res.discovered_dims) == [6, 8, 10]

    true_active_lbls = [world.true_token_organs[i] for i in res.active_token_indices]
    ari = adjusted_rand_index(true_active_lbls, res.active_cluster_labels)
    assert ari == pytest.approx(1.0)

    sc_spont = matched_organ_subspace_score(res.discovered_bases, world.true_bases)
    sc_pca = matched_organ_subspace_score(
        fit_static_pca_split(stream["states_obs"], world.organ_dims), world.true_bases
    )
    sc_naive = matched_organ_subspace_score(
        naive_axis_split(world.dim, world.organ_dims), world.true_bases
    )
    sc_rand = matched_organ_subspace_score(
        random_orthogonal_split(world.dim, world.organ_dims, rng), world.true_bases
    )

    assert sc_spont["mean_grassmann"] > 0.99
    assert sc_spont["mean_cross_leakage"] < 0.005
    assert sc_spont["mean_grassmann"] - sc_pca["mean_grassmann"] > 0.50
    assert sc_spont["mean_grassmann"] - sc_naive["mean_grassmann"] > 0.50
    assert sc_spont["mean_grassmann"] - sc_rand["mean_grassmann"] > 0.50

    # Projected operators remain orthogonal
    r_proj = project_operator_to_organ(ops_hat[res.active_token_indices[0]], res.discovered_bases[0])
    np.testing.assert_allclose(r_proj.T @ r_proj, np.eye(r_proj.shape[0]), atol=1e-12)


def test_discover_spontaneous_organs_no_fillers_and_k_max_edge_case() -> None:
    rng = np.random.default_rng(1404)
    world = build_scrambled_multi_organ_world((6, 6, 4), n_ops_per_organ=4, n_fillers=0, rng=rng)
    # Explicitly test k_max == true K (3) to verify off-by-one boundary fix
    res = discover_spontaneous_organs(world.operators, k_max=3)
    assert res.k_hat == 3
    assert len(res.active_token_indices) == 12
    assert len(res.filler_token_indices) == 0
    assert sorted(res.discovered_dims) == [4, 6, 6]


def test_blank_oscillator_specialization_and_sympathetic_reawakening() -> None:
    rng = np.random.default_rng(1405)
    world = build_scrambled_multi_organ_world((10, 8, 6), n_ops_per_organ=4, n_fillers=0, rng=rng)
    dim = world.dim
    m_pool = 128
    n_ep = 8

    ep_protos = []
    for c, dc in enumerate(world.organ_dims):
        p_mat = rng.standard_normal((n_ep, dc))
        p_mat /= np.linalg.norm(p_mat, axis=1, keepdims=True)
        ep_protos.append((world.true_bases[c] @ p_mat.T).T)

    # Structured single-organ events vs isotropic mixed-stream null
    events_struct = []
    events_mixed = []
    for t in range(1000):
        c = t % 3
        if rng.random() < 0.55:
            v = ep_protos[c][int(rng.integers(n_ep))] + 0.03 * rng.standard_normal(dim)
        else:
            u = rng.standard_normal(world.organ_dims[c])
            u /= np.linalg.norm(u)
            v = world.true_bases[c] @ u
        events_struct.append(v / np.linalg.norm(v))
        vm = rng.standard_normal(dim)
        events_mixed.append(vm / np.linalg.norm(vm))

    k_init = rng.standard_normal((m_pool, dim))
    k_init /= np.linalg.norm(k_init, axis=1, keepdims=True)

    m_birth = organ_specialization_metrics(k_init, world.true_bases)
    k_spec, _ = evolve_blank_oscillator_bank(k_init, np.asarray(events_struct), rng=rng)
    k_null, _ = evolve_blank_oscillator_bank(k_init, np.asarray(events_mixed), rng=rng)
    m_spec = organ_specialization_metrics(k_spec, world.true_bases)
    m_null = organ_specialization_metrics(k_null, world.true_bases)

    assert m_spec["mean_entropy_spec"] > m_birth["mean_entropy_spec"] + 0.25
    assert m_spec["mean_entropy_spec"] > m_null["mean_entropy_spec"] + 0.25
    assert len(m_spec["specialized_territory_counts"]) == 3

    # Unsplit composite episode binding + cross-organ sympathetic reawakening + non-circular Tier-2 Kuramoto
    comp_eps = np.zeros((n_ep, dim))
    for e in range(n_ep):
        v = ep_protos[0][e] + ep_protos[1][e] + ep_protos[2][e]
        comp_eps[e] = v / np.linalg.norm(v)

    j_coup = grow_cross_organ_coupling(k_spec, comp_eps, rng=rng)
    j_perm = permute_symmetric_coupling(j_coup, rng)
    np.testing.assert_allclose(np.linalg.eigvalsh(j_coup), np.linalg.eigvalsh(j_perm), atol=1e-12)

    cos_c, cos_u, cos_p, rm_c, rm_p, rm_u = [], [], [], [], [], []
    for e in range(n_ep):
        # Strictly zero Organ B & Self: noise confined to Organ A subspace
        z_a = rng.standard_normal(world.organ_dims[0])
        cue_a = ep_protos[0][e] + 0.04 * (world.true_bases[0] @ z_a)
        cue_a /= np.linalg.norm(cue_a)
        out_c = sympathetic_reawakening_cascade(k_spec, j_coup, cue_a, rng=rng)
        out_p = sympathetic_reawakening_cascade(k_spec, j_perm, cue_a, rng=rng)

        def _bs_cos(y: np.ndarray) -> float:
            yb = world.true_bases[1] @ (world.true_bases[1].T @ y)
            ys = world.true_bases[2] @ (world.true_bases[2].T @ y)
            cb = float(np.dot(yb, ep_protos[1][e]) / (np.linalg.norm(yb) + 1e-12))
            cs = float(np.dot(ys, ep_protos[2][e]) / (np.linalg.norm(ys) + 1e-12))
            return 0.5 * (cb + cs)

        cos_c.append(_bs_cos(out_c["y_symp"]))
        cos_u.append(_bs_cos(out_c["y_direct"]))
        cos_p.append(_bs_cos(out_p["y_symp"]))
        # j_coup-independent w_meta from raw unsplit composite episode (zero circularity!)
        w_meta = c0_resonant_stuart_landau_ode(
            k_spec @ comp_eps[e], None, n_steps=45, g_drive=16.0, gamma_inh=0.15, mu_base=0.10, rng=rng
        )
        rm_c.append(kuramoto_meta_oscillator_sync(j_coup, w_meta, rng=rng)[0])
        rm_p.append(kuramoto_meta_oscillator_sync(j_perm, w_meta, rng=rng)[0])
        rm_u.append(kuramoto_meta_oscillator_sync(np.zeros_like(j_coup), w_meta, rng=rng)[0])

    assert float(np.mean(cos_c)) > float(np.mean(cos_u)) + 0.65
    assert float(np.mean(cos_c)) > float(np.mean(cos_p)) + 0.65
    assert float(np.mean(rm_c)) > float(np.mean(rm_p)) + 0.25
    assert float(np.mean(rm_c)) > float(np.mean(rm_u)) + 0.25


def test_metrics_edge_cases() -> None:
    assert adjusted_rand_index([0, 0, 1, 1, 2, 2], [2, 2, 0, 0, 1, 1]) == pytest.approx(1.0)
    assert adjusted_rand_index([0, 0, 0], [1, 1, 1]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        adjusted_rand_index([0, 1], [0])

    eye = np.eye(6)
    # Dimension mismatch penalized: 2D subspace inside 4D subspace -> 2/4 = 0.5
    assert grassmann_subspace_alignment(eye[:, :2], eye[:, :4]) == pytest.approx(0.5)
    # K_hat != K_true penalized: only 2 of 3 organs recovered -> 2/3
    sc = matched_organ_subspace_score([eye[:, :2], eye[:, 2:4]], [eye[:, :2], eye[:, 2:4], eye[:, 4:6]])
    assert sc["mean_grassmann"] == pytest.approx(2.0 / 3.0)
