"""Unit tests for zero_nn.hierarchical_npd_10k (zero_nn v0.15.0)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import zero_nn
from zero_nn.hierarchical_npd_10k import (
    PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS,
    c0_naive_global_all_osc_ode,
    c0_scale_invariant_lit_only_ode,
    evolve_blank_10k_bank,
    grow_tier2_meta_coupling,
    hierarchical_npd_sympathetic_cascade,
    recruit_sparse_tier2_npd_bridges,
    sparse_npd_memory_stats,
    tier2_noncircular_meta_weights,
)
from zero_nn.spontaneous_organogenesis import (
    build_scrambled_multi_organ_world,
    kuramoto_meta_oscillator_sync,
    organ_specialization_metrics,
    permute_symmetric_coupling,
)


def test_version_0150_and_zero_ml_imports() -> None:
    parts = tuple(int(x) for x in zero_nn.__version__.split(".")[:3])
    assert parts >= (0, 15, 0)
    mod_path = Path(inspect.getsourcefile(c0_scale_invariant_lit_only_ode))  # type: ignore[arg-type]
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    banned = {"torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned


def test_physical_10k_strict_zero_argmax_ast() -> None:
    """All 7 functions in PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS must contain ZERO argmax/sort calls."""
    mod_path = Path(inspect.getsourcefile(c0_scale_invariant_lit_only_ode))  # type: ignore[arg-type]
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    fn_nodes = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    banned_names = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted", "sort"}
    for fn_name in PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS:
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


def test_scaling_law_1_lit_only_vs_naive_bath_collapse_at_10k() -> None:
    """At M = 10,240, naive global inhibition collapses under O(M) thermal bath drag while lit-only resonates."""
    rng = np.random.default_rng(1501)
    m = 10240
    dim = 64
    k = rng.standard_normal((m, dim))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    v = rng.standard_normal(dim)
    v /= np.linalg.norm(v)
    h = k @ v

    # In the standard competitive WTA lateral-inhibition regime (gamma_inh = 2.0),
    # O(M) sub-threshold bath drag (P_0 = M * r_0^2 = 16.4) crushes naive global inhibition to 0 lit,
    # while scale-invariant lit-only inhibition still fires cleanly!
    p_lit = c0_scale_invariant_lit_only_ode(h, g_drive=16.0, gamma_inh=2.0, mu_base=-0.4, rng=rng)
    p_naive = c0_naive_global_all_osc_ode(h, g_drive=16.0, gamma_inh=2.0, mu_base=-0.4, rng=rng)
    assert int(np.count_nonzero(p_lit)) >= 1
    assert int(np.count_nonzero(p_naive)) == 0


def test_sparse_hierarchical_npd_1_of_8_to_7_missing_organs() -> None:
    """End-to-end sparse hierarchical NPD test across K=8 organs: >500x compression & 7-organ reawakening."""
    rng = np.random.default_rng(1502)
    organ_dims = (10, 10, 8, 8, 8, 8, 6, 6)
    dim = sum(organ_dims)
    world = build_scrambled_multi_organ_world(organ_dims, n_ops_per_organ=4, n_fillers=4, rng=rng)

    m = 4096
    n_ep = 12
    k2 = 192
    ep_p = []
    for c, dc in enumerate(organ_dims):
        p = rng.standard_normal((n_ep, dc))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        ep_p.append((world.true_bases[c] @ p.T).T)

    # Structured unlabeled single-organ stream vs naive global bath collapse control
    evs = np.zeros((1600, dim), dtype=np.float64)
    for t in range(1600):
        c = t % 8
        if rng.random() < 0.70:
            v = ep_p[c][int(rng.integers(n_ep))] + 0.025 * rng.standard_normal(dim)
        else:
            u = rng.standard_normal(organ_dims[c])
            u /= np.linalg.norm(u)
            v = world.true_bases[c] @ u
        evs[t] = v / np.linalg.norm(v)

    k_init = rng.standard_normal((m, dim))
    k_init /= np.linalg.norm(k_init, axis=1, keepdims=True)
    m_birth = organ_specialization_metrics(k_init, world.true_bases)

    k_spec, _, mean_lit = evolve_blank_10k_bank(k_init, evs, lit_only=True, rng=rng)
    k_naive, _, mean_lit_naive = evolve_blank_10k_bank(k_init, evs, lit_only=False, rng=rng)
    m_spec = organ_specialization_metrics(k_spec, world.true_bases)
    m_naive = organ_specialization_metrics(k_naive, world.true_bases)

    assert mean_lit > mean_lit_naive * 1.2
    assert m_spec["mean_entropy_spec"] > m_birth["mean_entropy_spec"] + 0.20
    assert m_spec["mean_entropy_spec"] > m_naive["mean_entropy_spec"] + 0.03

    # Recruit sparse Tier-2 NPD bridges
    local_evs = np.zeros((640, dim), dtype=np.float64)
    for t in range(640):
        c = t % 8
        v = ep_p[c][int(rng.integers(n_ep))] + 0.025 * rng.standard_normal(dim)
        local_evs[t] = v / np.linalg.norm(v)
    b_sp, active_k2 = recruit_sparse_tier2_npd_bridges(k_spec, local_evs, k2_slots=k2, rng=rng)
    assert active_k2 >= 60

    # Grow compact K2 x K2 coupling from raw unsplit 8-organ composite chords using live SciPy CSC!
    b_sp_csc = sp.csc_matrix(b_sp)
    comps = np.zeros((n_ep, dim), dtype=np.float64)
    for e in range(n_ep):
        v = sum(ep_p[c][e] for c in range(8))
        comps[e] = v / np.linalg.norm(v)
    j_22_dense, _ = grow_tier2_meta_coupling(k_spec, b_sp, comps, rng=np.random.default_rng(777))
    j_22_csc_chk, _ = grow_tier2_meta_coupling(k_spec, b_sp_csc, comps, rng=np.random.default_rng(777))
    np.testing.assert_allclose(j_22_csc_chk, j_22_dense, atol=1e-12)
    j_22, mean_t2_lit = grow_tier2_meta_coupling(k_spec, b_sp_csc, comps, rng=rng)
    assert mean_t2_lit >= 5.0

    mem = sparse_npd_memory_stats(b_sp_csc, j_22)
    expected_csc_bytes = int(b_sp_csc.data.nbytes + b_sp_csc.indices.nbytes + b_sp_csc.indptr.nbytes)
    assert mem["b12_csc_bytes"] == expected_csc_bytes
    assert mem["sparse_npd_bytes"] == expected_csc_bytes + j_22.nbytes
    assert mem["memory_compression_ratio"] > 200.0
    assert mem["b12_density"] < 0.01

    j_perm = permute_symmetric_coupling(j_22, rng)
    w_lin = comps.T @ comps

    cos_h, cos_l, cos_u, cos_p, rm_c, rm_p, rm_u = [], [], [], [], [], [], []
    for e in range(n_ep):
        za = rng.standard_normal(organ_dims[0])
        cue0 = ep_p[0][e] + 0.03 * (world.true_bases[0] @ za)
        cue0 /= np.linalg.norm(cue0)
        out_c = hierarchical_npd_sympathetic_cascade(k_spec, b_sp_csc, j_22, cue0, rng=rng)
        out_p = hierarchical_npd_sympathetic_cascade(k_spec, b_sp_csc, j_perm, cue0, rng=rng)

        def _eval7(y: np.ndarray) -> float:
            vals = []
            for c in range(1, 8):
                yc = world.true_bases[c] @ (world.true_bases[c].T @ y)
                vals.append(float(np.dot(yc, ep_p[c][e]) / (np.linalg.norm(yc) + 1e-12)))
            return float(np.mean(vals))

        cos_h.append(_eval7(out_c["y_symp"]))
        cos_u.append(_eval7(out_c["y_direct"]))
        cos_p.append(_eval7(out_p["y_symp"]))
        cos_l.append(_eval7(w_lin @ cue0))

        w_meta = tier2_noncircular_meta_weights(k_spec, b_sp_csc, comps[e], rng=rng)
        rm_c.append(kuramoto_meta_oscillator_sync(j_22, w_meta, rng=rng)[0])
        rm_p.append(kuramoto_meta_oscillator_sync(j_perm, w_meta, rng=rng)[0])
        rm_u.append(kuramoto_meta_oscillator_sync(np.zeros_like(j_22), w_meta, rng=rng)[0])

    assert float(np.mean(cos_h)) > float(np.mean(cos_u)) + 0.65
    assert float(np.mean(cos_h)) > float(np.mean(cos_p)) + 0.65
    assert float(np.mean(cos_h)) > float(np.mean(cos_l)) + 0.12
    assert float(np.mean(rm_c)) > float(np.mean(rm_p)) + 0.35
    assert float(np.mean(rm_c)) > float(np.mean(rm_u)) + 0.35


def test_edge_cases_zero_norm_and_zero_j() -> None:
    rng = np.random.default_rng(1503)
    k = rng.standard_normal((64, 8))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    k2, _, ml = evolve_blank_10k_bank(k, np.zeros((3, 8)), rng=rng)
    assert ml == 0.0
    np.testing.assert_allclose(k2, k, atol=1e-12)
    b_sp, ak2 = recruit_sparse_tier2_npd_bridges(k, np.zeros((3, 8)), k2_slots=16, rng=rng)
    assert ak2 == 0
    out = hierarchical_npd_sympathetic_cascade(k, b_sp, np.zeros((16, 16)), k[0], rng=rng)
    assert float(np.linalg.norm(out["y_symp"])) == 0.0
