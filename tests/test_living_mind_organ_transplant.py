"""Unit & invariant tests for `zero_nn.living_mind_organ_transplant` (v0.11.0)."""
from __future__ import annotations

import ast
import inspect
import itertools
import math
from pathlib import Path

import numpy as np

import zero_nn
from zero_nn.living_mind_organ_transplant import (
    apply_angular_cue_noise,
    build_train_whitened_timecell_keys,
    embed_o_to_so_ambient,
    embed_vec_to_ambient_sphere,
    harvest_soft_gated_multimodel_bundle,
    physical_c0_candidate_wta_decision,
)
from zero_nn.trace_manifold_transfer import rollout_associative_step_chain


def _s3_apply(st: tuple[int, int, int], m: int) -> tuple[int, int, int]:
    a, b, c = st
    if m == 0:
        return (b, a, c)
    if m == 1:
        return (a, c, b)
    if m == 2:
        return (c, b, a)
    return (b, c, a)


def test_version_and_exports_v011():
    parts = tuple(int(x) for x in zero_nn.__version__.split(".")[:3])
    assert parts >= (0, 11, 0)
    for name in (
        "embed_o_to_so_ambient",
        "embed_vec_to_ambient_sphere",
        "apply_angular_cue_noise",
        "build_train_whitened_timecell_keys",
        "harvest_soft_gated_multimodel_bundle",
        "physical_c0_candidate_wta_decision",
    ):
        assert hasattr(zero_nn, name)


def test_embed_o_to_so_ambient_handles_reflections_and_preserves_action():
    rng = np.random.default_rng(1601)
    Q, _ = np.linalg.qr(rng.standard_normal((24, 24)))
    # Force an odd reflection (det == -1)
    if np.linalg.det(Q) > 0:
        Q[:, 0] *= -1.0
    assert abs(np.linalg.det(Q) + 1.0) < 1e-12

    R64 = embed_o_to_so_ambient(Q, dim_target=64)
    assert R64.shape == (64, 64)
    assert float(np.linalg.norm(R64.T @ R64 - np.eye(64), ord="fro")) < 1e-13
    assert abs(float(np.linalg.det(R64)) - 1.0) < 1e-13

    z = rng.standard_normal(24)
    z /= np.linalg.norm(z)
    z64 = embed_vec_to_ambient_sphere(z, dim_target=64)
    y64 = R64 @ z64
    assert float(np.linalg.norm(y64[:24] - (Q @ z))) < 1e-14
    assert float(np.linalg.norm(y64[24:])) == 0.0


def test_apply_angular_cue_noise_exact_geodesic_angle():
    rng = np.random.default_rng(1602)
    v = rng.standard_normal(64)
    v /= np.linalg.norm(v)
    for deg in (0.0, 15.0, 20.0, 45.0):
        vn = apply_angular_cue_noise(v, deg, rng)
        assert abs(float(np.linalg.norm(vn)) - 1.0) < 1e-14
        assert abs(float(np.dot(v, vn)) - math.cos(math.radians(deg))) < 1e-13


def test_build_train_whitened_timecell_keys_zero_test_leakage_and_separation():
    rng = np.random.default_rng(1603)
    X_tr = rng.standard_normal((60, 32))
    X_te_a = rng.standard_normal((9, 32))
    # Even identical semantic prompts across 9 episode slots stay <= 0.50 cosine!
    X_te_ident = np.repeat(X_te_a[:1], 9, axis=0)
    _, K_id, diag = build_train_whitened_timecell_keys(X_tr, X_te_ident, list(range(9)), sem_dim=32, dim_out=64)
    G = K_id @ K_id.T
    np.fill_diagonal(G, -1.0)
    assert float(np.max(G)) <= 0.500001
    assert diag["n_orthogonal_slots"] == 16

    # Zero test leakage: perturbing row 1..8 of X_test must NOT change row 0!
    X_te_b = X_te_a.copy()
    X_te_b[1:] += 100.0
    _, K_a, _ = build_train_whitened_timecell_keys(X_tr, X_te_a, list(range(9)))
    _, K_b, _ = build_train_whitened_timecell_keys(X_tr, X_te_b, list(range(9)))
    assert float(np.max(np.abs(K_a[0] - K_b[0]))) == 0.0


def test_soft_gated_pooling_rejects_byzantine_and_constant_donors():
    """
    Construct 3 competent noisy S_3 donors with DECORRELATED rival errors + 3 broken donors
    (1 constant-collapse donor, 2 uniform-random poison donors).
    Verify:
      1. Soft coherence gate (`power=0.5`, `abs_floor=0.30`, `rel_floor=0.45`) assigns
         EXACT `0.0` weight to ALL 3 broken donors while keeping all 3 competent donors active!
      2. Harvested soft-gated bundle recovers exact S_3 multi-step composition (100% accuracy).
    """
    rng = np.random.default_rng(1604)
    states = list(itertools.permutations((0, 1, 2)))
    donor_trans: dict[str, list[tuple[int, int, tuple[int, int, int], tuple[int, int, int]]]] = {
        "comp_a": [],
        "comp_b": [],
        "comp_c": [],
        "const_collapse": [],
        "random_poison_1": [],
        "random_poison_2": [],
    }
    # 3 competent donors with 30% decorrelated errors (each donor errs toward a different offset)
    for step_i in range(240):
        st = states[int(rng.integers(0, 6))]
        m = int(rng.integers(0, 4))
        gt = _s3_apply(st, m)
        gt_idx = states.index(gt)
        for d_idx, dn in enumerate(("comp_a", "comp_b", "comp_c")):
            if rng.random() < 0.30:
                dst = states[(gt_idx + 1 + d_idx) % 6]
            else:
                dst = gt
            donor_trans[dn].append((0, m, st, dst))
        donor_trans["const_collapse"].append((0, m, st, states[0]))
        donor_trans["random_poison_1"].append((0, m, st, states[int(rng.integers(0, 6))]))
        donor_trans["random_poison_2"].append((0, m, st, states[int(rng.integers(0, 6))]))

    res = harvest_soft_gated_multimodel_bundle(
        donor_trans,
        n_sectors=1,
        n_moves=4,
        expected_steps_by_sector=[240],
        sector_init_symbols={0: states},
        fiber_dim=16,
        cc_steps=60,
        power=0.5,
        abs_coherence_floor=0.30,
        rel_coherence_floor=0.45,
        seed=1605,
    )
    w = res["weights_by_sector"][0]
    assert w["const_collapse"] == 0.0
    assert w["random_poison_1"] == 0.0
    assert w["random_poison_2"] == 0.0
    assert all(w[dn] > 0.0 for dn in ("comp_a", "comp_b", "comp_c"))
    assert res["max_orth_err"] < 1e-13

    # Verify exact 4-step composition on held-out sequences
    fib = res["bundle"]["sector_fibers"][0]
    Z_f, s2i = fib["Z_fiber"], fib["state_to_idx"]
    hits = 0
    for _ in range(30):
        s_cur = states[int(rng.integers(0, 6))]
        seq = [int(rng.integers(0, 4)) for _ in range(4)]
        gt = s_cur
        for m in seq:
            gt = _s3_apply(gt, m)
        ro = rollout_associative_step_chain(Z_f[s2i[s_cur]], seq, res["bundle"]["bank"])
        pred = int(np.argmax(Z_f @ ro["z_final"]))
        hits += int(pred == s2i[gt])
    assert hits == 30


def test_physical_c0_candidate_wta_contains_zero_argmax_in_ast():
    """AST hygiene gate: `physical_c0_candidate_wta_decision` must NEVER call argmax/argmin/sorted/max."""
    src = inspect.getsource(physical_c0_candidate_wta_decision)
    tree = ast.parse(src)
    forbidden = {"argmax", "argmin", "argsort", "argpartition", "sorted", "max", "min"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden:
                found.append(node.func.id)
            elif isinstance(node.func, ast.Attribute) and node.func.attr in forbidden:
                found.append(node.func.attr)
    assert not found, f"Forbidden discrete ranking call in physical_c0_candidate_wta_decision: {found}"


def test_physical_c0_candidate_wta_mock_fail_closed_behavior():
    """Verify fail-closed behavior (abstain on tie / multi-lit, exact port match on clean 1-lit)."""
    class _FakeCfg:
        def __init__(self, **kw):
            self.kw = kw

    class _FakeBody:
        def __init__(self, cfg, seed=0):
            self.cands = []
            self.ports = []

        def present_and_learn(self, x, y, commit_broadcast=0.0):
            self.cands.append(np.asarray(x, dtype=np.float64))
            self.ports.append(np.asarray(y, dtype=np.float64))

        def query_recall(self, q):
            dots = [float(np.dot(q, c)) for c in self.cands]
            hi = [i for i, d in enumerate(dots) if d > 0.9]
            if len(hi) == 1:
                return {"y_out": self.ports[hi[0]], "n_lit": 1, "t_stop": 42}
            return {"y_out": np.zeros_like(q), "n_lit": len(hi), "t_stop": 160}

    cands = [np.eye(8)[i] for i in range(6)]
    r_win = physical_c0_candidate_wta_decision(cands[3], cands, _FakeBody, _FakeCfg, seed=1)
    assert r_win["chosen_idx"] == 3 and not r_win["abstained"] and r_win["n_lit"] == 1
    r_tie = physical_c0_candidate_wta_decision(np.zeros(8), cands, _FakeBody, _FakeCfg, seed=2)
    assert r_tie["chosen_idx"] is None and r_tie["abstained"]
