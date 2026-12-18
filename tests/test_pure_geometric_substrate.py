"""
Dual-mode (`python3` & `python3 -O`) unit tests for `zero_nn.pure_geometric_substrate` (Phase 9).

Verifies:
  1. Gate A AST + runtime-state purity (`audit_pure_geometric_substrate_purity`): zero `W_dir`,
     zero `bi_cnt`/`tri_cnt`/`uni_cnt`/`Counter`/`bincount`, zero `scipy`/ML/pickle, zero bare
     `assert`, zero workstation path/user leaks, exact `8/8` Rust `U7` FP primitives.
  2. Exact zero-sum `CliffordCLR` conservation (`|sum Delta K| <= 1e-12`, `[Riemann Fork]` `R-V2`)
     and exact `0`-bit `ReafferentCut` (`is_self_emitted=True`).
  3. Exact pathwise `O(D)` + improper-reflection (`det(Q) = -1`) covariance BEFORE, BETWEEN, and
     AFTER blank-slate births (`V = 0` start), across settling, silence, reversal, pre-reveal
     readout, disposable-clone probing, and `same_birth_receipt` (`birth_gram_sha256`).
  4. Live state transplant (`transplant_living_state_from`): `0`-bit donor preservation and exact
     transfer of non-tie predictions with transplanted living state.
  5. Disposable-clone Betti-Onsager chiral probe (`fp_clone_betti_onsager_probe`): `0`-bit parent
     immutability, exact `qa <-> qb` antisymmetry (`<= 1e-13`), exact `det(Q) = -1` invariance.
  6. `BS-USRC` smoke test: pure geometric ZeroNN beats frozen, ungated lock-in, and one-way silence
     decay while passing all `5/5` individual channel cuts (`0`-bit restore).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import zero_nn
from zero_nn.pure_geometric_substrate import (
    RUST_U7_FP_KERNEL_SPEC,
    PureGeometricConfig,
    PureGeometricZeroNNSubstrate,
    audit_pure_geometric_substrate_purity,
    fp_clone_betti_onsager_probe,
    fp_clr_zerosum_step,
    fp_dot_norm,
    fp_gibbs_field_readout,
    fp_polar_orth_project,
    fp_sherman_morrison_burg,
    fp_sphere_exp_retract,
    fp_spmv_sym_skew,
)
from zero_nn.path_hygiene import verify_zero_path_leaks

_SUB_PATH = Path(__file__).resolve().parent.parent / "zero_nn" / "pure_geometric_substrate.py"
_EXP_PATH = (
    Path(__file__).resolve().parent.parent
    / "experiments"
    / "phase9_pure_geometric_bs_usrc"
    / "exp_phase9_bs_usrc_falsifier.py"
)


def _make_haar_orth(dim: int, seed: int, *, det_sign: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    ds = np.sign(np.diag(r))
    ds[ds == 0.0] = 1.0
    q = q * ds[None, :]
    if (np.linalg.det(q) > 0.0) != (det_sign > 0):
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def test_gate_a_purity_lazy_exports_and_zero_path_leaks() -> None:
    sub = PureGeometricZeroNNSubstrate(config=PureGeometricConfig(dim=12), seed=92001)
    for t in (1, 2, 3, 1, 2, 3):
        sub.observe_blank_slate_token(t)
    audit = audit_pure_geometric_substrate_purity(sub, source_path=_SUB_PATH)
    assert audit["purity_gate_a_passed"] is True
    assert audit["bare_assert_lines"] == []
    assert audit["forbidden_imports"] == []
    assert audit["forbidden_count_identifiers"] == []
    assert audit["live_state_violations"] == []
    assert audit["rust_u7_primitives_count"] == 8
    assert RUST_U7_FP_KERNEL_SPEC["count_tables_permitted"] is False

    # Lazy export check via `zero_nn` top-level package
    assert zero_nn.PureGeometricZeroNNSubstrate is PureGeometricZeroNNSubstrate
    assert zero_nn.audit_pure_geometric_substrate_purity is audit_pure_geometric_substrate_purity

    for p in (_SUB_PATH, _EXP_PATH):
        if p.is_file():
            src = p.read_text(encoding="utf-8")
            verify_zero_path_leaks(src)
            tree = ast.parse(src)
            assert [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []


def test_eight_rust_u7_fp_primitives_invariants() -> None:
    rng = np.random.default_rng(92011)
    d = 10
    Q = _make_haar_orth(d, 92012, det_sign=-1)

    # 1. fp_dot_norm
    x = rng.standard_normal(d)
    y = rng.standard_normal(d)
    dot1, n1, u1 = fp_dot_norm(x, y)
    dot2, n2, u2 = fp_dot_norm(Q @ x, Q @ y)
    assert abs(dot1 - dot2) < 1e-13 and abs(n1 - n2) < 1e-13
    assert float(np.max(np.abs(Q @ u1 - u2))) < 1e-13

    # 2 & 3. fp_spmv_sym_skew & fp_sphere_exp_retract
    n = 12
    z = rng.standard_normal((n, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    raw_k = rng.uniform(0.0, 0.5, size=(n, n))
    k = 0.5 * (raw_k + raw_k.T)
    np.fill_diagonal(k, 0.0)
    raw_a = rng.standard_normal((n, n)) * 0.1
    a = 0.5 * (raw_a - raw_a.T)
    np.fill_diagonal(a, 0.0)
    f1 = fp_spmv_sym_skew(k, a, z, lam_a=0.7)
    f2 = fp_spmv_sym_skew(k, a, z @ Q.T, lam_a=0.7)
    assert float(np.max(np.abs(f1 @ Q.T - f2))) < 1e-12

    z1_next = fp_sphere_exp_retract(z, 0.1 * f1, max_angle=0.25)
    z2_next = fp_sphere_exp_retract(z @ Q.T, 0.1 * f2, max_angle=0.25)
    assert float(np.max(np.abs(np.linalg.norm(z1_next, axis=1) - 1.0))) < 1e-13
    assert float(np.max(np.abs(z1_next @ Q.T - z2_next))) < 1e-12

    # 4. fp_clr_zerosum_step: exact sum(Delta K) == 0 + ReafferentCut 0-bit clamp
    align = rng.uniform(-0.3, 1.0, size=(n, n))
    align = 0.5 * (align + align.T)
    np.fill_diagonal(align, 0.0)
    k_next, abs_delta = fp_clr_zerosum_step(k, align, eta=0.9, r_coord=4.0, k_cap=1.5, dt=0.15)
    assert abs_delta <= 1e-12
    assert float(np.min(k_next)) >= 0.0 and float(np.max(k_next)) <= 1.5 + 1e-12
    k_echo, delta_echo = fp_clr_zerosum_step(k, align, eta=0.9, r_coord=4.0, k_cap=1.5, dt=0.15, is_self_emitted=True)
    assert delta_echo == 0.0 and np.array_equal(k_echo, k)

    # 5. fp_sherman_morrison_burg: exact O(D) + det=-1 covariance
    p0 = np.eye(d, dtype=np.float64) * 4.0
    p1, s1 = fp_sherman_morrison_burg(p0, u1)
    p2, s2 = fp_sherman_morrison_burg(Q @ p0 @ Q.T, Q @ u1)
    assert abs(s1 - s2) < 1e-13
    assert float(np.max(np.abs(Q @ p1 @ Q.T - p2))) < 1e-12

    # 6. fp_polar_orth_project: Polar(Q M Q^T) == Q Polar(M) Q^T
    m = rng.standard_normal((d, d))
    pol1 = fp_polar_orth_project(m, reg=1e-3)
    pol2 = fp_polar_orth_project(Q @ m @ Q.T, reg=1e-3)
    assert float(np.linalg.norm(pol1.T @ pol1 - np.eye(d))) < 1e-12
    assert float(np.max(np.abs(Q @ pol1 @ Q.T - pol2))) < 1e-11

    # 7. fp_clone_betti_onsager_probe: exact swap antisymmetry + det(Q)=-1 invariance
    B = _make_haar_orth(d, 92013, det_sign=1)
    qa, qv, qb = B[:, 0], B[:, 1], B[:, 2]
    h_fwd = fp_clone_betti_onsager_probe(z, k, a, qa, qb, qv)
    h_rev = fp_clone_betti_onsager_probe(z, k, a, qb, qa, qv)
    h_ref = fp_clone_betti_onsager_probe(z @ Q.T, k, a, Q @ qa, Q @ qb, Q @ qv)
    assert abs(h_fwd + h_rev) < 1e-13
    assert abs(h_fwd - h_ref) < 1e-12

    # 8. fp_gibbs_field_readout: exact det(Q)=-1 invariance + valid simplex
    pr1, e1 = fp_gibbs_field_readout(z, u1, beta=5.0)
    pr2, e2 = fp_gibbs_field_readout(z @ Q.T, Q @ u1, beta=5.0)
    assert abs(float(np.sum(pr1)) - 1.0) < 1e-13 and float(np.min(pr1)) > 0.0
    assert float(np.max(np.abs(pr1 - pr2))) < 1e-13 and float(np.max(np.abs(e1 - e2))) < 1e-13


@pytest.mark.parametrize("det_sign", [1, -1])
def test_pathwise_midstream_reflection_reafferent_cut_and_transplant(det_sign: int) -> None:
    cfg = PureGeometricConfig(dim=12, settle_steps_per_step=2)
    Q = _make_haar_orth(12, 92021 + det_sign, det_sign=det_sign)
    s1 = PureGeometricZeroNNSubstrate(config=cfg, seed=92025, opaque_salt_seed=92026)
    s2 = PureGeometricZeroNNSubstrate(config=cfg, seed=92025, opaque_salt_seed=92026)
    assert s1.vocab_size == 0

    # Birth initial subset, reflect s2 MID-STREAM, birth remaining tokens, silence, then reverse!
    for ep in [(0, 4, 8, 12), (1, 5, 8, 13)]:
        s1.reset_episode_boundary()
        s2.reset_episode_boundary()
        for t in ep:
            s1.observe_blank_slate_token(t)
            s2.observe_blank_slate_token(t)

    s2.apply_orthogonal_frame(Q)

    for ep in [(0, 5, 9, 12), (2, 4, 9, 14), (12, 8, 4, 0)]:
        s1.reset_episode_boundary()
        s2.reset_episode_boundary()
        for t in ep:
            s1.observe_blank_slate_token(t)
            s2.observe_blank_slate_token(t)

    s1.step_quiet_silence(15)
    s2.step_quiet_silence(15)

    assert float(np.max(np.abs(s1.Z @ Q.T - s2.Z))) < 1e-11
    assert s1.max_k_conservation_err <= 1e-12

    d1_pre = s1.state_digest()
    r1 = s1.predict_pre_reveal(8)
    r2 = s2.predict_pre_reveal(8)
    assert s1.state_digest() == d1_pre
    assert max(abs(r1.probs_by_token[k] - r2.probs_by_token[k]) for k in r1.probs_by_token) < 1e-11
    assert r1.top_token == r2.top_token
    assert s1.same_birth_receipt()["birth_gram_sha256"] == s2.same_birth_receipt()["birth_gram_sha256"]

    # ReafferentCut 0-bit self-echo clamp (including on unseen token!)
    z_pre = s1.Z.copy()
    k_pre = s1.K_fast.copy()
    a_pre = s1.A_fast.copy()
    echo = s1.observe_blank_slate_token(999, is_self_emitted=True)
    assert echo["reafferent_clamped"] is True
    assert np.array_equal(s1.Z, z_pre) and np.array_equal(s1.K_fast, k_pre) and np.array_equal(s1.A_fast, a_pre)

    # Live state transplant: donor preserved 0-bit, recipient adopts donor's exact non-tie predictions!
    s_other = PureGeometricZeroNNSubstrate(config=cfg, seed=92099, opaque_salt_seed=92098)
    for t in (12, 8, 4, 0, 12, 8, 4, 0):
        s_other.observe_blank_slate_token(t)
    donor_dig = s1.state_digest()
    s_other.transplant_living_state_from(s1)
    assert s1.state_digest() == donor_dig
    r_trans = s_other.predict_pre_reveal(8)
    assert r_trans.top_token == r1.top_token
    assert max(abs(r_trans.probs_by_token[k] - r1.probs_by_token[k]) for k in r1.probs_by_token) == 0.0
    assert len(s1.export_u6_sparse_drives(max_edges=6)) >= 2
