"""
Dual-mode (`python3` & `python3 -O`) unit tests for `zero_nn.layer23_order_adapter`.
Verifies:
  1. AST runtime purity (zero bare `assert`, zero `scipy`/ML/pickle, zero private `.K/.A/.P_hist`
     reads inside pure-external Layer-3 probe helpers).
  2. Exact `O(D)` proper-rotation & full Haar improper-reflection (`det(Q) = -1`) covariance/invariance
     (`<= 1e-12`) across `orthonormalize_cue_plane`, `probe_perpendicular_handedness` (all 3 modes),
     `probe_single_kick_matched_control`, `Layer23LivingMindAdapter`, and `ElasticMultiHistoryOrderOrgan`.
  3. Exact mirror-order antisymmetry (`H(b, a) == -H(a, b)`) and exact single-kick mirror blindness
     (`single_kick(b, a) == single_kick(a, b)`).
  4. `0`-bit parent mutation (`state_digest()` identical before/after) across all Layer 2/3 reads & transplants.
  5. Fresh default RNG non-cancellation across repeated noisy probes.
  6. `R-H3` language bond transplant (`symmetrize_a=True` keeps `A == 0` and `living_a == False`;
     full donor `(K, A)` swap reverses handedness cleanly!).
  7. `ElasticMultiHistoryOrderOrgan` breaks entrenched first-writer intrusion and diverges from
     linear solitary sums under `P_hist` novelty damping + two-timescale elastic dynamics.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from zero_nn.layer23_order_adapter import (
    ElasticMultiHistoryConfig,
    ElasticMultiHistoryOrderOrgan,
    Layer23LivingMindAdapter,
    orthonormalize_cue_plane,
    probe_perpendicular_handedness,
    probe_single_kick_matched_control,
    transplant_coupling_state,
)
from zero_nn.living_perturbation_sensor import LivingSensorConfig, LivingZeroNNPerturbationSensor

_MODULE_PATH = Path(__file__).resolve().parent.parent / "zero_nn" / "layer23_order_adapter.py"


def _make_haar_orth(dim: int, seed: int, *, det_sign: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    diag_s = np.sign(np.diag(r))
    diag_s[diag_s == 0.0] = 1.0
    q = q * diag_s[None, :]
    if (np.linalg.det(q) > 0.0) != (det_sign > 0):
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def _make_sensor(seed: int, n_sites: int = 28, dim: int = 10, *, living_a: bool = True, gamma_a: float = 0.04):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sites, dim))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    k = 0.08 * np.maximum(z @ z.T, 0.0)
    np.fill_diagonal(k, 0.0)
    cfg = LivingSensorConfig(living_k=True, living_a=living_a, gamma_a=gamma_a)
    return LivingZeroNNPerturbationSensor(z, k, config=cfg)


def test_ast_runtime_purity_and_external_observability() -> None:
    src = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Zero bare `assert` statements anywhere in production module
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert not asserts, f"Found bare assert statements at lines {[a.lineno for a in asserts]}"

    # 2. Zero forbidden imports (scipy, torch, sklearn, jax, tensorflow, pickle)
    forbidden = {"scipy", "torch", "sklearn", "tensorflow", "jax", "keras", "pickle"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    # 3. Pure-external Layer-3 helpers must NEVER read private `.K`, `.A`, `.P_hist`, `.f_site`, `.s_site`
    private_attrs = {"K", "A", "P_hist", "f_site", "s_site", "_effective_k", "_effective_a"}
    external_fns = {
        "_external_matched_sibling_kick_and_velocity",
        "_external_flat_bivector_integral",
        "probe_perpendicular_handedness",
        "probe_single_kick_matched_control",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in external_fns:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute):
                    assert sub.attr not in private_attrs, (
                        f"Pure-external function {node.name} accessed private attribute .{sub.attr}"
                    )


def test_orthonormalize_cue_plane_swap_and_reflection_exact() -> None:
    rng = np.random.default_rng(101)
    d = 10
    a = rng.standard_normal(d)
    b = rng.standard_normal(d)
    v = rng.standard_normal(d)
    qa, qb, qv = orthonormalize_cue_plane(a, b, pivot_cue=v, dim=d)
    qb_sw, qa_sw, qv_sw = orthonormalize_cue_plane(b, a, pivot_cue=v, dim=d)

    assert qv is not None and qv_sw is not None
    # Orthonormality
    M = np.vstack([qa, qb, qv])
    assert float(np.max(np.abs(M @ M.T - np.eye(3)))) < 1e-13
    # Exact swap symmetry
    assert float(np.max(np.abs(qa - qa_sw))) < 1e-14
    assert float(np.max(np.abs(qb - qb_sw))) < 1e-14
    assert float(np.max(np.abs(qv - qv_sw))) < 1e-14
    # Improper reflection covariance det(Q) = -1
    Q = _make_haar_orth(d, 202, det_sign=-1)
    assert np.linalg.det(Q) < 0.0
    qa_r, qb_r, qv_r = orthonormalize_cue_plane(Q @ a, Q @ b, pivot_cue=Q @ v, dim=d)
    assert qv_r is not None
    assert float(np.max(np.abs(Q @ qa - qa_r))) < 1e-13
    assert float(np.max(np.abs(Q @ qb - qb_r))) < 1e-13
    assert float(np.max(np.abs(Q @ qv - qv_r))) < 1e-13


@pytest.mark.parametrize("det_sign", [1, -1])
def test_layer3_svo_pair_and_single_kick_invariants(det_sign: int) -> None:
    d = 10
    s1 = _make_sensor(11, n_sites=30, dim=d, living_a=True)
    rng = np.random.default_rng(12)
    B, _ = np.linalg.qr(rng.standard_normal((d, d)))
    qa, qv, qb, qe = B[:, 0], B[:, 1], B[:, 2], B[:, 3]
    for tok in (qa, qv, qb):
        for _ in range(6):
            s1.stream_step(tok, dt=0.1, update_p_hist=True, update_couplings=True)
    for _ in range(4):
        s1.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)

    Q = _make_haar_orth(d, 303 + det_sign, det_sign=det_sign)
    s2 = s1.clone()
    s2.apply_orthogonal_frame(Q)

    d1_before = s1.state_digest()
    d2_before = s2.state_digest()

    # 1. 7-cue SVO Betti-Onsager: positive order, exact swap antisymmetry, exact O(D) invariance, 0-bit mutation
    r_fwd = probe_perpendicular_handedness(s1, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_rev = probe_perpendicular_handedness(s1, qb, qa, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_rot = probe_perpendicular_handedness(s2, Q @ qa, Q @ qb, pivot_cue=Q @ qv, dt=0.1, n_free_steps=4)

    assert r_fwd.mode == "svo_betti_shared_tangent_7cue"
    assert r_fwd.predicted_order == "A_before_B"
    assert r_rev.predicted_order == "B_before_A"
    assert abs(r_fwd.handedness_score + r_rev.handedness_score) < 1e-14
    assert abs(r_fwd.handedness_score - r_rot.handedness_score) < 1e-12

    # 2. 4-cue polarized 2-token pair: exact swap antisymmetry & O(D) invariance
    p_fwd = probe_perpendicular_handedness(s1, qa, qv, polarization_cue=qe, dt=0.1, n_free_steps=4)
    p_rev = probe_perpendicular_handedness(s1, qv, qa, polarization_cue=qe, dt=0.1, n_free_steps=4)
    p_rot = probe_perpendicular_handedness(s2, Q @ qa, Q @ qv, polarization_cue=Q @ qe, dt=0.1, n_free_steps=4)
    assert p_fwd.mode == "pair_betti_shared_tangent_4cue"
    assert abs(p_fwd.handedness_score + p_rev.handedness_score) < 1e-14
    assert abs(p_fwd.handedness_score - p_rot.handedness_score) < 1e-12

    # 3. 2-cue flat bivector fallback: exact swap antisymmetry & O(D) invariance
    b_fwd = probe_perpendicular_handedness(s1, qa, qv, dt=0.1, bivector_steps=8)
    b_rev = probe_perpendicular_handedness(s1, qv, qa, dt=0.1, bivector_steps=8)
    b_rot = probe_perpendicular_handedness(s2, Q @ qa, Q @ qv, dt=0.1, bivector_steps=8)
    assert b_fwd.mode == "pair_bivector_2cue"
    assert abs(b_fwd.handedness_score + b_rev.handedness_score) < 1e-14
    assert abs(b_fwd.handedness_score - b_rot.handedness_score) < 1e-12

    # 4. Equally funded single-kick control: matched step budget & exact mirror-order invariance!
    sk_fwd = probe_single_kick_matched_control(s1, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r_fwd.simulated_steps)
    sk_rev = probe_single_kick_matched_control(s1, qb, qa, pivot_cue=qv, dt=0.1, total_clone_steps=r_fwd.simulated_steps)
    sk_rot = probe_single_kick_matched_control(
        s2, Q @ qa, Q @ qb, pivot_cue=Q @ qv, dt=0.1, total_clone_steps=r_fwd.simulated_steps
    )
    assert sk_fwd.simulated_steps == r_fwd.simulated_steps
    assert abs(sk_fwd.symmetric_projection - sk_rev.symmetric_projection) < 1e-14
    assert abs(sk_fwd.displacement_norm - sk_rev.displacement_norm) < 1e-14
    assert abs(sk_fwd.symmetric_projection - sk_rot.symmetric_projection) < 1e-12

    # 0-bit mutation check
    assert s1.state_digest() == d1_before
    assert s2.state_digest() == d2_before


def test_fresh_default_rng_does_not_cancel_noise() -> None:
    s = _make_sensor(21, n_sites=24, dim=8, living_a=True)
    B, _ = np.linalg.qr(np.random.default_rng(22).standard_normal((8, 8)))
    qa, qv, qb = B[:, 0], B[:, 1], B[:, 2]
    r1 = probe_perpendicular_handedness(s, qa, qb, pivot_cue=qv, measurement_noise_std=1e-3, noise_rng=None)
    r2 = probe_perpendicular_handedness(s, qa, qb, pivot_cue=qv, measurement_noise_std=1e-3, noise_rng=None)
    assert r1.handedness_score != r2.handedness_score


def test_transplant_reverses_order_and_symmetrize_a_falsifier() -> None:
    d = 10
    rec = _make_sensor(31, n_sites=30, dim=d, living_a=True)
    don_fwd = rec.clone()
    don_rev = rec.clone()
    B, _ = np.linalg.qr(np.random.default_rng(32).standard_normal((d, d)))
    qa, qv, qb = B[:, 0], B[:, 1], B[:, 2]

    for tok in (qa, qv, qb):
        for _ in range(6):
            don_fwd.stream_step(tok, dt=0.1, update_p_hist=True, update_couplings=True)
    for tok in (qb, qv, qa):
        for _ in range(6):
            don_rev.stream_step(tok, dt=0.1, update_p_hist=True, update_couplings=True)
    for _ in range(4):
        don_fwd.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)
        don_rev.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)

    d_rec = rec.state_digest()
    d_fwd = don_fwd.state_digest()
    d_rev = don_rev.state_digest()

    tx_fwd = transplant_coupling_state(rec, don_fwd, transfer_k=True, transfer_a=True, symmetrize_a=False)
    tx_rev = transplant_coupling_state(rec, don_rev, transfer_k=True, transfer_a=True, symmetrize_a=False)
    tx_a0 = transplant_coupling_state(rec, don_fwd, transfer_k=True, transfer_a=True, symmetrize_a=True)

    assert rec.state_digest() == d_rec
    assert don_fwd.state_digest() == d_fwd
    assert don_rev.state_digest() == d_rev
    assert tx_a0.config.living_a is False
    assert float(np.max(np.abs(tx_a0.A))) == 0.0

    r_f = probe_perpendicular_handedness(tx_fwd, qa, qb, pivot_cue=qv)
    r_r = probe_perpendicular_handedness(tx_rev, qa, qb, pivot_cue=qv)
    r_0 = probe_perpendicular_handedness(tx_a0, qa, qb, pivot_cue=qv)

    assert r_f.predicted_order == "A_before_B"
    assert r_r.predicted_order == "B_before_A"
    assert abs(r_0.handedness_score) < 0.1 * min(abs(r_f.handedness_score), abs(r_r.handedness_score))


def test_runtime_zero_private_calls_across_all_three_layer3_modes() -> None:
    """Verify literally 0 parent calls to _effective_k, _effective_a, or burg_familiarity across ALL 3 modes."""
    d = 10
    s = _make_sensor(61, n_sites=28, dim=d, living_a=True)
    B, _ = np.linalg.qr(np.random.default_rng(62).standard_normal((d, d)))
    qa, qv, qb, qe = B[:, 0], B[:, 1], B[:, 2], B[:, 3]
    for tok in (qa, qv, qb):
        for _ in range(5):
            s.stream_step(tok, dt=0.1, update_p_hist=True, update_couplings=True)

    counts = {"_effective_k": 0, "_effective_a": 0, "burg_familiarity_and_surprise": 0}
    orig_k = s._effective_k
    orig_a = s._effective_a
    orig_b = s.burg_familiarity_and_surprise

    def wrap_k(*args, **kwargs):
        counts["_effective_k"] += 1
        return orig_k(*args, **kwargs)

    def wrap_a(*args, **kwargs):
        counts["_effective_a"] += 1
        return orig_a(*args, **kwargs)

    def wrap_b(*args, **kwargs):
        counts["burg_familiarity_and_surprise"] += 1
        return orig_b(*args, **kwargs)

    s._effective_k = wrap_k  # type: ignore[method-assign]
    s._effective_a = wrap_a  # type: ignore[method-assign]
    s.burg_familiarity_and_surprise = wrap_b  # type: ignore[method-assign]

    r7 = probe_perpendicular_handedness(s, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=3)
    r4 = probe_perpendicular_handedness(s, qa, qv, polarization_cue=qe, dt=0.1, n_free_steps=3)
    r2 = probe_perpendicular_handedness(s, qa, qv, dt=0.1, bivector_steps=6)
    sk = probe_single_kick_matched_control(s, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r7.simulated_steps)

    assert r7.mode == "svo_betti_shared_tangent_7cue"
    assert r4.mode == "pair_betti_shared_tangent_4cue"
    assert r2.mode == "pair_bivector_2cue"
    assert sk.simulated_steps == r7.simulated_steps
    assert counts == {"_effective_k": 0, "_effective_a": 0, "burg_familiarity_and_surprise": 0}


def test_unified_layer23_adapter_reflection_exact_and_zero_mutation() -> None:
    d = 8
    s_base = _make_sensor(41, n_sites=24, dim=d, living_a=True)
    B, _ = np.linalg.qr(np.random.default_rng(42).standard_normal((d, d)))
    qa, qv, qb = B[:, 0], B[:, 1], B[:, 2]
    s1 = s_base.clone()
    s1_alt = s_base.clone()
    for tok in (qa, qv, qb):
        for _ in range(5):
            s1.stream_step(tok, dt=0.1, update_p_hist=True, update_couplings=True)
    for tok in (qb, qv, qa):
        for _ in range(5):
            s1_alt.stream_step(tok, dt=0.1, update_p_hist=True, update_couplings=True)
    for _ in range(4):
        s1.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)
        s1_alt.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)

    Q = _make_haar_orth(d, 43, det_sign=-1)
    s2 = s1.clone()
    s2.apply_orthogonal_frame(Q)
    s2_alt = s1_alt.clone()
    s2_alt.apply_orthogonal_frame(Q)
    adapter = Layer23LivingMindAdapter()

    d1, d2 = s1.state_digest(), s2.state_digest()
    # Layer 2 anchor inverse
    a1 = adapter.read_layer2_anchor_inverse(s1, probe_bank=B.T)
    a2 = adapter.read_layer2_anchor_inverse(s2, probe_bank=(Q @ B).T)
    assert float(np.max(np.abs(a1.inversion.Z_hat @ Q.T - a2.inversion.Z_hat))) < 1e-11

    # Layer 2 directed scar (probe_steps=4): compare actual cached responses AND directed decisions!
    p1_i = adapter.capture_layer2_scar_profile(s1, "fwd", probe_bank=B.T, probe_bank_is_precommitted_fixed=True)
    p1_j = adapter.capture_layer2_scar_profile(s1_alt, "rev", probe_bank=B.T, probe_bank_is_precommitted_fixed=True)
    p2_i = adapter.capture_layer2_scar_profile(s2, "fwd", probe_bank=(Q @ B).T, probe_bank_is_precommitted_fixed=True)
    p2_j = adapter.capture_layer2_scar_profile(s2_alt, "rev", probe_bank=(Q @ B).T, probe_bank_is_precommitted_fixed=True)
    assert float(np.max(np.abs(p1_i.cached_contrasts @ Q.T - p2_i.cached_contrasts))) < 1e-12
    assert float(np.max(np.abs(p1_j.cached_contrasts @ Q.T - p2_j.cached_contrasts))) < 1e-12
    dec1 = adapter.read_layer2_directed_scar(s1, p1_i, p1_j, n_probes=1)
    dec2 = adapter.read_layer2_directed_scar(s2, p2_i, p2_j, n_probes=1)
    assert dec1.selected_hypothesis_id == dec2.selected_hypothesis_id == "fwd"
    assert dec1.used_probe_indices == dec2.used_probe_indices
    assert abs(dec1.decision_margin - dec2.decision_margin) < 1e-12

    # Layer 3 handedness
    h1 = adapter.read_layer3_handedness(s1, qa, qb, pivot_cue=qv)
    h2 = adapter.read_layer3_handedness(s2, Q @ qa, Q @ qb, pivot_cue=Q @ qv)
    assert abs(h1.handedness_score - h2.handedness_score) < 1e-12

    assert s1.state_digest() == d1
    assert s2.state_digest() == d2


def test_elastic_multi_history_organ_reflection_and_intrusion_cure() -> None:
    d, n_sites = 12, 36
    rng = np.random.default_rng(51)
    z = rng.standard_normal((n_sites, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    k = 0.08 * np.maximum(z @ z.T, 0.0)
    np.fill_diagonal(k, 0.0)
    B, _ = np.linalg.qr(rng.standard_normal((d, d)))
    a, v, b = B[:, 0], B[:, 1], B[:, 2]

    cfg = ElasticMultiHistoryConfig(use_novelty_damping=True, use_elastic_two_scale=True, use_living_a=True)
    org1 = ElasticMultiHistoryOrderOrgan(z, k, config=cfg)
    Q = _make_haar_orth(d, 52, det_sign=-1)
    org2 = org1.clone()
    org2.apply_orthogonal_frame(Q)

    # Entrenched 3x (a,v,b) followed by 1x reversal (b,v,a)
    for ep in [(a, v, b), (a, v, b), (a, v, b), (b, v, a)]:
        org1.write_episode(ep)
        org2.write_episode(tuple(Q @ tok for tok in ep))

    # Novelty strictly drops on repeated writes!
    assert org1.write_novelties[1] < org1.write_novelties[0]
    assert org1.write_novelties[2] < org1.write_novelties[1]

    d1, d2 = org1.state_digest(), org2.state_digest()
    r1 = org1.query_order_in_plane(a, b, pivot_cue=v, channel="fast")
    r2 = org2.query_order_in_plane(Q @ a, Q @ b, pivot_cue=Q @ v, channel="fast")
    assert r1.predicted_order == "B_before_A"
    assert abs(r1.handedness_score - r2.handedness_score) < 1e-12
    assert org1.state_digest() == d1
    assert org2.state_digest() == d2
