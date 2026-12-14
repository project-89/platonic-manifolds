"""
Dual-mode (`python3` and `python3 -O`) test suite for `zero_nn.active_geometric_reader`.
Tests Lean-grounded `AnchorRecovery.lean` inverse recovery, `anchor_stability` bounds,
dark/parallel/weak-norm abstention, `HistoryAddress.lean` pre-onset causality enforcement,
`O(D)` + improper reflection (`det(Q) = -1`) covariance, zero parent mutation, step-cost
accounting, and AST runtime purity (zero bare `assert`, zero `scipy`/ML, zero `argmax` in inverse).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from zero_nn.active_geometric_reader import (
    ActiveGeometricVisitReader,
    ActiveReaderConfig,
    align_cloud_via_calibration_axes,
    build_history_address_prior,
    build_standard_probe_bank,
    invert_direct_anchor_single,
    invert_direct_anchors,
    masked_cloud_cosine,
    rank_candidate_visits,
    read_active_geometric,
    read_coupling_channels,
    read_passive_cached_stream,
    read_passive_per_site,
    verify_anchor_recovery_lean_bound,
)
from zero_nn.living_perturbation_sensor import (
    LivingSensorConfig,
    LivingZeroNNPerturbationSensor,
    build_householder_reflection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "zero_nn" / "active_geometric_reader.py"


def _make_living_sensor(seed: int = 910001, N: int = 24, D: int = 12) -> tuple[LivingZeroNNPerturbationSensor, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sensor = LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        X, dormant_scale=0.02, config=LivingSensorConfig(), settle_birth=True, birth_steps=600, birth_tol=1e-6
    )
    seq = rng.standard_normal((10, D))
    seq /= np.linalg.norm(seq, axis=1, keepdims=True)
    sensor.stream_sequence(seq, steps_per_item=2, dt=0.1)
    return sensor, seq


def test_module_ast_purity_no_assert_no_ml_no_argmax_in_inverse() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    banned_imports = {"scipy", "torch", "tensorflow", "jax", "sklearn", "keras", "pickle"}
    banned_inverse_calls = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted", "sort"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            raise AssertionError(f"Bare assert found at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in banned_imports, f"Banned import {alias.name}"
        if isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in banned_imports, f"Banned import {node.module}"

    inverse_fn_names = {"invert_direct_anchor_single", "invert_direct_anchors"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in inverse_fn_names:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in banned_inverse_calls:
                    raise AssertionError(f"Banned selector .{sub.attr} in {node.name}")
                if isinstance(sub, ast.Name) and sub.id in banned_inverse_calls:
                    raise AssertionError(f"Banned selector {sub.id} in {node.name}")


def test_exact_lean_anchor_recovery_and_abstention_guards() -> None:
    rng = np.random.default_rng(910002)
    D = 12
    z = rng.standard_normal(D)
    z /= np.linalg.norm(z)
    q = rng.standard_normal(D)
    q /= np.linalg.norm(q)
    if float(np.dot(z, q)) < 0.2:
        q = -q if float(np.dot(z, q)) < -0.2 else (z + 0.5 * q)
        q /= np.linalg.norm(q)

    a = float(np.dot(z, q))
    f_ext = 1.6 * (a * a) * (q - a * z)
    res = invert_direct_anchor_single(q, f_ext)
    assert res["valid"] is True
    assert float(np.linalg.norm(res["z_hat"] - z)) < 1e-14
    assert math.isclose(res["denom_norm"], a, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res["stability_factor"], 4.0 / a, rel_tol=1e-12)

    # Dark site (<z, q> <= 0 -> zero displacement)
    dark = invert_direct_anchor_single(-q, np.zeros(D))
    assert dark["valid"] is False
    assert dark["abstain_reason"] == "WEAK_OR_DARK_RESPONSE"

    # Negative direct alignment (displacement points away from q)
    neg = invert_direct_anchor_single(q, -f_ext)
    assert neg["valid"] is False
    assert neg["abstain_reason"] == "NONPOSITIVE_DIRECT_ILLUMINATION"

    # Parallel site (z == q -> zero tangent displacement)
    par = invert_direct_anchor_single(z, np.zeros(D))
    assert par["valid"] is False

    # Near-orthogonal ill-conditioned site (small denominator ||q - <d, q> d|| < denom_floor)
    perp = rng.standard_normal(D)
    perp -= np.dot(perp, q) * q
    perp /= np.linalg.norm(perp)
    z_near_orth = 0.01 * q + math.sqrt(1.0 - 0.01**2) * perp
    d_orth = 0.1 * (q - 0.01 * z_near_orth)
    ill = invert_direct_anchor_single(q, d_orth, denom_floor=0.05)
    assert ill["valid"] is False
    assert ill["abstain_reason"] == "SMALL_DENOMINATOR_UNSTABLE"


def test_active_single_res_and_two_step_and_lean_stability_bound() -> None:
    sensor, _ = _make_living_sensor(910003)
    before = sensor.state_digest()
    assert float(np.linalg.norm(sensor.K)) > 0.0
    assert float(np.linalg.norm(sensor.A)) > 0.0

    ro_single = read_active_geometric(sensor, method="single_res_h01")
    ro_rep2 = read_active_geometric(sensor, method="single_res_rep2")
    ro_extrap = read_active_geometric(sensor, method="two_step_extrap")
    assert sensor.state_digest() == before

    assert ro_single.simulated_steps == 27
    assert ro_rep2.simulated_steps == 54
    assert ro_extrap.simulated_steps == 54
    assert ro_single.is_pre_onset_causal is True
    assert ro_single.observability_tier == "external_displacement_only"
    assert ro_single.inversion.abstained is False
    assert ro_single.inversion.valid_site_fraction == 1.0

    err_single = float(np.linalg.norm(ro_single.inversion.Z_hat - sensor.Z, axis=1).max())
    err_extrap = float(np.linalg.norm(ro_extrap.inversion.Z_hat - sensor.Z, axis=1).max())
    assert err_single < 5e-2
    assert err_extrap < 5e-3
    assert err_extrap < err_single

    # Verify Lean anchor_stability theorem directly on single-step displacements
    probes = build_standard_probe_bank(sensor.D)
    quiet = sensor.clone()
    quiet.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)
    disps = []
    for q in probes:
        drv = sensor.clone()
        drv.stream_step(q, dt=0.1, update_p_hist=False, update_couplings=True)
        disps.append(drv.Z - quiet.Z)
    audit = verify_anchor_recovery_lean_bound(sensor.Z, probes, np.stack(disps, axis=0))
    assert audit["n_pairs_checked"] > 100
    assert audit["all_satisfied"] is True
    assert audit["max_violation"] == 0.0


def test_orthogonal_and_reflection_covariance_and_calibration_alignment() -> None:
    sensor, _ = _make_living_sensor(910004)
    Q_refl = build_householder_reflection(sensor.D, seed=910099)
    assert float(np.linalg.det(Q_refl)) < 0.0

    probes = build_standard_probe_bank(sensor.D)
    ro_orig = read_active_geometric(sensor, probe_bank=probes, method="single_res_h01")

    s_rot = sensor.clone()
    s_rot.apply_orthogonal_frame(Q_refl)
    probes_rot = build_standard_probe_bank(sensor.D, frame=Q_refl)
    ro_rot_cov = read_active_geometric(s_rot, probe_bank=probes_rot, method="single_res_h01")

    cov_err = float(np.max(np.abs(ro_rot_cov.inversion.Z_hat - ro_orig.inversion.Z_hat @ Q_refl.T)))
    assert cov_err < 1e-12

    # Unaligned local-frame probes still preserve frame-invariant Gram matrix and align via public axes!
    ro_rot_local = read_active_geometric(s_rot, probe_bank=probes, method="single_res_h01")
    gram_rms_err = float(np.linalg.norm(ro_rot_local.inversion.gram_hat - ro_orig.inversion.gram_hat, ord="fro")) / float(sensor.N)
    assert gram_rms_err < 1e-2

    pub_axes_src = np.vstack([np.eye(sensor.D), -np.eye(sensor.D)])
    pub_axes_tgt = pub_axes_src @ Q_refl.T
    aligned = align_cloud_via_calibration_axes(ro_rot_local.inversion.Z_hat, pub_axes_tgt, pub_axes_src)
    align_err = float(np.linalg.norm(aligned - sensor.Z, axis=1).max())
    assert align_err < 5e-2


def test_history_address_causality_guard_and_hybrid_step_accounting() -> None:
    sensor, seq = _make_living_sensor(910005)
    before = sensor.state_digest()
    cue_new = seq[0]

    # Cue-conditioned post-onset read MUST be rejected by HistoryAddress prior builder
    ro_post = read_passive_per_site(sensor, cue_new, is_pre_onset_cached=False)
    assert sensor.state_digest() == before
    assert ro_post.is_pre_onset_causal is False
    assert ro_post.causal_regime == "cue_conditioned_post_onset"
    assert ro_post.simulated_steps == 2 * (ActiveReaderConfig().n_passive_lateral_steps + 1)
    assert ro_post.direct_plus_lateral_sites.shape == (sensor.N, 2 * sensor.D)
    with pytest.raises(ValueError, match="HistoryAddress.lean"):
        build_history_address_prior(ro_post)

    # Pre-onset cached stream read MUST be accepted by HistoryAddress prior builder
    s_stream = sensor.clone()
    stats, ro_cached = read_passive_cached_stream(s_stream, seq[-4:], steps_per_item=1, dt=0.1, cache_last_k=2)
    assert stats["cached_tokens"] == 2
    assert ro_cached.simulated_steps == 4
    assert ro_cached.is_pre_onset_causal is True
    pkt = build_history_address_prior(ro_cached, label="visit_demo")
    assert pkt.causal_regime == "pre_onset_causal"
    assert pkt.simulated_steps == 4

    # Internal coupling channel readout separates chiral A vs symmetric K cleanly
    ch = read_coupling_channels(s_stream)
    assert ch.observability_tier == "internal_coupling_channel"
    assert ch.is_pre_onset_causal is True
    assert ch.chiral_A_field.shape == (s_stream.N, s_stream.D)
    assert ch.sym_K_field.shape == (s_stream.N, s_stream.D)
    assert ch.a_frob > 0.0 and ch.k_frob > 0.0

    # Hybrid reader skips active probe when passive margin is high, and escalates when ambiguous!
    reader = ActiveGeometricVisitReader(ActiveReaderConfig(hybrid_margin_threshold=0.05))
    z_a = s_stream.Z.copy()
    z_b = -s_stream.Z.copy()
    protos_easy = {"v0": z_a, "v1": z_b}
    res_easy = reader.select_visit_hybrid(s_stream, ro_cached, protos_easy)
    assert res_easy.selected_visit_id == "v0"
    assert res_easy.escalated_to_active is False
    assert res_easy.simulated_steps == ro_cached.simulated_steps

    # Ambiguous prototypes (nearly tied) force escalation to active 27-step probe
    protos_amb = {"v0": z_a, "v1": z_a.copy()}
    res_amb = reader.select_visit_hybrid(s_stream, ro_cached, protos_amb)
    assert res_amb.escalated_to_active is True
    assert res_amb.abstained is True
    assert res_amb.abstain_reason == "AMBIGUOUS_MARGIN_OR_TIE"
    assert res_amb.simulated_steps == ro_cached.simulated_steps + 27


def test_masked_cloud_cosine_and_ranking_abstention() -> None:
    a = np.eye(4, 4)
    b = np.eye(4, 4)
    mask_a = np.array([True, True, False, False])
    mask_b = np.array([False, False, True, True])
    cos_none, n_sh = masked_cloud_cosine(a, b, mask_a=mask_a, mask_b=mask_b)
    assert n_sh == 0 and cos_none == 0.0

    # Identical prototypes must abstain fail-closed
    res = rank_candidate_visits(a, {"v0": b, "v1": b})
    assert res.abstained is True
    assert res.selected_visit_id is None
    assert res.abstain_reason == "AMBIGUOUS_MARGIN_OR_TIE"


def test_scale_free_precision_weight_underflow_immunity() -> None:
    """High fusion_power on small displacements must not underflow to zero weight."""
    rng = np.random.default_rng(910006)
    D, N = 12, 8
    Z = rng.standard_normal((N, D))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    probes = build_standard_probe_bank(D)
    # Tiny exact tangent displacements (~2e-3) where raw precision^8 would be ~1e-22 < _EPS
    disps = np.zeros((probes.shape[0], N, D), dtype=np.float64)
    for m, q in enumerate(probes):
        dots = Z @ q
        pos = np.maximum(dots, 0.0)
        disps[m] = 1e-2 * (pos * pos)[:, None] * (q[None, :] - dots[:, None] * Z)
    cfg = ActiveReaderConfig(fusion_power=8.0, rel_precision_floor=0.40, response_norm_floor=1e-5)
    inv = invert_direct_anchors(probes, disps, config=cfg)
    assert inv.abstained is False
    assert inv.valid_site_fraction == 1.0
    assert float(np.linalg.norm(inv.Z_hat - Z, axis=1).max()) < 1e-12


def test_r1_remediations_mgate_custom_bank_default_rng_and_passive_abstention() -> None:
    sensor, seq = _make_living_sensor(910007)
    q = seq[0]

    # R1-P1-1: Mgate-gated retrieval must abstain fail-closed when Mgate is closed!
    cold = LivingZeroNNPerturbationSensor(sensor.Z.copy(), 0.001 * np.ones((sensor.N, sensor.N)) * (1.0 - np.eye(sensor.N)), config=LivingSensorConfig())
    ro_cold = read_passive_per_site(cold, q, is_pre_onset_cached=False)
    assert ro_cold.matrix_gate_open is False
    reader = ActiveGeometricVisitReader(ActiveReaderConfig(use_mgate_selectivity=True))
    protos = {"v0": ro_cold.direct_plus_lateral_sites.copy(), "v1": -ro_cold.direct_plus_lateral_sites.copy()}
    res_gated = reader.select_visit_passive_gated(ro_cold, protos, feature_kind="direct_plus_lateral")
    assert res_gated.abstained is True
    assert res_gated.abstain_reason == "MGATE_CLOSED"
    assert res_gated.selected_visit_id is None
    res_ungated = reader.select_visit_passive_gated(ro_cold, protos, feature_kind="direct_plus_lateral", require_mgate=False)
    assert res_ungated.abstained is False and res_ungated.selected_visit_id == "v0"

    # R1-P1-2: Custom cue-derived bank [q, -q] MUST NOT pass as pre_onset_causal even if flag=True!
    cue_bank = np.stack([q, -q], axis=0)
    ro_cue_bank = read_active_geometric(sensor, probe_bank=cue_bank, probe_bank_is_precommitted_fixed=True)
    assert ro_cue_bank.is_pre_onset_causal is False
    with pytest.raises(ValueError, match="HistoryAddress.lean"):
        build_history_address_prior(ro_cue_bank)

    # Full-rank precommitted bank WITHOUT explicit flag is also rejected; WITH explicit flag is accepted
    fixed_bank = build_standard_probe_bank(sensor.D)
    ro_unflagged = read_active_geometric(sensor, probe_bank=fixed_bank)
    assert ro_unflagged.is_pre_onset_causal is False
    with pytest.raises(ValueError, match="HistoryAddress.lean"):
        build_history_address_prior(ro_unflagged)
    ro_flagged = read_active_geometric(sensor, probe_bank=fixed_bank, probe_bank_is_precommitted_fixed=True)
    assert ro_flagged.is_pre_onset_causal is True
    _ = build_history_address_prior(ro_flagged)

    # R1-P1-3: Default noise_rng=None MUST NOT cancel identical noise across endpoints!
    ro_clean = read_active_geometric(sensor, method="single_res_h01", measurement_noise_std=0.0)
    ro_noisy_default = read_active_geometric(sensor, method="single_res_h01", measurement_noise_std=1e-3, noise_rng=None)
    diff_default = float(np.max(np.abs(ro_noisy_default.inversion.Z_hat - ro_clean.inversion.Z_hat)))
    assert diff_default > 1e-2, f"Default noise_rng canceled out! diff={diff_default:.3e}"

    # R1-P1-5: Passive prior construction MUST forward partial_anchor_inversion.abstained!
    # Force partial_anchor_inversion to abstain by setting min_valid_site_fraction=0.95 on a 1-cue read (~50% coverage)
    strict_cfg = ActiveReaderConfig(min_valid_site_fraction=0.95)
    ro_pas_cached = read_passive_per_site(sensor, q, config=strict_cfg, is_pre_onset_cached=True, n_lateral_steps=1)
    assert ro_pas_cached.abstained is False
    assert ro_pas_cached.partial_anchor_inversion.abstained is True
    pkt = build_history_address_prior(ro_pas_cached)
    assert pkt.abstained is True
    assert pkt.abstain_reason == ro_pas_cached.partial_anchor_inversion.abstain_reason


