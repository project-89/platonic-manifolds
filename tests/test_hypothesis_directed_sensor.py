"""
Dual-mode (`python3` and `python3 -O`) test suite for `zero_nn.hypothesis_directed_sensor`.

Verifies:
  1. AST runtime purity (zero bare `assert`, zero `scipy`/ML/pickle, zero private-state
     `.K/.A/.P_hist` access in runtime sensing/selection/disambiguation, zero `.Z` in selection).
  2. Exact Lean 4 `ProbeSeparation.lean` `probe_resolution_witness`, `probe_no_decision`,
     `probe_resolution_iff`, `probe_illuminated_separation`, and heteroscedastic per-probe
     uncertainty `eps_i(q)` selection (proving net-margin maximization, not raw gap).
  3. Exact `O(D)` proper-rotation (`det = +1`) and full Haar improper-reflection (`det = -1`)
     frame covariance + public-axis calibration alignment (with rank-deficiency rejection).
  4. Direct Lean 4 `ChiralSurvival.lean` verification (`chiral_skew`, `chiral_covariant` under
     improper reflection + site permutation, `chiral_field_margin`) and multi-step living propagation.
  5. `0`-bit parent mutation (`state_digest()`), default `noise_rng=None` non-cancellation,
     exact matched-budget step accounting, fail-closed abstention guards, causality flags, and
     end-to-end Core Track D3 `HypothesisDirectedSensor` shortlist escalation.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from zero_nn.hypothesis_directed_sensor import (
    CachedHypothesisProfile,
    HypothesisDirectedSensor,
    HypothesisSensorConfig,
    align_profile_via_calibration_axes,
    apply_orthogonal_frame_to_profile,
    build_standard_probe_bank,
    capture_cached_hypothesis_profile,
    disambiguate_hypotheses_directed,
    disambiguate_hypotheses_quiet_matched,
    disambiguate_hypotheses_uniform_matched,
    measure_external_contrasts,
    measure_external_quiet_observable,
    select_and_disambiguate_from_bank,
    select_hypothesis_directed_probes,
    verify_anchor_recovery_lean_bound,
    verify_chiral_survival_lean_bounds,
    verify_probe_separation_lean_bounds,
)
from zero_nn.living_perturbation_sensor import LivingSensorConfig, LivingZeroNNPerturbationSensor

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "zero_nn" / "hypothesis_directed_sensor.py"


def _haar_orthogonal(dim: int, seed: int, *, det_sign: int = 1) -> np.ndarray:
    """Construct a full Haar-random orthogonal matrix in O(dim) with prescribed det = +/-1."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(G)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    Q = Q * signs
    if float(np.linalg.det(Q)) * float(det_sign) < 0.0:
        Q[:, -1] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


def _make_localized_pair(
    seed: int = 979001,
    N: int = 24,
    D: int = 12,
    *,
    settle_steps: int = 800,
) -> tuple[LivingZeroNNPerturbationSensor, LivingZeroNNPerturbationSensor, np.ndarray]:
    """
    Create two living sensors sharing identical anchor birth + shared prefix on axes 0..D-3,
    diverging cleanly in a localized 2D plane (axes D-2, D-1) via reversed order `u -> v` vs `v -> u`.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    base = LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        X, dormant_scale=0.02, config=LivingSensorConfig(), settle_birth=True, birth_steps=settle_steps, birth_tol=1e-6
    )

    shared = []
    for _ in range(4):
        v = np.zeros(D, dtype=np.float64)
        v[: D - 2] = rng.standard_normal(D - 2)
        v /= np.linalg.norm(v)
        shared.append(v)

    u_loc = np.zeros(D, dtype=np.float64)
    u_loc[D - 2] = 1.0
    v_loc = np.zeros(D, dtype=np.float64)
    v_loc[D - 1] = 1.0

    s_i = base.clone()
    s_j = base.clone()
    s_i.stream_sequence(shared + [u_loc, v_loc, u_loc], steps_per_item=2, dt=0.1)
    s_j.stream_sequence(shared + [v_loc, u_loc, v_loc], steps_per_item=2, dt=0.1)
    return s_i, s_j, X


def test_module_ast_purity_and_zero_private_state_in_runtime() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    banned_imports = {"scipy", "torch", "tensorflow", "jax", "sklearn", "keras", "pickle"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            raise AssertionError(f"Bare assert found at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_imports
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned_imports

    # Runtime sensing/selection/disambiguation MUST NEVER inspect private K, A, P_hist, _effective_k, _effective_a
    runtime_fns = {
        "apply_orthogonal_frame_to_profile",
        "align_profile_via_calibration_axes",
        "measure_external_quiet_observable",
        "measure_external_contrasts",
        "capture_cached_hypothesis_profile",
        "select_hypothesis_directed_probes",
        "disambiguate_hypotheses_directed",
        "disambiguate_hypotheses_quiet_matched",
        "disambiguate_hypotheses_uniform_matched",
        "select_and_disambiguate_from_bank",
    }
    private_attrs = {"K", "A", "P_hist", "_effective_k", "_effective_a", "K_birth"}

    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in runtime_fns:
            found.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in private_attrs:
                    raise AssertionError(f"Private attribute .{sub.attr} accessed in runtime function {node.name}")
                if node.name == "select_hypothesis_directed_probes" and isinstance(sub, ast.Attribute) and sub.attr == "Z":
                    raise AssertionError("select_hypothesis_directed_probes must not access .Z")
    assert found == runtime_fns


def test_lean_probe_resolution_witness_and_heteroscedastic_margin_selection() -> None:
    # Exact Lean ProbeSeparation.lean `probe_resolution_witness`:
    # z = (1, 0), w = (0, 1), q = (3/5, 4/5) -> ||view(z).contrast(q) - view(w).contrast(q)|| = 12/25 = 0.48
    z = np.array([[1.0, 0.0]], dtype=np.float64)
    w = np.array([[0.0, 1.0]], dtype=np.float64)
    q = np.array([[0.6, 0.8]], dtype=np.float64)
    # Add a second dummy probe with zero separation
    bank = np.vstack([q, np.array([[1.0, 0.0]], dtype=np.float64)])

    def _drive(anchor: np.ndarray, p: np.ndarray) -> np.ndarray:
        a = max(0.0, float(np.dot(anchor[0], p)))
        return ((a * a) * (p - a * anchor[0]))[None, :]

    c_z = np.stack([_drive(z, bank[0]), _drive(z, bank[1])], axis=0)
    c_w = np.stack([_drive(w, bank[0]), _drive(w, bank[1])], axis=0)
    gap_q = float(np.linalg.norm(c_z[0] - c_w[0]))
    assert math.isclose(gap_q, 12.0 / 25.0, rel_tol=1e-12, abs_tol=1e-12)

    # Radius 1/5 resolves (net margin = 12/25 - 2/5 = +2/25 = +0.08 > 0)
    cfg = HypothesisSensorConfig(min_certified_margin=0.0)
    prof_z_ok = CachedHypothesisProfile(
        hypothesis_id="z",
        probe_bank=bank,
        quiet_observable=np.zeros((1, 2)),
        quiet_radius=0.0,
        cached_contrasts=c_z,
        contrast_radii=np.array([0.2, 0.2]),
        probe_dt=0.1,
        probe_steps=1,
        quiet_steps=1,
        n_sites=1,
        dim=2,
        capture_simulated_steps=3,
    )
    prof_w_ok = CachedHypothesisProfile(
        hypothesis_id="w",
        probe_bank=bank,
        quiet_observable=np.zeros((1, 2)),
        quiet_radius=0.0,
        cached_contrasts=c_w,
        contrast_radii=np.array([0.2, 0.2]),
        probe_dt=0.1,
        probe_steps=1,
        quiet_steps=1,
        n_sites=1,
        dim=2,
        capture_simulated_steps=3,
    )
    sel_ok = select_hypothesis_directed_probes(prof_z_ok, prof_w_ok, n_probes=1, config=cfg)
    assert sel_ok.best_probe_index == 0
    assert sel_ok.quiet_ambiguous_by_lean_bound is True
    assert sel_ok.certified_separable_by_lean_bound is True
    assert math.isclose(sel_ok.best_margin, 0.08, rel_tol=1e-12, abs_tol=1e-12)

    audit = verify_probe_separation_lean_bounds(prof_z_ok, prof_w_ok, sel_ok, z_true_i=z, z_true_j=w, beta_in=1.0)
    assert audit["probe_no_decision_consistent"] is True
    assert audit["probe_resolves_premise_quiet_overlap"] is True
    assert audit["probe_resolves_premise_active_margin"] is True
    assert audit["probe_resolves_evaluated"] is True
    assert audit["probe_resolution_iff_consistent"] is True
    assert audit["ideal_tangent_illuminated_sites_checked"] == 1
    assert audit["ideal_tangent_illuminated_all_satisfied"] is True
    assert audit["ideal_tangent_max_violation"] == 0.0

    # Radius 6/25 = 0.24 fails (net margin = 12/25 - 12/25 = 0.0 -> NOT strictly > 0)
    prof_z_fail = CachedHypothesisProfile(**{**prof_z_ok.__dict__, "contrast_radii": np.array([0.24, 0.24])})
    prof_w_fail = CachedHypothesisProfile(**{**prof_w_ok.__dict__, "contrast_radii": np.array([0.24, 0.24])})
    sel_fail = select_hypothesis_directed_probes(prof_z_fail, prof_w_fail, n_probes=1, config=cfg)
    assert sel_fail.certified_separable_by_lean_bound is False
    assert abs(sel_fail.best_margin) <= 1e-14
    audit_fail = verify_probe_separation_lean_bounds(prof_z_fail, prof_w_fail, sel_fail, min_certified_margin=0.0)
    assert audit_fail["probe_resolves_evaluated"] is False
    assert audit_fail["probe_resolution_iff_consistent"] is True

    # Heteroscedastic per-probe eps_i(q) test:
    # Probe 0 has LARGER raw gap (1.0) but huge noise radii (0.6 + 0.6 = 1.2 -> margin = -0.2).
    # Probe 1 has smaller raw gap (0.7) but tight noise radii (0.1 + 0.1 = 0.2 -> margin = +0.5).
    # Lean-optimal q* MUST select Probe 1, NOT Probe 0!
    c0 = np.zeros((2, 1, 2), dtype=np.float64)
    c1 = np.array([[[1.0, 0.0]], [[0.7, 0.0]]], dtype=np.float64)
    p_a = CachedHypothesisProfile(
        hypothesis_id="A",
        probe_bank=bank,
        quiet_observable=np.zeros((1, 2)),
        quiet_radius=0.05,
        cached_contrasts=c0,
        contrast_radii=np.array([0.6, 0.1]),
        probe_dt=0.1,
        probe_steps=1,
        quiet_steps=1,
        n_sites=1,
        dim=2,
        capture_simulated_steps=3,
    )
    p_b = CachedHypothesisProfile(
        hypothesis_id="B",
        probe_bank=bank,
        quiet_observable=np.zeros((1, 2)),
        quiet_radius=0.05,
        cached_contrasts=c1,
        contrast_radii=np.array([0.6, 0.1]),
        probe_dt=0.1,
        probe_steps=1,
        quiet_steps=1,
        n_sites=1,
        dim=2,
        capture_simulated_steps=3,
    )
    sel_het = select_hypothesis_directed_probes(p_a, p_b, n_probes=1, config=cfg)
    assert sel_het.best_probe_index == 1
    assert sel_het.all_probe_gaps[0] > sel_het.all_probe_gaps[1]
    assert math.isclose(sel_het.best_margin, 0.5, rel_tol=1e-12)
    assert sel_het.uses_private_state is False


def test_exact_od_proper_rotation_and_haar_reflection_covariance_and_calibration_alignment() -> None:
    s_i, s_j, _ = _make_localized_pair(seed=979002)
    cfg = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1)
    prof_i = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg)
    prof_j = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg)
    sel_orig = select_hypothesis_directed_probes(prof_i, prof_j, n_probes=2, config=cfg)
    res_orig = disambiguate_hypotheses_directed(s_i, prof_i, prof_j, n_probes=1, config=cfg)
    assert res_orig.selected_hypothesis_id == "H_i"
    assert res_orig.abstained is False

    for det_sign, seed_q in ((1, 979101), (-1, 979102)):
        Q = _haar_orthogonal(s_i.D, seed_q, det_sign=det_sign)
        assert math.isclose(float(np.linalg.det(Q)), float(det_sign), abs_tol=1e-10)

        s_i_rot = s_i.clone()
        s_i_rot.apply_orthogonal_frame(Q)
        s_j_rot = s_j.clone()
        s_j_rot.apply_orthogonal_frame(Q)

        bank_rot = build_standard_probe_bank(s_i.D, frame=Q)
        prof_i_rot = capture_cached_hypothesis_profile(
            s_i_rot, "H_i", probe_bank=bank_rot, probe_bank_is_precommitted_fixed=True, config=cfg
        )
        prof_j_rot = capture_cached_hypothesis_profile(
            s_j_rot, "H_j", probe_bank=bank_rot, probe_bank_is_precommitted_fixed=True, config=cfg
        )

        # Profile capture commutes with O(D) + improper reflections
        prof_i_tr = apply_orthogonal_frame_to_profile(prof_i, Q)
        assert float(np.max(np.abs(prof_i_rot.cached_contrasts - prof_i_tr.cached_contrasts))) < 1e-12
        assert float(np.max(np.abs(prof_i_rot.quiet_observable - prof_i_tr.quiet_observable))) < 1e-12

        sel_rot = select_hypothesis_directed_probes(prof_i_rot, prof_j_rot, n_probes=2, config=cfg)
        assert sel_rot.selected_probe_indices == sel_orig.selected_probe_indices
        assert abs(sel_rot.best_gap - sel_orig.best_gap) < 1e-12
        assert abs(sel_rot.best_margin - sel_orig.best_margin) < 1e-12
        assert float(np.max(np.abs(sel_rot.best_probe - sel_orig.best_probe @ Q.T))) < 1e-12

        res_rot = disambiguate_hypotheses_directed(s_i_rot, prof_i_rot, prof_j_rot, n_probes=1, config=cfg)
        assert res_rot.selected_hypothesis_id == "H_i"
        assert abs(res_rot.dist_to_i - res_orig.dist_to_i) < 1e-12
        assert abs(res_rot.dist_to_j - res_orig.dist_to_j) < 1e-12

        # Crossed-frame public-axis alignment (zero labels or private Z)
        pub_src = np.vstack([np.eye(s_i.D), -np.eye(s_i.D)])
        pub_tgt = pub_src @ Q.T
        prof_i_aligned = align_profile_via_calibration_axes(prof_i, pub_src, pub_tgt)
        assert float(np.max(np.abs(prof_i_aligned.cached_contrasts - prof_i_rot.cached_contrasts))) < 1e-12

    # Rank-deficient calibration axes MUST be rejected fail-closed
    with pytest.raises(ValueError, match="full ambient dimension"):
        align_profile_via_calibration_axes(prof_i, np.eye(s_i.D)[:4], np.eye(s_i.D)[:4])


def test_chiral_survival_lean_bounds_and_multistep_living_propagation() -> None:
    s_i, s_j, _ = _make_localized_pair(seed=979003)
    assert float(np.linalg.norm(s_i.A - s_j.A)) > 1e-3

    Q_refl = _haar_orthogonal(s_i.D, 979201, det_sign=-1)
    rng = np.random.default_rng(979202)
    perm = list(rng.permutation(s_i.N))

    chiral_audit = verify_chiral_survival_lean_bounds(
        s_i, s_j, frame_Q=Q_refl, site_perm=perm, bond_pert_eps=1e-3, pose_pert_delta=1e-3, seed=979203
    )
    assert chiral_audit["chiral_skew_max_err"] <= 1e-15
    assert chiral_audit["chiral_covariant_max_err"] <= 1e-12
    assert chiral_audit["chiral_field_bound_max_violation"] == 0.0
    assert chiral_audit["chiral_margin_all_preserved"] is True
    assert chiral_audit["all_chiral_lean_bounds_satisfied"] is True

    # Multi-step living propagation (probe_steps = 4) produces clean external separation + 0-bit mutation
    cfg_m4 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1)
    d_before = s_i.state_digest()
    p_i = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_m4)
    p_j = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_m4)
    res_m4 = disambiguate_hypotheses_directed(s_i, p_i, p_j, n_probes=1, config=cfg_m4)
    assert s_i.state_digest() == d_before
    assert res_m4.selected_hypothesis_id == "H_i"
    assert res_m4.simulated_steps == 8  # (1 + 1) * 4
    assert res_m4.probe_selection is not None and res_m4.probe_selection.best_gap > 1e-3


def test_zero_parent_mutation_noise_noncancellation_and_step_accounting() -> None:
    s_i, s_j, _ = _make_localized_pair(seed=979004)
    d_i = s_i.state_digest()
    d_j = s_j.state_digest()

    # Default noise_rng=None with sigma > 0 must advance ONE shared RNG within a read AND
    # create independent fresh RNGs across separate top-level calls (zero cache-to-live cancellation!)
    probes = build_standard_probe_bank(s_i.D)[:2]
    c_clean, steps_c, _ = measure_external_contrasts(s_i, probes, dt=0.1, probe_steps=1, measurement_noise_std=0.0)
    c_def_a, _, _ = measure_external_contrasts(s_i, probes, dt=0.1, probe_steps=1, measurement_noise_std=1e-2, noise_rng=None)
    c_def_b, _, _ = measure_external_contrasts(s_i, probes, dt=0.1, probe_steps=1, measurement_noise_std=1e-2, noise_rng=None)
    c_exp1, _, _ = measure_external_contrasts(
        s_i, probes, dt=0.1, probe_steps=1, measurement_noise_std=1e-2, noise_rng=np.random.default_rng(42)
    )
    c_exp2, _, _ = measure_external_contrasts(
        s_i, probes, dt=0.1, probe_steps=1, measurement_noise_std=1e-2, noise_rng=np.random.default_rng(42)
    )
    assert steps_c == 3  # (2 + 1) * 1
    assert float(np.max(np.abs(c_exp1 - c_exp2))) == 0.0  # explicit seed is bit-exact deterministic
    assert float(np.linalg.norm(c_def_a - c_clean)) > 1e-2  # within-read non-cancellation
    assert float(np.linalg.norm(c_def_a - c_def_b)) > 1e-2  # cross-call independence

    # Cache-to-live independence check with noise_rng=None on select_and_disambiguate_from_bank
    cfg_n = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1)
    p_ci = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_n, measurement_noise_std=0.025, noise_rng=None)
    p_cj = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_n, measurement_noise_std=0.025, noise_rng=None)
    bank_res = select_and_disambiguate_from_bank(
        s_i, {"H_i": p_ci, "H_j": p_cj}, n_probes=1, config=cfg_n, measurement_noise_std=0.025, noise_rng=None
    )
    assert bank_res.quiet_distances_by_id["H_i"] > 1e-2  # never 0.0 cache-to-live cancellation!

    q_clean, steps_q, _ = measure_external_quiet_observable(s_i, dt=0.1, quiet_steps=1, n_repeats=3, measurement_noise_std=0.0)
    q_def, _, _ = measure_external_quiet_observable(
        s_i, dt=0.1, quiet_steps=1, n_repeats=3, measurement_noise_std=1e-2, noise_rng=None
    )
    assert steps_q == 3
    assert float(np.linalg.norm(q_def - q_clean)) > 1e-3

    # Exact matched-budget step accounting across Directed, Quiet-Matched, and Uniform-Matched
    cfg = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1)
    p_i = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg)
    p_j = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg)

    r_dir = disambiguate_hypotheses_directed(s_i, p_i, p_j, n_probes=2, config=cfg)
    r_qui = disambiguate_hypotheses_quiet_matched(s_i, p_i, p_j, target_steps=r_dir.simulated_steps, config=cfg)
    r_uni = disambiguate_hypotheses_uniform_matched(s_i, p_i, p_j, probe_indices=(0, 1), config=cfg)

    assert r_dir.simulated_steps == 3
    assert r_qui.simulated_steps == 3
    assert r_uni.simulated_steps == 3
    assert s_i.state_digest() == d_i
    assert s_j.state_digest() == d_j

    # Verify re-exported AnchorRecovery.lean stability bound on single-step contrasts
    all_c, _, _ = measure_external_contrasts(s_i, build_standard_probe_bank(s_i.D), dt=0.1, probe_steps=1)
    anc_audit = verify_anchor_recovery_lean_bound(s_i.Z, build_standard_probe_bank(s_i.D), all_c)
    assert anc_audit["all_satisfied"] is True
    assert anc_audit["max_violation"] == 0.0


def test_fail_closed_abstention_and_causality_flags() -> None:
    s_i, s_j, _ = _make_localized_pair(seed=979005)
    # 1. require_certified_margin=True abstains at 0 simulated steps when radii exceed best gap
    cfg_cert = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1, require_certified_margin=True)
    bank = build_standard_probe_bank(s_i.D)
    huge_r = np.full(bank.shape[0], 100.0)
    p_i_huge = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_cert, contrast_radii=huge_r)
    p_j_huge = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_cert, contrast_radii=huge_r)
    res_uncert = disambiguate_hypotheses_directed(s_i, p_i_huge, p_j_huge, n_probes=1, config=cfg_cert)
    assert res_uncert.abstained is True
    assert res_uncert.abstain_reason == "UNCERTIFIED_PROBE_MARGIN"
    assert res_uncert.simulated_steps == 0

    # 2. require_ball_membership=True abstains on OOV sensor outside both certified balls
    cfg_ball = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1, require_ball_membership=True)
    tight_r = np.full(bank.shape[0], 1e-4)
    p_i_tight = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_ball, contrast_radii=tight_r)
    p_j_tight = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_ball, contrast_radii=tight_r)
    s_oov, _, _ = _make_localized_pair(seed=979999)
    res_oov = disambiguate_hypotheses_directed(s_oov, p_i_tight, p_j_tight, n_probes=1, config=cfg_ball)
    assert res_oov.abstained is True
    assert res_oov.abstain_reason == "OUTSIDE_BOTH_CERTIFIED_BALLS"

    # Overlapping certified balls covering both hypotheses -> BOTH_IN_CERTIFIED_BALLS
    res_both = disambiguate_hypotheses_directed(
        s_i, p_i_huge, p_j_huge, n_probes=1, config=HypothesisSensorConfig(require_ball_membership=True)
    )
    assert res_both.abstained is True
    assert res_both.abstain_reason == "BOTH_IN_CERTIFIED_BALLS"

    # 3. Custom unverified probe bank flags is_pre_onset_causal=False
    custom_small = bank[:4]
    p_unv_i = capture_cached_hypothesis_profile(s_i, "H_i", probe_bank=custom_small, probe_bank_is_precommitted_fixed=False)
    p_unv_j = capture_cached_hypothesis_profile(s_j, "H_j", probe_bank=custom_small, probe_bank_is_precommitted_fixed=False)
    assert p_unv_i.is_pre_onset_causal is False
    assert p_unv_i.causal_regime == "custom_probe_bank_unverified"
    res_unv = disambiguate_hypotheses_directed(s_i, p_unv_i, p_unv_j, n_probes=1)
    assert res_unv.is_pre_onset_causal is False
    assert res_unv.causal_regime == "custom_probe_bank_unverified"


def test_shortlist_escalation_and_wrapper_api_parity() -> None:
    s_i, s_j, X = _make_localized_pair(seed=979006)
    # Two distant distractors sharing birth X but driven along far axes
    rng = np.random.default_rng(979066)
    base = LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        X, dormant_scale=0.02, config=LivingSensorConfig(), settle_birth=True, birth_steps=400, birth_tol=1e-6
    )
    s_d1 = base.clone()
    s_d2 = base.clone()
    seq1 = rng.standard_normal((7, s_i.D))
    seq1 /= np.linalg.norm(seq1, axis=1, keepdims=True)
    seq2 = rng.standard_normal((7, s_i.D))
    seq2 /= np.linalg.norm(seq2, axis=1, keepdims=True)
    s_d1.stream_sequence(seq1, steps_per_item=2, dt=0.1)
    s_d2.stream_sequence(seq2, steps_per_item=2, dt=0.1)

    cfg = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1, quiet_ambiguity_margin_floor=1.0)
    wrapper = HypothesisDirectedSensor(cfg)
    profiles = {
        "H_i": wrapper.capture_profile(s_i, "H_i"),
        "H_j": wrapper.capture_profile(s_j, "H_j"),
        "H_d1": wrapper.capture_profile(s_d1, "H_d1"),
        "H_d2": wrapper.capture_profile(s_d2, "H_d2"),
    }
    r_wrap = wrapper.disambiguate_from_bank(s_j, profiles, n_probes=1)
    r_func = select_and_disambiguate_from_bank(s_j, profiles, n_probes=1, config=cfg)

    assert r_wrap.escalated_to_directed_probe is True
    assert r_wrap.selected_hypothesis_id == "H_j"
    assert r_wrap.total_simulated_steps == 3  # 1 quiet shortlist + 2 directed probe
    assert r_wrap.selected_hypothesis_id == r_func.selected_hypothesis_id
    assert r_wrap.total_simulated_steps == r_func.total_simulated_steps
    assert abs(r_wrap.quiet_margin - r_func.quiet_margin) == 0.0


def test_r1_remediations_frozen_static_clone_rms_semantics_budget_and_bank_ball_guard() -> None:
    # 1. P1.1: Static sensor (`living_k=False, living_a=False`) must stay bit-exact frozen across 4-step reads!
    rng = np.random.default_rng(979501)
    X = rng.standard_normal((24, 12))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    base = LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        X, dormant_scale=0.02, config=LivingSensorConfig(), settle_birth=True, birth_steps=800, birth_tol=1e-6
    )
    s_stat = LivingZeroNNPerturbationSensor(
        base.Z.copy(), base.K.copy(), config=LivingSensorConfig(living_k=False, living_a=False)
    )
    k0, a0 = s_stat.K.copy(), s_stat.A.copy()
    u_vec = np.eye(12)[0]
    for _ in range(6):
        s_stat.stream_step(u_vec, dt=0.1, update_p_hist=True, update_couplings=True)
    assert float(np.linalg.norm(s_stat.K - k0)) == 0.0
    assert float(np.linalg.norm(s_stat.A - a0)) == 0.0
    # Verify clone propagation during a 4-step probe also preserves K, A bit-exactly!
    clone_drv = s_stat.clone()
    for _ in range(4):
        clone_drv.stream_step(np.eye(12)[1], dt=0.1, update_p_hist=False, update_couplings=bool(s_stat.config.living_k or s_stat.config.living_a))
    assert float(np.linalg.norm(clone_drv.K - k0)) == 0.0
    assert float(np.linalg.norm(clone_drv.A - a0)) == 0.0
    # And measure_external_contrasts with probe_steps=4 matches manual frozen clone contrast bit-exactly!
    c_api, _, _ = measure_external_contrasts(s_stat, np.eye(12)[1:2], dt=0.1, probe_steps=4)
    clone_q = s_stat.clone()
    for _ in range(4):
        clone_q.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=False)
    assert float(np.max(np.abs(c_api[0] - (clone_drv.Z - clone_q.Z)))) == 0.0

    # 2. P1.4: Radius semantics distinguish Gaussian empirical RMS scale (with combined sigma_c, sigma_t) vs deterministic bounds
    cfg_r = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1)
    p_rms = capture_cached_hypothesis_profile(
        s_stat, "H_rms", config=cfg_r, measurement_noise_std=2e-3, expected_test_noise_std=2.5e-2,
        noise_rng=np.random.default_rng(979502),
    )
    expected_rms = math.sqrt(2.0 * 24.0 * 12.0 * (2e-3**2 + 2.5e-2**2))
    assert p_rms.radius_semantics == "gaussian_rms_empirical_scale"
    assert math.isclose(p_rms.quiet_radius, expected_rms, rel_tol=1e-12)
    p_det = capture_cached_hypothesis_profile(
        s_stat, "H_det", config=cfg_r, quiet_radius=0.05, contrast_radii=np.full(26, 0.05)
    )
    assert p_det.radius_semantics == "deterministic_bounded_error"

    # 3. P2.2: Quiet matched budget rejects impossible target_steps < quiet_steps (never overspends!)
    s_i, s_j, _ = _make_localized_pair(seed=979503)
    cfg_q4 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=4)
    pi_q4 = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_q4)
    pj_q4 = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_q4)
    with pytest.raises(ValueError, match="cannot satisfy matched quiet budget"):
        disambiguate_hypotheses_quiet_matched(s_i, pi_q4, pj_q4, target_steps=2, config=cfg_q4)

    # 4. P2.3: Bank-level non-escalated path enforces require_ball_membership=True fail-closed!
    cfg_bank_ball = HypothesisSensorConfig(
        probe_dt=0.1, probe_steps=1, quiet_steps=1,
        quiet_ambiguity_margin_floor=0.0, require_ball_membership=True,
    )
    pi_0 = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_bank_ball)
    pj_0 = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_bank_ball)
    s_oov, _, _ = _make_localized_pair(seed=979504)
    res_bank_oov = select_and_disambiguate_from_bank(
        s_oov, {"H_i": pi_0, "H_j": pj_0}, n_probes=1, config=cfg_bank_ball, always_disambiguate_top2=False
    )
    assert res_bank_oov.escalated_to_directed_probe is False
    assert res_bank_oov.abstained is True
    assert res_bank_oov.abstain_reason == "OUTSIDE_CERTIFIED_QUIET_BALL"

