"""Unit tests for M3D-26 (tare3d01) continuous living CLR physics, Cremer-Pople puckering, and exact inference."""
from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.molecular_3d_reconstructed.tare3d_physics import (
    audit_dose_diagnostics,
    bounded_mean_kl_diff_pvalue,
    compute_cremer_pople_puckering,
    exact_discordant_pair_pvalue,
    integrate_living_clr_continuous,
    partial_conjunction_3_of_4,
    stratified_transcript_randomization_pvalue,
)


def test_cremer_pople_flat_vs_chair_cyclohexane():
    # Flat regular hexagon in xy-plane -> Q == 0
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    flat = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(6)])
    cp_flat = compute_cremer_pople_puckering(flat)
    assert cp_flat["Q"] < 1e-12

    # Idealized chair cyclohexane (alternating z = +/- 0.24 A) -> Q = sqrt(6) * 0.24 ~ 0.5879, |cos(theta)| == 1.0
    z_chair = np.array([0.24, -0.24, 0.24, -0.24, 0.24, -0.24])
    chair = np.column_stack([1.4 * np.cos(ang), 1.4 * np.sin(ang), z_chair])
    cp_chair = compute_cremer_pople_puckering(chair)
    assert abs(cp_chair["Q"] - math.sqrt(6.0) * 0.24) < 1e-10
    assert abs(cp_chair["abs_cos_theta"] - 1.0) < 1e-10


def test_continuous_clr_exact_horizon_budget_ascent_and_handoff():
    rng = np.random.default_rng(42)
    G = 24
    N = 2 * G
    y = np.tile(np.array([-1.0, 1.0]), G)

    # Synthetic 4-channel PSD environment 1 (channel 2 signal, channel 3 zero)
    s_sig = y + rng.normal(0.0, 0.15, size=N)
    s_noise1 = rng.normal(0.0, 1.0, size=N)
    s_noise2 = rng.normal(0.0, 1.0, size=N)
    K1 = [
        np.outer(s_noise1, s_noise1) / N,
        np.outer(s_noise2, s_noise2) / N,
        np.outer(s_sig, s_sig) / N,
        np.zeros((N, N)),
    ]
    K1 = [0.5 * (K + K.T) for K in K1]

    # Environment 2 (channel 3 signal, channel 2 zero)
    s_sig2 = y + rng.normal(0.0, 0.15, size=N)
    s_noise3 = rng.normal(0.0, 1.0, size=N)
    K2 = [
        np.outer(s_noise1, s_noise1) / N,
        np.outer(s_noise3, s_noise3) / N,
        np.zeros((N, N)),
        np.outer(s_sig2, s_sig2) / N,
    ]
    K2 = [0.5 * (K + K.T) for K in K2]

    res1 = integrate_living_clr_continuous(K1, y, horizon=32.0, n_steps=64)
    assert abs(res1["t_elapsed"] - 32.0) < 1e-10
    assert res1["max_budget_err"] < 1e-10
    assert res1["min_amp"] > 0.0
    assert res1["delta_F_within"] > 0.0
    assert res1["weights_simplex"][2] > res1["weights_simplex"][3]

    # Continuous handoff into Environment 2 (NO reset!)
    res2 = integrate_living_clr_continuous(K2, y, x_initial=res1["x_final"], horizon=32.0, n_steps=64)
    assert abs(res2["t_elapsed"] - 32.0) < 1e-10
    assert res2["max_budget_err"] < 1e-10
    assert res2["min_amp"] > 0.0
    assert res2["delta_F_within"] > 0.0
    # Verify exact directional switch: channel 3 rises, channel 2 falls!
    assert res2["weights_simplex"][3] > res1["weights_simplex"][3]
    assert res2["weights_simplex"][2] < res1["weights_simplex"][2]


def test_exact_inference_primitives():
    # Discordant pair test: 20 vs 0 -> tiny p-value; 5 vs 5 -> p > 0.5
    a = np.array([1] * 25 + [0] * 5)
    b = np.array([1] * 5 + [0] * 25)
    r = exact_discordant_pair_pvalue(a, b)
    assert r["n_a_only"] == 20 and r["n_b_only"] == 0
    assert r["p_value"] < 1e-5

    # Bounded-mean KL diff test
    p_pos = bounded_mean_kl_diff_pvalue(np.full(60, 0.5))
    p_zero = bounded_mean_kl_diff_pvalue(np.zeros(60))
    assert p_pos < 1e-3 and p_zero == 1.0

    # Partial conjunction 3-of-4
    assert np.isclose(partial_conjunction_3_of_4([0.001, 0.002, 0.005, 0.80]), 0.01)
    assert partial_conjunction_3_of_4([0.001, 0.002, 0.70, 0.90]) == 1.0

    # Stratified correspondence randomization test: perfect signal -> p == 1/1000
    perfect = ["negative", "positive"] * 30
    strata = np.repeat(np.arange(3), 10)
    rand_res = stratified_transcript_randomization_pvalue(
        perfect, tag="unit_test", strata_per_pair=strata, metric="both_correct", n_perm=999
    )
    assert rand_res["observed"] == 1.0
    assert rand_res["p_value"] <= 0.002

    # Dose audit check
    dq = np.tile(np.array([-1.0, 1.0]), 20)
    aud = audit_dose_diagnostics(dq, dq, dq, 1.0)
    assert aud["straddle_zero_frac"] == 1.0
    assert aud["sign_both_correct_frac"] == 1.0
    assert aud["sign_both_reversed_frac"] == 0.0
