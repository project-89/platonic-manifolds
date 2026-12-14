"""M2D-03B spectral checks on synthetic training and extension rows."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.molecular_2d_solvers.spectral import spectral
from zero_nn.burg_resolvent import solve_tikhonov_resolvent
from zero_nn.nystrom import solve_nystrom


def cycle(t):
    """Normalized four-cycle with alternating edge weights, spectrum ±1, ±t."""
    a, b = (1 + t) / 2, (1 - t) / 2
    return np.array([[0, a, 0, b], [a, 0, b, 0], [0, b, 0, a], [b, 0, a, 0]])


def test_extension_weights_radii_and_trace():
    k = cycle(.4)
    charts, gamma = spectral(k, 4)
    assert gamma == pytest.approx(1.4)
    np.testing.assert_allclose(charts["diffusion"][1]["eigenvalues"], [1, .4, -.4, -1])
    tau = charts["burg"][1]["tau"]
    assert tau > 1
    # The trace equation involves both negative modes as well.
    assert np.trace(3 * np.linalg.inv(tau * np.eye(4) - k)) == pytest.approx(4)
    u = np.array([[1, 1], [1, 1], [1, -1], [1, -1]]) / 2
    lam = np.array([1., .4])
    weights = dict(diffusion=lam ** (-.5), whitening=1 / (lam + .05),
                   resolvent=1 / ((lam + .05) * np.sqrt(2 - lam)),
                   burg=np.sqrt(3 / (tau - lam)) / (lam + .05))
    assert set(charts) == set(weights)
    # Distinct self-excluded reference, two collinear queries, an isolated row.
    q = np.array([[0, .6, 0, 0], [.7, 0, .1, 0], [1.4, 0, .2, 0], [0, 0, 0, 0]])
    for name, (basis, info) in charts.items():
        json.dumps(info, allow_nan=False)
        assert basis.shape == (4, 4) and np.isfinite(basis).all()
        assert info["rank"] == np.linalg.matrix_rank(basis) == 2
        assert info["stationary_modes"] == 1
        assert not basis[:, 2:].any()
        assert np.sum(basis ** 2) == pytest.approx(4)
        assert info["pr"] == pytest.approx(16 / np.sum((basis.T @ basis) ** 2))
        expected = (q @ u) * weights[name]
        z = q @ basis
        np.testing.assert_allclose(z @ z.T, info["scale"] ** 2 * (expected @ expected.T))
        np.testing.assert_allclose(z[2], 2 * z[1])
        assert not z[3].any()


def test_upstream_extensions_on_shared_modes():
    k = cycle(.3)
    charts, _ = spectral(k, 2)
    for name, solve in (("diffusion", solve_nystrom), ("resolvent", solve_tikhonov_resolvent)):
        # Width n disables upstream Perron dropping. Compare positive columns only.
        _, bath = solve(k, dim=4)
        p = bath.P_op[:, :2]
        basis, info = charts[name]
        np.testing.assert_allclose(basis @ basis.T, info["scale"] ** 2 * (p @ p.T),
                                   atol=1e-13)


def test_diffusion_recovers_positive_gram_before_ridge_and_floor():
    k = cycle(.2)
    charts, gamma = spectral(k, 2)
    basis, info = charts["diffusion"]
    z = k @ basis / info["scale"]
    gram = len(k) / gamma * (z @ z.T)
    # At γ = Tr(K_+), the τ = 0 trace relaxation has eigenvalues n λ⁺/γ.
    np.testing.assert_allclose(np.linalg.eigvalsh(gram), [0, 0, 4 * .2 / 1.2, 4 / 1.2],
                               atol=1e-13)
    np.testing.assert_allclose(k @ gram, (gamma / 4) * gram @ gram, atol=1e-13)


def test_floor_and_null_limit():
    charts, _ = spectral(cycle(1e-8), 4)
    b, info = charts["diffusion"]
    assert info["floored"] == 1
    np.testing.assert_allclose(np.linalg.norm(b, axis=0) / info["scale"], [1, 1000, 0, 0])
    charts, gamma = spectral(cycle(0), 4)
    assert gamma == pytest.approx(1)
    for b, info in charts.values():
        assert info["rank"] == 1
        np.testing.assert_allclose(b @ b.T, np.ones((4, 4)), atol=1e-13)


def test_disconnected_stationary_modes_and_width_independent_parameters():
    k = cycle(1)  # Two disconnected edges
    narrow, g1 = spectral(k, 1)
    broad, g2 = spectral(k, 2)
    assert g1 == g2 == pytest.approx(2)
    assert narrow["burg"][1]["tau"] == broad["burg"][1]["tau"]
    for name, (b, info) in broad.items():
        assert info["rank"] == info["stationary_modes"] == 2
        assert narrow[name][1]["cutoff_tie"] and not info["cutoff_tie"]
        np.testing.assert_allclose(b @ b.T, np.eye(4) + k, atol=1e-13)


def test_replay_and_reindexing_away_from_cutoff_ties():
    rng = np.random.default_rng(19)
    w = rng.random((24, 24))
    w += w.T
    np.fill_diagonal(w, 0)
    degrees = w.sum(axis=1)
    k = w / np.sqrt(np.outer(degrees, degrees))
    rows = rng.random((8, len(k)))
    order = rng.permutation(len(k))
    k.flags.writeable = False
    original, gamma = spectral(k, 6)
    replay, _ = spectral(k, 6)
    permuted, g = spectral(k[np.ix_(order, order)], 6)
    assert g == pytest.approx(gamma)
    for name, (basis, info) in original.items():
        assert not info["cutoff_tie"] and info == replay[name][1]
        np.testing.assert_array_equal(basis, replay[name][0])
        z = rows @ basis
        y = rows[:, order] @ permuted[name][0]
        np.testing.assert_allclose(z @ z.T, y @ y.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("k,d", [(np.ones((2, 3)), 1), (np.triu(cycle(.3)), 2),
                                 (np.zeros((3, 3)), 2), (np.array([[np.nan]]), 1),
                                 (np.eye(3), 0), (np.eye(3), 4), (np.eye(3), 1.5)])
def test_invalid_training_operator_or_width(k, d):
    with pytest.raises(ValueError):
        spectral(k, d)
