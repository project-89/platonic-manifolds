"""M2D-03B derivative, convergence and budget checks on synthetic graphs only."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.molecular_2d_solvers import iterative as it
from zero_nn.coherence_capital import coherence_capital_log_gradient, coherence_capital_value


def unit(x):
    return x / np.linalg.norm(x, axis=1)[:, None]


def toy():
    rng = np.random.default_rng(312)
    a = rng.random((17, 17))
    k = (a + a.T) / 17
    return k, unit(rng.normal(size=(17, 5)))


@pytest.mark.parametrize("p,gamma", [(.5, None), (1., None), (None, 10.), (None, 2.)])
def test_tangent_directional_derivative(p, gamma):
    k, z = toy()
    state = it._evaluate(k, z, p, gamma)
    np.testing.assert_allclose(np.sum(z * state.grad, axis=1), 0, atol=1e-13)

    # Independent objective via the N×N Gram rather than the D×D moment.
    def value(x):
        gram = x @ x.T
        alignment = np.sum(k * gram)
        mass = np.sum(gram**2)
        if p is not None:
            return alignment * (len(x)**2 / mass)**p
        return alignment / 2 - gamma * mass / (4 * len(x))

    assert state.objective == pytest.approx(value(z))
    rng = np.random.default_rng(409)
    for _ in range(4):
        v = rng.normal(size=z.shape)
        v -= np.sum(v * z, axis=1, keepdims=True) * z
        h = 1e-6
        fd = (value(unit(z + h * v)) - value(unit(z - h * v))) / (2 * h)
        assert fd == pytest.approx(np.sum(v * state.grad), abs=1e-8, rel=1e-8)


@pytest.mark.parametrize("p", [.5, 1.])
def test_self_tuned_lohe_force_matches_capital_at_same_state(p):
    k, z = toy()
    value, _, pr, gamma = coherence_capital_value(k, z, p)
    cap = it._evaluate(k, z, p, None)
    lohe = it._evaluate(k, z, None, gamma)
    assert cap.gamma == pytest.approx(gamma)
    np.testing.assert_allclose(cap.grad, 2 * pr**p * lohe.grad, atol=1e-13)
    grad = value * coherence_capital_log_gradient(k, z, p)
    grad -= np.sum(grad * z, axis=1, keepdims=True) * z
    np.testing.assert_allclose(cap.grad, grad, atol=1e-13)


@pytest.mark.parametrize("method", ["gradient", "lbfgs"])
@pytest.mark.parametrize("objective,optimum", [
    (dict(p=.5), .5), (dict(p=1.), np.sqrt(5) - 2),
    (dict(gamma=10.), .1), (dict(gamma=2.), .5),
])
def test_two_row_optimum(method, objective, optimum):
    # For inner product x, I = 2 + x, PR = 2/(1+x²), trace(K+) = 2.
    k = np.array([[1., .5], [.5, 1.]])
    (z, info), (later, last) = it.solve(k, np.eye(2), method=method, **objective).values()
    assert info["stop"] == "grad_tol" and info["gradient"] <= 1e-6
    assert z[0] @ z[1] == pytest.approx(optimum, abs=2e-6)
    assert info == last and not np.shares_memory(z, later)
    np.testing.assert_array_equal(z, later)


@pytest.mark.parametrize("method", ["gradient", "lbfgs"])
@pytest.mark.parametrize("objective", [dict(p=.5), dict(p=1.), dict(gamma=10.)])
def test_cap_replay_and_final_gradients(method, objective):
    k, z0 = toy()
    original = z0.copy()
    calls = []
    path = it.solve(k, z0, method=method, caps=(0, 3, 9), on_cap=calls.append, **objective)
    assert calls == [0, 3, 9]
    np.testing.assert_array_equal(z0, original)
    np.testing.assert_allclose(path[0][0], original)
    assert np.all(np.diff([diag["objective"] for _, diag in path.values()]) > 0)
    for cap, (z, diag) in path.items():
        json.dumps(diag, allow_nan=False)
        assert diag["iterations"] == cap and diag["stop"] == "max_steps"
        assert diag["evaluations"] == 1 + cap + diag["backtracks"]
        replay, check = it.solve(k, z0, method=method, caps=(cap,), **objective)[cap]
        np.testing.assert_array_equal(z, replay)
        assert diag == check
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1., atol=1e-14)
        force = k @ z - diag["gamma"] * (z @ z.T @ z) / len(z)
        force -= np.sum(z * force, axis=1, keepdims=True) * z
        maximum = np.linalg.norm(force, axis=1).max()
        factor = 2 * diag["pr"]**objective["p"] if "p" in objective else 1
        scale = max(abs(np.sum(z * (k @ z))) / len(z), np.linalg.norm(k) / np.sqrt(len(z)))
        assert diag["gradient"] == pytest.approx(maximum / scale)
        assert diag["raw_gradient"] == pytest.approx(factor * maximum)
        assert diag["gradient_frobenius"] == pytest.approx(factor * np.linalg.norm(force))


@pytest.mark.parametrize("method", ["gradient", "lbfgs"])
@pytest.mark.parametrize("cosine", [-.25, 0.])
def test_nonpositive_alignment_without_warmup(method, cosine):
    k = np.array([[0., 1.], [1., 0.]])
    initial = np.array([[1., 0.], [cosine, np.sqrt(1 - cosine**2)]])
    for obj in (dict(p=.5), dict(p=1.), dict(gamma=10.)):
        (z, start), (_, end) = it.solve(k, initial, method=method, caps=(0, 8), **obj).values()
        np.testing.assert_allclose(z, initial)
        assert start["I_phi"] == pytest.approx(2 * cosine)
        assert start["evaluations"] == 1 and start["gradient_scale"] == 1
        assert end["objective"] > start["objective"] and end["I_phi"] > 0


def test_lbfgs_parallel_transport_and_ascent_fallback(monkeypatch):
    k, z = toy()
    g = it._evaluate(k, z, .5, None).grad
    new = unit(z + g)
    history = [(g.copy(), g.copy(), 1 / np.sum(g**2))]
    it._update(history, z, new, g.copy(), g.copy(), np.zeros_like(g))
    for s, y, rho in history:
        np.testing.assert_allclose(np.sum(s * new, axis=1), 0, atol=1e-14)
        assert rho * np.sum(s * y) == pytest.approx(1.)
    monkeypatch.setattr(it, "_lbfgs", lambda grad, *_: -grad)
    (_, before), (_, after) = it.solve(k, z, method="lbfgs", p=1., caps=(0, 1)).values()
    assert after["fallbacks"] == 1 and after["objective"] > before["objective"]


def test_stationary_start_and_invalid_inputs():
    k, z = toy()
    _, info = it.solve(k, np.ones_like(z), p=.5)[100]
    assert info["iterations"] == 0 and info["converged"]
    for opts in ({}, dict(p=1, gamma=3), dict(gamma=-1), dict(p=.5, method="other")):
        with pytest.raises(ValueError):
            it.solve(k, z, **opts)
    with pytest.raises(ValueError):
        it.solve(k, np.zeros_like(z), p=.5)
    with pytest.raises(ValueError):
        it.solve(np.triu(k), z, p=.5)
