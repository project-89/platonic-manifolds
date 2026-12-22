"""Deterministic formula and solver checks for the eight-site ring note.

Run with Python, NumPy and SciPy. The cubic interpolates the unit grid only.
Two rows denote placements A and B. All times and strengths are dimensionless.
"""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import iv

SOURCE = Path(__file__).resolve().parents[1] / 'living' / 'flow.py'
FLOW_SHA = 'e978429d2cbbdba2f712f9f3e4a3e8c8404647e5683372f3058fba0db5998c3b'
if sha256(SOURCE.read_bytes()).hexdigest() != FLOW_SHA:
    raise RuntimeError("Use the flow.py revision named in the note")
spec = spec_from_file_location('reference_flow', SOURCE)
flow = module_from_spec(spec)
spec.loader.exec_module(flow)

B = np.roll(np.eye(8), 1, axis=1) - np.eye(8)
ETA, R = 1.0, 20.0
GRID = np.arange(4) * 2.5 + 0.25
K = np.repeat([GRID, np.roll(GRID, -1)], 2, axis=1)
X = np.zeros_like(K)
X[:, 1::2] = np.arccos([0, 1, 0, 1/3])


def close(a, b, tol=5e-13):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite check")
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def read_phase(k):
    # Diagnostic fork. Only the four instantaneous even-site velocities
    # are exposed to the reader. Nothing is written back to the trajectory.
    probe = np.zeros_like(k)
    probe[:, 1::2] = np.pi / 2
    velocity, _ = flow.rhs(B, probe, k.copy(), ETA, R)
    return velocity[:, ::2].sum(axis=1)


def gap(values):
    return float(values[0] - values[1])


def read_after(t, steps, scale, eta=ETA, reverse=False):
    x, k = X.copy(), K * scale
    if reverse:
        x, k = x[::-1], k[::-1]
    for _ in range(steps):
        x, k, _ = flow.step(B, x, k, t/steps, eta, R)
    observed = read_phase(k)
    close(observed, k.sum(axis=1))
    f = flow.capital(B, x, k, R)
    if reverse:
        observed, f = observed[::-1], f[::-1]
    return observed, f


def check_scale(scale, cubic):
    k = K * scale
    close(np.sort(k[0]), np.sort(k[1]))
    close(k.sum(axis=1), 32*scale)
    c = np.cos(X @ B.T)
    close((k*c).sum(axis=1), 32*scale/3)
    initial = flow.capital(B, X, k, R)
    close(initial - flow.capital(B, np.zeros_like(X), k, R), -64*scale/3)
    close(read_phase(k), 32*scale)
    # Check the stencil with unscaled Bessel functions independent of flow._ratio.
    values = iv(1, GRID*scale) / iv(0, GRID*scale)
    prediction = float(2*ETA/3 * np.diff(values, n=3)[0])
    _, dk = flow.rhs(B, X, k, ETA, R)
    slopes = dk.sum(axis=1)
    close(gap(slopes), prediction)

    # Basis for gains through degree two. The leak term cancels as well.
    controls = {}
    for power in range(3):
        rate = ETA * (c * k**power - 2*k/R)
        controls[f'degree_{power}'] = gap(rate.sum(axis=1))
        close(controls[f'degree_{power}'], 0)
    alias = gap((ETA * (c*cubic(k) - 2*k/R)).sum(axis=1))
    # A saturating alternative with gain slope 1/2 at zero and limit 1.
    rational = gap((ETA * (c*k/(2+k) - 2*k/R)).sum(axis=1))
    times = [1e-4, 5e-5, 2.5e-5]
    reads = []
    for t in times:
        coarse, f0 = read_after(t, 1, scale)
        fine, f = read_after(t, 2, scale)
        rev, _ = read_after(t, 2, scale, reverse=True)
        fixed, _ = read_after(t, 2, scale, eta=0.0)
        close(coarse, fine)
        close(f0, f)
        close(fine, rev)
        close(fixed, 32*scale)
        if np.min(f - initial) <= 0 or gap(fine)*prediction <= 0:
            raise ArithmeticError("Check autonomous capital and the phase read")
        if scale == 1 and t == 1e-4 and gap(fine) <= 1e-6:
            raise ArithmeticError("Check conditional finite-delay bound")
        reads.append(dict(delay=t, observed=fine.tolist(), gap=gap(fine),
                          gap_per_time=gap(fine)/t, frozen_gap=gap(fixed),
                          refine_max=float(max(abs(fine-coarse))),
                          free_capital_increase=(f-initial).tolist()))
    errors = [abs(row['gap_per_time']-prediction) for row in reads]
    if any(e1 >= 0.55*e0 for e0, e1 in zip(errors, errors[1:])):
        raise ArithmeticError("Halving the delay should approach the initial derivative")
    return dict(scale=scale, k=k.tolist(), gain=values.tolist(),
                initial_rates=slopes.tolist(), gap=gap(slopes),
                analytic_gap=prediction, simple_rate_gaps=controls,
                cubic_rate_gap=alias, rational_rate_gap=rational, phase_reads=reads)


def check():
    # This control gets the full base grid. No re-fitting on either new scale.
    cubic = np.polynomial.Polynomial.fit(GRID, iv(1, GRID)/iv(0, GRID), deg=3)
    rows = [check_scale(s, cubic) for s in (0.25, 1.0, 2.0)]
    small, base, double = rows
    for row in rows:
        close(row['cubic_rate_gap'], base['gap'] * row['scale']**3)
    if not (small['gap'] < -ETA/500 and base['gap'] > 2*ETA/25
            and double['gap'] < 8*ETA/15):
        raise ArithmeticError("Check strict analytic bounds")
    return dict(tier='PRELIMINARY / EXPLORATORY', purpose='deterministic unit check',
                flow_sha256=FLOW_SHA, r=R, eta=ETA, phase=X[0].tolist(), rows=rows)


def feedback():
    """Local acceleration test. No reset and no observation of updated K."""
    rows = []
    for scale in (0.25, 1.0, 2.0):
        k = K*scale
        v, _ = flow.rhs(B, X, k, ETA, R)
        # Odd sites 7 and 1 have pair agreements 1/3 and 0.
        sites = [7, 1]
        initial = v[:, sites]
        if np.min(np.abs(initial)) < 0.01:
            raise ArithmeticError("Cannot normalize a near-zero velocity")
        samples = []
        for dt in (2e-6, 1e-6):
            velocities = []
            for eta in (ETA, 0.0):
                y, strength, _ = flow.step(B, X, k, dt, eta, R)
                velocity, _ = flow.rhs(B, y, strength, eta, R)
                velocities.append(velocity[:, sites])
            extra = (velocities[0] - velocities[1]) / (initial*dt)
            samples.append((extra[:, 0] - extra[:, 1]).tolist())
        extrapolated = 2*np.array(samples[1]) - samples[0]
        pair_k = k[:, 7]
        predicted = ETA*iv(1, pair_k) / (3*pair_k*iv(0, pair_k))
        close(extrapolated, predicted, tol=1e-7)
        rows.append(dict(scale=scale, rates_by_step=samples,
                         extrapolated=extrapolated.tolist(), predicted=predicted.tolist()))
    return dict(tier='PRELIMINARY / EXPLORATORY', purpose='local acceleration check',
                flow_sha256=FLOW_SHA, dt=[2e-6, 1e-6], sites=[7, 1], rows=rows)


def timing():
    """Illustrate finite read bias. Root searches do not establish uniqueness."""
    def slope(scale):
        k = scale*GRID
        return float(2*ETA/3 * np.diff(iv(1, k)/iv(0, k), n=3)[0])

    def delayed(scale, t):
        return gap(read_after(t, 2, scale)[0]) / t

    root = brentq(slope, 0.25, 1.0)
    if not slope(.2799) < 0 < slope(.28) or not .2799 < root < .28:
        raise ArithmeticError("Instantaneous bracket")
    delays = []
    for t in (1e-4, 5e-5, 2.5e-5):
        result = brentq(delayed, .25, 1.0, args=(t,))
        delays.append(dict(delay=t, numerical_zero=result, at_279=delayed(.279, t)))
    if not slope(.279) < 0 < delays[0]['at_279']:
        raise ArithmeticError("Finite-delay diagnostic")
    return dict(tier='PRELIMINARY / EXPLORATORY', purpose='read timing',
                flow_sha256=FLOW_SHA, instantaneous_zero=root,
                at_279=slope(.279), delayed=delays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--feedback', action='store_true')
    group.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    result = feedback() if args.feedback else timing() if args.timing else check()
    print(json.dumps(result, indent=2, allow_nan=False))
