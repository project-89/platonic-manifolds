"""Development fixtures, separate from the study's anonymous tables."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad, solve_ivp
from scipy.special import i0, i1

from .flow import capital, rate, rhs, step


class ProductFlowTests(unittest.TestCase):
    def setUp(self):
        # A*A=B, A*B=C and A*identity=A. Repeated roles add or cancel.
        self.B = np.array([[2., -1., 0., 0.], [1., 1., -1., 0.], [0., 0., 0., 1.]])
        self.x = np.array([[.45, .2, -.3, .15], [-.1, .22, .79, -.8]])
        self.k = np.array([[.65, 1., 1.8], [2., .1, .94]])
        self.eta, self.r = .7, 5.5

    def test_role_signs_and_cost_origin(self):
        k = np.ones_like(self.k)
        dx, dk = rhs(self.B, self.x, k, self.eta, self.r)
        a, b, c, identity = self.x.T
        delta = np.array([a+a-b, a+b-c, identity])
        s, t, v = np.sin(delta)
        assert_allclose(dx.T, [-2*s-t, s-t, t, -v], atol=1e-14)
        assert_allclose(dk.T, self.eta*(i1(1)/i0(1)*np.cos(delta) - 2/self.r))
        assert_allclose(capital(self.B, self.x, k, self.r), np.cos(delta).sum(axis=0))
        # Orthogonality of each row correction to an additive direction.
        assert_allclose(dx @ [1., 2., 3., 0.], 0., atol=2e-15)

    def test_cost_against_adaptive_scalar_quadrature(self):
        strengths = np.array([1e-8, .05, .7, 1., 1.3, 3., 6., 12.])
        def slope(z):
            return 2*z*i0(z)/(self.r*i1(z))
        cost = [quad(slope, 1., k, epsabs=1e-13, epsrel=1e-13)[0] for k in strengths]
        got = capital(np.array([[1.]]), np.zeros((len(strengths), 1)),
                      strengths[:, None], self.r)
        assert_allclose(got, strengths-cost, atol=1e-13, rtol=1e-13)

    def test_gradient_and_balance(self):
        B, x, k, r = self.B, self.x, self.k, self.r
        dx, dk = rhs(B, x, k, self.eta, r)
        h = 1e-5
        def diff(u, v):
            return (capital(B, x+h*u, k+h*v, r) - capital(B, x-h*u, k-h*v, r))/(2*h)
        for j, unit in enumerate(np.eye(x.shape[1])):
            assert_allclose(diff(unit, 0), dx[:, j], atol=4e-10, rtol=1e-9)
        for j, unit in enumerate(np.eye(k.shape[1])):
            mobility = self.eta*i1(k[:, j])/i0(k[:, j])
            assert_allclose(diff(0, unit)*mobility, dk[:, j], atol=4e-10, rtol=1e-9)
        for eta in (self.eta, 0.):
            derivative = rate(B, x, k, eta, r)
            self.assertTrue((derivative >= 0).all())
            assert_allclose(diff(*rhs(B, x, k, eta, r)), derivative, rtol=2e-9)

    def test_alignment_allows_plasticity_without_phase_motion(self):
        x = np.zeros_like(self.x)
        k = np.ones_like(self.k)
        next_x, next_k, tau = step(self.B, x, k, .05, self.eta, self.r)
        assert_array_equal(next_x, x)
        self.assertTrue((next_k > k).all())
        self.assertTrue((tau > .05).all())
        self.assertTrue((rate(self.B, x, k, self.eta, self.r) > 0).all())

    def test_frozen_finite_kick_and_replay(self):
        # On one row delta' = -3 K sin(delta), hence tan(delta/2)
        # decays exponentially even outside the linear response regime.
        B = np.array([[1., 1., -1.]])
        x0 = np.array([[.42, 0., 0.], [-.75, 0., 0.]])
        k0 = np.array([[.77], [1.31]])
        def simulate():
            x, k, tau = x0.copy(), k0.copy(), np.zeros(2)
            for _ in range(100):
                x, k, inc = step(B, x, k, .002, 0., self.r)
                tau += inc
            return x, k, tau
        x, k, tau = simulate()
        for actual, repeat in zip((x, k, tau), simulate()):
            assert_array_equal(actual, repeat)
        assert_array_equal(k, k0)
        assert_allclose(tau, .2*k0[:, 0], atol=1e-15, rtol=1e-14)
        delta = 2*np.arctan(np.tan(x0[:, 0]/2)*np.exp(-3*tau))
        assert_allclose(x, x0+(delta-x0[:, 0])[:, None]*B/3, atol=5e-12, rtol=0.)

    def test_live_rk4_against_independent_trajectory(self):
        # Direct scalar roles and unscaled Bessel functions in the reference.
        def field(t, state):
            a, b, c, identity = state[:4]
            k = state[4:7]
            angle = np.array([2*a-b, a+b-c, identity])
            s, u, v = k*np.sin(angle)
            dk = self.eta*(i1(k)/i0(k)*np.cos(angle) - 2*k/self.r)
            return [-2*s-u, s-u, u, -v, *dk, k.mean()]
        target = []
        for x, k in zip(self.x, self.k):
            result = solve_ivp(field, (0., .4), [*x, *k, 0.], method="DOP853",
                               rtol=1e-13, atol=1e-14)
            self.assertTrue(result.success)
            target.append(result.y[:, -1])
        errors = []
        for count in (20, 40, 80):
            x, k, tau = self.x.copy(), self.k.copy(), np.zeros(2)
            initial = capital(self.B, x, k, self.r)
            for _ in range(count):
                x, k, inc = step(self.B, x, k, .4/count, self.eta, self.r)
                tau += inc
            self.assertTrue((capital(self.B, x, k, self.r) > initial).all())
            errors.append(np.max(np.abs(np.column_stack((x, k, tau))-target)))
        self.assertLess(errors[-1], 2e-9)
        self.assertTrue(all(12 < a/b < 20 for a, b in zip(errors, errors[1:])))

    def test_domain_violation_fails_without_clipping(self):
        with self.assertRaises(FloatingPointError):
            step(self.B, self.x, np.zeros_like(self.k), .1, self.eta, self.r)
        with self.assertRaises(FloatingPointError):
            step(np.ones((1, 1)), np.array([[np.pi]]), np.ones((1, 1)), 10., 1., 6.)
        with self.assertRaises(ValueError):
            rhs(self.B, self.x, self.k[:1], self.eta, self.r)
        with self.assertRaises(ValueError):
            rhs(self.B, self.x, self.k, -self.eta, self.r)


if __name__ == "__main__":
    unittest.main()
