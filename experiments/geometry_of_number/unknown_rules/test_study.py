"""Synthetic preflight checks, with no generator or evaluation panel."""
import unittest

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import i0, i1

from . import blind, chain, fixed


class SignedTests(unittest.TestCase):
    def test_synthetic_three(self):
        # Independent free-hand equations for a three-link toy.
        def rhs(_, state):
            a, b, c, p, q, r = state
            lag = np.array([-chain.HIGH-a, a-b, -b-c])
            k = np.array([p, q, r])
            child = k*np.sin(lag)
            return [child[0]-child[1], child[1]+child[2], child[2],
                    *(i1(k)/i0(k)*np.cos(lag)-k/4)]
        ref = solve_ivp(rhs, (0, 1), [0., 0., 0., 1., 1., 1.], method="DOP853",
                        t_eval=chain.TIMES, rtol=1e-12, atol=1e-14)
        trace = chain.simulate(3, 1, 128)
        np.testing.assert_allclose(trace["angles"][:, 5], ref.y[:3].T, rtol=0., atol=1e-8)
        np.testing.assert_allclose(trace["bonds"][:, 5], ref.y[3:].T, rtol=0., atol=1e-8)
        np.testing.assert_allclose(trace["bonds"][:, 5], trace["bonds"][:, 0])
        self.assertTrue((np.diff(trace["capital"], axis=0) >= 0).all())
        a, b, c = trace["angles"][-1, 5]
        k = trace["bonds"][-1, 5]
        cost = sum(quad(lambda v: v*i0(v)/(4*i1(v)), 1., v)[0] for v in k)
        expected = k @ np.cos([-chain.HIGH-a, a-b, -b-c]) - cost
        self.assertAlmostEqual(expected, trace["capital"][-1, 5], places=12)
        np.testing.assert_array_equal(chain.simulate(3, 0, 128)["bonds"], 1)

    def test_one_coordinate_resolves(self):
        tables = chain.inputs(6)
        target = tables[:, 1] == 1
        members = np.column_stack((target, ~target, np.ones_like(target)))
        fake = dict(tables=tables, member=members)
        read = dict.fromkeys(chain.MODES, np.array([1., -1., -1., 1.]))
        choice = fixed.design(fake, read)
        paths = fixed.paths(choice, tables)
        out = fixed.score(choice, paths, members)
        self.assertTrue(out["passed"])
        self.assertEqual(out["optimum"], 1)
        self.assertAlmostEqual(out["uniform"], 3.5)
        np.testing.assert_array_equal(paths["live_queries"][:, 0], 1)
        np.testing.assert_array_equal(paths["live_queries"][:, 1:], -1)

    def test_no_questions(self):
        tables = chain.inputs(6)
        members = np.ones((64, 3), bool)
        fake = dict(tables=tables, member=members)
        read = dict.fromkeys(chain.MODES, np.array([1., -1., -1., 1.]))
        choice = fixed.design(fake, read)
        np.testing.assert_array_equal(choice["live"], -1)
        self.assertEqual(choice["random_cost"][0], 0.)

    def test_blind_negative_parity_and_missing_row(self):
        # Third and fourth columns have opposite answers. All others vary.
        tables = chain.inputs(6)
        relevant = np.flatnonzero(tables[:, 2] != tables[:, 3])
        subset = relevant[:17]
        signs = np.where(tables.sum(axis=1) % 2 == 1, -1., 1.)
        result = blind.discover(tables[subset], dict.fromkeys(chain.MODES, signs))
        self.assertEqual((result["17_live"] >= 0).sum(), 1)
        self.assertEqual(result["17_live"][11], 1)
        self.assertGreater((result["16_live"] >= 0).sum(), 1)
        test = blind.challenge(result["17_live"][None], subset[None], tables[None], 17)
        self.assertEqual(test["request"].sum(), 2)
        self.assertEqual(test["accepts"][0, relevant[-1]], 1)
        np.testing.assert_array_equal(test["accepts"][0, subset], -1)
        self.assertEqual(test["accepts"][0, 0], 0)
        self.assertTrue((result["17_low_order"] == result["17_direct"]).all())
