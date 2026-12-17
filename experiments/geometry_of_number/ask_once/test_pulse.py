"""Tiny clamped graphs, independent of the anonymous arithmetic task."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import i0, i1

from ..living import flow
from . import pulse


class PulseTests(unittest.TestCase):
    def test_frozen_one_link(self):
        graph = np.zeros((1, 13, 4), dtype=int)
        graph[0, 3, 2] = 1
        r = pulse.simulate(graph, [3], 0)
        t = np.array([0., .0625, .25, 1., 4.])
        gap = 2*np.arctan(np.tan(.45)*np.exp(-t))
        np.testing.assert_array_equal(r["times"], t)
        np.testing.assert_allclose(r["profiles"][:, 0, 3], .9, rtol=0, atol=0)
        np.testing.assert_allclose(r["worlds"][:, 0, 2], .9-gap, atol=2e-11, rtol=0)
        np.testing.assert_allclose(r["capital"][:, 0], np.cos(gap), atol=2e-11, rtol=0)
        np.testing.assert_allclose(r["clamp_work"], [np.cos(.9)-1])
        np.testing.assert_array_equal(r["bonds"], np.broadcast_to(graph, (5,1,13,4)))

    def test_live_chain_and_batch_isolation(self):
        graph = np.zeros((2, 13, 4), dtype=bool)
        graph[0, [8, 1], 3] = True
        graph[1, 2, 0] = True  # disconnected from its target
        r = pulse.simulate(graph, [8, 5], 1)
        fine = pulse.simulate(graph, [8, 5], 1, 2)
        for k in r:
            np.testing.assert_allclose(r[k], fine[k], rtol=0, atol=2e-9)
        self.assertTrue((r["bonds"][:, ~graph] == 0.).all())
        self.assertTrue((r["bonds"][-1, graph] > 1.).all())
        self.assertTrue((r["worlds"][:, 1] == 0.).all())
        self.assertEqual(r["clamp_work"][1], 0.)

        # Independent equations for the free endpoint, shared world and two bonds.
        def chain(_, y):
            p, w, a, b = y
            return [b*np.sin(w-p), a*np.sin(.9-w)+b*np.sin(p-w),
                    i1(a)/i0(a)*np.cos(.9-w)-a/4, i1(b)/i0(b)*np.cos(p-w)-b/4]

        ref = solve_ivp(chain, (0,4), [0.,0.,1.,1.], t_eval=r["times"], method="DOP853",
                        rtol=1e-12, atol=1e-14)
        actual = np.stack([fine["profiles"][:,0,1], fine["worlds"][:,0,3],
                           fine["bonds"][:,0,8,3], fine["bonds"][:,0,1,3]])
        np.testing.assert_allclose(actual, ref.y, rtol=0, atol=1e-10)
        x = np.column_stack([np.full(5, .9), actual[0], actual[1]])
        expected = flow.capital(np.array([[1.,0.,-1.],[0.,1.,-1.]]), x, actual[2:].T, 8.)
        np.testing.assert_allclose(fine["capital"][:,0], expected, rtol=0, atol=1e-14)
