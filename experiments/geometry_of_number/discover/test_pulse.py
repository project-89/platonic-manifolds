"""Synthetic probes only. No arithmetic worlds or held-out groups."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import i0, i1

from ..living import flow
from . import pulse


class SignedPulseTests(unittest.TestCase):
    def test_answer_reversal_and_balanced_cancellation(self):
        # First two questions copy one another, the third reverses both.
        # Each answer to the fourth question has both target answers equally.
        laws = np.array([[a, a, 1-a, b, b, 0] for a in (0, 1) for b in (0, 1)], bool)
        for eta in (0, 1):
            r = pulse.simulate(np.stack([laws, laws]), [0, 2], eta)
            np.testing.assert_array_equal(r["times"], [0., 1/16, 1/4])
            self.assertEqual(r["profiles"].shape, (3, 2, 6, 2))
            self.assertEqual(r["worlds"].shape, (3, 2, 4))
            self.assertEqual(r["bonds"].shape, (3, 2, 4, 7))
            np.testing.assert_allclose(r["clamp_work"], 4*(np.cos(.9)-1), atol=1e-14)
            self.assertTrue(np.all(np.diff(r["capital"], axis=0) > 0.))
            if eta == 0:
                np.testing.assert_array_equal(r["bonds"], 1.)
            else:
                self.assertTrue(np.all(r["bonds"][-1] > 1.))

            p = r["profiles"][:, 0]
            np.testing.assert_array_equal(p[0], 0.)
            self.assertTrue(np.all(p[1:, 0, 0] < 0.) and np.all(p[1:, 0, 1] > 0.))
            np.testing.assert_array_equal(p[:, 0], p[:, 1])
            np.testing.assert_array_equal(p[:, 0], p[:, 2, ::-1])
            np.testing.assert_allclose(p[:, 3:], 0., atol=1e-14)
            for key in ("profiles", "worlds"):
                np.testing.assert_allclose(r[key][:, 0], -r[key][:, 1], atol=1e-14)
            for key in ("bonds", "capital"):
                np.testing.assert_allclose(r[key][:, 0], r[key][:, 1], atol=1e-14)

    def test_single_world_against_independent_equations(self):
        # One world and six identical free leaves reduce to four variables.
        def rhs(_, y):
            leaf, world, k, drive = y
            d = world-leaf
            return [k*np.sin(d), drive*np.sin(.9-world)-6*k*np.sin(d),
                    i1(k)/i0(k)*np.cos(d)-k/4,
                    i1(drive)/i0(drive)*np.cos(.9-world)-drive/4]

        laws = np.ones((1, 1, 6), bool)
        coarse = pulse.simulate(laws, [5], 1)
        fine = pulse.simulate(laws, [5], 1, 2)
        for name in fine:
            np.testing.assert_allclose(coarse[name], fine[name], atol=1e-9, rtol=0)
        ref = solve_ivp(rhs, (0, .25), [0., 0., 1., 1.], t_eval=fine["times"],
                        method="DOP853", rtol=1e-12, atol=1e-14)
        self.assertTrue(ref.success)
        np.testing.assert_array_equal(fine["profiles"][:, 0, :, 0], 0.)
        actual = np.stack([fine["profiles"][:, 0, 5, 1], fine["worlds"][:, 0, 0],
                           fine["bonds"][:, 0, 0, 5], fine["bonds"][:, 0, 0, 6]])
        np.testing.assert_allclose(actual, ref.y, atol=1e-10, rtol=0)
        phase = np.column_stack([actual[0], actual[1], np.full(3, .9)])
        matrix = np.array([[1., -1., 0.]]*6 + [[0., -1., 1.]])
        capital = flow.capital(matrix, phase, fine["bonds"][:, 0, 0], 8.)
        np.testing.assert_allclose(fine["capital"][:, 0], capital, atol=1e-14, rtol=0)
