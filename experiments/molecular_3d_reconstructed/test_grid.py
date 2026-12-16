"""Synthetic checks of conditional reconstruction, transfer and stability arithmetic."""

from copy import deepcopy
import unittest

import numpy as np

from .grid_atlas import solve
from .grid_drive import integrate_batch
from .grid_states import GRIDS, build_states, centers, history, reconstruct, target
from .grid_summary import compare, decision, errors, forecasting
from .native_paths import integrate
from .native_run import encode


def example():
    s = np.array([-2.1, -1.7, -1.25, -.72, -.28, 0., .35, .79, 1.25, 1.67, 2.01])
    f = np.zeros((len(s), 2, 4))
    f[:, :, 0] = 4 + s[:, None] * [1., -.5]
    f[:, :, 1] = .7 + .17 * np.sin(s[:, None] * [2., -3.])
    f[:, :, 2] = .3
    f[:, :, 3] = .5 + .05 * s[:, None]
    return s, f, 4 + s[:, None] * [1., 0., -.25]


class GridTests(unittest.TestCase):
    def test_batched_native_and_padding(self):
        grids = [np.array([0., .11, .29, .53]), np.array([0.]), np.array([-1., -.7])]
        drives = [np.column_stack((.8 + s/8, .7 - s/5)) for s in grids]
        starts = np.array([[.3, .05], [0., 0.], [.1, 1.]])
        expected = np.array([integrate(s, c, k, 500.)[-1] for s, c, k in zip(grids, drives, starts)])
        np.testing.assert_array_equal(integrate_batch(grids, drives, starts), expected)
        np.testing.assert_array_equal(expected[1], 0.)
        with self.assertRaises(ValueError):
            integrate_batch([[0., 0.]], [drives[-1]], starts[:1])

    def test_future_exclusion_and_reversal(self):
        obs = example()
        for d in (1, -1):
            a = history(obs, 5, d)
            modified = deepcopy(obs)
            for v in modified:
                v[slice(5+d, None, d)] += 3*d
            b = history(modified, 5, d)
            s, x, pairs = obs
            mirrored = history((-s[::-1], x[::-1], pairs[::-1]), 5, -d)
            for _, h, lag, mesh in GRIDS:
                left = reconstruct(a, h, lag, mesh)
                for variant in (b, mirrored):
                    for v, w in zip(left, reconstruct(variant, h, lag, mesh)):
                        np.testing.assert_array_equal(v, w)

    def test_true_endpoint_and_incoming_rate(self):
        obs = example()
        for d in (1, -1):
            back = history(obs, 5, d)
            for _, h, lag, mesh in GRIDS:
                x, grid, drive, k = reconstruct(back, h, lag, mesh)
                np.testing.assert_array_equal(x[:, :4], obs[1][5])
                np.testing.assert_allclose(x[:, 5], np.array([1., -.5])*d)
                np.testing.assert_allclose(x[:, 6], .25*d)
                np.testing.assert_array_equal(k, back[1][-1, :, 3])
                np.testing.assert_array_equal(drive[[0, -1]], back[1][[-1, 0], :, 1])
                self.assertEqual(grid[0], -back[0][-1])
                self.assertEqual(grid[-1], 0)
                self.assertLessEqual(np.diff(grid).max(), mesh + 1e-12)
                self.assertTrue(np.all(np.diff(grid) > 0))

    def test_fixed_lookback_and_live_control(self):
        obs = example()
        prefixes = [history(obs, 5, d) for d in (1, -1)]
        states, _ = build_states(prefixes)
        for key in ("h30", "h60", "h120"):
            np.testing.assert_array_equal(states[key][..., 8], 0)
        np.testing.assert_array_equal(states["absent120"][..., 11], 0)
        np.testing.assert_array_equal(states["window60"][..., :11], states["h120"][..., :11])
        self.assertGreater(np.max(abs(states["window60"][..., 11]-states["h120"][..., 11])), 0)
        for i, prefix in enumerate(prefixes):
            grid, f, _ = prefix
            expected = integrate(-grid[::-1], f[::-1, :, 1], f[-1, :, 3], 500.)[-1]
            np.testing.assert_array_equal(expected, states["native"][i, :, -1])

    def test_support_and_signed_targets(self):
        s = example()[0]
        self.assertEqual(centers(s), [3, 4, 5, 6, 7])
        values = np.column_stack((2*s+1, -3*s))
        for d in (1, -1):
            np.testing.assert_allclose(target(s, values, 5, d), [2*d, -3*d])
        with self.assertRaises(ValueError):
            target(s, values, 9, 1)
        with self.assertRaises(ValueError):
            history(example(), 1, 1)

    def test_cross_placement_reload(self):
        r = np.random.default_rng(71)
        x = r.normal(size=(30, 2, 12))
        x[..., 8] = 0
        y = r.normal(size=(22, 2))
        alternate = x[22:] + .4
        alternate[..., 8] = 0
        a = solve(x, y, 43, .6, alternate, budget=15)
        b = solve(np.concatenate([x[:22], alternate]), y, 43, 1.2, x[22:], budget=15)
        self.assertEqual(encode(a["own"]), encode(b["cross"]))
        self.assertEqual(encode(b["own"]), encode(a["cross"]))
        self.assertEqual(a["anchors"], b["anchors"])
        self.assertEqual(a["scale"], b["scale"])

    def test_equal_path_weight_and_tv(self):
        ids = np.array(["R3"]*2 + ["R6"]*4)
        y = np.tile([[1., 1.], [-1., -1.]], (3, 1))
        pred = y.copy()
        pred[:2] = 0
        self.assertEqual(errors(pred, y, ids)["force"]["family"], .5)
        a = np.tile([1., 0, 0, 0], (6, 1))
        b = a.copy()
        b[:2] = [.5, .5, 0, 0]
        b[2:] = [0., 0., 1., 0.]
        test = lambda w: dict(weights=w, top=w, caps=0)
        detail = compare(test(a), test(b), np.eye(4, 2), y, np.array(["R1","R1","R4","R5"]), ids)
        self.assertEqual(detail["retained"]["family"], .25)
        self.assertEqual(detail["donor"]["family"], .5)

    def test_stability_and_utility_vetoes(self):
        pairs = {key: dict(live=dict(retained=dict(R3=t, R6=t), caps=0))
                 for key, t in (("primary", .75), ("refined", .75), ("mesh60", .95), ("mesh120", .95))}
        self.assertEqual(decision(pairs), "PASS")
        pairs["primary"]["live"]["retained"]["R6"] = .749
        self.assertEqual(decision(pairs), "HONEST NULL")
        pairs["primary"]["live"]["retained"]["R6"] = 1
        pairs["mesh120"]["live"]["caps"] = 1
        self.assertEqual(decision(pairs), "HONEST NULL")
        def score(v):
            return dict(force=dict(R3=v, R6=v))
        scores = dict(zero=score(2))
        for suffix in ("60", "120"):
            scores["h"+suffix] = dict(live=score(1), direct=score(2), fixed=score(2))
            scores["absent"+suffix] = dict(live=score(2))
        self.assertEqual(forecasting(scores), "PASS")
        scores["absent60"]["live"]["force"]["R3"] = 1
        self.assertEqual(forecasting(scores), "HONEST NULL")
