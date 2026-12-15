"""Small synthetic controls for M3D-02. No held-out scores."""

import unittest

import numpy as np

from .adapter import FormFactors
from .geometry_features import molecular_blocks
from .geometry_summary import _contrasts, _retrieval
from .geometry_transfer import augment, candidate_axes, unit


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_conformation_changes_only_spatial_blocks(self):
        z = np.array([6, 6, 6, 8])
        q = np.array([.1, -.2, .4, -.3])
        hops = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
        xyz = np.array([[0., 0., 0.], [1.5, 0., 0.], [1.5, 1.5, 0.], [0., 1.5, 0.]])
        table = FormFactors()

        def blocks(points):
            return molecular_blocks(table, z, points, q, hops, 1.5 * hops)[0]

        a = blocks(xyz)
        reflected = blocks(xyz * [-1, 1, 1] + 3)
        for key in a:
            np.testing.assert_allclose(a[key], reflected[key], atol=1e-13)
        xyz[-1] = [1.5, 1.5, 1.5]
        b = blocks(xyz)
        np.testing.assert_array_equal(a["graph"], b["graph"])
        for key in ("space", "frozen", "wk95_free", "permuted"):
            self.assertFalse(np.allclose(a[key][:24], b[key][:24]))
            self.assertFalse(np.allclose(a[key][24:], b[key][24:]))
            np.testing.assert_array_equal(a[key][24:], a["space"][24:])

    def test_sham_cycle_weight_and_no_leakage(self):
        tr, te = np.arange(48), np.arange(48, 53)
        q = {m: unit(self.rng.normal(size=(5, 256))) for m in ("live", "fixed")}
        z = unit(self.rng.normal(size=(48, 256)))
        blocks = {k: self.rng.normal(size=(53, 49)) for k in ("space", "graph")}
        nuisance = self.rng.normal(size=(53, 9))
        a = augment(z, q, blocks, nuisance, tr, te, 1)
        blocks["space"][-1] *= 100
        nuisance[-1] *= 100
        b = augment(z, q, blocks, nuisance, tr, te, 1)
        for key in a:
            np.testing.assert_array_equal(a[key][:-1], b[key][:-1])
        true, sham = a["live_space"], a["live_sham"]
        np.testing.assert_allclose((true[:, 256:]**2).sum(1), 49 / 305)
        np.testing.assert_array_equal(true[te], sham[te])
        np.testing.assert_array_equal(true[tr], a["fixed_space"][tr])
        nearest = np.argmax(sham[tr, 256:] @ true[tr, 256:].T, axis=1)
        np.testing.assert_array_equal(np.sort(nearest), tr)
        self.assertTrue(np.all(nearest != tr))

    def test_native_norm_after_spelling_subtraction(self):
        axes = np.linalg.qr(self.rng.normal(size=(17, 6)))[0]
        y = self.rng.normal(size=(9, 17))
        delta = self.rng.normal(size=(9, 6))
        proj = y @ axes
        np.testing.assert_allclose(candidate_axes(y, proj), unit(y) @ axes, atol=1e-14)
        np.testing.assert_allclose(candidate_axes(y, proj, delta),
                                   unit(y - delta @ axes.T) @ axes, atol=1e-14)

    def test_fractional_hits_and_swaps(self):
        cell = dict(ahead=[0, 9, 10], tied=[2, 2, 1], cos=[.1, .1, .2], swaps="012")
        ids = np.arange(11)
        for key in ("ahead", "tied", "cos"):
            cell[key] += [1] * 8
        one, ten, _, swap = _retrieval(cell, ids, ids[:3])
        np.testing.assert_array_equal(one[:3], [.5, 0., 0.])
        np.testing.assert_array_equal(ten[:3], [1., .5, 0.])
        np.testing.assert_array_equal(swap, [0., .5, 1.])

    def test_resample_whole_groups_average_draws_and_renormalize(self):
        a = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 0.]])
        hits = {k: np.zeros_like(a) for k in
                ("live_graph", "live_2d", "fixed_graph", "fixed_2d", "fixed_space")}
        hits["live_space"] = a
        mult = np.array([[2., 0.], [1., 1.], [0., 2.]])
        weights = np.array([.2, .3, .5])
        c = _contrasts(hits, weights, np.array([0, 0, 1]), mult)["live_space_minus_live_graph"]
        self.assertAlmostEqual(c["delta"], .4)
        np.testing.assert_allclose(c["interval"], np.quantile([.8, .4, 0], [.025, .975]))
        self.assertEqual((c["wins"], c["losses"], c["ties"]), (5, 0, 4))


if __name__ == "__main__":
    unittest.main()
