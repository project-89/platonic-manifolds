"""M3D-07. Synthetic-only preflight for nested dimensional comparisons."""

from copy import deepcopy
import unittest

import numpy as np

from . import native_atlas as native
from .dimension_atlas import holdout, insert_queries, start
from .dimension_spectra import geometry
from .dimension_summary import CELLS, contrast, decision, summarize
from .native_run import encode
from .native_summary import FAMILIES
from .settling_atlas import holdout as prior_holdout
from .test_settling import example


class DimensionTests(unittest.TestCase):
    def test_nested_starts(self):
        a, b = start(23, 16, 42), start(23, 32, 42)
        np.testing.assert_array_equal(a, np.random.default_rng(42).standard_normal((23, 16)))
        np.testing.assert_array_equal(a, b[:, :16])
        self.assertGreater(np.linalg.norm(b[:, 16:]), 1)
        self.assertFalse(np.array_equal(a, b[:, 16:]))

    def test_baseline_and_isolation(self):
        paths, features = example()
        expected = prior_holdout(paths, features, "R1", 20)
        paths[0].pop("energy")
        paths[0].pop("force")
        a = holdout(paths, features, "R1", 16, .5, budget=20)
        b = holdout(paths, features, "R1", 16, .5, reverse=True, budget=20)
        self.assertEqual(encode(a[0]), encode(expected))
        self.assertEqual(encode(a), encode(b))
        self.assertEqual(a[2], 9)
        other, cross, _ = holdout(paths, features, "R1", 32, 1., budget=20)
        self.assertEqual(cross["q"], .5)
        for key, pred in expected["predictions"].items():
            if key.endswith("/direct"):
                self.assertEqual(other["predictions"][key], pred)

    def test_crossed_field_is_fresh_and_reversible(self):
        rng = np.random.default_rng(14)
        k, cross = native.affinity(rng.normal(size=(40, 2, 12)), rng.normal(size=(5, 2, 12)))[:2]
        _, bath = native.settle(k, dim=16, p=1., steps=30)
        z, gamma, edges = bath.Z_anchors.copy(), bath.gamma_self, cross.copy()
        a = insert_queries(cross, bath, 1.)
        b = insert_queries(cross, bath, .5)
        np.testing.assert_array_equal(a[0], native.insert(cross, bath))
        self.assertGreater(np.linalg.norm(a[1] - b[1]), 1e-7)
        self.assertEqual(bath.gamma_self, gamma)
        np.testing.assert_array_equal(z, bath.Z_anchors)
        np.testing.assert_array_equal(edges, cross)
        np.testing.assert_array_equal(a[1], insert_queries(cross, bath, 1.)[1])

    def test_dominant_mode_with_broad_residual(self):
        # One common direction and eight orthogonal signed contrasts.
        residual = np.vstack((np.eye(8), -np.eye(8)))
        z = np.c_[np.ones(16), residual] / np.sqrt(2.)
        g = geometry(np.eye(16), z)
        self.assertAlmostEqual(g["pr"], 1/(.25 + .25/8))
        self.assertAlmostEqual(g["centered_pr"], 8.)
        self.assertAlmostEqual(g["mean_share"], .5)
        self.assertAlmostEqual(g["leading_share"], .5)
        self.assertAlmostEqual(g["capital_half"], 16 * np.sqrt(g["pr"]))
        self.assertAlmostEqual(g["capital_one"], 16 * g["pr"])
        self.assertLessEqual(g["efficiency_half"], 1.)

    def test_zero_variance_and_signed_kernel(self):
        z = np.ones((40, 1))
        k = np.diag([1.] * 32 + [-1.] * 8)
        g = geometry(k, z)
        self.assertEqual((g["pr"], g["centered_pr"], g["centered_d95"]), (1., 0., 0))
        self.assertEqual((g["relaxed_pr"], g["retained16"], g["retained32"]), (32., .5, 1.))

    def test_rotation_invariance(self):
        rng = np.random.default_rng(51)
        z = rng.normal(size=(100, 16))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        a = geometry(np.eye(len(z)), z)
        b = geometry(np.eye(len(z)), z @ np.linalg.qr(rng.normal(size=(16, 16)))[0])
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1e-12)

    def test_joint_wins_and_vetoes(self):
        def cell(p):
            g = {f: dict(pr=3*p) for f in FAMILIES}
            def scores():
                return dict(loss=2.-p, families=dict.fromkeys(FAMILIES, 2.-p))
            targets = ("force", "energy")
            native = {t: dict(methods={"live/atlas": scores()}) for t in targets}
            return dict(p=p, geometry=g, medians=dict(pr=3*p), crossed_caps=0,
                        scores=dict(counts=dict(capped=0), endpoints=native),
                        crossed={t: scores() for t in targets})

        a, b = cell(.5), cell(1.)
        self.assertEqual(decision(contrast(a, b)), "PASS")
        b["crossed_caps"] = 1
        self.assertEqual(decision(contrast(a, b)), "HONEST NULL")
        b["crossed_caps"] = 0
        b["crossed"]["force"]["families"]["R1"] = 2.
        b["scores"]["endpoints"]["force"]["methods"]["live/atlas"]["families"]["R2"] = 2.
        diff = contrast(a, b)
        self.assertEqual(diff["force"]["joint_wins"], 3)
        self.assertEqual(decision(diff), "HONEST NULL")
        same = contrast(a, deepcopy(a))
        self.assertEqual(decision(same), "HONEST NULL")

    def test_no_cell_selection(self):
        grid = [dict(name=k, dim=d, p=p) for k, d, p in CELLS]
        with self.assertRaises(ValueError):
            summarize({}, grid[:-1])
