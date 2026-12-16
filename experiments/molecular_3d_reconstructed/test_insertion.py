"""M3D-08. All tests use synthetic placements or analytic examples."""

from dataclasses import replace
import unittest

import numpy as np

from . import native_atlas as native
from .dimension_atlas import insert_queries
from .insertion_summary import credit, decision, floors, loss, split
from .insertion_trace import TEST, TRAIN, blocks, indices, matched, placement, restore, trajectory


class InsertionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.labels = rng.normal(size=(28, 2))
        cls.query, cls.ref = rng.normal(size=(4, 2, 12)), rng.normal(size=(28, 2, 12))
        cls.k, cls.e, _, cls.s = native.affinity(cls.ref, cls.query)
        _, cls.bath = native.settle(cls.k, dim=16, steps=12, p=1., seed=251)
        cls.field = restore(cls.k, cls.bath.Z_anchors.tolist(), 1.)

    def test_exact_field(self):
        for p in (.5, 1.):
            _, bath = native.settle(self.k, dim=16, steps=12, p=p, seed=42)
            field = restore(self.k, bath.Z_anchors.tolist(), p)
            self.assertEqual(field.gamma_self, bath.gamma_self)
            self.assertEqual(field.I_phi, bath.I_phi)
            np.testing.assert_array_equal(field.C_cov, bath.C_cov)
            with self.assertRaises(ValueError):
                field.Z_anchors[0, 0] = 0.

    def test_archived_solver_equivalence(self):
        lo = replace(self.field, gamma_self=self.field.gamma_self / 2)
        ref, edges = self.bath.Z_anchors.copy(), self.e.copy()
        arm = trajectory(self.e, lo, self.field, self.labels, np.arange(28)[::-1])
        first, final, motion = insert_queries(self.e, self.bath, .5)
        self.assertEqual(arm["motion"], motion)
        np.testing.assert_array_equal(first, arm["stages"][0]["trace"][-1])
        np.testing.assert_array_equal(final, arm["stages"][-1]["trace"][-1])
        last = np.array(arm["stages"][-1]["edges"])
        np.testing.assert_array_equal(native.insert(last, self.bath), arm["controls"]["opposite"]["state"])
        np.testing.assert_array_equal(edges, self.e)
        np.testing.assert_array_equal(ref, self.field.Z_anchors)

    def test_isolation_and_local_descent(self):
        first, _ = placement(self.e, self.field, self.labels)
        changed = self.e.copy()
        changed[0] *= 3
        other, _ = placement(changed, self.field, -self.labels)
        np.testing.assert_array_equal(np.array(first["trace"])[:, 1:], np.array(other["trace"])[:, 1:])
        self.assertEqual(first["weights"][1:], other["weights"][1:])
        self.assertLess(np.max(np.diff(first["cost"], axis=0)), 1e-12)
        self.assertTrue(np.all(np.array(first["cost"][0]) > first["cost"][-1]))
        # Counterexample to capability from descent. Choose initial votes as the targets.
        from .readout import continuous_weights
        w = continuous_weights(np.array(first["trace"][0]) @ self.field.Z_anchors.T)[0]
        self.assertGreater(np.linalg.norm(w @ self.labels - first["pred"]), 0)

    def test_matched_gains(self):
        final = self.e * np.linspace(.7, 1.2, 28)
        scale, moved = matched(final, self.e, np.arange(28)[::-1])
        for v in (scale, moved):
            np.testing.assert_allclose(v.mean(1), final.mean(1), atol=1e-15)
        self.assertFalse(np.allclose(moved, scale))
        np.testing.assert_allclose(matched(final, self.e, np.arange(28))[1], final)

    def test_channel_matching(self):
        a = blocks(self.ref, self.query, self.s)
        b = blocks(self.ref[:, ::-1], self.query, self.s)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1e-14)
        self.assertEqual(indices(TEST)[37:39], [["R3", 19, -1], ["R6", 1, 1]])
        self.assertEqual(len(indices(TRAIN)), 164)
        self.assertFalse(set(TEST) & set(TRAIN))

    def test_floor_and_attribution(self):
        y = np.array([[1., 2], [-1., -2], [3., 4], [-1., 0]])
        f = floors(y)
        np.testing.assert_array_equal(f, [[1, 4], [4, 4]])
        scores = loss(np.zeros_like(y), y, f)
        np.testing.assert_allclose(scores[0], [[1, 1], [1.25, 2]])
        np.testing.assert_allclose(scores[2], 1)
        a, b = np.eye(2), np.eye(2)[::-1]
        delta = credit(a, b, y[:2], y[:2], f[0])
        np.testing.assert_allclose(delta.sum(1), 4)
        parts = split(scores, 5*scores, 2*scores, 3*scores)
        self.assertEqual(parts["placement"]["force"]["loss"]["family"], 1.5*1.125)
        self.assertEqual(parts["history"]["force"]["loss"]["family"], 2.5*1.125)

    def test_primary_requires_both_paths(self):
        a = np.ones(2)
        self.assertEqual(decision(a, 1.5*a, 0), "PASS")
        for early, final, caps in [(a, 2*a, 0), (a, a, 1), (a, -a, 0),
                                   (np.array([3., -.2]), a, 0), (a, np.array([-.1, 2.]), 0)]:
            self.assertEqual(decision(early, final, caps), "HONEST NULL")
