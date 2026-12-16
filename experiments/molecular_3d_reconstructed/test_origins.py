"""Synthetic M3D-09 checks. No target or map archive is opened."""

from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from . import native_atlas as native
from .insertion_trace import restore, trajectory
from .origins_probe import ALL, BLOCKS, SEEDS, adapt, descriptors
from .origins_summary import attribution, decide, equal_size, panel
from .origins_work import mechanics


class OriginChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(613)
        cls.ref = rng.normal(size=(24, 2, 12))
        cls.x = rng.normal(size=(6, 2, 12))
        cls.labels = rng.normal(size=(24, 2))
        kernel, cls.e, cls.raw, cls.scale = native.affinity(cls.ref, cls.x)
        _, bath = native.settle(kernel, dim=16, steps=25, p=.5, seed=18)
        cls.field = restore(kernel, bath.Z_anchors, .5)
        cls.arm = trajectory(cls.e, cls.field, replace(cls.field, gamma_self=2*cls.field.gamma_self),
                             cls.labels, rng.permutation(24))

    def test_full_and_empty(self):
        sub = descriptors(self.ref, self.x, self.scale)
        raw, edges = sub(ALL)
        np.testing.assert_array_equal(raw, self.raw)
        np.testing.assert_array_equal(edges, self.e)
        a, b = sub(())
        np.testing.assert_array_equal(a, 1.)
        np.testing.assert_array_equal(b[1:], np.tile(b[0], (5, 1)))
        self.assertGreater(np.ptp(b[0]), 0)
        self.assertEqual(sorted(sum(BLOCKS.values(), ())), list(ALL))

    def test_common_channel_assignment(self):
        refs, x = np.zeros((2, 2, 12)), np.zeros((1, 2, 12))
        refs[:, 1, :2], x[0, 0, 1], x[0, 1, 0] = 1, 1, 1
        sub = descriptors(refs, x, np.ones(12))
        self.assertEqual(sub([0])[0][0, 0], 1.)
        self.assertEqual(sub([1])[0][0, 0], 1.)
        self.assertAlmostEqual(sub([0, 1])[0][0, 0], 1/(1+2/24))

    def test_masked_inputs_and_strength(self):
        v = self.x.copy()
        v[..., 11] += 1000.
        a = descriptors(self.ref, v, self.scale)(ALL[:-1], self.e)[1]
        b = descriptors(self.ref, self.x, self.scale)(ALL[:-1], self.e)[1]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(b.sum(1), self.e.sum(1), atol=1e-14)
        self.assertGreater(np.linalg.norm(b-self.e), 0)

    def test_actual_restarts_and_work(self):
        z, gamma = self.field.Z_anchors, self.field.gamma_self
        stages = self.arm["stages"]
        work = mechanics(stages, z, gamma)
        self.assertLess(np.max(work["initial_tangent"]), 1e-12)
        self.assertLess(np.max(work["attraction"]), 0.)
        self.assertGreater(np.min(work["drop"]), 0.)
        np.testing.assert_allclose(np.array(work["attraction"]) + work["crowding"], work["drop"])
        self.assertGreater(np.min(work["reset"][1:]), 0.)
        broken = deepcopy(stages)
        broken[1]["cost"][2][0] += .1
        with self.assertRaises(ValueError):
            mechanics(broken, z, gamma)

    def test_native_and_pure_attraction(self):
        real = adapt(self.e, self.field, self.labels, save=True)
        first, last = self.arm["stages"][0], self.arm["stages"][-1]
        self.assertEqual(real["fixed"]["pred"], first["pred"])
        self.assertEqual(real["live"]["state"], last["trace"][-1])
        pure = adapt(self.e, self.field, self.labels, save=True, pull_only=True)
        unit = (self.e @ self.field.Z_anchors)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        np.testing.assert_allclose(unit, first["trace"][0], atol=1e-14)
        self.assertGreater(np.linalg.norm(unit - pure["live"]["state"]), 0.)

    def test_shapley_synergy(self):
        values = np.array([[3 + (i & 1) + 6 * (i & 3 == 3), (i >> 2) & 1] for i in range(64)])
        got = attribution(values)
        np.testing.assert_allclose(got["geometry"], [4, 0])
        np.testing.assert_allclose(got["electronics"], [3, 0])
        np.testing.assert_allclose(got["approach"], [0, 1])
        np.testing.assert_allclose(got["carried"], [0, 0])

    def test_equal_size_removes_gain(self):
        x = self.labels
        v = x.reshape(2, -1, 2) * np.array([[[2., .3]], [[.1, 5.]]])
        np.testing.assert_allclose(equal_size(v.reshape(x.shape), x), x, atol=1e-14)
        np.testing.assert_allclose(equal_size(-v.reshape(x.shape), x), -x, atol=1e-14)
        with self.assertRaises(ValueError):
            equal_size(np.zeros_like(x), x)

    def test_consistency_is_per_path(self):
        native_score = np.ones((2, 2))
        fixed = native_score + 1
        alt = np.repeat(fixed[None], len(SEEDS), axis=0)
        alt[:8, 0, 0] = 1
        self.assertEqual(decide(native_score, fixed, alt, 0), "PASS")
        self.assertEqual(decide(native_score, fixed, alt, 1), "HONEST NULL")
        self.assertEqual(decide(native_score, native_score, alt, 0), "HONEST NULL")
        alt[8, 0, 0] = 1
        self.assertEqual(panel(native_score, fixed, alt)["wins"]["force"]["R3"], 23)
        self.assertEqual(decide(native_score, fixed, alt, 0), "HONEST NULL")
