"""Small numerical checks without accessing any model states."""
from itertools import permutations, product
import unittest
import numpy as np

from experiments.molecular_2d_zeronn.study import association, centered_gram, indices, permute
from experiments.molecular_2d_zeronn.residual import blocks, decompose
from experiments.molecular_2d_zeronn.views import pooled, unit
from experiments.molecular_2d_alignment.align import frame, project, rotate


class TestDirect(unittest.TestCase):
    def test_hollow_cka_conditional_average(self):
        rng = np.random.default_rng(32)
        x, y = rng.normal(size=(6, 5)), rng.normal(size=(6, 9))
        cls = np.array([0, 0, 1, 1, 1, 2])
        a, b = centered_gram(x), centered_gram(y)
        np.testing.assert_allclose(a.sum(1), 0., atol=1e-14)
        np.testing.assert_allclose(a.diagonal(), 0.)
        rotations = [permutations(np.flatnonzero(cls == c)) for c in range(3)]
        vals = []
        for blocks in product(*rotations):
            p = np.concatenate(blocks)
            vals.append(np.sum(a * b[np.ix_(p, p)]))
        stats = association(x, y, cls)
        self.assertAlmostEqual(stats["same_class"], np.mean(vals))
        self.assertAlmostEqual(association(x, x, cls)["cka"], 1.)

    def test_partition_control(self):
        rng = np.random.default_rng(57)
        labels = np.array([0, 0, 0, 1, 1, 2])
        x, l = [centered_gram(rng.normal(size=(6, 7))) for _ in range(2)]
        c = blocks(x, labels)
        np.testing.assert_allclose(blocks(c, labels), c, atol=1e-14)
        self.assertAlmostEqual(np.vdot(x - c, c), 0.)
        for y in (l, x):
            d = decompose(x, y, l, labels)
            self.assertAlmostEqual(d["cka"], d["same_class"] + d["shared"] + d["residual"])
            self.assertAlmostEqual(d["same_class"], np.vdot(c, y))
        self.assertAlmostEqual(decompose(x, l, l, labels)["residual"], 0.)

    def test_shuffles_and_text_filter(self):
        cls = np.array([0, 1, 0, 1, 0, 0, 2])
        np.testing.assert_array_equal(cls[permute(cls, 2, True)], cls)
        ii, (i, j) = indices(np.arange(7), cls, np.arange(7), np.array([0,1,0,-1,3,-1,3]), "mech")
        self.assertEqual(list(zip(ii[i], ii[j])), [(0, 4), (2, 4)])

    def test_no_query_coupling(self):
        rng = np.random.default_rng(11)
        a, b = rng.normal(size=(70, 10)), rng.normal(size=(70, 18))
        x, q = frame(project(a[:50], a[50:]), 10)
        c, _ = frame(project(b[:50], b[50:]), 10)
        other, probe = frame(project(a[:50], a[50:51]), 10)
        np.testing.assert_allclose(q[:1] @ rotate(x, c), probe @ rotate(other, c), atol=1e-12)

    def test_frequencies_and_phrase_weights(self):
        w = np.eye(3)
        z = pooled([[[0, 1], [2]], [], [[1, 0, 0]]], w, np.array([1e-4, 3e-4, 1e-4]))
        expected = unit(np.array([[2 / np.sqrt(5), 1 / np.sqrt(5), 1], [0,0,0], [4,1,0]]))
        np.testing.assert_allclose(z, expected)


if __name__ == "__main__":
    unittest.main()
