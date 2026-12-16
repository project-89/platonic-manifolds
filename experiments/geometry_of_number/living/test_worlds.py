"""Development fixtures only. No R-H1 study seeds or held-out panels."""
import unittest

import numpy as np

from .worlds import incidence, make_world, projector, role_distances


class Worlds(unittest.TestCase):
    def test_boundary_votes(self):
        world = make_world((2, 2, 2), 43, 32, 12)
        train = world["train"]
        counts = np.column_stack([np.bincount(train[:, :2].ravel(), minlength=26),
                                  np.bincount(train[:, 2], minlength=26)])
        features = np.log1p(counts)
        # Rows 18 and 24 are tied at log(2) despite unequal rounded distances.
        equal = [1, 5, 7, 12, 18, 24, 26, 29]
        target = features[train[equal, 2]].mean(axis=0)
        scores = role_distances(26, train, world["test"][5:6, :2])
        np.testing.assert_allclose(scores[0], np.linalg.norm(features-target, axis=1))

    def test_full_small_box(self):
        # 6^3 ordered sums including the unit. Remove 2*27-1 unit rows,
        # then add the 7 supported nonunit squares before dividing by 2.
        world = make_world((2, 2, 2), 19, 70, 15)
        for name, data in world.items():
            self.assertEqual(data.dtype, np.int64)
            np.testing.assert_array_equal(data, make_world((2, 2, 2), 19, 70, 15)[name])
        key, train, test = world["key"], world["train"], world["test"]
        self.assertEqual(key.shape, (26, 3))
        self.assertTrue(key.any(axis=1).all())
        self.assertEqual(len(np.unique(key, axis=0)), 26)
        a, b, c = np.vstack((train, test)).T
        self.assertTrue((a <= b).all())
        self.assertEqual((a == b).sum(), 7)
        self.assertEqual(len(set(zip(a, b))), 85)
        np.testing.assert_array_equal(key[a] + key[b], key[c])
        self.assertIsNone(train.base)
        self.assertIsNone(test.base)

    def test_controls_and_nested_prefixes(self):
        small = make_world((1, 2, 3), 71, 20, 9)
        large = make_world((1, 2, 3), 71, 45, 9)
        for name in ("key", "test"):
            np.testing.assert_array_equal(small[name], large[name])
        np.testing.assert_array_equal(small["train"], large["train"][:20])
        for world in (small, large):
            train, control = world["train"], world["shuffled"]
            np.testing.assert_array_equal(train[:, :2], control[:, :2])
            np.testing.assert_array_equal(np.sort(train[:, 2]), np.sort(control[:, 2]))
            self.assertTrue((train != control[:, 2, None]).all())

    def test_infeasible(self):
        with self.assertRaisesRegex(ValueError, "Too few"):
            make_world((2, 2, 2), 19, 71, 15)
        with self.assertRaises(ValueError):  # impossible to shuffle just one label
            make_world((2, 2), 71, 1, 2)

    def test_repeat_and_cancel(self):
        B = incidence(3, [[0, 0, 1], [0, 1, 2], [0, 1, 0], [2, 2, 2]])
        np.testing.assert_array_equal(B, [[2, -1, 0], [1, 1, -1], [0, 1, 0], [0, 0, 1]])
        P, nullity, gap = projector(B[:2])
        self.assertEqual(nullity, 1)
        np.testing.assert_allclose(P, np.outer([1, 2, 3], [1, 2, 3]) / 14, atol=1e-14)
        self.assertAlmostEqual(gap, 4 - np.sqrt(2))
        full, dim, _ = projector(B)
        self.assertEqual(dim, 0)
        np.testing.assert_array_equal(full, np.zeros((3, 3)))

    def test_zero_and_unresolved(self):
        P, dim, gap = projector(np.zeros((1, 3)))
        np.testing.assert_array_equal(P, np.eye(3))
        self.assertEqual((dim, gap), (3, 0.0))
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            projector(np.array([[1e-8]]))

    def test_role_boundary_ties(self):
        # Six tied neighbors, the last with different output frequency.
        train = np.array([[0, 0, 3], [1, 1, 3], [2, 2, 3],
                          [0, 1, 3], [0, 2, 3], [1, 2, 4]])
        distances = role_distances(5, train, np.array([[0, 1]]))
        mean = (5 * np.log(6) + np.log(2)) / 6
        expected = [np.hypot(np.log(5), mean)] * 3 + [np.log(6) - mean, mean - np.log(2)]
        np.testing.assert_allclose(distances[0], expected, atol=1e-14)
        with self.assertRaises(ValueError):
            role_distances(5, train, train)

    def test_rename(self):
        world = make_world((2, 2, 2), 43, 32, 12)
        train, pairs = world["train"], world["test"][:, :2]
        n = len(world["key"])
        perm = np.random.default_rng(50).permutation(n)
        P, dim, gap = projector(incidence(n, train))
        Q, dim2, gap2 = projector(incidence(n, perm[train]))
        self.assertEqual(dim, dim2)
        self.assertAlmostEqual(gap, gap2)
        np.testing.assert_allclose(P, Q[np.ix_(perm, perm)], atol=1e-13)
        d = role_distances(n, train, pairs)
        other = role_distances(n, perm[train], perm[pairs[:, ::-1]])
        np.testing.assert_allclose(d, other[:, perm], atol=1e-14)


if __name__ == "__main__":
    unittest.main()
