"""Score invariants, including repeated stems and rank-one ties."""
import unittest

import numpy as np

from .report import cluster_weights, credited, evaluate, ties


class TestReport(unittest.TestCase):
    def test_ties(self):
        score = np.ones((2, 3, 3))
        score[1] = np.eye(3)
        np.testing.assert_array_equal(ties(score, 1e-10), [1,0])
        np.testing.assert_allclose(credited(score), [1/3,1])

    def test_cluster_draws(self):
        weights = cluster_weights(["x","x","y"])
        np.testing.assert_array_equal(weights[:,0],weights[:,1])
        np.testing.assert_allclose(weights.sum(1),1)
        self.assertTrue(np.any(weights[:,0] == 0))
        self.assertTrue(np.any(weights[:,2] == 0))

    def test_paired_decoder(self):
        paths = np.asarray([[0.,1.,0.],[1.,1.,1.]])
        data = dict(live=paths, first_path=paths[:1], shuffle=paths[:1])
        result = evaluate(data, cluster_weights(["x","x","y"]), np.arange(3), paths[0])
        self.assertAlmostEqual(result["live"],2/3)
        self.assertAlmostEqual(result["vs_full"]["mean"],1/3)
        self.assertAlmostEqual(result["vs_shuffle"]["mean"],0)


if __name__ == "__main__":
    unittest.main()
