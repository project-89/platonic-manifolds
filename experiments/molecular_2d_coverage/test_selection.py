import unittest
import numpy as np

from .selection import exchange_gains, improve, nearest_path, span_path, tanimoto, volume_path


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(891717).normal(size=(18,9))
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)

    def energy(self, ix):
        basis = np.linalg.qr(self.x[ix].T)[0]
        return np.sum((self.x @ basis)**2)/len(self.x)

    def test_paths(self):
        x = self.x
        sim = x @ x.T
        for path, objective in (
                (span_path(x,6), self.energy),
                (nearest_path(sim,6), lambda ix: sim[:,ix].max(1).mean()),
                (volume_path(x,6), lambda ix: np.linalg.slogdet(np.eye(9)+x[ix].T @ x[ix])[1])):
            prefix = []
            for j in path:
                best = max(objective(prefix+[i]) for i in range(len(x)) if i not in prefix)
                self.assertAlmostEqual(objective(prefix+[j]), best, places=12)
                prefix.append(j)

    def test_gains(self):
        ix = np.arange(5)
        gains = exchange_gains(self.x,ix)
        for i in range(5,len(self.x)):
            for j in range(5):
                swap = ix.copy()
                swap[j] = i
                self.assertAlmostEqual(gains[i,j], self.energy(swap)-self.energy(ix), places=11)
        final, history = improve(self.x, ix)
        self.assertAlmostEqual(self.energy(final)-self.energy(ix), sum(s[2] for s in history["swaps"]))
        self.assertLessEqual(exchange_gains(self.x,final).max(), 1e-10)

    def test_rank_and_bits(self):
        with self.assertRaises(ValueError):
            span_path(np.ones((3,2)), 2)
        a = np.array([[0,1,1],[1,1,0]], float)
        np.testing.assert_allclose(tanimoto(a, a*0.5), [[1,1/3],[1/3,1]])
