import unittest
import numpy as np
from .selection import neighbors, greedy, gains, optimize, objective


class Tests(unittest.TestCase):
    def test_duplicate_and_ties(self):
        x = np.array([[0.,0.],[0.,0.],[1.,0.],[0.,1.]])
        self.assertEqual(neighbors(x,2).tolist(),[[2,3],[2,3],[0,1],[0,1]])

    def test_pair_scatter(self):
        x = np.random.default_rng(7).normal(size=(20,7))
        q = np.linalg.qr(x[:4].T)[0]
        self.assertAlmostEqual(np.sum(((x[:,None]-x[None]) @ q)**2),
                               2*len(x)*np.sum(((x-x.mean(0))@q)**2),places=10)

    def test_update(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(15,9))
        d = x-x[neighbors(x,1).ravel()]
        d /= np.linalg.norm(d,axis=1,keepdims=True)
        cov = d.T @ d / len(d)
        def direct(ix):
            basis = np.linalg.qr(x[ix].T)[0]
            return np.sum((d@basis)**2)/len(d)
        ix = greedy(x,cov,4)
        for j in range(4):
            best = max(direct(list(ix[:j])+[k]) for k in range(len(x)) if k not in ix[:j])
            self.assertAlmostEqual(best,direct(ix[:j+1]))
        diff = gains(x,cov,ix)
        for i in range(len(x)):
            if i in ix:
                continue
            for j in range(len(ix)):
                alt = ix.copy()
                alt[j] = i
                self.assertAlmostEqual(diff[i,j],direct(alt)-direct(ix),places=11)
        end,log = optimize(x,cov,4)
        self.assertLessEqual(log["remaining"],1e-10)
        self.assertAlmostEqual(objective(x,cov,end),direct(end))
