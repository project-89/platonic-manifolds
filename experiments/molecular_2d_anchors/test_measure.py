import unittest
import numpy as np
from .measure import Refit, cosine, unit
from .projection import polar


class TestSubset(unittest.TestCase):
    def test_subset_vs_explicit_svd(self):
        rng = np.random.default_rng(71)
        a, b = rng.normal(size=(2, 50, 85))
        queries = rng.normal(size=(2, 21, 85))
        for n in (2, 3, 18):
            ix = rng.permutation(len(a))[:n]
            for native in (True,False):
                features, check = [], []
                for r,q,full in zip([a,b], queries, [False,native]):
                    features.append(Refit(r,q,full).chart(ix))
                    mu = r[ix].mean(0)
                    x = r[ix] - mu
                    axes = np.linalg.svd(x, full_matrices=False)[2][:n-1].T
                    z = unit(q-mu) @ axes if full else unit((q-mu) @ axes)
                    check.append((unit(x @ axes),z))

                def score(pair):
                    (x,q),(y,t) = pair
                    return cosine(polar(x,y,q)[0], t)
                np.testing.assert_allclose(score(features), score(check), atol=1e-10)
