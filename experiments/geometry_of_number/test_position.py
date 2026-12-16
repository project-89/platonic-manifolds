import unittest
import numpy as np

from .position import grid,limits,equal_length


class PositionTests(unittest.TestCase):
    def test_triples(self):
        gap,side,cat,a,b,c = grid().T
        np.testing.assert_array_equal(b-a,gap*side)
        np.testing.assert_array_equal(c-a,-2*gap*side)
        np.testing.assert_array_equal(cat,1*(a//100!=b//100)+2*(a//100!=c//100))
        self.assertEqual(len(a),sum(2*(900-3*g) for g in range(1,34)))

    def test_missing_support(self):
        x = np.array([[1,1,0,122,123,120],[1,1,1,199,200,197]])
        a = np.ones(900)
        m = np.array([1.,-1.])
        self.assertEqual(equal_length(x,a,m)["means"],[1.,0.])
        a[100]=2
        self.assertIsNone(equal_length(x,a,m)["means"])

    def test_bound(self):
        s = limits([0,0,2,2,2])
        self.assertEqual(s["identity_ceiling"],.4)
        self.assertEqual(s["mae_floor"],.6)
        self.assertEqual(s["worst_floor"],1.)
        self.assertEqual(limits([0,1])["ambiguous"],0)

    def test_permutation_intervention(self):
        from .order import variants,gram
        x = np.zeros((2,4,3))
        x[0,:3] = np.eye(3)
        x[1,:3] = np.eye(3)[::-1]
        pooled,ordered,*controls = variants(x,[3,3])
        np.testing.assert_allclose(gram(pooled),1.)
        self.assertAlmostEqual(gram(ordered)[0,1],1/3)
        for a in controls:
            np.testing.assert_array_equal(a.sum(1),x.sum(1))
            np.testing.assert_array_equal(a[:,3],0.)
