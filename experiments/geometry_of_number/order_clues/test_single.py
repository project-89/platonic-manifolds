import unittest
import numpy as np
from scipy.optimize import linprog
from .single import sufficient


class Single(unittest.TestCase):
    def test_multiplier(self):
        b = np.array([[1,-2,0],[2,-1,0],[3,0,-2],[1,1,1],[1,-1,0]])
        h = np.array([[1,-1,0],[1,0,-1],[2,-1,-1],[2,0,-2]])
        np.testing.assert_array_equal(sufficient(h,b)[0],[True,False,False,False,True])
        rng = np.random.default_rng(8854)
        b = np.vstack([b,rng.integers(-4,5,(40,3))])
        for j,g in enumerate(b):
            if g.max()<=0:
                continue
            for i,target in enumerate(h):
                lp = linprog(target,A_ub=[-g],b_ub=[0],A_eq=[np.ones(3)],b_eq=[1])
                self.assertTrue(lp.success)
                self.assertEqual(sufficient(h,b)[i,j],lp.fun>=-1e-9)
