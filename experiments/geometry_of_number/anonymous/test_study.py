import unittest

import numpy as np

from .study import world,validate,solve,complete,shuffle


class Anonymous(unittest.TestCase):
    def test_small_box(self):
        codes,rows = world(73,2,2)
        validate(codes,rows)
        z,_ = solve(len(codes),rows)
        self.assertEqual(z.shape,(8,2))
        np.testing.assert_allclose(z@(z.T@codes),codes,atol=1e-12)
        answer,count = complete(z,rows[:,:2])
        np.testing.assert_array_equal(count,1)
        np.testing.assert_array_equal(answer,rows[:,2])

    def test_held_associativity(self):
        # IDs a,b,ab,aa,aab. Withhold (a,ab) and use (aa,b).
        rows = np.array([[0,1,2],[0,0,3],[1,3,4]])
        query = np.array([[0,2],[1,1]])
        z,_ = solve(5,rows)
        answer,count = complete(z,query)
        np.testing.assert_array_equal(answer,[4,-1])
        np.testing.assert_array_equal(count,[1,0])
        z,_ = solve(5,rows[:2])
        self.assertEqual(complete(z,query)[0][0],-1)

    def test_collapse_abstains(self):
        answers,count = complete(np.empty((5,0)),np.array([[2,3]]))
        self.assertEqual(answers[0],-1)
        self.assertEqual(count[0],5)

    def test_control(self):
        _,rows = world(12,3,2)
        bad = shuffle(rows,np.random.default_rng(14))
        np.testing.assert_array_equal(rows[:,:2],bad[:,:2])
        np.testing.assert_array_equal(np.sort(rows[:,2]),np.sort(bad[:,2]))
        self.assertTrue((bad[:,2,None]!=rows).all())

    def test_renaming(self):
        codes,rows = world(29,2,3)
        p = np.random.default_rng(5).permutation(len(codes))
        z,_ = solve(len(p),rows[3:])
        other,_ = solve(len(p),p[rows[3:]])
        np.testing.assert_allclose((other@other.T)[np.ix_(p,p)],z@z.T,atol=1e-12)

if __name__=="__main__":
    unittest.main()
