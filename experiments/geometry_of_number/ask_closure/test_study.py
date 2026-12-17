"""Hand-built examples only. No R-X3b masks."""
import unittest
import numpy as np

from ..role_blind.study import incidence
from . import study as s


class Checks(unittest.TestCase):
    def test_chain(self):
        view = dict(marks=np.array([[1],[0],[-1],[1],[-1]],dtype=np.int8),
                    lookup=incidence(5,np.array([[0,1,2],[2,3,4]])), conflicts=np.array([0]))
        out = s.closure(view)
        self.assertFalse(out["conflict"])
        np.testing.assert_array_equal(out["history"][:,:,0],[[1,0,-1,1,-1],[1,0,1,1,-1],[1,0,1,1,0]])
        view["marks"][4,0]=1
        self.assertTrue(s.closure(view)["conflict"])

    def test_no_amendment_by_guess(self):
        view = dict(marks=np.array([[1],[-1],[-1]],dtype=np.int8),
                    lookup=incidence(3,np.array([[0,1,2]])), conflicts=np.array([0]))
        out = s.closure(view)
        self.assertFalse(out["conflict"])
        np.testing.assert_array_equal(out["history"],[view["marks"]])

    def test_deviations(self):
        g = np.array([[[1,1,0,0]]*5 + [[1,1,1,1]]]*2, dtype=bool)
        plan = dict(graph=g, popularity=np.zeros((2,6)))
        fake = dict(profiles=np.array([[[0,2,2,2,2,5],[2,2,2,4,2,5]]]*3))
        np.testing.assert_array_equal(s.tails(plan,fake),[[1,0,0,0,0,0],[0,0,0,1,0,0]])

        np.testing.assert_array_equal(s.tails(plan,fake,quiet=True),
                                      [[1,0,0,0,0,0],[1,1,1,0,1,0]])

    def test_reversed_reply(self):
        old = dict(replies=np.array([[[1,1,0,0],[1,0,1,0]]]))
        new = s.flip_reply(old,dict(sources=np.array([0,0]),flip=np.array([0,1])))
        np.testing.assert_array_equal(new["replies"],[[[0,0,1,1],[1,0,1,0]],[[1,1,0,0],[0,1,0,1]]])
        self.assertEqual(old["replies"][0,0,0],1)
