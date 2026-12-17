"""Small permutations and hand-checked denominators. No fresh seed selection."""
import unittest
import numpy as np

from . import study as s
from ..role_blind.study import incidence
from ..compatibility import world


class Checks(unittest.TestCase):
    def test_both_names(self):
        link = incidence(7, world.strata(3)["ordinary"]-1)
        perm = np.arange(7)
        perm[[0,3]] = [3,0]
        other = s.rename(link, perm)
        self.assertEqual(other[3,1], 2)
        np.testing.assert_array_equal(s.rename(other, perm), link)

    def test_conflict_gate(self):
        self.assertEqual(s.select([0,2]),0)
        self.assertEqual(s.select([2,0]),1)
        self.assertEqual(s.select([0,0]),-1)
        self.assertEqual(s.select([1,2]),-1)

    def test_top(self):
        np.testing.assert_array_equal(s.top(np.array([10,12,11,8,7,6,4,5,2,1,2])),
                                      [4,2,2,1,8,10])

    def test_no_pooled_rescue(self):
        def row(hits):
            item = dict(total=100, first=dict(both=hits), second=dict(both=20),
                        selected=dict(both=hits,action=hits))
            return dict(choice=0,change=dict(A=item,B=item))
        rows = [row(100)]*6
        self.assertEqual(s.aggregate(rows)["arbitrary"],720)
        self.assertTrue(s.aggregate(rows)["passed"])
        self.assertFalse(s.aggregate(rows[:-1]+[row(94)])["passed"])
        self.assertIsNone(s.aggregate(rows[:-1])["passed"])
