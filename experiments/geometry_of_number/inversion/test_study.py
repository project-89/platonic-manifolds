"""Construction and preregistered predictions only for new tables."""
import unittest
import numpy as np

from ..universes import tables
from . import study as s


class TestInversion(unittest.TestCase):
    def test_structures(self):
        for name, expected in zip(s.CASES, ([114,0,0,96], [114,0,0,96],
                                           [42,0,0,378], [546,96,96,192])):
            t, ids = s.structure(name)
            info = tables.summarize(dict(ids=ids,xor=t))["xor"]
            self.assertTrue(info["latin"] and info["commutative"])
            self.assertEqual(info["identity"],ids[0])
            self.assertTrue(np.all(np.diag(t)==ids[0]))
            a,b,f,l,r,kind,choice = s.forecast(t,ids[0]).T
            np.testing.assert_array_equal(t[a,l],b)
            np.testing.assert_array_equal(t[b,r],a)
            np.testing.assert_array_equal(np.bincount(kind,minlength=4),expected)

    def test_twins(self):
        p, ids = s.structure("left")
        q, _ = s.structure("right")
        a,b = np.ix_(ids[4:8],ids[8:])
        self.assertTrue(np.all(p[a,b]!=q[a,b]))
        np.testing.assert_array_equal(p[a,q[a,b]], np.broadcast_to(b,(4,8)))
        for who in ids[4:8]:
            np.testing.assert_array_equal(p==who,q==who)

    def test_old_case(self):
        w = tables.assessment(8,31)
        result = s.score(s.assay(w["two"],w["ids"],31))
        self.assertTrue(all(result["criteria"].values()))
        self.assertEqual(result["observed"]["reset"]["selected_inverse_only"],8)
        self.assertEqual(result["observed"]["edited"]["ties"],16)
