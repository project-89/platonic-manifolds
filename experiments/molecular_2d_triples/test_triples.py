import itertools
import unittest

import numpy as np

from experiments.molecular_2d_names.maps import controls
from .analysis import exact, load_panel, margins
from .maps import geometry, spelling
from .panel import grams


class Triples(unittest.TestCase):
    def test_group_control(self):
        for n in [3,21]:
            x = controls(n,3)
            self.assertTrue(np.all(x["shuffle"]!=np.arange(768)))
            d = x["donor"].ravel()
            np.testing.assert_array_equal(np.sort(d),np.arange(3*n))
            self.assertTrue(np.all(d//3!=np.arange(3*n)//3))

    def test_inventory(self):
        p = load_panel()
        for i,t in enumerate(p["triples"]):
            self.assertEqual(t["ids"],list(range(i*3,i*3+3)))
            d,c,f = (p["rows"][k] for k in t["ids"])
            self.assertEqual({x["label"] for x in (d,c,f)},{t["label"]})
            for key in ["stems","lengths"]:
                self.assertEqual(c[key],f[key])
            self.assertLessEqual(abs(t["close"]-t["far"]),.05)
            if d["i3_pair"] is not None:
                self.assertNotIn(d["i3_pair"],(c["i3_pair"],f["i3_pair"]))
            g = grams(d["subject"])
            self.assertTrue(g & grams(c["subject"]))
            self.assertFalse(g & grams(f["subject"]))

    def test_signs(self):
        for d in [np.array([0.,0.]),np.array([.4,-.1,0.,.2]),np.array([.1,.1,.2,-.2,-.2])]:
            ticks = np.rint(d*1e10).astype(int)
            events = [abs(ticks@sign)>=abs(ticks.sum()) for sign in itertools.product([-1,1],repeat=len(d))]
            self.assertEqual(exact(d),np.mean(events))

    def test_fixed_and_paired(self):
        scores = np.arange(27,dtype=float).reshape(3,3,3)
        scores[:,0,0] += 13
        m,p = margins(scores)
        np.testing.assert_array_equal(m[:,1]-m[:,0],scores[:,0,1]-scores[:,0,2])
        np.testing.assert_array_equal(p,np.full((3,2),13.))
        scores[:,1:,1:] += 1
        np.testing.assert_array_equal(margins(scores)[0],m)
        np.testing.assert_array_equal(margins(scores)[1],p+1)

    def test_spelling(self):
        x = ["Alpha","Omega"]
        a,b = [spelling(x+[s],2) for s in ("Alpha","Zoom")]
        np.testing.assert_array_equal(a[:2],b[:2])
        np.testing.assert_array_equal(a[2],a[0])

    def test_state(self):
        native = np.eye(3).reshape(1,3,1,3)
        data = geometry(dict(native=native,shared=native*0),np.zeros(3))
        np.testing.assert_allclose(data["cosines"],[[[1.,1.]],[[0.,0.]]])
        np.testing.assert_array_equal(data["scores"][0,0],np.eye(3))
