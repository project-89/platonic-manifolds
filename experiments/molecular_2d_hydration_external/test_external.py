import unittest

import numpy as np

from . import measure as m, report
from .panel import group, panel


class External(unittest.TestCase):
    def test_selection(self):
        rows = panel()
        self.assertEqual(len(rows),234)
        self.assertEqual(sum(r["strict"] for r in rows),73)
        for key,n in (("strict",68),("coarse",71),("source",73)):
            _,_,cells = m.sample(rows,key)
            self.assertEqual(sum(map(len,m.distance.blocks(cells))),n)
        with self.assertRaises(ValueError):
            group([dict(source="ufz_2")],set())

    def test_direct_map(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(30,9))
        pair = m.fit.normalized(x[::2]-x[1::2])
        bands = np.array([[j%5,(j+1)%5] for j in range(15)])
        text = rng.normal(size=(8,5,12))
        swaps = np.vstack([np.ones(15),rng.choice([-1,1],size=15)])
        d,routes = m.directions(x,text,bands,swaps)
        q = rng.normal(size=(4,9))
        for k,flips in enumerate(swaps):
            direct = []
            for t in text[:4]:
                u,s,vh = np.linalg.svd((flips[:,None]*pair).T@m.fit.contrast(t,bands),full_matrices=False)
                pred = q@u[:,s>1e-10]@vh[s>1e-10]
                direct.extend([pred@((v[3]-v[0])/np.linalg.norm(v[3]-v[0])) for v in text[4:]])
            np.testing.assert_allclose(q@d[k],np.mean(direct,0),atol=1e-12)
            if k==0:
                np.testing.assert_allclose(q@routes,np.array(direct).T,atol=1e-12)
        ordinal = np.tile(np.arange(5.),(8,1))[:,:,None]
        actual,_ = m.directions(x,ordinal,bands,swaps)
        expected = (swaps*np.sign(bands[:,0]-bands[:,1]))@pair
        np.testing.assert_allclose(actual,m.fit.normalized(expected),atol=1e-12)

    def test_ranking_and_shuffles(self):
        cells = np.repeat([1,2,3],[5,3,7])
        values = np.arange(len(cells),dtype=float)**2
        values[0] = values[1]
        orders = m.distance.permute(cells,np.random.default_rng(7))
        groups = m.distance.blocks(cells)
        # An exact monotonic order, its reverse, and a predictor tying all rows.
        scores = np.tile(values,(len(m.ARMS),1))
        scores[1] *= -1
        scores[2] = 0
        z = m.evaluate(groups,orders,[m.distance.scalar(values)]*len(m.GEOM),values,
                       np.column_stack([values,values]),scores,values[orders])
        np.testing.assert_allclose(z["credit"][:,0],z["ref_credit"])
        np.testing.assert_allclose(z["credit"][:,0]+z["credit"][:,1],1.)
        np.testing.assert_allclose(z["credit"][:,2],.5)
        for i,g in enumerate(groups):
            a,b = np.array(np.triu_indices(len(g),1))
            for j in (0,4,9):
                x = values[orders[j,g]]
                expected = np.mean([float(x[k]>x[h])+.5*(x[k]==x[h])
                          for h,k in zip(a,b) if values[g[h]]<values[g[k]]])
                self.assertAlmostEqual(z["credit"][i,0,j],expected)
        report_row = report.section(dict(z,orders=orders,names=np.arange(4),cells=cells))
        self.assertEqual(report_row["eligible"],12)
        self.assertEqual(report_row["large"]["atlas"],1.)
        self.assertTrue(report_row["decisions"]["joint"])
        self.assertFalse(report_row["decisions"]["added"])

    def test_constant_scores(self):
        np.testing.assert_array_equal(m.sign(np.array([-2.,0.,1e-11,1.])),[-1,0,0,1])
        a = report.aggregate(np.ones(len(m.ARMS)))
        self.assertEqual(a["gaussian"],1.)
        self.assertEqual(a["permute"],1.)


if __name__=="__main__":
    unittest.main()
