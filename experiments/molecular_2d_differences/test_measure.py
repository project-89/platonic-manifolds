import unittest
from unittest.mock import patch
import numpy as np

from experiments.molecular_2d_anchors.report import credited
from experiments.molecular_2d_contrasts.measure import directed
from experiments.molecular_2d_matrix.views import unit
from .measure import edges, geometry, polar
from .prepare import design
from .report import decisions


class Tests(unittest.TestCase):
    def test_svd_retry(self):
        x,y,q = np.random.default_rng(12).normal(size=(3,8,21))
        expected = polar(x,y,q)
        with patch(__package__+".measure.original_polar",side_effect=np.linalg.LinAlgError):
            actual = polar(x,y,q)
        for a,b in zip(actual,expected):
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12)
        self.assertEqual(actual[-1],8)

    def test_mixed_widths(self):
        ij = edges(3,2)
        a,b = np.random.default_rng(891721).normal(size=(2,13,7))
        a[0] = 0
        a[-1] = 0
        margins = directed(a,b,ij)
        for width,start,stop,ix in ((3,0,9,slice(0,18)),(2,9,13,slice(18,None))):
            rows = np.arange(start,stop).reshape(-1,width)
            direct = credited(a[rows] @ b[rows].transpose(0,2,1))
            np.testing.assert_array_equal(decisions(margins[ix],len(rows),width).mean(-1),direct)

    def test_zero_direction(self):
        x = unit(np.random.default_rng(55).normal(size=(14,8)))
        x[1] = x[0]
        g = geometry(dict(live_x=x,live_q=x),[np.arange(2,8)],edges(4,1))
        self.assertEqual(g["valid"].sum(),24)
        self.assertEqual(g["contest"].shape,(1,24))
        self.assertEqual(g["individual"].shape,(1,14))

    def test_partition(self):
        p,sets = design()
        rows = p["rows"]
        self.assertEqual(len(rows),3*p["primary"]+2*p["near"])
        self.assertEqual(len({r["ik14"] for r in rows}),len(rows))
        self.assertTrue(all(len(set(ix))==96 for ix in sets))
        for i,j in edges(p["primary"],p["near"]):
            self.assertNotEqual(i,j)
            for k in ("length","atlas_length","stem"):
                self.assertEqual(rows[i][k],rows[j][k])
