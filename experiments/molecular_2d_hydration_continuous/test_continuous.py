import unittest

import numpy as np

from . import measure as m, report as r
from .prepare import phrases,quantities,spell


class Continuous(unittest.TestCase):
    def test_exact_reexpression(self):
        self.assertEqual(quantities("mp",-38.85),("-38.85","234.30"))
        self.assertEqual(quantities("dg",-3.71),("-3.71","-15.52264"))
        self.assertEqual(spell("-0.08"),"minus zero point zero eight")
        self.assertEqual(spell("485.20"),"four hundred eighty five point two zero")
        self.assertIn("273.15 kelvin",phrases("mp",0)[1])

    def test_one_triangle_matches_full_cka(self):
        from experiments.molecular_2d_hydration_multi.measure import blocks
        rng = np.random.default_rng(9)
        x,y = rng.normal(size=(2,15,5))
        cells = np.repeat([0,2,8],[6,2,7])
        g = m.blocks(cells)
        d = np.sum((x[:,None]-x[None,:])**2,axis=-1)
        a,b = m.center(x@x.T,g),m.center(y@y.T,g)
        np.testing.assert_allclose(m.center(-.5*d,g),a,atol=1e-12)
        self.assertAlmostEqual(a@b,float(np.sum(blocks(x,cells)*blocks(y,cells))))
        np.testing.assert_array_equal(m.center(m.scalar(cells),g),0)

    def test_one_sided_permutations(self):
        cells = np.repeat([2,5,8],[4,6,2])
        g = m.blocks(cells)
        v = np.arange(len(cells))**2
        a = m.center(m.scalar(v),g)
        orders = m.permute(cells,np.random.default_rng(2))
        draws = m.reordered(a,g,orders)
        self.assertTrue(np.all(cells[orders]==cells))
        np.testing.assert_allclose(draws[0],a)
        np.testing.assert_allclose(draws[4],m.center(m.scalar(v[orders[4]]),g))
        np.testing.assert_allclose(np.linalg.norm(draws,axis=1),1.)
        self.assertLess(float((draws@a)[1:].mean()),.1)
        np.testing.assert_allclose(m.remove(a,g,a,a),0,atol=1e-12)

    def test_linear_construction_and_spacing(self):
        v = np.array([0.,2.,3.,6.,10.,13.])
        g = [np.arange(len(v))]
        a = m.center(m.scalar(v),g)
        line = np.array([1.,2.])+v[:,None]*np.array([2.,-4.])
        np.testing.assert_allclose(m.center(line@line.T,g),a,atol=1e-12)
        rank = m.center(m.scalar(np.arange(6)),g)
        self.assertGreater(np.linalg.norm(m.remove(a,g,rank)),.01)
        np.testing.assert_allclose(m.triplets(v,line@line.T,g),1.)
        np.testing.assert_allclose(m.triplets(v,np.ones((6,6)),g),.5)

    def test_synthetic_pipeline(self):
        rng = np.random.default_rng(7)
        cells = np.repeat([0,1],6)
        v = rng.normal(size=12)
        x = v[:,None]
        grams = np.tile(m.scalar(v),(len(m.ARMS),4,1,1))
        z = m.evaluate(x,x,rng.normal(size=(12,15)),v,cells,cells,m.permute(cells,rng),grams)
        np.testing.assert_array_equal(z["numeric"][0],z["numeric"][1])
        report = r.axis_report(z,m.blocks(cells))
        self.assertTrue(report["raw_chain"])
        self.assertFalse(report["beyond"])
        self.assertAlmostEqual(report["choices"]["atlas"],1.)
        self.assertAlmostEqual(report["links"]["language_value"]["adjusted"]["actual"],0.)

    def test_number_control(self):
        from .bare import numbers
        row = {"dg":{"texts":phrases("dg",-1.25),"value":-1.25}}
        self.assertEqual(numbers(row,"dg"),["-1.25","-5.23000",
            "minus one point two five","minus five point two three zero zero zero"])
        row["dg"]["texts"][1] = "The free energy of hydration is 5.23000 kilojoules per mole."
        with self.assertRaises(ValueError):
            numbers(row,"dg")

    def test_panel(self):
        rows,_ = m.inputs()
        self.assertEqual(len(set(r["ik14"] for r in rows)),228)
        for name,n in zip(m.GROUPS,(47,12,160)):
            cells = np.array([r["bands"] for r in rows if r["group"]==name])@[3,1]
            self.assertEqual(sum(map(len,m.blocks(cells))),n)


if __name__=="__main__":
    unittest.main()
