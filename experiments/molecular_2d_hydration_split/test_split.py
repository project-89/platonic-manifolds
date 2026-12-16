import unittest

import numpy as np

from . import measure as m
from .report import paired


class Split(unittest.TestCase):
    def setUp(self):
        self.cells = np.array([[0,3],[0,1],[1,4],[3,4],[6,7],[3,6]])
        self.tasks = m.which_property(self.cells)
        h,b = np.indices((3,3)).reshape(2,9)
        self.words = np.tile(np.c_[h,b].astype(float),(6,1,1))
        self.x = m.old.contrast(self.words[0],self.cells)
        self.swaps = np.array([[1,1,1,1],[1,-1,1,-1],[-1,1,-1,1]],float)

    def test_only_varying_cell_routes(self):
        self.assertEqual(self.tasks.tolist(),["hydration","melting"]*2+["melting","hydration"])
        np.testing.assert_array_equal(m.which_property(self.cells[:,::-1]),self.tasks)
        for row in ([0,0],[2,3]):
            with self.assertRaises(ValueError):
                m.which_property(np.array([row]))

    def test_no_refit_of_other_axis(self):
        out = m.separate(self.x,self.words,self.cells,self.swaps,self.tasks)
        np.testing.assert_allclose(out["margins"],[[1,1],[-1,1],[1,-1]],atol=1e-12)
        self.assertTrue(np.all(out["ranks"]==1))
        scalar = np.tile(np.arange(9.)[:,None],(6,1,1))
        alt = m.separate(self.x,scalar,self.cells,self.swaps,self.tasks)
        np.testing.assert_allclose(out["margins"],alt["margins"],atol=1e-12)

    def test_nullspace_stays_zero(self):
        words = self.words.copy()
        words[3:] = words[3:,:,::-1]
        out = m.separate(self.x,words,self.cells,self.swaps,self.tasks)
        np.testing.assert_allclose(out["margins"],0,atol=1e-12)
        d = m.diagnostics(self.x,words,self.cells,4,self.tasks)
        np.testing.assert_allclose(d["lengths"][1],0,atol=1e-12)
        np.testing.assert_allclose(d["lengths"][0],1,atol=1e-12)

    def test_overlap_and_random_controls(self):
        aux = m.interference(self.x,self.words,self.cells,self.swaps,self.tasks)
        np.testing.assert_allclose(aux["other_swaps"],1,atol=1e-12)
        np.testing.assert_array_equal(aux["partitions"].sum(1),2)
        np.testing.assert_allclose(aux["random_split"][0],1,atol=1e-12)
        x = np.ones((6,1))
        check = m.diagnostics(x,self.words,self.cells,4,self.tasks)
        self.assertGreater(check["train"][1].mean(),check["train"][0].mean())
        np.testing.assert_allclose(check["train"][1],1.,atol=1e-12)

    def test_paired_decisions(self):
        a = np.array([[1,0,1,.5],[1,0,0,0]],float)
        b = np.array([[0,1,1,0],[1,1,1,0]],float)
        d = paired(a,b)
        self.assertEqual((d["wins"],d["losses"],d["unchanged"]),(2,1,1))
        self.assertEqual(d["actual"],.125)
        self.assertFalse(paired(a,a)["passed"])

    def test_locked_inputs(self):
        x,words,swaps,cells,task,sign,pairs = m.inputs()
        self.assertEqual(swaps.shape,(1000,60))
        self.assertEqual(x["live"].shape,(382,32))
        self.assertEqual(words["atlas"].shape,(6,9,1024))
        self.assertEqual(len(sign),322)
        np.testing.assert_array_equal(task,m.which_property(cells[:,::-1]))


if __name__=="__main__":
    unittest.main()
