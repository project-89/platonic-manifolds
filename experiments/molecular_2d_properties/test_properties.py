import unittest

import numpy as np
from rdkit import Chem, DataStructs

from .measure import BUDGET, GROUP, chart, design, draws, inputs, labels, mapped, score
from .panel import components, extract
from .report import contrast, credit, metrics, resampling


class Tests(unittest.TestCase):
    def test_allowlist(self):
        self.assertEqual(extract("The molecule appears as a pale, yellow liquid. Another sentence."),
                         ("liquid","pale yellow liquid."))
        for s in ["The molecule is a solid or liquid.","It is a white powder containing aspirin.",
                  "It is a white powder. It is a liquid.","It is a solid tumor."]:
            self.assertIsNone(extract(s))

    def test_seal(self):
        p = design()
        r = p["rows"]
        self.assertEqual(len(r),BUDGET+4*p["blocks"])
        for k in ("text","ik14"):
            self.assertEqual(len({a[k] for a in r}),len(r))
        rings = [a["scaffold"] for a in r if a["scaffold"]]
        self.assertEqual(len(rings),len(set(rings)))
        fps = [components(Chem.MolFromSmiles(x["smiles"]))[2] for x in r]
        for i in range(1,len(fps)):
            self.assertLess(max(DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i])),.70)
        for k in ("qwen","atlas"):
            z = np.array([a[k] for a in r[BUDGET:]]).reshape(-1,4)
            self.assertTrue(np.all(z==z[:,0,None]))
        self.assertEqual(len(inputs(p)["qwen"]),len(r))
        state = labels(p)[:BUDGET]
        pi = draws(state,5)
        self.assertTrue(np.all(np.sort(pi,axis=1)==np.arange(BUDGET)))
        self.assertTrue(np.all(state[pi[6:]]==state))

    def test_scores(self):
        rng = np.random.default_rng(118)
        a,b = (chart(rng.normal(size=(44,15)),6,n=20) for _ in range(2))
        pi = draws(np.arange(20)%2,4)
        fit = mapped(a,b,pi)
        vals = metrics(fit["scores"])
        for h,perm in enumerate(pi):
            u,_,v = np.linalg.svd(a[:20].T @ b[perm])
            z,t = (a[20:] @ u @ v).reshape(-1,4,6),b[20:].reshape(-1,4,6)
            for j,(x,y) in enumerate(zip(z,t)):
                for key,equal in (("within",True),("cross",False)):
                    margins = [x[i]@(y[i]-y[k]) for i in range(4) for k in range(4)
                               if i!=k and (i//2==k//2)==equal]
                    self.assertAlmostEqual(vals[key][h,j],np.mean(margins))
                    self.assertAlmostEqual(vals[key+"_accuracy"][h,j],np.mean(np.array(margins)>0))
                self.assertAlmostEqual(vals["group_term"][h,j],(GROUP@x)@(GROUP@y))
        result = contrast(vals["within"],resampling(6))
        self.assertAlmostEqual(result["restricted"]["difference"]["mean"],
                               vals["within"][0].mean()-vals["within"][-4:].mean())

    def test_coarse_ties(self):
        a = GROUP[:,None]
        v = metrics(score(a,a))
        self.assertEqual(v["within_accuracy"][0],.5)
        self.assertEqual(v["cross_accuracy"][0],1.)
        np.testing.assert_array_equal(credit(np.array([-1.,0.,1e-12,1.])), [0,.5,.5,1])
