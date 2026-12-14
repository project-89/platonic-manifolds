"""Cross-check the exploratory localization via explicit molecular-space projectors."""
import json
import unittest
import numpy as np
from .study import HERE
from .geometry import ASPECTS, PRIMARY, DESCRIPTORS


class Localization(unittest.TestCase):
    def test_common_direction(self):
        meta=json.loads((HERE/"shared/common.json").read_bytes())["routes"]["atlas"]
        with np.load(HERE/"analysis/directions.npz") as w:
            frames=[w[k][:,:PRIMARY] for k in ASPECTS]
        with np.load(HERE/"shared/common.npz") as a:
            v=a["atlas"]
        with np.load(HERE/"raw/molecules.npz") as d:
            fit,test=d["fit"],d["test"]
            x,desc=d["live"],d["desc"]
        vals,u=np.linalg.eigh(sum(f@f.T for f in frames)/len(frames))
        self.assertAlmostEqual(vals[-1],meta["leading"])
        self.assertAlmostEqual(abs(v@u[:,-1]),1)
        self.assertGreaterEqual(min(meta["projection"].values()),4*vals[-1]-3-1e-12)
        for k,f in zip(ASPECTS,frames):
            self.assertAlmostEqual(1-np.linalg.norm(v-f@(f.T@v))**2,meta["projection"][k])
        _,_,vt=np.linalg.svd(x[fit]-x[fit].mean(0),full_matrices=False)
        self.assertAlmostEqual(abs(v@vt[0]),meta["pc1_cosine"])
        for label,idx in (("fit",fit),("test",test)):
            r=np.corrcoef(np.column_stack([x[idx]@v,desc[idx]]),rowvar=False)[0,1:]
            if label=="fit":
                self.assertEqual(DESCRIPTORS[np.argmax(abs(r))],meta["descriptor"])
            for k,a in zip(DESCRIPTORS,r):
                self.assertAlmostEqual(a,meta["associations"][k][label])


if __name__=="__main__":
    unittest.main()
