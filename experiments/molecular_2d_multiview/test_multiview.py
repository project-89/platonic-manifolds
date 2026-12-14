import unittest
import numpy as np
from scipy.sparse import csr_matrix
from experiments.molecular_2d_matrix.views import unit
from .prepare import mask
from .geometry import match,matched,swap_null,half,expand,agreement
from .study import text_scores


class Views(unittest.TestCase):
    def setUp(self):
        self.g=np.random.default_rng(6)
        self.x=unit(self.g.normal(size=(20,9)))
        self.y=unit(self.g.normal(size=(20,9)))
        self.pairs=np.arange(20).reshape(-1,2)

    def test_names_and_copying(self):
        a="A charged small alcohol with an unusual carbon ring."
        b="Subject is a distinct medical term for Subject and the label."
        c=mask(a,b,"label","Long name","another alias")
        self.assertNotIn("Subject",c[1])
        self.assertNotIn("label",c[1])
        self.assertIsNone(mask(a,"Subject is "+a,"label","long name","alias"))

    def test_matching(self):
        rows=[dict(cid=i,rings=2,nitrogen=int(i==3)) for i in range(9)]
        d=np.zeros((9,15))
        d[:,9]=[1,10,11,10,25,32,33,40,40]
        np.testing.assert_array_equal(match(rows,d),[[1,2],[5,6],[7,8]])

    def test_differences(self):
        g=self.x@self.x.T
        a,b=self.pairs.T
        delta=self.x[a]-self.x[b]
        y=half(delta@delta.T)
        np.testing.assert_allclose(matched(g,self.pairs),y/np.linalg.norm(y),atol=1e-14)
        np.testing.assert_allclose(expand(half(g),len(g)),g)

    def test_sign_flips(self):
        pairs=self.pairs
        x=matched(self.x@self.x.T,pairs)
        g=self.y@self.y.T
        signs=self.g.choice([-1.,1.],(20,len(pairs)))
        actual=swap_null(x*matched(g,pairs),signs)
        for s,v in zip(signs,actual):
            changed=pairs.copy()
            changed[s<0]=changed[s<0,::-1]
            self.assertAlmostEqual(v,x@matched(g,changed))

    def test_profile_ceiling(self):
        y,z=self.x[0],self.y[0]
        x=(y+z)/np.linalg.norm(y+z)
        info=agreement(dict(structure=x,chebi=y,ncit=z))
        self.assertAlmostEqual(info["mean_structure"],info["mean_ceiling"])

    def test_correct_vs_partner(self):
        records=dict(pairs=self.pairs)
        for key,fn in (("counts",csr_matrix),("atlas",np.asarray)):
            text=dict(name=fn(self.x),chebi=fn(self.y),ncit=fn(self.x))
            text_scores(records,key,text)
            correct=records[key+"_name_ncit"]
            np.testing.assert_allclose(correct[:,0],1.)
            np.testing.assert_allclose(correct[:,1],np.sum(self.x*self.x[np.arange(20)^1],axis=1))
            np.testing.assert_allclose(records[key+"_name_chebi"][:,0],np.sum(self.x*self.y,axis=1))


if __name__=="__main__":
    unittest.main()
