"""Reachable split, fit-independence and assignment checks. No MLX import."""
import json
import unittest

import numpy as np

from .maps import controls, project
from .prepare import RESULTS, inputs
from .measure import metrics, read


class InterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=json.loads((RESULTS/"panel/selection.json").read_text())
        cls.ids=np.array([[p["i"],p["j"]] for p in cls.panel["pairs"]])
        cls.folds=np.array(cls.panel["folds"])

    def test_matching(self):
        rows,phrases=inputs()
        groups=np.array([r["cluster_id"] for r in rows])
        self.assertEqual(len(set(groups[self.ids].ravel())),self.ids.size)
        for a,b in self.ids:
            self.assertEqual(self.folds[a],self.folds[b])
            self.assertEqual(rows[a]["object"],rows[b]["object"])
            self.assertNotEqual(phrases[a],phrases[b])
        for f,refs in enumerate(self.panel["train"]):
            self.assertTrue(set(groups[refs]).isdisjoint(groups[self.folds==f]))

    def test_controls(self):
        c=controls(self.panel)
        self.assertFalse((c["shuffle"]==np.arange(768)).any())
        for f in range(5):
            mask=self.folds[self.ids[:,0]]==f
            donors=c["random_donor"][mask]
            self.assertCountEqual(donors.ravel(),self.ids[mask].ravel())
            self.assertFalse((donors[:,:,None]==self.ids[mask,None,:]).any())

    def test_molecular_routes_exclude_heldout_text(self):
        # Perturb every held-out name and decoder state together for one fold.
        raw=RESULTS/"raw/smol"
        physical=np.load(RESULTS/"physical/molecules.npz")
        words=dict(np.load(raw/"words.npz"))
        states=np.load(raw/"mechanism_states.npz")["states"]
        before=project(self.panel,physical,words,states)
        mask=self.folds==0
        states[mask]=states[mask][::-1]
        for code in words.values():
            code[mask]=code[mask][::-1]
        after=project(self.panel,physical,words,states)
        here=self.folds[self.ids[:,0]]==0
        for key in before:
            equal=np.array_equal(before[key][here],after[key][here])
            self.assertEqual(equal,key not in ("name","native"),key)

    def test_unequal_lengths(self):
        raw=np.array([[[[[-2.,0.],[-2.,-4.]],[[-1.,0.],[-1.,-2.]]]]])
        scores,m=read(dict(arms=np.array(["demo"]),lengths=np.array([[1,2]]),token_logp=raw))
        self.assertEqual(m["credit"].item(),1)
        self.assertEqual(m["contrast"].item(),.5)
        self.assertFalse(m["correct"].item())
        self.assertEqual(metrics(scores[:,:,::-1])["credit"].item(),0)
        self.assertEqual(metrics(scores*0)["credit"].item(),.5)

    def test_full_swap(self):
        rng=np.random.default_rng(2026)
        scores=rng.normal(size=(12,119,2,2))
        forward=metrics(scores)
        swap=metrics(scores[:,:,::-1])
        np.testing.assert_array_equal(forward["credit"]+swap["credit"],1)
        np.testing.assert_array_equal(forward["correct"],swap["reverse"])


if __name__=="__main__":
    unittest.main()
