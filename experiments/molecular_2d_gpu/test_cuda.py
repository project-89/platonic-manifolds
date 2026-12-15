"""Offline regression checks on strict winner transitions and downloaded receipts."""
import json
import unittest

import numpy as np

from .view_cuda import build, DEST
from .winners import analyze, switches
from .verify_cuda import verify


class CudaReplay(unittest.TestCase):
    def test_strict_only(self):
        v = switches(np.array([[0,1,2],[1,2,0],[1,-1,1]]), np.zeros((3,3),int))
        self.assertEqual(v,dict(changed=6,improved=2,harmed=2,wrong_to_wrong=2,
                                transition_ties=1,constant_triples=0,fully_correct_triples=1,
                                triples_with_ties=1))

    def test_stored(self):
        for name,data in verify(DEST).items():
            self.assertEqual(data,json.loads((DEST/name).read_bytes()))
        self.assertEqual(build(DEST),(DEST/"sizes.html").read_text())
        self.assertEqual(analyze(DEST),json.loads((DEST/"winners.json").read_bytes()))

    def test_winner_accounting(self):
        raw = json.loads((DEST/"report.json").read_text())["models"]
        for size,arms in analyze(DEST)["models"].items():
            means = raw[size]["raw_name"]["arms"]
            for arm,x in arms.items():
                self.assertEqual(x["improved"]+x["harmed"]+x["wrong_to_wrong"],x["changed"])
                if x["transition_ties"]==0:
                    self.assertAlmostEqual((means[arm]["mean"]-means["unpatched"]["mean"])*63,
                                           x["improved"]-x["harmed"])


if __name__=="__main__":
    unittest.main()
