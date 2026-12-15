"""Exercise the actual scoring layout with tied, permuted and correct choices."""
import unittest
import numpy as np

from .report import score


class ScoringTests(unittest.TestCase):
    def test_all_roles(self):
        arms = ["live","fixed","fp","zeronn","spelling","name","native","shared",
                "live_donor","zeronn_donor",*(f"gaussian{i}" for i in range(8)),
                *(f"{k}_shuffle{i}" for k in ("live","zeronn") for i in range(4)),
                "unpatched","named"]
        panel = dict(triples=[dict(kind=k) for k in ("atc","stem")])
        state = np.zeros((len(arms),2,3,3))
        state[arms.index("native")] = np.eye(3)
        state[0] = np.array([[1,1,0],[0,1,0],[1,0,0]])
        raw = np.zeros_like(state)
        raw[arms.index("zeronn")] = np.eye(3)
        raw[-2,:,:,0] = 1
        d = dict(arms=np.array(arms),states=np.zeros(1),scores=state,residual=state[:-2],
                 token_logp=raw[...,None]-2,lengths=np.ones((2,3),int))
        results,changes = score(d,panel)
        for endpoint in ("state","residual"):
            np.testing.assert_allclose(results[endpoint]["live"],.5)
            np.testing.assert_allclose(results[endpoint]["live_wrong"],.25)
            np.testing.assert_allclose(results[endpoint]["live_shuffle"],1/3)
        self.assertEqual(changes["stem"]["zeronn"]["improved"],2)
        np.testing.assert_allclose(results["raw_name"]["zeronn"],1)
        np.testing.assert_allclose(results["raw_name"]["zeronn_wrong"],0)
        np.testing.assert_allclose(results["gain"]["zeronn"],7/9)

    def test_partial_retains_all_twelve(self):
        from .stats import decisions
        first = [dict(endpoint="state",control=str(i),p=(i+1)*.001) for i in range(6)]
        decisions(first)
        ref = [v["p_holm"] for v in first]
        self.assertAlmostEqual(ref[0],.012)
        decisions(first+[dict(endpoint="raw_name",control=str(i),p=1.) for i in range(6)])
        self.assertEqual(ref,[v["p_holm"] for v in first])
