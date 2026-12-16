"""Development-only intervention fixtures, disjoint from the assessment."""
import io
import json
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import i0, i1

from . import weak
from ..living import free, study
from ..living.worlds import incidence


class Weak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = weak.simulate(7, 13, dev=True)
        cls.B = incidence(7, cls.raw["train"])

    def test_prospective_selection_and_interventions(self):
        r = self.raw
        x, k = r["pre_x"][-1], r["pre_k"][-1]
        i = np.arange(len(x))
        target, other = r["target_row"], r["other_row"]
        np.testing.assert_array_equal(target, k.argmin(axis=1))
        self.assertTrue(np.all(other != target))
        agreement = np.cos(x @ self.B.T)
        risk = (k[i, target] < 1) & (agreement[i, target] < 0)
        np.testing.assert_array_equal(r["risk"], risk)
        self.assertTrue(risk.any() and r["match"][risk].all() and (~r["match"]).any())
        np.testing.assert_array_equal(r["match"], r["target_jump"] < 0)
        np.testing.assert_array_equal(r["matched_amount"][~r["match"]], weak.SUPPORT)
        for name, idx, amount in [("live", target, 0), ("target", target, weak.SUPPORT),
                                  ("other", other, weak.SUPPORT),
                                  ("matched", other, r["matched_amount"])]:
            expected = k.copy()
            expected[i, idx] += amount
            np.testing.assert_array_equal(r[name + "_x"][0], x)
            np.testing.assert_array_equal(r[name + "_k"][0], expected)
        # Integrate the change independently, along the two different bonds.
        for j in i[r["match"]]:
            for idx, amount in [(target[j], weak.SUPPORT), (other[j], r["matched_amount"][j])]:
                cost = quad(lambda z: 2*z*i0(z)/(study.R*i1(z)), k[j, idx], k[j, idx]+amount)[0]
                self.assertAlmostEqual(amount * agreement[j, idx] - cost, r["target_jump"][j], 10)

    def test_refinement(self):
        r = self.raw
        fine = weak._simulate(7, 13, True, refine=2*weak.REFINE)
        weak.summarize(fine)
        for field in ("target_row", "other_row", "risk", "match"):
            np.testing.assert_array_equal(r[field], fine[field])
        for arm in ("pre", *weak.ARMS):
            for field in ("x", "k", "F"):
                key = arm + "_" + field
                np.testing.assert_allclose(r[key], fine[key], atol=1e-5, rtol=0.)
            if arm == "pre":
                continue
            for t in (-2, -1):
                a, b = r[arm + "_x"][t], fine[arm + "_x"][t]
                np.testing.assert_array_equal(free._classify(a, r["key"]), free._classify(b, r["key"]))
                pair = r["held"][:2]
                np.testing.assert_array_equal(free._choice(a, pair), free._choice(b, pair))

    def test_clone_independence(self):
        r = self.raw
        order = np.arange(len(r["initial"]))[::-1]
        alone = study.evolve(self.B, r["target_x"][0, order], r["target_k"][0, order],
                             weak.TIMES - weak.FORK, refine=weak.REFINE)
        for field in ("x", "k", "F"):
            np.testing.assert_allclose(alone[field], r["target_"+field][:, order], atol=1e-12, rtol=0.)

    def test_rescues_and_harm(self):
        # Check orientation and denominator without depending on actual outcomes.
        def score(values):
            return dict(resolved=np.array(values, dtype=bool), full=np.array(values, dtype=bool))
        scores = dict(target=score([1,1,0,1,0]), other=score([0,0,1,1,1]))
        s = weak._compare(scores, np.array([True, True, True, True, False]))
        self.assertEqual(s["paired"]["other"], dict(rescued=2, harmed=1, net=1, full_net=1))

    def test_summaries_and_case_isolation(self):
        stream = io.BytesIO()
        np.savez_compressed(stream, **self.raw)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            summary = weak.summarize(dict(data))
        self.assertEqual(summary, weak.summarize(self.raw))
        other = weak.simulate(4, 17, dev=True)
        pooled = weak.pooled([self.raw, other])
        json.dumps([summary, pooled, weak.summarize(other)], allow_nan=False)
        self.assertEqual(pooled["draws"], 16)
        self.assertLess(pooled["max_match_error"], 1e-10)
        self.assertTrue(pooled["count_correct"])
        for horizon in pooled["horizons"].values():
            for group in horizon.values():
                for arm in group["arms"].values():
                    self.assertEqual(arm["full"]+arm["short"]+arm["collapse"], arm["resolved"])
                    self.assertEqual(arm["unresolved"]+arm["resolved"], group["draws"])
                    self.assertEqual(arm["hits"]+arm["ties"]+arm["wrong"], group["draws"])
                for name, pair in group["paired"].items():
                    a, b = group["arms"]["target"], group["arms"][name]
                    self.assertEqual(pair["net"], a["resolved"]-b["resolved"])
        with self.assertRaises(ValueError):
            weak.pooled([self.raw, self.raw])
        with self.assertRaises(ValueError):
            weak.pooled([self.raw, dict(other, train=other["train"][::-1])])
        with self.assertRaises(ValueError):
            weak.summarize(dict(other, risk=~other["risk"]))


if __name__ == "__main__":
    unittest.main()
