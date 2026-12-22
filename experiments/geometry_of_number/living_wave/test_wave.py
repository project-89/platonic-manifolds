"""Only disposable practice seeds. No development or test trace is generated."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from run import p, s, flow
import score

PRACTICE = tuple(range(510000, 510024))
SITE = 3


class RingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e, cls.d = s.listen(PRACTICE)
        cls.c = p.grid("live")[13]

    def test_access_and_split(self):
        self.assertFalse(set(PRACTICE).intersection(s.DEV + s.TEST))
        self.assertFalse(set(s.DEV).intersection(s.TEST))
        self.assertEqual(len(set(s.VISIBLE+(s.DEV_SITE, s.TEST_SITE, SITE))), 7)
        self.assertEqual(set(vars(self.e)), {"torque", "observed"})
        self.assertFalse(self.e.observed.flags.writeable)
        np.testing.assert_allclose(self.e.torque.sum(axis=2), 0, atol=1e-15)
        with self.assertRaises(ValueError):
            run.split_check(self.d.rows, self.d.rows)
        with self.assertRaises(ValueError):
            s.decay(self.d, s.VISIBLE[0])

    def test_device_reference(self):
        # Separate integration scheme and force assembly, including the drive discontinuities.
        def rhs(t, z, u):
            x, v = np.split(z, 2)
            d = p.B@x
            tension = self.d.k[0]*d/np.sqrt(1+self.d.alpha[0]*d**2)
            return np.r_[v, u-p.B.T@tension-self.d.drag[0]*v]
        z = np.zeros(2*s.N)
        kw = dict(method="DOP853", rtol=1e-12, atol=1e-14)
        for u in self.e.torque[:, 0]:
            z = solve_ivp(rhs, [0, s.DT], z, args=(u,), **kw).y[:, -1]
        np.testing.assert_allclose(z, self.d.release[:, 0].ravel(), atol=3e-5, rtol=0)
        ts = s.DT*np.arange(1, s.QUIET+1)
        quiet = solve_ivp(rhs, [0, ts[-1]], z, args=(np.zeros(s.N),), t_eval=ts, **kw)
        np.testing.assert_allclose(quiet.y[SITE], s.decay(self.d, SITE)[0], atol=1e-5, rtol=0)

    def test_flow_and_equilibrium(self):
        x, v = self.d.release
        k = self.d.k
        for i in (0, 13, 26):
            c = p.grid("live")[i]
            eta, leak = p.rates(c)
            ref, drift = flow.rhs(p.B, x, k, eta, 2/leak)
            dy, _ = p.derivative(np.stack([x, v, k]), np.zeros_like(x), c)
            np.testing.assert_array_equal(dy[0], v)
            np.testing.assert_allclose(dy[1], ref-c.drag*v, atol=2e-15)
            np.testing.assert_allclose(dy[2], drift, atol=2e-15)
            for kind in ("live", "rational", "tangent"):
                b = replace(c, kind=kind)
                e,l = p.rates(b)
                def dk(a):
                    g = p.ratio(a) if kind == "live" else a/(p.half_saturation(b)+a)
                    return e*(g-l*a)
                self.assertAlmostEqual(dk(b.k0), 0.)
                slope = (dk(b.k0+1e-5)-dk(b.k0-1e-5))/2e-5
                self.assertAlmostEqual(slope, -1/b.knob, places=8)
            tangent = replace(c, kind="tangent")
            for eps in (0., 1e-5):
                y = np.stack([x, v, np.full_like(k, c.k0+eps)])
                dif = p.derivative(y, 0., c)[0] - p.derivative(y, 0., tangent)[0]
                self.assertLess(np.max(abs(dif)), 1e-9 if eps else 1e-14)

    def test_observer(self):
        a, b, g = p.observer(1., .15)
        # A uniform initial velocity decays analytically. First Kalman position
        # innovation sees zero position covariance in the endpoint-noise model.
        v = np.r_[np.zeros(s.N), np.ones(s.N)]
        np.testing.assert_allclose((a@v)[s.N:], np.exp(-.15*s.DT))
        np.testing.assert_array_equal(g[0], 0)
        self.assertGreater(np.linalg.norm(g[-1]), .1)
        np.testing.assert_allclose((b@np.ones(s.N))[s.N:], (1-np.exp(-.15*s.DT))/.15)
        for fam in p.FAMILIES:
            self.assertEqual(len(set(p.grid(fam))), 27)
            c = p.grid(fam)[13]
            alt = s.Evidence(self.e.torque, np.zeros_like(self.e.observed))
            self.assertGreater(abs(p.predict(self.e,c,SITE)-p.predict(alt,c,SITE)).max(), .001)

    def test_fork_and_balance(self):
        ps, diag, release, _ = p.interventions(self.e, self.c, SITE, flow.capital)
        rev = p.interventions(self.e, self.c, SITE, flow.capital, reverse=True)[0]
        run.physics(diag)
        self.assertEqual(run.array_bytes(ps), run.array_bytes(rev))
        np.testing.assert_array_equal(ps["cut"], p.quiet(release, p.Config("frozen",1.,.15), SITE)[0])
        np.testing.assert_array_equal(ps["cut"], p.predict(self.e, replace(self.c,kind="stop"), SITE))
        self.assertGreater(abs(ps["live"]-ps["cut"]).max(), .001)
        self.assertGreater(abs(ps["live"]-ps["mean_path"]).max(), .001)
        np.testing.assert_array_equal(ps["live"], ps["restore"])
        np.testing.assert_allclose(ps["live"], p.predict(self.e, self.c, SITE, 4), atol=2e-6)
        rev_e = s.Evidence(self.e.torque[:,::-1].copy(), self.e.observed[:,::-1].copy())
        np.testing.assert_allclose(ps["live"], p.predict(rev_e, self.c, SITE)[::-1], atol=1e-14)

    def test_decisions_and_full_score(self):
        truth = s.decay(self.d, SITE)
        arms = {name: np.zeros_like(truth) for pair in score.PLANNED for name in pair}
        arms["restore"] = arms["live"]
        self.assertEqual(score.summarize(truth, arms, self.d.rows)["verdict"], "HONEST NULL")
        arms["live"] = arms["restore"] = truth.copy()
        self.assertEqual(score.summarize(truth, arms, self.d.rows)["verdict"], "PASS")
        arms["cut"] = truth.copy()
        self.assertEqual(score.summarize(truth, arms, self.d.rows)["verdict"], "HONEST NULL")
        arms["restore"] = truth+.1
        with self.assertRaises(ValueError):
            score.summarize(truth, arms, self.d.rows)

    def test_refinement_withholds_positive_claims(self):
        coarse = dict(verdict="PASS", gates=dict(ongoing=True, written_memory=True),
                      pairs={"live__cut": dict(result="first")})
        fine = dict(verdict="HONEST NULL", gates=dict(ongoing=False, written_memory=True),
                    pairs={"live__cut": dict(result="unresolved")})
        report, changes = run.finalize(coarse, fine)
        self.assertEqual(report["verdict"], "WITHHELD (step sensitivity)")
        self.assertIsNone(report["gates"]["written_memory"])
        self.assertEqual(changes["changed_decisions"], {"live__cut": ["first", "unresolved"]})
        self.assertEqual(changes["changed_gates"], {"ongoing": [True, False]})
        different_memory = dict(coarse, gates=dict(ongoing=True, written_memory=False))
        self.assertIsNone(run.finalize(coarse, different_memory)[0]["gates"]["written_memory"])
        self.assertEqual(run.finalize(coarse, coarse)[0]["verdict"], "PASS")
        self.assertEqual(run.finalize(fine, fine)[0]["verdict"], "HONEST NULL")

    def test_sign_holm_and_score(self):
        a = np.r_[np.zeros(9), np.ones(3)]
        b = np.ones(12)
        ab = score.paired(a,b)
        self.assertEqual((ab["wins"], ab["losses"], ab["ties"]), (9,0,3))
        self.assertEqual(ab["p"], binomtest(9,12).pvalue)
        ex = [dict(ab, p=q) for q in (.04,.001,.015,.014)]
        score.holm(ex)
        np.testing.assert_allclose([x["p_holm"] for x in ex], [.042,.004,.042,.042])
        y = s.decay(self.d, SITE)
        np.testing.assert_array_equal(score.loss(y, y), 0)
        with self.assertRaises(ValueError):
            score.loss(y[:,:-1], y)
        with self.assertRaises(FloatingPointError):
            score.loss(y*np.nan, y)


if __name__ == "__main__":
    unittest.main(verbosity=2)
