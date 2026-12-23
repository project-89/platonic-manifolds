"""Deterministic science checks on practice and analytic examples only."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from run import d, p, s


class TestLocality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = d.PRACTICE_SITE
        cls.e, cls.private = d.listen(d.PRACTICE[:3], cls.site)
        cls.config = p.C("live", 1., .17, 96.)
        cls.arms, cls.states, cls.logs = p.intervention(cls.e, cls.config, cls.site)
        cls.truth, cls.gaps, cls.work = d.measure(cls.private, cls.site)

    def test_only_past_observations(self):
        self.assertEqual(set(vars(self.e)), {"observed", "torque"})
        self.assertFalse(self.e.torque.flags.writeable or self.e.observed.flags.writeable)
        self.assertEqual((d.PULSE, d.DT, d.SIGMA, d.N, d.VISIBLE),
                         (p.old.PULSE, p.old.DT, p.old.NOISE, p.old.N, p.old.VISIBLE))
        self.assertEqual(self.e.observed.shape, (120,18,4))
        assert_array_equal(self.e.torque[:, :, self.site], 0.)
        assert_array_equal(d.probe(self.site)[:, :, self.site], 0.)
        assert_allclose(self.e.torque.sum(-1), 0.)
        self.assertEqual(len(set(d.PRACTICE+d.DEV+d.TEST)), 200)
        self.assertEqual(len(set(d.VISIBLE+(self.site,d.DEV_SITE,d.TEST_SITE))), 7)
        run.disjoint(self.private.rows)
        with self.assertRaises(ValueError):
            run.disjoint(self.private.rows, self.private.rows)
        with self.assertRaises(ValueError):
            d.listen(d.PRACTICE[:1], 2)

    def test_reference_release_and_gap(self):
        # Independent incidence-matrix assembly, unrationalized energy,
        # adaptive DOP853 restarted at each discontinuity of the drive.
        row = self.private.rows[0]
        k, alpha, gamma, cost, tau = (row[n] for n in ("k","alpha","drag","cost","tau"))
        b = np.roll(np.eye(d.N), 1, axis=1)-np.eye(d.N)
        def rhs(t, state):
            x,v,z = state.reshape(3,3,d.N)
            extension = x @ b.T
            root = np.sqrt(1+alpha*extension**2)
            tension = k*np.exp(-z)*extension/root
            drive = k*np.exp(-z)*(root-1)/alpha
            drive[1] = drive[1].mean()
            drive[2] = 0.
            return np.stack([v, force-gamma*v-tension@b, (drive/cost-z)/tau]).ravel()
        y = np.zeros(3*3*d.N)
        for force in self.e.torque[:,0]:
            sol = solve_ivp(rhs, (0., d.DT), y, method="DOP853", atol=2e-14, rtol=1e-12)
            self.assertTrue(sol.success)
            y = sol.y[:,-1]
        assert_allclose(y.reshape(3,3,8), self.private.release[:, :6:2], atol=5e-8, rtol=0.)
        force = np.zeros(8)
        times = np.array(d.GAPS)*d.DT
        sol = solve_ivp(rhs, (0., times[-1]), y, method="DOP853",
                        t_eval=times, atol=2e-14, rtol=1e-12)
        self.assertTrue(sol.success)
        reference = sol.y.T.reshape(3,3,3,8).transpose(1,2,0,3)
        assert_allclose(reference, self.gaps[:,:18].reshape(3,3,2,3,8)[:,:,0], atol=5e-8, rtol=0.)

    def test_physical_controls(self):
        self.assertLess(run.verify_source(self.work)["max_absorbed_work_gap"], 1e-12)
        assert_allclose(self.e.observed[:,1::2], np.roll(self.e.observed[:,::2],2,axis=-1), atol=1e-13)
        assert_allclose(self.private.release[:,1::2],
                        np.roll(self.private.release[:,::2],4,axis=-1), atol=1e-13)
        self.assertGreater(s.rms(s.side(self.truth["rest"][:,0])).min(), .002)
        for material in (1,2):
            assert_allclose(s.side(self.truth["rest"][:,material]), 0., atol=1e-12)
        for material in range(3):
            assert_allclose(s.side(self.truth["uniform_rest"][:,material]), 0., atol=1e-12)
        self.assertGreater(abs(s.side(self.truth["free"][:,2])).max(), .0001)
        self.assertTrue(np.all(self.work["reset_work"] <= 0.))

    def test_filter_jacobian_and_prior(self):
        cfg = p.grid("ekf")[22]
        rng = np.random.default_rng(200)
        y = rng.normal(0., .14, size=(4,2,8))
        u = rng.normal(size=(2,8))
        h = 1e-5
        numeric = []
        for col in np.eye(32):
            perturb = h*col.reshape(4,1,8)
            f = (p.model_slope(y+perturb,u,cfg)-p.model_slope(y-perturb,u,cfg))/(2*h)
            numeric.append(f.transpose(1,0,2).reshape(2,32))
        assert_allclose(p.jacobian(y,cfg), np.stack(numeric,axis=-1), atol=1e-9, rtol=1e-8)
        state = p.estimate(self.e,cfg,p.STEPS)
        self.assertGreater(np.std(state[3]), .0001)
        assert_allclose(state[3,:,:4], state[3,:,4:], atol=1e-12)

    def test_forks_and_accounting(self):
        arms = {k:d.layout(v) for k,v in self.arms.items()}
        run.verify_live(self.logs,arms,self.states)
        reverse, states, logs = p.intervention(self.e,self.config,self.site,reverse=True)
        for name, values in self.arms.items():
            assert_array_equal(reverse[name],values)
        for name in states:
            assert_array_equal(states[name],self.states[name])
        for name in logs:
            assert_array_equal(logs[name],self.logs[name])
        assert_array_equal(self.arms["live"], self.arms["restored"])
        assert_array_equal(self.arms["live"], p.predict(self.e,self.config,self.site))
        for cfg in ("live", "rational"):
            plain = p.C(cfg,1.,.17,6.)
            scaled = p.C("scaled" if cfg=="live" else "scaled_rational",1.,.17,6.)
            assert_array_equal(p.predict(self.e,plain,self.site), p.predict(self.e,scaled,self.site))

    def test_no_cross_history_or_future_corrections(self):
        inv = d.Evidence(self.e.torque[:,::-1], self.e.observed[:,::-1])
        muted = d.Evidence(self.e.torque, np.zeros_like(self.e.observed))
        for name in p.POLICIES+p.DIAGNOSTIC:
            self.assertEqual(len(set(p.grid(name))),45)
            cfg = p.grid(name)[22]
            fwd = p.predict(self.e,cfg,self.site)
            assert_allclose(fwd,p.predict(inv,cfg,self.site)[::-1],atol=2e-13,rtol=0.)
            if name in ("live","open","ekf"):
                diff = abs(fwd-p.predict(muted,cfg,self.site)).max()
                if name=="open":
                    self.assertEqual(diff,0.)
                else:
                    self.assertGreater(diff,1e-4)

    def test_transplants_are_read_only(self):
        saved = self.states["snapshots"].copy(), self.gaps.copy()
        data = run.swaps(self.private,self.gaps,self.states,self.truth,self.config,self.site)
        assert_array_equal(saved[0],self.states["snapshots"])
        assert_array_equal(saved[1],self.gaps)
        self.assertEqual(data["true_to_live"].shape,self.truth["rest"][:,0].shape)
        self.assertGreater(data["true_size"].min(),0.)
        self.assertTrue(np.all(abs(data["forced_cosine"])<=1.+1e-12))

    def test_odd_contrast_and_sign_test(self):
        z = np.zeros((2,2,3,3,40))
        z[:,0,:,0] = 3*d.AMP
        z[:,0,:,1] = -3*d.AMP
        z[:,1,:,0] = d.AMP
        z[:,1,:,1] = -d.AMP
        z += np.arange(40)
        assert_allclose(s.side(z), 2., atol=1e-12)
        assert_array_equal(s.local_loss(z,z), np.zeros(2))
        one = np.ones(8)
        pair = s.pair(np.array([.1]*6+[.98,1.5]),one)
        self.assertEqual((pair["wins"],pair["near_ties"],pair["reverse"]),(6,1,1))
        self.assertEqual(pair["p"],37/256)
        rows = {"a":pair, "b":s.pair(one*.1,one), "c":s.pair(one,one)}
        s.adjust(rows)
        self.assertEqual([rows[k]["p_holm"] for k in ("b","a","c")], [3/256,74/256,1.])
        self.assertEqual([rows[k]["passed"] for k in ("b","a","c")],[True,False,False])

    def test_step_verdict_and_serialization(self):
        arms = {k:d.layout(v) for k,v in self.arms.items()}
        for key in p.POLICIES[1:]+p.DIAGNOSTIC:
            arms[key] = d.layout(p.predict(self.e,p.grid(key)[22],self.site))
        arms["zero"] = np.zeros_like(arms["live"])
        coarse = s.summary(*s.metrics(self.truth,arms))
        self.assertEqual(len(coarse["comparisons"]),30)
        with np.load(BytesIO(run.arrays(arms)),allow_pickle=False) as f:
            fine = s.summary(*s.metrics(self.truth,dict(f)))
        self.assertEqual(run.encode(fine),run.encode(coarse))
        self.assertEqual(s.finalize(coarse,fine)["verdict"],coarse["verdict"])
        nominal = deepcopy(coarse)
        nominal.update(verdict="PASS",gates={k:True for k in coarse["gates"]})
        shifted = deepcopy(nominal)
        shifted["gates"]["specific"] = False
        report = s.finalize(nominal, shifted)
        self.assertEqual(report["changed_gates"],{"specific":[True,False]})
        self.assertTrue(all(v is None for v in report["gates"].values()))
        shifted = deepcopy(nominal)
        row = shifted["comparisons"]["live_vs_shared"]
        row["passed"] = not row["passed"]
        report = s.finalize(nominal,shifted)
        self.assertEqual(list(report["changed_comparisons"]),["live_vs_shared"])
        self.assertTrue(report["verdict"].startswith("WITHHELD"))


if __name__=="__main__":
    unittest.main()
