"""Practice-only checks. Never generate a development or held-out trace."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (Config, DEV, PRACTICE, SITE_D, SITE_P, SITE_T, TEST, arrays, code,
                    d, old_scores as s, p, verify_source)
import checks
import competition as c
import estimator as x
import judge
import study
import writer as w


class Practice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e,cls.private = d.listen(PRACTICE[:3],SITE_P)
        cls.ref = x.reference(cls.e,SITE_P)
        cls.q = x.gate(cls.ref[2])
        cls.settings = {name:c.grid(name)[6] for name in c.FAMILIES}
        cls.arms,cls.logs,cls.meta = c.forecast(cls.e,cls.settings,SITE_P,p.STEPS,False,{})
        cls.truth,_,cls.work = d.measure(cls.private,SITE_P)

    def test_splits_and_public_fields(self):
        seeds = DEV+TEST+PRACTICE+d.DEV+d.TEST+d.PRACTICE
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertEqual(len(set(d.VISIBLE+(SITE_D,SITE_P,SITE_T))),7)
        self.assertEqual(set(vars(self.e)),{"torque","observed"})
        for v in vars(self.e).values():
            self.assertFalse(v.flags.writeable)
        self.assertEqual(self.e.observed.shape,(120,18,4))
        np.testing.assert_array_equal(self.e.torque[:,::6],self.e.torque[:,2::6])
        verify_source(self.work)

    def test_jacobians_and_mechanics(self):
        rng = np.random.default_rng(PRACTICE[0])
        y = x.init(2)+rng.normal(0,.18,(2,x.WIDTH))
        u = self.e.torque[50,:2]
        h = 1.e-6
        for j,kind in enumerate(d.TYPES):
            cfg = x.MaterialModel(kind)
            numerical = np.stack([(x.rhs(y+h*z,u,cfg)-x.rhs(y-h*z,u,cfg))/(2*h)
                                  for z in x.EYE],axis=-1)
            assert_allclose(x.jacobian(y,cfg),numerical,atol=5e-10,rtol=2e-7)
            # Independent device implementation at exactly matched parameters.
            a = y.copy()
            if kind=="instant":
                a[:,x.Z] = 0.
            elif kind=="shared":
                a[:,x.Z] = a[:,16:17]
            m = d.Material(np.exp(a[:,x.L]@x.PAIR.T),np.exp(a[:,28:29]),
                           np.exp(a[:,29:30]),cfg.cost,cfg.tau,np.full((2,1),j))
            rate,_ = d.slope(a[:,:24].reshape(2,3,8).transpose(1,0,2),u,m)
            assert_allclose(x.rhs(a,u,cfg)[:,:24],rate.transpose(1,0,2).reshape(2,-1),atol=1e-14)

    def test_shadow_direction(self):
        y = x.init(2)
        y[:,1] = [.45,-.35]
        z,force = x.shadow(y,np.zeros((2,8)))
        self.assertTrue((z[:,0]>0.).all())
        f = np.exp(-.5*d.DT/x.REFERENCE.tau)
        for edge in (0,1,4):
            perturbed = y.copy()
            perturbed[:,16+edge] += 1.e-6*z[:,edge]/(1.+f)
            dv = (x.rhs(perturbed,0,x.REFERENCE)-x.rhs(y,0,x.REFERENCE))/1.e-6
            assert_allclose(dv,force[:,:,edge],atol=1e-10)
        # A residual opposite the proposed softening must hurt the score.
        z = np.ones((3,1,1))
        a = x.gate({"alignment":z,"power":z})
        b = x.gate({"alignment":-z,"power":z})
        self.assertGreater(a[1,0,0],a[0,0,0])
        self.assertLess(b[1,0,0],b[0,0,0])

    def test_causal_and_independent(self):
        changed = self.e.observed.copy()
        changed[55:] += .15
        e = replace(self.e,observed=changed)
        rec = x.fit(e,trace=True)[2]
        assert_array_equal(self.q[:56],x.gate(rec)[:56])
        self.assertGreater(abs(self.q[56]-x.gate(rec)[56]).max(),1.e-8)
        assert_array_equal(self.q[0],np.full_like(self.q[0],expit(-2.)))
        assert_array_equal(rec["innovation"][:55],self.ref[2]["innovation"][:55])
        # Current sample may change the residual, never that tick's displacement.
        assert_array_equal(rec["power"][:56],self.ref[2]["power"][:56])
        order = np.random.default_rng(1).permutation(len(self.q[0]))
        remixed = d.Evidence(self.e.torque[:,order],self.e.observed[:,order])
        ref = x.reference(remixed,SITE_P)
        assert_array_equal(x.gate(ref[2]),self.q[:,order])
        bank,meta,_ = x.bank(remixed,ref,*self.settings["bank"],SITE_P,reverse=True)
        assert_array_equal(bank,self.arms["bank"].reshape(len(order),3,3,40)[order])
        assert_array_equal(meta["posterior"],self.meta["posterior"][order])
        assert_allclose(meta["posterior"].sum(1),1.,atol=1e-14)

    def test_continuous_balance_and_integration(self):
        cfg = p.C("live",1.,.12,6.)
        y = self.logs["release"][:,:2]
        u = .45*self.e.torque[43,:2]
        q = self.q[61,:2]
        dy,power = w.slope(y,u,cfg,q,account=True)
        h = 1.e-5
        diff = (p.score(y+h*dy,cfg)-p.score(y-h*dy,cfg))/(2*h)
        assert_allclose(diff,-power[0]+power[1:].sum(0),atol=4.e-9)
        def ode(t,z):
            return w.slope(z.reshape(y.shape),u,cfg,q)[0].ravel()
        ref = solve_ivp(ode,[0,d.DT],y.ravel(),method="DOP853",rtol=1e-12,atol=1e-14)
        self.assertTrue(ref.success)
        end = ref.y[:,-1].reshape(y.shape)
        errors = []
        for steps in (2,4):
            v = y
            for _ in range(steps):
                v,_ = w.step(v,u,cfg,q,d.DT/steps)
            errors.append(abs(v-end).max())
        self.assertLess(errors[0],1.e-7)
        self.assertLess(errors[1],errors[0]/10.)
        checks.physical(self.arms,self.logs,self.meta)

    def test_scalar_budget_and_gate_only(self):
        y = self.logs["release"]
        cfg = p.C("live",1.,.12,6.)
        g = self.q[67]
        direct,_ = w.slope(y,0.,cfg,g)
        scalar,_ = w.slope(y,0.,cfg,g,scalar=True)
        assert_allclose(scalar[2].sum(1),direct[2].sum(1),atol=1.e-14)
        assert_array_equal(scalar[:2],direct[:2])
        for j,t in enumerate(("shared","instant"),start=1):
            changed = w.pair_gate(self.q,j)
            assert_array_equal(changed[:,::6],self.q[:,2*j::6])
            assert_array_equal(w.pair_gate(changed,j),self.q)
            fork = self.arms["gate_"+t]
            assert_array_equal(fork[:,3-j],self.arms["guided"][:,3-j])
            self.assertGreater(abs(fork[:,0]-self.arms["guided"][:,0]).max(),1.e-8)
            self.assertGreater(abs(fork[:,0]-self.arms["guided"][:,j]).max(),1.e-8)
        assert_array_equal(self.arms["guided"],self.arms["restored"])

    def test_matches_predecessor_and_controls(self):
        cfg = Config(*self.settings["guided"])
        for law,previous in (("live","scaled"),("rational","scaled_rational")):
            a = w.predict(self.e,cfg,np.ones_like(self.q),SITE_P,law=law)
            b = p.predict(self.e,p.C(previous,cfg.scale,cfg.drag,cfg.tau),SITE_P)
            assert_array_equal(a,b)
        config = p.C("relax",.75,.12,6.)
        assert_array_equal(c.simple(self.e,config,np.ones_like(self.q),SITE_P,2),
                           p.predict(self.e,config,SITE_P))
        assert_array_equal(self.arms["force_only"][:,0],self.arms["force_only"][:,1])
        assert_array_equal(self.arms["blind"][:,0],self.arms["blind"][:,2])
        y,_ = w.drive(self.e,cfg,np.zeros_like(self.q))
        assert_allclose(y[2],1.,atol=1.e-14)

    def test_select_budget_ties_and_cap(self):
        for n in c.FAMILIES:
            self.assertEqual(len(set(c.grid(n))),12)
        def make(i,f):
            return c.candidate([i,6.],dict(side=[float(i)],difference_shared=[.2],
                difference_instant=[.4],balanced_shared=[.01],balanced_instant=[f]))
        example = [make(i,.36 if i<2 else .25) for i in range(12)]
        selected = c.select(example)
        self.assertEqual(selected["index"],2)
        self.assertEqual(selected["unconstrained"],0)
        self.assertAlmostEqual(example[2]["objective"],2.4)
        self.assertEqual(c.select([make(i,.26) for i in range(12)])["index"],0)
        self.assertRaises(ValueError,c.select,example[:9])

    def test_exchange_statistics_and_refinement(self):
        src,r = judge.metrics(self.truth,self.arms)
        for t in ("shared","instant"):
            assert_array_equal(r["blind"]["cross_"+t],r["blind"]["own_"+t])
            self.assertTrue((r["zero"]["balanced_"+t]>=0.).all())
        a = np.array([0.,0.,1.,2.])
        pair = s.pair(a,np.ones_like(a))
        self.assertEqual((pair["wins"],pair["near_ties"],pair["reverse"]),(2,1,1))
        self.assertEqual(pair["p"],11/16)
        true = judge.summary(src,r)
        self.assertEqual(len(true["comparisons"]),62)
        self.assertEqual(s.finalize(true,true)["changed_comparisons"],{})
        base = dict(comparisons={"first":{"passed":True}},gates={"one":True},verdict="PASS")
        fine = dict(base,comparisons={"first":{"passed":False}})
        out = s.finalize(base,fine)
        self.assertEqual(out["verdict"],"WITHHELD (step sensitivity)")
        self.assertIsNone(out["gates"]["one"])

    def test_serialized_numeric_roundtrip(self):
        def copy(a):
            with np.load(BytesIO(arrays(a)),allow_pickle=False) as archive:
                return dict(archive)
        logs,meta = copy(self.logs),copy(self.meta)
        a,b = judge.metrics(copy(self.truth),copy(self.arms))
        self.assertEqual(code(judge.table(a,b)),code(judge.table(*judge.metrics(self.truth,self.arms))))
        checks.physical(copy(self.arms),logs,meta)
        self.assertEqual(code(checks.timing(logs,meta,SITE_P)),
                         code(checks.timing(self.logs,self.meta,SITE_P)))
        self.assertEqual(study.HERE,Path(__file__).resolve().parent)


if __name__=="__main__":
    unittest.main()
