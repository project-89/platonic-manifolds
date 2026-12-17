"""Analytic fixtures and differential checks only. No study integrations."""
from unittest import TestCase
import numpy as np
from numpy.testing import assert_allclose
from .graph import inputs, ARMS
from .motion import system, unit, response
from ..cell_selection.study import frame, scores


class Transport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = inputs()
        cls.x = unit(np.random.default_rng(839).normal(size=(1,120,4)))
        cls.q = frame(cls.net["order"])[:,:4]*np.sqrt(30)

    def test_rewards(self):
        a,p = self.net["plain"],self.net["p"]
        x = self.x[0]
        def reward(s,x):
            return np.sum((s@x)*x)/2
        self.assertAlmostEqual(reward(self.net["complement"],x),
                               reward(a,x)+(120-np.sum(x.sum(0)**2))/2)
        self.assertAlmostEqual(reward(self.net["mirror"],x),2*reward(a,(x-x[p])/2))
        assert_allclose(self.q[p],-self.q,atol=1e-14)

    def test_reference(self):
        q = self.q
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
        self.assertLess(scores(self.net["plain"]/6,frame(self.net["order"]),q)["clock_error"],1e-12)
        lam = 3+3*np.sqrt(5)
        for name,eig in (("mirror",2*lam),("complement",1+lam)):
            s = self.net[name]
            assert_allclose(s@q,eig*q,atol=1e-12)
            assert_allclose(np.linalg.eigvalsh(s)[-4:],eig)
            field,capital,k = system(s,"shared",1)
            v,w = field(q[None],k)
            self.assertAlmostEqual(capital(q[None],k)[0],60*eig)
            self.assertGreater(w.min(),0)
            self.assertLess(abs(v).max(),1e-12)
        field,_,k = system(self.net["complete"],"shared",1)
        for spin in (q[None],self.x):
            self.assertLess(field(spin,k)[1].max(),-1.5/119)

    def test_sign_switch(self):
        h = np.where(np.arange(120)<self.net["p"],1,-1)
        for arm in ARMS:
            f,cf,k = system(self.net["flat"],arm,1)
            g,cg,_ = system(self.net["positive"],arm,1)
            x,y = self.x,self.x*h[:,None]
            a,b = f(x,k)
            c,d = g(y,k)
            assert_allclose(a*h[:,None],c,atol=1e-14)
            assert_allclose(b,d,atol=1e-14)
            assert_allclose(cf(x,k),cg(y,k))

    def test_ascent_and_clock(self):
        s = np.ones((7,7))-np.eye(7)
        s[0,1]=s[1,0]=-1
        x = self.x[:,:7]
        for arm in ARMS:
            field,F,k = system(s,arm,1)
            k *= .72
            v,w = field(x,k)
            if arm=="shared":
                assert_allclose(field(x,3*k)[0],3*v,atol=1e-14)
            eps = 1e-5
            def along(dt):
                return F(unit(x+dt*v),k+dt*w)
            df = (along(eps)-along(-eps))/(2*eps)
            m = 21 if arm=="shared" else 1
            assert_allclose(df,6*np.sum(v*v)+m*np.sum(w*w/response(k)),rtol=1e-8)
