"""Practice-only checks of the post-run motion and force interventions."""
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import d, p, Config, SITE_T, PRACTICE
import carry
import estimator as x
import writer as w


class Restarts(unittest.TestCase):
    def test_practice_restarts(self):
        # Use the same readout geometry as the archived forks, on practice seeds.
        e,private = d.listen(PRACTICE[:3],SITE_T)
        truth,snap,_ = d.measure(private,SITE_T)
        reduced = carry.local(snap)
        m = carry.material(private.rows)
        y,work = carry.source_fork(reduced,m,d.STEPS)
        assert_allclose(y,truth["free"][:,0],atol=1.e-13,rtol=0.)
        stopped = carry.transplant(reduced,0.)
        z,_ = carry.source_fork(stopped,m,d.STEPS)
        assert_allclose(z,truth["rest"][:,0],atol=1.e-13,rtol=0.)
        assert_array_equal(stopped[2],reduced[2])
        self.assertLess(abs(work[-1]).max(),2.e-6)
        cfg = Config(.55,6.)
        q = x.gate(x.fit(e,trace=True)[2])
        release,_ = w.drive(e,cfg,q)
        expected,log = w.free(release,cfg,SITE_T,account=True)
        start = carry.local(log["snapshots"])
        y,work = carry.writer_fork(start,cfg,p.STEPS,False)
        assert_allclose(y,d.layout(expected)[:,0],atol=1.e-13,rtol=0.)
        changed,w2 = carry.writer_fork(start,cfg,p.STEPS,True)
        self.assertGreater(abs(changed-y).max(),1.e-6)
        self.assertLess(abs(w2[-1]).max(),1.e-5)

    def test_external_torque(self):
        rng = np.random.default_rng(577)
        y = rng.normal(size=(3,18,8))*.2
        y[2] += 1.
        u = rng.normal(size=y[0].shape)
        c = p.C("live",1.,.12,6.)
        slope,work = carry.forced_rhs(y,u,c,.55)
        old,old_work = p.old.derivative(y,u,c,account=True)
        assert_array_equal(slope[2],old[2])
        x = np.roll(y[0],-1,axis=1)-y[0]
        force = y[2]*x/np.sqrt(1.+.9*(x/.55)**2)
        assert_allclose(slope[1],u-c.drag*y[1]+force-np.roll(force,1,axis=1),atol=1.e-14)
        assert_allclose(work[0]-old_work[0],work[3],atol=1.e-14)


if __name__=="__main__":
    unittest.main()
