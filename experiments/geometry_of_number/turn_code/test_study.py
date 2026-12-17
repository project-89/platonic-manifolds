"""R-U7 fixtures. No held-out write, cue or latency is simulated here."""
import unittest
from unittest.mock import patch

import numpy as np

from ..directional import study as before
from ..living.run import encode
from . import score, study as u


class TurnTests(unittest.TestCase):
    def test_midpoints(self):
        for value,label,radius in [(7,0,2),(3,1,2),(-3,2,2),(-7,3,2),
                                    (0,-1,0),(5,-1,0),(-5,-1,0)]:
            self.assertEqual(score.classify(value,5,2),(label,radius))
        self.assertEqual(score.classify(0,5,5),(-1,0))
        self.assertEqual(score.classify(2,2,4),(2,2))
        for x in [-9.,-4.,-1.,1.,4.,9.]:
            self.assertEqual(score.classify(x,5,1)[0],score.classify(x,5,3)[0])

    def test_decision_isolation(self):
        v = np.array([[.009,.001,-.001,-.009,.005,-.005,.004,-.004,0.]])
        a = score.rows(v,(.005,.004))
        self.assertEqual(score.totals(a)["robust"],2)
        v[0,4:8] = [.002,-.002,.007,-.007]
        b = score.rows(v,(.005,.004))
        self.assertEqual([r["guess"] for r in a],[r["guess"] for r in b])
        self.assertNotEqual([r["local"] for r in a],[r["local"] for r in b])
        records=[dict(r,wait=i) for i,rs in enumerate((a,b)) for r in rs]
        self.assertTrue(score.witness(records,True)["ambiguous"])

    def test_fork_and_idle(self):
        T=np.arange(4)[:,None]^np.arange(4)
        L=u.rot.layout(T)
        k=np.linspace(1.,1.3,16).reshape(1,16)
        _,direct=u.rot.evolve(L,u.rot.initial(1,4),k,3/4)
        np.testing.assert_allclose(u.idle(k,3,4,1),direct,atol=1e-13,rtol=0)
        for name,mean in u.MEANS.items():
            new=u.shift(k,name)
            self.assertAlmostEqual(float(np.mean(new)),mean)
            np.testing.assert_allclose(np.diff(new),np.diff(k),atol=1e-14)

    def test_long_delay_resolution(self):
        data=dict(table=np.arange(4)[:,None]^np.arange(4),sites=np.array([[1,2,3]]),
                  patterns=np.asarray(u.PATTERNS))
        for mode,ordinary in [("live",1),("fine",2)]:
            for wait,factor in [(3,1),(192,2)]:
                with patch.object(u,"slot",return_value={"K":[np.ones((9,16))]}) as mock:
                    u.finish(data,mode,np.ones((3,16)),"natural",wait)
                    self.assertEqual(mock.call_args.args[-1],ordinary*factor)

    def test_two_slot_parity(self):
        data=dict(table=np.arange(4)[:,None]^np.arange(4),sites=np.array([[1,2,3]]),
                  patterns=np.asarray(u.PATTERNS))
        jobs=np.array([[0,0,a,b] for a,b in u.PATTERNS])
        with patch.object(u,"WAITS",(3,)), patch.object(u,"CROSS",()):
            p=u.prefix(data,"live")
            out=u.finish(data,"live",p["wait_3"],"natural",3)
            compare=before.write(u.rot.layout(data["table"]),data["sites"],jobs,3,"live")
            np.testing.assert_allclose(out["K"][-1],compare["K"][-1],atol=2e-14,rtol=0)
            np.testing.assert_allclose(out["q"][-2],compare["q"][-2],atol=2e-14,rtol=0)
            score.audit_prefix(data,"live",p)
            values=score.audit_end(data,"live",p,out,3,"natural")[1]
            encode(score.rows(values,[.1,.05]))


if __name__=="__main__":
    unittest.main()
