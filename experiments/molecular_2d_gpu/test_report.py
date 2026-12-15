"""Synthetic checks for the independent, NumPy-only ladder reader."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .report import ARMS, N, credit, report
else:
    from report import ARMS, N, credit, report


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, size, sign=1, bundle="a", invalid=False):
        p = self.root / str(size)
        p.mkdir()
        meta = dict(size=str(size), bundle_sha256=bundle*64, cut=7, device="cpu", commit="test")
        arms = sorted(ARMS)
        states = np.zeros((len(arms), N, 3, 3))
        states[arms.index("live")] = np.eye(3) * sign
        states[arms.index("live_donor")] = np.eye(3) * sign
        lengths = np.tile([1, 2, 3], (N, 1))
        mask = np.arange(3) < lengths[None, :, None, :, None]
        host = np.array([-2., -5., -8.])
        logp = (host + states)[..., None] * mask
        if invalid:
            logp[0, 0, 0, 0, 0] = np.nan
        np.savez(p / "scores.npz", scores=states, arms=arms, lengths=lengths, token_logp=logp)
        meta.update(scores_sha256=hashlib.sha256((p/"scores.npz").read_bytes()).hexdigest(), precision="BF16")
        (p/"run.json").write_text(json.dumps(meta))
        return p

    def test_ties(self):
        x = np.array([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.-1e-7]])
        self.assertAlmostEqual(credit(x, 1e-6), (.5 + 1/3 + .5)/3)
        self.assertAlmostEqual(credit(x, 1e-10), (.5 + 1/3)/3)

    def test_scores_and_scale(self):
        out = report([self.make(14), self.make(3, sign=-1)])
        large = out["models"]["14"]
        self.assertAlmostEqual(large["raw_name"]["arms"]["live"]["mean"], 1/3)
        self.assertEqual(large["gain"]["arms"]["live"]["mean"], 1.)
        self.assertNotIn("named", large["state"]["arms"])
        self.assertAlmostEqual(large["state"]["live_fp"]["mean"], 2/3)
        self.assertEqual(out["largest_minus_smallest"]["smallest"], "3")
        diff = out["largest_minus_smallest"]["state"]
        self.assertEqual(diff["live"], dict(mean=1., low=1., high=1.))
        self.assertEqual(diff["live_over_donor"], dict(mean=0., low=0., high=0.))

    def test_input_boundaries(self):
        p = self.make(1.5)
        self.assertIsNone(report([p])["largest_minus_smallest"])
        for dirs in ([p,p], [p,self.make(3, bundle="b")], [self.make(7, invalid=True)]):
            with self.assertRaises(ValueError):
                report(dirs)


if __name__ == "__main__":
    unittest.main()
