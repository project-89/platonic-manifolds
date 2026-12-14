"""Tiny deterministic controls. These use no molecular outcomes."""
import unittest

import numpy as np

from zero_nn.procrustes import fit_rigid_procrustes
from experiments.molecular_2d_alignment.align import Alignment, BRIDGE, LLM, PRIMARY, frame, project, rotate, score
from experiments.molecular_2d_alignment.study import schedule


class TestAlignment(unittest.TestCase):
    def test_cached_frame(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(52, 21))
        y = rng.normal(size=(52, 15))
        a, b = frame(project(x[:40], x[40:]), 9)
        c, d = frame(project(y[:40], y[40:]), 9)
        chart = fit_rigid_procrustes(x[:40], y[:40], d_proj=9)
        np.testing.assert_allclose(b @ rotate(a, c), chart.transform_source(x[40:]), atol=1e-12)
        np.testing.assert_allclose(d, chart.project_target(y[40:]), atol=1e-12)

    def test_composition(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(92, 10))
        targets = {t: x @ np.linalg.qr(rng.normal(size=(10, 10)))[0] + rng.normal(size=10)
                   for t in (*PRIMARY, "mech", "mech_random")}
        mech = np.arange(len(x))
        mech[80:83] = -1
        mech[83] = 84
        tr, te = np.arange(80), np.arange(80, 92)
        data = Alignment(targets, tr, te, np.triu_indices(12, 1), mech, 7)
        data.measure("live/80/10", x[tr], x[te], 80, [10])
        for target in (*LLM, BRIDGE, *("via_" + k for k in LLM)):
            result = data.records["live/80/10/80/10/" + target]
            self.assertEqual(result["ahead"], [0]*12)
            self.assertEqual(result["swaps"], "2"*66)
        self.assertEqual(len(data.records["live/80/10/80/10/mech"]["swaps"]), 35)

    def test_full_target_cosine(self):
        # Compare scoring in the chart with lifting every prediction first.
        rng = np.random.default_rng(15)
        x = rng.normal(size=(52, 30))
        y = rng.normal(size=(52, 63))
        fit = project(y[:40], y[40:])
        mu = y[:40].mean(0)
        _, _, vt = np.linalg.svd(y[:40] - mu, full_matrices=False)
        norm = np.linalg.norm(y[40:] - mu, axis=1, keepdims=True)
        for r in (8, 16, 24):
            a, b = frame(project(x[:40], x[40:]), r)
            c, _ = frame(fit, r)
            pred = b @ rotate(a, c)
            compact = pred @ (fit[1][:, :r] / norm).T
            lifted = (pred @ vt[:r]) @ ((y[40:] - mu) / norm).T
            np.testing.assert_allclose(compact, lifted, atol=1e-13)

    def test_ties_and_swap_order(self):
        x = np.eye(3)
        ij = np.triu_indices(3, 1)
        self.assertEqual(score(x[[1, 0, 2]], x, ij)["swaps"], "022")
        tied = score(np.ones_like(x), x, ij)
        self.assertEqual(tied["tied"], [3, 3, 3])
        self.assertEqual(tied["swaps"], "111")

    def test_schedule(self):
        self.assertEqual(list(schedule(768, 256))[-1], (768, (16, 32, 64, 128, 256)))
        for n in (128, 256, 512, 768, 1280):
            for d in (16, 32, 64, 128, 256):
                for m, widths in schedule(n, d):
                    self.assertLessEqual(m, min(n, 768))
                    self.assertLessEqual(max(widths), min(m//2, d))


if __name__ == "__main__":
    unittest.main()
