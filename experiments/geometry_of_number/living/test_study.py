"""Separate development graphs and seeds, never used in the assessment."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from . import evaluate as ev, run, study
from .worlds import incidence


class Study(unittest.TestCase):
    def test_no_answer_without_change(self):
        d = np.zeros((2, 4))
        truth = np.array([2, 3])
        self.assertEqual(ev.grade(d, truth)["ties"], 2)
        d[0] = [.4, .2, .1, .7]
        self.assertEqual(ev.grade(d, truth)["correct"], 1)
        self.assertEqual(ev.grade(d, truth, forced=True)["absent"], 1)
        self.assertEqual(ev.grade(d, truth, forced=True)["correct"], 0)

    def test_site_response_and_clones(self):
        B = incidence(4, np.array([[1, 2, 3], [0, 0, 1], [1, 0, 2]]))
        times = [0., .3, 1.2]
        raw = study.impulses(B, times)
        for arm in ("live", "matched", "fixed"):
            d = ev.derivative(raw[arm+"_x"])[2]
            np.testing.assert_allclose(d, ev.spectral(B, raw[arm+"_tau"][:,0]), atol=1e-6)
        x, k = raw["live_x"][0], raw["live_k"][0]
        a, b = x.copy(), k.copy()
        study.evolve(B, x, k, times, eta=0)
        alternate = study.evolve(B, x, k, times)
        for key in alternate:
            np.testing.assert_array_equal(alternate[key], raw["live_"+key])
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, k)

    def test_replay_and_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            run.trial(folder, "dev", study.panel, (3, 3), 130, 23, 7)
            raw = run.read(folder, "dev")
            record = ev.probe_summary(raw)
            self.assertTrue(record["pass"], record)
            # The instantaneous response is I. The inputs tie unless they
            # coincide. A square picks that same input, which is always wrong.
            initial = record["motion"][0]["scores"]["live"]
            self.assertEqual(initial["correct"], 0)
            self.assertEqual(initial["ties"], int(np.sum(raw["test"][:, 0] != raw["test"][:, 1])))
            self.assertEqual(record["motion"][-1]["scores"]["cosine"]["ties"], 7)
            self.assertEqual(record["motion"][-1]["scores"]["matched"]["correct"],
                             record["motion"][-1]["scores"]["live"]["correct"])
            self.assertEqual(record, ev.probe_summary(run.read(folder, "dev")))

    def test_rephasing(self):
        self.assertTrue(ev.sym_summary(study.symmetry(4, 239))["pass"])
