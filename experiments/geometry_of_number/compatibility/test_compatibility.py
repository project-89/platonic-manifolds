"""Small examples only, separate from the locked unseen size."""
from itertools import combinations
import unittest

import numpy as np

from ..role_blind import probe, study
from . import reader as r, run, score, world


class Checks(unittest.TestCase):
    def test_paths_and_ordinary_legality(self):
        for d in (4, 5):
            n = 2**d-1
            for seed in range(3):
                ids = np.random.default_rng(seed).permutation(n)
                events = np.sort(ids[world.strata(d)["ordinary"]-1], axis=1)
                lookup = study.incidence(n, events)
                answers = r.predict(lookup)
                a,b = np.triu_indices(n, 1)
                self.assertTrue(np.array_equal(answers["status"][a,b], (lookup[a,b] >= 0)))
                self.assertEqual(set(answers["hubs"]), set(ids[[2**i-1 for i in range(d)]+[n-1]]))
                self.assertTrue(np.all(answers["marks"] >= 0))
                self.assertTrue(np.all(answers["gated"][a,b] == -1))
                self.assertTrue(np.all(answers["offer"][a,b][lookup[a,b] < 0] >= 0))

    def test_ambiguous_bits_stay_unknown(self):
        incomplete = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1]])
        packed = r.profiles(incomplete)
        self.assertTrue(np.all(packed[1] == r.UNKNOWN))
        self.assertTrue(np.all(r.classify(packed, []) == r.UNKNOWN))
        self.assertEqual(r.classify(packed, [packed[0, 2]])[1, 0], r.UNKNOWN)
        empty = r.predict(study.incidence(15, np.empty((0,3), dtype=int)))
        self.assertTrue(np.all(empty["status"] == r.UNKNOWN))

    def test_other_landmarks_and_joint_cells(self):
        # Testing all roots of a smaller cube exercises inversion and side swaps.
        signatures = np.array([[(k >> j) & 1 for j in range(5)] for k in range(1,16)])
        code = r.profiles(signatures)
        for i in range(5):
            reoriented = signatures ^ signatures[:,i,None]
            self.assertTrue(np.array_equal(r.profiles(reoriented), code))
        for x,y in combinations(range(1,16),2):
            z = x ^ y
            self.assertEqual(code[x-1,y-1], code[y-1,z-1])

    def test_real_probe_recovery(self):
        sensors = {}
        for name, (eta, steps) in run.prior.MODES.items():
            raw = probe.simulate(eta, steps)
            sensors[name] = raw["force"], probe.signal(raw, bool(eta))
        events = world.strata(4)["ordinary"][:-4]-1
        jobs = run.observe(15, events, sensors)
        self.assertTrue(np.array_equal(jobs["lookup"], study.incidence(15,events)))
        self.assertTrue(np.array_equal(jobs["gated"], np.where(jobs["status"] == 0,-1,jobs["offer"])))

    def test_catalogue_switch(self):
        profile = np.array([[12,77,54,-1]])
        a, b = r.classify(profile, [12,77]), r.classify(profile, [12,54])
        self.assertEqual(a.tolist(), [[1,1,0,-1]])
        self.assertEqual(b.tolist(), [[1,0,1,-1]])

    def test_exact_threshold_and_ties(self):
        scores = np.array([3,3,2,1,4,3,2,2,0])
        t = np.arange(len(scores)) < 4
        for k, value in enumerate([0.,1.5,2.,4.,4.]):
            self.assertEqual(score.matched(scores,t,~t,k), value)
