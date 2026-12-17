import unittest
import numpy as np
from . import probe, study as s


class RoleBlindTests(unittest.TestCase):
    def test_missing_and_impostor(self):
        # Hand examples with three overlapping observations and one unused address.
        triples = np.array([[0,3,4], [1,3,5], [2,4,5]])
        link = s.incidence(7, triples)
        ans, counts = s.read(link)
        self.assertEqual(ans[0,1], 2)
        self.assertEqual(counts[0,1], 1)
        self.assertEqual(ans[0,6], -1)
        self.assertEqual(ans[0,3], -1)
        self.assertTrue(np.array_equal(ans, ans.T))
        # These same events can be the pairs of singletons and their unions.
        # Two doubletons need not belong to any event.
        self.assertEqual(3 & 5, 1)

    def test_permutation(self):
        ids = np.array([6,3,0,5,1,2,4])
        events = np.array([[0,3,4], [1,3,5], [2,4,5]])
        ans, _ = s.read(s.incidence(7, s.canonical(ids[events])))
        self.assertEqual(ans[ids[0],ids[1]], ids[2])

    def test_reject_duplicate(self):
        with self.assertRaises(ValueError):
            s.incidence(5, [[0,1,2], [0,1,3]])

    def test_foreground(self):
        w = s.world(3, 30)
        self.assertEqual(len(w["events"]), 6)
        outputs = s.new_root(w["ids"], w["roles"])
        self.assertTrue(all(len(set(row)) == 3 for row in outputs.T))
        self.assertTrue(np.array_equal(outputs[0], w["roles"][:,2]))

    def test_pulse_identity(self):
        events = np.array([[0,1,4], [0,2,3], [2,4,5]])
        for eta in (0,1):
            sim = probe.simulate(eta,32)
            gains = probe.signal(sim, eta)
            pulse, mixed, _ = probe.measure(6, events, sim["force"], gains)
            link = s.incidence(6,events)
            self.assertTrue(np.array_equal(probe.recover(mixed),link))
            self.assertTrue(np.array_equal(np.abs(pulse)>probe.DETECT, link>=0))
            self.assertEqual(mixed[0,2,4], 0.)
            self.assertEqual(mixed[2,4,5], gains["mixed"])
