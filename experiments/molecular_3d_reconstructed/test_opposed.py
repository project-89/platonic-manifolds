"""M3D-14. Design balance, insertion parity and test isolation before measurement."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import opposed_atlas as oa
from .native_run import encode
from .response_atlas import solve as previous_solve


class Opposed(TestCase):
    def test_geometry(self):
        rows = oa.split()
        self.assertEqual(len(rows["previous"]), 67)
        self.assertEqual(len(oa.additions()), 22)
        self.assertEqual(len(oa.archive()[0]), 13)
        for lib in oa.libraries().values():
            self.assertEqual(len(lib), 25)
        for name, ref in oa.libraries().items():
            c = np.array([np.diff(np.array(r["xyz"])[:, 0]) for r in ref]).reshape(5, 5, 2)
            np.testing.assert_allclose(c.mean(1), c[:, 1])
            delta = c[:, 4]-c[:, 3]
            np.testing.assert_allclose(delta[:, 0], .52)
            np.testing.assert_allclose(delta[:, 1], .52 if name == "together" else -.52)
        q = oa.queries()
        self.assertEqual([r["group"] for r in q], [g for g in ("FCN","FCO","HCC","NNH") for _ in range(4)])
        for i, r in enumerate(q):
            a, b = oa.TEST[r["group"]][2:]
            d = (-.1, .1, -.2, .2)[i % 4]
            np.testing.assert_allclose(np.diff(np.array(r["xyz"])[:, 0]), [a+d, b-d])
        with patch.object(oa, "queries", return_value=oa.previous_test()), self.assertRaises(ValueError):
            oa.split()
        bad = [dict(c, Z=[7, 7, 8]) for c in q[:4]]+q[4:]
        with patch.object(oa, "queries", return_value=bad), self.assertRaises(ValueError):
            oa.split()

    def test_pair_order(self):
        for r in oa.archive()[0]:
            fields = oa.visible(r, oa.audit_log())
            p = np.asarray(oa.paired_features(r, fields)).reshape(6, 3)
            self.assertTrue(np.all(np.diff(p[0]) > 0))
            np.testing.assert_array_equal(np.sort(p, 1).ravel(), fields["base"]+fields["stretch"])

    def test_strength_match_and_parity(self):
        rng = np.random.default_rng(429)
        r, q = rng.normal(size=(25, 2, 19)), rng.normal(size=(16, 2, 19))
        perm = oa.derangement(25, oa.SHUFFLE)
        prior = previous_solve(r, q, oa.SEED, perm, budget=4)
        x = oa.solve(r, q, perm, budget=4)
        for key in oa.ORIGINAL:
            self.assertEqual(prior["weights"][key], x["weights"][key])
        e, k = np.array(x["edges"]), np.array(x["final"])
        match = e * np.array(x["gain"])[:, None]
        np.testing.assert_allclose(match.sum(1), k.sum(1), atol=1e-12, rtol=0)
        self.assertGreater(np.linalg.norm(match-k), 1e-6)
        q[-1, :, 0] += .4
        changed = oa.solve(r, q, perm, budget=4)
        self.assertEqual(x["anchors"], changed["anchors"])
        for key in oa.METHODS:
            self.assertEqual(x["weights"][key][:-1], changed["weights"][key][:-1])
            self.assertNotEqual(x["weights"][key][-1], changed["weights"][key][-1])

    def test_order_and_blindness(self):
        rng = np.random.default_rng(823)
        obs = [dict(base=rng.normal(size=15).tolist(), static=rng.normal(size=3).tolist(),
                    stretch=rng.normal(size=3).tolist(), paired=rng.normal(size=18).tolist())
               for _ in range(41)]
        view = dict(obs=obs, tensions={l: rng.normal(size=41).tolist() for l in oa.LEVELS},
                    labels={l: rng.normal(size=25).tolist() for l in oa.LEVELS})
        rows = {k: deepcopy(view) for k in oa.LIBRARIES}
        rows["opposed"]["obs"][0]["base"][0] += .5
        maps = oa.fit(rows, budget=3)
        pred = oa.blind(rows, maps)
        rows["opposed"]["labels"]["large"][0] += 1.
        self.assertEqual(encode(maps), encode(oa.fit(rows, reverse=True, budget=3)))
        alt = oa.blind(rows, maps)
        self.assertEqual(pred["small"], alt["small"])
        self.assertEqual(pred["large"]["together"], alt["large"]["together"])
        self.assertNotEqual(pred["large"]["opposed"], alt["large"]["opposed"])
