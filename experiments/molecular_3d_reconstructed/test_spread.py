"""M3D-13. Design balance, slot substitutions, and synthetic held-out isolation."""

from copy import deepcopy
from functools import partial
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import spread_atlas as sa
from .native_run import encode
from .spread_score import assess
from .tension_score import PRIMARY


def views():
    rng = np.random.default_rng(137)
    rows = sa.cases()+sa.additions()+sa.queries()
    measurements = {r["id"]: dict(base=rng.normal(size=15).tolist(),
                    static=rng.normal(size=3).tolist(), stretch=rng.normal(size=3).tolist())
                    for r in rows}
    t = {r["id"]: float(rng.normal()) for r in rows}
    k = {r["id"]: float(rng.normal()) for r in rows[:-16]}
    result = {}
    for lib, ref in sa.libraries().items():
        ids = [r["id"] for r in ref+sa.queries()]
        result[lib] = dict(obs=[measurements[i] for i in ids],
                           tensions={l: [t[i] for i in ids] for l in sa.LEVELS},
                           labels={l: [k[i] for i in ids[:25]] for l in sa.LEVELS})
    return result


class Spread(TestCase):
    def test_reference_design(self):
        libs = sa.libraries()
        self.assertEqual(libs["original"], sa.cases())
        self.assertEqual(len(sa.additions()), 10)
        for lib, rows in libs.items():
            scales = np.array([int(c["id"].split("-")[1]) for c in rows]).reshape(5, 5)
            desired = [92, 84 if lib in ("compressed", "wide") else 96,
                       100, 116 if lib in ("stretched", "wide") else 104, 108]
            np.testing.assert_array_equal(scales, np.tile(desired, (5, 1)))
            self.assertEqual([r["Z"] for r in rows], [r["Z"] for r in sa.cases()])
            if lib in ("original", "wide"):
                self.assertEqual(scales.mean(), 100.)
                self.assertEqual(scales.var(), 32 if lib == "original" else 128)

    def test_compositions(self):
        sa.split()
        q = sa.queries()
        self.assertEqual([sum(r["Z"])-r["charge"] for r in q], [22]*8+[14]*8)
        self.assertEqual([r["id"] for r in q],
                         [f"{g}-{s}" for g in ("FCN", "FCO", "HCC", "NNH") for s in (90, 96, 100, 108)])
        for z in ([8, 8, 6], [7, 7, 7]):
            altered = [dict(r, Z=z) for r in q[:4]]+q[4:]
            with patch.object(sa, "queries", return_value=altered), self.assertRaises(ValueError):
                sa.split()

    def test_blind_replay(self):
        rows = views()
        with patch.object(sa, "solve", partial(sa.solve, budget=4)):
            maps = sa.fit(rows)
            self.assertEqual(encode(maps), encode(sa.fit(rows, reverse=True)))
            altered = deepcopy(rows)
            altered["wide"]["labels"]["large"][0] += 1.
            self.assertEqual(encode(maps), encode(sa.fit(altered)))
        p = sa.blind(rows, maps)
        alt = sa.blind(altered, maps)
        self.assertEqual(alt["small"], p["small"])
        self.assertEqual(alt["large"]["original"], p["large"]["original"])
        self.assertNotEqual(alt["large"]["wide"]["pred"][PRIMARY], p["large"]["wide"]["pred"][PRIMARY])
        frozen = encode(p)
        encode(assess(p["large"], [1., -1.]*8))
        self.assertEqual(frozen, encode(p))

    def test_query_isolation(self):
        rows = views()
        q = deepcopy(rows)
        q["wide"]["obs"][-1]["stretch"][0] += 10.
        with patch.object(sa, "solve", partial(sa.solve, budget=4)):
            before, after = [sa.fit(x)["fits"]["large"]["wide"] for x in (rows, q)]
        self.assertEqual(before["static"], after["static"])
        a, b = before["response"], after["response"]
        self.assertEqual(a["anchors"], b["anchors"])
        self.assertEqual(a["weights"]["live"][:-1], b["weights"]["live"][:-1])
        self.assertNotEqual(a["weights"]["live"][-1], b["weights"]["live"][-1])
