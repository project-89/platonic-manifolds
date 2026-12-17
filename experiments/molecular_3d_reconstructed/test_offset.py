"""M3D-15. New stress geometries, nominal-only correction and reference tension rule."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import offset_atlas as atlas
from .opposed_atlas import arm_data


def example():
    rng = np.random.default_rng(320)
    t = rng.normal(size=45)
    b = rng.normal(size=25)
    b0 = rng.normal(size=4)
    w = np.array([np.roll([.1]*10+[0.]*15, i) for i in range(20)])
    return t, t[:25]+b, b0, {"response/live": w, "base/fixed": w[::-1]}


class Offset(TestCase):
    def test_geometry(self):
        self.assertEqual(len(atlas.split()["prior_geometries"]), 83)
        self.assertEqual(list(map(len, atlas.reference_rows())), [35]*3)
        for i, c in enumerate(atlas.queries()):
            origin = atlas.starts()[i//4]
            self.assertEqual(c["group"], origin["group"])
            dx = np.subtract(c["xyz"], origin["xyz"])
            d = (-.15, .15, -.25, .25)[i % 4]
            np.testing.assert_allclose(dx[:, 0], [-d, 0., -d], atol=1e-14)
        with patch.object(atlas, "queries", return_value=atlas.old.queries()), self.assertRaises(ValueError):
            atlas.split()

    def test_start_correction_is_local(self):
        t, k, b0, weights = example()
        first = atlas.forecasts(t, k, b0, weights)
        b0[1] += .2
        second = atlas.forecasts(t, k, b0, weights)
        self.assertEqual(first["beta"], second["beta"])
        self.assertEqual(first["p0"], second["p0"])
        for name in weights:
            self.assertEqual(first["pred"][name+"/uncal"], second["pred"][name+"/uncal"])
        for name in ("constant", "linear", "response/live/cal", "base/fixed/cal"):
            change = np.subtract(second["pred"][name], first["pred"][name])
            np.testing.assert_allclose(change, np.repeat([0, .2, 0, 0], 4), atol=1e-13)
        for j in (1, 2, 3):
            a = first["pred"][f"rotate{j}"]
            expected = np.roll(b0-[0., .2, 0., 0.]-first["p0"]["response/live"], j)
            np.testing.assert_allclose(a, first["pred"]["response/live/uncal"]+expected.repeat(4))

    def test_slope_uses_only_outer_changes(self):
        t, _, b0, weights = example()
        b = np.repeat(b0[0]+np.arange(5.), 5)-.25*t[:25]
        b[0::5] += 100.
        b[2::5] -= 80.
        k = t[:25]+b
        preds = atlas.forecasts(t, k, b0, weights)
        self.assertAlmostEqual(preds["beta"], -.25)
        np.testing.assert_allclose(preds["pred"]["linear"],
                                   t[29:]+b0.repeat(4)-.25*(t[29:]-t[25:29].repeat(4)))
        t[-1] += .7
        after = atlas.forecasts(t, k, b0, weights)
        self.assertEqual(after["beta"], preds["beta"])
        self.assertEqual(after["pred"]["linear"][:-1], preds["pred"]["linear"][:-1])
        with self.assertRaises(ValueError):
            atlas.tension_slope(np.zeros(25), b)

    def test_feature_parity_and_no_labels(self):
        rng = np.random.default_rng(227)
        obs = [dict(base=rng.normal(size=15).tolist(), static=rng.normal(size=3).tolist(),
                    stretch=rng.normal(size=3).tolist(), paired=rng.normal(size=18).tolist())
               for _ in range(45)]
        t = rng.normal(size=45).tolist()
        view = dict(obs=obs, tensions=dict(large=t))
        for arm in atlas.ARMS:
            x = atlas.features(view, "large", arm)
            if arm == "paired":
                np.testing.assert_array_equal(x[:, 0, :-1], [r["paired"] for r in obs])
            else:
                np.testing.assert_array_equal(x[:41], arm_data(obs[:41], t[:41], arm))
            np.testing.assert_array_equal(x[:, 0], x[:, 1])
            np.testing.assert_array_equal(x[:, 0, -1], t)
