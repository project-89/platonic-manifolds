"""M3D-05. Synthetic trajectories only. Safe before locking a real run."""

import unittest

import numpy as np

from . import native_atlas as native
from .native_paths import integrate
from .native_summary import FAMILIES, IMAGES
from .transition_atlas import holdout, similarities, train_targets
from .transition_states import states
from .transition_summary import ARMS, METHODS, TARGETS, summarize


def fixture():
    rng = np.random.default_rng(12)
    xyz = rng.normal(size=(7, 4, 3))
    x = rng.uniform(.3, .98, (7, 2, 4))
    s = np.cumsum(np.arange(1., 8.)) / 256
    return s, xyz, x


def trial():
    paths, folds, features = [], [], {}
    for rid, n in IMAGES.items():
        family = next(f for f, ids in FAMILIES.items() if rid in ids)
        grid = np.arange(n, dtype=float)
        paths.append(dict(id=rid, family=family, s=grid, force=grid, energy=-2 * grid))
        empty = np.zeros((n - 2, 2, 2, 12))
        features[rid] = dict(one=empty, live=empty.copy())
        features[rid]["live"][1, 0, 1, -1] = .3
    for i, (family, ids) in enumerate(FAMILIES.items()):
        n = 2 * sum(IMAGES[r] - 2 for r in ids)
        votes = {key: dict(capped=[False] * n) for key in METHODS}
        predictions = {key: {rid: np.zeros((IMAGES[rid] - 2, 2, 2)) for rid in ids}
                       for key in METHODS}
        for rid in ids:
            predictions["live/atlas"][rid][:, :, 0] = [1., -1.]
        folds.append(dict(family=family, train=[r for r in IMAGES if r not in ids], test=ids,
                          seed=native.SEED+i, predictions=predictions, votes=votes))
    return dict(tier="fixture", pre_run_bundle_sha256="test", paths=paths, folds=folds,
                states=features)


class TransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.k = states("R1", *fixture())

    def test_prefix_isolation(self):
        for direction, suffix in enumerate((slice(4, None), slice(0, 3))):
            s, xyz, x = fixture()
            xyz[suffix] *= 7
            x[suffix] *= .7
            s[suffix] += .2 if direction == 0 else -.2
            altered, _ = states("R1", s, xyz, x)
            for arm in ARMS:
                np.testing.assert_array_equal(self.reference[arm][2, direction],
                                              altered[arm][2, direction])

    def test_rigid_changes_and_consistent_atom_relabeling(self):
        s, xyz, x = fixture()
        xyz = xyz[:, [1, 3, 2, 0], :] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        b, _ = states("R1", s, xyz + np.arange(len(s))[:, None, None], x)
        np.testing.assert_allclose(b["live"], self.reference["live"], atol=1e-12, rtol=0)

    def test_last_interval_is_matched_in_both_directions(self):
        s, xyz, x = fixture()
        a = self.reference
        self.assertEqual(set(a), set(ARMS))
        np.testing.assert_array_equal(a["clamp"], a["one"])
        np.testing.assert_array_equal(a["one"][..., :-1], a["live"][..., :-1])
        self.assertGreater(np.max(abs(a["one"] - a["live"])), .001)
        for d, stride in enumerate((1, -1)):
            for i in range(1, len(x)-1):
                j = i - stride
                h = abs(s[i] - s[j])
                cell = a["live"][i-1, d]
                np.testing.assert_array_equal(cell[:, 5], (x[i, :, 0] - x[j, :, 0]) / h)
                np.testing.assert_array_equal(cell[:, 9], x[j, :, 1])
                np.testing.assert_array_equal(cell[:, 10], x[j, :, 3])
                np.testing.assert_array_equal(cell[:, 11], self.k[d, i])
                step = integrate(s[[j, i]], x[[j, i], :, 1], x[j, :, 3], 500)
                np.testing.assert_array_equal(step[1], a["one"][i-1, d, :, -1])
                if j == 0 or j == len(x)-1:
                    np.testing.assert_array_equal(step[1], cell[:, -1])

    def test_only_older_history_changes(self):
        s, xyz, x = fixture()
        x[1, :, 1] = .1
        other, _ = states("R1", s, xyz, x)
        for arm in ("last", "motion", "one", "previous"):
            np.testing.assert_array_equal(other[arm][2, 0], self.reference[arm][2, 0])
        self.assertFalse(np.array_equal(other["live"][2, 0], self.reference["live"][2, 0]))
        # Up to three past intervals there are no two older interiors to permute.
        for d, order in enumerate((slice(None, 3), slice(-3, None))):
            np.testing.assert_array_equal(self.reference["shuffle"][order, d],
                                          self.reference["live"][order, d])

    def test_signed_outcomes_on_nonuniform_grid(self):
        p = dict(s=[-3., -1., 0., 3.], energy=[1., 5., 8., 2.], force=[4., 2., 3., 9.])
        np.testing.assert_array_equal(train_targets(p), [[1., 3.], [1., -2.], [2., -2.], [-1., -3.]])

    def test_original_solver_parity_and_query_isolation(self):
        rng = np.random.default_rng(43)
        q, ref = rng.normal(size=(4, 2, 12)), rng.normal(size=(32, 2, 12))
        y = rng.normal(size=32)
        expected, diag = native.solve(ref, q, y, 81, True)
        sim, actual = similarities(ref, q, 81, True)
        self.assertEqual(diag, actual)
        q[1:] *= 7
        other, _ = similarities(ref, q, 81)
        for name, values in sim.items():
            np.testing.assert_array_equal(native.neighbors(values, y), expected[name])
            np.testing.assert_allclose(values[0], other[name][0], atol=1e-13, rtol=0)

    def test_no_held_out_target_access_and_reverse_order(self):
        rng = np.random.default_rng(89)
        paths = [dict(id=r, family=r, s=np.arange(7.), energy=rng.normal(size=7),
                      force=rng.uniform(size=7)) for r in ("R1", "R2", "R4")]
        features = {p["id"]: self.reference for p in paths}
        a = holdout(paths, features, "R1")
        for key in TARGETS:
            del paths[0][key]
        self.assertEqual(a, holdout(paths, features, "R1", reverse=True))

    def test_gates_and_normalization(self):
        raw = trial()
        result = summarize(raw)
        self.assertEqual(result["counts"]["changed_k"], 6)
        force = result["endpoints"]["force"]
        self.assertEqual(force["gate"]["atlas"], "PASS")
        self.assertEqual(force["methods"]["zero"]["contrast"], 1.)
        self.assertEqual(force["gaps"]["changed"]["live_vs_clamp"], 6)
        self.assertEqual(result["endpoints"]["energy"]["gate"]["history"], "HONEST NULL")
        cells = raw["folds"][2]["predictions"]
        cells["live/atlas"]["R3"] *= 0
        self.assertEqual(summarize(raw)["endpoints"]["force"]["methods"]["live/atlas"]["loss"], .1)
        raw["folds"][0]["votes"]["motion/direct"]["capped"][0] = True
        self.assertEqual(summarize(raw)["endpoints"]["force"]["gate"]["history"], "HONEST NULL")

    def test_direct_tie_invalidates_only_atlas_claim(self):
        raw = trial()
        for fold in raw["folds"]:
            p = fold["predictions"]
            p["live/direct"] = p["live/atlas"]
        gate = summarize(raw)["endpoints"]["force"]["gate"]
        self.assertEqual((gate["history"], gate["atlas"]), ("PASS", "HONEST NULL"))

    def test_split_and_nonfinite_rejections(self):
        raw = trial()
        raw["folds"][2]["train"].append("R6")
        with self.assertRaises(ValueError):
            summarize(raw)
        raw = trial()
        raw["paths"][0]["force"][2] = np.nan
        with self.assertRaises(ValueError):
            summarize(raw)
