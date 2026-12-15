"""Synthetic tests for path isolation, invariance, readout and paired scoring."""

import unittest

import numpy as np
from scipy.special import i1e, i0e

from .native_atlas import affinity, holdout, labels, neighbors, solve, states
from .native_paths import integrate
from .native_summary import FAMILIES, IMAGES, METHODS, summarize


def example(rid="R1", n=7):
    rng = np.random.default_rng(int(rid[1:]))
    s = np.linspace(-.8, .8, n)
    x = rng.uniform(.4, .95, (n, 2, 4))
    k = {}
    for tau in (500, 100, 20):
        k[str(tau)] = np.stack([integrate(s[::d], x[::d, :, 1], x[::d][0, :, 3], tau)[::d]
                                for d in (1, -1)]).tolist()
    return dict(static=x.tolist(), s=s.tolist(), couplings=k, id=rid, family=rid,
                energy=np.sin(s).tolist())


def artificial_trial():
    paths, folds = [], []
    for group, ids in FAMILIES.items():
        cells = {key: {} for key in METHODS}
        for rid in ids:
            n = IMAGES[rid]
            x = np.arange(n).astype(float).tolist()
            paths.append(dict(id=rid, family=group, s=x, energy=x,
                              couplings={"500": np.zeros((2, n, 2)).tolist()}))
            for method in cells:
                cell = [1., -1.] if method == "live/atlas" else [0., 0.]
                cells[method][rid] = [cell] * (n - 2)
        folds.append(dict(family=group, train=sorted(set(IMAGES) - set(ids)), test=ids, predictions=cells))
    return dict(paths=paths, folds=folds)


class NativeTests(unittest.TestCase):
    def test_clr_decay_and_equilibrium(self):
        s = np.array([0., 1.])
        k = 1.2
        c = k / (3 * (i1e(k) / i0e(k)))
        end = integrate(s, [[0., c]] * 2, [1., k], 1)[1]
        np.testing.assert_allclose(end, [np.exp(-1/3), k], atol=1e-11, rtol=0)

    def test_external_nucleation_is_required(self):
        end = integrate([0, 1], [[.5, .9]] * 2, [0., 0.], 1)[-1]
        self.assertEqual(end[0], 0)
        self.assertGreater(end[1], .02)

    def test_prefix_unchanged_by_suffix_in_both_directions(self):
        p = example()
        source = states(p)
        for d, cut in enumerate((1, -1)):
            part = slice(None, None, cut)
            c = np.array(p["static"])[part, :, 1].copy()
            c[4:] = 0
            current = integrate(np.array(p["s"])[part], c, np.array(p["static"])[part][0, :, 3], 500)
            np.testing.assert_array_equal(current[:4], np.array(p["couplings"]["500"])[d, part][:4])
        p["energy"] = None
        p["static"][-1][0][1] *= 5
        p["static"][0][1][1] *= 2
        # Change each far end separately for the shuffle control.
        for direction, idx in enumerate((-1, 0)):
            altered = example()
            altered["static"][idx] = p["static"][idx]
            del altered["energy"]
            b = states(altered)
            for arm in b:
                np.testing.assert_array_equal(source[arm][:, direction], b[arm][:, direction])

    def test_unordered_channels_and_train_only_scale(self):
        x = np.random.default_rng(0).normal(size=(30, 2, 5))
        a = affinity(x[:25], x[25:])
        x[-1] *= 100
        b = affinity(x[:25, ::-1], x[25:])
        for i in (0, 3):
            np.testing.assert_allclose(a[i], b[i], atol=1e-14)
        for i in (1, 2):
            np.testing.assert_allclose(a[i][:-1], b[i][:-1], atol=1e-14)

    def test_trace_swap_symmetry_and_query_intervention(self):
        def exchange(x):
            y = x.copy()
            y[:, :, -1] = x[:, ::-1, -1]
            return y

        rng = np.random.default_rng(2026)
        x, q = rng.normal(size=(30, 2, 5)), rng.normal(size=(3, 2, 5))
        a = affinity(x, q)
        b = affinity(exchange(x), exchange(q))
        c = affinity(x, exchange(q))
        for before, global_swap in zip(a, b):
            np.testing.assert_allclose(before, global_swap, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(a[0], c[0])
        np.testing.assert_array_equal(a[3], c[3])
        self.assertGreater(np.max(abs(a[2] - c[2])), 1e-4)
        np.testing.assert_array_equal(exchange(exchange(q)), q)
        p = states(example())
        np.testing.assert_array_equal(exchange(p["swap"].reshape(-1, 2, 5)),
                                      p["live"].reshape(-1, 2, 5))

    def test_label_secant_direction_and_spacing(self):
        p = dict(s=[-3, -1, 0, 3], energy=[1, 5, 8, 2])
        np.testing.assert_array_equal(labels(p), [[3., -2.], [-2., -3.]])

    def test_fractional_cutoff(self):
        sim = np.array([[2.] * 8 + [1.] * 4])
        y = np.arange(12.)
        self.assertEqual(neighbors(sim, y)[0], (28 + 38 / 2) / 10)

    def test_insertion_does_not_couple_queries(self):
        rng = np.random.default_rng(72)
        x, q, y = rng.normal(size=(36, 2, 5)), rng.normal(size=(5, 2, 5)), rng.normal(size=36)
        a, _ = solve(x, q, y, 43)
        q[1:] *= 10
        b, _ = solve(x, q, y, 43)
        for key in a:
            self.assertEqual(a[key][0], b[key][0])

    def test_held_out_energies_never_reach_trajectory_or_vote(self):
        paths = [example("R1"), example("R2")]
        features = {p["id"]: states(p) for p in paths}
        a = holdout(paths, features, "R1")
        del paths[0]["energy"]
        self.assertEqual(a, holdout(paths, features, "R1", reverse=True))

    def test_primary_gate_and_mean_contrast_split(self):
        raw = artificial_trial()
        summary = summarize(raw)
        self.assertEqual(summary["counts"]["pairs"], 120)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["methods"]["snapshot/atlas"]["skill"], 0)
        sub = raw["folds"][2]["predictions"]
        sub["live/atlas"]["R3"] = [[1., 1.]] * 19
        summary = summarize(raw)
        cell = summary["methods"]["live/atlas"]
        self.assertAlmostEqual(cell["skill"], .8)
        self.assertEqual(cell["paths"]["R3"]["contrast_mse"], 1.)
        self.assertEqual(cell["paths"]["R3"]["mean_mse"], 1.)
        for fold in raw["folds"]:
            fold["predictions"]["previous/atlas"] = fold["predictions"]["live/atlas"]
        self.assertEqual(summarize(raw)["verdict"], "HONEST NULL")

    def test_reject_family_leak(self):
        raw = artificial_trial()
        raw["folds"][2]["train"].append("R6")
        with self.assertRaisesRegex(ValueError, "split"):
            summarize(raw)


if __name__ == "__main__":
    unittest.main()
