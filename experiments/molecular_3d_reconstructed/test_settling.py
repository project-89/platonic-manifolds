"""M3D-06. Check trajectory parity and stability metrics on synthetic rows."""

from copy import deepcopy
import unittest

import numpy as np

from . import transition_atlas as original
from .native_run import encode
from .settling_atlas import check_pair, holdout, solve
from .settling_summary import BUDGETS, _neighbors, neighborhoods, summarize
from .test_transition import trial
from .transition_summary import ARMS


def neighborhood(q):
    z = np.eye(12)
    weights = np.zeros((1, len(z)))
    weights[0, :10] = .1
    return dict(diagnostics=dict(live=dict(anchors=z, queries=q)), weights=weights)


def example():
    rng = np.random.default_rng(52)
    paths = [dict(id=rid, family=rid, s=np.arange(8.), energy=rng.normal(size=8),
                  force=rng.random(8)) for rid in ("R1", "R2", "R4")]
    features = {}
    for p in paths:
        arms = {a: rng.uniform(size=(6, 2, 2, 12)) for a in ARMS}
        arms["last"][..., -1] = 0.
        arms["uniform"] = arms["last"].copy()
        arms["uniform"][..., -1] = 3.
        arms["previous"] = arms["live"][..., :5].copy()
        features[p["id"]] = arms
    return paths, features


class SettlingTests(unittest.TestCase):
    def test_baseline_and_prefix(self):
        rng = np.random.default_rng(7)
        ref, query = rng.normal(size=(32, 2, 12)), rng.normal(size=(6, 2, 12))
        sim, diag = original.similarities(ref, query, 42, True)
        new, base = solve(ref, query, 42, 200, True)
        self.assertEqual(diag, base)
        for name, matrix in new.items():
            np.testing.assert_array_equal(sim[name], matrix)
        _, later = solve(ref, query, 42, 400, True)
        self.assertEqual(later["capital"][:len(base["capital"])], base["capital"])

    def test_exact_original_fold_and_order(self):
        paths, features = example()
        baseline = original.holdout(paths, features, "R1")
        archived = {rid: {arm: x.tolist() for arm, x in row.items()}
                    for rid, row in features.items()}
        paths[0].pop("energy")
        paths[0].pop("force")
        new = holdout(paths, archived, "R1", 200, reverse=True)
        self.assertEqual(encode(baseline), encode(new))
        check_pair(holdout(paths, archived, "R1", 10), new, 200)

    def test_early_stop_and_changed_prefix(self):
        p, f = example()
        first = holdout(p, f, "R1", 8)
        second = holdout(p, f, "R1", 16)
        check_pair(first, second, 16)
        changed = deepcopy(second)
        changed["diagnostics"]["live"]["capital"][0] += .1
        with self.assertRaises(ValueError):
            check_pair(first, changed, 16)
        first["diagnostics"]["live"]["stop"] = "step_tol"
        check_pair(first, first, 16)
        with self.assertRaises(ValueError):
            check_pair(first, second, 16)

    def test_reference_self_exclusion_and_cutoff_ties(self):
        f = neighborhood(np.eye(12)[:1])
        ref, query, _ = _neighbors(f)
        np.testing.assert_array_equal(np.diag(ref), 0.)
        np.testing.assert_allclose(ref.sum(axis=1), 1.)
        np.testing.assert_allclose(ref[0, 1:], 1/11)
        self.assertAlmostEqual(query[0, 0], .1)
        np.testing.assert_allclose(query[0, 1:], .9/11)

    def test_overlap_and_continuous_mass_transfer(self):
        q = np.arange(1., 13.)[None, :]
        q /= np.linalg.norm(q)
        a, b = neighborhood(q), neighborhood(q[:, ::-1])
        b["weights"][0, 0] -= .05
        b["weights"][0, -1] += .05
        diff = neighborhoods([a], [b])
        self.assertAlmostEqual(diff["query_retention"]["mean"], .8)
        self.assertAlmostEqual(diff["query_tv"]["p95"], .05)
        self.assertAlmostEqual(diff["reference_retention"]["min"], 1.)
        self.assertEqual(diff["reference_retention"]["count"], 12)

    def test_plateau_and_solver_flags_are_different(self):
        parent = trial()
        for f in parent["folds"]:
            n = len(f["votes"]["live/atlas"]["capped"])
            z = np.eye(12)
            f["weights"] = np.ones((n, 12)) / 12
            diag = dict(anchors=z, queries=np.tile(z[:1], (n, 1)), capital=[1., 2.],
                        pr=1.5, gradient=.01, converged=False, stop="max_steps", steps=1)
            f["diagnostics"] = dict.fromkeys(ARMS, diag)
        series = [dict(budget=n, pre_run_bundle_sha256="test", folds=parent["folds"])
                  for n in BUDGETS]
        summary = summarize(parent, series)
        self.assertTrue(summary["endpoint"]["neighborhoods_stable"])
        self.assertFalse(summary["endpoint"]["live_converged"])
        self.assertEqual(summary["endpoint"]["targets"]["force"]["atlas"]["changed_at"], [])
        with self.assertRaises(ValueError):
            summarize(parent, series[:-1])
